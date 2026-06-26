import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import StoP.src.deit as deit
from utils.evaluation import ClassificationEvaluator
from utils.reproduce import set_seed


logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


# -------------------------
# Args
# -------------------------
def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--res", type=int, default=224)

    parser.add_argument("--model-name", type=str, default="deit_base")
    parser.add_argument("--pretrained", type=str, required=True)

    parser.add_argument(
        "--data-root",
        type=str,
        default="/scratch/project_2017015/hamid/JEFFNet/data/PVF_10_112x112",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./runs/jepa_vit_only",
    )

    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--vit-dim", type=int, default=768)

    parser.add_argument("--use-amp", action="store_true")

    # Two-stage fine-tuning
    # Stage 1: freeze ViT and train classifier head only.
    # Stage 2: unfreeze ViT and fine-tune the full model.
    parser.add_argument(
        "--head-epochs",
        type=int,
        default=10,
        help="Number of first-stage epochs where only the classifier head is trained.",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=3e-4,
        help="Learning rate for classifier-head-only training.",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-5,
        help="Learning rate for the ViT encoder during full fine-tuning.",
    )
    parser.add_argument(
        "--classifier-lr",
        type=float,
        default=3e-4,
        help="Learning rate for the classifier head during full fine-tuning.",
    )

    return parser.parse_args()


# -------------------------
# Load pretrained JEPA ViT
# -------------------------
def load_pretrained(encoder, pretrained):
    checkpoint = torch.load(pretrained, map_location="cpu")

    if "target_encoder" in checkpoint:
        state_dict = checkpoint["target_encoder"]
    elif "teacher" in checkpoint:
        state_dict = checkpoint["teacher"]
    elif "encoder" in checkpoint:
        state_dict = checkpoint["encoder"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    pretrained_dict = {}

    for k, v in state_dict.items():
        k = k.replace("module.", "")
        k = k.replace("encoder.", "")
        k = k.replace("backbone.", "")
        pretrained_dict[k] = v

    model_dict = encoder.state_dict()

    loaded = {}
    skipped_missing = []
    skipped_shape = []

    for k, v in pretrained_dict.items():
        if k not in model_dict:
            skipped_missing.append(k)
            continue

        if v.shape != model_dict[k].shape:
            skipped_shape.append((k, tuple(v.shape), tuple(model_dict[k].shape)))
            continue

        loaded[k] = v

    msg = encoder.load_state_dict(loaded, strict=False)

    logger.info(f"Loaded pretrained model from: {pretrained}")
    logger.info(f"Load msg: {msg}")
    logger.info(f"Loaded parameters: {len(loaded)}")
    logger.info(f"Skipped keys not in model: {len(skipped_missing)}")
    logger.info(f"Skipped keys with shape mismatch: {len(skipped_shape)}")

    if len(skipped_shape) > 0:
        logger.info("Shape-mismatched keys:")
        for k, ckpt_shape, model_shape in skipped_shape:
            logger.info(f"{k}: checkpoint {ckpt_shape} vs model {model_shape}")

    if "epoch" in checkpoint:
        logger.info(f"Checkpoint epoch: {checkpoint['epoch']}")

    del checkpoint
    return encoder


def init_vit_encoder(device, pretrained, model_name, patch_size, res):
    encoder = deit.__dict__[model_name](
        img_size=[res],
        patch_size=patch_size,
        predictor_embed_dim=384,
    )

    encoder = load_pretrained(encoder=encoder, pretrained=pretrained)
    encoder.to(device)

    return encoder


# -------------------------
# ViT-only classifier
# -------------------------
class VitOnlyClassifier(nn.Module):
    def __init__(
        self,
        vit_encoder,
        num_classes,
        vit_dim=768,
        hidden_dim=512,
        dropout=0.2,
        freeze_vit=False,
    ):
        super().__init__()

        self.vit = vit_encoder

        for p in self.vit.parameters():
            p.requires_grad = not freeze_vit

        self.classifier = nn.Sequential(
            nn.LayerNorm(vit_dim),
            nn.Linear(vit_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward_vit(self, x):
        z = self.vit(x)

        if isinstance(z, (tuple, list)):
            z = z[0]

        # JEPA ViT usually returns patch embeddings: [B, N, D]
        # Since there is no CLS token, we mean-pool over patches.
        if z.ndim == 3:
            z = z.mean(dim=1)

        # Already pooled: [B, D]
        elif z.ndim == 2:
            pass

        else:
            raise ValueError(f"Unexpected ViT output shape: {z.shape}")

        return z

    def forward(self, x, return_features=False):
        features = self.forward_vit(x)
        logits = self.classifier(features)

        if return_features:
            return {
                "logits": logits,
                "features": features,
            }

        return logits


# -------------------------
# Train/eval helpers
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    use_amp = scaler is not None

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def set_vit_trainable(model, trainable):
    for p in model.vit.parameters():
        p.requires_grad = trainable


def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_stage1_optimizer(model, head_lr, weight_decay):
    # ViT is frozen, so only classifier parameters are optimized.
    return torch.optim.AdamW(
        model.classifier.parameters(),
        lr=head_lr,
        weight_decay=weight_decay,
    )


def build_stage2_optimizer(model, finetune_lr, classifier_lr, weight_decay):
    # ViT usually needs a smaller LR than the newly-added classifier head.
    return torch.optim.AdamW(
        [
            {
                "params": model.vit.parameters(),
                "lr": finetune_lr,
            },
            {
                "params": model.classifier.parameters(),
                "lr": classifier_lr,
            },
        ],
        weight_decay=weight_decay,
    )


@torch.no_grad()
def evaluate_loss_acc(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def compute_class_weights(dataset, indices, num_classes):
    labels = np.array(dataset.targets)
    selected_labels = labels[indices]

    counts = np.bincount(selected_labels, minlength=num_classes)
    counts = np.maximum(counts, 1)

    weights = len(selected_labels) / (num_classes * counts)
    weights = torch.tensor(weights, dtype=torch.float32)

    return weights


def save_training_plots(history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]

    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="Train loss")
    plt.plot(epochs, val_loss, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_acc, label="Train accuracy")
    plt.plot(epochs, val_acc, label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and validation accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=300)
    plt.close()


# -------------------------
# Main training function
# -------------------------
def train_vit_only(
    model,
    data_root,
    output_dir,
    img_size=224,
    val_ratio=0.1,
    epochs=100,
    head_epochs=10,
    batch_size=128,
    head_lr=3e-4,
    finetune_lr=1e-5,
    classifier_lr=3e-4,
    weight_decay=1e-4,
    num_workers=0,
    seed=42,
    use_amp=False,
):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(data_root)
    train_dir = data_root / "train"
    test_dir = data_root / "test"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = output_dir / "best_model.pt"
    final_metrics_dir = output_dir / "test_metrics"
    final_metrics_dir.mkdir(parents=True, exist_ok=True)

    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    full_train_aug = datasets.ImageFolder(
        root=str(train_dir),
        transform=train_transform,
    )

    full_train_eval = datasets.ImageFolder(
        root=str(train_dir),
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        root=str(test_dir),
        transform=eval_transform,
    )

    class_names = full_train_aug.classes
    num_classes = len(class_names)

    targets = np.array(full_train_aug.targets)
    indices = np.arange(len(targets))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=seed,
        shuffle=True,
        stratify=targets,
    )

    train_dataset = Subset(full_train_aug, train_indices)
    val_dataset = Subset(full_train_eval, val_indices)

    print(f"\nTrain samples: {len(train_dataset)}", flush=True)
    print(f"Val samples:   {len(val_dataset)}", flush=True)
    print(f"Test samples:  {len(test_dataset)}", flush=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    class_weights = compute_class_weights(
        dataset=full_train_aug,
        indices=train_indices,
        num_classes=num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = model.to(device)

    if head_epochs < 0:
        raise ValueError("head_epochs must be >= 0")

    if head_epochs > epochs:
        raise ValueError("head_epochs must be <= epochs")

    # Start with classifier-head-only training.
    set_vit_trainable(model, trainable=False)
    optimizer = build_stage1_optimizer(
        model=model,
        head_lr=head_lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(head_epochs, 1),
    )

    print(
        f"\nStage 1: classifier head only for {head_epochs} epoch(s) | "
        f"head_lr={head_lr:.6e} | "
        f"trainable_params={count_trainable_parameters(model)}",
        flush=True,
    )

    scaler = (
        torch.cuda.amp.GradScaler()
        if use_amp and device.type == "cuda"
        else None
    )

    best_val_acc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        if epoch == head_epochs + 1:
            set_vit_trainable(model, trainable=True)
            optimizer = build_stage2_optimizer(
                model=model,
                finetune_lr=finetune_lr,
                classifier_lr=classifier_lr,
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(epochs - head_epochs, 1),
            )
            print(
                f"\nStage 2: full fine-tuning from epoch {epoch} | "
                f"vit_lr={finetune_lr:.6e} | "
                f"classifier_lr={classifier_lr:.6e} | "
                f"trainable_params={count_trainable_parameters(model)}",
                flush=True,
            )

        stage = "head_only" if epoch <= head_epochs else "full_finetune"
        print(f"\nEpoch [{epoch}/{epochs}] | stage={stage}", flush=True)

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
        )

        val_loss, val_acc = evaluate_loss_acc(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()

        current_lrs = [group["lr"] for group in optimizer.param_groups]
        lr_log = {
            f"group_{i}": lr_value
            for i, lr_value in enumerate(current_lrs)
        }

        epoch_log = {
            "epoch": epoch,
            "stage": stage,
            "lrs": lr_log,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }

        history.append(epoch_log)

        print(
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"lrs={[f'{lr_value:.6e}' for lr_value in current_lrs]}",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "class_names": class_names,
                    "train_indices": train_indices.tolist(),
                    "val_indices": val_indices.tolist(),
                    "config": {
                        "data_root": str(data_root),
                        "img_size": img_size,
                        "val_ratio": val_ratio,
                        "epochs": epochs,
                        "head_epochs": head_epochs,
                        "batch_size": batch_size,
                        "head_lr": head_lr,
                        "finetune_lr": finetune_lr,
                        "classifier_lr": classifier_lr,
                        "weight_decay": weight_decay,
                        "seed": seed,
                    },
                },
                best_ckpt_path,
            )

            print(
                f"Saved new best model: val_acc={best_val_acc:.4f}",
                flush=True,
            )

        with open(output_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        save_training_plots(history, output_dir)

    print("\nLoading best checkpoint...", flush=True)
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    print(f"Best epoch: {ckpt['epoch']}", flush=True)
    print(f"Best val accuracy: {ckpt['best_val_acc']:.4f}", flush=True)

    evaluator = ClassificationEvaluator(device=device)

    test_metrics, test_cm = evaluator.evaluate(
        model=model,
        loader=test_loader,
        averages=["macro", "micro"],
        results_path=str(final_metrics_dir),
        save_confusion=True,
    )

    print("\n========== Test metrics ==========", flush=True)
    for k, v in test_metrics.items():
        print(f"{k}: {v}", flush=True)

    print("\nConfusion matrix:", flush=True)
    print(test_cm, flush=True)

    return {
        "model": model,
        "best_ckpt_path": str(best_ckpt_path),
        "history": history,
        "test_metrics": test_metrics,
        "test_confusion_matrix": test_cm,
        "class_names": class_names,
    }


def main():
    args = get_args()
    print(args)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )

    encoder = init_vit_encoder(
        device=device,
        pretrained=args.pretrained,
        model_name=args.model_name,
        patch_size=args.patch_size,
        res=args.res,
    )

    model = VitOnlyClassifier(
        vit_encoder=encoder,
        num_classes=10,
        vit_dim=args.vit_dim,
        hidden_dim=512,
        dropout=args.dropout,
        freeze_vit=True,
    )

    train_vit_only(
        model=model,
        data_root=args.data_root,
        output_dir=args.output_dir,
        img_size=args.res,
        val_ratio=args.val_ratio,
        epochs=args.epochs,
        head_epochs=args.head_epochs,
        batch_size=args.batch_size,
        head_lr=args.head_lr,
        finetune_lr=args.finetune_lr,
        classifier_lr=args.classifier_lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        use_amp=args.use_amp,
    )


if __name__ == "__main__":
    main()