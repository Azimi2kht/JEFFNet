#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import timm

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils.evaluation import ClassificationEvaluator
from utils.reproduce import set_seed


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./runs/vit_b_scratch")

    parser.add_argument("--model-name", type=str, default="vit_base_patch16_224")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--img-size", type=int, default=224)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--use-amp", action="store_true")

    return parser.parse_args()


class ViTFromScratch(nn.Module):
    def __init__(
        self,
        model_name,
        num_classes,
        hidden_dim=512,
        dropout=0.2,
    ):
        super().__init__()

        self.vit = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
        )

        vit_dim = self.vit.num_features

        self.classifier = nn.Sequential(
            nn.Linear(vit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        features = self.vit(x)
        logits = self.classifier(features)
        return logits


def compute_class_weights(dataset, indices, num_classes):
    labels = np.array(dataset.targets)
    selected_labels = labels[indices]

    counts = np.bincount(selected_labels, minlength=num_classes)
    counts = np.maximum(counts, 1)

    weights = len(selected_labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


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

    return total_loss / total_samples, total_correct / total_samples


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

    return total_loss / total_samples, total_correct / total_samples


def save_training_plots(history, output_dir):
    output_dir = Path(output_dir)

    epochs = [h["epoch"] for h in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_loss"] for h in history], label="Train loss")
    plt.plot(epochs, [h["val_loss"] for h in history], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [h["train_acc"] for h in history], label="Train accuracy")
    plt.plot(epochs, [h["val_acc"] for h in history], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=300)
    plt.close()


def main():
    args = get_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    data_root = Path(args.data_root)
    train_dir = data_root / "train"
    test_dir = data_root / "test"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = output_dir / "best_model.pt"
    metrics_dir = output_dir / "test_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    full_train_aug = datasets.ImageFolder(train_dir, transform=train_transform)
    full_train_eval = datasets.ImageFolder(train_dir, transform=eval_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

    class_names = full_train_aug.classes
    num_classes = len(class_names)

    if args.num_classes != num_classes:
        raise ValueError(
            f"--num-classes={args.num_classes}, but dataset has {num_classes} classes."
        )

    targets = np.array(full_train_aug.targets)
    indices = np.arange(len(targets))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=args.val_ratio,
        random_state=args.seed,
        shuffle=True,
        stratify=targets,
    )

    train_dataset = Subset(full_train_aug, train_indices)
    val_dataset = Subset(full_train_eval, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = ViTFromScratch(
        model_name=args.model_name,
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    class_weights = compute_class_weights(
        dataset=full_train_aug,
        indices=train_indices,
        num_classes=num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    scaler = (
        torch.cuda.amp.GradScaler()
        if args.use_amp and device.type == "cuda"
        else None
    )

    print(f"Train samples: {len(train_dataset)}", flush=True)
    print(f"Val samples:   {len(val_dataset)}", flush=True)
    print(f"Test samples:  {len(test_dataset)}", flush=True)
    print(f"Classes: {class_names}", flush=True)
    print(f"Model: {args.model_name}", flush=True)
    print(
        f"Trainable parameters: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )

    best_val_acc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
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

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_log = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }

        history.append(epoch_log)

        print(
            f"Epoch [{epoch}/{args.epochs}] | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"lr={current_lr:.6e}",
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
                    "config": vars(args),
                },
                best_ckpt_path,
            )

            print(f"Saved best model: val_acc={best_val_acc:.4f}", flush=True)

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
        results_path=str(metrics_dir),
        save_confusion=True,
    )

    print("\n========== Test metrics ==========", flush=True)
    for k, v in test_metrics.items():
        print(f"{k}: {v}", flush=True)

    print("\nConfusion matrix:", flush=True)
    print(test_cm, flush=True)


if __name__ == "__main__":
    main()