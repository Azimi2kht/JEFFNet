import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import StoP.src.deit as deit


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path = self.samples[index][0]
        return image, label, path


class VitOnlyClassifier(nn.Module):
    def __init__(
        self,
        vit_encoder,
        num_classes,
        vit_dim=768,
        hidden_dim=512,
        dropout=0.2,
    ):
        super().__init__()

        self.vit = vit_encoder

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

        # JEPA ViT output: [B, N_patches, D]
        if z.ndim == 3:
            z = z.mean(dim=1)

        elif z.ndim == 2:
            pass

        else:
            raise ValueError(f"Unexpected ViT output shape: {z.shape}")

        return z

    def forward(self, x):
        features = self.forward_vit(x)
        logits = self.classifier(features)
        return logits


def build_model(args, num_classes):
    encoder = deit.__dict__[args.model_name](
        img_size=[args.res],
        patch_size=args.patch_size,
        predictor_embed_dim=384,
    )

    model = VitOnlyClassifier(
        vit_encoder=encoder,
        num_classes=num_classes,
        vit_dim=args.vit_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )

    return model


@torch.no_grad()
def collect_prediction_records(model, loader, device, class_names):
    model.eval()

    records = []

    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        probs = torch.softmax(logits, dim=1)

        confs, preds = probs.max(dim=1)

        labels_cpu = labels.cpu().numpy()
        preds_cpu = preds.cpu().numpy()
        confs_cpu = confs.cpu().numpy()

        for path, true_idx, pred_idx, conf in zip(
            paths, labels_cpu, preds_cpu, confs_cpu
        ):
            true_idx = int(true_idx)
            pred_idx = int(pred_idx)

            records.append(
                {
                    "path": str(path),
                    "true_idx": true_idx,
                    "pred_idx": pred_idx,
                    "true_class": class_names[true_idx],
                    "pred_class": class_names[pred_idx],
                    "confidence": float(conf),
                    "is_correct": true_idx == pred_idx,
                }
            )

    return records


def save_records_csv(records, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(records) == 0:
        return

    fieldnames = list(records[0].keys())

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def save_image_grid(
    records,
    output_path,
    title,
    max_images=25,
    ncols=5,
    image_size=224,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(records) == 0:
        print(f"No images for: {title}", flush=True)
        return

    records = sorted(records, key=lambda x: x["confidence"], reverse=True)
    records = records[:max_images]

    n_images = len(records)
    nrows = math.ceil(n_images / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(3.2 * ncols, 3.6 * nrows),
    )

    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])
    elif ncols == 1:
        axes = np.array([[ax] for ax in axes])

    axes = axes.flatten()

    for ax in axes:
        ax.axis("off")

    for ax, rec in zip(axes, records):
        img = Image.open(rec["path"]).convert("RGB")
        img = img.resize((image_size, image_size))

        ax.imshow(img)
        ax.axis("off")

        ax.set_title(
            f"T: {rec['true_class']}\n"
            f"P: {rec['pred_class']}\n"
            f"conf={rec['confidence']:.3f}",
            fontsize=8,
        )

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def visualize_fp_fn(
    model,
    test_loader,
    device,
    class_names,
    output_dir,
    max_images_per_grid=25,
):
    output_dir = Path(output_dir)
    error_dir = output_dir / "test_error_analysis"
    per_class_dir = error_dir / "per_class"

    error_dir.mkdir(parents=True, exist_ok=True)
    per_class_dir.mkdir(parents=True, exist_ok=True)

    records = collect_prediction_records(
        model=model,
        loader=test_loader,
        device=device,
        class_names=class_names,
    )

    wrong_records = [
        r for r in records
        if r["true_idx"] != r["pred_idx"]
    ]

    save_records_csv(
        records,
        error_dir / "all_predictions.csv",
    )

    save_records_csv(
        wrong_records,
        error_dir / "wrong_predictions.csv",
    )

    save_image_grid(
        wrong_records,
        error_dir / "all_misclassified.png",
        title="All misclassified test images",
        max_images=max_images_per_grid,
    )

    print("\n========== Error summary ==========", flush=True)
    print(f"Total test images: {len(records)}", flush=True)
    print(f"Correct predictions: {len(records) - len(wrong_records)}", flush=True)
    print(f"Wrong predictions: {len(wrong_records)}", flush=True)

    if len(records) > 0:
        acc = (len(records) - len(wrong_records)) / len(records)
        print(f"Accuracy: {acc:.4f}", flush=True)

    print(f"Saved error analysis to: {error_dir}", flush=True)

    for class_idx, class_name in enumerate(class_names):
        fp_records = [
            r for r in records
            if r["pred_idx"] == class_idx and r["true_idx"] != class_idx
        ]

        fn_records = [
            r for r in records
            if r["true_idx"] == class_idx and r["pred_idx"] != class_idx
        ]

        print(
            f"{class_name}: FP={len(fp_records)} | FN={len(fn_records)}",
            flush=True,
        )

        safe_class_name = class_name.replace("/", "_").replace(" ", "_")

        save_image_grid(
            fp_records,
            per_class_dir / f"FP_{safe_class_name}.png",
            title=f"False positives for class: {class_name}",
            max_images=max_images_per_grid,
        )

        save_image_grid(
            fn_records,
            per_class_dir / f"FN_{safe_class_name}.png",
            title=f"False negatives for class: {class_name}",
            max_images=max_images_per_grid,
        )


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved best_model.pt",
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="/scratch/project_2017015/hamid/JEFFNet/data/PVF_10_112x112",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./runs/jepa_vit_only_pvf10",
    )

    parser.add_argument("--model-name", type=str, default="deit_base")
    parser.add_argument("--res", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)

    parser.add_argument("--vit-dim", type=int, default=768)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-images-per-grid", type=int, default=25)

    return parser.parse_args()


def main():
    args = get_args()

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )

    data_root = Path(args.data_root)
    test_dir = data_root / "test"

    eval_transform = transforms.Compose(
        [
            transforms.Resize((args.res, args.res)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    test_dataset = ImageFolderWithPaths(
        root=str(test_dir),
        transform=eval_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)

    if "class_names" in checkpoint:
        class_names = checkpoint["class_names"]
    else:
        class_names = test_dataset.classes

    print("Classes from checkpoint:", class_names, flush=True)
    print("Classes from test folder:", test_dataset.classes, flush=True)

    if list(class_names) != list(test_dataset.classes):
        print(
            "\nWARNING: class_names in checkpoint and test folder do not match.",
            flush=True,
        )
        print(
            "This can make FP/FN labels wrong. Check your ImageFolder class order.",
            flush=True,
        )

    num_classes = len(class_names)

    model = build_model(
        args=args,
        num_classes=num_classes,
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    if "epoch" in checkpoint:
        print(f"Loaded checkpoint epoch: {checkpoint['epoch']}", flush=True)

    if "best_val_acc" in checkpoint:
        print(
            f"Best validation accuracy: {checkpoint['best_val_acc']:.4f}",
            flush=True,
        )

    visualize_fp_fn(
        model=model,
        test_loader=test_loader,
        device=device,
        class_names=class_names,
        output_dir=args.output_dir,
        max_images_per_grid=args.max_images_per_grid,
    )


if __name__ == "__main__":
    main()