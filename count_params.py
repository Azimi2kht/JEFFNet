#!/usr/bin/env python3
import argparse

import torch
import torch.nn as nn
import timm

import StoP.src.deit as deit


class FusionVitEff(nn.Module):
    def __init__(
        self,
        vit_encoder,
        num_classes,
        effnet_name="tf_efficientnetv2_s",
        vit_dim=768,
        proj_dim=512,
        hidden_dim=512,
        dropout=0.2,
        use_pretrained_eff=False,
    ):
        super().__init__()

        self.vit = vit_encoder

        self.vit_projector = nn.Sequential(
            nn.Linear(vit_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.vit_scaler = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )

        self.effnet = timm.create_model(
            effnet_name,
            pretrained=use_pretrained_eff,
            num_classes=0,
            global_pool="avg",
        )

        eff_dim = self.effnet.num_features

        self.eff_projector = nn.Sequential(
            nn.Linear(eff_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.eff_scaler = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )

        self.classifier = nn.Sequential(
            nn.Linear(2 * proj_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_count(name, module):
    total, trainable = count_params(module)
    print(f"{name:<30} total: {total:>15,} | trainable: {trainable:>15,}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--model-name", type=str, default="deit_base")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--res", type=int, default=224)
    parser.add_argument("--effnet-name", type=str, default="tf_efficientnetv2_s")
    parser.add_argument("--use-pretrained-eff", action="store_true")

    args = parser.parse_args()

    vit_encoder = deit.__dict__[args.model_name](
        img_size=[args.res],
        patch_size=args.patch_size,
        predictor_embed_dim=384,
    )

    model = FusionVitEff(
        vit_encoder=vit_encoder,
        num_classes=args.num_classes,
        effnet_name=args.effnet_name,
        use_pretrained_eff=args.use_pretrained_eff,
    )

    print("\n========== Parameter Count ==========")
    print_count("Full JEFFNet", model)
    print_count("JEPA ViT branch", model.vit)
    print_count("EfficientNetV2-S branch", model.effnet)
    print_count("ViT projector", model.vit_projector)
    print_count("ViT scaler", model.vit_scaler)
    print_count("EffNet projector", model.eff_projector)
    print_count("EffNet scaler", model.eff_scaler)
    print_count("Classifier", model.classifier)

    total, trainable = count_params(model)

    print("\n========== Summary ==========")
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters:    {total - trainable:,}")
    print(f"Total parameters (M): {total / 1e6:.3f}M")


if __name__ == "__main__":
    main()