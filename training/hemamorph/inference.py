"""Minimal offline loaders for published HemaMorph feature and classifier weights."""
from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn

from .models import (
    build_backbone_from_release_checkpoint,
    build_transformers_backbone_from_config,
    extract_cls_features,
    load_weights_file,
)


def _metadata(checkpoint: dict) -> dict:
    return {
        key: copy.deepcopy(checkpoint[key])
        for key in (
            "format_version",
            "artifact_type",
            "model_name",
            "stage",
            "architecture",
            "completed_epochs",
            "preprocess",
            "model_config",
        )
        if key in checkpoint
    }


def load_feature_extractor(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict]:
    """Load the strictly matched teacher backbone from an SSL release file."""
    checkpoint = load_weights_file(checkpoint_path)
    if checkpoint.get("artifact_type") != "hemamorph_ssl_teacher":
        raise ValueError("load_feature_extractor requires a hemamorph_ssl_teacher checkpoint.")
    backbone = build_backbone_from_release_checkpoint(
        checkpoint, label=f"HemaMorph feature checkpoint {checkpoint_path}"
    )
    backbone.to(device).eval()
    return backbone, _metadata(checkpoint)


class HemaMorphClassifier(nn.Module):
    """DINOv3 backbone with the published 86-logit linear classification head."""

    def __init__(self, backbone: nn.Module, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        return extract_cls_features(self.backbone, images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.forward_features(images)))


def load_classifier(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[HemaMorphClassifier, list[str], dict]:
    """Load a published classifier, its ordered labels, and preprocessing metadata."""
    checkpoint = load_weights_file(checkpoint_path)
    if checkpoint.get("format_version") != 1 or checkpoint.get("artifact_type") != "hemamorph_classifier":
        raise ValueError("load_classifier requires a format_version=1 hemamorph_classifier checkpoint.")
    class_names = checkpoint.get("class_names")
    num_classes = checkpoint.get("num_classes")
    model_config = checkpoint.get("model_config")
    if not isinstance(class_names, list) or len(class_names) != num_classes:
        raise ValueError("Classifier checkpoint has inconsistent class_names and num_classes.")
    if not isinstance(model_config, dict):
        raise ValueError("Classifier checkpoint is missing model_config.")
    backbone = build_transformers_backbone_from_config(checkpoint.get("backbone_config"))
    model = HemaMorphClassifier(
        backbone,
        feature_dim=int(model_config["feature_dim"]),
        num_classes=int(num_classes),
        dropout=float(model_config["dropout"]),
    )
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError("Classifier checkpoint is missing its model state dictionary.")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, list(class_names), _metadata(checkpoint)

