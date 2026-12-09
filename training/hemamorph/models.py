from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F


def _resolve_transformers_model_path(transformers_model: str) -> str:
    model_path = Path(transformers_model)
    if model_path.exists():
        return str(model_path)

    # Prefer the local mirror used by the training configs when the caller
    # passes a HuggingFace model id such as facebook/dinov3-vitb16-...
    model_name = transformers_model.rstrip("/").split("/")[-1]
    local_path = Path("dinov3_pretrain") / model_name
    if local_path.exists():
        return str(local_path)
    return transformers_model


def load_weights_file(path: str | Path) -> dict:
    """Load a local checkpoint without allowing arbitrary pickle execution."""
    path = Path(path)
    try:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=True, mmap=True
        )
    except RuntimeError as exc:
        if "mmap can only be used" not in str(exc):
            raise
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected a checkpoint dictionary in {path}, got {type(checkpoint).__name__}.")
    return checkpoint


def load_checkpoint_state(path_or_checkpoint: str | Path | dict) -> dict:
    checkpoint = (
        path_or_checkpoint
        if isinstance(path_or_checkpoint, dict)
        else load_weights_file(path_or_checkpoint)
    )
    if isinstance(checkpoint, dict):
        for key in ("model", "teacher", "student", "state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def build_transformers_backbone_from_config(backbone_config: dict) -> nn.Module:
    """Construct an uninitialized HF backbone from embedded public config."""
    from transformers import AutoConfig, AutoModel

    if not isinstance(backbone_config, dict) or not backbone_config.get("model_type"):
        raise ValueError("Published checkpoint is missing backbone_config.model_type.")
    config_values = copy.deepcopy(backbone_config)
    model_type = config_values.pop("model_type")
    config = AutoConfig.for_model(model_type, **config_values)
    return AutoModel.from_config(config)


def build_backbone_from_release_checkpoint(checkpoint: dict, *, label: str = "checkpoint") -> nn.Module:
    """Build and strictly load the backbone embedded in a public release artifact."""
    if checkpoint.get("format_version") != 1:
        raise ValueError(f"Unsupported HemaMorph release format in {label}.")
    artifact_type = checkpoint.get("artifact_type")
    if artifact_type not in {"hemamorph_ssl_teacher", "hemamorph_classifier"}:
        raise ValueError(f"Unsupported HemaMorph artifact_type={artifact_type!r} in {label}.")
    backbone = build_transformers_backbone_from_config(checkpoint.get("backbone_config"))
    load_state_dict_checked(backbone, load_checkpoint_state(checkpoint), label=label)
    return backbone


_NON_BACKBONE_PREFIXES = (
    "head.",
    "ibot_head.",
    "dino_head.",
    "student_head.",
    "teacher_head.",
)


def strip_module_prefix(state_dict: dict) -> dict:
    """Extract backbone state from common DDP and SSL checkpoint wrappers."""
    cleaned = {}
    origins = {}
    for original_key, value in state_dict.items():
        key = original_key
        while key.startswith("module."):
            key = key[len("module.") :]
        for role in ("student.", "teacher."):
            if key.startswith(role):
                key = key[len(role) :]
                while key.startswith("module."):
                    key = key[len("module.") :]
                break
        if key.startswith(_NON_BACKBONE_PREFIXES):
            continue
        if key.startswith("backbone."):
            key = key[len("backbone.") :]
        if key in cleaned:
            raise RuntimeError(
                f"Checkpoint keys {origins[key]!r} and {original_key!r} both map to backbone key {key!r}."
            )
        cleaned[key] = value
        origins[key] = original_key
    return cleaned


def load_state_dict_checked(model: nn.Module, state_dict: dict, *, label: str) -> None:
    state_dict = strip_module_prefix(state_dict)
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(model_state))
    mismatched = sorted(
        key
        for key in set(model_state) & set(state_dict)
        if tuple(model_state[key].shape) != tuple(state_dict[key].shape)
    )
    if missing or unexpected or mismatched:
        details = []
        if missing:
            details.append(f"missing={missing[:8]}")
        if mismatched:
            shapes = [
                f"{key}: checkpoint={tuple(state_dict[key].shape)} model={tuple(model_state[key].shape)}"
                for key in mismatched[:8]
            ]
            details.append(f"shape mismatch={shapes}")
        if unexpected:
            details.append(f"unexpected={unexpected[:8]}")
        raise RuntimeError(
            f"Refusing incomplete backbone load for {label}: " + "; ".join(details)
        )
    model.load_state_dict(state_dict, strict=True)
    print(f"Loaded complete {label}: tensors={len(model_state)}")


def load_backbone(
    source: str,
    dinov3_repo: str | None = None,
    model_name: str = "dinov3_vitb16",
    pretrained_weights: str | None = None,
    image_size: int = 256,
    timm_model: str = "vit_base_patch16_224",
    transformers_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
) -> nn.Module:
    """Load a ViT-Base backbone, preferring the official local DINOv3 hub repo."""
    if source == "dinov3_hub":
        if not dinov3_repo:
            raise ValueError("--dinov3_repo is required when --backbone_source=dinov3_hub")
        if not Path(dinov3_repo).exists():
            raise FileNotFoundError(
                f"DINOv3 repo not found: {dinov3_repo}. "
                "Clone facebookresearch/dinov3 there or set --dinov3_repo."
            )
        if pretrained_weights:
            backbone = torch.hub.load(dinov3_repo, model_name, source="local", pretrained=False)
            state = strip_module_prefix(load_checkpoint_state(pretrained_weights))
            load_state_dict_checked(backbone, state, label=f"DINOv3 hub weights from {pretrained_weights}")
            return backbone
        return torch.hub.load(dinov3_repo, model_name, source="local")

    if source == "timm":
        import timm

        backbone = timm.create_model(
            timm_model,
            pretrained=pretrained_weights is None,
            num_classes=0,
            img_size=image_size,
        )
        if pretrained_weights:
            state = strip_module_prefix(load_checkpoint_state(pretrained_weights))
            load_state_dict_checked(backbone, state, label=f"timm weights from {pretrained_weights}")
        return backbone

    if source == "transformers":
        from transformers import AutoModel

        model_source = _resolve_transformers_model_path(transformers_model)
        weight_path = Path(pretrained_weights) if pretrained_weights else None
        if weight_path is not None and weight_path.is_dir():
            return AutoModel.from_pretrained(str(weight_path), local_files_only=True)

        checkpoint = None
        if weight_path is not None:
            if not weight_path.is_file():
                raise FileNotFoundError(f"Pretrained weights not found: {weight_path}")
            checkpoint = load_weights_file(weight_path)
            if checkpoint.get("artifact_type") in {
                "hemamorph_ssl_teacher",
                "hemamorph_classifier",
            }:
                return build_backbone_from_release_checkpoint(
                    checkpoint, label=f"HemaMorph release {weight_path}"
                )

        local_only = Path(model_source).exists()
        backbone = AutoModel.from_pretrained(model_source, local_files_only=local_only)
        if checkpoint is not None:
            state = strip_module_prefix(load_checkpoint_state(checkpoint))
            load_state_dict_checked(backbone, state, label=f"Transformers weights from {weight_path}")
        return backbone

    raise ValueError(f"Unsupported backbone source: {source}")


def _num_register_tokens(backbone: nn.Module) -> int:
    config = getattr(backbone, "config", None)
    if config is not None:
        return int(getattr(config, "num_register_tokens", 0))
    return int(getattr(backbone, "n_storage_tokens", 0))


def _accepts_keyword(callable_object, keyword: str) -> bool:
    try:
        signature = inspect.signature(callable_object)
    except (TypeError, ValueError):
        return False
    return keyword in signature.parameters


def _has_mask_token(backbone: nn.Module) -> bool:
    if getattr(backbone, "mask_token", None) is not None:
        return True
    embeddings = getattr(backbone, "embeddings", None)
    return embeddings is not None and getattr(embeddings, "mask_token", None) is not None


def backbone_supports_token_masks(backbone: nn.Module) -> bool:
    if not _has_mask_token(backbone):
        return False
    forward_features = getattr(backbone, "forward_features", None)
    if forward_features is not None and _accepts_keyword(forward_features, "masks"):
        return True
    return _accepts_keyword(backbone.forward, "bool_masked_pos")


def infer_spatial_stride(backbone: nn.Module) -> int:
    """Infer the ViT patch stride or ConvNeXt final spatial stride."""
    config = getattr(backbone, "config", None)
    patch_size = getattr(config, "patch_size", None) if config is not None else None
    if patch_size is None:
        patch_embed = getattr(backbone, "patch_embed", None)
        patch_size = getattr(patch_embed, "patch_size", None)
    if patch_size is not None:
        if isinstance(patch_size, (tuple, list)):
            if len(patch_size) != 2 or patch_size[0] != patch_size[1]:
                raise ValueError(f"Only square patch strides are supported, got {patch_size!r}.")
            patch_size = patch_size[0]
        return int(patch_size)

    model_type = str(getattr(config, "model_type", "")).lower()
    class_name = type(backbone).__name__.lower()
    if "convnext" in model_type or "convnext" in class_name:
        hidden_sizes = getattr(config, "hidden_sizes", None)
        number_of_stages = len(hidden_sizes) if hidden_sizes else 4
        return 4 * (2 ** max(0, number_of_stages - 1))
    raise ValueError(f"Cannot infer spatial stride for {type(backbone).__name__}.")


def _tokens_or_feature_map_to_cls_and_patches(
    features: torch.Tensor,
    backbone: nn.Module,
    pooled: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if features.ndim == 3:
        patch_start = 1 + _num_register_tokens(backbone)
        cls = features[:, 0] if pooled is None else pooled
        return cls, features[:, patch_start:]
    if features.ndim == 4:
        patches = features.flatten(2).transpose(1, 2)
        cls = patches.mean(dim=1) if pooled is None else pooled
        return cls, patches
    return features, features.unsqueeze(1)


def extract_backbone_features(
    backbone: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract CLS and patch tokens from official DINOv3, HF Transformers, or timm ViTs."""
    forward_features = getattr(backbone, "forward_features", None)
    if masks is not None:
        if not backbone_supports_token_masks(backbone):
            raise TypeError(
                f"{type(backbone).__name__} does not expose a verified token masks interface; "
                "refusing an unmasked fallback."
            )
        if forward_features is not None and _accepts_keyword(forward_features, "masks"):
            output = backbone.forward_features(images, masks=masks)
        else:
            output = backbone(images, bool_masked_pos=masks)
    elif forward_features is not None:
        output = backbone.forward_features(images)
    else:
        output = backbone(images)

    if hasattr(output, "last_hidden_state"):
        pooled = getattr(output, "pooler_output", None)
        return _tokens_or_feature_map_to_cls_and_patches(output.last_hidden_state, backbone, pooled=pooled)
    if isinstance(output, dict):
        if "x_norm_clstoken" in output and "x_norm_patchtokens" in output:
            return output["x_norm_clstoken"], output["x_norm_patchtokens"]
        tokens = output.get("last_hidden_state")
        if tokens is not None:
            return _tokens_or_feature_map_to_cls_and_patches(tokens, backbone, pooled=output.get("pooler_output"))
        cls = None
        for key in ("cls_token", "pooled_output", "pooler_output"):
            if key in output:
                value = output[key]
                cls = value[:, 0] if value.ndim == 3 else value
                break
        patches = output.get("x_norm_patchtokens")
        if cls is not None and patches is not None:
            return cls, patches
        raise KeyError(f"Cannot find CLS feature in backbone output keys: {list(output)}")
    if isinstance(output, (tuple, list)):
        output = output[0]
    return _tokens_or_feature_map_to_cls_and_patches(output, backbone)


def extract_cls_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Extract one global feature vector per image from common ViT backbones."""
    cls, _ = extract_backbone_features(backbone, images)
    return cls


class DINOProjectionHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int = 4096,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        nlayers: int = 3,
    ) -> None:
        super().__init__()
        if nlayers < 1:
            raise ValueError("nlayers must be >= 1")

        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(nlayers - 1):
            layers.extend([nn.Linear(dim, hidden_dim), nn.GELU()])
            dim = hidden_dim
        layers.append(nn.Linear(dim, bottleneck_dim))
        self.mlp = nn.Sequential(*layers)
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.mlp(features)
        features = F.normalize(features, dim=-1)
        return self.last_layer(features)


class DINOModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        head: DINOProjectionHead,
        ibot_head: DINOProjectionHead | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.ibot_head = ibot_head

    def forward_one(
        self,
        images: torch.Tensor,
        return_patch_logits: bool = False,
        masks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cls_features, patch_features = extract_backbone_features(self.backbone, images, masks=masks)
        output = {
            "cls_features": cls_features,
            "patch_features": patch_features,
            "cls_logits": self.head(cls_features),
        }
        if return_patch_logits:
            if self.ibot_head is None:
                raise RuntimeError("return_patch_logits=True requires an iBOT patch head.")
            batch_size, num_patches, feature_dim = patch_features.shape
            patch_logits = self.ibot_head(patch_features.reshape(batch_size * num_patches, feature_dim))
            output["patch_logits"] = patch_logits.reshape(batch_size, num_patches, -1)
        return output

    def forward(
        self,
        images: torch.Tensor | Iterable[torch.Tensor],
        return_patch_logits: bool = False,
        masks: torch.Tensor | Iterable[torch.Tensor] | None = None,
    ):
        if isinstance(images, torch.Tensor):
            mask = masks if isinstance(masks, torch.Tensor) else None
            return self.forward_one(images, return_patch_logits=return_patch_logits, masks=mask)
        masks_list = list(masks) if masks is not None else [None for _ in images]
        return [
            self.forward_one(view, return_patch_logits=return_patch_logits, masks=mask)
            for view, mask in zip(images, masks_list)
        ]


@torch.no_grad()
def infer_feature_dim(backbone: nn.Module, image_size: int, device: torch.device) -> int:
    was_training = backbone.training
    backbone.eval()
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    features = extract_cls_features(backbone, dummy)
    if was_training:
        backbone.train()
    return int(features.shape[-1])


def freeze_last_layer(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        if "last_layer" in name:
            param.grad = None


def _collect_weight_norm_modules(model: nn.Module) -> list[str]:
    # Detects modules wrapped by the legacy ``torch.nn.utils.weight_norm``
    # (which exposes ``weight_g`` / ``weight_v`` parameters and a non-leaf
    # ``weight`` tensor that breaks ``copy.deepcopy`` on recent PyTorch).
    paths: list[str] = []
    for name, module in model.named_modules():
        if hasattr(module, "weight_g") and hasattr(module, "weight_v"):
            paths.append(name)
    return paths


def clone_dino_model(model: nn.Module) -> nn.Module:
    """Clone without replacing any student parameters registered with DDP/optimizers."""
    wn_paths = _collect_weight_norm_modules(model)
    cached_weights = {}
    for name in wn_paths:
        module = model.get_submodule(name)
        cached_weight = module.__dict__.get("weight")
        if isinstance(cached_weight, torch.Tensor) and not cached_weight.is_leaf:
            cached_weights[name] = cached_weight
            del module.__dict__["weight"]
    try:
        clone = copy.deepcopy(model)
    finally:
        for name, cached_weight in cached_weights.items():
            model.get_submodule(name).__dict__["weight"] = cached_weight
    for name, cached_weight in cached_weights.items():
        clone.get_submodule(name).__dict__["weight"] = cached_weight.detach().clone()
    return clone


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias") or "norm" in name.lower():
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [
        {"params": regularized, "weight_decay": weight_decay},
        {"params": not_regularized, "weight_decay": 0.0},
    ]
