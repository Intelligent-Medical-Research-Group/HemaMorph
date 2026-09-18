#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.hemamorph.data import ImagePathDataset, TwoGlobalBloodCellAugmentation, read_manifest_paths
from training.hemamorph.losses import (
    DINOLoss,
    GramLoss,
    KoLeoLoss,
    KoLeoLossDistributed,
    iBOTPatchLoss,
    cosine_scheduler,
)
from training.hemamorph.models import (
    DINOModel,
    DINOProjectionHead,
    backbone_supports_token_masks,
    clone_dino_model,
    freeze_last_layer,
    infer_feature_dim,
    infer_spatial_stride,
    load_backbone,
    parameter_groups,
)


# These values determine model shape, optimization schedules, stochastic data
# sampling, or the exact stream of batches. Changing any of them would make an
# epoch-boundary resume a different experiment rather than a continuation.
RESUME_PROTOCOL_FIELDS = (
    'architecture',
    'head_hidden_dim',
    'head_bottleneck_dim',
    'head_layers',
    'out_dim',
    'ibot_out_dim',
    'stage',
    'global_batch_size',
    'effective_global_batch_size',
    'batch_size',
    'epochs',
    'lr',
    'min_lr',
    'warmup_epochs',
    'weight_decay',
    'weight_decay_end',
    'clip_grad',
    'freeze_last_layer_epochs',
    'teacher_temp',
    'warmup_teacher_temp',
    'warmup_teacher_temp_epochs',
    'student_temp',
    'teacher_momentum',
    'teacher_momentum_end',
    'dino_loss_weight',
    'koleo_loss_weight',
    'koleo_distributed',
    'koleo_topk',
    'ibot_loss_weight',
    'ibot_mask_ratio_min',
    'ibot_mask_ratio_max',
    'ibot_mask_sample_prob',
    'gram_loss_weight',
    'gram_peak_weight',
    'gram_final_weight',
    'gram_start_epoch',
    'gram_warmup_epochs',
    'gram_decay_start_epoch',
    'gram_img_level',
    'gram_tokens',
    'gram_remove_negative',
    'gram_remove_only_teacher_neg',
    'seed',
    'global_crop_min_scale',
    'local_crops_number',
    'image_size',
    'patch_size',
    'num_workers',
    'amp',
    'image_path_column',
    'skip_missing',
    'no_filter_existing',
    'max_read_retries',
    'manifest_sha256',
    'resolved_data_root',
    'dataset_images',
    'steps_per_epoch',
    'world_size',
    'scaled_peak_lr',
)


def parse_args(argv=None, stage: int = 1) -> argparse.Namespace:
    if stage not in (1, 2):
        raise ValueError('stage must be 1 or 2.')
    parser = argparse.ArgumentParser(
        description=f"HemaMorph Stage {stage} self-supervised pretraining (main.pdf, Methods pp. 11-13)."
    )
    parser.add_argument('--architecture', choices=('vitb16', 'convnext_base'), default='vitb16')
    parser.add_argument("--manifest", default=f"data/stage{stage}.csv", help="Explicit experiment CSV/TXT/XLSX manifest; Stage 2 requires resolution metadata.")
    parser.add_argument("--image_path_column", default="image_path", help="Image path column; legacy Chinese columns are also recognized.")
    parser.add_argument('--data_root', default=None, help='Resolve relative image paths here; defaults to the manifest directory.')
    parser.add_argument("--output_dir", default=None, help="Checkpoint/log directory.")
    parser.add_argument("--skip_missing", action="store_true", help="Check file existence and drop missing images.")
    parser.add_argument("--no_filter_existing", action="store_true", help="Do not use the 路径存在 column when present.")
    parser.add_argument("--max_read_retries", type=int, default=10, help="Retry with another image if a file is corrupt.")

    parser.add_argument("--backbone_source", default="transformers", choices=("dinov3_hub", "timm", "transformers"))
    parser.add_argument("--dinov3_repo", default="third_party/dinov3", help="Local clone of facebookresearch/dinov3.")
    parser.add_argument("--model_name", default=None, help="torch.hub model name for the DINOv3 repo.")
    parser.add_argument("--pretrained_weights", required=True, help="Generic DINOv3 LVD-1689M checkpoint or local HF model directory; Stage 2 additionally requires Stage 1 weights.")
    parser.add_argument("--timm_model", default=None, help="Explicit compatible timm model name for a non-paper backend.")
    parser.add_argument(
        "--transformers_model",
        default=None,
        help="Fallback Hugging Face DINOv3 model id.",
    )

    parser.add_argument("--image_size", type=int, default=256, help="Stage 1 input size; Stage 2 uses source-resolution grids and this size only for a feature-dimension probe.")
    parser.add_argument("--patch_size", type=int, default=None, help="Backbone spatial stride used to build iBOT masks; 16 for ViT-B, 32 for ConvNeXt-B.")
    parser.add_argument(
        "--global_crop_min_scale",
        type=float,
        default=0.6,
        help="Lower bound of global RandomResizedCrop scale; no local crops are used.",
    )
    parser.add_argument("--local_crops_number", type=int, default=0, help="Must stay 0 for HemaMorph cell training.")
    parser.add_argument("--out_dim", type=int, default=4096, help="DINO projection head output dimension K.")
    parser.add_argument('--head_hidden_dim', type=int, default=2048, help='Projection MLP hidden size; manuscript does not specify this choice.')
    parser.add_argument('--head_bottleneck_dim', type=int, default=256)
    parser.add_argument('--head_layers', type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=None, help="Explicit per-process batch override; changes effective global batch and scaled LR.")
    parser.add_argument('--global_batch_size', type=int, default=None, help='Paper default depends on stage and backbone; divided across processes.')
    parser.add_argument("--epochs", type=int, default=100 if stage == 1 else 30)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True, help="Use automatic mixed precision on CUDA (paper default).")
    parser.add_argument('--no_amp', action='store_false', dest='amp')

    parser.add_argument("--lr", type=float, default=1e-4, help="Base LR before linear batch-size scaling.")
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=0.04)
    parser.add_argument("--weight_decay_end", type=float, default=0.2)
    parser.add_argument("--clip_grad", type=float, default=3.0)
    parser.add_argument("--freeze_last_layer_epochs", type=int, default=0, help='Optional non-paper head freezing; the manuscript specifies none.')

    parser.add_argument("--teacher_momentum", type=float, default=0.996)
    parser.add_argument("--teacher_momentum_end", type=float, default=1.0)
    # Use snake_case option names for consistency with downstream variable names.
    parser.add_argument("--teacher_temp", type=float, default=0.04)
    parser.add_argument("--warmup_teacher_temp", type=float, default=0.04)
    parser.add_argument("--warmup_teacher_temp_epochs", type=int, default=0)
    parser.add_argument("--student_temp", type=float, default=0.1)

    parser.add_argument("--dino_loss_weight", type=float, default=1.0)
    parser.add_argument("--koleo_loss_weight", type=float, default=0.1)
    parser.add_argument("--koleo_distributed", action="store_true")
    parser.add_argument("--koleo_topk", type=int, default=1)
    parser.add_argument("--ibot_loss_weight", type=float, default=1.0)
    parser.add_argument("--ibot_out_dim", type=int, default=4096)
    parser.add_argument("--ibot_mask_ratio_min", type=float, default=0.1)
    parser.add_argument("--ibot_mask_ratio_max", type=float, default=0.5)
    parser.add_argument("--ibot_mask_sample_prob", type=float, default=0.5)
    parser.add_argument(
        "--gram_loss_weight",
        type=float,
        default=None,
        help="Legacy constant/peak Gram weight. Prefer --gram_peak_weight for scheduled Gram loss.",
    )
    parser.add_argument("--gram_peak_weight", type=float, default=None, help="Peak Gram loss weight after warmup.")
    parser.add_argument("--gram_final_weight", type=float, default=0.25 if stage == 1 else 0.5, help="Final Gram loss weight.")
    parser.add_argument("--gram_start_epoch", type=int, default=10, help="Keep Gram loss at 0 before this epoch.")
    parser.add_argument("--gram_warmup_epochs", type=int, default=20, help="Cosine warmup epochs from 0 to peak.")
    parser.add_argument(
        "--gram_decay_start_epoch",
        type=int,
        default=80 if stage == 1 else 30,
        help="Epoch to start cosine decay. Use -1 for 80%% of total epochs.",
    )
    parser.add_argument("--gram_img_level", action="store_true", default=True)
    parser.add_argument("--gram_batch_level", dest="gram_img_level", action="store_false")
    parser.add_argument("--gram_tokens", choices=("all", "masked", "unmasked"), default="all")
    parser.add_argument("--gram_keep_negative", action="store_true", help="Deprecated; negative similarities are kept by default.")
    parser.add_argument("--gram_remove_negative", action="store_true", help="Match only non-negative Gram similarities.")
    parser.add_argument("--gram_remove_only_teacher_neg", action="store_true")

    parser.add_argument("--resume", default="", help="Resume checkpoint path.")
    parser.add_argument(
        '--stage1_checkpoint',
        default='',
        help=(
            'Explicitly identified Stage 1 HemaMorph checkpoint for fresh Stage 2 initialization; '
            'custom-duration and intermediate epochs are allowed, and optimizer/scheduler state is not transferred.'
        ),
    )
    parser.add_argument('--init_checkpoint_component', choices=('teacher', 'student'), default='teacher',
                        help='Stage 1 component to transfer; teacher is an explicit implementation choice, not specified by the paper.')
    parser.add_argument("--save_freq", type=int, default=10)
    parser.add_argument("--log_freq", type=int, default=20)
    parser.add_argument(
        "--no_static_graph",
        action="store_true",
        help="Disable DDP static_graph optimization. By default static_graph=True is used, "
             "which lets DDP handle a fixed set of unused parameters (e.g. unused HF backbone "
             "submodules) without paying the per-step find_unused_parameters NCCL synchronization "
             "tax that hangs/slows training on consumer GPUs (RTX 4090, etc.).",
    )
    args = parser.parse_args(argv)
    args.stage = stage
    convnext = args.architecture == 'convnext_base'
    if args.global_batch_size is None:
        args.global_batch_size = ((512 if convnext else 768) if stage == 1 else (96 if convnext else 128))
    if args.patch_size is None:
        args.patch_size = 32 if convnext else 16
    if args.model_name is None:
        args.model_name = 'dinov3_convnext_base' if convnext else 'dinov3_vitb16'
    if args.transformers_model is None:
        variant = 'convnext-base' if convnext else 'vitb16'
        args.transformers_model = f'facebook/dinov3-{variant}-pretrain-lvd1689m'
    if args.timm_model is None:
        args.timm_model = 'convnext_base' if convnext else 'vit_base_patch16_224'
    if args.output_dir is None:
        args.output_dir = f'outputs/hemamorph_stage{stage}_{args.architecture}'
    if args.gram_peak_weight is None:
        args.gram_peak_weight = args.gram_loss_weight if args.gram_loss_weight is not None else 0.5
    return args


def resolve_batch_size(args, world_size: int) -> int:
    if world_size < 1 or args.global_batch_size < 1:
        raise ValueError('Global batch size and world size must be positive.')
    if args.batch_size is None:
        if args.global_batch_size % world_size:
            raise ValueError('Global batch size must be divisible by world size; use an explicit --batch_size to change the experiment.')
        args.batch_size = args.global_batch_size // world_size
    if args.batch_size < 1:
        raise ValueError('--batch_size must be positive.')
    args.effective_global_batch_size = args.batch_size * world_size
    return args.batch_size


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def record_runtime_protocol(
    args: argparse.Namespace,
    *,
    dataset_images: int,
    steps_per_epoch: int,
    world_size: int,
) -> None:
    """Record computed values needed to prove an epoch-boundary resume is exact."""
    manifest = Path(args.manifest).expanduser().resolve()
    data_root = (
        Path(args.data_root).expanduser().resolve()
        if args.data_root
        else manifest.parent
    )
    args.manifest_sha256 = _sha256_file(manifest)
    args.resolved_data_root = str(data_root)
    args.dataset_images = int(dataset_images)
    args.steps_per_epoch = int(steps_per_epoch)
    args.world_size = int(world_size)
    args.scaled_peak_lr = args.lr * args.effective_global_batch_size / 256.0


def validate_resume_protocol(checkpoint: dict, args: argparse.Namespace) -> None:
    """Reject resumes whose model, schedule, sampling, or data stream changed."""
    if not isinstance(checkpoint, dict) or 'stage' not in checkpoint:
        raise ValueError('Resume checkpoint is missing explicit top-level stage metadata.')
    if checkpoint['stage'] != args.stage:
        raise ValueError(
            f"Cannot resume stage {checkpoint['stage']} as stage {args.stage}; "
            'use --stage1_checkpoint to transfer Stage 1 weights.'
        )
    saved_args = checkpoint.get('args')
    if not isinstance(saved_args, dict):
        raise ValueError('Resume checkpoint is missing its saved args protocol metadata.')
    current_args = vars(args)
    missing_saved = [name for name in RESUME_PROTOCOL_FIELDS if name not in saved_args]
    missing_current = [name for name in RESUME_PROTOCOL_FIELDS if name not in current_args]
    if missing_saved or missing_current:
        details = []
        if missing_saved:
            details.append('checkpoint missing ' + ', '.join(missing_saved))
        if missing_current:
            details.append('current run missing ' + ', '.join(missing_current))
        raise ValueError('Resume protocol metadata is incomplete: ' + '; '.join(details) + '.')
    mismatches = [
        name for name in RESUME_PROTOCOL_FIELDS
        if saved_args[name] != current_args[name]
    ]
    if mismatches:
        details = '; '.join(
            f'{name}: checkpoint={saved_args[name]!r}, current={current_args[name]!r}'
            for name in mismatches
        )
        raise ValueError('Resume protocol mismatch: ' + details)


def validate_training_args(args) -> None:
    if args.local_crops_number != 0:
        raise ValueError('HemaMorph uses two global crops and no local crops.')
    if args.stage == 2 and not (args.stage1_checkpoint or args.resume):
        raise ValueError('Fresh Stage 2 requires --stage1_checkpoint; use --resume only to resume Stage 2.')
    if args.stage1_checkpoint and args.resume:
        raise ValueError('--stage1_checkpoint initializes a new stage; --resume resumes one. Choose one.')
    if args.stage == 1 and args.stage1_checkpoint:
        raise ValueError('--stage1_checkpoint is only valid for Stage 2.')
    if args.epochs <= 0 or args.warmup_epochs < 0 or args.warmup_epochs > args.epochs:
        raise ValueError('Require 0 <= warmup_epochs <= epochs and epochs > 0.')
    if args.patch_size <= 0 or args.image_size <= 0 or args.image_size % args.patch_size:
        raise ValueError('image_size must be positive and divisible by patch_size.')
    if not 0 < args.global_crop_min_scale <= 1:
        raise ValueError('global_crop_min_scale must be in (0, 1].')
    if min(args.dino_loss_weight, args.ibot_loss_weight, args.koleo_loss_weight, args.gram_peak_weight) < 0:
        raise ValueError('Loss weights must be non-negative.')
    if args.log_freq <= 0 or args.save_freq <= 0:
        raise ValueError('Logging and checkpoint intervals must be positive.')
    if min(args.head_hidden_dim, args.head_bottleneck_dim, args.head_layers, args.out_dim, args.ibot_out_dim) <= 0:
        raise ValueError('Projection head dimensions and layer count must be positive.')


def init_distributed() -> tuple[torch.device, int, int, int]:
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return device, 0, 0, 1

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ["WORLD_SIZE"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return device, rank, local_rank, world_size


def is_main_process(rank: int) -> bool:
    return rank == 0


def reduce_mean(value: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return value
    value = value.detach().clone()
    dist.all_reduce(value)
    value /= dist.get_world_size()
    return value


def require_globally_finite_loss(loss: torch.Tensor) -> None:
    """Make the finite-loss decision collective so every rank exits together."""
    local_finite = bool(torch.isfinite(loss.detach()).all().item())
    finite_flag = torch.tensor(
        1 if local_finite else 0,
        dtype=torch.int32,
        device=loss.device,
    )
    distributed = dist.is_available() and dist.is_initialized()
    if distributed:
        dist.all_reduce(finite_flag, op=dist.ReduceOp.MIN)
    if finite_flag.item() == 0:
        if local_finite:
            detail = 'another distributed rank reported a non-finite loss'
        else:
            detail = f'local loss is non-finite: {loss.detach()}'
        raise FloatingPointError(f'Loss is not finite; {detail}.')


def synchronize_after_checkpoint() -> None:
    """Keep ranks at the same epoch boundary while rank 0 writes checkpoints."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def seed_everything(seed: int, rank: int) -> None:
    seed = seed + rank
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_patch_masks(
    num_views: int,
    batch_size: int,
    num_patches: int,
    ratio_min: float,
    ratio_max: float,
    sample_probability: float,
    device: torch.device,
) -> list[torch.Tensor]:
    if not 0 <= ratio_min <= ratio_max <= 1:
        raise ValueError("--ibot_mask_ratio_min/max must satisfy 0 <= min <= max <= 1.")
    if not 0 <= sample_probability <= 1:
        raise ValueError("--ibot_mask_sample_prob must satisfy 0 <= p <= 1.")

    masks: list[torch.Tensor] = []
    for _ in range(num_views):
        mask = torch.zeros(batch_size, num_patches, dtype=torch.bool, device=device)
        if sample_probability == 0 or ratio_max == 0:
            masks.append(mask)
            continue
        active = torch.rand(batch_size, device=device) < sample_probability
        ratios = torch.empty(batch_size, device=device).uniform_(ratio_min, ratio_max)
        counts = torch.round(ratios * num_patches).long().clamp(min=1, max=num_patches)
        for row in range(batch_size):
            if not active[row]:
                continue
            indices = torch.randperm(num_patches, device=device)[: counts[row]]
            mask[row, indices] = True
        masks.append(mask)
    return masks


def apply_patch_pixel_masks(
    images: list[torch.Tensor],
    masks: list[torch.Tensor],
    patch_size: int,
    fill: str = "mean",
) -> list[torch.Tensor]:
    """Fallback masking for backbones without a DINO-style mask_token interface."""
    masked_images: list[torch.Tensor] = []
    for image, mask in zip(images, masks):
        batch_size, channels, height, width = image.shape
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(f"Image size {(height, width)} is not divisible by patch_size={patch_size}.")

        grid_h = height // patch_size
        grid_w = width // patch_size
        if grid_h * grid_w != mask.shape[1]:
            raise ValueError(
                f"Patch mask length {mask.shape[1]} does not match image patch grid {(grid_h, grid_w)}."
            )
        mask_2d = mask.reshape(batch_size, 1, grid_h, grid_w)
        mask_pixels = mask_2d.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)

        if fill == "mean":
            fill_value = image.mean(dim=(2, 3), keepdim=True)
        elif fill == "zero":
            fill_value = torch.zeros(batch_size, channels, 1, 1, dtype=image.dtype, device=image.device)
        else:
            raise ValueError(f"Unsupported pixel mask fill: {fill}")
        masked_images.append(torch.where(mask_pixels, fill_value, image))
    return masked_images


def resolve_gram_peak_weight(args: argparse.Namespace) -> float:
    if args.gram_peak_weight is not None:
        return args.gram_peak_weight
    if args.gram_loss_weight is not None:
        return args.gram_loss_weight
    return 0.0


def build_gram_weight_schedule(
    *,
    peak_weight: float,
    final_weight: float,
    start_epoch: int,
    warmup_epochs: int,
    decay_start_epoch: int,
    epochs: int,
    steps_per_epoch: int,
) -> list[float]:
    """Zero -> cosine warmup -> plateau -> cosine decay schedule for Gram loss."""
    total_steps = epochs * steps_per_epoch
    if peak_weight <= 0 or total_steps <= 0:
        return [0.0 for _ in range(total_steps)]
    if start_epoch < 0 or warmup_epochs < 0:
        raise ValueError("Gram schedule epochs must be non-negative.")
    if final_weight < 0 or peak_weight < 0:
        raise ValueError("Gram loss weights must be non-negative.")

    if decay_start_epoch < 0:
        decay_start_epoch = int(0.8 * epochs)

    start_step = min(total_steps, start_epoch * steps_per_epoch)
    warmup_steps = warmup_epochs * steps_per_epoch
    warmup_end_step = min(total_steps, start_step + warmup_steps)
    decay_start_step = min(total_steps, max(decay_start_epoch * steps_per_epoch, warmup_end_step))
    schedule: list[float] = []

    for step in range(total_steps):
        if step < start_step:
            weight = 0.0
        elif step < warmup_end_step and warmup_steps > 0:
            progress = (step - start_step + 1) / warmup_steps
            weight = peak_weight * 0.5 * (1 - math.cos(math.pi * min(1.0, progress)))
        elif step < decay_start_step:
            weight = peak_weight
        else:
            decay_steps = max(1, total_steps - decay_start_step)
            progress = (step - decay_start_step) / max(1, decay_steps - 1)
            if decay_steps == 1:
                progress = 1.0
            weight = final_weight + 0.5 * (peak_weight - final_weight) * (1 + math.cos(math.pi * progress))
        schedule.append(float(weight))

    return schedule


@torch.no_grad()
def update_teacher(student: DINOModel, teacher: DINOModel, momentum: float) -> None:
    student_parameters = dict(student.named_parameters())
    teacher_parameters = dict(teacher.named_parameters())
    if student_parameters.keys() != teacher_parameters.keys():
        raise ValueError('Teacher/student parameter names differ.')
    for name, student_param in student_parameters.items():
        teacher_param = teacher_parameters[name]
        teacher_param.data.mul_(momentum).add_(student_param.detach().data, alpha=1.0 - momentum)


def initialize_from_stage1(model, path: str, component: str = 'teacher') -> dict:
    """Transfer any explicit Stage 1 checkpoint, including custom/intermediate epochs.

    A new stage never restores optimizer or scheduler state. The checkpoint is
    not required to be the paper's default 100-epoch endpoint, but it must
    identify itself as Stage 1 so an unknown or generic source cannot silently
    enter the two-stage protocol.
    """
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    source_stage = checkpoint.get('stage')
    if source_stage is None:
        raise ValueError('Stage 1 checkpoint is missing explicit top-level stage metadata.')
    if source_stage != 1:
        raise ValueError(f'Stage 1 initialization expected; checkpoint identifies stage {source_stage}.')
    if component not in ('teacher', 'student') or not isinstance(checkpoint.get(component), dict):
        raise ValueError(f'Stage 1 checkpoint must contain a complete {component} state dictionary.')
    state = checkpoint[component]
    target = model.state_dict()
    if set(state) != set(target) or any(state[name].shape != target[name].shape for name in target):
        raise ValueError('Stage 1 checkpoint architecture or projection heads do not match this model.')
    model.load_state_dict(state, strict=True)
    return {'path': str(Path(path).resolve()), 'component': component,
            'source_epoch': checkpoint.get('epoch'), 'source_stage_recorded': source_stage}


def optimizer_step_and_update_teacher(optimizer, scaler, student, teacher, momentum) -> bool:
    """An AMP overflow is not an optimization step and must not advance EMA."""
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    stepped = scaler.get_scale() >= previous_scale
    if stepped:
        update_teacher(student, teacher, momentum)
    return stepped


def compute_ssl_objective(student_output, teacher_output, patch_masks, criterion,
                          ibot_loss_fn, koleo_loss_fn, gram_loss_fn, args, epoch, gram_weight):
    if len(student_output) != 2 or len(teacher_output) != 2:
        raise ValueError('HemaMorph requires exactly two global views.')
    student_logits = [output['cls_logits'] for output in student_output]
    teacher_logits = [output['cls_logits'] for output in teacher_output]
    dino = criterion(student_logits, teacher_logits, epoch)
    zero = dino * 0.0
    koleo, ibot, gram = zero, zero, zero
    if args.koleo_loss_weight > 0:
        koleo = sum(koleo_loss_fn(output['cls_features']) for output in student_output) / 2
    if args.ibot_loss_weight > 0:
        if patch_masks is None:
            raise ValueError('iBOT requires patch masks.')
        temp = criterion.teacher_temp_schedule[min(epoch, len(criterion.teacher_temp_schedule) - 1)]
        probabilities = [ibot_loss_fn.teacher_probs(output['patch_logits'], temp) for output in teacher_output]
        ibot = ibot_loss_fn.forward_views(
            [output['patch_logits'] for output in student_output], probabilities, patch_masks)
    if gram_weight > 0:
        gram_terms = []
        for index, (student_view, teacher_view) in enumerate(zip(student_output, teacher_output)):
            student_patches = student_view['patch_features']
            teacher_patches = teacher_view['patch_features'].detach()
            if args.gram_tokens == 'all':
                gram_terms.append(gram_loss_fn(student_patches, teacher_patches, img_level=args.gram_img_level))
            else:
                # Optional ablations still preserve per-image relations instead
                # of accidentally mixing tokens from different patients.
                selection = patch_masks[index] if args.gram_tokens == 'masked' else ~patch_masks[index]
                per_image = []
                for s, t, chosen in zip(student_patches, teacher_patches, selection):
                    if chosen.any():
                        per_image.append(gram_loss_fn(s[chosen].unsqueeze(0), t[chosen].unsqueeze(0)))
                gram_terms.append(sum(per_image) / len(per_image) if per_image else student_patches.sum() * 0.)
        gram = sum(gram_terms) / len(gram_terms)
    total = (args.dino_loss_weight * dino + args.ibot_loss_weight * ibot +
             args.koleo_loss_weight * koleo + gram_weight * gram)
    # Fixed metric keys also keep distributed collective order identical when
    # a rank has no masked patches or an optional objective is disabled.
    metrics = {'dino_loss': dino.detach(), 'koleo_loss': koleo.detach(),
               'ibot_loss': ibot.detach(), 'gram_loss': gram.detach(),
               'gram_weight': dino.new_tensor(gram_weight)}
    return total, metrics


def save_checkpoint(
    path: Path,
    epoch: int,
    student: DINOModel,
    teacher: DINOModel,
    criterion: DINOLoss,
    ibot_loss_fn: iBOTPatchLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'checkpoint_format_version': 2,
        'stage': args.stage,
        'model_name': f'HemaMorph {args.architecture}',
        "epoch": epoch,
        "student": student.state_dict(),
        "teacher": teacher.state_dict(),
        "criterion": criterion.state_dict(),
        "ibot_loss": ibot_loss_fn.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "args": dict(vars(args)),
    }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_training_configuration(
    output_dir: Path,
    configuration: dict,
    *,
    start_epoch: int,
) -> Path:
    """Write run metadata without replacing the original config on resume."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original = output_dir / 'training_config.json'
    if start_epoch > 0 and original.exists():
        timestamp = time.strftime('%Y%m%dT%H%M%S')
        path = output_dir / (
            f'resume_config_epoch_{start_epoch:04d}_{timestamp}_{time.time_ns()}.json'
        )
        mode = 'x'
    else:
        path = original
        mode = 'w'
    with path.open(mode, encoding='utf-8') as stream:
        json.dump(configuration, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    return path


def load_resume(
    path: str,
    student: DINOModel,
    teacher: DINOModel,
    criterion: DINOLoss,
    ibot_loss_fn: iBOTPatchLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    args: argparse.Namespace,
) -> int:
    if not path:
        return 0
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    validate_resume_protocol(checkpoint, args)
    required_state = (
        'epoch', 'student', 'teacher', 'criterion', 'ibot_loss', 'optimizer', 'scaler'
    )
    missing_state = [name for name in required_state if name not in checkpoint]
    if missing_state:
        raise ValueError(
            'Resume checkpoint is missing training state: ' + ', '.join(missing_state) + '.'
        )
    student.load_state_dict(checkpoint["student"], strict=True)
    teacher.load_state_dict(checkpoint["teacher"], strict=True)
    criterion.load_state_dict(checkpoint["criterion"], strict=True)
    ibot_loss_fn.load_state_dict(checkpoint["ibot_loss"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint["scaler"])
    return int(checkpoint["epoch"]) + 1


def main(args=None, *, manifest_reader=read_manifest_paths, dataset_cls=ImagePathDataset,
         augmentation_cls=TwoGlobalBloodCellAugmentation, loader_factory=DataLoader) -> None:
    if args is None:
        args = parse_args()
    validate_training_args(args)

    device, rank, local_rank, world_size = init_distributed()
    resolve_batch_size(args, world_size)
    seed_everything(args.seed, rank)
    output_dir = Path(args.output_dir)
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Using device={device}, world_size={world_size}")
        print(f'HemaMorph stage={args.stage}, architecture={args.architecture}, '
              f'global_batch={args.effective_global_batch_size}, per_process_batch={args.batch_size}')
        if args.effective_global_batch_size != args.global_batch_size:
            print(f'Explicit batch override: configured global target {args.global_batch_size}; '
                  f'actual global batch and LR use {args.effective_global_batch_size}.')

    paths = manifest_reader(
        args.manifest,
        image_path_column=args.image_path_column,
        keep_only_existing=not args.no_filter_existing,
    )
    transform_kwargs = {'output_patch_size': args.patch_size} if args.stage == 2 else {}
    transform = augmentation_cls(
        image_size=args.image_size,
        global_crop_scale=(args.global_crop_min_scale, 1.0),
        **transform_kwargs,
    )
    dataset = dataset_cls(
        paths,
        transform=transform,
        skip_missing=args.skip_missing,
        max_read_retries=args.max_read_retries,
        root=args.data_root or Path(args.manifest).resolve().parent,
    )
    # Stage 2 owns its resolution-grouped distributed batch sampler.
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.seed) if world_size > 1 and args.stage == 1 else None
    worker_generator = torch.Generator()
    loader = loader_factory(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        drop_last=True,
        persistent_workers=False,
        generator=worker_generator,
    )
    if is_main_process(rank):
        print(f"Training with {len(dataset)} images, {len(loader)} steps/epoch, no local crops.")
    if len(loader) == 0:
        raise ValueError(
            f"DataLoader has 0 steps. Reduce --batch_size below dataset size ({len(dataset)}) "
            "or disable drop_last in the script."
        )
    steps_per_epoch = len(loader)
    record_runtime_protocol(
        args,
        dataset_images=len(dataset),
        steps_per_epoch=steps_per_epoch,
        world_size=world_size,
    )

    backbone = load_backbone(
        source=args.backbone_source,
        dinov3_repo=args.dinov3_repo,
        model_name=args.model_name,
        pretrained_weights=args.pretrained_weights,
        image_size=args.image_size,
        timm_model=args.timm_model,
        transformers_model=args.transformers_model,
    ).to(device)
    spatial_stride = infer_spatial_stride(backbone)
    if spatial_stride is not None and args.patch_size != spatial_stride:
        raise ValueError(f'--patch_size={args.patch_size} differs from backbone spatial stride {spatial_stride}.')
    feature_dim = infer_feature_dim(backbone, args.image_size, device)
    head_kwargs = dict(hidden_dim=args.head_hidden_dim, bottleneck_dim=args.head_bottleneck_dim,
                       nlayers=args.head_layers)
    ibot_head = (
        DINOProjectionHead(feature_dim, out_dim=args.ibot_out_dim, **head_kwargs)
        if args.ibot_loss_weight > 0
        else None
    )
    student = DINOModel(
        backbone,
        DINOProjectionHead(feature_dim, out_dim=args.out_dim, **head_kwargs),
        ibot_head=ibot_head,
    ).to(device).train()
    if args.stage1_checkpoint:
        args.stage1_initialization = initialize_from_stage1(
            student, args.stage1_checkpoint, component=args.init_checkpoint_component)
        if is_main_process(rank):
            print(f'Initialized Stage 2 from Stage 1 {args.init_checkpoint_component}: {args.stage1_checkpoint}')

    model_without_ddp = student
    if world_size > 1:
        use_static_graph = (not args.no_static_graph) and world_size > 1
        student = DistributedDataParallel(
            student,
            device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=not use_static_graph,
            static_graph=use_static_graph,
        )
    # Build the teacher after DDP construction so all ranks clone the same
    # rank-0-broadcast student weights.
    teacher = clone_dino_model(model_without_ddp).to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    criterion = DINOLoss(
        out_dim=args.out_dim,
        epochs=args.epochs,
        teacher_temp=args.teacher_temp,
        warmup_teacher_temp=args.warmup_teacher_temp,
        warmup_teacher_temp_epochs=args.warmup_teacher_temp_epochs,
        student_temp=args.student_temp,
    ).to(device)
    koleo_loss_fn = (
        KoLeoLossDistributed(topk=args.koleo_topk).to(device)
        if args.koleo_distributed
        else KoLeoLoss().to(device)
    )
    ibot_loss_fn = iBOTPatchLoss(
        patch_out_dim=args.ibot_out_dim,
        student_temp=args.student_temp,
    ).to(device)
    gram_loss_fn = GramLoss(
        remove_neg=(args.gram_remove_negative and not args.gram_remove_only_teacher_neg),
        remove_only_teacher_neg=args.gram_remove_only_teacher_neg,
    ).to(device)

    optimizer = torch.optim.AdamW(parameter_groups(model_without_ddp, args.weight_decay), lr=args.lr, betas=(0.9, 0.999))
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    start_epoch = load_resume(
        args.resume,
        model_without_ddp,
        teacher,
        criterion,
        ibot_loss_fn,
        optimizer,
        scaler,
        device,
        args,
    )

    metrics_file = None
    metrics_writer = None
    metric_columns = [
        "epoch",
        "step",
        "iteration",
        "loss",
        "dino_loss",
        "koleo_loss",
        "ibot_loss",
        "gram_loss",
        "gram_weight",
        "lr",
        "weight_decay",
        "momentum",
    ]
    if is_main_process(rank):
        metrics_path = output_dir / "metrics.csv"
        metrics_mode = "a" if start_epoch > 0 else "w"
        should_write_header = metrics_mode == "w" or not metrics_path.exists() or metrics_path.stat().st_size == 0
        metrics_file = metrics_path.open(metrics_mode, newline="", encoding="utf-8")
        metrics_writer = csv.DictWriter(metrics_file, fieldnames=metric_columns)
        if should_write_header:
            metrics_writer.writeheader()
            metrics_file.flush()

    scaled_lr = args.scaled_peak_lr
    lr_schedule = cosine_scheduler(
        scaled_lr,
        args.min_lr,
        args.epochs,
        steps_per_epoch,
        warmup_epochs=args.warmup_epochs,
        warmup_start=0.0,
    )
    wd_schedule = cosine_scheduler(args.weight_decay, args.weight_decay_end, args.epochs, steps_per_epoch)
    momentum_schedule = cosine_scheduler(
        args.teacher_momentum,
        args.teacher_momentum_end,
        args.epochs,
        steps_per_epoch,
    )
    gram_peak_weight = resolve_gram_peak_weight(args)
    gram_weight_schedule = build_gram_weight_schedule(
        peak_weight=gram_peak_weight,
        final_weight=args.gram_final_weight,
        start_epoch=args.gram_start_epoch,
        warmup_epochs=args.gram_warmup_epochs,
        decay_start_epoch=args.gram_decay_start_epoch,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
    )
    if is_main_process(rank):
        from training.hemamorph.rgb_stats import rgb_mean_std_for_normalize_stage
        mean, std = rgb_mean_std_for_normalize_stage(f'stage{args.stage}')
        configuration = {**vars(args), 'world_size': world_size, 'dataset_images': len(dataset),
                         'steps_per_epoch': steps_per_epoch, 'scaled_peak_lr': scaled_lr,
                         'normalization_mean': mean, 'normalization_std': std,
                         'torch_version': str(torch.__version__), 'device': str(device),
                         'amp_active': amp_enabled, 'schedule_updates': 'per optimizer iteration',
                         'resume_sampling': 'epoch-indexed seeds; worker processes recreated each epoch'}
        write_training_configuration(output_dir, configuration, start_epoch=start_epoch)
    if is_main_process(rank) and gram_peak_weight > 0:
        decay_start_epoch = args.gram_decay_start_epoch if args.gram_decay_start_epoch >= 0 else int(0.8 * args.epochs)
        print(
            "Gram schedule: "
            f"0 until epoch {args.gram_start_epoch}, "
            f"cosine warmup to {gram_peak_weight} over {args.gram_warmup_epochs} epochs, "
            f"plateau until epoch {decay_start_epoch}, "
            f"cosine decay to {args.gram_final_weight}."
        )

    profile_steps = int(os.environ.get("PROFILE_STEPS", "0"))
    # Optional: insert a few ``torch.cuda.synchronize()`` points inside each
    # step. Off by default; only useful as a fallback if a future code path
    # introduces another asymmetric NCCL collective and DDP starts hanging
    # again. Set BLOOD_DDP_PER_STEP_SYNC=1 to enable.
    per_step_sync = (
        device.type == "cuda"
        and os.environ.get("BLOOD_DDP_PER_STEP_SYNC", "0") == "1"
    )
    for epoch in range(start_epoch, args.epochs):
        # Resuming at an epoch boundary reproduces sampler, crop and mask seeds;
        # persistent workers would otherwise keep inaccessible RNG history.
        epoch_seed = args.seed + epoch * 100003
        seed_everything(epoch_seed, rank)
        worker_generator.manual_seed(epoch_seed + rank)
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(loader.batch_sampler, 'set_epoch'):
            loader.batch_sampler.set_epoch(epoch)
        epoch_start = time.time()
        step_start = epoch_start
        for step, views in enumerate(loader):
            iteration = epoch * steps_per_epoch + step
            do_profile = profile_steps > 0 and step < profile_steps and rank == 0 and device.type == 'cuda'
            if do_profile:
                torch.cuda.synchronize()
                _t = {"start": time.time()}
            for group_index, param_group in enumerate(optimizer.param_groups):
                param_group["lr"] = lr_schedule[iteration]
                if group_index == 0:
                    param_group["weight_decay"] = wd_schedule[iteration]

            views = [view.to(device, non_blocking=True) for view in views]
            optimizer.zero_grad(set_to_none=True)
            gram_weight = gram_weight_schedule[iteration]
            needs_patch_logits = args.ibot_loss_weight > 0
            needs_patch_masks = needs_patch_logits or (gram_weight > 0 and args.gram_tokens != "all")
            patch_masks = None
            student_views = views
            student_masks = None
            if needs_patch_masks:
                _, _, height, width = views[0].shape
                if height % args.patch_size != 0 or width % args.patch_size != 0:
                    raise ValueError(
                        f"Image size {(height, width)} must be divisible by --patch_size={args.patch_size}."
                    )
                num_patches = (height // args.patch_size) * (width // args.patch_size)
                patch_masks = make_patch_masks(
                    num_views=len(views),
                    batch_size=views[0].shape[0],
                    num_patches=num_patches,
                    ratio_min=args.ibot_mask_ratio_min,
                    ratio_max=args.ibot_mask_ratio_max,
                    sample_probability=args.ibot_mask_sample_prob,
                    device=device,
                )
                if needs_patch_logits:
                    if backbone_supports_token_masks(model_without_ddp.backbone):
                        student_masks = patch_masks
                    else:
                        student_views = apply_patch_pixel_masks(views, patch_masks, patch_size=args.patch_size)

            if do_profile:
                torch.cuda.synchronize(); _t["after_data"] = time.time()
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                student_output = student(
                    student_views,
                    return_patch_logits=needs_patch_logits,
                    masks=student_masks,
                )
                if per_step_sync:
                    torch.cuda.synchronize()
                if do_profile:
                    torch.cuda.synchronize(); _t["after_student_fwd"] = time.time()
                with torch.no_grad():
                    teacher_output = teacher(views, return_patch_logits=needs_patch_logits)
                if per_step_sync:
                    torch.cuda.synchronize()
                if do_profile:
                    torch.cuda.synchronize(); _t["after_teacher_fwd"] = time.time()

                loss, loss_terms = compute_ssl_objective(
                    student_output, teacher_output, patch_masks, criterion,
                    ibot_loss_fn, koleo_loss_fn, gram_loss_fn, args, epoch, gram_weight)

            require_globally_finite_loss(loss)

            if do_profile:
                torch.cuda.synchronize(); _t["after_loss"] = time.time()
            scaler.scale(loss).backward()
            if per_step_sync:
                torch.cuda.synchronize()
            if do_profile:
                torch.cuda.synchronize(); _t["after_backward"] = time.time()
            if epoch < args.freeze_last_layer_epochs:
                freeze_last_layer(model_without_ddp)
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model_without_ddp.parameters(), args.clip_grad)
            optimizer_step_and_update_teacher(
                optimizer, scaler, model_without_ddp, teacher, momentum_schedule[iteration])
            if per_step_sync:
                torch.cuda.synchronize()
            if do_profile:
                torch.cuda.synchronize(); _t["after_optim"] = time.time()
            # Centers track teacher observations, as in DINOLoss, even when
            # AMP skips an optimizer step. All ranks issue this collective.
            if args.ibot_loss_weight > 0:
                ibot_loss_fn.update_center([output["patch_logits"].detach() for output in teacher_output])
            if per_step_sync:
                torch.cuda.synchronize()
            if do_profile:
                torch.cuda.synchronize(); _t["after_ema"] = time.time()
                names = ["after_data", "after_student_fwd", "after_teacher_fwd",
                         "after_loss", "after_backward", "after_optim", "after_ema"]
                prev = _t["start"]
                msg = [f"step={step}"]
                for n in names:
                    msg.append(f"{n.removeprefix('after_')}={(_t[n]-prev)*1000:.0f}ms")
                    prev = _t[n]
                msg.append(f"total={(_t['after_ema']-_t['start'])*1000:.0f}ms")
                print("[PROFILE] " + " ".join(msg), flush=True)

            should_log = step % args.log_freq == 0
            # NOTE: ``should_record_metrics`` MUST be the same on every rank,
            # otherwise the ``reduce_mean(...)`` calls below issue an
            # asymmetric number of ``dist.all_reduce`` collectives across
            # ranks and NCCL silently deadlocks (this manifests as the run
            # appearing to make zero progress while every GPU sits at "100%
            # utilization"). Decide the flag rank-uniformly here, then
            # restrict the actual file write below to the main process.
            should_record_metrics = step % args.log_freq == 0
            if should_log or should_record_metrics:
                loss_value = reduce_mean(loss).item()
                reduced_terms = {name: reduce_mean(value).item() for name, value in loss_terms.items()}
            else:
                loss_value = None
                reduced_terms = {}
            step_time = time.time() - step_start
            step_start = time.time()
            if should_record_metrics and metrics_writer is not None:
                metrics_writer.writerow(
                    {
                        "epoch": epoch,
                        "step": step,
                        "iteration": iteration,
                        "loss": loss_value,
                        "dino_loss": reduced_terms.get("dino_loss", float("nan")),
                        "koleo_loss": reduced_terms.get("koleo_loss", float("nan")),
                        "ibot_loss": reduced_terms.get("ibot_loss", float("nan")),
                        "gram_loss": reduced_terms.get("gram_loss", float("nan")),
                        "gram_weight": reduced_terms.get("gram_weight", float("nan")),
                        "lr": lr_schedule[iteration],
                        "weight_decay": wd_schedule[iteration],
                        "momentum": momentum_schedule[iteration],
                    }
                )
                if should_log and metrics_file is not None:
                    metrics_file.flush()
            if is_main_process(rank) and should_log:
                details = " ".join(f"{name}={value:.4f}" for name, value in reduced_terms.items())
                print(
                    f"epoch={epoch:03d} step={step:05d}/{steps_per_epoch} "
                    f"loss={loss_value:.4f} lr={lr_schedule[iteration]:.6g} "
                    f"wd={wd_schedule[iteration]:.4f} m={momentum_schedule[iteration]:.6f} "
                    f"step_time={step_time:.2f}s {details}"
                )

        if is_main_process(rank):
            elapsed = time.time() - epoch_start
            save_checkpoint(
                output_dir / "checkpoint_last.pth",
                epoch,
                model_without_ddp,
                teacher,
                criterion,
                ibot_loss_fn,
                optimizer,
                scaler,
                args,
            )
            if (epoch + 1) % args.save_freq == 0 or epoch + 1 == args.epochs:
                save_checkpoint(
                    output_dir / f"checkpoint_epoch_{epoch + 1:04d}.pth",
                    epoch,
                    model_without_ddp,
                    teacher,
                    criterion,
                    ibot_loss_fn,
                    optimizer,
                    scaler,
                    args,
                )
            if metrics_file is not None:
                metrics_file.flush()
            print(f"Finished epoch {epoch} in {elapsed / 60:.1f} min")
        synchronize_after_checkpoint()

    if metrics_file is not None:
        metrics_file.close()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
