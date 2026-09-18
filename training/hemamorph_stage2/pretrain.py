#!/usr/bin/env python3
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

import torch.distributed as dist
from torch.utils.data import DataLoader as TorchDataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.hemamorph_stage2.data import (
    DynamicResolutionTwoGlobalBloodCellAugmentation,
    ResolutionGroupedBatchSampler,
    Stage2ImagePathDataset,
    describe_resolution_groups,
    read_stage2_manifest_paths,
)
from training.scripts import pretrain_stage1 as base_pretrain


def parse_args(argv=None):
    """Parse the stage-2 profile without mutating user-provided options."""
    return base_pretrain.parse_args(argv, stage=2)


def _distributed_position() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def stage2_dataloader(dataset, *args, seed: int = 42, **kwargs):
    batch_size = int(kwargs.pop("batch_size"))
    shuffle = bool(kwargs.pop("shuffle", True))
    sampler = kwargs.pop("sampler", None)
    requested_drop_last = bool(kwargs.pop("drop_last", True))

    if not hasattr(dataset, "resolution_keys"):
        return TorchDataLoader(
            dataset,
            *args,
            batch_size=batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            drop_last=requested_drop_last,
            **kwargs,
        )

    rank, world_size = _distributed_position()
    batch_sampler = ResolutionGroupedBatchSampler(
        dataset.resolution_keys,
        batch_size=batch_size,
        shuffle=shuffle,
        # Keep small resolution groups such as TCIA 2560x1920 instead of
        # dropping them when the per-rank batch size is larger than the group.
        drop_last=False,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )
    if rank == 0:
        groups = describe_resolution_groups(dataset.resolution_keys)
        print(f"Stage2 resolution groups: {groups}")
        print(f"Stage2 grouped batches per rank: {len(batch_sampler)}")
    return TorchDataLoader(dataset, *args, batch_sampler=batch_sampler, **kwargs)


def main(argv=None) -> None:
    args = parse_args(argv)
    base_pretrain.main(
        args,
        manifest_reader=read_stage2_manifest_paths,
        dataset_cls=Stage2ImagePathDataset,
        augmentation_cls=partial(
            DynamicResolutionTwoGlobalBloodCellAugmentation,
            output_patch_size=args.patch_size,
        ),
        loader_factory=partial(stage2_dataloader, seed=args.seed),
    )


if __name__ == "__main__":
    main()
