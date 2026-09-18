"""Paper-specified RGB normalization for the two HemaMorph SSL stages.

These values are part of the published training protocol.  Training must not
silently change them based on the presence of a local JSON file.
"""
from __future__ import annotations

from typing import Final, Literal

IMAGENET_MEAN: Final = (0.485, 0.456, 0.406)
IMAGENET_STD: Final = (0.229, 0.224, 0.225)

STAGE1_RGB_MEAN: Final = (0.7587, 0.6191, 0.7414)
STAGE1_RGB_STD: Final = (0.2235, 0.2817, 0.1422)
STAGE2_RGB_MEAN: Final = (0.8407, 0.7196, 0.7967)
STAGE2_RGB_STD: Final = (0.1810, 0.2488, 0.1522)

NormalizeStage = Literal["stage1", "stage2"]


def load_stage1_rgb_mean_std() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return STAGE1_RGB_MEAN, STAGE1_RGB_STD


def load_stage2_rgb_mean_std() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    return STAGE2_RGB_MEAN, STAGE2_RGB_STD


def rgb_mean_std_for_normalize_stage(stage: NormalizeStage) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if stage == "stage2":
        return load_stage2_rgb_mean_std()
    return load_stage1_rgb_mean_std()

# Classification default (matches stage1 backbone unless user passes --normalize_stage stage2).
BLOOD_RGB_MEAN, BLOOD_RGB_STD = STAGE1_RGB_MEAN, STAGE1_RGB_STD
