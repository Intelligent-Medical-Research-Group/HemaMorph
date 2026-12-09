from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterable, Iterator, Sequence

import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import Dataset, Sampler

from training.hemamorph.data import GaussianBlur, find_image_path_column, valid_image_path
from training.hemamorph.rgb_stats import STAGE2_RGB_MEAN, STAGE2_RGB_STD


ImageFile.LOAD_TRUNCATED_IMAGES = True

RESOLUTION_COLUMNS = (
    ("宽度", "高度"),
    ("width", "height"),
    ("image_width", "image_height"),
)

RESOLUTION_VALUE_COLUMNS = ("分辨率", "resolution", "image_resolution")
DATASET_COLUMNS = ("来源数据集", "dataset", "source_dataset")


@dataclass(frozen=True)
class Stage2ImageRecord:
    path: str
    resolution: str
    dataset: str = ""


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _parse_resolution_key(resolution: str) -> tuple[int, int]:
    width, height = str(resolution).lower().replace(" ", "").split("x", maxsplit=1)
    return int(width), int(height)


def _nearest_multiple(value: int, multiple: int) -> int:
    if multiple <= 0:
        raise ValueError("multiple must be positive.")
    lower = (value // multiple) * multiple
    upper = lower if lower == value else lower + multiple
    if lower <= 0:
        return upper
    # Tie-break upward to avoid losing detail when both aligned sizes are equally close.
    return upper if (value - lower) >= (upper - value) else lower


def align_size_to_patch_grid(width: int, height: int, patch_size: int = 16) -> tuple[int, int]:
    """Return the nearest width/height that can be split into patch_size x patch_size patches."""
    return _nearest_multiple(width, patch_size), _nearest_multiple(height, patch_size)


def align_resolution_key_to_patch_grid(resolution: str, patch_size: int = 16) -> str:
    width, height = _parse_resolution_key(resolution)
    aligned_width, aligned_height = align_size_to_patch_grid(width, height, patch_size)
    return f"{aligned_width}x{aligned_height}"


def _resolution_from_row(row: pd.Series) -> str:
    normalized = {str(column).strip().lower(): column for column in row.index}
    for width_column, height_column in RESOLUTION_COLUMNS:
        width_key = width_column.lower()
        height_key = height_column.lower()
        if width_key in normalized and height_key in normalized:
            width = int(row[normalized[width_key]])
            height = int(row[normalized[height_key]])
            return f"{width}x{height}"
    for candidate in RESOLUTION_VALUE_COLUMNS:
        key = candidate.lower()
        if key in normalized and pd.notna(row[normalized[key]]):
            width, height = _parse_resolution_key(str(row[normalized[key]]))
            return f"{width}x{height}"
    raise KeyError(
        "stage2 manifest must contain width/height or resolution metadata "
        "(English or Chinese) for grouped batching."
    )


def _dataset_from_row(row: pd.Series) -> str:
    normalized = {str(column).strip().lower(): column for column in row.index}
    for candidate in DATASET_COLUMNS:
        key = candidate.lower()
        if key in normalized and pd.notna(row[normalized[key]]):
            return str(row[normalized[key]]).strip()
    return ""


def _read_manifest_frame(manifest: str | Path, image_path_column: str) -> pd.DataFrame:
    manifest = Path(manifest)
    suffix = manifest.suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        excel = pd.ExcelFile(manifest)
        sheet_name = "image_paths" if "image_paths" in excel.sheet_names else excel.sheet_names[-1]
        return pd.read_excel(excel, sheet_name=sheet_name)
    if suffix == ".csv":
        return pd.read_csv(manifest)
    raise ValueError(f"stage2 manifest must be CSV/XLSX with resolution metadata, got: {manifest}")


def read_stage2_manifest_paths(
    manifest: str | Path,
    image_path_column: str = "图像路径",
    exists_column: str | None = "路径存在",
    keep_only_existing: bool = True,
) -> list[Stage2ImageRecord]:
    """Read stage2 image records with original-resolution metadata."""
    frame = _read_manifest_frame(manifest, image_path_column)
    path_column = find_image_path_column(frame, image_path_column)
    if keep_only_existing and exists_column and exists_column in frame.columns:
        frame = frame[frame[exists_column].map(_truthy)]

    records: list[Stage2ImageRecord] = []
    seen: set[str] = set()
    for _, row in frame.iterrows():
        value = row[path_column]
        if not valid_image_path(value):
            continue
        image_path = str(value).strip()
        if image_path in seen:
            continue
        seen.add(image_path)
        dataset = _dataset_from_row(row)
        records.append(Stage2ImageRecord(path=image_path, resolution=_resolution_from_row(row), dataset=dataset))
    return records


class Stage2ImagePathDataset(Dataset):
    """Unlabeled image dataset that keeps original-resolution group labels."""

    def __init__(
        self,
        records: Sequence[str | Stage2ImageRecord],
        transform,
        root: str | Path | None = None,
        skip_missing: bool = False,
        max_read_retries: int = 10,
    ) -> None:
        self.root = Path(root) if root else None
        self.transform = transform
        self.max_read_retries = max_read_retries

        parsed_records = [self._coerce_record(record) for record in records]
        if skip_missing:
            parsed_records = [record for record in parsed_records if self._resolve(record.path).exists()]
        if not parsed_records:
            raise ValueError("stage2 图像路径列表为空，无法开始预训练。")
        self.records = parsed_records
        self.paths = [record.path for record in parsed_records]
        if hasattr(transform, "target_resolution_key"):
            self.resolution_keys = [transform.target_resolution_key(record.resolution) for record in parsed_records]
        else:
            self.resolution_keys = [record.resolution for record in parsed_records]
        grouped_indices: dict[str, list[int]] = defaultdict(list)
        for record_index, resolution_key in enumerate(self.resolution_keys):
            grouped_indices[resolution_key].append(record_index)
        self._grouped_indices = dict(grouped_indices)
        self._position_in_group = {
            record_index: position
            for group in self._grouped_indices.values()
            for position, record_index in enumerate(group)
        }

    def _coerce_record(self, record: str | Stage2ImageRecord) -> Stage2ImageRecord:
        if isinstance(record, Stage2ImageRecord):
            return record
        path = str(record).strip()
        with Image.open(self._resolve(path)) as image:
            width, height = image.size
        return Stage2ImageRecord(path=path, resolution=f"{width}x{height}")

    def _resolve(self, path: str) -> Path:
        image_path = Path(path)
        if image_path.is_absolute() or self.root is None:
            return image_path
        return self.root / image_path

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        last_error: Exception | None = None
        group = self._grouped_indices[self.resolution_keys[index]]
        start = self._position_in_group[index]
        for retry in range(self.max_read_retries + 1):
            record_index = group[(start + retry) % len(group)]
            record = self.records[record_index]
            path = self._resolve(record.path)
            try:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    image.load()
            except (OSError, SyntaxError) as error:
                last_error = error
                continue

            expected_size = _parse_resolution_key(record.resolution)
            if image.size != expected_size:
                raise ValueError(
                    f"stage2 metadata resolution {record.resolution} does not match "
                    f"actual {image.width}x{image.height} for {path}"
                )
            # Transform exceptions are code/configuration errors, not bad images.
            return self.transform(image)
        raise RuntimeError(f"连续读取 stage2 图像失败，最后失败路径: {path}") from last_error


class DynamicResolutionTwoGlobalBloodCellAugmentation:
    """Two grid-aligned global views using the paper's 60–100% crop policy.

    Stage 2 uses the same geometric transformation types as stage 1; this
    implementation also inherits its 60% lower crop-area bound.
    """

    def __init__(
        self,
        image_size: int = 256,
        global_crop_scale: tuple[float, float] = (0.60, 1.0),
        output_patch_size: int = 16,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> None:
        from torchvision import transforms

        if mean is None:
            mean = STAGE2_RGB_MEAN
        if std is None:
            std = STAGE2_RGB_STD
        self.output_patch_size = output_patch_size
        self.global_crop_scale = global_crop_scale
        self.crop_ratio = (0.9, 1.1)
        self.interpolation = transforms.InterpolationMode.BICUBIC
        self.normalize = transforms.Normalize(mean=mean, std=std)
        self.color_jitter = transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.3, hue=0.08)
        self.autocontrast = transforms.RandomAutocontrast(p=1.0)
        self.grayscale = transforms.RandomGrayscale(p=1.0)
        self.rotation = transforms.RandomRotation(180, interpolation=self.interpolation)
        self.affine = transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            shear=(-4, 4, -4, 4),
            interpolation=self.interpolation,
        )
        self.blur_1 = GaussianBlur(p=1.0)
        self.blur_2 = GaussianBlur(p=1.0)
        self.to_tensor = transforms.ToTensor()

    def target_size(self, width: int, height: int) -> tuple[int, int]:
        return align_size_to_patch_grid(width, height, self.output_patch_size)

    def target_resolution_key(self, resolution: str) -> str:
        return align_resolution_key_to_patch_grid(resolution, self.output_patch_size)

    def _view(self, image: Image.Image, blur: GaussianBlur) -> object:
        from torchvision.transforms import RandomResizedCrop
        from torchvision.transforms import functional as F

        width, height = image.size
        target_width, target_height = self.target_size(width, height)
        crop = RandomResizedCrop.get_params(image, scale=self.global_crop_scale, ratio=self.crop_ratio)
        view = F.resized_crop(
            image,
            *crop,
            size=(target_height, target_width),
            interpolation=self.interpolation,
            antialias=True,
        )
        if random.random() < 0.5:
            view = F.hflip(view)
        if random.random() < 0.5:
            view = F.vflip(view)
        if random.random() < 0.35:
            view = self.rotation(view)
        if random.random() < 0.35:
            view = self.affine(view)
        if random.random() < 0.8:
            view = self.color_jitter(view)
        if random.random() < 0.2:
            view = self.autocontrast(view)
        if random.random() < 0.1:
            view = self.grayscale(view)
        view = blur(view)
        return self.normalize(self.to_tensor(view))

    def __call__(self, image: Image.Image):
        return self._view(image, self.blur_1), self._view(image, self.blur_2)


class ResolutionGroupedBatchSampler(Sampler[list[int]]):
    """Build batches that never mix different original image resolutions."""

    def __init__(
        self,
        resolution_keys: Sequence[str],
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if world_size <= 0:
            raise ValueError("world_size must be positive.")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank must satisfy 0 <= rank < world_size, got rank={rank}, world_size={world_size}.")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

        groups: dict[str, list[int]] = defaultdict(list)
        for index, key in enumerate(resolution_keys):
            groups[str(key)].append(index)
        self.groups = dict(groups)
        self._length = len(self._build_batches(epoch=0))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self, *, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed + epoch)
        global_batch_size = self.batch_size * self.world_size
        global_batches: list[list[int]] = []
        for key in sorted(self.groups):
            indices = list(self.groups[key])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), global_batch_size):
                batch = indices[start : start + global_batch_size]
                if len(batch) < global_batch_size:
                    if self.drop_last:
                        continue
                    padding = global_batch_size - len(batch)
                    batch.extend(indices[offset % len(indices)] for offset in range(padding))
                global_batches.append(batch)
        if self.shuffle:
            rng.shuffle(global_batches)

        start = self.rank * self.batch_size
        stop = start + self.batch_size
        return [batch[start:stop] for batch in global_batches]

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._build_batches(epoch=self.epoch)

    def __len__(self) -> int:
        return self._length


def describe_resolution_groups(resolution_keys: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for key in resolution_keys:
        counts[str(key)] += 1
    return dict(sorted(counts.items()))
