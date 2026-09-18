from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterable, Sequence

import pandas as pd
from PIL import Image, ImageFile

from training.hemamorph.rgb_stats import STAGE1_RGB_MEAN, STAGE1_RGB_STD

try:
    from torch.utils.data import Dataset
except ModuleNotFoundError:  # Allows Excel/CSV path extraction before installing torch.
    Dataset = object


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_PATH_CANDIDATES = (
    "图像路径",
    "图片路径",
    "image_path",
    "img_path",
    "filepath",
    "file_path",
    "path",
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class ExcelReadStats:
    workbook: Path
    summary_sheets: tuple[str, ...]
    data_sheets: int
    skipped_sheets: tuple[str, ...]
    rows: int


def normalize_column_name(column: object) -> str:
    return str(column).strip()


def find_image_path_column(
    frame: pd.DataFrame,
    preferred: str | None = "图像路径",
) -> str:
    """Find the image path column while tolerating common naming variants."""
    normalized = {normalize_column_name(col): col for col in frame.columns}
    if preferred and preferred in normalized:
        return normalized[preferred]

    lowered = {name.lower(): original for name, original in normalized.items()}
    for candidate in IMAGE_PATH_CANDIDATES:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]

    for name, original in normalized.items():
        lowered_name = name.lower()
        if ("路径" in name and ("图" in name or "image" in lowered_name)) or "image_path" in lowered_name:
            return original

    raise KeyError(
        "未找到图像路径列；请通过 --image_path_column 指定。"
        f" 当前列名: {list(map(str, frame.columns))}"
    )


def valid_image_path(value: object) -> bool:
    if pd.isna(value):
        return False
    path = Path(str(value).strip())
    return not path.name.startswith("._") and path.suffix.lower() in IMAGE_EXTENSIONS


def read_manifest_paths(
    manifest: str | Path,
    image_path_column: str = "图像路径",
    exists_column: str | None = "路径存在",
    keep_only_existing: bool = True,
) -> list[str]:
    """Read image paths from a CSV/TXT/XLSX manifest."""
    manifest = Path(manifest)
    if manifest.suffix.lower() in {".txt", ".list"}:
        paths = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines()]
        return clean_paths(path for path in paths if path and not path.startswith("#"))

    if manifest.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        paths, _ = read_paths_from_excels(
            [manifest],
            image_path_column=image_path_column,
            keep_only_existing=keep_only_existing,
        )
        return paths

    frame = pd.read_csv(manifest)
    column = find_image_path_column(frame, image_path_column)
    if keep_only_existing and exists_column and exists_column in frame.columns:
        mask = frame[exists_column].astype(str).str.lower().isin({"true", "1", "yes", "y"})
        frame = frame[mask]
    return clean_paths(frame[column])


def clean_paths(values: Iterable[object]) -> list[str]:
    seen: set[str] = set()
    paths: list[str] = []
    for value in values:
        if not valid_image_path(value):
            continue
        path = str(value).strip()
        if path in seen:
            continue
        seen.add(path)
        paths.append(path)
    return paths


def discover_excel_files(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    suffixes = {".xlsx", ".xlsm", ".xls"}
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in suffixes and not path.name.startswith("~$"))


def read_paths_from_excels(
    excel_files: Sequence[str | Path],
    image_path_column: str = "图像路径",
    summary_sheet_name: str = "summary",
    keep_only_existing: bool = False,
    exists_column: str | None = "路径存在",
    skip_sheets_without_path_column: bool = True,
) -> tuple[list[str], list[ExcelReadStats]]:
    """Read image paths from all non-summary sheets in one or more workbooks."""
    all_paths: list[str] = []
    stats: list[ExcelReadStats] = []

    for workbook in map(Path, excel_files):
        excel = pd.ExcelFile(workbook)
        summary_sheets = tuple(
            sheet for sheet in excel.sheet_names if sheet.strip().lower() == summary_sheet_name.lower()
        )
        data_sheets = 0
        workbook_rows = 0
        skipped_sheets: list[str] = []

        for sheet in excel.sheet_names:
            if sheet.strip().lower() == summary_sheet_name.lower():
                continue
            frame = pd.read_excel(excel, sheet_name=sheet)
            if frame.empty:
                continue
            try:
                column = find_image_path_column(frame, image_path_column)
            except KeyError:
                if not skip_sheets_without_path_column:
                    raise
                skipped_sheets.append(sheet)
                continue
            if keep_only_existing and exists_column and exists_column in frame.columns:
                mask = frame[exists_column].astype(str).str.lower().isin({"true", "1", "yes", "y"})
                frame = frame[mask]
            paths = clean_paths(frame[column])
            all_paths.extend(paths)
            workbook_rows += len(paths)
            data_sheets += 1

        stats.append(
            ExcelReadStats(
                workbook=workbook,
                summary_sheets=summary_sheets,
                data_sheets=data_sheets,
                skipped_sheets=tuple(skipped_sheets),
                rows=workbook_rows,
            )
        )

    return clean_paths(all_paths), stats


class ImagePathDataset(Dataset):
    """Unlabeled image dataset that returns two augmented global views."""

    def __init__(
        self,
        paths: Sequence[str],
        transform,
        root: str | Path | None = None,
        skip_missing: bool = False,
        max_read_retries: int = 10,
    ) -> None:
        self.root = Path(root) if root else None
        self.transform = transform
        self.max_read_retries = max_read_retries
        if skip_missing:
            self.paths = [path for path in paths if self._resolve(path).exists()]
        else:
            self.paths = list(paths)
        if not self.paths:
            raise ValueError("图像路径列表为空，无法开始预训练。")

    def _resolve(self, path: str) -> Path:
        image_path = Path(path)
        if image_path.is_absolute() or self.root is None:
            return image_path
        return self.root / image_path

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        last_error: Exception | None = None
        for retry in range(self.max_read_retries + 1):
            path = self._resolve(self.paths[(index + retry) % len(self.paths)])
            try:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                return self.transform(image)
            except Exception as error:
                last_error = error
                index = random.randrange(len(self.paths))
        raise RuntimeError(f"连续读取图像失败，最后失败路径: {path}") from last_error


class GaussianBlur:
    def __init__(self, p: float, radius: tuple[float, float] = (0.1, 2.0)) -> None:
        from torchvision import transforms

        self.transform = transforms.GaussianBlur(kernel_size=23, sigma=radius)
        self.p = p

    def __call__(self, image):
        if random.random() < self.p:
            return self.transform(image)
        return image


class TwoGlobalBloodCellAugmentation:
    """HemaMorph two-global-view augmentation for blood and marrow cells.

    Orientation is not semantically fixed for single-cell crops, while stain and
    scanner variability are common. The policy keeps morphology intact, avoids
    local crops, and limits color perturbation so granules/nuclear staining stay
    useful for hematology downstream tasks.
    """

    def __init__(
        self,
        image_size: int = 256,
        global_crop_scale: tuple[float, float] = (0.60, 1.0),
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
    ) -> None:
        from torchvision import transforms

        if mean is None:
            mean = STAGE1_RGB_MEAN
        if std is None:
            std = STAGE1_RGB_STD
        normalize = transforms.Normalize(mean=mean, std=std)
        geometric = [
            transforms.RandomResizedCrop(
                image_size,
                scale=global_crop_scale,
                ratio=(0.9, 1.1),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.RandomRotation(180, interpolation=transforms.InterpolationMode.BICUBIC)],
                p=0.35,
            ),
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=0,
                        translate=(0.05, 0.05),
                        scale=(0.9, 1.1),
                        shear=(-4, 4, -4, 4),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                    )
                ],
                p=0.35,
            ),
        ]
        color = [
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.3, hue=0.08)],
                p=0.8,
            ),
            transforms.RandomAutocontrast(p=0.2),
            transforms.RandomGrayscale(p=0.1),
        ]
        tensor_tail = [transforms.ToTensor(), normalize]

        self.global_view_1 = transforms.Compose([*geometric, *color, GaussianBlur(p=0.25), *tensor_tail])
        self.global_view_2 = transforms.Compose([*geometric, *color, GaussianBlur(p=0.10), *tensor_tail])

    def __call__(self, image):
        return self.global_view_1(image), self.global_view_2(image)
