# HemaMorph Datasets

This repository directory contains dataset descriptions, licenses and a summary inventory. Images, annotations and image-level indices are distributed separately on Google Drive and Baidu Netdisk; dataset cards describe that external package. [Download entry](../README.md#downloads).

WBCBench test labels are excluded from GitHub, Google Drive, and Baidu Netdisk. [Request access on Hugging Face](https://huggingface.co/datasets/Xin-Tian/wbcbench2026).

SegPC metrics use the validation set. Its test set contains original images only; public test masks were not found during dataset preparation.

| Directory | Contents |
|---|---|
| `classification/` | Cell images, labels and source metadata |
| `object_detection/` | Images and bounding-box annotations |
| `segmentation/` | Images and segmentation annotations |
| `unlabeled/` | Images without task labels |
| `pretraining_crops/` | Existing derived cell crops, grouped by source |

Dataset READMEs contain a brief description, source attribution and license. Images are stored in the corresponding dataset directories. WBCBench test labels are excluded; request them from [the provider](https://huggingface.co/datasets/Xin-Tian/wbcbench2026).

## License

[LICENSE.md](LICENSE.md) lists the applicable terms. Complete license texts and original upstream license files are retained. ZhongNan, ZhongNan-HR and ZhongNan-Unlabeled are licensed under CC BY 4.0. Third-party datasets retain their respective provider terms.

## Attribution

Qingbin Wang, Jun Yang, Lüda Chen and Fuling Zhou, Department of Hematology, Zhongnan Hospital of Wuhan University. *HemaMorph: A Million-Scale Self-Supervised Foundation Model for Hematological Cell Images*. Third-party source credits are recorded in each dataset README.

`inventory.json` describes the external dataset package. Its full file manifest is included in the Google Drive and Baidu Netdisk packages.
