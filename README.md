# HemaMorph

HemaMorph is a two-stage self-supervised foundation model for hematological cell images. This repository contains the self-supervised learning (SSL) implementation for **HemaMorph ViT-B** and **HemaMorph ConvNeXt-B**, offline loaders for released checkpoints, and launch configurations aligned with the manuscript *HemaMorph: A Million-Scale Self-Supervised Foundation Model for Hematological Cell Images*.

The repository covers SSL pretraining and checkpoint loading.

## Downloads

Datasets are available on **Google Drive** and **Baidu Netdisk**, and binary checkpoints are available on **Hugging Face**, **Google Drive**, and **Baidu Netdisk**:

| Package | Hugging Face | Google Drive | Baidu Netdisk | Extraction code | Repository files |
|---|---|---|---|---|---|
| HemaMorph-Datasets | — | [Download datasets](https://drive.google.com/drive/folders/1ILC-6KEQJp5d7hQKM-LhBxfe9AGnszgK) | [Download datasets](https://pan.baidu.com/s/1eIDwmb3j3U5UGoUbN4YO1A) | `6mpn` | [Descriptions and licenses](datasets/README.md) |
| HemaMorph-Weights | [HemaMorph/Weights](https://huggingface.co/yangxiaowai/HemaMorph) | [Download weights](https://drive.google.com/drive/folders/1SNGGWY4u_zA5jQg_GGcQYQM4C7a8SN7F) | [Download weights](https://pan.baidu.com/s/1u8Lv2EQ3QA75csbKp2DPCw) | `nfpx` | [Checkpoint index and license](weights/README.md) |

The dataset package contains classification images and labels, object-detection images and bounding-box annotations, segmentation images and annotations, unlabeled images, and pretraining cell crops grouped by source. WBCBench test labels are not included and must be requested from the provider.

The weight package contains four SSL checkpoints for the ViT-B16 and ConvNeXt-B architectures at Stages 1 and 2, plus two Stage 1 supervised 86-class classifiers, one for each architecture. The SSL checkpoints include the full teacher model state.

Download the weights from Hugging Face into `../HemaMorph-Weights` so the relative paths below work directly:

```bash
hf download yangxiaowai/HemaMorph --local-dir ../HemaMorph-Weights
```

## Repository layout

```text
HemaMorph/
├── training/
│   ├── scripts/           # Stage 1 training entry point
│   ├── hemamorph/         # Stage 1, shared models and checkpoint loaders
│   ├── hemamorph_stage2/  # Stage 2 implementation
│   └── configs/           # Launch scripts for both stages
├── datasets/              # Dataset descriptions, licenses and inventory
├── weights/               # Weight description, license, index and checksums
└── README.md
```

## Dataset notes

- **WBCBench:** test labels are not included in this repository or the external Google Drive / Baidu Netdisk packages. Request access directly at [Xin-Tian/wbcbench2026 on Hugging Face](https://huggingface.co/datasets/Xin-Tian/wbcbench2026). Images are included in the separate dataset package; test labels must be obtained from the provider.
- **SegPC:** metrics in this work are calculated on the validation set. The test set contains only original images and no mask labels; no publicly available test masks were found during dataset preparation.

## Installation

The manuscript reports Ubuntu 24.04 LTS, Python 3.10.20, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, Transformers 5.7.0, and eight NVIDIA GeForce RTX 5090 GPUs. Create an environment inside the repository:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

The CUDA command follows the [official PyTorch previous-versions instructions](https://pytorch.org/get-started/previous-versions/). Use a PyTorch build appropriate for the local operating system and accelerator when CUDA 13.0 is unavailable. The model interface is based on the [Transformers DINOv3 implementation](https://huggingface.co/docs/transformers/model_doc/dinov3).

## Load released weights offline

Released SSL files contain the full Hugging Face backbone configuration and the complete teacher model state: the backbone plus DINO and iBOT projection heads. `load_feature_extractor` strictly selects and loads the backbone, without downloading generic DINOv3 weights:

```python
import torch
from training.hemamorph.inference import load_feature_extractor
from training.hemamorph.models import extract_cls_features

device = "cuda" if torch.cuda.is_available() else "cpu"
model, metadata = load_feature_extractor(
    "../HemaMorph-Weights/ssl/stage2/HemaMorph-ViT-B16-Stage2-SSL.pth",
    device=device,
)

# pixel_values must follow metadata["preprocess"].
pixel_values = torch.randn(1, 3, 256, 256, device=device)
with torch.inference_mode():
    features = extract_cls_features(model, pixel_values)
print(features.shape, metadata)
```

Load a released supervised model with its ordered 86 labels:

```python
import torch
from training.hemamorph.inference import load_classifier

model, class_names, metadata = load_classifier(
    "../HemaMorph-Weights/supervised/HemaMorph-ViT-B16-Stage1-Supervised-86Class.pth",
    device="cpu",
)
pixel_values = torch.randn(1, 3, 256, 256)
with torch.inference_mode():
    logits = model(pixel_values)
assert logits.shape[-1] == len(class_names) == 86
```

The random tensors above demonstrate the API only. Real images must be converted and normalized exactly as recorded in each checkpoint's `preprocess` metadata.

## Prepare manifests

Stage 1 defaults to `data/stage1.csv` with one required English column:

```csv
image_path
images/cell_000001.png
images/cell_000002.png
```

Stage 2 defaults to `data/stage2.csv`. It requires `image_path` and either `width` plus `height`, or one `resolution` value. `dataset` is optional provenance metadata:

```csv
image_path,width,height,dataset
images/field_000001.png,2040,1536,ZhongNan-HR
images/field_000002.png,2560,1920,ZhongNan-Unlabeled
```

Relative image paths resolve from the manifest directory. Set `DATA_ROOT=/absolute/image/root` to override that base. The code uses the manifest supplied by the user and does not reconstruct the manuscript corpus or force local image counts to equal paper totals.

## Stage 1 pretraining

Stage 1 must start from the matching generic DINOv3 LVD-1689M model. Obtain it under the upstream terms from the [official DINOv3 repository](https://github.com/facebookresearch/dinov3) or its official Hugging Face release, and point `DINOV3_WEIGHTS` to the local model directory:

```bash
MANIFEST=data/stage1.csv \
DINOV3_WEIGHTS=/path/to/dinov3-vitb16-pretrain-lvd1689m \
bash training/configs/pretrain_stage1_vitb16.sh
```

For ConvNeXt-B:

```bash
MANIFEST=data/stage1.csv \
DINOV3_WEIGHTS=/path/to/dinov3-convnext-base-pretrain-lvd1689m \
bash training/configs/pretrain_stage1.sh convnext_base
```

The launchers default to eight processes and the paper global batches: 768/512 for ViT-B/ConvNeXt-B in Stage 1. Set `NPROC_PER_NODE` for another world size. `BATCH_SIZE` is an explicit per-process override that changes the effective global batch and scaled learning rate.

## Stage 2 pretraining

A released Stage 1 SSL teacher file can supply both the offline backbone configuration and the full Stage 1 initialization:

```bash
STAGE1=../HemaMorph-Weights/ssl/stage1/HemaMorph-ViT-B16-Stage1-SSL.pth
MANIFEST=data/stage2.csv \
DINOV3_WEIGHTS="$STAGE1" \
STAGE1_CHECKPOINT="$STAGE1" \
bash training/configs/pretrain_stage2_vitb16.sh
```

For ConvNeXt-B, use its Stage 1 file and launcher architecture:

```bash
STAGE1=../HemaMorph-Weights/ssl/stage1/HemaMorph-ConvNeXt-B-Stage1-SSL.pth
MANIFEST=data/stage2.csv \
DINOV3_WEIGHTS="$STAGE1" \
STAGE1_CHECKPOINT="$STAGE1" \
bash training/configs/pretrain_stage2.sh convnext_base
```

The public Stage 1 release files contain only the teacher component, so they support the default `teacher` transfer. `INIT_CHECKPOINT_COMPONENT=student` is valid only with a user's own complete training checkpoint that actually contains a student state. Stage 2 starts a fresh optimizer and schedule. To continue an interrupted Stage 2 run instead, omit `STAGE1_CHECKPOINT` and set `RESUME=/path/to/checkpoint_last.pth`. The launcher rejects supplying both.

The launchers default to 30 epochs and paper global batches 128/96 for ViT-B/ConvNeXt-B in Stage 2. Images are grouped into same-resolution batches and aligned to the backbone grid. Launch settings are defined in [training/configs](training/configs).

## Checkpoint integrity

Training checkpoints record the stage, architecture, resolved configuration, manifest SHA-256, optimizer/scaler state, and sampling protocol. Resume validates this metadata and rejects an unknown legacy stage or a mismatched experiment. Stage 1 checkpoints explicitly marked `stage=1` can initialize a custom Stage 2 experiment even when they do not represent the completed 100-epoch manuscript run. Checkpoints are written atomically at epoch boundaries.

## Citation

Please cite the manuscript metadata in [CITATION.cff](CITATION.cff) and report the exact architecture, stage, checkpoint filename, and component used. The supplied manuscript does not state a paper DOI, journal, publication year, or final publication status; none is invented here. A DOI associated with a separate data record is not a paper DOI.

## Licenses

The HemaMorph source code is released under the [MIT License](LICENSE). Checkpoints remain subject to the license and terms for the upstream DINOv3 model and weights. Datasets are distributed under their own licenses; HemaMorph-owned `ZhongNan`, `ZhongNan-HR`, and `ZhongNan-Unlabeled` material is released under CC BY 4.0 by author authorization for this release. See [dataset licenses](datasets/LICENSE.md), [weight terms](weights/LICENSE.md), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
