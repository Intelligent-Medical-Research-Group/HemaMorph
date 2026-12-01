# HemaMorph weights

This directory contains the weight license, checkpoint index and SHA-256 checksum list. Binary checkpoints are distributed separately on Hugging Face ([HemaMorph/Weights](https://huggingface.co/yangxiaowai/HemaMorph)), Google Drive ([HemaMorph-Weights](https://drive.google.com/drive/folders/1SNGGWY4u_zA5jQg_GGcQYQM4C7a8SN7F)), and Baidu Netdisk. [Download entry](../README.md#downloads).

The external package contains four Stage 1/Stage 2 SSL checkpoints and two supervised 86-logit classifiers:

| File | Stage | Architecture |
|---|---:|---|
| `ssl/stage1/HemaMorph-ViT-B16-Stage1-SSL.pth` | 1 | vitb16 |
| `ssl/stage1/HemaMorph-ConvNeXt-B-Stage1-SSL.pth` | 1 | convnext_base |
| `ssl/stage2/HemaMorph-ViT-B16-Stage2-SSL.pth` | 2 | vitb16 |
| `ssl/stage2/HemaMorph-ConvNeXt-B-Stage2-SSL.pth` | 2 | convnext_base |
| `supervised/HemaMorph-ViT-B16-Stage1-Supervised-86Class.pth` | 1 | vitb16 |
| `supervised/HemaMorph-ConvNeXt-B-Stage1-Supervised-86Class.pth` | 1 | convnext_base |

`checkpoint_index.json` and `SHA256SUMS` match the Hugging Face repository (`hf download yangxiaowai/HemaMorph --local-dir ../HemaMorph-Weights`), the Google Drive [`HemaMorph-Weights`](https://drive.google.com/drive/folders/1SNGGWY4u_zA5jQg_GGcQYQM4C7a8SN7F) folder, and the Baidu Netdisk `HemaMorph-Weights` package; they do not refer to binaries tracked in this GitHub repository. The source README examples use that package next to this repository.

The SSL checkpoints contain the complete teacher state and support the existing offline feature loader. The supervised classifiers have 86 output classes.

License: [DINOv3 model and weight terms](LICENSE.md). The repository's MIT source-code license does not relicense these checkpoints. Attribution: [HemaMorph](../CITATION.cff).
