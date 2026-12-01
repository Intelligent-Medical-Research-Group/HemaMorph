# HemaMorph 使用说明

本仓库提供 HemaMorph ViT-B 与 HemaMorph ConvNeXt-B 的两阶段自监督训练代码、公开权重离线加载接口和论文配置启动脚本。源码范围仅为自监督训练；论文中的完整分类、目标检测、语义分割和实例分割下游流水线不在本仓库内。

## 下载

数据集同时发布在 **Google Drive** 和 **百度网盘**，模型权重同时发布在 **Hugging Face**、**Google Drive** 和 **百度网盘**，下载链接及提取码如下。

| 内容 | Hugging Face | Google Drive | 百度网盘链接 | 提取码 | 仓库内文件 |
|---|---|---|---|---|---|
| HemaMorph-Datasets 数据集 | — | [下载数据集](https://drive.google.com/drive/folders/1ILC-6KEQJp5d7hQKM-LhBxfe9AGnszgK) | [下载数据集](https://pan.baidu.com/s/1eIDwmb3j3U5UGoUbN4YO1A) | `6mpn` | [说明及许可证](datasets/README_zh-CN.md) |
| HemaMorph-Weights 权重 | [HemaMorph/Weights](https://huggingface.co/yangxiaowai/HemaMorph) | [下载权重](https://drive.google.com/drive/folders/1SNGGWY4u_zA5jQg_GGcQYQM4C7a8SN7F) | [下载权重](https://pan.baidu.com/s/1u8Lv2EQ3QA75csbKp2DPCw) | `nfpx` | [权重索引及许可证](weights/README.md) |

从 Hugging Face 下载权重到与本仓库同级的 `../HemaMorph-Weights` 目录：

```bash
hf download yangxiaowai/HemaMorph --local-dir ../HemaMorph-Weights
```

## 仓库结构

`training/` 集中存放两个阶段的自监督代码及启动脚本，内部包含 `scripts/`、`hemamorph/`、`hemamorph_stage2/` 和 `configs/`；`datasets/` 保存简要数据说明、许可证和汇总索引；`weights/` 保存权重说明、许可证、索引和校验清单。实际图像、标注、内部划分表和权重文件不提交 Git。

## 数据集说明

- **WBCBench：** 测试集标签不随本仓库或 Google Drive / 百度网盘数据包发布。申请链接：[https://huggingface.co/datasets/Xin-Tian/wbcbench2026](https://huggingface.co/datasets/Xin-Tian/wbcbench2026)。图像包含在单独的数据包中，测试标签需向提供方自行申请。
- **SegPC：** 使用**验证集计算指标**。测试集只有原图，没有 mask；数据整理时未在公开网络来源中找到测试集 mask 标签。

## 安装

论文环境为 Ubuntu 24.04 LTS、Python 3.10.20、PyTorch 2.11.0+cu130、torchvision 0.26.0+cu130、Transformers 5.7.0 和 8 张 NVIDIA GeForce RTX 5090：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

## 下载包布局

代码、权重和数据分别发布为 `HemaMorph`、`HemaMorph-Weights`、`HemaMorph-Datasets`。将下载后的权重目录放在代码仓库同级即可直接使用相对路径。四个 SSL teacher 权重位于 `ssl/stage1` 与 `ssl/stage2`，两个监督权重位于 `supervised`。监督权重输出 86 个 logits，并随文件保存有序 `class_names`；不能把它们称为统一的 14 类模型。

## 离线加载特征模型

```python
from training.hemamorph.inference import load_feature_extractor
from training.hemamorph.models import extract_cls_features

model, metadata = load_feature_extractor(
    "../HemaMorph-Weights/ssl/stage2/HemaMorph-ViT-B16-Stage2-SSL.pth"
)
features = extract_cls_features(model, pixel_values)
```

公开 SSL 文件内含完整 backbone 配置以及 teacher 的完整模型状态（backbone、DINO 头和 iBOT 头）；`load_feature_extractor` 只严格提取并加载 backbone，且不下载通用 DINOv3。输入图像应按 `metadata["preprocess"]` 记录的参数处理。

## 数据清单

Stage 1 默认读取 `data/stage1.csv`，必需列为 `image_path`。Stage 2 默认读取 `data/stage2.csv`，还需提供 `width,height` 或 `resolution`，可选 `dataset` 来源列。相对路径以清单所在目录为基准，也可设置 `DATA_ROOT`。程序不会自动重建论文真实清单，也不会要求本地图像数与论文总数完全相同。

## 启动训练

Stage 1 需要用户按 DINOv3 上游条款自行取得对应的 LVD-1689M 初始模型：

```bash
MANIFEST=data/stage1.csv \
DINOV3_WEIGHTS=/path/to/dinov3-vitb16-pretrain-lvd1689m \
bash training/configs/pretrain_stage1_vitb16.sh
```

Stage 2 可用同一个公开 Stage 1 teacher 文件完成离线 backbone 构造和阶段初始化：

```bash
STAGE1=../HemaMorph-Weights/ssl/stage1/HemaMorph-ViT-B16-Stage1-SSL.pth
MANIFEST=data/stage2.csv \
DINOV3_WEIGHTS="$STAGE1" \
STAGE1_CHECKPOINT="$STAGE1" \
bash training/configs/pretrain_stage2_vitb16.sh
```

ConvNeXt-B 分别使用 `training/configs/pretrain_stage1.sh convnext_base` 和 `training/configs/pretrain_stage2.sh convnext_base`。脚本默认 8 进程；Stage 1 全局 batch 为 768/512，Stage 2 为 128/96。`BATCH_SIZE` 是明确的单进程覆盖，会改变实际全局 batch 和缩放后的学习率。

公开 Stage 1 文件仅含 teacher，因此只能使用默认 teacher 迁移。`INIT_CHECKPOINT_COMPONENT=student` 只适用于用户自己保存且确实含 student 状态的完整训练 checkpoint。继续中断的 Stage 2 时改用 `RESUME=/path/to/checkpoint_last.pth`，不得与 `STAGE1_CHECKPOINT` 同时设置。

训练启动参数见 [training/configs](training/configs)。代码许可、权重上游条款和数据许可边界见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。引用信息见 [CITATION.cff](CITATION.cff)。
