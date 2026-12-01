# HemaMorph 数据集

此目录仅保存数据集说明、许可证和汇总索引。图像、标注和图像级索引由 Google Drive 和百度网盘单独发布，各数据卡描述的是外部网盘中的数据包。[下载入口](../README_zh-CN.md#下载)。

WBCBench 测试集标签不随 GitHub 仓库或 Google Drive / 百度网盘数据包发布，需在 [Hugging Face](https://huggingface.co/datasets/Xin-Tian/wbcbench2026) 自行申请。

SegPC 使用验证集计算指标；测试集只有原图，没有 mask，数据整理时未在公开网络来源中找到测试集 mask 标签。

| 目录 | 内容 |
|---|---|
| `classification/` | 细胞图像、类别标签及来源元数据 |
| `object_detection/` | 图像和目标框标注 |
| `segmentation/` | 图像和分割标注 |
| `unlabeled/` | 无任务标签的原始图像 |
| `pretraining_crops/` | 按来源保存的已有细胞裁剪图像 |

各数据集的 README 保留简要内容、来源署名和许可证。图像保存在对应数据集目录中。WBCBench 测试标签不包含在内，需向[提供方](https://huggingface.co/datasets/Xin-Tian/wbcbench2026)自行申请。

许可证见 [LICENSE.md](LICENSE.md)。ZhongNan、ZhongNan-HR 和 ZhongNan-Unlabeled 采用 CC BY 4.0；第三方数据分别遵循原提供方的许可条款，完整许可证文本予以保留。

署名：Qingbin Wang、Jun Yang、Lüda Chen、Fuling Zhou，武汉大学中南医院血液内科。文献：*HemaMorph: A Million-Scale Self-Supervised Foundation Model for Hematological Cell Images*。第三方来源署名见各数据集 README。

`inventory.json` 为网盘数据包的汇总索引；完整文件清单随 Google Drive 和百度网盘数据包提供。
