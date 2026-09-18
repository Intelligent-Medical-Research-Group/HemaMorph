# SegPC

Bone-marrow microscopy images of multiple-myeloma plasma cells: 298 training, 200 validation and 277 test images. Original instance masks and existing merged semantic masks are retained; test ground truth is not supplied. Annotations cover selected cells of interest. Validation image `610.bmp` has a merged semantic mask but no individual `610_` instance masks in the supplied source.

**SegPC metrics in this work are calculated on the validation set. The test set contains original images only, without mask labels; no publicly available test masks were found during dataset preparation.**

SegPC 使用验证集计算指标；测试集仅提供原图，没有 mask。数据整理时未在公开网络来源中找到测试集 mask 标签。

Source and attribution: SBILab, *SegPC-2021 dataset*, [Kaggle](https://www.kaggle.com/datasets/sbilab/segpc2021dataset), [IEEE DataPort DOI](https://doi.org/10.21227/7np1-2q42), [original challenge](https://segpc-2021.grand-challenge.org/).

Provider preprocessing includes stain-colour normalization. Required preprocessing citation: [Medical Image Analysis, DOI 10.1016/j.media.2020.101788](https://doi.org/10.1016/j.media.2020.101788).

License: [CC BY-NC-SA 4.0](../../LICENSES/SegPC-CC-BY-NC-SA-4.0.txt); attribution, non-commercial and ShareAlike terms apply.
