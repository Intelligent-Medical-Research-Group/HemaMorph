# ZhongNan-HR

2,466 multi-cell images from 487 patients, with 27,587 COCO polygon instances in 49 categories. Public patient IDs: `P5001`–`P5487`. Original train/test annotation membership is retained.

`masks/` contains 2,462 single-channel semantic PNG masks paired by filename with `images/`: **0 = background, 1 = nucleus, 2 = cytoplasm**. Masks preserve the original image dimensions. The following four images have no semantic mask: `P5256_6.jpg`, `P5396_3.jpg`, `P5404_8.jpg`, `P5406_7.jpg`. All 2,466 original images and the existing COCO annotations are retained.

Source and attribution: Qingbin Wang, Jun Yang, Lüda Chen and Fuling Zhou, Department of Hematology, Zhongnan Hospital of Wuhan University. Collection citation: [HemaMorph](../../README.md#attribution).

License: [CC BY 4.0](LICENSE.txt). Patient identifiers and image paths have been renamed for this release.
