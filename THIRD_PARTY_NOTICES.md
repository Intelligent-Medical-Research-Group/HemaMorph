# Third-party notices

The MIT license in `LICENSE` applies to the HemaMorph source code in this repository. It does not relicense pretrained weights, datasets, dependencies, or third-party source code.

## DINOv3

HemaMorph Stage 1 starts from DINOv3 weights pretrained on LVD-1689M. HemaMorph model checkpoints remain subject to the license and terms applicable to the upstream DINOv3 model and weights. Obtain the upstream materials and current license from the [official DINOv3 repository](https://github.com/facebookresearch/dinov3). The MIT license for this repository does not replace those terms.

## Software dependencies

PyTorch, torchvision, Transformers, timm, pandas, openpyxl, Pillow, NumPy, and their transitive dependencies are separate projects distributed under their own licenses. They are installed by the user and are not relicensed by this repository. Consult each installed package and upstream project for its notices and license text.

## Datasets

Third-party datasets retain the licenses, access conditions, citation requirements, and redistribution limits set by their original providers. A dataset name, source citation, download pointer, or manifest entry in a HemaMorph release does not grant permission to redistribute the underlying files.

The newly authorized HemaMorph release of `ZhongNan`, `ZhongNan-HR`, and `ZhongNan-Unlabeled` is provided under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). That grant applies only to the HemaMorph-owned material identified as such in the dataset package; it does not extend to third-party datasets.

The supplied manuscript did not specify licenses for the paper, code, model checkpoints, or source datasets. The repository MIT license, the author-authorized CC BY 4.0 data release, and the upstream terms described above are the release terms selected after that manuscript was prepared.

Repository copies of the applicable terms are in [datasets/LICENSE.md](datasets/LICENSE.md) and [weights/LICENSE.md](weights/LICENSE.md). WBCBench test-label access is available through the [provider application page](https://huggingface.co/datasets/Xin-Tian/wbcbench2026); its test labels are not redistributed here or in the external Google Drive and Baidu Netdisk packages.
