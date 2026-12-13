# Sources and terms

Flash is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): **non-commercial use only, with attribution**. It was built from the following works, whose own terms also apply to users of this model. This list is a good-faith summary, not legal advice.

| Source | Used for | Terms (as published by the authors) |
|---|---|---|
| [MAE](https://github.com/facebookresearch/mae) ViT-B weights | initialisation of the encoder | CC BY-NC 4.0 |
| [COCO-WholeBody](https://github.com/jin-s13/COCO-WholeBody) annotations | training, calibration, test | research and non-commercial use only; annotations CC BY-NC 4.0; images are Flickr photos under their own terms |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) | training images, person boxes | see the dataset page |
| [GPA](https://wangzheallen.github.io/GPA) | training (8 trunk points) | see the dataset page |
| [Sapiens2](https://github.com/facebookresearch/sapiens2) 5B pose model | teacher labels (feet and some body points) | [Sapiens2 License](https://github.com/facebookresearch/sapiens2/blob/main/LICENSE.md) |
| [MeTRAbs](https://github.com/isarandi/metrabs) | teacher labels (trunk points) | models for non-commercial purposes only |
| [ViTPose](https://github.com/ViTAE-Transformer/ViTPose), [DWPose](https://github.com/IDEA-Research/DWPose), [RTMW / MMPose](https://github.com/open-mmlab/mmpose) | teacher labels | code under Apache-2.0 |

No teacher weights, dataset images or dataset annotations are included in this repository.

The Sapiens2 License forbids, among others, surveillance, biometric processing, inferring health information without the required rights and consents, and unlicensed medical practice. Part of Flash's training labels came from Sapiens2, so please respect these limits when using Flash.
