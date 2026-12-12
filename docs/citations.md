# Citations and attribution

This page lists the upstream models, datasets and third-party components that SCM uses,
with their licenses and citations. Third-party license texts and notices are in
[`licenses/`](../licenses/THIRD_PARTY_NOTICES.md).

## Citing SCM

If you use SCM in your work, please cite it using [CITATION.cff](../CITATION.cff).

## Built with DINOv3

The opt-in `dinov3-vits16` encoder uses DINOv3 ViT-S/16 weights from Meta AI, redistributed
by the timm project as [`timm/vit_small_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m).
Those weights are licensed under the [DINOv3 License](../licenses/DINOv3-LICENSE.md), not
Apache-2.0.

## Encoders

SCM does not bundle encoder weights. `scm encoders pull` downloads ONNX exports from the
Hugging Face Hub; each export repository carries a model card, a license file and the upstream
citation.

| SCM encoder | Upstream model | License | ONNX export |
| --- | --- | --- | --- |
| `dinov2-small` | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small) (Meta AI) | Apache-2.0 | [nathanb1/scm-dinov2-small-onnx](https://huggingface.co/nathanb1/scm-dinov2-small-onnx) |
| `dinov2-small-reg` | [facebook/dinov2-with-registers-small](https://huggingface.co/facebook/dinov2-with-registers-small) (Meta AI) | Apache-2.0 | [nathanb1/scm-dinov2-small-reg-onnx](https://huggingface.co/nathanb1/scm-dinov2-small-reg-onnx) |
| `dinov2-base` | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) (Meta AI) | Apache-2.0 | [nathanb1/scm-dinov2-base-onnx](https://huggingface.co/nathanb1/scm-dinov2-base-onnx) |
| `dinov3-vits16` (opt-in) | [timm/vit_small_patch16_dinov3.lvd1689m](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) (Meta AI, timm) | DINOv3 License | [nathanb1/scm-dinov3-vits16-onnx](https://huggingface.co/nathanb1/scm-dinov3-vits16-onnx) |
| `siglip2-base` | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) (Google) | Apache-2.0 | [nathanb1/scm-siglip2-base-onnx](https://huggingface.co/nathanb1/scm-siglip2-base-onnx) |
| `minilm-l6` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (sentence-transformers) | Apache-2.0 | [nathanb1/scm-minilm-l6-onnx](https://huggingface.co/nathanb1/scm-minilm-l6-onnx) |
| `e5-small-v2` | [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2) (Microsoft) | MIT | [nathanb1/scm-e5-small-v2-onnx](https://huggingface.co/nathanb1/scm-e5-small-v2-onnx) |
| `clap-htsat` (audio, not in `scm embed` yet) | [laion/clap-htsat-unfused](https://huggingface.co/laion/clap-htsat-unfused) (LAION) | Apache-2.0 | [nathanb1/scm-clap-htsat-onnx](https://huggingface.co/nathanb1/scm-clap-htsat-onnx) |

A legacy DINOv2-small export, pinned by the dinov2-small golden-set manifest, is at
[nathanb1/scm-onnx](https://huggingface.co/nathanb1/scm-onnx) (Apache-2.0).

### Encoder citations

```bibtex
@article{oquab2024dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timoth\'ee and Moutakanni, Th\'eo and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and Assran, Mahmoud and Ballas, Nicolas and Galuba, Wojciech and Howes, Russell and Huang, Po-Yao and Li, Shang-Wen and Misra, Ishan and Rabbat, Michael and Sharma, Vasu and Synnaeve, Gabriel and Xu, Hu and Jegou, Herv\'e and Mairal, Julien and Labatut, Patrick and Joulin, Armand and Bojanowski, Piotr},
  journal={Transactions on Machine Learning Research},
  year={2024},
  url={https://arxiv.org/abs/2304.07193}
}

@article{simeoni2025dinov3,
  title={DINOv3},
  author={Sim\'eoni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and Oquab, Maxime and Jose, Cijo and Khalidov, Vasil and Szafraniec, Marc and Yi, Seungeun and Ramamonjisoa, Micha\"el and Massa, Francisco and Haziza, Daniel and Wehrstedt, Luca and Wang, Jianyuan and Darcet, Timoth\'ee and Moutakanni, Th\'eo and Sentana, Leonel and Roberts, Claire and Vedaldi, Andrea and Tolan, Jamie and Brandt, John and Couprie, Camille and Mairal, Julien and J\'egou, Herv\'e and Labatut, Patrick and Bojanowski, Piotr},
  journal={arXiv preprint arXiv:2508.10104},
  year={2025}
}

@article{tschannen2025siglip2,
  title={SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features},
  author={Tschannen, Michael and Gritsenko, Alexey and Wang, Xiao and Naeem, Muhammad Ferjad and Alabdulmohsin, Ibrahim and Parthasarathy, Nikhil and Evans, Talfan and Beyer, Lucas and Xia, Ye and Mustafa, Basil and H\'enaff, Olivier and Harmsen, Jeremiah and Steiner, Andreas and Zhai, Xiaohua},
  journal={arXiv preprint arXiv:2502.14786},
  year={2025}
}

@inproceedings{reimers2019sentencebert,
  title={Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks},
  author={Reimers, Nils and Gurevych, Iryna},
  booktitle={Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing},
  year={2019},
  url={https://arxiv.org/abs/1908.10084}
}

@inproceedings{wang2020minilm,
  title={MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers},
  author={Wang, Wenhui and Wei, Furu and Dong, Li and Bao, Hangbo and Yang, Nan and Zhou, Ming},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020},
  url={https://arxiv.org/abs/2002.10957}
}

@article{wang2022e5,
  title={Text Embeddings by Weakly-Supervised Contrastive Pre-training},
  author={Wang, Liang and Yang, Nan and Huang, Xiaolong and Jiao, Binxing and Yang, Linjun and Jiang, Daxin and Majumder, Rangan and Wei, Furu},
  journal={arXiv preprint arXiv:2212.03533},
  year={2022}
}

@article{wu2022clap,
  title={Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  author={Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Nezhurina, Marianna and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  journal={arXiv preprint arXiv:2211.06687},
  year={2022}
}
```

## Datasets

- **Golden encoder fixtures.** The dinov2-small golden subset in
  [tests/golden/encoders/dinov2-small](../tests/golden/encoders/dinov2-small/ATTRIBUTION.md) and the
  [nathanb1/scm-golden-sets](https://huggingface.co/datasets/nathanb1/scm-golden-sets) dataset on the
  Hugging Face Hub contain only synthetic images, dedicated to the public domain under CC0 1.0.
- **Digits test fixture.** [`crates/scm-models/tests/linear_svm_train/digits.u8`](../crates/scm-models/tests/linear_svm_train/ATTRIBUTION.md)
  is the scikit-learn digits dataset, from the UCI *Optical Recognition of Handwritten Digits*
  dataset (Alpaydin & Kaynak, 1998, CC BY 4.0).
- **Segmentation preview.** [docs/segmentation.md](segmentation.md) and the images in
  [docs/assets/segmentation/](assets/segmentation) use The Oxford-IIIT Pet Dataset
  (O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, *Cats and Dogs*, IEEE CVPR 2012),
  licensed CC BY-SA 4.0; the image copyright remains with the original owners. The preview
  images are derived from it and carry the same license.
- **Benchmark datasets.** Each benchmark config under [`benchmarks/configs/`](../benchmarks/configs)
  records the dataset license (`dataset.license`, `license_class`) and the paper that reports
  the reference number. The policy is in [benchmarks/README.md](../benchmarks/README.md).
  The Oxford-IIIT Pets attribution (CC BY-SA 4.0) is in
  [docs/results/g6_baseline.md](results/g6_baseline.md).

## Third-party software

| Component | Used as | License | Notice |
| --- | --- | --- | --- |
| ONNX Runtime 1.22.0 | Statically linked into the `scm` binary via `ort`/`ort-sys` | MIT | [licenses/onnxruntime/](../licenses/onnxruntime) |
| Apache Arrow `parquet` crate 59.3.3 | Parquet I/O | Apache-2.0 | [licenses/parquet-NOTICE.txt](../licenses/parquet-NOTICE.txt) |

## Prior work by the author

SCM builds on earlier work by Nathan Burg, including
[clean-img-classification-dataset](https://github.com/nathanBurg/clean-img-classification-dataset).
