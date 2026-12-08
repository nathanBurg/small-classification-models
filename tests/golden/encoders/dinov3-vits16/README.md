# DINOv3 ViT-S/16 G3 goldens

The five CC0 PNG inputs come from the [DINOv2 subset](../dinov2-small/README.md).
The reference is the pinned timm DINOv3 model itself (DINOv3 License,
`dinov3-license`), run in eval mode under `torch.no_grad()` on SCM's Python
`preprocess_images` output. Its identity head returns a 384-dimensional
embedding. With `global_pool="token"`, `forward_head(..., pre_logits=True)`
selects the CLS token after the final norm.

Each pixel PNG stores the cropped RGB bytes losslessly. Scaling by 255 and
applying the registry's ImageNet mean and standard deviation recovers the
Python `pixel_values`. Each safetensors file contains one float32 `pooler`
vector. The local manifest follows the SigLIP2 G3 format. The shared
DINOv2 sidecar schema describes the published, multi-pooling golden set.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.
