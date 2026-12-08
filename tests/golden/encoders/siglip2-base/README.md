# SigLIP2 Base G3 goldens

The five CC0 PNG inputs come from the [DINOv2 subset](../dinov2-small/README.md).
The manifest records their relative paths and SHA-256 digests. The small bilinear preprocessing fixtures exercise JPEGs separately using the
existing JPEG decoder tolerance.

The builder supplies the pinned SigLIP vision tower to SCM's
`TransformersEncoder` as a local model. The adapter runs SCM preprocessing
and stores each unnormalized `pooler` embedding as float32 safetensors.
Each `*.pixels.png` losslessly encodes the post-resize, post-crop RGB bytes.
Applying `(byte / 255.0 - 0.5) / 0.5` in float32 and arranging the channels
in NCHW recovers the Python `pixel_values` exactly.

The local manifest records the single pooling configuration and the PNG
representation.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.
