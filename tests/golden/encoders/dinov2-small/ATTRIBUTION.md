# Attribution

Every image in this golden subset is synthetic. The generator is
`scm.encoders.golden` (`image_plan` / `render_image`) with seed 0. There are
no third-party photos.

| Item | Licence | Author | Source |
| --- | --- | --- | --- |
| edge-tiny.png | CC0-1.0 | SCM synthetic generator | deterministic gradient, 32×48 RGB PNG |
| edge-gray.png | CC0-1.0 | SCM synthetic generator | deterministic checkerboard, 180×120 grayscale PNG |
| edge-rgba.png | CC0-1.0 | SCM synthetic generator | deterministic shapes, 64×96 RGBA PNG |
| edge-palette.png | CC0-1.0 | SCM synthetic generator | deterministic checkerboard, 100×300 palette PNG |
| edge-extreme.png | CC0-1.0 | SCM synthetic generator | deterministic gradient, 40×900 RGB PNG |
| edge-large.jpg | CC0-1.0 | SCM synthetic generator | seeded noise, 480×360 RGB JPEG |

The full set adds more synthetic PNG images under the same licence. No NC, ND,
or unknown-licence files are included.

Tensor parity against ONNX uses cosine ≥ 0.9999 and max-abs ≤ 1e-4
(fp32).
