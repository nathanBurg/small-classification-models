# dinov2-small golden subset

Six synthetic images covering a raw size below 224, grayscale, RGBA, palette,
an extreme aspect ratio, and a JPEG larger than 256. `pixel_values` are about
602 KB each, so the subset stays under 5 MB. The full set (≥256 items) is not
in git.

Remote pins in `golden_manifest.json` record the files published on the Hugging Face Hub under nathanb1:

- dataset `nathanb1/scm-golden-sets`, path `dinov2-small/ed25f3a31f01`, revision `d0dd24577a5580fc4193d221fceda91c14218845`
- ONNX `nathanb1/scm-onnx`, path `dinov2-small.onnx`, revision `6f461f3b10a7d5b2706e1f1b37927329a66d35ea`, sha256 `240d9a8a3f21b91970ad7daffeb6883295cbcc8f5839eb82f37b89f408cfc937`

The content pin is each `files[].sha256` plus that dataset revision. There is
no archive pin. Host, thread count, and latency go to
`dinov2-small.host_measurements.json` beside `--out`, and that file is not
uploaded. The fp32 max-abs gate is 1e-4.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.

`HF_TOKEN` is read from the environment. The upload command creates a private repo
and prints the revision SHA to pin; making it public is a separate step.
