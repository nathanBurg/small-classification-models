# CLAP HTSAT G5 goldens

The 8 kHz mono PCM16 WAVs are synthetic and dedicated to the public domain
under CC0. The short sine and seeded noise exercise resampling and repeatpad.
The 11-second chirp exercises the 10-second head crop.

Each safetensors file contains `input_features` (float32, `[1, 1, 1001, 64]`)
and `audio_embeds` (the unnormalized float32 projection, `[512]`).
The builder uses SCM's Python WAV and resampling helpers and the pinned
Hugging Face CLAP processor and model. The manifest records the checkpoint,
generator versions, and file digests.

An earlier Python implementation generated these fixtures. The committed fixtures are the source of truth.
