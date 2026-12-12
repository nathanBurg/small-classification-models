use std::path::Path;

use ndarray::{Array2, Array4};
use scm_core::{EncoderSpec, Error, Result};

use crate::registry::encoder_info;
use crate::{EncoderInfo, PatchGrid};

pub struct LoadedEncoder {
    spec: EncoderSpec,
}

impl std::fmt::Debug for LoadedEncoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoadedEncoder")
            .field("id", &self.spec.name)
            .finish()
    }
}

pub fn load_encoder(_spec: &EncoderSpec, _model_dir: &Path) -> Result<LoadedEncoder> {
    Err(unavailable())
}

impl LoadedEncoder {
    pub fn spec(&self) -> &EncoderSpec {
        &self.spec
    }

    pub fn info(&self) -> EncoderInfo {
        encoder_info(&self.spec)
    }

    pub fn dim(&self) -> usize {
        self.spec.dim as usize
    }

    pub fn embed_batch<S: AsRef<str>>(&mut self, _texts: &[S]) -> Result<Array2<f32>> {
        Err(unavailable())
    }

    /// Return the padded input IDs and attention mask used for text inference.
    pub fn token_ids<S: AsRef<str>>(&mut self, _texts: &[S]) -> Result<(Array2<i64>, Array2<i64>)> {
        Err(unavailable())
    }

    /// Embed a batch of encoded images.
    pub fn embed_images(&mut self, _images: &[&[u8]]) -> Result<Array2<f32>> {
        Err(unavailable())
    }

    /// Embed a batch of preprocessed float32 NCHW pixels.
    pub fn embed_pixels(&mut self, _pixels: &Array4<f32>) -> Result<Array2<f32>> {
        Err(unavailable())
    }

    /// Extract patch grids from a batch of encoded images.
    pub fn embed_image_grids(&mut self, _images: &[&[u8]]) -> Result<Vec<PatchGrid>> {
        Err(unavailable())
    }

    /// Extract patch grids from preprocessed float32 NCHW pixels.
    pub fn embed_pixel_grids(&mut self, _pixels: &Array4<f32>) -> Result<Vec<PatchGrid>> {
        Err(unavailable())
    }

    /// Embed a batch of 48 kHz mono waveforms.
    pub fn embed_audio(&mut self, _waves: &[&[f32]]) -> Result<Array2<f32>> {
        Err(unavailable())
    }

    /// Embed a batch of WAV files.
    pub fn embed_audio_files(&mut self, _paths: &[impl AsRef<Path>]) -> Result<Array2<f32>> {
        Err(unavailable())
    }
}

fn unavailable() -> Error {
    Error::NotImplemented(
        "ONNX Runtime encoders are not built on this target / without the `ort` feature".into(),
    )
}
