use std::path::Path;

use ndarray::Array2;
use scm_core::{EncoderSpec, Modality, PreprocessConfig, Result};

use super::{LoadedEncoder, invalid, ort_err, read_session};
use crate::{
    audio::load_wav,
    mel::{MelConfig, clap_batch},
};

const INPUT: &str = "input_features";
const OUTPUT: &str = "audio_embeds";

pub(super) fn load(spec: &EncoderSpec, model_dir: &Path) -> Result<LoadedEncoder> {
    preprocess(spec)?;
    let required = spec
        .onnx
        .as_ref()
        .and_then(|onnx| onnx.outputs.as_ref())
        .filter(|names| names.iter().any(|name| name == OUTPUT))
        .ok_or_else(|| invalid("onnx.outputs must include audio_embeds"))?;
    let session = read_session(spec, model_dir)?;
    if session.inputs.len() != 1 || session.inputs[0].name != INPUT {
        return Err(invalid("CLAP ONNX requires one input named input_features"));
    }
    for name in required {
        if !session.outputs.iter().any(|output| output.name == *name) {
            return Err(invalid(format!("ONNX outputs missing {name}")));
        }
    }
    Ok(LoadedEncoder {
        spec: spec.clone(),
        tokenizer: None,
        session: Box::new(session),
    })
}

fn preprocess(spec: &EncoderSpec) -> Result<(MelConfig, bool)> {
    if spec.modality != Modality::Audio {
        return Err(invalid("embed_audio requires an audio encoder"));
    }
    match &spec.preprocess {
        Some(PreprocessConfig::Audio(config)) => {
            // As in Python, false accepts mono WAVs and rejects multichannel WAVs.
            Ok((MelConfig::try_from(config)?, config.mono.unwrap_or(true)))
        }
        _ => Err(invalid(format!(
            "encoder {} has no audio preprocess config",
            spec.name
        ))),
    }
}

impl LoadedEncoder {
    /// Embed 48 kHz mono waveforms as unnormalized CLAP audio projections.
    pub fn embed_audio(&mut self, waves: &[&[f32]]) -> Result<Array2<f32>> {
        let (config, _) = preprocess(&self.spec)?;
        let dim = self.dim();
        if waves.is_empty() {
            return Ok(Array2::zeros((0, dim)));
        }
        let features = clap_batch(waves, &config)?;
        let value = ort::value::TensorRef::from_array_view(features.view()).map_err(ort_err)?;
        let outputs = self
            .session
            .run(ort::inputs![INPUT => value])
            .map_err(ort_err)?;
        let value = outputs
            .get(OUTPUT)
            .ok_or_else(|| invalid(format!("ONNX outputs missing {OUTPUT}")))?;
        let (shape, data) = value.try_extract_tensor::<f32>().map_err(ort_err)?;
        if shape[..] != [waves.len() as i64, dim as i64] {
            return Err(invalid(format!(
                "encoder {} audio output shape {shape:?} != [{}, {dim}]",
                self.spec.name,
                waves.len()
            )));
        }
        Array2::from_shape_vec((waves.len(), dim), data.to_vec())
            .map_err(|err| invalid(err.to_string()))
    }

    /// Decode and resample WAV files, then return their unnormalized audio projections.
    pub fn embed_audio_files(&mut self, paths: &[impl AsRef<Path>]) -> Result<Array2<f32>> {
        let (config, mono) = preprocess(&self.spec)?;
        let waves = paths
            .iter()
            .map(|path| load_wav(path, mono, config.sample_rate, Some(config.max_seconds)))
            .collect::<Result<Vec<_>>>()?;
        self.embed_audio(&waves.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }
}
