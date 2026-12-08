use std::path::Path;

use ndarray::{Array2, Array4, ArrayView4, ArrayViewD, Axis};
use ort::{session::Session, value::ValueType};
use scm_core::{EncoderSpec, ImagePreprocess, Modality, Pooling, PreprocessConfig, Result};

use scm_embed::{PoolKind, pool};

use super::{LoadedEncoder, ort_err, read_session, register_count};
use crate::{image::preprocess_images, registry::invalid};

const HIDDEN: &str = "last_hidden_state";
const POOLER: &str = "pooler_output";
const LAST4: &str = "hidden_states_normed_last4";

pub(super) fn load(spec: &EncoderSpec, model_dir: &Path) -> Result<LoadedEncoder> {
    image_preprocess(spec)?;
    let registers = register_count(spec)?;
    last4_layers(spec)?;
    let session = read_session(spec, model_dir)?;
    require_outputs(spec, |name| {
        session.outputs.iter().any(|output| output.name == name)
    })?;
    if spec
        .extra
        .as_ref()
        .is_some_and(|extra| extra.contains_key("n_register_tokens"))
    {
        check_registers(spec, &session, registers)?;
    }
    Ok(LoadedEncoder {
        spec: spec.clone(),
        tokenizer: None,
        session: Box::new(session),
    })
}

impl LoadedEncoder {
    /// Preprocess encoded images and return their un-normalized embeddings.
    pub fn embed_images(&mut self, images: &[&[u8]]) -> Result<Array2<f32>> {
        let preprocess = image_preprocess(&self.spec)?;
        let pixels =
            preprocess_images(images, preprocess).map_err(|err| invalid(err.to_string()))?;
        self.embed_pixels(&pixels)
    }

    /// Embed preprocessed float32 NCHW pixels without further normalization.
    pub fn embed_pixels(&mut self, pixels: &Array4<f32>) -> Result<Array2<f32>> {
        if self.spec.modality != Modality::Image {
            return Err(invalid("embed_pixels requires an image encoder"));
        }
        let batch = pixels.len_of(Axis(0));
        if batch == 0 {
            return Ok(Array2::zeros((0, self.dim())));
        }
        let pixels = pixels.as_standard_layout();
        let value = ort::value::TensorRef::from_array_view(pixels.view()).map_err(ort_err)?;
        let outputs = self
            .session
            .run(ort::inputs!["pixel_values" => value])
            .map_err(ort_err)?;
        let name = output_name(&self.spec.pooling);
        let value = outputs
            .get(name)
            .ok_or_else(|| invalid(format!("ONNX outputs missing {name}")))?;
        let pooled = pool_image(
            &self.spec,
            value.try_extract_array::<f32>().map_err(ort_err)?,
        )?;
        if pooled.nrows() != batch {
            return Err(invalid(format!(
                "encoder {} returned {} rows for {batch} images",
                self.spec.name,
                pooled.nrows()
            )));
        }
        Ok(pooled)
    }
}

fn image_preprocess(spec: &EncoderSpec) -> Result<&ImagePreprocess> {
    if spec.modality != Modality::Image {
        return Err(invalid("embed_images requires an image encoder"));
    }
    match &spec.preprocess {
        Some(PreprocessConfig::Image(config)) => Ok(config),
        _ => Err(invalid(format!(
            "encoder {} has no image preprocess config",
            spec.name
        ))),
    }
}

fn require_outputs(spec: &EncoderSpec, has_output: impl Fn(&str) -> bool) -> Result<()> {
    let selected = output_name(&spec.pooling);
    let required = spec
        .onnx
        .as_ref()
        .and_then(|onnx| onnx.outputs.as_ref())
        .map_or_else(
            || vec![HIDDEN, POOLER, LAST4],
            |names| names.iter().map(String::as_str).collect(),
        );
    if !required.contains(&selected) {
        return Err(invalid(format!(
            "onnx.outputs must include {selected} for the selected pooling"
        )));
    }
    let missing: Vec<_> = required
        .into_iter()
        .filter(|name| !has_output(name))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(invalid(format!(
            "ONNX outputs missing {}",
            missing.join(", ")
        )))
    }
}

fn output_name(pooling: &Pooling) -> &'static str {
    match pooling {
        Pooling::Pooler => POOLER,
        Pooling::Last4 => LAST4,
        _ => HIDDEN,
    }
}

fn check_registers(spec: &EncoderSpec, session: &Session, registers: usize) -> Result<()> {
    // Known DINOv2 exports use 14x14 patches. ORT exposes tensor shapes,
    // so skip symbolic dimensions and other families without inspecting the Conv
    // kernel or running a dummy batch.
    if !matches!(
        spec.name.as_str(),
        "dinov2-small" | "dinov2-small-reg" | "dinov2-base"
    ) {
        return Ok(());
    }
    let Some(ValueType::Tensor { shape: input, .. }) = session
        .inputs
        .iter()
        .find(|input| input.name == "pixel_values")
        .map(|input| &input.input_type)
    else {
        return Ok(());
    };
    let Some(ValueType::Tensor { shape: hidden, .. }) = session
        .outputs
        .iter()
        .find(|output| output.name == HIDDEN)
        .map(|output| &output.output_type)
    else {
        return Ok(());
    };
    check_register_shapes(spec, registers, input, hidden)
}

fn check_register_shapes(
    spec: &EncoderSpec,
    registers: usize,
    input: &[i64],
    hidden: &[i64],
) -> Result<()> {
    let ([_, _, height, width], [_, tokens, _]) = (input, hidden) else {
        return Ok(());
    };
    if *height <= 0 || *width <= 0 || *tokens <= 0 {
        return Ok(());
    }
    let patches = (height / 14)
        .checked_mul(width / 14)
        .ok_or_else(|| invalid("ONNX patch count exceeds i64"))?;
    let actual = usize::try_from(tokens - 1 - patches).ok();
    if actual != Some(registers) {
        return Err(invalid(format!(
            "encoder {} extra.n_register_tokens is {registers}, but ONNX has {tokens} tokens for {patches} patches and 1 CLS token",
            spec.name
        )));
    }
    Ok(())
}

fn last4_layers(spec: &EncoderSpec) -> Result<Option<Vec<usize>>> {
    let Some(value) = spec
        .extra
        .as_ref()
        .and_then(|extra| extra.get("last4_layers"))
    else {
        return Ok(None);
    };
    let layers = value
        .as_array()
        .filter(|layers| !layers.is_empty())
        .ok_or_else(|| invalid("extra.last4_layers must be a non-empty list of ints"))?;
    let mut indices = Vec::with_capacity(layers.len());
    for layer in layers {
        let index = layer
            .as_i64()
            .ok_or_else(|| invalid("extra.last4_layers must be a non-empty list of ints"))?;
        if spec.pooling == Pooling::Last4 && !(-4..=-1).contains(&index) {
            return Err(invalid(format!(
                "ort last4_layers index {index} outside -4..-1"
            )));
        }
        if spec.pooling == Pooling::Last4 {
            indices.push((index + 4) as usize);
        }
    }
    Ok(Some(indices))
}

fn pool_image(spec: &EncoderSpec, output: ArrayViewD<'_, f32>) -> Result<Array2<f32>> {
    let rank = match spec.pooling {
        Pooling::Pooler => 2,
        Pooling::Last4 => 4,
        _ => 3,
    };
    if output.ndim() != rank {
        return Err(invalid(format!(
            "{} must have rank {rank}, got {}",
            output_name(&spec.pooling),
            output.ndim()
        )));
    }
    let pooled = match spec.pooling {
        Pooling::Pooler => {
            if output.iter().any(|value| !value.is_finite()) {
                return Err(invalid("pooler_output must contain finite values"));
            }
            output.to_owned()
        }
        Pooling::Last4 => match last4_layers(spec)? {
            Some(layers) => {
                pool_last4_subset(output.into_dimensionality().expect("rank checked"), &layers)?
                    .into_dyn()
            }
            None => pool(output, PoolKind::Last4Concat, 0, None)?,
        },
        ref kind => pool(
            output,
            PoolKind::try_from(kind.clone())?,
            register_count(spec)?,
            None,
        )?,
    };
    let pooled = pooled
        .into_dimensionality()
        .map_err(|_| invalid("pooled rank is not 2"))?;
    // The spec stores the final width, including the Python pooling multiplier
    // (two for cls+mean and one per selected layer for last4).
    if pooled.ncols() != spec.dim as usize {
        return Err(invalid(format!(
            "encoder {} pooled width {} != spec.dim {}",
            spec.name,
            pooled.ncols(),
            spec.dim
        )));
    }
    Ok(pooled)
}

fn pool_last4_subset(output: ArrayView4<'_, f32>, layers: &[usize]) -> Result<Array2<f32>> {
    let (batch, count, tokens, dim) = output.dim();
    if count != 4 || tokens == 0 || dim == 0 {
        return Err(invalid("last4 requires 4 non-empty hidden layers"));
    }
    for &layer in layers {
        if output
            .index_axis(Axis(1), layer)
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(invalid("last4 hidden states must contain finite values"));
        }
    }
    Ok(Array2::from_shape_fn(
        (batch, dim * layers.len()),
        |(row, col)| output[[row, layers[col / dim], 0, col % dim]],
    ))
}

#[cfg(test)]
mod tests {
    use ndarray::{Array3, array};
    use serde_json::json;

    use super::*;

    fn spec(pooling: Pooling, dim: u32) -> EncoderSpec {
        let mut spec = crate::load_registry(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/encoders.json"),
        )
        .unwrap()
        .into_iter()
        .find(|spec| spec.name == "dinov2-small-reg")
        .unwrap();
        spec.pooling = pooling;
        spec.dim = dim;
        spec
    }

    #[test]
    fn selects_and_pools_image_outputs() {
        let hidden =
            Array3::from_shape_vec((1, 7, 1), vec![2., 90., 91., 92., 93., 4., 12.]).unwrap();
        let pooler = array![[17.]];
        for (kind, name, expected) in [
            (Pooling::Pooler, POOLER, vec![17.]),
            (Pooling::Cls, HIDDEN, vec![2.]),
            (Pooling::Mean, HIDDEN, vec![6.]),
            (Pooling::Gap, HIDDEN, vec![8.]),
            (Pooling::ClsMean, HIDDEN, vec![2., 8.]),
        ] {
            assert_eq!(output_name(&kind), name);
            let output = if name == POOLER {
                pooler.view().into_dyn()
            } else {
                hidden.view().into_dyn()
            };
            let actual = pool_image(&spec(kind, expected.len() as u32), output).unwrap();
            assert_eq!(actual.row(0).to_vec(), expected);
        }
    }

    #[test]
    fn last4_default_and_ordered_subset() {
        let mut spec = spec(Pooling::Last4, 8);
        let states = Array4::from_shape_fn((2, 4, 3, 2), |(b, l, t, d)| {
            (100 * b + 10 * l + 2 * t + d) as f32
        });
        assert_eq!(output_name(&spec.pooling), LAST4);
        let pool = |spec: &EncoderSpec| pool_image(spec, states.view().into_dyn()).unwrap();
        assert_eq!(
            pool(&spec),
            array![
                [0., 1., 10., 11., 20., 21., 30., 31.],
                [100., 101., 110., 111., 120., 121., 130., 131.],
            ]
        );
        spec.extra
            .as_mut()
            .unwrap()
            .insert("last4_layers".into(), json!([-1, -4, -1]));
        spec.dim = 6;
        assert_eq!(
            pool(&spec),
            array![
                [30., 31., 0., 1., 30., 31.],
                [130., 131., 100., 101., 130., 131.],
            ]
        );
    }

    #[test]
    fn explicit_pooler_output_replaces_defaults() {
        let mut spec = spec(Pooling::Pooler, 768);
        spec.onnx = Some(scm_core::OnnxInfo {
            repo: "org/model".into(),
            revision: "a".repeat(40),
            files: vec![],
            outputs: Some(vec![POOLER.into()]),
        });
        require_outputs(&spec, |name| name == POOLER).unwrap();
        assert!(require_outputs(&spec, |name| name == HIDDEN).is_err());

        spec.onnx.as_mut().unwrap().outputs = Some(vec![HIDDEN.into()]);
        let err = require_outputs(&spec, |_| true).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Invalid input: onnx.outputs must include pooler_output for the selected pooling"
        );
    }

    #[test]
    fn checks_register_count_only_for_static_shapes() {
        let spec = spec(Pooling::Mean, 384);
        let pixels = [-1, 3, 224, 224];
        check_register_shapes(&spec, 4, &pixels, &[-1, 261, 384]).unwrap();
        check_register_shapes(&spec, 4, &pixels, &[-1, -1, 384]).unwrap();
        let err = check_register_shapes(&spec, 4, &pixels, &[-1, 257, 384]).unwrap_err();
        assert!(
            err.to_string().contains("extra.n_register_tokens is 4"),
            "{err}"
        );
    }

    #[test]
    fn rejects_bad_layers_width_and_missing_outputs() {
        let mut spec = spec(Pooling::Last4, 2);
        let states = Array4::zeros((1, 4, 2, 1));
        let err = pool_image(&spec, states.view().into_dyn()).unwrap_err();
        assert!(err.to_string().contains("pooled width 4 != spec.dim 2"));
        for (value, message) in [
            (json!([]), "non-empty list of ints"),
            (json!([true]), "non-empty list of ints"),
            (json!([-5]), "outside -4..-1"),
            (json!([0]), "outside -4..-1"),
        ] {
            spec.extra
                .as_mut()
                .unwrap()
                .insert("last4_layers".into(), value);
            let err = pool_image(&spec, states.view().into_dyn()).unwrap_err();
            assert!(err.to_string().contains(message), "{err}");
        }

        require_outputs(&spec, |_| true).unwrap();
        let err = require_outputs(&spec, |name| name == HIDDEN).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("Invalid input: ONNX outputs missing {POOLER}, {LAST4}")
        );
    }
}
