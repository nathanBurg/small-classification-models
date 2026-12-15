use std::path::Path;

use ndarray::{Array2, Array3, Array4, ArrayView4, ArrayViewD, Axis, Ix3};
use ort::{session::Session, value::ValueType};
use scm_core::{EncoderSpec, ImagePreprocess, Modality, Pooling, PreprocessConfig, Result};

use scm_embed::{PoolKind, pool};

use super::{LoadedEncoder, ort_err, read_session, register_count};
use crate::grid::{HIDDEN, INPUT_SIZE, patch_geometry};
use crate::image::{preprocess_batch, preprocess_images_squash};
use crate::{PatchGrid, patch_layout, registry::invalid};

const POOLER: &str = "pooler_output";
const LAST4: &str = "hidden_states_normed_last4";

pub(super) fn load(spec: &EncoderSpec, model_dir: &Path) -> Result<LoadedEncoder> {
    image_preprocess(spec)?;
    if spec.pooling == Pooling::PatchGrid {
        patch_geometry(spec)?;
        let session = read_session(spec, model_dir)?;
        check_grid_output(spec, &session)?;
        return Ok(LoadedEncoder {
            spec: spec.clone(),
            tokenizer: None,
            session: Box::new(session),
        });
    }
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
        if self.spec.pooling == Pooling::PatchGrid {
            return Err(invalid("patch_grid pooling requires embed_image_grids"));
        }
        let preprocess = image_preprocess(&self.spec)?;
        let square = self
            .spec
            .extra
            .as_ref()
            .and_then(|e| e.get("resize_square"))
            .is_some_and(|v| v == true);
        let pixels =
            preprocess_batch(images, preprocess, square).map_err(|err| invalid(err.to_string()))?;
        self.embed_pixels(&pixels)
    }

    /// Embed preprocessed float32 NCHW pixels without further normalization.
    pub fn embed_pixels(&mut self, pixels: &Array4<f32>) -> Result<Array2<f32>> {
        if self.spec.pooling == Pooling::PatchGrid {
            return Err(invalid("patch_grid pooling requires embed_pixel_grids"));
        }
        if self.spec.modality != Modality::Image {
            return Err(invalid("embed_pixels requires an image encoder"));
        }
        let batch = pixels.len_of(Axis(0));
        if batch == 0 {
            return Ok(Array2::zeros((0, self.dim())));
        }
        let pixels = pixels.as_standard_layout();
        let value = ort::value::TensorRef::from_array_view(pixels.view()).map_err(ort_err)?;
        let input = image_name(&self.spec, "onnx_pixel_values", "pixel_values");
        let outputs = self
            .session
            .run(ort::inputs![input.to_owned() => value])
            .map_err(ort_err)?;
        let name = output_name(&self.spec);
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

    /// Squash encoded images to 224 × 224 and extract their patch features.
    pub fn embed_image_grids(&mut self, images: &[&[u8]]) -> Result<Vec<PatchGrid>> {
        let preprocess = image_preprocess(&self.spec)?;
        require_grid_pooling(&self.spec)?;
        let pixels = preprocess_images_squash(images, preprocess, INPUT_SIZE)
            .map_err(|err| invalid(err.to_string()))?;
        self.embed_pixel_grids(&pixels)
    }

    /// Extract patch features from normalized 224 × 224 float32 NCHW pixels.
    pub fn embed_pixel_grids(&mut self, pixels: &Array4<f32>) -> Result<Vec<PatchGrid>> {
        require_grid_pooling(&self.spec)?;
        let (batch, channels, height, width) = pixels.dim();
        if (channels, height, width) != (3, INPUT_SIZE, INPUT_SIZE) {
            return Err(invalid(format!(
                "patch grid pixels must have shape [batch, 3, {INPUT_SIZE}, {INPUT_SIZE}], got {:?}",
                pixels.shape()
            )));
        }
        if pixels.iter().any(|value| !value.is_finite()) {
            return Err(invalid("patch grid pixels must contain finite values"));
        }
        if batch == 0 {
            return Ok(Vec::new());
        }
        let pixels = pixels.as_standard_layout();
        let value = ort::value::TensorRef::from_array_view(pixels.view()).map_err(ort_err)?;
        let outputs = self
            .session
            .run(ort::inputs!["pixel_values" => value])
            .map_err(ort_err)?;
        let hidden = outputs
            .get(HIDDEN)
            .ok_or_else(|| invalid(format!("ONNX outputs missing {HIDDEN}")))?;
        slice_patch_grids(
            &self.spec,
            (batch, height, width),
            hidden.try_extract_array::<f32>().map_err(ort_err)?,
        )
    }
}

fn require_grid_pooling(spec: &EncoderSpec) -> Result<()> {
    if spec.modality != Modality::Image || spec.pooling != Pooling::PatchGrid {
        return Err(invalid(
            "grid embedding requires an image encoder with patch_grid pooling",
        ));
    }
    Ok(())
}

fn check_grid_output(spec: &EncoderSpec, session: &Session) -> Result<()> {
    let output = session
        .outputs
        .iter()
        .find(|output| output.name == HIDDEN)
        .ok_or_else(|| invalid(format!("ONNX outputs missing {HIDDEN}")))?;
    let ValueType::Tensor { shape, .. } = &output.output_type else {
        return Err(invalid(format!("{HIDDEN} must be a tensor")));
    };
    let [_, tokens, dim] = &shape[..] else {
        return Err(invalid(format!("{HIDDEN} must have rank 3")));
    };
    // A symbolic dimension is checked after inference, using the actual tensor.
    if let (Ok(tokens), Ok(dim)) = (usize::try_from(*tokens), usize::try_from(*dim)) {
        patch_layout(spec, INPUT_SIZE, INPUT_SIZE, tokens, dim)?;
    }
    Ok(())
}

fn slice_patch_grids(
    spec: &EncoderSpec,
    (batch, height, width): (usize, usize, usize),
    hidden: ArrayViewD<'_, f32>,
) -> Result<Vec<PatchGrid>> {
    let hidden = hidden
        .into_dimensionality::<Ix3>()
        .map_err(|_| invalid(format!("{HIDDEN} must have rank 3")))?;
    let (rows, tokens, dim) = hidden.dim();
    if rows != batch {
        return Err(invalid(format!(
            "{HIDDEN} returned {rows} rows for {batch} images"
        )));
    }
    let layout = patch_layout(spec, height, width, tokens, dim)?;
    if hidden.iter().any(|value| !value.is_finite()) {
        return Err(invalid(format!("{HIDDEN} must contain finite values")));
    }
    Ok(hidden
        .outer_iter()
        .map(|image| {
            let values = Array3::from_shape_fn((layout.grid_h, layout.grid_w, dim), |(y, x, d)| {
                image[[layout.prefix_tokens + y * layout.grid_w + x, d]]
            });
            PatchGrid { layout, values }
        })
        .collect())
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
    let selected = output_name(spec);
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

fn image_name<'a>(spec: &'a EncoderSpec, key: &str, default: &'a str) -> &'a str {
    spec.extra
        .as_ref()
        .and_then(|extra| extra.get(key)?.as_str())
        .unwrap_or(default)
}

fn output_name(spec: &EncoderSpec) -> &str {
    image_name(
        spec,
        "onnx_output",
        match spec.pooling {
            Pooling::Pooler => POOLER,
            Pooling::Last4 => LAST4,
            _ => HIDDEN,
        },
    )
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
            output_name(spec),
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
    fn slices_patch_grids_in_row_major_order_per_image() {
        for (name, prefix, patch) in [("dinov2-small", 1, 14), ("dinov3-vits16", 5, 16)] {
            let mut spec = spec(Pooling::PatchGrid, 2);
            spec.name = name.into();
            spec.extra = None;
            let hidden = Array3::from_shape_fn((2, prefix + 6, 2), |(image, token, feature)| {
                (100 * image + 2 * token + feature) as f32
            });
            let grids =
                slice_patch_grids(&spec, (2, 2 * patch, 3 * patch), hidden.view().into_dyn())
                    .unwrap();
            assert_eq!(grids.len(), 2);
            for (image, grid) in grids.iter().enumerate() {
                assert_eq!(grid.values().dim(), (2, 3, 2));
                assert_eq!(grid.layout().prefix_tokens, prefix);
                let start = 100 * image + 2 * prefix;
                let expected: Vec<_> = (start..start + 12).map(|value| value as f32).collect();
                assert_eq!(grid.values().as_slice().unwrap(), expected);
            }
        }
    }

    #[test]
    fn rejects_bad_patch_grid_tensors() {
        let spec = spec(Pooling::PatchGrid, 2);
        let check = |view: ArrayViewD<'_, f32>, message: &str| {
            let err = slice_patch_grids(&spec, (2, 28, 42), view).unwrap_err();
            assert!(err.to_string().contains(message), "{err}");
        };
        check(Array2::zeros((2, 2)).view().into_dyn(), "rank 3");
        check(Array3::zeros((1, 11, 2)).view().into_dyn(), "for 2 images");
        check(Array3::zeros((2, 10, 2)).view().into_dyn(), "expected 5");
        check(Array3::zeros((2, 11, 3)).view().into_dyn(), "width 3");
        let mut hidden = Array3::zeros((2, 11, 2));
        hidden[[1, 0, 0]] = f32::NAN;
        check(hidden.view().into_dyn(), "finite values");
        hidden[[1, 0, 0]] = 0.0;
        hidden[[1, 10, 1]] = f32::INFINITY;
        check(hidden.view().into_dyn(), "finite values");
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
            assert_eq!(output_name(&spec(kind.clone(), 1)), name);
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
        assert_eq!(output_name(&spec), LAST4);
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
