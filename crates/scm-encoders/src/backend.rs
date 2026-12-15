use std::borrow::Cow;
use std::path::{Path, PathBuf};

use ndarray::{Array2, ArrayD, IxDyn};
use scm_core::{EncoderSpec, Error, Modality, Pooling, PreprocessConfig, Result, TextPreprocess};
use scm_embed::{PoolKind, l2_normalize, pool};
use tokenizers::{PaddingStrategy, Tokenizer, TruncationParams};

use crate::EncoderInfo;
use crate::registry::{encoder_info, invalid};

mod audio;
mod image;

pub struct LoadedEncoder {
    spec: EncoderSpec,
    tokenizer: Option<Box<Tokenizer>>,
    session: Box<ort::session::Session>,
}

impl std::fmt::Debug for LoadedEncoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoadedEncoder")
            .field("id", &self.spec.name)
            .finish()
    }
}

pub fn load_encoder(spec: &EncoderSpec, model_dir: &Path) -> Result<LoadedEncoder> {
    if spec.pooling == Pooling::PatchGrid && spec.modality != Modality::Image {
        return Err(Error::NotImplemented(
            "patch_grid pooling is not implemented yet".into(),
        ));
    }
    match spec.modality {
        Modality::Text => load_text_encoder(spec, model_dir, 1),
        Modality::Image => image::load(spec, model_dir),
        Modality::Tabular => Err(Error::NotImplemented(
            "tabular encoders need the fitted tabular.json/tabular.safetensors state; not implemented in Rust yet"
                .into(),
        )),
        Modality::Audio => audio::load(spec, model_dir),
        Modality::Multimodal => Err(Error::NotImplemented(
            format!(
                "{} encoders are not implemented in this crate",
                modality_name(&spec.modality)
            ),
        )),
    }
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

    pub fn embed_batch<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Array2<f32>> {
        if self.tokenizer.is_none() {
            return Err(invalid("embed_batch requires a text encoder"));
        }
        if texts.is_empty() {
            return Ok(Array2::zeros((0, self.dim())));
        }
        let (ids, mask) = self.token_ids(texts)?;
        let hidden = run_text(&mut self.session, &self.spec, &ids, &mask)?;
        let pooled = pool_hidden(&self.spec, &hidden, &mask)?;
        let pooled = normalize_rows(&self.spec, pooled)?;
        if pooled.ncols() != self.dim() {
            return Err(invalid(format!(
                "encoder {} pooled width {} != spec.dim {}",
                self.spec.name,
                pooled.ncols(),
                self.spec.dim
            )));
        }
        Ok(pooled)
    }

    /// Return the padded input IDs and attention mask used for text inference.
    pub fn token_ids<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<(Array2<i64>, Array2<i64>)> {
        let tokenizer = self
            .tokenizer
            .as_deref_mut()
            .ok_or_else(|| invalid("token_ids requires a text encoder"))?;
        if texts.is_empty() {
            return Ok((Array2::zeros((0, 0)), Array2::zeros((0, 0))));
        }
        let prefix = query_prefix(&self.spec)?;
        let max_length = max_length(&self.spec)?;
        let owned: Vec<String> = if prefix.is_empty() {
            Vec::new()
        } else {
            texts
                .iter()
                .map(|text| format!("{prefix}{}", text.as_ref()))
                .collect()
        };
        let views: Vec<&str> = if prefix.is_empty() {
            texts.iter().map(|text| text.as_ref()).collect()
        } else {
            owned.iter().map(String::as_str).collect()
        };
        tokenize(tokenizer, &views, max_length)
    }

    /// Token counts after the query prefix and truncation, without batch padding.
    ///
    /// Bulk embedding sorts on these counts so one long text does not pad the batch.
    pub fn token_lengths<S: AsRef<str>>(&mut self, texts: &[S]) -> Result<Vec<usize>> {
        let tokenizer = self
            .tokenizer
            .as_deref_mut()
            .ok_or_else(|| invalid("token_lengths requires a text encoder"))?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let prefix = query_prefix(&self.spec)?;
        let max_length = max_length(&self.spec)?;
        let owned: Vec<String> = if prefix.is_empty() {
            Vec::new()
        } else {
            texts
                .iter()
                .map(|text| format!("{prefix}{}", text.as_ref()))
                .collect()
        };
        let views: Vec<&str> = if prefix.is_empty() {
            texts.iter().map(|text| text.as_ref()).collect()
        } else {
            owned.iter().map(String::as_str).collect()
        };
        unpadded_lengths(tokenizer, &views, max_length)
    }
}

/// Load a text encoder with `intra_threads` ONNX intra-op threads.
///
/// Counts below 1 use one thread. [`load_encoder`] always uses one thread so
/// single-item scoring stays on the latency path.
pub fn load_text_encoder(
    spec: &EncoderSpec,
    model_dir: &Path,
    intra_threads: usize,
) -> Result<LoadedEncoder> {
    if spec.modality != Modality::Text {
        return Err(invalid("load_text_encoder requires a text encoder"));
    }
    Ok(LoadedEncoder {
        spec: spec.clone(),
        tokenizer: Some(Box::new(read_tokenizer(model_dir)?)),
        session: Box::new(read_session_threads(spec, model_dir, intra_threads)?),
    })
}

fn read_tokenizer(model_dir: &Path) -> Result<Tokenizer> {
    let path = model_dir.join("tokenizer.json");
    if !path.is_file() {
        return Err(missing(&path));
    }
    Tokenizer::from_file(&path).map_err(|err| invalid(err.to_string()))
}

fn read_session(spec: &EncoderSpec, model_dir: &Path) -> Result<ort::session::Session> {
    read_session_threads(spec, model_dir, 1)
}

fn read_session_threads(
    spec: &EncoderSpec,
    model_dir: &Path,
    intra_threads: usize,
) -> Result<ort::session::Session> {
    let path = onnx_path(spec, model_dir)?;
    let threads = intra_threads.max(1);
    ort::session::Session::builder()
        .map_err(ort_err)?
        .with_intra_threads(threads)
        .map_err(ort_err)?
        .commit_from_file(&path)
        .map_err(ort_err)
}

fn unpadded_lengths(
    tokenizer: &mut Tokenizer,
    texts: &[&str],
    max_length: usize,
) -> Result<Vec<usize>> {
    let saved = tokenizer.get_padding().cloned();
    tokenizer.with_padding(None);
    let lengths = (|| {
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length,
                ..TruncationParams::default()
            }))
            .map_err(|err| invalid(err.to_string()))?;
        let encodings = tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|err| invalid(err.to_string()))?;
        Ok(encodings
            .iter()
            .map(|encoding| encoding.get_ids().len())
            .collect())
    })();
    tokenizer.with_padding(saved);
    lengths
}

fn onnx_path(spec: &EncoderSpec, model_dir: &Path) -> Result<PathBuf> {
    if let Some(onnx) = &spec.onnx {
        for file in &onnx.files {
            if file.path.ends_with(".onnx") {
                let path = model_dir.join(&file.path);
                if path.is_file() {
                    return Ok(path);
                }
            }
        }
    }
    let exported = model_dir.join("model.onnx");
    if exported.is_file() {
        return Ok(exported);
    }
    let path = model_dir.join(format!("{}.onnx", spec.name));
    if path.is_file() {
        Ok(path)
    } else {
        Err(missing(&path))
    }
}

fn tokenize(
    tokenizer: &mut Tokenizer,
    texts: &[&str],
    max_length: usize,
) -> Result<(Array2<i64>, Array2<i64>)> {
    let mut padding = tokenizer.get_padding().cloned().unwrap_or_default();
    padding.strategy = PaddingStrategy::BatchLongest;
    padding.pad_to_multiple_of = None;
    tokenizer.with_padding(Some(padding));
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length,
            ..TruncationParams::default()
        }))
        .map_err(|err| invalid(err.to_string()))?;
    let encodings = tokenizer
        .encode_batch(texts.to_vec(), true)
        .map_err(|err| invalid(err.to_string()))?;
    let width = encodings
        .first()
        .map(|item| item.get_ids().len())
        .unwrap_or(0);
    let mut ids = Vec::with_capacity(encodings.len() * width);
    let mut mask = Vec::with_capacity(encodings.len() * width);
    for encoding in &encodings {
        if encoding.get_ids().len() != width {
            return Err(invalid("tokenizer padding did not align the batch"));
        }
        ids.extend(encoding.get_ids().iter().map(|id| i64::from(*id)));
        mask.extend(
            encoding
                .get_attention_mask()
                .iter()
                .map(|bit| i64::from(*bit)),
        );
    }
    let rows = encodings.len();
    Ok((
        Array2::from_shape_vec((rows, width), ids).map_err(|err| invalid(err.to_string()))?,
        Array2::from_shape_vec((rows, width), mask).map_err(|err| invalid(err.to_string()))?,
    ))
}

struct TextIo {
    ids: String,
    mask: String,
    token_type: Option<String>,
    hidden: String,
}

/// Shipped entries keep the BERT names. Hugging Face entries store the names
/// discovered from the graph under `extra`.
fn text_io(spec: &EncoderSpec) -> TextIo {
    let extra = spec.extra.as_ref();
    let pick = |key: &str, default: &str| {
        extra
            .and_then(|map| map.get(key))
            .and_then(serde_json::Value::as_str)
            .unwrap_or(default)
            .to_string()
    };
    TextIo {
        ids: pick("onnx_input_ids", "input_ids"),
        mask: pick("onnx_attention_mask", "attention_mask"),
        token_type: match extra.and_then(|map| map.get("onnx_token_type_ids")) {
            Some(serde_json::Value::String(name)) => Some(name.clone()),
            Some(_) => None,
            None => Some("token_type_ids".to_string()),
        },
        hidden: pick("onnx_output", "last_hidden_state"),
    }
}

fn run_text(
    session: &mut ort::session::Session,
    spec: &EncoderSpec,
    ids: &Array2<i64>,
    mask: &Array2<i64>,
) -> Result<ArrayD<f32>> {
    let io = text_io(spec);
    let seq = ids.ncols();
    for input in &session.inputs {
        let ort::value::ValueType::Tensor { shape, .. } = &input.input_type else {
            return Err(invalid(format!(
                "wrong input dims: {} is not a tensor",
                input.name
            )));
        };
        if shape.len() != 2 {
            return Err(invalid(format!(
                "wrong input dims: {} rank {} is not 2",
                input.name,
                shape.len()
            )));
        }
        if shape[1] >= 0 && shape[1] as usize != seq {
            return Err(invalid(format!(
                "wrong input dims: {} expects sequence {}, got {seq}",
                input.name, shape[1]
            )));
        }
    }
    let mut values: Vec<(Cow<'static, str>, ort::session::SessionInputValue<'static>)> =
        Vec::with_capacity(session.inputs.len());
    for input in &session.inputs {
        let tensor = if input.name == io.ids {
            ort::value::Tensor::from_array(ids.clone()).map_err(ort_err)?
        } else if input.name == io.mask {
            ort::value::Tensor::from_array(mask.clone()).map_err(ort_err)?
        } else if io.token_type.as_deref() == Some(input.name.as_str()) {
            ort::value::Tensor::from_array(Array2::<i64>::zeros(ids.dim())).map_err(ort_err)?
        } else {
            return Err(invalid(format!("unsupported ONNX input {}", input.name)));
        };
        values.push((Cow::Owned(input.name.clone()), tensor.into()));
    }
    let outputs = session.run(values).map_err(ort_err)?;
    let Some(value) = outputs.get(io.hidden.as_str()) else {
        return Err(invalid(format!("ONNX outputs missing {}", io.hidden)));
    };
    let (shape, data) = value.try_extract_tensor::<f32>().map_err(ort_err)?;
    if shape.len() != 3 {
        return Err(invalid(format!(
            "wrong input dims: {} rank {} is not 3",
            io.hidden,
            shape.len()
        )));
    }
    let dims = [shape[0] as usize, shape[1] as usize, shape[2] as usize];
    ArrayD::from_shape_vec(IxDyn(&dims), data.to_vec()).map_err(|err| invalid(err.to_string()))
}

fn pool_hidden(
    spec: &EncoderSpec,
    hidden: &ArrayD<f32>,
    mask: &Array2<i64>,
) -> Result<Array2<f32>> {
    let kind = match spec.pooling.clone() {
        Pooling::Pooler => {
            return Err(Error::NotImplemented(
                "pooler pooling is not implemented; the graph has no pooler head".into(),
            ));
        }
        Pooling::Last4 => {
            return Err(Error::NotImplemented(
                "last4 pooling is not implemented".into(),
            ));
        }
        other => PoolKind::try_from(other)?,
    };
    let flat: Vec<f32> = mask.iter().map(|bit| *bit as f32).collect();
    let mask_d = ArrayD::from_shape_vec(IxDyn(&[mask.nrows(), mask.ncols()]), flat)
        .map_err(|err| invalid(err.to_string()))?;
    let pooled = pool(
        hidden.view(),
        kind,
        register_count(spec)?,
        Some(mask_d.view()),
    )?;
    pooled
        .into_dimensionality()
        .map_err(|_| invalid("pooled rank is not 2"))
}

fn normalize_rows(spec: &EncoderSpec, pooled: Array2<f32>) -> Result<Array2<f32>> {
    let enabled = spec
        .extra
        .as_ref()
        .and_then(|extra| extra.get("normalize"))
        .and_then(serde_json::Value::as_bool)
        == Some(true);
    if enabled {
        l2_normalize(pooled.view())
    } else {
        Ok(pooled)
    }
}

fn query_prefix(spec: &EncoderSpec) -> Result<&str> {
    Ok(text_preprocess(spec)?.prefix.as_deref().unwrap_or(""))
}

fn max_length(spec: &EncoderSpec) -> Result<usize> {
    let text = text_preprocess(spec)?;
    let length = text.max_length.or(spec.max_length).ok_or_else(|| {
        invalid(format!(
            "encoder {} preprocess.max_length must be a positive int",
            spec.name
        ))
    })?;
    if length < 1 {
        return Err(invalid(format!(
            "encoder {} preprocess.max_length must be a positive int",
            spec.name
        )));
    }
    Ok(length as usize)
}

fn text_preprocess(spec: &EncoderSpec) -> Result<&TextPreprocess> {
    match &spec.preprocess {
        Some(PreprocessConfig::Text(text)) => Ok(text),
        _ => Err(invalid(format!(
            "encoder {} has no text preprocess config",
            spec.name
        ))),
    }
}

fn register_count(spec: &EncoderSpec) -> Result<usize> {
    let Some(extra) = &spec.extra else {
        return Ok(0);
    };
    match extra.get("n_register_tokens") {
        None => Ok(0),
        Some(serde_json::Value::Number(number)) => number
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| invalid("extra.n_register_tokens must be a non-negative int")),
        Some(_) => Err(invalid(
            "extra.n_register_tokens must be a non-negative int",
        )),
    }
}

fn modality_name(modality: &Modality) -> &'static str {
    match modality {
        Modality::Image => "image",
        Modality::Text => "text",
        Modality::Audio => "audio",
        Modality::Tabular => "tabular",
        Modality::Multimodal => "multimodal",
    }
}

fn ort_err(err: ort::Error) -> Error {
    invalid(err.to_string())
}

fn missing(path: &Path) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!("file not found: {}", path.display()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process;

    use tokenizers::{PaddingDirection, PaddingStrategy};

    fn tiny_spec() -> EncoderSpec {
        serde_json::from_str(
            r#"{"schema_version":1,"name":"tiny","modality":"text","model_id":"scm/tiny","revision":"0123456789abcdef0123456789abcdef01234567","pooling":"mean","dim":2,"max_length":16,"dtype":"float32","preprocess":{"kind":"text","max_length":16},"backends":["ort"],"license":"apache-2.0","gated":false}"#,
        )
        .unwrap()
    }

    #[test]
    fn token_lengths_keeps_non_default_padding() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let dir = std::env::temp_dir().join(format!("scm-pad-restore-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::copy(fixtures.join("tiny.onnx"), dir.join("tiny.onnx")).unwrap();
        let mut value: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(fixtures.join("tokenizer.json")).unwrap())
                .unwrap();
        value["padding"] = serde_json::json!({
            "strategy": "BatchLongest",
            "direction": "Right",
            "pad_to_multiple_of": null,
            "pad_id": 1,
            "pad_type_id": 0,
            "pad_token": "<pad>"
        });
        fs::write(dir.join("tokenizer.json"), value.to_string()).unwrap();

        let mut encoder = load_encoder(&tiny_spec(), &dir).unwrap();
        let texts = ["hello world", "hi"];
        let before = encoder.embed_batch(&texts).unwrap();
        encoder.token_lengths(&texts).unwrap();
        let padding = encoder
            .tokenizer
            .as_ref()
            .unwrap()
            .get_padding()
            .expect("tokenizer.json padding");
        assert_eq!(padding.pad_id, 1);
        assert_eq!(padding.pad_token, "<pad>");
        assert!(matches!(padding.direction, PaddingDirection::Right));
        assert!(matches!(padding.strategy, PaddingStrategy::BatchLongest));
        assert_eq!(encoder.embed_batch(&texts).unwrap(), before);
        let _ = fs::remove_dir_all(&dir);
    }
}
