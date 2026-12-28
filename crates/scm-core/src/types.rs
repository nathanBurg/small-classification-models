//! Core types matching the JSON Schema contracts
//!
//! Contract rule: None/null fields are omitted from serialization.
//! This ensures Python and Rust produce identical fingerprints.

use serde::de::{DeserializeOwned, Error as DeError, Unexpected};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

fn non_empty_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if value.is_empty() {
        return Err(DeError::invalid_value(
            Unexpected::Str(""),
            &"a non-empty string",
        ));
    }
    Ok(value)
}

fn optional_non_empty_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    // Missing fields use `default` and never reach here. Null and "" do.
    Ok(Some(non_empty_string(deserializer)?))
}

fn schema_version_one<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let value = u32::deserialize(deserializer)?;
    if value != 1 {
        return Err(DeError::invalid_value(
            Unexpected::Unsigned(u64::from(value)),
            &"1",
        ));
    }
    Ok(value)
}

fn non_empty_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    let value = Vec::<T>::deserialize(deserializer)?;
    if value.is_empty() {
        return Err(DeError::invalid_length(0, &"at least 1 item"));
    }
    Ok(value)
}

fn non_empty_string_list<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = non_empty_vec(deserializer)?;
    if value.iter().any(String::is_empty) {
        return Err(DeError::invalid_value(
            Unexpected::Str(""),
            &"non-empty strings",
        ));
    }
    let mut seen = HashSet::new();
    for item in &value {
        if !seen.insert(item) {
            return Err(DeError::custom(format!("duplicate label {item}")));
        }
    }
    Ok(value)
}

fn non_empty_keys<'de, D, T>(deserializer: D) -> Result<HashMap<String, T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    let value = HashMap::<String, T>::deserialize(deserializer)?;
    if value.keys().any(String::is_empty) {
        return Err(DeError::invalid_value(
            Unexpected::Str(""),
            &"a non-empty key",
        ));
    }
    Ok(value)
}

/// Same cap as splits `k`: 2^31 - 1. Stored as `u32`.
const FOLD_COUNT_MAX: u32 = i32::MAX as u32;

fn optional_fold_counts<'de, D>(deserializer: D) -> Result<Option<BTreeMap<String, u32>>, D::Error>
where
    D: Deserializer<'de>,
{
    // A missing field uses `default` and never reaches here. Explicit null is
    // rejected by the same helper the splits manifest uses.
    let Some(counts) = deserialize_some::<BTreeMap<String, u32>, D>(deserializer)? else {
        return Err(DeError::custom("null is not allowed; omit the field"));
    };
    for (name, count) in &counts {
        if name.is_empty() {
            return Err(DeError::invalid_value(
                Unexpected::Str(""),
                &"a non-empty metric name",
            ));
        }
        if *count < 1 || *count > FOLD_COUNT_MAX {
            return Err(DeError::invalid_value(
                Unexpected::Unsigned(u64::from(*count)),
                &"an integer from 1 through 2147483647",
            ));
        }
    }
    Ok(Some(counts))
}

fn fold_keys_are_subset(
    cv_metrics: &Option<HashMap<String, f64>>,
    cv_metrics_n_folds: &Option<BTreeMap<String, u32>>,
) -> Result<(), String> {
    let Some(counts) = cv_metrics_n_folds else {
        return Ok(());
    };
    // Presence is independent of the key subset. An empty map still requires
    // cv_metrics, and null does not count as present.
    let Some(covered) = cv_metrics else {
        return Err("cv_metrics_n_folds requires cv_metrics".to_string());
    };
    for name in counts.keys() {
        if !covered.contains_key(name) {
            return Err(format!(
                "cv_metrics_n_folds key {name} is not in cv_metrics"
            ));
        }
    }
    Ok(())
}

fn optimize_for_aliases<'de, D>(deserializer: D) -> Result<HashMap<String, Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = HashMap::<String, Vec<String>>::deserialize(deserializer)?;
    for (name, targets) in &value {
        if name.is_empty() {
            return Err(DeError::invalid_value(
                Unexpected::Str(""),
                &"a non-empty alias name",
            ));
        }
        if targets.is_empty() {
            return Err(DeError::invalid_length(0, &"at least 1 alias target"));
        }
        if targets.iter().any(String::is_empty) {
            return Err(DeError::invalid_value(
                Unexpected::Str(""),
                &"a non-empty alias target",
            ));
        }
    }
    Ok(value)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Image,
    Text,
    Audio,
    Tabular,
    Multimodal,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Pooling {
    Cls,
    Mean,
    #[serde(rename = "cls+mean")]
    ClsMean,
    Pooler,
    Last4,
    Gap,
    /// Preserve the spatial patch grid. Declared for segmentation contracts.
    PatchGrid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePreprocess {
    pub kind: ImagePreprocessKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resize: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interp: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ImagePreprocessKind {
    #[serde(rename = "image")]
    Image,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextPreprocess {
    pub kind: TextPreprocessKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_length: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lowercase: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum TextPreprocessKind {
    #[serde(rename = "text")]
    Text,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioPreprocess {
    pub kind: AudioPreprocessKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mono: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum AudioPreprocessKind {
    #[serde(rename = "audio")]
    Audio,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TabularPreprocess {
    pub kind: TabularPreprocessKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normalize: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum TabularPreprocessKind {
    #[serde(rename = "tabular")]
    Tabular,
}

/// Untagged so each variant struct's `deny_unknown_fields` is enforced.
/// Internally tagged enums ignore unknown fields inside the variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PreprocessConfig {
    Image(ImagePreprocess),
    Text(TextPreprocess),
    Audio(AudioPreprocess),
    Tabular(TabularPreprocess),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightsInfo {
    pub format: String,
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnnxFile {
    pub path: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnnxInfo {
    pub repo: String,
    pub revision: String,
    pub files: Vec<OnnxFile>,
    /// Required session outputs for image encoders, if specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderSpec {
    pub schema_version: u32,
    pub name: String,
    pub modality: Modality,
    pub model_id: String,
    pub revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights: Option<WeightsInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub onnx: Option<OnnxInfo>,
    pub pooling: Pooling,
    pub dim: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_length: Option<u32>,
    pub dtype: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preprocess: Option<PreprocessConfig>,
    pub backends: Vec<String>,
    pub license: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license_note: Option<String>,
    #[serde(default)]
    pub gated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<serde_json::Map<String, serde_json::Value>>,
}

impl EncoderSpec {
    /// Bind this encoder's manifest metadata to the fingerprint of its embeddings.
    pub fn into_reference(self, fingerprint: String) -> EncoderRef {
        EncoderRef {
            name: self.name,
            fingerprint,
            model_id: self.model_id,
            revision: self.revision,
            pooling: self.pooling,
            dim: self.dim,
            license: self.license,
            gated: self.gated,
            state: None,
        }
    }

    pub fn fingerprint_fields(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert("model_id".to_string(), serde_json::json!(self.model_id));
        map.insert("revision".to_string(), serde_json::json!(self.revision));
        map.insert("pooling".to_string(), serde_json::json!(self.pooling));
        if let Some(ref res) = self.resolution {
            map.insert("resolution".to_string(), serde_json::json!(res));
        }
        if let Some(ref ml) = self.max_length {
            map.insert("max_length".to_string(), serde_json::json!(ml));
        }
        map.insert("dtype".to_string(), serde_json::json!(self.dtype));
        if let Some(ref prep) = self.preprocess {
            map.insert(
                "preprocess".to_string(),
                serde_json::to_value(prep).unwrap(),
            );
        }
        if let Some(ref extra) = self.extra {
            map.insert(
                "extra".to_string(),
                serde_json::Value::Object(extra.clone()),
            );
        }
        serde_json::Value::Object(map)
    }

    /// Pooling and `extra.segmentation_embed` that segmentation embed hashes into the grid fingerprint.
    pub fn apply_segmentation_grid(&mut self) {
        self.pooling = Pooling::PatchGrid;
        self.extra.get_or_insert_with(Default::default).insert(
            "segmentation_embed".into(),
            serde_json::json!({
                "format": "scm-seg-grid-v1",
                "resize": "squash",
                "input_size": 224,
                "storage": "flat_grid_f32",
            }),
        );
    }

    pub fn fingerprint(&self) -> Result<String, crate::fingerprint::FingerprintError> {
        crate::fingerprint::fingerprint(&self.fingerprint_fields())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskType {
    Classification,
    /// Independent binary labels, including the empty set.
    Multilabel,
    Regression,
    Reranking,
    RelevanceScoring,
    QualityScoring,
    AnomalyDetection,
    Similarity,
    /// Predict a class for each pixel.
    Segmentation,
}

impl TaskType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Classification => "classification",
            Self::Multilabel => "multilabel",
            Self::Regression => "regression",
            Self::QualityScoring => "quality_scoring",
            Self::AnomalyDetection => "anomaly_detection",
            Self::Similarity => "similarity",
            Self::Segmentation => "segmentation",
            Self::Reranking => "reranking",
            Self::RelevanceScoring => "relevance_scoring",
        }
    }

    pub fn is_ranking(self) -> bool {
        matches!(self, Self::Reranking | Self::RelevanceScoring)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskSpec {
    #[serde(rename = "type")]
    pub task_type: TaskType,
    pub target: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query_column: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relevance_column: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_column: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right_column: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub primary_metric: Option<String>,
    /// Class indices and mask encoding for semantic segmentation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segmentation: Option<SegmentationSpec>,
}

/// Label contract for semantic segmentation datasets and models.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentationSpec {
    /// Class names keyed by mask index.
    pub class_map: BTreeMap<u32, String>,
    /// Mask index excluded from scoring. Defaults to 255 when omitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore_index: Option<u32>,
    /// Encoding of the target masks.
    pub mask_format: SegmentationMaskFormat,
}

/// Supported segmentation mask encoding.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SegmentationMaskFormat {
    /// PNG with per-pixel class indices.
    PngIndexed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSource {
    pub kind: String,
    pub uri: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSpec {
    pub schema_version: u32,
    pub name: String,
    pub version: String,
    pub task: TaskSpec,
    pub modalities: HashMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<DatasetSource>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureOp {
    pub op: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_components: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub whiten: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensors: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationConfig {
    pub method: String,
    pub tensors: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelSvmTensors {
    #[serde(default = "default_support_vectors")]
    pub support_vectors: String,
    #[serde(default = "default_dual_coef")]
    pub dual_coef: String,
    #[serde(default = "default_intercept")]
    pub intercept: String,
    #[serde(default = "default_n_support")]
    pub n_support: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prob_a: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prob_b: Option<String>,
}

fn default_support_vectors() -> String {
    "support_vectors".to_string()
}
fn default_dual_coef() -> String {
    "dual_coef".to_string()
}
fn default_intercept() -> String {
    "intercept".to_string()
}
fn default_n_support() -> String {
    "n_support".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeadConfig {
    pub family: String,
    pub layout: String,
    pub params: HashMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel_svm_tensors: Option<KernelSvmTensors>,
    /// Operating point chosen on out-of-fold probabilities. Absent on older artifacts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_threshold: Option<DecisionThreshold>,
    pub file: String,
    pub sha256: String,
}

/// A binary cut on the positive-class probability, chosen from out-of-fold predictions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionThreshold {
    pub target: String,
    pub positive_class: String,
    pub met: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fpr: Option<f64>,
    /// Present when no cut meets `target`. Predict then keeps the default labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderState {
    pub format: String,
    pub schema_version: u32,
    pub files: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderRef {
    pub name: String,
    pub fingerprint: String,
    pub model_id: String,
    pub revision: String,
    pub pooling: Pooling,
    pub dim: u32,
    pub license: String,
    #[serde(default)]
    pub gated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<EncoderState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetRef {
    pub name: String,
    pub version: String,
    pub n_train: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_val: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub split: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsBlock {
    pub primary: String,
    pub val: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerformanceBlock {
    pub head_bytes: u64,
    pub head_ms_p50: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head_ms_p95: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_ms_p50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_ms_p95: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferenceConfig {
    pub modes: Vec<String>,
    pub input_modality: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub devices_tested: Option<Vec<String>>,
    /// Spatial layout and resampling for semantic segmentation inference.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segmentation: Option<SegmentationInference>,
}

/// Spatial metadata for semantic segmentation inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentationInference {
    /// Number of patch rows.
    pub grid_h: u32,
    /// Number of patch columns.
    pub grid_w: u32,
    /// Side length of a patch, in pixels.
    pub patch_size: u32,
    /// Number of non-spatial tokens before the patch grid.
    pub prefix_tokens: u32,
    /// Side length of the square encoder input, in pixels.
    pub input_size: u32,
    /// Resize applied to the input image.
    pub resize: SegmentationResize,
    /// Upsampling applied to the output grid.
    pub upsample: SegmentationUpsample,
}

/// Input resizing for semantic segmentation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SegmentationResize {
    /// Resize directly to the encoder input dimensions.
    Squash,
}

/// Output grid upsampling for semantic segmentation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SegmentationUpsample {
    /// Bilinear interpolation.
    Bilinear,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerInfo {
    pub name: String,
    pub version: String,
    pub runtime: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepRef {
    pub sweep_id: String,
    pub trial_id: String,
}

fn default_private() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedInfo {
    pub repo: String,
    pub revision: String,
    #[serde(default = "default_private")]
    pub private: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub artifact_id: String,
    pub created_at: String,
    pub producer: ProducerInfo,
    pub portable: bool,
    pub task: TaskSpec,
    pub encoders: Vec<EncoderRef>,
    pub features: Vec<FeatureOp>,
    pub head: HeadConfig,
    pub dataset: DatasetRef,
    pub metrics: MetricsBlock,
    pub performance: PerformanceBlock,
    pub inference: InferenceConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep: Option<SweepRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub published: Option<PublishedInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderFeatureRef {
    pub encoder_id: String,
    pub pooling: Pooling,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureConfig {
    pub encoders: Vec<EncoderFeatureRef>,
    #[serde(default)]
    pub fusion: FusionMethod,
    #[serde(default)]
    pub ops: Vec<FeatureOp>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrialConfig {
    pub features: FeatureConfig,
    pub family: ModelFamily,
    pub backend: TrainerBackend,
    #[serde(serialize_with = "serialize_trial_params")]
    pub params: HashMap<String, serde_json::Value>,
}

fn serialize_trial_params<S: serde::Serializer>(
    params: &HashMap<String, serde_json::Value>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    params
        .iter()
        .collect::<std::collections::BTreeMap<_, _>>()
        .serialize(serializer)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CvInfo {
    pub splits: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrialLimits {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_threads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_memory_mb: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_limit_seconds: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TrialStatus {
    Ok,
    Failed,
    Pruned,
    Timeout,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TrainerBackend {
    Sklearn,
    Lightgbm,
    Xgboost,
    Rust,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Svc,
    Svr,
    LinearSvc,
    LinearSvr,
    Logreg,
    Ridge,
    Rf,
    Xgboost,
    Lightgbm,
    Knn,
    Mlp,
    Prototype,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum FusionMethod {
    #[default]
    None,
    Concat,
    WeightedConcat,
    Average,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum HeadLayout {
    Linear,
    KernelSvm,
    Knn,
    Prototype,
    Mlp,
    Trees,
    Lightgbm,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, try_from = "TrialResultDe")]
pub struct TrialResult {
    pub schema_version: u32,
    pub trial_id: String,
    pub status: TrialStatus,
    pub config: TrialConfig,
    pub config_hash: String,
    pub seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv: Option<CvInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<TrialLimits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_fingerprints: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_metrics: Option<HashMap<String, f64>>,
    /// Pooled validation thresholds in task.classes order, tuned for F1 or a requested target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_thresholds: Option<Vec<f64>>,
    /// Multilabel classes that fell back to 0.5 because no cut met the target.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unmet_labels: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_metrics_std: Option<HashMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cv_metrics_n_folds: Option<BTreeMap<String, u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub holdout_metrics: Option<HashMap<String, f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head_ms_p50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub head_ms_p95: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_ms_p50: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_ms_p95: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_rss_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit_seconds: Option<f64>,
    pub runtime: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Deserialize shape for [`TrialResult`]. Unknown fields are rejected here;
/// `try_from` then checks that fold-count keys are a subset of `cv_metrics`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrialResultDe {
    schema_version: u32,
    trial_id: String,
    status: TrialStatus,
    config: TrialConfig,
    config_hash: String,
    seed: u64,
    #[serde(default)]
    cv: Option<CvInfo>,
    #[serde(default)]
    limits: Option<TrialLimits>,
    #[serde(default)]
    encoder_fingerprints: Option<Vec<String>>,
    #[serde(default)]
    cv_metrics: Option<HashMap<String, f64>>,
    label_thresholds: Option<Vec<f64>>,
    #[serde(default)]
    unmet_labels: Vec<String>,
    #[serde(default)]
    cv_metrics_std: Option<HashMap<String, f64>>,
    #[serde(default, deserialize_with = "optional_fold_counts")]
    cv_metrics_n_folds: Option<BTreeMap<String, u32>>,
    #[serde(default)]
    holdout_metrics: Option<HashMap<String, f64>>,
    #[serde(default)]
    head_bytes: Option<u64>,
    #[serde(default)]
    artifact_bytes: Option<u64>,
    #[serde(default)]
    head_ms_p50: Option<f64>,
    #[serde(default)]
    head_ms_p95: Option<f64>,
    #[serde(default)]
    encoder_ms_p50: Option<f64>,
    #[serde(default)]
    encoder_ms_p95: Option<f64>,
    #[serde(default)]
    hardware_profile: Option<String>,
    #[serde(default)]
    peak_rss_mb: Option<f64>,
    #[serde(default)]
    fit_seconds: Option<f64>,
    runtime: String,
    #[serde(default)]
    error: Option<String>,
}

impl TryFrom<TrialResultDe> for TrialResult {
    type Error = String;

    fn try_from(raw: TrialResultDe) -> Result<Self, Self::Error> {
        fold_keys_are_subset(&raw.cv_metrics, &raw.cv_metrics_n_folds)?;
        Ok(Self {
            schema_version: raw.schema_version,
            trial_id: raw.trial_id,
            status: raw.status,
            config: raw.config,
            config_hash: raw.config_hash,
            seed: raw.seed,
            cv: raw.cv,
            limits: raw.limits,
            encoder_fingerprints: raw.encoder_fingerprints,
            cv_metrics: raw.cv_metrics,
            label_thresholds: raw.label_thresholds,
            unmet_labels: raw.unmet_labels,
            cv_metrics_std: raw.cv_metrics_std,
            cv_metrics_n_folds: raw.cv_metrics_n_folds,
            holdout_metrics: raw.holdout_metrics,
            head_bytes: raw.head_bytes,
            artifact_bytes: raw.artifact_bytes,
            head_ms_p50: raw.head_ms_p50,
            head_ms_p95: raw.head_ms_p95,
            encoder_ms_p50: raw.encoder_ms_p50,
            encoder_ms_p95: raw.encoder_ms_p95,
            hardware_profile: raw.hardware_profile,
            peak_rss_mb: raw.peak_rss_mb,
            fit_seconds: raw.fit_seconds,
            runtime: raw.runtime,
            error: raw.error,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepBudget {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_trials: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_minutes: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepSearch {
    pub backend: String,
    pub seed: u64,
    pub cv: CvInfo,
    pub budget: SweepBudget,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepHardware {
    pub profile: String,
    pub executor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepTrialCounts {
    pub ok: u32,
    pub failed: u32,
    pub pruned: u32,
}

/// Concrete segmentation features selected for a fitted head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PixelFeatures {
    Patch,
    Filters,
    #[serde(rename = "filters+dinov2")]
    FiltersDinov2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepSummary {
    pub schema_version: u32,
    pub sweep_id: String,
    pub started_at: String,
    pub finished_at: String,
    pub dataset: DatasetRef,
    pub task: TaskSpec,
    pub search: SweepSearch,
    pub objectives: HashMap<String, f64>,
    pub hardware: SweepHardware,
    pub n_trials: SweepTrialCounts,
    pub best_trial_id: String,
    pub pareto_trial_ids: Vec<String>,
    pub trials_file: String,
    /// Resolved feature set for segmentation searches. Older patch runs omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_features: Option<PixelFeatures>,
    /// Winner's out-of-fold operating point. Absent when the sweep did not ask for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_threshold: Option<DecisionThreshold>,
    /// Multilabel classes for which the winning trial could not meet the target.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmet_labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prediction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<serde_json::Value>,
    pub score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<HashMap<String, f64>>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    Maximize,
    Minimize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDef {
    #[serde(deserialize_with = "non_empty_string")]
    pub name: String,
    #[serde(deserialize_with = "non_empty_vec")]
    pub tasks: Vec<TaskType>,
    pub direction: MetricDirection,
    /// Required pair. Each endpoint is null when that side is unbounded.
    pub range: (Option<f64>, Option<f64>),
    pub needs_proba: bool,
    pub needs_scores: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemMetricDef {
    #[serde(deserialize_with = "non_empty_string")]
    pub name: String,
    pub direction: MetricDirection,
    #[serde(deserialize_with = "non_empty_string")]
    pub unit: String,
    pub needs_proba: bool,
    pub needs_scores: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub description: Option<String>,
}

/// One registered primary metric per task type. The sweeper reads this when
/// the task does not name `primary_metric`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DefaultPrimary {
    #[serde(deserialize_with = "non_empty_string")]
    pub classification: String,
    /// Older registry overrides can omit this task.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub multilabel: Option<String>,
    #[serde(deserialize_with = "non_empty_string")]
    pub regression: String,
    #[serde(deserialize_with = "non_empty_string")]
    pub reranking: String,
    #[serde(deserialize_with = "non_empty_string")]
    pub relevance_scoring: String,
    #[serde(deserialize_with = "non_empty_string")]
    pub quality_scoring: String,
    #[serde(deserialize_with = "non_empty_string")]
    pub anomaly_detection: String,
    #[serde(deserialize_with = "non_empty_string")]
    pub similarity: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsRegistry {
    /// Kept so `contracts/metrics.json` stays self-describing.
    /// Omitted is fine; null and empty are not.
    #[serde(
        rename = "$schema",
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub schema: Option<String>,
    #[serde(
        rename = "$id",
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub id: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub title: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_non_empty_string"
    )]
    pub description: Option<String>,
    /// Exactly 1. There is no default, so a missing field is rejected.
    #[serde(deserialize_with = "schema_version_one")]
    pub schema_version: u32,
    #[serde(deserialize_with = "non_empty_vec")]
    pub metrics: Vec<MetricDef>,
    pub system_metrics: Vec<SystemMetricDef>,
    #[serde(deserialize_with = "optimize_for_aliases")]
    pub optimize_for_aliases: HashMap<String, Vec<String>>,
    pub default_primary: DefaultPrimary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassScore {
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub support: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfusionMatrixReport {
    #[serde(deserialize_with = "non_empty_string_list")]
    pub labels: Vec<String>,
    pub counts: Vec<Vec<u64>>,
    pub normalized_true: Vec<Vec<f64>>,
    pub normalized_pred: Vec<Vec<f64>>,
    pub normalized_all: Vec<Vec<f64>>,
}

/// V7 evaluation artifact. `metrics` and `per_class` are open maps; the
/// objects around them are closed. `schema_version` is exactly 1.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsReport {
    #[serde(deserialize_with = "schema_version_one")]
    pub schema_version: u32,
    #[serde(deserialize_with = "non_empty_keys")]
    pub metrics: HashMap<String, f64>,
    pub confusion_matrix: ConfusionMatrixReport,
    #[serde(deserialize_with = "non_empty_keys")]
    pub per_class: HashMap<String, ClassScore>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenSetItem {
    pub item_id: String,
    pub content_sha256: String,
    pub raw_input_path: String,
    pub preprocessed_tensors_path: String,
    pub reference_embedding_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParityThresholds {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_cosine_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_to_end_cosine_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_to_end_cosine_hard_fail: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldenSet {
    pub schema_version: u32,
    pub encoder: String,
    pub encoder_fingerprint: String,
    pub items: Vec<GoldenSetItem>,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parity_thresholds: Option<ParityThresholds>,
}

fn default_runtime() -> String {
    "auto".to_string()
}

fn default_device() -> String {
    "auto".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectDataset {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectEmbed {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoders: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pooling: Option<Vec<String>>,
    #[serde(default = "default_device")]
    pub device: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectBudget {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_trials: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_minutes: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectSweep {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub families: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<ProjectBudget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backends: Option<HashMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimize_for: Option<HashMap<String, f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectFeatures {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normalize: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pca: Option<Vec<Option<i64>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectExport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub onnx: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectCompute {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_threads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_memory: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_budget: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectConfig {
    pub schema_version: u32,
    #[serde(default = "default_runtime")]
    pub runtime: String,
    pub project: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset: Option<ProjectDataset>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed: Option<ProjectEmbed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<ProjectFeatures>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep: Option<ProjectSweep>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub export: Option<ProjectExport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute: Option<ProjectCompute>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheShardMetadata {
    pub schema_version: String,
    pub fingerprint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheShardTensors {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vectors: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keys: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheShard {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub safetensors_metadata: Option<CacheShardMetadata>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensors: Option<CacheShardTensors>,
}

fn deserialize_schema_version_1<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u32::deserialize(deserializer)?;
    if value != 1 {
        return Err(serde::de::Error::custom("schema_version must be 1"));
    }
    Ok(value)
}

fn is_benchmark_id(value: &str) -> bool {
    let Some((group, name)) = value.split_once('/') else {
        return false;
    };
    let group_ok = !group.is_empty() && group.chars().all(|c| c.is_ascii_lowercase() || c == '_');
    let name_ok = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
    group_ok && name_ok
}

fn deserialize_benchmark_id<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if !is_benchmark_id(&value) {
        return Err(serde::de::Error::custom("invalid benchmark id"));
    }
    Ok(value)
}

fn is_hf_id(value: &str) -> bool {
    let Some((org, name)) = value.split_once('/') else {
        return false;
    };
    let ok = |part: &str| {
        !part.is_empty()
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
    };
    ok(org) && ok(name)
}

fn is_revision(value: &str) -> bool {
    value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn default_protocol() -> BenchmarkProtocol {
    BenchmarkProtocol::Full
}

fn default_split() -> SplitSpec {
    SplitSpec::Official(OfficialSplit {
        kind: OfficialKind::Official,
    })
}

fn values_are_unique<T: PartialEq>(values: &[T]) -> bool {
    values
        .iter()
        .enumerate()
        .all(|(index, value)| values[..index].iter().all(|earlier| earlier != value))
}

fn deserialize_non_empty_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if value.is_empty() {
        return Err(serde::de::Error::custom("string must be non-empty"));
    }
    Ok(value)
}

fn deserialize_non_empty_strings<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Vec::<String>::deserialize(deserializer)?;
    if values.is_empty() || values.iter().any(String::is_empty) {
        return Err(serde::de::Error::custom(
            "expected a non-empty list of strings",
        ));
    }
    Ok(values)
}

fn deserialize_unique_non_empty_strings<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = deserialize_non_empty_strings(deserializer)?;
    if !values_are_unique(&values) {
        return Err(serde::de::Error::custom("items must be unique"));
    }
    Ok(values)
}

fn deserialize_optional_unique_strings<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // `default` supplies None when the key is absent. Explicit null is not None.
    let values = Vec::<String>::deserialize(deserializer)?;
    if values.is_empty() || values.iter().any(String::is_empty) || !values_are_unique(&values) {
        return Err(serde::de::Error::custom(
            "expected a unique list of non-empty strings",
        ));
    }
    Ok(Some(values))
}

fn is_hf_split(value: &str) -> bool {
    // Alphanumeric, underscore, and hyphen only. Newlines and other whitespace
    // fail the character class, including a trailing newline.
    !value.is_empty()
        && !value.chars().any(char::is_whitespace)
        && value.split('+').all(|part| {
            !part.is_empty()
                && part
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
        })
}

/// Required JSON key that may be null. `Option<f64>` would also accept a missing key.
#[derive(Debug)]
struct RequiredF64(Option<f64>);

impl<'de> Deserialize<'de> for RequiredF64 {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = Option<f64>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a number or null")
            }

            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
                Ok(Some(value))
            }

            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(Some(value as f64))
            }

            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(Some(value as f64))
            }
        }
        // deserialize_any, not Option: a missing key must fail. Option would
        // accept it because serde's missing-field deserializer yields None.
        Ok(RequiredF64(deserializer.deserialize_any(Visitor)?))
    }
}

fn deserialize_unique_json_safe_pos<'de, D>(
    deserializer: D,
    what: &str,
) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Vec::<u64>::deserialize(deserializer)?;
    if values.is_empty()
        || values
            .iter()
            .any(|value| *value < 1 || *value > JSON_SAFE_INT_MAX)
        || !values_are_unique(&values)
    {
        return Err(serde::de::Error::custom(format!(
            "{what} must be unique integers between 1 and 9007199254740991"
        )));
    }
    Ok(values)
}

fn deserialize_threads<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_json_safe_pos(deserializer, "threads")
}

fn deserialize_fewshot_k<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_unique_json_safe_pos(deserializer, "k")
}

/// Largest integer JSON can round-trip. This is 2^53-1, not Rust `u64::MAX`.
const JSON_SAFE_INT_MAX: u64 = 9_007_199_254_740_991;

fn deserialize_json_safe_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u64::deserialize(deserializer)?;
    if value > JSON_SAFE_INT_MAX {
        return Err(serde::de::Error::custom(
            "integer is above 9007199254740991",
        ));
    }
    Ok(value)
}

fn deserialize_unique_u64<'de, D>(deserializer: D) -> Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Vec::<u64>::deserialize(deserializer)?;
    if values.is_empty()
        || values.iter().any(|value| *value > JSON_SAFE_INT_MAX)
        || !values_are_unique(&values)
    {
        return Err(serde::de::Error::custom(
            "seeds must be unique integers <= 9007199254740991",
        ));
    }
    Ok(values)
}

fn deserialize_json_safe_pos<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u64::deserialize(deserializer)?;
    if !(1..=JSON_SAFE_INT_MAX).contains(&value) {
        return Err(serde::de::Error::custom(
            "integer must be between 1 and 9007199254740991",
        ));
    }
    Ok(value)
}

fn deserialize_optional_json_safe_pos<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // `default` supplies None when the key is absent. Explicit null is not a u64.
    let value = u64::deserialize(deserializer)?;
    if !(1..=JSON_SAFE_INT_MAX).contains(&value) {
        return Err(serde::de::Error::custom(
            "integer must be between 1 and 9007199254740991",
        ));
    }
    Ok(Some(value))
}

fn deserialize_compare<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let values = Vec::<String>::deserialize(deserializer)?;
    if values.iter().any(String::is_empty) || !values_are_unique(&values) {
        return Err(serde::de::Error::custom(
            "compare entries must be unique and non-empty",
        ));
    }
    for key in [
        "encoder_ms_p50",
        "head_ms_p50",
        "end_to_end_ms_p50",
        "artifact_bytes",
        "head_bytes",
    ] {
        if !values.iter().any(|item| item == key) {
            return Err(serde::de::Error::custom(format!(
                "report.compare missing {key}"
            )));
        }
    }
    Ok(values)
}

fn deserialize_folds<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let folds = u64::deserialize(deserializer)?;
    if !(2..=JSON_SAFE_INT_MAX).contains(&folds) {
        return Err(serde::de::Error::custom(
            "folds must be between 2 and 9007199254740991",
        ));
    }
    Ok(folds)
}

fn deserialize_bytes_per_kb<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u32::deserialize(deserializer)?;
    if value != 1000 {
        return Err(serde::de::Error::custom("bytes_per_kb must be 1000"));
    }
    Ok(value)
}

fn deserialize_bytes_per_kib<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u32::deserialize(deserializer)?;
    if value != 1024 {
        return Err(serde::de::Error::custom("bytes_per_kib must be 1024"));
    }
    Ok(value)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum LicenseClass {
    Permissive,
    ResearchOnly,
    NonCommercial,
    Restricted,
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SamplingMethod {
    Stratified,
    Random,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum PredictionMode {
    Predict,
    ArgmaxProba,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkProtocol {
    Full,
    Mteb,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum OfficialKind {
    #[serde(rename = "official")]
    Official,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum CvFoldsKind {
    #[serde(rename = "cv_folds")]
    CvFolds,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OfficialSplit {
    pub kind: OfficialKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CvFoldsSplit {
    pub kind: CvFoldsKind,
    pub fold_column: String,
    #[serde(deserialize_with = "deserialize_folds")]
    pub folds: u64,
}

/// Untagged so each variant's `deny_unknown_fields` is enforced.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum SplitSpec {
    Official(OfficialSplit),
    CvFolds(CvFoldsSplit),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum ColumnValue {
    Name(String),
    Names(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraFile {
    pub repo: String,
    pub revision: String,
    pub path: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkDataset {
    pub hf_id: String,
    pub revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_names: Option<Vec<String>>,
    pub split: SplitSpec,
    pub split_map: HashMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<HashMap<String, ColumnValue>>,
    pub license: String,
    pub license_class: LicenseClass,
    pub benchmark_only: bool,
    pub gated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checksums: Option<HashMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_files: Option<Vec<ExtraFile>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkDatasetDe {
    hf_id: String,
    revision: String,
    #[serde(default, deserialize_with = "deserialize_some")]
    config_name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    config_names: Option<Vec<String>>,
    #[serde(default = "default_split")]
    split: SplitSpec,
    split_map: HashMap<String, String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    columns: Option<HashMap<String, ColumnValue>>,
    license: String,
    license_class: LicenseClass,
    benchmark_only: bool,
    gated: bool,
    #[serde(default, deserialize_with = "deserialize_some")]
    checksums: Option<HashMap<String, String>>,
    #[serde(default, deserialize_with = "deserialize_some")]
    extra_files: Option<Vec<ExtraFile>>,
    #[serde(default, deserialize_with = "deserialize_some")]
    notes: Option<String>,
}

impl<'de> Deserialize<'de> for BenchmarkDataset {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = BenchmarkDatasetDe::deserialize(deserializer)?;
        if !is_hf_id(&raw.hf_id) {
            return Err(serde::de::Error::custom("invalid hf_id"));
        }
        if !is_revision(&raw.revision) {
            return Err(serde::de::Error::custom("invalid revision"));
        }
        if raw.license.is_empty() {
            return Err(serde::de::Error::custom("license must be non-empty"));
        }
        if raw.split_map.is_empty() || raw.split_map.keys().any(String::is_empty) {
            return Err(serde::de::Error::custom("split_map keys must be non-empty"));
        }
        if raw.split_map.values().any(|split| !is_hf_split(split)) {
            return Err(serde::de::Error::custom(
                "split_map values must be Hugging Face split expressions joined with +",
            ));
        }
        if matches!(
            raw.license_class,
            LicenseClass::ResearchOnly | LicenseClass::NonCommercial | LicenseClass::Restricted
        ) && !raw.benchmark_only
        {
            return Err(serde::de::Error::custom(
                "benchmark_only must be true for research_only, non_commercial, and restricted",
            ));
        }
        if let Some(names) = &raw.config_names {
            if names.is_empty() || names.iter().any(String::is_empty) || !values_are_unique(names) {
                return Err(serde::de::Error::custom(
                    "config_names must be unique and non-empty",
                ));
            }
        }
        if let Some(columns) = &raw.columns {
            for (role, column) in columns {
                if role.is_empty() {
                    return Err(serde::de::Error::custom("column roles must be non-empty"));
                }
                let empty = match column {
                    ColumnValue::Name(name) => name.is_empty(),
                    ColumnValue::Names(names) => {
                        names.is_empty() || names.iter().any(String::is_empty)
                    }
                };
                if empty {
                    return Err(serde::de::Error::custom("column names must be non-empty"));
                }
            }
        }
        if let Some(checksums) = &raw.checksums {
            if checksums.keys().any(String::is_empty) {
                return Err(serde::de::Error::custom("checksums keys must be non-empty"));
            }
            for digest in checksums.values() {
                if !is_sha256(digest) {
                    return Err(serde::de::Error::custom(
                        "checksums values must be lowercase sha256 hex",
                    ));
                }
            }
        }
        if let Some(files) = &raw.extra_files {
            for file in files {
                if !is_hf_id(&file.repo) || !is_revision(&file.revision) || file.path.is_empty() {
                    return Err(serde::de::Error::custom("invalid extra_files entry"));
                }
                if let Some(digest) = &file.sha256 {
                    if !is_sha256(digest) {
                        return Err(serde::de::Error::custom(
                            "extra_files.sha256 must be sha256",
                        ));
                    }
                }
            }
        }
        Ok(BenchmarkDataset {
            hf_id: raw.hf_id,
            revision: raw.revision,
            config_name: raw.config_name,
            config_names: raw.config_names,
            split: raw.split,
            split_map: raw.split_map,
            columns: raw.columns,
            license: raw.license,
            license_class: raw.license_class,
            benchmark_only: raw.benchmark_only,
            gated: raw.gated,
            checksums: raw.checksums,
            extra_files: raw.extra_files,
            notes: raw.notes,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkTask {
    #[serde(rename = "type")]
    pub task_type: TaskType,
    #[serde(deserialize_with = "deserialize_non_empty_string")]
    pub primary_metric: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_unique_strings"
    )]
    pub secondary_metrics: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepBudgetLimit {
    #[serde(deserialize_with = "deserialize_json_safe_pos")]
    pub max_trials: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkSweep {
    #[serde(deserialize_with = "deserialize_non_empty_strings")]
    pub families: Vec<String>,
    pub budget: SweepBudgetLimit,
    #[serde(deserialize_with = "deserialize_json_safe_u64")]
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkHardware {
    #[serde(deserialize_with = "deserialize_non_empty_string")]
    pub embed: String,
    #[serde(deserialize_with = "deserialize_non_empty_string")]
    pub latency: String,
    #[serde(deserialize_with = "deserialize_threads")]
    pub threads: Vec<u64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkBaseline {
    pub name: String,
    pub metric: String,
    pub value: Option<f64>,
    pub verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkBaselineDe {
    name: String,
    metric: String,
    value: RequiredF64,
    verified: bool,
    #[serde(default)]
    source: Option<String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    notes: Option<String>,
}

impl<'de> Deserialize<'de> for BenchmarkBaseline {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = BenchmarkBaselineDe::deserialize(deserializer)?;
        if raw.name.is_empty() || raw.metric.is_empty() {
            return Err(serde::de::Error::custom(
                "baseline name and metric are required",
            ));
        }
        // A present source must contain a non-whitespace character, including
        // when value is null. Null or absent source is allowed only then.
        if let Some(source) = raw.source.as_deref() {
            if source.chars().all(char::is_whitespace) {
                return Err(serde::de::Error::custom(
                    "source must be a non-blank string or null",
                ));
            }
        } else if raw.value.0.is_some() {
            return Err(serde::de::Error::custom(
                "source is required when value is non-null",
            ));
        }
        Ok(BenchmarkBaseline {
            name: raw.name,
            metric: raw.metric,
            value: raw.value.0,
            verified: raw.verified,
            source: raw.source,
            notes: raw.notes,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkParity {
    #[serde(deserialize_with = "deserialize_non_empty_string")]
    pub reference_backend: String,
    #[serde(deserialize_with = "deserialize_non_empty_string")]
    pub candidate_backend: String,
    #[serde(deserialize_with = "deserialize_non_empty_strings")]
    pub families: Vec<String>,
    #[serde(deserialize_with = "deserialize_non_empty_string")]
    pub tolerances: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkReport {
    #[serde(deserialize_with = "deserialize_compare")]
    pub compare: Vec<String>,
}

/// Total cap, or one role's count. Integers serialize as integers.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum RoleCap {
    Count(u64),
    PerClass { per_class: u64 },
}

/// `max_items` is an integer total or a role map. Untagged so an int stays an int.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum MaxItems {
    Total(u64),
    ByRole(BTreeMap<String, RoleCap>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RoleCapDe {
    Count(u64),
    PerClass(PerClassDe),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PerClassDe {
    per_class: u64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MaxItemsDe {
    Total(u64),
    ByRole(BTreeMap<String, RoleCapDe>),
}

fn json_safe_pos(value: u64, what: &str) -> Result<u64, String> {
    if !(1..=JSON_SAFE_INT_MAX).contains(&value) {
        return Err(format!(
            "{what} must be an integer between 1 and {JSON_SAFE_INT_MAX}"
        ));
    }
    Ok(value)
}

impl TryFrom<MaxItemsDe> for MaxItems {
    type Error = String;

    fn try_from(raw: MaxItemsDe) -> Result<Self, Self::Error> {
        match raw {
            MaxItemsDe::Total(value) => Ok(MaxItems::Total(json_safe_pos(value, "integer")?)),
            MaxItemsDe::ByRole(map) => {
                if map.is_empty() {
                    return Err("max_items mapping is empty".to_string());
                }
                let mut roles = BTreeMap::new();
                for (role, spec) in map {
                    if role.is_empty() {
                        return Err("max_items role keys must be non-empty".to_string());
                    }
                    let cap = match spec {
                        RoleCapDe::Count(value) => {
                            RoleCap::Count(json_safe_pos(value, &format!("max_items {role}"))?)
                        }
                        RoleCapDe::PerClass(spec) => RoleCap::PerClass {
                            per_class: json_safe_pos(
                                spec.per_class,
                                &format!("max_items {role} per_class"),
                            )?,
                        },
                    };
                    roles.insert(role, cap);
                }
                Ok(MaxItems::ByRole(roles))
            }
        }
    }
}

impl<'de> Deserialize<'de> for MaxItems {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = MaxItemsDe::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

fn deserialize_optional_max_items<'de, D>(deserializer: D) -> Result<Option<MaxItems>, D::Error>
where
    D: Deserializer<'de>,
{
    // Absent uses `default`. Explicit null is not a total or a mapping.
    Ok(Some(MaxItems::deserialize(deserializer)?))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkTier {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_max_items"
    )]
    pub max_items: Option<MaxItems>,
    pub sampling: SamplingMethod,
    #[serde(deserialize_with = "deserialize_json_safe_u64")]
    pub seed: u64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkTiers {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smoke: Option<BenchmarkTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nightly: Option<BenchmarkTier>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full: Option<BenchmarkTier>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkTiersDe {
    #[serde(default, deserialize_with = "deserialize_some")]
    smoke: Option<BenchmarkTier>,
    #[serde(default, deserialize_with = "deserialize_some")]
    nightly: Option<BenchmarkTier>,
    #[serde(default, deserialize_with = "deserialize_some")]
    full: Option<BenchmarkTier>,
}

impl<'de> Deserialize<'de> for BenchmarkTiers {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = BenchmarkTiersDe::deserialize(deserializer)?;
        if raw.smoke.is_none() && raw.nightly.is_none() && raw.full.is_none() {
            return Err(serde::de::Error::custom(
                "tiers needs smoke, nightly, or full",
            ));
        }
        Ok(BenchmarkTiers {
            smoke: raw.smoke,
            nightly: raw.nightly,
            full: raw.full,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkFewshot {
    #[serde(deserialize_with = "deserialize_fewshot_k")]
    pub k: Vec<u64>,
    #[serde(deserialize_with = "deserialize_unique_u64")]
    pub seeds: Vec<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct G6Size {
    #[serde(deserialize_with = "deserialize_bytes_per_kb")]
    pub bytes_per_kb: u32,
    #[serde(deserialize_with = "deserialize_bytes_per_kib")]
    pub bytes_per_kib: u32,
    #[serde(deserialize_with = "deserialize_json_safe_u64")]
    pub head_bytes_kb: u64,
    #[serde(deserialize_with = "deserialize_json_safe_u64")]
    pub head_bytes_kib: u64,
    #[serde(deserialize_with = "deserialize_json_safe_u64")]
    pub artifact_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(deny_unknown_fields)]
pub struct G6Reference {
    pub prediction: Vec<PredictionMode>,
    pub headline: PredictionMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoder_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pooling: Option<Pooling>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_per_class: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_per_class: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeats: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seeds: Option<Vec<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_pins: Option<HashMap<String, String>>,
    pub size: G6Size,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct G6ReferenceDe {
    prediction: Vec<PredictionMode>,
    headline: PredictionMode,
    #[serde(default, deserialize_with = "deserialize_some")]
    preset: Option<String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    encoder_model_id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    encoder_revision: Option<String>,
    #[serde(default, deserialize_with = "deserialize_some")]
    pooling: Option<Pooling>,
    #[serde(default, deserialize_with = "deserialize_optional_json_safe_pos")]
    train_per_class: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_optional_json_safe_pos")]
    test_per_class: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_optional_json_safe_pos")]
    repeats: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_some")]
    seeds: Option<Vec<u64>>,
    #[serde(default, deserialize_with = "deserialize_some")]
    runtime_pins: Option<HashMap<String, String>>,
    size: G6Size,
    #[serde(default, deserialize_with = "deserialize_some")]
    notes: Option<String>,
}

impl<'de> Deserialize<'de> for G6Reference {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = G6ReferenceDe::deserialize(deserializer)?;
        if raw.prediction.is_empty()
            || !values_are_unique(&raw.prediction)
            || !raw.prediction.contains(&raw.headline)
        {
            return Err(serde::de::Error::custom(
                "headline must be one of prediction",
            ));
        }
        if let Some(seeds) = &raw.seeds {
            if seeds.is_empty()
                || seeds.iter().any(|value| *value > JSON_SAFE_INT_MAX)
                || !values_are_unique(seeds)
            {
                return Err(serde::de::Error::custom(
                    "g6 seeds must be unique integers <= 9007199254740991",
                ));
            }
        }
        if let Some(preset) = &raw.preset {
            if preset.is_empty() {
                return Err(serde::de::Error::custom("preset must be non-empty"));
            }
        }
        if let Some(model_id) = &raw.encoder_model_id {
            if model_id.is_empty() {
                return Err(serde::de::Error::custom(
                    "encoder_model_id must be non-empty",
                ));
            }
        }
        if let Some(pins) = &raw.runtime_pins {
            if pins.keys().any(String::is_empty) || pins.values().any(String::is_empty) {
                return Err(serde::de::Error::custom(
                    "runtime_pins keys and values must be non-empty",
                ));
            }
        }
        if let Some(revision) = &raw.encoder_revision {
            if !is_revision(revision) {
                return Err(serde::de::Error::custom("invalid g6 encoder_revision"));
            }
        }
        Ok(G6Reference {
            prediction: raw.prediction,
            headline: raw.headline,
            preset: raw.preset,
            encoder_model_id: raw.encoder_model_id,
            encoder_revision: raw.encoder_revision,
            pooling: raw.pooling,
            train_per_class: raw.train_per_class,
            test_per_class: raw.test_per_class,
            repeats: raw.repeats,
            seeds: raw.seeds,
            runtime_pins: raw.runtime_pins,
            size: raw.size,
            notes: raw.notes,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields, try_from = "BenchmarkConfigDe")]
pub struct BenchmarkConfig {
    #[serde(deserialize_with = "deserialize_schema_version_1")]
    pub schema_version: u32,
    #[serde(deserialize_with = "deserialize_benchmark_id")]
    pub id: String,
    #[serde(default = "default_protocol")]
    pub protocol: BenchmarkProtocol,
    pub dataset: BenchmarkDataset,
    pub task: BenchmarkTask,
    #[serde(deserialize_with = "deserialize_unique_non_empty_strings")]
    pub encoders: Vec<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_unique_strings"
    )]
    pub pending_encoders: Option<Vec<String>>,
    pub sweep: BenchmarkSweep,
    pub hardware: BenchmarkHardware,
    pub baselines: Vec<BenchmarkBaseline>,
    pub parity: BenchmarkParity,
    pub report: BenchmarkReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<BenchmarkTiers>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fewshot: Option<BenchmarkFewshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g6: Option<G6Reference>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkConfigDe {
    #[serde(deserialize_with = "deserialize_schema_version_1")]
    schema_version: u32,
    #[serde(deserialize_with = "deserialize_benchmark_id")]
    id: String,
    #[serde(default = "default_protocol")]
    protocol: BenchmarkProtocol,
    dataset: BenchmarkDataset,
    task: BenchmarkTask,
    #[serde(deserialize_with = "deserialize_unique_non_empty_strings")]
    encoders: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_optional_unique_strings")]
    pending_encoders: Option<Vec<String>>,
    sweep: BenchmarkSweep,
    hardware: BenchmarkHardware,
    baselines: Vec<BenchmarkBaseline>,
    parity: BenchmarkParity,
    report: BenchmarkReport,
    #[serde(default, deserialize_with = "deserialize_some")]
    tiers: Option<BenchmarkTiers>,
    #[serde(default, deserialize_with = "deserialize_some")]
    fewshot: Option<BenchmarkFewshot>,
    #[serde(default, deserialize_with = "deserialize_some")]
    g6: Option<G6Reference>,
}

impl TryFrom<BenchmarkConfigDe> for BenchmarkConfig {
    type Error = String;

    fn try_from(raw: BenchmarkConfigDe) -> Result<Self, Self::Error> {
        if let Some(pending) = &raw.pending_encoders {
            if pending.iter().any(|name| !raw.encoders.contains(name)) {
                return Err("pending_encoders must be a subset of encoders".to_string());
            }
        }
        if let Some(tiers) = &raw.tiers {
            let known: HashSet<&str> = raw.dataset.split_map.keys().map(String::as_str).collect();
            for tier in [
                tiers.smoke.as_ref(),
                tiers.nightly.as_ref(),
                tiers.full.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                let Some(MaxItems::ByRole(map)) = &tier.max_items else {
                    continue;
                };
                let mut extra: Vec<&str> = map
                    .keys()
                    .filter(|role| !known.contains(role.as_str()))
                    .map(String::as_str)
                    .collect();
                extra.sort_unstable();
                if !extra.is_empty() {
                    return Err(format!(
                        "max_items names splits that are not in split_map: {}",
                        extra.join(", ")
                    ));
                }
            }
        }
        Ok(BenchmarkConfig {
            schema_version: raw.schema_version,
            id: raw.id,
            protocol: raw.protocol,
            dataset: raw.dataset,
            task: raw.task,
            encoders: raw.encoders,
            pending_encoders: raw.pending_encoders,
            sweep: raw.sweep,
            hardware: raw.hardware,
            baselines: raw.baselines,
            parity: raw.parity,
            report: raw.report,
            tiers: raw.tiers,
            fewshot: raw.fewshot,
            g6: raw.g6,
        })
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SuiteName {
    Smoke,
    Nightly,
    Full,
    Mteb,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SuiteTier {
    Smoke,
    Nightly,
    Full,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuiteMember {
    #[serde(deserialize_with = "deserialize_benchmark_id")]
    pub id: String,
    pub tier: SuiteTier,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptionalMember {
    #[serde(deserialize_with = "deserialize_benchmark_id")]
    pub id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkSuite {
    #[serde(deserialize_with = "deserialize_schema_version_1")]
    pub schema_version: u32,
    pub suite: SuiteName,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub description: Option<String>,
    pub members: Vec<SuiteMember>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub optional: Option<Vec<OptionalMember>>,
}

const K_MAX: u64 = 2_147_483_647;
/// sklearn `random_state` range.
const SEED_MAX: u64 = 4_294_967_295;

/// How a split assigns items to folds or to holdout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitStrategy {
    Random,
    Stratified,
    Group,
    StratifiedGroup,
}

/// Where a holdout split came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldoutSource {
    Generated,
    ItemsSplitColumn,
}

/// Which items a k-fold file lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SplitPool {
    #[serde(rename = "holdout.train")]
    HoldoutTrain,
    #[serde(rename = "all")]
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HoldoutKind {
    #[serde(rename = "holdout")]
    Holdout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KFoldKind {
    #[serde(rename = "kfold")]
    KFold,
}

/// One holdout entry. Unknown fields are rejected.
///
/// Cross-field rules (generated fraction, column source) run when the
/// enclosing [`SplitsManifest`] is deserialized.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoldoutSplit {
    pub kind: HoldoutKind,
    pub source: HoldoutSource,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub strategy: Option<SplitStrategy>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub test_fraction: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_seed"
    )]
    pub seed: Option<u64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub group_column: Option<String>,
}

/// One k-fold entry. Unknown fields are rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KFoldSplit {
    pub kind: KFoldKind,
    #[serde(deserialize_with = "deserialize_k")]
    pub k: u32,
    pub strategy: SplitStrategy,
    #[serde(deserialize_with = "deserialize_seed")]
    pub seed: u64,
    pub pool: SplitPool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_some"
    )]
    pub group_column: Option<String>,
}

/// Untagged so each variant struct's `deny_unknown_fields` is enforced.
/// Internally tagged enums ignore unknown fields inside the variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SplitEntry {
    Holdout(HoldoutSplit),
    KFold(KFoldSplit),
}

/// `splits/splits.json`, matching `contracts/schemas/splits_manifest.json`.
///
/// Optional fields are omitted, never written as null. A document that fails
/// the schema is `split.manifest_invalid`. `split.manifest_mismatch` is a
/// mismatch between manifest entries and the split file set, including a
/// k-fold `pool` of `holdout.train` with no holdout entry. Arrow fields
/// `item_id`, `fold`, and `split` are non-nullable (`nullable=false`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitsManifest {
    #[serde(deserialize_with = "deserialize_integral_schema_version_1")]
    pub schema_version: u32,
    #[serde(deserialize_with = "deserialize_dataset_version")]
    pub dataset_version: String,
    #[serde(deserialize_with = "deserialize_splits")]
    pub splits: BTreeMap<String, SplitEntry>,
}

fn deserialize_integral_schema_version_1<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    let parsed = u64_from_json(&value, 1, 1, "schema_version").map_err(serde::de::Error::custom)?;
    Ok(parsed as u32)
}

/// Reject explicit null. A missing field uses `#[serde(default)]` and never calls this.
fn deserialize_some<'de, T, D>(deserializer: D) -> Result<Option<T>, D::Error>
where
    T: DeserializeOwned,
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.is_null() {
        return Err(serde::de::Error::custom(
            "null is not allowed; omit the field",
        ));
    }
    serde_json::from_value(value)
        .map(Some)
        .map_err(serde::de::Error::custom)
}

fn deserialize_k<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    let parsed = u64_from_json(&value, 2, K_MAX, "k").map_err(serde::de::Error::custom)?;
    Ok(parsed as u32)
}

fn deserialize_seed<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    u64_from_json(&value, 0, SEED_MAX, "seed").map_err(serde::de::Error::custom)
}

fn deserialize_optional_seed<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    if value.is_null() {
        return Err(serde::de::Error::custom(
            "null is not allowed; omit the field",
        ));
    }
    u64_from_json(&value, 0, SEED_MAX, "seed")
        .map(Some)
        .map_err(serde::de::Error::custom)
}

fn u64_from_json(value: &serde_json::Value, min: u64, max: u64, what: &str) -> Result<u64, String> {
    let serde_json::Value::Number(number) = value else {
        return Err(format!("{what} must be an integer"));
    };
    let parsed = if let Some(unsigned) = number.as_u64() {
        unsigned
    } else if let Some(signed) = number.as_i64() {
        if signed < 0 {
            return Err(format!("{what} must be between {min} and {max}"));
        }
        signed as u64
    } else if let Some(float) = number.as_f64() {
        // JSON Schema treats a finite number with a zero fractional part as an integer.
        if !float.is_finite() || float < 0.0 || float.fract().abs() > 0.0 {
            return Err(format!("{what} must be an integer"));
        }
        float as u64
    } else {
        return Err(format!("{what} must be an integer"));
    };
    if parsed < min || parsed > max {
        return Err(format!("{what} must be between {min} and {max}"));
    }
    Ok(parsed)
}

fn deserialize_dataset_version<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if !is_dataset_version(&value) {
        return Err(serde::de::Error::custom(
            "dataset_version must match sha256:<64 lowercase hex digits>",
        ));
    }
    Ok(value)
}

fn deserialize_splits<'de, D>(deserializer: D) -> Result<BTreeMap<String, SplitEntry>, D::Error>
where
    D: Deserializer<'de>,
{
    let splits = BTreeMap::<String, SplitEntry>::deserialize(deserializer)?;
    validate_splits(&splits).map_err(serde::de::Error::custom)?;
    Ok(splits)
}

fn is_dataset_version(value: &str) -> bool {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_split_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if name == "splits" || bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    let [first, rest @ ..] = bytes else {
        return false;
    };
    is_name_start(*first) && rest.iter().copied().all(is_name_continue)
}

fn is_name_start(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit()
}

fn is_name_continue(byte: u8) -> bool {
    is_name_start(byte) || byte == b'_' || byte == b'-'
}

fn is_test_fraction(value: &str) -> bool {
    let Some(rest) = value.strip_prefix("0.") else {
        return false;
    };
    match rest.as_bytes() {
        [leading @ .., last] => {
            (b'1'..=b'9').contains(last) && leading.iter().all(u8::is_ascii_digit)
        }
        _ => false,
    }
}

fn check_seed(seed: u64) -> Result<(), String> {
    if seed > SEED_MAX {
        return Err("seed must be between 0 and 4294967295".to_string());
    }
    Ok(())
}

fn check_group_column(group_column: Option<&str>) -> Result<(), String> {
    if group_column.is_some_and(str::is_empty) {
        return Err("group_column must be a non-empty string".to_string());
    }
    Ok(())
}

fn validate_holdout(split: &HoldoutSplit) -> Result<(), String> {
    check_group_column(split.group_column.as_deref())?;
    if let Some(seed) = split.seed {
        check_seed(seed)?;
    }
    if let Some(fraction) = &split.test_fraction {
        if !is_test_fraction(fraction) {
            return Err("test_fraction must be a decimal string in (0, 1)".to_string());
        }
    }
    match split.source {
        HoldoutSource::Generated => {
            if split.strategy.is_none() || split.test_fraction.is_none() || split.seed.is_none() {
                return Err(
                    "generated holdout requires strategy, test_fraction, and seed".to_string(),
                );
            }
        }
        HoldoutSource::ItemsSplitColumn => {
            if split.test_fraction.is_some() {
                return Err("items_split_column holdout must not set test_fraction".to_string());
            }
        }
    }
    Ok(())
}

fn validate_kfold(split: &KFoldSplit) -> Result<(), String> {
    if split.k < 2 || u64::from(split.k) > K_MAX {
        return Err("k must be between 2 and 2147483647".to_string());
    }
    check_seed(split.seed)?;
    check_group_column(split.group_column.as_deref())?;
    Ok(())
}

fn validate_splits(splits: &BTreeMap<String, SplitEntry>) -> Result<(), String> {
    if splits.is_empty() {
        return Err("splits must contain at least one entry".to_string());
    }
    for (name, entry) in splits {
        if !is_split_name(name) {
            return Err(format!("invalid split name: {name}"));
        }
        match entry {
            SplitEntry::Holdout(split) => {
                if name != "holdout" {
                    return Err("a holdout entry must be named 'holdout'".to_string());
                }
                validate_holdout(split)?;
            }
            SplitEntry::KFold(split) => {
                if name == "holdout" {
                    return Err("'holdout' is reserved for a holdout entry".to_string());
                }
                validate_kfold(split)?;
            }
        }
    }
    let needs_holdout = splits.values().any(|entry| {
        matches!(
            entry,
            SplitEntry::KFold(split) if split.pool == SplitPool::HoldoutTrain
        )
    });
    if needs_holdout && !matches!(splits.get("holdout"), Some(SplitEntry::Holdout(_))) {
        return Err(
            "split.manifest_mismatch: pool holdout.train requires a holdout entry".to_string(),
        );
    }
    Ok(())
}

fn deserialize_lowercase_sha256<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    let ok = value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase());
    if !ok {
        return Err(serde::de::Error::custom(
            "fingerprint must be 64 lowercase hex characters",
        ));
    }
    Ok(value)
}

fn deserialize_positive_count<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = u64::deserialize(deserializer)?;
    if value < 1 {
        return Err(serde::de::Error::custom("count must be >= 1"));
    }
    Ok(value)
}

fn is_shard_filename(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("part-") else {
        return false;
    };
    let Some(ulid) = rest.strip_suffix(".safetensors") else {
        return false;
    };
    let mut chars = ulid.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !('0'..='7').contains(&first) {
        return false;
    }
    let mut count = 0;
    for char in chars {
        let ok = matches!(
            char,
            '0'..='9' | 'A'..='H' | 'J'..='K' | 'M'..='N' | 'P'..='T' | 'V'..='Z'
        );
        if !ok {
            return false;
        }
        count += 1;
    }
    count == 25
}

fn deserialize_shard_map<'de, D>(
    deserializer: D,
) -> Result<HashMap<String, CacheIndexShard>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let map = HashMap::<String, CacheIndexShard>::deserialize(deserializer)?;
    for name in map.keys() {
        if !is_shard_filename(name) {
            return Err(serde::de::Error::custom(format!(
                "invalid shard filename {name}"
            )));
        }
    }
    Ok(map)
}

/// One shard entry in `index.json`. `count` is the number of vectors.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CacheIndexShard {
    #[serde(deserialize_with = "deserialize_positive_count")]
    pub count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
}

/// Optional per-fingerprint accelerator (D3). Rebuildable by scanning shard keys.
///
/// `embedding_key` is not stored (D1). `created_at` is not a field (D2).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CacheIndex {
    #[serde(deserialize_with = "deserialize_integral_schema_version_1")]
    pub schema_version: u32,
    #[serde(deserialize_with = "deserialize_lowercase_sha256")]
    pub fingerprint: String,
    #[serde(deserialize_with = "deserialize_shard_map")]
    pub shards: HashMap<String, CacheIndexShard>,
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_encoder_spec_serde() {
        let spec = EncoderSpec {
            schema_version: 1,
            name: "dinov2-small".to_string(),
            modality: Modality::Image,
            model_id: "facebook/dinov2-small".to_string(),
            revision: "abc123".to_string(),
            weights: None,
            onnx: None,
            pooling: Pooling::Pooler,
            dim: 384,
            resolution: Some(224),
            max_length: None,
            dtype: "float32".to_string(),
            preprocess: None,
            backends: vec!["transformers".to_string()],
            license: "apache-2.0".to_string(),
            license_note: None,
            gated: false,
            extra: None,
        };
        let json = serde_json::to_string(&spec).unwrap();
        let parsed: EncoderSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.name, "dinov2-small");
    }

    #[test]
    fn test_task_type_serde() {
        let task = TaskType::Classification;
        let json = serde_json::to_string(&task).unwrap();
        assert_eq!(json, "\"classification\"");
        assert_eq!(
            serde_json::to_string(&TaskType::Regression).unwrap(),
            "\"regression\""
        );
        assert_eq!(
            serde_json::to_string(&TaskType::Similarity).unwrap(),
            "\"similarity\""
        );
    }

    #[test]
    fn test_baseline_value_key_is_required() {
        let missing = r#"{"name":"x","metric":"accuracy","verified":true}"#;
        let parsed = serde_json::from_str::<BenchmarkBaseline>(missing);
        assert!(parsed.is_err(), "{parsed:?}");
    }

    #[test]
    fn test_baseline_value_requires_source() {
        let missing = r#"{"name":"x","metric":"accuracy","value":1.0,"verified":true}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(missing).is_err());
        let null_value = r#"{"name":"x","metric":"accuracy","value":null,"verified":false,"notes":"UNVERIFIED"}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(null_value).is_ok());
        let explicit_null =
            r#"{"name":"x","metric":"accuracy","value":null,"verified":false,"source":null}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(explicit_null).is_ok());
        let whitespace =
            r#"{"name":"x","metric":"accuracy","value":0.9,"verified":true,"source":"   "}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(whitespace).is_err());
        let whitespace_null =
            r#"{"name":"x","metric":"accuracy","value":null,"verified":false,"source":"   "}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(whitespace_null).is_err());
        let empty = r#"{"name":"x","metric":"accuracy","value":null,"verified":false,"source":""}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(empty).is_err());
        let null_source_number =
            r#"{"name":"x","metric":"accuracy","value":0.9,"verified":true,"source":null}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(null_source_number).is_err());
        // JSON has no NaN or Infinity. serde_json rejects those tokens.
        let nan = r#"{"name":"x","metric":"accuracy","value":NaN,"verified":true,"source":"s"}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(nan).is_err());
        let inf =
            r#"{"name":"x","metric":"accuracy","value":Infinity,"verified":true,"source":"s"}"#;
        assert!(serde_json::from_str::<BenchmarkBaseline>(inf).is_err());
    }

    #[test]
    fn test_benchmark_only_license_classes() {
        let json = r#"{
            "hf_id":"example/data","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "split_map":{"train":"train"},"license":"research","license_class":"research_only",
            "benchmark_only":false,"gated":false
        }"#;
        assert!(serde_json::from_str::<BenchmarkDataset>(json).is_err());
    }

    #[test]
    fn test_published_info_default_private() {
        let json = r#"{"repo": "test/repo", "revision": "abc123"}"#;
        let info: PublishedInfo = serde_json::from_str(json).unwrap();
        assert!(info.private, "private should default to true");
    }

    #[test]
    fn test_published_info_explicit_false() {
        let json = r#"{"repo": "test/repo", "revision": "abc123", "private": false}"#;
        let info: PublishedInfo = serde_json::from_str(json).unwrap();
        assert!(!info.private, "private can be explicitly false");
    }

    #[test]
    fn test_preprocess_rejects_unknown_field() {
        let json = r#"{"kind":"text","max_lenght":512}"#;
        let parsed = serde_json::from_str::<PreprocessConfig>(json);
        assert!(parsed.is_err(), "typo field must be rejected");
    }

    #[test]
    fn test_encoder_spec_rejects_unknown_field_but_allows_extra() {
        let unknown = r#"{"schema_version":1,"name":"n","modality":"image","model_id":"m","revision":"r","pooling":"cls","dim":1,"dtype":"float32","backends":["ort"],"license":"mit","unexpected":true}"#;
        assert!(serde_json::from_str::<EncoderSpec>(unknown).is_err());
        let with_extra = r#"{"schema_version":1,"name":"n","modality":"image","model_id":"m","revision":"r","pooling":"cls","dim":1,"dtype":"float32","backends":["ort"],"license":"mit","extra":{"note":"kept","max_lenght":1}}"#;
        let spec: EncoderSpec = serde_json::from_str(with_extra).unwrap();
        assert!(spec.extra.is_some());
    }

    fn sample_splits() -> serde_json::Value {
        serde_json::json!({
            "schema_version": 1,
            "dataset_version": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "splits": {
                "holdout": {
                    "kind": "holdout",
                    "source": "generated",
                    "strategy": "stratified",
                    "test_fraction": "0.2",
                    "seed": 42
                },
                "cv5": {
                    "kind": "kfold",
                    "k": 5,
                    "strategy": "stratified",
                    "seed": 42,
                    "pool": "holdout.train"
                }
            }
        })
    }

    fn assert_splits_rejected(value: serde_json::Value) {
        assert!(
            serde_json::from_value::<SplitsManifest>(value).is_err(),
            "invalid splits manifest was accepted"
        );
    }

    #[test]
    fn splits_manifest_rejects_contract_violations() {
        let valid = sample_splits();
        let parsed: SplitsManifest = serde_json::from_value(valid.clone()).unwrap();
        let again: SplitsManifest =
            serde_json::from_str(&serde_json::to_string(&parsed).unwrap()).unwrap();
        assert_eq!(parsed, again);

        let mut top_level = valid.clone();
        top_level["dataset_verson"] = serde_json::json!("typo");
        assert_splits_rejected(top_level);

        let mut nested = valid.clone();
        nested["splits"]["holdout"]["seeed"] = serde_json::json!(1);
        assert_splits_rejected(nested);

        let mut strategy = valid.clone();
        strategy["splits"]["holdout"]["strategy"] = serde_json::json!("stratifed");
        assert_splits_rejected(strategy);

        let mut fraction = valid.clone();
        fraction["splits"]["holdout"]["test_fraction"] = serde_json::json!(0.2);
        assert_splits_rejected(fraction);

        let mut k_bool = valid.clone();
        k_bool["splits"]["cv5"]["k"] = serde_json::json!(true);
        assert_splits_rejected(k_bool);

        let mut k_string = valid.clone();
        k_string["splits"]["cv5"]["k"] = serde_json::json!("5");
        assert_splits_rejected(k_string);

        let mut k_small = valid.clone();
        k_small["splits"]["cv5"]["k"] = serde_json::json!(1);
        assert_splits_rejected(k_small);

        let mut version = valid.clone();
        version["schema_version"] = serde_json::json!(2);
        assert_splits_rejected(version);

        let mut dataset_version = valid.clone();
        dataset_version["dataset_version"] = serde_json::json!("sha256:abc");
        assert_splits_rejected(dataset_version);

        let mut empty = valid.clone();
        empty["splits"] = serde_json::json!({});
        assert_splits_rejected(empty);

        let mut reserved = valid.clone();
        reserved["splits"]["splits"] = serde_json::json!({
            "kind": "kfold",
            "k": 2,
            "strategy": "random",
            "seed": 1,
            "pool": "all"
        });
        assert_splits_rejected(reserved);

        let mut zero_fraction = valid.clone();
        zero_fraction["splits"]["holdout"]["test_fraction"] = serde_json::json!("0.0");
        assert_splits_rejected(zero_fraction);

        let mut missing_fraction = valid.clone();
        missing_fraction["splits"]["holdout"]
            .as_object_mut()
            .unwrap()
            .remove("test_fraction");
        assert_splits_rejected(missing_fraction);

        let mut pool = valid.clone();
        pool["splits"]["cv5"]["pool"] = serde_json::json!("everything");
        assert_splits_rejected(pool);

        let mut misplaced = valid.clone();
        misplaced["splits"]["cv5"] = misplaced["splits"]["holdout"].clone();
        assert_splits_rejected(misplaced);

        let mut column = valid.clone();
        column["splits"]["holdout"] = serde_json::json!({
            "kind": "holdout",
            "source": "items_split_column",
            "test_fraction": "0.2"
        });
        assert_splits_rejected(column);

        let column_ok = serde_json::json!({
            "schema_version": 1,
            "dataset_version": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            "splits": {
                "holdout": {"kind": "holdout", "source": "items_split_column"}
            }
        });
        let parsed_column: SplitsManifest = serde_json::from_value(column_ok).unwrap();
        assert!(parsed_column.splits.contains_key("holdout"));
        let dumped = serde_json::to_string(&parsed_column).unwrap();
        assert!(!dumped.contains("null"), "{dumped}");

        let mut integral = valid.clone();
        integral["schema_version"] = serde_json::json!(1.0);
        integral["splits"]["cv5"]["k"] = serde_json::json!(2147483647.0);
        integral["splits"]["cv5"]["seed"] = serde_json::json!(4294967295.0);
        integral["splits"]["holdout"]["seed"] = serde_json::json!(42.0);
        let parsed_integral: SplitsManifest = serde_json::from_value(integral).unwrap();
        match parsed_integral.splits.get("cv5") {
            Some(SplitEntry::KFold(split)) => {
                assert_eq!(split.k, 2_147_483_647);
                assert_eq!(split.seed, 4_294_967_295);
            }
            other => panic!("expected kfold, got {other:?}"),
        }
        assert_eq!(parsed_integral.schema_version, 1);

        let mut huge_k = valid.clone();
        huge_k["splits"]["cv5"]["k"] = serde_json::json!(2_147_483_648_u64);
        assert_splits_rejected(huge_k);

        let mut huge_seed = valid.clone();
        huge_seed["splits"]["cv5"]["seed"] = serde_json::json!(4_294_967_296_u64);
        assert_splits_rejected(huge_seed);

        let mut null_group = valid.clone();
        null_group["splits"]["cv5"]["group_column"] = serde_json::Value::Null;
        assert_splits_rejected(null_group);

        let null_strategy = serde_json::json!({
            "schema_version": 1,
            "dataset_version": "sha256:cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            "splits": {
                "holdout": {
                    "kind": "holdout",
                    "source": "items_split_column",
                    "strategy": null
                }
            }
        });
        assert_splits_rejected(null_strategy);

        let mut trailing = valid.clone();
        trailing["splits"]["holdout"]["test_fraction"] = serde_json::json!("0.20");
        assert_splits_rejected(trailing);

        let mut newline = valid.clone();
        newline["splits"]["holdout"]["test_fraction"] = serde_json::json!("0.2\n");
        assert_splits_rejected(newline);

        let mut no_holdout = valid.clone();
        no_holdout["splits"]
            .as_object_mut()
            .unwrap()
            .remove("holdout");
        let err = serde_json::from_value::<SplitsManifest>(no_holdout).unwrap_err();
        assert!(err.to_string().contains("split.manifest_mismatch"), "{err}");
    }
}
