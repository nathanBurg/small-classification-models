//! Patch geometry and output for the supported segmentation encoders.

use ndarray::Array3;
use scm_core::types::{SegmentationInference, SegmentationResize, SegmentationUpsample};
use scm_core::{EncoderSpec, Modality, Result};

use crate::registry::invalid;

pub(crate) const INPUT_SIZE: usize = 224;
pub(crate) const HIDDEN: &str = "last_hidden_state";

/// Validated token layout for a single image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchLayout {
    pub patch_size: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub prefix_tokens: usize,
    pub dim: usize,
}

impl PatchLayout {
    /// Build metadata for the 224 × 224 segmentation preprocessing path.
    pub fn segmentation_inference(&self) -> Result<SegmentationInference> {
        let side = Some(INPUT_SIZE);
        if self.grid_h.checked_mul(self.patch_size) != side
            || self.grid_w.checked_mul(self.patch_size) != side
        {
            return Err(invalid(format!(
                "segmentation inference requires a {INPUT_SIZE}x{INPUT_SIZE} input"
            )));
        }
        Ok(SegmentationInference {
            grid_h: self.grid_h as u32,
            grid_w: self.grid_w as u32,
            patch_size: self.patch_size as u32,
            prefix_tokens: u32::try_from(self.prefix_tokens)
                .map_err(|_| invalid("patch grid prefix count exceeds u32"))?,
            input_size: INPUT_SIZE as u32,
            resize: SegmentationResize::Squash,
            upsample: SegmentationUpsample::Bilinear,
        })
    }
}

/// One image's patch features in row-major [row, column, feature] order.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchGrid {
    pub(crate) layout: PatchLayout,
    pub(crate) values: Array3<f32>,
}

impl PatchGrid {
    /// Geometry and feature width of this grid.
    pub fn layout(&self) -> PatchLayout {
        self.layout
    }

    /// Patch features indexed by row, column, and feature.
    pub fn values(&self) -> &Array3<f32> {
        &self.values
    }
}

pub(crate) fn patch_geometry(spec: &EncoderSpec) -> Result<(usize, usize)> {
    if spec.modality != Modality::Image {
        return Err(invalid("patch grids require an image encoder"));
    }
    // Use exact names because the prefix convention is tied to these exports.
    let (patch_size, registers) = match spec.name.as_str() {
        "dinov2-small" | "dinov2-base" => (14, 0),
        "dinov2-small-reg" => (14, 4),
        "dinov3-vits16" => (16, 4),
        name => {
            return Err(invalid(format!(
                "patch grids are unsupported for encoder {name}"
            )));
        }
    };
    if spec
        .onnx
        .as_ref()
        .and_then(|onnx| onnx.outputs.as_ref())
        .is_some_and(|outputs| !outputs.iter().any(|name| name == HIDDEN))
    {
        return Err(invalid(format!(
            "onnx.outputs must include {HIDDEN} for patch grids"
        )));
    }
    let configured_registers = spec
        .extra
        .as_ref()
        .and_then(|extra| extra.get("n_register_tokens"));
    let registers = match (patch_size, configured_registers) {
        (14, Some(value)) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| invalid("extra.n_register_tokens must be a non-negative int"))?,
        _ => registers,
    };
    let prefix = registers
        .checked_add(1)
        .ok_or_else(|| invalid("patch grid prefix count overflows usize"))?;
    Ok((patch_size, prefix))
}

/// Derive the prefix from the runtime token count and check it against the
/// export's CLS and register convention. The backend checks graph outputs.
pub fn patch_layout(
    spec: &EncoderSpec,
    height: usize,
    width: usize,
    tokens: usize,
    dim: usize,
) -> Result<PatchLayout> {
    let (patch_size, expected_prefix) = patch_geometry(spec)?;
    if height == 0 || width == 0 || height % patch_size != 0 || width % patch_size != 0 {
        return Err(invalid(format!(
            "patch grid input {height}x{width} must have positive dimensions divisible by {patch_size}"
        )));
    }
    if dim == 0 || dim != spec.dim as usize {
        return Err(invalid(format!(
            "{HIDDEN} width {dim} must equal the positive patch feature width spec.dim {}",
            spec.dim
        )));
    }
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let patches = grid_h
        .checked_mul(grid_w)
        .ok_or_else(|| invalid("patch count overflows usize"))?;
    let prefix_tokens = tokens.checked_sub(patches).ok_or_else(|| {
        invalid(format!(
            "{HIDDEN} has {tokens} tokens for {patches} patches"
        ))
    })?;
    if prefix_tokens != expected_prefix {
        return Err(invalid(format!(
            "{} has {prefix_tokens} prefix tokens, expected {expected_prefix} (CLS plus registers)",
            spec.name
        )));
    }
    Ok(PatchLayout {
        patch_size,
        grid_h,
        grid_w,
        prefix_tokens,
        dim,
    })
}
