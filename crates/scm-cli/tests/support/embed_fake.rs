use crate::embed::{Args, Item};
use scm_core::{CliError, EncoderSpec};

pub(crate) fn encode(
    _: &Args<'_>,
    spec: &EncoderSpec,
    pending: &[&Item],
) -> Result<Vec<Vec<f32>>, CliError> {
    assert_eq!(spec.name, "minilm-l6");
    Ok(pending
        .iter()
        .map(|item| vec![item.cell.chars().count() as f32, -2.0])
        .collect())
}
