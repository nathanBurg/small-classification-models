use scm_core::CliError;
use serde_json::{Value, json};

use crate::registry::{self, FIELDS};

#[derive(clap::Subcommand)]
pub enum Command {
    /// List registered models
    List,
    /// Show a registered model
    Show { id: String },
    /// Delete a registered model directory
    Rm {
        id: String,
        #[arg(long)]
        yes: bool,
    },
}

impl Command {
    pub fn run(&self, json_mode: bool) -> Result<(), CliError> {
        let home = registry::home();
        if let Self::Rm { yes: false, .. } = self {
            return Err(CliError::new("USAGE", "scm models rm requires --yes")
                .with_hint("Re-run with --yes to delete the registered model directory"));
        }
        let model_id = match self {
            Self::List => None,
            Self::Show { id } | Self::Rm { id, .. } => Some(id),
        };
        let lock = registry::has_index(&home)
            .map_err(invalid)?
            .then(|| registry::lock(&home).map_err(|_| invalid("could not read the model index")))
            .transpose()?;
        let mut rows = if lock.is_some() {
            registry::read(&home).map_err(invalid)?
        } else {
            Vec::new()
        };
        let data = if let Some(id) = model_id {
            let position = rows
                .iter()
                .position(|row| row.id == *id)
                .ok_or_else(|| missing(id))?;
            let record = rows.remove(position);
            if matches!(self, Self::Rm { .. }) {
                registry::delete_tree(&home, &record).map_err(invalid)?;
                registry::write(&home, &mut rows).map_err(invalid)?;
                json!({"command": "models.rm", "id": record.id, "path": record.path})
            } else {
                json!({"command": "models.show", "model": record})
            }
        } else {
            json!({"command": "models.list", "models": rows})
        };
        let data = scm_core::redact::Redactor::from_env().data(data, json_mode);
        if json_mode {
            println!("{}", json!({"success": true, "data": data}));
        } else if matches!(self, Self::Rm { .. }) {
            println!("removed {}", data["id"].as_str().unwrap_or_default());
        } else if model_id.is_some() {
            for key in FIELDS {
                println!("{key}: {}", cell(&data["model"][key]));
            }
        } else {
            println!("{}", FIELDS.join("\t"));
            for row in data["models"].as_array().into_iter().flatten() {
                println!("{}", FIELDS.map(|key| cell(&row[key])).join("\t"));
            }
        }
        Ok(())
    }
}

fn missing(id: &str) -> CliError {
    CliError::new("NOT_FOUND", format!("Model not found: {id}"))
        .with_hint("Run 'scm models list' to see registered ids")
}

fn invalid(message: &str) -> CliError {
    CliError::new("INVALID_INPUT", message)
}

fn cell(value: &Value) -> String {
    if let Some(metrics) = value.as_object() {
        metrics
            .iter()
            .filter_map(|(key, value)| {
                Some(format!("{key}={}", registry::float_repr(value.as_f64()?)))
            })
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        value.as_str().unwrap_or_default().into()
    }
}
