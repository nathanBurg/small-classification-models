//! Detect single-input vision towers and map their processors to SCM's image backend.

use scm_core::{Error, ImagePreprocess, ImagePreprocessKind, Pooling, PreprocessConfig};
use serde_json::{Value, json};

use super::{
    Detected, OnnxNames, Snapshot, invalid, json_u32, json_value, onnx_io_names, pinned,
    safe_segment,
};

pub(super) fn graph_path(paths: &[String]) -> Result<Option<&str>, Error> {
    for path in [
        "onnx/vision_model.onnx",
        "vision_model.onnx",
        "onnx/vision_encoder.onnx",
        "vision_encoder.onnx",
        "onnx/model.onnx",
        "model.onnx",
    ] {
        if paths.iter().any(|p| p == path) {
            return Ok(Some(path));
        }
    }
    let mut graphs = paths.iter().filter(|p| p.ends_with(".onnx"));
    let Some(path) = graphs.next() else {
        return Ok(None);
    };
    if graphs.next().is_some() || !path.split('/').all(safe_segment) {
        return Err(invalid("expected one image ONNX graph or onnx/model.onnx"));
    }
    Ok(Some(path))
}

#[derive(Clone, Copy, PartialEq)]
enum Family {
    Vit,
    Dino,
    Siglip,
}

fn family(model: &Value, vision: &Value) -> Result<Family, Error> {
    for config in [vision, model] {
        let architectures = config["architectures"].as_array().into_iter().flatten();
        for name in std::iter::once(&config["model_type"])
            .chain(architectures)
            .filter_map(Value::as_str)
        {
            match name.to_ascii_lowercase().replace(['_', '-'], "").as_str() {
                "vit" | "vitmodel" | "vitforimageclassification" => return Ok(Family::Vit),
                "dinov2"
                | "dinov2model"
                | "dinov2withregisters"
                | "dinov2withregistersmodel"
                | "dinov3"
                | "dinov3model"
                | "dinov3vit"
                | "dinov3vitmodel" => return Ok(Family::Dino),
                "siglip" | "siglipmodel" | "siglipvisionmodel" | "siglip2" | "siglip2model"
                | "siglip2visionmodel" => return Ok(Family::Siglip),
                _ => {}
            }
        }
    }
    Err(invalid(format!(
        "unsupported image architecture (model_type={}, architectures={}); expected ViT, DINOv2/v3 or SigLIP/SigLIP2",
        model["model_type"], model["architectures"]
    )))
}

fn side(size: &Value) -> Result<u32, Error> {
    let n = if let Some(short) = size.get("shortest_edge") {
        short
    } else if size
        .as_array()
        .is_some_and(|dims| dims.len() == 2 && dims[0] == dims[1])
    {
        &size[0]
    } else if size.is_object() && size["height"] == size["width"] {
        &size["height"]
    } else {
        size
    };
    n.as_u64()
        .filter(|n| (1..=4096).contains(n))
        .map(|n| n as u32)
        .ok_or_else(|| {
            invalid(format!(
                "expected a positive square image size or shortest_edge, got {size}"
            ))
        })
}

fn stats(processor: &Value, name: &str, default: [f64; 3]) -> Result<Vec<String>, Error> {
    let values = processor
        .get(name)
        .cloned()
        .unwrap_or_else(|| json!(default));
    let values = values
        .as_array()
        .map_or(std::slice::from_ref(&values), Vec::as_slice);
    let bad = || invalid(format!("invalid {name} in preprocessor_config.json"));
    if !matches!(values.len(), 1 | 3) {
        return Err(bad());
    }
    values
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|n| (*n as f32).is_finite() && (name != "image_std" || *n as f32 > 0.0))
                .map(|n| n.to_string())
                .ok_or_else(bad)
        })
        .collect()
}

fn preprocess(
    image_size: &Value,
    p: &Value,
    family: Family,
) -> Result<(ImagePreprocess, u32, bool), Error> {
    if !p.is_object()
        || p["do_rescale"] == false
        || p.get("rescale_factor")
            .is_some_and(|v| !v.as_f64().is_some_and(|n| (n - 1.0 / 255.0).abs() < 1e-9))
    {
        return Err(invalid(
            "expected preprocessor_config.json with 1/255 rescaling",
        ));
    }
    let size = p.get("size").unwrap_or(image_size);
    let resize = (p["do_resize"] != false).then(|| side(size)).transpose()?;
    let crop = p["do_center_crop"]
        .as_bool()
        .unwrap_or(!p["crop_size"].is_null())
        .then(|| side(p.get("crop_size").unwrap_or(image_size)))
        .transpose()?;
    let resolution = crop.or(resize).map_or_else(|| side(image_size), Ok)?;
    let square = resize.is_some()
        && size.get("shortest_edge").is_none()
        && (!size.is_number() || crop.is_none());
    let interp = match &p["resample"] {
        Value::Null if family != Family::Vit => "bicubic",
        v if v.is_null() || v == 2 || v == "bilinear" => "bilinear",
        v if v == 3 || v == "bicubic" => "bicubic",
        other => return Err(invalid(format!("unsupported image resample {other}"))),
    };
    let (mean, std) = if p["do_normalize"] == false {
        (vec!["0".into()], vec!["1".into()])
    } else {
        let (mean, std) = if family == Family::Dino {
            ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        } else {
            ([0.5; 3], [0.5; 3])
        };
        (stats(p, "image_mean", mean)?, stats(p, "image_std", std)?)
    };
    Ok((
        ImagePreprocess {
            kind: ImagePreprocessKind::Image,
            resize: resize.map(|n| n.to_string()),
            crop: crop.map(|n| n.to_string()),
            interp: Some(interp.into()),
            mean: Some(mean),
            std: Some(std),
        },
        resolution,
        square,
    ))
}

fn pooling(
    config: &Value,
    vision: &Value,
    family: Family,
    graph: &OnnxNames,
) -> Result<(Pooling, String), Error> {
    let pooled = ["pooler_output", "image_embeds"]
        .into_iter()
        .find(|name| graph.outputs.iter().any(|out| out == name));
    let mode = [vision, config].into_iter().find_map(|v| {
        ["pooling", "pooling_type", "global_pool"]
            .into_iter()
            .find_map(|key| v[key].as_str())
    });
    // SCM's Gap skips CLS and registers. SigLIP has no CLS so Mean includes every patch.
    let patches_only = family == Family::Siglip;
    let kind = match mode {
        Some("pooler" | "pooler_output") => Pooling::Pooler,
        None if pooled.is_some() => Pooling::Pooler,
        Some("mean" | "avg" | "gap") if !patches_only => Pooling::Gap,
        Some("mean" | "avg" | "gap") | None if patches_only => Pooling::Mean,
        Some("cls" | "token") | None if !patches_only => Pooling::Cls,
        _ => return Err(invalid(format!("unsupported image pooling {mode:?}"))),
    };
    let output = if kind == Pooling::Pooler {
        pooled.ok_or_else(|| invalid("ONNX graph has no pooler_output"))?
    } else {
        graph
            .outputs
            .iter()
            .find(|name| name.ends_with("last_hidden_state"))
            .ok_or_else(|| {
                invalid("image ONNX graph requires last_hidden_state or pooler_output")
            })?
    };
    let mut bytes = output.bytes();
    if !matches!(bytes.next(), Some(b'A'..=b'Z' | b'a'..=b'z' | b'_'))
        || !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(invalid(format!(
            "ONNX output name {output:?} must match ^[A-Za-z_][A-Za-z0-9_]*$"
        )));
    }
    Ok((kind, output.into()))
}

pub(super) fn detect(snap: &Snapshot<'_>) -> Result<Detected, Error> {
    let model = snap
        .configs
        .model
        .ok_or_else(|| invalid("missing config.json"))?;
    let processor = snap
        .configs
        .preprocessor
        .ok_or_else(|| invalid("missing preprocessor_config.json"))?;
    let config = json_value("config.json", model)?;
    let vision = config.get("vision_config").unwrap_or(&config);
    let family = family(&config, vision)?;
    let p = json_value("preprocessor_config.json", processor)?;
    let image_size = vision.get("image_size").unwrap_or(&config["image_size"]);
    let (preprocess, resolution, square) = preprocess(image_size, &p, family)?;
    let graph = onnx_io_names(snap.onnx_bytes)?;
    let [input] = graph.inputs.as_slice() else {
        return Err(invalid(format!(
            "unsupported image ONNX inputs {:?}; export the vision tower with a single pixel_values input",
            graph.inputs
        )));
    };
    let (pooling, output) = pooling(&config, vision, family, &graph)?;
    let vision_u32 = |key| json_u32(vision, key).or_else(|| json_u32(&config, key));
    let mut dim = vision_u32("hidden_size");
    if output == "image_embeds" {
        dim = vision_u32("projection_dim").or(dim);
    }
    let dim = dim.ok_or_else(|| invalid("image config.json is missing hidden_size"))?;
    let mut extra = json!({"onnx_pixel_values": input, "resize_square": square});
    if let Some(n) = vision_u32("num_register_tokens") {
        extra["n_register_tokens"] = json!(n);
    }
    Ok(Detected {
        pooling,
        dim,
        resolution: Some(resolution),
        output,
        extra,
        preprocess: PreprocessConfig::Image(preprocess),
        files: vec![
            pinned("config.json", model.as_bytes()),
            pinned("preprocessor_config.json", processor.as_bytes()),
        ],
    })
}
