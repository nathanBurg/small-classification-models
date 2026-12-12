use serde_json::Value;

pub fn validate(schema: &Value, value: &Value) -> Result<(), String> {
    if let Some(branches) = schema.get("oneOf").and_then(Value::as_array) {
        let matches = branches
            .iter()
            .filter(|branch| validate(branch, value).is_ok())
            .count();
        return if matches == 1 {
            Ok(())
        } else {
            Err("must match exactly one schema".into())
        };
    }
    if schema
        .get("const")
        .is_some_and(|expected| value != expected)
    {
        return Err("does not match const".into());
    }
    if let Some(kinds) = schema.get("type") {
        let valid = if let Some(name) = kinds.as_str() {
            type_ok(name, value)
        } else if let Some(list) = kinds.as_array() {
            list.iter()
                .any(|kind| kind.as_str().is_some_and(|name| type_ok(name, value)))
        } else {
            true
        };
        if !valid {
            return Err("wrong type".into());
        }
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        if !allowed.contains(value) {
            return Err("not an allowed enum value".into());
        }
    }
    if let (Some(min), Some(text)) = (schema["minLength"].as_u64(), value.as_str()) {
        if text.chars().count() < min as usize {
            return Err(format!("shorter than {min}"));
        }
    }
    if let (Some(min), Some(got)) = (schema["minimum"].as_i64(), value.as_i64()) {
        if got < min {
            return Err(format!("{got} is less than {min}"));
        }
    }
    if let (Some(max), Some(got)) = (schema["maximum"].as_i64(), value.as_i64()) {
        if got > max {
            return Err(format!("{got} is greater than {max}"));
        }
    }
    if let (Some(pattern), Some(text)) = (schema["pattern"].as_str(), value.as_str()) {
        pattern_ok(pattern, text)?;
    }
    if let (Some(min), Some(array)) = (schema["minItems"].as_u64(), value.as_array()) {
        if array.len() < min as usize {
            return Err(format!("fewer than {min} items"));
        }
    }
    if let Some(object) = value.as_object() {
        if let Some(names) = schema.get("propertyNames") {
            for key in object.keys() {
                validate(names, &Value::String(key.clone()))
                    .map_err(|err| format!("property name {key}: {err}"))?;
            }
        }
        if let Some(dependent) = schema["dependentSchemas"].as_object() {
            for (key, spec) in dependent {
                if object.contains_key(key) {
                    validate(spec, value).map_err(|err| format!("because of {key}: {err}"))?;
                }
            }
        }
        let extra = schema
            .get("additionalProperties")
            .filter(|spec| spec.is_object());
        if let (Some(spec), None) = (extra, schema.get("properties")) {
            for (key, item) in object {
                validate(spec, item).map_err(|err| format!("{key}: {err}"))?;
            }
        }
        if let Some(required) = schema["required"].as_array() {
            for name in required.iter().filter_map(Value::as_str) {
                if !object.contains_key(name) {
                    return Err(format!("{name} is a required property"));
                }
            }
        }
        if let Some(props) = schema["properties"].as_object() {
            for (key, item) in object {
                if let Some(spec) = props.get(key) {
                    validate(spec, item).map_err(|err| format!("{key}: {err}"))?;
                } else if schema["additionalProperties"] == Value::Bool(false) {
                    return Err(format!("unexpected property {key}"));
                } else if let Some(spec) = extra {
                    validate(spec, item).map_err(|err| format!("{key}: {err}"))?;
                }
            }
        }
    }
    if let (Some(items), Some(array)) = (schema.get("items"), value.as_array()) {
        for (index, item) in array.iter().enumerate() {
            validate(items, item).map_err(|err| format!("{index}: {err}"))?;
        }
    }
    Ok(())
}

fn pattern_ok(pattern: &str, text: &str) -> Result<(), String> {
    if pattern == "^(0|[1-9][0-9]*)$" {
        let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
        return (digits && (text == "0" || !text.starts_with('0')))
            .then_some(())
            .ok_or_else(|| format!("does not match {pattern}"));
    }
    if pattern == "^scm-model-[A-Z0-9]{26}$" {
        return pattern_ok(
            "^[A-Z0-9]{26}$",
            text.strip_prefix("scm-model-")
                .ok_or("invalid artifact id")?,
        );
    }
    // The remaining supported patterns are fixed-width character ranges.
    let parsed = pattern
        .strip_prefix("^[")
        .and_then(|rest| rest.strip_suffix("}$"))
        .and_then(|rest| rest.split_once("]{"));
    let Some((class, count)) = parsed else {
        return Err(format!("unsupported pattern {pattern}"));
    };
    let count: usize = count
        .parse()
        .map_err(|_| format!("unsupported pattern {pattern}"))?;
    let ranges: Vec<(char, char)> = class
        .as_bytes()
        .chunks(3)
        .map(|chunk| match chunk {
            [low, b'-', high] => Ok((*low as char, *high as char)),
            _ => Err(format!("unsupported pattern {pattern}")),
        })
        .collect::<Result<_, _>>()?;
    let matches = text.chars().count() == count
        && text
            .chars()
            .all(|c| ranges.iter().any(|(low, high)| (*low..=*high).contains(&c)));
    if matches {
        Ok(())
    } else {
        Err(format!("does not match {pattern}"))
    }
}

fn type_ok(name: &str, value: &Value) -> bool {
    match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "number" => value.is_number(),
        _ => true,
    }
}
