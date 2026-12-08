use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::str::Chars;

use super::RegistryError;

/// Check semantic cross-references in a JSON registry before schema validation.
/// Diagnostics follow Python's order, including JSON object insertion order.
/// A malformed JSON string or a non-object root returns a registry error.
pub fn check_metrics_cross_references(source: &str) -> Result<Vec<String>, RegistryError> {
    let document: Value = serde_json::from_str(source).map_err(|error| RegistryError(error.to_string()))?;
    if !document.is_object() {
        return Err(RegistryError("metrics.json must be a JSON object".into()));
    }
    Ok(check(&document, source))
}

pub(super) fn check(document: &Value, source: &str) -> Vec<String> {
    let mut errors = Vec::new();
    let metrics = rows(&document["metrics"], "metrics", &mut errors);
    let systems = rows(&document["system_metrics"], "system_metrics", &mut errors);
    let mut concrete = HashSet::new();
    let mut by_name = HashMap::new();
    for (rows, is_system) in [(&metrics, false), (&systems, true)] {
        for row in rows {
            let Some(name) = row.get("name").and_then(Value::as_str) else {
                let prefix = if is_system { "system " } else { "" };
                errors.push(format!("{prefix}metric name must be a string"));
                continue;
            };
            if !concrete.insert(name) {
                errors.push(format!("duplicate name: {name}"));
            } else if !is_system {
                by_name.insert(name, row);
            }
        }
    }

    let mut order = HashMap::new();
    record_key_order(&mut source.chars(), Some(document), &mut order);
    let mut aliases = HashMap::new();
    let mut alias_order = Vec::new();
    if let Some(raw) = document["optimize_for_aliases"].as_object() {
        for alias in &order[&std::ptr::from_ref(&document["optimize_for_aliases"])] {
            let targets = raw[alias]
                .as_array()
                .and_then(|targets| targets.iter().map(Value::as_str).collect::<Option<Vec<_>>>());
            if let Some(targets) = targets {
                alias_order.push(alias.as_str());
                aliases.insert(alias.as_str(), targets);
            } else {
                errors.push(format!("alias {} targets must be a list of strings", repr(alias)));
            }
        }
    } else {
        errors.push("optimize_for_aliases must be an object".into());
    }
    for &alias in &alias_order {
        let targets = &aliases[alias];
        if concrete.contains(alias) && targets != &[alias] {
            errors.push(format!("alias {} shadows a concrete name", repr(alias)));
        }
        for target in targets {
            if !concrete.contains(target) && !aliases.contains_key(target) {
                errors.push(format!("alias {} target {} does not exist", repr(alias), repr(target)));
            }
        }
    }

    let mut stack = Vec::new();
    for alias in alias_order {
        walk(alias, &aliases, &concrete, &mut stack, &mut errors);
    }

    if let Some(primary) = document["default_primary"].as_object() {
        for task in &order[&std::ptr::from_ref(&document["default_primary"])] {
            let Some(name) = primary[task].as_str() else {
                errors.push(format!("default_primary {task} must name a metric"));
                continue;
            };
            match by_name.get(name) {
                None => errors.push(format!("default_primary {task} names unknown metric {}", repr(name))),
                Some(row) => {
                    if !row
                        .get("tasks")
                        .and_then(Value::as_array)
                        .is_some_and(|tasks| tasks.iter().any(|entry| entry.as_str() == Some(task)))
                    {
                        errors.push(format!(
                            "default_primary {task} names {} which is not valid for that task",
                            repr(name)
                        ));
                    }
                }
            }
        }
    } else {
        errors.push("default_primary must be an object".into());
    }

    for row in metrics {
        if let Some([low, high]) = row.get("range").and_then(Value::as_array).map(Vec::as_slice) {
            if let (Some(low), Some(high)) = (low.as_f64(), high.as_f64()) {
                if low > high {
                    let name = value_repr(row.get("name").unwrap_or(&Value::Null), &order);
                    errors.push(format!("metric {name} range low {} > high {}", float_repr(low), float_repr(high)));
                }
            }
        }
    }
    errors
}

fn rows<'a>(value: &'a Value, label: &str, errors: &mut Vec<String>) -> Vec<&'a Map<String, Value>> {
    let Some(values) = value.as_array() else {
        errors.push(format!("{label} must be a list"));
        return Vec::new();
    };
    values
        .iter()
        .enumerate()
        .filter_map(|(index, item)| {
            let row = item.as_object();
            if row.is_none() {
                errors.push(format!("{label}[{index}] must be an object"));
            }
            row
        })
        .collect()
}

fn walk<'a>(
    alias: &'a str,
    aliases: &HashMap<&str, Vec<&'a str>>,
    concrete: &HashSet<&str>,
    stack: &mut Vec<&'a str>,
    errors: &mut Vec<String>,
) {
    if stack.contains(&alias) {
        let cycle = format!("alias cycle: {} -> {alias}", stack.join(" -> "));
        if !errors.contains(&cycle) {
            errors.push(cycle);
        }
        return;
    }
    stack.push(alias);
    for &target in &aliases[alias] {
        if !concrete.contains(target) && aliases.contains_key(target) {
            walk(target, aliases, concrete, stack, errors);
        }
    }
    stack.pop();
}

// Value sorts object keys. Record their source order against the parsed values.
// The source is already validated, so only strings and delimiters need decoding.
type KeyOrder = HashMap<*const Value, Vec<String>>;

fn record_key_order(chars: &mut Chars<'_>, value: Option<&Value>, order: &mut KeyOrder) {
    match next_token(chars) {
        '{' => {
            let mut keys = Vec::new();
            while next_token(chars) != '}' {
                let key: String = serde_json::from_str(&read_string(chars)).expect("validated JSON key");
                next_token(chars); // colon
                record_key_order(chars, value.and_then(|value| value.get(&key)), order);
                if !keys.contains(&key) {
                    keys.push(key);
                }
                if next_token(chars) == '}' {
                    break;
                }
            }
            if let Some(value) = value.filter(|value| value.is_object()) {
                order.insert(value, keys);
            }
        }
        '[' => {
            let mut index = 0;
            while !chars.as_str().trim_start().starts_with(']') {
                record_key_order(chars, value.and_then(|value| value.get(index)), order);
                index += 1;
                if next_token(chars) == ']' {
                    return;
                }
            }
            next_token(chars);
        }
        '"' => {
            read_string(chars);
        }
        _ => {
            while chars
                .clone()
                .next()
                .is_some_and(|ch| !matches!(ch, ',' | ']' | '}' | ' ' | '\t' | '\r' | '\n'))
            {
                chars.next();
            }
        }
    }
}

fn next_token(chars: &mut Chars<'_>) -> char {
    chars.find(|ch| !ch.is_ascii_whitespace()).expect("validated JSON token")
}

fn read_string(chars: &mut Chars<'_>) -> String {
    let tail = chars.as_str();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                chars.next();
            }
            '"' => break,
            _ => {}
        }
    }
    format!("\"{}", &tail[..tail.len() - chars.as_str().len()])
}

pub(super) fn repr(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') { '"' } else { '\'' };
    let mut result = String::from(quote);
    for ch in value.chars() {
        match ch {
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            '\\' => result.push_str("\\\\"),
            ch if ch == quote => {
                result.push('\\');
                result.push(ch);
            }
            // Use Rust's printable table without escaping a leading combining mark.
            ch if format!("a{ch}").escape_debug().nth(1) == Some('\\') && ch != '\'' && ch != '"' => {
                let code = u32::from(ch);
                result.push_str(&match code {
                    0..=0xff => format!("\\x{code:02x}"),
                    0x100..=0xffff => format!("\\u{code:04x}"),
                    _ => format!("\\U{code:08x}"),
                });
            }
            _ => result.push(ch),
        }
    }
    result.push(quote);
    result
}

fn float_repr(value: f64) -> String {
    let formatted = format!("{value:?}");
    match formatted.split_once('e') {
        Some((mantissa, exponent)) => {
            let exponent: i32 = exponent.parse().expect("float exponent");
            format!("{mantissa}e{exponent:+03}")
        }
        None => formatted,
    }
}

fn value_repr(value: &Value, order: &KeyOrder) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(value) => repr(value),
        Value::Number(number) if number.is_f64() => float_repr(number.as_f64().unwrap()),
        Value::Number(number) => number.to_string(),
        Value::Array(values) => format!(
            "[{}]",
            values.iter().map(|value| value_repr(value, order)).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            order[&std::ptr::from_ref(value)]
                .iter()
                .map(|key| format!("{}: {}", repr(key), value_repr(&values[key], order)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}
