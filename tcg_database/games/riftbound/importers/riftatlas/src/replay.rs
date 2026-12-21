//! `riftatlas-replay` v2 tree/DAG decoding.
//!
//! The wire document is a deduplicated DAG:
//! `{"format":"riftatlas-replay","version":2,"nodes":[…],"root":{"r":N}}`
//! where each node is `["a", [items…]]` or `["o", [[key, item]…]]` and an item
//! is either an inline raw value or `{"r": j}` pointing at an earlier node.

use std::path::Path;

use serde_json::{Map, Value};

pub fn load_document(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("read replay {}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("parse replay {}: {error}", path.display()))
}

pub fn decode_document(document: &Value) -> Result<Map<String, Value>, String> {
    let format = document.get("format").and_then(Value::as_str);
    let version = document.get("version").and_then(Value::as_u64);
    if format != Some("riftatlas-replay") || version != Some(2) {
        return Err(format!(
            "not a riftatlas-replay v2 document (format={format:?}, version={version:?})"
        ));
    }
    let nodes = document
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing nodes array".to_string())?;
    let mut decoded: Vec<Option<Value>> = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        let pair = node
            .as_array()
            .filter(|pair| pair.len() == 2)
            .ok_or_else(|| format!("node {index} is not a [kind, items] pair"))?;
        let items = pair[1]
            .as_array()
            .ok_or_else(|| format!("node {index} items are not an array"))?;
        let value = match pair[0].as_str() {
            Some("a") => {
                let mut array = Vec::with_capacity(items.len());
                for item in items {
                    array.push(deref(item, &decoded)?);
                }
                Value::Array(array)
            }
            Some("o") => {
                let mut object = Map::with_capacity(items.len());
                for item in items {
                    let field = item
                        .as_array()
                        .filter(|field| field.len() == 2)
                        .ok_or_else(|| format!("node {index} field is not a [key, item] pair"))?;
                    let key = field[0]
                        .as_str()
                        .ok_or_else(|| format!("node {index} field key is not a string"))?;
                    object.insert(key.to_string(), deref(&field[1], &decoded)?);
                }
                Value::Object(object)
            }
            other => return Err(format!("node {index} has unknown kind {other:?}")),
        };
        decoded.push(Some(value));
    }
    let root = document
        .get("root")
        .ok_or_else(|| "missing root".to_string())?;
    let value = deref(root, &decoded)?;
    value
        .as_object()
        .cloned()
        .ok_or_else(|| "decoded root is not an object".to_string())
}

fn deref(item: &Value, decoded: &[Option<Value>]) -> Result<Value, String> {
    match item {
        Value::Object(fields) if fields.len() == 1 && fields.contains_key("r") => {
            let index = fields["r"]
                .as_u64()
                .ok_or_else(|| "reference index is not a u64".to_string())?
                as usize;
            if index >= decoded.len() {
                return Err(format!("reference {index} is out of range"));
            }
            decoded[index]
                .clone()
                .ok_or_else(|| format!("reference {index} is not decoded yet (forward reference)"))
        }
        inline => Ok(inline.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_array_and_object_references() {
        let document = serde_json::json!({
            "format": "riftatlas-replay",
            "version": 2,
            "nodes": [
                ["a", [1, 2]],
                ["o", [["a", {"r": 0}], ["b", "x"]]],
                ["o", [["root", {"r": 1}], ["n", 3]]]
            ],
            "root": {"r": 2}
        });
        let decoded = decode_document(&document).unwrap();
        assert_eq!(decoded["root"]["a"], serde_json::json!([1, 2]));
        assert_eq!(decoded["root"]["b"], serde_json::json!("x"));
        assert_eq!(decoded["n"], serde_json::json!(3));
    }

    #[test]
    fn rejects_forward_references() {
        let document = serde_json::json!({
            "format": "riftatlas-replay",
            "version": 2,
            "nodes": [["a", [{"r": 1}]], ["a", []]],
            "root": {"r": 0}
        });
        assert!(decode_document(&document).is_err());
    }

    #[test]
    fn rejects_wrong_format() {
        let document = serde_json::json!({"format": "other", "version": 2, "nodes": [], "root": 0});
        assert!(decode_document(&document).is_err());
    }
}
