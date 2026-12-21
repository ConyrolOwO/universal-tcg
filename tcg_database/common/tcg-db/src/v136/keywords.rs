//! V136 grants whose recipient scope and lifetime have typed equivalents.

use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use crate::ir::{
    declarations::GrantDuration,
    expr::{EntitySetExpr, IntExpr},
    instructions::{Instruction, Intent, KeywordGrant},
};

use super::Unsupported;

const RULE: &str = "riftbound.grant_keywords";

/// Verify the reviewed spell before consuming its two capability markers.
/// Flow, the normal cast and the body are subsequently lowered independently.
pub(super) fn check_perfect_execution(metadata: &Value, body: &[Value]) -> Result<(), Unsupported> {
    let signature = [
        ("kind", json!("spell")),
        ("compiler", json!("reviewed_effects")),
        ("spell_runtime_version", json!(24)),
        ("reviewed_effect_introduced", json!(49)),
        (
            "reviewed_effect_requirements",
            json!(["keyword_grants", "orientation"]),
        ),
        ("domains", json!(["fury"])),
        ("energy", json!(3)),
        ("power", json!(1)),
        ("hidden", json!(false)),
        ("timing", json!("normal")),
        ("keywords", json!(["Assault", "Flow"])),
        ("flow_cost", json!({"energy": 3, "power": 1})),
        ("target_count", json!([1, 1])),
        ("target_filter", json!({"target_kind": "unit"})),
    ];
    let expected_body = [
        json!({"op":"CallRule","args":{"rule":"riftbound.ready","objects":"$target"}}),
        json!({"op":"CallRule","args":{"rule":RULE,"targets":"$target","duration":"end_of_turn",
            "keywords":[{"name":"Assault","value":3}]}}),
    ];
    if signature
        .iter()
        .any(|(key, value)| metadata[*key] != *value)
        || body != expected_body
    {
        return Err(Unsupported::new(
            "metadata.reviewed_effect_requirements",
            "only the reviewed ready-and-Assault spell has a verified Flow grant",
        ));
    }
    Ok(())
}

pub(super) fn lower_grant(
    args: &Map<String, Value>,
    targets: EntitySetExpr,
) -> Result<Instruction, Unsupported> {
    if args.len() != 4
        || args.get("rule").and_then(Value::as_str) != Some(RULE)
        || args.get("targets").and_then(Value::as_str) != Some("$target")
        || args.get("duration").and_then(Value::as_str) != Some("end_of_turn")
        || !matches!(&targets, EntitySetExpr::Target { bind } if bind == "target")
    {
        return Err(Unsupported::new(
            RULE,
            "only turn-long grants to the declared target are covered",
        ));
    }
    let keywords = args
        .get("keywords")
        .and_then(Value::as_array)
        .filter(|keywords| !keywords.is_empty())
        .ok_or_else(|| Unsupported::new(RULE, "expected a nonempty list of keywords"))?;

    let mut names = BTreeSet::new();
    let mut grants = Vec::with_capacity(keywords.len());
    for keyword in keywords {
        let item = keyword
            .as_object()
            .ok_or_else(|| Unsupported::new(RULE, "expected a keyword grant object"))?;
        let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
        let argument = match name {
            "Assault" | "Shield" if item.len() == 2 => {
                let value = item
                    .get("value")
                    .and_then(Value::as_i64)
                    .and_then(|value| i32::try_from(value).ok())
                    .filter(|value| *value > 0)
                    .ok_or_else(|| Unsupported::new(RULE, "expected positive keyword value"))?;
                Some(IntExpr::Constant { value })
            }
            "Ganking" | "Tank" if item.len() == 1 => None,
            _ => {
                return Err(Unsupported::new(
                    RULE,
                    "unsupported keyword or operand fields",
                ));
            }
        };
        if !names.insert(name) {
            return Err(Unsupported::new(RULE, "duplicate keyword grant"));
        }
        grants.push(KeywordGrant {
            keyword: name.into(),
            argument,
        });
    }

    Ok(Instruction::EmitIntent {
        bind: None,
        intent: Box::new(Intent::GrantKeywords {
            targets,
            grants,
            active_zones: vec!["base".into(), "battlefield".into()],
            card_type: "unit".into(),
            duration: Box::new(GrantDuration::UntilEndOfTurn {}),
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant(keywords: Value) -> Value {
        json!({"rule": RULE, "targets":"$target", "duration":"end_of_turn", "keywords":keywords})
    }

    fn target() -> EntitySetExpr {
        EntitySetExpr::Target {
            bind: "target".into(),
        }
    }

    #[test]
    fn vault_breaker_keeps_both_grants_in_one_request() {
        let args = grant(json!([{"name":"Assault","value":2},{"name":"Ganking"}]));
        let result = lower_grant(args.as_object().unwrap(), target()).unwrap();
        assert_eq!(
            serde_json::to_value(result).unwrap(),
            json!({
                "op":"emit_intent", "bind":null, "intent":{
                    "kind":"grant_keywords", "targets":{"kind":"target","bind":"target"},
                    "grants":[{"keyword":"Assault","argument":{"kind":"constant","value":2}},
                              {"keyword":"Ganking","argument":null}],
                    "active_zones":["base","battlefield"], "card_type":"unit",
                    "duration":{"kind":"until_end_of_turn"}
                }
            })
        );
    }

    #[test]
    fn rejects_keyword_overrides_and_unsupported_selectors() {
        for entries in [
            json!([]),
            json!([{"name":"Assault","value":0}]),
            json!([{"name":"Ganking","value":2}]),
            json!([{"name":"Tank"},{"name":"Tank"}]),
            json!([{"name":"Deflect","value":1}]),
        ] {
            assert!(lower_grant(grant(entries).as_object().unwrap(), target()).is_err());
        }
        let mut args = grant(json!([{"name":"Assault","value":3}]));
        args["targets"] = json!({"kind":"unit","location":"source"});
        assert!(lower_grant(args.as_object().unwrap(), target()).is_err());
    }
}
