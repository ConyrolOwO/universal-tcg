//! Verify the frozen V136 dispatch for unchosen, global area damage.

use serde_json::{Value, json};

use super::{Unsupported, source::LegacySlot};

pub(super) const AREA_DAMAGE: &str = "riftbound.deal_area_damage";
pub(super) const EXHAUST: &str = "riftbound.exhaust";

const REACTION_TITLE: &str =
    "[Reaction] _(Play any time, even before spells and abilities resolve.)_";
const AVALANCHE: &str = "Deal 3 to all units in bases.";
const FLURRY: &str = "Deal 1 to all units at battlefields.";
const TIBBERS: &str = "When you play me, deal 3 to all units at battlefields.";
const UNCHECKED: &str = "Exhaust all friendly units, then deal 12 to all units at battlefields.";

/// The global damage operand is meaningful in three different V136 handlers.
/// Verify the full source dispatch before lowering a nested or standalone call.
pub(super) fn verified_metadata(slot: &LegacySlot) -> Result<Option<Value>, Unsupported> {
    let metadata = &slot.metadata;
    if metadata.get("area").is_none() && !slot.instructions.iter().any(uses_global_area) {
        return Ok(None);
    }
    let reject = || {
        Unsupported::new(
            AREA_DAMAGE,
            "expected the reviewed global damage text, dispatch metadata and ordered tape",
        )
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || metadata["hidden"] != false
        || [
            "target_filter",
            "target_count",
            "target_constraint",
            "flow_cost",
        ]
        .iter()
        .any(|key| metadata.get(key).is_some())
    {
        return Err(reject());
    }

    let (tape, remove_area) = match slot.source_text.as_str() {
        AVALANCHE if is_spell(metadata, "catalog", 4, "normal") => {
            (vec![damage("bases", 3)], false)
        }
        text if text
            .strip_prefix(REACTION_TITLE)
            .and_then(|rest| rest.strip_prefix('\n'))
            == Some(FLURRY)
            && is_spell(metadata, "catalog", 4, "reaction") =>
        {
            (vec![damage("battlefields", 1)], false)
        }
        TIBBERS
            if metadata["kind"] == "unit"
                && metadata["compiler"] == "permanent_composition"
                && metadata["permanent_runtime_version"] == 2
                && metadata["permanent_schema_version"] == 1
                && metadata["timing"] == "normal"
                && metadata["keywords"] == json!([]) =>
        {
            // The permanent metadata verifier separately checks that the signed
            // definition rebuilds this exact tape and matches its digest.
            (
                vec![json!({
                    "op":"RegisterAbility",
                    "args":{
                        "kind":"triggered",
                        "event":{"kind":"play_card", "object":"source"},
                        "then":[damage("battlefields", 3)]
                    }
                })],
                false,
            )
        }
        UNCHECKED if is_spell(metadata, "composable", 10, "normal") => (
            vec![exhaust_friendly_units(), damage("battlefields", 12)],
            true,
        ),
        _ => return Err(reject()),
    };
    let valid_area = if remove_area {
        metadata.get("area") == Some(&Value::Bool(true))
    } else {
        metadata.get("area").is_none()
    };
    if !valid_area || slot.instructions != tape {
        return Err(reject());
    }
    if !remove_area {
        return Ok(None);
    }
    let mut clean = metadata.as_object().ok_or_else(reject)?.clone();
    clean.remove("area");
    Ok(Some(Value::Object(clean)))
}

fn is_spell(metadata: &Value, compiler: &str, version: u64, timing: &str) -> bool {
    metadata["kind"] == "spell"
        && metadata["compiler"] == compiler
        && metadata["spell_runtime_version"] == version
        && metadata["timing"] == timing
        && metadata["keywords"]
            == if timing == "reaction" {
                json!(["Reaction"])
            } else {
                json!([])
            }
}

fn uses_global_area(node: &Value) -> bool {
    match node.pointer("/args/rule").and_then(Value::as_str) {
        Some(AREA_DAMAGE) => true,
        Some(EXHAUST) => {
            let objects = &node["args"]["objects"];
            objects["kind"] == "unit"
                && objects["controller"] == "actor"
                && objects
                    .as_object()
                    .is_some_and(|objects| objects.len() == 2)
        }
        _ => match node {
            Value::Array(items) => items.iter().any(uses_global_area),
            Value::Object(fields) => fields.values().any(uses_global_area),
            _ => false,
        },
    }
}

fn damage(selector: &str, amount: u16) -> Value {
    json!({"op":"CallRule", "args":{"rule":AREA_DAMAGE, "selector":selector, "amount":amount}})
}

fn exhaust_friendly_units() -> Value {
    json!({"op":"CallRule", "args":{"rule":EXHAUST, "objects":{"kind":"unit", "controller":"actor"}}})
}

#[cfg(test)]
mod tests {
    use crate::ir::{
        expr::{EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
        instructions::{Instruction, Intent, Orientation},
    };

    use super::*;
    use crate::v136::{instructions::lower_body, permanents};

    fn slot(source_text: &str, metadata: Value, instructions: Vec<Value>) -> LegacySlot {
        LegacySlot {
            card_id: "riftbound:fixture".into(),
            revision_id: "fixture".into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: source_text.into(),
            instructions,
            metadata,
            program_sha256: None,
        }
    }

    fn spell(compiler: &str, version: u64, timing: &str) -> Value {
        json!({"hidden":false, "kind":"spell", "compiler":compiler,
            "spell_runtime_version":version, "timing":timing,
            "keywords":if timing == "reaction" { vec!["Reaction"] } else { Vec::new() }})
    }

    #[test]
    fn global_damage_has_one_typed_batch_in_the_intended_zone() {
        let flurry = format!("{REACTION_TITLE}\n{FLURRY}");
        for (text, timing, zone, selector, amount) in [
            (AVALANCHE, "normal", "base", "bases", 3),
            (
                flurry.as_str(),
                "reaction",
                "battlefield",
                "battlefields",
                1,
            ),
        ] {
            let slot = slot(
                text,
                spell("catalog", 4, timing),
                vec![damage(selector, amount)],
            );
            assert!(verified_metadata(&slot).unwrap().is_none());
            let lowered = lower_body(&slot.instructions).unwrap();
            let [
                Instruction::Branch {
                    then, otherwise, ..
                },
            ] = lowered.as_slice()
            else {
                panic!("global damage must skip an empty area")
            };
            assert!(otherwise.is_empty());
            let [Instruction::EmitIntent { intent, bind: None }] = then.as_slice() else {
                panic!("global damage must use one intent")
            };
            let Intent::DealGroupDamage {
                targets: EntitySetExpr::Matching { filter },
                amount: actual,
                source,
            } = intent.as_ref()
            else {
                panic!("expected a simultaneous damage batch")
            };
            assert_eq!(
                *actual,
                IntExpr::Constant {
                    value: i32::from(amount)
                }
            );
            assert_eq!(*source, Some(EntityExpr::SelfEntity {}));
            assert_eq!(
                filter.as_ref(),
                &FilterExpr::All {
                    filters: vec![
                        FilterExpr::CardType {
                            card_type: "unit".into()
                        },
                        FilterExpr::ZoneKind { zone: zone.into() },
                    ]
                }
            );
        }
    }

    #[test]
    fn unchecked_power_first_exhausts_only_friendly_units() {
        let mut metadata = spell("composable", 10, "normal");
        metadata["area"] = json!(true);
        let mut slot = slot(
            UNCHECKED,
            metadata,
            vec![exhaust_friendly_units(), damage("battlefields", 12)],
        );
        let clean = verified_metadata(&slot).unwrap().unwrap();
        assert_eq!(clean, spell("composable", 10, "normal"));
        let lowered = lower_body(&slot.instructions).unwrap();
        let [
            Instruction::Branch { then: exhaust, .. },
            Instruction::Branch { then: damage, .. },
        ] = lowered.as_slice()
        else {
            panic!("expected exhaust and damage in that order")
        };
        let [
            Instruction::EmitIntent {
                intent: orientation,
                ..
            },
        ] = exhaust.as_slice()
        else {
            panic!("expected one orientation batch")
        };
        let Intent::SetGroupOrientation {
            orientation: Orientation::Exhausted,
            targets: EntitySetExpr::Matching { filter },
        } = orientation.as_ref()
        else {
            panic!("expected exhausted friendly units")
        };
        let FilterExpr::All { filters } = filter.as_ref() else {
            panic!("expected board filters")
        };
        assert!(filters.contains(&FilterExpr::ControlledBy {
            player: PlayerExpr::Actor {}
        }));
        assert!(filters.contains(&FilterExpr::CardType {
            card_type: "unit".into()
        }));
        assert!(
            matches!(damage.as_slice(), [Instruction::EmitIntent { intent, .. }]
            if matches!(intent.as_ref(), Intent::DealGroupDamage { amount: IntExpr::Constant { value: 12 }, .. }))
        );

        slot.instructions.swap(0, 1);
        assert!(verified_metadata(&slot).is_err());
        slot.instructions.swap(0, 1);
        slot.instructions[0]["args"]["objects"]["controller"] = json!("enemy");
        assert!(verified_metadata(&slot).is_err());
        assert!(lower_body(&slot.instructions).is_err());
    }

    #[test]
    fn tibbers_rebuilds_the_signed_self_entry_registration() {
        let event = json!({"kind":"play_card", "object":"source"});
        let then = vec![damage("battlefields", 3)];
        let mut slot = slot(
            TIBBERS,
            json!({
                "compiler":"permanent_composition", "permanent_definition":{
                    "kind":"unit", "triggers":[{"event":{"anchor":"object", "kind":"play_card"}, "then":then}]
                },
                "permanent_runtime_version":2, "permanent_schema_version":1,
                "permanent_sha256":"26970563fed2bc02609750a85c8337bd8710f49c27276fc058a13ae3f61df5a3",
                "kind":"unit", "hidden":false, "keywords":[], "timing":"normal"
            }),
            vec![
                json!({"op":"RegisterAbility", "args":{"kind":"triggered", "event":event, "then":then}}),
            ],
        );
        assert!(verified_metadata(&slot).unwrap().is_none());
        assert!(permanents::verified_metadata(&slot).unwrap().is_some());

        slot.instructions[0]["args"]["then"][0]["args"]["selector"] = json!("enemy_combat");
        assert!(verified_metadata(&slot).is_err());
        assert!(permanents::verified_metadata(&slot).is_err());
    }

    #[test]
    fn rejects_unreviewed_area_dispatch_and_preserves_unrelated_metadata() {
        let mut slot = slot(
            AVALANCHE,
            spell("catalog", 4, "normal"),
            vec![damage("bases", 3)],
        );
        slot.metadata["area"] = json!(false);
        assert!(verified_metadata(&slot).is_err());
        slot.metadata.as_object_mut().unwrap().remove("area");
        slot.metadata["target_filter"] = json!({"target_kind":"unit"});
        assert!(verified_metadata(&slot).is_err());
        slot.instructions = vec![json!({"op":"Draw", "args":{"player":"actor", "count":1}})];
        assert!(verified_metadata(&slot).unwrap().is_none());
    }
}
