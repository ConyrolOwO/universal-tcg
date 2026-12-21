//! Verify the redundant V136 permanent declarations against their actual tape.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{Effect, EventFilter, TriggerCapture},
    expr::{EntityExpr, FilterExpr, PlayerExpr},
};

use super::{Unsupported, instructions::lower_body, source::LegacySlot};

const DEFINITION: &str = "permanent_definition";
const SCHEMA: &str = "permanent_schema_version";
const SHA256: &str = "permanent_sha256";
const FIELD_ZONE: &str = "battlefields";

/// Confirm the authored trigger schema produces the complete original tape.
/// Keep every other field for the downstream semantic verifier.
pub(super) fn verified_metadata(slot: &LegacySlot) -> Result<Option<Value>, Unsupported> {
    let metadata = &slot.metadata;
    if metadata["compiler"] != "permanent_composition" || metadata["permanent_runtime_version"] != 2
    {
        return Ok(None);
    }
    if slot.slot != "rules" || slot.status != "executable" || metadata[SCHEMA] != 1 {
        return Err(definition_error(
            "expected an executable V136 schema 1 permanent",
        ));
    }
    let kind = metadata["kind"]
        .as_str()
        .filter(|&kind| matches!(kind, "unit" | "battlefield"))
        .ok_or_else(|| definition_error("unverified kind for the V136 permanent compiler"))?;
    let instructions = rebuild(&metadata[DEFINITION], kind)?;
    if instructions != slot.instructions {
        return Err(definition_error(
            "the signed definition does not reproduce the complete ordered registration tape",
        ));
    }
    let signed = json!({"schema_version":1, "kind":kind, "instructions":instructions});
    // The frozen signature inputs are ASCII and use the compact sorted-key
    // encoding shared by this serde_json workspace and the V136 compiler.
    let signed = serde_json::to_vec(&signed)
        .map_err(|error| Unsupported::new("metadata.permanent_sha256", error.to_string()))?;
    let digest = format!("{:x}", Sha256::digest(signed));
    if metadata[SHA256].as_str() != Some(digest.as_str()) {
        return Err(Unsupported::new(
            "metadata.permanent_sha256",
            "the rebuilt registration tape does not match the permanent digest",
        ));
    }
    let mut remaining = metadata
        .as_object()
        .ok_or_else(|| definition_error("expected an object for permanent metadata"))?
        .clone();
    for key in [DEFINITION, SCHEMA, SHA256] {
        remaining.remove(key);
    }
    Ok(Some(Value::Object(remaining)))
}

fn rebuild(definition: &Value, kind: &str) -> Result<Vec<Value>, Unsupported> {
    let expected_anchors: &[&str] = match kind {
        "unit" => &["object", "unit"],
        "battlefield" => &["battlefield"],
        "legend" | "gear" => &["object"],
        _ => return Err(definition_error("unrecognized permanent kind")),
    };
    let definition = exact_object(definition, &["kind", "triggers"])?;
    if definition["kind"] != kind {
        return Err(definition_error(
            "the permanent kind disagrees with its definition",
        ));
    }
    let triggers = definition["triggers"]
        .as_array()
        .filter(|triggers| !triggers.is_empty())
        .ok_or_else(|| definition_error("expected at least one permanent trigger"))?;
    triggers
        .iter()
        .map(|trigger| {
            let trigger = exact_object(trigger, &["event", "then"])?;
            let mut event = trigger["event"]
                .as_object()
                .ok_or_else(|| definition_error("expected a permanent trigger event"))?
                .clone();
            let anchor = event
                .remove("anchor")
                .and_then(|anchor| {
                    expected_anchors
                        .iter()
                        .find(|&&allowed| anchor == allowed)
                        .copied()
                })
                .ok_or_else(|| {
                    definition_error("the anchor is not valid for this permanent kind")
                })?;
            if event.contains_key(anchor)
                || event.get("kind").and_then(Value::as_str).is_none()
                || !trigger["then"].is_array()
            {
                return Err(definition_error("malformed permanent trigger registration"));
            }
            event.insert(anchor.into(), json!("source"));
            Ok(json!({
                "op":"RegisterAbility",
                "args":{"kind":"triggered", "event":event, "then":trigger["then"]}
            }))
        })
        .collect()
}

fn exact_object<'a>(
    value: &'a Value,
    fields: &[&str],
) -> Result<&'a Map<String, Value>, Unsupported> {
    value
        .as_object()
        .filter(|object| {
            object.len() == fields.len() && fields.iter().all(|key| object.contains_key(*key))
        })
        .ok_or_else(|| {
            definition_error("the permanent declaration has unexpected or missing fields")
        })
}

fn definition_error(detail: &'static str) -> Unsupported {
    Unsupported::new("metadata.permanent_definition", detail)
}

/// Capture a source battlefield's own scoring event. The rules host supplies
/// the scoring seat as actor and the field card as subject, before dispatching
/// the separate triggers whose sources are units occupying that field.
pub(super) fn lower_battlefield(
    metadata: &Value,
    event: &Value,
    body: &Value,
    id: String,
) -> Result<Effect, Unsupported> {
    let mechanism = "ability/battlefield_score";
    let reject = || {
        Unsupported::new(
            mechanism,
            "expected the verified optional battlefield trigger",
        )
    };
    if metadata["compiler"] != "permanent_composition"
        || metadata["permanent_runtime_version"] != 2
        || metadata["kind"] != "battlefield"
        || metadata["hidden"] != false
        || metadata["timing"] != "normal"
        || metadata["energy"] != 0
        || metadata["power"] != 0
        || metadata["keywords"] != json!([])
    {
        return Err(reject());
    }
    let channel = json!({
        "op":"CallRule",
        "args":{"rule":"riftbound.channel_runes", "player":"actor", "count":1, "ready":false}
    });
    let discard = json!({
        "op":"CallRule",
        "args":{"rule":"riftbound.discard_from_hand", "player":"actor", "count":1}
    });
    let body = body.as_array().ok_or_else(reject)?;
    let event_kind = if *event
        == json!({"kind":"hold", "battlefield":"source", "optional_on_finalize":true})
        && body.as_slice() == [channel.clone()]
    {
        "battlefield_hold"
    } else if *event
        == json!({"kind":"conquer", "battlefield":"source", "optional_on_finalize":true})
        && body.as_slice() == [discard, channel]
    {
        "battlefield_conquer"
    } else {
        return Err(reject());
    };
    Ok(Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id,
        active_zones: vec![FIELD_ZONE.into()],
        event: Box::new(EventFilter {
            event: event_kind.into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(FilterExpr::Entity {
                entity: EntityExpr::SelfEntity {},
            }),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: true,
        chooser: Some(PlayerExpr::Actor {}),
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body: lower_body(body)?,
    })
}

#[cfg(test)]
mod tests {
    use crate::ir::instructions::{Instruction, Intent, Orientation};

    use super::*;

    fn fixture(
        kind: &str,
        event: &str,
        anchor: &str,
        optional: bool,
        body: Vec<Value>,
        digest: &str,
    ) -> LegacySlot {
        let mut definition_event = json!({"anchor":anchor, "kind":event});
        let mut compiled_event = json!({(anchor):"source", "kind":event});
        if optional {
            definition_event["optional_on_finalize"] = json!(true);
            compiled_event["optional_on_finalize"] = json!(true);
        }
        LegacySlot {
            card_id: "riftbound:fixture".into(),
            instructions: vec![json!({
                "op":"RegisterAbility",
                "args":{"kind":"triggered", "event":compiled_event, "then":body},
            })],
            metadata: json!({
                "compiler":"permanent_composition", "permanent_runtime_version":2,
                "permanent_schema_version":1, "permanent_sha256":digest,
                "kind":kind, "timing":"normal", "hidden":false, "energy":0, "power":0, "keywords":[],
                "permanent_definition":{"kind":kind, "triggers":[{"event":definition_event, "then":body}]}
            }),
            program_sha256: None,
            revision_id: String::new(),
            slot: "rules".into(),
            source_text: String::new(),
            status: "executable".into(),
        }
    }

    fn channel() -> Value {
        json!({"op":"CallRule", "args":{
            "rule":"riftbound.channel_runes", "player":"actor", "count":1, "ready":false
        }})
    }

    fn move_draw() -> LegacySlot {
        fixture(
            "unit",
            "move",
            "unit",
            false,
            vec![json!({"op":"Draw", "args":{"count":1, "player":"actor"}})],
            "6dd12b20532be0d4dd18ab8069905f11d217c8c6186cbc1b226dc4b76ec129f5",
        )
    }

    #[test]
    fn verifies_the_frozen_digest_and_removes_only_the_redundant_fields() {
        let mut slot = move_draw();
        slot.metadata["activation_entry"] = json!({"payment_required":true});
        let remaining = verified_metadata(&slot).unwrap().unwrap();
        for field in [DEFINITION, SCHEMA, SHA256] {
            assert!(remaining.get(field).is_none());
            assert!(slot.metadata.get(field).is_some());
        }
        assert_eq!(
            remaining["activation_entry"],
            slot.metadata["activation_entry"]
        );
        assert_eq!(remaining["permanent_runtime_version"], 2);

        slot.metadata["compiler"] = json!("phase_observer");
        assert!(verified_metadata(&slot).unwrap().is_none());
    }

    #[test]
    fn rejects_tampered_hash_event_order_and_additional_registrations() {
        let mut slot = move_draw();
        slot.metadata[SHA256] = json!("unverified");
        assert_eq!(
            verified_metadata(&slot).unwrap_err().mechanism,
            "metadata.permanent_sha256"
        );
        let mut slot = move_draw();
        slot.metadata[DEFINITION]["triggers"][0]["event"]["unit"] = json!("new_target");
        assert_eq!(
            verified_metadata(&slot).unwrap_err().mechanism,
            "metadata.permanent_definition"
        );
        let mut slot = move_draw();
        slot.instructions
            .push(json!({"op":"RegisterInterceptor", "args":{}}));
        assert_eq!(
            verified_metadata(&slot).unwrap_err().mechanism,
            "metadata.permanent_definition"
        );
        let mut slot = move_draw();
        slot.instructions[0]["args"]["then"][0]["args"]["count"] = json!(2);
        assert_eq!(
            verified_metadata(&slot).unwrap_err().mechanism,
            "metadata.permanent_definition"
        );
        let mut slot = move_draw();
        let second = fixture("unit", "hold", "unit", true, vec![channel()], "");
        slot.metadata[DEFINITION]["triggers"]
            .as_array_mut()
            .unwrap()
            .push(second.metadata[DEFINITION]["triggers"][0].clone());
        slot.instructions.insert(0, second.instructions[0].clone());
        assert_eq!(
            verified_metadata(&slot).unwrap_err().mechanism,
            "metadata.permanent_definition"
        );
    }

    #[test]
    fn optional_battlefield_triggers_keep_the_scoring_seat_subject_and_body_order() {
        let discard = json!({"op":"CallRule", "args":{
            "rule":"riftbound.discard_from_hand", "player":"actor", "count":1
        }});
        for (legacy_event, typed_event, body, digest) in [
            (
                "hold",
                "battlefield_hold",
                vec![channel()],
                "50e219a655ff9870b2fdc8dbbc7ce304bd58742f3ddb8e1398a5c71861ff7f44",
            ),
            (
                "conquer",
                "battlefield_conquer",
                vec![discard, channel()],
                "99159017109670b6a3f14e2f47faa7905f922f0568d67b144f8b008edf27ac13",
            ),
        ] {
            let slot = fixture(
                "battlefield",
                legacy_event,
                "battlefield",
                true,
                body,
                digest,
            );
            let metadata = verified_metadata(&slot).unwrap().unwrap();
            let args = &slot.instructions[0]["args"];
            let effect =
                lower_battlefield(&metadata, &args["event"], &args["then"], "rules-0".into())
                    .unwrap();
            let Effect::Triggered {
                active_zones,
                event,
                capture: TriggerCapture::Current,
                optional: true,
                chooser: Some(PlayerExpr::Actor {}),
                body,
                ..
            } = effect
            else {
                panic!("expected a field scoring trigger with the scoring player choosing");
            };
            assert_eq!(active_zones, [FIELD_ZONE]);
            assert_eq!(event.event, typed_event);
            assert_eq!(event.player, Some(PlayerExpr::Actor {}));
            assert_eq!(
                event.subject,
                Some(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {}
                })
            );
            let Some(Instruction::EmitIntent { intent, bind: None }) = body.last() else {
                panic!("expected channel to be the final operation");
            };
            assert!(matches!(
                intent.as_ref(),
                Intent::MovePrefix {
                    orientation: Orientation::Exhausted,
                    ..
                }
            ));
            if legacy_event == "conquer" {
                assert!(matches!(
                    body.as_slice(),
                    [Instruction::Branch { .. }, Instruction::EmitIntent { .. }]
                ));
            } else {
                assert_eq!(body.len(), 1);
            }
            let mut extra_fee = args["event"].clone();
            extra_fee["trigger_fee"] = json!({"energy":0,"power":{},"exhaust_source":true});
            assert!(
                lower_battlefield(&metadata, &extra_fee, &args["then"], "rules-0".into()).is_err()
            );
        }
    }
}
