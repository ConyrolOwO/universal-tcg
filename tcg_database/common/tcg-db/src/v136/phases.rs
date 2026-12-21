//! Verified V136 player phase observers preserve capture and resolution timing.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{Effect, EventFilter, TriggerCapture},
    expr::{BoolExpr, EntityExpr, FilterExpr, PlayerExpr, ZoneExpr},
};

use super::super::{Unsupported, spells};
use super::{lower_body, object};

pub(in crate::v136) fn lower_verified_beginning(
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<Effect>, Unsupported> {
    if metadata["kind"] != "legend"
        || metadata["phase_observer_runtime_version"] != 1
        || metadata["permanent_schema_version"] != 1
        || metadata["timing"] != "normal"
        || metadata["energy"] != 0
        || metadata["power"] != 0
        || metadata.get("might") != Some(&Value::Null)
        || metadata["keywords"] != json!([])
        || id != "rules-0"
    {
        return Ok(None);
    }

    let body = [json!({
        "op": "IfPredicate", "args": {
            "rule": "riftbound.phase_hand_count", "predicate": {"maximum": 1},
            "then": [{"op": "Draw", "args": {"count": 1, "player": "actor"}}]
        }
    })];
    let event = json!({
        "kind": "beginning_phase_observer", "phase_source_kind": "legend", "capture_condition": "always"
    });
    let mut signed_event = event.clone();
    signed_event["object"] = json!("source");
    if registrations
        != [json!({
            "op": "RegisterAbility", "args": {"kind": "triggered", "event": signed_event, "then": body}
        })]
    {
        return Ok(None);
    }

    let mut definition_event = event;
    definition_event["anchor"] = json!("object");
    if metadata["permanent_definition"]
        != json!({
            "kind": "legend", "triggers": [{"event": definition_event, "then": body}]
        })
    {
        return Err(Unsupported::new(
            "metadata.permanent_definition",
            "Beginning Phase definition disagrees with the registration",
        ));
    }
    let signed = serde_json::to_vec(
        &json!({"instructions": registrations, "kind": "legend", "schema_version": 1}),
    )
    .map_err(|error| Unsupported::new("metadata.permanent_sha256", error.to_string()))?;
    let digest = format!("{:x}", Sha256::digest(signed));
    if metadata["permanent_sha256"].as_str() != Some(digest.as_str()) {
        return Err(Unsupported::new(
            "metadata.permanent_sha256",
            "Beginning Phase registration does not match the signed permanent",
        ));
    }

    let mut base_metadata = object(metadata, "ability/beginning_phase_observer")?.clone();
    for field in [
        "permanent_definition",
        "permanent_schema_version",
        "permanent_sha256",
        "phase_observer_runtime_version",
    ] {
        base_metadata.remove(field);
    }
    spells::check_metadata(&Value::Object(base_metadata), false)?;

    Ok(Some(Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id,
        active_zones: vec!["legend".into()],
        event: Box::new(EventFilter {
            // Match the old trigger window before Holding and channeling, not
            // a turn-level event that arrives after Beginning Phase scoring.
            event: "beginning_phase_start".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: None,
            from: None,
            to: None,
            condition: Some(BoolExpr::Matches {
                entity: EntityExpr::SelfEntity {},
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        FilterExpr::CardType {
                            card_type: "legend".into(),
                        },
                        FilterExpr::ControlledBy {
                            player: PlayerExpr::Actor {},
                        },
                        FilterExpr::InZone {
                            zone: ZoneExpr::Owned {
                                zone: "legend".into(),
                                owner: PlayerExpr::Actor {},
                            },
                        },
                    ],
                }),
            }),
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body: lower_body(&body)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed_observer() -> (Value, Vec<Value>) {
        let body = json!([{
            "op": "IfPredicate", "args": {
                "rule": "riftbound.phase_hand_count", "predicate": {"maximum": 1},
                "then": [{"op": "Draw", "args": {"count": 1, "player": "actor"}}]
            }
        }]);
        let metadata = json!({
            "compiler": "phase_observer", "kind": "legend", "phase_observer_runtime_version": 1,
            "permanent_schema_version": 1, "hidden": false, "timing": "normal", "energy": 0,
            "power": 0, "might": null, "keywords": [],
            "permanent_sha256": "90c365c1f80c3203cc60bee7ba36389131d8e25331ae8f15f98039944cc6bc1c",
            "permanent_definition": {"kind": "legend", "triggers": [{
                "event": {"kind": "beginning_phase_observer", "phase_source_kind": "legend", "capture_condition": "always", "anchor": "object"},
                "then": body
            }]}
        });
        let registration = json!({"op": "RegisterAbility", "args": {"kind": "triggered", "then": body,
            "event": {"kind": "beginning_phase_observer", "phase_source_kind": "legend", "capture_condition": "always", "object": "source"}
        }});
        (metadata, vec![registration])
    }

    #[test]
    fn captures_beginning_before_scoring_and_counts_hand_only_on_resolution() {
        let (metadata, registrations) = signed_observer();
        let effect = lower_verified_beginning(&metadata, &registrations, "rules-0".into())
            .unwrap()
            .unwrap();
        let effect = serde_json::to_value(effect).unwrap();
        assert_eq!(effect["active_zones"], json!(["legend"]));
        let event = &effect["event"];
        assert_eq!(event["event"], "beginning_phase_start");
        assert_eq!(event["player"]["kind"], "actor");
        assert!(event["subject"].is_null());
        assert_eq!(event["condition"]["kind"], "matches");
        assert_eq!(event["condition"]["entity"]["kind"], "self");
        let filters = &event["condition"]["filter"]["filters"];
        assert_eq!(filters[0]["card_type"], "legend");
        assert_eq!(filters[1]["player"]["kind"], "actor");
        assert_eq!(filters[2]["zone"]["zone"], "legend");
        assert_eq!(filters[2]["zone"]["owner"]["kind"], "actor");
        assert!(effect["condition"].is_null());
        let branch = &effect["body"][0];
        assert_eq!(branch["op"], "branch");
        assert_eq!(branch["condition"]["comparison"]["kind"], "less_or_equal");
        assert_eq!(branch["condition"]["left"]["kind"], "count");
        let zone = &branch["condition"]["left"]["entities"]["filter"]["zone"];
        assert_eq!(zone["zone"], "hand");
        assert_eq!(zone["owner"]["kind"], "actor");
        assert_eq!(branch["condition"]["right"]["value"], 1);
        assert_eq!(branch["then"][0]["intent"]["kind"], "draw");
        assert_eq!(branch["then"][0]["intent"]["count"]["value"], 1);
        assert_eq!(branch["else"], json!([]));
    }

    #[test]
    fn rejects_changed_definition_digest_and_unverified_capture_predicates() {
        let (mut metadata, mut registrations) = signed_observer();
        metadata["permanent_definition"]["triggers"][0]["event"]["anchor"] = json!("player");
        assert_eq!(
            lower_verified_beginning(&metadata, &registrations, "rules-0".into())
                .unwrap_err()
                .mechanism,
            "metadata.permanent_definition"
        );
        let (mut metadata, _) = signed_observer();
        metadata["permanent_sha256"] = json!("mismatch");
        assert_eq!(
            lower_verified_beginning(&metadata, &registrations, "rules-0".into())
                .unwrap_err()
                .mechanism,
            "metadata.permanent_sha256"
        );
        let (metadata, _) = signed_observer();
        registrations[0]["args"]["event"]["capture_condition"] = json!("fewer_runes");
        assert!(
            lower_verified_beginning(&metadata, &registrations, "rules-0".into())
                .unwrap()
                .is_none()
        );
    }
}
