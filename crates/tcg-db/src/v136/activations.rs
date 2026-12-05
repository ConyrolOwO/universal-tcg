//! Lower reviewed Gear activations whose entry, timing, costs and body agree.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Cost, CostBundle, CostStage, Effect, ObjectCostAction, TimingOverride},
    expr::{BoolExpr, EntityExpr, FilterExpr, PlayerExpr, ZoneExpr},
};

use super::super::{Unsupported, spells};
use super::{
    board_zones, fields, lower_body_with_targets, lower_trigger_target, object, self_filter,
    zone_kind,
};

/// V136's reviewed composed Gear activations exhaust the source after
/// declaring targets and paying Deflect. Accept the ordinary arriving-ready
/// Gear with a positive end-of-turn Might adjustment and no other effects.
pub(in crate::v136) fn lower_verified_activation(
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<Effect>, Unsupported> {
    let [registration] = registrations else {
        return Ok(None);
    };
    if metadata["kind"] != "gear"
        || metadata["compiler"] != "reviewed_effects"
        || metadata["reviewed_effect_introduced"] != 54
        || metadata["reviewed_effect_requirements"] != json!(["composed_activation"])
        || metadata["gear_runtime_version"] != 7
        || metadata["timing"] != "normal"
        || metadata.get("activation_entry") != Some(&Value::Null)
        || metadata["keywords"] != json!([])
        || registration["op"] != "RegisterAbility"
    {
        return Ok(None);
    }
    let ability = &registration["args"];
    let event = &ability["event"];
    if ability["kind"] != "activated"
        || event["kind"] != "riftbound.activated"
        || event["action"] != "modify_might"
        || event["timing"] != "normal"
        || event["cost"] != json!({"energy": 0, "exhaust": true, "power": {}})
        || event["effect_target"] != json!({"target_kind": "unit"})
    {
        return Ok(None);
    }
    let Some(body) = ability["then"].as_array() else {
        return Ok(None);
    };
    let [instruction] = body.as_slice() else {
        return Ok(None);
    };
    let args = &instruction["args"];
    if instruction["op"] != "ModifyStat"
        || args["targets"] != "$target"
        || args["stat"] != "might"
        || args["duration"] != "end_of_turn"
        || !args["delta"].as_i64().is_some_and(|delta| delta > 0)
    {
        return Ok(None);
    }

    let mechanism = "ability/riftbound.activated";
    fields(
        object(registration, mechanism)?,
        &["op", "args"],
        &[],
        mechanism,
    )?;
    fields(
        object(ability, mechanism)?,
        &["kind", "event", "then"],
        &[],
        mechanism,
    )?;
    fields(
        object(event, mechanism)?,
        &["kind", "action", "timing", "cost", "effect_target"],
        &[],
        mechanism,
    )?;
    let mut base_metadata = object(metadata, mechanism)?.clone();
    for field in [
        "activation_entry",
        "gear_runtime_version",
        "reviewed_effect_requirements",
    ] {
        base_metadata.remove(field);
    }
    spells::check_metadata(&Value::Object(base_metadata), false)?;

    let targets = vec![lower_trigger_target(
        &event["effect_target"],
        None,
        false,
        mechanism,
    )?];
    let body = lower_body_with_targets(body, &targets)?;
    Ok(Some(Effect::Activated {
        id,
        active_zones: board_zones(),
        timing: TimingOverride::Inherit {},
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Object {
                    action: ObjectCostAction::Exhaust {},
                    candidates: self_filter(),
                    count: [1, 1],
                    bind: None,
                }],
            }],
        },
        targets,
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::AnyOf {
                filters: vec![
                    FilterExpr::InZone {
                        zone: ZoneExpr::Owned {
                            zone: "base".into(),
                            owner: PlayerExpr::Actor {},
                        },
                    },
                    zone_kind("battlefield"),
                ],
            }),
        }),
        usage_limit: None,
        body,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reviewed() -> (Value, Value) {
        (
            json!({
                "kind": "gear", "compiler": "reviewed_effects", "reviewed_effect_introduced": 54,
                "reviewed_effect_requirements": ["composed_activation"], "gear_runtime_version": 7,
                "timing": "normal", "activation_entry": null, "hidden": false, "keywords": []
            }),
            json!({
                "op": "RegisterAbility", "args": {
                    "kind": "activated", "event": {
                        "kind": "riftbound.activated", "action": "modify_might", "timing": "normal",
                        "cost": {"energy": 0, "exhaust": true, "power": {}},
                        "effect_target": {"target_kind": "unit"}
                    }, "then": [{"op": "ModifyStat", "args": {
                        "delta": 3, "stat": "might", "duration": "end_of_turn", "targets": "$target"
                    }}]
                }
            }),
        )
    }

    #[test]
    fn verified_gear_declares_target_before_a_cost_paid_by_the_source() {
        let (metadata, registration) = reviewed();
        let effect = lower_verified_activation(&metadata, &[registration], "rules-0".into())
            .unwrap()
            .unwrap();
        let typed = serde_json::to_value(effect).unwrap();
        assert_eq!(typed["kind"], "activated");
        assert_eq!(typed["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(typed["timing"]["kind"], "inherit");
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["action"]["kind"],
            "exhaust"
        );
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["candidates"]["entity"]["kind"],
            "self"
        );
        assert_eq!(typed["targets"][0]["count"], json!([1, 1]));
        assert_eq!(
            typed["condition"]["filter"]["filters"][0]["zone"]["owner"]["kind"],
            "actor"
        );
        assert_eq!(
            typed["body"][0]["body"][0]["intent"]["modifier"]["amount"]["value"],
            3
        );
        assert!(typed["usage_limit"].is_null());
    }

    #[test]
    fn entry_payment_usage_and_extra_effect_variants_remain_unhandled() {
        let (metadata, registration) = reviewed();
        let mut exhausted = metadata.clone();
        exhausted["activation_entry"] = json!("exhausted");
        assert!(
            lower_verified_activation(&exhausted, std::slice::from_ref(&registration), "x".into())
                .unwrap()
                .is_none()
        );

        let mut cost = registration.clone();
        cost["args"]["event"]["cost"]["energy"] = json!(1);
        assert!(
            lower_verified_activation(&metadata, &[cost], "x".into())
                .unwrap()
                .is_none()
        );
        let mut limit = registration.clone();
        limit["args"]["event"]["once_per_turn"] = json!(true);
        assert!(lower_verified_activation(&metadata, &[limit], "x".into()).is_err());
        assert!(
            lower_verified_activation(&metadata, &[registration.clone(), registration], "x".into())
                .unwrap()
                .is_none()
        );
    }
}
