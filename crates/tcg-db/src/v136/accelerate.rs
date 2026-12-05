//! Verified V136 printed Accelerate and the remaining independent triggers.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, EntryAfterCost, GrantDuration, PlayGrant,
        PlaySpec, RepeatCost, TimingOverride,
    },
    expr::{BoolExpr, EntityExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::Orientation,
};

use super::{Unsupported, source::LegacySlot};

const COST_ID: &str = "accelerate";
const MECHANISM: &str = "metadata.accelerate";
const ZONES: [&str; 2] = ["hand", "champion"];

#[derive(Debug)]
pub(super) struct AccelerateSlot {
    pub(super) play: PlaySpec,
    pub(super) metadata: Value,
    pub(super) instructions: Vec<Value>,
}

pub(super) fn lower_accelerate(slot: &LegacySlot) -> Result<Option<AccelerateSlot>, Unsupported> {
    match slot.metadata.get("accelerate") {
        None | Some(Value::Bool(false)) => return Ok(None),
        Some(Value::Bool(true)) => {}
        _ => return Err(unsupported("expected a boolean Accelerate declaration")),
    }
    if slot.slot != "rules" || slot.status != "executable" {
        return Err(unsupported(
            "the printed Accelerate must be in the executable rules slot",
        ));
    }
    let [first, rest @ ..] = slot.instructions.as_slice() else {
        return Err(unsupported("missing the paid entry instruction"));
    };
    if *first != json!({"op":"CallRule", "args":{"rule":"riftbound.apply_paid_accelerate"}}) {
        return Err(unsupported(
            "the paid entry instruction must precede the other registrations",
        ));
    }
    let (heading, tail) = slot
        .source_text
        .split_once('\n')
        .unwrap_or((&slot.source_text, ""));
    let Some([domain]) = slot.metadata["domains"].as_array().map(Vec::as_slice) else {
        return Err(unsupported("expected one printed cost domain"));
    };
    let (domain, power_resource) = match domain.as_str() {
        Some("calm") => ("calm", "power_calm"),
        Some("fury") => ("fury", "power_fury"),
        Some("mind") => ("mind", "power_mind"),
        _ => {
            return Err(unsupported(
                "the single printed cost domain is outside the verified family",
            ));
        }
    };
    if heading != printed_heading(domain) {
        return Err(unsupported(
            "the printed Accelerate price or entry wording disagrees with the frozen compiler",
        ));
    }
    let (expected_metadata, expected_rest) = verified_tape(domain, tail, &slot.metadata)?;
    if slot.metadata != expected_metadata || rest != expected_rest.as_slice() {
        return Err(unsupported(
            "the frozen unit metadata and independent registrations differ from the printed program",
        ));
    }
    let mut metadata = slot
        .metadata
        .as_object()
        .expect("matched unit metadata")
        .clone();
    metadata.remove("accelerate");
    Ok(Some(AccelerateSlot {
        play: play_spec(power_resource),
        metadata: Value::Object(metadata),
        instructions: rest.to_vec(),
    }))
}

fn printed_heading(domain: &str) -> String {
    format!(
        "[Accelerate] _(You may pay :rb_energy_1: :rb_rune_{domain}: as an additional cost to have me enter ready.)_"
    )
}

fn verified_tape(
    domain: &str,
    tail: &str,
    metadata: &Value,
) -> Result<(Value, Vec<Value>), Unsupported> {
    let verified = match (domain, tail) {
        ("fury", "") => {
            let energy = match metadata["energy"].as_u64() {
                Some(2) => 2,
                Some(5) => 5,
                _ => {
                    return Err(unsupported(
                        "unverified printed cost for the entry-only program",
                    ));
                }
            };
            (
                unit_metadata("phase1", domain, energy, 0, energy),
                Vec::new(),
            )
        }
        ("fury", "When I conquer, draw 1.") => (
            unit_metadata("catalog", domain, 4, 0, 4),
            vec![trigger(
                json!({"kind":"conquer", "unit":"source"}),
                vec![draw()],
            )],
        ),
        ("fury", "When you play me, give a unit +2 :rb_might: this turn.") => {
            let mut expected = unit_metadata("catalog", domain, 3, 0, 2);
            expected["target_filter"] = json!({"target_kind":"unit"});
            (expected, vec![play_modifier(2)])
        }
        ("mind", "When you play me, give an enemy unit −3 :rb_might: this turn.") => {
            let mut expected = unit_metadata("catalog", domain, 4, 1, 3);
            expected["target_filter"] = json!({"target_kind":"unit", "controller":"enemy"});
            (expected, vec![play_modifier(-3)])
        }
        (
            "calm",
            "[Deathknell] — Channel 2 runes exhausted and draw 1. _(When I die, get the effect.)_",
        ) => {
            let mut expected = unit_metadata("catalog", domain, 7, 0, 6);
            expected["keywords"] = json!(["Accelerate", "Deathknell"]);
            (
                expected,
                vec![trigger(
                    json!({"kind":"unit_dies", "unit":"source", "keyword":"Deathknell"}),
                    vec![
                        json!({"op":"CallRule", "args":{
                            "rule":"riftbound.channel_runes", "count":2, "player":"actor", "ready":false
                        }}),
                        draw(),
                    ],
                )],
            )
        }
        _ => {
            return Err(unsupported(
                "the other printed clauses require an independent verified program",
            ));
        }
    };
    Ok(verified)
}

fn unit_metadata(compiler: &str, domain: &str, energy: u32, power: u32, might: u32) -> Value {
    json!({
        "accelerate":true, "compiler":compiler, "domains":[domain], "energy":energy,
        "hidden":false, "keywords":["Accelerate"], "kind":"unit", "might":might,
        "permanent_runtime_version":1, "power":power, "timing":"normal",
    })
}

fn trigger(event: Value, body: Vec<Value>) -> Value {
    json!({"op":"RegisterAbility", "args":{"kind":"triggered", "event":event, "then":body}})
}

fn draw() -> Value {
    json!({"op":"Draw", "args":{"count":1, "player":"actor"}})
}

fn play_modifier(delta: i32) -> Value {
    trigger(
        json!({"kind":"play_card", "object":"source"}),
        vec![json!({"op":"ModifyStat", "args":{
            "delta":delta, "duration":"end_of_turn", "stat":"might", "targets":"$target"
        }})],
    )
}

pub(super) fn play_spec(power_resource: &str) -> PlaySpec {
    let conditions = ZONES
        .into_iter()
        .map(|zone| BoolExpr::ZoneEquals {
            left: ZoneExpr::EntityZone {
                entity: EntityExpr::SelfEntity {},
            },
            right: ZoneExpr::Owned {
                zone: zone.into(),
                owner: PlayerExpr::Actor {},
            },
        })
        .collect();
    let payments = ["energy", power_resource]
        .into_iter()
        .map(|resource| Cost::Resource {
            payer: None,
            resource: resource.into(),
            amount: IntExpr::Constant { value: 1 },
        })
        .collect();
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: ZONES.into_iter().map(str::to_owned).collect(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::Any { conditions }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        repeat_costs: vec![RepeatCost {
            id: COST_ID.into(),
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
            max_repetitions: 1,
            condition: None,
            extra_mode_selections: 0,
            extra_resolutions: 0,
        }],
        entry_after_cost: Some(EntryAfterCost {
            cost: COST_ID.into(),
            orientation: Orientation::Ready,
        }),
        ..PlaySpec::default()
    }
}

fn unsupported(detail: &'static str) -> Unsupported {
    Unsupported::new(MECHANISM, detail)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(metadata: Value, tail: &str, other: Vec<Value>) -> LegacySlot {
        let domain = metadata["domains"][0].as_str().unwrap();
        let heading = printed_heading(domain);
        let source_text = if tail.is_empty() {
            heading
        } else {
            format!("{heading}\n{tail}")
        };
        let mut instructions =
            vec![json!({"op":"CallRule", "args":{"rule":"riftbound.apply_paid_accelerate"}})];
        instructions.extend(other);
        LegacySlot {
            card_id: "riftbound:fixture".into(),
            instructions,
            metadata,
            program_sha256: None,
            revision_id: String::new(),
            slot: "rules".into(),
            source_text,
            status: "executable".into(),
        }
    }

    #[test]
    fn entry_uses_the_paid_component_without_replacing_the_base_play() {
        for energy in [2, 5] {
            let slot = fixture(
                unit_metadata("phase1", "fury", energy, 0, energy),
                "",
                Vec::new(),
            );
            let lowered = lower_accelerate(&slot).unwrap().unwrap();
            assert!(lowered.instructions.is_empty());
            assert!(lowered.metadata.get("accelerate").is_none());
            assert_eq!(lowered.metadata["energy"], energy);
            assert_eq!(slot.metadata["accelerate"], true);
            let grant = lowered.play.default.unwrap();
            assert_eq!(grant.origin_zones, ["hand", "champion"]);
            assert!(matches!(grant.timing, TimingOverride::Inherit {}));
            assert!(matches!(grant.cost_override, CostOverride::Base {}));
            assert!(
                matches!(grant.condition, Some(BoolExpr::Any { conditions }) if conditions.len() == 2)
            );
            assert!(lowered.play.alt_routes.is_empty());
            assert!(lowered.play.targets.is_empty());
            let [payment] = lowered.play.repeat_costs.as_slice() else {
                panic!("expected one optional named payment");
            };
            assert_eq!(payment.id, COST_ID);
            assert_eq!(payment.max_repetitions, 1);
            assert_eq!(payment.extra_mode_selections, 0);
            let [stage] = payment.cost.stages.as_slice() else {
                panic!("expected one optional payment component");
            };
            assert!(matches!(
                stage.payments.as_slice(),
                [
                    Cost::Resource {
                        payer: None, resource: energy, amount: IntExpr::Constant { value: 1 }
                    },
                    Cost::Resource {
                        payer: None, resource: power, amount: IntExpr::Constant { value: 1 }
                    }
                ] if energy == "energy" && power == "power_fury"
            ));
            let after = lowered.play.entry_after_cost.unwrap();
            assert_eq!(after.cost, payment.id);
            assert_eq!(after.orientation, Orientation::Ready);
        }
    }

    #[test]
    fn keeps_the_entering_ability_and_its_enemy_target_outside_the_play_declaration() {
        let mut metadata = unit_metadata("catalog", "mind", 4, 1, 3);
        metadata["target_filter"] = json!({"controller":"enemy", "target_kind":"unit"});
        let remaining: Vec<Value> = serde_json::from_str(
            r#"[{
            "op": "RegisterAbility",
            "args": {
                "event": {"kind": "play_card", "object": "source"},
                "kind": "triggered",
                "then": [{"op": "ModifyStat", "args": {
                    "delta": -3, "duration": "end_of_turn", "stat": "might", "targets": "$target"
                }}]
            }
        }]"#,
        )
        .unwrap();
        let slot = fixture(
            metadata,
            "When you play me, give an enemy unit −3 :rb_might: this turn.",
            remaining.clone(),
        );
        let lowered = lower_accelerate(&slot).unwrap().unwrap();
        assert_eq!(lowered.instructions, remaining);
        assert!(lowered.play.targets.is_empty());
        assert_eq!(
            lowered.metadata["target_filter"],
            slot.metadata["target_filter"]
        );
        assert!(matches!(
            &lowered.play.repeat_costs[0].cost.stages[0].payments[1],
            Cost::Resource { resource, .. } if resource == "power_mind"
        ));
    }

    #[test]
    fn refuses_unproved_prices_registration_shapes_and_extra_costs() {
        let make = || fixture(unit_metadata("phase1", "fury", 2, 0, 2), "", Vec::new());
        let mut slot = make();
        slot.metadata["play_energy_discount"] = json!({"metric":"friendly_mighty_units","per":2});
        assert_eq!(lower_accelerate(&slot).unwrap_err().mechanism, MECHANISM);
        let mut slot = make();
        slot.metadata["hidden"] = json!(true);
        assert!(lower_accelerate(&slot).is_err());
        let mut slot = make();
        slot.source_text = slot.source_text.replace(":rb_energy_1:", ":rb_energy_2:");
        assert!(lower_accelerate(&slot).is_err());
        let mut slot = make();
        slot.instructions[0]["args"]["player"] = json!("actor");
        assert!(lower_accelerate(&slot).is_err());
        let mut slot = make();
        slot.instructions.push(trigger(
            json!({"kind":"play_card","object":"source"}),
            vec![draw()],
        ));
        assert!(lower_accelerate(&slot).is_err());
        let mut slot = make();
        slot.metadata["accelerate"] = json!(false);
        assert!(lower_accelerate(&slot).unwrap().is_none());
    }
}
