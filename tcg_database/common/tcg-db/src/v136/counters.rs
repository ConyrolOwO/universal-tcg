//! Lower verified counter placements while retaining their batch boundaries.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, TriggerCapture},
    expr::{BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent},
};

use super::Unsupported;

const RULE: &str = "riftbound.buff";

/// Peak Guardian applies two independently observable batches. The second
/// selector uses the source's current Battlefield zone when it resolves.
pub(super) fn lower_peak_registration(
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<Effect>, Unsupported> {
    let expected_metadata = json!({
        "accelerate":false, "compiler":"buff", "domains":["order"], "energy":6,
        "hidden":false, "keywords":[], "kind":"unit", "might":5,
        "permanent_runtime_version":16, "power":1, "timing":"normal"
    });
    if metadata != &expected_metadata {
        return Ok(None);
    }
    let expected_registration = json!({"op":"RegisterAbility","args":{
        "event":{"kind":"play_card","object":"source","track_source_since":true},
        "kind":"triggered",
        "then":[
            {"op":"CallRule","args":{"rule":RULE,"targets":"source"}},
            {"op":"CallRule","args":{"rule":RULE,"targets":{
                "controller":"actor","exclude_source":true,"kind":"unit","location":"source_battlefield"
            }}}
        ]
    }});
    if registrations != [expected_registration] {
        return Err(Unsupported::new(
            RULE,
            "this card requires the original self placement followed by the current Battlefield group",
        ));
    }

    let battlefield = FilterExpr::ZoneKind {
        zone: "battlefield".into(),
    };
    let unit = FilterExpr::CardType {
        card_type: "unit".into(),
    };
    let source = FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    };
    let board = FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::ZoneKind {
                zone: "base".into(),
            },
            battlefield.clone(),
        ],
    };
    let own_placement = place_while_source_matches(
        FilterExpr::All {
            filters: vec![board, unit.clone()],
        },
        EntitySetExpr::Entities {
            entities: vec![EntityExpr::SelfEntity {}],
        },
    );
    let local_placement = place_while_source_matches(
        FilterExpr::All {
            filters: vec![battlefield, unit.clone()],
        },
        EntitySetExpr::ZoneMembers {
            zone: ZoneExpr::EntityZone {
                entity: EntityExpr::SelfEntity {},
            },
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    unit,
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                    FilterExpr::Not {
                        filter: Box::new(source.clone()),
                    },
                ],
            }),
        },
    );
    Ok(Some(Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id,
        capture: TriggerCapture::Current,
        keyword: None,
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(EventFilter {
            event: "play_card".into(),
            player: None,
            subject: Some(source),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: None,
        }),
        optional: false,
        chooser: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body: vec![own_placement, local_placement],
    }))
}

fn place_while_source_matches(filter: FilterExpr, targets: EntitySetExpr) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(filter),
        }),
        then: vec![Instruction::EmitIntent {
            intent: Box::new(Intent::AddCounters {
                targets,
                counter: "buff".into(),
                amount: IntExpr::Constant { value: 1 },
            }),
            bind: None,
        }],
        otherwise: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frozen() -> (Value, Value) {
        (
            json!({
                "accelerate":false, "compiler":"buff", "domains":["order"], "energy":6,"hidden":false,
                "keywords":[], "kind":"unit", "might":5, "permanent_runtime_version":16, "power":1, "timing":"normal"
            }),
            json!({"op":"RegisterAbility","args":{
                "event":{"kind":"play_card","object":"source","track_source_since":true}, "kind":"triggered",
                "then":[
                    {"op":"CallRule","args":{"rule":RULE,"targets":"source"}},
                    {"op":"CallRule","args":{"rule":RULE,"targets":{
                        "controller":"actor","exclude_source":true,"kind":"unit","location":"source_battlefield"
                    }}}
                ]
            }}),
        )
    }

    #[test]
    fn peak_guardian_authorizes_two_ordered_batches_and_no_targets() {
        let (metadata, registration) = frozen();
        let effect = lower_peak_registration(&metadata, &[registration], "rules-0".into())
            .unwrap()
            .unwrap();
        let shape = serde_json::to_value(effect).unwrap();
        assert_eq!(shape["event"]["event"], "play_card");
        assert_eq!(shape["event"]["subject"]["entity"]["kind"], "self");
        assert_eq!(shape["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(shape["targets"], json!([]));
        let body = shape["body"].as_array().unwrap();
        assert_eq!(body.len(), 2);
        for step in body {
            assert_eq!(step["condition"]["entity"]["kind"], "self");
            let intent = &step["then"][0]["intent"];
            assert_eq!(intent["kind"], "add_counters");
            assert_eq!(intent["counter"], "buff");
            assert_eq!(intent["amount"]["value"], 1);
        }
        assert_eq!(
            body[1]["condition"]["filter"]["filters"][0]["zone"],
            "battlefield"
        );
        let local = &body[1]["then"][0]["intent"]["targets"];
        assert_eq!(local["kind"], "zone_members");
        assert_eq!(local["zone"]["entity"]["kind"], "self");
        assert_eq!(local["filter"]["filters"][1]["player"]["kind"], "actor");
    }

    #[test]
    fn keep_other_shapes_blocked() {
        let (mut metadata, mut registration) = frozen();
        registration["args"]["event"]["track_source_since"] = json!(false);
        assert!(lower_peak_registration(&metadata, &[registration], "rules-0".into()).is_err());

        let (_, registration) = frozen();
        metadata["accelerate"] = json!(true);
        assert!(
            lower_peak_registration(&metadata, &[registration], "rules-0".into())
                .unwrap()
                .is_none()
        );
    }
}
