//! Frozen V136 delayed effects that reuse a subject from each committed event.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, EventFilter, PlaySpec, Subroutine, SubroutineParameter, TimingOverride,
    },
    expr::{BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{Instruction, Intent, RegisterType, TriggerDuration},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const RALLY: &str = "riftbound:rally-the-troops";
const REVISION: &str = "0bd6771578defe07dc801a457a6f56f8625e5073421bbe22ddb937a2c58f2326";
const PROGRAM: &str = "91f9987e6a678e01e710965399f4e747b584d14c6ab55a0039eecf1441eb4f5c";
const TEXT: &str = "[Action] _(Play on your turn or in showdowns.)_\nWhen a friendly unit is played this turn, buff it. _(If it doesn’t have a buff, it gets a +1 :rb_might: buff.)_\nDraw 1.";
const BODY: &str = "buff-played-unit";
const PLAYED: &str = "played";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != RALLY {
        return Ok(false);
    }
    if card.card != RALLY
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || slot.source_text != TEXT
        || slot.metadata != rally_metadata()
        || slot.instructions != rally_tape()
        || gameplay != &rally_gameplay()
    {
        return Err(Unsupported::new(
            "ability.expiring_event_effect",
            "the signed Rally observer or effective gameplay differs from the audited profile",
        ));
    }
    install_hand_resolution(
        card,
        "rules",
        TimingOverride::Named {
            timing: "action".into(),
        },
        PlaySpec::default(),
        vec![
            Instruction::RegisterDelayedTrigger {
                event: Box::new(EventFilter {
                    player: Some(PlayerExpr::Actor {}),
                    completed_play: Some(CompletedPlayFilter {
                        card_type: Some("unit".into()),
                        ..CompletedPlayFilter::default()
                    }),
                    ..event("completed_play")
                }),
                duration: TriggerDuration::UntilEvent {
                    event: Box::new(event("turn_ended")),
                },
                body_ref: BODY.into(),
                capture_regs: Vec::new(),
                capture_event_subject: true,
            },
            emit(Intent::Draw {
                player: PlayerExpr::Actor {},
                count: IntExpr::Constant { value: 1 },
            }),
        ],
    )?;
    card.subroutines.push(buff_played_unit());
    Ok(true)
}

fn buff_played_unit() -> Subroutine {
    let played = EntityExpr::Input {
        name: PLAYED.into(),
    };
    Subroutine {
        id: BODY.into(),
        parameters: vec![SubroutineParameter {
            name: PLAYED.into(),
            register_type: RegisterType::Entity,
        }],
        return_type: None,
        // A play completion locks the subject's incarnation. A transition
        // within the board preserves it, while leaving the board and coming
        // back does not. Its new controller is irrelevant to the pending buff.
        body: vec![Instruction::Branch {
            condition: Box::new(BoolExpr::Matches {
                entity: played.clone(),
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        FilterExpr::CardType {
                            card_type: "unit".into(),
                        },
                        FilterExpr::AnyOf {
                            filters: ["base", "battlefield"]
                                .into_iter()
                                .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                                .collect(),
                        },
                    ],
                }),
            }),
            then: vec![emit(Intent::AddCounters {
                targets: EntitySetExpr::Entities {
                    entities: vec![played],
                },
                counter: "buff".into(),
                amount: IntExpr::Constant { value: 1 },
            })],
            otherwise: Vec::new(),
        }],
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: None,
        subject: None,
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn rally_metadata() -> Value {
    json!({"domains":["order"],"energy":2,"hidden":false,"keywords":["Action"],
        "kind":"spell","power":0,"timing":"action","expiring_event_effect_profile":"buff_played_unit",
        "expiring_event_effect_version":1,"spell_runtime_version":5})
}

fn rally_tape() -> [Value; 3] {
    [
        json!({"op":"RegisterAbility","args":{"event":{"kind":"play_card","expiring_event_effect":"buff_played_unit"},
            "kind":"triggered","then":[{"op":"CallRule","args":{"operation":"resolve",
                "profile":"buff_played_unit","rule":"riftbound.expiring_event_effect"}}]}}),
        json!({"op":"CallRule","args":{"operation":"schedule","profile":"buff_played_unit",
            "rule":"riftbound.expiring_event_effect"}}),
        json!({"op":"Draw","args":{"count":1,"player":"actor"}}),
    ]
}

fn rally_gameplay() -> Value {
    json!({"card_types":["spell"],"domains":["order"],"cost":{"energy":2,"power":null},
        "stats":{"might":null,"might_bonus":null},
        "keywords":[{"name":"Action","source_listed":true,"is_cost_keyword":false,
            "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":"","parameters":null}]}],
        "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
        "effect_constraints":{},"token_card_ids":["riftbound:buff"]})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (LegacySlot, CardBehaviorIR) {
        (
            LegacySlot {
                card_id: RALLY.into(),
                instructions: rally_tape().into(),
                metadata: rally_metadata(),
                program_sha256: Some(PROGRAM.into()),
                revision_id: REVISION.into(),
                slot: "rules".into(),
                source_text: TEXT.into(),
                status: "executable".into(),
            },
            serde_json::from_value(json!({"card":RALLY})).unwrap(),
        )
    }

    #[test]
    fn registers_before_drawing_and_captures_the_friendly_play_receipt_without_targeting() {
        let (slot, mut card) = fixture();
        assert!(lower(&slot, &rally_gameplay(), &mut card).unwrap());
        let lowered = serde_json::to_value(card).unwrap();
        assert_eq!(lowered["play"]["default"]["timing"]["timing"], "action");
        assert_eq!(lowered["play"]["targets"], json!([]));
        let body = &lowered["effects"][0]["body"];
        assert_eq!(body[0]["op"], "register_delayed_trigger");
        assert_eq!(body[0]["event"]["event"], "completed_play");
        assert_eq!(body[0]["event"]["player"]["kind"], "actor");
        assert_eq!(body[0]["event"]["completed_play"]["card_type"], "unit");
        assert_eq!(body[0]["event"]["completed_play"]["card_only"], false);
        assert_eq!(body[0]["capture_event_subject"], true);
        assert_eq!(body[0]["capture_regs"], json!([]));
        assert_eq!(body[0]["duration"]["kind"], "until_event");
        assert_eq!(body[0]["duration"]["event"]["event"], "turn_ended");
        assert!(body[0]["duration"]["event"]["player"].is_null());
        assert_eq!(body[1]["intent"]["kind"], "draw");
        assert_eq!(body[1]["intent"]["count"]["value"], 1);
        let subroutine = &lowered["subroutines"][0];
        assert_eq!(subroutine["id"], body[0]["body_ref"]);
        assert_eq!(
            subroutine["parameters"],
            json!([{"name":PLAYED,"register_type":"entity"}])
        );
        let branch = &subroutine["body"][0];
        assert_eq!(
            branch["condition"],
            json!({"kind":"matches","entity":{"kind":"input","name":PLAYED},
                "filter":{"kind":"all","filters":[{"kind":"card_type","card_type":"unit"},
                    {"kind":"any_of","filters":[{"kind":"zone_kind","zone":"base"},
                    {"kind":"zone_kind","zone":"battlefield"}]}]}})
        );
        assert_eq!(
            branch["then"][0]["intent"],
            json!({"kind":"add_counters","counter":"buff","amount":{"kind":"constant","value":1},
                "targets":{"kind":"entities","entities":[{"kind":"input","name":PLAYED}]}})
        );
    }

    #[test]
    fn rejects_changed_timing_order_or_effective_gameplay() {
        let (mut slot, mut card) = fixture();
        let mut gameplay = rally_gameplay();
        gameplay["keywords"] = json!([]);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.instructions.swap(1, 2);
        assert!(lower(&slot, &rally_gameplay(), &mut card).is_err());
        slot.instructions.swap(1, 2);
        slot.metadata["timing"] = json!("normal");
        assert!(lower(&slot, &rally_gameplay(), &mut card).is_err());
        assert!(card.effects.is_empty() && card.subroutines.is_empty());
    }
}
