//! Delayed play observers verified against the frozen V136 release.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{CompletedPlayFilter, EventFilter, PlaySpec, Subroutine, TimingOverride},
    expr::{IntExpr, PlayerExpr},
    instructions::{Instruction, Intent, TriggerDuration},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const FANFARE: &str = "riftbound:fanfare";
const REVISION: &str = "49228fab56ffb25d2dc4929d518c7edef9e47ecc188600ec5bed3849e7322434";
const PROGRAM: &str = "a9b338f89ccf4083a462e53f19ce2502e58f5cfea846f8d79ce6ba7fa1efcc19";
const TEXT: &str = "The next three times you play a unit this turn, draw 1.";
const DRAW: &str = "draw-after-unit-play";
const OCCURRENCES: u16 = 3;

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != FANFARE {
        return Ok(false);
    }
    if card.card != FANFARE
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || slot.source_text != TEXT
        || slot.metadata != fanfare_metadata()
        || slot.instructions != fanfare_tape()
        || gameplay != &fanfare_gameplay()
    {
        return Err(Unsupported::new(
            "ability.delayed_play_count",
            "the signed delayed play observer or effective gameplay differs from the audited profile",
        ));
    }
    install_hand_resolution(
        card,
        "rules",
        TimingOverride::Inherit {},
        PlaySpec::default(),
        vec![Instruction::RegisterDelayedTrigger {
            event: Box::new(EventFilter {
                player: Some(PlayerExpr::Actor {}),
                completed_play: Some(CompletedPlayFilter {
                    card_type: Some("unit".into()),
                    ..CompletedPlayFilter::default()
                }),
                ..event("completed_play")
            }),
            duration: TriggerDuration::NextOccurrences {
                count: OCCURRENCES,
                expires: Box::new(event("turn_ended")),
            },
            body_ref: DRAW.into(),
            capture_regs: Vec::new(),
            capture_event_subject: false,
        }],
    )?;
    // Completed unit plays include tokens. Each match queues a distinct
    // invocation with the original caster and origin, even after the
    // registering spell leaves the chain.
    card.subroutines.push(Subroutine {
        id: DRAW.into(),
        parameters: Vec::new(),
        return_type: None,
        body: vec![Instruction::EmitIntent {
            intent: Box::new(Intent::Draw {
                player: PlayerExpr::Actor {},
                count: IntExpr::Constant { value: 1 },
            }),
            bind: None,
        }],
    });
    Ok(true)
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

fn fanfare_metadata() -> Value {
    json!({"domains":["mind"],"energy":3,"hidden":false,"keywords":[],"kind":"spell","power":0,
        "timing":"normal","delayed_play_count":{"count":OCCURRENCES,"kind":"unit"},
        "delayed_play_count_version":1})
}

fn fanfare_tape() -> [Value; 2] {
    [
        json!({"op":"RegisterAbility","args":{"event":{"kind":"play_card","delayed_completed_play":"unit"},
            "kind":"triggered","then":[{"op":"Draw","args":{"player":"actor","count":1}}]}}),
        json!({"op":"CallRule","args":{"rule":"riftbound.schedule_delayed_play_count",
            "count":OCCURRENCES,"kind":"unit"}}),
    ]
}

fn fanfare_gameplay() -> Value {
    json!({"card_types":["spell"],"domains":["mind"],"cost":{"energy":3,"power":null},
        "stats":{"might":null,"might_bonus":null},
        "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
        "effect_constraints":{},"token_card_ids":[]})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (LegacySlot, CardBehaviorIR) {
        (
            LegacySlot {
                card_id: FANFARE.into(),
                instructions: fanfare_tape().into(),
                metadata: fanfare_metadata(),
                program_sha256: Some(PROGRAM.into()),
                revision_id: REVISION.into(),
                slot: "rules".into(),
                source_text: TEXT.into(),
                status: "executable".into(),
            },
            serde_json::from_value(json!({"card":FANFARE})).unwrap(),
        )
    }

    #[test]
    fn one_registration_observes_own_completed_unit_plays_until_any_turn_ends() {
        let (slot, mut card) = fixture();
        assert!(lower(&slot, &fanfare_gameplay(), &mut card).unwrap());
        let encoded = serde_json::to_value(card).unwrap();
        let schedule = &encoded["effects"][0]["body"][0];
        assert_eq!(schedule["op"], "register_delayed_trigger");
        assert_eq!(schedule["event"]["event"], "completed_play");
        assert_eq!(schedule["event"]["player"]["kind"], "actor");
        assert_eq!(schedule["event"]["completed_play"]["card_type"], "unit");
        assert_eq!(schedule["event"]["completed_play"]["card_only"], false);
        assert_eq!(schedule["duration"]["kind"], "next_occurrences");
        assert_eq!(schedule["duration"]["count"], 3);
        assert_eq!(schedule["duration"]["event"]["event"], "turn_ended");
        assert!(schedule["duration"]["event"]["player"].is_null());
        assert_eq!(schedule["capture_regs"], json!([]));
        let body = &encoded["subroutines"][0];
        assert_eq!(schedule["body_ref"], body["id"]);
        assert_eq!(body["parameters"], json!([]));
        assert_eq!(body["body"][0]["intent"]["kind"], "draw");
        assert_eq!(body["body"][0]["intent"]["player"]["kind"], "actor");
        assert_eq!(body["body"][0]["intent"]["count"]["value"], 1);
    }

    #[test]
    fn requires_the_full_frozen_tape_and_gameplay() {
        let (mut slot, mut card) = fixture();
        let mut gameplay = fanfare_gameplay();
        gameplay["cost"]["energy"] = json!(2);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.instructions.swap(0, 1);
        assert!(lower(&slot, &fanfare_gameplay(), &mut card).is_err());
        assert!(card.effects.is_empty() && card.subroutines.is_empty());
        slot.card_id = "riftbound:unrelated".into();
        assert!(!lower(&slot, &gameplay, &mut card).unwrap());
    }
}
