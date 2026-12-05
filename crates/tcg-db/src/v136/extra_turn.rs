//! Verified extra-turn spell with an owned exit after resolution.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{PlaySpec, TimingOverride},
    expr::{EntityExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent},
};

use super::{Unsupported, source::LegacySlot, spells};

const CARD: &str = "riftbound:time-warp";
const REVISION: &str = "e99004da620b41ec23b4c45063c0c9b5c29bc69632d489c8a9c5b5a121a395d6";
const TEXT: &str = "Take a turn after this one. Banish this.";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if (slot.card_id.as_str(), slot.slot.as_str()) != (CARD, "rules") {
        return Ok(false);
    }
    if slot.status != "executable"
        || slot.revision_id != REVISION
        || slot.source_text != TEXT
        || slot.metadata != metadata()
        || slot.instructions != tape()
        || gameplay["card_types"] != json!(["spell"])
        || gameplay["domains"] != json!(["mind"])
        || gameplay["cost"] != json!({"energy":10, "power":4})
        || gameplay["stats"] != json!({"might":null, "might_bonus":null})
        || gameplay["token_card_ids"] != json!([])
        || gameplay
            .get("keywords")
            .is_some_and(|value| value != &json!([]))
        || gameplay
            .get("effect_constraints")
            .is_some_and(|value| value != &json!({}))
    {
        return Err(Unsupported::new(
            "extra_turn",
            "the reviewed extra-turn effect, exit or ordinary play data changed",
        ));
    }

    spells::install_hand_resolution(
        card,
        &slot.slot,
        TimingOverride::Inherit {},
        PlaySpec::default(),
        vec![Instruction::EmitIntent {
            intent: Box::new(Intent::QueueExtraTurn {
                player: PlayerExpr::Actor {},
            }),
            bind: None,
        }],
    )?;
    let grant = card
        .play
        .as_mut()
        .and_then(|play| play.default.as_mut())
        .expect("installed ordinary spell path");
    grant.exit_replacement = Some(ZoneExpr::Owned {
        zone: "banish".into(),
        owner: PlayerExpr::Owner {
            entity: EntityExpr::SelfEntity {},
        },
    });
    Ok(true)
}

fn metadata() -> Value {
    json!({
        "compiler":"catalog", "domains":["mind"], "energy":10, "hidden":false,
        "keywords":[], "kind":"spell", "power":4, "spell_runtime_version":2,
        "timing":"normal"
    })
}

fn tape() -> [Value; 2] {
    [
        json!({"op":"CallRule", "args":{"player":"actor", "rule":"riftbound.queue_extra_turn"}}),
        json!({"op":"CallRule", "args":{"card":"source", "rule":"riftbound.banish_resolving_spell"}}),
    ]
}

#[cfg(test)]
mod tests {
    use crate::ir::declarations::{CostOverride, Effect};

    use super::*;

    fn fixture() -> (LegacySlot, Value, CardBehaviorIR) {
        let slot = LegacySlot {
            card_id: CARD.into(),
            revision_id: REVISION.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: TEXT.into(),
            instructions: tape().into(),
            metadata: metadata(),
            program_sha256: None,
        };
        let gameplay = json!({
            "card_types":["spell"], "domains":["mind"], "cost":{"energy":10,"power":4},
            "stats":{"might":null,"might_bonus":null}, "token_card_ids":[]
        });
        let card = serde_json::from_value(json!({"card":CARD})).unwrap();
        (slot, gameplay, card)
    }

    #[test]
    fn queues_for_the_actor_and_changes_only_the_successful_hand_route_exit() {
        let (slot, gameplay, mut card) = fixture();
        assert!(lower(&slot, &gameplay, &mut card).unwrap());
        let play = card.play.unwrap();
        assert!(play.alt_routes.is_empty());
        assert!(play.targets.is_empty());
        let hand = play.default.unwrap();
        assert_eq!(hand.origin_zones, ["hand"]);
        assert!(matches!(hand.timing, TimingOverride::Inherit {}));
        assert!(matches!(hand.cost_override, CostOverride::Base {}));
        assert!(matches!(
            hand.exit_replacement,
            Some(ZoneExpr::Owned {
                zone,
                owner: PlayerExpr::Owner { entity: EntityExpr::SelfEntity {} },
            }) if zone == "banish"
        ));
        let [Effect::Resolve { body, .. }] = card.effects.as_slice() else {
            panic!("expected one resolution");
        };
        let [Instruction::EmitIntent { intent, bind: None }] = body.as_slice() else {
            panic!("expected one extra-turn intent");
        };
        assert!(matches!(
            intent.as_ref(),
            Intent::QueueExtraTurn {
                player: PlayerExpr::Actor {},
            }
        ));
    }

    #[test]
    fn rejects_changed_rule_order_exit_or_effective_price() {
        let (mut slot, gameplay, mut card) = fixture();
        slot.instructions.swap(0, 1);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        let (mut slot, gameplay, mut card) = fixture();
        slot.instructions[1]["args"]["card"] = json!("target");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        let (slot, mut gameplay, mut card) = fixture();
        gameplay["cost"]["power"] = json!(0);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none());
        assert!(card.effects.is_empty());
    }
}
