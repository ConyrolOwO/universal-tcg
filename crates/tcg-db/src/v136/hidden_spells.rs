//! Verified Hidden spells with the same effect from hand and after reveal.

use serde_json::{Value, json};

use crate::ir::CardBehaviorIR;

use super::{Unsupported, hidden, source::LegacySlot, spells};

const MECHANISM: &str = "play_permission.hidden";
const HIDDEN: &str =
    "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_";
const ACTION: &str = "[Action] _(Play on your turn or in showdowns.)_";
const REACTION: &str = "[Reaction] _(Play any time, even before spells and abilities resolve.)_";

pub(super) const TYPED_BOARD_TARGETS: &str = "riftbound.resolve_typed_board_targets";

#[derive(Clone, Copy)]
enum HiddenSpell {
    ConsultThePast,
    Block,
    FightOrFlight,
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let spell = match (slot.card_id.as_str(), slot.slot.as_str()) {
        ("riftbound:consult-the-past", "rules") => HiddenSpell::ConsultThePast,
        ("riftbound:block", "rules") => HiddenSpell::Block,
        ("riftbound:fight-or-flight", "rules") => HiddenSpell::FightOrFlight,
        _ => return Ok(false),
    };
    if slot.status != "executable"
        || slot.source_text != spell.source_text()
        || slot.metadata != spell.metadata()
        || slot.instructions != [spell.instruction()]
        || !spell.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the reviewed Conceal/Reveal text, hand path, target or resolution changed",
        ));
    }

    // Lower the ordinary hand grant from the signed timing, cost and selector.
    // The verified Hidden and typed-board markers are represented below and in
    // the typed move instruction, respectively.
    let mut hand = slot.metadata.clone();
    hand["hidden"] = Value::Bool(false);
    if matches!(spell, HiddenSpell::FightOrFlight) {
        let fields = hand.as_object_mut().expect("verified spell metadata");
        fields.remove("typed_board_spell");
        fields.remove("typed_board_spell_version");
    }
    spells::lower_resolution(&hand, &slot.instructions, &slot.slot, card)?;
    card.play.as_mut().expect("lowered spell grant").concealed = Some(hidden::concealment(true));
    Ok(true)
}

impl HiddenSpell {
    fn source_text(self) -> String {
        let (timing, instruction) = match self {
            Self::ConsultThePast => (REACTION, "Draw 2."),
            Self::Block => (
                ACTION,
                "Give a unit [Shield 3] and [Tank] this turn. _(+3 :rb_might: while it’s a defender. It must be assigned combat damage first.)_",
            ),
            Self::FightOrFlight => (ACTION, "Move a unit from a battlefield to its base."),
        };
        format!("{HIDDEN}\n{timing}\n{instruction}")
    }

    fn domain(self) -> &'static str {
        match self {
            Self::ConsultThePast => "mind",
            Self::Block => "calm",
            Self::FightOrFlight => "chaos",
        }
    }

    fn energy(self) -> i32 {
        match self {
            Self::ConsultThePast => 4,
            Self::Block | Self::FightOrFlight => 2,
        }
    }

    fn metadata(self) -> Value {
        let mut metadata = json!({
            "domains":[self.domain()], "energy":self.energy(), "hidden":true, "kind":"spell", "power":0
        });
        match self {
            Self::ConsultThePast => {
                metadata["compiler"] = json!("phase1");
                metadata["keywords"] = json!(["Hidden", "Reaction"]);
                metadata["spell_runtime_version"] = json!(7);
                metadata["timing"] = json!("reaction");
            }
            Self::Block => {
                metadata["compiler"] = json!("keyword_grant");
                metadata["keywords"] = json!(["Action", "Hidden", "Shield", "Tank"]);
                metadata["spell_runtime_version"] = json!(13);
                metadata["target_count"] = json!([1, 1]);
                metadata["target_filter"] = json!({"target_kind":"unit"});
                metadata["timing"] = json!("action");
            }
            Self::FightOrFlight => {
                metadata["keywords"] = json!(["Action", "Hidden"]);
                metadata["target_count"] = json!([1, 1]);
                metadata["target_filter"] = json!({"location":"battlefield", "target_kind":"unit"});
                metadata["timing"] = json!("action");
                metadata["typed_board_spell"] = json!({"operation":"move_to_base"});
                metadata["typed_board_spell_version"] = json!(1);
            }
        }
        metadata
    }

    fn instruction(self) -> Value {
        match self {
            Self::ConsultThePast => json!({"op":"Draw", "args":{"count":2, "player":"actor"}}),
            Self::Block => json!({"op":"CallRule", "args":{
                "duration":"end_of_turn", "keywords":[{"name":"Shield", "value":3}, {"name":"Tank"}],
                "rule":"riftbound.grant_keywords", "targets":"$target"
            }}),
            Self::FightOrFlight => json!({"op":"CallRule", "args":{
                "operation":"move_to_base", "rule":TYPED_BOARD_TARGETS
            }}),
        }
    }

    fn matches_gameplay(self, gameplay: &Value) -> bool {
        gameplay["card_types"] == json!(["spell"])
            && gameplay["domains"] == json!([self.domain()])
            && gameplay["cost"] == json!({"energy":self.energy(), "power":null})
            && gameplay["keywords"] == self.snapshot_keywords()
    }

    fn snapshot_keywords(self) -> Value {
        let keyword = |name: &str, modifier, argument: &str, parameters: Value| {
            json!({
                "name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":modifier,
                "occurrences":[{"slot":"rules", "argument":argument, "parameters":parameters}]
            })
        };
        let mut keywords = vec![keyword("Hidden", true, "", Value::Null)];
        let timing = match self {
            Self::ConsultThePast => "Reaction",
            Self::Block | Self::FightOrFlight => "Action",
        };
        keywords.push(keyword(timing, false, "", Value::Null));
        if matches!(self, Self::Block) {
            keywords.push(keyword(
                "Shield",
                true,
                "3",
                json!({"kind":"amount", "value":3}),
            ));
            keywords.push(keyword("Tank", true, "", Value::Null));
        }
        json!(keywords)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        declarations::{CostOverride, Effect, RevealTargetScope, TimingOverride},
        expr::{BoolExpr, FilterExpr, PlayerExpr, ZoneExpr},
        instructions::{Instruction, Intent, MoveReason},
    };

    fn fixture(id: &str, spell: HiddenSpell) -> (LegacySlot, Value, CardBehaviorIR) {
        let slot = LegacySlot {
            card_id: id.into(),
            revision_id: "fixture".into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: spell.source_text(),
            instructions: vec![spell.instruction()],
            metadata: spell.metadata(),
            program_sha256: None,
        };
        let gameplay = json!({
            "card_types":["spell"], "domains":[spell.domain()], "cost":{"energy":spell.energy(), "power":null},
            "keywords":spell.snapshot_keywords()
        });
        let card = CardBehaviorIR {
            card: id.into(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        (slot, gameplay, card)
    }

    #[test]
    fn preserves_hand_prices_timing_and_the_distinct_concealed_route() {
        for (card_id, spell, timing, target_slots) in [
            (
                "riftbound:consult-the-past",
                HiddenSpell::ConsultThePast,
                "reaction",
                0,
            ),
            ("riftbound:block", HiddenSpell::Block, "action", 1),
            (
                "riftbound:fight-or-flight",
                HiddenSpell::FightOrFlight,
                "action",
                1,
            ),
        ] {
            let (slot, gameplay, mut card) = fixture(card_id, spell);
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let play = card.play.as_ref().unwrap();
            let hand = play.default.as_ref().unwrap();
            assert_eq!(hand.origin_zones, ["hand"]);
            assert!(
                matches!(&hand.timing, TimingOverride::Named { timing: actual } if actual == timing)
            );
            assert!(matches!(hand.cost_override, CostOverride::Base {}));
            assert_eq!(play.targets.len(), target_slots);
            assert!(play.alt_routes.is_empty());
            let concealed = play.concealed.as_ref().unwrap();
            assert_eq!(concealed.target_scope, RevealTargetScope::LockedZone);
            assert!(matches!(concealed.reveal_base_cost, CostOverride::Free {}));
            assert!(
                matches!(&concealed.reveal_timing, TimingOverride::Named { timing } if timing == "reaction")
            );
            assert!(matches!(card.effects.as_slice(), [Effect::Resolve { .. }]));
        }
    }

    #[test]
    fn fight_rechecks_the_bound_battlefield_unit_and_moves_to_its_controller_base() {
        let (slot, gameplay, mut card) =
            fixture("riftbound:fight-or-flight", HiddenSpell::FightOrFlight);
        assert!(lower(&slot, &gameplay, &mut card).unwrap());
        let [Effect::Resolve { body, .. }] = card.effects.as_slice() else {
            panic!("expected one resolution")
        };
        let [Instruction::ForEach { body, .. }] = body.as_slice() else {
            panic!("expected to use the revalidated target binding")
        };
        let [
            Instruction::Branch {
                condition,
                then,
                otherwise,
            },
        ] = body.as_slice()
        else {
            panic!("expected to recheck battlefield membership")
        };
        assert!(otherwise.is_empty());
        let BoolExpr::Matches { entity, filter } = condition.as_ref() else {
            panic!("expected to match the original target reference")
        };
        let FilterExpr::All { filters } = filter.as_ref() else {
            panic!("expected to match target type and location")
        };
        assert!(filters.contains(&FilterExpr::ZoneKind {
            zone: "battlefield".into()
        }));
        let [Instruction::EmitIntent { intent, .. }] = then.as_slice() else {
            panic!("expected one instructed move")
        };
        assert!(matches!(intent.as_ref(), Intent::Move {
            to: ZoneExpr::Owned { zone, owner: PlayerExpr::Controller { entity: mover } },
            reason: Some(MoveReason::Relocate),
            preserve_orientation: true,
            ..
        } if zone == "base" && mover == entity));
    }

    #[test]
    fn does_not_accept_changed_reveal_cost_scope_or_granted_keyword() {
        let (mut slot, mut gameplay, mut card) = fixture("riftbound:block", HiddenSpell::Block);
        slot.source_text = slot.source_text.replace("rb_energy_0", "rb_energy_1");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.source_text = HiddenSpell::Block.source_text();
        slot.metadata["target_count"] = json!([0, 1]);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.metadata = HiddenSpell::Block.metadata();
        gameplay["keywords"][2]["occurrences"][0]["parameters"]["value"] = json!(2);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none() && card.effects.is_empty());
        slot.card_id = "riftbound:unreviewed-hidden-spell".into();
        assert!(!lower(&slot, &gameplay, &mut card).unwrap());
    }
}
