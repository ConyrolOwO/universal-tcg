//! Verified V136 destroy-and-draw effects with an original target receipt.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{PlaySpec, TargetSpec, TimingOverride},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{Unsupported, hidden, source::LegacySlot, spells};

const TARGET: &str = "target";
const MEMBER: &str = "linked_exit_target";
const EXIT: &str = "linked_exit_outcome";

const BLADE_TEXT: &str = concat!(
    "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_\n",
    "[Action] _(Play on your turn or in showdowns.)_\n",
    "Kill a unit at a battlefield. Its controller draws 2."
);
const DETONATE_TEXT: &str = "Kill a gear. Its controller draws 2.";

#[derive(Clone, Copy)]
enum Spell {
    HiddenBlade,
    Detonate,
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let spell = match (slot.card_id.as_str(), slot.slot.as_str()) {
        ("riftbound:hidden-blade", "rules") => Spell::HiddenBlade,
        ("riftbound:detonate", "rules") => Spell::Detonate,
        _ => return Ok(false),
    };
    let mut metadata = json!({
        "domains":[spell.domain()], "energy":spell.energy(), "kind":"spell", "power":1,
        "target_count":[1,1], "target_filter":spell.legacy_target()
    });
    let (text, instruction) = match spell {
        Spell::HiddenBlade => {
            metadata["compiler"] = json!("phase1");
            metadata["spell_runtime_version"] = json!(7);
            metadata["hidden"] = json!(true);
            metadata["keywords"] = json!(["Action", "Hidden"]);
            metadata["timing"] = json!("action");
            (
                BLADE_TEXT,
                json!({"op":"CallRule", "args":{
                    "rule":"riftbound.kill_then_draw_for_controller", "count":2, "target":"$target"
                }}),
            )
        }
        Spell::Detonate => {
            let exit = json!({"destination":"trash", "draw_for_controller":2, "targets":"$target"});
            metadata["compiler"] = json!("gear_target_declaration");
            metadata["spell_runtime_version"] = json!(18);
            metadata["gear_target_declaration"] = exit.clone();
            metadata["hidden"] = json!(false);
            metadata["keywords"] = json!([]);
            metadata["timing"] = json!("normal");
            let mut args = exit;
            args["rule"] = json!("riftbound.exit_gear");
            (DETONATE_TEXT, json!({"op":"CallRule", "args":args}))
        }
    };
    if slot.status != "executable"
        || slot.source_text != text
        || slot.metadata != metadata
        || slot.instructions != [instruction]
        || !spell.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "linked_exit",
            "the verified source, target declaration, linked effect or effective card data changed",
        ));
    }

    let (timing, concealed) = match spell {
        Spell::HiddenBlade => (
            TimingOverride::Named {
                timing: "action".into(),
            },
            Some(hidden::concealment(true)),
        ),
        Spell::Detonate => (TimingOverride::Inherit {}, None),
    };
    let filter = spell.declared_filter();
    spells::install_hand_resolution(
        card,
        &slot.slot,
        timing,
        PlaySpec {
            targets: vec![TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter: filter.clone(),
                group_constraint: None,
            }],
            concealed,
            ..PlaySpec::default()
        },
        vec![spell.destroy_and_draw(filter)],
    )?;
    Ok(true)
}

impl Spell {
    fn energy(self) -> u16 {
        match self {
            Self::HiddenBlade => 2,
            Self::Detonate => 1,
        }
    }

    fn domain(self) -> &'static str {
        match self {
            Self::HiddenBlade => "order",
            Self::Detonate => "fury",
        }
    }

    fn legacy_target(self) -> Value {
        match self {
            Self::HiddenBlade => json!({"location":"battlefield", "target_kind":"unit"}),
            Self::Detonate => json!({"target_kind":"gear"}),
        }
    }

    fn matches_gameplay(self, gameplay: &Value) -> bool {
        let keywords = match self {
            Self::HiddenBlade => {
                gameplay["keywords"]
                    == json!([
                        {
                            "name":"Hidden", "source_listed":true, "is_cost_keyword":false,
                            "is_card_modifier":true,
                            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
                        },
                        {
                            "name":"Action", "source_listed":true, "is_cost_keyword":false,
                            "is_card_modifier":false,
                            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
                        }
                    ])
            }
            Self::Detonate => gameplay
                .get("keywords")
                .is_none_or(|keywords| *keywords == json!([])),
        };
        gameplay["card_types"] == json!(["spell"])
            && gameplay["cost"] == json!({"energy":self.energy(), "power":1})
            && gameplay["domains"] == json!([self.domain()])
            && keywords
    }

    fn declared_filter(self) -> FilterExpr {
        match self {
            Self::HiddenBlade => FilterExpr::All {
                filters: vec![card_type("unit"), zone_kind("battlefield")],
            },
            Self::Detonate => board_object("gear"),
        }
    }

    fn destroy_and_draw(self, precondition: FilterExpr) -> Instruction {
        let original = EntityExpr::Register {
            name: MEMBER.into(),
        };
        let destroy = Instruction::EmitIntent {
            intent: Box::new(Intent::Destroy {
                cards: EntitySetExpr::Entities {
                    entities: vec![original.clone()],
                },
            }),
            bind: Some(EXIT.into()),
        };
        // For a singleton Destroy, the host reports the number of original
        // targets actually killed, separately from any replacement movement.
        let killed = BoolExpr::Compare {
            comparison: Comparison::Equal {},
            left: IntExpr::OutcomeActualCount {
                outcome: EXIT.into(),
            },
            right: IntExpr::Constant { value: 1 },
        };
        let draw_last_controller = draw(PlayerExpr::OutcomeLkiController {
            outcome: EXIT.into(),
        });
        let followup = match self {
            Self::HiddenBlade => {
                // Hourglass can leave the original unit on the Board. A move
                // out of play or a changed incarnation cannot pass this filter.
                let if_alive = branch(
                    BoolExpr::Matches {
                        entity: original.clone(),
                        filter: Box::new(board_object("unit")),
                    },
                    vec![draw(PlayerExpr::Controller {
                        entity: original.clone(),
                    })],
                    Vec::new(),
                );
                branch(killed, vec![draw_last_controller], vec![if_alive])
            }
            Self::Detonate => branch(
                BoolExpr::All {
                    conditions: vec![
                        killed,
                        BoolExpr::HasOutcomeLki {
                            outcome: EXIT.into(),
                        },
                        BoolExpr::HasOutcomeDestination {
                            outcome: EXIT.into(),
                        },
                        BoolExpr::ZoneEquals {
                            left: ZoneExpr::OutcomeDestination {
                                outcome: EXIT.into(),
                            },
                            right: ZoneExpr::Owned {
                                zone: "trash".into(),
                                owner: PlayerExpr::OutcomeLkiOwner {
                                    outcome: EXIT.into(),
                                },
                            },
                        },
                    ],
                },
                vec![draw_last_controller],
                Vec::new(),
            ),
        };
        Instruction::ForEach {
            entities: EntitySetExpr::Target {
                bind: TARGET.into(),
            },
            bind: MEMBER.into(),
            body: vec![branch(
                BoolExpr::Matches {
                    entity: original,
                    filter: Box::new(precondition),
                },
                vec![destroy, followup],
                Vec::new(),
            )],
        }
    }
}

fn card_type(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn zone_kind(name: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: name.into() }
}

fn board_object(kind: &str) -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            card_type(kind),
            FilterExpr::AnyOf {
                filters: vec![zone_kind("base"), zone_kind("battlefield")],
            },
        ],
    }
}

fn draw(player: PlayerExpr) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::Draw {
            player,
            count: IntExpr::Constant { value: 2 },
        }),
        bind: None,
    }
}

fn branch(condition: BoolExpr, then: Vec<Instruction>, otherwise: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ir::{
            declarations::{CostOverride, Effect, RevealTargetScope},
            parse_card_behavior,
            validation::{parse_schema_dict, validate_card_ir},
        },
        pack_compiler::SlotInspector,
    };

    fn fixture(spell: Spell) -> (LegacySlot, Value, CardBehaviorIR) {
        let (id, text, metadata, args, keywords) = match spell {
            Spell::HiddenBlade => (
                "riftbound:hidden-blade",
                BLADE_TEXT,
                json!({
                    "compiler":"phase1", "domains":["order"], "energy":2, "hidden":true,
                    "keywords":["Action", "Hidden"], "kind":"spell", "power":1,
                    "spell_runtime_version":7, "target_count":[1,1],
                    "target_filter":{"location":"battlefield", "target_kind":"unit"}, "timing":"action"
                }),
                json!({"count":2, "rule":"riftbound.kill_then_draw_for_controller", "target":"$target"}),
                vec![
                    snapshot_keyword("Hidden", true),
                    snapshot_keyword("Action", false),
                ],
            ),
            Spell::Detonate => (
                "riftbound:detonate",
                DETONATE_TEXT,
                json!({
                    "compiler":"gear_target_declaration", "domains":["fury"], "energy":1,
                    "gear_target_declaration":{"destination":"trash", "draw_for_controller":2, "targets":"$target"},
                    "hidden":false, "keywords":[], "kind":"spell", "power":1,
                    "spell_runtime_version":18, "target_count":[1,1],
                    "target_filter":{"target_kind":"gear"}, "timing":"normal"
                }),
                json!({"destination":"trash", "draw_for_controller":2, "rule":"riftbound.exit_gear", "targets":"$target"}),
                Vec::new(),
            ),
        };
        let slot = LegacySlot {
            card_id: id.into(),
            revision_id: "fixture".into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: text.into(),
            instructions: vec![json!({"op":"CallRule", "args":args})],
            metadata,
            program_sha256: None,
        };
        let gameplay = json!({
            "card_types":["spell"], "domains":slot.metadata["domains"],
            "cost":{"energy":slot.metadata["energy"], "power":1}, "keywords":keywords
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

    fn snapshot_keyword(name: &str, modifier: bool) -> Value {
        json!({"name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":modifier,
            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]})
    }

    #[test]
    fn signed_cards_roundtrip_through_yaml_and_the_archive_lowerer() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../rulesets/riftbound/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards
            .extend(["riftbound:hidden-blade".into(), "riftbound:detonate".into()]);
        let inspector = SlotInspector::new(&dict).unwrap();
        for spell in [Spell::HiddenBlade, Spell::Detonate] {
            let (slot, gameplay, mut card) = fixture(spell);
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let source = serde_saphyr::to_string(&card).unwrap();
            let parsed = parse_card_behavior(&source).unwrap();
            validate_card_ir(&dict, &parsed).unwrap();
            assert_eq!(inspector.executable(&parsed).unwrap().len(), 2);
            let play = parsed.play.unwrap();
            let hand = play.default.unwrap();
            assert_eq!(hand.origin_zones, ["hand"]);
            assert!(matches!(hand.cost_override, CostOverride::Base {}));
            assert_eq!(play.targets[0].count, [1, 1]);
            match spell {
                Spell::HiddenBlade => {
                    assert!(
                        matches!(hand.timing, TimingOverride::Named { timing } if timing == "action")
                    );
                    let concealed = play.concealed.unwrap();
                    assert_eq!(concealed.target_scope, RevealTargetScope::LockedZone);
                    assert!(matches!(concealed.reveal_base_cost, CostOverride::Free {}));
                    assert!(
                        matches!(concealed.reveal_timing, TimingOverride::Named { timing } if timing == "reaction")
                    );
                }
                Spell::Detonate => {
                    assert!(play.concealed.is_none());
                    assert!(matches!(hand.timing, TimingOverride::Inherit {}));
                }
            }
        }
    }

    #[test]
    fn controller_sources_follow_original_death_and_replacement_semantics() {
        for spell in [Spell::HiddenBlade, Spell::Detonate] {
            let (slot, gameplay, mut card) = fixture(spell);
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let [Effect::Resolve { body, .. }] = card.effects.as_slice() else {
                panic!("expected one resolution")
            };
            let [Instruction::ForEach { body, .. }] = body.as_slice() else {
                panic!("expected singleton target iteration")
            };
            let [Instruction::Branch { then, .. }] = body.as_slice() else {
                panic!("expected target revalidation")
            };
            let [
                Instruction::EmitIntent {
                    intent,
                    bind: Some(register),
                },
                Instruction::Branch {
                    condition,
                    then,
                    otherwise,
                },
            ] = then.as_slice()
            else {
                panic!("expected one destroyed target receipt and its continuation")
            };
            assert!(matches!(intent.as_ref(), Intent::Destroy { .. }));
            assert_eq!(register, EXIT);
            assert!(
                matches!(then.as_slice(), [Instruction::EmitIntent { intent, .. }] if matches!(
                    intent.as_ref(), Intent::Draw { player: PlayerExpr::OutcomeLkiController { outcome }, count: IntExpr::Constant { value: 2 } } if outcome == EXIT
                ))
            );
            match spell {
                Spell::HiddenBlade => {
                    let [
                        Instruction::Branch {
                            condition,
                            then,
                            otherwise,
                        },
                    ] = otherwise.as_slice()
                    else {
                        panic!("expected the surviving original reference fallback")
                    };
                    assert!(matches!(condition.as_ref(), BoolExpr::Matches {
                        entity: EntityExpr::Register { name }, filter,
                    } if name == MEMBER && filter.as_ref() == &board_object("unit")));
                    assert!(
                        matches!(then.as_slice(), [Instruction::EmitIntent { intent, .. }] if matches!(
                            intent.as_ref(), Intent::Draw { player: PlayerExpr::Controller { entity: EntityExpr::Register { name } }, .. } if name == MEMBER
                        ))
                    );
                    assert!(otherwise.is_empty());
                }
                Spell::Detonate => {
                    assert!(
                        matches!(condition.as_ref(), BoolExpr::All { conditions } if matches!(
                            conditions.as_slice(), [BoolExpr::Compare { .. }, BoolExpr::HasOutcomeLki { .. },
                                BoolExpr::HasOutcomeDestination { .. }, BoolExpr::ZoneEquals { right: ZoneExpr::Owned {
                                    zone, owner: PlayerExpr::OutcomeLkiOwner { .. }
                                }, .. }] if zone == "trash"
                        ))
                    );
                    assert!(otherwise.is_empty());
                }
            }
        }
    }

    #[test]
    fn rejects_modified_cost_target_and_link_then_leaves_other_cards_to_their_lowerer() {
        let (mut slot, mut gameplay, mut card) = fixture(Spell::HiddenBlade);
        slot.instructions[0]["args"]["count"] = json!(3);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.instructions[0]["args"]["count"] = json!(2);
        slot.metadata["target_filter"]["location"] = json!("board");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.metadata["target_filter"]["location"] = json!("battlefield");
        gameplay["cost"]["power"] = json!(2);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none() && card.effects.is_empty());

        slot.card_id = "riftbound:smite".into();
        assert!(!lower(&slot, &gameplay, &mut card).unwrap());
    }
}
