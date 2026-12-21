//! Verified V136 follow-ups linked to the original target of a Kill instruction.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{PlaySpec, TargetSpec, TimingOverride},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Operand},
};

use super::{Unsupported, hidden, resource_gear::GOLD, source::LegacySlot, spells};

const TARGET: &str = "target";
const MEMBER: &str = "linked_exit_target";
const EXIT: &str = "linked_exit_outcome";
const FRIENDLY: &str = "linked_exit_was_friendly";

const BLADE_TEXT: &str = concat!(
    "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_\n",
    "[Action] _(Play on your turn or in showdowns.)_\n",
    "Kill a unit at a battlefield. Its controller draws 2."
);
const DETONATE_TEXT: &str = "Kill a gear. Its controller draws 2.";
const OFFER_TEXT: &str = concat!(
    "[Action] _(Play on your turn or in showdowns.)_\n",
    "Kill a gear. Its controller plays a Gold gear token exhausted. _(Gold has “[Reaction][>] Kill this, :rb_exhaust:: [Add] :rb_rune_rainbow:.”)_"
);
const BLOOD_MONEY_TEXT: &str = concat!(
    "[Action] _(Play on your turn or in showdowns.)_\n",
    "Kill a unit at a battlefield with 2 :rb_might: or less. If it was an enemy unit, play a Gold gear token exhausted. If it was a friendly unit, play two Gold gear tokens exhausted."
);

#[derive(Clone, Copy)]
enum Spell {
    HiddenBlade,
    Detonate,
    Offer,
    BloodMoney,
}

pub(super) fn requires_gold(slot: &LegacySlot) -> bool {
    Spell::for_slot(slot).is_some_and(Spell::plays_gold)
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(spell) = Spell::for_slot(slot) else {
        return Ok(false);
    };
    let mut metadata = json!({
        "domains":[spell.domain()], "energy":spell.energy(), "kind":"spell", "power":spell.power(),
        "target_count":[1,1], "target_filter":spell.legacy_target()
    });
    let (text, instructions) = match spell {
        Spell::HiddenBlade => {
            metadata["compiler"] = json!("phase1");
            metadata["spell_runtime_version"] = json!(7);
            metadata["hidden"] = json!(true);
            metadata["keywords"] = json!(["Action", "Hidden"]);
            metadata["timing"] = json!("action");
            (
                BLADE_TEXT,
                vec![json!({"op":"CallRule", "args":{
                    "rule":"riftbound.kill_then_draw_for_controller", "count":2, "target":"$target"
                }})],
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
            (DETONATE_TEXT, vec![json!({"op":"CallRule", "args":args})])
        }
        Spell::Offer => {
            let template = gold_template();
            metadata["compiler"] = json!("gear_exit_choices");
            metadata["spell_runtime_version"] = json!(19);
            metadata["gear_exit_choices"] = json!({
                "after":{"name":"Gold", "op":"gear_token", "when":"linked_target"},
                "spell_choice":"mandatory"
            });
            metadata["gear_token_templates"] = json!({"Gold":template});
            metadata["hidden"] = json!(false);
            metadata["keywords"] = json!(["Action"]);
            metadata["timing"] = json!("action");
            (
                OFFER_TEXT,
                vec![
                    json!({"op":"CallRule", "args":{
                        "destination":"trash", "rule":"riftbound.exit_gear", "targets":"$target"
                    }}),
                    json!({"op":"CallRule", "args":{
                        "count":1, "rule":"riftbound.play_gear_tokens_for_exit_controller", "token":template
                    }}),
                ],
            )
        }
        Spell::BloodMoney => {
            let template = gold_template();
            let followup = json!({"kind":"play_gold_for_target_controller", "token":template});
            let source_sha256 = format!("{:x}", Sha256::digest(BLOOD_MONEY_TEXT.as_bytes()));
            metadata["compiler"] = json!("shared_declaration");
            metadata["gear_token_templates"] = json!({"Gold":template});
            metadata["hidden"] = json!(false);
            metadata["keywords"] = json!(["Action"]);
            metadata["timing"] = json!("action");
            metadata["might"] = Value::Null;
            metadata["shared_declaration_version"] = json!(13);
            metadata["shared_declaration"] = json!({
                "card_id":"riftbound:blood-money",
                "clauses":[
                    {"abilities":[{"keyword":"Action"}], "start":0, "end":47},
                    {"abilities":[{
                        "actions":[{"followup":followup, "operation":"linked_kill", "target":"$target"}],
                        "target":spell.legacy_target()
                    }], "start":48, "end":BLOOD_MONEY_TEXT.chars().count()}
                ],
                "introduced":81, "revision_id":slot.revision_id, "slot":"rules", "source_sha256":source_sha256
            });
            (
                BLOOD_MONEY_TEXT,
                vec![json!({"op":"CallRule", "args":{
                    "followup":followup, "rule":"riftbound.linked_kill", "target":"$target"
                }})],
            )
        }
    };
    if slot.status != "executable"
        || slot.source_text != text
        || slot.metadata != metadata
        || slot.instructions != instructions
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
        Spell::Offer | Spell::BloodMoney => (
            TimingOverride::Named {
                timing: "action".into(),
            },
            None,
        ),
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
        vec![spell.destroy_and_follow_up(filter)],
    )?;
    Ok(true)
}

impl Spell {
    fn for_slot(slot: &LegacySlot) -> Option<Self> {
        match (slot.card_id.as_str(), slot.slot.as_str()) {
            ("riftbound:hidden-blade", "rules") => Some(Self::HiddenBlade),
            ("riftbound:detonate", "rules") => Some(Self::Detonate),
            ("riftbound:an-offer-you-can-t-refuse", "rules") => Some(Self::Offer),
            ("riftbound:blood-money", "rules") => Some(Self::BloodMoney),
            _ => None,
        }
    }

    fn plays_gold(self) -> bool {
        matches!(self, Self::Offer | Self::BloodMoney)
    }

    fn energy(self) -> u16 {
        match self {
            Self::HiddenBlade | Self::Offer | Self::BloodMoney => 2,
            Self::Detonate => 1,
        }
    }

    fn power(self) -> u16 {
        match self {
            Self::HiddenBlade | Self::Detonate => 1,
            Self::Offer | Self::BloodMoney => 0,
        }
    }

    fn domain(self) -> &'static str {
        match self {
            Self::HiddenBlade | Self::BloodMoney => "order",
            Self::Detonate => "fury",
            Self::Offer => "chaos",
        }
    }

    fn legacy_target(self) -> Value {
        match self {
            Self::HiddenBlade => json!({"location":"battlefield", "target_kind":"unit"}),
            Self::Detonate | Self::Offer => json!({"target_kind":"gear"}),
            Self::BloodMoney => {
                json!({"location":"battlefield", "max_might":2, "target_kind":"unit"})
            }
        }
    }

    fn matches_gameplay(self, gameplay: &Value) -> bool {
        let keywords = match self {
            Self::HiddenBlade => {
                gameplay["keywords"]
                    == json!([
                        printed_keyword("Hidden", true),
                        printed_keyword("Action", false)
                    ])
            }
            Self::Detonate => gameplay
                .get("keywords")
                .is_none_or(|keywords| *keywords == json!([])),
            Self::Offer => {
                gameplay["keywords"]
                    == json!([
                        printed_keyword("Action", false),
                        printed_keyword("Reaction", false),
                        printed_keyword("Add", false)
                    ])
            }
            Self::BloodMoney => gameplay["keywords"] == json!([printed_keyword("Action", false)]),
        };
        let power = (self.power() != 0).then_some(self.power());
        gameplay["card_types"] == json!(["spell"])
            && gameplay["cost"] == json!({"energy":self.energy(), "power":power})
            && gameplay["domains"] == json!([self.domain()])
            && (!self.plays_gold() || gameplay["token_card_ids"] == json!([GOLD]))
            && keywords
    }

    fn declared_filter(self) -> FilterExpr {
        match self {
            Self::HiddenBlade => FilterExpr::All {
                filters: vec![card_type("unit"), zone_kind("battlefield")],
            },
            Self::Detonate | Self::Offer => board_object("gear"),
            Self::BloodMoney => FilterExpr::All {
                filters: vec![
                    card_type("unit"),
                    zone_kind("battlefield"),
                    FilterExpr::Compare {
                        comparison: Comparison::LessOrEqual {},
                        left: IntExpr::DerivedStat {
                            entity: EntityExpr::CurrentTarget {},
                            stat: "might".into(),
                        },
                        right: IntExpr::Constant { value: 2 },
                    },
                ],
            },
        }
    }

    fn destroy_and_follow_up(self, precondition: FilterExpr) -> Instruction {
        let original = EntityExpr::Register {
            name: MEMBER.into(),
        };
        let destroy = |bind: Option<&str>| Instruction::EmitIntent {
            intent: Box::new(Intent::Destroy {
                cards: EntitySetExpr::Entities {
                    entities: vec![original.clone()],
                },
            }),
            bind: bind.map(str::to_owned),
        };
        let last_controller = PlayerExpr::OutcomeLkiController {
            outcome: EXIT.into(),
        };
        let instructions = match self {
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
                vec![
                    destroy(Some(EXIT)),
                    branch(killed(), vec![draw(last_controller)], vec![if_alive]),
                ]
            }
            Self::Detonate | Self::Offer => {
                let follow_up = if matches!(self, Self::Offer) {
                    queue_gold(last_controller, 1)
                } else {
                    draw(last_controller)
                };
                vec![
                    destroy(Some(EXIT)),
                    branch(gear_killed(), vec![follow_up], Vec::new()),
                ]
            }
            Self::BloodMoney => vec![
                // The announced target must survive revalidation. Once the
                // Kill instruction starts, remember its controller before a
                // replacement can change that object or move it elsewhere.
                Instruction::Bind {
                    bind: FRIENDLY.into(),
                    value: Operand::Bool {
                        value: BoolExpr::Matches {
                            entity: original.clone(),
                            filter: Box::new(FilterExpr::ControlledBy {
                                player: PlayerExpr::Actor {},
                            }),
                        },
                    },
                },
                destroy(None),
                branch(
                    BoolExpr::Register {
                        name: FRIENDLY.into(),
                    },
                    vec![queue_gold(PlayerExpr::Actor {}, 2)],
                    vec![queue_gold(PlayerExpr::Actor {}, 1)],
                ),
            ],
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
                instructions,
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

fn killed() -> BoolExpr {
    // Singleton Destroy counts the original target killed, not movement caused
    // by a replacement.
    BoolExpr::Compare {
        comparison: Comparison::Equal {},
        left: IntExpr::OutcomeActualCount {
            outcome: EXIT.into(),
        },
        right: IntExpr::Constant { value: 1 },
    }
}

fn gear_killed() -> BoolExpr {
    BoolExpr::All {
        conditions: vec![
            killed(),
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
    }
}

pub(super) fn gold_template() -> Value {
    json!({"card_id":GOLD, "power":1})
}

pub(super) fn printed_keyword(name: &str, modifier: bool) -> Value {
    json!({
        "name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":modifier,
        "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
    })
}

pub(super) fn queue_gold(player: PlayerExpr, count: i32) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::QueueTokenPlays {
            player: player.clone(),
            token_card: GOLD.into(),
            count: IntExpr::Constant { value: count },
            destination: ZoneExpr::Owned {
                zone: "base".into(),
                owner: player,
            },
            ready: false,
        }),
        bind: None,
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
        let (id, text, metadata, instructions, keywords) = match spell {
            Spell::HiddenBlade => (
                "riftbound:hidden-blade",
                BLADE_TEXT,
                json!({
                    "compiler":"phase1", "domains":["order"], "energy":2, "hidden":true,
                    "keywords":["Action", "Hidden"], "kind":"spell", "power":1,
                    "spell_runtime_version":7, "target_count":[1,1],
                    "target_filter":{"location":"battlefield", "target_kind":"unit"}, "timing":"action"
                }),
                vec![json!({"op":"CallRule", "args":{
                    "count":2, "rule":"riftbound.kill_then_draw_for_controller", "target":"$target"
                }})],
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
                vec![json!({"op":"CallRule", "args":{
                    "destination":"trash", "draw_for_controller":2, "rule":"riftbound.exit_gear", "targets":"$target"
                }})],
                Vec::new(),
            ),
            Spell::Offer => (
                "riftbound:an-offer-you-can-t-refuse",
                OFFER_TEXT,
                json!({
                    "compiler":"gear_exit_choices", "domains":["chaos"], "energy":2,
                    "gear_exit_choices":{"after":{"name":"Gold", "op":"gear_token", "when":"linked_target"}, "spell_choice":"mandatory"},
                    "gear_token_templates":{"Gold":{"card_id":"riftbound:gold", "power":1}},
                    "hidden":false, "keywords":["Action"], "kind":"spell", "power":0,
                    "spell_runtime_version":19, "target_count":[1,1],
                    "target_filter":{"target_kind":"gear"}, "timing":"action"
                }),
                vec![
                    json!({"op":"CallRule", "args":{"destination":"trash", "rule":"riftbound.exit_gear", "targets":"$target"}}),
                    json!({"op":"CallRule", "args":{
                        "count":1, "rule":"riftbound.play_gear_tokens_for_exit_controller",
                        "token":{"card_id":"riftbound:gold", "power":1}
                    }}),
                ],
                vec![
                    snapshot_keyword("Action", false),
                    snapshot_keyword("Reaction", false),
                    snapshot_keyword("Add", false),
                ],
            ),
            Spell::BloodMoney => (
                "riftbound:blood-money",
                BLOOD_MONEY_TEXT,
                json!({
                    "compiler":"shared_declaration", "domains":["order"], "energy":2,
                    "gear_token_templates":{"Gold":{"card_id":"riftbound:gold", "power":1}},
                    "hidden":false, "keywords":["Action"], "kind":"spell", "might":null, "power":0,
                    "shared_declaration":{"card_id":"riftbound:blood-money", "clauses":[
                        {"abilities":[{"keyword":"Action"}], "end":47, "start":0},
                        {"abilities":[{
                            "actions":[{"followup":{
                                "kind":"play_gold_for_target_controller", "token":{"card_id":"riftbound:gold", "power":1}
                            }, "operation":"linked_kill", "target":"$target"}],
                            "target":{"location":"battlefield", "max_might":2, "target_kind":"unit"}
                        }], "end":226, "start":48}
                    ], "introduced":81, "revision_id":"06ed5a8deda67d35112ff5f7916bdca38ce5781e33f5ec5479236a6a9f966d64",
                    "slot":"rules", "source_sha256":"b0c06f1ca9a477472601ba962a1fb646a8968ece5a1121d3eadefa09918094cf"},
                    "shared_declaration_version":13, "target_count":[1,1],
                    "target_filter":{"location":"battlefield", "max_might":2, "target_kind":"unit"}, "timing":"action"
                }),
                vec![json!({"op":"CallRule", "args":{
                    "followup":{"kind":"play_gold_for_target_controller", "token":{"card_id":"riftbound:gold", "power":1}},
                    "rule":"riftbound.linked_kill", "target":"$target"
                }})],
                vec![snapshot_keyword("Action", false)],
            ),
        };
        let revision = metadata["shared_declaration"]["revision_id"]
            .as_str()
            .unwrap_or("fixture");
        let slot = LegacySlot {
            card_id: id.into(),
            revision_id: revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: text.into(),
            instructions,
            metadata,
            program_sha256: None,
        };
        let power = (slot.metadata["power"] != 0).then(|| slot.metadata["power"].clone());
        let mut gameplay = json!({
            "card_types":["spell"], "domains":slot.metadata["domains"],
            "cost":{"energy":slot.metadata["energy"], "power":power}, "keywords":keywords
        });
        if spell.plays_gold() {
            gameplay["token_card_ids"] = json!([GOLD]);
        }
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
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.extend(
            [
                "riftbound:hidden-blade",
                "riftbound:detonate",
                "riftbound:an-offer-you-can-t-refuse",
                "riftbound:blood-money",
                GOLD,
            ]
            .into_iter()
            .map(str::to_owned),
        );
        let inspector = SlotInspector::new(&dict).unwrap();
        for spell in [
            Spell::HiddenBlade,
            Spell::Detonate,
            Spell::Offer,
            Spell::BloodMoney,
        ] {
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
                Spell::Offer | Spell::BloodMoney => {
                    assert!(play.concealed.is_none());
                    assert!(
                        matches!(hand.timing, TimingOverride::Named { timing } if timing == "action")
                    );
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
                Spell::Offer | Spell::BloodMoney => {
                    unreachable!("the draw test only supplies draw spells")
                }
            }
        }
    }

    #[test]
    fn gold_follows_actual_gear_death_or_the_pre_kill_unit_controller() {
        for spell in [Spell::Offer, Spell::BloodMoney] {
            let (slot, gameplay, mut card) = fixture(spell);
            assert!(requires_gold(&slot));
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let [Effect::Resolve { body, .. }] = card.effects.as_slice() else {
                panic!("expected one resolution")
            };
            let [Instruction::ForEach { body, .. }] = body.as_slice() else {
                panic!("expected the selected target")
            };
            let [
                Instruction::Branch {
                    then, otherwise, ..
                },
            ] = body.as_slice()
            else {
                panic!("expected the target recheck")
            };
            assert!(otherwise.is_empty());
            if matches!(spell, Spell::Offer) {
                let [
                    Instruction::EmitIntent {
                        intent,
                        bind: Some(exit),
                    },
                    Instruction::Branch {
                        condition,
                        then,
                        otherwise,
                    },
                ] = then.as_slice()
                else {
                    panic!("expected Gold contingent on killing the Gear")
                };
                assert_eq!(exit, EXIT);
                assert!(matches!(intent.as_ref(), Intent::Destroy { .. }));
                assert_eq!(condition.as_ref(), &gear_killed());
                assert!(otherwise.is_empty());
                let controller = PlayerExpr::OutcomeLkiController {
                    outcome: EXIT.into(),
                };
                assert_queued_gold(then, &controller, 1);
            } else {
                let [
                    Instruction::Bind {
                        bind,
                        value: Operand::Bool { value },
                    },
                    Instruction::EmitIntent { intent, bind: None },
                    Instruction::Branch {
                        condition,
                        then,
                        otherwise,
                    },
                ] = then.as_slice()
                else {
                    panic!("expected the controller captured before Destroy, with no outcome gate")
                };
                assert_eq!(bind, FRIENDLY);
                assert!(matches!(value, BoolExpr::Matches { filter, .. }
                    if filter.as_ref() == &FilterExpr::ControlledBy { player: PlayerExpr::Actor {} }));
                assert!(matches!(intent.as_ref(), Intent::Destroy { .. }));
                assert!(
                    matches!(condition.as_ref(), BoolExpr::Register { name } if name == FRIENDLY)
                );
                assert_queued_gold(then, &PlayerExpr::Actor {}, 2);
                assert_queued_gold(otherwise, &PlayerExpr::Actor {}, 1);
            }
        }
    }

    fn assert_queued_gold(body: &[Instruction], recipient: &PlayerExpr, amount: i32) {
        assert!(
            matches!(body, [Instruction::EmitIntent { intent, .. }] if matches!(
                intent.as_ref(), Intent::QueueTokenPlays {
                    player, token_card, count: IntExpr::Constant { value },
                    destination: ZoneExpr::Owned { zone, owner }, ready: false,
                } if player == recipient && owner == recipient && token_card == GOLD && zone == "base" && *value == amount
            ))
        );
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
