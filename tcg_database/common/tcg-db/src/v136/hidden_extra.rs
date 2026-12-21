//! Verified ordinary and concealed paths for additional frozen V136 cards.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, GrantDuration, Modifier, PlayGrant, PlaySpec, StatOperation, StaticAbility,
        TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, GroupExpr, IntExpr,
        PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, MoveReason},
};

use super::{
    LegacySlot, Unsupported, hidden, instructions::lower_body_with_targets, resource_gear::GOLD,
    spells,
};

const HIDDEN: &str =
    "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_";
const ACTION: &str = "[Action] _(Play on your turn or in showdowns.)_";
const TARGET: &str = "target";
const WAGES: &str = "riftbound:wages-of-pain";

#[derive(Clone, Copy)]
enum Effect {
    DamageAndGold,
    MoveFriendlyGroup,
    DefenderBonus,
    SameDefinitionBonus,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    domain: &'static str,
    energy: u16,
    effect: Effect,
}

const PINS: &[Pin] = &[
    Pin {
        card: WAGES,
        revision: "eb6ee26d4e65b407652084691ec4827019e8361f5b0945e10cc7894d93860ad5",
        program: "aa24d35b95b3f274111f2ee0296f0353210eafe03e9f59224e602761356101de",
        domain: "mind",
        energy: 3,
        effect: Effect::DamageAndGold,
    },
    Pin {
        card: "riftbound:emperor-s-divide",
        revision: "501bc9b6949e351048795964c8db738e606d9900d247bd48481ea6a21f5444f4",
        program: "f3da4021786feedfbb969eb0fb73a5c5c619c84331efbfc3f0c5d7cf636af508",
        domain: "calm",
        energy: 2,
        effect: Effect::MoveFriendlyGroup,
    },
    Pin {
        card: "riftbound:disciple-of-shen",
        revision: "b57ff6c19db01ba0d45a5cb94b309304e9bf0abb46be6e7f8ff95be15f2d532f",
        program: "5365a112f03eda1a9d810c12c0f03715817eca2510a65fe415e22f924c4cf00a",
        domain: "order",
        energy: 2,
        effect: Effect::DefenderBonus,
    },
    Pin {
        card: "riftbound:spiderling",
        revision: "796f2dd1e14149a034920536f324581f8187ca9c5799dd056deeee4fa49bd685",
        program: "b8d8555e386a39e0a25b662df588344f375017505d2d7642c36675c54d442fd1",
        domain: "chaos",
        energy: 3,
        effect: Effect::SameDefinitionBonus,
    },
];

pub(super) fn requires_gold(slot: &LegacySlot) -> bool {
    slot.card_id == WAGES && slot.slot == "rules"
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(false);
    };
    if card.card != pin.card
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.effect.source_text()
        || slot.metadata != pin.metadata()
        || slot.instructions != pin.effect.tape()
        || !pin.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "hidden_extra.signed_slot",
            "the reviewed Hidden text, complete tape, metadata, or effective play profile changed",
        ));
    }
    if card.play.is_some() {
        return Err(Unsupported::new(
            "hidden_extra.play_conflict",
            "a preceding source slot already declares play",
        ));
    }

    match pin.effect {
        Effect::DamageAndGold | Effect::MoveFriendlyGroup => {
            let target = pin.effect.spell_target();
            let body = match pin.effect {
                Effect::DamageAndGold => {
                    let mut body = lower_body_with_targets(
                        &slot.instructions[..1],
                        std::slice::from_ref(&target),
                    )?;
                    body.push(emit(Intent::QueueTokenPlays {
                        player: PlayerExpr::Actor {},
                        token_card: GOLD.into(),
                        count: constant(1),
                        destination: actor_zone("base"),
                        ready: false,
                    }));
                    body
                }
                Effect::MoveFriendlyGroup => vec![move_group()],
                _ => unreachable!("verified spell effect"),
            };
            let mut concealed = hidden::concealment(true);
            concealed.reveal_requires_target_candidate =
                matches!(pin.effect, Effect::MoveFriendlyGroup);
            spells::install_hand_resolution(
                card,
                &slot.slot,
                TimingOverride::Named {
                    timing: "action".into(),
                },
                PlaySpec {
                    concealed: Some(concealed),
                    targets: vec![target],
                    ..PlaySpec::default()
                },
                body,
            )?;
        }
        Effect::DefenderBonus | Effect::SameDefinitionBonus => {
            card.play = Some(unit_play());
            card.static_abilities.push(pin.effect.aura());
        }
    }
    Ok(true)
}

impl Pin {
    fn matches_gameplay(&self, gameplay: &Value) -> bool {
        let tokens = if matches!(self.effect, Effect::DamageAndGold) {
            json!([GOLD])
        } else {
            json!([])
        };
        let copy_override = if matches!(self.effect, Effect::SameDefinitionBonus) {
            json!(0)
        } else {
            Value::Null
        };
        gameplay["card_types"] == json!([self.effect.card_type()])
            && gameplay["domains"] == json!([self.domain])
            && gameplay["cost"] == json!({"energy":self.energy,"power":null})
            && gameplay["stats"] == json!({"might":self.effect.might(),"might_bonus":null})
            && gameplay["token_card_ids"] == tokens
            && gameplay["keywords"] == self.effect.snapshot_keywords()
            && gameplay["deckbuilding"]["max_copies_override"] == copy_override
            && gameplay
                .get("effect_constraints")
                .is_none_or(|value| value == &json!({}))
    }

    fn metadata(&self) -> Value {
        let keywords = match self.effect {
            Effect::DamageAndGold | Effect::MoveFriendlyGroup => json!(["Action", "Hidden"]),
            Effect::DefenderBonus => json!(["Hidden", "Shield"]),
            Effect::SameDefinitionBonus => json!(["Hidden"]),
        };
        let mut metadata = json!({
            "domains":[self.domain],"energy":self.energy,"hidden":true,"keywords":keywords,
            "kind":self.effect.card_type(),"power":0,
            "timing":if self.effect.might().is_none() { "action" } else { "normal" },
        });
        match self.effect {
            Effect::DamageAndGold => {
                metadata["compiler"] = json!("reviewed_effects");
                metadata["spell_runtime_version"] = json!(24);
                metadata["might"] = Value::Null;
                metadata["reviewed_effect_introduced"] = json!(48);
                metadata["reviewed_effect_requirements"] = json!([]);
                metadata["gear_token_templates"] = json!({"Gold":gold_template()});
                metadata["target_count"] = json!([1, 1]);
                metadata["target_filter"] = json!({"location":"battlefield","target_kind":"unit"});
            }
            Effect::MoveFriendlyGroup => {
                metadata["compiler"] = json!("composable");
                metadata["spell_runtime_version"] = json!(10);
                metadata["target_constraint"] = json!({"same_location":true});
                metadata["target_count"] = json!([0, null]);
                metadata["target_filter"] =
                    json!({"controller":"actor","location":"battlefield","target_kind":"unit"});
            }
            Effect::DefenderBonus => {
                metadata["might"] = json!(1);
                metadata["live_board_runtime_version"] = json!(1);
            }
            Effect::SameDefinitionBonus => {
                metadata["might"] = json!(1);
                metadata["hidden_might_version"] = json!(1);
                metadata["copy_limit_override"] = json!(0);
            }
        }
        metadata
    }
}

impl Effect {
    fn source_text(self) -> String {
        let text = match self {
            Self::DamageAndGold => format!("{ACTION}\nDeal 3 to a unit at a battlefield. Play a Gold gear token exhausted."),
            Self::MoveFriendlyGroup => format!("{ACTION}\nMove any number of friendly units at a battlefield to their base."),
            Self::DefenderBonus => "I have [Shield 3] while I’m at a battlefield with exactly one other unit you control. _(+3 :rb_might: while I’m a defender.)_".into(),
            Self::SameDefinitionBonus => "I have +1 :rb_might: for each other unit you control here with my name.\nYour deck can have any number of cards named Spiderling.".into(),
        };
        format!("{HIDDEN}\n{text}")
    }

    fn card_type(self) -> &'static str {
        if self.might().is_some() {
            "unit"
        } else {
            "spell"
        }
    }

    fn might(self) -> Option<u16> {
        match self {
            Self::DefenderBonus | Self::SameDefinitionBonus => Some(1),
            Self::DamageAndGold | Self::MoveFriendlyGroup => None,
        }
    }

    fn snapshot_keywords(self) -> Value {
        let mut keywords = vec![keyword("Hidden", true, "", Value::Null)];
        match self {
            Self::DamageAndGold | Self::MoveFriendlyGroup => {
                keywords.push(keyword("Action", false, "", Value::Null));
            }
            Self::DefenderBonus => {
                keywords.push(keyword(
                    "Shield",
                    true,
                    "3",
                    json!({"kind":"amount","value":3}),
                ));
            }
            Self::SameDefinitionBonus => {}
        }
        json!(keywords)
    }

    fn tape(self) -> Vec<Value> {
        match self {
            Self::DamageAndGold => vec![
                json!({"op":"CallRule","args":{"amount":3,"rule":"riftbound.deal_damage","target":"$target"}}),
                json!({"op":"CallRule","args":{
                    "count":1,"location":"actor.base","player":"actor","ready":false,
                    "rule":"riftbound.play_gear_tokens","token":gold_template()
                }}),
            ],
            Self::MoveFriendlyGroup => vec![
                json!({"op":"CallRule","args":{"rule":"riftbound.move_units_to_base","targets":"$target"}}),
            ],
            Self::DefenderBonus | Self::SameDefinitionBonus => {
                let spec = match self {
                    Self::DefenderBonus => json!({
                        "condition":{"comparison":"eq","count":1,"metric":"other_friendly_units_here","subject":"source"},
                        "effect":{"keyword":{"name":"Shield","value":3}},"source_kind":"unit",
                        "target":{"location":"source_battlefield","relation":"self"}
                    }),
                    Self::SameDefinitionBonus => json!({
                        "effect":{"might_per_match":{"delta":1,"selector":{"location":"source","name":"source","relation":"other_friendly"}}},
                        "source_kind":"unit","target":{"location":"board","relation":"self"}
                    }),
                    _ => unreachable!("verified permanent"),
                };
                vec![
                    json!({"op":"RegisterInterceptor","args":{
                        "condition":{"target":"source"},"event":"riftbound.keyword_query",
                        "modify":{"add_keywords":[{"name":"Hidden"}]},"source":"source"
                    }}),
                    json!({"op":"RegisterInterceptor","args":{
                        "event":"riftbound.continuous_query","parameters":{"spec":spec},
                        "rule":"riftbound.continuous_query","source":"source"
                    }}),
                ]
            }
        }
    }

    fn spell_target(self) -> TargetSpec {
        let mut filters = vec![card_type("unit"), zone_kind("battlefield")];
        let grouped = matches!(self, Self::MoveFriendlyGroup);
        if grouped {
            filters.push(friendly());
        }
        TargetSpec {
            bind: TARGET.into(),
            // V136's null upper bound uses the length of the live target pool.
            count: if grouped { [0, u16::MAX] } else { [1, 1] },
            item_filter: FilterExpr::All { filters },
            group_constraint: grouped.then_some(GroupExpr::SameZone {}),
        }
    }

    fn aura(self) -> StaticAbility {
        let (active_zones, condition, layer, modifier) = match self {
            Self::DefenderBonus => (
                vec!["battlefield".into()],
                Some(BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: other_friendly_units(false),
                    right: constant(1),
                }),
                "keywords",
                Modifier::AddKeyword {
                    keyword: "Shield".into(),
                    argument: Some(constant(3)),
                },
            ),
            Self::SameDefinitionBonus => (
                vec!["base".into(), "battlefield".into()],
                None,
                "add_might",
                Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: other_friendly_units(true),
                },
            ),
            _ => unreachable!("verified permanent"),
        };
        StaticAbility {
            id: "rules-1".into(),
            active_zones,
            filter: FilterExpr::All {
                filters: vec![card_type("unit"), self_filter()],
            },
            condition,
            layer: layer.into(),
            modifiers: vec![modifier],
        }
    }
}

fn other_friendly_units(same_definition: bool) -> IntExpr {
    let mut filters = vec![
        card_type("unit"),
        friendly(),
        FilterExpr::Not {
            filter: Box::new(self_filter()),
        },
    ];
    if same_definition {
        filters.push(FilterExpr::SameDefinition {
            entity: EntityExpr::SelfEntity {},
        });
    }
    IntExpr::Count {
        entities: EntitySetExpr::ZoneMembers {
            zone: ZoneExpr::EntityZone {
                entity: EntityExpr::SelfEntity {},
            },
            filter: Box::new(FilterExpr::All { filters }),
        },
    }
}

fn move_group() -> Instruction {
    let cards = EntitySetExpr::Target {
        bind: TARGET.into(),
    };
    Instruction::Branch {
        condition: Box::new(BoolExpr::Compare {
            comparison: Comparison::Greater {},
            left: IntExpr::Count {
                entities: cards.clone(),
            },
            right: constant(0),
        }),
        then: vec![emit(Intent::Move {
            cards,
            to: actor_zone("base"),
            position: None,
            reason: Some(MoveReason::Relocate),
            preserve_orientation: true,
        })],
        otherwise: Vec::new(),
    }
}

fn unit_play() -> PlaySpec {
    let source_zones = ["hand", "champion"];
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: source_zones.into_iter().map(str::to_owned).collect(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::Any {
                conditions: source_zones
                    .into_iter()
                    .map(|zone| BoolExpr::ZoneEquals {
                        left: ZoneExpr::EntityZone {
                            entity: EntityExpr::SelfEntity {},
                        },
                        right: actor_zone(zone),
                    })
                    .collect(),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn card_type(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn self_filter() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn keyword(name: &str, modifier: bool, argument: &str, parameters: Value) -> Value {
    json!({
        "name":name,"source_listed":true,"is_cost_keyword":false,"is_card_modifier":modifier,
        "occurrences":[{"slot":"rules","argument":argument,"parameters":parameters}]
    })
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn gold_template() -> Value {
    json!({"card_id":GOLD,"power":1})
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    fn fixture(pin: &Pin) -> (LegacySlot, Value, CardBehaviorIR) {
        let instructions = pin.effect.tape();
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, pin.program);
        let slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: pin.effect.source_text(),
            instructions,
            metadata: pin.metadata(),
            program_sha256: Some(digest),
        };
        let gameplay = json!({
            "card_types":[pin.effect.card_type()],"domains":[pin.domain],
            "cost":{"energy":pin.energy,"power":null},
            "stats":{"might":pin.effect.might(),"might_bonus":null},
            "keywords":pin.effect.snapshot_keywords(),
            "token_card_ids":if matches!(pin.effect, Effect::DamageAndGold) { json!([GOLD]) } else { json!([]) },
            "deckbuilding":{"max_copies_override": matches!(pin.effect, Effect::SameDefinitionBonus).then_some(0)},
        });
        let card = serde_json::from_value(json!({"card":pin.card})).unwrap();
        (slot, gameplay, card)
    }

    #[test]
    fn hidden_paths_keep_effect_order_group_atomicity_and_local_auras() {
        for pin in PINS {
            let (slot, gameplay, mut card) = fixture(pin);
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let typed = serde_json::to_value(card).unwrap();
            let play = &typed["play"];
            assert_eq!(play["default"]["cost_override"]["kind"], "base");
            assert_eq!(play["concealed"]["reveal_base_cost"]["kind"], "free");
            let aura = &typed["static_abilities"][0];
            match pin.effect {
                Effect::DamageAndGold => {
                    assert_eq!(play["concealed"]["target_scope"], "locked_zone");
                    assert_eq!(play["targets"][0]["count"], json!([1, 1]));
                    let body = &typed["effects"][0]["body"];
                    assert_eq!(body[0]["op"], "for_each");
                    assert_eq!(body[1]["intent"]["token_card"], GOLD);
                    assert!(body[1]["intent"].get("ready").is_none());
                }
                Effect::MoveFriendlyGroup => {
                    assert_eq!(play["concealed"]["target_scope"], "locked_zone");
                    assert_eq!(play["concealed"]["reveal_requires_target_candidate"], true);
                    assert_eq!(play["targets"][0]["count"], json!([0, u16::MAX]));
                    assert_eq!(play["targets"][0]["group_constraint"]["kind"], "same_zone");
                    let movement = &typed["effects"][0]["body"][0]["then"][0]["intent"];
                    assert_eq!(movement["kind"], "move");
                    assert_eq!(movement["cards"]["kind"], "target");
                    assert_eq!(movement["preserve_orientation"], true);
                }
                Effect::DefenderBonus => {
                    assert_eq!(aura["active_zones"], json!(["battlefield"]));
                    assert_eq!(aura["condition"]["right"]["value"], 1);
                    assert_eq!(aura["modifiers"][0]["keyword"], "Shield");
                    assert_eq!(aura["modifiers"][0]["argument"]["value"], 3);
                }
                Effect::SameDefinitionBonus => {
                    assert_eq!(aura["active_zones"], json!(["base", "battlefield"]));
                    let filters = &aura["modifiers"][0]["amount"]["entities"]["filter"]["filters"];
                    assert_eq!(filters[3]["kind"], "same_definition");
                    assert_eq!(filters[2]["kind"], "not");
                }
            }
        }
    }

    #[test]
    fn rejects_hidden_approximations_before_installing_behavior() {
        let (mut slot, gameplay, mut card) = fixture(&PINS[0]);
        slot.instructions[1]["args"]["ready"] = json!(true);
        assert!(requires_gold(&slot));
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none());

        let (slot, mut gameplay, mut card) = fixture(&PINS[3]);
        gameplay["deckbuilding"]["max_copies_override"] = Value::Null;
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.static_abilities.is_empty());
    }
}
