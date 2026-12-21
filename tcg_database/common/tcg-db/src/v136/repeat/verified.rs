//! Signed Repeat profiles that depend on a distinct fee, target group or resolution body.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostStage, GrantDuration, Modifier, ObjectCostAction, PlaySpec,
        RepeatCost, StatOperation, TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, GroupExpr, IntExpr,
        PlayerExpr, ZoneExpr,
    },
    instructions::{
        Instruction, Intent, PrefixRemainder, PrefixSelection, PrintedCardFilter, TokenDestination,
    },
};

use crate::v136::{
    LegacySlot, Unsupported, instructions::lower_body_with_targets, require_token_template,
    spells::install_hand_resolution,
};

pub(in crate::v136) const SAND_SOLDIER: &str = "riftbound:sand-soldier";

const MECHANISM: &str = "repeat.signed_slot";
const ACTION: &str = "[Action] _(Play on your turn or in showdowns.)_\n";
const REACTION: &str = "[Reaction] _(Play any time, even before spells and abilities resolve.)_\n";
const REMINDER: &str = "_(You may pay the additional cost to repeat this spell’s effect.)_";
const POWER: [&str; 6] = [
    "power_body",
    "power_calm",
    "power_chaos",
    "power_fury",
    "power_mind",
    "power_order",
];

#[derive(Clone, Copy)]
enum Spell {
    Bellows,
    Desert,
    Double,
    Square,
    Danger,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    spell: Spell,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:bellows-breath",
        revision: "d1d24621c4678eae8a2a75bc5b04cd5730dbc7d55a190cfd6a5a969c08316ae7",
        program: "4ea9aee228147a92f7eb2fcd7a4bcda1ce8ce262f1d8d59e5a530f0877ddaac6",
        spell: Spell::Bellows,
    },
    Pin {
        card: "riftbound:desert-s-call",
        revision: "61237e670a633f137068c8c4e8f9bc7041d8dd42fd255505ac80ab89595e2ac7",
        program: "a9907bbd1677bd8fc5cb05ae6d8e9fab1638423375b4843f57c5af004ebdcd2e",
        spell: Spell::Desert,
    },
    Pin {
        card: "riftbound:double-trouble",
        revision: "0ca08f57d42ce943c4278d5ce668a6d08aed0dc8e6d37a3935bcdc44cc21ce22",
        program: "13e980710739ea80e8b551967032d777c4ed158b1b046bf7b37a1c322b588881",
        spell: Spell::Double,
    },
    Pin {
        card: "riftbound:square-up",
        revision: "18f5d9aaa5fe53e5fc69d21495269b63a662ae02153d828b2f32ff74da1834a5",
        program: "6e762db21795089ee0d0127026ffcbe3cda21e67fea1a630c38fea7672096b29",
        spell: Spell::Square,
    },
    Pin {
        card: "riftbound:danger-zone",
        revision: "6836d79528291d2fe483bf3ed4d6e52c7e26eadda169c2f15fc9a7b68cf96ea1",
        program: "d09843d1bbd45aa0dbc89e0a6fc3f556a3f4520bc076197ab5da22967f18e45b",
        spell: Spell::Danger,
    },
];

impl Spell {
    fn identity(self) -> (&'static [&'static str], u32, u32, &'static str) {
        match self {
            Self::Bellows => (&["mind"], 1, 1, "action"),
            Self::Desert | Self::Double => (&["calm"], 2, 0, "normal"),
            Self::Square => (&["fury"], 4, 0, "normal"),
            Self::Danger => (&["fury", "mind"], 1, 1, "reaction"),
        }
    }

    fn source_text(self) -> String {
        let (prefix, heading, body) = match self {
            Self::Bellows => (
                ACTION,
                "[Repeat :rb_energy_1: :rb_rune_mind:]",
                "Deal 1 to up to three units at the same location.",
            ),
            Self::Desert => (
                "",
                "[Repeat :rb_energy_2:]",
                "Play a 2 :rb_might: Sand Soldier unit token.",
            ),
            Self::Double => (
                "",
                "[Repeat :rb_energy_2:]",
                "Look at the top 3 cards of your Main Deck. You may reveal a unit from among them and draw it. Recycle the rest.",
            ),
            Self::Square => (
                "",
                "[Repeat] — Discard 1",
                "Give a unit [Assault 4] this turn. _(+4 :rb_might: while it’s an attacker.)_",
            ),
            Self::Danger => (
                REACTION,
                "[Repeat :rb_energy_1: :rb_rune_rainbow:]",
                "Give your Mechs +1 :rb_might: this turn.",
            ),
        };
        format!("{prefix}{heading} {REMINDER}\n{body}")
    }

    fn source(self, pin: &Pin) -> (Value, [Value; 1]) {
        let (domains, energy, power, timing) = self.identity();
        let keywords: &[&str] = match self {
            Self::Bellows => &["Action", "Repeat"],
            Self::Desert | Self::Double => &["Repeat"],
            Self::Square => &["Assault", "Repeat"],
            Self::Danger => &["Reaction", "Repeat"],
        };
        let mut metadata = json!({
            "domains": domains, "energy": energy, "hidden": false, "keywords": keywords,
            "kind": "spell", "power": power, "timing": timing
        });
        let args = match self {
            Self::Bellows => {
                metadata["compiler"] = json!("catalog");
                metadata["repeat_cost"] = json!({"energy":1,"power":1});
                metadata["spell_runtime_version"] = json!(5);
                metadata["target_constraint"] = json!({"same_location":true});
                metadata["target_count"] = json!([0, 3]);
                metadata["target_filter"] = json!({"target_kind":"unit"});
                json!({"amount":1,"rule":"riftbound.deal_damage","target":"$target"})
            }
            Self::Desert | Self::Double => {
                metadata["compiler"] = json!("reviewed_effects");
                metadata["might"] = Value::Null;
                metadata["repeat_cost"] = json!({"energy":2,"power":0});
                metadata["spell_runtime_version"] = json!(24);
                if matches!(self, Self::Desert) {
                    let token =
                        json!({"card_id":SAND_SOLDIER,"deflect":0,"might":2,"tags":["Shurima"]});
                    metadata["reviewed_effect_introduced"] = json!(48);
                    metadata["reviewed_effect_requirements"] = json!([]);
                    metadata["unit_token_templates"] = json!({"Sand Soldier":token});
                    json!({"count":1,"location":"legal_destination","player":"actor","ready":false,
                        "rule":"riftbound.play_unit_tokens","token":token})
                } else {
                    metadata["reviewed_effect_introduced"] = json!(58);
                    metadata["reviewed_effect_requirements"] = json!(["deck_prefix"]);
                    json!({"count":3,"filter":{"kinds":["unit"]},"player":"actor",
                        "remainder":"recycle","rule":"riftbound.deck_prefix","selection":"optional","visibility":"private"})
                }
            }
            Self::Square => {
                let target = json!({"location":"board","target_kind":"unit"});
                let grants = json!([{"name":"Assault","value":4}]);
                let discard = json!({"mode":"repeat"});
                metadata["compiler"] = json!("shared_declaration");
                metadata["hand_discard_cost"] = discard.clone();
                metadata["might"] = Value::Null;
                metadata["repeat_cost"] = json!({"energy":0,"power":0});
                metadata["shared_declaration"] = json!({
                    "card_id":pin.card,"clauses":[
                        {"abilities":[{"hand_discard_cost":discard}],"start":0,"end":87},
                        {"abilities":[{"actions":[{"keywords":grants,"operation":"grant_keywords"}],"target":target}],"start":88,"end":164}
                    ],"introduced":77,"revision_id":pin.revision,"slot":"rules",
                    "source_sha256":"7034c84305a60fb6868f252cf56e9d7761e1b14fa1b070d95bb2df131ee97775"
                });
                metadata["shared_declaration_version"] = json!(9);
                metadata["target_count"] = json!([1, 1]);
                metadata["target_filter"] = target;
                json!({"duration":"end_of_turn","keywords":grants,"rule":"riftbound.grant_keywords","targets":"$target"})
            }
            Self::Danger => {
                metadata["printed_repeat_fee"] = json!({"any_power":1,"energy":1});
                metadata["printed_repeat_profile"] = json!("friendly_mech_might");
                metadata["printed_repeat_version"] = json!(1);
                json!({"duration":"end_of_turn","might":1,"rule":"riftbound.friendly_mech_might","tag":"Mech"})
            }
        };
        (metadata, [json!({"op":"CallRule","args":args})])
    }

    fn effective_gameplay(self) -> Value {
        let (domains, energy, power, _) = self.identity();
        let ordinary_keyword = |name: &str| {
            json!({"name":name,"source_listed":true,"is_cost_keyword":false,
            "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":"","parameters":null}]})
        };
        let mut keywords = Vec::new();
        let (argument, parameters) = match self {
            Self::Bellows => {
                keywords.push(ordinary_keyword("Action"));
                (
                    ":rb_energy_1: :rb_rune_mind:",
                    json!({"kind":"cost","energy":1,"power_symbols":["mind"]}),
                )
            }
            Self::Desert | Self::Double => (
                ":rb_energy_2:",
                json!({"kind":"cost","energy":2,"power_symbols":[]}),
            ),
            Self::Square => ("", Value::Null),
            Self::Danger => {
                keywords.push(ordinary_keyword("Reaction"));
                (
                    ":rb_energy_1: :rb_rune_rainbow:",
                    json!({"kind":"cost","energy":1,"power_symbols":["rainbow"]}),
                )
            }
        };
        keywords.push(json!({"name":"Repeat","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
            "occurrences":[{"slot":"rules","argument":argument,"parameters":parameters}]}));
        if matches!(self, Self::Square) {
            keywords.push(json!({"name":"Assault","source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
                "occurrences":[{"slot":"rules","argument":"4","parameters":{"kind":"amount","value":4}}]}));
        }
        let tokens = if matches!(self, Self::Desert) {
            json!([SAND_SOLDIER])
        } else {
            json!([])
        };
        let mut payload = json!({
            "cost":{"energy":energy,"power":(power != 0).then_some(power)},"stats":{"might":null,"might_bonus":null},
            "card_types":["spell"],"domains":domains,"keywords":keywords,
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":tokens
        });
        if matches!(self, Self::Danger) {
            payload["super_types"] = json!(["signature"]);
            payload["tags"] = json!([{"name":"Rumble","category":"legend"}]);
        }
        payload
    }

    fn repeat(self) -> RepeatCost {
        let payments = match self {
            Self::Bellows => vec![pay("energy", 1), pay("power_mind", 1)],
            Self::Desert | Self::Double => vec![pay("energy", 2)],
            Self::Square => vec![Cost::Object {
                action: ObjectCostAction::Discard {},
                candidates: FilterExpr::All {
                    filters: vec![
                        FilterExpr::InZone {
                            zone: owned("hand"),
                        },
                        FilterExpr::Not {
                            filter: Box::new(FilterExpr::Entity {
                                entity: EntityExpr::SelfEntity {},
                            }),
                        },
                    ],
                },
                count: [1, 1],
                bind: None,
            }],
            Self::Danger => vec![
                pay("energy", 1),
                Cost::AnyResource {
                    payer: None,
                    resources: POWER.into_iter().map(str::to_owned).collect(),
                    amount: constant(1),
                },
            ],
        };
        RepeatCost {
            id: "repeat".into(),
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
            max_repetitions: 1,
            condition: None,
            extra_mode_selections: 0,
            extra_resolutions: 1,
        }
    }

    fn targets(self) -> Vec<TargetSpec> {
        let (count, group_constraint) = match self {
            Self::Bellows => ([0, 3], Some(GroupExpr::SameZone {})),
            Self::Square => ([1, 1], None),
            _ => return Vec::new(),
        };
        vec![TargetSpec {
            bind: "target".into(),
            count,
            item_filter: FilterExpr::All {
                filters: board_unit(),
            },
            group_constraint,
        }]
    }

    fn body(
        self,
        slot: &LegacySlot,
        targets: &[TargetSpec],
    ) -> Result<Vec<Instruction>, Unsupported> {
        Ok(match self {
            Self::Bellows | Self::Square => lower_body_with_targets(&slot.instructions, targets)?,
            Self::Desert => vec![emit(Intent::PlayUnitTokens {
                player: PlayerExpr::Actor {},
                token_card: SAND_SOLDIER.into(),
                count: constant(1),
                destination: TokenDestination::ChooseLegal {},
                ready: false,
            })],
            Self::Double => vec![emit(Intent::InspectPrefix {
                player: PlayerExpr::Actor {},
                zone: owned("deck"),
                max_count: 3,
                selection: PrefixSelection::LookThenOptionalRevealOne {},
                filter: PrintedCardFilter {
                    card_types: vec!["unit".into()],
                    exclude_tokens: true,
                    stat_bounds: Vec::new(),
                },
                selected_to: owned("hand"),
                remainder: PrefixRemainder::RandomizedBottom {},
            })],
            Self::Danger => {
                let mut filters = board_unit();
                filters.extend([
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                    FilterExpr::Trait {
                        trait_name: "Mech".into(),
                    },
                ]);
                let targets = EntitySetExpr::Matching {
                    filter: Box::new(FilterExpr::All { filters }),
                };
                vec![Instruction::Branch {
                    condition: Box::new(BoolExpr::Compare {
                        comparison: Comparison::Greater {},
                        left: IntExpr::Count {
                            entities: targets.clone(),
                        },
                        right: constant(0),
                    }),
                    then: vec![emit(Intent::AddGroupModifier {
                        targets,
                        layer: "add_might".into(),
                        modifier: Box::new(Modifier::Stat {
                            stat: "might".into(),
                            operation: StatOperation::Add {},
                            amount: constant(1),
                        }),
                        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                    })],
                    otherwise: Vec::new(),
                }]
            }
        })
    }
}

fn pay(resource: &str, amount: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: constant(amount),
    }
}

fn owned(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn board_unit() -> Vec<FilterExpr> {
    vec![
        FilterExpr::CardType {
            card_type: "unit".into(),
        },
        FilterExpr::AnyOf {
            filters: ["base", "battlefield"]
                .into_iter()
                .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                .collect(),
        },
    ]
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

pub(in crate::v136) fn check_sand_soldier_base(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<(), Unsupported> {
    let metadata = json!({"domains":["colorless"],"energy":0,"hidden":false,"keywords":[],"kind":"unit","power":0,"timing":"normal"});
    let payload = json!({
        "cost":{"energy":null,"power":null},"stats":{"might":2,"might_bonus":null},"card_types":["unit"],
        "super_types":["token"],"domains":["colorless"],"tags":[{"name":"Shurima","category":"region"}],
        "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
        "effect_constraints":{},"token_card_ids":[]
    });
    if slot.card_id != SAND_SOLDIER
        || slot.slot != "base"
        || slot.status != "base_rules"
        || slot.revision_id != "9783e0a068f2ad40b5f49f6be2c20ae92d58bb97d58161e835f60d3f3ad92a1e"
        || slot.program_sha256.is_some()
        || !slot.instructions.is_empty()
        || !slot.source_text.is_empty()
        || slot.metadata != metadata
        || *gameplay != payload
    {
        return Err(Unsupported::new(
            "unit_token_templates",
            "the signed base-only Sand Soldier or its effective token data changed",
        ));
    }
    Ok(())
}

fn verified_pin(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    let (metadata, instructions) = pin.spell.source(pin);
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.spell.source_text()
        || slot.metadata != metadata
        || slot.instructions != instructions
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the printed Repeat fee, exact target declaration or full resolution tape differs from the frozen slot",
        ));
    }
    if *gameplay != pin.spell.effective_gameplay() {
        return Err(Unsupported::new(
            "repeat.effective_gameplay",
            "the effective play cost, printed Repeat or other source characteristics changed",
        ));
    }
    Ok(Some(pin))
}

pub(in crate::v136) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Repeat"
        && matches!(
            verified_pin(slot, gameplay),
            Ok(Some(Pin {
                spell: Spell::Square,
                ..
            }))
        )
}

pub(in crate::v136) fn lower_verified(
    slot: &LegacySlot,
    gameplay: &Value,
    token_templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verified_pin(slot, gameplay)? else {
        return Ok(false);
    };
    if matches!(pin.spell, Spell::Desert) {
        require_token_template(token_templates, SAND_SOLDIER)?;
    }
    let timing = match pin.spell.identity().3 {
        "normal" => TimingOverride::Inherit {},
        timing => TimingOverride::Named {
            timing: timing.into(),
        },
    };
    let targets = pin.spell.targets();
    let body = pin.spell.body(slot, &targets)?;
    install_hand_resolution(
        card,
        &slot.slot,
        timing,
        PlaySpec {
            targets,
            repeat_costs: vec![pin.spell.repeat()],
            ..PlaySpec::default()
        },
        body,
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use crate::{
        ir::validation::{parse_schema_dict, validate_card_ir},
        pack_compiler::SlotInspector,
    };

    use super::*;

    fn frozen(pin: &Pin) -> (LegacySlot, Value, CardBehaviorIR) {
        let (metadata, instructions) = pin.spell.source(pin);
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, pin.program);
        let slot = LegacySlot {
            card_id: pin.card.into(),
            instructions: instructions.into(),
            metadata,
            program_sha256: Some(digest),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            source_text: pin.spell.source_text(),
            status: "executable".into(),
        };
        let card = CardBehaviorIR {
            card: pin.card.into(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        (slot, pin.spell.effective_gameplay(), card)
    }

    #[test]
    fn five_frozen_repeat_profiles_preserve_their_paid_group_and_body() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.insert(SAND_SOLDIER.into());
        dict.cards.extend(PINS.iter().map(|pin| pin.card.into()));
        let inspector = SlotInspector::new(&dict).unwrap();
        let templates = BTreeMap::from([(SAND_SOLDIER, Ok(()))]);
        for pin in PINS {
            let (slot, gameplay, mut card) = frozen(pin);
            assert!(lower_verified(&slot, &gameplay, &templates, &mut card).unwrap());
            validate_card_ir(&dict, &card).unwrap();
            assert_eq!(inspector.executable(&card).unwrap().len(), 2);
            let source = serde_json::to_value(card).unwrap();
            let play = &source["play"];
            let repeat = &play["repeat_costs"][0];
            let payments = repeat["cost"]["stages"][0]["payments"].as_array().unwrap();
            assert_eq!(play["default"]["origin_zones"], json!(["hand"]));
            assert_eq!(play["default"]["cost_override"]["kind"], "base");
            assert_eq!(repeat["max_repetitions"], 1);
            assert_eq!(repeat["extra_resolutions"], 1);
            assert_eq!(repeat["extra_mode_selections"], 0);
            let body = &source["effects"][0]["body"];
            match pin.spell {
                Spell::Bellows => {
                    assert_eq!(payments[0]["resource"], "energy");
                    assert_eq!(payments[1]["resource"], "power_mind");
                    assert_eq!(payments[1]["amount"]["value"], 1);
                    assert_eq!(play["targets"][0]["count"], json!([0, 3]));
                    assert_eq!(play["targets"][0]["group_constraint"]["kind"], "same_zone");
                    assert_eq!(body[0]["then"][0]["intent"]["kind"], "deal_group_damage");
                    assert_eq!(body[0]["then"][0]["intent"]["amount"]["value"], 1);
                }
                Spell::Desert => {
                    assert_eq!(payments[0]["amount"]["value"], 2);
                    assert_eq!(play["targets"], json!([]));
                    let token = &body[0]["intent"];
                    assert_eq!(token["token_card"], SAND_SOLDIER);
                    assert!(token.get("destination").is_none());
                    assert!(token.get("ready").is_none());
                    assert_eq!(token["count"]["value"], 1);
                }
                Spell::Double => {
                    assert_eq!(payments[0]["amount"]["value"], 2);
                    assert_eq!(play["targets"], json!([]));
                    let prefix = &body[0]["intent"];
                    assert_eq!(prefix["kind"], "inspect_prefix");
                    assert_eq!(prefix["max_count"], 3);
                    assert_eq!(prefix["selection"]["kind"], "look_then_optional_reveal_one");
                    assert_eq!(prefix["filter"]["card_types"], json!(["unit"]));
                    assert_eq!(prefix["remainder"]["kind"], "randomized_bottom");
                }
                Spell::Square => {
                    assert!(verifies_intrinsic(&slot, &gameplay, "Repeat"));
                    assert!(!verifies_intrinsic(&slot, &gameplay, "Assault"));
                    assert_eq!(payments[0]["kind"], "object");
                    assert_eq!(payments[0]["action"]["kind"], "discard");
                    assert_eq!(
                        payments[0]["candidates"]["filters"][0]["zone"]["zone"],
                        "hand"
                    );
                    assert_eq!(
                        payments[0]["candidates"]["filters"][1]["filter"]["entity"]["kind"],
                        "self"
                    );
                    assert_eq!(play["targets"][0]["count"], json!([1, 1]));
                    assert_eq!(
                        body[0]["then"][0]["intent"]["grants"][0]["argument"]["value"],
                        4
                    );
                }
                Spell::Danger => {
                    assert_eq!(payments[1]["kind"], "any_resource");
                    assert_eq!(payments[1]["resources"], json!(POWER));
                    assert_eq!(payments[1]["amount"]["value"], 1);
                    assert_eq!(play["targets"], json!([]));
                    let modifier = &body[0]["then"][0]["intent"];
                    assert_eq!(
                        modifier["targets"]["filter"]["filters"][3]["trait_name"],
                        "Mech"
                    );
                    assert_eq!(modifier["modifier"]["amount"]["value"], 1);
                }
            }
        }
    }

    #[test]
    fn changed_repeat_metadata_and_missing_token_proof_fail_closed() {
        let templates = BTreeMap::new();
        let (slot, gameplay, mut card) = frozen(&PINS[1]);
        assert_eq!(
            lower_verified(&slot, &gameplay, &templates, &mut card)
                .unwrap_err()
                .mechanism,
            "unit_token_templates"
        );
        assert!(card.play.is_none());

        let (mut slot, gameplay, mut card) = frozen(&PINS[0]);
        slot.metadata["target_constraint"]["same_location"] = json!(false);
        assert_eq!(
            lower_verified(&slot, &gameplay, &templates, &mut card)
                .unwrap_err()
                .mechanism,
            MECHANISM
        );
        assert!(card.play.is_none());

        let (slot, mut gameplay, mut card) = frozen(&PINS[4]);
        gameplay["keywords"][1]["occurrences"][0]["parameters"]["power_symbols"] = json!(["mind"]);
        assert_eq!(
            lower_verified(&slot, &gameplay, &templates, &mut card)
                .unwrap_err()
                .mechanism,
            "repeat.effective_gameplay"
        );
        assert!(card.play.is_none());
    }
}
