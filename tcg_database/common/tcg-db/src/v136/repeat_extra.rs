//! Frozen V136 Repeat spells with modal targets or mandatory private inspection.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, GrantDuration, ModeSelection, PlayGrant,
        PlayMode, PlaySpec, RepeatCost, TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{
        DamageTarget, Instruction, Intent, PrefixRemainder, PrefixSelection, PrintedCardFilter,
    },
};

use super::{LegacySlot, Unsupported};

const TARGET: &str = "target";

#[derive(Clone, Copy)]
enum Spell {
    Rocket,
    CalledShot,
}

impl Spell {
    fn from_card(card: &str) -> Option<Self> {
        match card {
            "riftbound:rocket-barrage" => Some(Self::Rocket),
            "riftbound:called-shot" => Some(Self::CalledShot),
            _ => None,
        }
    }

    fn revision(self) -> &'static str {
        match self {
            Self::Rocket => "4362e3e24df5d86784826e176a1f812aa071318d8513f5e73bce167eea12007d",
            Self::CalledShot => "7ff2c7150172a276c6fa8e2537cc65075ac22e57a80097749cf5c3634e1693db",
        }
    }

    fn program(self) -> &'static str {
        match self {
            Self::Rocket => "5456403e2e7d8e26290cafdd646e41ba7ecd8ceb14d8bdeadabe3095d69c4a03",
            Self::CalledShot => "6fcdc20957138ce035e4e3e20074a000240540123685e87866ba5561aef2afe6",
        }
    }

    fn source_text(self) -> &'static str {
        match self {
            Self::Rocket => concat!(
                "[Repeat :rb_energy_4: :rb_rune_mind:] ",
                "_(You may pay the additional cost to repeat this spell’s effect, and may make different choices.)_\n",
                "Choose one —\n• Deal 4 to a unit in a base.\n• Kill a gear."
            ),
            Self::CalledShot => concat!(
                "[Action] _(Play on your turn or in showdowns.)_\n",
                "[Repeat :rb_rune_chaos:] _(You may pay the additional cost to repeat this spell’s effect.)_\n",
                "Look at the top 2 cards of your Main Deck. Draw one and recycle the other."
            ),
        }
    }

    fn metadata(self) -> Value {
        match self {
            Self::Rocket => json!({
                "choice_spell":{"modes":rocket_modes()}, "choice_spell_runtime_version":1,
                "compiler":"choice_spell", "domains":["mind"], "energy":4, "hidden":false,
                "keywords":["Repeat"], "kind":"spell", "power":1,
                "repeat_cost":{"energy":4,"power":1}, "target_count":[1,1], "timing":"normal"
            }),
            Self::CalledShot => json!({
                "domains":["chaos"], "energy":0, "hidden":false, "keywords":["Action","Repeat"],
                "kind":"spell", "power":1, "repeat_cost":{"energy":0,"power":1},
                "rulings_completion_version":1, "timing":"action"
            }),
        }
    }

    fn instructions(self) -> [Value; 1] {
        let args = match self {
            Self::Rocket => json!({"rule":"riftbound.resolve_choice_mode", "modes":rocket_modes()}),
            Self::CalledShot => {
                json!({"rule":"riftbound.resolve_rulings_completion", "operation":"called_shot"})
            }
        };
        [json!({"op":"CallRule", "args":args})]
    }

    fn gameplay(self) -> Value {
        let (energy, domain, argument) = match self {
            Self::Rocket => (4, "mind", ":rb_energy_4: :rb_rune_mind:"),
            Self::CalledShot => (0, "chaos", ":rb_rune_chaos:"),
        };
        let mut keywords = Vec::new();
        if matches!(self, Self::CalledShot) {
            keywords.push(printed_keyword("Action", "", Value::Null, false));
        }
        keywords.push(printed_keyword(
            "Repeat",
            argument,
            json!({"kind":"cost", "energy":energy, "power_symbols":[domain]}),
            true,
        ));
        json!({
            "cost":{"energy":energy,"power":1}, "stats":{"might":null,"might_bonus":null},
            "card_types":["spell"], "domains":[domain], "keywords":keywords,
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{}, "token_card_ids":[]
        })
    }

    fn matches(self, slot: &LegacySlot, gameplay: &Value) -> bool {
        slot.slot == "rules"
            && slot.status == "executable"
            && slot.revision_id == self.revision()
            && slot.program_sha256.as_deref() == Some(self.program())
            && slot.source_text == self.source_text()
            && slot.metadata == self.metadata()
            && slot.instructions == self.instructions()
            && *gameplay == self.gameplay()
    }

    fn play(self) -> PlaySpec {
        let (timing, payments, modes) = match self {
            Self::Rocket => (
                TimingOverride::Inherit {},
                vec![resource("energy", 4), resource("power_mind", 1)],
                Some(ModeSelection {
                    count: [1, 1],
                    distinct: false,
                    options: vec![damage_mode(), destroy_mode()],
                }),
            ),
            Self::CalledShot => (
                TimingOverride::Named {
                    timing: "action".into(),
                },
                vec![resource("power_chaos", 1)],
                None,
            ),
        };
        PlaySpec {
            default: Some(PlayGrant {
                id: None,
                origin_zones: vec!["hand".into()],
                target_filter: None,
                timing,
                cost_override: CostOverride::Base {},
                condition: None,
                exit_replacement: None,
                duration: GrantDuration::Static {},
            }),
            repeat_costs: vec![RepeatCost {
                id: "repeat".into(),
                cost: CostBundle {
                    stages: vec![CostStage { payments }],
                },
                max_repetitions: 1,
                condition: None,
                extra_mode_selections: u16::from(modes.is_some()),
                extra_resolutions: u16::from(modes.is_none()),
            }],
            modes,
            ..PlaySpec::default()
        }
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(spell) = Spell::from_card(&slot.card_id) else {
        return Ok(false);
    };
    if card.card != slot.card_id || card.play.is_some() || !spell.matches(slot, gameplay) {
        return Err(Unsupported::new(
            "metadata.repeat_cost",
            "the frozen choice, printed fee, full instruction tape, or effective gameplay changed",
        ));
    }
    card.play = Some(spell.play());
    if matches!(spell, Spell::CalledShot) {
        card.effects.push(Effect::Resolve {
            id: slot.slot.clone(),
            active_zones: Vec::new(),
            targets: Vec::new(),
            condition: None,
            usage_limit: None,
            body: vec![emit(Intent::InspectPrefix {
                player: PlayerExpr::Actor {},
                zone: owned("deck"),
                max_count: 2,
                selection: PrefixSelection::LookThenChooseOne {},
                filter: PrintedCardFilter {
                    card_types: Vec::new(),
                    exclude_tokens: false,
                    stat_bounds: Vec::new(),
                },
                selected_to: owned("hand"),
                remainder: PrefixRemainder::RandomizedBottom {},
            })],
        });
    }
    Ok(true)
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Repeat"
        && Spell::from_card(&slot.card_id).is_some_and(|spell| spell.matches(slot, gameplay))
}

fn printed_keyword(name: &str, argument: &str, parameters: Value, is_cost_keyword: bool) -> Value {
    json!({
        "name":name, "source_listed":true, "is_cost_keyword":is_cost_keyword, "is_card_modifier":false,
        "occurrences":[{"slot":"rules", "argument":argument, "parameters":parameters}]
    })
}

fn rocket_modes() -> [Value; 2] {
    [
        json!({"id":"damage_unit", "target":{"target_kind":"unit","location":"base"},
            "operations":[{"operation":"damage","amount":4}]}),
        json!({"id":"kill_gear", "target":{"target_kind":"gear"},
            "operations":[{"operation":"kill_gear"}]}),
    ]
}

fn damage_mode() -> PlayMode {
    targeted_mode(
        "damage_unit",
        "unit",
        zone_kind("base"),
        Intent::DealDamage {
            target: DamageTarget::Entity {
                entity: target_entity(),
            },
            amount: constant(4),
            source: Some(EntityExpr::SelfEntity {}),
        },
    )
}

fn destroy_mode() -> PlayMode {
    targeted_mode(
        "kill_gear",
        "gear",
        FilterExpr::AnyOf {
            filters: vec![zone_kind("base"), zone_kind("battlefield")],
        },
        Intent::Destroy {
            cards: target_set(),
        },
    )
}

fn targeted_mode(id: &str, card_type: &str, zone: FilterExpr, intent: Intent) -> PlayMode {
    let filter = FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: card_type.into(),
            },
            zone,
        ],
    };
    PlayMode {
        chain_target: None,
        declared_zone: None,
        id: id.into(),
        condition: None,
        additional_cost: None,
        targets: vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: filter.clone(),
            group_constraint: None,
        }],
        // The host revalidates the original target before each execution. An
        // invalid group is empty, including a Gear killed by an earlier mode.
        body: vec![Instruction::Branch {
            condition: Box::new(BoolExpr::All {
                conditions: vec![
                    BoolExpr::Compare {
                        comparison: Comparison::Equal {},
                        left: IntExpr::Count {
                            entities: target_set(),
                        },
                        right: constant(1),
                    },
                    BoolExpr::Matches {
                        entity: target_entity(),
                        filter: Box::new(filter),
                    },
                ],
            }),
            then: vec![emit(intent)],
            otherwise: Vec::new(),
        }],
    }
}

fn target_entity() -> EntityExpr {
    EntityExpr::Target {
        bind: TARGET.into(),
    }
}

fn target_set() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn owned(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn resource(resource: &str, amount: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: constant(amount),
    }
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

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use crate::ir::validation::{parse_schema_dict, validate_card_ir};

    use super::*;

    fn frozen(id: &str) -> (LegacySlot, Value, CardBehaviorIR) {
        let spell = Spell::from_card(id).unwrap();
        let instructions = spell.instructions();
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, spell.program());
        let slot = LegacySlot {
            card_id: id.into(),
            instructions: instructions.into(),
            metadata: spell.metadata(),
            program_sha256: Some(digest),
            revision_id: spell.revision().into(),
            slot: "rules".into(),
            source_text: spell.source_text().into(),
            status: "executable".into(),
        };
        let card = CardBehaviorIR {
            card: id.into(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        (slot, spell.gameplay(), card)
    }

    fn validated(id: &str) -> Value {
        let (slot, gameplay, mut card) = frozen(id);
        assert!(lower(&slot, &gameplay, &mut card).unwrap());
        assert!(verifies_intrinsic(&slot, &gameplay, "Repeat"));
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.insert(id.into());
        validate_card_ir(&dict, &card).unwrap();
        serde_json::to_value(card).unwrap()
    }

    #[test]
    fn rocket_repeat_declares_two_independent_repeatable_modes() {
        let card = validated("riftbound:rocket-barrage");
        let play = &card["play"];
        assert_eq!(play["default"]["cost_override"]["kind"], "base");
        let repeat = &play["repeat_costs"][0];
        assert_eq!(repeat["max_repetitions"], 1);
        assert_eq!(repeat["extra_mode_selections"], 1);
        assert!(repeat.get("extra_resolutions").is_none());
        let fees = &repeat["cost"]["stages"][0]["payments"];
        assert_eq!(fees[0]["resource"], "energy");
        assert_eq!(fees[0]["amount"]["value"], 4);
        assert_eq!(fees[1]["resource"], "power_mind");
        assert_eq!(fees[1]["amount"]["value"], 1);
        let modes = &play["modes"];
        assert_eq!(modes["count"], json!([1, 1]));
        assert_eq!(modes["distinct"], false);
        let options = modes["options"].as_array().unwrap();
        assert_eq!(options.len(), 2);
        for (mode, effect) in options.iter().zip(["deal_damage", "destroy"]) {
            assert_eq!(mode["targets"][0]["count"], json!([1, 1]));
            let branch = &mode["body"][0];
            assert_eq!(branch["condition"]["conditions"][0]["kind"], "compare");
            assert_eq!(
                branch["condition"]["conditions"][1]["filter"],
                mode["targets"][0]["item_filter"]
            );
            assert_eq!(branch["then"][0]["intent"]["kind"], effect);
        }
        assert_eq!(
            options[0]["body"][0]["then"][0]["intent"]["amount"]["value"],
            4
        );
        assert!(card.get("effects").is_none());
    }

    #[test]
    fn called_shot_repeats_unfiltered_private_inspection_with_chaos() {
        let card = validated("riftbound:called-shot");
        let play = &card["play"];
        assert_eq!(play["default"]["timing"]["timing"], "action");
        let repeat = &play["repeat_costs"][0];
        assert_eq!(repeat["extra_mode_selections"], 0);
        assert_eq!(repeat["extra_resolutions"], 1);
        let fees = repeat["cost"]["stages"][0]["payments"].as_array().unwrap();
        assert_eq!(fees.len(), 1);
        assert_eq!(fees[0]["resource"], "power_chaos");
        assert_eq!(fees[0]["amount"]["value"], 1);
        let intent = &card["effects"][0]["body"][0]["intent"];
        assert_eq!(intent["kind"], "inspect_prefix");
        assert_eq!(intent["max_count"], 2);
        assert_eq!(intent["selection"]["kind"], "look_then_choose_one");
        assert_eq!(intent["filter"]["card_types"], json!([]));
        assert_eq!(intent["filter"]["exclude_tokens"], false);
        assert_eq!(intent["zone"]["zone"], "deck");
        assert_eq!(intent["selected_to"]["zone"], "hand");
        assert_eq!(intent["remainder"]["kind"], "randomized_bottom");
    }

    #[test]
    fn unrelated_metadata_tape_and_printed_payment_are_refused() {
        let (mut slot, mut gameplay, mut card) = frozen("riftbound:rocket-barrage");
        slot.metadata["choice_spell"]["modes"][0]["target"]["location"] = json!("battlefield");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(!verifies_intrinsic(&slot, &gameplay, "Repeat"));
        slot.metadata = Spell::Rocket.metadata();
        slot.instructions[0]["args"]["modes"][1]["operations"][0]["operation"] = json!("return");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        slot.instructions = Spell::Rocket.instructions().into();
        gameplay["cost"]["power"] = json!(0);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none());
        assert!(!verifies_intrinsic(&slot, &gameplay, "Repeat"));
    }
}
