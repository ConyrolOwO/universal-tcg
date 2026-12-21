//! Direct V136 experience awards backed by their complete frozen declarations.

pub(super) mod activations;
pub(super) mod level;

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, PlaySpec, TriggerCapture},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Operand},
};

use super::{Unsupported, accelerate, source::LegacySlot};

#[derive(Clone, Copy)]
enum Trigger {
    Enter,
    Move { to_battlefield: bool },
    OtherFriendlyDeath,
}

#[derive(Clone, Copy)]
enum Award {
    Fixed(i32),
    PerFriendlyUnit,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    permanent: Option<&'static str>,
    source: &'static str,
    domain: &'static str,
    energy: i32,
    power: i32,
    might: i32,
    accelerate: Option<&'static str>,
    ganking: bool,
    trigger: Trigger,
    award: Award,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:demacian-diplomat",
        revision: "ed92df8f467ee4fc905877ef77575ac5a9f61bf7eeadd05aadaa85d80af5ab3e",
        program: "ba192f57cca820350aa7ad1e00f8e07b089816c2f676142bd921886848d89961",
        permanent: Some("a5d5227e6bdae31235f8e57aac065db669535e51914d19e5b966fe52f38f12de"),
        source: "When you play me, gain 1 XP.",
        domain: "body",
        energy: 2,
        power: 0,
        might: 2,
        accelerate: None,
        ganking: false,
        trigger: Trigger::Enter,
        award: Award::Fixed(1),
    },
    Pin {
        card: "riftbound:scrutinizing-sergeant",
        revision: "70ef96fff35d3c9f8ea1b371f28cbc23ca036e4ffc47c5eb3a5a10371921e8c8",
        program: "30876f7f1e141c7500d0f5dfcf8ae50d5ba834f4e19bcadd621bdd6bef729291",
        permanent: Some("7a1941b83d61725c5c5dfc8b49167b662cb7fa43bfd196ba3c6c2cecf62f341b"),
        source: "When you play me, gain 1 XP for each friendly unit.",
        domain: "order",
        energy: 6,
        power: 0,
        might: 6,
        accelerate: None,
        ganking: false,
        trigger: Trigger::Enter,
        award: Award::PerFriendlyUnit,
    },
    Pin {
        card: "riftbound:mister-root",
        revision: "42446b38d4c8f729e6108e066449775b093396ec916ff3808c67d0a49c3fe8d4",
        program: "6e8c01e558dd0535aa5fa4822589be53e59977fffd2a9e1d0a3a04c9668acd14",
        permanent: Some("05ca87066d8d498918a3ce365f886a9d08a75deff294b163cc42c1b44d0dca3d"),
        source: concat!(
            "[Accelerate] _(You may pay :rb_energy_1: :rb_rune_chaos: as an additional cost to have me enter ready.)_\n",
            "When I move to a battlefield, gain 2 XP."
        ),
        domain: "chaos",
        energy: 2,
        power: 0,
        might: 1,
        accelerate: Some("power_chaos"),
        ganking: false,
        trigger: Trigger::Move {
            to_battlefield: true,
        },
        award: Award::Fixed(2),
    },
    Pin {
        card: "riftbound:nilah-joyful-ascetic",
        revision: "346ac4488e84562c159766fd8ce8cd54b7197fe25b4dc95c56fe2e7f91d0aaab",
        program: "790e5465a4bd75c4ec5b89ede7644f4c73fb8058f05343d1c438248381a1aef2",
        permanent: Some("e53705c6974e1da8c92b73a66f096a84a9d308e347815c925ae69888f89b9f3e"),
        source: concat!(
            "[Accelerate] _(You may pay :rb_energy_1: :rb_rune_body: as an additional cost to have me enter ready.)_\n",
            "[Ganking] _(I can move from battlefield to battlefield.)_\n",
            "When I move, gain 1 XP."
        ),
        domain: "body",
        energy: 3,
        power: 1,
        might: 4,
        accelerate: Some("power_body"),
        ganking: true,
        trigger: Trigger::Move {
            to_battlefield: false,
        },
        award: Award::Fixed(1),
    },
    Pin {
        card: "riftbound:vicious-snapjaws",
        revision: "aa92524cd462ea018c619f62532094a078d7531f3c05b3e86260b75593fff7d7",
        program: "b97d45940c925fe5d4ef7f248c545dd8a608dee36e3f3333bae205505945c390",
        permanent: None,
        source: "When another friendly unit dies, gain 1 XP.",
        domain: "chaos",
        energy: 5,
        power: 0,
        might: 5,
        accelerate: None,
        ganking: false,
        trigger: Trigger::OtherFriendlyDeath,
        award: Award::Fixed(1),
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<(Option<PlaySpec>, Effect)>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.source
        || slot.metadata != pin.metadata()
        || slot.instructions != pin.instructions()
        || !pin.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "ability.direct_experience",
            "the frozen experience declaration, source or effective gameplay data changed",
        ));
    }
    Ok(Some((
        pin.accelerate.map(accelerate::play_spec),
        pin.effect(),
    )))
}

impl Pin {
    fn keywords(&self) -> Vec<&'static str> {
        let mut keywords = Vec::new();
        if self.accelerate.is_some() {
            keywords.push("Accelerate");
        }
        if self.ganking {
            keywords.push("Ganking");
        }
        keywords
    }

    fn metadata(&self) -> Value {
        let mut metadata = json!({
            "domains":[self.domain], "energy":self.energy, "hidden":false, "keywords":self.keywords(),
            "kind":"unit", "might":self.might, "power":self.power, "timing":"normal"
        });
        if let Some(digest) = self.permanent {
            metadata["compiler"] = json!("experience_composition");
            metadata["permanent_schema_version"] = json!(1);
            metadata["permanent_runtime_version"] = json!(6);
            metadata["permanent_sha256"] = json!(digest);
            metadata["accelerate"] = json!(self.accelerate.is_some());
            metadata["hunt"] = json!(false);
            metadata["level"] = json!(false);
        } else {
            metadata["compiler"] = json!("reviewed_effects");
            metadata["permanent_runtime_version"] = json!(26);
            metadata["reviewed_effect_introduced"] = json!(51);
            metadata["reviewed_effect_requirements"] = json!([]);
        }
        metadata
    }

    fn instructions(&self) -> Vec<Value> {
        let mut tape = Vec::new();
        if self.accelerate.is_some() {
            tape.push(json!({"op":"CallRule", "args":{"rule":"riftbound.apply_paid_accelerate"}}));
        }
        if self.ganking {
            tape.push(json!({"op":"RegisterInterceptor", "args":{
                "condition":{"target":"source"}, "event":"riftbound.keyword_query",
                "modify":{"add_keywords":[{"name":"Ganking"}]}, "source":"source"
            }}));
        }
        tape.push(json!({"op":"RegisterAbility", "args":{
            "kind":"triggered", "event":self.trigger.legacy(),
            "then":[{"op":"CallRule", "args":self.award.legacy()}]
        }}));
        tape
    }

    fn matches_gameplay(&self, gameplay: &Value) -> bool {
        let power = if self.power == 0 {
            Value::Null
        } else {
            json!(self.power)
        };
        let keywords = self.keywords().into_iter().map(|name| json!({
            "name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":name == "Ganking",
            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
        })).collect::<Vec<_>>();
        let keyword_match = if keywords.is_empty() {
            gameplay
                .get("keywords")
                .is_none_or(|value| value == &json!([]))
        } else {
            gameplay["keywords"] == json!(keywords)
        };
        gameplay["card_types"] == json!(["unit"])
            && gameplay["domains"] == json!([self.domain])
            && gameplay["cost"] == json!({"energy":self.energy, "power":power})
            && gameplay["stats"] == json!({"might":self.might, "might_bonus":null})
            && gameplay["effect_constraints"] == json!({})
            && gameplay["token_card_ids"] == json!(["riftbound:xp-tracker"])
            && keyword_match
    }

    fn effect(&self) -> Effect {
        Effect::Triggered {
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            id: "rules-0".into(),
            active_zones: vec!["base".into(), "battlefield".into()],
            event: Box::new(self.trigger.event()),
            capture: TriggerCapture::Current,
            keyword: None,
            optional: false,
            chooser: None,
            targets: Vec::new(),
            condition: None,
            usage_limit: None,
            body: self.award.body(),
        }
    }
}

impl Trigger {
    fn legacy(self) -> Value {
        match self {
            Self::Enter => json!({"kind":"play_card", "object":"source"}),
            Self::Move {
                to_battlefield: true,
            } => {
                json!({"kind":"move", "unit":"source", "destination_kind":"battlefield"})
            }
            Self::Move {
                to_battlefield: false,
            } => json!({"kind":"move", "unit":"source"}),
            Self::OtherFriendlyDeath => json!({"kind":"unit_dies", "unit":"other", "death_watch":{
                "controller":"actor", "frequency":"each", "scope":"board"
            }}),
        }
    }

    fn event(self) -> EventFilter {
        let source = FilterExpr::Entity {
            entity: EntityExpr::SelfEntity {},
        };
        let (event, subject, to, condition) = match self {
            Self::Enter => ("play_card", source, None, None),
            Self::Move { to_battlefield } => (
                "move",
                source,
                to_battlefield.then(|| ZoneExpr::ZoneKind {
                    zone: "battlefield".into(),
                }),
                None,
            ),
            // Match each committed death against its own last-known Board
            // state. Capture the observer from the post-batch world so an
            // observer that died in this batch does not qualify.
            Self::OtherFriendlyDeath => (
                "unit_dies",
                FilterExpr::All {
                    filters: vec![
                        board(),
                        unit(),
                        friendly(),
                        FilterExpr::Not {
                            filter: Box::new(source),
                        },
                    ],
                },
                None,
                Some(BoolExpr::Matches {
                    entity: EntityExpr::SelfEntity {},
                    filter: Box::new(unit()),
                }),
            ),
        };
        EventFilter {
            event: event.into(),
            player: None,
            subject: Some(subject),
            from: None,
            to,
            condition,
            require_last_timing: false,
            completed_play: None,
        }
    }
}

impl Award {
    fn legacy(self) -> Value {
        const RULE: &str = "riftbound.gain_experience";
        match self {
            Self::Fixed(count) => json!({"rule":RULE, "count":count, "player":"actor"}),
            Self::PerFriendlyUnit => {
                json!({"rule":RULE, "count":1, "per_friendly_unit":true, "player":"actor"})
            }
        }
    }

    fn body(self) -> Vec<Instruction> {
        if let Self::Fixed(value) = self {
            return vec![gain(IntExpr::Constant { value })];
        }
        let count = IntExpr::Register {
            name: "friendly_unit_count".into(),
        };
        vec![
            Instruction::Bind {
                bind: "friendly_unit_count".into(),
                value: Operand::Int {
                    value: IntExpr::Count {
                        entities: EntitySetExpr::Matching {
                            filter: Box::new(FilterExpr::All {
                                filters: vec![board(), unit(), friendly()],
                            }),
                        },
                    },
                },
            },
            Instruction::Branch {
                condition: Box::new(BoolExpr::Compare {
                    comparison: Comparison::Greater {},
                    left: count.clone(),
                    right: IntExpr::Constant { value: 0 },
                }),
                then: vec![gain(count)],
                otherwise: Vec::new(),
            },
        ]
    }
}

fn gain(count: IntExpr) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::AddResource {
            player: PlayerExpr::Actor {},
            resource: "experience".into(),
            count,
        }),
        bind: None,
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: ["base", "battlefield"]
            .into_iter()
            .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
            .collect(),
    }
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::{
        ir::{
            CardBehaviorIR,
            validation::{parse_schema_dict, validate_card_with_dictionary},
        },
        pack_compiler::SlotInspector,
    };

    fn fixture(pin: &Pin) -> (LegacySlot, Value) {
        let instructions = pin.instructions();
        let program = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(program, pin.program, "{}", pin.card);
        let slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: pin.source.into(),
            metadata: pin.metadata(),
            instructions,
            program_sha256: Some(program),
        };
        let keywords = pin.keywords().into_iter().map(|name| json!({
            "name": name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":name == "Ganking",
            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
        })).collect::<Vec<_>>();
        let gameplay = json!({"card_types":["unit"], "domains":[pin.domain],
            "cost":{"energy":pin.energy,"power":(pin.power != 0).then_some(pin.power)},
            "stats":{"might":pin.might,"might_bonus":null}, "effect_constraints":{},
            "keywords":keywords, "token_card_ids":["riftbound:xp-tracker"]});
        (slot, gameplay)
    }

    #[test]
    fn five_frozen_experience_programs_validate_with_the_schema_dictionary() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        for pin in PINS {
            let (slot, gameplay) = fixture(pin);
            let (play, effect) = lower(&slot, &gameplay).unwrap().unwrap();
            assert_eq!(play.is_some(), pin.accelerate.is_some());
            let typed = serde_json::to_value(&effect).unwrap();
            assert_eq!(typed["active_zones"], json!(["base", "battlefield"]));
            match pin.trigger {
                Trigger::Move {
                    to_battlefield: true,
                } => assert_eq!(
                    typed["event"]["to"],
                    json!({"kind":"zone_kind", "zone":"battlefield"})
                ),
                Trigger::Move {
                    to_battlefield: false,
                } => assert!(typed["event"]["to"].is_null()),
                Trigger::OtherFriendlyDeath => {
                    assert!(typed.get("capture").is_none());
                    assert_eq!(typed["event"]["subject"]["filters"][3]["kind"], "not");
                }
                Trigger::Enter => assert_eq!(typed["event"]["event"], "play_card"),
            }
            if matches!(pin.award, Award::PerFriendlyUnit) {
                assert_eq!(typed["body"][0]["value"]["value"]["kind"], "count");
                assert_eq!(typed["body"][1]["op"], "branch");
                assert_eq!(
                    typed["body"][1]["then"][0]["intent"]["count"]["kind"],
                    "register"
                );
            }
            let card = CardBehaviorIR {
                card: pin.card.into(),
                play,
                static_abilities: Vec::new(),
                replacements: Vec::new(),
                effects: vec![effect],
                subroutines: Vec::new(),
            };
            dict.cards.insert(pin.card.into());
            validate_card_with_dictionary(&dict, &card).unwrap();
            let declarations = SlotInspector::new(&dict)
                .unwrap()
                .executable(&card)
                .unwrap();
            assert!(declarations.contains_key("effect:rules-0"));
            assert_eq!(declarations.contains_key("play"), pin.accelerate.is_some());
        }
    }

    #[test]
    fn changing_the_death_batch_frequency_or_a_printed_keyword_is_rejected() {
        let (mut slot, gameplay) = fixture(&PINS[4]);
        slot.instructions[0]["args"]["event"]["death_watch"]["frequency"] = json!("once_per_turn");
        assert!(lower(&slot, &gameplay).is_err());
        let (slot, mut gameplay) = fixture(&PINS[3]);
        gameplay["keywords"][1]["is_card_modifier"] = json!(false);
        assert!(lower(&slot, &gameplay).is_err());
    }
}
