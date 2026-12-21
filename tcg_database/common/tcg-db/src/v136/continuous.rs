//! Exact V136 continuous registrations backed by the effective card revision.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{Modifier, StatOperation, StaticAbility},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
};

use super::{Unsupported, source::LegacySlot};

const RULE: &str = "riftbound.continuous_query";

#[derive(Clone, Copy)]
enum Ability {
    RuneMight,
    NearbyUnitMight,
    NearbyUnitOrGearMight,
    NearbyAssault,
    GearDeflect,
    GearCountAssault,
    TemporaryCountMight,
}

struct Card {
    id: &'static str,
    text: &'static str,
    domain: &'static str,
    energy: i32,
    power: i32,
    might: i32,
    ability: Ability,
}

const CARDS: [Card; 7] = [
    Card {
        id: "riftbound:master-yi-meditative",
        text: "While you have 8+ runes, I have +4 :rb_might:.",
        domain: "calm",
        energy: 5,
        power: 1,
        might: 4,
        ability: Ability::RuneMight,
    },
    Card {
        id: "riftbound:trusty-ramhound",
        text: "While you have another unit here, I have +1 :rb_might:.",
        domain: "order",
        energy: 2,
        power: 0,
        might: 2,
        ability: Ability::NearbyUnitMight,
    },
    Card {
        id: "riftbound:steadfast-outrider",
        text: concat!(
            "[Tank] _(I must be assigned combat damage first.)_\n",
            "While there are 2 or more other friendly units and/or gear at my battlefield, I have +2 :rb_might:."
        ),
        domain: "order",
        energy: 4,
        power: 0,
        might: 3,
        ability: Ability::NearbyUnitOrGearMight,
    },
    Card {
        id: "riftbound:captain-farron",
        text: "Other friendly units here have [Assault]. _(+1 :rb_might: while they’re attackers.)_",
        domain: "fury",
        energy: 4,
        power: 1,
        might: 5,
        ability: Ability::NearbyAssault,
    },
    Card {
        id: "riftbound:watchful-curator",
        text: "Your gear have [Deflect]. _(Opponents must pay :rb_rune_rainbow: to choose each with a spell or ability.)_",
        domain: "calm",
        energy: 3,
        power: 1,
        might: 4,
        ability: Ability::GearDeflect,
    },
    Card {
        id: "riftbound:repair-specialist",
        text: "I have [Assault] equal to the number of gear you control. _(+1 :rb_might: while I’m an attacker for each instance of Assault.)_",
        domain: "body",
        energy: 3,
        power: 0,
        might: 3,
        ability: Ability::GearCountAssault,
    },
    Card {
        id: "riftbound:petal-pixie",
        text: "I have +1 :rb_might: for each of your units with [Temporary] at my battlefield.",
        domain: "mind",
        energy: 2,
        power: 0,
        might: 2,
        ability: Ability::TemporaryCountMight,
    },
];

pub(super) fn lower_continuous(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Vec<StaticAbility>>, Unsupported> {
    let Some(card) = CARDS.iter().find(|card| card.id == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules" {
        return Ok(None);
    }
    if slot.status != "executable"
        || slot.source_text != card.text
        || slot.metadata != card.metadata(&slot.revision_id)
        || slot.instructions != card.instructions()
        || !card.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            RULE,
            "the frozen continuous declaration, source or effective card data changed",
        ));
    }
    // The independent Tank registration is the same printed intrinsic carried
    // by the effective card's keyword mask. The aura is the only new declaration.
    Ok(Some(vec![card.ability.lower()]))
}

impl Card {
    fn metadata(&self, revision_id: &str) -> Value {
        let mut metadata = json!({
            "domains":[self.domain], "energy":self.energy, "hidden":false, "keywords":self.ability.keyword(),
            "kind":"unit", "might":self.might, "power":self.power, "timing":"normal"
        });
        match self.ability {
            Ability::NearbyAssault => {
                let source_sha256 = format!("{:x}", Sha256::digest(self.text.as_bytes()));
                metadata["compiler"] = json!("shared_declaration");
                metadata["shared_declaration_version"] = json!(2);
                metadata["shared_declaration"] = json!({
                    "card_id":self.id,
                    "clauses":[{
                        "start":0,
                        "end":self.text.chars().count(),
                        "abilities":[{
                            "continuous":{
                                "keyword":{"name":"Assault", "value":1},
                                "target":{"location":"source", "relation":"other_friendly"}
                            }
                        }]
                    }],
                    "introduced":70, "revision_id":revision_id, "slot":"rules", "source_sha256":source_sha256
                });
            }
            Ability::GearDeflect | Ability::GearCountAssault => {
                metadata["live_board_runtime_version"] = json!(1);
            }
            _ => {
                metadata["compiler"] = json!("continuous");
                metadata["permanent_runtime_version"] = json!(11);
            }
        }
        metadata
    }

    fn instructions(&self) -> Vec<Value> {
        let mut instructions = Vec::new();
        if matches!(self.ability, Ability::NearbyUnitOrGearMight) {
            instructions.push(json!({"op":"RegisterInterceptor", "args":{
                "event":"riftbound.keyword_query", "source":"source", "condition":{"target":"source"},
                "modify":{"add_keywords":[{"name":"Tank"}]}
            }}));
        }
        instructions.push(json!({"op":"RegisterInterceptor", "args":{
            "event":RULE, "rule":RULE, "source":"source", "parameters":{"spec":self.ability.legacy_spec()}
        }}));
        instructions
    }

    fn matches_gameplay(&self, gameplay: &Value) -> bool {
        let power = if self.power == 0 {
            Value::Null
        } else {
            json!(self.power)
        };
        let expected_keywords: Vec<_> = self.ability.keyword().into_iter().map(|keyword| json!({
            "name":keyword, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":true,
            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
        })).collect();
        let keywords_match = if expected_keywords.is_empty() {
            gameplay
                .get("keywords")
                .is_none_or(|value| value == &json!([]))
        } else {
            gameplay["keywords"] == json!(expected_keywords)
        };
        gameplay["card_types"] == json!(["unit"])
            && gameplay["domains"] == json!([self.domain])
            && gameplay["stats"]["might"] == self.might
            && gameplay["cost"] == json!({"energy":self.energy, "power":power})
            && keywords_match
    }
}

impl Ability {
    fn keyword(self) -> Vec<&'static str> {
        match self {
            Self::NearbyUnitOrGearMight => vec!["Tank"],
            Self::NearbyAssault | Self::GearCountAssault => vec!["Assault"],
            Self::GearDeflect => vec!["Deflect"],
            Self::TemporaryCountMight => vec!["Temporary"],
            Self::RuneMight | Self::NearbyUnitMight => Vec::new(),
        }
    }

    fn legacy_spec(self) -> Value {
        let mut spec =
            json!({"source_kind":"unit", "target":{"location":"board", "relation":"self"}});
        let condition = |metric: &str, count: i32| json!({"comparison":"gte", "count":count, "metric":metric, "subject":"source"});
        match self {
            Self::RuneMight => {
                spec["condition"] = condition("controlled_rune_count", 8);
                spec["effect"] = json!({"might":4});
            }
            Self::NearbyUnitMight => {
                spec["condition"] = condition("other_friendly_units_here", 1);
                spec["effect"] = json!({"might":1});
            }
            Self::NearbyUnitOrGearMight => {
                spec["target"]["location"] = json!("source_battlefield");
                spec["condition"] = condition("other_friendly_units_or_gear_here", 2);
                spec["effect"] = json!({"might":2});
            }
            Self::NearbyAssault => {
                spec["target"] = json!({"location":"source", "relation":"other_friendly"});
                spec["effect"] = json!({"keyword":{"name":"Assault", "value":1}});
            }
            Self::GearDeflect => {
                spec["target"] =
                    json!({"location":"board", "object_kind":"gear", "relation":"friendly"});
                spec["effect"] = json!({"keyword":{"name":"Deflect", "value":1}});
            }
            Self::GearCountAssault => {
                spec["effect"] =
                    json!({"keyword_per_count":{"metric":"controlled_gear", "name":"Assault"}});
            }
            Self::TemporaryCountMight => {
                spec["effect"] = json!({"might_per_match":{"delta":1, "selector":{
                    "keyword":"Temporary", "location":"source_battlefield", "relation":"friendly"
                }}});
            }
        }
        spec
    }

    fn lower(self) -> StaticAbility {
        let mut active_zones = vec!["base".to_owned(), "battlefield".to_owned()];
        let mut filter = FilterExpr::All {
            filters: vec![card_type("unit"), its_source()],
        };
        let mut condition = None;
        let modifier = match self {
            Self::RuneMight => {
                condition = Some(at_least(
                    count(vec![zone_kind("runes"), card_type("rune"), friendly()]),
                    8,
                ));
                might(constant(4))
            }
            Self::NearbyUnitMight => {
                condition = Some(at_least(
                    count(vec![here(), friendly(), another(), card_type("unit")]),
                    1,
                ));
                might(constant(1))
            }
            Self::NearbyUnitOrGearMight => {
                active_zones = vec!["battlefield".into()];
                condition = Some(at_least(
                    count(vec![
                        here(),
                        friendly(),
                        another(),
                        FilterExpr::AnyOf {
                            filters: vec![card_type("unit"), card_type("gear")],
                        },
                    ]),
                    2,
                ));
                might(constant(2))
            }
            Self::NearbyAssault => {
                filter = FilterExpr::All {
                    filters: vec![here(), friendly(), another(), card_type("unit")],
                };
                condition = Some(source_is_unit());
                keyword("Assault", constant(1))
            }
            Self::GearDeflect => {
                filter = FilterExpr::All {
                    filters: friendly_board_gear(),
                };
                condition = Some(source_is_unit());
                keyword("Deflect", constant(1))
            }
            Self::GearCountAssault => keyword("Assault", count(friendly_board_gear())),
            Self::TemporaryCountMight => {
                active_zones = vec!["battlefield".into()];
                might(count(vec![
                    here(),
                    friendly(),
                    card_type("unit"),
                    FilterExpr::Keyword {
                        keyword: "Temporary".into(),
                    },
                ]))
            }
        };
        let layer = if matches!(modifier, Modifier::AddKeyword { .. }) {
            "keywords"
        } else {
            "add_might"
        };
        StaticAbility {
            id: "rules-continuous".into(),
            active_zones,
            filter,
            condition,
            layer: layer.into(),
            modifiers: vec![modifier],
        }
    }
}

fn its_source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn another() -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(its_source()),
    }
}

fn source_is_unit() -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(card_type("unit")),
    }
}

fn here() -> FilterExpr {
    FilterExpr::InZone {
        zone: ZoneExpr::EntityZone {
            entity: EntityExpr::SelfEntity {},
        },
    }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn friendly_board_gear() -> Vec<FilterExpr> {
    vec![
        friendly(),
        card_type("gear"),
        FilterExpr::AnyOf {
            filters: vec![zone_kind("base"), zone_kind("battlefield")],
        },
    ]
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn card_type(kind: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: kind.into(),
    }
}

fn count(filters: Vec<FilterExpr>) -> IntExpr {
    IntExpr::Count {
        entities: EntitySetExpr::Matching {
            filter: Box::new(FilterExpr::All { filters }),
        },
    }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn at_least(value: IntExpr, threshold: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: value,
        right: constant(threshold),
    }
}

fn might(amount: IntExpr) -> Modifier {
    Modifier::Stat {
        stat: "might".into(),
        operation: StatOperation::Add {},
        amount,
    }
}

fn keyword(name: &str, amount: IntExpr) -> Modifier {
    Modifier::AddKeyword {
        keyword: name.into(),
        argument: Some(amount),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(card: &Card) -> (LegacySlot, Value) {
        let revision = "81503591098aa2d0800bf2fb22d827fb6ca1b33007d14a1d5ea8d12a274870bc";
        let slot = LegacySlot {
            card_id: card.id.into(),
            revision_id: revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: card.text.into(),
            instructions: card.instructions(),
            metadata: card.metadata(revision),
            program_sha256: None,
        };
        let mut gameplay = json!({
            "card_types":["unit"], "domains":[card.domain], "stats":{"might":card.might},
            "cost":{"energy":card.energy, "power":(card.power != 0).then_some(card.power)}
        });
        if let [keyword] = card.ability.keyword().as_slice() {
            gameplay["keywords"] = json!([{
                "name":keyword, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":true,
                "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
            }]);
        }
        (slot, gameplay)
    }

    #[test]
    fn materializes_all_frozen_auras_with_their_signed_scopes() {
        for pin in &CARDS {
            let (slot, gameplay) = fixture(pin);
            let abilities = lower_continuous(&slot, &gameplay).unwrap().unwrap();
            let [ability] = abilities.as_slice() else {
                panic!("expected only one static declaration for {}", pin.id)
            };
            let typed = serde_json::to_value(ability).unwrap();
            match pin.ability {
                Ability::RuneMight => {
                    assert_eq!(typed["condition"]["right"]["value"], 8);
                    assert_eq!(
                        typed["condition"]["left"]["entities"]["filter"]["filters"],
                        json!([
                            {"kind":"zone_kind", "zone":"runes"}, {"kind":"card_type", "card_type":"rune"},
                            {"kind":"controlled_by", "player":{"kind":"actor"}}
                        ])
                    );
                }
                Ability::NearbyUnitMight => assert_eq!(typed["condition"]["right"]["value"], 1),
                Ability::NearbyUnitOrGearMight => {
                    assert_eq!(typed["active_zones"], json!(["battlefield"]));
                    assert_eq!(typed["condition"]["right"]["value"], 2);
                    assert_eq!(
                        typed["condition"]["left"]["entities"]["filter"]["filters"][3]["filters"]
                            [1]["card_type"],
                        "gear"
                    );
                    assert_eq!(typed["modifiers"][0]["kind"], "stat");
                }
                Ability::NearbyAssault => {
                    assert_eq!(slot.metadata["shared_declaration"]["clauses"][0]["end"], 84);
                    assert_eq!(
                        slot.metadata["shared_declaration"]["source_sha256"],
                        "6f96cdd536236e3eb7713a5ae41530d8187d4ff3b0c6fe52e0dddb08f9060219"
                    );
                    assert_eq!(typed["filter"]["filters"][2]["kind"], "not");
                    assert_eq!(
                        typed["modifiers"][0],
                        json!({
                            "kind":"add_keyword", "keyword":"Assault", "argument":{"kind":"constant", "value":1}
                        })
                    );
                }
                Ability::GearDeflect => {
                    assert_eq!(typed["filter"]["filters"][1]["card_type"], "gear");
                    assert_eq!(typed["modifiers"][0]["keyword"], "Deflect");
                }
                Ability::GearCountAssault => {
                    assert!(typed["condition"].is_null());
                    assert_eq!(typed["modifiers"][0]["argument"]["kind"], "count");
                    assert_eq!(typed["modifiers"][0]["keyword"], "Assault");
                }
                Ability::TemporaryCountMight => {
                    assert_eq!(typed["active_zones"], json!(["battlefield"]));
                    assert_eq!(
                        typed["modifiers"][0]["amount"]["entities"]["filter"]["filters"][3],
                        json!({"kind":"keyword", "keyword":"Temporary"})
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_additional_registrations_changed_keywords_and_revised_source() {
        let (mut slot, mut gameplay) = fixture(&CARDS[2]);
        let tank = slot.instructions.remove(0);
        assert!(lower_continuous(&slot, &gameplay).is_err());
        slot.instructions.insert(0, tank);
        gameplay["keywords"][0]["occurrences"][0]["argument"] = json!("unexpected");
        assert!(lower_continuous(&slot, &gameplay).is_err());

        let (mut slot, gameplay) = fixture(&CARDS[3]);
        slot.metadata["shared_declaration"]["clauses"][0]["end"] = json!(85);
        assert!(lower_continuous(&slot, &gameplay).is_err());
        slot.card_id = "riftbound:other-aura".into();
        assert!(lower_continuous(&slot, &gameplay).unwrap().is_none());

        let (mut slot, gameplay) = fixture(&CARDS[0]);
        slot.source_text.push(' ');
        assert!(lower_continuous(&slot, &gameplay).is_err());
    }
}
