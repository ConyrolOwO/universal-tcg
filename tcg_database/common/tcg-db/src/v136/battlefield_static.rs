//! Signed V136 battlefield modifiers applied to units at their installed site.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Modifier, StatOperation, StaticAbility},
    expr::{EntityExpr, FilterExpr, IntExpr, ZoneExpr},
};

use super::{Unsupported, source::LegacySlot};

const CONTINUOUS: &str = "riftbound.continuous_query";

#[derive(Clone, Copy)]
enum Aura {
    UnitsMight,
    ChampionMight,
    TankMight,
    UnitsGanking,
    TemporaryShield,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    text: &'static str,
    aura: Aura,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:trifarian-war-camp",
        revision: "f61d47240c2eee7d52d49eeade9a82eb301892362695dd828383907445717db7",
        program: "e3f2a2e8510bb3a23decd81d178d4de08376692123205bfc611ba53ac77dbb2a",
        text: "Units here have +1 :rb_might:. _(This includes attackers.)_",
        aura: Aura::UnitsMight,
    },
    Pin {
        card: "riftbound:packed-amphitheater",
        revision: "982a6429b597067390c67c4e72b86b3fd1bee50965701d852243115f702394dc",
        program: "04e9be2f103dbc3ceb309b1b2559020ea5de0ce09007c9a9408566705bb2fc24",
        text: "Champion units here have +1 :rb_might:.",
        aura: Aura::ChampionMight,
    },
    Pin {
        card: "riftbound:kinkou-temple",
        revision: "54ff34a8a3a0e6fcaf043c0f26e463b9ef354dffc1f4063a89ae328e60a44a96",
        program: "3dfa24149bd4159891e35fe8059f3ccd752f07b4ffd8be51eb4d840b560144a6",
        text: "Units here with [Tank] have +1 :rb_might:.",
        aura: Aura::TankMight,
    },
    Pin {
        card: "riftbound:windswept-hillock",
        revision: "1daa9c03682c12d5523e0d7a39bc368aacf1a9a7bdfba4b8906de0783a7e26db",
        program: "6ca9a60dc9f5190aee865b70274dcef2d034cf6324a96b2c4f8710ef3898111f",
        text: "Units here have [Ganking]. _(They can move from battlefield to battlefield.)_",
        aura: Aura::UnitsGanking,
    },
    Pin {
        card: "riftbound:black-flame-altar",
        revision: "2f0f6041dd42e8132b00d36a21d7b1f0e58854f0267426fbe5dd56d3e2177743",
        program: "ef869b9a64e09a7c7294f08c05006a03a13e91e59c630c2f014456d3f453152c",
        text: "Units here with [Temporary] have [Shield]. _(+1 :rb_might: while they’re defenders.)_",
        aura: Aura::TemporaryShield,
    },
];

impl Aura {
    // The catalog stored keywords mentioned in the clause in text order.
    fn mentions(self) -> &'static [&'static str] {
        match self {
            Self::UnitsMight | Self::ChampionMight => &[],
            Self::TankMight => &["Tank"],
            Self::UnitsGanking => &["Ganking"],
            Self::TemporaryShield => &["Temporary", "Shield"],
        }
    }

    fn source(self) -> (Value, [Value; 1]) {
        if matches!(self, Self::UnitsMight) {
            return (
                json!({"compiler":"phase1","domains":["colorless"],"energy":0,"hidden":false,
                    "keywords":[],"kind":"battlefield","permanent_runtime_version":1,
                    "power":0,"timing":"normal"}),
                [
                    json!({"op":"RegisterInterceptor","args":{"event":"riftbound.might_query",
                        "source":"source","condition":{"target_location":"source","target_type":"unit"},
                        "modify":{"add_might":1}
                    }}),
                ],
            );
        }

        let mut target = json!({"location":"source","relation":"any"});
        let effect = match self {
            Self::UnitsMight => json!({"might":1}),
            Self::ChampionMight => {
                target["champion"] = json!(true);
                json!({"might":1})
            }
            Self::TankMight => {
                target["keyword"] = json!("Tank");
                json!({"might":1})
            }
            Self::UnitsGanking => json!({"keyword":{"name":"Ganking"}}),
            Self::TemporaryShield => {
                target["keyword"] = json!("Temporary");
                json!({"keyword":{"name":"Shield","value":1}})
            }
        };
        let mut keywords = self.mentions().to_vec();
        keywords.sort_unstable();
        (
            json!({"compiler":"continuous","domains":["colorless"],"energy":0,"hidden":false,
                "keywords":keywords,"kind":"battlefield","might":null,"permanent_runtime_version":11,
                "power":0,"timing":"normal"}),
            [json!({"op":"RegisterInterceptor","args":{
                "event":CONTINUOUS,"rule":CONTINUOUS,"source":"source",
                "parameters":{"spec":{"effect":effect,"source_kind":"battlefield","target":target}}
            }})],
        )
    }

    fn effective_gameplay(self) -> Value {
        let mut payload = json!({
            "cost":{"energy":null,"power":null},"stats":{"might":null,"might_bonus":null},
            "card_types":["battlefield"],"domains":["colorless"],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]
        });
        if !self.mentions().is_empty() {
            payload["keywords"] = Value::Array(
                self.mentions()
                    .iter()
                    .map(|name| {
                        json!({"name":name,"source_listed":true,"is_cost_keyword":false,
                            "is_card_modifier":true,"occurrences":[{"slot":"rules","argument":"","parameters":null}]})
                    })
                    .collect(),
            );
        }
        payload
    }

    fn lower(self) -> StaticAbility {
        let mut filters = vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::InZone {
                zone: ZoneExpr::Associated {
                    relation: "site".into(),
                    entity: EntityExpr::SelfEntity {},
                },
            },
        ];
        let extra = match self {
            Self::ChampionMight => Some(FilterExpr::Trait {
                trait_name: "champion".into(),
            }),
            Self::TankMight => Some(FilterExpr::Keyword {
                keyword: "Tank".into(),
            }),
            Self::TemporaryShield => Some(FilterExpr::Keyword {
                keyword: "Temporary".into(),
            }),
            Self::UnitsMight | Self::UnitsGanking => None,
        };
        filters.extend(extra);
        let (layer, modifier) = match self {
            Self::UnitsGanking => (
                "keywords",
                Modifier::AddKeyword {
                    keyword: "Ganking".into(),
                    argument: None,
                },
            ),
            Self::TemporaryShield => (
                "keywords",
                Modifier::AddKeyword {
                    keyword: "Shield".into(),
                    argument: Some(IntExpr::Constant { value: 1 }),
                },
            ),
            Self::UnitsMight | Self::ChampionMight | Self::TankMight => (
                "add_might",
                Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: IntExpr::Constant { value: 1 },
                },
            ),
        };
        StaticAbility {
            id: "rules-0".into(),
            active_zones: vec!["battlefields".into()],
            filter: FilterExpr::All { filters },
            condition: None,
            layer: layer.into(),
            modifiers: vec![modifier],
        }
    }
}

fn verified_aura(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Aura>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules" {
        return Ok(None);
    }
    let (metadata, instructions) = pin.aura.source();
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.text
        || slot.metadata != metadata
        || slot.instructions != instructions
    {
        return Err(Unsupported::new(
            "battlefield_static.signed_slot",
            "the full source identity, interceptor or site target differs from the verified slot",
        ));
    }
    if *gameplay != pin.aura.effective_gameplay() {
        return Err(Unsupported::new(
            "battlefield_static.effective_gameplay",
            "the effective battlefield profile or clause keyword mentions differ from the verified slot",
        ));
    }
    Ok(Some(pin.aura))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<StaticAbility>, Unsupported> {
    Ok(verified_aura(slot, gameplay)?.map(Aura::lower))
}

/// The names consumed by a verified Battlefield clause may be omitted from its intrinsic mask.
pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified_aura(slot, gameplay) {
        Ok(Some(aura)) => aura.mentions(),
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use crate::ir::{
        CardBehaviorIR,
        validation::{parse_schema_dict, validate_card_ir},
    };

    use super::*;

    fn frozen(pin: &Pin) -> (LegacySlot, Value) {
        let (metadata, instructions) = pin.aura.source();
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, pin.program);
        (
            LegacySlot {
                card_id: pin.card.into(),
                revision_id: pin.revision.into(),
                instructions: instructions.into(),
                metadata,
                program_sha256: Some(digest),
                slot: "rules".into(),
                source_text: pin.text.into(),
                status: "executable".into(),
            },
            pin.aura.effective_gameplay(),
        )
    }

    #[test]
    fn five_frozen_slots_only_affect_units_at_the_installed_site() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.extend(PINS.iter().map(|pin| pin.card.into()));
        for pin in PINS {
            let (slot, gameplay) = frozen(pin);
            let aura = lower(&slot, &gameplay).unwrap().unwrap();
            let card = CardBehaviorIR {
                card: pin.card.into(),
                play: None,
                static_abilities: vec![aura],
                replacements: Vec::new(),
                effects: Vec::new(),
                subroutines: Vec::new(),
            };
            validate_card_ir(&dict, &card).unwrap();
            let aura = serde_json::to_value(&card.static_abilities[0]).unwrap();
            assert_eq!(aura["active_zones"], json!(["battlefields"]));
            let filters = aura["filter"]["filters"].as_array().unwrap();
            assert_eq!(filters[0], json!({"kind":"card_type","card_type":"unit"}));
            assert_eq!(
                filters[1],
                json!({"kind":"in_zone","zone":{
                    "kind":"associated","relation":"site","entity":{"kind":"self"}
                }})
            );
            let effect = &aura["modifiers"][0];
            match pin.aura {
                Aura::UnitsMight => assert_eq!(filters.len(), 2),
                Aura::ChampionMight => {
                    assert_eq!(filters[2], json!({"kind":"trait","trait_name":"champion"}));
                }
                Aura::TankMight => {
                    assert_eq!(filters[2], json!({"kind":"keyword","keyword":"Tank"}));
                }
                Aura::UnitsGanking => {
                    assert_eq!(filters.len(), 2);
                    assert_eq!(
                        effect,
                        &json!({"kind":"add_keyword","keyword":"Ganking","argument":null})
                    );
                }
                Aura::TemporaryShield => {
                    assert_eq!(filters[2], json!({"kind":"keyword","keyword":"Temporary"}));
                    assert_eq!(
                        effect,
                        &json!({"kind":"add_keyword","keyword":"Shield",
                        "argument":{"kind":"constant","value":1}})
                    );
                }
            }
            if matches!(
                pin.aura,
                Aura::UnitsMight | Aura::ChampionMight | Aura::TankMight
            ) {
                assert_eq!(
                    effect,
                    &json!({"kind":"stat","stat":"might","operation":{"kind":"add"},
                    "amount":{"kind":"constant","value":1}})
                );
            }
            assert_eq!(verified_mentions(&slot, &gameplay), pin.aura.mentions());
        }
    }

    #[test]
    fn unsupported_keyword_projection_or_target_scope_has_no_intrinsic_approval() {
        let (mut slot, gameplay) = frozen(&PINS[4]);
        slot.instructions[0]["args"]["parameters"]["spec"]["target"]["relation"] =
            json!("friendly");
        assert_eq!(
            lower(&slot, &gameplay).unwrap_err().mechanism,
            "battlefield_static.signed_slot"
        );
        assert!(verified_mentions(&slot, &gameplay).is_empty());

        let (mut slot, mut gameplay) = frozen(&PINS[2]);
        gameplay["keywords"][0]["occurrences"][0]["argument"] = json!("2");
        assert_eq!(
            lower(&slot, &gameplay).unwrap_err().mechanism,
            "battlefield_static.effective_gameplay"
        );
        assert!(verified_mentions(&slot, &gameplay).is_empty());

        slot.slot = "effect".into();
        assert!(lower(&slot, &gameplay).unwrap().is_none());
    }
}
