//! Equipment with signed resource-only Equip and fully understood host modifiers.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{Modifier, StaticAbility},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
};

use super::{
    LegacySlot, LoweredAttachment, Unsupported, attached_effect, attached_might, equip_activation,
    kind,
};

#[derive(Clone, Copy)]
enum Property {
    Mech,
    OneOtherFriendlyUnit,
}

struct EffectSlot {
    text: &'static str,
    sha256: &'static str,
    property: Property,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    rules_sha256: &'static str,
    attachment_sha256: &'static str,
    domain: &'static str,
    energy: u32,
    might: i32,
    effect: Option<EffectSlot>,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:b-f-sword",
        revision: "ef34020e80e9548e1b58a5c86843075004eae22ba77310ccc67487ff4d8c4579",
        rules_sha256: "f24042e9dfe693ad2aa921ad29a7ce6332e76863c4a27b798e206a6a7a48e151",
        attachment_sha256: "9732b2f12310acb365a70ecda32cca05829f93d7034da8a68a0986e008d1497d",
        domain: "order",
        energy: 4,
        might: 3,
        effect: None,
    },
    Pin {
        card: "riftbound:doran-s-blade",
        revision: "1bb959759cea0e45b0c7c012e718e2a1ceab54a06cb89f8e48364fb982740909",
        rules_sha256: "58f7b2f4b6b438b792fc93b6c382d149f634dd0f294dd047d4bbf5c3841f76e0",
        attachment_sha256: "c5de8540b9287bb42375ce0778ef722f4331b59d548f7cf332a273e03ae68ec0",
        domain: "body",
        energy: 2,
        might: 2,
        effect: None,
    },
    Pin {
        card: "riftbound:experimental-hexplate",
        revision: "0d7d138c39d5cdda136988089c8356864b6e3920a6a8b05a6d58e292c29f90d3",
        rules_sha256: "d07fbebbe573e07a34bcc2a3b955e404d555f7c727f1c2075be84813749f0c2b",
        attachment_sha256: "27ed305c25d65f2a1bf07c81bc6818433feac7c14ce678fdf86405e23a18adad",
        domain: "mind",
        energy: 1,
        might: 1,
        effect: Some(EffectSlot {
            text: "I am a Mech.",
            sha256: "9f55e7cd4b17316c06824fcfb2fad06e38bbfbd8ece158f2c4e3d5c9018db3f2",
            property: Property::Mech,
        }),
    },
    Pin {
        card: "riftbound:hand-hammer",
        revision: "091ac897117cf45161303129bf12f4d7b89f7b3b89fb5b24c7c2b4b599dc1510",
        rules_sha256: "578f3486975ceaad47a47334bab30b4c1ea89e36b61a2801142d4a2d3e73b9b6",
        attachment_sha256: "379dee50daa4698466ff5eb7c0a3acb73d0db3563829efdbf9004f66184a60f4",
        domain: "calm",
        energy: 2,
        might: 1,
        effect: Some(EffectSlot {
            text: "I have +2 :rb_might: while I’m at a battlefield with exactly one other unit you control.",
            sha256: "5d32dcda9b3061a2b2322c9707ff6af31beaa3bcbd1d5fee96c6b227805d77b8",
            property: Property::OneOtherFriendlyUnit,
        }),
    },
];

struct ExpectedSlots {
    metadata: Value,
    definition: Value,
    rules: Vec<Value>,
    host: Value,
}

impl Pin {
    fn symbol(&self) -> String {
        format!(":rb_rune_{}:", self.domain)
    }

    fn source_text(&self) -> String {
        let symbol = self.symbol();
        format!("[Equip {symbol}] _({symbol}: Attach this to a unit you control.)_")
    }

    fn expected_slots(&self) -> ExpectedSlots {
        let activation =
            json!({"activation_cost":{(self.domain):1},"attach_on_entry":false,"host_kind":"unit"});
        let properties = match self.effect.as_ref().map(|effect| effect.property) {
            None => json!({}),
            Some(Property::Mech) => json!({"granted_tag":"mech"}),
            Some(Property::OneOtherFriendlyUnit) => {
                json!({"battlefield_single_other_ally_might":2})
            }
        };
        let stat_deltas = json!({"might":self.might});
        let mut definition = activation.clone();
        definition["properties"] = properties.clone();
        definition["stat_deltas"] = stat_deltas.clone();
        let host = json!({"op":"RegisterInterceptor","args":{
            "condition":{"source_attached_to_target":true,"target_kind":"unit"},
            "event":"attachment.host_query","modify":{"properties":properties,"stat_deltas":stat_deltas},
            "source":"source"
        }});

        let mut metadata = json!({
            "attachment_definition":definition,"attachment_effect_slot":self.effect.is_some(),
            "attachment_schema_version":1,"attachment_sha256":self.attachment_sha256,
            "domains":[self.domain],"energy":self.energy,"gear_runtime_version":2,"hidden":false,
            "keywords":["Equip"],"kind":"gear","might_bonus":self.might,"power":0,"timing":"normal"
        });
        let rule_tail = if self.effect.is_some() {
            metadata["attachment_profile_version"] = json!(1);
            json!({"op":"CallProgram","args":{"ref":format!("{}/effect",self.card)}})
        } else {
            metadata["compiler"] = json!("attachment");
            host.clone()
        };
        let rules = vec![
            json!({"op":"RegisterInterceptor","args":{"condition":{"source_attached":false,"target":"source"},
                "event":"attachment.activation_query","modify":activation,"source":"source"}}),
            rule_tail,
        ];
        ExpectedSlots {
            metadata,
            definition,
            rules,
            host,
        }
    }

    fn effective_gameplay(&self) -> Value {
        json!({
            "cost":{"energy":self.energy,"power":null},"stats":{"might":null,"might_bonus":self.might},
            "card_types":["gear"],"domains":[self.domain],"tags":[{"name":"Equipment","category":null}],
            "keywords":[{"name":"Equip","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
                "occurrences":[{"slot":"rules","argument":self.symbol(),
                    "parameters":{"kind":"cost","energy":0,"power_symbols":[self.domain]}}]}],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]
        })
    }
}

impl Property {
    fn lower(self) -> StaticAbility {
        match self {
            Self::Mech => attached_effect(
                "effect-mech".into(),
                "traits",
                Modifier::AddTrait {
                    trait_id: "Mech".into(),
                },
            ),
            Self::OneOtherFriendlyUnit => {
                let mut modifier = attached_might("effect-local-might", 2);
                modifier.condition = Some(BoolExpr::All {
                    conditions: vec![
                        BoolExpr::Matches {
                            entity: EntityExpr::RootCandidate {},
                            filter: Box::new(FilterExpr::ZoneKind {
                                zone: "battlefield".into(),
                            }),
                        },
                        BoolExpr::Compare {
                            comparison: Comparison::Equal {},
                            left: IntExpr::Count {
                                entities: EntitySetExpr::ZoneMembers {
                                    zone: ZoneExpr::EntityZone {
                                        entity: EntityExpr::RootCandidate {},
                                    },
                                    filter: Box::new(FilterExpr::All {
                                        filters: vec![
                                            kind("unit"),
                                            FilterExpr::Not {
                                                filter: Box::new(FilterExpr::Entity {
                                                    entity: EntityExpr::RootCandidate {},
                                                }),
                                            },
                                            FilterExpr::ControlledBy {
                                                player: PlayerExpr::Controller {
                                                    entity: EntityExpr::RootCandidate {},
                                                },
                                            },
                                        ],
                                    }),
                                },
                            },
                            right: IntExpr::Constant { value: 1 },
                        },
                    ],
                });
                modifier
            }
        }
    }
}

pub(super) fn lower(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    let Some(pin) = slots
        .first()
        .and_then(|slot| PINS.iter().find(|pin| pin.card == slot.card_id))
    else {
        return Ok(None);
    };
    let invalid_slot = || {
        Unsupported::new(
            "attachment.signed_resource_equip",
            "the frozen identity, linked slot or complete attachment tape differs from the verified equipment",
        )
    };
    let (rules, effect) = match (slots, &pin.effect) {
        ([rules], None) if rules.slot == "rules" => (*rules, None),
        ([rules, effect], Some(printed)) if rules.slot == "rules" && effect.slot == "effect" => {
            (*rules, Some((*effect, printed)))
        }
        ([effect, rules], Some(printed)) if rules.slot == "rules" && effect.slot == "effect" => {
            (*rules, Some((*effect, printed)))
        }
        _ => return Err(invalid_slot()),
    };
    let expected = pin.expected_slots();
    let digest = format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(&json!({"schema_version":1,"definition":expected.definition}))
                .map_err(|error| Unsupported::new(
                    "attachment.signed_resource_equip",
                    error.to_string()
                ))?
        )
    );
    let same_identity = |slot: &LegacySlot, sha256: &str| {
        slot.card_id == pin.card
            && slot.revision_id == pin.revision
            && slot.status == "executable"
            && slot.program_sha256.as_deref() == Some(sha256)
            && slot.metadata == expected.metadata
    };
    if digest != pin.attachment_sha256
        || !same_identity(rules, pin.rules_sha256)
        || rules.source_text != pin.source_text()
        || rules.instructions != expected.rules
        || effect.is_some_and(|(slot, printed)| {
            !same_identity(slot, printed.sha256)
                || slot.source_text != printed.text
                || slot.instructions != [expected.host]
        })
    {
        return Err(invalid_slot());
    }
    if *gameplay != pin.effective_gameplay() {
        return Err(Unsupported::new(
            "attachment.effective_gameplay",
            "the effective snapshot differs from the equipment's verified domain, play cost, attached Might or Equip entry",
        ));
    }

    let (source_slot, static_abilities) = match pin.effect.as_ref() {
        None => ("rules", vec![attached_might("rules-might", pin.might)]),
        Some(printed) => (
            "effect",
            vec![
                attached_might("effect-might", pin.might),
                printed.property.lower(),
            ],
        ),
    };
    Ok(Some(LoweredAttachment {
        play: None,
        activation: equip_activation(format!("power_{}", pin.domain)),
        on_play: None,
        granted_effects: Vec::new(),
        static_abilities,
        static_source_slot: source_slot,
    }))
}

#[cfg(test)]
mod tests {
    use crate::ir::{
        CardBehaviorIR,
        validation::{parse_schema_dict, validate_card_ir},
    };

    use super::*;

    fn frozen(pin: &Pin) -> (Vec<LegacySlot>, Value) {
        let expected = pin.expected_slots();
        let make_slot = |name: &str, text: String, instructions: Vec<Value>, sha256: &str| {
            let digest = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&instructions).unwrap())
            );
            assert_eq!(digest, sha256);
            LegacySlot {
                card_id: pin.card.into(),
                revision_id: pin.revision.into(),
                slot: name.into(),
                status: "executable".into(),
                source_text: text,
                metadata: expected.metadata.clone(),
                instructions,
                program_sha256: Some(digest),
            }
        };
        let mut slots = vec![make_slot(
            "rules",
            pin.source_text(),
            expected.rules,
            pin.rules_sha256,
        )];
        if let Some(effect) = &pin.effect {
            slots.push(make_slot(
                "effect",
                effect.text.into(),
                vec![expected.host],
                effect.sha256,
            ));
        }
        (slots, pin.effective_gameplay())
    }

    #[test]
    fn four_signed_equipment_cards_keep_their_slot_provenance_and_host_properties() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.extend(PINS.iter().map(|pin| pin.card.into()));
        for pin in PINS {
            let (slots, gameplay) = frozen(pin);
            let slots = slots.iter().rev().collect::<Vec<_>>();
            let result = super::super::lower(&slots, &gameplay).unwrap().unwrap();
            assert_eq!(
                result.static_source_slot,
                if pin.effect.is_some() {
                    "effect"
                } else {
                    "rules"
                }
            );
            let card = CardBehaviorIR {
                card: pin.card.into(),
                play: None,
                static_abilities: result.static_abilities,
                replacements: Vec::new(),
                effects: vec![result.activation],
                subroutines: Vec::new(),
            };
            validate_card_ir(&dict, &card).unwrap();
            let activation = serde_json::to_value(&card.effects[0]).unwrap();
            let payment = &activation["cost"]["stages"][0]["payments"][0];
            assert_eq!(payment["resource"], format!("power_{}", pin.domain));
            assert_eq!(payment["amount"]["value"], 1);
            assert_eq!(activation["timing"]["timing"], "own_main_priority");
            let attached = serde_json::to_value(&card.static_abilities).unwrap();
            assert_eq!(attached[0]["modifiers"][0]["amount"]["value"], pin.might);
            assert_eq!(attached[0]["filter"]["filters"][1]["relation"], "attached");
            match pin.effect.as_ref().map(|effect| effect.property) {
                None => assert_eq!(card.static_abilities.len(), 1),
                Some(Property::Mech) => {
                    assert_eq!(attached[1]["layer"], "traits");
                    assert_eq!(attached[1]["modifiers"][0]["trait_id"], "Mech");
                }
                Some(Property::OneOtherFriendlyUnit) => {
                    assert_eq!(attached[1]["modifiers"][0]["amount"]["value"], 2);
                    let conditions = &attached[1]["condition"]["conditions"];
                    assert_eq!(conditions[0]["filter"]["zone"], "battlefield");
                    let compare = &conditions[1];
                    assert_eq!(compare["comparison"]["kind"], "equal");
                    assert_eq!(compare["right"]["value"], 1);
                    let inner = &compare["left"]["entities"]["filter"]["filters"];
                    assert_eq!(inner[0]["card_type"], "unit");
                    assert_eq!(inner[1]["filter"]["entity"]["kind"], "root_candidate");
                    assert_eq!(inner[2]["player"]["entity"]["kind"], "root_candidate");
                }
            }
        }
    }

    #[test]
    fn linked_or_inline_attachment_signatures_reject_partial_slots_and_drift() {
        let (mut slots, gameplay) = frozen(&PINS[3]);
        let failure = lower(&[&slots[0]], &gameplay).err().unwrap();
        assert_eq!(failure.mechanism, "attachment.signed_resource_equip");

        slots[1].metadata["attachment_definition"]["properties"]["battlefield_single_other_ally_might"] =
            json!(1);
        let failure = lower(&[&slots[0], &slots[1]], &gameplay).err().unwrap();
        assert_eq!(failure.mechanism, "attachment.signed_resource_equip");

        let (mut slots, gameplay) = frozen(&PINS[0]);
        slots[0].instructions[1]["args"]["modify"]["stat_deltas"]["might"] = json!(2);
        let failure = lower(&[&slots[0]], &gameplay).err().unwrap();
        assert_eq!(failure.mechanism, "attachment.signed_resource_equip");
    }
}
