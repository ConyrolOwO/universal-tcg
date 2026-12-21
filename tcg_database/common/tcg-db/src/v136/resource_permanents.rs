//! Signed non-consuming Gear productions from the frozen V136 release.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, GrantDuration, ObjectCostAction,
        PlayGrant, PlaySpec, TimingOverride,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::Orientation,
};

use super::{LegacySlot, Unsupported};

const MECHANISM: &str = "ability.resource_gear_card";

#[derive(Clone, Copy)]
enum Production {
    Energy,
    Power,
}

struct Pin {
    card: &'static str,
    domain: &'static str,
    production: Production,
    revision: &'static str,
    program: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:energy-conduit",
        domain: "mind",
        production: Production::Energy,
        revision: "939531fa0d943da1101622cf77c15fe415bde80761c9c8db6ac524101ce98559",
        program: "f39354da4f29c2d52d1e6ce5c75be11c5a36fbf9d71ec52561651c91e82a88d6",
    },
    Pin {
        card: "riftbound:seal-of-discord",
        domain: "chaos",
        production: Production::Power,
        revision: "29a290e7b3f3a223011511b0ff79c69381e2fcf59a29ce2301a873d873985128",
        program: "b83e9d92e9282057d7308237ffefffeda8317c812343cc20e26782334529ddf7",
    },
    Pin {
        card: "riftbound:seal-of-focus",
        domain: "calm",
        production: Production::Power,
        revision: "6bca1c1faa9675671616f94660d715c1e5214b4a1c6f0bf30fcdeb2243d3022e",
        program: "20101c8db83b429589c5b512e025728876ce0b6cd92a857996295db1f5966e6a",
    },
    Pin {
        card: "riftbound:seal-of-insight",
        domain: "mind",
        production: Production::Power,
        revision: "700f607a6dc419a4204820905d12b65818b7e77d7e871f243ce383e2d27b1bed",
        program: "f5eca5a87ddc8e255278c07c48a0ba388bcf0e1ce1f8d3838e05086b03301c77",
    },
    Pin {
        card: "riftbound:seal-of-rage",
        domain: "fury",
        production: Production::Power,
        revision: "32c0ab2a4eda3518d92b6a72a82a1f25e99c2adef8033e4516d4b6e519646756",
        program: "039a123271ff1109f9a1d61e3022689ae1edbac4ebeb16874d751ddf50616dfb",
    },
    Pin {
        card: "riftbound:seal-of-strength",
        domain: "body",
        production: Production::Power,
        revision: "a20fb4534168ada903efaed3836039602494bdd64a0015d12a463db2135e1342",
        program: "3ebbb8c4ccdf604130e3e89bc8b51b3ae10ee5be241f7d35618c65107c309a14",
    },
    Pin {
        card: "riftbound:seal-of-unity",
        domain: "order",
        production: Production::Power,
        revision: "c78da5c83a43d97d83742fed7ab6e37d47c50d222923df87eb8980b5ce12ec85",
        program: "3a2f773b1df3e3940edf6fbfd9db84fc67e6fb02fe2b9aa17f20a57db7990950",
    },
];

impl Pin {
    fn printed_cost(&self) -> (i32, u8) {
        match self.production {
            Production::Energy => (3, 0),
            Production::Power => (0, 1),
        }
    }

    fn printed_production(&self) -> Value {
        match self.production {
            Production::Energy => json!({"energy": 1, "power": {}}),
            Production::Power => json!({"energy": 0, "power": {(self.domain): 1}}),
        }
    }

    fn resource(&self) -> String {
        match self.production {
            Production::Energy => "energy".into(),
            Production::Power => format!("power_{}", self.domain),
        }
    }

    fn printed_rules(&self) -> String {
        let symbol = match self.production {
            Production::Energy => ":rb_energy_1:".into(),
            Production::Power => format!(":rb_rune_{}:", self.domain),
        };
        format!(
            ":rb_exhaust:: [Reaction] — [Add] {symbol}. _(Abilities that add resources can’t be reacted to.)_"
        )
    }

    fn metadata(&self) -> Value {
        let (energy, power) = self.printed_cost();
        json!({
            "compiler":"resource_gear_card", "domains":[self.domain], "energy":energy,
            "gear_runtime_version":6, "hidden":false, "keywords":["Add","Reaction"],
            "kind":"gear", "power":power, "timing":"normal"
        })
    }

    fn tape(&self) -> [Value; 1] {
        [json!({
            "op":"RegisterInterceptor",
            "args":{
                "condition":{"orientation":"ready","target":"source"},
                "event":"riftbound.resource_gear_query",
                "modify":{"add":self.printed_production(),"exhaust":true},
                "source":"source"
            }
        })]
    }

    fn gameplay(&self) -> Value {
        let (energy, power) = self.printed_cost();
        let power = (power != 0).then_some(power);
        let keyword = |name: &str| {
            json!({
                "name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":false,
                "occurrences":[{"slot":"rules","argument":"","parameters":null}]
            })
        };
        json!({
            "cost":{"energy":energy,"power":power},
            "stats":{"might":null,"might_bonus":null},
            "card_types":["gear"],
            "domains":[self.domain],
            "keywords":[keyword("Reaction"),keyword("Add")],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},
            "token_card_ids":[]
        })
    }
}

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(None);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.printed_rules()
        || slot.metadata != pin.metadata()
        || slot.instructions != pin.tape()
        || *gameplay != pin.gameplay()
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the signed ordinary Gear, resource registration, or effective gameplay changed",
        ));
    }
    Ok(Some(pin))
}

/// These headings belong to the Gear's immediate resource activation.
pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    matches!(name, "Reaction" | "Add") && matches!(verified(slot, gameplay), Ok(Some(_)))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    if card.play.is_some() {
        return Err(Unsupported::new(
            MECHANISM,
            "a preceding source slot already declared play",
        ));
    }
    card.play = Some(normal_gear_play());
    card.effects.push(activation(pin));
    Ok(true)
}

fn normal_gear_play() -> PlaySpec {
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Named {
                timing: "own_main_priority".into(),
            },
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                right: actor_zone("hand"),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        entry_orientation: Some(Orientation::Ready),
        ..PlaySpec::default()
    }
}

fn activation(pin: &Pin) -> Effect {
    let ready = || FilterExpr::Orientation {
        orientation: Orientation::Ready,
    };
    Effect::Activated {
        id: "rules-0".into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        timing: TimingOverride::ImmediateNamed {
            timing: "resource_ability".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![
                    Cost::Object {
                        action: ObjectCostAction::Exhaust {},
                        candidates: FilterExpr::All {
                            filters: vec![
                                FilterExpr::Entity {
                                    entity: EntityExpr::SelfEntity {},
                                },
                                ready(),
                            ],
                        },
                        count: [1, 1],
                        bind: None,
                    },
                    Cost::Credit {
                        player: PlayerExpr::Actor {},
                        resource: pin.resource(),
                        amount: IntExpr::Constant { value: 1 },
                    },
                ],
            }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: "gear".into(),
                    },
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                    ready(),
                    FilterExpr::AnyOf {
                        filters: vec![
                            FilterExpr::InZone {
                                zone: actor_zone("base"),
                            },
                            FilterExpr::ZoneKind {
                                zone: "battlefield".into(),
                            },
                        ],
                    },
                ],
            }),
        }),
        usage_limit: None,
        body: Vec::new(),
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    fn fixture(pin: &Pin) -> (LegacySlot, Value) {
        let instructions = Vec::from(pin.tape());
        let bytes = serde_json::to_vec(&instructions).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(bytes)), pin.program);
        (
            LegacySlot {
                card_id: pin.card.into(),
                slot: "rules".into(),
                status: "executable".into(),
                revision_id: pin.revision.into(),
                source_text: pin.printed_rules(),
                metadata: pin.metadata(),
                instructions,
                program_sha256: Some(pin.program.into()),
            },
            pin.gameplay(),
        )
    }

    #[test]
    fn seven_productions_exhaust_then_credit_and_keep_ordinary_play() {
        for pin in PINS {
            let (slot, gameplay) = fixture(pin);
            assert!(verifies_intrinsic(&slot, &gameplay, "Add"));
            assert!(verifies_intrinsic(&slot, &gameplay, "Reaction"));
            assert!(!verifies_intrinsic(&slot, &gameplay, "Hidden"));
            let mut card = serde_json::from_value(json!({"card":pin.card})).unwrap();
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let play = serde_json::to_value(card.play.unwrap()).unwrap();
            assert_eq!(play["entry_orientation"], "ready");
            assert_eq!(play["default"]["timing"]["timing"], "own_main_priority");
            assert_eq!(play["default"]["origin_zones"], json!(["hand"]));
            let effect = serde_json::to_value(&card.effects[0]).unwrap();
            assert_eq!(effect["timing"]["kind"], "immediate_named");
            assert_eq!(effect["timing"]["timing"], "resource_ability");
            assert_eq!(effect["targets"], json!([]));
            assert_eq!(effect["body"], json!([]));
            assert!(effect.get("allow_consumed_source").is_none());
            let payments = effect["cost"]["stages"][0]["payments"].as_array().unwrap();
            assert_eq!(payments.len(), 2);
            assert_eq!(payments[0]["action"]["kind"], "exhaust");
            assert_eq!(payments[1]["kind"], "credit");
            assert_eq!(payments[1]["resource"], pin.resource());
            assert_eq!(payments[1]["amount"]["value"], 1);
        }
    }

    #[test]
    fn rejects_unsigned_production_or_normalized_changes() {
        let (mut slot, mut gameplay) = fixture(&PINS[0]);
        gameplay["cost"]["energy"] = json!(4);
        assert!(verified(&slot, &gameplay).is_err());

        let gameplay = PINS[0].gameplay();
        slot.instructions[0]["args"]["modify"]["add"]["energy"] = json!(2);
        assert!(verified(&slot, &gameplay).is_err());
    }
}
