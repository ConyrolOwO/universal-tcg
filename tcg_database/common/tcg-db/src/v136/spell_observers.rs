//! Exact V136 observers of completed cards and token plays.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Effect, EventFilter, GrantDuration, Modifier, PrintedThreshold,
        StatOperation, StaticAbility, TargetSpec, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{Unsupported, instructions::lower_body_with_targets, source::LegacySlot};

const MECHANISM: &str = "ability/completed_play";

#[derive(Clone, Copy)]
enum Observer {
    Student,
    Lady,
    Pridestalker,
    Cithria,
    Ward,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    text: &'static str,
    domains: &'static [&'static str],
    energy: Option<u16>,
    power: Option<u16>,
    might: Option<u16>,
    permanent_digest: Option<&'static str>,
    observer: Observer,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:ravenbloom-student",
        revision: "5666054e6193e4ce9150403bb2273d7cf0e2b1aebd3eaf3d06041156bfaaa89a",
        text: "When you play a spell, give me +1 :rb_might: this turn.",
        domains: &["mind"],
        energy: Some(2),
        power: None,
        might: Some(2),
        permanent_digest: None,
        observer: Observer::Student,
    },
    Pin {
        card: "riftbound:lady-of-luminosity-starter",
        revision: "62b164f6d22cf698d240d409b3927f430ab207b291bd01a730daaf605c53de6c",
        text: "When you play a spell that costs :rb_energy_5: or more, draw 1.",
        domains: &["mind", "order"],
        energy: None,
        power: None,
        might: None,
        permanent_digest: Some("5a8bbbc358269868c9d5ed52a846e3eccb664b64e8db9559baec929f6c441a6b"),
        observer: Observer::Lady,
    },
    Pin {
        card: "riftbound:pridestalker",
        revision: "39e3692e0657fd89366f7895e967559946fc33862c8827210d919e8fca2a6a60",
        text: "When you play a unit, give a unit +1 :rb_might: this turn.",
        domains: &["fury", "body"],
        energy: None,
        power: None,
        might: None,
        permanent_digest: Some("6e20895b5185ce18473180c6a7b222bb671e947fcf61e8b15947b7f781a64213"),
        observer: Observer::Pridestalker,
    },
    Pin {
        card: "riftbound:cithria-of-cloudfield",
        revision: "88078fdf12417eefe568f05f9110f28e3a521e9b1c5c4bb16ded93af16cb4655",
        text: "When you play another unit, buff me. _(If I don’t have a buff, I get a +1 :rb_might: buff.)_",
        domains: &["body"],
        energy: Some(2),
        power: None,
        might: Some(1),
        permanent_digest: None,
        observer: Observer::Cithria,
    },
    Pin {
        card: "riftbound:ephemeral-ward",
        revision: "b9a53c2edfa889c23ca6f1a877caabe41fd31ebf71d455a3be01ec48b31d7ff4",
        text: "Your units have +2 :rb_might:.\nWhen you play a unit, kill this.",
        domains: &["calm"],
        energy: Some(4),
        power: Some(2),
        might: None,
        permanent_digest: None,
        observer: Observer::Ward,
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| slot.card_id == pin.card && slot.slot == "rules")
    else {
        return Ok(false);
    };
    let observer = pin.observer;
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.source_text != pin.text
        || !pin.matches_gameplay(gameplay)
        || slot.metadata != pin.metadata()
        || slot.instructions != observer.registrations()
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the reviewed observer, complete registration tape or effective card data changed",
        ));
    }

    card.effects.push(observer.effect()?);
    if matches!(observer, Observer::Ward) {
        card.static_abilities.push(ward_aura());
    }
    Ok(true)
}

impl Pin {
    fn matches_gameplay(&self, gameplay: &Value) -> bool {
        let expected_tokens = match self.observer {
            Observer::Cithria => json!(["riftbound:buff"]),
            _ => json!([]),
        };
        gameplay["card_types"] == json!([self.observer.source_kind()])
            && gameplay["domains"] == json!(self.domains)
            && gameplay["stats"] == json!({"might":self.might,"might_bonus":null})
            && gameplay["cost"] == json!({"energy":self.energy,"power":self.power})
            && gameplay["token_card_ids"] == expected_tokens
            && gameplay
                .get("keywords")
                .is_none_or(|value| value == &json!([]))
            && gameplay
                .get("effect_constraints")
                .is_none_or(|value| value == &json!({}))
    }

    fn metadata(&self) -> Value {
        let kind = self.observer.source_kind();
        let mut metadata = json!({
            "domains":self.domains,"energy":self.energy.unwrap_or(0),"hidden":false,
            "keywords":[],"kind":kind,"might":self.might,"power":self.power.unwrap_or(0),"timing":"normal"
        });
        match self.observer {
            Observer::Student => {
                metadata["compiler"] = json!("phase1");
                metadata["permanent_runtime_version"] = json!(1);
            }
            Observer::Lady | Observer::Pridestalker => {
                let mut event = self.observer.legacy_event();
                event
                    .as_object_mut()
                    .expect("observer event")
                    .remove("object");
                event["anchor"] = json!("object");
                metadata["compiler"] = json!("trigger_clauses");
                metadata["permanent_schema_version"] = json!(1);
                metadata["permanent_sha256"] = json!(self.permanent_digest);
                metadata["trigger_clause_runtime_version"] = json!(2);
                metadata["permanent_definition"] = json!({
                    "kind":kind,"triggers":[{"event":event,"then":self.observer.legacy_body()}]
                });
            }
            Observer::Cithria => {
                metadata["compiler"] = json!("buff");
                metadata["accelerate"] = json!(false);
                metadata["permanent_runtime_version"] = json!(16);
            }
            Observer::Ward => {
                metadata["compiler"] = json!("shared_declaration");
                metadata["completed_play_observer"] = json!(true);
                metadata["shared_declaration_version"] = json!(39);
                let (aura, _) = self.text.split_once('\n').expect("separate aura clause");
                let split = aura.chars().count();
                let source_sha256 = format!("{:x}", Sha256::digest(self.text.as_bytes()));
                metadata["shared_declaration"] = json!({
                    "card_id":self.card,"introduced":106,"revision_id":self.revision,"slot":"rules","source_sha256":source_sha256,
                    "clauses":[
                        {"start":0,"end":split,"abilities":[{"continuous":ward_legacy_aura()}]},
                        {"start":split+1,"end":self.text.chars().count(),"abilities":[{"completed_play":{
                            "event":{"completed_play":{"kind":"unit"},"track_source_since":true},
                            "then":[{"operation":"kill_source"}]
                        }}]}
                    ]
                });
            }
        }
        metadata
    }
}

impl Observer {
    fn source_kind(self) -> &'static str {
        match self {
            Self::Student | Self::Cithria => "unit",
            Self::Lady | Self::Pridestalker => "legend",
            Self::Ward => "gear",
        }
    }

    fn legacy_event(self) -> Value {
        let mut event = json!({"kind":"play_card","player":"actor"});
        match self {
            Self::Student => event["card_type"] = json!("spell"),
            Self::Lady | Self::Pridestalker => {
                event["object"] = json!("source");
                event["observer_source"] = json!("legend");
                event["played_card"] = if matches!(self, Self::Lady) {
                    json!({"kind":"spell","minimum_printed_energy":5})
                } else {
                    event["effect_target"] = json!({"location":"board","target_kind":"unit"});
                    json!({"kind":"unit"})
                };
            }
            Self::Cithria => {
                event["played_card"] = json!({"exclude_source":true,"kind":"unit"});
                event["track_source_since"] = json!(true);
            }
            Self::Ward => {
                event["completed_play"] = json!({"kind":"unit"});
                event["object"] = json!("source");
                event["observer_source"] = json!("gear");
                event["track_source_since"] = json!(true);
            }
        }
        event
    }

    fn legacy_body(self) -> [Value; 1] {
        [match self {
            Self::Student | Self::Pridestalker => {
                let target = if matches!(self, Self::Student) {
                    "source"
                } else {
                    "$target"
                };
                json!({"op":"ModifyStat","args":{"delta":1,"duration":"end_of_turn","stat":"might","targets":target}})
            }
            Self::Lady => json!({"op":"Draw","args":{"count":1,"player":"actor"}}),
            Self::Cithria => {
                json!({"op":"CallRule","args":{"rule":"riftbound.buff","targets":"source"}})
            }
            Self::Ward => {
                json!({"op":"CallRule","args":{"rule":"riftbound.kill_play_receipt_source"}})
            }
        }]
    }

    fn registrations(self) -> Vec<Value> {
        let trigger = json!({"op":"RegisterAbility","args":{
            "kind":"triggered","event":self.legacy_event(),"then":self.legacy_body()
        }});
        if matches!(self, Self::Ward) {
            let aura = json!({"op":"RegisterInterceptor","args":{
                "event":"riftbound.continuous_query","rule":"riftbound.continuous_query","source":"source",
                "parameters":{"spec":ward_legacy_aura()}
            }});
            vec![aura, trigger]
        } else {
            vec![trigger]
        }
    }

    fn effect(self) -> Result<Effect, Unsupported> {
        let mut completed_play = CompletedPlayFilter {
            card_type: Some(
                if matches!(self, Self::Student | Self::Lady) {
                    "spell"
                } else {
                    "unit"
                }
                .into(),
            ),
            card_only: matches!(self, Self::Student),
            ..Default::default()
        };
        let mut targets = Vec::new();
        let mut capture_condition = None;
        let body = match self {
            Self::Student => vec![retained_student_modifier()],
            Self::Lady | Self::Pridestalker => {
                capture_condition = Some(BoolExpr::ZoneEquals {
                    left: ZoneExpr::EntityZone {
                        entity: EntityExpr::SelfEntity {},
                    },
                    right: ZoneExpr::Owned {
                        zone: "legend".into(),
                        owner: PlayerExpr::Actor {},
                    },
                });
                if matches!(self, Self::Lady) {
                    completed_play.minimum_printed.push(PrintedThreshold {
                        stat: "energy".into(),
                        minimum: 5,
                    });
                } else {
                    targets.push(TargetSpec {
                        bind: "target".into(),
                        count: [1, 1],
                        item_filter: board_card("unit"),
                        group_constraint: None,
                    });
                }
                lower_body_with_targets(&self.legacy_body(), &targets)?
            }
            Self::Cithria => {
                completed_play.exclude_source = true;
                vec![while_original_source_on_board(
                    "unit",
                    Intent::AddCounters {
                        targets: only_source(),
                        counter: "buff".into(),
                        amount: constant(1),
                    },
                )]
            }
            Self::Ward => {
                capture_condition = Some(unattached());
                vec![while_original_source_on_board(
                    "gear",
                    Intent::Destroy {
                        cards: only_source(),
                    },
                )]
            }
        };
        let event = if matches!(self, Self::Student) {
            "completed_play_before_observers"
        } else {
            "completed_play"
        };
        Ok(Effect::Triggered {
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            id: if matches!(self, Self::Ward) {
                "rules-1"
            } else {
                "rules-0"
            }
            .into(),
            active_zones: if self.source_kind() == "legend" {
                vec!["legend".into()]
            } else {
                board_zones()
            },
            event: Box::new(EventFilter {
                event: event.into(),
                player: Some(PlayerExpr::Actor {}),
                subject: None,
                from: None,
                to: None,
                condition: capture_condition,
                require_last_timing: false,
                completed_play: Some(completed_play),
            }),
            capture: TriggerCapture::Current,
            keyword: None,
            optional: false,
            chooser: None,
            targets,
            condition: None,
            usage_limit: None,
            body,
        })
    }
}

fn retained_student_modifier() -> Instruction {
    let member = "ravenbloom_current_object";
    Instruction::ForEach {
        entities: EntitySetExpr::Matching {
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    FilterExpr::SameAllocation {
                        entity: EntityExpr::SelfEntity {},
                    },
                    board_card("unit"),
                ],
            }),
        },
        bind: member.into(),
        body: vec![emit(Intent::AddModifier {
            target: EntityExpr::Register {
                name: member.into(),
            },
            layer: "add_might".into(),
            modifier: Box::new(might(1)),
            duration: Box::new(GrantDuration::UntilEndOfTurn {}),
        })],
    }
}

fn ward_legacy_aura() -> Value {
    json!({"effect":{"might":2},"source_kind":"gear","target":{"location":"board","relation":"friendly"}})
}

fn ward_aura() -> StaticAbility {
    StaticAbility {
        id: "rules-0".into(),
        active_zones: board_zones(),
        filter: FilterExpr::All {
            filters: vec![
                board_card("unit"),
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Actor {},
                },
            ],
        },
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(board_card("gear")),
        }),
        layer: "add_might".into(),
        modifiers: vec![might(2)],
    }
}

fn unattached() -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Equal {},
        left: IntExpr::Count {
            entities: EntitySetExpr::Matching {
                filter: Box::new(FilterExpr::RelatedFrom {
                    relation: "attached".into(),
                    entity: EntityExpr::SelfEntity {},
                }),
            },
        },
        right: constant(0),
    }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board_card(card_type: &str) -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: card_type.into(),
            },
            FilterExpr::AnyOf {
                filters: board_zones()
                    .into_iter()
                    .map(|zone| FilterExpr::ZoneKind { zone })
                    .collect(),
            },
        ],
    }
}

fn only_source() -> EntitySetExpr {
    EntitySetExpr::Entities {
        entities: vec![EntityExpr::SelfEntity {}],
    }
}

fn while_original_source_on_board(kind: &str, intent: Intent) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(board_card(kind)),
        }),
        then: vec![emit(intent)],
        otherwise: Vec::new(),
    }
}

fn might(amount: i32) -> Modifier {
    Modifier::Stat {
        stat: "might".into(),
        operation: StatOperation::Add {},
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
    use super::*;

    fn fixture(pin: &Pin) -> (LegacySlot, Value, CardBehaviorIR) {
        let slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: pin.text.into(),
            instructions: pin.observer.registrations(),
            metadata: pin.metadata(),
            program_sha256: None,
        };
        let tokens = if matches!(pin.observer, Observer::Cithria) {
            json!(["riftbound:buff"])
        } else {
            json!([])
        };
        let gameplay = json!({
            "cost":{"energy":pin.energy,"power":pin.power},
            "stats":{"might":pin.might,"might_bonus":null},
            "domains":pin.domains,"card_types":[pin.observer.source_kind()],"token_card_ids":tokens,
        });
        let card = serde_json::from_value(json!({"card":pin.card})).unwrap();
        (slot, gameplay, card)
    }

    #[test]
    fn typed_observers_keep_receipt_matching_capture_and_resolution_independent() {
        for pin in PINS {
            let (slot, gameplay, mut card) = fixture(pin);
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            let effect = serde_json::to_value(&card.effects[0]).unwrap();
            let event = &effect["event"];
            let receipt = &event["completed_play"];
            assert_eq!(event["player"]["kind"], "actor");
            match pin.observer {
                Observer::Student => {
                    assert_eq!(event["event"], "completed_play_before_observers");
                    assert_eq!(receipt["card_type"], "spell");
                    assert_eq!(receipt["card_only"], true);
                    assert_eq!(
                        effect["body"][0]["entities"]["filter"]["filters"][0]["kind"],
                        "same_allocation"
                    );
                }
                Observer::Lady => {
                    assert_eq!(
                        receipt["minimum_printed"],
                        json!([{"stat":"energy","minimum":5}])
                    );
                    assert_eq!(event["condition"]["right"]["zone"], "legend");
                }
                Observer::Pridestalker => {
                    assert_eq!(receipt["card_only"], false);
                    assert_eq!(effect["targets"][0]["count"], json!([1, 1]));
                    assert_eq!(effect["body"][0]["op"], "for_each");
                }
                Observer::Cithria => {
                    assert_eq!(receipt["exclude_source"], true);
                    assert_eq!(effect["body"][0]["then"][0]["intent"]["counter"], "buff");
                }
                Observer::Ward => {
                    assert_eq!(
                        event["condition"]["left"]["entities"]["filter"]["relation"],
                        "attached"
                    );
                    assert_eq!(effect["body"][0]["then"][0]["intent"]["kind"], "destroy");
                    assert_eq!(card.static_abilities.len(), 1);
                }
            }
        }
    }

    #[test]
    fn recognizes_a_pinned_card_but_rejects_tampered_source_tape_or_gameplay() {
        let (mut slot, gameplay, mut card) = fixture(&PINS[0]);
        slot.instructions[0]["args"]["event"]["track_source_since"] = json!(true);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        let (mut slot, gameplay, mut card) = fixture(&PINS[1]);
        slot.metadata["permanent_definition"]["triggers"][0]["event"]["player"] = json!("opponent");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        let (slot, mut gameplay, mut card) = fixture(&PINS[4]);
        gameplay["cost"]["energy"] = json!(9);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.effects.is_empty() && card.static_abilities.is_empty());
    }
}
