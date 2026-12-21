//! Lower the verified V136 unit triggers that play exhausted Gold tokens.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{Effect, EventFilter, TriggerCapture},
    expr::{EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent},
};

use super::{Unsupported, source::LegacySlot};

const GOLD: &str = "riftbound:gold";
const RULE: &str = "riftbound.play_gear_tokens";

#[derive(Clone, Copy)]
enum Trigger {
    Hold,
    Deathknell,
    Conquer,
    Move,
    Play,
}

struct Producer {
    card: &'static str,
    source: &'static str,
    domain: &'static str,
    energy: u16,
    power: u16,
    might: u16,
    trigger: Trigger,
    count: i32,
}

const PRODUCERS: [Producer; 5] = [
    Producer {
        card: "riftbound:eminent-benefactor",
        source: "When I hold, play two Gold gear tokens exhausted.",
        domain: "order",
        energy: 6,
        power: 0,
        might: 5,
        trigger: Trigger::Hold,
        count: 2,
    },
    Producer {
        card: "riftbound:honest-broker",
        source: "[Deathknell] — Play a Gold gear token exhausted. _(When I die, get the effect.)_",
        domain: "order",
        energy: 2,
        power: 0,
        might: 2,
        trigger: Trigger::Deathknell,
        count: 1,
    },
    Producer {
        card: "riftbound:plundering-poro",
        source: "When I conquer, play a Gold gear token exhausted.",
        domain: "mind",
        energy: 2,
        power: 0,
        might: 2,
        trigger: Trigger::Conquer,
        count: 1,
    },
    Producer {
        card: "riftbound:treasure-hunter",
        source: "When I move, play a Gold gear token exhausted.",
        domain: "chaos",
        energy: 2,
        power: 0,
        might: 1,
        trigger: Trigger::Move,
        count: 1,
    },
    Producer {
        card: "riftbound:trove-golem",
        source: "When you play me, play four Gold gear tokens exhausted.",
        domain: "order",
        energy: 8,
        power: 2,
        might: 9,
        trigger: Trigger::Play,
        count: 4,
    },
];

/// The caller verifies the referenced Gold card and its executable template
/// before admitting any of these producer effects to the archived release.
pub(super) fn lower(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Effect>, Unsupported> {
    let Some(producer) = PRODUCERS
        .iter()
        .find(|producer| producer.card == slot.card_id)
    else {
        return Ok(None);
    };
    if slot.slot != "rules" {
        return Ok(None);
    }
    let (metadata, instructions) = producer.legacy()?;
    if slot.status != "executable"
        || slot.source_text != producer.source
        || slot.metadata != metadata
        || slot.instructions != instructions
        || !producer.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            RULE,
            "the signed producer, executable registration or effective Gold reference changed",
        ));
    }
    Ok(Some(producer.effect()))
}

impl Trigger {
    fn event(self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::Deathknell => "unit_dies",
            Self::Conquer => "conquer",
            Self::Move => "move",
            Self::Play => "play_card",
        }
    }

    fn anchor(self) -> &'static str {
        if matches!(self, Self::Play) {
            "object"
        } else {
            "unit"
        }
    }

    fn printed_keyword(self) -> Option<&'static str> {
        matches!(self, Self::Deathknell).then_some("Deathknell")
    }
}

impl Producer {
    fn legacy(&self) -> Result<(Value, Vec<Value>), Unsupported> {
        let event = self.trigger.event();
        let anchor = self.trigger.anchor();
        let template = json!({"card_id":GOLD, "power":1});
        let body = [json!({"op":"CallRule", "args":{
            "count":self.count, "location":"actor.base", "player":"actor", "ready":false,
            "rule":RULE, "token":template
        }})];
        let instructions = vec![json!({"op":"RegisterAbility", "args":{
            "event":{"kind":event, (anchor):"source"}, "kind":"triggered", "then":body
        }})];
        let signed = json!({"schema_version":1, "kind":"unit", "instructions":instructions});
        let encoded = serde_json::to_vec(&signed)
            .map_err(|error| Unsupported::new("metadata.permanent_sha256", error.to_string()))?;
        let metadata = json!({
            "compiler":"resource_gear_composition", "domains":[self.domain], "energy":self.energy,
            "gear_token_templates":{"Gold":template}, "hidden":false,
            "keywords":self.trigger.printed_keyword().into_iter().collect::<Vec<_>>(),
            "kind":"unit", "might":self.might, "permanent_definition":{
                "kind":"unit", "triggers":[{"event":{"anchor":anchor, "kind":event}, "then":body}]
            },
            "permanent_runtime_version":5, "permanent_schema_version":1,
            "permanent_sha256":format!("{:x}", Sha256::digest(encoded)),
            "power":self.power, "timing":"normal"
        });
        Ok((metadata, instructions))
    }

    fn matches_gameplay(&self, gameplay: &Value) -> bool {
        let power = (self.power != 0).then_some(self.power);
        let keywords_match = match self.trigger.printed_keyword() {
            Some(name) => {
                gameplay["keywords"]
                    == json!([{
                        "name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":false,
                        "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
                    }])
            }
            None => gameplay
                .get("keywords")
                .is_none_or(|keywords| *keywords == json!([])),
        };
        gameplay["card_types"] == json!(["unit"])
            && gameplay["cost"] == json!({"energy":self.energy, "power":power})
            && gameplay["domains"] == json!([self.domain])
            && gameplay["stats"]["might"] == self.might
            && gameplay["token_card_ids"] == json!([GOLD])
            && keywords_match
    }

    fn effect(&self) -> Effect {
        let active_zones = if matches!(self.trigger, Trigger::Hold | Trigger::Conquer) {
            vec!["battlefield".into()]
        } else {
            vec!["base".into(), "battlefield".into()]
        };
        Effect::Triggered {
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            id: "rules-0".into(),
            active_zones,
            event: Box::new(EventFilter {
                event: self.trigger.event().into(),
                // Movement, killing and other actions can be performed by a
                // different player. Bind the actor from the source at capture.
                player: None,
                subject: Some(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                }),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: None,
            }),
            capture: if matches!(self.trigger, Trigger::Deathknell) {
                TriggerCapture::SourceLastKnown
            } else {
                TriggerCapture::Current
            },
            keyword: self.trigger.printed_keyword().map(str::to_owned),
            optional: false,
            chooser: None,
            targets: Vec::new(),
            condition: None,
            usage_limit: None,
            body: vec![Instruction::EmitIntent {
                intent: Box::new(Intent::QueueTokenPlays {
                    player: PlayerExpr::Actor {},
                    token_card: GOLD.into(),
                    count: IntExpr::Constant { value: self.count },
                    destination: ZoneExpr::Owned {
                        zone: "base".into(),
                        owner: PlayerExpr::Actor {},
                    },
                    ready: false,
                }),
                bind: None,
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(producer: &Producer) -> (LegacySlot, Value) {
        let (metadata, instructions) = producer.legacy().unwrap();
        let slot = LegacySlot {
            card_id: producer.card.into(),
            revision_id: "fixture".into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: producer.source.into(),
            instructions,
            metadata,
            program_sha256: None,
        };
        let power = (producer.power != 0).then_some(producer.power);
        let mut gameplay = json!({
            "card_types":["unit"], "domains":[producer.domain], "stats":{"might":producer.might},
            "cost":{"energy":producer.energy, "power":power}, "token_card_ids":[GOLD]
        });
        if let Some(name) = producer.trigger.printed_keyword() {
            gameplay["keywords"] = json!([{
                "name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":false,
                "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]
            }]);
        }
        (slot, gameplay)
    }

    #[test]
    fn all_five_frozen_producers_queue_gold_for_the_captured_actor() {
        let signatures = [
            (
                "hold",
                2,
                "eb504305d21c9ea9b0900a21b067fda3cb41e4693dd67bccebf1172610aacd81",
            ),
            (
                "unit_dies",
                1,
                "c4d6f2bac9cf9d3eeae5320dc8f2711c3adfc2ca1d1992b93a30c0862a07b52b",
            ),
            (
                "conquer",
                1,
                "eb106498b7c84f6e98fbe54763e90d5e5a78d90aefd3d8192ee7dcf2401e5905",
            ),
            (
                "move",
                1,
                "01420bd4bfacc8b309f860bc927f9bdc44e8e5ea00d420af4e86f5be88d9c70b",
            ),
            (
                "play_card",
                4,
                "e710e83da85a885f33d813d589173579edc3a811d904f8eb3aed51d8f4da927f",
            ),
        ];
        for (producer, (name, expected_count, sha)) in PRODUCERS.iter().zip(signatures) {
            let (slot, gameplay) = fixture(producer);
            assert_eq!(slot.metadata["permanent_sha256"], sha);
            let Effect::Triggered {
                event,
                capture,
                keyword,
                body,
                active_zones,
                ..
            } = lower(&slot, &gameplay).unwrap().unwrap()
            else {
                panic!("expected an independent trigger")
            };
            assert_eq!(event.event, name);
            assert!(event.player.is_none());
            assert!(matches!(
                event.subject,
                Some(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {}
                })
            ));
            if name == "unit_dies" {
                assert!(matches!(capture, TriggerCapture::SourceLastKnown));
                assert_eq!(keyword.as_deref(), Some("Deathknell"));
            } else {
                assert!(matches!(capture, TriggerCapture::Current));
                assert!(keyword.is_none());
            }
            if matches!(name, "hold" | "conquer") {
                assert_eq!(active_zones, ["battlefield"]);
            } else {
                assert_eq!(active_zones, ["base", "battlefield"]);
            }
            let [Instruction::EmitIntent { intent, bind: None }] = body.as_slice() else {
                panic!("expected one ordered queue request")
            };
            assert!(matches!(intent.as_ref(), Intent::QueueTokenPlays {
                player: PlayerExpr::Actor {},
                token_card,
                count: IntExpr::Constant { value: count },
                destination: ZoneExpr::Owned { zone, owner: PlayerExpr::Actor {} },
                ready: false,
            } if token_card == GOLD && zone == "base" && *count == expected_count));
        }
    }

    #[test]
    fn refuses_changed_template_actor_or_effective_link() {
        let producer = &PRODUCERS[4];
        let (mut slot, mut gameplay) = fixture(producer);
        slot.metadata["gear_token_templates"]["Gold"]["power"] = json!(2);
        assert!(lower(&slot, &gameplay).is_err());
        slot.metadata = producer.legacy().unwrap().0;
        slot.instructions[0]["args"]["then"][0]["args"]["player"] = json!("owner");
        assert!(lower(&slot, &gameplay).is_err());
        slot.instructions = producer.legacy().unwrap().1;
        gameplay["token_card_ids"] = json!([]);
        assert!(lower(&slot, &gameplay).is_err());

        slot.card_id = "riftbound:bloodharbor-ripper".into();
        assert!(lower(&slot, &gameplay).unwrap().is_none());
    }
}
