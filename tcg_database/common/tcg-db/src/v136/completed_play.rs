//! Verify V136 successful-play registrations and lower their receipt predicates.

use serde_json::{Map, Value, json};

use crate::ir::{
    declarations::{
        CompletedPlayFilter, Effect, EventFilter, PaidResourceThreshold, PrintedThreshold,
        TriggerCapture,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, PlayerExpr},
    instructions::Instruction,
};

use super::{Unsupported, instructions::lower_body, source::LegacySlot};

const MECHANISM: &str = "ability/completed_play";

const DARIUS: &str =
    "When you play your second card in a turn, give me +2 :rb_might: this turn and ready me.";
const LUX: &str =
    "When you play a spell that costs :rb_energy_5: or more, give me +3 :rb_might: this turn.";
const PIT_CREW: &str = "When you play a gear, ready me.";
const RELUCTANT_LEADER: &str = "When you play another unit, give me +2 :rb_might: this turn.";
const REVNA: &str = concat!(
    "[Ganking] _(I can move from battlefield to battlefield.)_\n",
    "When you play a spell, if you spent :rb_energy_4: or more, ready me."
);
const SANCTUM: &str = "When you play a card with Energy cost :rb_energy_7: or more, ready me.";
const YORDLE: &str =
    "When you play a card with Power cost :rb_rune_rainbow: :rb_rune_rainbow: or more, draw 1.";

pub(super) fn lower(
    slot: &LegacySlot,
    metadata: &Value,
    registrations: &[Value],
    id: &str,
) -> Result<Option<Effect>, Unsupported> {
    if metadata["compiler"] != "play_observer" {
        return Ok(None);
    }
    let Some(observer) = Observer::from_source(&slot.source_text) else {
        return Ok(None);
    };
    let reject = || {
        Unsupported::new(
            MECHANISM,
            "expected the complete signed successful-play registration and source policy",
        )
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || metadata != &slot.metadata
        || slot.instructions != registrations
        || !observer.checks_metadata(metadata)
    {
        return Err(reject());
    }
    let legacy_body = observer.resolution.legacy_body();
    let trigger = observer.legacy_trigger(&legacy_body);
    let verified = if observer.ganking {
        registrations == [ganking_interceptor(), trigger]
    } else {
        registrations == [trigger]
    };
    if !verified {
        return Err(reject());
    }

    let mut body = lower_body(&legacy_body)?;
    if observer.resolution.requires_live_source() {
        // The resolving source reference is the incarnation captured when the
        // observer triggered. An exit and re-entry cannot satisfy this guard.
        body = vec![Instruction::Branch {
            condition: Box::new(BoolExpr::Matches {
                entity: EntityExpr::SelfEntity {},
                filter: Box::new(board_unit()),
            }),
            then: body,
            otherwise: Vec::new(),
        }];
    }
    // The existing source-ready lowering separately checks the same original
    // incarnation on each Ready. Draw does not use the source at resolution.
    Ok(Some(Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id: id.into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(EventFilter {
            event: "completed_play".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: None,
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: Some(observer.played.typed()),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body,
    }))
}

struct Observer {
    played: PlayedCard,
    resolution: Resolution,
    ganking: bool,
}

impl Observer {
    fn from_source(source: &str) -> Option<Self> {
        let mut played = PlayedCard::default();
        let mut ganking = false;
        let resolution = match source {
            DARIUS => {
                played.card_only = true;
                played.ordinal = Some(2);
                Resolution::BoostAndReady(2)
            }
            LUX => {
                played.card_type = Some("spell");
                played.printed_energy = Some(5);
                Resolution::Boost(3)
            }
            PIT_CREW => {
                played.card_type = Some("gear");
                Resolution::Ready
            }
            RELUCTANT_LEADER => {
                played.card_type = Some("unit");
                played.exclude_source = true;
                Resolution::Boost(2)
            }
            REVNA => {
                ganking = true;
                played.card_type = Some("spell");
                played.paid_energy = Some(4);
                Resolution::Ready
            }
            SANCTUM => {
                played.card_only = true;
                played.printed_energy = Some(7);
                Resolution::Ready
            }
            YORDLE => {
                played.card_only = true;
                played.printed_power = Some(2);
                Resolution::Draw
            }
            _ => return None,
        };
        Some(Self {
            played,
            resolution,
            ganking,
        })
    }

    fn checks_metadata(&self, metadata: &Value) -> bool {
        const FIELDS: &[&str] = &[
            "compiler",
            "domains",
            "energy",
            "hidden",
            "keywords",
            "kind",
            "might",
            "permanent_runtime_version",
            "power",
            "timing",
        ];
        metadata.as_object().is_some_and(|fields| {
            fields.len() == FIELDS.len() && FIELDS.iter().all(|field| fields.contains_key(*field))
        }) && metadata["permanent_runtime_version"] == 10
            && metadata["kind"] == "unit"
            && metadata["hidden"] == false
            && metadata["timing"] == "normal"
            && metadata["keywords"]
                == if self.ganking {
                    json!(["Ganking"])
                } else {
                    json!([])
                }
    }

    fn legacy_trigger(&self, body: &[Value]) -> Value {
        let mut event = Map::from_iter([
            ("kind".into(), json!("play_card")),
            ("player".into(), json!("actor")),
            ("played_card".into(), self.played.legacy()),
        ]);
        if self.resolution.requires_live_source() {
            event.insert("requires_live_source".into(), json!(true));
        }
        if self.resolution.tracks_source() {
            event.insert("track_source_since".into(), json!(true));
        }
        json!({"op":"RegisterAbility", "args":{"kind":"triggered", "event":event, "then":body}})
    }
}

#[derive(Default)]
struct PlayedCard {
    card_type: Option<&'static str>,
    card_only: bool,
    exclude_source: bool,
    printed_energy: Option<u32>,
    printed_power: Option<u32>,
    paid_energy: Option<u32>,
    ordinal: Option<u16>,
}

impl PlayedCard {
    fn legacy(&self) -> Value {
        let mut filter = Map::new();
        for (name, value) in [
            ("kind", json!(self.card_type)),
            (
                "card_only",
                self.card_only.then_some(json!(true)).unwrap_or(Value::Null),
            ),
            (
                "exclude_source",
                self.exclude_source
                    .then_some(json!(true))
                    .unwrap_or(Value::Null),
            ),
            ("minimum_printed_energy", json!(self.printed_energy)),
            ("minimum_printed_power", json!(self.printed_power)),
            ("minimum_paid_energy", json!(self.paid_energy)),
            ("ordinal", json!(self.ordinal)),
        ] {
            if !value.is_null() {
                filter.insert(name.into(), value);
            }
        }
        Value::Object(filter)
    }

    fn typed(&self) -> CompletedPlayFilter {
        CompletedPlayFilter {
            card_type: self.card_type.map(str::to_owned),
            card_only: self.card_only,
            exclude_source: self.exclude_source,
            minimum_printed: [
                ("energy", self.printed_energy),
                ("power", self.printed_power),
            ]
            .into_iter()
            .filter_map(|(stat, amount)| {
                Some(PrintedThreshold {
                    stat: stat.into(),
                    minimum: amount?,
                })
            })
            .collect(),
            minimum_paid: self
                .paid_energy
                .into_iter()
                .map(|minimum| PaidResourceThreshold {
                    resource: "energy".into(),
                    minimum,
                })
                .collect(),
            ordinal: self.ordinal,
            ..CompletedPlayFilter::default()
        }
    }
}

enum Resolution {
    Boost(i32),
    BoostAndReady(i32),
    Ready,
    Draw,
}

impl Resolution {
    fn requires_live_source(&self) -> bool {
        matches!(self, Self::Boost(_) | Self::BoostAndReady(_))
    }

    fn tracks_source(&self) -> bool {
        matches!(self, Self::Ready | Self::BoostAndReady(_))
    }

    fn legacy_body(&self) -> Vec<Value> {
        let boost = |delta: i32| {
            json!({"op":"ModifyStat", "args":{
                "delta":delta, "duration":"end_of_turn", "stat":"might", "targets":"source"
            }})
        };
        let ready =
            || json!({"op":"CallRule", "args":{"rule":"riftbound.ready", "objects":"$source"}});
        match *self {
            Self::Boost(delta) => vec![boost(delta)],
            Self::BoostAndReady(delta) => vec![boost(delta), ready()],
            Self::Ready => vec![ready()],
            Self::Draw => vec![json!({"op":"Draw", "args":{"count":1, "player":"actor"}})],
        }
    }
}

fn board_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::AnyOf {
                filters: ["base", "battlefield"]
                    .into_iter()
                    .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                    .collect(),
            },
        ],
    }
}

fn ganking_interceptor() -> Value {
    json!({"op":"RegisterInterceptor", "args":{
        "condition":{"target":"source"}, "event":"riftbound.keyword_query",
        "modify":{"add_keywords":[{"name":"Ganking"}]}, "source":"source"
    }})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(source: &str, predicate: Value, resolution: Resolution, ganking: bool) -> LegacySlot {
        let mut event = json!({"kind":"play_card", "player":"actor", "played_card":predicate});
        if resolution.requires_live_source() {
            event["requires_live_source"] = json!(true);
        }
        if resolution.tracks_source() {
            event["track_source_since"] = json!(true);
        }
        let mut instructions = Vec::new();
        if ganking {
            instructions.push(ganking_interceptor());
        }
        instructions.push(json!({"op":"RegisterAbility", "args":{
            "kind":"triggered", "event":event, "then":resolution.legacy_body()
        }}));
        LegacySlot {
            card_id: "riftbound:fixture".into(),
            revision_id: "fixture".into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: source.into(),
            instructions,
            metadata: json!({
                "compiler":"play_observer", "domains":["mind"], "energy":3, "hidden":false,
                "keywords":if ganking { vec!["Ganking"] } else { Vec::new() }, "kind":"unit",
                "might":3, "permanent_runtime_version":10, "power":0, "timing":"normal"
            }),
            program_sha256: None,
        }
    }

    fn lower_fixture(slot: &LegacySlot) -> Result<Option<Effect>, Unsupported> {
        lower(slot, &slot.metadata, &slot.instructions, "rules-0")
    }

    #[test]
    fn matches_all_seven_frozen_observers_and_keeps_their_source_policies() {
        let cases = [
            (
                DARIUS,
                json!({"card_only":true, "ordinal":2}),
                Resolution::BoostAndReady(2),
                true,
            ),
            (
                LUX,
                json!({"kind":"spell", "minimum_printed_energy":5}),
                Resolution::Boost(3),
                true,
            ),
            (PIT_CREW, json!({"kind":"gear"}), Resolution::Ready, false),
            (
                RELUCTANT_LEADER,
                json!({"exclude_source":true, "kind":"unit"}),
                Resolution::Boost(2),
                true,
            ),
            (
                REVNA,
                json!({"kind":"spell", "minimum_paid_energy":4}),
                Resolution::Ready,
                false,
            ),
            (
                SANCTUM,
                json!({"card_only":true, "minimum_printed_energy":7}),
                Resolution::Ready,
                false,
            ),
            (
                YORDLE,
                json!({"card_only":true, "minimum_printed_power":2}),
                Resolution::Draw,
                false,
            ),
        ];
        for (text, predicate, resolution, guards_whole_body) in cases {
            let slot = slot(text, predicate.clone(), resolution, text == REVNA);
            let Effect::Triggered {
                event,
                body,
                active_zones,
                condition,
                ..
            } = lower_fixture(&slot).unwrap().unwrap()
            else {
                panic!("expected a triggered effect: {text}")
            };
            assert_eq!(active_zones, ["base", "battlefield"]);
            assert!(condition.is_none());
            assert!(matches!(event.player, Some(PlayerExpr::Actor {})));
            assert!(event.subject.is_none());
            let filter = event.completed_play.unwrap();
            assert_eq!(filter.card_type.as_deref(), predicate["kind"].as_str());
            assert_eq!(filter.card_only, predicate["card_only"] == true);
            assert_eq!(filter.exclude_source, predicate["exclude_source"] == true);
            assert_eq!(filter.ordinal.map(u64::from), predicate["ordinal"].as_u64());
            assert_eq!(
                filter
                    .minimum_printed
                    .iter()
                    .map(|item| (item.stat.as_str(), u64::from(item.minimum)))
                    .collect::<Vec<_>>(),
                [
                    ("energy", predicate["minimum_printed_energy"].as_u64()),
                    ("power", predicate["minimum_printed_power"].as_u64())
                ]
                .into_iter()
                .filter_map(|(stat, amount)| Some((stat, amount?)))
                .collect::<Vec<_>>()
            );
            assert_eq!(
                filter
                    .minimum_paid
                    .iter()
                    .map(|item| (item.resource.as_str(), u64::from(item.minimum)))
                    .collect::<Vec<_>>(),
                predicate["minimum_paid_energy"]
                    .as_u64()
                    .into_iter()
                    .map(|amount| ("energy", amount))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                matches!(body.as_slice(), [Instruction::Branch { .. }]),
                guards_whole_body
            );
        }
    }

    #[test]
    fn rejects_lost_source_tracking_changed_predicates_and_unhandled_metadata() {
        let pit = || slot(PIT_CREW, json!({"kind":"gear"}), Resolution::Ready, false);
        let mut changed = pit();
        changed.instructions[0]["args"]["event"]
            .as_object_mut()
            .unwrap()
            .remove("track_source_since");
        assert!(lower_fixture(&changed).is_err());

        let mut changed = pit();
        changed.instructions[0]["args"]["event"]["played_card"]["card_only"] = json!(true);
        assert!(lower_fixture(&changed).is_err());

        let mut changed = pit();
        changed.metadata["activation_entry"] = json!({});
        assert!(lower_fixture(&changed).is_err());

        let mut changed = pit();
        changed.source_text =
            "When you play a card from [Hidden], give me +2 :rb_might: this turn.".into();
        assert!(lower_fixture(&changed).unwrap().is_none());
    }

    #[test]
    fn preserves_the_separate_printed_keyword_registration() {
        let mut revna = slot(
            REVNA,
            json!({"kind":"spell", "minimum_paid_energy":4}),
            Resolution::Ready,
            true,
        );
        assert!(lower_fixture(&revna).unwrap().is_some());
        revna.instructions[0]["args"]["condition"]["target"] = json!("other");
        assert!(lower_fixture(&revna).is_err());
        revna.instructions.remove(0);
        assert!(lower_fixture(&revna).is_err());
    }
}
