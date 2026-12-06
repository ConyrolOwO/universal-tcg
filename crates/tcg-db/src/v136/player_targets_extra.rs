//! Beginning and Ending Step observers verified against the frozen V136 release.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, TargetSpec, TriggerCapture},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{Unsupported, source::LegacySlot};

const TARGET: &str = "target";

#[derive(Clone, Copy)]
enum Profile {
    MushroomPouch,
    DarkChild,
    Sona,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    text: &'static str,
    profile: Profile,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:mushroom-pouch",
        revision: "c1d75792592db1e45432a731cb290afac62475608c016f401c6892a2d62dff5b",
        program: "a23bb4aa476435924c7cfefac4cb1e7d4a8b09c9d2d1d8c2e9b208b0b909563e",
        text: "At the start of your Beginning Phase, if you control a facedown card at a battlefield, draw 1.",
        profile: Profile::MushroomPouch,
    },
    Pin {
        card: "riftbound:dark-child-starter",
        revision: "b437a16c3aed28183db4c071e1417e1951a83010f2808179819ebe82c8a58da7",
        program: "3a1cabf475d316092d34364217863c2e95ba4adcb67f88c689d9dbea798b1d75",
        text: "At the end of your turn, ready up to 2 runes.",
        profile: Profile::DarkChild,
    },
    Pin {
        card: "riftbound:sona-harmonious",
        revision: "f2dc81927b43fd2ffc73e6309dfc2d46b3ce689c6855df2ed4ddda97b22f3dee",
        program: "c6e65788495cd62aea5c70e99bff57fd2c088062cc42a513fd5d82d449822e4d",
        text: "At the end of your turn, if I’m at a battlefield, ready up to 4 friendly runes.",
        profile: Profile::Sona,
    },
];

pub(super) fn lower(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Effect>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.text
        || slot.metadata != pin.metadata()
        || slot.instructions != [pin.profile.registration()]
        || !pin.profile.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "ability.phase_observer",
            "the signed phase observer or effective gameplay differs from the audited profile",
        ));
    }
    Ok(Some(pin.profile.lower()))
}

impl Pin {
    fn metadata(&self) -> Value {
        let profile = self.profile;
        let (kind, domains, energy, power, might) = profile.identity();
        let mut metadata = json!({"domains":domains,"energy":energy,"hidden":false,
            "keywords":[],"kind":kind,"might":might,"power":power,"timing":"normal"});
        match profile {
            Profile::MushroomPouch => {
                let mut event = profile.legacy_event();
                event.as_object_mut().expect("known event").remove("object");
                event["anchor"] = json!("object");
                metadata["compiler"] = json!("phase_observer");
                metadata["permanent_definition"] = json!({"kind":kind,"triggers":[{"event":event,"then":[profile.legacy_body()]}]});
                metadata["permanent_schema_version"] = json!(1);
                metadata["permanent_sha256"] =
                    json!("7e2ee7a634b803c68b6dbff8bf8206fe4c50c8b71f30b26549823076030cbaa0");
                metadata["phase_observer_runtime_version"] = json!(1);
            }
            Profile::DarkChild | Profile::Sona => {
                let (end, sha, friendly, maximum) = if matches!(profile, Profile::Sona) {
                    (
                        79,
                        "2cd4aaf1ec20530a69e583a4d068c2e06b2503903e82f2cde123d45213d6041e",
                        true,
                        4,
                    )
                } else {
                    (
                        45,
                        "223039b25137d7fb61ada0b65c6c17bfaff4178e8767cbc1c4fbc56fe13b7928",
                        false,
                        2,
                    )
                };
                metadata["compiler"] = json!("shared_declaration");
                metadata["ending_step_observer"] = json!(true);
                metadata["shared_declaration_version"] = json!(24);
                metadata["shared_declaration"] = json!({
                    "card_id":self.card, "clauses":[{"abilities":[{"ending_step":{
                        "operation":"ready_runes","friendly":friendly,"maximum":maximum
                    }}],"start":0,"end":end}],"introduced":92,"revision_id":self.revision,
                    "slot":"rules","source_sha256":sha
                });
            }
        }
        metadata
    }
}

impl Profile {
    fn identity(self) -> (&'static str, &'static [&'static str], u8, u8, Option<u8>) {
        match self {
            Self::MushroomPouch => ("gear", &["mind"], 2, 0, None),
            Self::DarkChild => ("legend", &["fury", "chaos"], 0, 0, None),
            Self::Sona => ("unit", &["calm"], 4, 1, Some(4)),
        }
    }

    fn matches_gameplay(self, payload: &Value) -> bool {
        let (kind, domains, energy, power, might) = self.identity();
        let positive = |value: u8| (value != 0).then_some(value);
        payload["card_types"] == json!([kind])
            && payload["domains"] == json!(domains)
            && payload["cost"] == json!({"energy":positive(energy),"power":positive(power)})
            && payload["stats"] == json!({"might":might,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["token_card_ids"] == json!([])
            && payload
                .get("keywords")
                .is_none_or(|keywords| keywords == &json!([]))
    }

    fn registration(self) -> Value {
        json!({"op":"RegisterAbility","args":{"event":self.legacy_event(),
            "kind":"triggered","then":[self.legacy_body()]}})
    }

    fn legacy_event(self) -> Value {
        match self {
            Self::MushroomPouch => json!({"kind":"beginning_phase_observer","object":"source",
                "phase_source_kind":"gear","capture_condition":"controls_facedown_at_battlefield"}),
            Self::DarkChild => json!({"kind":"ending_step","object":"source",
                "observer_source":"legend","player":"actor","target_count":[0,2],
                "effect_target":{"target_kind":"rune"}}),
            Self::Sona => json!({"kind":"ending_step","object":"source",
                "observer_source":"unit","player":"actor","source_at_battlefield":true,
                "target_count":[0,4],"effect_target":{"target_kind":"rune","controller":"actor"}}),
        }
    }

    fn legacy_body(self) -> Value {
        match self {
            Self::MushroomPouch => json!({"op":"Draw","args":{"count":1,"player":"actor"}}),
            Self::DarkChild | Self::Sona => json!({"op":"CallRule","args":{
                "rule":"riftbound.ready_ending_runes","targets":"$target"
            }}),
        }
    }

    fn lower(self) -> Effect {
        let (kind, ..) = self.identity();
        let (id, event, sites, mut filters, targets, intent) = match self {
            Self::MushroomPouch => (
                "rules-beginning",
                "beginning_phase_start",
                vec!["base".into(), "battlefield".into()],
                vec![FilterExpr::AnyOf {
                    filters: vec![zone_kind("base"), zone_kind("battlefield")],
                }],
                Vec::new(),
                Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: IntExpr::Constant { value: 1 },
                },
            ),
            Self::DarkChild | Self::Sona => {
                let (zone, source_filter, maximum, friendly) = if matches!(self, Self::Sona) {
                    ("battlefield", zone_kind("battlefield"), 4, true)
                } else {
                    (
                        "legend",
                        FilterExpr::InZone {
                            zone: ZoneExpr::Owned {
                                zone: "legend".into(),
                                owner: PlayerExpr::Actor {},
                            },
                        },
                        2,
                        false,
                    )
                };
                (
                    "rules-ending",
                    "ending_step",
                    vec![zone.into()],
                    vec![source_filter],
                    vec![rune_targets(maximum, friendly)],
                    Intent::SetGroupOrientation {
                        targets: EntitySetExpr::Filtered {
                            entities: Box::new(EntitySetExpr::Target {
                                bind: TARGET.into(),
                            }),
                            filter: Box::new(FilterExpr::Orientation {
                                orientation: Orientation::Exhausted,
                            }),
                        },
                        orientation: Orientation::Ready,
                    },
                )
            }
        };
        filters.push(card_type(kind));
        filters.push(controlled_by_actor());
        let source_at_capture = BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All { filters }),
        };
        // The private cover zones represented by 'concealed' belong to battlefields.
        // Evaluate only a count at the phase boundary. The resulting chain item
        // can resolve after either the source or a facedown card has left play.
        let condition = if matches!(self, Self::MushroomPouch) {
            BoolExpr::All {
                conditions: vec![source_at_capture, controls_facedown_card()],
            }
        } else {
            source_at_capture
        };
        Effect::Triggered {
            id: id.into(),
            active_zones: sites,
            event: Box::new(EventFilter {
                event: event.into(),
                player: Some(PlayerExpr::Actor {}),
                subject: None,
                from: None,
                to: None,
                condition: Some(condition),
                require_last_timing: false,
                completed_play: None,
            }),
            capture: TriggerCapture::Current,
            keyword: None,
            optional: false,
            chooser: None,
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            targets,
            condition: None,
            usage_limit: None,
            body: vec![Instruction::EmitIntent {
                intent: Box::new(intent),
                bind: None,
            }],
        }
    }
}

fn rune_targets(maximum: u16, friendly: bool) -> TargetSpec {
    // Ready Runes are legal targets. Resolution filters the surviving
    // references to exhausted Runes while preserving their declaration order.
    let mut filters = vec![card_type("rune"), zone_kind("runes")];
    if friendly {
        filters.push(controlled_by_actor());
    }
    TargetSpec {
        bind: TARGET.into(),
        count: [0, maximum],
        item_filter: FilterExpr::All { filters },
        group_constraint: None,
    }
}

fn controls_facedown_card() -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count {
            entities: EntitySetExpr::Matching {
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        zone_kind("concealed"),
                        controlled_by_actor(),
                        FilterExpr::Orientation {
                            orientation: Orientation::FaceDown,
                        },
                    ],
                }),
            },
        },
        right: IntExpr::Constant { value: 0 },
    }
}

fn controlled_by_actor() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn card_type(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(pin: &Pin) -> (LegacySlot, Value) {
        let (kind, domains, energy, power, might) = pin.profile.identity();
        (
            LegacySlot {
                card_id: pin.card.into(),
                instructions: vec![pin.profile.registration()],
                metadata: pin.metadata(),
                program_sha256: Some(pin.program.into()),
                revision_id: pin.revision.into(),
                slot: "rules".into(),
                source_text: pin.text.into(),
                status: "executable".into(),
            },
            json!({"card_types":[kind],"domains":domains,"cost":{
                "energy":(energy > 0).then_some(energy),"power":(power > 0).then_some(power)
            },"stats":{"might":might,"might_bonus":null},"effect_constraints":{},"token_card_ids":[]}),
        )
    }

    #[test]
    fn mushroom_checks_the_hidden_cover_at_capture_and_only_draws_at_resolution() {
        let (slot, payload) = fixture(&PINS[0]);
        let lowered = serde_json::to_value(lower(&slot, &payload).unwrap().unwrap()).unwrap();
        assert_eq!(lowered["event"]["event"], "beginning_phase_start");
        assert_eq!(lowered["event"]["player"]["kind"], "actor");
        assert_eq!(
            lowered["event"]["condition"]["conditions"][1]["left"]["entities"]["filter"]["filters"],
            json!([{"kind":"zone_kind","zone":"concealed"},
                {"kind":"controlled_by","player":{"kind":"actor"}},
                {"kind":"orientation","orientation":"face_down"}])
        );
        assert!(lowered["condition"].is_null());
        assert_eq!(lowered["targets"], json!([]));
        assert_eq!(lowered["optional"], false);
        assert_eq!(lowered["body"][0]["intent"]["kind"], "draw");
        assert_eq!(lowered["body"][0]["intent"]["count"]["value"], 1);
    }

    #[test]
    fn ending_observers_declare_distinct_rune_scopes_before_the_atomic_ready() {
        for (pin, maximum, source_zone, filter_count) in
            [(&PINS[1], 2, "legend", 2), (&PINS[2], 4, "battlefield", 3)]
        {
            let (slot, payload) = fixture(pin);
            let lowered = serde_json::to_value(lower(&slot, &payload).unwrap().unwrap()).unwrap();
            assert_eq!(lowered["event"]["event"], "ending_step");
            assert_eq!(lowered["active_zones"], json!([source_zone]));
            assert_eq!(lowered["optional"], false);
            assert!(lowered["condition"].is_null());
            assert_eq!(lowered["targets"][0]["count"], json!([0, maximum]));
            let filters = lowered["targets"][0]["item_filter"]["filters"]
                .as_array()
                .unwrap();
            assert_eq!(filters.len(), filter_count);
            assert_eq!(filters[0]["card_type"], "rune");
            assert_eq!(filters[1]["zone"], "runes");
            if filter_count == 3 {
                assert_eq!(filters[2]["kind"], "controlled_by");
            }
            let intent = &lowered["body"][0]["intent"];
            assert_eq!(intent["kind"], "set_group_orientation");
            assert_eq!(intent["orientation"], "ready");
            assert_eq!(
                intent["targets"],
                json!({"kind":"filtered","entities":{"kind":"target","bind":TARGET},
                    "filter":{"kind":"orientation","orientation":"exhausted"}})
            );
        }
    }

    #[test]
    fn requires_the_complete_frozen_tape_and_matching_gameplay() {
        let (mut slot, mut payload) = fixture(&PINS[2]);
        payload["cost"]["energy"] = json!(3);
        assert!(lower(&slot, &payload).is_err());
        payload["cost"]["energy"] = json!(4);
        slot.instructions[0]["args"]["event"]["target_count"] = json!([0, 5]);
        assert!(lower(&slot, &payload).is_err());
        (slot, payload) = fixture(&PINS[1]);
        slot.metadata["ending_step_observer"] = json!(false);
        assert!(lower(&slot, &payload).is_err());
        slot.card_id = "riftbound:different".into();
        assert!(lower(&slot, &payload).unwrap().is_none());
    }
}
