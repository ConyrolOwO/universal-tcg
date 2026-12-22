//! Complete V136 triggers with verified capture predicates and resolution guards.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{
        Cost, CostBundle, CostStage, Effect, EventFilter, GrantDuration, Modifier, PlayMode,
        StatOperation, TargetSpec, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, KeywordGrant, Orientation},
};

use super::{Unsupported, source::LegacySlot};

const BOARD: [&str; 2] = ["base", "battlefield"];
const TARGET: &str = "target";

#[derive(Clone, Copy)]
enum Profile {
    Dropboarder,
    Forsaken,
    Oasis,
    Sands,
    Temple,
    Spectral,
    Buhru,
    Monk,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    source: &'static str,
    profile: Profile,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:dropboarder",
        revision: "5e76db712eb6ae81f1396556b3c651287bd9c9bea7883de3ca259d0771b14a47",
        program: "a772922460b2c7854ecaffbd6f96f27d6a64534f8ca9296205e89f3348a151c4",
        source: "When you play me, if you control two or more gear, ready me.",
        profile: Profile::Dropboarder,
    },
    Pin {
        card: "riftbound:forsaken-baccai",
        revision: "3565b37546e9db29bc039e58532ba6f9a8b6d534f6d71ad282cc0cb1ef29eba2",
        program: "8ea78e5dd0bf0328c351d170c4368854de26e7336a68d1528b123ec3a0c6e834",
        source: "If you control fewer runes than an opponent at the start of your Beginning Phase, give me +1 :rb_might: this turn.",
        profile: Profile::Forsaken,
    },
    Pin {
        card: "riftbound:oasis-raider",
        revision: "eddf2ae2ba04b5393c64e1386093b46719d8d612d6f4f32044f5a735c6fb3b4a",
        program: "7cefac56cf0a79082902a9ff85c25326df49331d8e5a3e24ef88adcf683a3eac",
        source: "If you control fewer runes than an opponent at the start of your Beginning Phase, give me +2 :rb_might: and [Ganking] this turn. _(I can move from battlefield to battlefield.)_",
        profile: Profile::Oasis,
    },
    Pin {
        card: "riftbound:protective-sands",
        revision: "ca79922f9f3df5a4c0d36f15722bd95fedbb446013395388b8429fa0a7d01358",
        program: "9eaa70da29d129eaaab8d80852c5826b929ba1ff4768fefd9ce97f27a7afb824",
        source: "When you conquer here, if you control 4 or fewer runes, you may pay :rb_energy_1: to draw 1.",
        profile: Profile::Sands,
    },
    Pin {
        card: "riftbound:sunken-temple",
        revision: "4d1ebb6999794d817a794fc36ed16c1085d8f6e237675b4e3d6706601ff02596",
        program: "e0fed44377294995505696cb71b8de9ca936c6a11198147a14e3b98aa2175d91",
        source: "When you conquer here with one or more [Mighty] units, you may pay :rb_energy_1: to draw 1. _(A unit is Mighty while it has 5+ :rb_might:.)_",
        profile: Profile::Temple,
    },
    Pin {
        card: "riftbound:spectral-centaur",
        revision: "cc25f27b161e257a17ce85dc45c1a9357959584df9759d6f8e019cf4b8e536d2",
        program: "9d4b5e7f231aded0feb5238730c64b11b3c6c1f90ae221d4793846f20bdfecd0",
        source: "When another friendly unit dies, give me +2 :rb_might: this turn.",
        profile: Profile::Spectral,
    },
    Pin {
        card: "riftbound:buhru-captain",
        revision: "9c2b3f21624910024c95e7b254dbaebe85fe11103d793a63738016295c7e68ed",
        program: "4b3b0263fb791ac5974cc90233b44092b17a2ab660232ec5b5893cb604adbfd2",
        source: "When you play me, you may draw 1 or buff me. _(To buff a unit, give it a +1 :rb_might: buff if it doesn’t already have one.)_",
        profile: Profile::Buhru,
    },
    Pin {
        card: "riftbound:kinkou-monk",
        revision: "4270b3b980bc70d45151c0d0e4d1d5b99a7662ba95ce6aa987358ef7b181e7ba",
        program: "50889e121e34ba2a69dd0e51ff6647b3bc777784d92229726e8605f395b04c3a",
        source: "When you play me, buff up to two other friendly units.\n_(Each one that doesn’t have a buff gets a +1 :rb_might: buff.)_",
        profile: Profile::Monk,
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Vec<Effect>>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if !pin.matches(slot, gameplay) {
        return Err(Unsupported::new(
            "ability.capture_predicate",
            "the signed observer, instructions or effective gameplay changed",
        ));
    }
    Ok(Some(vec![pin.profile.lower()]))
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    PINS.iter()
        .find(|pin| pin.matches(slot, gameplay))
        .map_or(&[], |pin| pin.profile.mentions())
}

impl Pin {
    fn matches(&self, slot: &LegacySlot, gameplay: &Value) -> bool {
        slot.card_id == self.card
            && slot.slot == "rules"
            && slot.status == "executable"
            && slot.revision_id == self.revision
            && slot.program_sha256.as_deref() == Some(self.program)
            && slot.source_text == self.source
            && slot.metadata == self.profile.metadata()
            && slot.instructions == [self.profile.registration()]
            && self.profile.matches_gameplay(gameplay)
    }
}

impl Profile {
    fn identity(self) -> (&'static str, &'static str, i32, i32, Option<i32>) {
        match self {
            Self::Dropboarder => ("unit", "mind", 4, 0, Some(4)),
            Self::Forsaken => ("unit", "fury", 2, 0, Some(2)),
            Self::Oasis => ("unit", "fury", 4, 0, Some(4)),
            Self::Sands | Self::Temple => ("battlefield", "colorless", 0, 0, None),
            Self::Spectral => ("unit", "mind", 6, 0, Some(5)),
            Self::Buhru => ("unit", "body", 3, 1, Some(3)),
            Self::Monk => ("unit", "body", 4, 1, Some(4)),
        }
    }

    fn mentions(self) -> &'static [&'static str] {
        match self {
            Self::Oasis => &["Ganking"],
            Self::Temple => &["Mighty"],
            _ => &[],
        }
    }

    fn metadata(self) -> Value {
        let (kind, domain, energy, power, might) = self.identity();
        let mut result = json!({"domains":[domain],"energy":energy,"hidden":false,"keywords":self.mentions(),
            "kind":kind,"might":might,"power":power,"timing":"normal"});
        match self {
            Self::Dropboarder | Self::Forsaken | Self::Oasis => {
                let (compiler, digest) = match self {
                    Self::Dropboarder => (
                        "trigger_composition",
                        "ca8679135178fe5ce7b1e8ed413204c279af342f2456d79a77bbd5fc7a09900a",
                    ),
                    Self::Forsaken => (
                        "phase_observer",
                        "61f4fc235b03fb2b2ca455c96f643102a45d8fe7bc1e874049cd807eeb61d65a",
                    ),
                    Self::Oasis => (
                        "phase_observer",
                        "b02f6fa78b5c1be153656dffdd4dae4c8c746e0ec010aa60bca04f22876a7bf5",
                    ),
                    _ => unreachable!("only permanent definitions enter this branch"),
                };
                let mut event = self.legacy_event();
                let source = event.as_object_mut().expect("fixed event").remove("object");
                debug_assert_eq!(source, Some(json!("source")));
                event["anchor"] = json!("object");
                result["compiler"] = json!(compiler);
                result["permanent_definition"] =
                    json!({"kind":kind,"triggers":[{"event":event,"then":[self.legacy_body()]}]});
                result["permanent_schema_version"] = json!(1);
                result["permanent_sha256"] = json!(digest);
                if matches!(self, Self::Dropboarder) {
                    result["accelerate"] = json!(false);
                    result["permanent_runtime_version"] = json!(8);
                } else {
                    result["phase_observer_runtime_version"] = json!(1);
                }
            }
            Self::Sands | Self::Temple | Self::Spectral | Self::Buhru | Self::Monk => {
                let (generation, requirements) = match self {
                    Self::Sands => (60, &["battlefield_context"][..]),
                    Self::Temple => (60, &["battlefield_context", "context_mighty"][..]),
                    Self::Spectral => (51, &["live_source"][..]),
                    Self::Buhru | Self::Monk => (47, &["buff"][..]),
                    _ => unreachable!("only reviewed effects enter this branch"),
                };
                result["compiler"] = json!("reviewed_effects");
                result["permanent_runtime_version"] = json!(26);
                result["reviewed_effect_introduced"] = json!(generation);
                result["reviewed_effect_requirements"] = json!(requirements);
            }
        }
        result
    }

    fn registration(self) -> Value {
        json!({"op":"RegisterAbility","args":{"event":self.legacy_event(),"kind":"triggered","then":[self.legacy_body()]}})
    }

    fn legacy_event(self) -> Value {
        match self {
            Self::Dropboarder => json!({"kind":"play_card","object":"source","predicate":{
                "comparison":"gte","count":2,"metric":"friendly_gear_count"},"track_source_since":true}),
            Self::Forsaken | Self::Oasis => json!({"capture_condition":"fewer_runes_than_opponent",
                "kind":"beginning_phase_observer","object":"source","phase_source_kind":"unit","requires_live_source":true}),
            Self::Sands | Self::Temple => {
                let predicate = if matches!(self, Self::Sands) {
                    json!({"kind":"max_controlled_runes","maximum":4})
                } else {
                    json!({"kind":"conquer_with_mighty"})
                };
                json!({"battlefield":"source","battlefield_condition":predicate,"kind":"conquer",
                    "optional_on_finalize":true,"trigger_fee":{"energy":1,"power":{}}})
            }
            Self::Spectral => {
                json!({"death_watch":{"controller":"actor","frequency":"each","scope":"board"},
                "kind":"unit_dies","requires_live_source":true,"track_source_since":true,"unit":"other"})
            }
            Self::Buhru => {
                json!({"kind":"play_card","object":"source","optional_on_finalize":true,"track_source_since":true})
            }
            Self::Monk => {
                json!({"effect_target":{"controller":"actor","exclude_source":true,"location":"board","target_kind":"unit"},
                "kind":"play_card","object":"source","target_count":[0,2],"track_source_since":true})
            }
        }
    }

    fn legacy_body(self) -> Value {
        let draw = json!({"op":"Draw","args":{"count":1,"player":"actor"}});
        match self {
            Self::Dropboarder => {
                json!({"op":"CallRule","args":{"rule":"riftbound.ready","objects":"$source"}})
            }
            Self::Forsaken | Self::Oasis => {
                let ganking = matches!(self, Self::Oasis);
                json!({"op":"CallRule","args":{"rule":"riftbound.phase_source_modifiers","ganking":ganking,
                    "might":1 + i32::from(ganking)}})
            }
            Self::Sands | Self::Temple => draw,
            Self::Spectral => {
                json!({"op":"ModifyStat","args":{"delta":2,"duration":"end_of_turn","stat":"might","targets":"source"}})
            }
            Self::Buhru => json!({"op":"ChooseOption","args":{"player":"actor","options":[
                {"id":"draw","then":[draw]},
                {"id":"buff","then":[{"op":"CallRule","args":{"rule":"riftbound.buff","targets":"source"}}]}]}}),
            Self::Monk => {
                json!({"op":"CallRule","args":{"rule":"riftbound.buff","targets":"$target"}})
            }
        }
    }

    fn matches_gameplay(self, payload: &Value) -> bool {
        let (kind, domain, energy, power, might) = self.identity();
        let nullable = |number| (number != 0).then_some(number);
        let tokens = if matches!(self, Self::Buhru | Self::Monk) {
            &["riftbound:buff"][..]
        } else {
            &[][..]
        };
        let keywords = self
            .mentions()
            .iter()
            .map(|name| {
                json!({"name":name,"source_listed":true,
            "is_cost_keyword":false,"is_card_modifier":true,
            "occurrences":[{"slot":"rules","argument":"","parameters":null}]})
            })
            .collect::<Vec<_>>();
        payload["card_types"] == json!([kind])
            && payload["domains"] == json!([domain])
            && payload["cost"] == json!({"energy":nullable(energy),"power":nullable(power)})
            && payload["stats"] == json!({"might":might,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["token_card_ids"] == json!(tokens)
            && if keywords.is_empty() {
                payload
                    .get("keywords")
                    .is_none_or(|value| value == &json!([]))
            } else {
                payload["keywords"] == json!(keywords)
            }
    }

    fn lower(self) -> Effect {
        let mut site = board_zones();
        let mut targets = Vec::new();
        let mut finalization_cost = None;
        let (id, event, condition, optional, body) = match self {
            Self::Dropboarder => {
                let mut entered = event("play_card", Some(source()));
                entered.condition = Some(compare(
                    Comparison::GreaterOrEqual {},
                    count(matching(FilterExpr::All {
                        filters: vec![board(), kind("gear"), actor_control()],
                    })),
                    integer(2),
                ));
                (
                    "rules-ready",
                    entered,
                    None,
                    false,
                    vec![only_live_source(vec![emit(Intent::SetOrientation {
                        target: EntityExpr::SelfEntity {},
                        orientation: Orientation::Ready,
                    })])],
                )
            }
            Self::Forsaken | Self::Oasis => {
                let mut beginning = event("beginning_phase_start", None);
                beginning.player = Some(PlayerExpr::Actor {});
                beginning.condition = Some(BoolExpr::All {
                    conditions: vec![
                        matches_source(actor_board_unit()),
                        opponent_controls_more_runes(),
                    ],
                });
                let ganking = matches!(self, Self::Oasis);
                let mut effects = vec![might_bonus(1 + i32::from(ganking))];
                if ganking {
                    effects.push(emit(Intent::GrantKeywords {
                        targets: source_set(),
                        grants: vec![KeywordGrant {
                            keyword: "Ganking".into(),
                            argument: None,
                        }],
                        active_zones: board_zones(),
                        card_type: "unit".into(),
                        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                    }));
                }
                (
                    "rules-beginning",
                    beginning,
                    None,
                    false,
                    vec![only_live_source(effects)],
                )
            }
            Self::Sands | Self::Temple => {
                site = vec!["battlefields".into()];
                let mut conquer = event("battlefield_conquer", Some(source()));
                conquer.player = Some(PlayerExpr::Actor {});
                conquer.condition = Some(if matches!(self, Self::Sands) {
                    compare(
                        Comparison::LessOrEqual {},
                        rune_count(PlayerExpr::Actor {}),
                        integer(4),
                    )
                } else {
                    mighty_at_source_site()
                });
                finalization_cost = Some(CostBundle {
                    stages: vec![CostStage {
                        payments: vec![Cost::Resource {
                            payer: None,
                            resource: "energy".into(),
                            amount: integer(1),
                        }],
                    }],
                });
                ("rules-conquer", conquer, None, true, vec![draw_one()])
            }
            Self::Spectral => {
                let deaths = event(
                    "unit_dies",
                    Some(FilterExpr::All {
                        filters: vec![board(), kind("unit"), actor_control(), other_than_source()],
                    }),
                );
                (
                    "rules-death",
                    deaths,
                    Some(matches_source(actor_board_unit())),
                    false,
                    vec![only_live_source(vec![might_bonus(2)])],
                )
            }
            Self::Buhru => (
                "rules-choice",
                event("play_card", Some(source())),
                None,
                true,
                vec![choose_draw_or_buff()],
            ),
            Self::Monk => {
                targets.push(TargetSpec {
                    bind: TARGET.into(),
                    count: [0, 2],
                    group_constraint: None,
                    item_filter: FilterExpr::All {
                        filters: vec![board(), kind("unit"), actor_control(), other_than_source()],
                    },
                });
                let recipients = EntitySetExpr::Target {
                    bind: TARGET.into(),
                };
                let present = compare(
                    Comparison::Greater {},
                    count(recipients.clone()),
                    integer(0),
                );
                (
                    "rules-buff",
                    event("play_card", Some(source())),
                    None,
                    false,
                    vec![branch(present, vec![buff(recipients)])],
                )
            }
        };
        Effect::Triggered {
            player_target: None,
            zone_target: None,
            id: id.into(),
            active_zones: site,
            event: Box::new(event),
            capture: TriggerCapture::Current,
            keyword: None,
            optional,
            chooser: optional.then_some(PlayerExpr::Actor {}),
            finalization_cost,
            targets,
            condition,
            usage_limit: None,
            body,
        }
    }
}

fn event(event: &str, subject: Option<FilterExpr>) -> EventFilter {
    EventFilter {
        event: event.into(),
        player: None,
        subject,
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn opponent_controls_more_runes() -> BoolExpr {
    // A player with strictly more runes must control at least one rune. Scan
    // those witnesses instead of assuming there is exactly one other seat.
    // RootCandidate remains that outer rune during both nested counts.
    let witness = FilterExpr::All {
        filters: vec![
            zone("runes"),
            kind("rune"),
            FilterExpr::Not {
                filter: Box::new(actor_control()),
            },
            FilterExpr::Compare {
                comparison: Comparison::Greater {},
                left: rune_count(PlayerExpr::Controller {
                    entity: EntityExpr::RootCandidate {},
                }),
                right: rune_count(PlayerExpr::Actor {}),
            },
        ],
    };
    compare(Comparison::Greater {}, count(matching(witness)), integer(0))
}

pub(super) fn rune_count(player: PlayerExpr) -> IntExpr {
    count(matching(FilterExpr::All {
        filters: vec![
            zone("runes"),
            kind("rune"),
            FilterExpr::ControlledBy { player },
        ],
    }))
}

fn mighty_at_source_site() -> BoolExpr {
    let members = EntitySetExpr::ZoneMembers {
        zone: ZoneExpr::Associated {
            relation: "site".into(),
            entity: EntityExpr::SelfEntity {},
        },
        filter: Box::new(FilterExpr::All {
            filters: vec![
                kind("unit"),
                actor_control(),
                FilterExpr::Compare {
                    comparison: Comparison::GreaterOrEqual {},
                    left: IntExpr::DerivedStat {
                        entity: EntityExpr::CurrentTarget {},
                        stat: "might".into(),
                    },
                    right: integer(5),
                },
            ],
        }),
    };
    compare(Comparison::Greater {}, count(members), integer(0))
}

fn choose_draw_or_buff() -> Instruction {
    let mode = |id: &str, instruction| PlayMode {
        chain_target: None,
        declared_zone: None,
        id: id.into(),
        condition: None,
        additional_cost: None,
        targets: Vec::new(),
        body: vec![instruction],
    };
    Instruction::ChooseMode {
        player: PlayerExpr::Actor {},
        modes: vec![
            mode("draw", draw_one()),
            mode("buff", only_live_source(vec![buff(source_set())])),
        ],
        bind: None,
    }
}

fn draw_one() -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn might_bonus(value: i32) -> Instruction {
    emit(Intent::AddModifier {
        target: EntityExpr::SelfEntity {},
        layer: "add_might".into(),
        modifier: Box::new(Modifier::Stat {
            stat: "might".into(),
            operation: StatOperation::Add {},
            amount: integer(value),
        }),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn buff(targets: EntitySetExpr) -> Instruction {
    emit(Intent::AddCounters {
        targets,
        counter: "buff".into(),
        amount: integer(1),
    })
}

fn only_live_source(body: Vec<Instruction>) -> Instruction {
    branch(
        matches_source(FilterExpr::All {
            filters: vec![board(), kind("unit")],
        }),
        body,
    )
}

fn actor_board_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![board(), kind("unit"), actor_control()],
    }
}

fn branch(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise: Vec::new(),
    }
}

fn compare(comparison: Comparison, left: IntExpr, right: IntExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right,
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn matching(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(filter),
    }
}

fn count(entities: EntitySetExpr) -> IntExpr {
    IntExpr::Count { entities }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn matches_source(filter: FilterExpr) -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(filter),
    }
}

fn other_than_source() -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(source()),
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn source_set() -> EntitySetExpr {
    EntitySetExpr::Entities {
        entities: vec![EntityExpr::SelfEntity {}],
    }
}

fn actor_control() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn zone(name: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: name.into() }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: BOARD.map(zone).to_vec(),
    }
}

fn board_zones() -> Vec<String> {
    BOARD.map(String::from).to_vec()
}
