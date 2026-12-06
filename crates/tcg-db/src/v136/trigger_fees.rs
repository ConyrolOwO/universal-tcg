//! Signed V136 optional triggers that pay ordinary costs before announcement.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostStage, Effect, EventFilter, GrantDuration,
        ObjectCostAction, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, KeywordGrant, Orientation},
};

use super::{
    Unsupported,
    instructions::lower_body_with_targets,
    linked_exits::{gold_template, queue_gold},
    resource_gear::GOLD,
    source::LegacySlot,
};

const REAPER: &str = "riftbound:baccai-reaper";
const ROSE: &str = "riftbound:blood-rose";
const GLOOMIST: &str = "riftbound:gloomist";
const HALL: &str = "riftbound:hall-of-legends";
const HOARD: &str = "riftbound:treasure-hoard";
const XP: &str = "experience";
const BOARD: [&str; 2] = ["base", "battlefield"];
const ROSE_REVISION: &str = "164ae2bfd2d1b8400ab34b4fa8862f10d6d59b96c5a3cb350aead8ede7519816";
const ROSE_SOURCE_SHA: &str = "b27a9c0b46e922e5adc5a51bd4d73d77aa610aa636f92d8d8669958fdcdd87a0";

#[derive(Clone, Copy)]
enum Profile {
    Reaper,
    Rose,
    Gloomist,
    Hall,
    Hoard,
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
        card: REAPER,
        revision: "6ca89263fb5dee36070ca81a02cc2a1ff45ac776ab48a95e9774e1ea8797d79c",
        program: "75561c58f72258402c6aa1800e7f9ba0cf1d0622e299a03a230cd8472f739639",
        source: "When I attack, you may pay :rb_rune_fury: to give me [Assault 2] this turn. _(+2 :rb_might: while I’m an attacker.)_",
        profile: Profile::Reaper,
    },
    Pin {
        card: ROSE,
        revision: ROSE_REVISION,
        program: "795a495738f26304e55d2099c23294b82fb18b15000bdf6ce17abd87c0ab460b",
        source: "When you play a unit, you may pay :rb_energy_1: to gain 1 XP.\nSpend 3 XP, :rb_exhaust:: Ready a unit.",
        profile: Profile::Rose,
    },
    Pin {
        card: GLOOMIST,
        revision: "8c9cbb5e12500d28345aafa394e0c92a8e720be134d85d0427e1236d01ae3716",
        program: "304da6d74297172d86aa538d05ff690c34d94cc15ce69f5b39b57b2e55e5caf0",
        source: "When you or an ally hold, you may exhaust me to draw 1.",
        profile: Profile::Gloomist,
    },
    Pin {
        card: HALL,
        revision: "7f1b20e372b4ab43be5409161673f8a1efb53a22611302d1f91d224ebfbc5a5b",
        program: "cbe55cc31f84ebe4e16cad928a212353cccad2e2b4387e509a02545f1360939f",
        source: "When you conquer here, you may pay :rb_energy_1: to ready your legend.",
        profile: Profile::Hall,
    },
    Pin {
        card: HOARD,
        revision: "e5562332e3db22b5c6e44f98d806e67d9d65ff4afaa3a439ed4de42c5e90bd35",
        program: "68a66e61bd8f7d952299ad0fe313e851ff214e8fe15c4c8a9141ea917d19e3d5",
        source: "When you conquer here, you may pay :rb_energy_1: to play a Gold gear token exhausted.",
        profile: Profile::Hoard,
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
            "ability.trigger_finalization_cost",
            "the frozen trigger, finalization cost or effective gameplay changed",
        ));
    }

    let mut effects = vec![pin.profile.trigger()];
    if matches!(pin.profile, Profile::Rose) {
        effects.push(blood_rose_activation()?);
    }
    Ok(Some(effects))
}

pub(super) fn requires_gold(slot: &LegacySlot) -> bool {
    slot.card_id == HOARD
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if PINS
        .iter()
        .any(|pin| pin.card == REAPER && pin.matches(slot, gameplay))
    {
        &["Assault"]
    } else {
        &[]
    }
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
            && slot.instructions == self.profile.tape()
            && self.profile.matches_gameplay(gameplay)
    }
}

impl Profile {
    fn metadata(self) -> Value {
        match self {
            Self::Reaper => json!({"compiler":"reviewed_effects","domains":["fury"],"energy":3,
                "hidden":false,"keywords":["Assault"],"kind":"unit","might":4,
                "permanent_runtime_version":26,"power":1,"reviewed_effect_introduced":59,
                "reviewed_effect_requirements":["fee_attack"],"timing":"normal"}),
            Self::Rose => {
                json!({"activation_entry":null,"compiler":"shared_declaration","domains":["body"],
                "energy":1,"hidden":false,"keywords":[],"kind":"gear","might":null,"power":0,
                "shared_declaration":{"card_id":ROSE,"clauses":[
                    {"abilities":[{"xp_payment":{"count":1,"event":"play_unit","fee":{"energy":1,"power":{}},"operation":"gain_on_event"}}],"end":61,"start":0},
                    {"abilities":[{"xp_payment":{"action":"ready","operation":"activate","xp":3}}],"end":101,"start":62}],
                    "introduced":89,"revision_id":ROSE_REVISION,"slot":"rules","source_sha256":ROSE_SOURCE_SHA},
                "shared_declaration_version":21,"timing":"normal","xp_activation":true})
            }
            Self::Gloomist => {
                json!({"compiler":"trigger_clauses","domains":["calm","chaos"],"energy":0,
                "hidden":false,"keywords":[],"kind":"legend","might":null,
                "permanent_definition":{"kind":"legend","triggers":[{
                    "event":{"anchor":"object","kind":"hold","observer_source":"legend",
                        "optional_on_finalize":true,"player":"actor","trigger_fee":{"energy":0,"exhaust_source":true,"power":{}}},
                    "then":[{"args":{"count":1,"player":"actor"},"op":"Draw"}]}]},
                "permanent_schema_version":1,"permanent_sha256":"5d36fffcba234a65ff3a87f3313bb73e3d0c0b672215fcb4e5212ab6388d9625",
                "power":0,"timing":"normal","trigger_clause_runtime_version":2})
            }
            Self::Hall => json!({"compiler":"reviewed_effects","domains":["colorless"],"energy":0,
                "hidden":false,"keywords":[],"kind":"battlefield","might":null,
                "permanent_runtime_version":26,"power":0,"reviewed_effect_introduced":60,
                "reviewed_effect_requirements":["battlefield_context","context_ready_legend"],"timing":"normal"}),
            Self::Hoard => json!({"compiler":"reviewed_effects","domains":["colorless"],"energy":0,
                "gear_token_templates":{"Gold":gold_template()},"hidden":false,"keywords":[],
                "kind":"battlefield","might":null,"permanent_runtime_version":26,"power":0,
                "reviewed_effect_introduced":59,"reviewed_effect_requirements":[],"timing":"normal"}),
        }
    }

    fn tape(self) -> Vec<Value> {
        let energy = json!({"energy":1,"power":{}});
        let conquer = json!({"battlefield":"source","kind":"conquer","optional_on_finalize":true,"trigger_fee":energy});
        let (event, instruction) = match self {
            Self::Reaper => (
                json!({"kind":"attack","optional_on_finalize":true,"track_source_since":true,
                    "trigger_fee":{"energy":0,"power":{"fury":1}},"unit":"source"}),
                json!({"op":"CallRule","args":{"duration":"end_of_turn","keywords":[{"name":"Assault","value":2}],
                    "rule":"riftbound.grant_trigger_source_keywords"}}),
            ),
            Self::Rose => (
                json!({"kind":"play_card","object":"source","observer_source":"gear","optional_on_finalize":true,
                    "played_card":{"kind":"unit"},"player":"actor","trigger_fee":energy}),
                json!({"op":"CallRule","args":{"count":1,"player":"actor","rule":"riftbound.gain_experience"}}),
            ),
            Self::Gloomist => (
                json!({"kind":"hold","object":"source","observer_source":"legend","optional_on_finalize":true,
                    "player":"actor","trigger_fee":{"energy":0,"exhaust_source":true,"power":{}}}),
                json!({"op":"Draw","args":{"count":1,"player":"actor"}}),
            ),
            Self::Hall => (
                conquer,
                json!({"op":"CallRule","args":{"player":"actor","rule":"riftbound.ready_legend"}}),
            ),
            Self::Hoard => (
                conquer,
                json!({"op":"CallRule","args":{"count":1,"location":"actor.base","player":"actor",
                "ready":false,"rule":"riftbound.play_gear_tokens","token":gold_template()}}),
            ),
        };
        let mut instructions = vec![
            json!({"op":"RegisterAbility","args":{"event":event,"kind":"triggered","then":[instruction]}}),
        ];
        if matches!(self, Self::Rose) {
            instructions.push(json!({"op":"RegisterAbility","args":{"event":{
                "action":"ready","cost":{"energy":0,"exhaust":true,"power":{},"xp":3},
                "effect_target":{"location":"board","target_kind":"unit"},"kind":"riftbound.activated","timing":"normal"
            },"kind":"activated","then":[blood_rose_ready()]}}));
        }
        instructions
    }

    fn matches_gameplay(self, payload: &Value) -> bool {
        let (kind, domains, energy, power, might, tokens) = match self {
            Self::Reaper => ("unit", &["fury"][..], Some(3), Some(1), Some(4), &[][..]),
            Self::Rose => (
                "gear",
                &["body"][..],
                Some(1),
                None,
                None,
                &["riftbound:xp-tracker"][..],
            ),
            Self::Gloomist => ("legend", &["calm", "chaos"][..], None, None, None, &[][..]),
            Self::Hall => ("battlefield", &["colorless"][..], None, None, None, &[][..]),
            Self::Hoard => (
                "battlefield",
                &["colorless"][..],
                None,
                None,
                None,
                &[GOLD][..],
            ),
        };
        payload["card_types"] == json!([kind])
            && payload["domains"] == json!(domains)
            && payload["cost"] == json!({"energy":energy,"power":power})
            && payload["stats"] == json!({"might":might,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["token_card_ids"] == json!(tokens)
            && if matches!(self, Self::Reaper) {
                payload["keywords"]
                    == json!([{"name":"Assault","source_listed":true,"is_cost_keyword":false,
                    "is_card_modifier":true,"occurrences":[{"slot":"rules","argument":"2","parameters":{"kind":"amount","value":2}}]}])
            } else {
                payload
                    .get("keywords")
                    .is_none_or(|value| value == &json!([]))
            }
    }

    fn trigger(self) -> Effect {
        let (event, zones, subject, condition, completed_play, cost, body) = match self {
            Self::Reaper => (
                "attack",
                vec!["battlefield".into()],
                Some(source()),
                None,
                None,
                resource("power_fury", 1),
                grant_assault(),
            ),
            Self::Rose => (
                "completed_play",
                board_zones(),
                None,
                Some(blood_rose_observer()),
                Some(CompletedPlayFilter {
                    card_type: Some("unit".into()),
                    ..CompletedPlayFilter::default()
                }),
                resource("energy", 1),
                emit(Intent::AddResource {
                    player: PlayerExpr::Actor {},
                    resource: XP.into(),
                    count: count(1),
                }),
            ),
            Self::Gloomist => (
                "battlefield_hold",
                vec!["legend".into()],
                None,
                Some(matches_source(own_legend())),
                None,
                exhaust_source(own_legend()),
                emit(Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: count(1),
                }),
            ),
            Self::Hall => (
                "battlefield_conquer",
                vec!["battlefields".into()],
                Some(source()),
                None,
                None,
                resource("energy", 1),
                ready_each(legends_to_ready()),
            ),
            Self::Hoard => (
                "battlefield_conquer",
                vec!["battlefields".into()],
                Some(source()),
                None,
                None,
                resource("energy", 1),
                queue_gold(PlayerExpr::Actor {}, 1),
            ),
        };
        Effect::Triggered {
            id: "rules-optional-fee".into(),
            active_zones: zones,
            event: Box::new(EventFilter {
                event: event.into(),
                player: Some(PlayerExpr::Actor {}),
                subject,
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play,
            }),
            capture: TriggerCapture::Current,
            keyword: None,
            optional: true,
            chooser: Some(PlayerExpr::Actor {}),
            player_target: None,
            zone_target: None,
            finalization_cost: Some(bundle(vec![cost])),
            targets: Vec::new(),
            condition,
            usage_limit: None,
            body: vec![body],
        }
    }
}

fn blood_rose_observer() -> BoolExpr {
    // A controlled, unattached gear on the board can capture a completed unit
    // or token play. Resolution only needs the captured player.
    BoolExpr::All {
        conditions: vec![
            matches_source(FilterExpr::All {
                filters: vec![board(), kind("gear"), controlled_by_actor()],
            }),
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
                right: count(0),
            },
        ],
    }
}

fn blood_rose_activation() -> Result<Effect, Unsupported> {
    let site = FilterExpr::All {
        filters: vec![
            FilterExpr::AnyOf {
                filters: vec![
                    FilterExpr::InZone {
                        zone: actor_zone("base"),
                    },
                    zone_kind("battlefield"),
                ],
            },
            kind("gear"),
            controlled_by_actor(),
        ],
    };
    let targets = vec![TargetSpec {
        bind: "target".into(),
        count: [1, 1],
        item_filter: FilterExpr::All {
            filters: vec![board(), kind("unit")],
        },
        group_constraint: None,
    }];
    let body = lower_body_with_targets(&[blood_rose_ready()], &targets)?;
    Ok(Effect::Activated {
        id: "rules-ready".into(),
        active_zones: board_zones(),
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: bundle(vec![resource(XP, 3), exhaust_source(site.clone())]),
        targets,
        condition: Some(matches_source(site)),
        usage_limit: None,
        body,
    })
}

fn blood_rose_ready() -> Value {
    json!({"op":"CallRule","args":{"objects":"$target","rule":"riftbound.ready"}})
}

fn grant_assault() -> Instruction {
    // The temporary keyword combines with other numeric Assault grants. It is
    // available while the original incarnation is still a board unit.
    Instruction::Branch {
        condition: Box::new(matches_source(FilterExpr::All {
            filters: vec![board(), kind("unit")],
        })),
        then: vec![emit(Intent::GrantKeywords {
            targets: EntitySetExpr::Entities {
                entities: vec![EntityExpr::SelfEntity {}],
            },
            grants: vec![KeywordGrant {
                keyword: "Assault".into(),
                argument: Some(count(2)),
            }],
            active_zones: board_zones(),
            card_type: "unit".into(),
            duration: Box::new(GrantDuration::UntilEndOfTurn {}),
        })],
        otherwise: Vec::new(),
    }
}

fn legends_to_ready() -> EntitySetExpr {
    EntitySetExpr::ZoneMembers {
        zone: actor_zone("legend"),
        filter: Box::new(FilterExpr::All {
            filters: vec![
                kind("legend"),
                controlled_by_actor(),
                FilterExpr::Orientation {
                    orientation: Orientation::Exhausted,
                },
            ],
        }),
    }
}

fn ready_each(entities: EntitySetExpr) -> Instruction {
    const LEGEND: &str = "legend-to-ready";
    Instruction::ForEach {
        entities,
        bind: LEGEND.into(),
        body: vec![emit(Intent::SetOrientation {
            target: EntityExpr::Register {
                name: LEGEND.into(),
            },
            orientation: Orientation::Ready,
        })],
    }
}

fn exhaust_source(site: FilterExpr) -> Cost {
    Cost::Object {
        action: ObjectCostAction::Exhaust {},
        candidates: FilterExpr::All {
            filters: vec![
                source(),
                site,
                FilterExpr::Orientation {
                    orientation: Orientation::Ready,
                },
            ],
        },
        count: [1, 1],
        bind: None,
    }
}

fn resource(resource: &str, amount: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: count(amount),
    }
}

fn bundle(payments: Vec<Cost>) -> CostBundle {
    CostBundle {
        stages: vec![CostStage { payments }],
    }
}

fn own_legend() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::InZone {
                zone: actor_zone("legend"),
            },
            kind("legend"),
            controlled_by_actor(),
        ],
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn controlled_by_actor() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: BOARD.map(zone_kind).to_vec(),
    }
}

fn board_zones() -> Vec<String> {
    BOARD.map(String::from).to_vec()
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn matches_source(filter: FilterExpr) -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(filter),
    }
}

fn count(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
