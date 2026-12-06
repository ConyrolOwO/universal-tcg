//! Whole V136 XP activations with ordinary targets, resource costs and deferred delivery.

use serde_json::{Value, json};

use crate::{
    ir::{
        declarations::{
            Cost, CostBundle, CostStage, Effect, EventFilter, GrantDuration, ObjectCostAction,
            TargetSpec, TimingOverride, TriggerCapture,
        },
        expr::{
            BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr,
            ZoneExpr,
        },
        instructions::{Instruction, Intent, KeywordGrant, MoveReason, Orientation},
    },
    v136::{Unsupported, source::LegacySlot},
};

const XP: &str = "experience";
const TARGET: &str = "target";
const BOARD_ZONES: [&str; 2] = ["base", "battlefield"];

#[derive(Clone, Copy)]
enum Family {
    Keeper,
    Megatusk,
    Voidreaver,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    source_sha: &'static str,
    source: &'static str,
    kind: &'static str,
    domains: &'static [&'static str],
    energy: i32,
    might: Option<i32>,
    mentions: &'static [&'static str],
    family: Family,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:keeper-of-the-hammer",
        revision: "38ecd7ac6d439ed346406799f1faae649415009bf0796a80c674f5cc9c5576c4",
        program: "7ca26d488c37481ff23915b63d4cdd2a69a6a6c9bea1f3751a841f000a6f3695",
        source_sha: "0ed23d06484eaf38742336c91d08199e14c40692099a00873d4215fbf4b6810e",
        source: "When you hold, gain 1 XP.\nSpend 3 XP, :rb_exhaust:: Draw 1.",
        kind: "legend",
        domains: &["body", "order"],
        energy: 0,
        might: None,
        mentions: &[],
        family: Family::Keeper,
    },
    Pin {
        card: "riftbound:megatusk",
        revision: "3b1ccc195b25e99bcfea11808a935df511aedabc7382727f95e307d87af90884",
        program: "1b4f9e13ddcad7b0e4ba09bc9f9fc7b57b0887ab7bff1e769fd5b05809713029",
        source_sha: "a385c88f2d25ba093652768915ab3ad6780cf519d21a6480f1bb9d712ef49e1a",
        source: "Spend 3 XP: Give your units here [Ganking] this turn. _(We can move from battlefield to battlefield.)_",
        kind: "unit",
        domains: &["chaos"],
        energy: 6,
        might: Some(6),
        mentions: &["Ganking"],
        family: Family::Megatusk,
    },
    Pin {
        card: "riftbound:voidreaver",
        revision: "6682017f39cde47ce921c9c62d29e73c1b64d0ea846de111db3b12f2c6e65bb9",
        program: "0d533f5219b8a052d94a0ba39e17e1be4d4fcd4ac730e26ff1891f4b0dc23c62",
        source_sha: "612863734a793b8b008c264303cd02e0cfedad6ad36a3b160525ccbf4334a32e",
        source: concat!(
            "When you win a combat, gain 1 XP.\n",
            "Spend 1 XP, :rb_exhaust:: [Buff] a unit.\n",
            "Spend 2 XP, :rb_exhaust:: Move an exhausted friendly unit from a battlefield to its base."
        ),
        kind: "legend",
        domains: &["body", "chaos"],
        energy: 0,
        might: None,
        mentions: &["Buff"],
        family: Family::Voidreaver,
    },
];

pub(in crate::v136) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Vec<Effect>>, Unsupported> {
    let Some(pin) = pin(slot) else {
        return Ok(None);
    };
    if !pin.matches(slot, gameplay) {
        return Err(Unsupported::new(
            "ability.experience_activation",
            "the signed declaration, source program or effective gameplay differs from the audited profile",
        ));
    }
    Ok(Some(pin.family.effects()))
}

pub(in crate::v136) fn verified_mentions(
    slot: &LegacySlot,
    gameplay: &Value,
) -> &'static [&'static str] {
    pin(slot)
        .filter(|pin| pin.matches(slot, gameplay))
        .map_or(&[], |pin| pin.mentions)
}

fn pin(slot: &LegacySlot) -> Option<&'static Pin> {
    PINS.iter().find(|pin| pin.card == slot.card_id)
}

impl Pin {
    fn matches(&self, slot: &LegacySlot, gameplay: &Value) -> bool {
        slot.status == "executable"
            && slot.slot == "rules"
            && slot.revision_id == self.revision
            && slot.program_sha256.as_deref() == Some(self.program)
            && slot.source_text == self.source
            && slot.metadata == self.metadata()
            && slot.instructions == self.family.tape()
            && self.matches_gameplay(gameplay)
    }

    fn metadata(&self) -> Value {
        json!({"activation_entry":null,"compiler":"shared_declaration","domains":self.domains,
            "energy":self.energy,"hidden":false,"keywords":self.mentions,"kind":self.kind,
            "might":self.might,"power":0,"shared_declaration":{"card_id":self.card,
                "clauses":self.family.clauses(),"introduced":89,"revision_id":self.revision,
                "slot":"rules","source_sha256":self.source_sha},"shared_declaration_version":21,
            "timing":"normal","xp_activation":true})
    }

    fn matches_gameplay(&self, payload: &Value) -> bool {
        let keywords = self.mentions.iter().map(|name| json!({
            "name":name,"source_listed":true,"is_cost_keyword":false,"is_card_modifier":*name == "Ganking",
            "occurrences":[{"slot":"rules","argument":"","parameters":null}]
        })).collect::<Vec<_>>();
        let energy = (self.energy != 0).then_some(self.energy);
        let token_ids = match self.family {
            Family::Voidreaver => &["riftbound:buff", "riftbound:xp-tracker"][..],
            _ => &["riftbound:xp-tracker"][..],
        };
        payload["card_types"] == json!([self.kind])
            && payload["domains"] == json!(self.domains)
            && payload["cost"] == json!({"energy":energy,"power":null})
            && payload["stats"] == json!({"might":self.might,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["token_card_ids"] == json!(token_ids)
            && if keywords.is_empty() {
                payload
                    .get("keywords")
                    .is_none_or(|value| value == &json!([]))
            } else {
                payload["keywords"] == json!(keywords)
            }
    }
}

fn activate_clause(start: u16, end: u16, action: &str, xp: i32) -> Value {
    json!({"start":start,"end":end,"abilities":[{"xp_payment":{"operation":"activate","action":action,"xp":xp}}]})
}

fn gain_clause(end: u16, event: &str) -> Value {
    json!({"start":0,"end":end,"abilities":[{"xp_payment":{"operation":"gain_on_event",
        "event":event,"count":1,"fee":null}}]})
}

fn gain_registration(event: &str) -> Value {
    json!({"op":"RegisterAbility","args":{"kind":"triggered","event":{
        "kind":event,"object":"source","observer_source":"legend","player":"actor"
    },"then":[{"op":"CallRule","args":{"rule":"riftbound.gain_experience","player":"actor","count":1}}]}})
}

fn activation_registration(
    action: &str,
    xp: i32,
    exhaust: bool,
    target: Option<Value>,
    instruction: Value,
) -> Value {
    let mut event = json!({"kind":"riftbound.activated","action":action,"timing":"normal",
        "cost":{"energy":0,"exhaust":exhaust,"power":{},"xp":xp}});
    if let Some(target) = target {
        event["effect_target"] = target;
    }
    json!({"op":"RegisterAbility","args":{"kind":"activated","event":event,"then":[instruction]}})
}

impl Family {
    fn clauses(self) -> Vec<Value> {
        match self {
            Self::Keeper => vec![gain_clause(25, "hold"), activate_clause(26, 59, "draw", 3)],
            Self::Megatusk => vec![activate_clause(0, 102, "grant_ganking_here", 3)],
            Self::Voidreaver => vec![
                gain_clause(33, "combat_win"),
                activate_clause(34, 74, "buff", 1),
                activate_clause(75, 164, "move", 2),
            ],
        }
    }

    fn tape(self) -> Vec<Value> {
        match self {
            Self::Keeper => vec![
                gain_registration("hold"),
                activation_registration(
                    "draw",
                    3,
                    true,
                    None,
                    json!({"op":"Draw","args":{"player":"actor","count":1}}),
                ),
            ],
            Self::Megatusk => vec![activation_registration(
                "grant_ganking_here",
                3,
                false,
                None,
                json!({"op":"CallRule","args":{"rule":"riftbound.grant_ganking_here"}}),
            )],
            Self::Voidreaver => vec![
                gain_registration("combat_win"),
                activation_registration(
                    "buff",
                    1,
                    true,
                    Some(json!({"location":"board","target_kind":"unit"})),
                    json!({"op":"CallRule","args":{"rule":"riftbound.buff","targets":"$target"}}),
                ),
                activation_registration(
                    "move",
                    2,
                    true,
                    Some(
                        json!({"controller":"actor","location":"battlefield","orientation":"exhausted","target_kind":"unit"}),
                    ),
                    json!({"op":"CallRule","args":{"rule":"riftbound.move_declared_unit",
                        "destination":"controller_base","target":"$target"}}),
                ),
            ],
        }
    }

    fn effects(self) -> Vec<Effect> {
        match self {
            Self::Keeper => vec![
                legend_award("rules-hold", "battlefield_hold"),
                Activation::LegendDraw.lower(),
            ],
            Self::Megatusk => vec![Activation::GankingHere.lower()],
            Self::Voidreaver => vec![
                legend_award("rules-combat-win", "combat_win"),
                Activation::Buff.lower(),
                Activation::ReturnToControllerBase.lower(),
            ],
        }
    }
}

fn legend_award(id: &str, event: &str) -> Effect {
    Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id: id.into(),
        active_zones: vec!["legend".into()],
        event: Box::new(EventFilter {
            event: event.into(),
            player: Some(PlayerExpr::Actor {}),
            subject: None,
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets: Vec::new(),
        condition: Some(matches_source(legend_site())),
        usage_limit: None,
        body: vec![emit(Intent::AddResource {
            player: PlayerExpr::Actor {},
            resource: XP.into(),
            count: constant(1),
        })],
    }
}

enum Activation {
    LegendDraw,
    GankingHere,
    Buff,
    ReturnToControllerBase,
}

impl Activation {
    fn lower(self) -> Effect {
        let (id, xp, targets, body) = match self {
            Self::LegendDraw => (
                "rules-draw",
                3,
                vec![],
                emit(Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: constant(1),
                }),
            ),
            Self::GankingHere => ("rules-ganking", 3, vec![], ganking_here()),
            Self::Buff => (
                "rules-buff",
                1,
                vec![target(FilterExpr::All {
                    filters: vec![board(), unit()],
                })],
                when_target_survives(Intent::AddCounters {
                    targets: recipients(),
                    counter: "buff".into(),
                    amount: constant(1),
                }),
            ),
            Self::ReturnToControllerBase => (
                "rules-battlefield-to-base",
                2,
                vec![target(FilterExpr::All {
                    filters: vec![
                        zone_kind("battlefield"),
                        unit(),
                        controlled_by_actor(),
                        FilterExpr::Orientation {
                            orientation: Orientation::Exhausted,
                        },
                    ],
                })],
                when_target_survives(Intent::Move {
                    cards: recipients(),
                    to: ZoneExpr::Owned {
                        zone: "base".into(),
                        owner: PlayerExpr::Controller {
                            entity: EntityExpr::Target {
                                bind: TARGET.into(),
                            },
                        },
                    },
                    position: None,
                    reason: Some(MoveReason::Relocate),
                    preserve_orientation: true,
                }),
            ),
        };
        let source_unit = matches!(self, Self::GankingHere);
        let (zones, site) = if source_unit {
            (
                board_zones(),
                FilterExpr::All {
                    filters: vec![
                        FilterExpr::AnyOf {
                            filters: vec![in_actor_zone("base"), zone_kind("battlefield")],
                        },
                        unit(),
                        controlled_by_actor(),
                    ],
                },
            )
        } else {
            (vec!["legend".into()], legend_site())
        };
        // Targets and Deflect are finalized before source costs. The host runs
        // state-based cleanup after queueing the paid ability and before priority.
        let mut payments = vec![Cost::Resource {
            payer: None,
            resource: XP.into(),
            amount: constant(xp),
        }];
        if !source_unit {
            payments.push(Cost::Object {
                action: ObjectCostAction::Exhaust {},
                candidates: FilterExpr::All {
                    filters: vec![
                        FilterExpr::Entity {
                            entity: EntityExpr::SelfEntity {},
                        },
                        FilterExpr::Orientation {
                            orientation: Orientation::Ready,
                        },
                    ],
                },
                count: [1, 1],
                bind: None,
            });
        }
        Effect::Activated {
            objects_before_targets: false,
            id: id.into(),
            active_zones: zones,
            timing: TimingOverride::Named {
                timing: "own_main_priority".into(),
            },
            allow_consumed_source: false,
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
            targets,
            condition: Some(matches_source(site)),
            usage_limit: None,
            body: vec![body],
        }
    }
}

fn ganking_here() -> Instruction {
    // Resolve against the originally captured entity in its current board zone.
    // This preserves same-object board movement and skips a lost incarnation.
    let live_unit = FilterExpr::All {
        filters: vec![board(), unit()],
    };
    guarded(
        matches_source(live_unit),
        Intent::GrantKeywords {
            targets: EntitySetExpr::ZoneMembers {
                zone: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                filter: Box::new(FilterExpr::All {
                    filters: vec![unit(), controlled_by_actor()],
                }),
            },
            grants: vec![KeywordGrant {
                keyword: "Ganking".into(),
                argument: None,
            }],
            active_zones: board_zones(),
            card_type: "unit".into(),
            duration: Box::new(GrantDuration::UntilEndOfTurn {}),
        },
    )
}

fn target(item_filter: FilterExpr) -> TargetSpec {
    TargetSpec {
        bind: TARGET.into(),
        count: [1, 1],
        item_filter,
        group_constraint: None,
    }
}

fn recipients() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn when_target_survives(intent: Intent) -> Instruction {
    guarded(
        BoolExpr::Compare {
            comparison: Comparison::GreaterOrEqual {},
            left: IntExpr::Count {
                entities: recipients(),
            },
            right: constant(1),
        },
        intent,
    )
}

fn guarded(condition: BoolExpr, intent: Intent) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then: vec![emit(intent)],
        otherwise: Vec::new(),
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn matches_source(filter: FilterExpr) -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(filter),
    }
}

fn legend_site() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            in_actor_zone("legend"),
            FilterExpr::CardType {
                card_type: "legend".into(),
            },
            controlled_by_actor(),
        ],
    }
}

fn in_actor_zone(zone: &str) -> FilterExpr {
    FilterExpr::InZone {
        zone: ZoneExpr::Owned {
            zone: zone.into(),
            owner: PlayerExpr::Actor {},
        },
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn board_zones() -> Vec<String> {
    BOARD_ZONES.map(String::from).to_vec()
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: BOARD_ZONES.map(zone_kind).to_vec(),
    }
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn controlled_by_actor() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}
