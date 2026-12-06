//! Whole signed slots that observe combat wins and battlefield scoring.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, TriggerCapture},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{Unsupported, hand::lower_discard_from_hand, source::LegacySlot};

const ENFORCER: &str = "riftbound:corrupt-enforcer";
const ENFORCER_REVISION: &str = "faadb7bba3c47d40fdbda812f9efb7f6c8781d5edc5b15e9c0b848b7b65cd1ca";

#[derive(Clone, Copy)]
enum Observer {
    Executioner,
    Demacia,
    Shen,
    Enforcer,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    text: &'static str,
    observer: Observer,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:glorious-executioner",
        revision: "a043ce2d3567d21adb468c0e4244341b5d0e26b562986ee6fb3d3bcb6be2fb47",
        program: "efdcadc4ccb8e66abd5a5afcfdd3813837d99f05d290087ba7d91e0658ee7708",
        text: "When you win a combat, draw 1. _(You win if only your units remain after combat.)_",
        observer: Observer::Executioner,
    },
    Pin {
        card: "riftbound:might-of-demacia-starter",
        revision: "30334b89293180132da8b17ada2e21d9f6637983527aba48e8cc893ddbfd40ba",
        program: "56f32457b1bf22bd36bb813ee4e50b541e4e096931f1826afac59558c59bcf37",
        text: "When you conquer, if you have 4+ units at that battlefield, draw 2.",
        observer: Observer::Demacia,
    },
    Pin {
        card: "riftbound:shen-scourge-of-shadows",
        revision: "24e301965c35b8f921c5f01c8fa45e3a7a8698644a5599f3f77b4e3b1027a29d",
        program: "df495999a246136239e6da995966ec87ea1b020a0aa14189c6032e71750b0bcb",
        text: "When I hold, if there is exactly one other unit you control here, draw 1.",
        observer: Observer::Shen,
    },
    Pin {
        card: ENFORCER,
        revision: ENFORCER_REVISION,
        program: "3730c2e2069a9fd0dd6fc1c83c9c69290c1cc564df04f0776501e1180ac8f985",
        text: "When I move to a battlefield, discard 1.\nWhen I win a combat, draw 1.",
        observer: Observer::Enforcer,
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Vec<Effect>>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.text
        || slot.metadata != pin.observer.metadata()
        || slot.instructions != pin.observer.legacy_instructions()
        || !pin.observer.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "ability.combat_observer",
            "the signed observer, body or effective gameplay changed",
        ));
    }
    pin.observer.effects().map(Some)
}

impl Observer {
    fn metadata(self) -> Value {
        match self {
            Self::Executioner => json!({"compiler":"trigger_clauses","domains":["fury","chaos"],
                "energy":0,"hidden":false,"keywords":[],"kind":"legend","might":null,
                "permanent_definition":{"kind":"legend","triggers":[permanent(
                    json!({"anchor":"object","kind":"combat_win"}),1)]},"permanent_schema_version":1,
                "permanent_sha256":"2c618e2c5ba049c3905f4fe75221101151d8e325769c4a005752c7554d935139",
                "power":0,"timing":"normal","trigger_clause_runtime_version":1}),
            Self::Demacia => json!({"compiler":"trigger_clauses","domains":["body","order"],
                "energy":0,"hidden":false,"keywords":[],"kind":"legend","might":null,
                "permanent_definition":{"kind":"legend","triggers":[permanent(
                    json!({"anchor":"object","kind":"conquer","min_friendly_units":4,
                        "observer_source":"legend","player":"actor"}),2)]},"permanent_schema_version":1,
                "permanent_sha256":"d826aa2b7d478903ebc8afcf9d1e13c9bbd1cdb351c466faf4d851ac1ca8f2b9",
                "power":0,"timing":"normal","trigger_clause_runtime_version":2}),
            Self::Shen => json!({"compiler":"trigger_predicates","domains":["calm"],"energy":5,
                "hidden":false,"keywords":[],"kind":"unit","might":6,
                "permanent_definition":{"kind":"unit","triggers":[permanent(
                    json!({"anchor":"unit","kind":"hold","predicate":other_unit_predicate()}),1)]},
                "permanent_runtime_version":7,"permanent_schema_version":1,
                "permanent_sha256":"3c5210257e14779dc0eac9a71cb87ce092dfcc2b08fdec6b86f81b90d614b299",
                "power":1,"timing":"normal"}),
            Self::Enforcer => {
                json!({"compiler":"shared_declaration","domains":["chaos"],"energy":3,
                "hidden":false,"keywords":[],"kind":"unit","might":4,"power":1,
                "shared_declaration":{"card_id":ENFORCER,"clauses":[
                    {"abilities":[{"actions":[{"count":1,"operation":"discard"}],"event":{"destination_kind":"battlefield","kind":"move","scope":"source"}}],"end":40,"start":0},
                    {"abilities":[{"actions":[{"count":1,"operation":"draw"}],"event":{"kind":"combat_win","scope":"source"}}],"end":69,"start":41}],
                    "revision_id":ENFORCER_REVISION,"slot":"rules","source_sha256":"197de1c2553bc76fe58a9c22621cb34995fdc4975d8dd755fe80c91f9c049f3a"},
                "shared_declaration_version":1,"timing":"normal"})
            }
        }
    }

    fn legacy_instructions(self) -> Vec<Value> {
        match self {
            Self::Executioner => vec![register(
                json!({"kind":"combat_win","object":"source"}),
                legacy_draw(1),
            )],
            Self::Demacia => vec![register(
                json!({"kind":"conquer","min_friendly_units":4,
                "object":"source","observer_source":"legend","player":"actor"}),
                legacy_draw(2),
            )],
            Self::Shen => vec![register(
                json!({"kind":"hold","predicate":other_unit_predicate(),"unit":"source"}),
                legacy_draw(1),
            )],
            Self::Enforcer => vec![
                register(
                    json!({"destination_kind":"battlefield","kind":"move","unit":"source"}),
                    json!({"op":"CallRule","args":discard_operands()}),
                ),
                register(json!({"kind":"combat_win","unit":"source"}), legacy_draw(1)),
            ],
        }
    }

    fn matches_gameplay(self, payload: &Value) -> bool {
        let (kind, domains, energy, power, might) = match self {
            Self::Executioner => ("legend", &["fury", "chaos"][..], None, None, None),
            Self::Demacia => ("legend", &["body", "order"][..], None, None, None),
            Self::Shen => ("unit", &["calm"][..], Some(5), Some(1), Some(6)),
            Self::Enforcer => ("unit", &["chaos"][..], Some(3), Some(1), Some(4)),
        };
        payload["card_types"] == json!([kind])
            && payload["domains"] == json!(domains)
            && payload["cost"] == json!({"energy":energy,"power":power})
            && payload["stats"] == json!({"might":might,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["token_card_ids"] == json!([])
            && payload
                .get("keywords")
                .is_none_or(|value| value == &json!([]))
    }

    fn effects(self) -> Result<Vec<Effect>, Unsupported> {
        Ok(match self {
            Self::Executioner => vec![trigger(
                "rules-win",
                "legend",
                event("combat_win", None),
                Some(own_legend()),
                draw(1),
            )],
            Self::Demacia => vec![trigger(
                "rules-conquer",
                "legend",
                event("battlefield_conquer", Some(four_at_scoring_site())),
                Some(own_legend()),
                draw(2),
            )],
            Self::Shen => vec![trigger(
                "rules-hold",
                "battlefield",
                event("hold", Some(hold_with_one_ally())),
                None,
                draw(1),
            )],
            Self::Enforcer => {
                let mut moved = event("move", Some(source()));
                moved.to = Some(ZoneExpr::ZoneKind {
                    zone: "battlefield".into(),
                });
                // Movement actor can differ when another player moves the unit.
                // The captured controller still performs the mandatory discard.
                moved.player = None;
                let args = discard_operands();
                let operands = args.as_object().expect("fixed discard operands");
                vec![
                    trigger(
                        "rules-move",
                        "battlefield",
                        moved,
                        None,
                        lower_discard_from_hand(operands)?,
                    ),
                    trigger(
                        "rules-win",
                        "battlefield",
                        event("combat_member_win", Some(source())),
                        None,
                        draw(1),
                    ),
                ]
            }
        })
    }
}

fn permanent(event: Value, count: i32) -> Value {
    json!({"event":event,"then":[legacy_draw(count)]})
}

fn register(event: Value, instruction: Value) -> Value {
    json!({"op":"RegisterAbility","args":{"event":event,"kind":"triggered","then":[instruction]}})
}

fn legacy_draw(count: i32) -> Value {
    json!({"args":{"count":count,"player":"actor"},"op":"Draw"})
}

fn discard_operands() -> Value {
    json!({"rule":"riftbound.discard_from_hand","count":1,"player":"actor"})
}

fn other_unit_predicate() -> Value {
    json!({"comparison":"eq","count":1,"metric":"other_friendly_units_here"})
}

fn trigger(
    id: &str,
    zone: &str,
    event: EventFilter,
    condition: Option<BoolExpr>,
    body: Instruction,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: vec![zone.into()],
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: Vec::new(),
        condition,
        usage_limit: None,
        body: vec![body],
    }
}

fn event(event: &str, subject: Option<FilterExpr>) -> EventFilter {
    EventFilter {
        event: event.into(),
        player: Some(PlayerExpr::Actor {}),
        subject,
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn four_at_scoring_site() -> FilterExpr {
    // The scoring event identifies the battlefield card, whose site can differ
    // from the source Legend's zone. Lock the count when capturing the trigger.
    let site = ZoneExpr::Associated {
        entity: EntityExpr::RootCandidate {},
        relation: "site".into(),
    };
    FilterExpr::All {
        filters: vec![
            kind("battlefield"),
            FilterExpr::Compare {
                comparison: Comparison::GreaterOrEqual {},
                left: friendly_units_in(site, false),
                right: IntExpr::Constant { value: 4 },
            },
        ],
    }
}

fn hold_with_one_ally() -> FilterExpr {
    let site = ZoneExpr::EntityZone {
        entity: EntityExpr::SelfEntity {},
    };
    FilterExpr::All {
        filters: vec![
            source(),
            FilterExpr::Compare {
                comparison: Comparison::Equal {},
                left: friendly_units_in(site, true),
                right: IntExpr::Constant { value: 1 },
            },
        ],
    }
}

fn friendly_units_in(zone: ZoneExpr, other: bool) -> IntExpr {
    let mut filters = vec![kind("unit"), controlled_by_actor()];
    if other {
        filters.push(FilterExpr::Not {
            filter: Box::new(source()),
        });
    }
    IntExpr::Count {
        entities: EntitySetExpr::ZoneMembers {
            zone,
            filter: Box::new(FilterExpr::All { filters }),
        },
    }
}

fn own_legend() -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(FilterExpr::All {
            filters: vec![
                kind("legend"),
                controlled_by_actor(),
                FilterExpr::InZone {
                    zone: ZoneExpr::Owned {
                        zone: "legend".into(),
                        owner: PlayerExpr::Actor {},
                    },
                },
            ],
        }),
    }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn controlled_by_actor() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn draw(amount: i32) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::Draw {
            player: PlayerExpr::Actor {},
            count: IntExpr::Constant { value: amount },
        }),
        bind: None,
    }
}
