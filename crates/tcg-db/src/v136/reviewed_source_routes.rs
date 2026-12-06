//! V136 entry movement bound to the original source and the announced unit.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, CostOverride, Effect, EventFilter, GrantDuration, PlayGrant, PlaySpec,
        TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{DirectedMove, Instruction, Intent, MoveReason},
};

use super::{LegacySlot, Unsupported, hidden, reviewed_deploy_gear};

const MECHANISM: &str = "ability.reviewed_source_routes";
const TARGET: &str = "target";
const MEMBER: &str = "member";

#[derive(Clone, Copy, Eq, PartialEq)]
enum Profile {
    Tideturner,
    HuntingBlind,
}

struct Pin {
    card: &'static str,
    profile: Profile,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:hunting-blind",
        profile: Profile::HuntingBlind,
        revision: "e12454dfbb99a434310bc7afd960d8d71af1c6e31357d0210e74073cf32d9fd5",
        source: "cf94ec75f218929205c6950518e80f71795e545ad25b9afa774db66fdb08dbff",
        program: "893354b1a66db529641fd75ec88b5f83fe19989cb3ed59ffd049d4ff0f219e37",
        metadata: "3990f0b74c385d28272f866f7e0f8053a888ab75b80f9cca3aeb194d3037fbd6",
        gameplay: "1aa3e47adced09a80f5750af508fc4d216f655c71e0b560cc02ce6dc731c32a2",
    },
    Pin {
        card: "riftbound:tideturner",
        profile: Profile::Tideturner,
        revision: "7ef23312832ce6aa67ce26ce603bbdc0989bc197507a515c2abc4bd375b20d8b",
        source: "4ac9cc13fbd415d979c8933efccb677855724712590b78435e681d591df1c6a4",
        program: "6c0cfacb706ef58add373eb046e82b27f9779efddd4ca3c8f74cc82f19f6c626",
        metadata: "f2c5d2e6225062192b50c6487bd4d141be7cfcd8497052ec781cada8d9f0acc9",
        gameplay: "ffcd983fc0b136401f15cae27e24926cdcd2a12d46738652816be0073a924537",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Profile>, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(None);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json_digest(&slot.instructions, pin.program)
        || !matches_json_digest(&slot.metadata, pin.metadata)
        || !matches_json_digest(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the signed source, entry registration, movement tape or gameplay changed",
        ));
    }
    Ok(Some(pin.profile))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if matches!(verified(slot, gameplay), Ok(Some(Profile::HuntingBlind))) {
        &["Shield"]
    } else {
        &[]
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    if profile == Profile::HuntingBlind {
        card.effects
            .push(reviewed_deploy_gear::deploy_opponent_hold());
        card.static_abilities
            .push(reviewed_deploy_gear::local_keyword("Shield", Some(2)));
    } else {
        if card.play.is_some() {
            return Err(Unsupported::new(
                MECHANISM,
                "an earlier slot defines play routes",
            ));
        }
        card.play = Some(hidden_unit_play());
    }
    card.effects.push(entry_movement(profile));
    Ok(true)
}

fn entry_movement(profile: Profile) -> Effect {
    let source_kind = if profile == Profile::HuntingBlind {
        "gear"
    } else {
        "unit"
    };
    let zones = if profile == Profile::Tideturner {
        vec!["base".into(), "battlefield".into()]
    } else {
        vec!["battlefield".into()]
    };
    let receipt = CompletedPlayFilter {
        card_type: Some(source_kind.into()),
        card_only: true,
        ..CompletedPlayFilter::default()
    };
    let player = if profile == Profile::Tideturner {
        PlayerExpr::Actor {}
    } else {
        PlayerExpr::Opponent {
            player: Box::new(PlayerExpr::Actor {}),
        }
    };

    Effect::Triggered {
        id: "rules-entry-move".into(),
        active_zones: zones.clone(),
        event: Box::new(EventFilter {
            event: "completed_play_before_observers".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(FilterExpr::Entity { entity: source() }),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: Some(receipt),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: true,
        chooser: Some(PlayerExpr::Actor {}),
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: FilterExpr::All {
                filters: vec![
                    in_zones("unit", vec!["base".into(), "battlefield".into()]),
                    FilterExpr::ControlledBy { player },
                    original_source_in_zones(source_kind, zones),
                    FilterExpr::Not {
                        filter: Box::new(FilterExpr::InZone {
                            zone: entity_zone(source()),
                        }),
                    },
                ],
            },
            group_constraint: None,
        }],
        condition: None,
        usage_limit: None,
        body: vec![move_with_source(TARGET, profile == Profile::Tideturner)],
    }
}

pub(super) fn move_with_source(target: &str, exchange: bool) -> Instruction {
    let member = EntityExpr::Register {
        name: MEMBER.into(),
    };
    let mut routes = Vec::new();
    if exchange {
        routes.push(DirectedMove {
            entity: source(),
            destination: entity_zone(member.clone()),
        });
    }
    routes.push(DirectedMove {
        entity: member,
        destination: entity_zone(source()),
    });
    Instruction::ForEach {
        entities: EntitySetExpr::Target {
            bind: target.into(),
        },
        bind: MEMBER.into(),
        body: vec![Instruction::EmitIntent {
            intent: Box::new(Intent::MoveAlongRoutes {
                routes,
                reason: MoveReason::Relocate,
                preserve_orientation: true,
            }),
            bind: None,
        }],
    }
}

fn hidden_unit_play() -> PlaySpec {
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: None,
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    }
}

fn source() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn entity_zone(entity: EntityExpr) -> ZoneExpr {
    ZoneExpr::EntityZone { entity }
}

fn in_zones(card_type: &str, zones: Vec<String>) -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: card_type.into(),
            },
            FilterExpr::AnyOf {
                filters: zones
                    .into_iter()
                    .map(|zone| FilterExpr::ZoneKind { zone })
                    .collect(),
            },
        ],
    }
}

fn original_source_in_zones(card_type: &str, zones: Vec<String>) -> FilterExpr {
    FilterExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count {
            entities: EntitySetExpr::Filtered {
                entities: Box::new(EntitySetExpr::Entities {
                    entities: vec![source()],
                }),
                filter: Box::new(in_zones(card_type, zones)),
            },
        },
        right: IntExpr::Constant { value: 0 },
    }
}
