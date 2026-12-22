//! Signed V136 battlefield placement and enemy Unit target declaration.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, CompletedPlayZoneLock, CostOverride, Effect, EventFilter,
        GrantDuration, PlayGrant, PlayMode, PlaySpec, TargetSpec, TimingOverride, TriggerCapture,
        TriggerZoneTargetSpec,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported, hidden};

const BEDEVILING: &str = "riftbound:bedeviling-stranger";
const REVISION: &str = "d45f3eba08c5e6e948f03e295d4ae27e4d7c08802beaf48149689aa089bfe63a";
const SOURCE: &str = "9f9da8c9806fde4e90ca5f6ebfc991fcf0164a9e9031d60d69831fe98d5098dc";
const PROGRAM: &str = "0ae500854cae1fd66f0dcbe78673eaa243bcf46c40dc02c15853a86149f5d3d0";
const METADATA: &str = "a8add44ce3a7ce45fff03ae48034700b0d17671da27abe84b498016fc32660f6";
const GAMEPLAY: &str = "e9ab6144c04ce21cbd73fb2949e70ef83d1e7453ee70c852b4c6a4c1f61b108b";
const ZONE: &str = "selected_zone";
const TARGET: &str = "target_unit";
const ORIGINS: [&str; 2] = ["hand", "champion"];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != BEDEVILING || slot.slot != "rules" {
        return Ok(false);
    }
    if slot.status != "executable"
        || slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || digest(slot.source_text.as_bytes()) != SOURCE
        || !json_digest(&slot.instructions, PROGRAM)
        || !json_digest(&slot.metadata, METADATA)
        || !json_digest(gameplay, GAMEPLAY)
    {
        return Err(Unsupported::new(
            "ability.reviewed_zone_declaration",
            "the complete signed battlefield, Hidden or source profile changed",
        ));
    }
    if card.play.is_some() {
        return Err(Unsupported::new(
            "ability.reviewed_zone_declaration",
            "another slot declared the Hidden play route",
        ));
    }
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: ORIGINS.into_iter().map(str::to_owned).collect(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::Any {
                conditions: ORIGINS
                    .into_iter()
                    .map(|zone| BoolExpr::ZoneEquals {
                        left: ZoneExpr::EntityZone {
                            entity: EntityExpr::SelfEntity {},
                        },
                        right: ZoneExpr::Owned {
                            zone: zone.into(),
                            owner: PlayerExpr::Actor {},
                        },
                    })
                    .collect(),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    });
    card.effects.push(entry());
    Ok(true)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| digest(&bytes) == expected)
}

fn entry() -> Effect {
    Effect::Triggered {
        id: "rules-zone-and-enemy".into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(EventFilter {
            event: "completed_play_before_observers".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(FilterExpr::Entity {
                entity: EntityExpr::SelfEntity {},
            }),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: Some(CompletedPlayFilter {
                card_type: Some("unit".into()),
                card_only: true,
                ..CompletedPlayFilter::default()
            }),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        finalization_cost: None,
        player_target: None,
        zone_target: Some(TriggerZoneTargetSpec {
            bind: ZONE.into(),
            zone_kind: "battlefield".into(),
            target: TARGET.into(),
            completed_play_lock: Some(CompletedPlayZoneLock {
                origin_kind: "concealed".into(),
                require_live_source: true,
                source_card_type: Some("unit".into()),
            }),
        }),
        targets: vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: FilterExpr::All {
                filters: vec![
                    unit_at_selected_zone(),
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Opponent {
                            player: Box::new(PlayerExpr::Actor {}),
                        },
                    },
                ],
            },
            group_constraint: None,
        }],
        condition: None,
        usage_limit: None,
        body: vec![Instruction::Branch {
            condition: Box::new(BoolExpr::All {
                conditions: vec![
                    have_at_least(targets(), 1),
                    have_at_least(
                        EntitySetExpr::Matching {
                            filter: Box::new(unit_at_selected_zone()),
                        },
                        4,
                    ),
                ],
            }),
            then: vec![Instruction::ChooseMode {
                player: PlayerExpr::Actor {},
                modes: vec![
                    free_mode(
                        "return_unit",
                        vec![Instruction::EmitIntent {
                            intent: Box::new(Intent::ReturnToOwner {
                                cards: targets(),
                                zone: "hand".into(),
                            }),
                            bind: None,
                        }],
                    ),
                    free_mode("decline_return_unit", Vec::new()),
                ],
                bind: None,
            }],
            otherwise: Vec::new(),
        }],
    }
}

fn free_mode(id: &str, body: Vec<Instruction>) -> PlayMode {
    PlayMode {
        chain_target: None,
        declared_zone: None,
        id: id.into(),
        condition: None,
        additional_cost: None,
        targets: Vec::new(),
        body,
    }
}

fn targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn unit_at_selected_zone() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::InZone {
                zone: ZoneExpr::Input { name: ZONE.into() },
            },
        ],
    }
}

fn have_at_least(entities: EntitySetExpr, value: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: IntExpr::Count { entities },
        right: IntExpr::Constant { value },
    }
}
