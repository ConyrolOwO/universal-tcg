//! Frozen deck discards whose entire effect uses the main-deck action host.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{Effect, EventFilter, PlaySpec, TargetSpec, TimingOverride, TriggerCapture},
    expr::{Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const TARGET: &str = "target";
const MECHANISM: &str = "effect.discard_deck_top";

struct Pin {
    card: &'static str,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:burn-away",
        revision: "b9efc881fb247fcaef40d00842de2fa0054ff6a3a422dd24e50e4985f7986b69",
        source: "87fbfe98df421f42d1aac9204ad2fe683127cc0b2e18d464095764ddeab4e25c",
        program: "ac03662c02d44d04026e78f6c6688197f5329e317df38f2d2cfe118370113303",
        metadata: "b8557c53a89bee4b8b400d5b52802c97fcd46804f8693bee4b0e05ff575fea29",
        gameplay: "60a2a9a17fd24e2775e682c8b04494439e0d1c7246d5af243745598cc2bff865",
    },
    Pin {
        card: "riftbound:shadow-temple",
        revision: "3aaf43f45497fb3fe98499b802a767536db2857cee8c02ece0f9f4c757aef690",
        source: "0916d7fea8cb89cc8d9529d5f7d67465f5e18d3a947f864f6519c4fc55b5e635",
        program: "bec6c50a9b09a099e6c38820b0e75773854fb4039c66fd7af2725bc7bbc45702",
        metadata: "358baf0bcc543c4da159dfbe9539c72ac5b8b012168628bfc25dee35cfcb3483",
        gameplay: "1e4a453642f007d9208aec0dbb25f9a07aa74813668fbc40bd319941f371b99c",
    },
    Pin {
        card: "riftbound:minefield",
        revision: "c4eeaa8826da1f6d66b541266897aedda6161b9bc90a95ef9384268f3dcb91b9",
        source: "93b86912f8a86e65f2b216e390e3eb74df4f9215a2777e51c389f93505b261cf",
        program: "d48b06c5b91cb1ab3952011c479a827350644bf84c11601d0461aad4b38eed78",
        metadata: "63887fa85f26193a37e2f6e39e57b1e43fac30cdd8e2efe58cac28c1ce6d0d0b",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
];

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(false);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json(&slot.instructions, pin.program)
        || !matches_json(&slot.metadata, pin.metadata)
        || !matches_json(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the complete signed ability or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if matches!(
        slot.card_id.as_str(),
        "riftbound:shadow-temple" | "riftbound:burn-away"
    ) && matches!(verified(slot, gameplay), Ok(true))
    {
        &["Burn"]
    } else {
        &[]
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if !verified(slot, gameplay)? {
        return Ok(false);
    }
    match slot.card_id.as_str() {
        "riftbound:minefield" => card.effects.push(battlefield("battlefield_conquer", 2)),
        "riftbound:shadow-temple" => card.effects.push(battlefield("battlefield_hold", 3)),
        "riftbound:burn-away" => {
            let target = FilterExpr::All {
                filters: vec![
                    FilterExpr::AnyOf {
                        filters: vec![zone_kind("base"), zone_kind("battlefield")],
                    },
                    FilterExpr::AnyOf {
                        filters: vec![
                            card_type("gear"),
                            FilterExpr::All {
                                filters: vec![
                                    card_type("unit"),
                                    FilterExpr::Compare {
                                        comparison: Comparison::LessOrEqual {},
                                        left: IntExpr::DerivedStat {
                                            entity: EntityExpr::CurrentTarget {},
                                            stat: "might".into(),
                                        },
                                        right: IntExpr::Constant { value: 3 },
                                    },
                                ],
                            },
                        ],
                    },
                ],
            };
            install_hand_resolution(
                card,
                &slot.slot,
                TimingOverride::Inherit {},
                PlaySpec {
                    targets: vec![TargetSpec {
                        bind: TARGET.into(),
                        count: [1, 1],
                        item_filter: target,
                        group_constraint: None,
                    }],
                    ..PlaySpec::default()
                },
                vec![
                    Instruction::ForEach {
                        entities: EntitySetExpr::Target {
                            bind: TARGET.into(),
                        },
                        bind: "banished_target".into(),
                        body: vec![emit(Intent::MoveToOwner {
                            cards: EntitySetExpr::Entities {
                                entities: vec![EntityExpr::Register {
                                    name: "banished_target".into(),
                                }],
                            },
                            zone: "banish".into(),
                        })],
                    },
                    discard_top(2),
                ],
            )?;
        }
        _ => unreachable!("verified discard-from-deck slot"),
    }
    Ok(true)
}

fn battlefield(event: &str, count: i32) -> Effect {
    Effect::Triggered {
        id: "rules-battlefield".into(),
        active_zones: vec!["battlefields".into()],
        event: Box::new(EventFilter {
            event: event.into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(FilterExpr::Entity {
                entity: EntityExpr::SelfEntity {},
            }),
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
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: vec![],
        condition: None,
        usage_limit: None,
        body: vec![discard_top(count)],
    }
}

fn discard_top(count: i32) -> Instruction {
    emit(Intent::DiscardDeckTop {
        player: PlayerExpr::Actor {},
        count: IntExpr::Constant { value: count },
    })
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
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
