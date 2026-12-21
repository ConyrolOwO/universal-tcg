//! Signed printed Ambush with the normal and friendly-presence play routes.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Effect, EventFilter, PlayGrant, PlaySpec, TargetSpec,
        TimedPlayDestination, TriggerCapture,
    },
    expr::{EntityExpr, EntitySetExpr, FilterExpr, PlayerExpr},
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported};

struct Pin {
    card: &'static str,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    friendly_return: bool,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:inferna",
        revision: "a04ea18788a44f6955ee4a5010d0aac68c36345f77fbd6fa1289c3fdfa42dd72",
        source: "6b2fafe7f407e91a95701a8875302bad30a623244a0b703e4d3d69d14af09759",
        program: "54348b6ec100a018caceb2bf8ab1325282d5540657a0924fa390834f8720d991",
        metadata: "42db5a7ebd20b96fa3905d36efa5bf14e8754ae49ff95988f883ff07641f5d14",
        gameplay: "e1ef003633c064da766ea73d8a93b68956f838b32cee717f0239431e24b7e021",
        friendly_return: false,
    },
    Pin {
        card: "riftbound:soulspinner",
        revision: "5126ae8e40bf2c1b73094c90e29e08ed44c01ae2e5299c20206bfaea941238ba",
        source: "00cd730c94d1c9cfcf13741e655a8f1ced44fc04369f2f467efe69f987bda725",
        program: "6cb8b0864078788cecb88c15444527c75362646b50ea655d0ae23126ced98a6b",
        metadata: "a5d6e63df36a3394d2d82c0232cef60b99786519e3c759024dd80f1dbd710a02",
        gameplay: "37b8b49390655f0c57e4a367d4b5a1c4af3e5436ef0e1d04bd2ccee32b546593",
        friendly_return: false,
    },
    Pin {
        card: "riftbound:grim-apothecary",
        revision: "1d92e9af4457eb5ae4c3bc82c74197801ac2bd18d110bbab110c08eba9577a75",
        source: "558ef82f217a3cb5faffa6231ffa21fb2dbf5a05092fb7793913e4386df71c11",
        program: "7d9e4488d7d62eb77b1e032549ba4f238d2153d8055156b392adf315b03cd1b0",
        metadata: "4ebb6aa3be96ff856f27f2ed1a6b842d4d650db69f4bcff19f8746f99037c57e",
        gameplay: "2bce0e6ce5e8792ed24b3a892ca9f8bc7366626656d0065344d116c1da8c5a00",
        friendly_return: true,
    },
];

fn pin(slot: &LegacySlot) -> Option<&'static Pin> {
    PINS.iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
}

fn matches(pin: &Pin, slot: &LegacySlot, gameplay: &Value) -> bool {
    slot.status == "executable"
        && slot.revision_id == pin.revision
        && slot.program_sha256.as_deref() == Some(pin.program)
        && matches_digest(slot.source_text.as_bytes(), pin.source)
        && matches_json_digest(&slot.instructions, pin.program)
        && matches_json_digest(&slot.metadata, pin.metadata)
        && matches_json_digest(gameplay, pin.gameplay)
}

pub(super) fn verifies_route(slot: &LegacySlot, gameplay: &Value) -> bool {
    pin(slot).is_some_and(|pin| matches(pin, slot, gameplay))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = pin(slot) else {
        return Ok(false);
    };
    if !matches(pin, slot, gameplay) || card.play.is_some() {
        return Err(Unsupported::new(
            "play_permission.ambush",
            "unexpected signed Ambush gameplay, instructions, or play routes",
        ));
    }
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into(), "champion".into()],
            target_filter: None,
            timing: Default::default(),
            cost_override: Default::default(),
            condition: None,
            exit_replacement: None,
            duration: Default::default(),
        }),
        timed_destination: Some(TimedPlayDestination {
            timing: "reaction".into(),
            zone_kind: "battlefield".into(),
            card_type: "unit".into(),
            any_controller: false,
        }),
        ..PlaySpec::default()
    });
    if pin.friendly_return {
        card.effects.push(friendly_return());
    }
    Ok(true)
}

fn friendly_return() -> Effect {
    let bind = "friendly_unit";
    Effect::Triggered {
        id: "rules-return-friendly".into(),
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
                ..Default::default()
            }),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: true,
        chooser: Some(PlayerExpr::Actor {}),
        finalization_cost: None,
        player_target: None,
        zone_target: None,
        targets: vec![TargetSpec {
            bind: bind.into(),
            count: [1, 1],
            group_constraint: None,
            item_filter: FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: "unit".into(),
                    },
                    FilterExpr::ZoneKind {
                        zone: "battlefield".into(),
                    },
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                ],
            },
        }],
        condition: None,
        usage_limit: None,
        body: vec![Instruction::EmitIntent {
            intent: Box::new(Intent::ReturnToOwner {
                cards: EntitySetExpr::Target { bind: bind.into() },
                zone: "hand".into(),
            }),
            bind: None,
        }],
    }
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
