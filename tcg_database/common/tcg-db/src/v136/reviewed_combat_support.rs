//! Signed V136 Gear observing a sole combat role without declaring a target.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{Effect, EventFilter, GrantDuration, Modifier, StatOperation, TriggerCapture},
    expr::{BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported};

const MASK: &str = "riftbound:mask-of-foresight";
const REVISION: &str = "a0680d0a5edc3c95455c48cb122911990e111b77ebb274d611300cb2929ea5de";
const SOURCE: &str = "177595934b1563f9fac22a8fb167fd976ec4e5f928b62abd7cca622cf03618ac";
const PROGRAM: &str = "f816fa4000bcb843d4779dcf7e57e95ed9b59934e98207aaffca02bba7cd9447";
const METADATA: &str = "a725a1afda4dfdbb884bc9f960343b490d7f02b10fdbe327ec03b3f7b303ba31";
const GAMEPLAY: &str = "b0f4a1ba1ecf026a6a46ba4fa4808bb3fd1717e3c23616d1b9167a3eb622eaa6";
const SUBJECT: &str = "event_subject";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != MASK || slot.slot != "rules" {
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
            "ability.reviewed_combat_support",
            "the two signed combat roles or effective Gear changed",
        ));
    }
    card.effects.push(mask());
    Ok(true)
}

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|data| digest(&data) == expected)
}

fn mask() -> Effect {
    Effect::Triggered {
        id: "rules-friendly-alone".into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(EventFilter {
            event: "combat_role_alone".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(card_type("unit")),
            from: None,
            to: None,
            condition: Some(BoolExpr::Matches {
                entity: EntityExpr::SelfEntity {},
                filter: Box::new(card_type("gear")),
            }),
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::EventSubject,
        keyword: None,
        optional: false,
        chooser: None,
        finalization_cost: None,
        player_target: None,
        zone_target: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body: vec![Instruction::EmitIntent {
            intent: Box::new(Intent::AddGroupModifier {
                targets: EntitySetExpr::Filtered {
                    entities: Box::new(EntitySetExpr::Entities {
                        entities: vec![EntityExpr::Input {
                            name: SUBJECT.into(),
                        }],
                    }),
                    filter: Box::new(FilterExpr::All {
                        filters: vec![
                            card_type("unit"),
                            FilterExpr::AnyOf {
                                filters: ["base", "battlefield"]
                                    .into_iter()
                                    .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                                    .collect(),
                            },
                        ],
                    }),
                },
                layer: "add_might".into(),
                modifier: Box::new(Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: IntExpr::Constant { value: 1 },
                }),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            }),
            bind: None,
        }],
    }
}

fn card_type(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}
