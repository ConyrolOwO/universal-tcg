use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{PlaySpec, TimingOverride},
    expr::{BoolExpr, Comparison, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{Instruction, Intent, SelectionVisibility},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const CULL: &str = "riftbound:cull-the-weak";
const REVISION: &str = "bf45c7697eee8db8780683fc14bdbc83447515134a6d9391a0a3c32397a193e3";
const TEXT: &str = "65423584527fba4022d359033d819873864743a1b4f6197ecc382ea51593c2cd";
const PROGRAM: &str = "741c55e712e2d2479d154d5cb0accf9bb18b6dfd1b024c2231ea85664a28c6f5";
const METADATA: &str = "cfcf68fd16fdd0b86a645c7aa633d28b906090a1469fe8f7ca307a33c26898cc";
const GAMEPLAY: &str = "df6c3aaec00d51204b1168a2c083705c9d58cf02e904435779399f8427f742fa";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != CULL || slot.slot != "rules" {
        return Ok(false);
    }
    if slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || !matches_digest(slot.source_text.as_bytes(), TEXT)
        || !matches_json(&slot.instructions, PROGRAM)
        || !matches_json(&slot.metadata, METADATA)
        || !matches_json(gameplay, GAMEPLAY)
    {
        return Err(Unsupported::new(
            "rule.sequential_controlled_unit_destruction",
            "the signed resolution sequence or printed spell changed",
        ));
    }
    let actor = PlayerExpr::Actor {};
    let opponent = PlayerExpr::Opponent {
        player: Box::new(actor.clone()),
    };
    install_hand_resolution(
        card,
        &slot.slot,
        TimingOverride::Inherit {},
        PlaySpec::default(),
        vec![Instruction::Branch {
            condition: Box::new(BoolExpr::IsActivePlayer {
                player: actor.clone(),
            }),
            then: vec![
                choose_and_destroy(actor.clone(), "first"),
                choose_and_destroy(opponent.clone(), "second"),
            ],
            otherwise: vec![
                choose_and_destroy(opponent, "first"),
                choose_and_destroy(actor, "second"),
            ],
        }],
    )?;
    Ok(true)
}

fn choose_and_destroy(player: PlayerExpr, bind: &str) -> Instruction {
    let filter = Box::new(FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::ControlledBy {
                player: player.clone(),
            },
            FilterExpr::AnyOf {
                filters: ["base", "battlefield"]
                    .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                    .to_vec(),
            },
        ],
    });
    Instruction::Branch {
        condition: Box::new(BoolExpr::Compare {
            comparison: Comparison::GreaterOrEqual {},
            left: IntExpr::Count {
                entities: EntitySetExpr::Matching {
                    filter: filter.clone(),
                },
            },
            right: IntExpr::Constant { value: 1 },
        }),
        then: vec![
            Instruction::SelectCards {
                player,
                filter,
                count: [1, 1],
                group_constraint: None,
                visibility: SelectionVisibility::Public,
                ordered: false,
                bind: bind.into(),
            },
            Instruction::EmitIntent {
                intent: Box::new(Intent::Destroy {
                    cards: EntitySetExpr::Register { name: bind.into() },
                }),
                bind: None,
            },
        ],
        otherwise: vec![],
    }
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
