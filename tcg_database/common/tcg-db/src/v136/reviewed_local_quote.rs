//! Exact V136 Battlefield price rules with a declared destination.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{Modifier, ResourceDiscount, StaticAbility},
    expr::{EntityExpr, FilterExpr, IntExpr, ZoneExpr},
};

use super::{LegacySlot, Unsupported};

const HUNTERS_CIRCLE: &str = "riftbound:hunters-circle";
const REVISION: &str = "0f669897d649c10ee06fcdbcc10e55c0c67f411b8949996b229c4afea3562865";
const TEXT: &str = "fdb2138c2b833f3d969b23696970c04e6f3b89bbd2ebc62db3aad3339efb9d90";
const PROGRAM: &str = "12f4dcda1c501b999fcc710e67dbcd949a32dd98d66dd61c07d968acd14a3e92";
const METADATA: &str = "0856584ea5800d2dd82d78babd8a714e8509ce254a4f99e4c721340ecebf6726";
const GAMEPLAY: &str = "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != HUNTERS_CIRCLE || slot.slot != "rules" {
        return Ok(false);
    }
    if slot.status != "executable"
        || card.card != HUNTERS_CIRCLE
        || slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || !matches_digest(slot.source_text.as_bytes(), TEXT)
        || !matches_json(&slot.instructions, PROGRAM)
        || !matches_json(&slot.metadata, METADATA)
        || !matches_json(gameplay, GAMEPLAY)
    {
        return Err(Unsupported::new(
            "play_cost.destination",
            "the signed destination quote or printed Battlefield changed",
        ));
    }

    card.static_abilities.push(StaticAbility {
        id: "rules-destination-discount".into(),
        active_zones: vec!["battlefields".into()],
        filter: FilterExpr::AnyOf {
            filters: ["unit", "gear"]
                .map(|kind| FilterExpr::CardType {
                    card_type: kind.into(),
                })
                .to_vec(),
        },
        condition: None,
        layer: "play_cost".into(),
        modifiers: vec![Modifier::PlayCostDiscount {
            adjustment: ResourceDiscount {
                resource: "energy".into(),
                amount: IntExpr::Constant { value: 1 },
                floor: Some(0),
            },
            destination: Some(ZoneExpr::Associated {
                entity: EntityExpr::SelfEntity {},
                relation: "site".into(),
            }),
            active_turn_only: true,
            first_matching_play_each_turn: true,
        }],
    });
    Ok(true)
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
