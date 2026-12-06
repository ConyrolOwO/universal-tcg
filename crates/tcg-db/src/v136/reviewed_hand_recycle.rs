//! Opponent declarations followed by a public hand reveal and a filtered recycle.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{Unsupported, source::LegacySlot, spells::install_hand_resolution};
use crate::ir::{
    CardBehaviorIR,
    declarations::{Effect, PlaySpec, PlayerTargetSpec, TimingOverride},
    expr::{BoolExpr, Comparison, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, RevealAudience, SelectionVisibility},
};

const PLAYER: &str = "opponent";
const CARD: &str = "chosen_card";

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    source: &'static str,
    non_unit: bool,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:sabotage",
        revision: "bf02681767fa9c3df0a6043fd6a4b9b54c6691d1851db86551096dd932822633",
        program: "5a950ff49f0550f6b1ca88f44b74a51bd0f22c339fdbecaf607ed0482d4cb87a",
        metadata: "5b59ec82f60e124a5613d7fed6593ba352b4579008829c82829122c48f672d7e",
        gameplay: "804468465ad25a685d2abdeca6f221462479f451df1deeb58145a75f50a1c287",
        source: "9fa94e78b1a71570c9d3828dedb3a6c0de3d724d95c08f8742e61c67ae935980",
        non_unit: true,
    },
    Pin {
        card: "riftbound:decree-of-strength",
        revision: "3d06e4fbf8fddb4054093f1c0924f7524b4d93b6b805a03cec430d96e0a184ac",
        program: "2d5e5002ee98dc13c65f3a4bc3e18c840c07f86cf742fbd5c8ae607c51b27d88",
        metadata: "871b51c9777548c86c6c749c6c789166072051d522641d204e349750427c2e47",
        gameplay: "16c6825dfaa0c84c7dec8d6bc1732addd285905c5d2135beb9f10eaf2c971a8a",
        source: "8ef3f85bb49a78538f2cb90b3fa4953eb264caef29848aa10c25257ed4cc256c",
        non_unit: false,
    },
];

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| digest(&bytes) == expected)
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(false);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || digest(slot.source_text.as_bytes()) != pin.source
        || !matches_json(&slot.instructions, pin.program)
        || !matches_json(&slot.metadata, pin.metadata)
        || !matches_json(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            "opponent_hand_recycle",
            "the signed spell declaration differs",
        ));
    }
    install_hand_resolution(
        card,
        &slot.slot,
        TimingOverride::Inherit {},
        PlaySpec::default(),
        Vec::new(),
    )?;
    card.effects.pop().expect("installed hand resolution");
    card.effects.push(Effect::ResolveWithPlayerTarget {
        id: slot.slot.clone(),
        player_target: PlayerTargetSpec::Opponent {
            bind: PLAYER.into(),
        },
        body: body(pin.non_unit),
    });
    Ok(true)
}

fn body(non_unit: bool) -> Vec<Instruction> {
    let printed = |field: &str, value: &str| FilterExpr::PrintedListContains {
        field: field.into(),
        item_field: None,
        value: value.into(),
    };
    let eligible = if non_unit {
        FilterExpr::Not {
            filter: Box::new(printed("card_types", "unit")),
        }
    } else {
        printed("domains", "mind")
    };
    let zone = ZoneExpr::Owned {
        zone: "hand".into(),
        owner: PlayerExpr::Input {
            name: PLAYER.into(),
        },
    };
    let filter = FilterExpr::All {
        filters: vec![FilterExpr::InZone { zone: zone.clone() }, eligible],
    };
    vec![
        emit(Intent::RevealZoneForResolution {
            zone,
            audience: RevealAudience::All {},
        }),
        Instruction::Branch {
            condition: Box::new(BoolExpr::Compare {
                comparison: Comparison::Greater {},
                left: IntExpr::Count {
                    entities: EntitySetExpr::Matching {
                        filter: Box::new(filter.clone()),
                    },
                },
                right: IntExpr::Constant { value: 0 },
            }),
            then: vec![
                Instruction::SelectCards {
                    player: PlayerExpr::Actor {},
                    filter: Box::new(filter),
                    count: [1, 1],
                    group_constraint: None,
                    visibility: SelectionVisibility::Public,
                    ordered: false,
                    bind: CARD.into(),
                },
                emit(Intent::MoveToOwner {
                    cards: EntitySetExpr::Register { name: CARD.into() },
                    zone: "deck".into(),
                }),
            ],
            otherwise: Vec::new(),
        },
    ]
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
