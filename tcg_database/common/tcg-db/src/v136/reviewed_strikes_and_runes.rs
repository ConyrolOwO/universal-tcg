//! Signed V136 strike groups and owner-routed rune channeling.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{Effect, EventFilter, PlaySpec, TargetSpec, TimingOverride, TriggerCapture},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Operand, Orientation},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const TARGET: &str = "unit";
const OWNER: &str = "unit_owner";
const RETURNED: &str = "returned";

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
        card: "riftbound:the-papertree",
        revision: "76986593c4bee2c58f382b85133419c49e2caa8ca54f777a3bf8c3f8e3eab9b1",
        source: "f0b8208a5237ea88c1d6d25a48238ca920f7d7461caf10435fc27fa8cc016919",
        program: "1f9fe7eb0364d0e2025be5a586e92bc945bbabcd04322ba8ae04153426d81c44",
        metadata: "87cd3c3342c5bdbc4529b14f623e3c7d4fcb660d7c32371294d928031e419997",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
    Pin {
        card: "riftbound:falling-star",
        revision: "00b55ba851a528d4bbc088f1160e995a700d4d997c4e208eb54d83b7b38a1936",
        source: "99ef23241fee4c0d8fbe6bfe2c637fab6be085d626dcd5d718dd5885a0737502",
        program: "4b352a5c9bb676410c654b5428e495ab91225a266870c9231dc72658f03a5d84",
        metadata: "5985ea1bff0b422d03e11a2606235c0998b20df0fd38b06095f8cf5df92481cf",
        gameplay: "55a524a6260bf8d40167c57c23caa1140979e3f5eeb3c8b2db12186eb07d0aee",
    },
    Pin {
        card: "riftbound:icathian-rain",
        revision: "84ae18e1552d6cb89843faa1eb6cfe1efd7feb579b8dd00e7f5b3b802b2a0e9d",
        source: "5c2b94201c387d70c8749b79aa7b1ac551429ad3a287d0665d92c1517da6b9c4",
        program: "9b8f47031c4e6bb0dacb6deba3a7dbf10a18ba7c89465090b2a8a05029ef9557",
        metadata: "3c8b7d0effc0414fefe1495c7bac64c70d66ebb0ac3ddf7021ebc405afca6af7",
        gameplay: "297fe67016eb795b82c3679d4d419ab61b1bc8940ad152e724a5b49d1e31ce87",
    },
    Pin {
        card: "riftbound:retreat",
        revision: "b85dda357a10039227919bbe90a627ec681adb37626ca1e0a4f24bb94eaafc43",
        source: "5390143a9cf94e12fcd22a8b2b242dea71cdae439a62b9695131c8d81c213f80",
        program: "5c4681e4716e47244edc1cdb842f1178caedf57a5acc7574b1affaa65c367ac6",
        metadata: "b194efa8ffe2fc8d501e83605cdf053495b3a1b512ec3ee501c9a1fbc9809157",
        gameplay: "ebbb90118420b5b1a23d2d6b5acc302857fca824d47f6acf5ba363728b3f4dc3",
    },
];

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
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json_digest(&slot.instructions, pin.program)
        || !matches_json_digest(&slot.metadata, pin.metadata)
        || !matches_json_digest(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            "riftbound.strikes_and_runes",
            "the full source, action tape, or destination gameplay changed",
        ));
    }

    match pin.card {
        "riftbound:falling-star" => strikes(card, &slot.slot, 2, 3)?,
        "riftbound:icathian-rain" => strikes(card, &slot.slot, 6, 2)?,
        "riftbound:retreat" => retreat(card, &slot.slot)?,
        "riftbound:the-papertree" => card.effects.push(papertree()),
        _ => unreachable!("verified V136 cohort"),
    }
    Ok(true)
}

fn strikes(
    card: &mut CardBehaviorIR,
    slot: &str,
    count: u8,
    amount: i32,
) -> Result<(), Unsupported> {
    let mut targets = Vec::new();
    let mut body = Vec::new();
    for index in 1..=count {
        let bind = format!("strike_{index}");
        let cards = EntitySetExpr::Target { bind: bind.clone() };
        targets.push(single_target(&bind, board_unit()));
        // Keep each strike in order and allow the same object in different
        // roles. The host checks lethal after the entire Chain resolution.
        body.push(branch(
            positive(IntExpr::Count {
                entities: cards.clone(),
            }),
            vec![emit(Intent::DealGroupDamage {
                targets: cards,
                amount: integer(amount),
                source: Some(EntityExpr::SelfEntity {}),
            })],
        ));
    }
    install_hand_resolution(
        card,
        slot,
        TimingOverride::Inherit {},
        PlaySpec {
            targets,
            ..PlaySpec::default()
        },
        body,
    )
}

fn retreat(card: &mut CardBehaviorIR, slot: &str) -> Result<(), Unsupported> {
    let unit = EntitySetExpr::Target {
        bind: TARGET.into(),
    };
    let filter = FilterExpr::All {
        filters: vec![
            board_unit(),
            FilterExpr::ControlledBy {
                player: PlayerExpr::Actor {},
            },
        ],
    };
    install_hand_resolution(
        card,
        slot,
        TimingOverride::Named {
            timing: "reaction".into(),
        },
        PlaySpec {
            targets: vec![single_target(TARGET, filter)],
            ..PlaySpec::default()
        },
        vec![branch(
            positive(IntExpr::Count {
                entities: unit.clone(),
            }),
            vec![
                Instruction::Bind {
                    bind: OWNER.into(),
                    value: Operand::Player {
                        value: PlayerExpr::Owner {
                            entity: EntityExpr::Target {
                                bind: TARGET.into(),
                            },
                        },
                    },
                },
                Instruction::EmitIntent {
                    bind: Some(RETURNED.into()),
                    intent: Box::new(Intent::ReturnToOwner {
                        cards: unit,
                        zone: "hand".into(),
                    }),
                },
                branch(
                    positive(IntExpr::OutcomeActualCount {
                        outcome: RETURNED.into(),
                    }),
                    vec![channel(PlayerExpr::Register { name: OWNER.into() })],
                ),
            ],
        )],
    )
}

fn papertree() -> Effect {
    Effect::Triggered {
        id: "rules-hold".into(),
        active_zones: vec!["battlefields".into()],
        event: Box::new(EventFilter {
            event: "battlefield_hold".into(),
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
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body: vec![
            channel(PlayerExpr::Actor {}),
            channel(PlayerExpr::Opponent {
                player: Box::new(PlayerExpr::Actor {}),
            }),
        ],
    }
}

fn single_target(bind: &str, item_filter: FilterExpr) -> TargetSpec {
    TargetSpec {
        bind: bind.into(),
        count: [1, 1],
        item_filter,
        group_constraint: None,
    }
}

fn board_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::AnyOf {
                filters: ["base", "battlefield"]
                    .into_iter()
                    .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                    .collect(),
            },
        ],
    }
}

fn channel(player: PlayerExpr) -> Instruction {
    emit(Intent::MovePrefix {
        player: player.clone(),
        from: ZoneExpr::Owned {
            zone: "rune_deck".into(),
            owner: player.clone(),
        },
        to: ZoneExpr::Owned {
            zone: "runes".into(),
            owner: player,
        },
        count: integer(1),
        orientation: Orientation::Exhausted,
    })
}

fn branch(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise: Vec::new(),
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn positive(left: IntExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Greater {},
        left,
        right: integer(0),
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
