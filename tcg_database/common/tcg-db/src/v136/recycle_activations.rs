//! Exact V136 Board activations that pay by Recycling cards from their own Trash.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostStage, Effect, GrantDuration, Modifier, ObjectCostAction,
        StatOperation, TimingOverride,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{LegacySlot, Unsupported, tokens::MECH};

const ASSEMBLY_RIG: &str = "riftbound:assembly-rig";
const GARBAGE_GRABBER: &str = "riftbound:garbage-grabber";
const VI: &str = "riftbound:vi-destructive";
const MECHANISM: &str = "activation.recycle_trash";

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
        card: ASSEMBLY_RIG,
        revision: "d8718f296acc99d7d9a70d0318a6a88da264ecbcd414f1439a1bd2a23a2d89a6",
        source: "2b83cf11567b90792f5a7bc703a4194d645ccc72cb18c56b3ee16d95789b4a6c",
        program: "8a6b6d5847aed348037d0d1b878afa94e27112d6f8d8af15458b009d728f9dce",
        metadata: "49643d86678e300fc094d3a18ba2fbb187b0bf2c76e942deea2aeb43fecc289c",
        gameplay: "3199321e97d055173e76f68fc89c8fdd3a007834f7cd21d2f8dbd56232509f1e",
    },
    Pin {
        card: GARBAGE_GRABBER,
        revision: "f1a4de49d7daecfb639b15a314314b53124af17f7d88e844e227fd259a0c3b18",
        source: "ce0adb51614e821f48942611a9b8ca409b320af494f18d171eea79b154da1f5e",
        program: "64b3921a3827a9d5e221dbf96ae9024dbc1b2457853fc0769095478befdd2f18",
        metadata: "999a5de742601055d4f058c3856ed4b7c8837a5cc8ac078420790db9dc0daca7",
        gameplay: "4ce86a9a0cbf12465bf597745a5eb5e7a6b32dcf8cf02705caaea7574ad52069",
    },
    Pin {
        card: VI,
        revision: "0f33d9da0ef8079f08b50d88c910630e06efeb9d23f436d2abca03d60429e457",
        source: "d125070d7a5b68d7ad22eeab935d98fd840364bccb0465e2dab529df1b643b33",
        program: "36df3911c47543d87bdc3159810b8483dcaa6661c350f669dd0f0a9e3d8edb6c",
        metadata: "7f35802e47c74b38189ee17bf982ce700036431252f3ab8f0bf50d9390998caa",
        gameplay: "a06566cfaad25cd7994c973e4204ad5aff45b7ae8f1396f00273c696ea8ac1bc",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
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
            "the printed source, complete registration, or effective gameplay changed",
        ));
    }
    Ok(Some(pin))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn dependencies(slot: &LegacySlot) -> &'static [&'static str] {
    if slot.card_id == ASSEMBLY_RIG {
        &[MECH]
    } else {
        &[]
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    card.effects.push(activation(pin.card));
    Ok(true)
}

fn activation(card: &str) -> Effect {
    let (ordinal, source_kind, payments, instruction) = match card {
        ASSEMBLY_RIG => (
            0,
            "gear",
            vec![
                resource("energy"),
                resource("power_fury"),
                recycle(1, Some("unit")),
                exhaust_self(),
            ],
            emit(Intent::PlayUnitTokens {
                player: PlayerExpr::Actor {},
                token_card: MECH.into(),
                count: one(),
                destination: TokenDestination::Fixed {
                    zone: actor_zone("base"),
                },
                ready: false,
            }),
        ),
        GARBAGE_GRABBER => (
            0,
            "gear",
            vec![resource("energy"), recycle(3, None), exhaust_self()],
            emit(Intent::Draw {
                player: PlayerExpr::Actor {},
                count: one(),
            }),
        ),
        VI => (
            1,
            "unit",
            vec![recycle(1, None)],
            Instruction::Branch {
                condition: Box::new(BoolExpr::Matches {
                    entity: EntityExpr::SelfEntity {},
                    filter: Box::new(FilterExpr::All {
                        filters: vec![board(), card_type("unit")],
                    }),
                }),
                then: vec![emit(Intent::AddModifier {
                    target: EntityExpr::SelfEntity {},
                    layer: "add_might".into(),
                    modifier: Box::new(Modifier::Stat {
                        stat: "might".into(),
                        operation: StatOperation::Add {},
                        amount: one(),
                    }),
                    duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                })],
                otherwise: Vec::new(),
            },
        ),
        _ => unreachable!("verified activation profile"),
    };
    Effect::Activated {
        id: format!("rules-{ordinal}"),
        active_zones: vec!["base".into(), "battlefield".into()],
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage { payments }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    board(),
                    card_type(source_kind),
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                ],
            }),
        }),
        usage_limit: None,
        body: vec![instruction],
    }
}

fn recycle(count: u16, kind: Option<&str>) -> Cost {
    let mut filters = vec![
        FilterExpr::InZone {
            zone: actor_zone("trash"),
        },
        FilterExpr::OwnedBy {
            player: PlayerExpr::Actor {},
        },
    ];
    filters.extend(kind.map(card_type));
    // In V136 this is one exact-cardinality payment to the Main Deck bottom.
    // The domain host preserves the unselected Deck order and emits one
    // Recycle receipt after randomizing only the selected batch.
    Cost::Object {
        action: ObjectCostAction::Recycle {
            destination: actor_zone("deck"),
        },
        candidates: FilterExpr::All { filters },
        count: [count, count],
        bind: None,
    }
}

fn exhaust_self() -> Cost {
    Cost::Object {
        action: ObjectCostAction::Exhaust {},
        candidates: FilterExpr::All {
            filters: vec![
                FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                },
                FilterExpr::Orientation {
                    orientation: Orientation::Ready,
                },
            ],
        },
        count: [1, 1],
        bind: None,
    }
}

fn resource(resource: &str) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: one(),
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: ["base", "battlefield"]
            .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
            .to_vec(),
    }
}

fn card_type(kind: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: kind.into(),
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn one() -> IntExpr {
    IntExpr::Constant { value: 1 }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn costs_bind_owned_trash_and_preserve_stage_order_and_cardinality() {
        for (card, before, count, exhaust) in [
            (ASSEMBLY_RIG, vec!["energy", "power_fury"], 1, true),
            (GARBAGE_GRABBER, vec!["energy"], 3, true),
            (VI, vec![], 1, false),
        ] {
            let effect = serde_json::to_value(activation(card)).unwrap();
            let payments = effect["cost"]["stages"][0]["payments"].as_array().unwrap();
            assert_eq!(payments.len(), before.len() + 1 + usize::from(exhaust));
            let index = before.len();
            for (payment, resource) in payments.iter().zip(before) {
                assert_eq!(payment["resource"], resource);
            }
            let payment = &payments[index];
            assert_eq!(payment["count"], json!([count, count]));
            assert_eq!(payment["action"]["kind"], "recycle");
            assert_eq!(payment["action"]["destination"]["zone"], "deck");
            let candidates = &payment["candidates"]["filters"];
            assert_eq!(candidates[0]["zone"]["zone"], "trash");
            assert_eq!(candidates[1]["kind"], "owned_by");
            assert_eq!(candidates[1]["player"]["kind"], "actor");
            assert_eq!(
                candidates[2]["card_type"].as_str(),
                (card == ASSEMBLY_RIG).then_some("unit")
            );
            if exhaust {
                assert_eq!(payments[index + 1]["action"]["kind"], "exhaust");
            }
            assert_eq!(effect["targets"], json!([]));
        }
    }

    #[test]
    fn effects_preserve_fixed_mech_location_draw_and_vi_source_recheck() {
        let rig = serde_json::to_value(activation(ASSEMBLY_RIG)).unwrap();
        let grabber = serde_json::to_value(activation(GARBAGE_GRABBER)).unwrap();
        let vi = serde_json::to_value(activation(VI)).unwrap();
        let token = &rig["body"][0]["intent"];
        assert_eq!(token["token_card"], MECH);
        assert_eq!(token["destination"]["zone"]["zone"], "base");
        assert_eq!(grabber["body"][0]["intent"]["kind"], "draw");
        assert_eq!(vi["body"][0]["condition"]["entity"]["kind"], "self");
        let boost = &vi["body"][0]["then"][0]["intent"];
        assert_eq!(boost["modifier"]["stat"], "might");
        assert_eq!(boost["modifier"]["amount"]["value"], 1);
        assert_eq!(boost["duration"]["kind"], "until_end_of_turn");
    }
}
