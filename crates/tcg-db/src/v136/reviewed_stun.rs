//! V136 Stun spells and triggers on completed play or actual attack designation.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, CostOverride, Effect, EventFilter, GrantDuration, Modifier,
        OrderedTargetPair, PlayGrant, PlaySpec, ResourceDiscount, Restriction, TargetSpec,
        TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const MECHANISM: &str = "ability.reviewed_stun";
const TARGET: &str = "target";
const FIRST: &str = "first";
const SECOND: &str = "second";
const COMPANION_TAGS: [&str; 4] = ["Bird", "Cat", "Dog", "Poro"];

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
        card: "riftbound:daisy",
        revision: "46a0fc61737e20ea867ef3fd7c5e1c66715aa7bfd243ad66fc2cb08c801cf632",
        source: "3aefa1ed1cd5bc4a62cbecc6bdcacd555faa9606e2479248797dd1fcc06c4008",
        program: "c13d9a5aa97cb0f0b9705ebd976d105160aa764ddb48357c0ce3ccad206b5aad",
        metadata: "49fcb440d8b5916b3d2dcdcaf3a9af8bfb91de2bc1464d01805f3e3fc2775a93",
        gameplay: "441b3e1579be6ecfa888b425727d80d62c89e4a404dae169a411772718977b2d",
    },
    Pin {
        card: "riftbound:leona-determined",
        revision: "334b2a5d93f5ef68d410a4456394c412e455cad27f1ea449fd1f474030424e83",
        source: "151f0c04a3561750019492ddf5082b011e120d1c6b86f12afb163e45b653bffb",
        program: "ba852a86f3892ab781d8082d106628b0292a1436ee9d9234969527e39169c40c",
        metadata: "d271d6d0bf5d7b5f4b0d8e5ba13f808860b4e8d80ce57d51bd9d8da14fd0edeb",
        gameplay: "a7dbfbee12943046dc093bd0fdd8c31bfebd713c29ebbeeb5adc469daa37faef",
    },
    Pin {
        card: "riftbound:one-two-punch",
        revision: "d0e7de8b6f5286881c6d7ef9428c841fcf6053be5531242d242179a7fa72af35",
        source: "07b50f6766681a9198af89ad16944345dcd5cf09e3dc935ca0f356d148081eef",
        program: "251b872e1892fc3c6c48efd36656051a9cff3b566b634f69ecd377400aff0174",
        metadata: "85006852e75a0a29de6d37500fad449e105413bd361e1679e86bf556ac770fd8",
        gameplay: "a5fe09928668397350f972df20b0eb2a98d16417d9bb0512dc44e3aafda3a901",
    },
    Pin {
        card: "riftbound:rune-prison",
        revision: "0e4699f170b689012ce93eda22251c665d62a58b31443842051013fdd929b556",
        source: "61bf015b34dc9a54ad570d1c2b4b6d5c2e847a44ec549a98745e7e8281a21d81",
        program: "98ce22985546a7d0dd3ba1d4023013af84cc85d6e9c261ca4c3faa3254e5b35f",
        metadata: "ddc06e5f328e9934a3c2db61f9b2d2f275173aaee32f10b869fad67986c2229b",
        gameplay: "4e99d5c497ca0d3796c8add4ab840bb7ad6dcedf57581c79b059be6beac92f41",
    },
    Pin {
        card: "riftbound:solari-shieldbearer",
        revision: "2abb8e83def8b9c42c1447f0767cc6e72c67a182ff2268b4ac642e2309cd9d4c",
        source: "c5a1b82e3e171976c1134111f71b1d46a8a145ee24e2a6cee19923b1d46a892d",
        program: "855f115c6e6ab33ccfd92e1d008f8945e643243b19016c99924504bdcd1877a6",
        metadata: "66934f7f1b08b9377111842aa82b0012a69c32dd3fe921b971d09bc740b072ca",
        gameplay: "84e9a85b8ba7aecaa1c804cdeb4247fd4f3b2671b22e8567f559c9d8c840a235",
    },
];

fn verify(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static str>, Unsupported> {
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
            "the signed source, target roles, complete tape, or gameplay changed",
        ));
    }
    Ok(Some(pin.card))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verify(slot, gameplay) {
        Ok(Some("riftbound:daisy")) => &["Stun"],
        Ok(Some("riftbound:one-two-punch")) => &["Buff", "Stun"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verify(slot, gameplay)? else {
        return Ok(false);
    };
    match profile {
        "riftbound:daisy" => {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    MECHANISM,
                    "another slot declared Daisy's play",
                ));
            }
            card.play = Some(ready_companion_play());
            card.effects.push(attack_stun(Some(all_companions())));
        }
        "riftbound:leona-determined" => card.effects.push(attack_stun(None)),
        "riftbound:solari-shieldbearer" => {
            card.effects.push(trigger(
                "rules-on-play-stun",
                &["base", "battlefield"],
                EventFilter {
                    player: Some(PlayerExpr::Actor {}),
                    completed_play: Some(CompletedPlayFilter {
                        card_type: Some("unit".into()),
                        card_only: true,
                        ..CompletedPlayFilter::default()
                    }),
                    ..own_event("completed_play_before_observers")
                },
                board_unit(),
            ));
        }
        "riftbound:rune-prison" => {
            install_hand_resolution(
                card,
                &slot.slot,
                TimingOverride::Inherit {},
                PlaySpec {
                    targets: vec![target(TARGET, board_unit())],
                    ..PlaySpec::default()
                },
                vec![stun_role(TARGET)],
            )?;
        }
        "riftbound:one-two-punch" => {
            install_hand_resolution(
                card,
                &slot.slot,
                TimingOverride::Inherit {},
                PlaySpec {
                    targets: vec![
                        target(
                            FIRST,
                            all(vec![board_unit(), controlled(PlayerExpr::Actor {})]),
                        ),
                        target(SECOND, all(vec![board_unit(), enemy()])),
                    ],
                    ordered_pair: Some(OrderedTargetPair {
                        first: FIRST.into(),
                        second: SECOND.into(),
                        distinct_locations: false,
                        same_controller: false,
                        same_location: false,
                    }),
                    ..PlaySpec::default()
                },
                vec![
                    when_present(
                        FIRST,
                        emit(Intent::AddCounters {
                            targets: selected(FIRST),
                            counter: "buff".into(),
                            amount: integer(1),
                        }),
                    ),
                    stun_role(SECOND),
                ],
            )?;
        }
        _ => unreachable!("verified Stun profile"),
    }
    Ok(true)
}

fn attack_stun(condition: Option<BoolExpr>) -> Effect {
    trigger(
        "rules-attack-stun",
        &["battlefield"],
        EventFilter {
            condition,
            ..own_event("attack")
        },
        all(vec![board_unit(), enemy(), at_original_source()]),
    )
}

fn own_event(event: &str) -> EventFilter {
    EventFilter {
        event: event.into(),
        player: None,
        subject: Some(FilterExpr::Entity {
            entity: EntityExpr::SelfEntity {},
        }),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn trigger(id: &str, zones: &[&str], event: EventFilter, item_filter: FilterExpr) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: zones.iter().map(|zone| (*zone).into()).collect(),
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: vec![target(TARGET, item_filter)],
        condition: None,
        usage_limit: None,
        body: vec![stun_role(TARGET)],
    }
}

fn at_original_source() -> FilterExpr {
    // Scope follows the original source's live location. A returned and
    // replayed copy must not make the previously chosen target legal again.
    FilterExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count {
            entities: EntitySetExpr::ZoneMembers {
                zone: ZoneExpr::EntityZone {
                    entity: EntityExpr::RootCandidate {},
                },
                filter: Box::new(all(vec![
                    unit(),
                    FilterExpr::Entity {
                        entity: EntityExpr::SelfEntity {},
                    },
                ])),
            },
        },
        right: integer(0),
    }
}

fn ready_companion_play() -> PlaySpec {
    let amount = COMPANION_TAGS
        .into_iter()
        .map(|tag| IntExpr::If {
            condition: Box::new(has_friendly_tag(tag)),
            then: Box::new(integer(1)),
            otherwise: Box::new(integer(0)),
        })
        .reduce(|left, right| IntExpr::Add {
            left: Box::new(left),
            right: Box::new(right),
        })
        .expect("Daisy has four distinct companion tags");
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Discount {
                adjustments: vec![ResourceDiscount {
                    resource: "energy".into(),
                    amount,
                    floor: Some(0),
                }],
            },
            condition: Some(BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                right: ZoneExpr::Owned {
                    zone: "hand".into(),
                    owner: PlayerExpr::Actor {},
                },
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        entry_orientation: Some(Orientation::Ready),
        ..PlaySpec::default()
    }
}

fn all_companions() -> BoolExpr {
    BoolExpr::All {
        conditions: COMPANION_TAGS.into_iter().map(has_friendly_tag).collect(),
    }
}

fn has_friendly_tag(tag: &str) -> BoolExpr {
    has_entities(EntitySetExpr::Matching {
        filter: Box::new(all(vec![
            board_unit(),
            controlled(PlayerExpr::Actor {}),
            FilterExpr::Trait {
                trait_name: tag.into(),
            },
        ])),
    })
}

fn has_entities(entities: EntitySetExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count { entities },
        right: integer(0),
    }
}

fn when_present(bind: &str, instruction: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(has_entities(selected(bind))),
        then: vec![instruction],
        otherwise: vec![],
    }
}

fn stun_role(bind: &str) -> Instruction {
    when_present(bind, stun_targets(selected(bind)))
}

pub(super) fn stun_targets(targets: EntitySetExpr) -> Instruction {
    emit(Intent::AddGroupModifier {
        targets,
        layer: "restrictions".into(),
        modifier: Box::new(Modifier::Restrict {
            restriction: Restriction::Action {
                action: "assign_combat_damage".into(),
                by: None,
                condition: None,
            },
        }),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn target(bind: &str, item_filter: FilterExpr) -> TargetSpec {
    TargetSpec {
        bind: bind.into(),
        count: [1, 1],
        item_filter,
        group_constraint: None,
    }
}

fn selected(bind: &str) -> EntitySetExpr {
    EntitySetExpr::Target { bind: bind.into() }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn board_unit() -> FilterExpr {
    all(vec![
        unit(),
        FilterExpr::AnyOf {
            filters: ["base", "battlefield"]
                .into_iter()
                .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                .collect(),
        },
    ])
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn controlled(player: PlayerExpr) -> FilterExpr {
    FilterExpr::ControlledBy { player }
}

fn enemy() -> FilterExpr {
    controlled(PlayerExpr::Opponent {
        player: Box::new(PlayerExpr::Actor {}),
    })
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
