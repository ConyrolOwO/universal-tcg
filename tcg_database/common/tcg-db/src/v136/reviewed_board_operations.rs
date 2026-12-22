//! Frozen V136 board departures, field spells, named damage and Recruit plays.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Effect, EventFilter, GrantDuration, Modifier, PlayMode, PlaySpec,
        PlayTurnRelation, StatOperation, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, OutcomeStatus,
        PlayerExpr, ZoneExpr,
    },
    instructions::{DirectedDamage, Instruction, Intent, KeywordGrant, Operand},
};

use super::{
    LegacySlot, Unsupported, resource_gear::GOLD, spells::install_hand_resolution, tokens::RECRUIT,
};

const TARGET: &str = "target";
const MEMBER: &str = "member";
const REDUCED: &str = "reduced";
const EXIT: &str = "exit";
const MECHANISM: &str = "ability.reviewed_board_operations";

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
        card: "riftbound:adaptatron",
        revision: "aa635fba21e508bd2b14661e2918695ec57b66988e577d356435375fa19fe291",
        source: "2f1fc06c8a6cf5691bca32b0a04d2285838b266c40a707fabbadd4b176511d49",
        program: "3072a58c8d07bfaeac544aababc4a5e1f77978f3a2c09a58a04332eeee1c3752",
        metadata: "8bd0ab103687bcdf06bb3a59742e46e010ae35c1daf2786cd5b629eb1ba0cdd2",
        gameplay: "c98333ff4891fbf26b3e0e3f23c59e0d4a499f32c82b519cf9a367cb5e27fd75",
    },
    Pin {
        card: "riftbound:carnivorous-snapvine",
        revision: "c27a02865427c1dfd3b848706f53f9f7b503d1250c3f5bb9282ccdac661ca638",
        source: "376b33f9f8d2e3e060ae6e560ae2bb827d9dfcda6d1c00c56efffcd574701997",
        program: "dd7be8f2e6bd52db7c8b8172ff9d050006cf8fe1d6a2c988639f7545850d9b3f",
        metadata: "311bca8f67f3f035600fcb5ebeb684c583a3600538b1f7dee17a541b17f32a6c",
        gameplay: "10f0144d8aedbe6dfce4b8d76535b392f7a8618a5ad7dea71cd8233cc3b4dc0c",
    },
    Pin {
        card: "riftbound:disarming-rake",
        revision: "a408d7491bd5d62ee9661e253a93522089938e18d6e4d770f810fb8c83f51b8a",
        source: "2d53e16ac8ff6c97dd5ef5274d4f96f25252af3c2dadaf376790e819c2dfa8e2",
        program: "19cd9e731c655e7f93a95171505e4dfb404330f09b8d634b05afd01e575ac02e",
        metadata: "f0bd51e97d39001b659fd410cfc7fd3f2ad9b202cf586c0e7605a083d97ea2e9",
        gameplay: "087fb89a62a66116bbd0481f80973fce0cfc14d9a071305e96aea94cce2bcf25",
    },
    Pin {
        card: "riftbound:downwell",
        revision: "88b74ebedb05141344ccacacffeeea065b877401caee8dbe189844d32da2941d",
        source: "ac405a67eb24c481a85340c1f0ec21aca75497a6852807b998ae9b8ff19e9a59",
        program: "62062565164c0f97e08d394f6b83ec7c62b0db83f5f0b97c2b63fcc214e6ba12",
        metadata: "d8af7842c5ec89336773226cfa2ad566d17de0433b87ae9a94db9fdcaf78da13",
        gameplay: "358abef6ae94cf77d3868da7c1bd9e83c9af91538784c6270011c2ddcfa67f3e",
    },
    Pin {
        card: "riftbound:factory-recall",
        revision: "8f64af5d3d991a3cc62abebb34dbd933348a4c82e664d872fb64c3c002b4e775",
        source: "57332c6c3ddbea4a2957f8105ef4d3db62835a3385ecb6b29c3e67e64f85da0a",
        program: "8de505f426610cd514e418ab678d17aa0efae76fec44b810fc3aa07e95217302",
        metadata: "119e7aa15c18fdda129e4dca9bfb413e3a4a1373097f38641d6801b0cd94257a",
        gameplay: "fb737ca08b6e5ac399fba763e0a5c98bedeee67cc175b04d04af93f94aadfe42",
    },
    Pin {
        card: "riftbound:faithful-manufactor",
        revision: "7165c41aa3471a27f7679bfe4c1483c1ab26f927e2b7cd16137012c0a31c92cb",
        source: "9f584f391156fd6a34e008ce0e51d6e6fa4c7d7b73ad4f7d72b707abfed63978",
        program: "9ef32ba77c45f84e5e9bc0d99d136d276984fa100a2e199e09ea08580664d28b",
        metadata: "bc3ae0d0caf6d13496518037e17be7efc789a3b2a2285dd2c3553684e65a1fa0",
        gameplay: "36a649f02385e5f7dc18d2a239c295fdfce39f0ef9334bc0e587e875f3520934",
    },
    Pin {
        card: "riftbound:firestorm",
        revision: "17073037761fbce08bf1f83b735c864cb441b338ab1a51bb6945f479ecc239c7",
        source: "95a3c682efa3aee1c09e48f831c266478721af4d7d8d66bddd6691f2e41aa100",
        program: "e5702513f0fe423c8044e080ded298e690c451e151854ceeb21a8654e7109adb",
        metadata: "ee1e4e0b5d442e507bdffaa986c27452b64acbd15016740a44cb9a7b9a5f264b",
        gameplay: "4ca5ca041402412b91f3f1cf0bdcac1e44f790445872d19530aaf9f6748e1bab",
    },
    Pin {
        card: "riftbound:for-demacia",
        revision: "eafc980aa5ea489e61f82f97eca49ed5af565a21086e1a6665fc8e7f04bb7445",
        source: "879f5eab2160836f8fd8205951bc12193ee3bf3079d0746491e88e5bb7b2aba4",
        program: "4a0081eb81c88c124086ae394754fc50d336da73509cab1ef8feb374ccd0c0e0",
        metadata: "436b76334fd266f42ca93b657f837b08c3a9405c7707fb75e0c3eebbc6bb98ce",
        gameplay: "41cc22f33ee52565b18022df084acdfea05da80d9075797661933bba756917a5",
    },
    Pin {
        card: "riftbound:noxian-demolitionist",
        revision: "837735887e56ba2edf0f2cf7611648e40412d57167873d2ec8b3dca9698a0677",
        source: "82d76d6fde26aab7aee8447da640f261439d5bbff8609616ad6683a59e15a694",
        program: "bcfde40f2f9ea65155f9ce1a382a8977418e933c09474125312f1085cc00dee8",
        metadata: "2c9a608cd53a429c6f07e4175e01f847e4881fc4c15f99bab86d6e63a14a877e",
        gameplay: "3dcc3e7f40b3e7e9c24a5e99a64818bbecf83410b45e9aee42a66d172d7c2c86",
    },
    Pin {
        card: "riftbound:pickpocket",
        revision: "0e7946f986a3ae519631b248a662acb7acf063db0e0d8d4a0c1362ef88c2d742",
        source: "9fbdf7bc99cfdc35bd403e9a16efaf88c2d638ee5ca42d67297891a5bbea48c5",
        program: "c7ac29d6bf624a9575d0329147ee14e1ae3eeab2688f94be4692bca252f125bb",
        metadata: "3cd14d8b6ecbcc156cc6b49bac4202e3f79a04e2c6fd2112479a7a7721ce2da8",
        gameplay: "dcf9afbe232a6317e55de6a53c67163df75644f2a1479507b17e0f8c6138a829",
    },
    Pin {
        card: "riftbound:salvage",
        revision: "dc88d877d1ba3708e954f224b9f677370e26d2d6f9a06269dfd80ac87815d3f4",
        source: "d8a2195268668ceda7865ac3e55dad6726b1f8fdeafa38e9d27abdfd4c5b9598",
        program: "cfa122339a8e5e14a87ae5dbdee47fda7d160a712ff42b13c980cea00522d0c8",
        metadata: "5aaa4c53708c753a03aa61fc6d52e3d59f72d6e6989b2e543bf792900429cf32",
        gameplay: "c75f6035ecfa0434052fa115e4b952393286d7e902aa2d05c9ce22d28287b5d6",
    },
    Pin {
        card: "riftbound:siphon-power",
        revision: "693e4be8b59b04ddc47881ffc29970daf6b6bab5b4aaf0fe0231afcba1a49bd0",
        source: "ae6dd9ee64c016e0a0d15e4e9eeeaba089e78d2deb12cdb5fd94a3efe2da42c8",
        program: "3a499cfb30cd4973f594425f8037250bee70ca0973838662e5b6c87f454fa478",
        metadata: "d4667f2022732b94e52300a964a171a9c855e4da7c7132b4c0c3c33ce0b1a8e4",
        gameplay: "7bacda47e5439b7f8bf382f103260cedadfbc182b4491294c0d9616492f103fa",
    },
    Pin {
        card: "riftbound:stalwart-goatherd",
        revision: "8ee232f693dbe6069e7276c856b7d8c36f2bec0c557e2d952c4ec7e9f21cf900",
        source: "858cc5d81a5370d1ad2f8f7f8267e7fc8deb14767f4b48410f8f56d5ae9a7775",
        program: "aea6b0cc110f09a1341825d97e06b5dffc22aefd842992493786e7ddf0c370ed",
        metadata: "cb6f35132206677a330c596a91132950dba4770172c1ddcf2f3e1670b2844092",
        gameplay: "4a1e2dcc2f577095f4afa911c8295e629ad2260c37ee6ada7c19ab75ae4a825b",
    },
    Pin {
        card: "riftbound:thermo-beam",
        revision: "fe3d8009ff6f1dade4d2edb679ee43bef7ff74f98a2c746bc57584d542ce5122",
        source: "b49f08eaf0c6a41061290f67aee24ba0b735c5382653d308fcd468dff3fa2498",
        program: "b7c5a61cb163018e6d33cb45864e73603437ede64dcdf1a41357e976101eed33",
        metadata: "be2dbc1fab1c5d6a9e3c25076fba8264200d12729de3ef1769ab11b9c66b03b9",
        gameplay: "f348ae609ce3d5941b2b9580e2fd3e93f9feb30e2e6c66f9e9cd8e60e7822ad9",
    },
    Pin {
        card: "riftbound:viktor-innovator",
        revision: "91ca1a0717863b20c3d942268f83e95768dd9a3b2f770e8c913f14cbcecd2212",
        source: "6b64f2774ea33a948c2a22d2e907ce86997cc6156c07beda9ca6a42423127ba4",
        program: "9fee77bbbc945c7e1465cb58cc2ba4ebdab7ca3281d9f708a68f9e97e5eb3ba1",
        metadata: "a0e4eccd9b4917ebd7d4eb0a2d99955dc3c7dea6fba325ff8f26f08754fd9ff2",
        gameplay: "be59edd576bbacb7c739c395179fe8b4d834fad5d3c898b3076c1a20e049920b",
    },
    Pin {
        card: "riftbound:yasuo-remorseful",
        revision: "0cf5ae95814e3bec110d9b71ee9ce6de865f63c421a90d63a53a8fd36f74c155",
        source: "06e7fede2111fff4e336fc1f77525b2e078944717b0b9294c7fe37bd9c75d216",
        program: "93894804964e03e2a4a59921f73d96e47a9db4ea06f7d8d50ad47099a47e9bd3",
        metadata: "ad41496aeff2c02d8e588fc61aeea17bba0e392e885acfec048822e0b94cb75b",
        gameplay: "af2d17ba7a23474e241afc1735a96b33e54c9adb03b2b85fe35d64e926298e8b",
    },
];

fn digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| digest(&bytes, expected))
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
        || !digest(slot.source_text.as_bytes(), pin.source)
        || !json_digest(&slot.instructions, pin.program)
        || !json_digest(&slot.metadata, pin.metadata)
        || !json_digest(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the complete signed board operation or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if matches!(verified(slot, gameplay), Ok(true)) && slot.card_id == "riftbound:for-demacia" {
        &["Shield"]
    } else {
        &[]
    }
}

pub(super) fn token(slot: &LegacySlot) -> Option<&'static str> {
    match slot.card_id.as_str() {
        "riftbound:pickpocket" => Some(GOLD),
        "riftbound:faithful-manufactor" | "riftbound:viktor-innovator" => Some(RECRUIT),
        _ => None,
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
        "riftbound:adaptatron" => {
            card.effects.push(trigger(
                unit_event("conquer"),
                true,
                vec![target(gear(), 1)],
                successful_destruction(branch(
                    BoolExpr::Matches {
                        entity: self_entity(),
                        filter: Box::new(all(vec![unit(), buff_count(Comparison::Equal {})])),
                    },
                    vec![emit(Intent::AddCounters {
                        targets: singleton(self_entity()),
                        counter: "buff".into(),
                        amount: integer(1),
                    })],
                )),
            ));
        }
        "riftbound:disarming-rake"
        | "riftbound:stalwart-goatherd"
        | "riftbound:pickpocket"
        | "riftbound:noxian-demolitionist" => {
            let (event, filter, body) = match slot.card_id.as_str() {
                "riftbound:disarming-rake" => (entry_event(), gear(), vec![destroy(targets())]),
                "riftbound:stalwart-goatherd" => (
                    entry_event(),
                    gear_energy(integer(4)),
                    vec![destroy(targets())],
                ),
                "riftbound:pickpocket" => (
                    entry_event(),
                    gear_energy(integer(1)),
                    successful_destruction(queue_token(GOLD, actor_zone("base"))),
                ),
                "riftbound:noxian-demolitionist" => (
                    unit_event("conquer"),
                    all(vec![
                        source_exists(unit()),
                        gear_energy(might(self_entity())),
                    ]),
                    vec![destroy(targets())],
                ),
                _ => unreachable!("verified targeted Gear destruction"),
            };
            card.effects
                .push(trigger(event, true, vec![target(filter, 1)], body));
        }
        "riftbound:salvage" => {
            install_spell(
                card,
                slot,
                vec![target(gear(), 0)],
                vec![
                    branch(
                        compare(Comparison::Greater {}, count(targets()), 0),
                        vec![Instruction::ChooseMode {
                            player: PlayerExpr::Actor {},
                            modes: vec![
                                mode("kill", vec![destroy(targets())]),
                                mode("decline", vec![]),
                            ],
                            bind: None,
                        }],
                    ),
                    emit(Intent::Draw {
                        player: PlayerExpr::Actor {},
                        count: integer(1),
                    }),
                ],
            )?;
        }
        "riftbound:factory-recall" => {
            install_spell(
                card,
                slot,
                vec![target(gear(), 1)],
                vec![return_to_hand(targets())],
            )?;
        }
        "riftbound:thermo-beam" => {
            install_spell(card, slot, vec![], vec![destroy(matching(gear()))])?;
        }
        "riftbound:downwell" => {
            // V136 snapshots both groups before moving Gear, then returns Units.
            install_spell(
                card,
                slot,
                vec![],
                vec![
                    bind_set("units", matching(unit())),
                    return_to_hand(matching(gear())),
                    return_to_hand(read_set("units")),
                ],
            )?;
        }
        "riftbound:firestorm" | "riftbound:for-demacia" | "riftbound:siphon-power" => {
            field_spell(slot, card)?;
        }
        "riftbound:carnivorous-snapvine" => {
            card.effects.push(trigger(
                entry_event(),
                false,
                vec![target(enemy_field_unit(), 1)],
                vec![branch(
                    BoolExpr::All {
                        conditions: vec![
                            BoolExpr::Matches {
                                entity: self_entity(),
                                filter: Box::new(unit()),
                            },
                            compare(Comparison::Greater {}, count(targets()), 0),
                        ],
                    },
                    vec![emit(Intent::DealDamageBatch {
                        hits: vec![hit(self_entity(), chosen()), hit(chosen(), self_entity())],
                    })],
                )],
            ));
        }
        "riftbound:yasuo-remorseful" => {
            let enemy_here = all(vec![
                enemy_field_unit(),
                source_exists(all(vec![
                    unit(),
                    FilterExpr::InZone {
                        zone: ZoneExpr::EntityZone {
                            entity: EntityExpr::RootCandidate {},
                        },
                    },
                ])),
            ]);
            card.effects.push(trigger(
                unit_event("attack"),
                false,
                vec![target(enemy_here, 1)],
                vec![branch(
                    BoolExpr::All {
                        conditions: vec![
                            BoolExpr::Matches {
                                entity: self_entity(),
                                filter: Box::new(unit()),
                            },
                            compare(Comparison::Greater {}, count(targets()), 0),
                        ],
                    },
                    vec![emit(Intent::DealGroupDamage {
                        targets: targets(),
                        amount: nonnegative_might(self_entity()),
                        source: None,
                    })],
                )],
            ));
        }
        "riftbound:faithful-manufactor" => {
            let play_site = FilterExpr::AnyOf {
                filters: vec![
                    FilterExpr::InZone {
                        zone: actor_zone("base"),
                    },
                    zone_kind("battlefield"),
                ],
            };
            card.effects.push(trigger(
                entry_event(),
                false,
                vec![],
                vec![branch(
                    BoolExpr::Matches {
                        entity: self_entity(),
                        filter: Box::new(all(vec![unit(), play_site])),
                    },
                    vec![queue_token(
                        RECRUIT,
                        ZoneExpr::EntityZone {
                            entity: self_entity(),
                        },
                    )],
                )],
            ));
        }
        "riftbound:viktor-innovator" => {
            let mut event = entry_event();
            event.subject = None;
            event.completed_play = Some(CompletedPlayFilter {
                card_only: true,
                turn_player: Some(PlayTurnRelation::Other),
                ..CompletedPlayFilter::default()
            });
            card.effects.push(trigger(
                event,
                false,
                vec![],
                vec![queue_token(RECRUIT, actor_zone("base"))],
            ));
        }
        _ => unreachable!("verified board operation"),
    }
    Ok(true)
}

fn field_spell(slot: &LegacySlot, card: &mut CardBehaviorIR) -> Result<(), Unsupported> {
    let friendly = field_members(controlled());
    let enemy = field_members(not(controlled()));
    let body = match slot.card_id.as_str() {
        "riftbound:firestorm" => vec![emit(Intent::DealGroupDamage {
            targets: enemy,
            amount: integer(3),
            source: None,
        })],
        "riftbound:for-demacia" => vec![emit(Intent::GrantKeywords {
            targets: friendly,
            grants: vec![KeywordGrant {
                keyword: "Shield".into(),
                argument: Some(integer(2)),
            }],
            active_zones: board_zones(),
            card_type: "unit".into(),
            duration: turn_end(),
        })],
        "riftbound:siphon-power" => vec![
            // Resolve the floor from the same pre-effect board as the friendly group.
            bind_set(
                REDUCED,
                field_members(all(vec![
                    not(controlled()),
                    FilterExpr::Compare {
                        comparison: Comparison::Greater {},
                        left: might(EntityExpr::CurrentTarget {}),
                        right: integer(1),
                    },
                ])),
            ),
            modify_might(friendly, 1),
            modify_might(read_set(REDUCED), -1),
        ],
        _ => unreachable!("verified Battlefield spell"),
    };
    install_spell(
        card,
        slot,
        vec![target(
            all(vec![card_type("battlefield"), zone_kind("battlefields")]),
            1,
        )],
        body,
    )
}

fn install_spell(
    card: &mut CardBehaviorIR,
    slot: &LegacySlot,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Result<(), Unsupported> {
    install_hand_resolution(
        card,
        &slot.slot,
        TimingOverride::Inherit {},
        PlaySpec {
            targets,
            ..PlaySpec::default()
        },
        body,
    )
}

fn trigger(
    event: EventFilter,
    optional: bool,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: format!("rules-{}", event.event),
        active_zones: board_zones(),
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: None,
        optional,
        chooser: optional.then_some(PlayerExpr::Actor {}),
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn unit_event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: None,
        subject: Some(FilterExpr::Entity {
            entity: self_entity(),
        }),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn entry_event() -> EventFilter {
    let mut event = unit_event("completed_play_before_observers");
    event.player = Some(PlayerExpr::Actor {});
    event.completed_play = Some(CompletedPlayFilter {
        card_type: Some("unit".into()),
        card_only: true,
        ..CompletedPlayFilter::default()
    });
    event
}

fn target(filter: FilterExpr, minimum: u16) -> TargetSpec {
    TargetSpec {
        bind: TARGET.into(),
        count: [minimum, 1],
        item_filter: filter,
        group_constraint: None,
    }
}

fn mode(id: &str, body: Vec<Instruction>) -> PlayMode {
    PlayMode {
        chain_target: None,
        declared_zone: None,
        id: id.into(),
        condition: None,
        additional_cost: None,
        targets: vec![],
        body,
    }
}

fn field_members(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::ZoneMembers {
        zone: ZoneExpr::Associated {
            relation: "site".into(),
            entity: chosen(),
        },
        filter: Box::new(all(vec![card_type("unit"), filter])),
    }
}

fn successful_destruction(followup: Instruction) -> Vec<Instruction> {
    vec![
        Instruction::EmitIntent {
            intent: Box::new(Intent::Destroy { cards: targets() }),
            bind: Some(EXIT.into()),
        },
        branch(
            BoolExpr::All {
                conditions: vec![
                    BoolExpr::OutcomeStatus {
                        outcome: EXIT.into(),
                        status: OutcomeStatus::Applied {},
                    },
                    BoolExpr::HasOutcomeDestination {
                        outcome: EXIT.into(),
                    },
                    BoolExpr::ZoneHasKind {
                        zone: ZoneExpr::OutcomeDestination {
                            outcome: EXIT.into(),
                        },
                        zone_kind: "trash".into(),
                    },
                ],
            },
            vec![followup],
        ),
    ]
}

fn return_to_hand(cards: EntitySetExpr) -> Instruction {
    emit(Intent::ReturnToOwner {
        cards,
        zone: "hand".into(),
    })
}

fn destroy(cards: EntitySetExpr) -> Instruction {
    emit(Intent::Destroy { cards })
}

fn queue_token(token: &str, destination: ZoneExpr) -> Instruction {
    emit(Intent::QueueTokenPlays {
        player: PlayerExpr::Actor {},
        token_card: token.into(),
        count: integer(1),
        destination,
        ready: false,
    })
}

fn modify_might(entities: EntitySetExpr, delta: i32) -> Instruction {
    Instruction::ForEach {
        entities,
        bind: MEMBER.into(),
        body: vec![emit(Intent::AddModifier {
            target: EntityExpr::Register {
                name: MEMBER.into(),
            },
            layer: "add_might".into(),
            modifier: Box::new(Modifier::Stat {
                stat: "might".into(),
                operation: StatOperation::Add {},
                amount: integer(delta),
            }),
            duration: turn_end(),
        })],
    }
}

fn hit(source: EntityExpr, target: EntityExpr) -> DirectedDamage {
    DirectedDamage {
        amount: nonnegative_might(source.clone()),
        source,
        target,
    }
}

fn nonnegative_might(entity: EntityExpr) -> IntExpr {
    IntExpr::Max {
        left: Box::new(integer(0)),
        right: Box::new(might(entity)),
    }
}

fn might(entity: EntityExpr) -> IntExpr {
    IntExpr::DerivedStat {
        entity,
        stat: "might".into(),
    }
}

fn enemy_field_unit() -> FilterExpr {
    all(vec![
        card_type("unit"),
        zone_kind("battlefield"),
        not(controlled()),
    ])
}

fn unit() -> FilterExpr {
    all(vec![card_type("unit"), on_board()])
}

fn gear() -> FilterExpr {
    all(vec![card_type("gear"), on_board()])
}

fn gear_energy(limit: IntExpr) -> FilterExpr {
    all(vec![
        gear(),
        FilterExpr::Compare {
            comparison: Comparison::LessOrEqual {},
            left: IntExpr::PrintedStat {
                entity: EntityExpr::CurrentTarget {},
                stat: "energy".into(),
            },
            right: limit,
        },
    ])
}

fn source_exists(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Compare {
        comparison: Comparison::Greater {},
        left: count(matching(all(vec![
            FilterExpr::Entity {
                entity: self_entity(),
            },
            filter,
        ]))),
        right: integer(0),
    }
}

fn buff_count(comparison: Comparison) -> FilterExpr {
    FilterExpr::Compare {
        comparison,
        left: IntExpr::Counter {
            entity: EntityExpr::CurrentTarget {},
            counter: "buff".into(),
        },
        right: integer(0),
    }
}

fn card_type(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn on_board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone_kind("base"), zone_kind("battlefield")],
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn controlled() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn not(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(filter),
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn self_entity() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn chosen() -> EntityExpr {
    EntityExpr::Target {
        bind: TARGET.into(),
    }
}

fn singleton(entity: EntityExpr) -> EntitySetExpr {
    EntitySetExpr::Entities {
        entities: vec![entity],
    }
}

fn targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn matching(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(filter),
    }
}

fn bind_set(name: &str, value: EntitySetExpr) -> Instruction {
    Instruction::Bind {
        bind: name.into(),
        value: Operand::EntitySet { value },
    }
}

fn read_set(name: &str) -> EntitySetExpr {
    EntitySetExpr::Register { name: name.into() }
}

fn count(entities: EntitySetExpr) -> IntExpr {
    IntExpr::Count { entities }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn compare(comparison: Comparison, left: IntExpr, right: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right: integer(right),
    }
}

fn branch(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise: vec![],
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn turn_end() -> Box<GrantDuration> {
    Box::new(GrantDuration::UntilEndOfTurn {})
}
