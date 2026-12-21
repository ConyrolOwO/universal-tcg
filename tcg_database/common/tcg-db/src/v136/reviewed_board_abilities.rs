//! Signed V136 board abilities and spells using typed targets, effects and restrictions.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter,
        GrantDuration, Modifier, ObjectCostAction, OrderedTargetPair, PlayGrant, PlaySpec,
        Restriction, StatOperation, StaticAbility, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution, tokens::RECRUIT};

const FIRST: &str = "first";
const SECOND: &str = "second";
const TARGET: &str = "target";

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
        card: "riftbound:ahri-alluring",
        revision: "649513e07988eedd99379f88f84698ccc0ea29a112afd95c16c74674a63bf394",
        source: "6cd154b31b48da3de3f486cb74ad26f4f089a9c1fdc9274c94672f444e7809d8",
        program: "8107c5de3966ad9cbd97150a17a9334a8fa27869474fd557fc3d95cee075376b",
        metadata: "0f23fde279f3fcc400a3c5dce3cb827c95beef00ccbfefc36109731bc7aaa322",
        gameplay: "e23a4d98101e772b61800be58483dd52fe0bc6f972653a5b148286a4168773bf",
    },
    Pin {
        card: "riftbound:angler-beast",
        revision: "d5e6ecbb9e4e924d8c06a7a02e4a3812d99aed1d6cb3b1507b471903541134ab",
        source: "e4ab80f5f9c54a8258793994076e329a530f1acc4fa13365f64f9a469bc4747c",
        program: "036a383a63ec07f657c63090976690e1f87e0d36aa152516b224245692906dfb",
        metadata: "8befc9fb64970d9d499ec60263baebcef239c9e1209410e045b733a7dfea586f",
        gameplay: "6c6c8caa18078fbf6ecb671a6f71c631ac7ed72b0a859cf402b7edf6578ebf84",
    },
    Pin {
        card: "riftbound:beast-below",
        revision: "c374ee9f1e88d3ed5bdf2ba4a2b84f3df2cf4bd66b1e2ab0e9784734ec85c538",
        source: "a0a9f6627894a41c17d6637a8386aa0119f284826484ed992ce6fc4e6834d53a",
        program: "5fc69fbbd39de732deb62c50ad7e719efbef36b560f3d6642240d19dec8eb53b",
        metadata: "238b22ef2eb144d4a9ac5762841af29072b6eeb64b526ddf441852adb701ffc1",
        gameplay: "a46568780068c0dee70ca216013c9dffc9122aa9b6408734afbb27acc987cd0e",
    },
    Pin {
        card: "riftbound:bilgewater-bully",
        revision: "828b0c37cec2cc657ca7093600f3ecdd67a5d5283dc1643629b408810d7ba44c",
        source: "503c35061cb55866f4d0809d325ec89e1ac55dfb172af4721b9e58d733d39d04",
        program: "e1f0e26d3c7bfd9e680fd342d3ab8627a06ac0df72cc2194ba77704bdaeeb0b6",
        metadata: "44d13bff318e104cfc843a260dc2f6d71e49a56142a52366fb67642fa735643b",
        gameplay: "8421341a1d94db7d42958ffd78236b8a415702467b109f042b879f44e639ddbc",
    },
    Pin {
        card: "riftbound:caitlyn-patrolling",
        revision: "abc84e9cf56bee534693930d8681e7873205c577288ebb29eded055a9626c189",
        source: "305a15bcfc3bcd06f97d2e4a8d1808e2d12977435e6a7d00875470217b3f13d5",
        program: "24078f5d4511f769cb50858ef481f40efa5a423dcabd4588afd4f99b7b9fb9a7",
        metadata: "c427f9eb4ddd78810dad8d6127de5e80e3609a39a98d424454091928c216b7c2",
        gameplay: "93c3e90a058b0441e87f2d84cf006c50bb4bc36b403fc14a6ccae6669162234e",
    },
    Pin {
        card: "riftbound:dragon-form",
        revision: "9b687d94fb554d3a40a2b29ba4d805880fb97dfcbc54f134c58270338c8547e1",
        source: "284f54dcc824d94401e100ea082920bce93dee0b9496d00b4b671f872dea56e9",
        program: "9d611bf519e498efeab92f7a9f933bff3027af0d3499fd604a0e6475ff0e30c0",
        metadata: "d9b297f3726c29d09229631e859fdfc0713934c354d1aa7d7b88c07c13abdea8",
        gameplay: "5b4b52ebadd89524a52a7409dec025fd259b142e95bfa372b426f1a9a4d3a0d3",
    },
    Pin {
        card: "riftbound:guardian-of-the-passage",
        revision: "ae7872b54302b03684326b041c4eae5da678b84a64ce29e6ac694714c9f7e2d4",
        source: "83db7c4ff8c2b57958f300472fb896600441f7ff2592c076db44ad372202d507",
        program: "bc219542672b780682d740e3e43e75248100ac66fc0b6631876ade75bd4f294d",
        metadata: "a80d38e375cee3061c835b5f497e0a74399651aa04111f494ea147b88b8ff62f",
        gameplay: "69a048b13ebf6b06d148ae1c3951ce2117883a32c1f16dfa550b128756182de3",
    },
    Pin {
        card: "riftbound:guttural-roar",
        revision: "dd53be5906a77a458b988e1affcaef63fc73e88e457a44bfc307c01d01527220",
        source: "d148d7fbace209e4d8e32fa219b86d4dd696ddc85e9c695ee9bd5d026d516f5a",
        program: "66fadbc99d2f3a5c883bb00109ddcaa80b278101368baeeeaf8c8ab2b99ada51",
        metadata: "5a05b35922fc3157b29b7010f1323092ef46bb91bd41824bd5da8e33495825fd",
        gameplay: "fb26704734f1cb0d7331f6fca498512618f1d20b8f5392d5f37742e39a17477a",
    },
    Pin {
        card: "riftbound:hunker-down",
        revision: "27996cbc3c442c8f01853d777a667ea7c0820ab1dc645f1408548a8741403c13",
        source: "7450fbfdf55ded2bdae97d8af7944922b89e5dfe250bf2499c104e156c01213a",
        program: "8cfe2c4f2d3f25657885452e9a86285c81d73420ce535797f77928b97867d8c8",
        metadata: "251a4a4e0a89b882ca78a249fa17fa2e138f7a6d9336f17737eaf520cec84af5",
        gameplay: "b9bd4d0507fb280fb645df0675d247da09cb5b1966a47e70f13a014204d2821c",
    },
    Pin {
        card: "riftbound:lulu-whimsical",
        revision: "5b255a65e379a0a76358d1bdbe6614e0f0e38f869eec0f4a0e2345b257ee39ed",
        source: "b404bcc335661853b8c83cb8a126680de3e46a8196a09877c2e6a4cd5a4cfa94",
        program: "90acae5850259bd3ee34b96f231a2d36567c9e1d87aad4fa1de0ab8a60dce9ce",
        metadata: "d04a35d822576168fb95d01729cbf11b909a707d12aeebc031194e2b21ba4e0b",
        gameplay: "ba733344d6379459a9375a6f8b469986690072b8b8a1a568c8fa8a16c7d5eca5",
    },
    Pin {
        card: "riftbound:noxian-drummer",
        revision: "69c9763d91f00b0669820b5d1736970f9b48474c4eb736aac796a9bc38854f4d",
        source: "ddba415e9f26bb37703af4c7e77eb173e18d188ff443f060139be5e09c05ded1",
        program: "dc422b1b7f6257f4b6e77ba61aae484b4f0d624ae6a229ce9e617bca6bf870c3",
        metadata: "41bea4b7fc6a67f5afba0b712b8d0b1842784b10d9800ac0d79fea5436438e2a",
        gameplay: "3b521b5d12bbd162e6ee1c318e797b8e4f49119368fb39417bb21dca7b1fb138",
    },
    Pin {
        card: "riftbound:patched-porobot",
        revision: "6db91e07f21f5cbc82b905071bf9624023afff27375f2afae7682fb21ffeef8b",
        source: "f6ca53f7eed500d36f863eebfc07cef35f9460e21c065984ff2bdfbd5821ab73",
        program: "87c3a9aad906d04ab959089b9700bed4b34643268f03960a576d7e8b230aefc4",
        metadata: "b6ea984142f2eab1600cc29358deffde7447d7d28a8846cf5ca322aba8934d3e",
        gameplay: "9ec726033c4d78cdb15229f888c5cbdcec88a2a3a1aa79f604a334588a724e8d",
    },
    Pin {
        card: "riftbound:public-execution",
        revision: "c446d29609aac0e32acbcb606a44d73b6a6f2deeec3d49961b2fc3318a24c32b",
        source: "b5d3203d9bd44b6cbe57ef3233a820db33152401b6df0f31e090e4d159e3bd78",
        program: "d656df33e0bc603a5aa13a3a0bd2e064060cde1b7610c010dd5b97341513e4d6",
        metadata: "079bfab30180a35649406a67a2bb56b9ab3337c5460024f89cb88a96fff43f2a",
        gameplay: "ff427a337891f35b266b10631ea977be415231250249689d65de1a0fdbfcdc20",
    },
    Pin {
        card: "riftbound:renata-glasc-mastermind",
        revision: "2a13c2f69d68ea088881a96afdfc65a0ffb86ede898a6239a53a545d976a62e3",
        source: "8e18e6e3c180aa8db52a8fe675784b266028021ac58f537a5461354293d6b0e2",
        program: "c649e16862ee80f0098068af1d538da4a88c3b054508f0b554121bd6e776a8a3",
        metadata: "5b7b1a8e82daf929c9352e39862e6e3856c43db1507fb6a719fb164c48090024",
        gameplay: "ecf8403972db95f938af496e9d53f56e6d0e11490a0ee258bf137b1c0f1600be",
    },
    Pin {
        card: "riftbound:ruin-runner",
        revision: "832fa0d40ddc06c559cec747e9fb69b7444cde2d83e3218a949ed3c63783aa1e",
        source: "beaa8d4104adb00ee0842a89a6e5ddf3e7b94b3af54727a6aeb91cc524019253",
        program: "d69c92600d86bf3103e694b373c40adc2de8bad86e587c323c140bea6c1608cd",
        metadata: "5c94468c6f795c4fc5f0cae4d7df98d79f799b05c2e10a0a1d7497ee362e592e",
        gameplay: "e40e0f93be07cc63583bc1fc55755a5d18d87d31dd681acc0abb0ef1287144ba",
    },
    Pin {
        card: "riftbound:twilight-shroud",
        revision: "6579cdfc84a280b7d2cbf8fee38cdae385c336a72d4704ff326ee352ae60686d",
        source: "8c7d686661a740f7d1f2a23ce99da258d63525e2819e4ac253b0ed5c4102529f",
        program: "78100585c0b0778cd1bd37bc36de67bb981e4318124a74936190e94a44a2d308",
        metadata: "980369e300e74e751ecb4c235be58b9791a874411c57b41d18b8d95ad6db0427",
        gameplay: "6160dcef5d49f12509110867818aa6149949a1007056ca319f3e895ffb5cdb2b",
    },
];

fn verify(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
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
            "riftbound.reviewed_board_abilities",
            "the full printed source, ability tape, or destination gameplay changed",
        ));
    }
    Ok(Some(pin))
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    let Ok(Some(pin)) = verify(slot, gameplay) else {
        return &[];
    };
    match pin.card {
        "riftbound:bilgewater-bully" => &["Ganking"],
        "riftbound:guttural-roar" => &["Empowered"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verify(slot, gameplay)? else {
        return Ok(false);
    };
    match pin.card {
        "riftbound:ahri-alluring" => card.effects.push(trigger(
            self_event("hold"),
            TriggerCapture::Current,
            false,
            vec![],
            vec![point()],
        )),
        "riftbound:angler-beast" => card.effects.push(trigger(
            entry(),
            TriggerCapture::Current,
            false,
            vec![],
            vec![return_to_owner(matching(all(vec![
                board_unit(),
                FilterExpr::Compare {
                    comparison: Comparison::LessOrEqual {},
                    left: might(EntityExpr::CurrentTarget {}),
                    right: integer(2),
                },
            ])))],
        )),
        "riftbound:beast-below" => card.effects.push(trigger(
            entry(),
            TriggerCapture::Current,
            false,
            vec![
                target(
                    FIRST,
                    all(vec![board_unit(), actor_control(), exclude_source()]),
                ),
                target(SECOND, all(vec![board_unit(), not(actor_control())])),
            ],
            return_pair(),
        )),
        "riftbound:bilgewater-bully" => {
            let level = FilterExpr::Compare {
                comparison: Comparison::Greater {},
                left: counter("buff", EntityExpr::CurrentTarget {}),
                right: integer(0),
            };
            card.static_abilities.push(static_modifier(
                all(vec![source_filter(), level]),
                "keywords",
                Modifier::AddKeyword {
                    keyword: "Ganking".into(),
                    argument: None,
                },
            ));
        }
        "riftbound:caitlyn-patrolling" => caitlyn(card),
        "riftbound:dragon-form"
        | "riftbound:guttural-roar"
        | "riftbound:hunker-down"
        | "riftbound:twilight-shroud" => spell(card, slot)?,
        "riftbound:guardian-of-the-passage" => card.effects.push(trigger(
            self_event("hold"),
            TriggerCapture::Current,
            true,
            vec![target(
                TARGET,
                all(vec![
                    FilterExpr::InZone {
                        zone: actor_zone("trash"),
                    },
                    FilterExpr::OwnedBy {
                        player: PlayerExpr::Actor {},
                    },
                    FilterExpr::AnyOf {
                        filters: vec![kind("unit"), kind("gear")],
                    },
                ]),
            )],
            vec![emit(Intent::MoveToOwner {
                cards: targets(TARGET),
                zone: "hand".into(),
            })],
        )),
        "riftbound:lulu-whimsical" => card.effects.push(trigger(
            self_event("move"),
            TriggerCapture::Current,
            true,
            vec![target(TARGET, all(vec![board_unit(), exclude_source()]))],
            vec![set_might(targets(TARGET), integer(4))],
        )),
        "riftbound:noxian-drummer" => card.effects.push(drummer()),
        "riftbound:patched-porobot" => patched_porobot(card),
        "riftbound:public-execution" => public_execution(card, &slot.slot)?,
        "riftbound:renata-glasc-mastermind" => card.effects.extend([
            activation(
                "rules-draw",
                vec![resource("energy", 1), resource("power_mind", 1)],
                vec![],
                vec![draw()],
            ),
            activation(
                "rules-gain-point",
                vec![
                    resource("energy", 4),
                    resource("power_mind", 4),
                    exhaust_source(),
                ],
                vec![],
                vec![point()],
            ),
        ]),
        "riftbound:ruin-runner" => card.static_abilities.push(static_modifier(
            source_filter(),
            "restrictions",
            enemy_target_protection(source()),
        )),
        _ => unreachable!("verified V136 board ability"),
    }
    Ok(true)
}

fn caitlyn(card: &mut CardBehaviorIR) {
    card.static_abilities.push(static_modifier(
        source_filter(),
        "keywords",
        Modifier::AddKeyword {
            keyword: "Backline".into(),
            argument: None,
        },
    ));
    let amount = IntExpr::Max {
        left: Box::new(integer(0)),
        right: Box::new(might(source())),
    };
    card.effects.push(activation(
        "rules-source-might-damage",
        vec![exhaust_source()],
        vec![target(TARGET, all(vec![kind("unit"), zone("battlefield")]))],
        vec![when(
            BoolExpr::Matches {
                entity: source(),
                filter: Box::new(board_unit()),
            },
            vec![emit(Intent::DealGroupDamage {
                targets: targets(TARGET),
                amount,
                source: None,
            })],
        )],
    ));
}

fn drummer() -> Effect {
    let destination = ZoneExpr::Input {
        name: "event_destination".into(),
    };
    let mut effect = trigger(
        self_event("move"),
        TriggerCapture::EventDestination,
        false,
        vec![],
        vec![emit(Intent::QueueTokenPlays {
            player: PlayerExpr::Actor {},
            token_card: RECRUIT.into(),
            count: integer(1),
            destination: destination.clone(),
            ready: false,
        })],
    );
    let Effect::Triggered { condition, .. } = &mut effect else {
        unreachable!("movement trigger")
    };
    *condition = Some(BoolExpr::ZoneHasKind {
        zone: destination,
        zone_kind: "battlefield".into(),
    });
    effect
}

fn patched_porobot(card: &mut CardBehaviorIR) {
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into(), "champion".into()],
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: None,
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        entry_orientation: Some(Orientation::Exhausted),
        ..PlaySpec::default()
    });
    let rest = matching(all(vec![
        kind("gear"),
        actor_control(),
        not(FilterExpr::SameAllocation { entity: source() }),
        FilterExpr::AnyOf {
            filters: vec![
                FilterExpr::InZone {
                    zone: actor_zone("base"),
                },
                zone("battlefield"),
            ],
        },
    ]));
    card.effects.push(trigger(
        entry(),
        TriggerCapture::Current,
        false,
        vec![],
        vec![when(
            compare(Comparison::GreaterOrEqual {}, count(rest), integer(3)),
            vec![draw()],
        )],
    ));
}

fn public_execution(card: &mut CardBehaviorIR, slot: &str) -> Result<(), Unsupported> {
    let friendly = all(vec![board_unit(), actor_control()]);
    let valid_first = EntitySetExpr::Filtered {
        entities: Box::new(targets(FIRST)),
        filter: Box::new(friendly.clone()),
    };
    let second = all(vec![
        board_unit(),
        not(actor_control()),
        FilterExpr::Compare {
            comparison: Comparison::Greater {},
            left: count(valid_first),
            right: integer(0),
        },
        FilterExpr::Compare {
            comparison: Comparison::Less {},
            left: might(EntityExpr::CurrentTarget {}),
            right: might(EntityExpr::Target { bind: FIRST.into() }),
        },
    ]);
    install_hand_resolution(
        card,
        slot,
        TimingOverride::Inherit {},
        PlaySpec {
            targets: vec![target(FIRST, friendly), target(SECOND, second)],
            ordered_pair: Some(OrderedTargetPair {
                first: FIRST.into(),
                second: SECOND.into(),
                distinct_locations: false,
                same_controller: false,
                same_location: false,
            }),
            alt_routes: vec![flow(vec![resource("energy", 5), resource("power_wild", 2)])],
            ..PlaySpec::default()
        },
        vec![when(
            BoolExpr::All {
                conditions: vec![nonempty(FIRST), nonempty(SECOND)],
            },
            vec![emit(Intent::Destroy {
                cards: targets(SECOND),
            })],
        )],
    )
}

fn spell(card: &mut CardBehaviorIR, slot: &LegacySlot) -> Result<(), Unsupported> {
    let target_entity = EntityExpr::Target {
        bind: TARGET.into(),
    };
    let mut filter = board_unit();
    let mut timing = TimingOverride::Inherit {};
    let mut alt_routes = Vec::new();
    let body = match slot.card_id.as_str() {
        "riftbound:dragon-form" => {
            alt_routes.push(flow(vec![resource("energy", 3)]));
            vec![set_might(targets(TARGET), integer(5))]
        }
        "riftbound:guttural-roar" => {
            timing = TimingOverride::Named {
                timing: "action".into(),
            };
            vec![when(
                nonempty(TARGET),
                vec![add_might(
                    targets(TARGET),
                    IntExpr::If {
                        condition: Box::new(compare(
                            Comparison::Greater {},
                            counter("empowered", target_entity),
                            integer(0),
                        )),
                        then: Box::new(integer(4)),
                        otherwise: Box::new(integer(2)),
                    },
                )],
            )]
        }
        "riftbound:hunker-down" => {
            filter = all(vec![filter, actor_control()]);
            timing = TimingOverride::Named {
                timing: "reaction".into(),
            };
            vec![
                when(
                    nonempty(TARGET),
                    vec![
                        emit(Intent::SetGroupOrientation {
                            targets: targets(TARGET),
                            orientation: Orientation::Ready,
                        }),
                        restrain(
                            target_entity,
                            Restriction::Action {
                                action: "move".into(),
                                by: None,
                                condition: None,
                            },
                        ),
                    ],
                ),
                draw(),
            ]
        }
        "riftbound:twilight-shroud" => {
            filter = all(vec![filter, actor_control()]);
            alt_routes.push(flow(vec![resource("energy", 2)]));
            vec![when(
                nonempty(TARGET),
                vec![
                    add_might(targets(TARGET), integer(1)),
                    alter(
                        target_entity.clone(),
                        "restrictions",
                        enemy_target_protection(target_entity),
                    ),
                ],
            )]
        }
        _ => unreachable!("verified board spell"),
    };
    install_hand_resolution(
        card,
        &slot.slot,
        timing,
        PlaySpec {
            targets: vec![target(TARGET, filter)],
            alt_routes,
            ..PlaySpec::default()
        },
        body,
    )
}

fn return_pair() -> Vec<Instruction> {
    vec![Instruction::Branch {
        condition: Box::new(nonempty(FIRST)),
        then: vec![Instruction::Branch {
            condition: Box::new(nonempty(SECOND)),
            then: vec![return_to_owner(EntitySetExpr::Entities {
                entities: vec![
                    EntityExpr::Target { bind: FIRST.into() },
                    EntityExpr::Target {
                        bind: SECOND.into(),
                    },
                ],
            })],
            otherwise: vec![return_to_owner(targets(FIRST))],
        }],
        otherwise: vec![when(
            nonempty(SECOND),
            vec![return_to_owner(targets(SECOND))],
        )],
    }]
}

fn entry() -> EventFilter {
    EventFilter {
        completed_play: Some(CompletedPlayFilter {
            card_type: Some("unit".into()),
            ..CompletedPlayFilter::default()
        }),
        ..self_event("completed_play_before_observers")
    }
}

fn self_event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: None,
        subject: Some(source_filter()),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn trigger(
    event: EventFilter,
    capture: TriggerCapture,
    optional: bool,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: format!("rules-{}", event.event),
        active_zones: board_zones(),
        event: Box::new(event),
        capture,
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

fn activation(
    id: &str,
    payments: Vec<Cost>,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Activated {
        id: id.into(),
        active_zones: vec!["battlefield".into()],
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage { payments }],
        },
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn flow(payments: Vec<Cost>) -> PlayGrant {
    PlayGrant {
        id: Some(super::flow::FLOW_ROUTE_ID.into()),
        origin_zones: vec!["trash".into()],
        target_filter: None,
        timing: TimingOverride::Inherit {},
        cost_override: CostOverride::Alternative {
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
        },
        condition: Some(BoolExpr::ZoneEquals {
            left: ZoneExpr::EntityZone { entity: source() },
            right: actor_zone("trash"),
        }),
        exit_replacement: Some(ZoneExpr::Owned {
            zone: "banish".into(),
            owner: PlayerExpr::Owner { entity: source() },
        }),
        duration: GrantDuration::Static {},
    }
}

fn static_modifier(filter: FilterExpr, layer: &str, modifier: Modifier) -> StaticAbility {
    StaticAbility {
        id: "rules-static".into(),
        active_zones: board_zones(),
        filter,
        condition: None,
        layer: layer.into(),
        modifiers: vec![modifier],
    }
}

fn enemy_target_protection(entity: EntityExpr) -> Modifier {
    Modifier::Restrict {
        restriction: Restriction::Target {
            by: Some(PlayerExpr::Opponent {
                player: Box::new(PlayerExpr::Controller { entity }),
            }),
            source: None,
        },
    }
}

fn restrain(entity: EntityExpr, restriction: Restriction) -> Instruction {
    alter(entity, "restrictions", Modifier::Restrict { restriction })
}

fn alter(target: EntityExpr, layer: &str, modifier: Modifier) -> Instruction {
    emit(Intent::AddModifier {
        target,
        layer: layer.into(),
        modifier: Box::new(modifier),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn set_might(targets: EntitySetExpr, amount: IntExpr) -> Instruction {
    modify_might(targets, amount, "set_might", StatOperation::Set {})
}

fn add_might(targets: EntitySetExpr, amount: IntExpr) -> Instruction {
    modify_might(targets, amount, "add_might", StatOperation::Add {})
}

fn modify_might(
    targets: EntitySetExpr,
    amount: IntExpr,
    layer: &str,
    operation: StatOperation,
) -> Instruction {
    emit(Intent::AddGroupModifier {
        targets,
        layer: layer.into(),
        modifier: Box::new(Modifier::Stat {
            stat: "might".into(),
            operation,
            amount,
        }),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn exhaust_source() -> Cost {
    Cost::Object {
        action: ObjectCostAction::Exhaust {},
        candidates: all(vec![
            source_filter(),
            FilterExpr::Orientation {
                orientation: Orientation::Ready,
            },
        ]),
        count: [1, 1],
        bind: None,
    }
}

fn resource(name: &str, amount: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: name.into(),
        amount: integer(amount),
    }
}

fn count(entities: EntitySetExpr) -> IntExpr {
    IntExpr::Count { entities }
}

fn might(entity: EntityExpr) -> IntExpr {
    IntExpr::DerivedStat {
        entity,
        stat: "might".into(),
    }
}

fn counter(name: &str, entity: EntityExpr) -> IntExpr {
    IntExpr::Counter {
        entity,
        counter: name.into(),
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn nonempty(bind: &str) -> BoolExpr {
    compare(Comparison::Greater {}, count(targets(bind)), integer(0))
}

fn compare(comparison: Comparison, left: IntExpr, right: IntExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right,
    }
}

fn when(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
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

fn draw() -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn point() -> Instruction {
    emit(Intent::AwardPoints {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn return_to_owner(cards: EntitySetExpr) -> Instruction {
    emit(Intent::ReturnToOwner {
        cards,
        zone: "hand".into(),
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

fn targets(bind: &str) -> EntitySetExpr {
    EntitySetExpr::Target { bind: bind.into() }
}

fn matching(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(filter),
    }
}

fn board_unit() -> FilterExpr {
    all(vec![
        kind("unit"),
        FilterExpr::AnyOf {
            filters: board_zones().iter().map(|name| zone(name)).collect(),
        },
    ])
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn actor_zone(name: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: name.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn source() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn source_filter() -> FilterExpr {
    FilterExpr::Entity { entity: source() }
}

fn exclude_source() -> FilterExpr {
    not(source_filter())
}

fn kind(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn zone(name: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: name.into() }
}

fn actor_control() -> FilterExpr {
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

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
