//! Frozen V136 target, placement, phase, and private deck effects.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter,
        GrantDuration, ModeSelection, Modifier, ObjectCostAction, PlayGrant, PlayMode, PlaySpec,
        PlayTurnRelation, RepeatCost, StatOperation, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{
        Instruction, Intent, MoveReason, Operand, Orientation, PrefixRemainder, PrefixSelection,
        PrintedCardFilter,
    },
};

use super::{LegacySlot, Unsupported, accelerate, hidden, spells::install_hand_resolution};

const TARGET: &str = "target";
const PRIMARY: &str = "primary";
const SECONDARY: &str = "secondary";
const MEMBER: &str = "member";
const DELTA: &str = "delta";
const MECHANISM: &str = "ability.reviewed_control";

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
        card: "riftbound:ahri-inquisitive",
        revision: "ff2d0436163907789622b72111551c12d9c84ee2665816ef8f4f817b1d93e10b",
        source: "e2c66786150d9f28490832941ab1d51137c81be3a3bc6ce696a75475774f2440",
        program: "7caf06aa865508c0d1c9b7adc1118d958dcc31753d385910e3f88a262c8ae301",
        metadata: "c322e44fd18d57ff4583db5f2afb6f4d1c94aa9723ac6b28e09092c1f34ee8fc",
        gameplay: "93acb0365963e3c39c811d72ee5d2f9df0867abaf0af46297f2619ec3444cbb5",
    },
    Pin {
        card: "riftbound:blastcone-fae",
        revision: "f56015b3a14d4e36e05cab17b30d2c3e712dc400e7ab909b52b66676143891cd",
        source: "6359ed614569222ddf1b31d1032d52a9ebfc662a86ee6282158e6a598e5205bc",
        program: "54541e535609e2b0b4c6173e93f391fe7e484d98fb2b7e6f34387556b06ec137",
        metadata: "bc8ac8db5b319e04fdb6810eca208ee53d7516ec2834bfc77b5e88d969f0abc9",
        gameplay: "0a20c0dd268440480302c1a1b8cb01b23928e0ca58599371b43d8f1962246ff0",
    },
    Pin {
        card: "riftbound:dusk-rose-lab",
        revision: "f0a0fff7dd3f08e0eed450fe45a5e762fe67eb7d447bb2867025064cbaa57c30",
        source: "0758c3455cebe46cd9a5636b66699f023abbc916323f32d5c005c3265fca3195",
        program: "a6f83cec033ab446ca3490d47cf1042a1fb119b57bc187bbdfabe45c0f243e38",
        metadata: "0a0ae709b0637ca8eb03ed718fba1ce7bb6f43aaba75773b142db3fe3897dabc",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
    Pin {
        card: "riftbound:evelynn-entrancing",
        revision: "0e60a9917e893caa10f8f1686bbc28b4769c843e812d51d854ac38b18d32348b",
        source: "58cd5e0750bcbd2cad9a4509d5b279ddf446c4027d931a980d8432bff10ca0cc",
        program: "f2f885c8f2ea675f72c2a5ba52b67487d8aa755c7c21dbd563d36493b91a7e3f",
        metadata: "f8b69ca796f2657187deb5e437449de971593ffcfedd12143088949e06c3818b",
        gameplay: "608da3b85936ff66b8085bda8e9c40c23781b58f23577d94e7e850740b131cd5",
    },
    Pin {
        card: "riftbound:lonely-poro",
        revision: "a63c6e476feb6eb0e8245cd8ef84afde17221b35ed93f0c2ac6a4b4800121466",
        source: "f3d845a1778152d352196fc4a8f007c965de1fb3e748c27c890cf2fb81edcf84",
        program: "a39cb912b9f0c8e68a9f5b7b59791e0140a2f622e46ae778527688ef7f5c28af",
        metadata: "c02efa619f853299a4763744f777316fa4c0288c9ecb3ce40ce59de1c9de7862",
        gameplay: "378c1a2ea1efd284b96b956c658beab0ab429c1517de1fe543c9888350b691e2",
    },
    Pin {
        card: "riftbound:lost-to-the-sands",
        revision: "2d8e26f6c392f0881e2f9afebcc15431ed1a3796637f03fcc914c656be6d0c86",
        source: "e18c236b868d281e518cb4c7340e876396d00fbde60bdf523d16aaac8755c2af",
        program: "a47fbdd4342e7432b90fd0fc542cfd6f5c63b3b0ebe235d197cadd1bd5d95b98",
        metadata: "2e3489e79092551dfd9431a5e9e5878a258e74633874be57929875cfcd16d4e3",
        gameplay: "70690e2d97f3d17a62425c7b6a389b9ae7d4fb82e6402205a3b91b9da2677c61",
    },
    Pin {
        card: "riftbound:loyal-poro",
        revision: "230a4caac8e459f4f0783953d923c3bbadc6bac903f271974b1b6ced69fe3521",
        source: "7968c9436b0959ad62e762dcdce8a0000f567667acb7f1e3f114495e5b4fc708",
        program: "30cc0649cf3faddfe43bb3f4a023fc4024075ce8e220d2e113690ff44cfb16cc",
        metadata: "3cc0d8e08abc02334323be76789aa893b297a9bca1c9300b0ecf98c09cd6a84e",
        gameplay: "9ed2c3b99ec42975b88d303b2fed4bf0140fe04a7973e6af6148594b66cd98e5",
    },
    Pin {
        card: "riftbound:mesmerize",
        revision: "3cfb4bbb5b9b8ea4735e153f693527e4e2cb14c909dd5046d8fecfb0649588a2",
        source: "45368f23b7bd3e9bdc228e19bb07bda66bc4e2c2679f4dbdb597f9b210310f02",
        program: "c54dc6e3167deaef72f38e90181bfaaa5ac016debfd6d2aef6728ae180af939c",
        metadata: "7625f552ebe32e62b2015994b5591c043ccd847a7db85a0f6d7a342235fa062a",
        gameplay: "64d43166fe16e83c2d3a4a3b77facf770014380e378511ab470a1457b52d1eda",
    },
    Pin {
        card: "riftbound:orb-of-regret",
        revision: "261c649f26a87d4a0159665e2d20db4620132221482ebf4779627b5d3fe7f538",
        source: "574d386295a803fa89e7e506c8dc1010229647a230905dbe0c0b1cf3fbe0f1f0",
        program: "d41fa1e0a5c798b4f50bc8f5f629442517f9a6f7f5dba8ae492cdd829e53b88d",
        metadata: "e68a46c31845dfda06be1dcf106596ffac990397d8cc4b1f7bc537823a9636fd",
        gameplay: "5e74b7e5981b775319ed63da708fdbd3b47db7572a2aaf2ee660db3b8fdabbc3",
    },
    Pin {
        card: "riftbound:piercing-light",
        revision: "200108cf872c4cadf0766f2f782fb1a96a980b59e11398ae2db1b35b5c87b250",
        source: "434e233cf946a4cce6d93e3b2076206efb0523b3e30f62e45452aab4cdded5ff",
        program: "d05e1fb9a1ce4467a15c1ee6e8ee3c8596140f74527ab82fe3eb035ddfdadf09",
        metadata: "b6933d91c4295ce2e4366691f118d694aa924644f0b07a50831ece9a0c2578f5",
        gameplay: "af951e624b8fdb6fa7af2000709104183fbcbda971409e2c57b0f21e89fcb28f",
    },
    Pin {
        card: "riftbound:smoke-screen",
        revision: "c8a4d9b4aa86739ed6b6dd5deb431873685c064397917f091f7728e98f19c18a",
        source: "461d238bf6239dc488d884b16f0ce0d3087ed25259d57a573a7c2353b18cf932",
        program: "92d9059a81d7dfb41bb68da9e49c0d90b92aa7bdc1b945807636dd8d619c650d",
        metadata: "647dff244f6a6743b1b34458821df3b0b866d30e82199b8b2fa25f826eddc568",
        gameplay: "75a89514ad041e267dd04ef0d0520b96a12492dbc3403893b980d89989d6b22d",
    },
    Pin {
        card: "riftbound:stacked-deck",
        revision: "d699a48006307e1cbe7239587dc3d3f24e6b4f19cbebb3031bc6f75ff7c7a8b3",
        source: "40b0685f54dc9fdd9b5b74260ac8e6461cfa822501ed051c382460be272e3c65",
        program: "114fde98e6bda80c710e92685868b6e1bf9131ba0bdc1c440cb77bf2eec870b9",
        metadata: "e653c87d73cfea357a799d2e7c41dbeed9ec37df66e01e413e7eaf6f8494b68b",
        gameplay: "fb737ca08b6e5ac399fba763e0a5c98bedeee67cc175b04d04af93f94aadfe42",
    },
    Pin {
        card: "riftbound:stupefy",
        revision: "2bc6af4e51357897a3be825bdeaf1266d88f1583846f9bd3664cc8d595275f56",
        source: "ecad0692ae23bb52b864a7c58931ecd9c2e106c037b034be60b22fde1b1fd4de",
        program: "697657fe3345249e02e01d600b96028c8ee6d539c47ee6d66708352b89468b9d",
        metadata: "89ae7503ef6522615957a66c4d26b742facc9a092e17267ef3356db16f480b90",
        gameplay: "ebbb90118420b5b1a23d2d6b5acc302857fca824d47f6acf5ba363728b3f4dc3",
    },
    Pin {
        card: "riftbound:thousand-tailed-watcher",
        revision: "f2b224d032323b0a3c638ac8fab599830ca74ed33af13b16a7fc27a75dc8995f",
        source: "95e55327a3c715b0acafad495bc416aa4dd8e49e56c02100eb4bc1911e426100",
        program: "a2ea730ed445716680d431bd848f61ac7476e30a6c04dc7965c6ed236dcdccda",
        metadata: "8238ffe5ca7260d22c946f527101ac6257e553ca969ddbe8c55facf274bad7f2",
        gameplay: "3b42df26bb5a82ae3c249e0768d7ccec94d90d20730c54ab06d498e1bf5a8745",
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
            "the complete signed effect or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, keyword: &str) -> bool {
    matches!(verified(slot, gameplay), Ok(true))
        && matches!(
            (slot.card_id.as_str(), keyword),
            (
                "riftbound:lonely-poro" | "riftbound:loyal-poro",
                "Deathknell"
            ) | ("riftbound:thousand-tailed-watcher", "Accelerate")
                | ("riftbound:piercing-light", "Repeat")
        )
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
        "riftbound:stupefy" | "riftbound:smoke-screen" => {
            let draws = slot.card_id == "riftbound:stupefy";
            let mut body = vec![might_floor(targets(TARGET), if draws { -1 } else { -4 })];
            if draws {
                body.push(draw());
            }
            spell(
                card,
                slot,
                PlaySpec {
                    targets: vec![target(TARGET, unit(), 1)],
                    ..PlaySpec::default()
                },
                body,
            )?;
        }
        "riftbound:ahri-inquisitive" => {
            let enemy_here = all(vec![
                card_type("unit"),
                zone_kind("battlefield"),
                not(controlled()),
                source_matches(FilterExpr::InZone {
                    zone: candidate_zone(),
                }),
            ]);
            for event in ["attack", "defend"] {
                card.effects.push(trigger(
                    observation(event),
                    vec!["battlefield".into()],
                    vec![target(TARGET, enemy_here.clone(), 1)],
                    vec![might_floor(targets(TARGET), -2)],
                ));
            }
        }
        "riftbound:thousand-tailed-watcher" => {
            card.play = Some(accelerate::play_spec("power_mind"));
            card.effects.push(trigger(
                entry(),
                board_zones(),
                vec![],
                vec![might_floor(
                    matching(all(vec![unit(), not(controlled())])),
                    -3,
                )],
            ));
        }
        "riftbound:orb-of-regret" => {
            card.effects.push(Effect::Activated {
                id: "rules-exhaust".into(),
                active_zones: board_zones(),
                timing: TimingOverride::Named {
                    timing: "own_main_priority".into(),
                },
                allow_consumed_source: false,
                objects_before_targets: false,
                cost: object_cost(
                    ObjectCostAction::Exhaust {},
                    all(vec![
                        source(),
                        card_type("gear"),
                        FilterExpr::Orientation {
                            orientation: Orientation::Ready,
                        },
                    ]),
                ),
                targets: vec![target(TARGET, unit(), 1)],
                condition: None,
                usage_limit: None,
                body: vec![might_floor(targets(TARGET), -1)],
            });
        }
        "riftbound:blastcone-fae" => {
            card.play = Some(hidden_unit());
            card.effects.push(trigger(
                entry(),
                board_zones(),
                vec![target(TARGET, unit(), 1)],
                vec![might_floor(targets(TARGET), -2)],
            ));
        }
        "riftbound:evelynn-entrancing" => {
            card.play = Some(hidden_unit());
            let mut event = entry();
            let receipt = event.completed_play.as_mut().expect("entry receipt");
            receipt.origin_zone = Some("concealed".into());
            receipt.turn_player = Some(PlayTurnRelation::Own);
            let target_filter = all(vec![
                unit(),
                not(controlled()),
                source_matches(all(vec![
                    zone_kind("battlefield"),
                    not(FilterExpr::InZone {
                        zone: candidate_zone(),
                    }),
                ])),
            ]);
            let mut effect = trigger(
                event,
                vec!["battlefield".into()],
                vec![target(TARGET, target_filter, 1)],
                vec![branch(
                    BoolExpr::Matches {
                        entity: self_entity(),
                        filter: Box::new(zone_kind("battlefield")),
                    },
                    vec![emit(Intent::Move {
                        cards: targets(TARGET),
                        to: ZoneExpr::EntityZone {
                            entity: self_entity(),
                        },
                        position: None,
                        reason: Some(MoveReason::Relocate),
                        preserve_orientation: true,
                    })],
                )],
            );
            let Effect::Triggered {
                optional, chooser, ..
            } = &mut effect
            else {
                unreachable!()
            };
            *optional = true;
            *chooser = Some(PlayerExpr::Actor {});
            card.effects.push(effect);
        }
        "riftbound:dusk-rose-lab" => {
            let mut event = observation("beginning_phase_start");
            event.player = Some(PlayerExpr::Actor {});
            event.condition = Some(BoolExpr::Matches {
                entity: self_entity(),
                filter: Box::new(controlled()),
            });
            let mut effect = trigger(event, vec!["battlefields".into()], vec![], vec![draw()]);
            let Effect::Triggered {
                optional,
                chooser,
                finalization_cost,
                ..
            } = &mut effect
            else {
                unreachable!()
            };
            *optional = true;
            *chooser = Some(PlayerExpr::Actor {});
            *finalization_cost = Some(object_cost(
                ObjectCostAction::Destroy {},
                all(vec![
                    card_type("unit"),
                    controlled(),
                    FilterExpr::InZone {
                        zone: ZoneExpr::Associated {
                            relation: "site".into(),
                            entity: self_entity(),
                        },
                    },
                ]),
            ));
            card.effects.push(effect);
        }
        "riftbound:stacked-deck" => {
            spell(
                card,
                slot,
                PlaySpec::default(),
                vec![emit(Intent::InspectPrefix {
                    player: PlayerExpr::Actor {},
                    zone: owned_zone("deck"),
                    max_count: 3,
                    selection: PrefixSelection::LookThenTakeOne {},
                    filter: PrintedCardFilter {
                        card_types: vec![],
                        exclude_tokens: false,
                        stat_bounds: vec![],
                    },
                    selected_to: owned_zone("hand"),
                    remainder: PrefixRemainder::RandomizedBottom {},
                })],
            )?;
        }
        "riftbound:lost-to-the-sands" | "riftbound:mesmerize" => {
            card.play = Some(modal(slot.card_id.as_str()));
        }
        "riftbound:piercing-light" => {
            let secondary = all(vec![
                unit(),
                FilterExpr::AtDeclaration {
                    filter: Box::new(not(FilterExpr::Entity {
                        entity: EntityExpr::Target {
                            bind: PRIMARY.into(),
                        },
                    })),
                },
            ]);
            spell(
                card,
                slot,
                PlaySpec {
                    targets: vec![
                        target(
                            PRIMARY,
                            all(vec![card_type("unit"), zone_kind("battlefield")]),
                            1,
                        ),
                        target(SECONDARY, secondary, 0),
                    ],
                    repeat_costs: vec![RepeatCost {
                        id: "repeat".into(),
                        cost: CostBundle {
                            stages: vec![CostStage {
                                payments: vec![resource("energy", 2), resource("power_fury", 1)],
                            }],
                        },
                        condition: None,
                        max_repetitions: 1,
                        extra_mode_selections: 0,
                        extra_resolutions: 1,
                    }],
                    ..PlaySpec::default()
                },
                vec![damage(PRIMARY, 2), damage(SECONDARY, 2)],
            )?;
        }
        "riftbound:lonely-poro" | "riftbound:loyal-poro" => {
            let mut event = observation("unit_dies");
            let peers = matching(all(vec![
                card_type("unit"),
                controlled(),
                not(source()),
                FilterExpr::InZone {
                    zone: ZoneExpr::EntityZone {
                        entity: self_entity(),
                    },
                },
            ]));
            let comparison = if slot.card_id == "riftbound:lonely-poro" {
                Comparison::Equal {}
            } else {
                Comparison::Greater {}
            };
            event.condition = Some(BoolExpr::Compare {
                comparison,
                left: IntExpr::Count { entities: peers },
                right: integer(0),
            });
            let mut effect = trigger(event, board_zones(), vec![], vec![draw()]);
            let Effect::Triggered {
                capture, keyword, ..
            } = &mut effect
            else {
                unreachable!()
            };
            *capture = TriggerCapture::SourceLastKnown;
            *keyword = Some("Deathknell".into());
            card.effects.push(effect);
        }
        _ => unreachable!("verified control or placement card"),
    }
    Ok(true)
}

fn modal(card: &str) -> PlaySpec {
    let options = match card {
        "riftbound:lost-to-the-sands" => vec![
            mode(
                "damage_unit",
                all(vec![card_type("unit"), zone_kind("battlefield")]),
                damage(TARGET, 4),
            ),
            mode(
                "kill_gear",
                all(vec![card_type("gear"), board()]),
                emit(Intent::Destroy {
                    cards: targets(TARGET),
                }),
            ),
        ],
        "riftbound:mesmerize" => vec![
            mode(
                "return_unit",
                all(vec![unit(), controlled()]),
                emit(Intent::ReturnToOwner {
                    cards: targets(TARGET),
                    zone: "hand".into(),
                }),
            ),
            mode(
                "weaken_unit",
                all(vec![unit(), not(controlled())]),
                modify_targets(targets(TARGET), integer(-2)),
            ),
        ],
        _ => unreachable!("verified modal choice"),
    };
    PlaySpec {
        default: Some(default_play(vec!["hand".into()])),
        modes: Some(ModeSelection {
            count: [1, 1],
            distinct: true,
            options,
        }),
        ..PlaySpec::default()
    }
}

fn mode(id: &str, filter: FilterExpr, effect: Instruction) -> PlayMode {
    PlayMode {
        id: id.into(),
        condition: None,
        additional_cost: None,
        targets: vec![target(TARGET, filter, 1)],
        body: vec![effect],
    }
}

fn default_play(origin_zones: Vec<String>) -> PlayGrant {
    PlayGrant {
        id: None,
        origin_zones,
        target_filter: None,
        timing: TimingOverride::Inherit {},
        cost_override: CostOverride::Base {},
        condition: None,
        exit_replacement: None,
        duration: GrantDuration::Static {},
    }
}

fn hidden_unit() -> PlaySpec {
    PlaySpec {
        default: Some(default_play(vec!["hand".into(), "champion".into()])),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    }
}

fn spell(
    card: &mut CardBehaviorIR,
    slot: &LegacySlot,
    spec: PlaySpec,
    body: Vec<Instruction>,
) -> Result<(), Unsupported> {
    install_hand_resolution(card, &slot.slot, TimingOverride::Inherit {}, spec, body)
}

fn trigger(
    event: EventFilter,
    active_zones: Vec<String>,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: format!("rules-{}", event.event),
        active_zones,
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn object_cost(action: ObjectCostAction, candidates: FilterExpr) -> CostBundle {
    CostBundle {
        stages: vec![CostStage {
            payments: vec![Cost::Object {
                action,
                candidates,
                count: [1, 1],
                bind: None,
            }],
        }],
    }
}

fn resource(resource: &str, count: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: integer(count),
    }
}

fn observation(event: &str) -> EventFilter {
    EventFilter {
        event: event.into(),
        player: None,
        subject: Some(source()),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn entry() -> EventFilter {
    let mut event = observation("completed_play_before_observers");
    event.player = Some(PlayerExpr::Actor {});
    event.completed_play = Some(CompletedPlayFilter {
        card_type: Some("unit".into()),
        card_only: true,
        ..CompletedPlayFilter::default()
    });
    event
}

fn source_matches(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count {
            entities: matching(all(vec![source(), filter])),
        },
        right: integer(0),
    }
}

fn target(name: &str, filter: FilterExpr, minimum: u16) -> TargetSpec {
    TargetSpec {
        bind: name.into(),
        count: [minimum, 1],
        item_filter: filter,
        group_constraint: None,
    }
}

fn targets(name: &str) -> EntitySetExpr {
    EntitySetExpr::Target { bind: name.into() }
}

fn matching(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(filter),
    }
}

fn owned_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn candidate_zone() -> ZoneExpr {
    ZoneExpr::EntityZone {
        entity: EntityExpr::RootCandidate {},
    }
}

fn might_floor(entities: EntitySetExpr, delta: i32) -> Instruction {
    let member = EntityExpr::Register {
        name: MEMBER.into(),
    };
    let value = IntExpr::Register { name: DELTA.into() };
    Instruction::ForEach {
        entities,
        bind: MEMBER.into(),
        body: vec![
            Instruction::Bind {
                bind: DELTA.into(),
                value: Operand::Int {
                    value: IntExpr::Min {
                        left: Box::new(integer(0)),
                        right: Box::new(IntExpr::Max {
                            left: Box::new(integer(delta)),
                            right: Box::new(IntExpr::Subtract {
                                left: Box::new(integer(1)),
                                right: Box::new(IntExpr::Max {
                                    left: Box::new(integer(1)),
                                    right: Box::new(IntExpr::DerivedStat {
                                        entity: member.clone(),
                                        stat: "might".into(),
                                    }),
                                }),
                            }),
                        }),
                    },
                },
            },
            branch(
                BoolExpr::Compare {
                    comparison: Comparison::Less {},
                    left: value.clone(),
                    right: integer(0),
                },
                vec![emit(Intent::AddModifier {
                    target: member,
                    layer: "add_might".into(),
                    modifier: modifier(value),
                    duration: turn_end(),
                })],
            ),
        ],
    }
}

fn modify_targets(targets: EntitySetExpr, amount: IntExpr) -> Instruction {
    emit(Intent::AddGroupModifier {
        targets,
        layer: "add_might".into(),
        modifier: modifier(amount),
        duration: turn_end(),
    })
}

fn modifier(amount: IntExpr) -> Box<Modifier> {
    Box::new(Modifier::Stat {
        stat: "might".into(),
        operation: StatOperation::Add {},
        amount,
    })
}

fn turn_end() -> Box<GrantDuration> {
    Box::new(GrantDuration::UntilEndOfTurn {})
}

fn damage(bind: &str, amount: i32) -> Instruction {
    branch(
        BoolExpr::Compare {
            comparison: Comparison::Greater {},
            left: IntExpr::Count {
                entities: targets(bind),
            },
            right: integer(0),
        },
        vec![emit(Intent::DealGroupDamage {
            targets: targets(bind),
            amount: integer(amount),
            source: None,
        })],
    )
}

fn draw() -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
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

fn controlled() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: self_entity(),
    }
}

fn self_entity() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn card_type(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone_kind("base"), zone_kind("battlefield")],
    }
}

fn unit() -> FilterExpr {
    all(vec![card_type("unit"), board()])
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn not(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(filter),
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}
