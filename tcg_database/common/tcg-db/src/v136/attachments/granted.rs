//! Equipment abilities projected from the original recipient of the event.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        Effect, EventFilter, GrantDuration, Modifier, StatOperation, TargetSpec, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{DamageTarget, Instruction, Intent, TokenDestination},
};

use super::{
    LegacySlot, LoweredAttachment, Unsupported, actor_control, attached_might, board,
    equip_activation, equip_resource, equip_with_any_power, equip_with_payments, kind, linked_host,
    zones,
};
use crate::v136::{instructions::lower_body, resource_gear::GOLD, tokens::RECRUIT};

const TARGET: &str = "target";

#[derive(Clone, Copy)]
enum Profile {
    Boneshiver,
    Cull,
    DoranRing,
    PendulumBlade,
    EyeOfHerald,
    WorldAtlas,
    WarmogArmor,
    RecurveBow,
    TrinityForce,
    ForgefireCape,
}

struct SlotPin {
    program: &'static str,
    source: &'static str,
}

struct Pin {
    card: &'static str,
    profile: Profile,
    domain: &'static str,
    might: i32,
    revision: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    rules: SlotPin,
    effect: SlotPin,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:boneshiver",
        profile: Profile::Boneshiver,
        domain: "body",
        might: 2,
        revision: "a324484ce6dbcee2bc6871e5678c50a7112874720fcc754bdcc3ef5ac4315419",
        metadata: "50834eaf614162c057a00d3222a9e4509efaf3ca59d52ba903f6f8dc5cec55cd",
        gameplay: "265e3b5bc68cbdfba55d342d2de2eaa3c979eae57d2958861bd80c98c1feb7b5",
        rules: SlotPin {
            program: "2990ccc76cc0314cadb5e5ba3e45db99d7d7221c888ea7456e84a0aedb37e533",
            source: "4b9c7c95231f877fc9de5749c6e81b84532df4bd6691944564a4eb27e028c22a",
        },
        effect: SlotPin {
            program: "dd2e77bb97f2eedf611ba0a76e2e027868cec79df71262339b112fad4b0ca3d6",
            source: "164680c972f53cdb2ac49204c20f9a35648414c8ec45091645ec5315c61a4270",
        },
    },
    Pin {
        card: "riftbound:trinity-force",
        profile: Profile::TrinityForce,
        domain: "body",
        might: 2,
        revision: "bd57b5b3cb3b73b7135f38c5571874e197e3fc3c1dbb8ef5268513ccc2687061",
        metadata: "af3d0ff546b01e51cb6faafae5ecd8a4c06fe9a95d8d8ba41fbcd5d1fd975452",
        gameplay: "e225b69a070e60c75a5cfb51b65ee61e504289e33004fd6d236492ad397fe273",
        rules: SlotPin {
            program: "4dc0b070074650ce6bb8de50bdd8e72ea5622ee0d9b6c328bc3dc51252e9be52",
            source: "1ef433b0ae1942fd75a244cbbb98a62256ee7e332e8ba185fa5e9b7e132e7e8c",
        },
        effect: SlotPin {
            program: "8fcef288f07383e1ceef930d9ff0223ee09849ee9f84cf5cef4792177b39f133",
            source: "e645bbee8df9c7fc2524c36579400c1a37b37594e2d97935632845116dd5ae30",
        },
    },
    Pin {
        card: "riftbound:forgefire-cape",
        profile: Profile::ForgefireCape,
        domain: "any",
        might: 3,
        revision: "ac89ed7071c853a1872299bbadfd7f816ce6fc170008cc3d2fce728e57f950d8",
        metadata: "8399011565f83ae0282c030b4e766c0437b409b71bf3e15e2c3c52bccee909a1",
        gameplay: "382f1fd28c941bbc53425556ad3cc45d6c30e9c03cd45adba4ccb53b97f999de",
        rules: SlotPin {
            program: "cdc44d8d094e282a35f027754a01aa88de3feddf217a47dcdc1e831c4d2b35b9",
            source: "14760eef2103e67151a73c30abedc37602f32e5ff3770ee467b114d23780614e",
        },
        effect: SlotPin {
            program: "2c9b7feb5c978b55867a36677ff74c2ed44780ed330c4dedda314360f6d5dcff",
            source: "165d056380bbdefb35f7467b380ac1a5ab168b27e0cc5680537c41f5bcc43827",
        },
    },
    Pin {
        card: "riftbound:cull",
        profile: Profile::Cull,
        domain: "chaos",
        might: 1,
        revision: "dcfcf516fb2890a8690a578a715b43aa66179ee026ccaaeff9c9a24bedd86311",
        metadata: "ed39917557b02753f9c309431a0449c1d9e6490afc46cc331a0e82ad6c1eb36d",
        gameplay: "1f8f704efc86189d20b380170e63d5121eb23bf46045f77f1dddc018b3df3922",
        rules: SlotPin {
            program: "9a16237fb3d8008713c58918c9553272d4a93948fcf4d4ea6761f355f06edcf5",
            source: "6bd709e43d9ad64e8a1142120e6fab20b12c591415e9aae2105cf8359047332b",
        },
        effect: SlotPin {
            program: "f9835362a4033121570b6f8b80ea01c817f16e0282cca30dfd0dac23093a87fa",
            source: "ea533ae30cd0c360c80b7d1a9b167e53f1e304c24afcb1ed43f9e5b5020bc264",
        },
    },
    Pin {
        card: "riftbound:doran-s-ring",
        profile: Profile::DoranRing,
        domain: "chaos",
        might: 1,
        revision: "f9dacc3f71a3892375fda960d6c670cf82e4c58caf2325f37492fcb5018c4ce8",
        metadata: "c6bfcd5e2e865388544fca8e7139e5c575c0bf0d32308d11b659ced4dc095378",
        gameplay: "c150f2c1c553ae750bf210b8dfc3b3ec0d0bf8b394be9806350b726f23a0a9e6",
        rules: SlotPin {
            program: "02b21ea7450383e6d145634fbae620cf4f8dc5088f9d6890ef482bba0ad622fb",
            source: "6bd709e43d9ad64e8a1142120e6fab20b12c591415e9aae2105cf8359047332b",
        },
        effect: SlotPin {
            program: "dad91a99eef79fb06e8549d26a46f5e67d0cfada526c3cab27d34eb6f187b505",
            source: "7b9c1a278a7ebf0b3efc3c70c7ed482f2414c198b72afa03b5a71bdbf742152a",
        },
    },
    Pin {
        card: "riftbound:pendulum-blade",
        profile: Profile::PendulumBlade,
        domain: "fury",
        might: 1,
        revision: "e897c2e17b3e10cfaf51ab765e69fd3ea0bba6ab0394b5877cb54e198eb1a40b",
        metadata: "c7f39b6d0f45c3a3bf45eb8a9b159bb6925778b2f2c0e2dcdc22b45c18f67103",
        gameplay: "2c561f51be2c7b83e91e4c32a4bfc6ccd84cba445bf5ae4eb0ff1c670a010b04",
        rules: SlotPin {
            program: "7d6bb0cc6c1c58f5d5d3192d68bcace6876138ffb273fcc8d80809da95386d26",
            source: "e2ae8a6bdfb629213f3ba2abbb0d927de6bb780b42bf0c67b29090bb275052dd",
        },
        effect: SlotPin {
            program: "c683b0bcf67c63f973e5fe2f9bac94c3caae883a8f19e31dae10e33fd2587f40",
            source: "85926d018b0ce5c016df9d3c6bef16c1dba8256e5c4446d463abd65b29496852",
        },
    },
    Pin {
        card: "riftbound:eye-of-the-herald",
        profile: Profile::EyeOfHerald,
        domain: "order",
        might: 0,
        revision: "c874602857015bb26028c238d3eb774ebde78b4846d3f1bd94f3d3a137cb07d9",
        metadata: "a90227c1da4a164bcc75b96c83809155de35f91c93ce4dce0031515f45ae7b7c",
        gameplay: "eba63e998381c13adb7f141ab99dcfbadbd3d8cea1734fbd39039e2bd8a9899d",
        rules: SlotPin {
            program: "c75be7f43eb89a535419145ccb38a2a41d44cb8bf578c2364f670ade919b4011",
            source: "2d801990520f5b9b021e95dc9a34a766038db6ec5a2db8eef872739f573e92ff",
        },
        effect: SlotPin {
            program: "88fc6da62fc9eb700fe032b463f77d27a3a97176897975c0247172dc2f0ec7c6",
            source: "996204c0b1bdb951c91eceb2e961cc346eb42ffc780d1dca7209417d9d47945a",
        },
    },
    Pin {
        card: "riftbound:world-atlas",
        profile: Profile::WorldAtlas,
        domain: "mind",
        might: 2,
        revision: "26816c3cae3db410b52dd402d88616768ad3d732e7b99feb7ccc325b49aa8e27",
        metadata: "f7ad8eba1fd18225d7a2283e6a0f816cad1b685f1c675711efb4f8ee412fbe18",
        gameplay: "292cb3e9b859b4da5a403b49ee9a88013850cbf2a10897381422d275e0961735",
        rules: SlotPin {
            program: "d81bfc06e7be3d829fdbb2395b5f868444f6f426e28b3fb37c8603752f353b88",
            source: "0b9a8238524d09190174f6ecf9a26f993b727076737a294aaea819ec2b38bba8",
        },
        effect: SlotPin {
            program: "895eabe34f96471eac562b7c570811f71811f586553fede4941d14bc74b9afea",
            source: "b9a567eba30a0e631d9607080c1c118f116ab381293b4b011aa614048f4a0c04",
        },
    },
    Pin {
        card: "riftbound:warmog-s-armor",
        profile: Profile::WarmogArmor,
        domain: "body",
        might: 1,
        revision: "ea23d1d92ae3b182bbfb6b06b7872b9606237db6588f4644c474bc9e76c38570",
        metadata: "9452965b632bd74a50fbf8234703ac8ab905aed5bd998559c913c367021887ee",
        gameplay: "f16132fbf1d0f8d5c430d9c39259ce37d068290f887b9a2675b8530ab5a47431",
        rules: SlotPin {
            program: "62b446e01beba5b4104e19a98926996a4010000bfd2a604613e92f6b1a8a8ad8",
            source: "1ef433b0ae1942fd75a244cbbb98a62256ee7e332e8ba185fa5e9b7e132e7e8c",
        },
        effect: SlotPin {
            program: "52451adc2bf1819e9d6e1232ae80f3077cc8e7e804c0c7a4225c5ca4f00ff620",
            source: "16c5722c461ef5f59b2f9d00d63da4acb7561cb7b879d86039b62a09dba23efe",
        },
    },
    Pin {
        card: "riftbound:recurve-bow",
        profile: Profile::RecurveBow,
        domain: "fury",
        might: 0,
        revision: "1bfa6533c4de3cd73d126b132c9194ddb02d9485c2f1b9c23809bc9996ef93da",
        metadata: "67430f457d9570853fbb250e74417a14f43808d6619e49e95a4f0d127df3dfc5",
        gameplay: "f7fc50a6d5229fa373dd672dcb6fa16bc50b64a0a90f6f1dc917724f56142579",
        rules: SlotPin {
            program: "69108d6429a10584f6056acb977e5b960c750d44c7c7752792a2c15d227728f2",
            source: "e2ae8a6bdfb629213f3ba2abbb0d927de6bb780b42bf0c67b29090bb275052dd",
        },
        effect: SlotPin {
            program: "ce4b2a91a5bea325588ba42833bd6f8c52d8116b7b3a8be46ae740fbab1d514a",
            source: "63bb38a33f7f40d070d7d0ee5b025cac6514d0efc5ddbb88513ae0b97050e46a",
        },
    },
];

pub(super) fn lower(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    let Some(card) = slots.first().map(|slot| slot.card_id.as_str()) else {
        return Ok(None);
    };
    let Some(pin) = PINS.iter().find(|pin| pin.card == card) else {
        return Ok(None);
    };
    let reject = || {
        Unsupported::new(
            "attachment.projected_trigger",
            "the frozen attachment slots and gameplay do not match the declared profile",
        )
    };
    if slots.len() != 2 || !matches_json(gameplay, pin.gameplay) {
        return Err(reject());
    }
    let check_slot = |slot: &LegacySlot, expected: &SlotPin| {
        slot.revision_id == pin.revision
            && slot.status == "executable"
            && slot.program_sha256.as_deref() == Some(expected.program)
            && matches_json(&slot.instructions, expected.program)
            && matches_json(&slot.metadata, pin.metadata)
            && matches_digest(slot.source_text.as_bytes(), expected.source)
    };
    let Some(rules) = slots.iter().find(|slot| slot.slot == "rules") else {
        return Err(reject());
    };
    let Some(effect) = slots.iter().find(|slot| slot.slot == "effect") else {
        return Err(reject());
    };
    if !check_slot(rules, &pin.rules) || !check_slot(effect, &pin.effect) {
        return Err(reject());
    }
    let static_abilities = (pin.might != 0)
        .then(|| attached_might("effect-might", pin.might))
        .into_iter()
        .collect();
    let granted_effects = pin
        .profile
        .events()
        .iter()
        .map(|&event| pin.profile.trigger(effect, event))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(LoweredAttachment {
        play: None,
        activation: match pin.profile {
            Profile::Boneshiver => equip_with_payments(vec![
                equip_resource("energy".into()),
                equip_resource("power_body".into()),
            ]),
            Profile::ForgefireCape => equip_with_any_power(),
            _ => equip_activation(format!("power_{}", pin.domain)),
        },
        on_play: None,
        granted_effects,
        static_abilities,
        static_source_slot: "effect",
    }))
}

pub(super) fn dependencies(card: &str) -> &'static [&'static str] {
    match card {
        "riftbound:cull" | "riftbound:world-atlas" => &[GOLD],
        "riftbound:eye-of-the-herald" => &[RECRUIT],
        _ => &[],
    }
}

fn matches_json(value: &impl Serialize, digest: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, digest))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

impl Profile {
    fn events(self) -> &'static [&'static str] {
        match self {
            Self::Boneshiver | Self::Cull | Self::DoranRing | Self::WarmogArmor => &["conquer"],
            Self::TrinityForce | Self::WorldAtlas => &["hold"],
            Self::EyeOfHerald | Self::PendulumBlade => &["move"],
            Self::ForgefireCape | Self::RecurveBow => &["attack", "defend"],
        }
    }

    fn trigger(self, slot: &LegacySlot, event: &str) -> Result<Effect, Unsupported> {
        let mut subject = vec![kind("unit"), board(), linked_host(), here()];
        if matches!(self, Self::PendulumBlade) {
            subject.push(FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            });
        }
        let targets = if matches!(self, Self::RecurveBow) {
            vec![TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter: FilterExpr::All {
                    filters: vec![
                        kind("unit"),
                        here(),
                        FilterExpr::Not {
                            filter: Box::new(actor_control()),
                        },
                    ],
                },
                group_constraint: None,
            }]
        } else {
            Vec::new()
        };
        Ok(Effect::Triggered {
            player_target: None,
            zone_target: None,
            id: format!("effect-{event}"),
            active_zones: zones(),
            event: Box::new(EventFilter {
                event: event.into(),
                player: None,
                subject: Some(FilterExpr::All { filters: subject }),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: None,
            }),
            capture: TriggerCapture::SubjectAsSource,
            keyword: None,
            optional: false,
            chooser: None,
            finalization_cost: None,
            targets,
            condition: None,
            usage_limit: None,
            body: self.body(slot)?,
        })
    }

    fn body(self, slot: &LegacySlot) -> Result<Vec<Instruction>, Unsupported> {
        let actor = PlayerExpr::Actor {};
        let source_targets = EntitySetExpr::Entities {
            entities: vec![source()],
        };
        let actor_base = ZoneExpr::Owned {
            zone: "base".into(),
            owner: actor.clone(),
        };
        let body = match self {
            Self::Cull | Self::WorldAtlas => vec![emit(Intent::QueueTokenPlays {
                player: actor,
                token_card: GOLD.into(),
                count: integer(if matches!(self, Self::Cull) { 1 } else { 2 }),
                destination: actor_base,
                ready: false,
            })],
            Self::Boneshiver | Self::DoranRing => {
                let instructions = &slot.instructions[1]["args"]["then"];
                lower_body(instructions.as_array().ok_or_else(|| {
                    Unsupported::new(
                        "attachment.projected_trigger",
                        "missing frozen discard then draw",
                    )
                })?)?
            }
            Self::PendulumBlade => live_recipient(vec![emit(Intent::AddGroupModifier {
                targets: source_targets,
                layer: "add_might".into(),
                modifier: Box::new(Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: integer(2),
                }),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            })]),
            Self::EyeOfHerald => vec![Instruction::Branch {
                condition: Box::new(BoolExpr::Matches {
                    entity: source(),
                    filter: Box::new(FilterExpr::All {
                        filters: vec![
                            kind("unit"),
                            FilterExpr::AnyOf {
                                filters: vec![
                                    FilterExpr::InZone { zone: actor_base },
                                    FilterExpr::ZoneKind {
                                        zone: "battlefield".into(),
                                    },
                                ],
                            },
                        ],
                    }),
                }),
                then: vec![emit(Intent::PlayUnitTokens {
                    player: actor,
                    token_card: RECRUIT.into(),
                    count: integer(1),
                    destination: TokenDestination::Fixed {
                        zone: source_zone(),
                    },
                    ready: false,
                })],
                otherwise: Vec::new(),
            }],
            Self::WarmogArmor => live_recipient(vec![Instruction::Branch {
                condition: Box::new(BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: IntExpr::Counter {
                        entity: source(),
                        counter: "buff".into(),
                    },
                    right: integer(0),
                }),
                then: vec![emit(Intent::AddCounters {
                    targets: source_targets,
                    counter: "buff".into(),
                    amount: integer(1),
                })],
                otherwise: Vec::new(),
            }]),
            Self::RecurveBow => live_recipient(vec![emit(Intent::DealDamage {
                target: DamageTarget::Entity {
                    entity: EntityExpr::Target {
                        bind: TARGET.into(),
                    },
                },
                amount: integer(2),
                source: Some(source()),
            })]),
            Self::ForgefireCape => live_recipient(vec![emit(Intent::DealGroupDamage {
                targets: EntitySetExpr::Matching {
                    filter: Box::new(FilterExpr::All {
                        filters: vec![
                            kind("unit"),
                            here(),
                            FilterExpr::Not {
                                filter: Box::new(actor_control()),
                            },
                        ],
                    }),
                },
                amount: integer(2),
                source: Some(source()),
            })]),
            Self::TrinityForce => vec![emit(Intent::AwardPoints {
                player: actor,
                count: integer(1),
            })],
        };
        Ok(body)
    }
}

fn source() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn source_zone() -> ZoneExpr {
    ZoneExpr::EntityZone { entity: source() }
}

fn here() -> FilterExpr {
    FilterExpr::InZone {
        zone: source_zone(),
    }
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

fn live_recipient(then: Vec<Instruction>) -> Vec<Instruction> {
    vec![Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: source(),
            filter: Box::new(FilterExpr::All {
                filters: vec![kind("unit"), board()],
            }),
        }),
        then,
        otherwise: Vec::new(),
    }]
}
