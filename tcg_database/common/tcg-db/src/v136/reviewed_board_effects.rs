//! Reviewed spells and triggers whose targets and dynamic amounts use typed IR.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, Effect, EventFilter, GrantDuration, Modifier, PlaySpec, ResourceDiscount,
        StatOperation, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, KeywordGrant, Operand, Orientation},
};

use super::{
    LegacySlot, Unsupported, instructions::lower_body_with_targets, spells::install_hand_resolution,
};

const TARGET: &str = "target";
const MEMBER: &str = "member";
const AMOUNT: &str = "amount";
const MECHANISM: &str = "effect.reviewed_board_effect";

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
        card: "riftbound:acceleration-gate",
        revision: "6a28a88dd495f8416fe5c1045c28dc379162c137bac28c9eb6b32b5c716b3b6f",
        source: "a53dff7e067858160452ce48461ac94afcbb927b3fdf4bfdb16e9e87a3d3fdbe",
        program: "571700fbbb8fbf280682d8a9cc14cabc9a92768a95b57e91caf0bbf8f23997f3",
        metadata: "6b7a60a67cde1c3b4eef0044015219803f56734cb46fa131a0c3cfbf89bad191",
        gameplay: "7c217359f95bcde7a986efa841b2a5fb09afec17fac37d8520ef2f4c25823fe2",
    },
    Pin {
        card: "riftbound:decree-of-unity",
        revision: "d65a005877b61a6cfe5d7197e7dfd3b58ca305becf23337d5a18e6e282cda38f",
        source: "ae4a87d5b3e61a0d742591b8f97cc56f97051f4683e37de4ada26afb216160cf",
        program: "8ab0aa9b67171bc279f6e6f22aa54867a6581cd313ad6ba992b37eac42a5725e",
        metadata: "5ae1f0d905070ea12555f71805187eb9298049498183e1284ae69919f20a9b31",
        gameplay: "df6c3aaec00d51204b1168a2c083705c9d58cf02e904435779399f8427f742fa",
    },
    Pin {
        card: "riftbound:wind-and-ghosts",
        revision: "71b7e64e36a7f8d9c05c1ec9323e250d9cd4c829bbb677b70f6a5d7974191326",
        source: "0dd86c735c28d2035b46087ebe78deae3d6a48755c21789e45a959031d2c62ae",
        program: "cfbf5b9bc8aec2c86e2c18e316ccdca5db0fbd80aa9134f7c41c236811cbe041",
        metadata: "9e756b52ae3462c688bfe4c111039426d267189af778a01dba055f2ff7d1bbbc",
        gameplay: "e2f8cf861af9c8fee63d4fbc34f85eb0cb2e279c514dca6212afd97b8da2b257",
    },
    Pin {
        card: "riftbound:against-the-odds",
        revision: "42d668e813e781cac6be0402ac72506d57d4ae5801682934cb69fe9f96db04ef",
        source: "385f7dd3b5211d4068fbd914e99201663336304ec6777ef9ae13b16ff7c3d1fc",
        program: "c189f7fc0c21a044e6f29dfe4a0651b190bbfe5c90f7a6a2306f65196fe88fa4",
        metadata: "b808844554d6a548a1b8febc16b1ca8a565c0e00b8e425d30efa0d0642602611",
        gameplay: "657f361ae7b8c4f962092a024dacc5604e89805e09813eb5761c1a83fc617101",
    },
    Pin {
        card: "riftbound:en-garde",
        revision: "a772ec4f6af28135f751cef460221c874d3862478469bb9a656a65ece47ecb03",
        source: "dc865a1e049ee8899b81e084ab12734beb53be48e9ee039ad01d836352d37a3a",
        program: "650edae1493b4cd4861a42718bc62fb0d6b57ba65f80c85c618d92c7f55b8f51",
        metadata: "108d217039a84141379552442130753e218f9a58d3b7d542316b9814c14f1346",
        gameplay: "b9bd4d0507fb280fb645df0675d247da09cb5b1966a47e70f13a014204d2821c",
    },
    Pin {
        card: "riftbound:high-note",
        revision: "51cedaa50baa871893fa5d408e07420edfb5be403955775d0abcad086b6f71aa",
        source: "b9cdaa6601659379af595f772848240f770523568535c156597f99e205ad8338",
        program: "6157adc4c02002541fa89e5ab8f0cea81b46523fd6f2c31dfb5cc3c50eb8c56c",
        metadata: "245acf9b40e4d873f6bb84d98b8f712b52ba43cf3fa1773a03724e5d4da0beda",
        gameplay: "91d3923d5a27fc22e524c06dcf9a23f1ac3211c071f749562622567795020270",
    },
    Pin {
        card: "riftbound:anivia-primal",
        revision: "9f7a67f429fb5842c7ed767ac922a4a18a3fd99bf60633b3d5ea70a1687d0bb3",
        source: "6fff0fdb6138812b6a48b1e2ab8e6596aee6fae6f51e8692df1456e8801fd38d",
        program: "817b9088973722b55aab0c4dc648184458ccf4591e6d3ec7983bbb2b7d1bc360",
        metadata: "a4e1c4b00590970bcec547c369ef3ef5702f5f144ae849403d17694f538ce039",
        gameplay: "dbd172d9293dbe97b9078df2c84197330f7039c2e0a83ffead6c4844c921a54e",
    },
    Pin {
        card: "riftbound:dune-drake",
        revision: "44dedfd0ba4411973a9bb4de0335257b17ce3335f7aae87a73385a84bbcda650",
        source: "a058241608ad07226858573881d8926a70ca3591e8661a0d26ebac88a9a38b92",
        program: "2b7ab5fbd773ad07dca1dca240045889c2200fa274421cdb3f4000cb916f0ca1",
        metadata: "08ac6c1aa847cbc600a2b7da206219f5ffb9f58c8adc5739aa4f79d9cfca4a43",
        gameplay: "9402add7eb4dad49f3bf2c2413ba739fe69b454ed878a9b36a5d655ebbd0fb51",
    },
    Pin {
        card: "riftbound:twilight-reveler",
        revision: "ca037b6c289fed1d82c6167bd29a3209677002014cd85a34a4508e1aee060bff",
        source: "70a013e3d4b6476881feff7d1e54a99f8b75a55f44c919bb6059c0d486bcf6c9",
        program: "ac24c733d6d2ab6656136254785fe282b92cc4809ebe15356256f4f1ca529f00",
        metadata: "fb5a5eb6d1d851e746a5c487841faffbed475dc27b1d4ae66d43528f39e2ee5e",
        gameplay: "4c5695b632e8f92812924a69f37cc470288e45381d708ac704c86d11214de8e2",
    },
    Pin {
        card: "riftbound:yuumi-magical-cat",
        revision: "aba9a052aa9e28023288e9e7220fd1d6f3c12765cf7ab01b52e15f0f0affce52",
        source: "c046288974c13dd75cbd2c996d595e4d7de0e48ad70f404eaf1c4f849df596a2",
        program: "63112ae4f4942f13bbe55f35f0bb68ba591a67f910933f26c638d259967469b3",
        metadata: "4869b33edbc8defb30294c0f3f40f771b02892001a6aef1009d2f3be61163253",
        gameplay: "9e2c832a1c4c59cd89c41808af0686e4a5e4a54ae50181d8bddaa8ef4154709f",
    },
    Pin {
        card: "riftbound:jeweled-colossus",
        revision: "fe7dce08c778c530ba8a179ce79edb01789cb8c8868b2addc841bb1c247386f8",
        source: "087d13dc3a215431e6fd2b39de2e1a5f116d9f391e04fc33bd87b2644c0cf77b",
        program: "564f31d594298add0e5dfa4ac39c102439a5de25dff4b6d699faf4720791ec0d",
        metadata: "092513522d0e48e960e10014604691a0c097ac3a9df71343fc24e7268a296473",
        gameplay: "5e301f1840c16b2a73306f953a6542ab3594968997dabad3648e17b12e523503",
    },
    Pin {
        card: "riftbound:mystic-poro",
        revision: "a139e94ef37afed37dbd5cda07423a9c976e4fef448483c5f3207ae903a96659",
        source: "42798f12f90077f37e88fcac7ab12776627d6a3d93cbf6a9e5733fd9efb28ab9",
        program: "0b98b9d29eb07e5bc8d6e20c0337c8f49238874b91e130d8ed2ae872fbe166a8",
        metadata: "2e8945b1c856e219c83e067d5e53ae3819c74dab4f32e82c5de1a3bd6b361aec",
        gameplay: "a689666f43de2d981449cf4f55161efce7b2f5ad4098a4f0a8d51da8b9448918",
    },
    Pin {
        card: "riftbound:pit-rookie",
        revision: "8d1be9e25687c2e3a0ac402b1c3aae82159c102d7e8130be489ab3517113585f",
        source: "9dac763089e06b1efc6f79ec0959c282d57a923db07da9e3ea2e718d926fa171",
        program: "10181413aeee69ab60d031666622be16f8695e1f6b12328d68bec9393f2bf46d",
        metadata: "e9a183bc222bf830a503ef296bb07daffee8b88a8375cc5eba597489ba66e407",
        gameplay: "0b364e98a5456f6fa3baeb02dfc96cce61b78b3e3c85c6028e9fbf0e32f15281",
    },
    Pin {
        card: "riftbound:brawl",
        revision: "a0972b4a1e98c755a57e9457c3378ac5d1d0f36d75e9244694d68cde79ac6047",
        source: "75049ad4e17ae6b84834efc59c500e8bfacfe3d227d33b7fb32ca85314403fb1",
        program: "f687f8cc51d7cc96d8187e491c1eadf497e21a06f36f2058021cb94702924062",
        metadata: "3ec2dc2b65da82472da06fdf954ce5cfb7e2b0133d7bc94eb74f38c13657d273",
        gameplay: "4c49fd37e4b3c82bbb93f52c53c7a7003d9e35d3752b0b387c5132fd9d70f6c3",
    },
    Pin {
        card: "riftbound:gem-jammer",
        revision: "82cea655ff3532954708094b15d11a75f94182c6515e46f7a88989798080048f",
        source: "b7413e59db63e865f44d0e4c75167d189662a7b9cd5adeb725462740ae299bd4",
        program: "3f9e453059fb24095910c3e6da033ec9c4eb6bbf45c5ac71d3fde47dc34f0913",
        metadata: "c06c74559a234833daa43aef2d5d546a8c525790434765e365b00dfc330e88d7",
        gameplay: "ad86f6324542413accea6cb33f4d85bd8c1889439b2bd5b50203166ba0afaa33",
    },
    Pin {
        card: "riftbound:shock-blast",
        revision: "b40321314b12ca3c28338a54e5a768f7fee0f6f2fcf500b2da7d6ff278cfdb0c",
        source: "0931e258289423089f8aec7ad6045f183988a7e70f2d464c70858f3bf1efde72",
        program: "4ee70ffc36f35662e3ff2bb348a38e23490dc249d2317ab87ce9557fc09ed66d",
        metadata: "b5acda6c96fc4c19ddd1dfff4393ea2fc359079152c3530382567e489ece9cdc",
        gameplay: "14f4de42b2e7edb58c47f9a32ff0ecf28d9fb86271040232fb59ce241e44199e",
    },
];

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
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
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json(&slot.instructions, pin.program)
        || !matches_json(&slot.metadata, pin.metadata)
        || !matches_json(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the frozen slot or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if !matches!(verified(slot, gameplay), Ok(true)) {
        return &[];
    }
    match slot.card_id.as_str() {
        "riftbound:yuumi-magical-cat" => &["Tank"],
        "riftbound:gem-jammer" => &["Ganking"],
        "riftbound:brawl" => &["Assault"],
        "riftbound:shock-blast" => &["Empowered"],
        _ => &[],
    }
}

pub(super) fn verifies_vision(slot: &LegacySlot, gameplay: &Value, keyword: &str) -> bool {
    keyword == "Vision"
        && matches!(
            slot.card_id.as_str(),
            "riftbound:mystic-poro" | "riftbound:jeweled-colossus"
        )
        && matches!(verified(slot, gameplay), Ok(true))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if !verified(slot, gameplay)? {
        return Ok(false);
    }
    if slot.metadata["kind"] == "spell" {
        lower_spell(slot, card)?;
    } else {
        card.effects.extend(unit_effects(slot)?);
    }
    Ok(true)
}

fn lower_spell(slot: &LegacySlot, card: &mut CardBehaviorIR) -> Result<(), Unsupported> {
    let member = register(MEMBER);
    let (count, filter, body) = match slot.card_id.as_str() {
        "riftbound:against-the-odds" => {
            let enemy_count = count_units(vec![enemy(), in_location(member.clone())]);
            (
                [1, 1],
                all(vec![kind("unit"), zone("battlefield"), friendly()]),
                vec![each_target(counted_might(multiply(
                    constant(2),
                    enemy_count,
                )))],
            )
        }
        "riftbound:en-garde" => {
            let others = count_units(vec![friendly(), in_location(member.clone())]);
            (
                [1, 1],
                all(vec![board_unit(), friendly()]),
                vec![each_target(vec![
                    add_might(set(member.clone()), constant(1)),
                    when(
                        compare(Comparison::Equal {}, others, constant(1)),
                        vec![add_might(set(member), constant(1))],
                    ),
                ])],
            )
        }
        "riftbound:high-note" => {
            let exhausted = count_units(vec![friendly(), orientation(Orientation::Exhausted)]);
            (
                [1, 1],
                board_unit(),
                vec![each_target(counted_might(IntExpr::Negate {
                    value: Box::new(exhausted),
                }))],
            )
        }
        "riftbound:shock-blast" => (
            [1, 1],
            all(vec![kind("unit"), zone("battlefield")]),
            vec![emit(Intent::DealGroupDamage {
                targets: targets(),
                amount: constant(4),
                source: Some(me()),
            })],
        ),
        "riftbound:brawl" => (
            [1, 1],
            board_unit(),
            vec![each_target(vec![
                Instruction::Bind {
                    bind: AMOUNT.into(),
                    value: Operand::Int {
                        value: derived_might(member.clone()),
                    },
                },
                when(
                    compare(Comparison::Greater {}, amount(), constant(0)),
                    vec![emit(Intent::GrantKeywords {
                        targets: set(member),
                        grants: vec![KeywordGrant {
                            keyword: "Assault".into(),
                            argument: Some(amount()),
                        }],
                        active_zones: board_zones(),
                        card_type: "unit".into(),
                        duration: end_of_turn(),
                    })],
                ),
            ])],
        ),
        "riftbound:wind-and-ghosts" => (
            [1, 1],
            all(vec![kind("unit"), zone("battlefield")]),
            vec![each_target(vec![Instruction::Branch {
                condition: Box::new(compare(
                    Comparison::Greater {},
                    derived_might(member.clone()),
                    constant(3),
                )),
                then: vec![emit(Intent::ReturnToOwner {
                    cards: set(member.clone()),
                    zone: "hand".into(),
                })],
                otherwise: vec![emit(Intent::MoveToOwner {
                    cards: set(member),
                    zone: "banish".into(),
                })],
            }])],
        ),
        "riftbound:acceleration-gate" => {
            let objects = FilterExpr::AnyOf {
                filters: vec![
                    all(vec![
                        board(),
                        FilterExpr::AnyOf {
                            filters: vec![kind("unit"), kind("gear")],
                        },
                    ]),
                    all(vec![zone("runes"), kind("rune")]),
                ],
            };
            (
                [0, 4],
                objects,
                vec![emit(Intent::SetGroupOrientation {
                    targets: EntitySetExpr::Filtered {
                        entities: Box::new(targets()),
                        filter: Box::new(orientation(Orientation::Exhausted)),
                    },
                    orientation: Orientation::Ready,
                })],
            )
        }
        "riftbound:decree-of-unity" => (
            [1, 1],
            all(vec![
                board(),
                enemy(),
                FilterExpr::AnyOf {
                    filters: vec![kind("unit"), kind("gear")],
                },
                FilterExpr::PrintedListContains {
                    field: "domains".into(),
                    item_field: None,
                    value: "chaos".into(),
                },
            ]),
            vec![emit(Intent::Destroy { cards: targets() })],
        ),
        _ => unreachable!("verified board spell"),
    };
    let timing = match slot.metadata["timing"].as_str() {
        Some(timing @ ("action" | "reaction")) => TimingOverride::Named {
            timing: timing.into(),
        },
        Some("normal") => TimingOverride::Inherit {},
        _ => unreachable!("verified spell timing"),
    };
    install_hand_resolution(
        card,
        &slot.slot,
        timing,
        PlaySpec {
            targets: vec![target_spec(count, filter)],
            ..PlaySpec::default()
        },
        body,
    )?;
    if slot.card_id == "riftbound:shock-blast" {
        let controlled = all(vec![
            board(),
            friendly(),
            FilterExpr::AnyOf {
                filters: vec![kind("unit"), kind("gear")],
            },
            FilterExpr::Compare {
                comparison: Comparison::GreaterOrEqual {},
                left: IntExpr::Counter {
                    entity: EntityExpr::CurrentTarget {},
                    counter: "empowered".into(),
                },
                right: constant(1),
            },
        ]);
        let grant = card
            .play
            .as_mut()
            .and_then(|play| play.default.as_mut())
            .expect("installed hand route");
        grant.cost_override = CostOverride::Discount {
            adjustments: vec![ResourceDiscount {
                resource: "energy".into(),
                amount: IntExpr::If {
                    condition: Box::new(compare(
                        Comparison::Greater {},
                        count_matching(controlled),
                        constant(0),
                    )),
                    then: Box::new(constant(2)),
                    otherwise: Box::new(constant(0)),
                },
                floor: None,
            }],
        };
    }
    Ok(())
}

fn counted_might(amount: IntExpr) -> Vec<Instruction> {
    let saved = IntExpr::Register {
        name: AMOUNT.into(),
    };
    vec![
        Instruction::Bind {
            bind: AMOUNT.into(),
            value: Operand::Int { value: amount },
        },
        when(
            compare(Comparison::NotEqual {}, saved.clone(), constant(0)),
            vec![add_might(set(register(MEMBER)), saved)],
        ),
    ]
}
fn unit_effects(slot: &LegacySlot) -> Result<Vec<Effect>, Unsupported> {
    let other = not(source_filter());
    let enemies_here = count_units(vec![enemy(), in_location(me())]);
    let (events, target, keyword, body) = match slot.card_id.as_str() {
        "riftbound:anivia-primal" => {
            let enemies = EntitySetExpr::Matching {
                filter: Box::new(all(vec![board_unit(), enemy(), in_location(me())])),
            };
            (
                &["attack"][..],
                None,
                None,
                vec![when(
                    BoolExpr::Matches {
                        entity: me(),
                        filter: Box::new(board_unit()),
                    },
                    vec![when(
                        compare(Comparison::Greater {}, enemies_here, constant(0)),
                        vec![emit(Intent::DealGroupDamage {
                            targets: enemies,
                            amount: constant(3),
                            source: Some(me()),
                        })],
                    )],
                )],
            )
        }
        "riftbound:dune-drake" => {
            let ready_enemies = count_units(vec![
                enemy(),
                in_location(me()),
                orientation(Orientation::Ready),
            ]);
            (
                &["attack"][..],
                None,
                None,
                vec![when(
                    BoolExpr::Matches {
                        entity: me(),
                        filter: Box::new(board_unit()),
                    },
                    vec![when(
                        compare(Comparison::Greater {}, ready_enemies, constant(0)),
                        vec![add_might(set(me()), constant(2))],
                    )],
                )],
            )
        }
        "riftbound:twilight-reveler" => (
            &["attack"][..],
            Some(all(vec![board_unit(), friendly(), other])),
            None,
            vec![each_target(vec![emit(Intent::SetOrientation {
                target: register(MEMBER),
                orientation: Orientation::Ready,
            })])],
        ),
        "riftbound:yuumi-magical-cat" => {
            let filter = all(vec![board_unit(), friendly(), other, in_location(me())]);
            let targets = vec![target_spec([1, 1], filter.clone())];
            let tape = &slot.instructions[0]["args"]["then"]
                .as_array()
                .expect("verified Attack body");
            (
                &["attack", "defend"][..],
                Some(filter),
                None,
                lower_body_with_targets(tape, &targets)?,
            )
        }
        "riftbound:pit-rookie" => (
            &["play_card"][..],
            Some(all(vec![board_unit(), friendly(), other])),
            None,
            vec![emit(Intent::AddCounters {
                targets: targets(),
                counter: "buff".into(),
                amount: constant(1),
            })],
        ),
        "riftbound:gem-jammer" => {
            let filter = board_unit();
            let targets = vec![target_spec([1, 1], filter.clone())];
            let tape = slot.instructions[0]["args"]["then"]
                .as_array()
                .expect("verified entry body");
            (
                &["play_card"][..],
                Some(filter),
                None,
                lower_body_with_targets(tape, &targets)?,
            )
        }
        "riftbound:mystic-poro" | "riftbound:jeweled-colossus" => {
            let tape = slot.instructions[0]["args"]["then"]
                .as_array()
                .expect("verified Vision body");
            (
                &["play_card"][..],
                None,
                Some("Vision"),
                lower_body_with_targets(tape, &[])?,
            )
        }
        _ => unreachable!("verified unit ability"),
    };
    Ok(events
        .iter()
        .map(|&event| Effect::Triggered {
            id: format!("rules-{event}"),
            active_zones: board_zones(),
            event: Box::new(EventFilter {
                event: event.into(),
                player: None,
                subject: Some(source_filter()),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: None,
            }),
            capture: TriggerCapture::Current,
            keyword: keyword.map(str::to_owned),
            optional: false,
            chooser: None,
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            targets: target
                .clone()
                .into_iter()
                .map(|filter| target_spec([1, 1], filter))
                .collect(),
            condition: None,
            usage_limit: None,
            body: body.clone(),
        })
        .collect())
}

fn target_spec(count: [u16; 2], item_filter: FilterExpr) -> TargetSpec {
    TargetSpec {
        bind: TARGET.into(),
        count,
        item_filter,
        group_constraint: None,
    }
}

fn targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn each_target(body: Vec<Instruction>) -> Instruction {
    Instruction::ForEach {
        entities: targets(),
        bind: MEMBER.into(),
        body,
    }
}

fn compare(comparison: Comparison, left: IntExpr, right: IntExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right,
    }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn multiply(left: IntExpr, right: IntExpr) -> IntExpr {
    IntExpr::Multiply {
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn derived_might(entity: EntityExpr) -> IntExpr {
    IntExpr::DerivedStat {
        entity,
        stat: "might".into(),
    }
}

fn amount() -> IntExpr {
    IntExpr::Register {
        name: AMOUNT.into(),
    }
}

fn register(name: &str) -> EntityExpr {
    EntityExpr::Register { name: name.into() }
}

fn when(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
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

fn add_might(targets: EntitySetExpr, amount: IntExpr) -> Instruction {
    emit(Intent::AddGroupModifier {
        targets,
        layer: "add_might".into(),
        modifier: Box::new(Modifier::Stat {
            stat: "might".into(),
            operation: StatOperation::Add {},
            amount,
        }),
        duration: end_of_turn(),
    })
}

fn end_of_turn() -> Box<GrantDuration> {
    Box::new(GrantDuration::UntilEndOfTurn {})
}

fn count_matching(filter: FilterExpr) -> IntExpr {
    IntExpr::Count {
        entities: EntitySetExpr::Matching {
            filter: Box::new(filter),
        },
    }
}

fn count_units(mut filters: Vec<FilterExpr>) -> IntExpr {
    filters.insert(0, board_unit());
    count_matching(all(filters))
}

fn set(entity: EntityExpr) -> EntitySetExpr {
    EntitySetExpr::Entities {
        entities: vec![entity],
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

fn me() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn source_filter() -> FilterExpr {
    FilterExpr::Entity { entity: me() }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone("base"), zone("battlefield")],
    }
}

fn board_unit() -> FilterExpr {
    all(vec![kind("unit"), board()])
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn enemy() -> FilterExpr {
    not(friendly())
}

fn orientation(orientation: Orientation) -> FilterExpr {
    FilterExpr::Orientation { orientation }
}

fn in_location(entity: EntityExpr) -> FilterExpr {
    FilterExpr::InZone {
        zone: ZoneExpr::EntityZone { entity },
    }
}
