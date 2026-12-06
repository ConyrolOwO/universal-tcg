//! Frozen combinations of paid ready entry and independent abilities.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, Effect, EventFilter, Modifier, ResourceDiscount, StatOperation,
        StaticAbility, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, TokenDestination},
};

use super::{
    Unsupported, accelerate, instructions::lower_body, phase_predicates::rune_count,
    require_token_template, source::LegacySlot, temporary_tokens, tokens,
};

const MECHANISM: &str = "accelerate_composition.signed_slot";
const BOARD: [&str; 2] = ["base", "battlefield"];

#[derive(Clone, Copy)]
enum Profile {
    AncientWarmonger,
    CorinaVeraza,
    EclipseDragon,
    JaullFish,
    JinxDemolitionist,
    KSanteCourageous,
    LeeSinCentered,
    LilliaFaeFawn,
    RenektonRageFueled,
    RengarUnseen,
    Sharkling,
}

struct Pin {
    card: &'static str,
    profile: Profile,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:ancient-warmonger",
        profile: Profile::AncientWarmonger,
        revision: "c4ea25c809e3c470fdb360504d62626257a827f3258f80ed5d9fafe5123c9f62",
        source: "c737fe26148a62b36eec8221e1c7e2cdb998d830d1bbdb0bbadcf6d725f06fa4",
        program: "b7c3659e9874ce8a1f49deedcee5bdcca88fe40dee83bbdc5ced2b6870fd94eb",
        metadata: "ad97365e045b7feb181baaa979b2137e82149bf06c0ef339630f551eb8565b3f",
        gameplay: "a27fd83f549fdd9e7f9691e0937a874ff00153c79cbe6ec8c06737a84922a663",
    },
    Pin {
        card: "riftbound:corina-veraza",
        profile: Profile::CorinaVeraza,
        revision: "d6d338358ed07b8302b7454d605590751f80a6f03add4e6a0e7a5dee9a2d0d8b",
        source: "5fef807ea1703b105d485eafab79f58845da9247baa8aa9f2a03f6f1faf77d23",
        program: "072323c1acba5b095ec02b130f0bbf110db008ae66e201497c1714234f208637",
        metadata: "e6a0a6a3cec07a8ba806f739e4b48feb53a18ed09611840a9ebc77a55aeef456",
        gameplay: "790a6671a1a5291d1d80fe0f5894e27cb7419a842b26d97cdb4fd645dbb065c2",
    },
    Pin {
        card: "riftbound:eclipse-dragon",
        profile: Profile::EclipseDragon,
        revision: "81d33c8700543b33ad9ece474fbaf77d765efd6efd0c56092c2c568274d41f76",
        source: "fda331c62c3366107bfea6cee19fd5157db593c30c1e5f5dd671d1515b10be95",
        program: "4a9ed5804fcdb3010baffd1d37740327d450d99f6bb1475c87716c981ae70850",
        metadata: "8f4eb1b65c57542e0eaa8ec3963995f785f85c3198052a54de0be1f0610a9cfc",
        gameplay: "8971445659b6e8b11893e54c948c659d8dc55c123138361a6d9627058be0f2cf",
    },
    Pin {
        card: "riftbound:jaull-fish",
        profile: Profile::JaullFish,
        revision: "fa39b000641ecf8f7e697eb411e24ff3202ed8451ff1c2e07a5aa0c443231b97",
        source: "0147ea928e6c604bb9b3980ecad4893428300065419116f14276caf583515b53",
        program: "214eafd55d6929a8b71d9839754a5b926d8fb8540d424175e2326e8d7de4b05b",
        metadata: "0665b9eca7a75bfdb334a8d7244b8fa205407e8947745cc4082c8f1e155005b9",
        gameplay: "fb49d1efc4caa11630a0d8a64e87bd3dd4d6511abaa6f76753fe63a74164470b",
    },
    Pin {
        card: "riftbound:jinx-demolitionist",
        profile: Profile::JinxDemolitionist,
        revision: "8d220ecad5d8ee77b4d26830074dbf0352c3bf0c5e02a4fce7e987d809ab985c",
        source: "74046acdfe96e652d8fa976b7a3d8a67f8ffbe795e6d8974d8927ea0dd79db3e",
        program: "9d3a7eea30907c2774959bcfc77fedd77eb0bddb43bf47c9767fbd69229fcf6d",
        metadata: "641df276b2f6ccb62b5c1f752c516a3137468cba9fad6b57bf8963c74fae5067",
        gameplay: "00641168ed8a9c1c65e03483f66912961c5fc4724bbe7edd32b73925ed66c516",
    },
    Pin {
        card: "riftbound:k-sante-courageous",
        profile: Profile::KSanteCourageous,
        revision: "e4f29b431a18c51f7d88e22726d65ecfa74f944c1b03a18f24fe1c5b72805b23",
        source: "9370473ad2fba2359744de9aa47744f4dae096986d8766476620a94bc274d419",
        program: "18a9aff8d93da304668bd23b7209339d9dd475507d29dec9f6dac2c523ac6c5b",
        metadata: "5b5e1dea01369dacae45d1beac6d364146860aa28089f6fde6476a4517b65fd9",
        gameplay: "555fa5ab4b5bb8c7ff60d90eb266ee2d26d8c4ca82187788cf755766f8131ff8",
    },
    Pin {
        card: "riftbound:lee-sin-centered",
        profile: Profile::LeeSinCentered,
        revision: "dc4a9cae597616709d287137aa6f5e2abd31ef06c7364dc4a79897bdab708bd9",
        source: "b48c3af3efd5c97b93b7f84d7e872f7f2b00b32e60314a80fb625e60d3961678",
        program: "427fb46a6b87237d497c5093fb813c9beb32a99bb47377a46a6034820818becd",
        metadata: "7870113e7bcf47dfd84566a0dfdaf46f843e96f288337ae98cb82831b49c39ee",
        gameplay: "c8baf770d4a11ff4ac4d030e9210e6f278062b2db20ec1aecc9e1796189a5348",
    },
    Pin {
        card: "riftbound:lillia-fae-fawn",
        profile: Profile::LilliaFaeFawn,
        revision: "5ddc6f869990c111b6c9636f8f099d597807dea999a5c999f89956a5aa3cc52a",
        source: "6b6a78658fbc8fdf25a027f3116417b3647aaecd6efa1b3b46113f2b4ed0c9ba",
        program: "958b44e30e2906bfc41c3cd030d0dbbbee5f7f9a72531f030b307014522e0b9d",
        metadata: "0f406b9585fe2b5b2469afff54cc9b7c52fed7ab5ed150e7e1002847e14cc99c",
        gameplay: "032392facbe7b1f9aadff79061a67812dcd586a6f8b827270250fcc3616d5784",
    },
    Pin {
        card: "riftbound:renekton-rage-fueled",
        profile: Profile::RenektonRageFueled,
        revision: "ffad7353c77c4a7216eb96196f54f6beadc34e7560226a9f9d3e534127cc1ece",
        source: "1900972ded7cb0269deace1706514c0fa7c778dbfaac80a06a23e194ed863b3b",
        program: "308f74a66218a4fe79f2e663e276de2958e7e562e5bb35b77e6c62b382b3db43",
        metadata: "d33566e3b945f010849f347c7307b94de8aee3d882a83ebc7d3c86fd87d9654b",
        gameplay: "1c2eb6d4651405dc8c74047475df66e924298c03dac11358425138074e508c12",
    },
    Pin {
        card: "riftbound:rengar-unseen",
        profile: Profile::RengarUnseen,
        revision: "8bd61ee8af5676085acf942199b910679e0de791738cfb4968f0afaec1b5c14b",
        source: "e835145ede813427fb1b541f37b587a06c5262a365a98e3717205c2ae21c5b58",
        program: "339fca2bbde110e28dad48dc93b30792eba7d240e583d109a84af917d93c6a79",
        metadata: "a890cbe0b273095ea26eb468d9cb177fe55161bdb8c5cb5b7959f851861b1fe8",
        gameplay: "7d4c80d7e8942ae8430c3909c5094b742fcba73acb0a918f5184b17f2aaacd82",
    },
    Pin {
        card: "riftbound:sharkling",
        profile: Profile::Sharkling,
        revision: "c213ed20d8da9befb081e11ae6206b00e58473f8c598d6e64c2acef50e16a402",
        source: "815c33e07591cf883d209b0cb0d1c87e1c2f12118b0a20cdb7e0ecc3c09483d4",
        program: "03090def30ff35dce256046360f7e6cc49d44e76461dbf8d1b76645a81af9416",
        metadata: "29153cbe03c62707355b027f838302d6b2d77c8a36862f019359ed4d8b6d24ed",
        gameplay: "011bf2f9e472c8b937bc826ba0237ee67b1ad48ef22d7998ede1d15902f0d013",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Profile>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json(&slot.instructions, pin.program)
        || !matches_json(&slot.metadata, pin.metadata)
        || !matches_json(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "a signed ready-entry combination changed",
        ));
    }
    Ok(Some(pin.profile))
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified(slot, gameplay) {
        Ok(Some(Profile::AncientWarmonger)) => &["Assault"],
        Ok(Some(Profile::JaullFish)) => &["Mighty"],
        Ok(Some(Profile::LilliaFaeFawn)) => &["Temporary"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    let resource = match profile {
        Profile::AncientWarmonger => "power_chaos",
        Profile::CorinaVeraza => "power_order",
        Profile::LilliaFaeFawn => "power_mind",
        Profile::JaullFish | Profile::KSanteCourageous | Profile::LeeSinCentered => "power_body",
        _ => "power_fury",
    };
    let mut play = accelerate::play_spec(resource);
    match profile {
        Profile::AncientWarmonger => card.static_abilities.push(assault_for_local_enemies()),
        Profile::CorinaVeraza => {
            require_token_template(templates, tokens::RECRUIT)?;
            let mut moved = event("move");
            moved.subject = Some(all(vec![source(), kind("unit"), zone("battlefield")]));
            card.effects.push(trigger(
                moved,
                vec![guarded_source(
                    valid_token_location(),
                    emit(Intent::PlayUnitTokens {
                        player: PlayerExpr::Actor {},
                        token_card: tokens::RECRUIT.into(),
                        count: integer(3),
                        destination: TokenDestination::Fixed {
                            zone: source_zone(),
                        },
                        ready: false,
                    }),
                )],
            ));
        }
        Profile::EclipseDragon => {
            let mut moved = event("move");
            moved.condition = Some(at_most_four_runes());
            card.effects.push(trigger(
                moved,
                vec![emit(Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: integer(1),
                })],
            ));
        }
        Profile::JaullFish => {
            let Some(default) = play.default.as_mut() else {
                return Err(Unsupported::new(
                    MECHANISM,
                    "missing default ready-entry route",
                ));
            };
            default.cost_override = CostOverride::Discount {
                adjustments: vec![ResourceDiscount {
                    resource: "energy".into(),
                    floor: None,
                    amount: IntExpr::Multiply {
                        left: Box::new(integer(2)),
                        right: Box::new(count(all(vec![
                            board(),
                            kind("unit"),
                            controlled_by(PlayerExpr::Actor {}),
                            FilterExpr::Compare {
                                comparison: Comparison::GreaterOrEqual {},
                                left: IntExpr::DerivedStat {
                                    entity: EntityExpr::CurrentTarget {},
                                    stat: "might".into(),
                                },
                                right: integer(5),
                            },
                        ]))),
                    },
                }],
            };
        }
        Profile::JinxDemolitionist | Profile::KSanteCourageous => {
            let event = match profile {
                Profile::JinxDemolitionist => event("play_card"),
                _ => event("hold"),
            };
            let body = slot.instructions[2]["args"]["then"]
                .as_array()
                .ok_or_else(|| Unsupported::new(MECHANISM, "missing the verified trigger body"))?;
            card.effects.push(trigger(event, lower_body(body)?));
        }
        Profile::LeeSinCentered => card.static_abilities.push(buffed_allies()),
        Profile::LilliaFaeFawn => {
            require_token_template(templates, temporary_tokens::SPRITE)?;
            card.effects.push(sprite_at_origin());
        }
        Profile::RenektonRageFueled => {
            let mut attack = event("attack");
            attack.condition = Some(at_most_four_runes());
            card.effects.push(trigger(
                attack,
                vec![guarded_source(
                    all(vec![board(), kind("unit")]),
                    emit(Intent::DealGroupDamage {
                        targets: matching(local_enemies(PlayerExpr::Actor {})),
                        amount: integer(2),
                        source: Some(EntityExpr::SelfEntity {}),
                    }),
                )],
            ));
        }
        Profile::RengarUnseen | Profile::Sharkling => {}
    }
    if card.play.replace(play).is_some() {
        return Err(Unsupported::new(
            MECHANISM,
            "the unit already has a play declaration",
        ));
    }
    Ok(true)
}

fn assault_for_local_enemies() -> StaticAbility {
    StaticAbility {
        id: "rules-assault".into(),
        active_zones: board_zones(),
        filter: source(),
        condition: None,
        layer: "keywords".into(),
        modifiers: vec![Modifier::AddKeyword {
            keyword: "Assault".into(),
            argument: Some(count(local_enemies(source_controller()))),
        }],
    }
}

fn buffed_allies() -> StaticAbility {
    StaticAbility {
        id: "rules-buffed-allies".into(),
        active_zones: vec!["battlefield".into()],
        filter: all(vec![
            zone("battlefield"),
            in_source_zone(),
            kind("unit"),
            negate(source()),
            controlled_by(source_controller()),
            FilterExpr::Compare {
                comparison: Comparison::GreaterOrEqual {},
                left: IntExpr::Counter {
                    entity: EntityExpr::CurrentTarget {},
                    counter: "buff".into(),
                },
                right: integer(1),
            },
        ]),
        condition: None,
        layer: "add_might".into(),
        modifiers: vec![Modifier::Stat {
            stat: "might".into(),
            operation: StatOperation::Add {},
            amount: integer(2),
        }],
    }
}

fn event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: None,
        subject: Some(source()),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn sprite_at_origin() -> Effect {
    let origin = ZoneExpr::Input {
        name: "event_origin".into(),
    };
    let allowed = BoolExpr::Any {
        conditions: vec![
            BoolExpr::ZoneHasKind {
                zone: origin.clone(),
                zone_kind: "battlefield".into(),
            },
            BoolExpr::ZoneEquals {
                left: origin.clone(),
                right: ZoneExpr::Owned {
                    zone: "base".into(),
                    owner: PlayerExpr::Actor {},
                },
            },
        ],
    };
    trigger_with_capture(
        event("move"),
        TriggerCapture::EventOrigin,
        vec![Instruction::Branch {
            condition: Box::new(allowed),
            then: vec![emit(Intent::PlayUnitTokens {
                player: PlayerExpr::Actor {},
                token_card: temporary_tokens::SPRITE.into(),
                count: integer(1),
                destination: TokenDestination::Fixed { zone: origin },
                ready: false,
            })],
            otherwise: Vec::new(),
        }],
    )
}

fn trigger(event: EventFilter, body: Vec<Instruction>) -> Effect {
    trigger_with_capture(event, TriggerCapture::Current, body)
}

fn trigger_with_capture(
    event: EventFilter,
    capture: TriggerCapture,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: "rules-0".into(),
        active_zones: board_zones(),
        event: Box::new(event),
        capture,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body,
    }
}

fn board_zones() -> Vec<String> {
    BOARD.map(String::from).to_vec()
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: BOARD.map(zone).to_vec(),
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn source_zone() -> ZoneExpr {
    ZoneExpr::EntityZone {
        entity: EntityExpr::SelfEntity {},
    }
}

fn source_controller() -> PlayerExpr {
    PlayerExpr::Controller {
        entity: EntityExpr::SelfEntity {},
    }
}

fn in_source_zone() -> FilterExpr {
    FilterExpr::InZone {
        zone: source_zone(),
    }
}

fn controlled_by(player: PlayerExpr) -> FilterExpr {
    FilterExpr::ControlledBy { player }
}

fn local_enemies(player: PlayerExpr) -> FilterExpr {
    all(vec![
        kind("unit"),
        in_source_zone(),
        negate(controlled_by(player)),
    ])
}

fn valid_token_location() -> FilterExpr {
    all(vec![
        kind("unit"),
        FilterExpr::AnyOf {
            filters: vec![
                zone("battlefield"),
                FilterExpr::InZone {
                    zone: ZoneExpr::Owned {
                        zone: "base".into(),
                        owner: PlayerExpr::Actor {},
                    },
                },
            ],
        },
    ])
}

fn at_most_four_runes() -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::LessOrEqual {},
        left: rune_count(PlayerExpr::Actor {}),
        right: integer(4),
    }
}

fn guarded_source(filter: FilterExpr, instruction: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(filter),
        }),
        then: vec![instruction],
        otherwise: Vec::new(),
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn negate(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(filter),
    }
}

fn matching(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(filter),
    }
}

fn count(filter: FilterExpr) -> IntExpr {
    IntExpr::Count {
        entities: matching(filter),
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
