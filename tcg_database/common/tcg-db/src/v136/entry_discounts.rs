//! Frozen V136 Energy quotes backed by live Board, resource, or Trash state.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, GrantDuration, PlayGrant, PlaySpec, ResourceDiscount, TargetSpec,
        TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{DamageTarget, Instruction, Intent, Orientation, TokenDestination},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution, tokens::MECH};

const MECHANISM: &str = "play.energy_discount";
const TARGET: &str = "target";
const PRODUCTION_SURGE: &str = "riftbound:production-surge";

#[derive(Clone, Copy)]
enum Profile {
    Concentrate,
    PartyCrasher,
    PlazaGuardian,
    ProductionSurge,
    ShadowbladeLurker,
    SkySplitter,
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
        card: "riftbound:concentrate",
        profile: Profile::Concentrate,
        revision: "74cd0ac582cc946d9c646abb3f526c34b802da398f20864b949123ac79b24713",
        source: "48ea24c6d95739596c56d8f24a3ff8a16d4811655bed2495f490f50ad1230530",
        program: "bdf1606dc28f52de5f733629cd0a65ee0834b6645a6b263cd9dffddbb2a0f541",
        metadata: "b94ad65d3714741d8a280d8714a653b5c7c7909f19f99b49b471433680abbed9",
        gameplay: "2ccec9c86c4c4430eaa839131fb594984fbb64dbf83583139c5fbee5a6feb9e9",
    },
    Pin {
        card: "riftbound:party-crasher",
        profile: Profile::PartyCrasher,
        revision: "237f0f54df17313cfba15a71e4d0e4ac1eaf2f1c5b400dd95cae1741f8384aab",
        source: "67f50a486dec04d8cee685110b79c40a8ae11522777a51e0265866ea1adafb8c",
        program: "8c5e50fcb1afb4157bfd268abae98df4a29efa5de893777c73d0fd02d3638f87",
        metadata: "b4f0110559434394257e7fb272bd3e6ca24e3d540735ec4929fb3842c9ff7c16",
        gameplay: "e3fae40996bd7bacd790bd054fa68a30e54d0e2280196052c715245da87818c6",
    },
    Pin {
        card: "riftbound:plaza-guardian",
        profile: Profile::PlazaGuardian,
        revision: "0fa3cd22209c82ce34bccd0508e09a250b7cb4226ab6d796a5da0cac78fba7a7",
        source: "a042b858226585dd4bedf6b8ba5fbeeb463c6b25875096fa34be7eca1d911cbd",
        program: "68f7d31fa95a151858180c436983bf868298737fbfaf6fb026ae12a8b1eae314",
        metadata: "795a0d41d71ad5225599c0ff0cb14bcbbe5ba778643dac2d9363b8a457f76f06",
        gameplay: "aa2f21a69c3a1929ce9f5540a30678d8798fbbe22f717915f9096b5ca00a2371",
    },
    Pin {
        card: PRODUCTION_SURGE,
        profile: Profile::ProductionSurge,
        revision: "ab9a46256058a46141c4d53d10d386add22fe138da95bd7306479dadc7d84b5d",
        source: "d1f4f1a2eb3f4d26309c347903e27e5d5bb913dc1e622795efb9d79f3ad6d454",
        program: "13f68994df0117f33c16ef2d0d2c5961e648e5ccc2d281644b12be8f7795215e",
        metadata: "f53e64ef7d37309f8555933699180ad43b2594b43e80f51d0ef9fc27826c82fe",
        gameplay: "43316cbecd09be8b1a9de2fd3956ae84c3c8edf6300f5dad74cd1da69c1f9ab1",
    },
    Pin {
        card: "riftbound:shadowblade-lurker",
        profile: Profile::ShadowbladeLurker,
        revision: "d4af8b50a97b11ddf943947fd3345c83b1c15ef8bce86ae1f909eafdcf5ecb9b",
        source: "f2079585038d2084a8ff6c7e12c0ab4e15e8ff477fd4c3a79a4ee9e8bb96f99a",
        program: "d0fffe79650c8321546170510915941ff42cd1da97e2e1d10a594e37e5a8f28e",
        metadata: "8a22f7bee824553aedba6a4aacabab7e0378756b3d04387836f74637a8d6d450",
        gameplay: "6d5c4c556319b8efb2a324637c9e82c12c6bf7d970129e03258fd6ac024983a2",
    },
    Pin {
        card: "riftbound:sky-splitter",
        profile: Profile::SkySplitter,
        revision: "5530eb6de5d91b02149f6b521e48ccd06847cb88325be21cf5d43e7df0c7e4ee",
        source: "05c5b96431da2320c770a7098f120a657177ae93e8da44584fc4acfa5efdd3b1",
        program: "88b069596fcd178cdab92e90d6cfb9ba7d2fa02794fcf7db7ca110386b4d79c4",
        metadata: "4dd084ca6dd03b63d7fd40d9c92dc85314e69e15d2a25095efbbab07a9ab1416",
        gameplay: "539e585f1e9a98b5657c22a14bda443a947d8b3efab551e7455bb2ef3d85e7a2",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Profile>, Unsupported> {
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
    Ok(Some(pin.profile))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn dependencies(slot: &LegacySlot) -> &'static [&'static str] {
    if slot.card_id == PRODUCTION_SURGE {
        &[MECH]
    } else {
        &[]
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    matches!(
        (verified(slot, gameplay), name),
        (Ok(Some(Profile::Concentrate)), "Level")
            | (Ok(Some(Profile::PartyCrasher)), "Tank")
            | (Ok(Some(Profile::PlazaGuardian)), "Deflect")
    )
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    let cost_override = CostOverride::Discount {
        adjustments: vec![ResourceDiscount {
            resource: "energy".into(),
            floor: None,
            amount: discount(profile),
        }],
    };
    match profile {
        Profile::PartyCrasher | Profile::PlazaGuardian | Profile::ShadowbladeLurker => {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    MECHANISM,
                    "a preceding source slot already declared play",
                ));
            }
            card.play = Some(unit_play(cost_override));
        }
        Profile::Concentrate | Profile::ProductionSurge | Profile::SkySplitter => {
            let (play, timing, body) = spell(profile);
            install_hand_resolution(card, &slot.slot, timing, play, body)?;
            card.play
                .as_mut()
                .and_then(|play| play.default.as_mut())
                .expect("installed ordinary hand grant")
                .cost_override = cost_override;
        }
    }
    Ok(true)
}

fn unit_play(cost_override: CostOverride) -> PlaySpec {
    let origins = ["hand", "champion"];
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: origins.map(String::from).to_vec(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override,
            condition: Some(BoolExpr::Any {
                conditions: origins
                    .into_iter()
                    .map(|zone| BoolExpr::ZoneEquals {
                        left: ZoneExpr::EntityZone {
                            entity: EntityExpr::SelfEntity {},
                        },
                        right: actor_zone(zone),
                    })
                    .collect(),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        ..PlaySpec::default()
    }
}

fn discount(profile: Profile) -> IntExpr {
    let experience = || IntExpr::PlayerResource {
        player: PlayerExpr::Actor {},
        resource: "experience".into(),
    };
    match profile {
        Profile::Concentrate => at_least(
            experience(),
            11,
            4,
            at_least(experience(), 6, 2, constant(0)),
        ),
        Profile::PartyCrasher => friendly_count(FilterExpr::All {
            filters: vec![
                card_type("unit"),
                FilterExpr::Orientation {
                    orientation: Orientation::Exhausted,
                },
            ],
        }),
        Profile::PlazaGuardian => friendly_count(card_type("gear")),
        Profile::ProductionSurge => {
            let mechs = friendly_count(FilterExpr::All {
                filters: vec![
                    FilterExpr::AnyOf {
                        filters: vec![card_type("unit"), card_type("gear")],
                    },
                    FilterExpr::Trait {
                        trait_name: "Mech".into(),
                    },
                ],
            });
            at_least(mechs, 1, 2, constant(0))
        }
        Profile::ShadowbladeLurker => IntExpr::Multiply {
            left: Box::new(constant(2)),
            right: Box::new(IntExpr::Count {
                entities: EntitySetExpr::ZoneMembers {
                    zone: actor_zone("trash"),
                    filter: Box::new(FilterExpr::SamePrintedName {
                        entity: EntityExpr::SelfEntity {},
                    }),
                },
            }),
        },
        Profile::SkySplitter => IntExpr::Max {
            left: Box::new(constant(0)),
            right: Box::new(IntExpr::MaxStat {
                entities: Box::new(friendly_board(card_type("unit"))),
                stat: "might".into(),
            }),
        },
    }
}

fn spell(profile: Profile) -> (PlaySpec, TimingOverride, Vec<Instruction>) {
    match profile {
        Profile::Concentrate => (
            PlaySpec::default(),
            TimingOverride::Inherit {},
            vec![draw(2)],
        ),
        Profile::ProductionSurge => (
            PlaySpec::default(),
            TimingOverride::Inherit {},
            vec![
                emit(Intent::PlayUnitTokens {
                    player: PlayerExpr::Actor {},
                    token_card: MECH.into(),
                    count: constant(1),
                    destination: TokenDestination::Fixed {
                        zone: actor_zone("base"),
                    },
                    ready: false,
                }),
                draw(1),
            ],
        ),
        Profile::SkySplitter => sky_splitter(),
        _ => unreachable!("only spells have a resolution declaration"),
    }
}

fn sky_splitter() -> (PlaySpec, TimingOverride, Vec<Instruction>) {
    let targets = EntitySetExpr::Target {
        bind: TARGET.into(),
    };
    let target = EntityExpr::Target {
        bind: TARGET.into(),
    };
    let filter = FilterExpr::All {
        filters: vec![card_type("unit"), zone_kind("battlefield")],
    };
    (
        PlaySpec {
            targets: vec![TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter: filter.clone(),
                group_constraint: None,
            }],
            ..PlaySpec::default()
        },
        TimingOverride::Named {
            timing: "action".into(),
        },
        vec![Instruction::Branch {
            condition: Box::new(BoolExpr::All {
                conditions: vec![
                    BoolExpr::Compare {
                        comparison: Comparison::Equal {},
                        left: IntExpr::Count { entities: targets },
                        right: constant(1),
                    },
                    BoolExpr::Matches {
                        entity: target.clone(),
                        filter: Box::new(filter),
                    },
                ],
            }),
            then: vec![emit(Intent::DealDamage {
                target: DamageTarget::Entity { entity: target },
                amount: constant(5),
                source: Some(EntityExpr::SelfEntity {}),
            })],
            otherwise: Vec::new(),
        }],
    )
}

fn at_least(value: IntExpr, threshold: i32, reduction: i32, remaining: IntExpr) -> IntExpr {
    IntExpr::If {
        condition: Box::new(BoolExpr::Compare {
            comparison: Comparison::GreaterOrEqual {},
            left: value,
            right: constant(threshold),
        }),
        then: Box::new(constant(reduction)),
        otherwise: Box::new(remaining),
    }
}

fn friendly_board(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(FilterExpr::All {
            filters: vec![
                FilterExpr::AnyOf {
                    filters: vec![zone_kind("base"), zone_kind("battlefield")],
                },
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Actor {},
                },
                filter,
            ],
        }),
    }
}

fn friendly_count(filter: FilterExpr) -> IntExpr {
    IntExpr::Count {
        entities: friendly_board(filter),
    }
}

fn card_type(kind: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: kind.into(),
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn draw(count: i32) -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: constant(count),
    })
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
    fn concentrate_tiers_replace_instead_of_add() {
        let IntExpr::If {
            condition,
            then,
            otherwise,
        } = discount(Profile::Concentrate)
        else {
            panic!("expected the Level 11 branch");
        };
        assert!(matches!(*then, IntExpr::Constant { value: 4 }));
        assert!(matches!(
            *condition,
            BoolExpr::Compare {
                right: IntExpr::Constant { value: 11 },
                ..
            }
        ));
        let IntExpr::If {
            condition,
            then,
            otherwise,
        } = *otherwise
        else {
            panic!("expected the Level 6 branch");
        };
        assert!(matches!(
            *condition,
            BoolExpr::Compare {
                right: IntExpr::Constant { value: 6 },
                ..
            }
        ));
        assert!(matches!(*then, IntExpr::Constant { value: 2 }));
        assert!(matches!(*otherwise, IntExpr::Constant { value: 0 }));
    }

    #[test]
    fn shadowblade_counts_live_names_in_actors_trash() {
        let typed = serde_json::to_value(discount(Profile::ShadowbladeLurker)).unwrap();
        assert_eq!(typed["left"]["value"], 2);
        let cards = &typed["right"]["entities"];
        assert_eq!(cards["zone"]["zone"], "trash");
        assert_eq!(cards["zone"]["owner"]["kind"], "actor");
        assert_eq!(
            cards["filter"],
            json!({
                "kind":"same_printed_name",
                "entity":{"kind":"self"}
            })
        );
    }

    #[test]
    fn production_queues_mech_before_draw_and_sky_checks_field_target() {
        let (_, _, body) = spell(Profile::ProductionSurge);
        let fixed = serde_json::to_value(&body[0]).unwrap();
        let instruction = &fixed["intent"];
        assert_eq!(instruction["token_card"], MECH);
        assert_eq!(instruction["destination"]["zone"]["zone"], "base");
        assert_eq!(
            serde_json::to_value(&body[1]).unwrap()["intent"]["kind"],
            "draw"
        );

        let (play, timing, body) = spell(Profile::SkySplitter);
        assert!(matches!(timing, TimingOverride::Named { timing } if timing == "action"));
        let [target] = play.targets.as_slice() else {
            panic!("expected one announced target slot");
        };
        let resolve = serde_json::to_value(&body[0]).unwrap();
        assert_eq!(
            resolve["condition"]["conditions"][1]["filter"],
            serde_json::to_value(&target.item_filter).unwrap()
        );
        assert_eq!(resolve["then"][0]["intent"]["amount"]["value"], 5);
    }
}
