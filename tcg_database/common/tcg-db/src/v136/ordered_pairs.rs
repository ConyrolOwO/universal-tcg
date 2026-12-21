//! Signed V136 spells with independently revalidated, ordered target roles.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        GrantDuration, Modifier, OrderedTargetPair, PlaySpec, StatOperation, TargetSpec,
        TimingOverride,
    },
    expr::{BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{DamageTarget, Instruction, Intent, Operand, Orientation},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const FIRST: &str = "first";
const SECOND: &str = "second";
const MIGHT: &str = "might";
const KILL: &str = "kill";
const RECIPIENT_VALID: &str = "recipient_valid";
const MECHANISM: &str = "spell.ordered_target_pair";

#[derive(Clone, Copy)]
enum Profile {
    DefiantDance,
    StarCrossed,
    ConvergentMutation,
    LastBreath,
    Deathgrip,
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
        card: "riftbound:defiant-dance",
        profile: Profile::DefiantDance,
        revision: "e335f32b0e03b0ad097738e3b71ef38e1b7765f170dd4219dd71305403b099f1",
        source: "5b78b3d324282a6da867a9ca212d01bd096f00ed932695a709b4f574c019fdfb",
        program: "81ffba04f7e78f50ffbe0d901552d8f0262e6d418ab05009d6731df23c307690",
        metadata: "5631b96134dca94b3da92888816226c43f1a9cccbbb62514001aaaae4a735206",
        gameplay: "fc5acbd4d08ab2fa92f4e85a17636f3fbe45633df47d11bc034adef238288d3a",
    },
    Pin {
        card: "riftbound:star-crossed",
        profile: Profile::StarCrossed,
        revision: "b2a1005a7ff5c0c0a87bca32063196ea52540105b1ae2e470dab31a8d9363d60",
        source: "16f8a4dbb5cd42f530865d2d0b2c897029d6fd1c00a43366cfb856111629e819",
        program: "ef05002138b502dd820f6e93341c21a97c4c2a6b011e78fce602ab86d047b994",
        metadata: "2fd438862ed6d053f293cd31d9403a639a15c50be6edc58aae76c5d707b0c428",
        gameplay: "168597582a9478b925054b063dcd6aff5b5466b67b65ec2864c81c766857b452",
    },
    Pin {
        card: "riftbound:convergent-mutation",
        profile: Profile::ConvergentMutation,
        revision: "b7897060c7fb6177405f69b4f6ea35c1cd905d423fa9400967b46c76517c4fc7",
        source: "f3aaf318252049c21671cfdddee2c41c29c2bc507fe3d85160a3fad5659f7740",
        program: "aa83ac59706e87a496c7a5fd1c1f8b09902804424ca1051b1d62c3c433b9e619",
        metadata: "bc843230270f4c0c8f110b8f539b1f91098ecae47f3ad5b17bc0570a1b011127",
        gameplay: "75a89514ad041e267dd04ef0d0520b96a12492dbc3403893b980d89989d6b22d",
    },
    Pin {
        card: "riftbound:last-breath",
        profile: Profile::LastBreath,
        revision: "a32b0faeb10b178612653c4e8bc3fa7818d8899e782eefe90503d97ff6967f33",
        source: "0f98290289cd262d2381a49cf4ed36801f2de752eedfd76baa932d4bcc1e9804",
        program: "da98f3f305851bad7c3409ec96843adc671016e3c8e8030371435698e41daa12",
        metadata: "48ecd71a96e1aa1e0549312be002fbe6cbf356f4b39961a813545664737b82a4",
        gameplay: "72b3e9829aa867718769f32fc71862eadf5d262b3d9d006563095bf16513cf43",
    },
    Pin {
        card: "riftbound:deathgrip",
        profile: Profile::Deathgrip,
        revision: "7eb429ede16f92462b72bfc4a9fb94bbfc607d4ff82162fbfa24ad29f6424d97",
        source: "5982357a8f9d01671e8ae7e2fc15ab3d3c6cb4d9f3a763b99d3a2ebe567582e2",
        program: "199d790c46fe89750935107609d815c072f6a5407b89d594237dac73f1a789a0",
        metadata: "f4469258113f2b6d7748265f766456320251acf658e169397f56b63d5dbe96df",
        gameplay: "b1d74f6e8979e6ba47b6755f47e9f44b30b4bf7752a91adbf3721b1a43e84478",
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

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    let (play, timing, body) = declaration(profile);
    install_hand_resolution(card, &slot.slot, timing, play, body)?;
    Ok(true)
}

fn declaration(profile: Profile) -> (PlaySpec, TimingOverride, Vec<Instruction>) {
    let friendly = || FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    };
    let enemy = || FilterExpr::Not {
        filter: Box::new(friendly()),
    };
    let roles = match profile {
        Profile::DefiantDance => [board_unit(), board_unit()],
        Profile::ConvergentMutation | Profile::Deathgrip => [
            all_filter(vec![board_unit(), friendly()]),
            all_filter(vec![board_unit(), friendly()]),
        ],
        Profile::StarCrossed => [
            all_filter(vec![board_unit(), friendly()]),
            all_filter(vec![board_unit(), enemy()]),
        ],
        Profile::LastBreath => [
            all_filter(vec![board_unit(), friendly()]),
            all_filter(vec![unit(), zone("battlefield"), enemy()]),
        ],
    };
    let targets = [FIRST, SECOND]
        .into_iter()
        .zip(roles.iter())
        .map(|(bind, filter)| TargetSpec {
            bind: bind.into(),
            count: [1, 1],
            item_filter: filter.clone(),
            group_constraint: None,
        })
        .collect();
    let timing = TimingOverride::Named {
        timing: if matches!(profile, Profile::LastBreath) {
            "action".into()
        } else {
            "reaction".into()
        },
    };
    (
        PlaySpec {
            targets,
            ordered_pair: Some(OrderedTargetPair {
                first: FIRST.into(),
                second: SECOND.into(),
                distinct_locations: false,
                same_controller: false,
                same_location: false,
            }),
            ..PlaySpec::default()
        },
        timing,
        resolution(profile, &roles),
    )
}

fn resolution(profile: Profile, roles: &[FilterExpr; 2]) -> Vec<Instruction> {
    let first = || valid(FIRST, roles[0].clone());
    let second = || valid(SECOND, roles[1].clone());
    let both = || BoolExpr::All {
        conditions: vec![first(), second()],
    };
    match profile {
        Profile::DefiantDance => vec![
            when(first(), vec![add_might(FIRST, constant(2))]),
            when(second(), vec![add_might(SECOND, constant(-2))]),
        ],
        Profile::StarCrossed => vec![branch(
            first(),
            vec![branch(
                second(),
                vec![return_to_owner(EntitySetExpr::Entities {
                    entities: vec![target(FIRST), target(SECOND)],
                })],
                vec![return_to_owner(targets(FIRST))],
            )],
            vec![when(second(), vec![return_to_owner(targets(SECOND))])],
        )],
        Profile::ConvergentMutation => {
            let increase = IntExpr::Subtract {
                left: Box::new(nonnegative_might(SECOND)),
                right: Box::new(might(FIRST)),
            };
            vec![when(
                both(),
                vec![
                    bind_might(increase),
                    when(positive(), vec![add_might(FIRST, saved_might())]),
                ],
            )]
        }
        Profile::LastBreath => vec![
            when(
                first(),
                vec![emit(Intent::SetOrientation {
                    target: target(FIRST),
                    orientation: Orientation::Ready,
                })],
            ),
            when(
                both(),
                vec![
                    bind_might(nonnegative_might(FIRST)),
                    when(
                        positive(),
                        vec![emit(Intent::DealDamage {
                            target: DamageTarget::Entity {
                                entity: target(SECOND),
                            },
                            amount: saved_might(),
                            // The named Unit is the damage source. The domain
                            // host applies named Unit credit and prevention.
                            source: Some(target(FIRST)),
                        })],
                    ),
                ],
            ),
        ],
        Profile::Deathgrip => vec![
            when(
                first(),
                vec![
                    bind_might(nonnegative_might(FIRST)),
                    Instruction::Bind {
                        bind: RECIPIENT_VALID.into(),
                        value: Operand::Bool { value: second() },
                    },
                    Instruction::EmitIntent {
                        intent: Box::new(Intent::Destroy {
                            cards: targets(FIRST),
                        }),
                        bind: Some(KILL.into()),
                    },
                    when(
                        BoolExpr::All {
                            conditions: vec![
                                BoolExpr::Compare {
                                    comparison: Comparison::Equal {},
                                    left: IntExpr::OutcomeActualCount {
                                        outcome: KILL.into(),
                                    },
                                    right: constant(1),
                                },
                                BoolExpr::Register {
                                    name: RECIPIENT_VALID.into(),
                                },
                                positive(),
                                // The recipient was fixed before the Kill
                                // window. Now only require its same live Unit.
                                valid(SECOND, board_unit()),
                            ],
                        },
                        vec![add_might(SECOND, saved_might())],
                    ),
                ],
            ),
            emit(Intent::Draw {
                player: PlayerExpr::Actor {},
                count: constant(1),
            }),
        ],
    }
}

fn valid(role: &str, filter: FilterExpr) -> BoolExpr {
    BoolExpr::All {
        conditions: vec![
            BoolExpr::Compare {
                comparison: Comparison::Equal {},
                left: IntExpr::Count {
                    entities: targets(role),
                },
                right: constant(1),
            },
            BoolExpr::Matches {
                entity: target(role),
                filter: Box::new(filter),
            },
        ],
    }
}

fn add_might(role: &str, amount: IntExpr) -> Instruction {
    emit(Intent::AddModifier {
        target: target(role),
        layer: "add_might".into(),
        modifier: Box::new(Modifier::Stat {
            stat: MIGHT.into(),
            operation: StatOperation::Add {},
            amount,
        }),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn return_to_owner(cards: EntitySetExpr) -> Instruction {
    emit(Intent::ReturnToOwner {
        cards,
        zone: "hand".into(),
    })
}

fn nonnegative_might(role: &str) -> IntExpr {
    IntExpr::Max {
        left: Box::new(constant(0)),
        right: Box::new(might(role)),
    }
}

fn might(role: &str) -> IntExpr {
    IntExpr::DerivedStat {
        entity: target(role),
        stat: MIGHT.into(),
    }
}

fn bind_might(value: IntExpr) -> Instruction {
    Instruction::Bind {
        bind: MIGHT.into(),
        value: Operand::Int { value },
    }
}

fn saved_might() -> IntExpr {
    IntExpr::Register { name: MIGHT.into() }
}

fn positive() -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Greater {},
        left: saved_might(),
        right: constant(0),
    }
}

fn targets(bind: &str) -> EntitySetExpr {
    EntitySetExpr::Target { bind: bind.into() }
}

fn target(bind: &str) -> EntityExpr {
    EntityExpr::Target { bind: bind.into() }
}

fn board_unit() -> FilterExpr {
    all_filter(vec![
        unit(),
        FilterExpr::AnyOf {
            filters: vec![zone("base"), zone("battlefield")],
        },
    ])
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn all_filter(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn when(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    branch(condition, then, Vec::new())
}

fn branch(condition: BoolExpr, then: Vec<Instruction>, otherwise: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn all_profiles_declare_two_singular_roles_in_order() {
        for profile in [
            Profile::DefiantDance,
            Profile::StarCrossed,
            Profile::ConvergentMutation,
            Profile::LastBreath,
            Profile::Deathgrip,
        ] {
            let (play, _, _) = declaration(profile);
            let pair = play.ordered_pair.unwrap();
            assert_eq!(pair.first, FIRST);
            assert_eq!(pair.second, SECOND);
            assert_eq!(play.targets[0].bind, FIRST);
            assert_eq!(play.targets[1].bind, SECOND);
            assert_eq!(play.targets[0].count, [1, 1]);
            assert_eq!(play.targets[1].count, [1, 1]);
        }
    }

    #[test]
    fn star_crossed_uses_one_ordered_return_even_if_a_role_fizzles() {
        let (_, _, body) = declaration(Profile::StarCrossed);
        let branch = serde_json::to_value(&body[0]).unwrap();
        let second = &branch["then"][0];
        let paired = &second["then"][0]["intent"]["cards"];
        assert_eq!(paired["entities"][0]["bind"], FIRST);
        assert_eq!(paired["entities"][1]["bind"], SECOND);
        assert_eq!(second["else"][0]["intent"]["cards"]["bind"], FIRST);
        assert_eq!(
            branch["else"][0]["then"][0]["intent"]["cards"]["bind"],
            SECOND
        );
    }

    #[test]
    fn mutation_preserves_negative_initial_might_but_clamps_reference() {
        let (_, _, body) = declaration(Profile::ConvergentMutation);
        let branch = serde_json::to_value(&body[0]).unwrap();
        let amount = &branch["then"][0]["value"]["value"];
        assert_eq!(amount["kind"], "subtract");
        assert_eq!(amount["left"]["kind"], "max");
        assert_eq!(amount["left"]["left"]["value"], 0);
        assert_eq!(amount["left"]["right"]["entity"]["bind"], SECOND);
        assert_eq!(amount["right"]["entity"]["bind"], FIRST);
    }

    #[test]
    fn last_breath_readies_independently_and_deathgrip_draws_independently() {
        let (_, _, breath) = declaration(Profile::LastBreath);
        let breath = serde_json::to_value(breath).unwrap();
        assert_eq!(breath[0]["then"][0]["intent"]["kind"], "set_orientation");
        let damage = &breath[1]["then"][1]["then"][0]["intent"];
        assert_eq!(damage["source"]["bind"], FIRST);
        assert_eq!(damage["target"]["entity"]["bind"], SECOND);

        let (_, _, grip) = declaration(Profile::Deathgrip);
        let grip = serde_json::to_value(grip).unwrap();
        let kill = &grip[0]["then"];
        assert_eq!(kill[0]["value"]["value"]["kind"], "max");
        assert_eq!(kill[2]["intent"]["kind"], "destroy");
        assert_eq!(kill[3]["condition"]["conditions"][0]["right"]["value"], 1);
        assert_eq!(
            kill[3]["then"][0]["intent"]["modifier"]["amount"]["name"],
            MIGHT
        );
        assert_eq!(
            grip[1]["intent"],
            json!({
                "kind":"draw",
                "player":{"kind":"actor"},
                "count":{"kind":"constant","value":1},
            })
        );
    }
}
