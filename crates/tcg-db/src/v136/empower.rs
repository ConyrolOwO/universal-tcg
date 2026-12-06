//! Signed V136 Empower activations and their board-local status modifiers.

mod verified_extra;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, GrantDuration, Modifier,
        ObjectCostAction, PlayGrant, PlaySpec, StatOperation, StaticAbility, TargetSpec,
        TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{LegacySlot, Unsupported, tokens::MECH};

const PORO: &str = "riftbound:punching-poro";
const GRAYBACK: &str = "riftbound:escaped-grayback";
const FORMULA: &str = "riftbound:hextech-formula";
const TOME: &str = "riftbound:questionable-tome";
const DISC: &str = "riftbound:hextech-disc";
const TOOLS: &str = "riftbound:tools-of-empire";
const SANDSPINNER: &str = "riftbound:baccai-sandspinner";
const MOTHER: &str = "riftbound:frostcoat-mother";
const ROCKBEAR: &str = "riftbound:grumpy-rockbear";
const EMPOWERED: &str = "empowered";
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
        card: PORO,
        revision: "c00bcd445446b2bc98a195dca21af7557a2f3d42b2f6b0cce55da8fe111a920a",
        source: "e756ec0ed361fc94ff691890915a1bf460e315160fc1469c174ea0975f954db7",
        program: "0fa32670f028ad4427f4b5bf2654634591246b526135d837c05fcef14e05cdf2",
        metadata: "b5c43bed1678ed5a814f356269773f0a0d06e971d9f4902b8092b0d80e3744db",
        gameplay: "c29026f62a6b6c7e0f19a3291d64d589f00c3ff6cb87f9d2d3b3817e484e144e",
    },
    Pin {
        card: GRAYBACK,
        revision: "875f84984655c9b3631c188fbb29513a0f424337408ac801c03878f1eb1c98bc",
        source: "f2188debcecfb2092b9a1ee77421a8992a18371d9f3bacb2254789e8de8deee4",
        program: "921b74c30f62fe3321e4d738f16cca6ce7128b3615e4087c3999049b7651b5f2",
        metadata: "b32208f61b29fd1fb4787a0b3dfb97f39b0f8bb28109e37f4642aafaa8c149b8",
        gameplay: "3f87d1a3b534a2d6108c542ca4516d2fc018cd96c3537df64a16996037c3ecdc",
    },
    Pin {
        card: FORMULA,
        revision: "b69da4fcd46c8f2e6e4a3525212f6d9c15bd4ae7cf17cd3c436e1cd8769b49e9",
        source: "145e9473667d046cc1e65412fdabe19020471f96d294342edc042e77503a785f",
        program: "e83b279c16bd79f88c737df723454ec3d296c6cfbf361c8e3a9264f2c9d761e4",
        metadata: "66656167063a9ee8ab6a21697a1531ab99d086419ab2cefabbf62bfbbc441597",
        gameplay: "4ce86a9a0cbf12465bf597745a5eb5e7a6b32dcf8cf02705caaea7574ad52069",
    },
    Pin {
        card: TOME,
        revision: "f6c0170bd2e768938c28b726c93a1b20e01751d30550a01e9b8f63f899d6a259",
        source: "08f76b6ca6146bf82542ed54f9134ccd8c013ac9feb1fff6667707d5ffe347ae",
        program: "17381b1d4623a07ee4e7ef74948b051f10d06f0e87323addbad0c546ad14cada",
        metadata: "93b15bdcfa51ccc6fe3a1e598daca6eb76393ba0a0d92727a27a2abc2ee1b2e9",
        gameplay: "221b36dc59db013c1c0eed020b600e7a9482e087d3945e7b7eddf1ed67730789",
    },
    Pin {
        card: DISC,
        revision: "7b05eeb2d1277a4540da4ccbb8a3738cf63f562989cd83a558677d0933e1dea3",
        source: "f54eabda6ce914ea5e6887d9142ad49b7b177d54df9526eeba662e59543f64fb",
        program: "fc63396ef164cef7212f88bed5e47c048d3c725f0532a265b4545339ef0d4939",
        metadata: "61ad58c69a8249d8b18307f320993322e4bd519651381f6bbc44a3f1ece42b5b",
        gameplay: "aa1b180fd90fe15d5b20fc11de80fc2971d7286eb535549837c3b8adced5a259",
    },
    Pin {
        card: TOOLS,
        revision: "3c88f0cd084bee7bd8febb1f48d88af78b94005ad4e32f6f255659ac3cbbd4d6",
        source: "71dfed5f9f7e4e41da97ef3e8dc6909678aa542b59d4f6dea0e41e25d76f4c77",
        program: "7f4f4884aa7dc48802a32668da8a1029db678a4d60345a760e20803ede8e7ab9",
        metadata: "4534ae7c82351360fdc23603dab9746c8b686f22f96112626469d0387e6c22de",
        gameplay: "fb9eb6b4904e7ce563258a4c528e20e7ae117ef8d1fce64e89f72f43f7b38ec6",
    },
    Pin {
        card: SANDSPINNER,
        revision: "4828d652928babee91f38f7a56015a2f9e8be01323a892ad372a3f44d4d48ac2",
        source: "d168865efc1fc0dfda983eaef23dcccf70294ca7dd82c9fc95d3f0cf027df937",
        program: "9038cdd9e506a23d7fbe3347e8acc409d3d3e766a274d2eaf656b30f6d962cc4",
        metadata: "600d61c7e0bb9caaaf0dd128e4e1b23690ee7f992a719a4ea5b2cb7ebf931655",
        gameplay: "ae36354274a690cb8b8e5fd47afca79db5a5c5bc0d7d9467190c883cdf7812e5",
    },
    Pin {
        card: MOTHER,
        revision: "3729aa2624f96ab2b4b1a7b189a4cca65cb99413a2fd1c638e73ee1c4a5e07bc",
        source: "00d6035921eaea57e473dd7b5c768e5083af07711381b762f2cac2ef4a784be6",
        program: "1178eee97f17f0c2a1b938cdd501e874d1968790f90374c0bdd66554e2463eb2",
        metadata: "af4e2aa5e4fe51923a62474ca99b78a3237446bf07b4c7ae180cb6fad431355a",
        gameplay: "20d163b83541f790684bb1f34bce3e10dbaa382d1afeae6b2d3abfa3fb1e29d9",
    },
    Pin {
        card: ROCKBEAR,
        revision: "1281b0eb583a656f3693b0991c4bb5fa2ae2bcb3f821fed78c538ee1a66c8b43",
        source: "339b70e8f3edca8394340089f56a74d5f65df4a7ec6e05e1e9c43d325ddaae5f",
        program: "56ac934ceb5f70be7bd028d34d1ff5316d1b1457cf69998b9165f835c65f0ba5",
        metadata: "2ba4d28b982e8f1e8697dc99dd7cfa6d5a5d6b156656e6679465cce7415f3aec",
        gameplay: "640e52ccf1078cd825660f7dd299d2e07f1ef979f8a1b984fb4a8c0fffb71056",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .chain(verified_extra::PINS)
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
            "activation.empower",
            "the printed source, complete registration, or selected gameplay changed",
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
    if slot.card_id == DISC { &[MECH] } else { &[] }
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified(slot, gameplay) {
        Ok(Some(pin)) => match pin.card {
            PORO | GRAYBACK | MOTHER | TOOLS => &["Empowered"],
            SANDSPINNER => &["Empowered", "Deflect", "Assault"],
            ROCKBEAR => &["Empowered", "Deflect", "Shield"],
            FORMULA | TOME | DISC => &[],
            other => verified_extra::mentions(other),
        },
        _ => &[],
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Empower"
        && matches!(verified(slot, gameplay), Ok(Some(pin)) if !matches!(pin.card, FORMULA | TOOLS))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    if pin.card == FORMULA {
        if card.play.is_some() {
            return Err(Unsupported::new(
                "activation.empower",
                "a preceding source slot already declared the play route",
            ));
        }
        card.play = Some(formula_play());
        card.effects.push(formula_activation());
    } else {
        card.effects.push(empower_activation(pin.card));
        if let Some(effect) = gear_followup(pin.card) {
            card.effects.push(effect);
        }
        if let Some(effect) = static_modifier(pin.card) {
            card.static_abilities.push(effect);
        }
        card.static_abilities
            .extend(verified_extra::continuous(pin.card));
        card.effects.extend(verified_extra::trigger(pin.card));
    }
    Ok(true)
}

fn empower_activation(card: &str) -> Effect {
    let (kind, ready, payments) = match card {
        PORO => (
            "unit",
            false,
            vec![object_cost(
                ObjectCostAction::Discard {},
                FilterExpr::InZone {
                    zone: actor_zone("hand"),
                },
            )],
        ),
        GRAYBACK => (
            "unit",
            false,
            vec![object_cost(
                ObjectCostAction::Destroy {},
                FilterExpr::All {
                    filters: vec![board(), card_type("unit"), controlled_by_actor()],
                },
            )],
        ),
        SANDSPINNER => (
            "unit",
            false,
            vec![energy(IntExpr::If {
                condition: Box::new(compare(
                    Comparison::LessOrEqual {},
                    controlled_runes(),
                    constant(4),
                )),
                then: Box::new(constant(2)),
                otherwise: Box::new(constant(5)),
            })],
        ),
        MOTHER | ROCKBEAR => (
            "unit",
            false,
            vec![energy(IntExpr::Max {
                left: Box::new(constant(0)),
                right: Box::new(IntExpr::Subtract {
                    left: Box::new(constant(12)),
                    right: Box::new(controlled_runes()),
                }),
            })],
        ),
        TOOLS => ("gear", false, vec![energy(constant(2))]),
        DISC | TOME => ("gear", true, vec![exhaust_cost()]),
        _ => (
            "unit",
            false,
            verified_extra::payments(card).expect("verified source for an Empower activation"),
        ),
    };
    empower_source(kind, ready, payments, card == GRAYBACK)
}

pub(super) fn gear_empower(payments: Vec<Cost>) -> Effect {
    empower_source("gear", false, payments, false)
}

fn empower_source(
    kind: &'static str,
    ready: bool,
    payments: Vec<Cost>,
    allow_consumed: bool,
) -> Effect {
    activate(
        "rules-0",
        BoardSource {
            kind,
            ready,
            status: Some(empowered(false)),
            allow_consumed,
        },
        payments,
        None,
        emit(Intent::AddCounters {
            targets: EntitySetExpr::Matching {
                filter: Box::new(FilterExpr::All {
                    filters: vec![source(), board(), card_type(kind)],
                }),
            },
            counter: EMPOWERED.into(),
            amount: constant(1),
        }),
    )
}

fn formula_play() -> PlaySpec {
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: main_timing(),
            cost_override: CostOverride::Base {},
            condition: Some(self_matches(FilterExpr::InZone {
                zone: actor_zone("hand"),
            })),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        entry_orientation: Some(Orientation::Exhausted),
        ..PlaySpec::default()
    }
}

fn formula_activation() -> Effect {
    activate(
        "rules-0",
        BoardSource {
            kind: "gear",
            ready: true,
            status: None,
            allow_consumed: false,
        },
        vec![exhaust_cost()],
        Some(FilterExpr::All {
            filters: vec![
                board(),
                card_type("gear"),
                FilterExpr::Not {
                    filter: Box::new(source()),
                },
            ],
        }),
        emit(Intent::AddCounters {
            targets: declared_targets(),
            counter: EMPOWERED.into(),
            amount: constant(1),
        }),
    )
}

fn gear_followup(card: &str) -> Option<Effect> {
    let (status, payments, target, intent) = match card {
        TOME | DISC => {
            let intent = if card == TOME {
                Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: constant(1),
                }
            } else {
                Intent::PlayUnitTokens {
                    player: PlayerExpr::Actor {},
                    token_card: MECH.into(),
                    count: constant(1),
                    destination: TokenDestination::Fixed {
                        zone: actor_zone("base"),
                    },
                    ready: false,
                }
            };
            (
                Some(empowered(true)),
                // Resource payment precedes Disempower and the source exhaustion.
                vec![
                    energy(constant(1)),
                    object_cost(
                        ObjectCostAction::RemoveCounter {
                            counter: EMPOWERED.into(),
                            amount: constant(1),
                        },
                        source(),
                    ),
                    exhaust_cost(),
                ],
                None,
                intent,
            )
        }
        TOOLS => (
            None,
            vec![exhaust_cost()],
            Some(FilterExpr::All {
                filters: vec![board(), card_type("unit")],
            }),
            Intent::AddGroupModifier {
                targets: declared_targets(),
                layer: "add_might".into(),
                modifier: Box::new(might(IntExpr::If {
                    condition: Box::new(BoolExpr::All {
                        conditions: vec![
                            self_matches(FilterExpr::All {
                                filters: vec![board(), card_type("gear")],
                            }),
                            empowered(true),
                        ],
                    }),
                    then: Box::new(constant(4)),
                    otherwise: Box::new(constant(2)),
                })),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            },
        ),
        _ => return None,
    };
    Some(activate(
        "rules-1",
        BoardSource {
            kind: "gear",
            ready: true,
            status,
            allow_consumed: false,
        },
        payments,
        target,
        emit(intent),
    ))
}

fn static_modifier(card: &str) -> Option<StaticAbility> {
    let (layer, modifiers) = match card {
        PORO => ("add_might", vec![might(constant(1))]),
        GRAYBACK => ("add_might", vec![might(constant(2))]),
        MOTHER => ("add_might", vec![might(constant(3))]),
        SANDSPINNER => (
            "keywords",
            vec![keyword("Deflect", 1), keyword("Assault", 2)],
        ),
        ROCKBEAR => (
            "keywords",
            vec![keyword("Deflect", 1), keyword("Shield", 3)],
        ),
        _ => return None,
    };
    Some(StaticAbility {
        id: "rules-empowered".into(),
        active_zones: board_zones(),
        filter: source(),
        condition: Some(empowered(true)),
        layer: layer.into(),
        modifiers,
    })
}

struct BoardSource {
    kind: &'static str,
    ready: bool,
    status: Option<BoolExpr>,
    allow_consumed: bool,
}

fn activate(
    id: &str,
    source_spec: BoardSource,
    payments: Vec<Cost>,
    target: Option<FilterExpr>,
    body: Instruction,
) -> Effect {
    let mut source_filters = vec![
        FilterExpr::AnyOf {
            filters: vec![
                FilterExpr::InZone {
                    zone: actor_zone("base"),
                },
                zone_kind("battlefield"),
            ],
        },
        card_type(source_spec.kind),
        controlled_by_actor(),
    ];
    if source_spec.ready {
        source_filters.push(ready_orientation());
    }
    let mut conditions = vec![self_matches(FilterExpr::All {
        filters: source_filters,
    })];
    conditions.extend(source_spec.status);
    Effect::Activated {
        id: id.into(),
        active_zones: board_zones(),
        timing: main_timing(),
        allow_consumed_source: source_spec.allow_consumed,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage { payments }],
        },
        targets: target
            .into_iter()
            .map(|item_filter| TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter,
                group_constraint: None,
            })
            .collect(),
        condition: Some(BoolExpr::All { conditions }),
        usage_limit: None,
        body: vec![body],
    }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn object_cost(action: ObjectCostAction, candidates: FilterExpr) -> Cost {
    Cost::Object {
        action,
        candidates,
        count: [1, 1],
        bind: None,
    }
}

fn exhaust_cost() -> Cost {
    object_cost(
        ObjectCostAction::Exhaust {},
        FilterExpr::All {
            filters: vec![source(), ready_orientation()],
        },
    )
}

fn controlled_runes() -> IntExpr {
    IntExpr::Count {
        entities: EntitySetExpr::Matching {
            filter: Box::new(FilterExpr::All {
                filters: vec![zone_kind("runes"), card_type("rune"), controlled_by_actor()],
            }),
        },
    }
}

fn empowered(present: bool) -> BoolExpr {
    let counter = IntExpr::Counter {
        entity: EntityExpr::SelfEntity {},
        counter: EMPOWERED.into(),
    };
    if present {
        compare(Comparison::GreaterOrEqual {}, counter, constant(1))
    } else {
        compare(Comparison::Equal {}, counter, constant(0))
    }
}

fn self_matches(filter: FilterExpr) -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(filter),
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn main_timing() -> TimingOverride {
    TimingOverride::Named {
        timing: "own_main_priority".into(),
    }
}

fn ready_orientation() -> FilterExpr {
    FilterExpr::Orientation {
        orientation: Orientation::Ready,
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone_kind("base"), zone_kind("battlefield")],
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn card_type(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn controlled_by_actor() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn declared_targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn energy(amount: IntExpr) -> Cost {
    Cost::Resource {
        payer: None,
        resource: "energy".into(),
        amount,
    }
}

fn might(amount: IntExpr) -> Modifier {
    Modifier::Stat {
        stat: "might".into(),
        operation: StatOperation::Add {},
        amount,
    }
}

fn keyword(keyword: &str, argument: i32) -> Modifier {
    Modifier::AddKeyword {
        keyword: keyword.into(),
        argument: Some(constant(argument)),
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

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_status_is_resolved_after_ordinary_announcement_costs() {
        let poro = serde_json::to_value(empower_activation(PORO)).unwrap();
        let grayback = serde_json::to_value(empower_activation(GRAYBACK)).unwrap();
        let disc = serde_json::to_value(empower_activation(DISC)).unwrap();
        for effect in [&poro, &grayback, &disc] {
            assert_eq!(effect["timing"]["timing"], "own_main_priority");
            assert_eq!(
                effect["condition"]["conditions"][1]["comparison"]["kind"],
                "equal"
            );
            assert_eq!(effect["body"][0]["intent"]["kind"], "add_counters");
            assert_eq!(effect["body"][0]["intent"]["counter"], EMPOWERED);
        }
        assert_eq!(
            poro["cost"]["stages"][0]["payments"][0]["action"]["kind"],
            "discard"
        );
        assert_eq!(
            grayback["cost"]["stages"][0]["payments"][0]["action"]["kind"],
            "destroy"
        );
        assert_eq!(grayback["allow_consumed_source"], true);
        assert_eq!(
            disc["condition"]["conditions"][0]["filter"]["filters"][3]["orientation"],
            "ready"
        );
    }

    #[test]
    fn disempower_and_exhaust_are_paid_before_gear_followup_resolves() {
        for (card, expected) in [(DISC, "play_unit_tokens"), (TOME, "draw")] {
            let effect = serde_json::to_value(gear_followup(card).unwrap()).unwrap();
            let costs = effect["cost"]["stages"][0]["payments"].as_array().unwrap();
            assert_eq!(costs.len(), 3);
            assert_eq!(costs[0]["resource"], "energy");
            assert_eq!(costs[1]["action"]["kind"], "remove_counter");
            assert_eq!(costs[1]["action"]["counter"], EMPOWERED);
            assert_eq!(costs[2]["action"]["kind"], "exhaust");
            assert_eq!(effect["body"][0]["intent"]["kind"], expected);
        }
        let tools = serde_json::to_value(gear_followup(TOOLS).unwrap()).unwrap();
        let amount = &tools["body"][0]["intent"]["modifier"]["amount"];
        assert_eq!(amount["condition"]["kind"], "all");
        assert_eq!(amount["then"]["value"], 4);
        assert_eq!(amount["else"]["value"], 2);
    }

    #[test]
    fn formula_cost_and_target_do_not_require_empowered_or_friendly_gear() {
        let play = serde_json::to_value(formula_play()).unwrap();
        assert_eq!(play["entry_orientation"], "exhausted");
        assert_eq!(play["default"]["cost_override"]["kind"], "base");
        let effect = serde_json::to_value(formula_activation()).unwrap();
        let filters = effect["targets"][0]["item_filter"]["filters"]
            .as_array()
            .unwrap();
        assert_eq!(filters.len(), 3);
        assert_eq!(filters[1]["card_type"], "gear");
        assert_eq!(filters[2]["filter"]["entity"]["kind"], "self");
    }
}
