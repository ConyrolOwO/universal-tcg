//! Frozen V136 counters with validated original chain item declarations.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        ChainEntryKind, ChainPrintedLimit, ChainPrintedRead, ChainTarget, ChainTargetObjects,
        GrantDuration, Modifier, PlaySpec, StatOperation, TargetSpec, TimingOverride,
    },
    expr::{BoolExpr, Comparison, EntityExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{ChainItemExpr, Instruction, Intent},
};

use super::{LegacySlot, Unsupported, predict::lower_predict, spells::install_hand_resolution};

const TARGET: &str = "unit";
const ITEM: &str = "counter_item";
const VALID: &str = "counter_item_valid";
const CONTROLLED: &str = "counter_item_controlled";
const ENERGY: &str = "counter_item_energy";
const MECHANISM: &str = "spell.declared_counter";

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
        card: "riftbound:abandon",
        revision: "ff0afc4bd841da65e7af67bc27d22bf3acacb8092f9aa2bcafa5fd822c418078",
        source: "73e0f907908a3e9fe6a482ca003ff43b12497a392dd641023755c015220a2dfd",
        program: "7215fc979d22a1792e601e7b852e5192ff577b9116a5fa3a72bd9d06cf1f4003",
        metadata: "01b9e284fb6771b03897ae15b4673ff2874d69ba3883b0d090ef6ce11bbe7a70",
        gameplay: "ef697e4295e0c70bd8ef7bd34c079f320caf6be39e7bf312ecfeb2ca4ecac2a1",
    },
    Pin {
        card: "riftbound:crumbling-sands",
        revision: "99d2687d378b1fe61b6ec0f000bd0ba328a19abf4942d7478d91dc589c298e80",
        source: "ae8109349b2094822161fc9f3e56884b658f23d6d9d28c95392964711d330ea1",
        program: "dd6b6a4a08a6e428a807020126a7709eb6f63104fa563b9446f3200a3ebaf097",
        metadata: "03470a8e1dfba12b2dbf55e1cb69285d1ce7449468e723e9cb718e5c31a8c70f",
        gameplay: "1ff2bceca3afafa21d4d4d26aa96be7a722f7b0c1cd3de8233759cdb108147de",
    },
    Pin {
        card: "riftbound:defy",
        revision: "cf27428ed6af1efb3dd6819afef411fe2fdc642d1f2aaddc9c0bef995311d810",
        source: "97d9aed823efce1e9e3a387b1eacfca371f15eec668553a44545b8c7bc3fd2a5",
        program: "db746b46af785a28e14720b73bd15af3e7da2f40a0f0f36e84ed9c2c1ad7caf4",
        metadata: "50a971f4cd35d6a7c3989424af2137ead5ab869acb11c7dfce60a7c6c8976c2e",
        gameplay: "1ff2bceca3afafa21d4d4d26aa96be7a722f7b0c1cd3de8233759cdb108147de",
    },
    Pin {
        card: "riftbound:hush",
        revision: "9ff7b1059033767ae93f58c6302a72de64c8603c76414e08934af0973670e123",
        source: "644b45fc95f9981ff08cffef469c56ca2cd139dfab050a9c98f43140355de9cf",
        program: "db746b46af785a28e14720b73bd15af3e7da2f40a0f0f36e84ed9c2c1ad7caf4",
        metadata: "734000417d5ca7fcff4c4e2e2594c9c48451922622287b7ccb29ee47d4ebe988",
        gameplay: "ed9211606b793a834b084edc0d53aef86a256d2372e8697a8d65a0bd03b417f0",
    },
    Pin {
        card: "riftbound:wind-wall",
        revision: "5ac3297577fe30d0d328c614f2071a5ba0b3406923b32d874d053373323c07d8",
        source: "9dff37e727b49cba59b9605ddc3a21ce2717036ba61e6a16b62bd00754658b70",
        program: "db746b46af785a28e14720b73bd15af3e7da2f40a0f0f36e84ed9c2c1ad7caf4",
        metadata: "9c1b9a8928012477a1b439c0dec6cbdb44a2c8022ff797d4e6c00dc5e074ac88",
        gameplay: "1e4ea67a991095d5579edf25ae1697937cacc039ab480fecd99768414edea26f",
    },
    Pin {
        card: "riftbound:not-so-fast",
        revision: "d86082ff6040b43df847fe20fdc31fa6ebefcb1ed18f1e049bee7728d2d4cb2c",
        source: "6c142f0ed438eebdcc12fde87358a79430136f68045a487b289ca68768563d5e",
        program: "5a0a4ccc1913505c411e31b115127aa07c9f08c7cea1760933fd4d49c6a29e43",
        metadata: "56ce198877d49b77f5dc7d5d5b1c4a5a6c436b4e39a03f6d1c365409928b3357",
        gameplay: "b679379a6ec23ebd001e591c26eec3b956bc0e4ce824d2d7c8464e602e936281",
    },
    Pin {
        card: "riftbound:repulse",
        revision: "529200ee36b60ba119843e3cbbeb7bc4c77e943ca97c3b6486bacc9bbb2d78a8",
        source: "e67cbe8d79bebae46469189c166fb25fb21686b3a4983f2d82308eaff7c4aa9c",
        program: "7b652c1b509488ddb7f0df13c1fdac2d36f7a17c94b61a978ce5a184ead26273",
        metadata: "d91a8020c7152d4ce17152d1aabc1e4074db207fa25ed0d620ba9fb72ef91539",
        gameplay: "1c13e1df2c1edcfa9c59fae1c34f61bcfef6c568ee41bb741f1af281918e22aa",
    },
    Pin {
        card: "riftbound:riposte",
        revision: "9bfd4077f8a63e263fae7829446ceabb09d926b60022e0e6af108c9a4febfaf1",
        source: "942ece83fae1c4f9a6788c49a0c5211944ab268a098ef525ac50616742c40da0",
        program: "cc4d583f8794ed141beb5db68a6033dd668192e8719d1df575fd0df69dd5de82",
        metadata: "778d0f90626b6dae58385c8a63dc3559968ab5dae47a455095e6d19a2c9634fa",
        gameplay: "ae688fd9f91badc0921451b9e920fe71732d71edf551d410b9599ab9649c5b8e",
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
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
            "the complete frozen declaration or gameplay changed",
        ));
    }

    let not_so_fast = slot.card_id == "riftbound:not-so-fast";
    let repulse = slot.card_id == "riftbound:repulse";
    let riposte = slot.card_id == "riftbound:riposte";
    let crumbling = slot.card_id == "riftbound:crumbling-sands";
    let abandon = slot.card_id == "riftbound:abandon";
    let opposing = not_so_fast || repulse;
    let unit_filter = friendly_unit(repulse);
    let printed_limits = match slot.card_id.as_str() {
        "riftbound:defy" => vec![limit("energy", 0, 4), limit("power", 0, 1)],
        "riftbound:hush" => vec![limit("power", 2, u16::MAX)],
        _ => vec![],
    };
    let objects = opposing.then(|| ChainTargetObjects {
        filter: all(vec![
            board(),
            friendly(),
            if repulse {
                kind("unit")
            } else {
                FilterExpr::AnyOf {
                    filters: vec![kind("unit"), kind("gear")],
                }
            },
        ]),
        minimum: 1,
        maximum: if repulse { 1 } else { u16::MAX },
        includes_previous_target: repulse,
    });
    let chain_target = ChainTarget {
        bind: ITEM.into(),
        valid: VALID.into(),
        controlled_by_actor: crumbling.then(|| CONTROLLED.into()),
        kinds: if opposing {
            vec![
                ChainEntryKind::Card,
                ChainEntryKind::Activated,
                ChainEntryKind::Triggered,
            ]
        } else {
            vec![ChainEntryKind::Card]
        },
        card_type: Some("spell".into()),
        opponent_only: opposing,
        after_target: (repulse || riposte).then(|| TARGET.into()),
        printed_limits,
        read_printed_stat: riposte.then(|| ChainPrintedRead {
            stat: "energy".into(),
            bind: ENERGY.into(),
        }),
        objects,
    };
    let target_specs = if repulse || riposte {
        vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: unit_filter.clone(),
            group_constraint: None,
        }]
    } else {
        vec![]
    };
    let mut when_valid = vec![emit(Intent::CounterChainItem {
        item: ChainItemExpr::Input { name: ITEM.into() },
        owner_zone: if abandon { "hand" } else { "trash" }.into(),
        control_instead: None,
    })];
    if riposte {
        when_valid.push(riposte_might(unit_filter));
    }
    if crumbling {
        when_valid = vec![when(other_opposing_spell(), when_valid)];
    }
    let mut body = vec![when(BoolExpr::Input { name: VALID.into() }, when_valid)];
    if abandon {
        let args = slot.instructions[1]["args"]
            .as_object()
            .expect("verified independent Predict");
        body.push(lower_predict(args)?);
    }
    install_hand_resolution(
        card,
        &slot.slot,
        TimingOverride::Named {
            timing: "reaction".into(),
        },
        PlaySpec {
            targets: target_specs,
            chain_target: Some(chain_target),
            ..PlaySpec::default()
        },
        body,
    )?;
    Ok(true)
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn limit(stat: &str, minimum: u16, maximum: u16) -> ChainPrintedLimit {
    ChainPrintedLimit {
        stat: stat.into(),
        minimum,
        maximum,
    }
}

fn riposte_might(filter: FilterExpr) -> Instruction {
    let member = "riposte_unit";
    let unit = EntityExpr::Register {
        name: member.into(),
    };
    let amount = IntExpr::Input {
        name: ENERGY.into(),
    };
    Instruction::ForEach {
        entities: crate::ir::expr::EntitySetExpr::Target {
            bind: TARGET.into(),
        },
        bind: member.into(),
        // The printed Energy belongs to the eligible item even when a rule
        // prevented its counter. The original unit can invalidate separately.
        body: vec![when(
            BoolExpr::All {
                conditions: vec![
                    BoolExpr::Matches {
                        entity: unit.clone(),
                        filter: Box::new(filter),
                    },
                    compare(Comparison::Greater {}, amount.clone(), constant(0)),
                ],
            },
            vec![emit(Intent::AddModifier {
                target: unit,
                layer: "add_might".into(),
                modifier: Box::new(Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount,
                }),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            })],
        )],
    }
}

fn other_opposing_spell() -> BoolExpr {
    let opposing = PlayerExpr::Opponent {
        player: Box::new(PlayerExpr::Actor {}),
    };
    compare(
        Comparison::Greater {},
        IntExpr::PlayerMetric {
            player: opposing,
            metric: "turn_finalized_non_token_spells".into(),
        },
        IntExpr::If {
            condition: Box::new(BoolExpr::Input {
                name: CONTROLLED.into(),
            }),
            then: Box::new(constant(0)),
            otherwise: Box::new(constant(1)),
        },
    )
}

fn friendly_unit(field_only: bool) -> FilterExpr {
    all(vec![
        kind("unit"),
        friendly(),
        if field_only {
            zone("battlefield")
        } else {
            board()
        },
    ])
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone("base"), zone("battlefield")],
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

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn compare(comparison: Comparison, left: IntExpr, right: IntExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right,
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn when(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise: vec![],
    }
}
