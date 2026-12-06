//! Frozen V136 Gear continuous effects and committed draw, score and exit observers.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostStage, Effect, EventFilter, GrantDuration, Modifier,
        ObjectCostAction, StatOperation, StaticAbility, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{LegacySlot, Unsupported, empower, temporary_tokens};

const FRIGID: &str = "riftbound:frigid-jewel";
const MONUMENT: &str = "riftbound:petricite-monument";
const RAGE: &str = "riftbound:rage-amplifier";
const MAP: &str = "riftbound:sumpworks-map";
const TROVE: &str = "riftbound:treasure-trove";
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
        card: "riftbound:frigid-jewel",
        revision: "20767cab6fd2203b10ee5a18c1ad20e9ccc40e7df785937b0efa51e96d58550a",
        source: "ac6fa619cdbdd6a5dde125fffe987adc2b9edb6dae362dfc5d21cda454d033af",
        program: "2ffb68793e0065be64be20492784b510a1b924cd521dd610fb6266504be15e24",
        metadata: "8f438247321836808fade7204b6a42e9f6c9a052cc5becf1da1ac7ab42ae2c25",
        gameplay: "4ce86a9a0cbf12465bf597745a5eb5e7a6b32dcf8cf02705caaea7574ad52069",
    },
    Pin {
        card: "riftbound:petricite-monument",
        revision: "1cd7ea9a28371f22ca6bfc62ac8ea93e0d352132e521eac714870594833c69df",
        source: "f44068a27c3bb87c9660b24cd5d9f11c1423c7d271b75d08556875b4adbac5be",
        program: "9548f2fdabaeb796b392a529199f87594a3f59345b9e4de9588b55d514715d8e",
        metadata: "d97b420e52a9bef6eaab632d59677ac724ec409eab067c07e3a2d899b9d009ef",
        gameplay: "a3d7027bc1a35e0c9c235b4e2729d4914557a8d4b10913411d1d1efebddaed76",
    },
    Pin {
        card: "riftbound:rage-amplifier",
        revision: "cb6e48e31548693fd4b909932fba414049155c461e48259e996e2b38a4ec0fe7",
        source: "3276445b5a5b2253aae01976a18541777fc46d741d409df34abbfdf5a9c36135",
        program: "e73e03479a7e5186fdaf5e57394708cb7736f6f81ca4bb4d0c71832873cf77e8",
        metadata: "3b23b76abfcdad0936194768d38c403180427e1e91a00b086cffb714d532e0d6",
        gameplay: "0a5dfa05fe2bfa3bf67cac8066067a942c12f42895742ef2a5f5a853277770a8",
    },
    Pin {
        card: "riftbound:sumpworks-map",
        revision: "4f6d0290a51b68581b3a21675ba8324ff2605405d1d92a1769479ca646841272",
        source: "b2cb6b26546df116cb7ee3bcec5959ae6071f2717048d8fd3aedb13fdd818d00",
        program: "a1f0f881f537fde5da5b1cfccb9bf9f38c630998411e707e69837273aaee217c",
        metadata: "9a2881354a93a1bd0b7611c7bd775a021f4760f0b0b003e29d03addca4938f0c",
        gameplay: "48c88cae9da327b9f203fb666b7bbae8f83b92baac8f228a8b71f2b5040183ba",
    },
    Pin {
        card: "riftbound:treasure-trove",
        revision: "0747f4fe3cd42e8830d79ac8c5cf0b64d0d670a3a8c56ae8ff86121e7088716a",
        source: "57c1c8889218647635d171fb611f6d9e2514cf125e6f85d9402eacf5dcbe663f",
        program: "2ab80a9fc2a308b05999f547f82f8b7b9a9efb681668c4f8f85d77d047d0d976",
        metadata: "c71d8fbe918fdae023891a0a0b7d0e7d635c55d901743c7ba3c905ba21546be0",
        gameplay: "9e11fbfb05db25d54055a016c94d15b040ce1a7e329db80ca35008138197b6cd",
    },
];

fn profile(slot: &LegacySlot) -> Option<&'static Pin> {
    PINS.iter()
        .find(|pin| slot.slot == "rules" && slot.card_id == pin.card)
}

fn verified(slot: &LegacySlot, gameplay: &Value, pin: &Pin) -> bool {
    slot.status == "executable"
        && slot.revision_id == pin.revision
        && slot.program_sha256.as_deref() == Some(pin.program)
        && digest(slot.source_text.as_bytes()) == pin.source
        && json_digest(&slot.instructions, pin.program)
        && json_digest(&slot.metadata, pin.metadata)
        && json_digest(gameplay, pin.gameplay)
}

fn json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| digest(&bytes) == expected)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match profile(slot)
        .filter(|pin| verified(slot, gameplay, pin))
        .map(|pin| pin.card)
    {
        Some(MONUMENT) => &["Deflect"],
        Some(RAGE) => &["Empowered"],
        _ => &[],
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    profile(slot).is_some_and(|pin| {
        verified(slot, gameplay, pin)
            && matches!(
                (pin.card, name),
                (RAGE, "Empower") | (MONUMENT | MAP, "Temporary")
            )
    })
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = profile(slot) else {
        return Ok(false);
    };
    if !verified(slot, gameplay, pin) {
        return Err(Unsupported::new(
            "ability.reviewed_gear_receipts",
            "the signed Gear text, complete effect or gameplay changed",
        ));
    }
    match pin.card {
        FRIGID => card.effects.push(frigid()),
        MONUMENT => {
            card.effects
                .push(temporary_tokens::gear_expiration("rules-temporary"));
            card.static_abilities.push(aura(
                "keywords",
                Modifier::AddKeyword {
                    keyword: "Deflect".into(),
                    argument: Some(integer(1)),
                },
            ));
        }
        RAGE => {
            card.effects.push(empower::gear_empower(vec![
                resource("energy", 6),
                resource("power_fury", 1),
            ]));
            card.static_abilities.push(aura(
                "add_might",
                might(IntExpr::If {
                    condition: Box::new(empowered()),
                    then: Box::new(integer(2)),
                    otherwise: Box::new(integer(1)),
                }),
            ));
        }
        MAP => {
            card.effects
                .push(temporary_tokens::gear_expiration("rules-temporary"));
            card.effects.push(trigger(
                "rules-opponent-score",
                EventFilter {
                    player: Some(PlayerExpr::Opponent {
                        player: Box::new(PlayerExpr::Actor {}),
                    }),
                    ..event("battlefield_score")
                },
                TriggerCapture::Current,
                Vec::new(),
                vec![draw()],
            ));
        }
        TROVE => {
            card.effects.push(trigger(
                "rules-leaves-board",
                EventFilter {
                    subject: Some(FilterExpr::Entity {
                        entity: source_entity(),
                    }),
                    ..event("board_departure")
                },
                TriggerCapture::SourceLastKnown,
                Vec::new(),
                vec![
                    draw(),
                    emit(Intent::MovePrefix {
                        player: PlayerExpr::Actor {},
                        from: actor_zone("rune_deck"),
                        to: actor_zone("runes"),
                        count: integer(1),
                        orientation: Orientation::Exhausted,
                    }),
                ],
            ));
            card.effects.push(trove_self_kill());
        }
        _ => unreachable!("verified Gear profile"),
    }
    Ok(true)
}

fn frigid() -> Effect {
    trigger(
        "rules-second-draw",
        EventFilter {
            player: Some(PlayerExpr::Actor {}),
            ..event("second_card_drawn")
        },
        TriggerCapture::Current,
        vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: friendly_unit(),
            group_constraint: None,
        }],
        vec![emit(Intent::AddGroupModifier {
            targets: EntitySetExpr::Target {
                bind: TARGET.into(),
            },
            layer: "add_might".into(),
            modifier: Box::new(might(integer(2))),
            duration: Box::new(GrantDuration::UntilEndOfTurn {}),
        })],
    )
}

fn trove_self_kill() -> Effect {
    let source = FilterExpr::Entity {
        entity: source_entity(),
    };
    let gear_on_board = FilterExpr::All {
        filters: vec![source.clone(), board(), card_type("gear")],
    };
    Effect::Activated {
        id: "rules-kill-source".into(),
        active_zones: board_zones(),
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![
                    resource("power_chaos", 1),
                    Cost::Object {
                        action: ObjectCostAction::Exhaust {},
                        candidates: FilterExpr::All {
                            filters: vec![
                                source,
                                FilterExpr::Orientation {
                                    orientation: Orientation::Ready,
                                },
                            ],
                        },
                        count: [1, 1],
                        bind: None,
                    },
                ],
            }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: source_entity(),
            filter: Box::new(FilterExpr::All {
                filters: vec![gear_on_board.clone(), friendly()],
            }),
        }),
        usage_limit: None,
        body: vec![emit(Intent::Destroy {
            cards: EntitySetExpr::Matching {
                filter: Box::new(gear_on_board),
            },
        })],
    }
}

fn aura(layer: &str, modifier: Modifier) -> StaticAbility {
    StaticAbility {
        id: "rules-aura".into(),
        active_zones: board_zones(),
        filter: friendly_unit(),
        condition: None,
        layer: layer.into(),
        modifiers: vec![modifier],
    }
}

fn trigger(
    id: &str,
    event: EventFilter,
    capture: TriggerCapture,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: board_zones(),
        event: Box::new(event),
        capture,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: None,
        subject: None,
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn empowered() -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: IntExpr::Counter {
            entity: source_entity(),
            counter: "empowered".into(),
        },
        right: integer(1),
    }
}

fn friendly_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![board(), card_type("unit"), friendly()],
    }
}

fn card_type(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: board_zones()
            .into_iter()
            .map(|zone| FilterExpr::ZoneKind { zone })
            .collect(),
    }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn source_entity() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn resource(resource: &str, value: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: integer(value),
    }
}

fn might(value: IntExpr) -> Modifier {
    Modifier::Stat {
        stat: "might".into(),
        operation: StatOperation::Add {},
        amount: value,
    }
}

fn draw() -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
