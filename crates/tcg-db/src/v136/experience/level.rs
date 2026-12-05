//! Level effects whose complete frozen sources only require a live resource query.

use serde_json::{Value, json};

use crate::{
    ir::{
        CardBehaviorIR,
        declarations::{
            GrantDuration, Modifier, PlaySpec, StatOperation, StaticAbility, TargetSpec,
            TimingOverride,
        },
        expr::{BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
        instructions::{Instruction, Intent},
    },
    v136::{
        Unsupported,
        attachments::{LoweredAttachment, attached_might, equip_activation},
        source::LegacySlot,
        spells::install_hand_resolution,
    },
};

const VISIONARY: &str = "riftbound:targonian-visionary";
const COMBAT_EXPERIENCE: &str = "riftbound:combat-experience";
const SOUL_SWORD: &str = "riftbound:soul-sword";
const STAT: &str = "might";
const LAYER: &str = "add_might";
const TARGET: &str = "target";
const MEMBER: &str = "unit";
const BOARD: [&str; 2] = ["base", "battlefield"];

pub(in crate::v136) fn lower_slot(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    match slot.card_id.as_str() {
        VISIONARY if matches_visionary(slot, gameplay) => {
            card.static_abilities.push(StaticAbility {
                id: "rules-level".into(),
                active_zones: BOARD.map(String::from).to_vec(),
                filter: FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                },
                condition: Some(level(controller(EntityExpr::SelfEntity {}), 11)),
                layer: LAYER.into(),
                modifiers: vec![bonus(4)],
            });
        }
        COMBAT_EXPERIENCE if matches_combat_experience(slot, gameplay) => {
            install_hand_resolution(
                card,
                &slot.slot,
                TimingOverride::Named {
                    timing: "reaction".into(),
                },
                PlaySpec {
                    targets: vec![TargetSpec {
                        bind: TARGET.into(),
                        count: [1, 1],
                        item_filter: FilterExpr::All {
                            filters: vec![
                                FilterExpr::CardType {
                                    card_type: "unit".into(),
                                },
                                FilterExpr::AnyOf {
                                    filters: BOARD
                                        .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                                        .to_vec(),
                                },
                            ],
                        },
                        group_constraint: None,
                    }],
                    ..PlaySpec::default()
                },
                vec![Instruction::ForEach {
                    entities: EntitySetExpr::Target {
                        bind: TARGET.into(),
                    },
                    bind: MEMBER.into(),
                    body: vec![Instruction::Branch {
                        condition: Box::new(level(PlayerExpr::Actor {}, 6)),
                        then: vec![temporary_bonus(3)],
                        otherwise: vec![temporary_bonus(1)],
                    }],
                }],
            )?;
        }
        VISIONARY | COMBAT_EXPERIENCE => return Err(changed()),
        _ => return Ok(false),
    }
    Ok(true)
}

pub(in crate::v136) fn lower_attachment(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    if !slots.first().is_some_and(|slot| slot.card_id == SOUL_SWORD) {
        return Ok(None);
    }
    let (rules, effect) = match slots {
        [rules, effect] if rules.slot == "rules" && effect.slot == "effect" => (rules, effect),
        [effect, rules] if rules.slot == "rules" && effect.slot == "effect" => (rules, effect),
        _ => return Err(changed()),
    };
    if !matches_soul_sword(rules, gameplay) || !matches_soul_sword(effect, gameplay) {
        return Err(changed());
    }
    let printed_might = attached_might("effect-might", 1);
    let mut leveled_might = attached_might("effect-level", 1);
    // The legacy profile reads the equipped unit's current controller.
    leveled_might.filter = FilterExpr::All {
        filters: vec![
            leveled_might.filter,
            FilterExpr::Compare {
                comparison: Comparison::GreaterOrEqual {},
                left: experience(controller(EntityExpr::CurrentTarget {})),
                right: IntExpr::Constant { value: 3 },
            },
        ],
    };
    Ok(Some(LoweredAttachment {
        play: None,
        activation: equip_activation("power_calm".into()),
        on_play: None,
        granted_effects: Vec::new(),
        static_abilities: vec![printed_might, leveled_might],
        static_source_slot: "effect",
    }))
}

pub(in crate::v136) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Level"
        && match slot.card_id.as_str() {
            VISIONARY => matches_visionary(slot, gameplay),
            COMBAT_EXPERIENCE => matches_combat_experience(slot, gameplay),
            SOUL_SWORD if slot.slot == "effect" => matches_soul_sword(slot, gameplay),
            _ => false,
        }
}

fn changed() -> Unsupported {
    Unsupported::new(
        "experience.level",
        "the signed source slot or selected gameplay fields differ from the audited profile",
    )
}

fn controller(entity: EntityExpr) -> PlayerExpr {
    PlayerExpr::Controller { entity }
}

fn experience(player: PlayerExpr) -> IntExpr {
    IntExpr::PlayerResource {
        player,
        resource: "experience".into(),
    }
}

fn level(player: PlayerExpr, threshold: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: experience(player),
        right: IntExpr::Constant { value: threshold },
    }
}

fn bonus(value: i32) -> Modifier {
    Modifier::Stat {
        stat: STAT.into(),
        operation: StatOperation::Add {},
        amount: IntExpr::Constant { value },
    }
}

fn temporary_bonus(amount: i32) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::AddModifier {
            target: EntityExpr::Register {
                name: MEMBER.into(),
            },
            layer: LAYER.into(),
            modifier: Box::new(bonus(amount)),
            duration: Box::new(GrantDuration::UntilEndOfTurn {}),
        }),
        bind: None,
    }
}

fn source_matches(slot: &LegacySlot, revision: &str, program: &str, text: &str) -> bool {
    slot.status == "executable"
        && slot.revision_id == revision
        && slot.program_sha256.as_deref() == Some(program)
        && slot.source_text == text
}

fn gameplay_matches(
    payload: &Value,
    kind: &str,
    domain: &str,
    energy: i32,
    stats: Value,
    keywords: Value,
) -> bool {
    payload["card_types"] == json!([kind])
        && payload["domains"] == json!([domain])
        && payload["cost"] == json!({"energy": energy, "power": null})
        && payload["stats"] == stats
        && payload["keywords"] == keywords
        && payload["effect_constraints"] == json!({})
        && payload["token_card_ids"] == json!(["riftbound:xp-tracker"])
}

fn level_heading(slot: &str, threshold: i32) -> Value {
    json!({"name":"Level", "source_listed":true, "is_cost_keyword":false,
        "is_card_modifier":false, "occurrences":[{"slot":slot,
            "argument":threshold.to_string(), "parameters":{"kind":"amount", "value":threshold}}]})
}

fn interceptor(event: &str, condition: Value, modify: Value) -> Value {
    json!({"op":"RegisterInterceptor", "args":{"condition":condition,"event":event,
        "modify":modify,"source":"source"}})
}

fn matches_visionary(slot: &LegacySlot, gameplay: &Value) -> bool {
    slot.slot == "rules"
        && source_matches(
            slot,
            "6280b1434ad641c21368aed185d157389c9f08d6597a59df15bf27682f8ced7f",
            "8efba70a40d8c9d06062c642ab10ba75a9f15efcf1ef5bd2c5bfd8a2bd3cf1a9",
            "[Level 11][>] I have +4 :rb_might:. _(While you have 11+ XP, get the effect.)_",
        )
        && slot.metadata
            == json!({"accelerate":false, "compiler":"experience_composition",
            "domains":["body"],"energy":6,"hidden":false,"hunt":false,"keywords":["Level"],
            "kind":"unit","level":true,"might":6,"permanent_runtime_version":6,
            "power":0,"timing":"normal"})
        && slot.instructions
            == [interceptor(
                "riftbound.level_query",
                json!({"minimum_experience":11,"target":"source"}),
                json!({"stat_deltas":{"might":4}}),
            )]
        && gameplay_matches(
            gameplay,
            "unit",
            "body",
            6,
            json!({"might":6,"might_bonus":null}),
            json!([level_heading("rules", 11)]),
        )
}

fn matches_combat_experience(slot: &LegacySlot, gameplay: &Value) -> bool {
    let operation = json!({"default":1,"level":6,"leveled":3,"operation":"gain_might_at_level"});
    slot.slot == "rules"
        && source_matches(
            slot,
            "f7d46b42e3213b645b138ed1b119e591e09464d8d4b7fb525c53c7498514279d",
            "89948cd31896dbc63ca5595e867d73fe8decacdf2151619f191bbdc5ffa45d11",
            concat!(
                "[Reaction] _(Play any time, even before spells and abilities resolve.)_\n",
                "Give a unit +1 :rb_might: this turn.\n",
                "[Level 6][>] Give it +3 :rb_might: this turn instead. _(While you have 6+ XP, get the effect.)_"
            ),
        )
        && slot.metadata
            == json!({"domains":["calm"],"energy":1,"hidden":false,
            "keywords":["Level","Reaction"],"kind":"spell","might_spell":operation,
            "might_spell_version":1,"power":0,"target_count":[1,1],
            "target_filter":{"target_kind":"unit"},"timing":"reaction"})
        && slot.instructions
            == [json!({"op":"CallRule","args":{
            "default":1,"level":6,"leveled":3,"operation":"gain_might_at_level",
            "rule":"riftbound.resolve_might_spell"}})]
        && gameplay_matches(
            gameplay,
            "spell",
            "calm",
            1,
            json!({"might":null,"might_bonus":null}),
            json!([{"name":"Reaction","source_listed":true,"is_cost_keyword":false,
                "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":"","parameters":null}]},
                level_heading("rules", 6)]),
        )
}

fn matches_soul_sword(slot: &LegacySlot, gameplay: &Value) -> bool {
    if slot.card_id != SOUL_SWORD {
        return false;
    }
    let revision = "55e701db9331dd559fc890ba562f4bfae56bbde03ac814b6899b5970359660d3";
    let signed_slot = match slot.slot.as_str() {
        "rules" => {
            source_matches(
                slot,
                revision,
                "f311fbe4c96636c5771749695c1a2c7b0b03be038fac57374d0a5c1d1bf553fd",
                "[Equip :rb_rune_calm:] _(:rb_rune_calm:: Attach this to a unit you control.)_",
            ) && slot.instructions
                == [
                    interceptor(
                        "attachment.activation_query",
                        json!({"source_attached":false,"target":"source"}),
                        json!({"activation_cost":{"calm":1},"attach_on_entry":false,"host_kind":"unit"}),
                    ),
                    json!({"op":"CallProgram","args":{"ref":"riftbound:soul-sword/effect"}}),
                ]
        }
        "effect" => {
            source_matches(
                slot,
                revision,
                "6241468104de1d529093b4bfb450105ba44e3efeb6fb7e820311e07f47bd0901",
                "[Level 3][>] I have an additional +1 :rb_might:. _(While you have 3+ XP, get the effect.)_",
            ) && slot.instructions
                == [interceptor(
                    "attachment.host_query",
                    json!({"source_attached_to_target":true,"target_kind":"unit"}),
                    json!({"properties":{"level_might_at":3},"stat_deltas":{"might":1}}),
                )]
        }
        _ => false,
    };
    signed_slot
        && slot.metadata
            == json!({"attachment_definition":{"activation_cost":{"calm":1},
            "attach_on_entry":false,"host_kind":"unit","properties":{"level_might_at":3},
            "stat_deltas":{"might":1}},"attachment_effect_slot":true,"attachment_profile_version":1,
            "attachment_schema_version":1,"attachment_sha256":"9b5148ff2b0b5a1b1ef14acb223c53e7084edf5aa34b8b8c46788d467881fb36",
            "domains":["calm"],"energy":1,"gear_runtime_version":2,"hidden":false,
            "keywords":["Equip","Level"],"kind":"gear","might_bonus":1,"power":0,"timing":"normal"})
        && gameplay["tags"] == json!([{"name":"Equipment","category":null}])
        && gameplay_matches(
            gameplay,
            "gear",
            "calm",
            1,
            json!({"might":null,"might_bonus":1}),
            json!([{"name":"Equip","source_listed":true,"is_cost_keyword":true,
                "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":":rb_rune_calm:",
                    "parameters":{"kind":"cost","energy":0,"power_symbols":["calm"]}}]},
                level_heading("effect", 3)]),
        )
}
