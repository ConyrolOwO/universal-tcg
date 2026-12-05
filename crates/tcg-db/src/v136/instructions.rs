//! Lower V136 resolution instructions whose operands have a direct typed equivalent.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use super::Unsupported;
use crate::ir::{
    declarations::{GrantDuration, Modifier, PlayMode, StatOperation, TargetSpec},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{DamageTarget, Instruction, Intent, Orientation},
};

const MIGHT_LAYER: &str = "add_might";
const MEMBER: &str = "v136_member";

pub(super) fn lower_body(instructions: &[Value]) -> Result<Vec<Instruction>, Unsupported> {
    lower_body_with_targets(instructions, &[])
}

pub(super) fn lower_body_with_targets(
    instructions: &[Value],
    targets: &[TargetSpec],
) -> Result<Vec<Instruction>, Unsupported> {
    instructions
        .iter()
        .map(|instruction| lower_instruction(instruction, targets))
        .collect()
}

fn lower_instruction(
    instruction: &Value,
    targets: &[TargetSpec],
) -> Result<Instruction, Unsupported> {
    let instruction = object(instruction, "instruction")?;
    let op = text(instruction, "op", "instruction")?;
    shape(instruction, &["op", "args"], &[], op)?;
    let args = object(&instruction["args"], op)?;

    match op {
        "Draw" => {
            shape(args, &["count"], &["player"], op)?;
            require_actor(args, op)?;
            Ok(emit(Intent::Draw {
                player: PlayerExpr::Actor {},
                count: constant(nonnegative(args, "count", op)?),
            }))
        }
        "ModifyStat" => {
            shape(
                args,
                &["delta", "duration", "stat", "targets"],
                &["player"],
                op,
            )?;
            require_actor(args, op)?;
            if text(args, "stat", op)? != "might" || text(args, "duration", op)? != "end_of_turn" {
                return Err(Unsupported::new(
                    op,
                    "only end-of-turn Might changes are supported",
                ));
            }
            let delta = integer(args, "delta", op)?;
            let modifier = Box::new(Modifier::Stat {
                stat: "might".into(),
                operation: StatOperation::Add {},
                amount: constant(delta),
            });
            let duration = Box::new(GrantDuration::UntilEndOfTurn {});
            let single = |target| Intent::AddModifier {
                target,
                layer: MIGHT_LAYER.into(),
                modifier: modifier.clone(),
                duration: duration.clone(),
            };
            let group = |targets| Intent::AddGroupModifier {
                targets,
                layer: MIGHT_LAYER.into(),
                modifier: modifier.clone(),
                duration: duration.clone(),
            };
            if args["targets"] == serde_json::json!({"type":"unit", "controller":"actor"}) {
                return Ok(emit(group(friendly_units())));
            }
            let selector = text(args, "targets", op)?;
            if selector == "source" {
                return Ok(emit(single(EntityExpr::SelfEntity {})));
            }
            let (spec, entities) = declared_target(selector, targets, op)?;
            if spec.count[1] > 1 {
                return Ok(branch(
                    count_at_least(entities.clone(), 1),
                    vec![emit(group(entities))],
                    Vec::new(),
                ));
            }
            Ok(for_each(entities, single))
        }
        "CallRule" => lower_rule(args, targets),
        "IfPredicate" => lower_predicate(args, targets),
        "ChooseOption" => lower_choice(args, targets),
        _ => Err(Unsupported::new(
            op,
            "no verified resolution conversion for this operation",
        )),
    }
}

fn lower_rule(
    args: &Map<String, Value>,
    targets: &[TargetSpec],
) -> Result<Instruction, Unsupported> {
    let rule = text(args, "rule", "CallRule")?;
    match rule {
        "riftbound.ready" => {
            shape(args, &["rule", "objects"], &[], rule)?;
            if args["objects"] == serde_json::json!({"kind":"unit", "controller":"actor"}) {
                return Ok(emit(Intent::SetGroupOrientation {
                    targets: friendly_units(),
                    orientation: Orientation::Ready,
                }));
            }
            let selector = text(args, "objects", rule)?;
            let apply = |target| Intent::SetOrientation {
                target,
                orientation: Orientation::Ready,
            };
            if selector == "$source" {
                // The V136 source-ready handler checks the source's live Board
                // incarnation. Match the resolving source on the Board so a
                // card present only outside that incarnation is not readied.
                Ok(for_each(
                    EntitySetExpr::Matching {
                        filter: Box::new(FilterExpr::All {
                            filters: vec![
                                FilterExpr::Entity {
                                    entity: EntityExpr::SelfEntity {},
                                },
                                FilterExpr::CardType {
                                    card_type: "unit".into(),
                                },
                                FilterExpr::AnyOf {
                                    filters: ["base", "battlefield"]
                                        .into_iter()
                                        .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                                        .collect(),
                                },
                            ],
                        }),
                    },
                    apply,
                ))
            } else {
                require_target_operand(args, "objects", rule)?;
                single_target("$target", targets, rule, apply)
            }
        }
        "riftbound.deal_damage" => {
            shape(args, &["rule", "target", "amount"], &[], rule)?;
            require_target_operand(args, "target", rule)?;
            let amount = positive(args, "amount", rule)?;
            let (spec, entities) = declared_target("$target", targets, rule)?;
            if spec.count[1] > 1 {
                return Ok(branch(
                    count_at_least(entities.clone(), 1),
                    vec![emit(Intent::DealGroupDamage {
                        targets: entities,
                        amount: constant(amount),
                        source: Some(EntityExpr::SelfEntity {}),
                    })],
                    Vec::new(),
                ));
            }
            Ok(for_each(entities, |entity| Intent::DealDamage {
                target: DamageTarget::Entity { entity },
                amount: constant(amount),
                source: Some(EntityExpr::SelfEntity {}),
            }))
        }
        "riftbound.kill" => {
            shape(args, &["rule", "target"], &[], rule)?;
            require_target_operand(args, "target", rule)?;
            let cards = declared_target("$target", targets, rule)?.1;
            Ok(branch(
                count_at_least(cards.clone(), 1),
                vec![emit(Intent::Destroy { cards })],
                Vec::new(),
            ))
        }
        "riftbound.exit_gear" => {
            shape(args, &["rule", "targets", "destination"], &[], rule)?;
            require_target_operand(args, "targets", rule)?;
            let (target, cards) = declared_target("$target", targets, rule)?;
            let gear = FilterExpr::CardType {
                card_type: "gear".into(),
            };
            if text(args, "destination", rule)? != "trash"
                || target.count != [1, 1]
                || !matches!(&target.item_filter, FilterExpr::All { filters } if filters.contains(&gear))
            {
                return Err(Unsupported::new(
                    rule,
                    "only the declared single gear kill is covered",
                ));
            }
            Ok(branch(
                count_at_least(cards.clone(), 1),
                vec![emit(Intent::Destroy { cards })],
                Vec::new(),
            ))
        }
        "riftbound.return_units_to_owner_hand" => {
            shape(args, &["rule", "targets"], &[], rule)?;
            require_target_operand(args, "targets", rule)?;
            let cards = declared_target("$target", targets, rule)?.1;
            Ok(branch(
                count_at_least(cards.clone(), 1),
                vec![emit(Intent::ReturnToOwner {
                    cards,
                    zone: "hand".into(),
                })],
                Vec::new(),
            ))
        }
        "riftbound.discard_from_hand" => super::hand::lower_discard_from_hand(args),
        "riftbound.play_unit_tokens" => super::tokens::lower_recruit(args),
        "riftbound.gain_experience" => {
            shape(args, &["rule", "count", "player"], &[], rule)?;
            require_actor(args, rule)?;
            Ok(emit(Intent::AddResource {
                player: PlayerExpr::Actor {},
                resource: "experience".into(),
                count: constant(positive(args, "count", rule)?),
            }))
        }
        _ => Err(Unsupported::new(
            rule,
            "no verified typed resolution for these legacy rules",
        )),
    }
}

fn lower_predicate(
    args: &Map<String, Value>,
    targets: &[TargetSpec],
) -> Result<Instruction, Unsupported> {
    let rule = text(args, "rule", "IfPredicate")?;
    shape(args, &["rule", "predicate", "then"], &["else"], rule)?;
    let predicate = object(&args["predicate"], rule)?;
    let condition = match rule {
        "riftbound.phase_hand_count" => {
            shape(predicate, &["maximum"], &[], rule)?;
            let limit = integer(predicate, "maximum", rule)?;
            if limit != 1 {
                return Err(Unsupported::new(
                    rule,
                    "the V136 Beginning Phase rule requires maximum 1",
                ));
            }
            BoolExpr::Compare {
                comparison: Comparison::LessOrEqual {},
                left: IntExpr::Count {
                    entities: EntitySetExpr::Matching {
                        filter: Box::new(FilterExpr::InZone {
                            zone: ZoneExpr::Owned {
                                zone: "hand".into(),
                                owner: PlayerExpr::Actor {},
                            },
                        }),
                    },
                },
                right: constant(limit),
            }
        }
        "riftbound.has_declared_targets" => {
            shape(predicate, &[], &[], rule)?;
            count_at_least(declared_target("$target", targets, rule)?.1, 1)
        }
        _ => return Err(Unsupported::new(rule, "no verified typed predicate")),
    };
    let then = lower_body_with_targets(sequence(&args["then"], rule)?, targets)?;
    let otherwise = match args.get("else") {
        Some(otherwise) => lower_body_with_targets(sequence(otherwise, rule)?, targets)?,
        None => Vec::new(),
    };
    Ok(branch(condition, then, otherwise))
}

fn lower_choice(
    args: &Map<String, Value>,
    targets: &[TargetSpec],
) -> Result<Instruction, Unsupported> {
    const OP: &str = "ChooseOption";
    shape(args, &["options"], &["player"], OP)?;
    require_actor(args, OP)?;
    let options = sequence(&args["options"], OP)?;
    if options.is_empty() {
        return Err(Unsupported::new(
            OP,
            "a mode ballot must have at least one choice",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut modes = Vec::with_capacity(options.len());
    for option in options {
        let option = object(option, OP)?;
        shape(option, &["id"], &["then"], OP)?;
        let id = text(option, "id", OP)?;
        if id.is_empty() || id.trim() != id || !seen.insert(id) {
            return Err(Unsupported::new(
                OP,
                format!("invalid or duplicate option {id:?}"),
            ));
        }
        let body = match option.get("then") {
            Some(body) => lower_body_with_targets(sequence(body, OP)?, targets)?,
            None => Vec::new(),
        };
        modes.push(PlayMode {
            id: id.into(),
            condition: None,
            additional_cost: None,
            targets: Vec::new(),
            body,
        });
    }
    Ok(Instruction::ChooseMode {
        player: PlayerExpr::Actor {},
        modes,
        bind: None,
    })
}

fn declared_target<'a>(
    selector: &str,
    targets: &'a [TargetSpec],
    mechanism: &str,
) -> Result<(&'a TargetSpec, EntitySetExpr), Unsupported> {
    let bind = selector
        .strip_prefix('$')
        .ok_or_else(|| Unsupported::new(mechanism, format!("unsupported selector {selector:?}")))?;
    let spec = targets
        .iter()
        .find(|spec| spec.bind == bind)
        .ok_or_else(|| {
            Unsupported::new(
                mechanism,
                format!("selector {selector:?} needs a verified target declaration"),
            )
        })?;
    Ok((
        spec,
        EntitySetExpr::Target {
            bind: spec.bind.clone(),
        },
    ))
}

fn single_target(
    selector: &str,
    targets: &[TargetSpec],
    mechanism: &str,
    apply: impl FnOnce(EntityExpr) -> Intent,
) -> Result<Instruction, Unsupported> {
    let (spec, entities) = declared_target(selector, targets, mechanism)?;
    if spec.count[1] > 1 {
        return Err(Unsupported::new(
            mechanism,
            "the legacy operation applies to a simultaneous group",
        ));
    }
    Ok(for_each(entities, apply))
}

fn for_each(entities: EntitySetExpr, apply: impl FnOnce(EntityExpr) -> Intent) -> Instruction {
    Instruction::ForEach {
        entities,
        bind: MEMBER.into(),
        body: vec![emit(apply(EntityExpr::Register {
            name: MEMBER.into(),
        }))],
    }
}

fn friendly_units() -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(FilterExpr::All {
            filters: vec![
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Actor {},
                },
                FilterExpr::CardType {
                    card_type: "unit".into(),
                },
                FilterExpr::AnyOf {
                    filters: ["base", "battlefield"]
                        .into_iter()
                        .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                        .collect(),
                },
            ],
        }),
    }
}

fn branch(condition: BoolExpr, then: Vec<Instruction>, otherwise: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise,
    }
}

fn count_at_least(entities: EntitySetExpr, minimum: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: IntExpr::Count { entities },
        right: constant(minimum),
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

fn require_actor(args: &Map<String, Value>, mechanism: &str) -> Result<(), Unsupported> {
    if args
        .get("player")
        .is_some_and(|player| player.as_str() != Some("actor"))
    {
        return Err(Unsupported::new(mechanism, "expected the resolving actor"));
    }
    Ok(())
}

fn require_target_operand(
    args: &Map<String, Value>,
    key: &str,
    mechanism: &str,
) -> Result<(), Unsupported> {
    if text(args, key, mechanism)? != "$target" {
        return Err(Unsupported::new(
            mechanism,
            "expected the legacy $target operand",
        ));
    }
    Ok(())
}

fn shape(
    args: &Map<String, Value>,
    required: &[&str],
    optional: &[&str],
    mechanism: &str,
) -> Result<(), Unsupported> {
    if let Some(missing) = required.iter().find(|field| !args.contains_key(**field)) {
        return Err(Unsupported::new(mechanism, format!("missing {missing:?}")));
    }
    if let Some(extra) = args
        .keys()
        .find(|key| !required.contains(&key.as_str()) && !optional.contains(&key.as_str()))
    {
        return Err(Unsupported::new(
            mechanism,
            format!("unsupported parameter {extra:?}"),
        ));
    }
    Ok(())
}

fn object<'a>(value: &'a Value, mechanism: &str) -> Result<&'a Map<String, Value>, Unsupported> {
    value
        .as_object()
        .ok_or_else(|| Unsupported::new(mechanism, "expected an object"))
}

fn sequence<'a>(value: &'a Value, mechanism: &str) -> Result<&'a [Value], Unsupported> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| Unsupported::new(mechanism, "expected an instruction or option array"))
}

fn text<'a>(
    args: &'a Map<String, Value>,
    key: &str,
    mechanism: &str,
) -> Result<&'a str, Unsupported> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Unsupported::new(mechanism, format!("{key:?} must be a string")))
}

fn integer(args: &Map<String, Value>, key: &str, mechanism: &str) -> Result<i32, Unsupported> {
    args.get(key)
        .and_then(Value::as_i64)
        .and_then(|value| i32::try_from(value).ok())
        .ok_or_else(|| {
            Unsupported::new(
                mechanism,
                format!("{key:?} must be a signed 32-bit integer"),
            )
        })
}

fn nonnegative(args: &Map<String, Value>, key: &str, mechanism: &str) -> Result<i32, Unsupported> {
    let value = integer(args, key, mechanism)?;
    if value < 0 {
        return Err(Unsupported::new(
            mechanism,
            format!("{key:?} must be nonnegative"),
        ));
    }
    Ok(value)
}

fn positive(args: &Map<String, Value>, key: &str, mechanism: &str) -> Result<i32, Unsupported> {
    let value = integer(args, key, mechanism)?;
    if value <= 0 {
        return Err(Unsupported::new(
            mechanism,
            format!("{key:?} must be positive"),
        ));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn translates_draw_and_source_might_without_merging_the_actions() {
        let input = [
            json!({"op":"Draw", "args":{"count":2,"player":"actor"}}),
            json!({
                "op":"ModifyStat",
                "args":{"delta":2,"duration":"end_of_turn","stat":"might","targets":"source"}
            }),
        ];
        let body = serde_json::to_value(lower_body(&input).unwrap()).unwrap();
        assert_eq!(body[0]["intent"]["kind"], "draw");
        assert_eq!(body[0]["intent"]["count"]["value"], 2);
        assert_eq!(body[1]["intent"]["kind"], "add_modifier");
        assert_eq!(body[1]["intent"]["layer"], "add_might");
        assert_eq!(body[1]["intent"]["target"]["kind"], "self");
        assert_eq!(body[1]["intent"]["duration"]["kind"], "until_end_of_turn");
    }

    #[test]
    fn accepts_only_declared_and_applicable_target_shapes() {
        let damage = json!({
            "op":"CallRule", "args":{"rule":"riftbound.deal_damage", "target":"$target", "amount":2}
        });
        assert!(lower_body(std::slice::from_ref(&damage)).is_err());
        let mut target = TargetSpec {
            bind: "target".into(),
            count: [0, 1],
            item_filter: FilterExpr::CardType {
                card_type: "unit".into(),
            },
            group_constraint: None,
        };
        let lowered =
            lower_body_with_targets(std::slice::from_ref(&damage), std::slice::from_ref(&target))
                .unwrap();
        let body = serde_json::to_value(lowered).unwrap();
        assert_eq!(body[0]["op"], "for_each");
        assert_eq!(body[0]["entities"]["bind"], "target");
        assert_eq!(
            body[0]["body"][0]["intent"]["target"]["entity"]["name"],
            MEMBER
        );

        target.count = [0, 3];
        let lowered = lower_body_with_targets(&[damage], std::slice::from_ref(&target)).unwrap();
        let body = serde_json::to_value(lowered).unwrap();
        assert_eq!(body[0]["then"][0]["intent"]["kind"], "deal_group_damage");
        assert_eq!(body[0]["then"][0]["intent"]["targets"]["bind"], "target");
        let kill = json!({"op":"CallRule", "args":{"rule":"riftbound.kill","target":"$target"}});
        let body =
            serde_json::to_value(lower_body_with_targets(&[kill], &[target]).unwrap()).unwrap();
        assert_eq!(body[0]["then"][0]["intent"]["cards"]["bind"], "target");
    }

    #[test]
    fn rejects_unknown_parameters_and_placeholder_instructions() {
        let damaged = json!({
            "op":"Draw", "args":{"count":1,"player":"actor","followup":"another_legacy_operation"}
        });
        let malformed = lower_body(&[damaged]).unwrap_err();
        assert_eq!(malformed.mechanism, "Draw");
        assert!(malformed.detail.contains("followup"));
        assert!(lower_body(&[json!({"op":"NoOp","args":{}})]).is_err());
    }

    #[test]
    fn grouped_stat_modifier_produces_one_intent_for_declared_and_current_groups() {
        let mut instruction = json!({"op":"ModifyStat", "args":{
            "delta":2,"duration":"end_of_turn","stat":"might","targets":"$target"
        }});
        let target = TargetSpec {
            bind: "target".into(),
            count: [2, 2],
            item_filter: FilterExpr::CardType {
                card_type: "unit".into(),
            },
            group_constraint: None,
        };
        let body = lower_body_with_targets(std::slice::from_ref(&instruction), &[target]).unwrap();
        let body = serde_json::to_value(body).unwrap();
        assert_eq!(body[0]["then"].as_array().unwrap().len(), 1);
        assert_eq!(body[0]["then"][0]["intent"]["kind"], "add_group_modifier");
        assert_eq!(body[0]["then"][0]["intent"]["targets"]["bind"], "target");
        instruction["args"]["targets"] = json!({"controller":"actor", "type":"unit"});
        let body = serde_json::to_value(lower_body(&[instruction]).unwrap()).unwrap();
        assert_eq!(body[0]["intent"]["kind"], "add_group_modifier");
        assert_eq!(
            body[0]["intent"]["targets"]["filter"]["filters"][0]["kind"],
            "controlled_by"
        );
    }

    #[test]
    fn returning_units_stays_one_owner_directed_intent() {
        let instruction = json!({
            "op": "CallRule",
            "args": {"rule": "riftbound.return_units_to_owner_hand", "targets": "$target"}
        });
        let target = TargetSpec {
            bind: "target".into(),
            count: [1, 1],
            item_filter: FilterExpr::CardType {
                card_type: "unit".into(),
            },
            group_constraint: None,
        };
        let lowered = lower_body_with_targets(&[instruction], &[target]).unwrap();
        let body = serde_json::to_value(lowered).unwrap();
        assert_eq!(body[0]["then"][0]["intent"]["kind"], "return_to_owner");
        assert_eq!(body[0]["then"][0]["intent"]["cards"]["bind"], "target");
        assert_eq!(body[0]["then"][0]["intent"]["zone"], "hand");
    }
}
