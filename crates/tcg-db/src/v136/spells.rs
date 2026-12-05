//! 通用法术结算、基础打出时机和有明确宣告阶段的目标。

use serde_json::Value;

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, Effect, GrantDuration, PlayGrant, PlaySpec, TargetSpec, TimingOverride,
    },
    expr::{Comparison, EntityExpr, FilterExpr, GroupExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::Instruction,
};

use super::{
    Unsupported, flow::lower_flow_route, instructions::lower_body_with_targets,
    repeat::lower_repeat_cost,
};

pub(super) fn lower_resolution(
    metadata: &Value,
    body: &[Value],
    slot: &str,
    card: &mut CardBehaviorIR,
) -> Result<(), Unsupported> {
    if body.is_empty() {
        return Err(Unsupported::new("empty_executable_slot", slot));
    }
    if metadata.get("kind").and_then(Value::as_str) != Some("spell") {
        return Err(Unsupported::new(
            "resolution_entry",
            "explicit entry is required for non-spell instructions",
        ));
    }
    let repeat = lower_repeat_cost(metadata, body)?;
    check_metadata_fields(metadata, true, true, repeat.is_some())?;
    let timing = match metadata.get("timing").and_then(Value::as_str) {
        Some("normal") => TimingOverride::Inherit {},
        Some(timing @ ("action" | "reaction")) => TimingOverride::Named {
            timing: timing.into(),
        },
        value => return Err(Unsupported::new("spell_timing", format!("{value:?}"))),
    };
    let alt_routes = lower_flow_route(metadata)?.into_iter().collect();
    let targets = lower_targets(metadata, repeat.is_some())?;
    let body = lower_body_with_targets(body, &targets)?;
    install_hand_resolution(
        card,
        slot,
        timing,
        PlaySpec {
            alt_routes,
            repeat_costs: repeat.into_iter().collect(),
            targets,
            ..PlaySpec::default()
        },
        body,
    )
}

/// Install an already verified spell resolution and preserve its ordinary hand grant.
pub(super) fn install_hand_resolution(
    card: &mut CardBehaviorIR,
    slot: &str,
    timing: TimingOverride,
    mut play: PlaySpec,
    body: Vec<Instruction>,
) -> Result<(), Unsupported> {
    if card.play.is_some() {
        return Err(Unsupported::new(
            "multiple_spell_entries",
            "more than one slot declares the normal spell path",
        ));
    }
    play.default = Some(PlayGrant {
        id: None,
        origin_zones: vec!["hand".into()],
        target_filter: None,
        timing,
        cost_override: CostOverride::Base {},
        condition: None,
        exit_replacement: None,
        duration: GrantDuration::Static {},
    });
    card.play = Some(play);
    card.effects.push(Effect::Resolve {
        id: slot.into(),
        active_zones: Vec::new(),
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body,
    });
    Ok(())
}

pub(super) fn check_metadata(metadata: &Value, targets_allowed: bool) -> Result<(), Unsupported> {
    check_metadata_fields(metadata, targets_allowed, false, false)
}

fn check_metadata_fields(
    metadata: &Value,
    targets_allowed: bool,
    spell_resolution: bool,
    verified_repeat: bool,
) -> Result<(), Unsupported> {
    let Some(metadata) = metadata.as_object() else {
        return Err(Unsupported::new("slot_metadata", "expected an object"));
    };
    if metadata.get("hidden").and_then(Value::as_bool) != Some(false) {
        return Err(Unsupported::new(
            "play_permission.hidden",
            "Hidden requires a distinct play route",
        ));
    }

    let unhandled: Vec<_> = metadata
        .iter()
        .filter_map(|(key, value)| {
            let covered = match key.as_str() {
                // The effective gameplay revision supplies these base values.
                "domains" | "energy" | "hidden" | "keywords" | "kind" | "might" | "might_bonus"
                | "power" | "timing" => true,
                // V136 defaults this flag to false. An enabled Accelerate route
                // still needs its own payment and arrival policy.
                "accelerate" => value.as_bool() == Some(false),
                // Source compiler provenance. Legacy opcode and metadata fields carry the behavior.
                "compiler"
                | "shared_declaration"
                | "shared_declaration_version"
                | "reviewed_effect_introduced"
                | "spell_runtime_version"
                | "permanent_runtime_version" => true,
                "reviewed_effect_requirements" => {
                    value.as_array().is_some_and(Vec::is_empty)
                        || (verified_repeat && value == &serde_json::json!(["orientation"]))
                }
                "target_count" | "target_filter" => targets_allowed,
                "target_constraint" => targets_allowed && spell_resolution,
                "flow_cost" => spell_resolution,
                "repeat_cost" => verified_repeat,
                _ => false,
            };
            (!covered).then_some(key.as_str())
        })
        .collect();
    if unhandled.is_empty() {
        return Ok(());
    }
    Err(Unsupported::new(
        format!("metadata.{}", unhandled[0]),
        unhandled.join(", "),
    ))
}

fn lower_targets(metadata: &Value, verified_repeat: bool) -> Result<Vec<TargetSpec>, Unsupported> {
    let explicit_count = metadata.get("target_count");
    let constraint = metadata.get("target_constraint");
    let filter = match (metadata.get("target_filter"), explicit_count) {
        (None, None) if constraint.is_none() => return Ok(Vec::new()),
        (Some(filter), _) => filter,
        (None, _) => {
            return Err(Unsupported::new(
                "spell_target",
                "a target cardinality or constraint needs a target filter",
            ));
        }
    };
    let Some(shape) = filter.as_object() else {
        return Err(Unsupported::new("spell_target.filter", filter.to_string()));
    };
    let runtime = (
        metadata.get("compiler").and_then(Value::as_str),
        metadata
            .get("spell_runtime_version")
            .and_then(Value::as_u64),
    );
    if runtime == (Some("composable"), Some(10))
        && constraint.is_none()
        && metadata.get("shared_declaration").is_none()
        && metadata.get("shared_declaration_version").is_none()
        && shape.len() == 2
        && filter["target_kind"] == "unit"
    {
        let recovery = match (filter["zone"].as_str(), explicit_count) {
            (Some("actor.trash"), Some(count)) if count == &serde_json::json!([1, 1]) => Some((
                [1, 1],
                FilterExpr::InZone {
                    zone: ZoneExpr::Owned {
                        zone: "trash".into(),
                        owner: PlayerExpr::Actor {},
                    },
                },
            )),
            (Some("trashes"), Some(count)) if count == &serde_json::json!([0, 2]) => {
                Some(([0, 2], in_zone("trash")))
            }
            _ => None,
        };
        if let Some((count, zone_filter)) = recovery {
            return Ok(vec![TargetSpec {
                bind: "target".into(),
                count,
                item_filter: FilterExpr::All {
                    filters: vec![
                        FilterExpr::CardType {
                            card_type: "unit".into(),
                        },
                        zone_filter,
                    ],
                },
                group_constraint: None,
            }]);
        }
    }
    // These signed V136 layouts use ordinary unit targeting. Shared
    // declarations can select a different announcement handler.
    let ordinary_unit = shape.get("target_kind").and_then(Value::as_str) == Some("unit")
        && metadata.get("shared_declaration").is_none()
        && metadata.get("shared_declaration_version").is_none()
        && shape
            .keys()
            .all(|key| matches!(key.as_str(), "controller" | "location" | "target_kind"));
    let reviewed_gear = matches!(runtime, (Some("reviewed_effects"), Some(24)))
        && shape.len() == 1
        && shape.get("target_kind").and_then(Value::as_str) == Some("gear")
        && metadata.get("shared_declaration").is_none()
        && metadata.get("shared_declaration_version").is_none();
    let targeted_spell = matches!(runtime, (Some("catalog" | "phase1"), Some(3)));
    let reviewed_unit_pair = ordinary_unit
        && matches!(runtime, (Some("reviewed_effects"), Some(24)))
        && metadata
            .get("reviewed_effect_introduced")
            .and_then(Value::as_u64)
            == Some(48)
        && shape.len() == 2
        && shape.get("controller").and_then(Value::as_str) == Some("actor");
    let friendly_move = filter
        == &serde_json::json!({
            "controller":"actor", "location":"battlefield", "target_kind":"unit"
        });
    let optional_unit_group = ordinary_unit
        && runtime == (Some("catalog"), Some(4))
        && (shape.len() == 1 || friendly_move);
    let catalog_repeat = verified_repeat && runtime == (Some("catalog"), Some(5));
    let count = match explicit_count {
        Some(count) if count == &serde_json::json!([1, 1]) => [1, 1],
        Some(count)
            if (reviewed_unit_pair || catalog_repeat) && count == &serde_json::json!([2, 2]) =>
        {
            [2, 2]
        }
        Some(count) if optional_unit_group && count == &serde_json::json!([0, 2]) => [0, 2],
        Some(count) => {
            return Err(Unsupported::new(
                "spell_target.cardinality",
                count.to_string(),
            ));
        }
        // The V136 loader assigns (1, 1) to this targeted-spell handler.
        None if ordinary_unit && targeted_spell => [1, 1],
        None => {
            return Err(Unsupported::new(
                "spell_target",
                "this legacy target handler requires explicit cardinality",
            ));
        }
    };
    let group_constraint = constraint
        .map(|constraint| {
            // Gust uses a single battlefield unit, so V136's member-wise
            // nonnegative clamp cannot change the result of the comparison.
            if matches!(runtime, (Some("composable"), Some(10)))
                && count == [1, 1]
                && ordinary_unit
                && shape.len() == 2
                && shape.get("location").and_then(Value::as_str) == Some("battlefield")
                && constraint == &serde_json::json!({"max_total_might": 3})
            {
                Ok(GroupExpr::SumStat {
                    stat: "might".into(),
                    comparison: Comparison::LessOrEqual {},
                    right: IntExpr::Constant { value: 3 },
                })
            } else {
                Err(Unsupported::new(
                    "spell_target.group_constraint",
                    constraint.to_string(),
                ))
            }
        })
        .transpose()?;

    let mut terms = Vec::new();
    for (key, value) in shape {
        match (key.as_str(), value.as_str(), value.as_bool()) {
            ("controller", Some("any"), _) => {}
            ("controller", Some("actor"), _) => terms.push(FilterExpr::ControlledBy {
                player: PlayerExpr::Actor {},
            }),
            ("target_kind", Some(kind @ ("unit" | "gear")), _) => {
                terms.push(FilterExpr::CardType {
                    card_type: kind.into(),
                })
            }
            ("location", Some("board"), _) => terms.push(on_board()),
            ("location", Some("battlefield"), _) => terms.push(in_zone("battlefield")),
            ("tag", Some(trait_name), _) => terms.push(FilterExpr::Trait {
                trait_name: trait_name.into(),
            }),
            ("exclude_source", _, Some(true)) => terms.push(FilterExpr::Not {
                filter: Box::new(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                }),
            }),
            ("exclude_source", _, Some(false)) => {}
            _ => {
                return Err(Unsupported::new(
                    "spell_target.filter",
                    format!("{key}: {value}"),
                ));
            }
        }
    }
    if !shape.contains_key("target_kind") {
        return Err(Unsupported::new(
            "spell_target.filter",
            "target kind must be explicit",
        ));
    }
    if !shape.contains_key("location") {
        let ordinary_board_default = ordinary_unit
            && (targeted_spell
                || catalog_repeat
                || matches!(
                    runtime,
                    (Some("catalog"), Some(4))
                        | (Some("composable"), Some(10))
                        | (Some("reviewed_effects"), Some(24))
                )
                || (matches!(runtime, (Some("keyword_grant"), Some(13)))
                    && shape.len() == 1
                    && count == [1, 1]));
        if !ordinary_board_default && !reviewed_gear {
            return Err(Unsupported::new(
                "spell_target.filter",
                "implicit location for this legacy handler",
            ));
        }
        terms.push(on_board());
    }
    if let Some(GroupExpr::SumStat {
        stat,
        comparison,
        right,
    }) = &group_constraint
    {
        // V136 filters out individually invalid members before checking the
        // group. A single over-limit object leaves no reselection ballot.
        terms.push(FilterExpr::Compare {
            left: IntExpr::DerivedStat {
                entity: EntityExpr::CurrentTarget {},
                stat: stat.clone(),
            },
            comparison: *comparison,
            right: right.clone(),
        });
    }

    Ok(vec![TargetSpec {
        bind: "target".into(),
        count,
        item_filter: FilterExpr::All { filters: terms },
        group_constraint,
    }])
}

fn on_board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![in_zone("base"), in_zone("battlefield")],
    }
}

fn in_zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn inactive_accelerate_flag_matches_the_default() {
        let mut metadata = json!({"hidden": false, "accelerate": false});
        assert!(check_metadata(&metadata, false).is_ok());
        metadata["accelerate"] = json!(true);
        assert_eq!(
            check_metadata(&metadata, false).unwrap_err().mechanism,
            "metadata.accelerate"
        );
    }

    #[test]
    fn flow_keeps_the_default_hand_route_and_shared_resolution() {
        let metadata = json!({
            "compiler": "reviewed_effects",
            "spell_runtime_version": 24,
            "reviewed_effect_introduced": 49,
            "reviewed_effect_requirements": [],
            "kind": "spell",
            "hidden": false,
            "timing": "normal",
            "domains": ["mind"],
            "energy": 2,
            "power": 0,
            "keywords": ["Flow"],
            "flow_cost": {"energy": 2, "power": 0},
        });
        let body = [json!({"op": "Draw", "args": {"count": 1, "player": "actor"}})];
        let mut card = serde_json::from_value(json!({"card": "riftbound:dredge-up"})).unwrap();
        lower_resolution(&metadata, &body, "rules", &mut card).unwrap();
        let play = card.play.unwrap();
        let default = play.default.unwrap();
        assert_eq!(default.origin_zones, ["hand"]);
        assert!(matches!(default.cost_override, CostOverride::Base {}));
        assert!(default.exit_replacement.is_none());
        assert!(play.targets.is_empty());
        assert_eq!(play.alt_routes.len(), 1);
        assert_eq!(play.alt_routes[0].origin_zones, ["trash"]);
        assert!(matches!(card.effects.as_slice(), [Effect::Resolve { id, .. }] if id == "rules"));
        assert_eq!(
            check_metadata(&metadata, false).unwrap_err().mechanism,
            "metadata.flow_cost",
        );

        let mut invalid = metadata;
        invalid["flow_cost"]["power"] = json!(0.0);
        let mut card = serde_json::from_value(json!({"card": "riftbound:dredge-up"})).unwrap();
        assert_eq!(
            lower_resolution(&invalid, &body, "rules", &mut card)
                .unwrap_err()
                .mechanism,
            "metadata.flow_cost"
        );
        assert!(card.play.is_none() && card.effects.is_empty());
    }

    #[test]
    fn reviewed_gear_target_defaults_to_any_board_gear_only_for_its_exact_handler() {
        let metadata = json!({
            "compiler": "reviewed_effects",
            "spell_runtime_version": 24,
            "target_count": [1, 1],
            "target_filter": {"target_kind": "gear"},
        });
        let targets = lower_targets(&metadata, false).unwrap();
        assert_eq!(targets[0].count, [1, 1]);
        let FilterExpr::All { filters } = &targets[0].item_filter else {
            panic!("the target requires both gear and board membership");
        };
        assert_eq!(filters.len(), 2);
        assert!(filters.contains(&on_board()));
        assert!(filters.contains(&FilterExpr::CardType {
            card_type: "gear".into(),
        }));
        for (field, value) in [
            ("compiler", json!("shared_declaration")),
            ("spell_runtime_version", json!(23)),
            ("target_count", json!([0, 1])),
            (
                "target_filter",
                json!({"target_kind": "gear", "controller": "actor"}),
            ),
            ("shared_declaration", json!({})),
        ] {
            let mut unsupported = metadata.clone();
            unsupported[field] = value;
            assert!(
                lower_targets(&unsupported, false).is_err(),
                "accepted {field}"
            );
        }
    }

    #[test]
    fn signed_single_target_handlers_use_the_legacy_defaults() {
        for (compiler, version, count, location) in [
            ("catalog", 3, false, Some("battlefield")),
            ("phase1", 3, false, Some("battlefield")),
            ("catalog", 3, false, None),
            ("catalog", 4, true, None),
            ("composable", 10, true, None),
            ("keyword_grant", 13, true, None),
            ("reviewed_effects", 24, true, None),
        ] {
            let mut metadata = json!({
                "compiler": compiler,
                "spell_runtime_version": version,
                "target_filter": {"target_kind": "unit"},
            });
            if count {
                metadata["target_count"] = json!([1, 1]);
            }
            if let Some(location) = location {
                metadata["target_filter"]["location"] = json!(location);
            }

            let targets = lower_targets(&metadata, false).unwrap();
            let [target] = targets.as_slice() else {
                panic!("the handler should declare one target binding");
            };
            let board = location.map_or_else(on_board, in_zone);
            let unit = FilterExpr::CardType {
                card_type: "unit".into(),
            };
            assert_eq!(target.bind, "target");
            assert_eq!(target.count, [1, 1]);
            assert!(target.group_constraint.is_none());
            let FilterExpr::All { filters } = &target.item_filter else {
                panic!("the default filter should combine card type and location");
            };
            assert_eq!(filters.len(), 2);
            assert!(filters.contains(&board) && filters.contains(&unit));
        }

        let nondefault = json!({
            "compiler": "keyword_grant",
            "spell_runtime_version": 13,
            "target_filter": {"target_kind": "unit", "controller":"actor"},
            "target_count": [1, 1],
        });
        assert_eq!(
            lower_targets(&nondefault, false).unwrap_err().mechanism,
            "spell_target.filter"
        );
    }

    #[test]
    fn defaults_do_not_accept_ambiguous_or_multitarget_declarations() {
        for (metadata, mechanism) in [
            (
                json!({"compiler":"phase1","spell_runtime_version":4,"target_filter":{"target_kind":"unit"}}),
                "spell_target",
            ),
            (
                json!({"compiler":"catalog","spell_runtime_version":3,"target_filter":{"target_kind":"unit"},"target_count":null}),
                "spell_target.cardinality",
            ),
            (
                json!({"compiler":"catalog","spell_runtime_version":3,"target_filter":{"target_kind":"unit"},"shared_declaration":{}}),
                "spell_target",
            ),
            (
                json!({"compiler":"catalog","spell_runtime_version":3,"target_filter":{"target_kind":"unit"},"target_count":[0,2]}),
                "spell_target.cardinality",
            ),
            (
                json!({"compiler":"composable","spell_runtime_version":10,"target_filter":{"location":"board"},"target_count":[1,1]}),
                "spell_target.filter",
            ),
            (
                json!({"compiler":"catalog","spell_runtime_version":3,"target_count":[1,1],"target_filter":{"target_kind":"unit","zone":"actor.trash"}}),
                "spell_target.filter",
            ),
            (
                json!({"compiler":"catalog","spell_runtime_version":10,"target_filter":{"target_kind":"unit"},"target_count":[1,1]}),
                "spell_target.filter",
            ),
        ] {
            assert_eq!(
                lower_targets(&metadata, false).unwrap_err().mechanism,
                mechanism
            );
        }
    }

    #[test]
    fn the_signed_back_to_back_shape_declares_two_friendly_board_units() {
        let metadata = json!({
            "compiler": "reviewed_effects",
            "spell_runtime_version": 24,
            "reviewed_effect_introduced": 48,
            "target_count": [2, 2],
            "target_filter": {"controller": "actor", "target_kind": "unit"}
        });
        let mut targets = lower_targets(&metadata, false).unwrap();
        let target = targets.pop().unwrap();
        assert!(targets.is_empty());
        assert_eq!(target.count, [2, 2]);
        assert!(target.group_constraint.is_none());
        let FilterExpr::All { filters } = target.item_filter else {
            panic!("the target filter should combine type, controller and location");
        };
        assert_eq!(filters.len(), 3);
        assert!(filters.contains(&on_board()));
        assert!(filters.contains(&FilterExpr::ControlledBy {
            player: PlayerExpr::Actor {}
        }));

        let mut other_handler = metadata;
        other_handler["reviewed_effect_introduced"] = json!(49);
        assert_eq!(
            lower_targets(&other_handler, false).unwrap_err().mechanism,
            "spell_target.cardinality"
        );
    }

    #[test]
    fn gust_preserves_its_single_battlefield_target_and_exact_group_comparison() {
        let metadata = json!({
            "kind": "spell",
            "compiler": "composable",
            "spell_runtime_version": 10,
            "hidden": false,
            "target_count": [1, 1],
            "target_filter": {"target_kind": "unit", "location": "battlefield"},
            "target_constraint": {"max_total_might": 3}
        });
        let targets = lower_targets(&metadata, false).unwrap();
        assert_eq!(targets[0].count, [1, 1]);
        let FilterExpr::All { filters } = &targets[0].item_filter else {
            panic!("the spell must check each member before the group");
        };
        assert!(filters.contains(&FilterExpr::Compare {
            left: IntExpr::DerivedStat {
                entity: EntityExpr::CurrentTarget {},
                stat: "might".into()
            },
            comparison: Comparison::LessOrEqual {},
            right: IntExpr::Constant { value: 3 },
        }));
        assert_eq!(
            targets[0].group_constraint,
            Some(GroupExpr::SumStat {
                stat: "might".into(),
                comparison: Comparison::LessOrEqual {},
                right: IntExpr::Constant { value: 3 }
            })
        );
        assert!(check_metadata_fields(&metadata, true, true, false).is_ok());
        assert_eq!(
            check_metadata(&metadata, true).unwrap_err().mechanism,
            "metadata.target_constraint"
        );

        let mut other_filter = metadata.clone();
        other_filter["target_filter"]["controller"] = json!("actor");
        let mut mixed_constraint = metadata.clone();
        mixed_constraint["target_constraint"]["same_location"] = json!(true);
        let mut different_bound = metadata.clone();
        different_bound["target_constraint"]["max_total_might"] = json!(4);
        for unsupported in [other_filter, mixed_constraint, different_bound] {
            assert_eq!(
                lower_targets(&unsupported, false).unwrap_err().mechanism,
                "spell_target.group_constraint"
            );
        }
        let mut orphan = metadata;
        orphan.as_object_mut().unwrap().remove("target_filter");
        orphan.as_object_mut().unwrap().remove("target_count");
        assert_eq!(
            lower_targets(&orphan, false).unwrap_err().mechanism,
            "spell_target"
        );
    }
}
