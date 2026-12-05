//! 通用法术结算、基础打出时机和有明确宣告阶段的目标。

use serde_json::Value;

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, Effect, GrantDuration, PlayGrant, PlaySpec, TargetSpec, TimingOverride,
    },
    expr::{EntityExpr, FilterExpr, PlayerExpr},
};

use super::{Unsupported, instructions::lower_body_with_targets};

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
    check_metadata(metadata, true)?;
    if card.play.is_some() {
        return Err(Unsupported::new(
            "multiple_spell_entries",
            "more than one slot declares the normal spell path",
        ));
    }
    let timing = match metadata.get("timing").and_then(Value::as_str) {
        Some("normal") => TimingOverride::Inherit {},
        Some(timing @ ("action" | "reaction")) => TimingOverride::Named {
            timing: timing.into(),
        },
        value => return Err(Unsupported::new("spell_timing", format!("{value:?}"))),
    };
    let targets = lower_targets(metadata)?;
    let body = lower_body_with_targets(body, &targets)?;
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing,
            cost_override: CostOverride::Base {},
            condition: None,
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        targets,
        ..PlaySpec::default()
    });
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
                // Source compiler provenance. Legacy opcode and metadata fields carry the behavior.
                "compiler"
                | "shared_declaration"
                | "shared_declaration_version"
                | "reviewed_effect_introduced"
                | "spell_runtime_version"
                | "permanent_runtime_version" => true,
                "reviewed_effect_requirements" => value.as_array().is_some_and(Vec::is_empty),
                "target_count" | "target_filter" => targets_allowed,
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

fn lower_targets(metadata: &Value) -> Result<Vec<TargetSpec>, Unsupported> {
    let (filter, count) = match (metadata.get("target_filter"), metadata.get("target_count")) {
        (None, None) => return Ok(Vec::new()),
        (Some(filter), Some(count)) => (filter, count),
        _ => {
            return Err(Unsupported::new(
                "spell_target",
                "filter and cardinality must both be explicit",
            ));
        }
    };
    // The current equivalent templates require an ordinary single-target announcement.
    if count != &serde_json::json!([1, 1]) {
        return Err(Unsupported::new(
            "spell_target.cardinality",
            count.to_string(),
        ));
    }
    let Some(shape) = filter.as_object() else {
        return Err(Unsupported::new("spell_target.filter", filter.to_string()));
    };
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
            ("location", Some("board"), _) => terms.push(FilterExpr::AnyOf {
                filters: vec![in_zone("base"), in_zone("battlefield")],
            }),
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
    // Legacy target enumeration provides defaults for omissions. Require both
    // a kind and an explicit location until those defaults have V2 equivalents.
    if !shape.contains_key("target_kind") || !shape.contains_key("location") {
        return Err(Unsupported::new(
            "spell_target.filter",
            "implicit kind or location",
        ));
    }
    Ok(vec![TargetSpec {
        bind: "target".into(),
        count: [1, 1],
        item_filter: FilterExpr::All { filters: terms },
        group_constraint: None,
    }])
}

fn in_zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}
