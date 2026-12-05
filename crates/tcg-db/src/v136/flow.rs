//! V136 常规单域法术从自己弃牌区打出的替代路径。

use serde_json::Value;

use crate::ir::{
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, GrantDuration, PlayGrant, TimingOverride,
    },
    expr::{BoolExpr, EntityExpr, IntExpr, PlayerExpr, ZoneExpr},
};

use super::Unsupported;

pub(super) const FLOW_ROUTE_ID: &str = "from_trash";

pub(super) fn lower_flow_route(metadata: &Value) -> Result<Option<PlayGrant>, Unsupported> {
    let Some(cost) = metadata.get("flow_cost") else {
        return Ok(None);
    };
    if metadata.get("kind").and_then(Value::as_str) != Some("spell")
        || metadata.get("compiler").and_then(Value::as_str) != Some("reviewed_effects")
        || metadata
            .get("spell_runtime_version")
            .and_then(Value::as_u64)
            != Some(24)
        || metadata.get("timing").and_then(Value::as_str) != Some("normal")
        || metadata.get("hidden").and_then(Value::as_bool) != Some(false)
        || has_additional_flow_policy(metadata)
    {
        return Err(unsupported(
            "expected the reviewed V136 spell handler with inherited timing and no additional Flow policy",
        ));
    }
    let keywords = metadata
        .get("keywords")
        .and_then(Value::as_array)
        .filter(|keywords| keywords.iter().all(Value::is_string))
        .ok_or_else(|| unsupported("expected the printed spell keywords"))?;
    if keywords
        .iter()
        .filter(|keyword| keyword.as_str() == Some("Flow"))
        .count()
        != 1
    {
        return Err(unsupported("expected one printed Flow keyword"));
    }
    let domains = metadata
        .get("domains")
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    let power_resource = match domains {
        Some([domain]) => match domain.as_str() {
            Some("body") => "power_body",
            Some("calm") => "power_calm",
            Some("chaos") => "power_chaos",
            Some("fury") => "power_fury",
            Some("mind") => "power_mind",
            Some("order") => "power_order",
            _ => return Err(unsupported("unknown printed domain for the Flow cost")),
        },
        _ => return Err(unsupported("expected exactly one printed domain")),
    };
    let Some(cost) = cost.as_object().filter(|cost| cost.len() == 2) else {
        return Err(unsupported(
            "expected exactly two cost fields, energy and power",
        ));
    };
    let [energy, power] = ["energy", "power"].map(|key| {
        cost.get(key)
            .and_then(Value::as_u64)
            .and_then(|amount| i32::try_from(amount).ok())
    });
    let (Some(energy), Some(power)) = (energy, power) else {
        return Err(unsupported(
            "Flow energy and power must be nonnegative i32 integers",
        ));
    };
    let payments = [("energy", energy), (power_resource, power)]
        .into_iter()
        .filter(|(_, amount)| *amount != 0)
        .map(|(resource, value)| Cost::Resource {
            payer: None,
            resource: resource.into(),
            amount: IntExpr::Constant { value },
        })
        .collect();

    Ok(Some(PlayGrant {
        id: Some(FLOW_ROUTE_ID.into()),
        origin_zones: vec!["trash".into()],
        target_filter: None,
        timing: TimingOverride::Inherit {},
        cost_override: CostOverride::Alternative {
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
        },
        condition: Some(BoolExpr::ZoneEquals {
            left: ZoneExpr::EntityZone {
                entity: EntityExpr::SelfEntity {},
            },
            right: ZoneExpr::Owned {
                zone: "trash".into(),
                owner: PlayerExpr::Actor {},
            },
        }),
        exit_replacement: Some(ZoneExpr::Owned {
            zone: "banish".into(),
            owner: PlayerExpr::Owner {
                entity: EntityExpr::SelfEntity {},
            },
        }),
        duration: GrantDuration::Static {},
    }))
}

fn has_additional_flow_policy(metadata: &Value) -> bool {
    [
        "flow_power_any",
        "flow_power_domains",
        "ordered_move",
        "shared_declaration",
        "shared_declaration_version",
    ]
    .iter()
    .any(|key| metadata.get(key).is_some())
}

fn unsupported(detail: &'static str) -> Unsupported {
    Unsupported::new("metadata.flow_cost", detail)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn brittle_metadata() -> Value {
        json!({
            "kind": "spell",
            "compiler": "reviewed_effects",
            "spell_runtime_version": 24,
            "domains": ["fury"],
            "timing": "normal",
            "hidden": false,
            "keywords": ["Flow"],
            "flow_cost": {"energy": 4, "power": 1},
        })
    }

    #[test]
    fn flow_from_actors_trash_preserves_timing_colored_cost_and_owners_exit() {
        let grant = lower_flow_route(&brittle_metadata()).unwrap().unwrap();
        assert_eq!(grant.id.as_deref(), Some(FLOW_ROUTE_ID));
        assert_eq!(grant.origin_zones, ["trash"]);
        assert!(grant.target_filter.is_none());
        assert!(matches!(grant.duration, GrantDuration::Static {}));
        assert!(matches!(grant.timing, TimingOverride::Inherit {}));
        assert_eq!(
            grant.condition,
            Some(BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                right: ZoneExpr::Owned {
                    zone: "trash".into(),
                    owner: PlayerExpr::Actor {},
                },
            })
        );
        assert_eq!(
            grant.exit_replacement,
            Some(ZoneExpr::Owned {
                zone: "banish".into(),
                owner: PlayerExpr::Owner {
                    entity: EntityExpr::SelfEntity {},
                },
            })
        );
        let CostOverride::Alternative { cost } = grant.cost_override else {
            panic!("Flow must preserve the alternative price");
        };
        let [stage] = cost.stages.as_slice() else {
            panic!("Flow payments share one atomic stage");
        };
        let [
            Cost::Resource {
                payer: None,
                resource: energy,
                amount: IntExpr::Constant { value: 4 },
            },
            Cost::Resource {
                payer: None,
                resource: power,
                amount: IntExpr::Constant { value: 1 },
            },
        ] = stage.payments.as_slice()
        else {
            panic!("Flow must require exactly four energy and one matching power");
        };
        assert_eq!(energy, "energy");
        assert_eq!(power, "power_fury");
    }

    #[test]
    fn zero_power_omits_its_payment_and_absent_flow_adds_no_route() {
        let mut metadata = brittle_metadata();
        metadata["flow_cost"] = json!({"energy": 2, "power": 0});
        let grant = lower_flow_route(&metadata).unwrap().unwrap();
        let CostOverride::Alternative { cost } = grant.cost_override else {
            panic!("Flow must preserve the alternative price");
        };
        assert!(matches!(
            cost.stages[0].payments.as_slice(),
            [Cost::Resource {
                payer: None,
                resource,
                amount: IntExpr::Constant { value: 2 },
            }] if resource == "energy"
        ));
        metadata.as_object_mut().unwrap().remove("flow_cost");
        assert!(lower_flow_route(&metadata).unwrap().is_none());
    }

    #[test]
    fn flow_rejects_unverified_compilers_domains_and_alternative_cost_shapes() {
        for (field, value) in [
            ("flow_cost", Value::Null),
            ("flow_cost", json!({"energy":1})),
            ("flow_cost", json!({"energy":1,"power":2,"domain":"any"})),
            ("flow_cost", json!({"energy":-1,"power":1})),
            ("flow_cost", json!({"energy":2147483648u32,"power":1})),
            ("flow_cost", json!({"energy":1,"power":1.0})),
            ("flow_cost", json!({"energy":1,"power":true})),
            ("domains", json!(["neutral"])),
            ("domains", json!(["fury", "chaos"])),
            ("timing", json!("reaction")),
            ("hidden", json!(true)),
            ("kind", json!("unit")),
            ("compiler", json!("shared_declaration")),
            ("spell_runtime_version", json!(23)),
            ("keywords", json!(["Reaction"])),
            ("keywords", json!(["Flow", "Flow"])),
            ("flow_power_any", json!(true)),
            ("flow_power_domains", json!("any")),
            ("ordered_move", json!({"flow_power_any":true})),
            ("shared_declaration", json!({})),
        ] {
            let mut metadata = brittle_metadata();
            metadata[field] = value;
            assert_eq!(
                lower_flow_route(&metadata).unwrap_err().mechanism,
                "metadata.flow_cost",
                "accepted invalid {field}: {}",
                metadata[field]
            );
        }
    }
}
