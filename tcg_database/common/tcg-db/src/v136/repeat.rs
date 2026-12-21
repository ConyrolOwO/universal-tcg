//! Ordinary V136 Repeat payments with a single additional execution.

mod verified;

pub(super) use verified::{
    SAND_SOLDIER, check_sand_soldier_base, lower_verified, verifies_intrinsic,
};

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Cost, CostBundle, CostStage, RepeatCost},
    expr::IntExpr,
};

use super::Unsupported;

const MECHANISM: &str = "metadata.repeat_cost";

#[derive(Clone, Copy)]
enum Targets {
    None,
    Unit,
    FriendlyPair,
}

#[derive(Clone, Copy)]
enum Body {
    DrawOne,
    Ready,
    AssaultTwo,
    Might(i32),
}

impl Body {
    fn instruction(self) -> Value {
        match self {
            Self::DrawOne => json!({"op":"Draw", "args":{"count":1, "player":"actor"}}),
            Self::Ready => json!({"op":"CallRule", "args":{
                "rule":"riftbound.ready", "objects":"$target"
            }}),
            Self::AssaultTwo => json!({"op":"CallRule", "args":{
                "rule":"riftbound.grant_keywords", "targets":"$target", "duration":"end_of_turn",
                "keywords":[{"name":"Assault", "value":2}]
            }}),
            Self::Might(delta) => json!({"op":"ModifyStat", "args":{
                "delta":delta, "duration":"end_of_turn", "stat":"might", "targets":"$target"
            }}),
        }
    }
}

struct Signature {
    compiler: &'static str,
    version: u8,
    domain: &'static str,
    timing: &'static str,
    energy: i32,
    keywords: &'static [&'static str],
    targets: Targets,
    body: Body,
}

impl Signature {
    fn metadata(&self) -> Value {
        let mut metadata = json!({
            "compiler":self.compiler, "domains":[self.domain], "energy":self.energy,
            "hidden":false, "keywords":self.keywords, "kind":"spell", "power":0,
            "repeat_cost":{"energy":self.energy,"power":0}, "spell_runtime_version":self.version,
            "timing":self.timing
        });
        if self.compiler == "reviewed_effects" {
            metadata["might"] = Value::Null;
            metadata["reviewed_effect_introduced"] = json!(48);
            metadata["reviewed_effect_requirements"] = if matches!(self.body, Body::Ready) {
                json!(["orientation"])
            } else {
                json!([])
            };
        }
        match self.targets {
            Targets::None => {}
            Targets::Unit => {
                metadata["target_count"] = json!([1, 1]);
                metadata["target_filter"] = json!({"target_kind":"unit"});
            }
            Targets::FriendlyPair => {
                metadata["target_count"] = json!([2, 2]);
                metadata["target_filter"] = json!({"controller":"actor", "target_kind":"unit"});
            }
        }
        metadata
    }
}

const SIGNATURES: [Signature; 6] = [
    Signature {
        compiler: "reviewed_effects",
        version: 24,
        domain: "mind",
        timing: "reaction",
        energy: 2,
        keywords: &["Reaction", "Repeat"],
        targets: Targets::None,
        body: Body::DrawOne,
    },
    Signature {
        compiler: "reviewed_effects",
        version: 24,
        domain: "fury",
        timing: "normal",
        energy: 2,
        keywords: &["Repeat"],
        targets: Targets::Unit,
        body: Body::Ready,
    },
    Signature {
        compiler: "keyword_grant",
        version: 13,
        domain: "fury",
        timing: "action",
        energy: 1,
        keywords: &["Action", "Assault", "Repeat"],
        targets: Targets::Unit,
        body: Body::AssaultTwo,
    },
    Signature {
        compiler: "catalog",
        version: 5,
        domain: "calm",
        timing: "reaction",
        energy: 2,
        keywords: &["Reaction", "Repeat"],
        targets: Targets::Unit,
        body: Body::Might(2),
    },
    Signature {
        compiler: "composable",
        version: 10,
        domain: "mind",
        timing: "reaction",
        energy: 2,
        keywords: &["Reaction", "Repeat"],
        targets: Targets::Unit,
        body: Body::Might(-2),
    },
    Signature {
        compiler: "catalog",
        version: 5,
        domain: "order",
        timing: "reaction",
        energy: 2,
        keywords: &["Reaction", "Repeat"],
        targets: Targets::FriendlyPair,
        body: Body::Might(1),
    },
];

/// The cast host must announce one chain item. Paying for Repeat declares a
/// separate target group for its additional execution, reserves Deflect for
/// all executions, and reevaluates each group's targets when it resolves.
pub(super) fn lower_repeat_cost(
    metadata: &Value,
    body: &[Value],
) -> Result<Option<RepeatCost>, Unsupported> {
    if metadata.get("repeat_cost").is_none() {
        return Ok(None);
    }
    let Some(signature) = SIGNATURES.iter().find(|signature| {
        *metadata == signature.metadata() && body == [signature.body.instruction()]
    }) else {
        return Err(Unsupported::new(
            MECHANISM,
            "the metadata and resolution do not match a verified single additional execution",
        ));
    };

    Ok(Some(RepeatCost {
        id: "repeat".into(),
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Resource {
                    payer: None,
                    resource: "energy".into(),
                    amount: IntExpr::Constant {
                        value: signature.energy,
                    },
                }],
            }],
        },
        max_repetitions: 1,
        condition: None,
        extra_mode_selections: 0,
        extra_resolutions: 1,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_payments_add_one_execution_and_no_mode_choice() {
        for signature in &SIGNATURES {
            let repeat = lower_repeat_cost(&signature.metadata(), &[signature.body.instruction()])
                .unwrap()
                .unwrap();
            let encoded = serde_json::to_value(repeat).unwrap();
            assert_eq!(
                encoded,
                json!({
                    "id":"repeat", "max_repetitions":1, "condition":null, "extra_mode_selections":0,
                    "extra_resolutions":1, "cost":{"stages":[{"payments":[{
                        "kind":"resource", "payer":null, "resource":"energy",
                        "amount":{"kind":"constant", "value":signature.energy}
                    }]}]}
                })
            );
        }
        assert!(lower_repeat_cost(&json!({}), &[]).unwrap().is_none());
    }

    #[test]
    fn changed_payment_scope_or_tape_stays_blocked() {
        let bonds = &SIGNATURES[5];
        let body = [bonds.body.instruction()];
        for (field, value) in [
            ("repeat_cost", json!(null)),
            ("repeat_cost", json!({"energy":2,"power":1})),
            ("target_count", json!([0, 2])),
            ("target_constraint", json!({"same_location":true})),
            ("target_filter", json!({"target_kind":"unit"})),
            ("hidden", json!(true)),
            ("hand_discard_cost", json!({"mode":"repeat"})),
        ] {
            let mut metadata = bonds.metadata();
            metadata[field] = value;
            assert!(
                lower_repeat_cost(&metadata, &body).is_err(),
                "accepted {field}"
            );
        }
        assert!(lower_repeat_cost(&bonds.metadata(), &[Body::Might(2).instruction()]).is_err());
    }
}
