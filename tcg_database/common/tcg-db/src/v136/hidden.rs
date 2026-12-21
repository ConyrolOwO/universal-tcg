//! Printed V136 concealment and reveal costs shared by verified Hidden slots.

use crate::ir::{
    declarations::{
        ConcealedPlaySpec, Cost, CostBundle, CostOverride, CostStage, RevealTargetScope,
        TimingOverride,
    },
    expr::IntExpr,
};

pub(super) const POWER_RESOURCES: [&str; 6] = [
    "power_body",
    "power_calm",
    "power_chaos",
    "power_fury",
    "power_mind",
    "power_order",
];

pub(super) fn concealment(locked_targets: bool) -> ConcealedPlaySpec {
    ConcealedPlaySpec {
        origin_zones: vec!["hand".into(), "champion".into()],
        locked_zone: "battlefield".into(),
        private_zone: "concealed".into(),
        cover_timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        cover_cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::AnyResource {
                    payer: None,
                    resources: POWER_RESOURCES.into_iter().map(str::to_owned).collect(),
                    amount: IntExpr::Constant { value: 1 },
                }],
            }],
        },
        reveal_timing: TimingOverride::Named {
            timing: "reaction".into(),
        },
        reveal_base_cost: CostOverride::Free {},
        target_scope: if locked_targets {
            RevealTargetScope::LockedZone
        } else {
            RevealTargetScope::Declared
        },
        reveal_requires_target_candidate: false,
    }
}
