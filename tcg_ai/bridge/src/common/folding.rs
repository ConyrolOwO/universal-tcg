//! Whitelist-only Canonical Micro-Action Folding with auditable native trace logging.
//!
//! Forced micro-actions are evaluated against the native integer ballot.

use serde::{Deserialize, Serialize};
use tcg_core::choice::ChoiceSchema;

use super::schema::BridgeAction;

/// One authoritative decision recorded in the native replay trace (whether AI-chosen or folded).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RawTraceRecord {
    pub decision_index: u32,
    pub actor_seat: u8,
    pub request_id: u32,
    pub folded: bool,
    pub action: BridgeAction,
}

/// Configuration for canonical micro-action folding.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FoldingConfig {
    /// Fold strictly forced single-option or full-forced set ballots.
    pub fold_forced_single: bool,
    /// Expose one representative of each proven-equivalent group of rune actions.
    #[serde(default = "default_equivalent_runes")]
    pub fold_equivalent_runes: bool,
    /// Expose opening mulligan (`Set { min: 0, max: 2 }`) decisions instead of auto-mulliganing.
    #[serde(default)]
    pub expose_mulligan: bool,
    /// Record every native submission (both folded and model-chosen) for replay auditing.
    pub record_trace: bool,
    /// Safety cap on consecutive folded micro-steps per agent turn.
    pub max_consecutive_folds: u32,
}

impl Default for FoldingConfig {
    fn default() -> Self {
        Self {
            fold_forced_single: true,
            fold_equivalent_runes: default_equivalent_runes(),
            expose_mulligan: false,
            record_trace: false,
            max_consecutive_folds: 64,
        }
    }
}

const fn default_equivalent_runes() -> bool {
    true
}

/// Inspect a legal choice schema and candidate count; return `Some(action)` iff
/// there is mathematically only one legal strategic submission.
pub fn try_fold_forced(schema: ChoiceSchema, candidate_count: usize) -> Option<BridgeAction> {
    if candidate_count == 0 || candidate_count > usize::from(u16::MAX) + 1 {
        return None;
    }
    match schema {
        ChoiceSchema::Option if candidate_count == 1 => Some(BridgeAction::Option(0)),
        ChoiceSchema::Set { min, max }
            if usize::from(min) == candidate_count && usize::from(max) == candidate_count =>
        {
            let indices = (0..candidate_count).map(|i| i as u16).collect();
            Some(BridgeAction::Set(indices))
        }
        ChoiceSchema::Ordered { min, max } if min == 1 && max == 1 && candidate_count == 1 => {
            Some(BridgeAction::Ordered(vec![0]))
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } => {
            if budget < 0 || min_each < 0 || max_each < min_each {
                return None;
            }
            let len = candidate_count as i64;
            let minimum = i64::from(min_each) * len;
            let maximum = i64::from(max_each) * len;
            let total = i64::from(budget);
            if total < minimum || (!allow_unused && total > maximum) {
                return None;
            }
            let amount = if candidate_count == 1 && !allow_unused {
                budget
            } else if total == minimum || min_each == max_each {
                min_each
            } else if !allow_unused && total == maximum {
                max_each
            } else {
                return None;
            };
            Some(BridgeAction::Allocate(
                (0..candidate_count).map(|i| (i as u16, amount)).collect(),
            ))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_only_strictly_forced_choices() {
        assert_eq!(
            try_fold_forced(ChoiceSchema::Option, 1),
            Some(BridgeAction::Option(0))
        );
        assert_eq!(try_fold_forced(ChoiceSchema::Option, 2), None);
        assert_eq!(
            try_fold_forced(ChoiceSchema::Set { min: 2, max: 2 }, 2),
            Some(BridgeAction::Set(vec![0, 1]))
        );
        // Optional set (min=0) must never be folded.
        assert_eq!(
            try_fold_forced(ChoiceSchema::Set { min: 0, max: 2 }, 2),
            None
        );
        // Multi-item Ordered must never be folded because order carries semantics.
        assert_eq!(
            try_fold_forced(ChoiceSchema::Ordered { min: 2, max: 2 }, 2),
            None
        );
        assert_eq!(
            try_fold_forced(ChoiceSchema::Ordered { min: 1, max: 1 }, 1),
            Some(BridgeAction::Ordered(vec![0]))
        );
    }

    #[test]
    fn allocate_folds_only_the_unique_feasible_integer_assignment() {
        for (len, budget, min_each, max_each, unused, expected) in [
            (1, 3, 0, 4, false, Some(3)),
            (2, 2, 1, 3, true, Some(1)),
            (3, 9, 2, 2, true, Some(2)),
            (3, 6, 2, 2, false, Some(2)),
            (2, 4, 0, 2, false, Some(2)),
            (2, 0, 0, 2, true, Some(0)),
            (2, 4, 0, 2, true, None),
            (2, 3, 0, 2, false, None),
            (1, 3, 0, 4, true, None),
            (0, 0, 0, 2, false, None),
            (1, 3, 0, 2, false, None),
            (1, 0, 1, 2, false, None),
            (2, 8, 4, 3, false, None),
            (2, 5, 2, 2, false, None),
            (2, 3, 2, 2, true, None),
            (2, i32::MAX, i32::MAX, i32::MAX, true, None),
            (2, 0, -1, 0, false, None),
        ] {
            let schema = ChoiceSchema::Allocate {
                budget,
                min_each,
                max_each,
                allow_unused: unused,
            };
            let indices: Vec<_> = (0..len).map(|index| index as u16).collect();
            let action = try_fold_forced(schema, len);
            let expected = expected.map(|value| {
                let allocation: Vec<_> = indices.iter().map(|&index| (index, value)).collect();
                assert!(schema.accepts_allocation(&indices, &allocation));
                BridgeAction::Allocate(allocation)
            });
            assert_eq!(action, expected, "{schema:?}, {len}");
        }
    }
}
