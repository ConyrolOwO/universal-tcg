//! Whitelist-only Canonical Micro-Action Folding with auditable native trace logging.
//!
//! Only strictly zero-information, zero-strategic-choice forced steps are folded:
//! 1. `ChoiceSchema::Option` with exactly 1 legal candidate.
//! 2. `ChoiceSchema::Set { min, max }` where `min == max == candidate_count`.
//! 3. `ChoiceSchema::Ordered { min, max }` where `min == max == 1 == candidate_count`.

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
    /// Record every native submission (both folded and model-chosen) for replay auditing.
    pub record_trace: bool,
    /// Safety cap on consecutive folded micro-steps per agent turn.
    pub max_consecutive_folds: u32,
}

impl Default for FoldingConfig {
    fn default() -> Self {
        Self {
            fold_forced_single: true,
            record_trace: false,
            max_consecutive_folds: 64,
        }
    }
}

/// Inspect a legal choice schema and candidate count; return `Some(action)` iff
/// there is mathematically only one legal strategic submission.
pub fn try_fold_forced(schema: ChoiceSchema, candidate_count: usize) -> Option<BridgeAction> {
    match schema {
        ChoiceSchema::Option if candidate_count == 1 => Some(BridgeAction::Option(0)),
        ChoiceSchema::Set { min, max }
            if usize::from(min) == candidate_count && usize::from(max) == candidate_count =>
        {
            let indices: Vec<u16> = (0..candidate_count)
                .map(|i| u16::try_from(i).unwrap_or(u16::MAX))
                .collect();
            Some(BridgeAction::Set(indices))
        }
        ChoiceSchema::Ordered { min, max } if min == 1 && max == 1 && candidate_count == 1 => {
            Some(BridgeAction::Ordered(vec![0]))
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
}
