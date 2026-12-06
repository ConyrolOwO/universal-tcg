//! Stockfish-style position analysis protocol exported for `tcg-ui`.

use serde::{Deserialize, Serialize};

/// Blunder classification derived from `played_action_delta`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlunderGrade {
    Best,
    Good,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl BlunderGrade {
    pub fn from_delta(delta: f32) -> Self {
        let loss = -delta;
        if loss <= 0.02 {
            Self::Best
        } else if loss <= 0.05 {
            Self::Good
        } else if loss <= 0.12 {
            Self::Inaccuracy
        } else if loss <= 0.22 {
            Self::Mistake
        } else {
            Self::Blunder
        }
    }
}

/// Analysis statistics for one legal root candidate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateAnalysis {
    pub candidate_index: u16,
    pub label: String,
    pub prior_prob: f32,
    pub visit_share: f32,
    pub q_mean: f32,
    pub q_std: f32,
    pub risk_adjusted_score: f32,
    pub principal_variation: Vec<String>,
}

/// Opponent hidden-card belief entry for the `tcg-ui` belief heatmap.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CardBelief {
    pub card_slug: String,
    pub prob_in_hand: f32,
    pub affordable_now: bool,
}

/// Complete Stockfish-style analysis snapshot for a single public decision point.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AnalyzePositionResponse {
    pub request_id: String,
    pub viewer_seat: u8,
    pub budget_profile: String,
    pub simulations_completed: u32,
    pub worlds_sampled: u32,
    pub elapsed_ms: u64,
    pub public_winrate: f32,
    pub search_winrate: f32,
    pub winrate_std_across_worlds: f32,
    pub played_action_delta: Option<f32>,
    pub blunder_grade: Option<BlunderGrade>,
    pub top_candidates: Vec<CandidateAnalysis>,
    pub opponent_hand_belief: Vec<CardBelief>,
}
