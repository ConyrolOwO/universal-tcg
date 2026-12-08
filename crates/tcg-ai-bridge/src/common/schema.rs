//! Fixed-shape public and training-only privileged observation contracts.
//!
//! Tensor dimensions match the frozen V3 feature-engineering specification.

use serde::{Deserialize, Serialize};
use tcg_core::choice::ChoiceSchema;

/// Global scalar feature dimension per decision frame.
pub const GLOBAL_DIM: usize = 136;
/// Version identifier for the observation tensors and static card table.
pub const FEAT_ABI_VERSION: &str = "feat3";
/// Numeric feature dimension of the current ballot metadata.
pub const CHOICE_META_DIM: usize = 16;
/// Numeric feature dimension per static card definition.
pub const CARD_STRUCT_DIM: usize = 64;
/// Size of the discrete action-kind vocabulary.
pub const NUM_ACTION_KINDS: usize = 1024;
/// Maximum number of public entity tokens per decision frame.
pub const MAX_ENTITIES: usize = 96;
/// Numeric feature dimension per public entity token.
pub const ENTITY_FEAT_DIM: usize = 80;
/// Number of discrete relation edge types injected into Graph-Biased Attention.
pub const NUM_REL_EDGE_TYPES: u8 = 11;
/// Maximum number of recent public history event tokens.
pub const MAX_HISTORY: usize = 32;
/// Numeric feature dimension per history event token.
pub const HISTORY_FEAT_DIM: usize = 16;
/// Maximum number of public deck-tracker slots (24 own + 24 opponent unknown pool).
pub const MAX_DECK_TRACKER: usize = 48;
/// Opponent unknown pool slots tracked for Belief supervision.
pub const OPP_BELIEF_SLOTS: usize = 24;
/// Numeric feature dimension per deck-tracker token.
pub const DECK_TRACKER_FEAT_DIM: usize = 16;
/// Maximum number of legal candidate tokens per ballot.
pub const MAX_CANDIDATES: usize = 64;
/// Numeric feature dimension per candidate token.
pub const CAND_FEAT_DIM: usize = 32;
/// Maximum number of training-only privileged tokens (opp hand + concealed + top-4 decks).
pub const MAX_PRIV_TOKENS: usize = 32;
/// Numeric feature dimension per privileged token.
pub const PRIV_FEAT_DIM: usize = 20;

/// Special `card_def_idx` for padding slots.
pub const PAD_CARD_ID: u16 = 0;
/// Special `card_def_idx` for face-down/hidden card backs visible to the viewer.
pub const HIDDEN_BACK_CARD_ID: u16 = 1;
/// Offset applied to real `.tcgpak` `CardDefId` values so `0=PAD`, `1=HIDDEN_BACK`.
pub const CARD_ID_OFFSET: u16 = 2;

/// Discrete relation edges for the `[MAX_ENTITIES, MAX_ENTITIES]` attention bias matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum RelEdgeType {
    None = 0,
    AttachedTo = 1,
    ChainTargets = 2,
    SameBattlefield = 3,
    SameZone = 4,
    ContestOpponent = 5,
    OwnerLegend = 6,
    LinkedExile = 7,
    ChainSource = 8,
    ChainTargetSecondary = 9,
    TargetedByChain = 10,
}

/// Numeric encoding of `tcg_core::choice::ChoiceSchema` for Python/PyTorch heads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ChoiceMeta {
    /// `0=Option`, `1=Set`, `2=Ordered`, `3=Allocate`.
    pub schema_kind: u8,
    pub min_items: u16,
    pub max_items: u16,
    pub budget: i32,
    pub min_each: i32,
    pub max_each: i32,
    pub allow_unused: bool,
    pub candidate_count: u16,
    pub acting_seat: u8,
    pub done: bool,
    /// `0` = ongoing/draw, `1` = seat 0 won, `2` = seat 1 won, `-1` = aborted/error.
    pub winner_code: i8,
}

impl ChoiceMeta {
    pub fn from_schema(schema: ChoiceSchema, candidate_count: usize, acting_seat: u8) -> Self {
        let count = u16::try_from(candidate_count.min(MAX_CANDIDATES)).unwrap_or(u16::MAX);
        match schema {
            ChoiceSchema::Option => Self {
                schema_kind: 0,
                min_items: 1,
                max_items: 1,
                budget: 0,
                min_each: 0,
                max_each: 0,
                allow_unused: false,
                candidate_count: count,
                acting_seat,
                done: false,
                winner_code: 0,
            },
            ChoiceSchema::Set { min, max } => Self {
                schema_kind: 1,
                min_items: min,
                max_items: max,
                budget: 0,
                min_each: 0,
                max_each: 0,
                allow_unused: false,
                candidate_count: count,
                acting_seat,
                done: false,
                winner_code: 0,
            },
            ChoiceSchema::Ordered { min, max } => Self {
                schema_kind: 2,
                min_items: min,
                max_items: max,
                budget: 0,
                min_each: 0,
                max_each: 0,
                allow_unused: false,
                candidate_count: count,
                acting_seat,
                done: false,
                winner_code: 0,
            },
            ChoiceSchema::Allocate {
                budget,
                min_each,
                max_each,
                allow_unused,
            } => Self {
                schema_kind: 3,
                min_items: 0,
                max_items: count,
                budget,
                min_each,
                max_each,
                allow_unused,
                candidate_count: count,
                acting_seat,
                done: false,
                winner_code: 0,
            },
        }
    }

    pub fn terminal(winner_seat: Option<u8>, aborted: bool) -> Self {
        let winner_code = if aborted {
            -1
        } else {
            match winner_seat {
                Some(0) => 1,
                Some(1) => 2,
                _ => 0,
            }
        };
        Self {
            done: true,
            winner_code,
            ..Self::default()
        }
    }
}

/// Strictly public, seat-sanitized observation frame written into contiguous batch buffers.
#[derive(Clone, Debug)]
pub struct PublicObsFrame {
    pub global_feat: [f32; GLOBAL_DIM],
    pub choice_meta_feat: [f32; CHOICE_META_DIM],
    pub prompt_source_card_id: u16,
    pub prompt_source_ptr: i16,
    pub entity_card_id: [u16; MAX_ENTITIES],
    pub entity_num_feat: Vec<f32>, // MAX_ENTITIES * ENTITY_FEAT_DIM
    pub entity_mask: [bool; MAX_ENTITIES],
    pub rel_edge_type: Vec<u8>, // MAX_ENTITIES * MAX_ENTITIES
    pub history_card_id: [u16; MAX_HISTORY],
    pub history_action_kind: [u16; MAX_HISTORY],
    pub history_feat: Vec<f32>, // MAX_HISTORY * HISTORY_FEAT_DIM
    pub history_mask: [bool; MAX_HISTORY],
    pub deck_tracker_card_id: [u16; MAX_DECK_TRACKER],
    pub deck_tracker_feat: Vec<f32>, // MAX_DECK_TRACKER * DECK_TRACKER_FEAT_DIM
    pub deck_tracker_mask: [bool; MAX_DECK_TRACKER],
    pub cand_card_id: [u16; MAX_CANDIDATES],
    pub cand_action_kind: [u16; MAX_CANDIDATES],
    pub cand_feat: Vec<f32>, // MAX_CANDIDATES * CAND_FEAT_DIM
    pub cand_src_ptr: [i16; MAX_CANDIDATES],
    pub cand_dst_ptr: [i16; MAX_CANDIDATES],
    pub cand_mask: [bool; MAX_CANDIDATES],
    pub choice_meta: ChoiceMeta,
}

impl Default for PublicObsFrame {
    fn default() -> Self {
        Self {
            global_feat: [0.0; GLOBAL_DIM],
            choice_meta_feat: [0.0; CHOICE_META_DIM],
            prompt_source_card_id: PAD_CARD_ID,
            prompt_source_ptr: -1,
            entity_card_id: [PAD_CARD_ID; MAX_ENTITIES],
            entity_num_feat: vec![0.0; MAX_ENTITIES * ENTITY_FEAT_DIM],
            entity_mask: [false; MAX_ENTITIES],
            rel_edge_type: vec![RelEdgeType::None as u8; MAX_ENTITIES * MAX_ENTITIES],
            history_card_id: [PAD_CARD_ID; MAX_HISTORY],
            history_action_kind: [0; MAX_HISTORY],
            history_feat: vec![0.0; MAX_HISTORY * HISTORY_FEAT_DIM],
            history_mask: [false; MAX_HISTORY],
            deck_tracker_card_id: [PAD_CARD_ID; MAX_DECK_TRACKER],
            deck_tracker_feat: vec![0.0; MAX_DECK_TRACKER * DECK_TRACKER_FEAT_DIM],
            deck_tracker_mask: [false; MAX_DECK_TRACKER],
            cand_card_id: [PAD_CARD_ID; MAX_CANDIDATES],
            cand_action_kind: [0; MAX_CANDIDATES],
            cand_feat: vec![0.0; MAX_CANDIDATES * CAND_FEAT_DIM],
            cand_src_ptr: [-1; MAX_CANDIDATES],
            cand_dst_ptr: [-1; MAX_CANDIDATES],
            cand_mask: [false; MAX_CANDIDATES],
            choice_meta: ChoiceMeta::default(),
        }
    }
}

impl PublicObsFrame {
    /// Reset all buffers in place without reallocating heap storage.
    pub fn clear(&mut self) {
        self.global_feat.fill(0.0);
        self.choice_meta_feat.fill(0.0);
        self.prompt_source_card_id = PAD_CARD_ID;
        self.prompt_source_ptr = -1;
        self.entity_card_id.fill(PAD_CARD_ID);
        self.entity_num_feat.fill(0.0);
        self.entity_mask.fill(false);
        self.rel_edge_type.fill(RelEdgeType::None as u8);
        self.history_card_id.fill(PAD_CARD_ID);
        self.history_action_kind.fill(0);
        self.history_feat.fill(0.0);
        self.history_mask.fill(false);
        self.deck_tracker_card_id.fill(PAD_CARD_ID);
        self.deck_tracker_feat.fill(0.0);
        self.deck_tracker_mask.fill(false);
        self.cand_card_id.fill(PAD_CARD_ID);
        self.cand_action_kind.fill(0);
        self.cand_feat.fill(0.0);
        self.cand_src_ptr.fill(-1);
        self.cand_dst_ptr.fill(-1);
        self.cand_mask.fill(false);
        self.choice_meta = ChoiceMeta::default();
    }

    /// Serialize all public tensor bytes deterministically for byte-for-byte zero-leak audits.
    pub fn to_audit_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32_768);
        for &v in self.global_feat.iter().chain(&self.choice_meta_feat) {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&self.prompt_source_card_id.to_le_bytes());
        out.extend_from_slice(&self.prompt_source_ptr.to_le_bytes());
        for &v in &self.entity_card_id {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.entity_num_feat {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.entity_mask {
            out.push(u8::from(v));
        }
        out.extend_from_slice(&self.rel_edge_type);
        for &v in self.history_card_id.iter().chain(&self.history_action_kind) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.history_feat {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.history_mask {
            out.push(u8::from(v));
        }
        for &v in &self.deck_tracker_card_id {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.deck_tracker_feat {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.deck_tracker_mask {
            out.push(u8::from(v));
        }
        for &v in self.cand_card_id.iter().chain(&self.cand_action_kind) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.cand_feat {
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.cand_src_ptr {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.cand_dst_ptr {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.cand_mask {
            out.push(u8::from(v));
        }
        out.push(self.choice_meta.schema_kind);
        out.extend_from_slice(&self.choice_meta.min_items.to_le_bytes());
        out.extend_from_slice(&self.choice_meta.max_items.to_le_bytes());
        out.extend_from_slice(&self.choice_meta.budget.to_le_bytes());
        out.extend_from_slice(&self.choice_meta.min_each.to_le_bytes());
        out.extend_from_slice(&self.choice_meta.max_each.to_le_bytes());
        out.push(u8::from(self.choice_meta.allow_unused));
        out.extend_from_slice(&self.choice_meta.candidate_count.to_le_bytes());
        out.push(self.choice_meta.acting_seat);
        out.push(u8::from(self.choice_meta.done));
        out.extend_from_slice(&self.choice_meta.winner_code.to_le_bytes());
        out
    }

    /// Serialize the public observation for existing audit callers.
    pub fn digest_bytes(&self) -> Vec<u8> {
        self.to_audit_bytes()
    }
}

/// Training-only privileged observation frame (strictly forbidden in inference/search paths).
#[derive(Clone, Debug)]
pub struct PrivilegedObsFrame {
    pub priv_card_id: [u16; MAX_PRIV_TOKENS],
    pub priv_feat: Vec<f32>, // MAX_PRIV_TOKENS * PRIV_FEAT_DIM
    pub priv_mask: [bool; MAX_PRIV_TOKENS],
    pub belief_target: [f32; OPP_BELIEF_SLOTS],
}

impl Default for PrivilegedObsFrame {
    fn default() -> Self {
        Self {
            priv_card_id: [PAD_CARD_ID; MAX_PRIV_TOKENS],
            priv_feat: vec![0.0; MAX_PRIV_TOKENS * PRIV_FEAT_DIM],
            priv_mask: [false; MAX_PRIV_TOKENS],
            belief_target: [0.0; OPP_BELIEF_SLOTS],
        }
    }
}

impl PrivilegedObsFrame {
    pub fn clear(&mut self) {
        self.priv_card_id.fill(PAD_CARD_ID);
        self.priv_feat.fill(0.0);
        self.priv_mask.fill(false);
        self.belief_target.fill(0.0);
    }
}

/// Unified action submission coming from Python or a Rust agent.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BridgeAction {
    Option(u16),
    Set(Vec<u16>),
    Ordered(Vec<u16>),
    Allocate(Vec<(u16, i32)>),
    Amount(u32),
}

/// Outcome returned for one environment slot after stepping.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StepStatus {
    pub done: bool,
    pub winner_seat: Option<u8>,
    pub folded_steps: u32,
    pub total_decisions: u32,
    pub reward_seat_0: f32,
    pub reward_seat_1: f32,
    pub error: Option<String>,
}
