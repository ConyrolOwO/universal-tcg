//! Cross-game Rayon parallel environment pool and contiguous batch packing helpers.

use rayon::prelude::*;

use super::schema::{
    CAND_FEAT_DIM, ChoiceMeta, DECK_TRACKER_FEAT_DIM, ENTITY_FEAT_DIM, GLOBAL_DIM,
    HISTORY_FEAT_DIM, MAX_CANDIDATES, MAX_DECK_TRACKER, MAX_ENTITIES, MAX_HISTORY, MAX_PRIV_TOKENS,
    OPP_BELIEF_SLOTS, PRIV_FEAT_DIM, PrivilegedObsFrame, PublicObsFrame,
};

/// Contiguous Structure-of-Arrays public batch ready for zero-copy handoff to NumPy/PyTorch.
#[derive(Clone, Debug)]
pub struct PublicObsBatch {
    pub batch_size: usize,
    pub global_feat: Vec<f32>,          // [B, 96]
    pub entity_card_id: Vec<u16>,       // [B, 96]
    pub entity_num_feat: Vec<f32>,      // [B, 96, 48]
    pub entity_mask: Vec<bool>,         // [B, 96]
    pub rel_edge_type: Vec<u8>,         // [B, 96, 96]
    pub history_card_id: Vec<u16>,      // [B, 32]
    pub history_feat: Vec<f32>,         // [B, 32, 24]
    pub history_mask: Vec<bool>,        // [B, 32]
    pub deck_tracker_card_id: Vec<u16>, // [B, 48]
    pub deck_tracker_feat: Vec<f32>,    // [B, 48, 16]
    pub deck_tracker_mask: Vec<bool>,   // [B, 48]
    pub cand_card_id: Vec<u16>,         // [B, 64]
    pub cand_feat: Vec<f32>,            // [B, 64, 40]
    pub cand_src_ptr: Vec<i16>,         // [B, 64]
    pub cand_dst_ptr: Vec<i16>,         // [B, 64]
    pub cand_mask: Vec<bool>,           // [B, 64]
    pub choice_meta: Vec<ChoiceMeta>,   // [B]
}

impl PublicObsBatch {
    pub fn from_frames(frames: &[PublicObsFrame]) -> Self {
        Self::from_frame_refs(frames.iter())
    }

    pub fn from_frame_refs<'a>(frames: impl ExactSizeIterator<Item = &'a PublicObsFrame>) -> Self {
        let b = frames.len();
        let mut batch = Self {
            batch_size: b,
            global_feat: vec![0.0; b * GLOBAL_DIM],
            entity_card_id: vec![0; b * MAX_ENTITIES],
            entity_num_feat: vec![0.0; b * MAX_ENTITIES * ENTITY_FEAT_DIM],
            entity_mask: vec![false; b * MAX_ENTITIES],
            rel_edge_type: vec![0; b * MAX_ENTITIES * MAX_ENTITIES],
            history_card_id: vec![0; b * MAX_HISTORY],
            history_feat: vec![0.0; b * MAX_HISTORY * HISTORY_FEAT_DIM],
            history_mask: vec![false; b * MAX_HISTORY],
            deck_tracker_card_id: vec![0; b * MAX_DECK_TRACKER],
            deck_tracker_feat: vec![0.0; b * MAX_DECK_TRACKER * DECK_TRACKER_FEAT_DIM],
            deck_tracker_mask: vec![false; b * MAX_DECK_TRACKER],
            cand_card_id: vec![0; b * MAX_CANDIDATES],
            cand_feat: vec![0.0; b * MAX_CANDIDATES * CAND_FEAT_DIM],
            cand_src_ptr: vec![-1; b * MAX_CANDIDATES],
            cand_dst_ptr: vec![-1; b * MAX_CANDIDATES],
            cand_mask: vec![false; b * MAX_CANDIDATES],
            choice_meta: Vec::with_capacity(b),
        };
        for (i, frame) in frames.enumerate() {
            batch.global_feat[i * GLOBAL_DIM..(i + 1) * GLOBAL_DIM]
                .copy_from_slice(&frame.global_feat);
            batch.entity_card_id[i * MAX_ENTITIES..(i + 1) * MAX_ENTITIES]
                .copy_from_slice(&frame.entity_card_id);
            let e_stride = MAX_ENTITIES * ENTITY_FEAT_DIM;
            batch.entity_num_feat[i * e_stride..(i + 1) * e_stride]
                .copy_from_slice(&frame.entity_num_feat);
            batch.entity_mask[i * MAX_ENTITIES..(i + 1) * MAX_ENTITIES]
                .copy_from_slice(&frame.entity_mask);
            let r_stride = MAX_ENTITIES * MAX_ENTITIES;
            batch.rel_edge_type[i * r_stride..(i + 1) * r_stride]
                .copy_from_slice(&frame.rel_edge_type);
            batch.history_card_id[i * MAX_HISTORY..(i + 1) * MAX_HISTORY]
                .copy_from_slice(&frame.history_card_id);
            let h_stride = MAX_HISTORY * HISTORY_FEAT_DIM;
            batch.history_feat[i * h_stride..(i + 1) * h_stride]
                .copy_from_slice(&frame.history_feat);
            batch.history_mask[i * MAX_HISTORY..(i + 1) * MAX_HISTORY]
                .copy_from_slice(&frame.history_mask);
            batch.deck_tracker_card_id[i * MAX_DECK_TRACKER..(i + 1) * MAX_DECK_TRACKER]
                .copy_from_slice(&frame.deck_tracker_card_id);
            let d_stride = MAX_DECK_TRACKER * DECK_TRACKER_FEAT_DIM;
            batch.deck_tracker_feat[i * d_stride..(i + 1) * d_stride]
                .copy_from_slice(&frame.deck_tracker_feat);
            batch.deck_tracker_mask[i * MAX_DECK_TRACKER..(i + 1) * MAX_DECK_TRACKER]
                .copy_from_slice(&frame.deck_tracker_mask);
            batch.cand_card_id[i * MAX_CANDIDATES..(i + 1) * MAX_CANDIDATES]
                .copy_from_slice(&frame.cand_card_id);
            let c_stride = MAX_CANDIDATES * CAND_FEAT_DIM;
            batch.cand_feat[i * c_stride..(i + 1) * c_stride].copy_from_slice(&frame.cand_feat);
            batch.cand_src_ptr[i * MAX_CANDIDATES..(i + 1) * MAX_CANDIDATES]
                .copy_from_slice(&frame.cand_src_ptr);
            batch.cand_dst_ptr[i * MAX_CANDIDATES..(i + 1) * MAX_CANDIDATES]
                .copy_from_slice(&frame.cand_dst_ptr);
            batch.cand_mask[i * MAX_CANDIDATES..(i + 1) * MAX_CANDIDATES]
                .copy_from_slice(&frame.cand_mask);
            batch.choice_meta.push(frame.choice_meta);
        }
        batch
    }
}

/// Contiguous Structure-of-Arrays training-only privileged batch.
#[derive(Clone, Debug)]
pub struct PrivilegedObsBatch {
    pub batch_size: usize,
    pub priv_card_id: Vec<u16>,  // [B, 32]
    pub priv_feat: Vec<f32>,     // [B, 32, 20]
    pub priv_mask: Vec<bool>,    // [B, 32]
    pub belief_target: Vec<f32>, // [B, 24]
}

impl PrivilegedObsBatch {
    pub fn from_frames(frames: &[PrivilegedObsFrame]) -> Self {
        let b = frames.len();
        let mut batch = Self {
            batch_size: b,
            priv_card_id: vec![0; b * MAX_PRIV_TOKENS],
            priv_feat: vec![0.0; b * MAX_PRIV_TOKENS * PRIV_FEAT_DIM],
            priv_mask: vec![false; b * MAX_PRIV_TOKENS],
            belief_target: vec![0.0; b * OPP_BELIEF_SLOTS],
        };
        let p_stride = MAX_PRIV_TOKENS * PRIV_FEAT_DIM;
        for (i, frame) in frames.iter().enumerate() {
            batch.priv_card_id[i * MAX_PRIV_TOKENS..(i + 1) * MAX_PRIV_TOKENS]
                .copy_from_slice(&frame.priv_card_id);
            batch.priv_feat[i * p_stride..(i + 1) * p_stride].copy_from_slice(&frame.priv_feat);
            batch.priv_mask[i * MAX_PRIV_TOKENS..(i + 1) * MAX_PRIV_TOKENS]
                .copy_from_slice(&frame.priv_mask);
            batch.belief_target[i * OPP_BELIEF_SLOTS..(i + 1) * OPP_BELIEF_SLOTS]
                .copy_from_slice(&frame.belief_target);
        }
        batch
    }
}

/// Utility helper to run an embarrassingly parallel step across slots using Rayon.
pub fn par_map_slots<S: Send, T: Send, F: Fn(&mut S) -> T + Sync + Send>(
    slots: &mut [S],
    f: F,
) -> Vec<T> {
    slots.par_iter_mut().map(f).collect()
}
