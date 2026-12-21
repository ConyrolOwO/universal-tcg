//! Per-frame public dynamic pairwise synergy edge matrix (`syn_bitmask_u16`) and zero-sandbox `NOW` bit.
//!
//! Strictly operates on the seat-projected [`UniversalWorldIr`] and already-enumerated candidate legal
//! action paths. Never touches `Session`/`Duel`, never invokes `PublicSanitizedSandbox`, and forces all
//! face-down concealed, opponent-hand, unknown-deck, rune, and non-card tokens to zero rows/columns.

use crate::{
    common::features::{MAX_TOKENS, Relation, TokenKind, UniversalWorldIr, Verb, ZoneTopology},
    riftbound::feat4::Symbol,
};

use super::sidecar::{LoadedSynergySidecar, syn_bits};

/// Compact classification of a single token in [`UniversalWorldIr`] for `feat4.1` synergy computation.
#[derive(Clone, Copy, Debug)]
pub struct ActiveCardToken {
    pub token_idx: usize,
    pub def: u32,
    pub is_own_or_neutral: bool,
    pub is_own_strict: bool,
    pub is_opp_board_or_stack: bool,
    pub in_hand: bool,
    pub on_board: bool,
    pub is_battlefield: bool,
}

/// Pre-extracted public frame token metadata shared across `dynamic.rs`, `pool.rs`, and `dfs.rs`.
pub struct FrameSynergyContext {
    pub num_tokens: usize,
    pub active: Vec<ActiveCardToken>,
    /// Prompt-source eligible token indices (`is_prompt_source == true`), typically 0 or 1.
    pub prompt_sources: [usize; 4],
    pub prompt_source_len: usize,
    /// Fast `token_idx -> Option<u32>` lookup for `0..num_tokens` (stack array for `<= MAX_TOKENS`).
    eligible_lut_stack: [bool; MAX_TOKENS],
    eligible_lut_extra: Vec<bool>,
}

impl FrameSynergyContext {
    /// Extract public card entities from `world` in a single `O(N)` pass.
    pub fn from_world(
        world: &UniversalWorldIr,
        sidecar: &LoadedSynergySidecar,
        rune_mask: &[bool],
    ) -> Self {
        let n = world.tokens.len();
        let mut hand_zones = [0usize; 8];
        let mut hand_len = 0usize;
        let mut board_zones = [0usize; 16];
        let mut board_len = 0usize;
        let mut temp_zones = [0usize; 8];
        let mut temp_len = 0usize;

        for (i, tok) in world.tokens.iter().enumerate() {
            match tok.header.kind {
                TokenKind::Hand if hand_len < hand_zones.len() => {
                    hand_zones[hand_len] = i;
                    hand_len += 1;
                }
                TokenKind::Base | TokenKind::Battlefield | TokenKind::LegendChampion
                    if board_len < board_zones.len() =>
                {
                    board_zones[board_len] = i;
                    board_len += 1;
                }
                TokenKind::Temporary if temp_len < temp_zones.len() => {
                    temp_zones[temp_len] = i;
                    temp_len += 1;
                }
                _ => {}
            }
        }

        let in_zone_mask = 1u16 << (Relation::InZone as u8);
        let in_any_zone = |idx: usize, zones: &[usize]| -> bool {
            zones
                .iter()
                .any(|&z| world.relations.get(idx, z) & in_zone_mask != 0)
        };

        let mut active = Vec::with_capacity(n.min(64));
        let mut prompt_sources = [0usize; 4];
        let mut prompt_source_len = 0usize;
        let mut eligible_lut_stack = [false; MAX_TOKENS];
        let mut eligible_lut_extra = if n > MAX_TOKENS {
            vec![false; n - MAX_TOKENS]
        } else {
            Vec::new()
        };

        for (i, tok) in world.tokens.iter().enumerate() {
            let kind = tok.header.kind;
            if !matches!(
                kind,
                TokenKind::Card | TokenKind::Battlefield | TokenKind::ChainItem
            ) {
                continue;
            }
            if tok.entity.is_face_down_hidden || tok.entity.is_resource_card {
                continue;
            }
            let Some(def) = tok.header.definition else {
                continue;
            };
            let def_idx = def as usize;
            if def_idx >= sidecar.card_count || rune_mask.get(def_idx).copied().unwrap_or(false) {
                continue;
            }

            let in_hand = kind == TokenKind::Card && in_any_zone(i, &hand_zones[..hand_len]);
            let in_temp = kind == TokenKind::Card && in_any_zone(i, &temp_zones[..temp_len]);

            // Exclude opponent hand cards (even previously revealed faces) and any deck-ordered slots.
            if in_hand && !tok.entity.is_own {
                continue;
            }
            if in_temp && tok.header.topology == ZoneTopology::Ordered1D {
                continue;
            }

            let is_battlefield = kind == TokenKind::Battlefield;
            let on_board = is_battlefield
                || (kind == TokenKind::Card && in_any_zone(i, &board_zones[..board_len]));
            let (is_own_strict, is_own_or_neutral, is_opp_board_or_stack) = if is_battlefield {
                let ctrl = tok.entity.controller_is_own;
                (ctrl == Some(true), ctrl != Some(false), ctrl == Some(false))
            } else {
                let own = tok.entity.is_own || tok.entity.is_prompt_source;
                let opp_threat = !own && (kind == TokenKind::ChainItem || on_board);
                (own, own, opp_threat)
            };

            if i < MAX_TOKENS {
                eligible_lut_stack[i] = true;
            } else {
                eligible_lut_extra[i - MAX_TOKENS] = true;
            }
            if tok.entity.is_prompt_source && prompt_source_len < prompt_sources.len() {
                prompt_sources[prompt_source_len] = i;
                prompt_source_len += 1;
            }
            active.push(ActiveCardToken {
                token_idx: i,
                def,
                is_own_or_neutral,
                is_own_strict,
                is_opp_board_or_stack,
                in_hand,
                on_board,
                is_battlefield,
            });
        }

        Self {
            num_tokens: n,
            active,
            prompt_sources,
            prompt_source_len,
            eligible_lut_stack,
            eligible_lut_extra,
        }
    }

    #[inline]
    pub fn is_eligible(&self, idx: usize) -> bool {
        if idx < MAX_TOKENS {
            idx < self.num_tokens && self.eligible_lut_stack[idx]
        } else {
            self.eligible_lut_extra
                .get(idx - MAX_TOKENS)
                .copied()
                .unwrap_or(false)
        }
    }
}

/// Build the `[N * N]` `u16` dynamic synergy matrix aligned 1:1 with `rel_bitmask_u16`.
///
/// - Non-eligible / face-down / opponent-hand / unknown-deck rows & columns and diagonal `i == i` are strictly `0`.
/// - Bit 10 (`syn_bits::NOW`) is set without any sandbox execution by reusing `(source, target)` pointer
///   pairs from already-enumerated `legal_paths` whenever `(src, dst)` carries a static relation bit.
pub fn build_dynamic_syn_bitmask(
    ctx: &FrameSynergyContext,
    sidecar: &LoadedSynergySidecar,
    legal_paths: Option<&[Vec<Symbol>]>,
) -> Vec<u16> {
    let n = ctx.num_tokens;
    let mut mat = vec![0u16; n * n];
    if ctx.active.len() < 2 {
        return mat;
    }

    let card_count = sidecar.card_count;
    let table = &sidecar.matrix;
    for a in &ctx.active {
        let out_row = a.token_idx * n;
        let tbl_row = (a.def as usize) * card_count;
        for b in &ctx.active {
            if a.token_idx != b.token_idx {
                mat[out_row + b.token_idx] = table[tbl_row + (b.def as usize)] & !syn_bits::NOW;
            }
        }
    }

    let Some(paths) = legal_paths else {
        return mat;
    };

    let prompt_srcs = &ctx.prompt_sources[..ctx.prompt_source_len];
    for path in paths {
        let Some(Symbol::Verb(verb)) = path.first() else {
            continue;
        };
        if matches!(
            verb,
            Verb::Stop
                | Verb::Pass
                | Verb::EndTurn
                | Verb::HideOrSet
                | Verb::ResourceTap
                | Verb::ResourceRecycle
                | Verb::DeclineOrSkip
                | Verb::MulliganSwap
        ) {
            continue;
        }

        let mut ptrs = [0usize; 8];
        let mut ptr_len = 0usize;
        for sym in &path[1..] {
            if let Symbol::Pointer(key) = sym
                && ctx.is_eligible(key.index)
                && !ptrs[..ptr_len].contains(&key.index)
                && ptr_len < ptrs.len()
            {
                ptrs[ptr_len] = key.index;
                ptr_len += 1;
            }
        }
        if ptr_len == 0 {
            continue;
        }

        // 1. Explicit `(source_token, target_token)` pointer pairs inside a single legal sequence
        //    (e.g. Play/Move to Battlefield, EquipOrAttach gear to host, Attack/Block, SelectTarget [subj, tgt]).
        if ptr_len >= 2 {
            let src = ptrs[0];
            let src_row = src * n;
            for &dst in &ptrs[1..ptr_len] {
                if dst != src && (mat[src_row + dst] & syn_bits::ANY_STATIC_RELATION != 0) {
                    mat[src_row + dst] |= syn_bits::NOW;
                }
            }
        }

        // 2. Prompt-sourced target/choice resolution (`is_prompt_source` -> legal target pointers).
        if !prompt_srcs.is_empty() {
            for &src in prompt_srcs {
                let src_row = src * n;
                for &dst in &ptrs[..ptr_len] {
                    if dst != src && (mat[src_row + dst] & syn_bits::ANY_STATIC_RELATION != 0) {
                        mat[src_row + dst] |= syn_bits::NOW;
                    }
                }
            }
        }
    }

    mat
}
