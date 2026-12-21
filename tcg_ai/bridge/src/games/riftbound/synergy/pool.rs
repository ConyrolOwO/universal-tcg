//! Per-token public pool aggregation scalars (`partner_visible`, `partner_deck_mass`, `exposure`).
//!
//! Strictly obeys V7 F0 privacy constraints:
//! - `partner_deck_mass` uses only viewer's own remaining registered main-deck inventory (never deck order).
//! - `exposure` includes opponent remaining unseen deck probability mass ONLY when
//!   `world.decklist_visibility == OppDecklistVisibility::KnownToViewer`; in closed-list mode
//!   opponent deck contribution is strictly `0.0`.

use std::collections::BTreeMap;

use tcg_core::CardDefId;

use crate::common::features::{OppDecklistVisibility, TokenKind, UniversalWorldIr};

use super::{
    dynamic::FrameSynergyContext,
    sidecar::{LoadedSynergySidecar, syn_bits},
};

const STACK_CAP: usize = 64;

/// Stack-backed remaining unseen own main-deck `(card_def, remaining_copies)` inventory.
pub struct OwnDeckRemaining {
    stack: [(u32, u16); STACK_CAP],
    len: usize,
    overflow: Vec<(u32, u16)>,
}

impl OwnDeckRemaining {
    /// Build viewer's remaining unseen main-deck counts from `world.own_pool` if present,
    /// otherwise from viewer's registered `own_main_counts` minus viewer's own visible/accounted
    /// physical card copies in `world.tokens` (never inspecting `SeatZone::Deck` order).
    pub fn from_world(
        world: &UniversalWorldIr,
        own_main_counts: Option<&BTreeMap<CardDefId, u16>>,
    ) -> Self {
        let mut out = Self {
            stack: [(0, 0); STACK_CAP],
            len: 0,
            overflow: Vec::new(),
        };
        if let Some(pool) = &world.own_pool {
            for (&def, &cnt) in pool {
                if cnt > 0 {
                    out.push(def, cnt);
                }
            }
            return out;
        }
        let Some(main_counts) = own_main_counts else {
            return out;
        };
        for (&def, &cnt) in main_counts {
            if cnt > 0 {
                out.push(def.0, cnt);
            }
        }
        // Deduct viewer's own accounted copies already visible in `world.tokens`
        // (Hand, Base, Battlefield, Champion, Graveyard, Banish/Temporary, ChainItem, and viewer's own concealed slots).
        for tok in &world.tokens {
            if !matches!(tok.header.kind, TokenKind::Card | TokenKind::ChainItem) {
                continue;
            }
            if !tok.entity.is_own || tok.entity.is_resource_card {
                continue;
            }
            let Some(def) = tok.header.definition else {
                continue;
            };
            out.decrement_one(def);
        }
        out
    }

    #[inline]
    fn push(&mut self, def: u32, cnt: u16) {
        if self.len < STACK_CAP {
            self.stack[self.len] = (def, cnt);
            self.len += 1;
        } else {
            self.overflow.push((def, cnt));
        }
    }

    #[inline]
    fn decrement_one(&mut self, target_def: u32) {
        if let Ok(pos) = self.stack[..self.len].binary_search_by_key(&target_def, |&(d, _)| d) {
            self.stack[pos].1 = self.stack[pos].1.saturating_sub(1);
            return;
        }
        if let Some(entry) = self.overflow.iter_mut().find(|(d, _)| *d == target_def) {
            entry.1 = entry.1.saturating_sub(1);
        }
    }

    #[inline]
    pub fn entries(&self) -> impl Iterator<Item = (u32, u16)> + '_ {
        self.stack[..self.len]
            .iter()
            .copied()
            .chain(self.overflow.iter().copied())
            .filter(|&(_, cnt)| cnt > 0)
    }
}

/// Populate the first 3 scalars `[partner_visible, partner_deck_mass, exposure]` into `scalars`.
pub fn compute_pool_scalars(
    ctx: &FrameSynergyContext,
    world: &UniversalWorldIr,
    sidecar: &LoadedSynergySidecar,
    own_rem: &OwnDeckRemaining,
    scalars: &mut [[f32; 5]],
) {
    debug_assert_eq!(scalars.len(), ctx.num_tokens);
    if ctx.active.is_empty() {
        return;
    }

    let own_deck_left = world.players[0].deck_left;
    let own_deck_denom = if own_deck_left > 0 {
        f32::from(own_deck_left)
    } else {
        0.0
    };

    let opp_open_deck = world.decklist_visibility == OppDecklistVisibility::KnownToViewer
        && world.players[1].deck_left > 0
        && !world.opp_pool.is_empty();
    let opp_deck_denom = if opp_open_deck {
        f32::from(world.players[1].deck_left)
    } else {
        0.0
    };

    for item in &ctx.active {
        if !item.is_own_or_neutral {
            continue;
        }
        let cur_def = CardDefId(item.def);

        // 1. `partner_visible`: count of visible own public entities `j != i` sharing `SAME_SEAT_RELATIONS`
        //    (causal or specific edges count full 1.0; generic non-specific MODIFIES-only count 0.5).
        let mut partner_vis = 0.0f32;
        for other in &ctx.active {
            if other.token_idx == item.token_idx || !other.is_own_strict {
                continue;
            }
            let other_def = CardDefId(other.def);
            let bits = sidecar.bits(cur_def, other_def);
            if bits & syn_bits::SAME_SEAT_RELATIONS != 0 {
                if (bits & syn_bits::CAUSAL_SAME_SEAT_RELATIONS != 0)
                    || sidecar.is_specific_same_seat_synergy(cur_def, other_def)
                {
                    partner_vis += 1.0;
                } else {
                    partner_vis += 0.5;
                }
            }
        }

        // 2. `partner_deck_mass`: remaining copies of `SAME_SEAT_RELATIONS` partners in own unseen deck / max(1, own_deck_left).
        let partner_deck_mass = if own_deck_denom > 0.0 {
            let mut copies = 0u32;
            for (d, cnt) in own_rem.entries() {
                if sidecar.is_same_seat_synergy(cur_def, CardDefId(d)) {
                    copies += u32::from(cnt);
                }
            }
            (copies as f32 / own_deck_denom).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 3. `exposure`: visible opponent board/stack entities with `ANSWERS_FWD` to `cur_def`
        //    + (ONLY when `KnownToViewer`) opponent unseen deck answer probability mass.
        let mut opp_vis_answers = 0u32;
        for other in &ctx.active {
            if other.is_opp_board_or_stack && sidecar.answers(CardDefId(other.def), cur_def) {
                opp_vis_answers += 1;
            }
        }
        let opp_deck_mass = if opp_open_deck {
            let mut ans_copies = 0u32;
            for (&d, &cnt) in &world.opp_pool {
                if cnt > 0 && sidecar.answers(CardDefId(d), cur_def) {
                    ans_copies += u32::from(cnt);
                }
            }
            (ans_copies as f32 / opp_deck_denom).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let row = &mut scalars[item.token_idx];
        row[0] = partner_vis;
        row[1] = partner_deck_mass;
        row[2] = (opp_vis_answers as f32) + opp_deck_mass;
    }
}
