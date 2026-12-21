//! Zero-sandbox, stack-allocated bounded DFS (`combo_depth <= 4`) and SCC loop indicator (`on_loop`).
//!
//! Strictly uses static costs from `UniversalWorldIr` (`quotes`, `activation_quotes`, `curr_cost`,
//! `available_resources`) and public card entities — never clones `Duel`/`Session` or calls sandbox.

use tcg_core::CardDefId;

use crate::common::features::UniversalWorldIr;

use super::{
    dynamic::{ActiveCardToken, FrameSynergyContext},
    pool::OwnDeckRemaining,
    sidecar::LoadedSynergySidecar,
};

const MAX_DFS_EDGES: usize = 4;
const POOL_STACK_CAP: usize = 64;

#[derive(Clone, Copy)]
struct AffordableNode {
    token_idx: usize,
    def: u32,
    cost: u32,
}

#[inline]
fn static_action_cost(item: &ActiveCardToken, world: &UniversalWorldIr) -> Option<u32> {
    if item.is_battlefield {
        // Public battlefields on board trigger passively at 0 energy cost.
        return item.is_own_or_neutral.then_some(0);
    }
    if !item.is_own_strict {
        return None;
    }
    let ent = &world.tokens[item.token_idx].entity;
    if ent.is_on_chain {
        return Some(0);
    }
    if item.on_board {
        // On-board permanents trigger passively at 0 cost; if only usable via paid activation,
        // passive triggers still resolve at 0 cost when downstream of an event.
        return Some(0);
    }
    if item.in_hand {
        let min_play = ent.quotes.iter().map(|q| q.0).min();
        if let Some(c) = min_play {
            return Some(c);
        }
        if ent.can_afford == Some(true) {
            return Some(ent.curr_cost.max(0) as u32);
        }
        return None;
    }
    // Graveyard / Banish / Temporary own cards are only directly actionable if an activation or play quote exists.
    let min_play = ent.quotes.iter().map(|q| q.0).min();
    let min_act = ent.activation_quotes.iter().map(|(_, q)| q.0).min();
    match (min_play, min_act) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[inline]
fn is_dfs_edge(sidecar: &LoadedSynergySidecar, curr: u32, next: u32) -> bool {
    let a = CardDefId(curr);
    let b = CardDefId(next);
    sidecar.is_specific_same_seat_synergy(a, b) || sidecar.is_causal_same_seat_synergy(a, b)
}

fn bounded_dfs(
    sidecar: &LoadedSynergySidecar,
    pool: &[AffordableNode],
    curr_def: u32,
    rem_energy: u32,
    used_tokens: &mut [usize; MAX_DFS_EDGES + 1],
    used_defs: &mut [u32; MAX_DFS_EDGES + 1],
    visited_len: usize,
) -> usize {
    let edges_walked = visited_len - 1;
    if edges_walked >= MAX_DFS_EDGES {
        return MAX_DFS_EDGES;
    }
    let mut best = edges_walked;
    for node in pool {
        if node.cost > rem_energy
            || used_tokens[..visited_len].contains(&node.token_idx)
            || used_defs[..visited_len].contains(&node.def)
        {
            continue;
        }
        if !is_dfs_edge(sidecar, curr_def, node.def) {
            continue;
        }
        used_tokens[visited_len] = node.token_idx;
        used_defs[visited_len] = node.def;
        let cand = bounded_dfs(
            sidecar,
            pool,
            node.def,
            rem_energy - node.cost,
            used_tokens,
            used_defs,
            visited_len + 1,
        );
        if cand > best {
            best = cand;
            if best >= MAX_DFS_EDGES {
                return MAX_DFS_EDGES;
            }
        }
    }
    best
}

/// Populate the final 2 scalars `[combo_depth, on_loop]` (indices `3` and `4`) into `scalars`.
///
/// - `combo_depth`: normalized to `[0.0, 1.0]` (`edges_walked / 4.0`, `edges_walked in 0..=4`).
/// - `on_loop`: `1.0` if the card has a `syn_bits::LOOP` constructive edge with any visible own
///   public entity or any remaining card in viewer's own unseen deck, else `0.0`.
pub fn compute_dfs_scalars(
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

    let available_energy = world.players[0].available_resources;
    let mut pool_stack = [AffordableNode {
        token_idx: 0,
        def: 0,
        cost: 0,
    }; POOL_STACK_CAP];
    let mut pool_len = 0usize;
    let mut start_costs = [u32::MAX; POOL_STACK_CAP];

    for (k, item) in ctx.active.iter().enumerate() {
        if let Some(cost) = static_action_cost(item, world)
            && cost <= available_energy
        {
            if k < POOL_STACK_CAP {
                start_costs[k] = cost;
            }
            if pool_len < POOL_STACK_CAP {
                pool_stack[pool_len] = AffordableNode {
                    token_idx: item.token_idx,
                    def: item.def,
                    cost,
                };
                pool_len += 1;
            }
        }
    }
    let pool = &pool_stack[..pool_len];

    for (k, item) in ctx.active.iter().enumerate() {
        if !item.is_own_or_neutral {
            continue;
        }
        let cur_def = CardDefId(item.def);

        // 4. `combo_depth` in `[0.0, 1.0]` (`0..=4` hops / 4.0)
        let start_cost = if k < POOL_STACK_CAP {
            start_costs[k]
        } else {
            static_action_cost(item, world).unwrap_or(u32::MAX)
        };
        let combo_depth = if start_cost <= available_energy && !pool.is_empty() {
            let mut used_tokens = [0usize; MAX_DFS_EDGES + 1];
            let mut used_defs = [0u32; MAX_DFS_EDGES + 1];
            used_tokens[0] = item.token_idx;
            used_defs[0] = item.def;
            let max_edges = bounded_dfs(
                sidecar,
                pool,
                item.def,
                available_energy - start_cost,
                &mut used_tokens,
                &mut used_defs,
                1,
            );
            (max_edges as f32) * 0.25
        } else {
            0.0
        };

        // 5. `on_loop`: `1.0` if `LOOP` constructive edge exists with any visible own entity or own deck card.
        let mut has_loop = false;
        for other in &ctx.active {
            if other.token_idx != item.token_idx
                && other.is_own_strict
                && sidecar.is_same_seat_loop(cur_def, CardDefId(other.def))
            {
                has_loop = true;
                break;
            }
        }
        if !has_loop {
            for (d, _) in own_rem.entries() {
                if sidecar.is_same_seat_loop(cur_def, CardDefId(d)) {
                    has_loop = true;
                    break;
                }
            }
        }

        let row = &mut scalars[item.token_idx];
        row[3] = combo_depth;
        row[4] = if has_loop { 1.0 } else { 0.0 };
    }
}
