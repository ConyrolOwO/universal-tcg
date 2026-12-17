//! Automatic mining and deterministic replay verification of same-turn length `>= 3` causal combo chains (V7 Stage 1A.1 Module E).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tcg_core::{
    CardDefId, EntityId, SeatId,
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    duel::{CausalRecord, Duel, RiftboundSession, SessionProgress},
    setup::{OpeningProgress, PreparedOpening},
};

use crate::{
    common::schema::BridgeAction,
    riftbound::{
        adapter::{extract_choice_info, to_session_input},
        pack_store::{LoadedDeck, LoadedPack},
    },
    tactical_bot::public_board_score,
};

/// Snapshot of public board state for a seat at the start or end of a turn.
#[derive(Clone, Copy, Debug, Default)]
pub struct TurnBoardSnapshot {
    pub points_own: u32,
    pub points_opp: u32,
    pub held_sites_own: i32,
    pub held_sites_opp: i32,
    pub friendly_board_might: i32,
    pub enemy_board_units: i32,
    pub public_score: f32,
}

impl TurnBoardSnapshot {
    pub fn capture<R: RngSource + Clone>(
        duel: &Duel<'_, R>,
        pack: &LoadedPack,
        actor: SeatId,
    ) -> Self {
        let opp = SeatId::new(1 - actor.index()).unwrap_or(actor);
        let points_own = duel.turn().scores().points(actor).unwrap_or(0);
        let points_opp = duel.turn().scores().points(opp).unwrap_or(0);
        let mut held_sites_own = 0i32;
        let mut held_sites_opp = 0i32;
        for ctrl in duel.battlefield_control() {
            if ctrl.controller == Some(actor) {
                held_sites_own += 1;
            } else if ctrl.controller == Some(opp) {
                held_sites_opp += 1;
            }
        }
        let mut friendly_board_might = 0i32;
        let mut enemy_board_units = 0i32;
        let zones = duel.zones();
        let mut board_zones = Vec::with_capacity(6);
        if let Some(b0) = zones.owned(actor, tcg_riftbound::setup::SeatZone::Base) {
            board_zones.push(b0);
        }
        if let Some(b1) = zones.owned(opp, tcg_riftbound::setup::SeatZone::Base) {
            board_zones.push(b1);
        }
        board_zones.extend_from_slice(&zones.fields);
        if let Some(extra) = zones.additional_battlefield(duel.world()) {
            board_zones.push(extra);
        }
        for z in board_zones {
            for &eid in duel.world().members(z).into_iter().flatten() {
                let Some(eref) = duel.world().bind_entity(eid) else {
                    continue;
                };
                let Some(state) = duel.world().entity(eid) else {
                    continue;
                };
                if !pack.quick_meta(state.definition).is_unit {
                    continue;
                }
                if state.controller == actor {
                    let m = pack
                        .might_stat
                        .and_then(|stat| duel.derived_stat(eref, stat))
                        .unwrap_or_else(|| i32::from(pack.quick_meta(state.definition).might));
                    friendly_board_might += m.max(0);
                } else {
                    enemy_board_units += 1;
                }
            }
        }
        let public_score = public_board_score(duel, pack, actor);
        Self {
            points_own,
            points_opp,
            held_sites_own,
            held_sites_opp,
            friendly_board_might,
            enemy_board_units,
            public_score,
        }
    }
}

/// Measured board / score / might / kill / control delta across the combo turn.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ComboTurnSwing {
    pub points_delta: i32,
    pub net_held_sites_delta: i32,
    pub friendly_might_delta: i32,
    pub enemy_units_delta: i32,
    pub enemy_answers_count: usize,
    pub public_board_score_delta: f32,
    pub won_on_turn: bool,
}

impl ComboTurnSwing {
    pub fn compute(
        before: TurnBoardSnapshot,
        after: TurnBoardSnapshot,
        enemy_answers_count: usize,
        won_on_turn: bool,
    ) -> Self {
        let points_delta = (after.points_own as i32) - (before.points_own as i32);
        let net_before = before.held_sites_own - before.held_sites_opp;
        let net_after = after.held_sites_own - after.held_sites_opp;
        let net_held_sites_delta = net_after - net_before;
        let friendly_might_delta = after.friendly_board_might - before.friendly_board_might;
        let enemy_units_delta = after.enemy_board_units - before.enemy_board_units;
        let public_board_score_delta = after.public_score - before.public_score;
        Self {
            points_delta,
            net_held_sites_delta,
            friendly_might_delta,
            enemy_units_delta,
            enemy_answers_count,
            public_board_score_delta,
            won_on_turn,
        }
    }

    pub fn is_meaningful(&self) -> bool {
        self.won_on_turn
            || self.points_delta >= 1
            || self.net_held_sites_delta >= 1
            || (self.enemy_answers_count >= 1 && self.enemy_units_delta <= -1)
            || self.friendly_might_delta >= 4
            || self.public_board_score_delta >= 3.5
    }

    pub fn swing_magnitude(&self) -> f32 {
        let win_bonus = if self.won_on_turn { 25.0 } else { 0.0 };
        win_bonus
            + (self.points_delta.max(0) as f32) * 6.0
            + (self.net_held_sites_delta.max(0) as f32) * 2.5
            + (self.enemy_answers_count as f32) * 1.8
            + (self.friendly_might_delta.max(0) as f32) * 0.5
            + (self.public_board_score_delta.max(0.0)) * 0.25
    }
}

/// Target root decision frame reached after replaying `mulligan_actions` + `replay_actions_to_start`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MinedTargetFrame {
    pub decision_index: usize,
    pub turn: u32,
    pub actor_seat: u8,
    pub request_id: u32,
    pub phase_debug: String,
    pub legal_candidate_count: usize,
}

/// One directed causal step in a mined same-turn combo chain.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MinedCausalHop {
    pub hop_index: usize,
    pub relation: String,
    pub cause_card: String,
    pub target_card: String,
    pub detail: String,
}

/// Complete deterministic combo regression problem exported to JSON.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MinedComboProblem {
    pub problem_id: String,
    pub split: String,
    pub pack_sha256: String,
    pub deck_0_id: String,
    pub deck_1_id: String,
    pub seed: u64,
    pub starting_seat: u8,
    pub mulligan_actions: [Vec<u16>; 2],
    pub replay_actions_to_start: Vec<BridgeAction>,
    pub target_frame: MinedTargetFrame,
    /// Number of cards/nodes in the chain (`edge_count + 1`, always `>= 4` for `edge_count >= 3` or `>= 3` nodes).
    pub chain_node_count: usize,
    /// Number of directed causal hops in the chain (`>= 3`).
    pub chain_edge_count: usize,
    pub distinct_cards_in_chain: usize,
    pub chain_cards: Vec<String>,
    pub causal_hops: Vec<MinedCausalHop>,
    pub swing: ComboTurnSwing,
}

/// Dataset envelope written to `auto_mined_combos_{tournament,ood}.json`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MinedComboDataset {
    pub split: String,
    pub pack_sha256: String,
    pub games_scanned: usize,
    pub total_qualifying_turn_chains_observed: usize,
    pub exported_unique_problems: usize,
    /// Distribution of `chain_edge_count` across exported problems (`"3" -> count`, `"4" -> count`, ...).
    pub edge_length_distribution: BTreeMap<String, usize>,
    /// Distribution of `chain_node_count` across exported problems (`"4" -> count`, `"5" -> count`, ...).
    pub node_length_distribution: BTreeMap<String, usize>,
    pub replay_self_check_sampled: usize,
    pub replay_self_check_passed: usize,
    pub replay_self_check_pass_rate: f64,
    pub problems: Vec<MinedComboProblem>,
}

/// Active turn window tracked inside a single simulated game.
pub struct ActiveTurnWindow {
    pub turn: u32,
    pub actor: SeatId,
    pub target_frame: MinedTargetFrame,
    pub start_action_len: usize,
    pub start_ledger_len: usize,
    pub before: TurnBoardSnapshot,
    pub pre_existing_static_pairs: HashSet<(EntityId, EntityId)>,
}

#[derive(Clone, Copy)]
struct RawTurnEdge {
    rel: &'static str,
    cause_entity: EntityId,
    cause_card: CardDefId,
    cause_actor: SeatId,
    target_entity: EntityId,
    target_card: CardDefId,
    detail_event: Option<tcg_core::events::EventKind>,
    detail_str: &'static str,
}

/// Extract at most one best causal chain of **`chain_edge_count >= 3`** (`>= 4` causal nodes, `>= 3` distinct cards)
/// from a completed turn window if accompanied by a meaningful state swing.
#[allow(clippy::too_many_arguments)]
pub fn extract_turn_combo_candidate<R: RngSource + Clone>(
    window: &ActiveTurnWindow,
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    pack_sha256_hex: &str,
    deck_0_id: &str,
    deck_1_id: &str,
    seed: u64,
    starting_seat: u8,
    mulligan_actions: &[Vec<u16>; 2],
    recorded_actions: &[BridgeAction],
) -> Option<(String, f32, MinedComboProblem)> {
    let ledger = duel.causal_ledger()?;
    let records = ledger.records();
    if window.start_ledger_len >= records.len() {
        return None;
    }
    let slice = &records[window.start_ledger_len..];

    let mut edges: Vec<RawTurnEdge> = Vec::new();
    let mut seen_turn_edges: HashSet<(&'static str, EntityId, EntityId)> = HashSet::new();
    let mut enemy_answers_count = 0usize;

    for &rec in slice {
        match rec {
            CausalRecord::IntentEvent(_) => {}
            CausalRecord::Trigger(t) => {
                if t.turn != window.turn {
                    continue;
                }
                let key = ("TRIGGERS", t.cause.source.entity, t.triggered_entity.entity);
                if seen_turn_edges.insert(key) {
                    edges.push(RawTurnEdge {
                        rel: "TRIGGERS",
                        cause_entity: t.cause.source.entity,
                        cause_card: t.cause_card,
                        cause_actor: t.cause.actor,
                        target_entity: t.triggered_entity.entity,
                        target_card: t.triggered_card,
                        detail_event: Some(t.event_kind),
                        detail_str: "",
                    });
                }
            }
            CausalRecord::Modify(m) => {
                if m.turn != window.turn {
                    continue;
                }
                if m.is_static
                    && window
                        .pre_existing_static_pairs
                        .contains(&(m.cause_entity.entity, m.target_entity.entity))
                {
                    continue;
                }
                let key = ("MODIFIES", m.cause_entity.entity, m.target_entity.entity);
                if seen_turn_edges.insert(key) {
                    edges.push(RawTurnEdge {
                        rel: "MODIFIES",
                        cause_entity: m.cause_entity.entity,
                        cause_card: m.cause_card,
                        cause_actor: m.cause_actor,
                        target_entity: m.target_entity.entity,
                        target_card: m.target_card,
                        detail_event: None,
                        detail_str: if m.is_static {
                            "static_aura"
                        } else {
                            "runtime_modifier"
                        },
                    });
                }
            }
            CausalRecord::Answer(a) => {
                if a.turn != window.turn {
                    continue;
                }
                if a.cause.actor == window.actor {
                    enemy_answers_count += 1;
                }
                let key = ("ANSWERS", a.cause.source.entity, a.target_entity.entity);
                if seen_turn_edges.insert(key) {
                    edges.push(RawTurnEdge {
                        rel: "ANSWERS",
                        cause_entity: a.cause.source.entity,
                        cause_card: a.cause_card,
                        cause_actor: a.cause.actor,
                        target_entity: a.target_entity.entity,
                        target_card: a.target_card,
                        detail_event: None,
                        detail_str: a.kind,
                    });
                }
            }
        }
    }

    if edges.len() < 3 {
        return None;
    }

    let won_on_turn = duel.turn().winner() == Some(window.actor);
    let after = TurnBoardSnapshot::capture(duel, pack, window.actor);
    let swing = ComboTurnSwing::compute(window.before, after, enemy_answers_count, won_on_turn);
    if !swing.is_meaningful() {
        return None;
    }

    // Dynamic programming over chronological DAG edges to find the longest simple entity causal chain
    // `e_0 -> e_1 -> e_2 -> ... -> e_k` initiated by `window.actor` (`k >= 3` edges, `k + 1 >= 4` nodes).
    // Cap edge scan at 64 per turn so DP stays O(1) bounded.
    let m = edges.len().min(64);
    let mut best_paths: Vec<Vec<usize>> = (0..m)
        .map(|i| {
            if edges[i].cause_actor == window.actor {
                vec![i]
            } else {
                Vec::new()
            }
        })
        .collect();

    for j in 0..m {
        for i in 0..j {
            if best_paths[i].is_empty() {
                continue;
            }
            // Chronological physical entity continuation: target entity of hop `i` becomes cause entity of hop `j`,
            // without revisiting any earlier entity in the simple path.
            if edges[i].target_entity != edges[j].cause_entity {
                continue;
            }
            let next_target = edges[j].target_entity;
            let creates_entity_cycle = best_paths[i].iter().any(|&idx| {
                edges[idx].cause_entity == next_target || edges[idx].target_entity == next_target
            });
            if creates_entity_cycle {
                continue;
            }
            if best_paths[i].len() + 1 > best_paths[j].len() {
                let mut candidate = best_paths[i].clone();
                candidate.push(j);
                best_paths[j] = candidate;
            }
        }
    }

    let best = best_paths
        .into_iter()
        .filter(|path| {
            if path.len() < 3 {
                return false;
            }
            let mut distinct_cards: HashSet<CardDefId> = HashSet::with_capacity(path.len() + 1);
            distinct_cards.insert(edges[path[0]].cause_card);
            for &idx in path {
                distinct_cards.insert(edges[idx].target_card);
            }
            distinct_cards.len() >= 3
        })
        .max_by_key(|path| path.len())?;

    let mut chain_cards = Vec::with_capacity(best.len() + 1);
    let mut distinct_set = HashSet::with_capacity(best.len() + 1);
    let first_card = pack.card_ids[edges[best[0]].cause_card.0 as usize].clone();
    distinct_set.insert(first_card.clone());
    chain_cards.push(first_card);

    let mut causal_hops = Vec::with_capacity(best.len());
    for (hop_index, &edge_idx) in best.iter().enumerate() {
        let e = edges[edge_idx];
        let cause_card = pack.card_ids[e.cause_card.0 as usize].clone();
        let target_card = pack.card_ids[e.target_card.0 as usize].clone();
        distinct_set.insert(target_card.clone());
        chain_cards.push(target_card.clone());
        let detail = if let Some(ev_kind) = e.detail_event {
            duel.event_name(ev_kind).unwrap_or("event").to_owned()
        } else {
            e.detail_str.to_owned()
        };
        causal_hops.push(MinedCausalHop {
            hop_index,
            relation: e.rel.to_owned(),
            cause_card,
            target_card,
            detail,
        });
    }

    let signature = causal_hops
        .iter()
        .map(|h| format!("{}-[{}]->{}", h.cause_card, h.relation, h.target_card))
        .collect::<Vec<_>>()
        .join(" => ");

    let score = (best.len() as f32) * 10.0 + swing.swing_magnitude();
    let problem = MinedComboProblem {
        problem_id: String::new(),
        split: String::new(),
        pack_sha256: pack_sha256_hex.to_owned(),
        deck_0_id: deck_0_id.to_owned(),
        deck_1_id: deck_1_id.to_owned(),
        seed,
        starting_seat,
        mulligan_actions: mulligan_actions.clone(),
        replay_actions_to_start: recorded_actions[..window.start_action_len].to_vec(),
        target_frame: window.target_frame.clone(),
        chain_node_count: chain_cards.len(),
        chain_edge_count: causal_hops.len(),
        distinct_cards_in_chain: distinct_set.len(),
        chain_cards,
        causal_hops,
        swing,
    };
    Some((signature, score, problem))
}

/// Replay a mined combo problem from scratch (`seed` + `mulligan_actions` + `replay_actions_to_start`)
/// and assert that it reaches the exact `target_frame` without error.
pub fn verify_mined_combo_replay(
    pack: &LoadedPack,
    decks_by_id: &HashMap<String, &LoadedDeck>,
    problem: &MinedComboProblem,
) -> Result<(), String> {
    let deck_0 = decks_by_id
        .get(&problem.deck_0_id)
        .ok_or_else(|| format!("missing deck_0 '{}'", problem.deck_0_id))?;
    let deck_1 = decks_by_id
        .get(&problem.deck_1_id)
        .ok_or_else(|| format!("missing deck_1 '{}'", problem.deck_1_id))?;

    let prepared = PreparedOpening::new(&pack.view, [&deck_0.spec, &deck_1.spec])
        .map_err(|e| format!("PreparedOpening failed: {e}"))?;
    let mut opening = prepared
        .start(None, Xoshiro256PlusPlus::from_seed(problem.seed))
        .map_err(|e| format!("opening.start failed: {e}"))?;

    for (step, indices) in problem.mulligan_actions.iter().enumerate() {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            return Err(format!("expected mulligan step {step}"));
        };
        let handles = opening
            .observe(actor)
            .and_then(|view| {
                let cands = view.candidates()?;
                indices
                    .iter()
                    .map(|&idx| cands.get(usize::from(idx))?.subject)
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| format!("failed to resolve mulligan handles at step {step}"))?;
        opening
            .submit_mulligan(actor, request_id, &handles)
            .map_err(|e| format!("submit_mulligan failed at step {step}: {e}"))?;
    }

    let entry = opening
        .into_beginning()
        .ok_or_else(|| "opening.into_beginning returned None".to_owned())?;
    if entry.first.index() != problem.starting_seat {
        return Err(format!(
            "starting_seat mismatch: actual {} != expected {}",
            entry.first.index(),
            problem.starting_seat
        ));
    }

    let duel = Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules))
        .map_err(|e| format!("Duel::from_prepared failed: {e}"))?;
    let mut session = RiftboundSession::new(duel);

    for (idx, action) in problem.replay_actions_to_start.iter().enumerate() {
        let req = match session
            .advance()
            .map_err(|e| format!("replay advance error at step {idx}: {e}"))?
        {
            SessionProgress::Choice(req) => req,
            SessionProgress::Finished { winner } => {
                return Err(format!(
                    "replay unexpectedly finished early at step {idx} (winner={winner:?})"
                ));
            }
        };
        let input = to_session_input(&session, req, action);
        session
            .submit(req.actor, req.request, &input)
            .map_err(|e| format!("replay submit error at step {idx} ({action:?}): {e}"))?;
    }

    let req = match session
        .advance()
        .map_err(|e| format!("target_frame advance error: {e}"))?
    {
        SessionProgress::Choice(req) => req,
        SessionProgress::Finished { winner } => {
            return Err(format!(
                "replay finished instead of reaching target_frame (winner={winner:?})"
            ));
        }
    };

    let actual_turn = session.duel().turn().turn();
    let actual_actor = req.actor.index();
    let actual_req_id = req.request.get();
    let actual_cands = session
        .observe(req.actor)
        .map_or(0, |view| extract_choice_info(&view, Some(req)).1);

    if actual_turn != problem.target_frame.turn
        || actual_actor != problem.target_frame.actor_seat
        || actual_req_id != problem.target_frame.request_id
        || actual_cands != problem.target_frame.legal_candidate_count
    {
        return Err(format!(
            "target_frame mismatch for {}: actual(turn={}, actor={}, req={}, cands={}) != expected(turn={}, actor={}, req={}, cands={})",
            problem.problem_id,
            actual_turn,
            actual_actor,
            actual_req_id,
            actual_cands,
            problem.target_frame.turn,
            problem.target_frame.actor_seat,
            problem.target_frame.request_id,
            problem.target_frame.legal_candidate_count,
        ));
    }

    Ok(())
}
