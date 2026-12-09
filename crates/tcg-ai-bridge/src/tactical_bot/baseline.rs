//! Frozen V2 decision and evaluation functions for the paired regression.

use super::{TacticalPersona, rand_unit_f32};
use crate::{
    common::schema::{BridgeAction, MAX_CANDIDATES},
    riftbound::{adapter::extract_choice_info, pack_store::LoadedPack},
};
use tcg_core::{
    SeatId,
    choice::ChoiceSchema,
    observation::CandidateAction,
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_riftbound::{
    ballots::{PriorityActionKind, PriorityResponse},
    duel::{Duel, PriorityPrompt, RiftboundSession, SessionPhase, SessionRequest},
    legend_resources::LEGEND_RESOURCE_ACTION,
    movement::RouteRule,
    priority::Window,
    resources::RuneActionKind,
    setup::SeatZone,
};
/// Public-only universal board score from `viewer`'s perspective (strictly zero hidden info!).
pub fn public_board_score<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    viewer: SeatId,
) -> f32 {
    if let Some(winner) = duel.turn().winner() {
        return if winner == viewer { 1000.0 } else { -1000.0 };
    }
    let opp = SeatId::new(1 - viewer.index()).unwrap_or(viewer);
    let scores = duel.turn().scores();
    let own_pts = scores.points(viewer).unwrap_or(0) as f32;
    let opp_pts = scores.points(opp).unwrap_or(0) as f32;

    let mut bf_delta = 0.0_f32;
    for field in duel.battlefield_control() {
        match field.controller {
            Some(c) if c == viewer => bf_delta += 1.0,
            Some(_) => bf_delta -= 1.0,
            None => {}
        }
    }

    let mut might_delta = 0.0_f32;
    let mut unit_delta = 0.0_f32;
    let mut rune_delta = 0.0_f32;
    let mut hand_cnt = 0.0_f32;
    if let Some(view) = duel.observe(viewer) {
        let zones = duel.zones();
        if let Some(hz) = zones.owned(viewer, SeatZone::Hand) {
            hand_cnt = f32::from(view.zone_total(hz).unwrap_or(0));
        }
        for seat in [viewer, opp] {
            let sign = if seat == viewer { 1.0 } else { -1.0 };
            if let Some(rz) = zones.owned(seat, SeatZone::Runes) {
                rune_delta += sign * f32::from(view.zone_total(rz).unwrap_or(0));
            }
            if let Some(bz) = zones.owned(seat, SeatZone::Base)
                && let Some(cards) = view.cards_in(bz)
            {
                for c in cards {
                    let meta = pack.quick_meta(c.definition);
                    if meta.is_unit {
                        unit_delta += sign;
                        might_delta += sign * f32::from(meta.might);
                    }
                }
            }
        }
        for field in duel.battlefield_control() {
            if let Some(cards) = view.cards_in(field.site) {
                for c in cards {
                    let sign = if c.controller == viewer { 1.0 } else { -1.0 };
                    let meta = pack.quick_meta(c.definition);
                    if meta.is_unit {
                        unit_delta += sign * 1.15;
                        might_delta += sign * f32::from(meta.might) * 1.15;
                    }
                }
            }
        }
    }

    (own_pts - opp_pts) * 6.0
        + bf_delta * 2.2
        + might_delta * 0.35
        + unit_delta * 0.45
        + rune_delta * 0.65
        + hand_cnt * 0.20
}

/// Choose a legal `BridgeAction` in native candidate index space using the frozen V2 1-ply teacher.
#[cfg(test)]
pub fn select_tactical_action<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    request: SessionRequest,
    persona: &TacticalPersona,
    temperature: f32,
    epsilon: f32,
    bot_rng: &mut Xoshiro256PlusPlus,
) -> BridgeAction {
    let count = session
        .observe(request.actor)
        .map_or(0, |view| extract_choice_info(&view, Some(request)).1)
        .min(MAX_CANDIDATES);
    let native: [u16; MAX_CANDIDATES] = std::array::from_fn(|i| i as u16);
    select_tactical_action_public(
        session,
        pack,
        request,
        persona,
        temperature,
        epsilon,
        bot_rng,
        &native[..count],
    )
}

/// Choose a legal `BridgeAction` in the slot's public candidate index space (`cand_to_native`)
/// using the frozen V2 heuristics and 1-ply `Duel::clone()` lookahead.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_tactical_action_public<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    request: SessionRequest,
    persona: &TacticalPersona,
    temperature: f32,
    epsilon: f32,
    bot_rng: &mut Xoshiro256PlusPlus,
    cand_to_native: &[u16],
) -> BridgeAction {
    let Some(view) = session.observe(request.actor) else {
        return BridgeAction::Option(0);
    };
    let (schema, len) = extract_choice_info(&view, Some(request));
    if len == 0 {
        return match schema {
            ChoiceSchema::Set { .. } => BridgeAction::Set(Vec::new()),
            ChoiceSchema::Ordered { .. } => BridgeAction::Ordered(Vec::new()),
            ChoiceSchema::Allocate { .. } => BridgeAction::Allocate(Vec::new()),
            ChoiceSchema::Option => BridgeAction::Option(0),
        };
    }

    match schema {
        ChoiceSchema::Option => {
            let Some(cands) = view.candidates() else {
                return BridgeAction::Option(0);
            };
            let public_len = cand_to_native.len().min(MAX_CANDIDATES);
            if public_len <= 1 {
                return BridgeAction::Option(0);
            }

            // ε-uniform exploration for Stage 1 diversity
            if epsilon > 0.0 && rand_unit_f32(bot_rng) < epsilon {
                let idx = (bot_rng.next_u64().unwrap_or(0) as usize) % public_len;
                return BridgeAction::Option(u16::try_from(idx).unwrap_or(0));
            }

            let in_priority = matches!(request.phase, SessionPhase::Priority(_));
            let window = session.duel().turn().priority().window();
            let in_main = in_priority && matches!(window, Window::Main(_));
            let holds_reaction = in_main
                && persona.hold_reaction_bonus > 0.0
                && has_reaction_in_hand(session.duel(), pack, request.actor, &view);

            let mut scores: Vec<f32> = cand_to_native[..public_len]
                .iter()
                .map(|&native_idx| {
                    cands
                        .get(usize::from(native_idx))
                        .map_or(f32::NEG_INFINITY, |c| {
                            score_option_candidate(
                                session.duel(),
                                pack,
                                request.actor,
                                c,
                                &view,
                                persona,
                                in_priority,
                                in_main,
                                holds_reaction,
                            )
                        })
                })
                .collect();

            // Optional 1-ply `Duel::clone()` lookahead (`~1 µs/clone`) on main/showdown priority choices.
            if persona.use_clone_lookahead
                && persona.lookahead_weight > 0.0
                && let SessionPhase::Priority(PriorityPrompt::Choice {
                    request: prio_req, ..
                }) = request.phase
            {
                let base_board = public_board_score(session.duel(), pack, request.actor);
                let mut order: Vec<usize> = (0..public_len).collect();
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                for &pub_idx in order.iter().take(12) {
                    let native_idx = cand_to_native[pub_idx];
                    let mut probe = session.duel().clone();
                    let resp = PriorityResponse {
                        request: prio_req,
                        option: native_idx,
                    };
                    if probe
                        .submit_priority(request.actor, resp, |_, _| RouteRule::default())
                        .is_ok()
                    {
                        let delta = public_board_score(&probe, pack, request.actor) - base_board;
                        scores[pub_idx] += delta.clamp(-8.0, 20.0) * persona.lookahead_weight;
                    }
                }
            }

            let chosen = if temperature > 1e-4 {
                sample_softmax(&scores, temperature, bot_rng)
            } else {
                scores
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            };
            BridgeAction::Option(u16::try_from(chosen).unwrap_or(0))
        }
        ChoiceSchema::Set { .. } => BridgeAction::Set(select_group(
            session,
            request,
            matches!(request.phase, SessionPhase::Move),
        )),
        ChoiceSchema::Ordered { .. } => {
            BridgeAction::Ordered(select_group(session, request, false))
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            ..
        } => {
            let mut remaining = budget.saturating_sub(min_each.saturating_mul(len as i32));
            let mut pairs = Vec::with_capacity(len);
            let span = max_each.saturating_sub(min_each).max(0);
            for i in 0..len {
                let extra = remaining.clamp(0, span);
                remaining = remaining.saturating_sub(extra);
                pairs.push((u16::try_from(i).unwrap_or(0), min_each + extra));
            }
            BridgeAction::Allocate(pairs)
        }
    }
}

fn select_group<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    prefer_more: bool,
) -> Vec<u16> {
    let mut picked = Vec::new();
    loop {
        let (mask, can_stop) = session.set_prefix_legality(request, &picked, MAX_CANDIDATES);
        if can_stop && !prefer_more {
            return picked;
        }
        let Some(index) = mask.iter().position(|&legal| legal) else {
            return if can_stop { picked } else { Vec::new() };
        };
        picked.push(u16::try_from(index).expect("candidate limit fits in u16"));
    }
}

fn has_reaction_in_hand<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    actor: SeatId,
    view: &tcg_riftbound::duel::DuelObservation<'_>,
) -> bool {
    let Some(hz) = duel.zones().owned(actor, SeatZone::Hand) else {
        return false;
    };
    view.cards_in(hz).is_some_and(|cards| {
        cards
            .iter()
            .any(|c| pack.quick_meta(c.definition).is_reaction)
    })
}

#[allow(clippy::too_many_arguments)]
fn score_option_candidate<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    actor: SeatId,
    cand: &CandidateAction,
    view: &tcg_riftbound::duel::DuelObservation<'_>,
    persona: &TacticalPersona,
    in_priority: bool,
    in_main: bool,
    holds_reaction: bool,
) -> f32 {
    let subject_meta = cand
        .subject
        .and_then(|h| duel.visible_choice_entity(actor, h))
        .and_then(|e| duel.world().resolve_entity(e))
        .map(|st| pack.quick_meta(st.definition));

    let mut score = match cand.kind {
        k if k == PriorityActionKind::Move as u16 => {
            let mut base = 5.4 * persona.move_weight;
            // Bonus when moving toward an uncontrolled or opponent-controlled battlefield.
            if let Some(field) = duel
                .battlefield_control()
                .iter()
                .find(|f| u16::from(f.site.0) == cand.aux)
            {
                if field.controller != Some(actor) {
                    base += 1.4;
                } else {
                    base -= 0.4;
                }
            }
            base
        }
        k if k == PriorityActionKind::PlayUnit as u16 => {
            let might_bonus = subject_meta.map_or(0.0, |m| f32::from(m.might) * 0.20);
            4.8 * persona.unit_weight + might_bonus
        }
        k if k == PriorityActionKind::PlayGear as u16 => 4.4 * persona.gear_weight,
        k if k == PriorityActionKind::ActivateGear as u16 => 4.0 * persona.gear_weight,
        k if k == PriorityActionKind::PlaySpell as u16 => {
            let mut s = 3.8 * persona.spell_weight;
            // Universal reaction restraint: avoid burning pure Reaction spells in empty Main Phase.
            if in_main && subject_meta.is_some_and(|m| m.is_reaction) {
                s -= 1.8;
            }
            s
        }
        k if k == PriorityActionKind::Hide as u16 => 3.1 * persona.hide_weight,
        // Cards auto-pay from live runes & legend resources when cast; never proactively
        // float or self-recycle runes above Pass/EndTurn inside normal Priority windows!
        k if k == LEGEND_RESOURCE_ACTION => {
            if in_priority {
                -0.8
            } else {
                1.6 * persona.legend_weight
            }
        }
        k if k == RuneActionKind::Exhaust as u16 => {
            if in_priority {
                -0.5
            } else {
                2.5
            }
        }
        k if k == RuneActionKind::Recycle as u16 => {
            if in_priority {
                -3.5
            } else {
                0.6
            }
        }
        k if k == PriorityActionKind::Pass as u16 => {
            let mut s = 1.1 * persona.pass_weight;
            if holds_reaction {
                s += persona.hold_reaction_bonus;
            }
            s
        }
        k if k == PriorityActionKind::EndTurn as u16 => {
            let mut s = 0.6 * persona.pass_weight;
            if holds_reaction {
                s += persona.hold_reaction_bonus * 0.85;
            }
            s
        }
        _ => 2.0,
    };

    // Mild cost-efficiency preference when playing on-curve cards.
    if let Some(cost) = view.priority_cost(cand.cost_ref)
        && (cand.kind == PriorityActionKind::PlayUnit as u16
            || cand.kind == PriorityActionKind::PlaySpell as u16
            || cand.kind == PriorityActionKind::PlayGear as u16)
    {
        score += (cost.energy as f32).min(6.0) * 0.12;
    }

    score
}

fn sample_softmax(scores: &[f32], temperature: f32, rng: &mut Xoshiro256PlusPlus) -> usize {
    let inv_t = 1.0 / temperature.max(1e-4);
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights = Vec::with_capacity(scores.len());
    let mut sum = 0.0_f32;
    for &s in scores {
        let w = ((s - max_s) * inv_t).clamp(-30.0, 0.0).exp();
        sum += w;
        weights.push(w);
    }
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }
    let mut r = rand_unit_f32(rng) * sum;
    for (i, w) in weights.into_iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    scores.len().saturating_sub(1)
}
