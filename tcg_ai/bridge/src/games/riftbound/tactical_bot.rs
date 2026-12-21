//! Stage 1 zero-API-cost universal Riftbound tactical evaluator with global playstyle personas
//! and optional `~1 µs` 1-ply `Duel::clone()` lookahead.
//!
//! **ZERO CARD-SLUG HARDCODING**:
//! Uses strictly universal Riftbound principles (points race to 8, battlefield control, public
//! board might/units, reaction restraint, universal curve mulligan, and 4 orthogonal global
//! playstyle personas + softmax temperature / ε exploration) so Stage 1 warms up Value/Belief
//! heads without overfitting or collapsing Stage 2 exploration entropy.

use serde::{Deserialize, Serialize};
use tcg_core::{
    SeatId, ZoneId,
    choice::ChoiceSchema,
    observation::{CandidateAction, OpaqueHandle},
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    ballots::{PriorityActionKind, PriorityResponse},
    duel::{Duel, DuelObservation, PriorityPrompt, RiftboundSession, SessionPhase, SessionRequest},
    legend_resources::LEGEND_RESOURCE_ACTION,
    movement::RouteRule,
    priority::Window,
    resources::RuneActionKind,
    setup::{OpeningView, READY, SeatZone},
};

mod heuristics;
use heuristics::Board;

pub(crate) mod baseline;
#[cfg(test)]
mod tests;

use crate::{
    common::schema::{BridgeAction, MAX_CANDIDATES},
    riftbound::{adapter::extract_choice_info, pack_store::LoadedPack},
};

fn default_one() -> f32 {
    1.0
}
fn default_mulligan_cost() -> u8 {
    3
}

/// One orthogonal global playstyle persona consumed by the universal Stage 1 tactical engine.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TacticalPersona {
    pub name: String,
    #[serde(default = "default_one")]
    pub unit_weight: f32,
    #[serde(default = "default_one")]
    pub spell_weight: f32,
    #[serde(default = "default_one")]
    pub hide_weight: f32,
    #[serde(default = "default_one")]
    pub gear_weight: f32,
    #[serde(default = "default_one")]
    pub legend_weight: f32,
    #[serde(default = "default_one")]
    pub move_weight: f32,
    #[serde(default = "default_one")]
    pub pass_weight: f32,
    #[serde(default)]
    pub hold_reaction_bonus: f32,
    #[serde(default)]
    pub use_clone_lookahead: bool,
    #[serde(default)]
    pub lookahead_weight: f32,
    #[serde(default = "default_mulligan_cost")]
    pub mulligan_max_cost: u8,
}

impl Default for TacticalPersona {
    fn default() -> Self {
        Self {
            name: "balanced".to_owned(),
            unit_weight: 1.15,
            spell_weight: 1.05,
            hide_weight: 1.00,
            gear_weight: 1.10,
            legend_weight: 1.15,
            move_weight: 1.25,
            pass_weight: 0.90,
            hold_reaction_bonus: 0.50,
            use_clone_lookahead: false,
            lookahead_weight: 0.0,
            mulligan_max_cost: 3,
        }
    }
}

/// Top-level YAML container for `games/riftbound/configs/stage1_personas.yaml`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PersonaSuite {
    pub personas: Vec<TacticalPersona>,
}

impl PersonaSuite {
    pub fn from_yaml(yaml_text: &str) -> Result<Self, String> {
        let suite: Self = serde_saphyr::from_str(yaml_text)
            .map_err(|e| format!("invalid stage1_personas YAML: {e}"))?;
        if suite.personas.is_empty() {
            return Err("stage1_personas YAML must contain at least one persona".to_owned());
        }
        Ok(suite)
    }

    /// Built-in 4 orthogonal Stage 1 personas used when no external YAML is loaded.
    pub fn default_suite() -> Self {
        Self {
            personas: vec![
                TacticalPersona {
                    name: "tempo_aggro".to_owned(),
                    unit_weight: 1.45,
                    spell_weight: 0.95,
                    hide_weight: 0.65,
                    gear_weight: 1.00,
                    legend_weight: 1.05,
                    move_weight: 1.55,
                    pass_weight: 0.70,
                    hold_reaction_bonus: 0.0,
                    use_clone_lookahead: false,
                    lookahead_weight: 0.0,
                    mulligan_max_cost: 3,
                },
                TacticalPersona {
                    name: "reactive_hold".to_owned(),
                    unit_weight: 0.95,
                    spell_weight: 1.25,
                    hide_weight: 0.95,
                    gear_weight: 1.05,
                    legend_weight: 1.25,
                    move_weight: 1.05,
                    pass_weight: 1.30,
                    hold_reaction_bonus: 1.60,
                    use_clone_lookahead: false,
                    lookahead_weight: 0.0,
                    mulligan_max_cost: 3,
                },
                TacticalPersona {
                    name: "ability_hidden".to_owned(),
                    unit_weight: 1.00,
                    spell_weight: 1.00,
                    hide_weight: 1.75,
                    gear_weight: 1.45,
                    legend_weight: 1.55,
                    move_weight: 1.15,
                    pass_weight: 0.95,
                    hold_reaction_bonus: 0.80,
                    use_clone_lookahead: false,
                    lookahead_weight: 0.0,
                    mulligan_max_cost: 3,
                },
                TacticalPersona {
                    name: "balanced_lookahead".to_owned(),
                    unit_weight: 1.15,
                    spell_weight: 1.10,
                    hide_weight: 1.10,
                    gear_weight: 1.15,
                    legend_weight: 1.20,
                    move_weight: 1.25,
                    pass_weight: 0.90,
                    hold_reaction_bonus: 0.60,
                    use_clone_lookahead: true,
                    lookahead_weight: 1.20,
                    mulligan_max_cost: 3,
                },
            ],
        }
    }
}

/// Public-only universal board score from `viewer`'s perspective (strictly zero hidden info!).
pub fn public_board_score<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    viewer: SeatId,
) -> f32 {
    if let Some(winner) = duel.turn().winner() {
        return if winner == viewer { 1000.0 } else { -1000.0 };
    }
    let Some(view) = duel.observe(viewer) else {
        return 0.0;
    };
    let board = Board::new(duel, pack, viewer, &view);
    let unit_score: f32 = board
        .fighters
        .iter()
        .filter(|unit| unit.health > 0)
        .map(|unit| {
            let sign = if unit.controller == viewer { 1.0 } else { -1.0 };
            sign * (0.45 + 0.23 * unit.might as f32 + 0.16 * unit.health as f32)
        })
        .sum();
    let zones = duel.zones();
    let count = |seat, zone| {
        zones
            .owned(seat, zone)
            .and_then(|z| view.zone_total(z))
            .map_or(0.0, f32::from)
    };
    let rune_delta = count(viewer, SeatZone::Runes) - count(board.opponent, SeatZone::Runes);
    (board.points[0] as f32 - board.points[1] as f32) * 6.0
        + (board.held[0] as f32 - board.held[1] as f32) * 2.2
        + unit_score
        + rune_delta * 0.65
        + count(viewer, SeatZone::Hand) * 0.20
}

/// Universal curve-based mulligan: replace up to 2 opening cards above `max_cost` energy.
pub fn select_mulligan_handles(
    view: &OpeningView<'_>,
    pack: &LoadedPack,
    hand_zone: tcg_core::ZoneId,
    max_cost: u8,
) -> Vec<OpaqueHandle> {
    let Some(cands) = view.candidates() else {
        return Vec::new();
    };
    let Some(hand) = view.cards_in(hand_zone) else {
        return Vec::new();
    };
    let mut ranked: Vec<(u8, OpaqueHandle)> = cands
        .iter()
        .filter_map(|cand| {
            let h = cand.subject?;
            let card = hand.iter().find(|c| c.handle == h)?;
            let e = pack.quick_meta(card.definition).energy;
            (e > max_cost).then_some((e, h))
        })
        .collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
    ranked.into_iter().take(2).map(|(_, h)| h).collect()
}

/// Choose a legal action in the native candidate index space.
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
    select_tactical_action_with_policy(
        session,
        pack,
        request,
        persona,
        temperature,
        epsilon,
        bot_rng,
        &native[..count],
    )
    .action
}

pub(crate) struct TacticalSelection {
    pub action: BridgeAction,
    pub policy_probs: [f32; MAX_CANDIDATES],
    pub is_random_explore: bool,
}

impl TacticalSelection {
    fn without_policy(action: BridgeAction) -> Self {
        Self {
            action,
            policy_probs: [0.0; MAX_CANDIDATES],
            is_random_explore: false,
        }
    }
}

/// Label options in the representative index space before applying ε exploration.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_tactical_action_with_policy<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    request: SessionRequest,
    persona: &TacticalPersona,
    temperature: f32,
    epsilon: f32,
    bot_rng: &mut Xoshiro256PlusPlus,
    cand_to_native: &[u16],
) -> TacticalSelection {
    let Some(view) = session.observe(request.actor) else {
        return TacticalSelection::without_policy(BridgeAction::Option(0));
    };
    let (schema, len) = extract_choice_info(&view, Some(request));
    let candidates = view.candidates().unwrap_or_default();
    let duel = session.duel();
    let board = Board::new(duel, pack, request.actor, &view);
    let selected = session.public_prompt_context(request.actor);
    let action = match schema {
        ChoiceSchema::Option => {
            let count = cand_to_native.len().min(MAX_CANDIDATES);
            if count == 0 {
                return TacticalSelection::without_policy(BridgeAction::Option(0));
            }
            let scores = option_scores(
                duel,
                pack,
                &view,
                request,
                persona,
                &board,
                &cand_to_native[..count],
            );
            return choose_option(&scores, temperature, epsilon, bot_rng);
        }
        ChoiceSchema::Set { .. } if request.phase == SessionPhase::Move => {
            let picks = selected
                .as_ref()
                .and_then(|prompt| prompt.target_zone)
                .and_then(|target| board.choose_move(session, request, target, candidates))
                .unwrap_or_else(|| select_group(session, request));
            BridgeAction::Set(picks)
        }
        ChoiceSchema::Set { .. } => BridgeAction::Set(select_group(session, request)),
        ChoiceSchema::Ordered { .. } => BridgeAction::Ordered(select_group(session, request)),
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } => {
            let targets: Vec<_> = (0..len.min(MAX_CANDIDATES))
                .map(|i| {
                    let handle = candidates.get(i)?.subject?;
                    board
                        .fighters
                        .iter()
                        .find(|fighter| fighter.handle == handle)
                        .copied()
                })
                .collect();
            BridgeAction::Allocate(heuristics::allocate(
                &targets,
                budget,
                min_each,
                max_each,
                allow_unused,
                request.actor,
            ))
        }
    };
    TacticalSelection::without_policy(action)
}

fn select_group<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
) -> Vec<u16> {
    let mut picked = Vec::new();
    loop {
        let (mask, can_stop) = session.set_prefix_legality(request, &picked, MAX_CANDIDATES);
        if can_stop {
            return picked;
        }
        let Some(index) = mask.iter().position(|&legal| legal) else {
            return Vec::new();
        };
        picked.push(index as u16);
    }
}

fn reaction_energy<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    actor: SeatId,
    view: &DuelObservation<'_>,
) -> Option<u32> {
    let hand = duel.zones().owned(actor, SeatZone::Hand)?;
    view.cards_in(hand)?
        .iter()
        .filter_map(|card| {
            let meta = pack.quick_meta(card.definition);
            (meta.is_reaction && meta.has_printed_cost).then_some(u32::from(meta.energy))
        })
        .min()
}

fn option_scores<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    view: &DuelObservation<'_>,
    request: SessionRequest,
    persona: &TacticalPersona,
    board: &Board<'_>,
    indices: &[u16],
) -> Vec<f32> {
    let actor = request.actor;
    let window = duel.turn().priority().window();
    let in_priority = matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    );
    let in_main = in_priority && matches!(window, Window::Main(_));
    let reaction = reaction_energy(duel, pack, actor, view);
    let ready_energy = duel
        .zones()
        .owned(actor, SeatZone::Runes)
        .and_then(|zone| view.cards_in(zone))
        .unwrap_or_default()
        .iter()
        .filter(|rune| rune.orientation == READY && rune.controller == actor)
        .count() as u32;
    let energy = duel
        .resource_amount(actor, pack.energy_resource)
        .unwrap_or(0)
        .saturating_add(ready_energy);
    let scoring = OptionScoring {
        board,
        in_priority,
        in_main,
        reaction,
        energy,
    };
    let observed = view.candidates().unwrap_or_default();
    let mut scores: Vec<_> = indices
        .iter()
        .map(|&index| {
            observed.get(usize::from(index)).map_or(0.0, |cand| {
                score_option_candidate(duel, pack, view, request, persona, &scoring, cand)
            })
        })
        .collect();
    // Lookahead stops after announcing a public deploy or move. No VM, draw,
    // opponent information or hidden-order simulation runs inside this probe.
    if persona.use_clone_lookahead
        && persona.lookahead_weight > 0.0
        && let SessionPhase::Priority(PriorityPrompt::Choice {
            request: native, ..
        }) = request.phase
    {
        let base_board = public_board_score(duel, pack, actor);
        let mut order: Vec<usize> = (0..indices.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        for &i in order.iter().take(12) {
            let index = indices[i];
            let Some(candidate) = observed.get(usize::from(index)) else {
                continue;
            };
            if candidate.kind != PriorityActionKind::Move as u16
                && candidate.kind != PriorityActionKind::PlayUnit as u16
            {
                continue;
            }
            let mut probe = duel.clone();
            let response = PriorityResponse {
                request: native,
                option: index,
            };
            if probe
                .submit_priority(actor, response, |_, _| RouteRule::default())
                .is_ok()
                && probe.project(None).is_ok()
            {
                let delta = public_board_score(&probe, pack, actor) - base_board;
                scores[i] += delta.clamp(-3.0, 5.0) * persona.lookahead_weight;
            }
        }
    }
    scores
}

struct OptionScoring<'a> {
    board: &'a Board<'a>,
    in_priority: bool,
    in_main: bool,
    reaction: Option<u32>,
    energy: u32,
}

fn score_option_candidate<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    view: &DuelObservation<'_>,
    request: SessionRequest,
    persona: &TacticalPersona,
    ctx: &OptionScoring<'_>,
    cand: &CandidateAction,
) -> f32 {
    let actor = request.actor;
    let meta = cand
        .subject
        .and_then(|h| duel.visible_choice_entity(actor, h))
        .and_then(|entity| duel.world().resolve_entity(entity))
        .map(|state| pack.quick_meta(state.definition));
    let destination = |aux| u8::try_from(aux).ok().map(ZoneId);
    let board = ctx.board;
    let own_hold = board.points[0] + board.held[0] >= 8;
    let opponent_hold = board.points[1] + board.held[1] >= 8;
    let holds_reaction = ctx.reaction.is_some_and(|cost| cost <= ctx.energy);
    let tags = PriorityActionKind::Move as u16;
    let mut score = match cand.kind {
        kind if kind == tags => {
            let bonus = destination(cand.aux).map_or(0.0, |zone| board.move_bonus(duel, zone));
            4.6 * persona.move_weight + bonus
        }
        kind if kind == PriorityActionKind::PlayUnit as u16 => {
            let value = meta.map_or(0.0, |m| {
                let might = f32::from(m.might).min(16.0);
                might * 0.26 - f32::from(m.energy) * 0.10
            });
            4.9 * persona.unit_weight
                + value
                + destination(cand.aux).map_or(0.0, |zone| board.deploy_bonus(zone))
        }
        kind if kind == PriorityActionKind::PlayGear as u16 => 4.0 * persona.gear_weight,
        kind if kind == PriorityActionKind::ActivateGear as u16 => 4.2 * persona.gear_weight,
        kind if kind == PriorityActionKind::PlaySpell as u16 => {
            let early_reaction = ctx.in_main && meta.is_some_and(|m| m.is_reaction);
            let contest_bonus = if ctx.in_priority && !ctx.in_main {
                0.8
            } else {
                0.0
            };
            4.0 * persona.spell_weight + contest_bonus - if early_reaction { 2.1 } else { 0.0 }
        }
        kind if kind == PriorityActionKind::Hide as u16 => 3.0 * persona.hide_weight,
        LEGEND_RESOURCE_ACTION if !ctx.in_priority => 1.6 * persona.legend_weight,
        LEGEND_RESOURCE_ACTION => -0.8,
        kind if kind == RuneActionKind::Exhaust as u16 => {
            if ctx.in_priority {
                -0.5
            } else {
                2.5
            }
        }
        kind if kind == RuneActionKind::Recycle as u16 => {
            if ctx.in_priority {
                -4.0
            } else {
                0.6
            }
        }
        kind if kind == PriorityActionKind::Pass as u16 => {
            1.35 * persona.pass_weight
                + if holds_reaction && ctx.in_main {
                    persona.hold_reaction_bonus
                } else {
                    0.0
                }
        }
        kind if kind == PriorityActionKind::EndTurn as u16 => {
            let pressure = if opponent_hold {
                -2.8
            } else if own_hold {
                2.4
            } else {
                0.0
            };
            0.8 * persona.pass_weight
                + pressure
                + if holds_reaction {
                    persona.hold_reaction_bonus
                } else {
                    0.0
                }
        }
        _ => score_followup(request, cand, board),
    };
    if ctx.in_main
        && let Some(cost) = view.priority_cost(cand.cost_ref)
    {
        // Leave an affordable response on public boards that are already contested.
        if holds_reaction
            && board.held[1] > 0
            && ctx
                .reaction
                .is_some_and(|keep| ctx.energy.saturating_sub(cost.energy) < keep)
        {
            score -= 0.35 + persona.hold_reaction_bonus * 0.55;
        }
    }
    score
}

fn score_followup(request: SessionRequest, action: &CandidateAction, board: &Board<'_>) -> f32 {
    let combat = request.phase == SessionPhase::Combat;
    let targets_unit = matches!(
        request.phase,
        SessionPhase::Priority(
            PriorityPrompt::SpellTarget { .. }
                | PriorityPrompt::SpellRepeatTarget { .. }
                | PriorityPrompt::OrderedStrike { .. }
                | PriorityPrompt::TriggerTarget(_)
                | PriorityPrompt::TriggerZone(_)
        )
    );
    if let Some(unit) = board
        .fighters
        .iter()
        .find(|unit| Some(unit.handle) == action.subject)
    {
        if combat && unit.controller != board.viewer {
            // Combat amount choices publish the proposed amount in aux.
            let amount = i32::from(action.aux);
            let lethal_bonus = if amount > 0 && amount >= unit.health {
                3.0 + unit.might as f32 * 0.30
            } else {
                0.0
            };
            return 2.0
                + unit.might as f32 * 0.16
                + lethal_bonus
                + amount.min(unit.health) as f32 * 0.24
                - amount.saturating_sub(unit.health).max(0) as f32 * 0.35;
        }
        if targets_unit {
            return if unit.controller == board.viewer {
                2.1 + unit.might as f32 * 0.10
            } else {
                2.8 + unit.might as f32 * 0.22
                    - unit.health as f32 * 0.12
                    - f32::from(action.cost_ref) * 0.14
            };
        }
    }
    // Native accept/decline labels are shared by triggers, including plain optional ones.
    if matches!(action.kind, 0x270 | 0x342) {
        2.15
    } else {
        2.0
    }
}

fn rand_unit_f32(rng: &mut Xoshiro256PlusPlus) -> f32 {
    let bits = rng.next_u64().unwrap_or(0) >> 40;
    (bits as f32) / ((1_u32 << 24) as f32)
}

fn choose_option(
    scores: &[f32],
    temperature: f32,
    epsilon: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> TacticalSelection {
    let n = scores.len().min(MAX_CANDIDATES);
    let mut probs = [0.0; MAX_CANDIDATES];
    let finite_score = |score: f32| if score.is_finite() { score } else { 0.0 };
    let (best, &max_score) = scores[..n]
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| finite_score(**a).total_cmp(&finite_score(**b)))
        .expect("option scores cannot be empty");
    let stochastic = temperature.is_finite() && temperature > 1e-4;
    if stochastic {
        let mut sum = 0.0;
        for (p, &score) in probs[..n].iter_mut().zip(scores) {
            *p = ((finite_score(score) - finite_score(max_score)) / temperature)
                .clamp(-30.0, 0.0)
                .exp();
            sum += *p;
        }
        for p in &mut probs[..n] {
            *p /= sum;
        }
    } else {
        probs[best] = 1.0;
    }
    let explore = n > 1 && epsilon > 0.0 && rand_unit_f32(rng) < epsilon;
    let index = if explore {
        (rng.next_u64().unwrap_or(0) as usize) % n
    } else if stochastic && n > 1 {
        let mut draw = rand_unit_f32(rng);
        probs[..n]
            .iter()
            .position(|&p| {
                draw -= p;
                draw < 0.0
            })
            .unwrap_or(n - 1)
    } else {
        best
    };
    TacticalSelection {
        action: BridgeAction::Option(index as u16),
        policy_probs: probs,
        is_random_explore: explore,
    }
}
