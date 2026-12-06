//! Stage 1 zero-API-cost generic 1-ply Rust tactical evaluator consuming declarative `deck_plan.yaml`.

use serde::{Deserialize, Serialize};
use tcg_core::{SeatId, choice::ChoiceSchema, observation::CandidateAction, random::RngSource};
use tcg_riftbound::{
    ballots::PriorityActionKind,
    duel::{Duel, RiftboundSession, SessionPhase, SessionRequest},
    legend_resources::LEGEND_RESOURCE_ACTION,
    resources::RuneActionKind,
};

use crate::{
    common::schema::BridgeAction,
    riftbound::{adapter::extract_choice_info, pack_store::card_slug},
};

/// Declarative mulligan preferences in `ai/configs/deck_plans/<deck_id>.yaml`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MulliganPlan {
    #[serde(default)]
    pub must_keep: Vec<String>,
    #[serde(default = "default_curve")]
    pub keep_cost_curve_le: u32,
    #[serde(default = "default_min_units")]
    pub min_units_in_opener: u32,
}

fn default_curve() -> u32 {
    3
}
fn default_min_units() -> u32 {
    1
}

/// Declarative mana reservation preferences for reaction / counter spells.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReserveManaPlan {
    #[serde(default)]
    pub keep_energy_for_reaction: u32,
    #[serde(default)]
    pub reaction_cards: Vec<String>,
}

/// Declarative high-value threat / protection lists.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PriorityThreatsPlan {
    #[serde(default)]
    pub remove_first: Vec<String>,
    #[serde(default)]
    pub protect_first: Vec<String>,
}

/// Thin declarative `deck_plan.yaml` consumed by the generic Rust tactical cold-start bot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DeckPlan {
    pub deck_id: String,
    #[serde(default)]
    pub archetype: String,
    #[serde(default)]
    pub mulligan: MulliganPlan,
    #[serde(default)]
    pub reserve_mana: ReserveManaPlan,
    #[serde(default)]
    pub priority_threats: PriorityThreatsPlan,
    #[serde(default)]
    pub combo_pairs: Vec<[String; 2]>,
}

impl DeckPlan {
    pub fn from_yaml(yaml_text: &str) -> Result<Self, String> {
        serde_saphyr::from_str(yaml_text).map_err(|e| format!("invalid deck_plan YAML: {e}"))
    }
}

/// Public-only heuristic board score from `viewer`'s perspective (no hidden information!).
pub fn public_board_score<R: RngSource + Clone>(duel: &Duel<'_, R>, viewer: SeatId) -> f32 {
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
    (own_pts - opp_pts) * 4.0 + bf_delta * 1.5
}

/// Choose a sensible legal `BridgeAction` using generic Riftbound tactical priorities
/// modulated by an optional declarative `DeckPlan`.
pub fn select_tactical_action<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    plan: Option<&DeckPlan>,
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
            let best_idx = cands
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    score_option_candidate(session, request.actor, a, plan)
                        .total_cmp(&score_option_candidate(session, request.actor, b, plan))
                })
                .map(|(i, _)| u16::try_from(i).unwrap_or(0))
                .unwrap_or(0);
            BridgeAction::Option(best_idx)
        }
        ChoiceSchema::Set { min, max } => {
            // Move prompts legally accept all eligible units; spell/effect target sets use `min`
            // so optional or stat-budget target declarations never over-select.
            let take_n = if matches!(request.phase, SessionPhase::Move) {
                usize::from(max).min(len)
            } else {
                usize::from(min).min(len)
            };
            let picked = (0..take_n).map(|i| u16::try_from(i).unwrap_or(0)).collect();
            BridgeAction::Set(picked)
        }
        ChoiceSchema::Ordered { min, max } => {
            let take_n = usize::from(min).min(usize::from(max)).min(len);
            let picked = (0..take_n).map(|i| u16::try_from(i).unwrap_or(0)).collect();
            BridgeAction::Ordered(picked)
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

fn score_option_candidate<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    cand: &CandidateAction,
    plan: Option<&DeckPlan>,
) -> f32 {
    let mut score = match cand.kind {
        k if k == PriorityActionKind::Move as u16 => 6.0,
        k if k == PriorityActionKind::PlayUnit as u16 => 5.0,
        k if k == PriorityActionKind::PlayGear as u16 => 4.6,
        k if k == PriorityActionKind::ActivateGear as u16 => 4.2,
        k if k == PriorityActionKind::PlaySpell as u16 => 3.8,
        k if k == PriorityActionKind::Hide as u16 => 3.0,
        k if k == RuneActionKind::Exhaust as u16 => 2.5,
        k if k == LEGEND_RESOURCE_ACTION => 2.2,
        k if k == RuneActionKind::Recycle as u16 => 1.5,
        k if k == PriorityActionKind::Pass as u16 => 1.0,
        k if k == PriorityActionKind::EndTurn as u16 => 0.5,
        _ => 2.0,
    };

    if let Some(plan) = plan
        && let Some(target_handle) = cand.target
        && let Some(entity) = session.duel().visible_choice_entity(actor, target_handle)
        && let Some(state) = session.duel().world().resolve_entity(entity)
    {
        let slug = card_slug(session.duel().pack(), state.definition);
        if plan.priority_threats.remove_first.iter().any(|s| s == slug) {
            score += 2.0;
        }
        if plan
            .priority_threats
            .protect_first
            .iter()
            .any(|s| s == slug)
        {
            score += 1.0;
        }
    }

    score
}
