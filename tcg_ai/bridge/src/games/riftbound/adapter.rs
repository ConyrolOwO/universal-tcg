//! Public-only Riftbound feature encoder and Rayon-parallel `RiftboundEnvPoolCore`.
//!
//! **ZERO-LEAK INVARIANT**:
//! `encode_public` exclusively reads seat-sanitized `DuelObservation<'_>`, public
//! battlefield control, public resources and turn/score/chain metadata, public recent history, and
//! public decklists minus viewer-visible cards. It NEVER touches opponent hand entities,
//! opponent concealed faces, or unknown deck orders.

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

use rayon::prelude::*;
use tcg_core::{
    CardDefId, EntityRef, SeatId, ZoneId,
    choice::ChoiceSchema,
    observation::{CandidateAction, OpaqueHandle},
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_ir::vm::ChoiceAnswer;
use tcg_riftbound::{
    ballots::PriorityActionKind,
    duel::{
        Duel, DuelObservation, DuelRules, Item, PriorityPrompt, RiftboundSession, SessionInput,
        SessionPhase, SessionProgress, SessionRequest,
    },
    resources::{PaymentVersion, RuneActionKind},
    setup::{MULLIGAN_ACTION, Opening, OpeningProgress, PreparedOpening, SeatZone},
};

use crate::{
    common::{
        env_pool::{PrivilegedObsBatch, PublicObsBatch},
        folding::{FoldingConfig, RawTraceRecord, try_fold_forced},
        schema::{
            BridgeAction, CARD_ID_OFFSET, ChoiceMeta, MAX_CANDIDATES, MAX_HISTORY,
            OPP_BELIEF_SLOTS, PAD_CARD_ID, PrivilegedObsFrame, PublicObsFrame, StepStatus,
        },
    },
    riftbound::{
        pack_store::{LoadedDeck, LoadedPack, load_pack_and_decks},
        privileged::{encode_opening_privileged, encode_privileged},
    },
    tactical_bot::{
        PersonaSuite, TacticalPersona, TacticalSelection, select_mulligan_handles,
        select_tactical_action_with_policy,
    },
};

mod entities;
pub(super) mod feat3;
mod opening;
mod public_description;
mod search_position;

use feat3::{PublicBoard, other_seat, public_resource_summary};
pub use opening::encode_opening_public;
pub use search_position::SearchPosition;

/// One accepted action with separate actor-visible and shared history identities.
#[derive(Clone, Copy, Debug)]
pub struct PublicHistoryEvent {
    pub turn: u32,
    pub actor_seat: u8,
    pub action_kind: u16,
    pub actor_card_def_idx: u16,
    pub public_card_def_idx: u16,
    pub phase_code: u8,
    pub energy_cost: u32,
    pub power_cost: u32,
    pub schema_kind: u8,
    pub destination: Option<ZoneId>,
    pub selected_count: usize,
}

/// Mapping of active opponent tracker slots (`24..48`) returned so training-only
/// `encode_privileged` can align `belief_target[0..24]` cleanly without coupling.
pub type OppTrackerAlignment = [Option<CardDefId>; OPP_BELIEF_SLOTS];

/// Match data that stays fixed while the observation seat changes.
pub struct PublicMatchContext<'a> {
    pub starting_seat: Option<SeatId>,
    pub decks: [&'a LoadedDeck; 2],
}

/// Encode strictly seat-sanitized observations, public match metadata and decklists.
pub fn encode_public<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    viewer: SeatId,
    request: Option<SessionRequest>,
    game: PublicMatchContext<'_>,
    history: &[PublicHistoryEvent],
    out: &mut PublicObsFrame,
) -> OppTrackerAlignment {
    let indices = session.observe(viewer).map_or_else(Vec::new, |view| {
        let (_, count) = extract_choice_info(&view, request);
        (0..count.min(MAX_CANDIDATES))
            .map(|index| index as u16)
            .collect()
    });
    encode_public_with_ballot(
        session,
        pack,
        viewer,
        EncodedBallot {
            request,
            indices: &indices,
        },
        game,
        history,
        out,
    )
}

struct EncodedBallot<'a> {
    request: Option<SessionRequest>,
    indices: &'a [u16],
}

fn encode_public_with_ballot<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    viewer: SeatId,
    ballot: EncodedBallot<'_>,
    game: PublicMatchContext<'_>,
    history: &[PublicHistoryEvent],
    out: &mut PublicObsFrame,
) -> OppTrackerAlignment {
    out.clear();
    let duel = session.duel();
    let Some(view) = session.observe(viewer) else {
        out.choice_meta = ChoiceMeta::terminal(duel.turn().winner().map(SeatId::index), false);
        return [None; OPP_BELIEF_SLOTS];
    };
    let zones = duel.zones();
    let seats = [viewer, other_seat(viewer)];
    let resources = seats.map(|seat| public_resource_summary(duel, pack, zones, &view, seat));
    let chain = view.public_chain_items();
    let prompt = session.public_prompt_context(viewer);
    let board = PublicBoard::new(duel, &view, viewer);
    feat3::write_global(
        duel,
        pack,
        &view,
        &board,
        feat3::MatchSignals {
            starting_seat: game.starting_seat,
            resources: &resources,
            chain: &chain,
        },
        out,
    );
    let slots = entities::encode_entities(
        duel,
        pack,
        &view,
        viewer,
        entities::EntityBoardContext {
            chain: &chain,
            prompt: prompt.as_ref(),
            candidates: Some(ballot.indices),
        },
        out,
    );
    let (schema, _) = extract_choice_info(&view, ballot.request);
    out.choice_meta = ChoiceMeta::from_schema(schema, ballot.indices.len(), viewer.index());
    feat3::write_choice(&board, &slots, ballot.request, prompt.as_ref(), out);
    feat3::write_history(&board, view.turn, history, out);
    feat3::write_candidates(
        pack,
        &view,
        &board,
        &slots,
        ballot.indices,
        prompt.as_ref(),
        out,
    );
    feat3::write_tracker(&view, pack, &board, game.decks, &resources, out)
}

/// Resolve the active `ChoiceSchema` and legal candidate count from `DuelObservation`.
pub fn extract_choice_info(
    view: &DuelObservation<'_>,
    request: Option<SessionRequest>,
) -> (ChoiceSchema, usize) {
    if let Some(req) = request {
        match req.phase {
            SessionPhase::Priority(PriorityPrompt::DeploymentPayment { .. }) => {
                if let Some((_, opts)) = view.deployment_payment() {
                    return (ChoiceSchema::Option, opts.len());
                }
            }
            SessionPhase::Priority(
                PriorityPrompt::DeploymentCostReplacement { .. }
                | PriorityPrompt::SpellCostReplacement { .. }
                | PriorityPrompt::DeathReplacement { .. }
                | PriorityPrompt::CombatDeathReplacement { .. },
            ) => {
                if let Some((_, opts)) = view.death_replacement() {
                    return (ChoiceSchema::Option, opts.len());
                }
            }
            _ => {}
        }
    }
    let schema = view.choice_schema().unwrap_or(ChoiceSchema::Option);
    let len = view.candidates().map(<[CandidateAction]>::len).unwrap_or(0);
    (schema, len)
}

pub(crate) fn is_rune_action(candidate: &CandidateAction) -> bool {
    candidate.kind == RuneActionKind::Exhaust as u16
        || candidate.kind == RuneActionKind::Recycle as u16
}

pub(crate) fn rune_representatives<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    view: &DuelObservation<'_>,
    actor: SeatId,
    candidates: &[CandidateAction],
) -> HashMap<OpaqueHandle, usize> {
    let duel = session.duel();
    let Some(cards) = duel
        .zones()
        .owned(actor, SeatZone::Runes)
        .and_then(|zone| view.cards_in(zone))
    else {
        return HashMap::new();
    };
    if cards.len() < 2 {
        return HashMap::new();
    }
    let mut referenced = HashSet::new();
    for candidate in candidates {
        referenced.extend(candidate.target);
        if !is_rune_action(candidate) {
            referenced.extend(candidate.subject);
        }
    }
    if let Some(prompt) = session.public_prompt_context(actor) {
        referenced.extend(prompt.source_handle);
        referenced.extend(prompt.already_selected_handles);
    }

    // Automatic rune payment scans row order. Keep runs of adjacent equivalents
    // separate so a recycle cannot move a rune across another public rune class.
    let mut groups = HashMap::new();
    let mut previous = None;
    let mut group = 0;
    for (index, card) in cards.iter().enumerate() {
        let domain = pack.quick_meta(card.definition).rune_domain_mask;
        if domain == 0
            || referenced.contains(&card.handle)
            || !duel.can_fold_public_rune(actor, card.handle)
        {
            previous = None;
            continue;
        }
        let key = (
            card.definition,
            domain,
            card.owner,
            card.controller,
            card.orientation,
            card.keywords,
        );
        if previous != Some(key) {
            group = index;
        }
        previous = Some(key);
        groups.insert(card.handle, group);
    }
    groups
}

pub(crate) fn candidate_native_indices<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    request: SessionRequest,
    folding: FoldingConfig,
) -> Vec<u16> {
    let Some(view) = session.observe(request.actor) else {
        return Vec::new();
    };
    let (schema, count) = extract_choice_info(&view, Some(request));
    let candidates = view.candidates().unwrap_or_default();
    if schema != ChoiceSchema::Option || candidates.len() != count {
        return (0..count.min(MAX_CANDIDATES))
            .map(|index| index as u16)
            .collect();
    }

    let groups = if folding.fold_equivalent_runes {
        rune_representatives(session, pack, &view, request.actor, candidates)
    } else {
        HashMap::new()
    };
    let mut seen = HashSet::new();
    let mut indices = Vec::new();
    let mut protected = Vec::new();
    let is_protected = |index: u16| {
        view.priority_request().is_some()
            && matches!(candidates[usize::from(index)].kind,
            kind if kind == PriorityActionKind::Pass as u16 || kind == PriorityActionKind::EndTurn as u16)
    };
    for (index, candidate) in (0..=u16::MAX).zip(candidates) {
        if is_rune_action(candidate)
            && let Some(group) = candidate.subject.and_then(|handle| groups.get(&handle))
            && !seen.insert((
                *group,
                candidate.kind,
                candidate.target,
                candidate.aux,
                candidate.flags,
                candidate.cost_ref,
            ))
        {
            continue;
        }
        if indices.len() < MAX_CANDIDATES {
            indices.push(index);
        } else if is_protected(index) {
            protected.push(index);
        }
    }
    for index in protected {
        if let Some(replace) = indices
            .iter_mut()
            .rev()
            .find(|chosen| !is_protected(**chosen))
        {
            *replace = index;
        }
    }
    indices.sort_unstable();
    indices
}

/// Convert a generic `BridgeAction` into Riftbound's `SessionInput`.
pub(crate) fn to_session_input<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    req: SessionRequest,
    action: &BridgeAction,
) -> SessionInput {
    match action {
        BridgeAction::Option(idx) => SessionInput::Option(*idx),
        BridgeAction::Set(items) | BridgeAction::Ordered(items) => SessionInput::Set(items.clone()),
        BridgeAction::Allocate(pairs) => {
            if req.phase == SessionPhase::Effect
                && let Some(view) = session.observe(req.actor)
                && let Some(cands) = view.candidates()
            {
                let mut amounts = vec![0_i32; cands.len()];
                for &(idx, amt) in pairs {
                    if let Some(slot) = amounts.get_mut(usize::from(idx)) {
                        *slot = amt;
                    }
                }
                let mut alloc = Vec::with_capacity(cands.len());
                for (cand, amt) in cands.iter().zip(amounts) {
                    if let Some(handle) = cand.subject
                        && let Some(entity) =
                            session.duel().visible_choice_entity(req.actor, handle)
                    {
                        alloc.push((entity, amt));
                    }
                }
                return SessionInput::Vm(ChoiceAnswer::Allocation(alloc));
            }
            if let Some((_, amt)) = pairs.first() {
                SessionInput::Amount((*amt).max(0) as u32)
            } else {
                SessionInput::Amount(0)
            }
        }
        BridgeAction::Amount(v) => SessionInput::Amount(*v),
    }
}

/// One stateful Riftbound match slot inside `RiftboundEnvPoolCore`.
#[derive(Clone)]
pub struct RiftboundEnvSlot {
    pub slot_id: usize,
    pub deck_indices: [usize; 2],
    pub seat_personas: [usize; 2],
    pub seed: u64,
    pub bot_rng: Xoshiro256PlusPlus,
    pub opening: Option<Opening<Xoshiro256PlusPlus>>,
    pub pending_mulligan: Option<(SeatId, u32)>,
    pub session: Option<RiftboundSession<'static, Xoshiro256PlusPlus>>,
    pub(crate) starting_seat: Option<SeatId>,
    history_source: Option<EntityRef>,
    pub pending: Option<SessionRequest>,
    /// Public candidate index to the matching native index for the active request.
    pub cand_to_native: Vec<u16>,
    pub done: bool,
    pub winner_seat: Option<u8>,
    pub total_decisions: u32,
    pub last_error: Option<String>,
    pub history: Vec<PublicHistoryEvent>,
    pub trace: Vec<RawTraceRecord>,
    pub public_frame: PublicObsFrame,
    pub priv_frame: PrivilegedObsFrame,
}

impl RiftboundEnvSlot {
    fn new_empty(slot_id: usize) -> Self {
        Self {
            slot_id,
            deck_indices: [0, 0],
            seat_personas: [0, 0],
            seed: 0,
            bot_rng: Xoshiro256PlusPlus::from_seed(slot_id as u64 + 1),
            opening: None,
            pending_mulligan: None,
            session: None,
            starting_seat: None,
            history_source: None,
            pending: None,
            cand_to_native: Vec::new(),
            done: true,
            winner_seat: None,
            total_decisions: 0,
            last_error: None,
            history: Vec::with_capacity(64),
            trace: Vec::new(),
            public_frame: PublicObsFrame::default(),
            priv_frame: PrivilegedObsFrame::default(),
        }
    }

    fn set_prefix_legality(&self, prefix: &[u16]) -> (Vec<bool>, bool) {
        if self.done {
            return (vec![false; MAX_CANDIDATES], false);
        }
        if self.pending_mulligan.is_some() {
            return opening::mulligan_prefix_legality(self.cand_to_native.len(), prefix);
        }
        if let (Some(session), Some(request)) = (&self.session, self.pending) {
            if self.public_frame.choice_meta.schema_kind == 0 {
                let mut mask = vec![false; MAX_CANDIDATES];
                if prefix.is_empty() {
                    mask[..self.cand_to_native.len()].fill(true);
                }
                let can_stop =
                    matches!(prefix, [index] if usize::from(*index) < self.cand_to_native.len());
                return (mask, can_stop);
            }
            return session.set_prefix_legality(request, prefix, MAX_CANDIDATES);
        }
        (vec![false; MAX_CANDIDATES], false)
    }
}

/// Tactical actions, their pre-exploration Option policies, and ε-exploration flags.
pub type TacticalActionBatch = (Vec<BridgeAction>, Vec<[f32; MAX_CANDIDATES]>, Vec<bool>);

/// Rayon-parallel environment pool for Riftbound V136 tournament matches.
pub struct RiftboundEnvPoolCore {
    pub pack: &'static LoadedPack,
    pub rules: Arc<DuelRules<'static>>,
    pub decks: Arc<[LoadedDeck]>,
    pub personas: Vec<TacticalPersona>,
    pub folding: FoldingConfig,
    pub enable_privileged: bool,
    pub max_decisions_per_game: u32,
    pub slots: Vec<RiftboundEnvSlot>,
}

impl RiftboundEnvPoolCore {
    pub fn new(
        pack_path: &Path,
        decks_dir: &Path,
        num_envs: usize,
        enable_privileged: bool,
        folding: FoldingConfig,
    ) -> Result<Self, String> {
        Self::new_with_payment(
            pack_path,
            decks_dir,
            num_envs,
            enable_privileged,
            folding,
            PaymentVersion::Legacy,
        )
    }

    pub fn new_with_payment(
        pack_path: &Path,
        decks_dir: &Path,
        num_envs: usize,
        enable_privileged: bool,
        folding: FoldingConfig,
        payment_version: PaymentVersion,
    ) -> Result<Self, String> {
        let (pack, decks) = load_pack_and_decks(pack_path, decks_dir)?;
        let rules = if payment_version == pack.default_rules.payment_version() {
            Arc::clone(&pack.default_rules)
        } else {
            DuelRules::prepare_with_payment(
                &pack.view,
                pack.default_rules.zones(),
                payment_version,
            )
            .map_err(|e| e.to_string())?
        };
        let slots = (0..num_envs).map(RiftboundEnvSlot::new_empty).collect();
        let personas = PersonaSuite::default_suite().personas;
        Ok(Self {
            pack,
            rules,
            decks: decks.into(),
            personas,
            folding,
            enable_privileged,
            max_decisions_per_game: 1024,
            slots,
        })
    }

    pub fn payment_version(&self) -> PaymentVersion {
        self.rules.payment_version()
    }

    pub fn card_struct_features(&self) -> &[f32] {
        &self.pack.card_struct_features
    }

    pub fn card_ids(&self) -> &[String] {
        &self.pack.card_ids
    }

    pub fn deck_ids(&self) -> Vec<String> {
        self.decks.iter().map(|d| d.deck_id.clone()).collect()
    }

    pub fn persona_names(&self) -> Vec<String> {
        self.personas.iter().map(|p| p.name.clone()).collect()
    }

    pub fn load_personas_yaml(&mut self, yaml_text: &str) -> Result<Vec<String>, String> {
        let suite = PersonaSuite::from_yaml(yaml_text)?;
        let names = suite.personas.iter().map(|p| p.name.clone()).collect();
        self.personas = suite.personas;
        Ok(names)
    }

    pub fn set_slot_personas(&mut self, assignments: &[(usize, usize)]) -> Result<(), String> {
        if assignments.len() != self.slots.len() {
            return Err(format!(
                "expected {} persona assignments, got {}",
                self.slots.len(),
                assignments.len()
            ));
        }
        let n_personas = self.personas.len().max(1);
        for (slot, &(p0, p1)) in self.slots.iter_mut().zip(assignments.iter()) {
            slot.seat_personas = [p0 % n_personas, p1 % n_personas];
        }
        Ok(())
    }

    /// Reset all environment slots in parallel using deterministic `(deck_a, deck_b, seed)` specs.
    pub fn reset_all(&mut self, matchups: &[(usize, usize, u64)]) -> Result<(), String> {
        self.reset_all_with_first(matchups, None)
    }

    /// Reset all slots, optionally fixing the starting seat at match setup.
    pub fn reset_all_with_first(
        &mut self,
        matchups: &[(usize, usize, u64)],
        first: Option<SeatId>,
    ) -> Result<(), String> {
        if matchups.len() != self.slots.len() {
            return Err(format!(
                "expected {} matchups, got {}",
                self.slots.len(),
                matchups.len()
            ));
        }
        let pack = self.pack;
        let rules = &self.rules;
        let decks = &self.decks;
        let personas = &self.personas;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        self.slots
            .par_iter_mut()
            .zip(matchups.par_iter())
            .for_each(|(slot, &(da, db, seed))| {
                let da = da % decks.len();
                let db = db % decks.len();
                reset_single_slot(
                    slot,
                    pack,
                    rules,
                    decks,
                    personas,
                    da,
                    db,
                    seed,
                    first,
                    folding,
                    enable_priv,
                    max_dec,
                );
            });
        Ok(())
    }

    /// Reset a subset of finished slots `(slot_id, deck_a, deck_b, seed, p0, p1)` for steady-state collection.
    pub fn reset_slots(
        &mut self,
        updates: &[(usize, usize, usize, u64, usize, usize)],
    ) -> Result<(), String> {
        let n_slots = self.slots.len();
        let n_decks = self.decks.len();
        let n_personas = self.personas.len().max(1);
        for &(slot_id, ..) in updates {
            if slot_id >= n_slots {
                return Err(format!(
                    "slot_id {slot_id} out of range (num_envs={n_slots})"
                ));
            }
        }
        let mut by_slot: HashMap<usize, (usize, usize, u64, usize, usize)> =
            HashMap::with_capacity(updates.len());
        for &(slot_id, da, db, seed, p0, p1) in updates {
            by_slot.insert(
                slot_id,
                (
                    da % n_decks,
                    db % n_decks,
                    seed,
                    p0 % n_personas,
                    p1 % n_personas,
                ),
            );
        }
        let pack = self.pack;
        let rules = &self.rules;
        let decks = &self.decks;
        let personas = &self.personas;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        self.slots.par_iter_mut().for_each(|slot| {
            if let Some(&(da, db, seed, p0, p1)) = by_slot.get(&slot.slot_id) {
                slot.seat_personas = [p0, p1];
                reset_single_slot(
                    slot,
                    pack,
                    rules,
                    decks,
                    personas,
                    da,
                    db,
                    seed,
                    None,
                    folding,
                    enable_priv,
                    max_dec,
                );
            }
        });
        Ok(())
    }

    /// Step all environment slots in parallel with one `BridgeAction` per slot.
    pub fn step_all(&mut self, actions: &[BridgeAction]) -> Result<Vec<StepStatus>, String> {
        if actions.len() != self.slots.len() {
            return Err(format!(
                "expected {} actions, got {}",
                self.slots.len(),
                actions.len()
            ));
        }
        let pack = self.pack;
        let rules = &self.rules;
        let decks = &self.decks;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        let statuses: Vec<StepStatus> = self
            .slots
            .par_iter_mut()
            .zip(actions.par_iter())
            .map(|(slot, action)| {
                step_single_slot(
                    slot,
                    pack,
                    rules,
                    decks,
                    action,
                    folding,
                    enable_priv,
                    max_dec,
                )
            })
            .collect();
        Ok(statuses)
    }

    /// Gather all public observation frames into a contiguous batch.
    pub fn observe_public_batch(&self) -> PublicObsBatch {
        PublicObsBatch::from_frame_refs(self.slots.iter().map(|s| &s.public_frame))
    }

    /// Gather the requested public observations in caller order.
    pub fn observe_public_slots(&self, slot_ids: &[usize]) -> Result<PublicObsBatch, String> {
        let frames = slot_ids
            .iter()
            .map(|&id| {
                self.slots
                    .get(id)
                    .map(|slot| &slot.public_frame)
                    .ok_or_else(|| format!("slot index out of range: {id}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PublicObsBatch::from_frame_refs(frames.into_iter()))
    }

    /// Gather training-only privileged frames (fails hard if `enable_privileged == false`).
    pub fn observe_privileged_batch(&self) -> Result<PrivilegedObsBatch, String> {
        if !self.enable_privileged {
            return Err(
                "privileged observation is disabled on this EnvPool (inference privacy guard)"
                    .into(),
            );
        }
        let frames: Vec<PrivilegedObsFrame> =
            self.slots.iter().map(|s| s.priv_frame.clone()).collect();
        Ok(PrivilegedObsBatch::from_frames(&frames))
    }

    /// Return the native next-index mask and stop flag for the current slot selection.
    pub fn set_prefix_legality(
        &self,
        slot_id: usize,
        prefix: &[u16],
    ) -> Result<(Vec<bool>, bool), String> {
        let slot = self
            .slots
            .get(slot_id)
            .ok_or_else(|| format!("slot index out of range: {slot_id}"))?;
        Ok(slot.set_prefix_legality(prefix))
    }

    /// Pick actions for all active slots in parallel using the universal Rust tactical engine.
    pub fn select_tactical_actions(&mut self, temperature: f32, epsilon: f32) -> Vec<BridgeAction> {
        self.select_tactical_actions_with_policy(temperature, epsilon)
            .0
    }

    /// Pick actions for all active slots in parallel using the frozen legacy V2 1-ply tactical baseline.
    pub fn select_legacy_tactical_actions(
        &mut self,
        temperature: f32,
        epsilon: f32,
    ) -> Vec<BridgeAction> {
        let pack = self.pack;
        let personas = &self.personas;
        let fallback = TacticalPersona::default();
        self.slots
            .par_iter_mut()
            .map(|slot| {
                if slot.done {
                    return BridgeAction::Option(0);
                }
                if let (Some(opening), Some((actor, _))) = (&slot.opening, slot.pending_mulligan) {
                    let seat_idx = usize::from(actor.index()).min(1);
                    let max_cost = personas
                        .get(slot.seat_personas[seat_idx])
                        .map_or(3, |p| p.mulligan_max_cost);
                    return opening::select_tactical_mulligan(opening, pack, actor, max_cost);
                }
                let (Some(session), Some(req)) = (&slot.session, slot.pending) else {
                    return BridgeAction::Option(0);
                };
                let seat_idx = usize::from(req.actor.index()).min(1);
                let p_idx = slot.seat_personas[seat_idx];
                let persona = personas.get(p_idx).unwrap_or(&fallback);
                crate::tactical_bot::baseline::select_tactical_action_public(
                    session,
                    pack,
                    req,
                    persona,
                    temperature,
                    epsilon,
                    &mut slot.bot_rng,
                    &slot.cand_to_native,
                )
            })
            .collect()
    }

    /// Pick actions and return the scoring policy in each active slot's public index space.
    pub fn select_tactical_actions_with_policy(
        &mut self,
        temperature: f32,
        epsilon: f32,
    ) -> TacticalActionBatch {
        let pack = self.pack;
        let personas = &self.personas;
        let fallback = TacticalPersona::default();
        let selections: Vec<_> = self
            .slots
            .par_iter_mut()
            .map(|slot| {
                if slot.done {
                    return TacticalSelection {
                        action: BridgeAction::Option(0),
                        policy_probs: [0.0; MAX_CANDIDATES],
                        is_random_explore: false,
                    };
                }
                if let (Some(opening), Some((actor, _))) = (&slot.opening, slot.pending_mulligan) {
                    let seat_idx = usize::from(actor.index()).min(1);
                    let max_cost = personas
                        .get(slot.seat_personas[seat_idx])
                        .map_or(3, |p| p.mulligan_max_cost);
                    return TacticalSelection {
                        action: opening::select_tactical_mulligan(opening, pack, actor, max_cost),
                        policy_probs: [0.0; MAX_CANDIDATES],
                        is_random_explore: false,
                    };
                }
                let (Some(session), Some(req)) = (&slot.session, slot.pending) else {
                    return TacticalSelection {
                        action: BridgeAction::Option(0),
                        policy_probs: [0.0; MAX_CANDIDATES],
                        is_random_explore: false,
                    };
                };
                let seat_idx = usize::from(req.actor.index()).min(1);
                let p_idx = slot.seat_personas[seat_idx];
                let persona = personas.get(p_idx).unwrap_or(&fallback);
                select_tactical_action_with_policy(
                    session,
                    pack,
                    req,
                    persona,
                    temperature,
                    epsilon,
                    &mut slot.bot_rng,
                    &slot.cand_to_native,
                )
            })
            .collect();
        let mut actions = Vec::with_capacity(selections.len());
        let mut probabilities = Vec::with_capacity(selections.len());
        let mut explored = Vec::with_capacity(selections.len());
        for selection in selections {
            actions.push(selection.action);
            probabilities.push(selection.policy_probs);
            explored.push(selection.is_random_explore);
        }
        (actions, probabilities, explored)
    }
}

fn publish_opening_mulligan(
    slot: &mut RiftboundEnvSlot,
    pack: &LoadedPack,
    decks: &[LoadedDeck],
    actor: SeatId,
    request_id: u32,
    enable_priv: bool,
) {
    let Some(opening) = slot.opening.as_ref() else {
        return;
    };
    let cand_len = opening
        .observe(actor)
        .and_then(|view| view.candidates().map(<[CandidateAction]>::len))
        .unwrap_or(0)
        .min(MAX_CANDIDATES);
    slot.pending_mulligan = Some((actor, request_id));
    slot.cand_to_native = (0..cand_len).map(|i| i as u16).collect();
    let deck_pair = [&decks[slot.deck_indices[0]], &decks[slot.deck_indices[1]]];
    let align = opening::encode_opening_public(
        opening,
        pack,
        actor,
        PublicMatchContext {
            starting_seat: slot.starting_seat,
            decks: deck_pair,
        },
        &slot.history,
        &mut slot.public_frame,
    );
    if enable_priv {
        encode_opening_privileged(opening, pack, actor, &align, &mut slot.priv_frame);
    }
}

#[allow(clippy::too_many_arguments)]
fn reset_single_slot(
    slot: &mut RiftboundEnvSlot,
    pack: &'static LoadedPack,
    rules: &Arc<DuelRules<'static>>,
    decks: &[LoadedDeck],
    personas: &[TacticalPersona],
    da: usize,
    db: usize,
    seed: u64,
    first: Option<SeatId>,
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) {
    slot.deck_indices = [da, db];
    slot.seed = seed;
    slot.bot_rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x9E37_79B9_7F4A_7C15);
    slot.history.clear();
    slot.trace.clear();
    slot.total_decisions = 0;
    slot.last_error = None;
    slot.done = false;
    slot.winner_seat = None;
    slot.opening = None;
    slot.pending_mulligan = None;
    slot.pending = None;
    slot.cand_to_native.clear();
    slot.session = None;
    slot.starting_seat = None;
    slot.history_source = None;

    let init_res: Result<Opening<Xoshiro256PlusPlus>, String> = (|| {
        let prepared = PreparedOpening::new(&pack.view, [&decks[da].spec, &decks[db].spec])
            .map_err(|e| format!("opening prepare: {e}"))?;
        let mut opening = prepared
            .start(first, Xoshiro256PlusPlus::from_seed(seed))
            .map_err(|e| format!("opening start: {e}"))?;
        slot.starting_seat = Some(opening.first());
        if !folding.expose_mulligan {
            let zones = opening.zones();
            // Universal curve mulligan using each seat's assigned persona max-cost threshold.
            for _ in 0..2 {
                match opening.advance() {
                    OpeningProgress::Mulligan { actor, request_id } => {
                        let seat_idx = usize::from(actor.index()).min(1);
                        let max_cost = personas
                            .get(slot.seat_personas[seat_idx])
                            .map_or(3, |p| p.mulligan_max_cost);
                        let handles = zones
                            .owned(actor, SeatZone::Hand)
                            .and_then(|hz| {
                                opening
                                    .observe(actor)
                                    .map(|v| select_mulligan_handles(&v, pack, hz, max_cost))
                            })
                            .unwrap_or_default();
                        opening
                            .submit_mulligan(actor, request_id, &handles)
                            .map_err(|e| format!("mulligan: {e}"))?;
                    }
                    _ => break,
                }
            }
        }
        Ok(opening)
    })();

    let opening = match init_res {
        Ok(opening) => opening,
        Err(err) => {
            slot.done = true;
            slot.last_error = Some(err);
            slot.public_frame.clear();
            slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
            slot.priv_frame.clear();
            return;
        }
    };

    if let OpeningProgress::Mulligan { actor, request_id } = opening.advance() {
        slot.opening = Some(opening);
        publish_opening_mulligan(slot, pack, decks, actor, request_id, enable_priv);
        return;
    }

    let duel_res = opening
        .into_beginning()
        .ok_or_else(|| "opening did not transition into beginning".to_owned())
        .and_then(|entry| {
            Duel::from_prepared(&pack.view, entry, Arc::clone(rules))
                .map_err(|e| format!("duel init: {e}"))
        });

    match duel_res {
        Ok(duel) => {
            slot.session = Some(RiftboundSession::new(duel));
            let _ = advance_and_fold(slot, pack, decks, folding, enable_priv, max_dec);
        }
        Err(err) => {
            slot.done = true;
            slot.last_error = Some(err);
            slot.public_frame.clear();
            slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
            slot.priv_frame.clear();
        }
    }
}

pub(super) fn capture_history_event<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    action: &BridgeAction,
) -> Option<(PublicHistoryEvent, Option<EntityRef>)> {
    let view = session.observe(actor)?;
    let prompt = session.public_prompt_context(actor);
    let (index, selected_count) = match action {
        BridgeAction::Option(index) => (Some(*index), 1),
        BridgeAction::Set(items) | BridgeAction::Ordered(items) => {
            (items.first().copied(), items.len())
        }
        BridgeAction::Allocate(items) => (items.first().map(|&(index, _)| index), items.len()),
        BridgeAction::Amount(_) => (None, 1),
    };
    let candidate = index.and_then(|index| view.candidates()?.get(usize::from(index)));
    let meta = ChoiceMeta::from_schema(
        view.choice_schema().unwrap_or(ChoiceSchema::Option),
        view.candidates().map_or(0, <[CandidateAction]>::len),
        actor.index(),
    );
    let destination = candidate
        .and_then(|candidate| {
            feat3::candidate_destination(
                candidate,
                prompt.as_ref().and_then(|p| p.target_zone),
                view.token_destination().is_some(),
            )
        })
        .or_else(|| prompt.as_ref().and_then(|p| p.target_zone));
    let cost = candidate.and_then(|candidate| view.priority_cost(candidate.cost_ref));
    let duel = session.duel();
    let source = prompt
        .as_ref()
        .and_then(|p| p.source_handle)
        .or_else(|| candidate.and_then(|candidate| candidate.subject))
        .and_then(|handle| duel.visible_choice_entity(actor, handle));
    let action_kind = candidate.map_or(feat3::UNKNOWN_ACTION, |candidate| candidate.kind);
    let hide = action_kind == PriorityActionKind::Hide as u16;
    let actor_card = prompt.as_ref().and_then(|p| p.source_card_def).or_else(|| {
        source.and_then(|entity| {
            duel.world()
                .resolve_entity(entity)
                .map(|state| state.definition)
        })
    });
    let public_card = if hide {
        None
    } else {
        source
            .and_then(|entity| public_history_card(session, actor, entity))
            .or_else(|| {
                let id = prompt.as_ref()?.source_chain_id?;
                session
                    .observe(other_seat(actor))?
                    .public_chain_items()
                    .into_iter()
                    .find(|item| item.chain_id == id)?
                    .declared_card_def
                    .map(encode_card_id)
            })
    };
    let mut event = PublicHistoryEvent {
        turn: view.turn,
        actor_seat: actor.index(),
        action_kind,
        actor_card_def_idx: actor_card.map_or(PAD_CARD_ID, encode_card_id),
        public_card_def_idx: public_card.unwrap_or(PAD_CARD_ID),
        phase_code: feat3::phase_index(view.phase) as u8,
        energy_cost: cost.map_or(0, |cost| cost.energy),
        power_cost: cost.map_or(0, |cost| cost.power),
        schema_kind: meta.schema_kind,
        destination,
        selected_count,
    };
    if hide {
        event.energy_cost = 0;
        event.power_cost = 0;
    }
    Some((event, source.filter(|_| !hide)))
}

fn encode_card_id(definition: CardDefId) -> u16 {
    u16::try_from(definition.0)
        .ok()
        .and_then(|id| id.checked_add(CARD_ID_OFFSET))
        .unwrap_or(PAD_CARD_ID)
}

fn public_history_card<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    source: EntityRef,
) -> Option<u16> {
    let opponent = SeatId::new(1 - actor.index())?;
    let duel = session.duel();
    let zone = duel.world().locate(source.entity)?.zone;
    let visibility = duel.world().zone(zone)?.visible_to;
    if !(visibility.contains(actor) && visibility.contains(opponent)) {
        return None;
    }

    // The action may have changed incarnations. Only confirm a face projected
    // by the opponent's observation for the same object in a public zone.
    session
        .observe(opponent)?
        .cards_in(zone)?
        .iter()
        .find_map(|card| {
            let visible = duel.visible_choice_entity(opponent, card.handle)?;
            duel.world()
                .same_object(visible, source)
                .then(|| encode_card_id(card.definition))
        })
}

pub(super) fn revise_history_event<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
    event: &mut PublicHistoryEvent,
    source: Option<EntityRef>,
) {
    let Some(source) = source else { return };
    let actor = SeatId::new(event.actor_seat).expect("accepted action has a valid actor");
    if let Some(face) = public_history_card(session, actor, source) {
        event.public_card_def_idx = face;
    }
    let duel = session.duel();
    let observer = other_seat(actor);
    let Some(view) = session.observe(observer) else {
        return;
    };
    let items = view.public_chain_items();
    let matching = items.iter().rev().find(|item| {
        item.controller == actor
            && item.declared_card_def.is_some()
            && item
                .source_handle
                .or(item.physical_handle)
                .and_then(|handle| duel.visible_choice_entity(observer, handle))
                .is_some_and(|entity| duel.world().same_object(entity, source))
    });
    let Some(item) = matching else { return };
    let Some(entry) = duel
        .turn()
        .priority()
        .chain()
        .iter()
        .find(|entry| entry.id == item.chain_id)
    else {
        return;
    };
    event.public_card_def_idx = item.declared_card_def.map_or(PAD_CARD_ID, encode_card_id);
    let receipt = match &entry.payload {
        Item::Spell(spell) => Some(&spell.paid.receipt),
        Item::Deployment(deployment) => Some(&deployment.paid.receipt),
        Item::Activation(activation) => Some(&activation.paid.receipt),
        Item::Trigger { prepared, .. } => prepared.payment.as_ref(),
        Item::Token(_) => None,
    };
    if let Some(receipt) = receipt {
        let spent = |id| {
            u8::try_from(id).ok().map_or(0, |id| {
                receipt.spent_amount(actor, tcg_core::play::ResourceId(id))
            })
        };
        event.energy_cost = [Some(pack.energy_resource), pack.energy_showdown_resource]
            .into_iter()
            .flatten()
            .fold(0u32, |sum, id| sum.saturating_add(spent(id)));
        event.power_cost = pack
            .power_resources
            .map(Some)
            .into_iter()
            .chain([
                Some(pack.wild_resource),
                pack.power_spell_resource,
                pack.power_gear_resource,
            ])
            .flatten()
            .fold(0u32, |sum, id| sum.saturating_add(spent(id)));
    }
}

#[allow(clippy::too_many_arguments)]
fn step_opening_slot(
    slot: &mut RiftboundEnvSlot,
    pack: &LoadedPack,
    rules: &Arc<DuelRules<'static>>,
    decks: &[LoadedDeck],
    action: &BridgeAction,
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) -> StepStatus {
    let fail = |slot: &mut RiftboundEnvSlot, message: String| {
        slot.done = true;
        slot.last_error = Some(message.clone());
        slot.opening = None;
        slot.pending_mulligan = None;
        slot.cand_to_native.clear();
        slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
        StepStatus {
            done: true,
            total_decisions: slot.total_decisions,
            error: Some(message),
            ..StepStatus::default()
        }
    };
    let (Some(opening), Some((actor, request_id))) = (slot.opening.as_mut(), slot.pending_mulligan)
    else {
        return fail(slot, "opening mulligan step missing pending state".into());
    };
    let BridgeAction::Set(indices) = action else {
        return fail(
            slot,
            format!("opening mulligan requires BridgeAction::Set, got {action:?}"),
        );
    };
    let schema = ChoiceSchema::Set { min: 0, max: 2 };
    if !schema.accepts_selection(&slot.cand_to_native, indices) {
        return fail(
            slot,
            format!("invalid mulligan selection {indices:?} for ballot"),
        );
    }
    let Some(handles) = opening.observe(actor).and_then(|view| {
        let cands = view.candidates()?;
        indices
            .iter()
            .map(|&idx| cands.get(usize::from(idx))?.subject)
            .collect::<Option<Vec<_>>>()
    }) else {
        return fail(slot, "unable to resolve mulligan candidate handles".into());
    };
    if folding.record_trace {
        slot.trace.push(RawTraceRecord {
            decision_index: slot.total_decisions,
            actor_seat: actor.index(),
            request_id,
            folded: false,
            action: action.clone(),
        });
    }
    if let Err(err) = opening.submit_mulligan(actor, request_id, &handles) {
        return fail(slot, format!("mulligan submit error: {err}"));
    }
    // Only the public mulligan count is recorded; card faces stay strictly private.
    slot.history.push(PublicHistoryEvent {
        turn: 0,
        actor_seat: actor.index(),
        action_kind: MULLIGAN_ACTION,
        actor_card_def_idx: PAD_CARD_ID,
        public_card_def_idx: PAD_CARD_ID,
        phase_code: 0,
        energy_cost: 0,
        power_cost: 0,
        schema_kind: 1,
        destination: None,
        selected_count: indices.len(),
    });
    slot.total_decisions = slot.total_decisions.saturating_add(1);
    slot.pending_mulligan = None;
    slot.cand_to_native.clear();

    match opening.advance() {
        OpeningProgress::Mulligan {
            actor: next_actor,
            request_id: next_req,
        } => {
            publish_opening_mulligan(slot, pack, decks, next_actor, next_req, enable_priv);
            StepStatus {
                done: false,
                winner_seat: None,
                folded_steps: 0,
                total_decisions: slot.total_decisions,
                reward_seat_0: 0.0,
                reward_seat_1: 0.0,
                error: None,
            }
        }
        OpeningProgress::Beginning { .. } | OpeningProgress::FirstMain { .. } => {
            let Some(opening) = slot.opening.take() else {
                return fail(slot, "missing opening state at handoff".into());
            };
            let Some(entry) = opening.into_beginning() else {
                return fail(slot, "opening did not transition into beginning".into());
            };
            let duel = match Duel::from_prepared(&pack.view, entry, Arc::clone(rules)) {
                Ok(duel) => duel,
                Err(err) => return fail(slot, format!("duel init: {err}")),
            };
            slot.session = Some(RiftboundSession::new(duel));
            advance_and_fold(slot, pack, decks, folding, enable_priv, max_dec)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_single_slot(
    slot: &mut RiftboundEnvSlot,
    pack: &LoadedPack,
    rules: &Arc<DuelRules<'static>>,
    decks: &[LoadedDeck],
    action: &BridgeAction,
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) -> StepStatus {
    if slot.done {
        return StepStatus {
            done: true,
            winner_seat: slot.winner_seat,
            folded_steps: 0,
            total_decisions: slot.total_decisions,
            reward_seat_0: 0.0,
            reward_seat_1: 0.0,
            error: slot.last_error.clone(),
        };
    }

    if slot.opening.is_some() {
        return step_opening_slot(
            slot,
            pack,
            rules,
            decks,
            action,
            folding,
            enable_priv,
            max_dec,
        );
    }

    let (Some(session), Some(req)) = (slot.session.as_mut(), slot.pending) else {
        slot.done = true;
        return StepStatus {
            done: true,
            error: Some("step called on slot without pending request".into()),
            ..StepStatus::default()
        };
    };

    let native_action;
    let action = if let BridgeAction::Option(index) = action {
        let Some(&native) = slot.cand_to_native.get(usize::from(*index)) else {
            slot.done = true;
            slot.last_error = Some(format!("public option index out of range: {index}"));
            slot.pending = None;
            slot.cand_to_native.clear();
            slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
            return StepStatus {
                done: true,
                total_decisions: slot.total_decisions,
                error: slot.last_error.clone(),
                ..StepStatus::default()
            };
        };
        native_action = BridgeAction::Option(native);
        &native_action
    } else {
        action
    };
    let history_event = capture_history_event(session, req.actor, action);

    if folding.record_trace {
        slot.trace.push(RawTraceRecord {
            decision_index: slot.total_decisions,
            actor_seat: req.actor.index(),
            request_id: req.request.get(),
            folded: false,
            action: action.clone(),
        });
    }

    let input = to_session_input(session, req, action);
    if let Err(err) = session.submit(req.actor, req.request, &input) {
        slot.done = true;
        slot.last_error = Some(format!("submit error: {err}"));
        slot.pending = None;
        slot.cand_to_native.clear();
        slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
        return StepStatus {
            done: true,
            total_decisions: slot.total_decisions,
            error: slot.last_error.clone(),
            ..StepStatus::default()
        };
    }
    if let Some((mut event, source)) = history_event {
        revise_history_event(session, pack, &mut event, source);
        slot.history_source = source;
        slot.history.push(event);
    }
    slot.total_decisions = slot.total_decisions.saturating_add(1);
    slot.pending = None;
    slot.cand_to_native.clear();

    advance_and_fold(slot, pack, decks, folding, enable_priv, max_dec)
}

fn decision_cap(
    slot: &mut RiftboundEnvSlot,
    max_dec: u32,
    folded_steps: u32,
) -> Option<StepStatus> {
    if slot.total_decisions < max_dec {
        return None;
    }
    slot.done = true;
    slot.winner_seat = None;
    slot.pending = None;
    slot.cand_to_native.clear();
    slot.public_frame.choice_meta = ChoiceMeta::terminal(None, false);
    Some(StepStatus {
        done: true,
        winner_seat: None,
        folded_steps,
        total_decisions: slot.total_decisions,
        reward_seat_0: 0.0,
        reward_seat_1: 0.0,
        error: None,
    })
}

fn forced_action<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
) -> Option<BridgeAction> {
    let view = session.observe(request.actor)?;
    let (schema, len) = extract_choice_info(&view, Some(request));
    try_fold_forced(schema, len).filter(|action| match action {
        BridgeAction::Set(items) | BridgeAction::Ordered(items) => {
            session
                .set_prefix_legality(request, items, MAX_CANDIDATES)
                .1
        }
        _ => true,
    })
}

fn advance_and_fold(
    slot: &mut RiftboundEnvSlot,
    pack: &LoadedPack,
    decks: &[LoadedDeck],
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) -> StepStatus {
    let mut folded_steps = 0_u32;
    loop {
        if let Some(status) = decision_cap(slot, max_dec, folded_steps) {
            return status;
        }

        let Some(session) = slot.session.as_mut() else {
            slot.done = true;
            return StepStatus {
                done: true,
                error: Some("missing session".into()),
                ..StepStatus::default()
            };
        };

        let progress = session.advance();
        if let Some(source) = slot.history_source.take()
            && let Some(event) = slot.history.last_mut()
        {
            revise_history_event(session, pack, event, Some(source));
        }
        match progress {
            Ok(SessionProgress::Finished { winner }) => {
                let w = winner.index();
                slot.done = true;
                slot.winner_seat = Some(w);
                slot.pending = None;
                slot.cand_to_native.clear();
                slot.public_frame.choice_meta = ChoiceMeta::terminal(Some(w), false);
                return StepStatus {
                    done: true,
                    winner_seat: Some(w),
                    folded_steps,
                    total_decisions: slot.total_decisions,
                    reward_seat_0: if w == 0 { 1.0 } else { -1.0 },
                    reward_seat_1: if w == 1 { 1.0 } else { -1.0 },
                    error: None,
                };
            }
            Ok(SessionProgress::Choice(req)) => {
                let indices = candidate_native_indices(session, pack, req, folding);
                let folded_act = (folding.fold_forced_single
                    && folded_steps < folding.max_consecutive_folds)
                    .then(|| {
                        forced_action(session, req).or_else(|| {
                            if folding.fold_equivalent_runes
                                && let [index] = indices.as_slice()
                                && session.observe(req.actor)?.choice_schema()
                                    == Some(ChoiceSchema::Option)
                            {
                                Some(BridgeAction::Option(*index))
                            } else {
                                None
                            }
                        })
                    })
                    .flatten();

                if let Some(act) = folded_act {
                    if folding.record_trace {
                        slot.trace.push(RawTraceRecord {
                            decision_index: slot.total_decisions,
                            actor_seat: req.actor.index(),
                            request_id: req.request.get(),
                            folded: true,
                            action: act.clone(),
                        });
                    }
                    let history_event = capture_history_event(session, req.actor, &act);
                    let input = to_session_input(session, req, &act);
                    if let Err(err) = session.submit(req.actor, req.request, &input) {
                        slot.done = true;
                        slot.last_error = Some(format!("folded submit error: {err}"));
                        slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
                        return StepStatus {
                            done: true,
                            folded_steps,
                            total_decisions: slot.total_decisions,
                            error: slot.last_error.clone(),
                            ..StepStatus::default()
                        };
                    }
                    if let Some((mut event, source)) = history_event {
                        revise_history_event(session, pack, &mut event, source);
                        slot.history_source = source;
                        slot.history.push(event);
                    }
                    folded_steps = folded_steps.saturating_add(1);
                    slot.total_decisions = slot.total_decisions.saturating_add(1);
                    continue;
                }

                // Expose non-trivial decision frame to caller
                slot.pending = Some(req);
                slot.cand_to_native = indices;
                let deck_pair = [&decks[slot.deck_indices[0]], &decks[slot.deck_indices[1]]];
                let align = encode_public_with_ballot(
                    session,
                    pack,
                    req.actor,
                    EncodedBallot {
                        request: Some(req),
                        indices: &slot.cand_to_native,
                    },
                    PublicMatchContext {
                        starting_seat: slot.starting_seat,
                        decks: deck_pair,
                    },
                    &slot.history,
                    &mut slot.public_frame,
                );
                if enable_priv {
                    encode_privileged(
                        session.duel(),
                        pack,
                        req.actor,
                        &align,
                        &mut slot.priv_frame,
                    );
                }
                return StepStatus {
                    done: false,
                    winner_seat: None,
                    folded_steps,
                    total_decisions: slot.total_decisions,
                    reward_seat_0: 0.0,
                    reward_seat_1: 0.0,
                    error: None,
                };
            }
            Err(err) => {
                slot.done = true;
                slot.last_error = Some(format!("advance error: {err}"));
                slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
                return StepStatus {
                    done: true,
                    folded_steps,
                    total_decisions: slot.total_decisions,
                    error: slot.last_error.clone(),
                    ..StepStatus::default()
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use tcg_riftbound::{resources::RuneActionKind, setup::SeatZone};

    use super::{
        BridgeAction, FoldingConfig, RiftboundEnvPoolCore, RiftboundEnvSlot, decision_cap,
    };

    #[test]
    fn global_features_track_native_exhaust_and_recycle() {
        let Some(pack_path) = std::env::var_os("TCG_PACK_PATH")
            .map(PathBuf::from)
            .or_else(|| crate::riftbound::tests::real_pack_and_decks().map(|(pack, _)| pack))
        else {
            return;
        };
        let decks = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tcg_database/games/riftbound/decks/tournament");
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                ..FoldingConfig::default()
            },
        )
        .expect("signed pack loads");
        pool.reset_all(&[(0, 1, 20261206)]).unwrap();
        let before = pool.slots[0].public_frame.global_feat;
        let first_actor = pool.slots[0].pending.unwrap().actor;
        let (exhaust, handle, domain) = {
            let mapping = &pool.slots[0].cand_to_native;
            let session = pool.slots[0].session.as_ref().unwrap();
            let view = session.observe(first_actor).unwrap();
            let candidates = view.candidates().unwrap();
            let (index, candidate) = mapping
                .iter()
                .map(|&native| &candidates[usize::from(native)])
                .enumerate()
                .find(|(_, candidate)| candidate.kind == RuneActionKind::Exhaust as u16)
                .expect("the opening actor can exhaust a ready rune");
            let handle = candidate.subject.unwrap();
            let runes = session
                .duel()
                .zones()
                .owned(first_actor, SeatZone::Runes)
                .unwrap();
            let card = view
                .cards_in(runes)
                .unwrap()
                .iter()
                .find(|card| card.handle == handle)
                .unwrap();
            let mask = pool.pack.quick_meta(card.definition).rune_domain_mask;
            assert!(mask.is_power_of_two());
            (
                u16::try_from(index).unwrap(),
                handle,
                mask.trailing_zeros() as usize,
            )
        };
        let status = pool.step_all(&[BridgeAction::Option(exhaust)]).unwrap();
        assert!(!status[0].done && status[0].error.is_none());
        assert_eq!(pool.slots[0].pending.unwrap().actor, first_actor);
        let exhausted = pool.slots[0].public_frame.global_feat;
        assert!((exhausted[72] - before[72] - 1.0 / 12.0).abs() < 1e-6);
        assert!((exhausted[89 + domain] - before[89 + domain] + 1.0 / 12.0).abs() < 1e-6);
        let recycle = {
            let session = pool.slots[0].session.as_ref().unwrap();
            let view = session.observe(first_actor).unwrap();
            let candidates = view.candidates().unwrap();
            pool.slots[0]
                .cand_to_native
                .iter()
                .map(|&native| &candidates[usize::from(native)])
                .position(|candidate| {
                    candidate.kind == RuneActionKind::Recycle as u16
                        && candidate.subject == Some(handle)
                })
                .expect("the exhausted rune remains recyclable")
        };
        let status = pool
            .step_all(&[BridgeAction::Option(u16::try_from(recycle).unwrap())])
            .unwrap();
        assert!(!status[0].done && status[0].error.is_none());
        let recycled = pool.slots[0].public_frame.global_feat;
        assert!((recycled[77 + domain] - exhausted[77 + domain] - 1.0 / 6.0).abs() < 1e-6);
        assert!((recycled[83 + domain] - exhausted[83 + domain] + 1.0 / 12.0).abs() < 1e-6);
        assert_eq!(recycled[72], exhausted[72]);
    }

    #[test]
    fn tactical_policy_uses_public_indices_before_epsilon_exploration() {
        let Some((pack, decks)) = crate::riftbound::tests::real_pack_and_decks() else {
            return;
        };
        let mut pool =
            RiftboundEnvPoolCore::new(&pack, &decks, 2, false, FoldingConfig::default()).unwrap();
        let matchups = [(0, 1, 20261208), (0, 1, 20261208)];
        pool.reset_all(&matchups).unwrap();
        pool.slots[1].done = true;
        let (actions, probabilities, explored) = pool.select_tactical_actions_with_policy(1.0, 0.0);
        let count = pool.slots[0].cand_to_native.len();
        assert!(count > 1);
        assert!((probabilities[0][..count].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(probabilities[0][count..].iter().all(|&value| value == 0.0));
        assert!(probabilities[1].iter().all(|&value| value == 0.0));
        assert_eq!(explored, vec![false, false]);
        assert!(pool.validate_public_action(0, &actions[0]).is_ok());

        let (actions, pre_exploration, explored) =
            pool.select_tactical_actions_with_policy(1.0, 1.0);
        assert_eq!(probabilities, pre_exploration);
        assert_eq!(explored, vec![true, false]);
        assert!(pool.validate_public_action(0, &actions[0]).is_ok());
    }

    #[test]
    fn decision_cap_is_terminal_and_zero_sum() {
        let mut slot = RiftboundEnvSlot::new_empty(0);
        slot.total_decisions = 1;
        let status = decision_cap(&mut slot, 1, 0).expect("slot has reached the decision limit");
        assert!(status.done && slot.done);
        assert_eq!(status.winner_seat, None);
        assert_eq!(status.error, None);
        assert_eq!((status.reward_seat_0, status.reward_seat_1), (0.0, 0.0));
    }
}
