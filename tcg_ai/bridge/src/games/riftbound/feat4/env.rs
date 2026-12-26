//! Native feat4 environment. Opening and duel requests share the same scoped
//! action wire; no legacy folding, policies, cached privileged features or logits.
use super::{
    Decklist, OpeningCodec, PublicHistory, RequestCodec, Symbol, encode_opening, encode_request,
};
use crate::{
    common::features::{OppDecklistVisibility, RequestEntityKey, UniversalWorldIr, Verb},
    common::schema::BridgeAction,
    riftbound::pack_store::{LoadedDeck, LoadedPack, load_pack_and_decks},
    synergy::{LoadedSynergySidecar, populate_world_synergy, sidecar::hex_lower},
    tactical_bot::{
        PersonaSuite, TacticalPersona, baseline, select_mulligan_handles,
        select_tactical_action_with_policy,
    },
};
use rayon::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};
use tcg_core::{SeatId, ZoneId, deck_validator::LegalityPolicy, random::Xoshiro256PlusPlus};
use tcg_riftbound::{
    duel::{Duel, DuelRules, RiftboundSession, SessionProgress, SessionRequest},
    hidden::FACE_DOWN,
    resources::PaymentVersion,
    setup::{Opening, OpeningProgress, PreparedOpening, SeatZone},
};

#[cfg(feature = "python")]
pub(crate) mod consequence;
mod endgame;
mod g1_cases;
mod restricted;
pub(crate) mod transition;
pub use endgame::{EndgameMetrics, TraceEntry};
pub use transition::{TransitionBatch, TransitionBudget};

type Rng = Xoshiro256PlusPlus;
pub(super) type Session = RiftboundSession<'static, Rng>;

// Shared by public transition simulation and privileged counterfactuals.
fn quiet(session: &Session, req: SessionRequest) -> bool {
    use tcg_riftbound::{
        duel::{PriorityPrompt, SessionPhase},
        priority::Window,
    };

    let duel = session.duel();
    let p = duel.turn().priority();
    matches!(
        req.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ) && matches!(p.window(), Window::Main(_))
        && p.chain().is_empty()
        && p.showdown().is_none()
        && duel.pending_triggers().is_empty()
}

/// A row is [kind, value, viewer, request]. Nonpointers have zero scope.
pub type WirePath = Vec<[u64; 4]>;
const VERBS: [Verb; 32] = {
    use Verb::*;
    [
        Stop,
        Pass,
        EndTurn,
        AcceptOrPay,
        DeclineOrSkip,
        Play,
        PlayAlt1,
        PlayAlt2,
        HideOrSet,
        RevealOrFlip,
        Move,
        Attack,
        Block,
        EquipOrAttach,
        ChangeStance,
        Activate1,
        Activate2,
        Activate3,
        ResourceTap,
        ResourceRecycle,
        PaySacOrDiscard,
        SelectTarget,
        MulliganSwap,
        ChooseSet,
        ChooseOrder,
        ChooseAllocate,
        Mode1,
        Mode2,
        Mode3,
        Mode4,
        Reserved0,
        Reserved1,
    ]
};
fn row(s: &Symbol) -> [u64; 4] {
    match s {
        Symbol::Verb(v) => [0, *v as u64, 0, 0],
        Symbol::Pointer(k) => [1, k.index as u64, k.viewer.into(), k.request],
        Symbol::Integer(n) => [2, (*n).into(), 0, 0],
    }
}
pub fn to_wire(path: &[Symbol]) -> WirePath {
    path.iter().map(row).collect()
}
pub fn from_wire(path: &[[u64; 4]]) -> Result<Vec<Symbol>, String> {
    path.iter()
        .map(|&s| match s {
            [0, v @ 0..=31, 0, 0] => Ok(Symbol::Verb(VERBS[v as usize])),
            [1, index, viewer @ 0..=1, request] => Ok(Symbol::Pointer(RequestEntityKey {
                index: index.try_into().map_err(|_| "pointer overflow")?,
                viewer: viewer as u8,
                request,
            })),
            [2, n @ 0..=15, 0, 0] => Ok(Symbol::Integer(n as u8)),
            _ => Err("invalid feat4 symbol or scope".into()),
        })
        .collect()
}

/// CSR paths for either a list of complete actions or one allowed-symbol list per prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedPaths {
    pub offsets: Vec<u64>,
    pub symbols: WirePath,
}
impl PackedPaths {
    pub fn pack(paths: &[Vec<Symbol>]) -> Self {
        let mut offsets = Vec::with_capacity(paths.len() + 1);
        let mut symbols = Vec::with_capacity(paths.iter().map(Vec::len).sum());
        offsets.push(0);
        for path in paths {
            symbols.extend(path.iter().map(row));
            offsets.push(symbols.len() as u64);
        }
        Self { offsets, symbols }
    }
}

pub struct SearchRoot<'a> {
    pub fold_equivalent_runes: bool,
    pub suppress_basic_runes: bool,
    pub session: &'a Session,
    pub request: SessionRequest,
    pub history: &'a PublicHistory,
    pub first: Option<SeatId>,
    pub pack: &'static LoadedPack,
    pub own: &'a LoadedDeck,
    /// Only public lists, in absolute seat order. None for a closed-list request.
    pub decks: Option<[&'a LoadedDeck; 2]>,
    pub world_synergy: Option<SynergyRuntime>,
}

#[derive(Clone)]
enum State {
    Mulligan(Box<Opening<Rng>>, Arc<DuelRules<'static>>),
    Main(Box<Session>, SessionRequest),
    Finished(SeatId),
    Errored(String),
}
#[derive(Clone)]
struct Slot {
    use_deck_summary: bool,
    suppress_basic_runes: bool,
    state: State,
    history: PublicHistory,
    first: SeatId,
    fixed_first: Option<SeatId>,
    decks: [usize; 2],
    custom_decks: Option<Arc<[LoadedDeck; 2]>>,
    opening_seed: u64,
    seed: u64,
    personas: [usize; 2],
    trace: Option<Arc<Vec<TraceEntry>>>,
}

pub type RestrictedForks<T> = (T, Vec<usize>, Vec<String>, Vec<Option<String>>);
pub type ResilientStepOutput = (Vec<Option<u8>>, Vec<Option<String>>);
pub type FoldedStepOutput = (Vec<Option<u8>>, Vec<Option<String>>, Vec<u32>);
pub type HumanReplaySlotMeta = (usize, usize, usize, u8, u8, u32, bool, WirePath);

pub struct PrivilegedBatch {
    pub slot_ids: Vec<u64>,
    pub offsets: Vec<u64>,
    pub cards: Vec<[u64; 4]>,
}

#[derive(Clone, Copy)]
struct TacticalOpts {
    temperature: f32,
    epsilon: f32,
    legacy: bool,
    use_slot_personas: bool,
    max_teacher_paths: usize,
}

struct TacticalChoice {
    step_path: Vec<Symbol>,
    soft_paths: Vec<Vec<Symbol>>,
    teacher_probs: Vec<f32>,
    is_random_explore: bool,
    persona_id: u8,
}

pub struct ObservedActive {
    pub worlds: Vec<UniversalWorldIr>,
    pub slot_ids: Vec<u64>,
    pub winners: Vec<i16>,
}

pub struct ActiveActors {
    pub slot_ids: Vec<u64>,
    pub actors: Vec<u8>,
    pub winners: Vec<i16>,
}

pub struct TacticalBatch {
    pub slot_ids: Vec<u64>,
    pub winners: Vec<i16>,
    pub worlds: Vec<UniversalWorldIr>,
    pub step_paths: Vec<Vec<Symbol>>,
    pub frame_path_offsets: Vec<u64>,
    pub paths: Vec<Vec<Symbol>>,
    pub teacher_probs: Vec<f32>,
    pub masks: Vec<Vec<Symbol>>,
    pub is_forced: Vec<bool>,
    pub is_random_explore: Vec<bool>,
    pub persona_ids: Vec<u8>,
    pub errors: Vec<(usize, String)>,
}

pub struct ObserveLegalBatch {
    pub transition: Option<TransitionBatch>,
    pub forced_slots: Vec<u64>,
    pub forced_paths: Vec<Vec<Symbol>>,
    pub model_slots: Vec<u64>,
    pub worlds: Vec<UniversalWorldIr>,
    pub exhaustive: Vec<bool>,
    pub frame_offsets: Vec<u64>,
    pub paths: Vec<Vec<Symbol>>,
    pub masks: Vec<Vec<Symbol>>,
    pub errors: Vec<(usize, String)>,
}

/// Deterministic all-Pass chain settlement outcome computed on a read-only clone of an active slot.
#[derive(Clone, Debug)]
pub struct AllPassOutcome {
    pub slot_id: u64,
    /// 0 = cleared, 1 = terminal, 2 = skipped (no chain / non-pass choice / cap / error).
    pub status: u8,
    pub opp_lethal: bool,
    pub own_lethal: bool,
    pub provably_lost_public: bool,
    pub score_swing: f32,
    pub own_score: u32,
    pub opp_score: u32,
    pub win_target: u32,
}

pub enum Decision<'a> {
    Opening(OpeningCodec),
    Main(RequestCodec<'a, 'static, Rng>),
}
impl Decision<'_> {
    pub fn world(&self) -> &UniversalWorldIr {
        match self {
            Self::Opening(c) => &c.world,
            Self::Main(c) => &c.world,
        }
    }
    pub fn into_world(self) -> UniversalWorldIr {
        match self {
            Self::Opening(c) => c.world,
            Self::Main(c) => c.world,
        }
    }
    pub fn encode(&self, action: &BridgeAction) -> Option<Vec<Symbol>> {
        match (self, action) {
            (Self::Opening(c), BridgeAction::Set(s)) => c.encode(s),
            (Self::Opening(_), _) => None,
            (Self::Main(c), a) => c.encode(a),
        }
    }
    pub fn decode(&self, path: &[Symbol]) -> Option<BridgeAction> {
        match self {
            Self::Opening(c) => c.decode(path),
            Self::Main(c) => c.decode(path),
        }
    }
    pub fn mask(&self, prefix: &[Symbol]) -> Vec<Symbol> {
        match self {
            Self::Opening(c) => c.mask(prefix),
            Self::Main(c) => c.mask(prefix),
        }
    }
    /// Every mask used to teacher-force a legal path, including the final STOP.
    pub fn path_masks(&self, path: &[Symbol]) -> Result<Vec<Vec<Symbol>>, String> {
        self.decode(path).ok_or("invalid complete sequence")?;
        Ok((0..path.len()).map(|i| self.mask(&path[..i])).collect())
    }
    pub fn legal_sequences(&self, limit: usize) -> (Vec<Vec<Symbol>>, bool) {
        if let Self::Main(c) = self {
            return c.legal_sequences(limit);
        }
        let mut paths = vec![];
        let mut stack = vec![vec![]];
        while let Some(p) = stack.pop() {
            if self.decode(&p).is_some() {
                if paths.len() == limit {
                    return (paths, false);
                }
                paths.push(p);
            } else {
                for s in self.mask(&p).into_iter().rev() {
                    let mut next = p.clone();
                    next.push(s);
                    stack.push(next);
                }
            }
        }
        (paths, true)
    }
}

#[derive(Clone)]
pub struct SynergyRuntime {
    pub sidecar: Arc<LoadedSynergySidecar>,
    pub rune_mask: Arc<[bool]>,
}

impl SynergyRuntime {
    pub fn new(
        pack: &'static LoadedPack,
        sidecar: Arc<LoadedSynergySidecar>,
    ) -> Result<Self, String> {
        if sidecar.raw_sha256 != pack.sha256 {
            return Err(format!(
                "synergy sidecar pack_sha256 mismatch: sidecar={} vs pack={}",
                hex_lower(&sidecar.raw_sha256),
                hex_lower(&pack.sha256)
            ));
        }
        if sidecar.card_count != pack.card_ids.len() {
            return Err(format!(
                "synergy sidecar card_count {} != pack card_ids.len() {}",
                sidecar.card_count,
                pack.card_ids.len()
            ));
        }
        if sidecar.meta.card_ids != pack.card_ids {
            return Err("synergy sidecar card_ids ordering does not match LoadedPack".into());
        }
        let rune_mask: Arc<[bool]> = (0..sidecar.card_count)
            .map(|i| pack.quick_meta(tcg_core::CardDefId(i as u32)).is_rune)
            .collect::<Vec<_>>()
            .into();
        Ok(Self { sidecar, rune_mask })
    }

    #[inline]
    pub fn populate(
        &self,
        world: &mut UniversalWorldIr,
        own_main_counts: Option<&BTreeMap<tcg_core::CardDefId, u16>>,
        legal_paths: Option<&[Vec<Symbol>]>,
    ) {
        populate_world_synergy(
            world,
            &self.sidecar,
            &self.rune_mask,
            own_main_counts,
            legal_paths,
        );
    }
}

pub struct EnvPool {
    pub pack: &'static LoadedPack,
    /// Public catalog of permitted deck templates, not slot-to-deck mappings.
    pub catalog: Vec<LoadedDeck>,
    slots: Vec<Option<Slot>>,
    visibility: OppDecklistVisibility,
    enable_privileged: bool,
    transition: Option<transition::Config>,
    synergy: Option<SynergyRuntime>,
    fold_equivalent_runes: bool,
    skip_forced: bool,
    suppress_basic_runes: bool,
    use_deck_summary: bool,
    allow_banned: bool,
    rules: Arc<DuelRules<'static>>,
    personas: PersonaSuite,
}
impl EnvPool {
    pub fn new(
        pack_path: &Path,
        decks_dir: &Path,
        size: usize,
        visibility: OppDecklistVisibility,
    ) -> Result<Self, String> {
        Self::new_with_payment(
            pack_path,
            decks_dir,
            size,
            visibility,
            PaymentVersion::Legacy,
        )
    }

    pub fn new_with_payment(
        pack_path: &Path,
        decks_dir: &Path,
        size: usize,
        visibility: OppDecklistVisibility,
        payment_version: PaymentVersion,
    ) -> Result<Self, String> {
        if size == 0 {
            return Err("a feat4 pool needs at least one slot".into());
        }
        let (pack, catalog) = load_pack_and_decks(pack_path, decks_dir)?;
        // The archive cache is process-wide. Each pool pins its own immutable
        // rules so a second pool cannot change quotes for an existing replay.
        let rules = if payment_version == pack.default_rules.payment_version() {
            Arc::clone(&pack.default_rules)
        } else {
            DuelRules::prepare_with_payment(&pack.view, pack.default_rules.zones(), payment_version)
                .map_err(|e| e.to_string())?
        };
        Ok(Self {
            pack,
            catalog,
            slots: vec![None; size],
            visibility,
            enable_privileged: false,
            transition: None,
            synergy: None,
            fold_equivalent_runes: false,
            skip_forced: false,
            suppress_basic_runes: payment_version == PaymentVersion::Auto,
            use_deck_summary: false,
            allow_banned: false,
            rules,
            personas: PersonaSuite::default_suite(),
        })
    }
    /// Opt in at construction time. The inference pool never caches hidden cards.
    pub fn with_privileged(mut self, enabled: bool) -> Self {
        self.enable_privileged = enabled;
        self
    }
    /// Enable the separate public action sidecar, without changing the world or policy ballot.
    pub fn with_transition(mut self, budget: TransitionBudget) -> Result<Self, String> {
        self.transition = Some(transition::Config::new(self.pack, budget)?);
        Ok(self)
    }
    pub fn transition_enabled(&self) -> bool {
        self.transition.is_some()
    }
    #[cfg(feature = "python")]
    pub(crate) fn transition_config(&self) -> Option<transition::Config> {
        self.transition
    }
    /// Enable the `feat4.1` public dynamic synergy matrix and 5-dim entity summary scalars.
    pub fn with_synergy(mut self, sidecar: Arc<LoadedSynergySidecar>) -> Result<Self, String> {
        self.synergy = Some(SynergyRuntime::new(self.pack, sidecar)?);
        Ok(self)
    }
    /// Load and cache a `TCGSYN01` sidecar strictly verified against `self.pack` (with optional E3 permutation).
    pub fn with_synergy_path(
        self,
        sidecar_path: &Path,
        permute_seed: Option<u64>,
    ) -> Result<Self, String> {
        let loaded =
            LoadedSynergySidecar::load_cached_for_pack(sidecar_path, self.pack, permute_seed)?;
        self.with_synergy(loaded)
    }
    pub fn synergy(&self) -> Option<&SynergyRuntime> {
        self.synergy.as_ref()
    }
    #[inline]
    fn own_main_counts_for<'a>(
        catalog: &'a [LoadedDeck],
        slot: &'a Slot,
        viewer: u8,
    ) -> Option<&'a BTreeMap<tcg_core::CardDefId, u16>> {
        if let Some(custom) = &slot.custom_decks {
            custom.get(usize::from(viewer)).map(|d| &d.main_counts)
        } else {
            slot.decks
                .get(usize::from(viewer))
                .and_then(|&idx| catalog.get(idx))
                .map(|d| &d.main_counts)
        }
    }
    /// Collapse strictly equivalent public basic rune actions to canonical representatives.
    pub fn with_fold_equivalent_runes(mut self, enabled: bool) -> Self {
        self.fold_equivalent_runes = enabled;
        self
    }
    pub fn fold_equivalent_runes(&self) -> bool {
        self.fold_equivalent_runes
    }

    pub fn with_suppress_basic_runes(mut self, enabled: bool) -> Self {
        self.diagnostic_rune_projection(enabled);
        self
    }

    /// Select a controller's candidate projection for a mixed-policy diagnostic.
    /// Neither payment, game state, journal nor the native ballot is changed.
    pub fn diagnostic_rune_projection(&mut self, enabled: bool) {
        self.suppress_basic_runes = enabled;
        for slot in self.slots.iter_mut().flatten() {
            slot.suppress_basic_runes = enabled;
        }
    }

    pub fn suppress_basic_runes(&self) -> bool {
        self.suppress_basic_runes
    }

    /// Search default only. Native step and replay still consume one request.
    pub fn with_skip_forced(mut self, enabled: bool) -> Self {
        self.skip_forced = enabled;
        self
    }

    pub fn skip_forced(&self) -> bool {
        self.skip_forced
    }

    pub fn with_deck_summary(mut self, enabled: bool) -> Self {
        self.use_deck_summary = enabled;
        self
    }

    pub fn use_deck_summary(&self) -> bool {
        self.use_deck_summary
    }

    /// Allow banlist-waived decks when resetting slots (e.g. full human deck pool).
    pub fn with_allow_banned(mut self, enabled: bool) -> Self {
        self.allow_banned = enabled;
        self
    }

    pub fn allow_banned(&self) -> bool {
        self.allow_banned
    }

    pub fn payment_version(&self) -> PaymentVersion {
        self.rules.payment_version()
    }

    pub fn load_personas(&mut self, yaml_text: &str) -> Result<(), String> {
        self.personas = PersonaSuite::from_yaml(yaml_text)?;
        Ok(())
    }

    pub fn persona_names(&self) -> Vec<String> {
        self.personas
            .personas
            .iter()
            .map(|p| p.name.clone())
            .collect()
    }

    fn privileged_cards_for(slot: &Slot, top_k: usize) -> Result<Vec<[u64; 4]>, String> {
        let (world, zones, actor, session) = match &slot.state {
            State::Mulligan(o, _) => {
                let OpeningProgress::Mulligan { actor, .. } = o.advance() else {
                    return Err("stale opening".into());
                };
                (o.world(), o.zones(), actor, None)
            }
            State::Main(s, r) => (s.duel().world(), s.duel().zones(), r.actor, Some(s)),
            State::Finished(_) => return Err("finished slot has no privileged frame".into()),
            State::Errored(msg) => {
                return Err(format!("errored slot has no privileged frame: {msg}"));
            }
        };
        let other = SeatId::new(1 - actor.index()).ok_or("invalid opponent")?;
        let mut rows = Vec::new();
        let hand = zones.owned(other, SeatZone::Hand).ok_or("missing hand")?;
        // Seen hand faces and revealed backs are fixed in the public belief
        // layout. Keep only the unknown slots, in physical zone order.
        let view = session.and_then(|s| s.observe(actor));
        let concealed = zones.concealed.into_iter().chain(
            zones
                .additional_battlefield(world)
                .map(|site| ZoneId(site.0 + 1)),
        );
        let mut next = [0, 0];
        for zone in std::iter::once(hand).chain(concealed) {
            let kind = usize::from(zone != hand);
            let visible = view
                .as_ref()
                .and_then(|v| v.cards_in(zone))
                .unwrap_or_default();
            for &entity in world.members(zone).ok_or("missing hidden zone")? {
                if session.is_some_and(|s| {
                    visible.iter().any(|card| {
                        s.duel()
                            .visible_choice_entity(actor, card.handle)
                            .is_some_and(|e| e.entity == entity)
                    })
                }) {
                    continue;
                }
                let card = world.entity(entity).ok_or("missing hidden card")?;
                if kind == 1 && (card.controller != other || card.orientation != FACE_DOWN) {
                    continue;
                }
                rows.push([u64::from(card.definition.0), kind as u64, 0, next[kind]]);
                next[kind] += 1;
            }
        }
        for seat in [actor, other] {
            let deck = zones
                .owned(seat, SeatZone::Deck)
                .and_then(|z| world.members(z))
                .ok_or("missing main deck")?;
            for (i, &entity) in deck.iter().take(top_k).enumerate() {
                let card = world.entity(entity).ok_or("missing deck card")?;
                rows.push([
                    u64::from(card.definition.0),
                    2,
                    u64::from(seat == actor),
                    i as u64,
                ]);
            }
        }
        Ok(rows)
    }

    /// Training only. Rows are raw definition, kind (hand, concealed, deck),
    /// viewer ownership, and zero-based position in the corresponding stream.
    pub fn privileged_cards(&self, id: usize, top_k: usize) -> Result<Vec<[u64; 4]>, String> {
        if !self.enable_privileged {
            return Err("privileged observation is disabled on this feat4 pool".into());
        }
        Self::privileged_cards_for(self.slot(id)?, top_k)
    }

    /// Parallel training-only privileged card extraction for a caller-selected subset of active slots.
    pub fn observe_privileged_for_slots(
        &mut self,
        slots: &[usize],
        top_k: usize,
    ) -> Result<PrivilegedBatch, String> {
        if !self.enable_privileged {
            return Err("privileged observation is disabled on this feat4 pool".into());
        }
        let mut selected = BTreeSet::new();
        for &id in slots {
            if !selected.insert(id) {
                return Err("duplicate slot in observe_privileged_for_slots".into());
            }
            if self.slot_winner_code(id)? != -1 {
                return Err(format!("slot {id} is not active"));
            }
        }
        let mut work: Vec<(usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                selected
                    .contains(&id)
                    .then(|| (id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let run = |item: &mut (usize, &mut Slot)| -> Result<(usize, Vec<[u64; 4]>), String> {
            Ok((item.0, Self::privileged_cards_for(item.1, top_k)?))
        };
        let mut by_slot: BTreeMap<usize, Vec<[u64; 4]>> = if work.len() >= 8 {
            work.par_iter_mut()
                .map(run)
                .collect::<Result<BTreeMap<_, _>, _>>()?
        } else {
            work.iter_mut()
                .map(run)
                .collect::<Result<BTreeMap<_, _>, _>>()?
        };
        let mut slot_ids = Vec::with_capacity(slots.len());
        let mut offsets = Vec::with_capacity(slots.len() + 1);
        offsets.push(0);
        let mut cards = Vec::new();
        for &id in slots {
            slot_ids.push(id as u64);
            cards.extend(by_slot.remove(&id).expect("computed slot"));
            offsets.push(cards.len() as u64);
        }
        Ok(PrivilegedBatch {
            slot_ids,
            offsets,
            cards,
        })
    }

    fn decision_for<'a>(
        pack: &'static LoadedPack,
        catalog: &'a [LoadedDeck],
        visibility: OppDecklistVisibility,
        fold_runes: bool,
        slot: &'a Slot,
    ) -> Result<Decision<'a>, String> {
        match &slot.state {
            State::Mulligan(o, _) => {
                let OpeningProgress::Mulligan { actor, .. } = o.advance() else {
                    return Err("stale opening".into());
                };
                Ok(Decision::Opening(
                    super::world::opening::encode_opening_with_inventory(
                        o,
                        pack,
                        Self::opponent_for_slot(catalog, visibility, slot, actor),
                        slot.use_deck_summary
                            .then(|| Self::slot_deck(catalog, slot, usize::from(actor.index()))),
                    )?,
                ))
            }
            State::Main(s, r) => {
                let codec = encode_request(
                    s,
                    *r,
                    pack,
                    Some(slot.first),
                    Self::opponent_for_slot(catalog, visibility, slot, r.actor),
                    slot.history.for_viewer(r.actor),
                )?;
                Ok(Decision::Main(codec.for_policy(
                    pack,
                    fold_runes,
                    slot.suppress_basic_runes,
                )?))
            }
            State::Finished(_) => Err("finished slot has no ballot".into()),
            State::Errored(msg) => Err(format!("errored slot has no ballot: {msg}")),
        }
    }

    fn choose_tactical_for(
        pack: &'static LoadedPack,
        personas: &PersonaSuite,
        id: usize,
        slot: &Slot,
        codec: &Decision<'_>,
        opts: TacticalOpts,
    ) -> Result<TacticalChoice, String> {
        let actor = SeatId::new(codec.world().viewer).ok_or("invalid viewer")?;
        let (persona_idx, default_persona);
        let persona = if opts.use_slot_personas {
            persona_idx = slot.personas[usize::from(actor.index())];
            personas
                .personas
                .get(persona_idx)
                .ok_or("persona index out of bounds")?
        } else {
            persona_idx = 0;
            default_persona = TacticalPersona {
                use_clone_lookahead: false,
                lookahead_weight: 0.0,
                ..Default::default()
            };
            &default_persona
        };
        let mut is_random_explore = false;
        let mut soft_candidates: Vec<(f32, u16)> = Vec::new();
        let action = match &slot.state {
            State::Mulligan(o, _) => {
                let view = o.observe(actor).ok_or("missing opening projection")?;
                let zone = o
                    .zones()
                    .owned(actor, SeatZone::Hand)
                    .ok_or("missing hand")?;
                let picks = select_mulligan_handles(&view, pack, zone, persona.mulligan_max_cost);
                let indices = view
                    .candidates()
                    .ok_or("missing mulligan candidates")?
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.subject.is_some_and(|h| picks.contains(&h)))
                    .map(|(i, _)| i as u16)
                    .collect();
                BridgeAction::Set(indices)
            }
            State::Main(session, request) => {
                let view = session.observe(actor).ok_or("missing seat projection")?;
                // Exclude Deferred options before epsilon sampling. Both
                // teachers return a representative index for Option only.
                let candidates = view.candidates().ok_or("missing candidates")?;
                let native: Vec<_> = (0..candidates.len())
                    .filter_map(|i| u16::try_from(i).ok())
                    .filter(|&i| codec.encode(&BridgeAction::Option(i)).is_some())
                    .collect();
                let mut seed = codec.world().request ^ ((id as u64) << 32) ^ 0x5851_f42d_4c95_7f2d;
                if opts.use_slot_personas {
                    seed ^= slot.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                }
                let mut rng = Rng::from_seed(seed);
                let selected = if opts.legacy {
                    baseline::select_tactical_action_public(
                        session,
                        pack,
                        *request,
                        persona,
                        opts.temperature,
                        opts.epsilon,
                        &mut rng,
                        &native,
                    )
                } else {
                    let selection = select_tactical_action_with_policy(
                        session,
                        pack,
                        *request,
                        persona,
                        opts.temperature,
                        opts.epsilon,
                        &mut rng,
                        &native,
                    );
                    is_random_explore = selection.is_random_explore;
                    if opts.max_teacher_paths > 0 {
                        let count = native.len().min(selection.policy_probs.len());
                        soft_candidates.extend((0..count).filter_map(|i| {
                            let prob = selection.policy_probs[i];
                            (prob.is_finite() && prob > 0.0).then_some((prob, native[i]))
                        }));
                    }
                    selection.action
                };
                match selected {
                    BridgeAction::Option(i) => BridgeAction::Option(
                        *native
                            .get(usize::from(i))
                            .ok_or("invalid tactical option")?,
                    ),
                    action => action,
                }
            }
            State::Finished(_) | State::Errored(_) => {
                return Err("inactive slot has no tactical action".into());
            }
        };
        let step_path = codec
            .encode(&action)
            .ok_or_else(|| format!("invalid tactical action {action:?} at slot {id}"))?;
        let (soft_paths, teacher_probs) = if opts.max_teacher_paths == 0 {
            (Vec::new(), Vec::new())
        } else if !soft_candidates.is_empty() {
            soft_candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let kept: Vec<(f32, u16)> = soft_candidates
                .into_iter()
                .enumerate()
                .filter(|&(rank, (p, _))| rank == 0 || p >= 0.005)
                .take(opts.max_teacher_paths)
                .map(|(_, item)| item)
                .collect();
            let sum: f32 = kept.iter().map(|(p, _)| *p).sum();
            let mut paths = Vec::with_capacity(kept.len());
            let mut probs = Vec::with_capacity(kept.len());
            for (p, native_idx) in kept {
                let encoded = codec
                    .encode(&BridgeAction::Option(native_idx))
                    .ok_or_else(|| {
                        format!("invalid soft tactical option {native_idx} at slot {id}")
                    })?;
                paths.push(encoded);
                probs.push(p / sum);
            }
            (paths, probs)
        } else {
            (vec![step_path.clone()], vec![1.0])
        };
        Ok(TacticalChoice {
            step_path,
            soft_paths,
            teacher_probs,
            is_random_explore,
            persona_id: persona_idx as u8,
        })
    }

    fn slot_winner_code(&self, id: usize) -> Result<i16, String> {
        Ok(match self.slot(id)?.state {
            State::Finished(s) => i16::from(s.index()),
            State::Errored(_) => -2,
            State::Mulligan(..) | State::Main(_, _) => -1,
        })
    }

    fn slot_actor(&self, id: usize) -> Result<Option<u8>, String> {
        match &self.slot(id)?.state {
            State::Mulligan(o, _) => match o.advance() {
                OpeningProgress::Mulligan { actor, .. } => Ok(Some(actor.index())),
                _ => Err("stale opening".into()),
            },
            State::Main(_, r) => Ok(Some(r.actor.index())),
            State::Finished(_) | State::Errored(_) => Ok(None),
        }
    }

    /// A repeatable read-only teacher. Only seat-visible candidates participate.
    /// No lookahead into cloned hidden states, no slot or gameplay RNG advances.
    pub fn tactical_actions(
        &self,
        temperature: f32,
        epsilon: f32,
        legacy: bool,
    ) -> Result<Vec<(usize, WirePath)>, String> {
        if !temperature.is_finite() || temperature < 0.0 || !(0.0..=1.0).contains(&epsilon) {
            return Err("expected finite temperature >= 0 and epsilon in [0,1]".into());
        }
        let mut actions = Vec::with_capacity(self.num_envs());
        for id in 0..self.num_envs() {
            if self.slot_winner_code(id)? != -1 {
                continue;
            }
            let slot = self.slot(id)?;
            let codec = Self::decision_for(
                self.pack,
                &self.catalog,
                self.visibility,
                self.fold_equivalent_runes,
                slot,
            )?;
            let choice = Self::choose_tactical_for(
                self.pack,
                &self.personas,
                id,
                slot,
                &codec,
                TacticalOpts {
                    temperature,
                    epsilon,
                    legacy,
                    use_slot_personas: false,
                    max_teacher_paths: 0,
                },
            )?;
            actions.push((id, to_wire(&choice.step_path)));
        }
        Ok(actions)
    }

    /// Parallel teacher replies for a caller-selected subset of active slots.
    pub fn tactical_actions_for_slots(
        &mut self,
        slots: &[usize],
        temperature: f32,
        epsilon: f32,
        legacy: bool,
        use_slot_personas: bool,
    ) -> Result<Vec<(usize, WirePath)>, String> {
        if !temperature.is_finite() || temperature < 0.0 || !(0.0..=1.0).contains(&epsilon) {
            return Err("expected finite temperature >= 0 and epsilon in [0,1]".into());
        }
        let mut selected = BTreeSet::new();
        for &id in slots {
            if !selected.insert(id) {
                return Err("duplicate slot in tactical_actions_for_slots".into());
            }
            if self.slot_winner_code(id)? != -1 {
                return Err(format!("slot {id} is not active"));
            }
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let personas = &self.personas;
        let mut work: Vec<(usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                selected
                    .contains(&id)
                    .then(|| (id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let opts = TacticalOpts {
            temperature,
            epsilon,
            legacy,
            use_slot_personas,
            max_teacher_paths: 0,
        };
        let run = |&(id, ref slot): &(usize, &mut Slot)| -> Result<(usize, WirePath), String> {
            let codec = Self::decision_for(pack, catalog, visibility, fold_runes, slot)?;
            let choice = Self::choose_tactical_for(pack, personas, id, slot, &codec, opts)?;
            Ok((id, to_wire(&choice.step_path)))
        };
        let mut by_slot: BTreeMap<usize, WirePath> = if work.len() >= 8 {
            work.par_iter_mut()
                .map(|item| run(item))
                .collect::<Result<BTreeMap<_, _>, _>>()?
        } else {
            work.iter_mut()
                .map(|item| run(item))
                .collect::<Result<BTreeMap<_, _>, _>>()?
        };
        Ok(slots
            .iter()
            .map(|&id| (id, by_slot.remove(&id).expect("computed slot")))
            .collect())
    }

    /// Fast metadata-only scan of active slots and their acting seats (no world encoding).
    pub fn active_actors(&self) -> Result<ActiveActors, String> {
        let mut slot_ids = Vec::with_capacity(self.num_envs());
        let mut actors = Vec::with_capacity(self.num_envs());
        let mut winners = Vec::with_capacity(self.num_envs());
        for id in 0..self.num_envs() {
            let code = self.slot_winner_code(id)?;
            winners.push(code);
            if code == -1 {
                let actor = self.slot_actor(id)?.ok_or("missing active actor")?;
                slot_ids.push(id as u64);
                actors.push(actor);
            }
        }
        Ok(ActiveActors {
            slot_ids,
            actors,
            winners,
        })
    }

    /// Parallel active-slot observation preserving strict ascending slot order.
    pub fn observe_active(&mut self) -> Result<ObservedActive, String> {
        self.observe_active_with_synergy(true)
    }

    /// Parallel active-slot observation with per-call `feat4.1` synergy computation toggle.
    pub fn observe_active_with_synergy(
        &mut self,
        compute_synergy: bool,
    ) -> Result<ObservedActive, String> {
        let mut winners = Vec::with_capacity(self.num_envs());
        for id in 0..self.num_envs() {
            winners.push(self.slot_winner_code(id)?);
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let synergy_cfg = if compute_synergy {
            self.synergy.as_ref()
        } else {
            None
        };
        let mut active: Vec<(usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                (winners[id] == -1).then(|| (id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let build = |item: &mut (usize, &mut Slot)| -> Result<(u64, UniversalWorldIr), String> {
            let mut world =
                Self::decision_for(pack, catalog, visibility, fold_runes, item.1)?.into_world();
            if let Some(syn) = synergy_cfg {
                let own_counts = Self::own_main_counts_for(catalog, item.1, world.viewer);
                syn.populate(&mut world, own_counts, None);
            }
            Ok((item.0 as u64, world))
        };
        let pairs: Vec<(u64, UniversalWorldIr)> = if active.len() >= 8 {
            active
                .par_iter_mut()
                .map(build)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            active
                .iter_mut()
                .map(build)
                .collect::<Result<Vec<_>, _>>()?
        };
        let (slot_ids, worlds) = pairs.into_iter().unzip();
        Ok(ObservedActive {
            worlds,
            slot_ids,
            winners,
        })
    }

    /// One-pass Rayon observation + persona teacher decision + noiseless soft teacher paths & masks.
    pub fn tactical_observe_and_decide(
        &mut self,
        temperature: f32,
        epsilon: f32,
        legacy: bool,
        use_slot_personas: bool,
        max_teacher_paths: usize,
    ) -> Result<TacticalBatch, String> {
        if !temperature.is_finite() || temperature < 0.0 || !(0.0..=1.0).contains(&epsilon) {
            return Err("expected finite temperature >= 0 and epsilon in [0,1]".into());
        }
        if max_teacher_paths == 0 {
            return Err("expected max_teacher_paths >= 1".into());
        }
        let mut winners = Vec::with_capacity(self.num_envs());
        for id in 0..self.num_envs() {
            winners.push(self.slot_winner_code(id)?);
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let personas = &self.personas;
        let synergy_cfg = self.synergy.as_ref();
        let mut active: Vec<(usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                (winners[id] == -1).then(|| (id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        struct SlotRow {
            id: usize,
            world: Box<UniversalWorldIr>,
            step_path: Vec<Symbol>,
            soft_paths: Vec<Vec<Symbol>>,
            teacher_probs: Vec<f32>,
            masks: Vec<Vec<Symbol>>,
            forced: bool,
            is_random_explore: bool,
            persona_id: u8,
        }
        let opts = TacticalOpts {
            temperature,
            epsilon,
            legacy,
            use_slot_personas,
            max_teacher_paths,
        };
        let run = |item: &mut (usize, &mut Slot)| -> Result<SlotRow, (usize, String)> {
            let (id, ref slot) = *item;
            let codec = Self::decision_for(pack, catalog, visibility, fold_runes, slot)
                .map_err(|e| (id, e))?;
            let choice = Self::choose_tactical_for(pack, personas, id, slot, &codec, opts)
                .map_err(|e| (id, e))?;
            let mut cache: BTreeMap<&[Symbol], Vec<Symbol>> = BTreeMap::new();
            let total_syms: usize = choice.soft_paths.iter().map(Vec::len).sum();
            let mut slot_masks = Vec::with_capacity(total_syms);
            for path in &choice.soft_paths {
                for k in 0..path.len() {
                    let prefix = &path[..k];
                    let allowed = cache
                        .entry(prefix)
                        .or_insert_with(|| codec.mask(prefix))
                        .clone();
                    if !allowed.contains(&path[k]) {
                        return Err((
                            id,
                            format!("soft teacher symbol at step {k} missing from mask"),
                        ));
                    }
                    slot_masks.push(allowed);
                }
            }
            let forced =
                choice.soft_paths.len() == 1 && slot_masks.iter().all(|mask| mask.len() == 1);
            let mut world = codec.into_world();
            if let Some(syn) = synergy_cfg {
                let own_counts = Self::own_main_counts_for(catalog, slot, world.viewer);
                syn.populate(&mut world, own_counts, Some(&choice.soft_paths));
            }
            Ok(SlotRow {
                id,
                world: Box::new(world),
                step_path: choice.step_path,
                soft_paths: choice.soft_paths,
                teacher_probs: choice.teacher_probs,
                masks: slot_masks,
                forced,
                is_random_explore: choice.is_random_explore,
                persona_id: choice.persona_id,
            })
        };
        let rows: Vec<Result<SlotRow, (usize, String)>> = if active.len() >= 8 {
            active.par_iter_mut().map(run).collect()
        } else {
            active.iter_mut().map(run).collect()
        };
        let mut slot_ids = Vec::with_capacity(rows.len());
        let mut worlds = Vec::with_capacity(rows.len());
        let mut step_paths = Vec::with_capacity(rows.len());
        let mut frame_path_offsets = Vec::with_capacity(rows.len() + 1);
        frame_path_offsets.push(0u64);
        let mut paths = Vec::new();
        let mut teacher_probs = Vec::new();
        let mut masks = Vec::new();
        let mut is_forced = Vec::with_capacity(rows.len());
        let mut is_random_explore = Vec::with_capacity(rows.len());
        let mut persona_ids = Vec::with_capacity(rows.len());
        let mut errors = Vec::new();
        for row in rows {
            match row {
                Ok(entry) => {
                    slot_ids.push(entry.id as u64);
                    worlds.push(*entry.world);
                    step_paths.push(entry.step_path);
                    paths.extend(entry.soft_paths);
                    frame_path_offsets.push(paths.len() as u64);
                    teacher_probs.extend(entry.teacher_probs);
                    masks.extend(entry.masks);
                    is_forced.push(entry.forced);
                    is_random_explore.push(entry.is_random_explore);
                    persona_ids.push(entry.persona_id);
                }
                Err((id, msg)) => errors.push((id, msg)),
            }
        }
        Ok(TacticalBatch {
            slot_ids,
            winners,
            worlds,
            step_paths,
            frame_path_offsets,
            paths,
            teacher_probs,
            masks,
            is_forced,
            is_random_explore,
            persona_ids,
            errors,
        })
    }

    /// One-pass Rayon observation + legal action enumeration + deduplicated prefix masks for batched policy inference.
    pub fn observe_and_legal_batch(
        &mut self,
        slots: &[usize],
        limit: usize,
    ) -> Result<ObserveLegalBatch, String> {
        self.observe_and_legal_batch_with_transition(slots, limit, true)
    }

    /// One-pass Rayon observation + legal action enumeration with per-call transition summary control.
    pub fn observe_and_legal_batch_with_transition(
        &mut self,
        slots: &[usize],
        limit: usize,
        compute_transition: bool,
    ) -> Result<ObserveLegalBatch, String> {
        self.observe_and_legal_batch_with_options(slots, limit, compute_transition, true)
    }

    /// One-pass Rayon observation + legal action enumeration with independent per-call transition and synergy toggles.
    pub fn observe_and_legal_batch_with_options(
        &mut self,
        slots: &[usize],
        limit: usize,
        compute_transition: bool,
        compute_synergy: bool,
    ) -> Result<ObserveLegalBatch, String> {
        let mut selected = BTreeSet::new();
        for &id in slots {
            if !selected.insert(id) {
                return Err("duplicate slot in observe_and_legal_batch".into());
            }
            if self.slot_winner_code(id)? != -1 {
                return Err(format!("slot {id} is not active"));
            }
        }
        enum SlotOutcome {
            Forced(usize, Vec<Symbol>),
            Model {
                id: usize,
                world: Box<UniversalWorldIr>,
                exhaustive: bool,
                transition: Option<Vec<transition::Features>>,
                paths: Vec<Vec<Symbol>>,
                masks: Vec<Vec<Symbol>>,
            },
            Err(usize, String),
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let transition_cfg = if compute_transition {
            self.transition
        } else {
            None
        };
        let synergy_cfg = if compute_synergy {
            self.synergy.as_ref()
        } else {
            None
        };
        let mut work: Vec<(usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                selected
                    .contains(&id)
                    .then(|| (id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let run = |item: &mut (usize, &mut Slot)| -> SlotOutcome {
            let (id, ref slot) = *item;
            let codec = match Self::decision_for(pack, catalog, visibility, fold_runes, slot) {
                Ok(c) => c,
                Err(e) => return SlotOutcome::Err(id, e),
            };
            let (paths, exhaustive) = codec.legal_sequences(limit);
            if exhaustive && paths.len() == 1 {
                return SlotOutcome::Forced(id, paths.into_iter().next().unwrap());
            }
            if exhaustive && paths.is_empty() {
                return SlotOutcome::Err(id, "no legal complete action".into());
            }
            if !exhaustive {
                let mut world = codec.into_world();
                if let Some(syn) = synergy_cfg {
                    let own_counts = Self::own_main_counts_for(catalog, slot, world.viewer);
                    syn.populate(&mut world, own_counts, None);
                }
                return SlotOutcome::Model {
                    id,
                    world: Box::new(world),
                    exhaustive: false,
                    transition: None,
                    paths: Vec::new(),
                    masks: Vec::new(),
                };
            }
            let transition = match (&transition_cfg, &slot.state) {
                (Some(config), State::Main(session, req)) if config.accepts(paths.len()) => {
                    match config.evaluate(pack, session, *req, &codec, &paths) {
                        Ok(rows) => Some(rows),
                        Err(e) => return SlotOutcome::Err(id, format!("transition: {e}")),
                    }
                }
                _ => None,
            };
            let mut cache: BTreeMap<&[Symbol], Vec<Symbol>> = BTreeMap::new();
            let total_syms: usize = paths.iter().map(Vec::len).sum();
            let mut slot_masks = Vec::with_capacity(total_syms);
            for path in &paths {
                for k in 0..path.len() {
                    let prefix = &path[..k];
                    let allowed = cache
                        .entry(prefix)
                        .or_insert_with(|| codec.mask(prefix))
                        .clone();
                    slot_masks.push(allowed);
                }
            }
            let mut world = codec.into_world();
            if let Some(syn) = synergy_cfg {
                let own_counts = Self::own_main_counts_for(catalog, slot, world.viewer);
                syn.populate(&mut world, own_counts, Some(&paths));
            }
            SlotOutcome::Model {
                id,
                world: Box::new(world),
                exhaustive: true,
                transition,
                paths,
                masks: slot_masks,
            }
        };
        let outcomes: Vec<SlotOutcome> = if work.len() >= 8 {
            work.par_iter_mut().map(run).collect()
        } else {
            work.iter_mut().map(run).collect()
        };
        let mut forced_slots = Vec::new();
        let mut forced_paths = Vec::new();
        let mut model_slots = Vec::new();
        let mut worlds = Vec::new();
        let mut exhaustive = Vec::new();
        let mut frame_offsets = vec![0u64];
        let mut transition = transition_cfg.map(|_| TransitionBatch::default());
        let mut paths = Vec::new();
        let mut masks = Vec::new();
        let mut errors = Vec::new();
        for outcome in outcomes {
            match outcome {
                SlotOutcome::Forced(id, path) => {
                    forced_slots.push(id as u64);
                    forced_paths.push(path);
                }
                SlotOutcome::Model {
                    id,
                    world,
                    exhaustive: ex,
                    transition: rows,
                    paths: slot_paths,
                    masks: slot_masks,
                } => {
                    if let Some(batch) = &mut transition {
                        batch.push(rows, slot_paths.len());
                    }
                    model_slots.push(id as u64);
                    worlds.push(*world);
                    exhaustive.push(ex);
                    paths.extend(slot_paths);
                    frame_offsets.push(paths.len() as u64);
                    masks.extend(slot_masks);
                }
                SlotOutcome::Err(id, msg) => errors.push((id, msg)),
            }
        }
        Ok(ObserveLegalBatch {
            transition,
            forced_slots,
            forced_paths,
            model_slots,
            worlds,
            exhaustive,
            frame_offsets,
            paths,
            masks,
            errors,
        })
    }
    pub fn privileged_enabled(&self) -> bool {
        self.enable_privileged
    }
    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }
    pub fn reset(&mut self, games: &[(usize, usize, u64)]) -> Result<(), String> {
        self.reset_with_first(games, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_slot(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        rules: &Arc<DuelRules<'static>>,
        [a, b]: [usize; 2],
        seed: u64,
        first: Option<SeatId>,
        personas: [usize; 2],
        use_deck_summary: bool,
        suppress_basic_runes: bool,
        allow_banned: bool,
    ) -> Result<Slot, String> {
        let spec = |n| {
            catalog
                .get(n)
                .map(|d: &LoadedDeck| &d.spec)
                .ok_or("deck index out of bounds")
        };
        let policy = if allow_banned {
            LegalityPolicy::AllowBanned
        } else {
            LegalityPolicy::Standard
        };
        let opening = PreparedOpening::new_with_policy(&pack.view, [spec(a)?, spec(b)?], policy)
            .map_err(|e| e.to_string())?
            .start(first, Rng::from_seed(seed))
            .map_err(|e| e.to_string())?;
        Ok(Slot {
            use_deck_summary,
            suppress_basic_runes,
            first: opening.first(),
            fixed_first: first,
            decks: [a, b],
            custom_decks: None,
            opening_seed: seed,
            seed,
            personas,
            history: PublicHistory::from_opening(),
            state: State::Mulligan(Box::new(opening), Arc::clone(rules)),
            trace: Some(Arc::new(Vec::new())),
        })
    }

    /// Replays may fix the starting seat instead of consuming a random draw.
    pub fn reset_with_first(
        &mut self,
        games: &[(usize, usize, u64)],
        first_seat: Option<u8>,
    ) -> Result<(), String> {
        let first = match first_seat {
            Some(index @ 0..=1) => SeatId::new(index),
            Some(_) => return Err("first_seat must be 0 or 1".into()),
            None => None,
        };
        if games.len() != self.slots.len() {
            return Err("expected one matchup per slot".into());
        }
        let (pack, catalog, rules) = (self.pack, &self.catalog, &self.rules);
        let summary = self.use_deck_summary;
        let suppress = self.suppress_basic_runes;
        let allow_banned = self.allow_banned;
        let build = |&(a, b, seed): &(usize, usize, u64)| {
            Self::build_slot(
                pack,
                catalog,
                rules,
                [a, b],
                seed,
                first,
                [0, 0],
                summary,
                suppress,
                allow_banned,
            )
            .map(Some)
        };
        let next = if games.len() >= 8 {
            games.par_iter().map(build).collect::<Result<Vec<_>, _>>()?
        } else {
            games.iter().map(build).collect::<Result<Vec<_>, _>>()?
        };
        self.slots = next;
        Ok(())
    }

    /// Encode exact feat4 world observations for a selected subset of active slots in caller order.
    pub fn observe_for_slots(&mut self, slots: &[usize]) -> Result<Vec<UniversalWorldIr>, String> {
        self.observe_for_slots_with_synergy(slots, true)
    }

    /// Encode exact world observations for a selected subset of active slots with per-call synergy toggle.
    pub fn observe_for_slots_with_synergy(
        &mut self,
        slots: &[usize],
        compute_synergy: bool,
    ) -> Result<Vec<UniversalWorldIr>, String> {
        let mut order_pos = BTreeMap::new();
        for (pos, &id) in slots.iter().enumerate() {
            if order_pos.insert(id, pos).is_some() {
                return Err("duplicate slot in observe_for_slots".into());
            }
            if self.slot_winner_code(id)? != -1 {
                return Err(format!("slot {id} is not active"));
            }
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let synergy_cfg = if compute_synergy {
            self.synergy.as_ref()
        } else {
            None
        };
        let mut work: Vec<(usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                order_pos
                    .get(&id)
                    .map(|&pos| (pos, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let encode = |item: &mut (usize, &mut Slot)| -> Result<(usize, UniversalWorldIr), String> {
            let (pos, ref slot) = *item;
            let mut world =
                Self::decision_for(pack, catalog, visibility, fold_runes, slot)?.into_world();
            if let Some(syn) = synergy_cfg {
                let own_counts = Self::own_main_counts_for(catalog, slot, world.viewer);
                syn.populate(&mut world, own_counts, None);
            }
            Ok((pos, world))
        };
        let mut keyed: Vec<(usize, UniversalWorldIr)> = if work.len() >= 8 {
            work.par_iter_mut()
                .map(encode)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            work.iter_mut().map(encode).collect::<Result<Vec<_>, _>>()?
        };
        keyed.sort_unstable_by_key(|(pos, _)| *pos);
        Ok(keyed.into_iter().map(|(_, w)| w).collect())
    }

    fn is_reactive_verb(verb: Verb) -> bool {
        matches!(
            verb,
            Verb::Play
                | Verb::PlayAlt1
                | Verb::PlayAlt2
                | Verb::RevealOrFlip
                | Verb::Activate1
                | Verb::Activate2
                | Verb::Activate3
        )
    }

    fn check_provably_lost_public(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        visibility: OppDecklistVisibility,
        root_slot: &Slot,
        root_actor: SeatId,
    ) -> bool {
        let mut scratch = root_slot.clone();
        for _ in 0..16 {
            let State::Main(_, req) = &scratch.state else {
                return true;
            };
            if req.actor != root_actor {
                return true;
            }
            let Ok(codec) = Self::decision_for(pack, catalog, visibility, false, &scratch) else {
                return false;
            };
            let root_mask = codec.mask(&[]);
            if root_mask
                .iter()
                .any(|s| matches!(s, Symbol::Verb(v) if Self::is_reactive_verb(*v)))
            {
                return false;
            }
            let has_resource = root_mask.iter().any(|s| {
                matches!(
                    s,
                    Symbol::Verb(Verb::ResourceTap) | Symbol::Verb(Verb::ResourceRecycle)
                )
            });
            if !has_resource {
                return true;
            }
            let (paths, _) = codec.legal_sequences(64);
            let Some(res_path) = paths.into_iter().find(|p| {
                matches!(
                    p.first(),
                    Some(Symbol::Verb(Verb::ResourceTap) | Symbol::Verb(Verb::ResourceRecycle))
                )
            }) else {
                return true;
            };
            if Self::advance_slot(pack, catalog, visibility, &mut scratch, &res_path).is_err() {
                return false;
            }
            if let State::Finished(winner) = scratch.state {
                return winner != root_actor;
            }
        }
        false
    }

    fn eval_all_pass_slot(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        visibility: OppDecklistVisibility,
        id: usize,
        root_slot: &Slot,
        max_steps: usize,
    ) -> AllPassOutcome {
        let mut out = AllPassOutcome {
            slot_id: id as u64,
            status: 2,
            opp_lethal: false,
            own_lethal: false,
            provably_lost_public: false,
            score_swing: 0.0,
            own_score: 0,
            opp_score: 0,
            win_target: 8,
        };
        let State::Main(session, req) = &root_slot.state else {
            return out;
        };
        out.win_target = session.duel().turn().scores().victory_target();
        let root_actor = req.actor;
        let Some(view) = session.observe(root_actor) else {
            return out;
        };
        if view.public_chain_items().is_empty() {
            return out;
        }
        let own_idx = usize::from(root_actor.index());
        let opp_idx = 1 - own_idx;
        let scores_before = view.points;
        out.own_score = scores_before[own_idx];
        out.opp_score = scores_before[opp_idx];

        let mut scratch = root_slot.clone();
        let pass_path = [Symbol::Verb(Verb::Pass), Symbol::Verb(Verb::Stop)];
        for _ in 0..max_steps.max(1) {
            let Ok(codec) = Self::decision_for(pack, catalog, visibility, false, &scratch) else {
                return out;
            };
            let root_mask = codec.mask(&[]);
            let step_path = if root_mask.contains(&Symbol::Verb(Verb::Pass)) {
                pass_path.to_vec()
            } else {
                let (paths, exhaustive) = codec.legal_sequences(2);
                if exhaustive && paths.len() == 1 {
                    paths.into_iter().next().unwrap()
                } else {
                    return out;
                }
            };
            if Self::advance_slot(pack, catalog, visibility, &mut scratch, &step_path).is_err() {
                return out;
            }
            match &scratch.state {
                State::Finished(winner) => {
                    out.status = 1;
                    out.own_lethal = *winner == root_actor;
                    out.opp_lethal = *winner != root_actor;
                    let own_d = if out.own_lethal {
                        i32::try_from(out.win_target.saturating_sub(out.own_score).max(1))
                            .unwrap_or(1)
                    } else {
                        0
                    };
                    let opp_d = if out.opp_lethal {
                        i32::try_from(out.win_target.saturating_sub(out.opp_score).max(1))
                            .unwrap_or(1)
                    } else {
                        0
                    };
                    out.score_swing = ((own_d - opp_d) as f32 / 4.0).clamp(-1.0, 1.0);
                    if out.opp_lethal {
                        out.provably_lost_public = Self::check_provably_lost_public(
                            pack, catalog, visibility, root_slot, root_actor,
                        );
                    }
                    return out;
                }
                State::Main(next_sess, next_req) => {
                    let Some(next_view) = next_sess.observe(next_req.actor) else {
                        return out;
                    };
                    if next_view.public_chain_items().is_empty() {
                        out.status = 0;
                        let own_after = next_view.points[own_idx];
                        let opp_after = next_view.points[opp_idx];
                        let own_d = own_after as i32 - out.own_score as i32;
                        let opp_d = opp_after as i32 - out.opp_score as i32;
                        out.score_swing = ((own_d - opp_d) as f32 / 4.0).clamp(-1.0, 1.0);
                        return out;
                    }
                }
                State::Mulligan(..) | State::Errored(_) => return out,
            }
        }
        out
    }

    /// Parallel deterministic all-Pass chain settlement evaluation on read-only clones of selected slots.
    pub fn all_pass_outcomes_for_slots(
        &mut self,
        slots: &[usize],
        max_steps: usize,
    ) -> Result<Vec<AllPassOutcome>, String> {
        let mut order_pos = BTreeMap::new();
        for (pos, &id) in slots.iter().enumerate() {
            if order_pos.insert(id, pos).is_some() {
                return Err("duplicate slot in all_pass_outcomes_for_slots".into());
            }
            if self.slot_winner_code(id)? != -1 {
                return Err(format!("slot {id} is not active"));
            }
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let mut work: Vec<(usize, usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                order_pos
                    .get(&id)
                    .map(|&pos| (pos, id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let eval = |item: &mut (usize, usize, &mut Slot)| -> (usize, AllPassOutcome) {
            let (pos, id, ref slot) = *item;
            (
                pos,
                Self::eval_all_pass_slot(pack, catalog, visibility, id, slot, max_steps),
            )
        };
        let mut keyed: Vec<(usize, AllPassOutcome)> = if work.len() >= 8 {
            work.par_iter_mut().map(eval).collect()
        } else {
            work.iter_mut().map(eval).collect()
        };
        keyed.sort_unstable_by_key(|(pos, _)| *pos);
        Ok(keyed.into_iter().map(|(_, o)| o).collect())
    }

    /// Fork the complete engine and public history for paired offline continuations.
    /// Validate the entire destination list before overwriting any slot.
    pub fn diagnostic_copy_slots(
        &mut self,
        source: usize,
        destinations: &[usize],
    ) -> Result<(), String> {
        if self.slots.get(source).is_none_or(Option::is_none) {
            return Err("unknown or empty fork source".into());
        }
        let mut seen = BTreeSet::new();
        for &destination in destinations {
            if destination >= self.slots.len() || destination == source || !seen.insert(destination)
            {
                return Err(
                    "fork destinations must be unique in-range slots distinct from the source"
                        .into(),
                );
            }
        }
        for &destination in destinations {
            self.slots[destination] = self.slots[source].clone();
        }
        Ok(())
    }

    /// Reset a nonduplicated subset of slots in parallel, leaving all other slots untouched.
    pub fn reset_slots(
        &mut self,
        games: &[(usize, usize, usize, u64)],
        first_seat: Option<u8>,
        slot_personas: Option<&[(usize, usize)]>,
    ) -> Result<(), String> {
        let first = match first_seat {
            Some(index @ 0..=1) => SeatId::new(index),
            Some(_) => return Err("first_seat must be 0 or 1".into()),
            None => None,
        };
        if let Some(ps) = slot_personas {
            if ps.len() != games.len() {
                return Err("slot_personas length must match games length".into());
            }
            let n_personas = self.personas.personas.len();
            if ps
                .iter()
                .any(|&(p0, p1)| p0 >= n_personas || p1 >= n_personas)
            {
                return Err("persona index out of bounds".into());
            }
        }
        let mut seen = BTreeSet::new();
        for &(slot_id, _, _, _) in games {
            if slot_id >= self.slots.len() {
                return Err("slot out of range".into());
            }
            if !seen.insert(slot_id) {
                return Err("duplicate slot in reset_slots".into());
            }
        }
        let (pack, catalog, rules) = (self.pack, &self.catalog, &self.rules);
        let summary = self.use_deck_summary;
        let suppress = self.suppress_basic_runes;
        let allow_banned = self.allow_banned;
        let build = |(idx, &(slot_id, a, b, seed)): (usize, &(usize, usize, usize, u64))| {
            let pair = slot_personas.map_or([0, 0], |ps| [ps[idx].0, ps[idx].1]);
            Ok((
                slot_id,
                Self::build_slot(
                    pack,
                    catalog,
                    rules,
                    [a, b],
                    seed,
                    first,
                    pair,
                    summary,
                    suppress,
                    allow_banned,
                )?,
            ))
        };
        let built: Vec<(usize, Slot)> = if games.len() >= 8 {
            games
                .par_iter()
                .enumerate()
                .map(build)
                .collect::<Result<Vec<_>, String>>()?
        } else {
            games
                .iter()
                .enumerate()
                .map(build)
                .collect::<Result<Vec<_>, String>>()?
        };
        for (slot_id, slot) in built {
            self.slots[slot_id] = Some(slot);
        }
        Ok(())
    }
    fn slot(&self, id: usize) -> Result<&Slot, String> {
        self.slots
            .get(id)
            .ok_or("slot out of range")?
            .as_ref()
            .ok_or_else(|| "slot requires reset".into())
    }
    pub fn winner(&self, id: usize) -> Result<Option<u8>, String> {
        Ok(match self.slot(id)?.state {
            State::Finished(s) => Some(s.index()),
            _ => None,
        })
    }
    pub fn root(&self, id: usize) -> Result<SearchRoot<'_>, String> {
        let slot = self.slot(id)?;
        let State::Main(session, request) = &slot.state else {
            return Err("search requires an active post-mulligan request".into());
        };
        let decks = (self.visibility == OppDecklistVisibility::KnownToViewer)
            .then(|| [0, 1].map(|seat| Self::slot_deck(&self.catalog, slot, seat)));
        Ok(SearchRoot {
            fold_equivalent_runes: self.fold_equivalent_runes,
            suppress_basic_runes: slot.suppress_basic_runes,
            session,
            request: *request,
            history: &slot.history,
            first: Some(slot.first),
            pack: self.pack,
            own: Self::slot_deck(&self.catalog, slot, usize::from(request.actor.index())),
            decks,
            world_synergy: self.synergy.clone(),
        })
    }

    /// Privileged root access for single fixed-world exact search (endgame solving / verification).
    /// Fails closed when `enable_privileged` is disabled so inference pools stay strictly public.
    pub fn root_exact(&self, id: usize) -> Result<(SearchRoot<'_>, [&LoadedDeck; 2]), String> {
        if !self.enable_privileged {
            return Err(
                "exact-world search requires enable_privileged=True on Feat4EnvPool".into(),
            );
        }
        let slot = self.slot(id)?;
        let root = self.root(id)?;
        let seat_decks = [
            Self::slot_deck(&self.catalog, slot, 0),
            Self::slot_deck(&self.catalog, slot, 1),
        ];
        Ok((root, seat_decks))
    }
    pub fn decision(&self, id: usize) -> Result<Decision<'_>, String> {
        Self::decision_for(
            self.pack,
            &self.catalog,
            self.visibility,
            self.fold_equivalent_runes,
            self.slot(id)?,
        )
    }
    fn slot_deck<'a>(catalog: &'a [LoadedDeck], slot: &'a Slot, seat: usize) -> &'a LoadedDeck {
        if let Some(custom) = &slot.custom_decks {
            &custom[seat]
        } else {
            &catalog[slot.decks[seat]]
        }
    }
    fn opponent_for_decks<'a>(
        catalog: &'a [LoadedDeck],
        visibility: OppDecklistVisibility,
        decks: &[usize; 2],
        custom_decks: Option<&'a [LoadedDeck; 2]>,
        actor: SeatId,
    ) -> Decklist<'a> {
        match visibility {
            OppDecklistVisibility::UnknownToViewer => Decklist::UnknownToViewer,
            OppDecklistVisibility::KnownToViewer => {
                let seat = 1 - usize::from(actor.index());
                if let Some(custom) = custom_decks {
                    Decklist::KnownToViewer(&custom[seat])
                } else {
                    Decklist::KnownToViewer(&catalog[decks[seat]])
                }
            }
        }
    }
    fn opponent_for_slot<'a>(
        catalog: &'a [LoadedDeck],
        visibility: OppDecklistVisibility,
        slot: &'a Slot,
        actor: SeatId,
    ) -> Decklist<'a> {
        Self::opponent_for_decks(
            catalog,
            visibility,
            &slot.decks,
            slot.custom_decks.as_deref(),
            actor,
        )
    }
    #[allow(dead_code)]
    fn opponent_for<'a>(
        catalog: &'a [LoadedDeck],
        visibility: OppDecklistVisibility,
        decks: &[usize; 2],
        actor: SeatId,
    ) -> Decklist<'a> {
        match visibility {
            OppDecklistVisibility::UnknownToViewer => Decklist::UnknownToViewer,
            OppDecklistVisibility::KnownToViewer => {
                Decklist::KnownToViewer(&catalog[decks[1 - usize::from(actor.index())]])
            }
        }
    }

    /// Load all non-forced post-mulligan native-V2 decision states of a human `.kernel_replay.json`
    /// into pool slots `0..count` (taking the last `max_slots` decisions if the game exceeds capacity).
    pub fn load_human_replay_game(
        &mut self,
        replay_path: &Path,
        seed: u64,
        max_slots: Option<usize>,
    ) -> Result<Vec<HumanReplaySlotMeta>, String> {
        let auto_rules = if self.rules.payment_version() == PaymentVersion::Auto {
            Arc::clone(&self.rules)
        } else {
            DuelRules::prepare_with_payment(
                &self.pack.view,
                self.pack.default_rules.zones(),
                PaymentVersion::Auto,
            )
            .map_err(|e| format!("prepare auto rules: {e}"))?
        };
        let mut forks = super::human_replay::extract_human_replay_v2_forks(
            self.pack,
            &auto_rules,
            replay_path,
            seed,
            self.visibility == OppDecklistVisibility::KnownToViewer,
            self.fold_equivalent_runes,
        )?;
        let cap = max_slots.unwrap_or(self.slots.len()).min(self.slots.len());
        if forks.len() > cap {
            let skip = forks.len() - cap;
            forks.drain(0..skip);
        }
        let mut meta = Vec::with_capacity(forks.len());
        for (slot_idx, fork) in forks.into_iter().enumerate() {
            let wire_path = to_wire(&fork.human_path);
            meta.push((
                slot_idx,
                fork.decision_idx,
                fork.total_decisions,
                fork.actor,
                fork.human_winner,
                fork.turn,
                fork.is_priority_choice,
                wire_path,
            ));
            self.slots[slot_idx] = Some(Slot {
                use_deck_summary: self.use_deck_summary,
                suppress_basic_runes: true,
                state: State::Main(Box::new(fork.session), fork.request),
                history: fork.history,
                first: fork.first,
                fixed_first: Some(fork.first),
                decks: [0, 0],
                custom_decks: Some(fork.decks),
                opening_seed: seed,
                seed,
                personas: [0, 0],
                trace: None,
            });
        }
        Ok(meta)
    }

    fn advance_slot(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        visibility: OppDecklistVisibility,
        slot: &mut Slot,
        path: &[Symbol],
    ) -> Result<(), String> {
        // History itself stays unfiltered for human and legacy replays.
        if slot.suppress_basic_runes
            && matches!(
                path.first(),
                Some(Symbol::Verb(
                    crate::common::features::Verb::ResourceTap
                        | crate::common::features::Verb::ResourceRecycle
                ))
            )
            && Self::decision_for(pack, catalog, visibility, false, slot)?
                .decode(path)
                .is_none()
        {
            return Err("resource action excluded by the current policy ballot".into());
        }
        let prev = std::mem::replace(&mut slot.state, State::Errored("in-flight".into()));
        let next_state = match prev {
            State::Mulligan(mut opening, rules) => {
                let OpeningProgress::Mulligan { actor, .. } = opening.advance() else {
                    return Err("stale opening".into());
                };
                let c = encode_opening(
                    &opening,
                    pack,
                    Self::opponent_for_slot(catalog, visibility, slot, actor),
                )?;
                let chosen = match c.decode(path) {
                    Some(BridgeAction::Set(indices)) => indices,
                    _ => return Err("invalid mulligan path".into()),
                };
                c.submit(&mut opening, path)?;
                Self::record_slot_trace(slot, TraceEntry::Mulligan(chosen));
                if matches!(opening.advance(), OpeningProgress::Mulligan { .. }) {
                    State::Mulligan(opening, rules)
                } else {
                    let entry = opening
                        .into_beginning()
                        .ok_or("opening did not enter beginning")?;
                    let mut d =
                        Duel::from_prepared(&pack.view, entry, rules).map_err(|e| e.to_string())?;
                    if slot.use_deck_summary {
                        d.track_main_copies(slot.decks.map(|index| &catalog[index].main_counts))?;
                    }
                    let mut s = Box::new(Session::new(d));
                    let p = s.advance().map_err(|e| e.to_string())?;
                    State::advance(s, p)
                }
            }
            State::Main(mut s, r) => {
                let opp = Self::opponent_for_decks(
                    catalog,
                    visibility,
                    &slot.decks,
                    slot.custom_decks.as_deref(),
                    r.actor,
                );
                let (p, action) = slot.history.step_with_action(
                    &mut s,
                    r,
                    pack,
                    Some(slot.first),
                    opp,
                    path,
                )?;
                Self::record_slot_trace(slot, TraceEntry::Action(action));
                State::advance(s, p)
            }
            State::Finished(_) => {
                slot.state = prev;
                return Err("cannot advance finished slot".into());
            }
            State::Errored(msg) => {
                slot.state = State::Errored(msg.clone());
                return Err(format!("cannot advance errored slot: {msg}"));
            }
        };
        slot.state = next_state;
        Ok(())
    }

    /// Stage all changes before committing, including public history and RNG.
    /// A malformed action in a later slot must not advance an earlier game.
    pub fn step(&mut self, actions: &[(usize, Vec<Symbol>)]) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        let mut pending = Vec::with_capacity(actions.len());
        for (id, path) in actions {
            if !seen.insert(*id) {
                return Err("duplicate slot in feat4 batch".into());
            }
            let mut next = self.slot(*id)?.clone();
            Self::advance_slot(self.pack, &self.catalog, self.visibility, &mut next, path)?;
            pending.push((*id, next));
        }
        for (id, slot) in pending {
            self.slots[id] = Some(slot)
        }
        Ok(())
    }

    /// Parallel in-place step with per-slot fault isolation. Runtime engine errors mark only the
    /// offending slot as `State::Errored` instead of aborting the whole batch.
    pub fn step_resilient(
        &mut self,
        actions: &[(usize, Vec<Symbol>)],
    ) -> Result<ResilientStepOutput, String> {
        let mut seen = BTreeSet::new();
        for &(id, _) in actions {
            if !seen.insert(id) {
                return Err("duplicate slot in feat4 batch".into());
            }
            match &self.slot(id)?.state {
                State::Finished(_) => return Err("cannot advance finished slot".into()),
                State::Errored(msg) => return Err(format!("cannot advance errored slot: {msg}")),
                State::Mulligan(..) | State::Main(_, _) => {}
            }
        }
        let mut work: Vec<(usize, Slot, &[Symbol])> = actions
            .iter()
            .map(|(id, path)| (*id, self.slots[*id].take().unwrap(), path.as_slice()))
            .collect();
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let step_one =
            |(_, slot, path): &mut (usize, Slot, &[Symbol])| -> (Option<u8>, Option<String>) {
                match Self::advance_slot(pack, catalog, visibility, slot, path) {
                    Ok(()) => {
                        let winner = match slot.state {
                            State::Finished(s) => Some(s.index()),
                            _ => None,
                        };
                        (winner, None)
                    }
                    Err(msg) => {
                        slot.state = State::Errored(msg.clone());
                        (None, Some(msg))
                    }
                }
            };
        let results: Vec<(Option<u8>, Option<String>)> = if work.len() >= 8 {
            work.par_iter_mut().map(step_one).collect()
        } else {
            work.iter_mut().map(step_one).collect()
        };
        for (id, slot, _) in work {
            self.slots[id] = Some(slot);
        }
        let mut winners = Vec::with_capacity(results.len());
        let mut errors = Vec::with_capacity(results.len());
        for (w, e) in results {
            winners.push(w);
            errors.push(e);
        }
        Ok((winners, errors))
    }

    fn fold_forced_in_place(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        visibility: OppDecklistVisibility,
        fold_runes: bool,
        slot: &mut Slot,
        max_forced: usize,
    ) -> Result<u32, String> {
        let mut folded = 0u32;
        for _ in 0..max_forced {
            if matches!(slot.state, State::Finished(_) | State::Errored(_)) {
                break;
            }
            let (paths, exhaustive) = {
                let codec = Self::decision_for(pack, catalog, visibility, fold_runes, slot)?;
                codec.legal_sequences(2)
            };
            if !exhaustive || paths.len() != 1 {
                break;
            }
            Self::advance_slot(pack, catalog, visibility, slot, &paths[0])?;
            folded += 1;
        }
        Ok(folded)
    }

    /// Parallel in-place step that transparently executes strictly single-choice forced follow-up
    /// decisions (up to `max_forced`) so every RL unroll step lands on a genuine decision or terminal.
    pub fn step_resilient_and_fold_forced(
        &mut self,
        actions: &[(usize, Vec<Symbol>)],
        max_forced: usize,
    ) -> Result<FoldedStepOutput, String> {
        let mut seen = BTreeSet::new();
        for &(id, _) in actions {
            if !seen.insert(id) {
                return Err("duplicate slot in feat4 batch".into());
            }
            match &self.slot(id)?.state {
                State::Finished(_) => return Err("cannot advance finished slot".into()),
                State::Errored(msg) => return Err(format!("cannot advance errored slot: {msg}")),
                State::Mulligan(..) | State::Main(_, _) => {}
            }
        }
        let mut work: Vec<(usize, Slot, &[Symbol])> = actions
            .iter()
            .map(|(id, path)| (*id, self.slots[*id].take().unwrap(), path.as_slice()))
            .collect();
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let step_one =
            |(_, slot, path): &mut (usize, Slot, &[Symbol])| -> (Option<u8>, Option<String>, u32) {
                let outcome =
                    Self::advance_slot(pack, catalog, visibility, slot, path).and_then(|()| {
                        Self::fold_forced_in_place(
                            pack, catalog, visibility, fold_runes, slot, max_forced,
                        )
                    });
                match outcome {
                    Ok(folded) => {
                        let winner = match slot.state {
                            State::Finished(s) => Some(s.index()),
                            _ => None,
                        };
                        (winner, None, folded)
                    }
                    Err(msg) => {
                        slot.state = State::Errored(msg.clone());
                        (None, Some(msg), 0)
                    }
                }
            };
        let results: Vec<(Option<u8>, Option<String>, u32)> = if work.len() >= 8 {
            work.par_iter_mut().map(step_one).collect()
        } else {
            work.iter_mut().map(step_one).collect()
        };
        for (id, slot, _) in work {
            self.slots[id] = Some(slot);
        }
        let mut winners = Vec::with_capacity(results.len());
        let mut errors = Vec::with_capacity(results.len());
        let mut folded = Vec::with_capacity(results.len());
        for (w, e, f) in results {
            winners.push(w);
            errors.push(e);
            folded.push(f);
        }
        Ok((winners, errors, folded))
    }

    /// Fold any strictly single-choice forced decisions on freshly reset slots.
    pub fn fold_forced_slots(
        &mut self,
        slots: &[usize],
        max_forced: usize,
    ) -> Result<FoldedStepOutput, String> {
        let mut seen = BTreeSet::new();
        for &id in slots {
            if !seen.insert(id) {
                return Err("duplicate slot in fold_forced_slots".into());
            }
            let _ = self.slot(id)?;
        }
        let mut work: Vec<(usize, Slot)> = slots
            .iter()
            .map(|&id| (id, self.slots[id].take().unwrap()))
            .collect();
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let run = |(_, slot): &mut (usize, Slot)| -> (Option<u8>, Option<String>, u32) {
            match Self::fold_forced_in_place(
                pack, catalog, visibility, fold_runes, slot, max_forced,
            ) {
                Ok(folded) => {
                    let winner = match slot.state {
                        State::Finished(s) => Some(s.index()),
                        _ => None,
                    };
                    (winner, None, folded)
                }
                Err(msg) => {
                    slot.state = State::Errored(msg.clone());
                    (None, Some(msg), 0)
                }
            }
        };
        let results: Vec<(Option<u8>, Option<String>, u32)> = if work.len() >= 8 {
            work.par_iter_mut().map(run).collect()
        } else {
            work.iter_mut().map(run).collect()
        };
        for (id, slot) in work {
            self.slots[id] = Some(slot);
        }
        let mut winners = Vec::with_capacity(results.len());
        let mut errors = Vec::with_capacity(results.len());
        let mut folded = Vec::with_capacity(results.len());
        for (w, e, f) in results {
            winners.push(w);
            errors.push(e);
            folded.push(f);
        }
        Ok((winners, errors, folded))
    }
}
impl State {
    fn advance(s: Box<Session>, p: SessionProgress) -> Self {
        match p {
            SessionProgress::Choice(r) => Self::Main(s, r),
            SessionProgress::Finished { winner } => Self::Finished(winner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        common::features::pack::PackedWorldBatch, common::folding::FoldingConfig,
        riftbound::adapter::RiftboundEnvPoolCore,
    };

    #[test]
    #[ignore = "requires signed V136 card data"]
    fn feat4_training_views_are_opt_in_and_teachers_cannot_read_other_hands() {
        let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().expect("V136 required");
        let mut pool =
            EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::UnknownToViewer).unwrap();
        pool.reset(&[(0, 1, 3000)]).unwrap();
        assert!(
            pool.privileged_cards(0, 3)
                .unwrap_err()
                .contains("disabled")
        );
        let public = pool.decision(0).unwrap().into_world();
        let teachers = |p: &EnvPool| {
            [false, true].map(|legacy| p.tactical_actions(0.6, 0.02, legacy).unwrap())
        };
        let before = teachers(&pool);
        let mut pool = pool.with_privileged(true);
        let truth = pool.privileged_cards(0, 3).unwrap();
        assert_eq!(truth.iter().filter(|c| c[1] == 0).count(), 4);
        assert_eq!(truth.iter().filter(|c| c[1] == 2).count(), 6);
        assert_eq!(pool.privileged_cards(0, 0).unwrap(), truth[..4]);
        assert_eq!(teachers(&pool), before);
        assert_eq!(pool.decision(0).unwrap().into_world(), public);
        let State::Mulligan(o, _) = &pool.slot(0).unwrap().state else {
            unreachable!()
        };
        let other = SeatId::new(1 - public.viewer).unwrap();
        let hand = o.zones().owned(other, SeatZone::Hand).unwrap();
        let entity = o.world().members(hand).unwrap()[0];
        let replacement = truth.iter().find(|c| c[0] != truth[0][0]).unwrap()[0];
        let fork = o
            .privacy_test_fork_with_definitions(&[(
                entity,
                tcg_core::CardDefId(replacement as u32),
            )])
            .unwrap();
        pool.slots[0].as_mut().unwrap().state =
            State::Mulligan(Box::new(fork), Arc::clone(&pool.rules));
        assert_ne!(pool.privileged_cards(0, 3).unwrap(), truth);
        assert_eq!(pool.decision(0).unwrap().into_world(), public);
        assert_eq!(teachers(&pool), before);
        assert!(pool.tactical_actions(f32::NAN, 0.0, false).is_err());
        assert!(pool.tactical_actions(0.0, 1.1, false).is_err());
    }

    #[test]
    #[ignore = "requires signed V136 Deflect replays"]
    fn feat4_trigger_target_deflect_replays_both_tournament_matches() {
        use tcg_riftbound::{
            duel::{PriorityPrompt, SessionPhase},
            triggers::target_ballot::TriggerTargetStage,
        };
        let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().expect("V136 required");
        let mut pool = EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::UnknownToViewer)
            .unwrap()
            .with_privileged(true);
        let mut oracle = RiftboundEnvPoolCore::new(
            &pack,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                fold_equivalent_runes: false,
                expose_mulligan: true,
                ..Default::default()
            },
        )
        .unwrap();
        for (game, expected) in [((9, 27, 4011), 219), ((13, 31, 4015), 128)] {
            pool.reset(&[game]).unwrap();
            oracle.reset_all(&[game]).unwrap();
            let mut reached = false;
            for step in 0..1024 {
                let actions = oracle.select_tactical_actions(0.6, 0.02);
                let decision = pool.decision(0).unwrap();
                let private = pool.privileged_cards(0, 3).unwrap();
                assert_eq!(
                    private.iter().filter(|c| c[1] == 0).count(),
                    usize::from(decision.world().players[1].hidden_hand_count)
                );
                for legacy in [false, true] {
                    let reply = pool.tactical_actions(0.6, 0.02, legacy).unwrap();
                    assert_eq!(reply.len(), 1);
                    assert!(decision.decode(&from_wire(&reply[0].1).unwrap()).is_some());
                }
                if step == expected {
                    let root = pool.root(0).unwrap();
                    assert!(matches!(root.request.phase,
                        SessionPhase::Priority(PriorityPrompt::TriggerTarget(t)) if t.stage == TriggerTargetStage::Deflect));
                    let Decision::Main(c) = &decision else {
                        unreachable!()
                    };
                    for (index, verb) in [(0, Verb::AcceptOrPay), (1, Verb::DeclineOrSkip)] {
                        let action = BridgeAction::Option(index);
                        let path = decision.encode(&action).unwrap();
                        assert_eq!(path, [Symbol::Verb(verb), Symbol::Verb(Verb::Stop)]);
                        assert_eq!(decision.decode(&path), Some(action));
                        assert!(decision.mask(&[]).contains(&path[0]));
                        c.replay(&path).unwrap();
                    }
                    reached = true;
                }
                let path = decision.encode(&actions[0]).unwrap();
                pool.step(&[(0, path)]).unwrap();
                let result = oracle.step_all(&actions).unwrap().remove(0);
                assert!(result.error.is_none());
                assert_eq!(pool.winner(0).unwrap(), result.winner_seat);
                if result.done {
                    break;
                }
            }
            assert!(reached && pool.winner(0).unwrap().is_some());
            assert!(pool.tactical_actions(0.0, 0.0, false).unwrap().is_empty());
        }
    }

    #[test]
    fn wire_scopes_and_mask_rows_are_lossless() {
        let all = VERBS.map(Symbol::Verb);
        for (i, &v) in all.iter().enumerate() {
            assert_eq!(row(&v), [0, i as u64, 0, 0]);
        }
        let lists = vec![
            vec![],
            all.to_vec(),
            vec![
                Symbol::Pointer(RequestEntityKey {
                    viewer: 1,
                    request: u64::MAX,
                    index: 321,
                }),
                Symbol::Integer(15),
            ],
        ];
        let paths = PackedPaths::pack(&lists);
        for (i, p) in lists.iter().enumerate() {
            assert_eq!(
                from_wire(&paths.symbols[paths.offsets[i] as usize..paths.offsets[i + 1] as usize])
                    .unwrap(),
                *p
            );
        }
        for bad in [
            [0, 32, 0, 0],
            [0, 1, 0, 1],
            [1, 0, 2, 0],
            [2, 16, 0, 0],
            [3, 1, 0, 0],
        ] {
            assert!(from_wire(&[bad]).is_err());
        }
        assert_eq!(PackedPaths::pack(&[]).offsets, [0]);
        let empty = PackedWorldBatch::pack(&[]).unwrap();
        assert!(empty.frames.is_empty() && empty.pages.is_empty());
        assert_eq!(empty.into_buffers().len(), PackedWorldBatch::COLUMNS.len());
    }

    #[test]
    #[ignore = "requires signed V136 card data"]
    fn feat4_env_replays_a_complete_native_game_and_rejects_partial_batch() {
        let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().expect("V136 required");
        let mut pool =
            EnvPool::new(&pack, &decks, 2, OppDecklistVisibility::KnownToViewer).unwrap();
        let mut closed =
            EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::UnknownToViewer).unwrap();
        let game = (0, 1, 3000);
        pool.reset(&[game, game]).unwrap();
        closed.reset(&[game]).unwrap();
        let mut oracle = RiftboundEnvPoolCore::new(
            &pack,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                fold_equivalent_runes: false,
                expose_mulligan: true,
                ..Default::default()
            },
        )
        .unwrap();
        oracle.reset_all(&[game]).unwrap();
        assert!(pool.root(0).is_err());
        let before = pool.decision(0).unwrap().into_world();
        let valid = pool
            .decision(0)
            .unwrap()
            .encode(&BridgeAction::Set(vec![]))
            .unwrap();
        assert!(pool.step(&[(0, valid.clone()), (1, vec![])]).is_err());
        assert!(pool.step(&[(0, valid.clone()), (0, valid)]).is_err());
        assert_eq!(*pool.decision(0).unwrap().world(), before);
        for step in 0..1024 {
            let actions = oracle.select_tactical_actions(0.6, 0.02);
            let decision = pool.decision(0).unwrap();
            let seq = decision
                .encode(&actions[0])
                .expect("oracle action is legal");
            let wire = from_wire(&to_wire(&seq)).unwrap();
            assert_eq!(
                decision.encode(&decision.decode(&wire).unwrap()).unwrap(),
                seq
            );
            let masks = decision.path_masks(&seq).unwrap();
            let packed = PackedPaths::pack(&masks);
            for (n, pair) in packed.offsets.windows(2).enumerate() {
                assert!(
                    from_wire(&packed.symbols[pair[0] as usize..pair[1] as usize])
                        .unwrap()
                        .contains(&seq[n])
                );
            }
            let (paths, all) = decision.legal_sequences(2);
            assert!(!paths.is_empty() && paths.len() <= 2);
            if all {
                assert!(paths.contains(&seq));
            }
            let other = closed.decision(0).unwrap();
            assert_eq!(other.encode(&actions[0]), Some(seq.clone()));
            let worlds = PackedWorldBatch::pack(&[decision.world(), other.world()]).unwrap();
            assert_eq!(worlds.frames[0][2], 0);
            assert_eq!(worlds.frames[1][2], 1);
            assert!(worlds.opp_pool.iter().all(|r| r[0] == 0));
            assert_eq!(worlds.frames[0][1], worlds.frames[1][1]);
            if step >= 2 {
                assert!(pool.root(0).unwrap().decks.is_some());
                assert!(closed.root(0).unwrap().decks.is_none());
            }
            pool.step(&[(0, seq.clone())]).unwrap();
            closed.step(&[(0, wire)]).unwrap();
            let result = oracle.step_all(&actions).unwrap().remove(0);
            assert!(result.error.is_none());
            assert_eq!(pool.winner(0).unwrap(), result.winner_seat);
            assert_eq!(closed.winner(0).unwrap(), result.winner_seat);
            if result.done {
                assert!(pool.decision(0).is_err() && pool.root(0).is_err());
                assert!(pool.step(&[(0, seq)]).is_err());
                assert_eq!(*pool.decision(1).unwrap().world(), before);
                println!(
                    "FEAT4_ENV_MATCH\t{}\t{}",
                    step + 1,
                    result.winner_seat.unwrap()
                );
                return;
            }
        }
        panic!("recorded native game did not finish");
    }

    #[test]
    fn tactical_observe_and_decide_exports_normalized_soft_paths() {
        let Some((pack, decks)) = crate::riftbound::tests::real_pack_and_decks() else {
            return;
        };
        let mut pool =
            EnvPool::new(&pack, &decks, 4, OppDecklistVisibility::KnownToViewer).unwrap();
        pool.reset(&[(0, 1, 7001), (2, 3, 7002), (4, 5, 7003), (6, 7, 7004)])
            .unwrap();
        let mut saw_multi_path = false;
        let mut saw_explore = false;
        for _ in 0..40 {
            let batch = pool
                .tactical_observe_and_decide(0.85, 0.25, false, true, 8)
                .unwrap();
            assert!(batch.errors.is_empty());
            assert_eq!(batch.frame_path_offsets.len(), batch.slot_ids.len() + 1);
            assert_eq!(batch.step_paths.len(), batch.slot_ids.len());
            assert_eq!(batch.teacher_probs.len(), batch.paths.len());
            assert_eq!(batch.is_random_explore.len(), batch.slot_ids.len());
            if batch.slot_ids.is_empty() {
                break;
            }
            let total_syms: usize = batch.paths.iter().map(Vec::len).sum();
            assert_eq!(batch.masks.len(), total_syms);
            for (f, w) in batch.frame_path_offsets.windows(2).enumerate() {
                let start = w[0] as usize;
                let end = w[1] as usize;
                assert!(end > start && end - start <= 8);
                if end - start > 1 {
                    saw_multi_path = true;
                }
                if batch.is_random_explore[f] {
                    saw_explore = true;
                }
                let probs = &batch.teacher_probs[start..end];
                let sum: f32 = probs.iter().sum();
                assert!((sum - 1.0).abs() < 1e-4, "sum={sum}");
                for pair in probs.windows(2) {
                    assert!(pair[0] + 1e-6 >= pair[1]);
                }
            }
            let moves: Vec<_> = batch
                .slot_ids
                .iter()
                .zip(batch.step_paths)
                .map(|(&slot, path)| (slot as usize, path))
                .collect();
            let (_winners, errs) = pool.step_resilient(&moves).unwrap();
            assert!(errs.iter().all(Option::is_none));
        }
        assert!(saw_multi_path, "expected multi-path soft tactical frames");
        assert!(saw_explore, "expected epsilon explore flag to fire");
    }

    #[test]
    fn fold_equivalent_runes_reduces_branching_and_preserves_zero_errors() {
        let Some((pack, decks)) = crate::riftbound::tests::real_pack_and_decks() else {
            return;
        };
        let mut raw = EnvPool::new(&pack, &decks, 4, OppDecklistVisibility::KnownToViewer).unwrap();
        let mut folded = EnvPool::new(&pack, &decks, 4, OppDecklistVisibility::KnownToViewer)
            .unwrap()
            .with_fold_equivalent_runes(true);
        let setup = [(0, 1, 9101), (2, 3, 9102), (4, 5, 9103), (6, 7, 9104)];
        raw.reset(&setup).unwrap();
        folded.reset(&setup).unwrap();
        raw.fold_forced_slots(&[0, 1, 2, 3], 64).unwrap();
        folded.fold_forced_slots(&[0, 1, 2, 3], 64).unwrap();

        let mut raw_steps = 0usize;
        let mut folded_steps = 0usize;
        let mut raw_leaves_total = 0usize;
        let mut folded_leaves_total = 0usize;
        let mut raw_done = 0usize;
        let mut folded_done = 0usize;

        for _ in 0..400 {
            if raw_done < 4 {
                let active = raw.active_actors().unwrap();
                let slots: Vec<usize> = active.slot_ids.iter().map(|&s| s as usize).collect();
                if !slots.is_empty() {
                    let obs = raw.observe_and_legal_batch(&slots, 4096).unwrap();
                    assert!(obs.errors.is_empty());
                    raw_leaves_total += obs.paths.len();
                    let acts = raw
                        .tactical_actions_for_slots(&slots, 0.0, 0.0, false, false)
                        .unwrap();
                    let decoded: Vec<(usize, Vec<Symbol>)> = acts
                        .into_iter()
                        .map(|(s, w)| (s, from_wire(&w).unwrap()))
                        .collect();
                    raw_steps += decoded.len();
                    let (ws, errs, _) = raw.step_resilient_and_fold_forced(&decoded, 64).unwrap();
                    assert!(errs.iter().all(Option::is_none));
                    raw_done += ws.iter().filter(|w| w.is_some()).count();
                }
            }
            if folded_done < 4 {
                let active = folded.active_actors().unwrap();
                let slots: Vec<usize> = active.slot_ids.iter().map(|&s| s as usize).collect();
                if !slots.is_empty() {
                    let obs = folded.observe_and_legal_batch(&slots, 4096).unwrap();
                    assert!(obs.errors.is_empty());
                    folded_leaves_total += obs.paths.len();
                    let acts = folded
                        .tactical_actions_for_slots(&slots, 0.0, 0.0, false, false)
                        .unwrap();
                    let decoded: Vec<(usize, Vec<Symbol>)> = acts
                        .into_iter()
                        .map(|(s, w)| (s, from_wire(&w).unwrap()))
                        .collect();
                    folded_steps += decoded.len();
                    let (ws, errs, _) =
                        folded.step_resilient_and_fold_forced(&decoded, 64).unwrap();
                    assert!(errs.iter().all(Option::is_none));
                    folded_done += ws.iter().filter(|w| w.is_some()).count();
                }
            }
            if raw_done == 4 && folded_done == 4 {
                break;
            }
        }
        assert_eq!(raw_done, 4);
        assert_eq!(folded_done, 4);
        println!(
            "FEAT4_RUNE_FOLD\traw_steps={raw_steps}\tfolded_steps={folded_steps}\traw_leaves={raw_leaves_total}\tfolded_leaves={folded_leaves_total}"
        );
        assert!(
            folded_steps <= raw_steps,
            "expected rune folding not to increase non-forced model steps: folded={folded_steps} raw={raw_steps}"
        );
        assert!(
            folded_leaves_total < raw_leaves_total,
            "expected rune folding to reduce legal leaves: folded={folded_leaves_total} raw={raw_leaves_total}"
        );
    }

    #[test]
    fn all_pass_outcomes_and_observe_for_slots_do_not_mutate_live_pool() {
        let Some((pack, decks)) = crate::riftbound::tests::real_pack_and_decks() else {
            return;
        };
        let mut pool =
            EnvPool::new(&pack, &decks, 4, OppDecklistVisibility::KnownToViewer).unwrap();
        let games: Vec<_> = (0..4)
            .map(|i| (i, (i + 3) % 10, 91300 + i as u64))
            .collect();
        pool.reset(&games).unwrap();

        let mut cleared_seen = 0usize;
        let mut terminal_seen = 0usize;
        for _ in 0..500 {
            let active = pool.active_actors().unwrap();
            let slots: Vec<usize> = active.slot_ids.iter().map(|&s| s as usize).collect();
            if slots.is_empty() {
                break;
            }
            let before = pool.observe_for_slots(&slots).unwrap();
            let outcomes = pool.all_pass_outcomes_for_slots(&slots, 64).unwrap();
            let after = pool.observe_for_slots(&slots).unwrap();
            assert_eq!(outcomes.len(), slots.len());
            assert_eq!(before.len(), after.len());
            for (b, a) in before.iter().zip(after.iter()) {
                assert_eq!(b.request, a.request);
                assert_eq!(b.tokens.len(), a.tokens.len());
            }
            for o in &outcomes {
                if o.status == 0 {
                    cleared_seen += 1;
                } else if o.status == 1 {
                    terminal_seen += 1;
                    assert!(o.opp_lethal ^ o.own_lethal);
                }
            }
            let acts = pool
                .tactical_actions_for_slots(&slots, 0.4, 0.02, false, false)
                .unwrap();
            let decoded: Vec<(usize, Vec<Symbol>)> = acts
                .into_iter()
                .map(|(s, w)| (s, from_wire(&w).unwrap()))
                .collect();
            let (_ws, errs, _) = pool.step_resilient_and_fold_forced(&decoded, 32).unwrap();
            assert!(errs.iter().all(Option::is_none));
        }
        assert!(
            cleared_seen > 0 || terminal_seen > 0,
            "expected at least one chain all-pass settlement across 4 full games"
        );
    }
}
