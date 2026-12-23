//! Native physical effects for V136 board damage and departures.

use std::{collections::BTreeSet, fmt};

use tcg_core::{
    EntityRef, IncarnationChange, SeatId, SeatMask, WorldError, ZoneId,
    events::{Event, EventKind, IntentKind, LkiSnapshot, TimingFlag},
};
use tcg_ir::{
    eval::ExprHost,
    vm::{DamageTarget, OutcomeLki, OutcomeStatus, VmIntent, VmOutcome},
};
use tcg_pack::ArchivedGamePack;

use crate::{
    board_view::BoardView,
    combat_apply::{
        CombatApplication, CombatApplyError, CombatState, UnitBeforeCombatEvent, board_transaction,
        death_wave_lki, move_to,
    },
    pack_symbol,
    setup::{READY, SeatZone, Zones},
};

#[path = "battlefield_effects/death.rs"]
mod death;
#[path = "battlefield_effects/sacrifice_recall.rs"]
mod sacrifice_recall;
pub use death::{
    AppliedDeathReplacement, DeathBatch, DeathChoice, DeathProgress, DeathReceipt, DeathTurn,
    PendingDeaths, ReplacementKind,
};
pub(crate) use death::{CombatReplacementProgress, CombatReplacements};
pub(crate) use sacrifice_recall::record_sacrifice_recalls;

#[cfg(test)]
#[path = "battlefield_effects/tests.rs"]
mod tests;

const EVERYONE: SeatMask = SeatMask::from_bits(3);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DamageDraft {
    pub actor: SeatId,
    pub source: Option<EntityRef>,
    pub source_before: Option<LkiSnapshot>,
    pub target: UnitBeforeCombatEvent,
    pub amount: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DamageMark {
    pub draft: DamageDraft,
    pub placed: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DepartureKind {
    Destroy,
    LethalDamage,
    Return,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PermanentKind {
    Unit,
    Gear,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DepartureDraft {
    pub actor: SeatId,
    pub cause: DepartureKind,
    pub kind: PermanentKind,
    pub before: UnitBeforeCombatEvent,
    pub destination: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoardDeparture {
    pub draft: DepartureDraft,
    pub arrived: Option<EntityRef>,
}

pub trait BattlefieldPolicy {
    /// Resolve one simultaneous batch in declared hit order. Repeated hits
    /// on the same Unit share the same pre-event snapshot. Return `None`
    /// when a replacement order or an external action still needs resolution.
    fn damage(&self, _: &BoardView<'_, '_>, batch: &[DamageDraft]) -> Option<Vec<u32>> {
        Some(batch.iter().map(|hit| hit.amount).collect())
    }

    /// The host can supply derived lethal rules, including named kill effects.
    fn is_lethal(&self, _: &BoardView<'_, '_>, before: &UnitBeforeCombatEvent, might: i32) -> bool {
        before.marked > 0 && i64::from(before.marked) >= i64::from(might)
    }

    /// One adjudication for the entire pending departure batch. `false`
    /// prevents that departure. `None` leaves every object available to the
    /// host's replacement continuation, including a Zhonya or other payment.
    fn departures(&self, _: &BoardView<'_, '_>, batch: &[DepartureDraft]) -> Option<Vec<bool>> {
        Some(vec![true; batch.len()])
    }

    fn ceases_on_exit(&self, _: &DepartureDraft, printed_token: bool) -> bool {
        printed_token
    }
}

/// Select only after establishing that the board has no applicable rule that
/// modifies this batch. Other callers pass their live replacement policy.
pub struct OrdinaryBattlefieldEffects;
impl BattlefieldPolicy for OrdinaryBattlefieldEffects {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoardEffectReceipt {
    pub marks: Vec<DamageMark>,
    /// Actual physical exit order. The snapshot always precedes the batch.
    pub departures: Vec<BoardDeparture>,
    death_context: Vec<LkiSnapshot>,
    replaced: bool,
    unit_dies: EventKind,
    gear_dies: Option<EventKind>,
}

impl BoardEffectReceipt {
    pub fn vm_outcome(&self) -> VmOutcome {
        let count = self.marks.len() + self.departures.len();
        let status = if count > 0 {
            OutcomeStatus::Applied
        } else if self.replaced {
            OutcomeStatus::Replaced
        } else {
            OutcomeStatus::Fizzled
        };
        let departure = match self.departures.as_slice() {
            [departure] => Some(departure),
            _ => None,
        };
        let lki = departure.and_then(|exit| {
            let before = exit.draft.before.lki;
            let derived = before.derived?;
            Some(OutcomeLki {
                owner: before.state.owner,
                controller: derived.controller,
                zone: before.location.zone,
                stats: derived.stats,
            })
        });
        VmOutcome {
            status,
            actual_count: i32::try_from(count).unwrap_or(i32::MAX),
            excess: 0,
            destination: departure.map(|exit| exit.draft.destination),
            lki,
        }
    }

    pub fn death_events(&self) -> impl Iterator<Item = Event<BoardDeparture>> + '_ {
        self.departures.iter().copied().filter_map(|exited| {
            if exited.draft.cause == DepartureKind::Return {
                return None;
            }
            let kind = match exited.draft.kind {
                PermanentKind::Unit => self.unit_dies,
                PermanentKind::Gear => self.gear_dies?,
            };
            Some(Event {
                kind,
                intent_kind: IntentKind(kind.0),
                actor: Some(exited.draft.before.controller()),
                cause: None,
                audience: EVERYONE,
                timing: TimingFlag::Last,
                payload: exited,
                lki: death_wave_lki(exited.draft.before.lki, &self.death_context),
            })
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BattlefieldStage {
    Damage,
    Departure,
}

#[derive(Debug)]
pub enum BattlefieldEffectError {
    UnsupportedIntent,
    DamageToPlayer,
    WrongDestination(u32),
    NegativeDamage(i32),
    InvalidPolicyAnswer,
    MissingSymbol(&'static str),
    NeedsHost(BattlefieldStage),
    InvalidDeathChoice,
    StaleDeathChoice,
    InvalidReplacement(&'static str),
    MissingHourglassOrder,
    Board(CombatApplyError),
}

impl fmt::Display for BattlefieldEffectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedIntent => {
                f.write_str("intent is outside physical Riftbound board effects")
            }
            Self::DamageToPlayer => f.write_str("Riftbound damage targets a live board Unit"),
            Self::WrongDestination(kind) => write!(f, "unsupported owner return zone kind {kind}"),
            Self::NegativeDamage(amount) => write!(f, "invalid damage amount {amount}"),
            Self::InvalidPolicyAnswer => {
                f.write_str("replacement answer did not cover the exact board batch")
            }
            Self::MissingSymbol(name) => write!(f, "missing Riftbound battlefield symbol {name}"),
            Self::NeedsHost(stage) => write!(
                f,
                "battlefield {stage:?} awaits the host's rule continuation"
            ),
            Self::InvalidDeathChoice => {
                f.write_str("selection is outside the death replacement ballot")
            }
            Self::StaleDeathChoice => f.write_str("death replacement ballot is stale"),
            Self::InvalidReplacement(card) => write!(f, "invalid V136 replacement for {card}"),
            Self::MissingHourglassOrder => f.write_str("missing live Hourglass registration order"),
            Self::Board(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BattlefieldEffectError {}

impl From<CombatApplyError> for BattlefieldEffectError {
    fn from(error: CombatApplyError) -> Self {
        Self::Board(error)
    }
}

impl From<WorldError> for BattlefieldEffectError {
    fn from(error: WorldError) -> Self {
        Self::Board(error.into())
    }
}

#[derive(Clone)]
pub struct BattlefieldEffects<'p> {
    pack: &'p ArchivedGamePack,
    board: CombatApplication<'p>,
    zones: Zones,
    unit: u32,
    gear: u32,
    might: u32,
    hand: u32,
    unit_dies: EventKind,
    gear_dies: Option<EventKind>,
    destroy_intent: Option<IntentKind>,
    local_recall: std::sync::Arc<std::collections::BTreeMap<tcg_core::CardDefId, u32>>,
    paid_recall: std::sync::Arc<std::collections::BTreeMap<tcg_core::CardDefId, u32>>,
    legend_recall: std::sync::Arc<std::collections::BTreeMap<tcg_core::CardDefId, u32>>,
    sacrifice_recall: std::sync::Arc<std::collections::BTreeMap<tcg_core::CardDefId, u32>>,
    legend_recall_runes: Option<std::sync::Arc<crate::resources::RuneRules>>,
}

impl<'p> BattlefieldEffects<'p> {
    pub fn from_archive(
        pack: &'p ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, BattlefieldEffectError> {
        Self::from_archive_with_payment(pack, zones, crate::resources::PaymentVersion::Legacy)
    }

    pub(crate) fn from_archive_with_payment(
        pack: &'p ArchivedGamePack,
        zones: Zones,
        version: crate::resources::PaymentVersion,
    ) -> Result<Self, BattlefieldEffectError> {
        let get = |namespace, name| {
            pack_symbol(pack, namespace, name).ok_or(BattlefieldEffectError::MissingSymbol(name))
        };
        let event = |id| u16::try_from(id).ok().map(EventKind);
        let legend_recall = death::replacement_slots(pack, death::LEGEND_RECALL);
        let paid_recall = death::replacement_slots(pack, death::PAID_RECALL);
        let legend_recall_runes = (!legend_recall.is_empty() || !paid_recall.is_empty())
            .then(|| {
                crate::resources::RuneRules::read_archived(pack, zones)
                    .map(|rules| std::sync::Arc::new(rules.configured(pack, zones, version)))
            })
            .transpose()
            .map_err(|_| BattlefieldEffectError::InvalidReplacement("legend recall payment"))?;
        Ok(Self {
            pack,
            board: CombatApplication::from_archive(pack, zones)?,
            zones,
            unit: get("card_type", "unit")?,
            gear: get("card_type", "gear")?,
            might: get("stat", "might")?,
            hand: get("zone", "hand")?,
            unit_dies: event(get("event", "unit_dies")?)
                .ok_or(BattlefieldEffectError::MissingSymbol("unit_dies"))?,
            gear_dies: pack_symbol(pack, "event", "gear_dies").and_then(event),
            destroy_intent: pack_symbol(pack, "intent", "destroy")
                .and_then(|id| u16::try_from(id).ok())
                .map(IntentKind),
            local_recall: death::replacement_slots(pack, death::LOCAL_RECALL).into(),
            paid_recall: paid_recall.into(),
            legend_recall: legend_recall.into(),
            sacrifice_recall: death::replacement_slots(pack, sacrifice_recall::RULE).into(),
            legend_recall_runes,
        })
    }

    pub fn handles(intent: &VmIntent) -> bool {
        matches!(
            intent,
            VmIntent::DealDamage { .. }
                | VmIntent::DealDamageBatch { .. }
                | VmIntent::DealAllocatedDamage { .. }
                | VmIntent::Destroy { .. }
                | VmIntent::DestroyBy { .. }
                | VmIntent::ReturnToOwner { .. }
        )
    }

    pub fn preview(
        &self,
        state: &mut CombatState<'_, '_>,
        actor: SeatId,
        intent: &VmIntent,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        self.run(state, false, |state, undo| {
            self.apply_intent(state, undo, actor, intent, policy)
        })
    }

    pub fn apply(
        &self,
        state: &mut CombatState<'_, '_>,
        actor: SeatId,
        intent: &VmIntent,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        self.run(state, true, |state, undo| {
            self.apply_intent(state, undo, actor, intent, policy)
        })
    }

    /// Run one simultaneous native Cleanup sweep after the enclosing VM item finishes.
    /// Damage intents alone deliberately leave lethal Units on the board.
    pub fn settle_lethal(
        &self,
        state: &mut CombatState<'_, '_>,
        actor: SeatId,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        self.run(state, true, |state, undo| {
            let departures = self.lethal_drafts(state, actor, policy)?;
            self.exit_batch(state, undo, departures, policy)
        })
    }

    fn lethal_drafts(
        &self,
        state: &CombatState<'_, '_>,
        actor: SeatId,
        policy: &impl BattlefieldPolicy,
    ) -> Result<Vec<DepartureDraft>, BattlefieldEffectError> {
        self.board.check_seat(state.world, actor)?;
        let mut departures = Vec::new();
        for site in self.board_sites(state)? {
            for entity in self.board.unit_members(state, site)? {
                let before = self.board.snapshot(state, entity)?;
                let might = state
                    .view()
                    .derived_stat(entity, self.might)
                    .ok_or(CombatApplyError::StaleRoster)?;
                if policy.is_lethal(&state.view(), &before, might) {
                    departures.push(self.departure(
                        actor,
                        DepartureKind::LethalDamage,
                        PermanentKind::Unit,
                        before,
                    )?);
                }
            }
        }
        Ok(departures)
    }

    fn run(
        &self,
        state: &mut CombatState<'_, '_>,
        permanent: bool,
        apply: impl FnOnce(
            &mut CombatState<'_, '_>,
            &mut Vec<(EntityRef, i32)>,
        ) -> Result<BoardEffectReceipt, BattlefieldEffectError>,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        let receipt = board_transaction(state, self.board.damage_counter(), permanent, apply)?;
        if permanent && !receipt.departures.is_empty() {
            state.facts.retain_live(state.world);
        }
        Ok(receipt)
    }

    fn empty(&self) -> BoardEffectReceipt {
        BoardEffectReceipt {
            marks: Vec::new(),
            departures: Vec::new(),
            death_context: Vec::new(),
            replaced: false,
            unit_dies: self.unit_dies,
            gear_dies: self.gear_dies,
        }
    }

    fn apply_intent(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        actor: SeatId,
        intent: &VmIntent,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        self.board.check_seat(state.world, actor)?;
        match intent {
            VmIntent::DealDamage {
                target: DamageTarget::Player(_),
                ..
            } => Err(BattlefieldEffectError::DamageToPlayer),
            VmIntent::DealDamage {
                target: DamageTarget::Entity(target),
                amount,
                source,
            } => self.mark(
                state,
                undo,
                actor,
                false,
                [(*source, *target, *amount)],
                policy,
            ),
            VmIntent::DealAllocatedDamage { allocation, source } => self.mark(
                state,
                undo,
                actor,
                false,
                allocation
                    .iter()
                    .map(|&(target, amount)| (*source, target, amount)),
                policy,
            ),
            VmIntent::DealDamageBatch { hits } => self.mark(
                state,
                undo,
                actor,
                true,
                hits.iter()
                    .map(|hit| (Some(hit.source), hit.target, hit.amount)),
                policy,
            ),
            VmIntent::Destroy { cards } => {
                self.leave(state, undo, actor, cards, DepartureKind::Destroy, policy)
            }
            VmIntent::DestroyBy { player, cards } => {
                self.leave(state, undo, *player, cards, DepartureKind::Destroy, policy)
            }
            VmIntent::ReturnToOwner { cards, zone_kind } if *zone_kind == self.hand => {
                self.leave(state, undo, actor, cards, DepartureKind::Return, policy)
            }
            VmIntent::ReturnToOwner { zone_kind, .. } => {
                Err(BattlefieldEffectError::WrongDestination(*zone_kind))
            }
            _ => Err(BattlefieldEffectError::UnsupportedIntent),
        }
    }

    fn mark(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        actor: SeatId,
        named_units: bool,
        hits: impl IntoIterator<Item = (Option<EntityRef>, EntityRef, i32)>,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        let mut draft = Vec::new();
        for (source, target, amount) in hits {
            let amount = u32::try_from(amount)
                .map_err(|_| BattlefieldEffectError::NegativeDamage(amount))?;
            if amount == 0 || self.kind(state, target) != Some(PermanentKind::Unit) {
                continue;
            }
            if named_units
                && source.is_none_or(|source| self.kind(state, source) != Some(PermanentKind::Unit))
            {
                continue;
            }
            let source_before = source
                .and_then(|reference| state.world.resolve_entity(reference).map(|_| reference))
                .map(|reference| {
                    self.board
                        .snapshot(state, reference)
                        .map(|before| before.lki)
                })
                .transpose()?;
            let responsible = if named_units {
                source_before.map_or(actor, |before| {
                    before
                        .derived
                        .map_or(before.state.controller, |derived| derived.controller)
                })
            } else {
                actor
            };
            draft.push(DamageDraft {
                actor: responsible,
                source,
                source_before,
                target: self.board.snapshot(state, target)?,
                amount,
            });
        }
        let mut receipt = self.empty();
        if draft.is_empty() {
            return Ok(receipt);
        }
        let placed = policy
            .damage(&state.view(), &draft)
            .ok_or(BattlefieldEffectError::NeedsHost(BattlefieldStage::Damage))?;
        if placed.len() != draft.len() {
            return Err(BattlefieldEffectError::InvalidPolicyAnswer);
        }
        let mut totals: Vec<(UnitBeforeCombatEvent, u32)> = Vec::new();
        for (hit, placed) in draft.into_iter().zip(placed) {
            receipt.replaced |= placed != hit.amount;
            if placed == 0 {
                continue;
            }
            let reference = hit.target.lki.entity;
            if let Some((_, mark)) = totals
                .iter_mut()
                .find(|(before, _)| before.lki.entity == reference)
            {
                *mark = mark
                    .checked_add(placed)
                    .ok_or(CombatApplyError::InvalidDamage(reference))?;
            } else {
                let mark = hit
                    .target
                    .marked
                    .checked_add(placed)
                    .ok_or(CombatApplyError::InvalidDamage(reference))?;
                totals.push((hit.target, mark));
            }
            receipt.marks.push(DamageMark { draft: hit, placed });
        }
        for (before, mark) in totals {
            self.board.write_damage(state, undo, before, mark)?;
        }
        Ok(receipt)
    }

    fn leave(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        actor: SeatId,
        cards: &[EntityRef],
        cause: DepartureKind,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        let draft = self.departure_drafts(state, actor, cards, cause)?;
        self.exit_batch(state, undo, draft, policy)
    }

    fn departure_drafts(
        &self,
        state: &CombatState<'_, '_>,
        actor: SeatId,
        cards: &[EntityRef],
        cause: DepartureKind,
    ) -> Result<Vec<DepartureDraft>, BattlefieldEffectError> {
        let mut seen = BTreeSet::new();
        let mut draft = Vec::new();
        for &card in cards {
            if !seen.insert(card) {
                continue;
            }
            if let Some(kind) = self.kind(state, card) {
                draft.push(self.departure(
                    actor,
                    cause,
                    kind,
                    self.board.snapshot(state, card)?,
                )?);
            }
        }
        Ok(draft)
    }

    fn exit_batch(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        draft: Vec<DepartureDraft>,
        policy: &impl BattlefieldPolicy,
    ) -> Result<BoardEffectReceipt, BattlefieldEffectError> {
        let mut receipt = self.empty();
        if draft.is_empty() {
            return Ok(receipt);
        }
        let approved =
            policy
                .departures(&state.view(), &draft)
                .ok_or(BattlefieldEffectError::NeedsHost(
                    BattlefieldStage::Departure,
                ))?;
        if approved.len() != draft.len() {
            return Err(BattlefieldEffectError::InvalidPolicyAnswer);
        }
        let mut deaths = Vec::new();
        let mut early = Vec::new();
        let mut retired = Vec::new();
        // Gear exits before Unit kills in a mixed batch. LKI for every object
        // was captured before either group moved. Return groups by physical route.
        for (exit, approved) in draft.into_iter().zip(approved) {
            if !approved {
                receipt.replaced = true;
                continue;
            }
            let token = policy.ceases_on_exit(
                &exit,
                self.board.is_live_token(state.facts, &exit.before.lki)?,
            );
            if exit.kind == PermanentKind::Unit && exit.cause != DepartureKind::Return {
                deaths.push((exit, token));
            } else {
                early.push((exit, token));
            }
        }
        receipt.death_context = self.board.units_before_deaths(
            state,
            deaths.iter().map(|(exit, _)| exit.before.lki.location.zone),
        )?;
        // A local grant can be on gear destroyed in this very batch.
        // Retain its pre-death location even when no units died alongside it.
        for (exit, _) in &early {
            let prior = exit.before.lki;
            if exit.kind == PermanentKind::Gear
                && exit.cause != DepartureKind::Return
                && !receipt
                    .death_context
                    .iter()
                    .any(|item| item.entity == prior.entity)
            {
                receipt.death_context.push(prior);
            }
        }
        for (exit, token) in group_routes(early) {
            let arrived = move_to(
                state.world,
                exit.before.lki.entity,
                exit.destination,
                IncarnationChange::Advance,
            )?;
            self.board.write_damage(state, undo, exit.before, 0)?;
            if token {
                retired.push(arrived);
            } else {
                state
                    .world
                    .set_controller(arrived.entity, exit.before.lki.state.owner)?;
                state.world.set_orientation(arrived.entity, READY)?;
            }
            receipt.departures.push(BoardDeparture {
                draft: exit,
                arrived: (!token).then_some(arrived),
            });
        }
        for token in retired {
            state.world.retire_entity(token)?;
        }
        let scheduled = deaths
            .iter()
            .map(|(exit, token)| (exit.before, *token))
            .collect();
        let killed = self.board.kill_units(state, undo, scheduled)?;
        receipt
            .departures
            .extend(
                deaths
                    .into_iter()
                    .zip(killed)
                    .map(|((exit, _), killed)| BoardDeparture {
                        draft: exit,
                        arrived: killed.in_trash,
                    }),
            );
        Ok(receipt)
    }

    fn departure(
        &self,
        actor: SeatId,
        cause: DepartureKind,
        kind: PermanentKind,
        before: UnitBeforeCombatEvent,
    ) -> Result<DepartureDraft, BattlefieldEffectError> {
        let zone = if cause == DepartureKind::Return {
            SeatZone::Hand
        } else {
            SeatZone::Trash
        };
        let destination = self
            .zones
            .owned(before.lki.state.owner, zone)
            .ok_or(CombatApplyError::InvalidSeat(before.lki.state.owner))?;
        Ok(DepartureDraft {
            actor,
            cause,
            kind,
            before,
            destination,
        })
    }

    fn board_sites(
        &self,
        state: &CombatState<'_, '_>,
    ) -> Result<Vec<ZoneId>, BattlefieldEffectError> {
        let mut zones = Vec::with_capacity(4);
        for index in 0..state.world.seat_count() {
            let seat = SeatId::new(index).expect("world supports at most eight seats");
            zones.push(
                self.zones
                    .owned(seat, SeatZone::Base)
                    .ok_or(CombatApplyError::InvalidSeat(seat))?,
            );
        }
        // The V136 Cleanup scan visits the bases and then the battlefields in board order.
        zones.extend(self.zones.active_battlefields(state.world));
        Ok(zones)
    }

    fn kind(&self, state: &CombatState<'_, '_>, card: EntityRef) -> Option<PermanentKind> {
        let view = state.view();
        let zone = view.entity_zone(card)?;
        let owner = state.world.zone(zone)?.owner;
        if !self.zones.is_battlefield(state.world, zone)
            && owner.and_then(|owner| self.zones.owned(owner, SeatZone::Base)) != Some(zone)
        {
            return None;
        }
        if view.has_card_type(card, self.unit)? {
            Some(PermanentKind::Unit)
        } else if view.has_card_type(card, self.gear)? {
            Some(PermanentKind::Gear)
        } else {
            None
        }
    }
}

fn group_routes(
    draft: Vec<(DepartureDraft, bool)>,
) -> impl Iterator<Item = (DepartureDraft, bool)> {
    let mut routes: Vec<Vec<(DepartureDraft, bool)>> = Vec::new();
    for (exit, token) in draft {
        if let Some(route) = routes.iter_mut().find(|route| {
            let first = route[0].0;
            first.kind == exit.kind
                && first.before.lki.location.zone == exit.before.lki.location.zone
                && first.destination == exit.destination
        }) {
            route.push((exit, token));
        } else {
            routes.push(vec![(exit, token)]);
        }
    }
    routes.into_iter().flatten()
}
