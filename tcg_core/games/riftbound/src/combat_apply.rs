//! Apply a completed Riftbound combat assignment to the physical board.

use std::{collections::BTreeSet, fmt};

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, SeatMask, WorldError, WorldState,
    ZoneId,
    events::{Event, EventCause, EventKind, IntentKind, LkiSnapshot, TimingFlag},
    play::ResourcePools,
};
use tcg_ir::{
    eval::ExprHost,
    vm::{PrintedCardFilter, VmError},
};
use tcg_pack::ArchivedGamePack;

use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices, BoardView},
    combat::{AssignmentRules, CombatOutcome, CombatUnit},
    history::TurnHistory,
    movement::{BattlefieldControl, ShowdownStart},
    pack_symbol,
    points::BattlefieldScore,
    scoring::UnitScoringKind,
    setup::{SeatZone, Zones},
};

#[cfg(test)]
#[path = "combat_apply/tests.rs"]
mod tests;

const ALL: SeatMask = SeatMask::from_bits(3);

pub struct CombatState<'a, 'p> {
    pub world: &'a mut WorldState,
    pub facts: &'a mut BoardFacts,
    pub model: &'a BoardModel<'p>,
    pub history: &'a TurnHistory,
    pub pools: Option<&'a ResourcePools>,
}

impl<'p> CombatState<'_, 'p> {
    pub(crate) fn view(&self) -> BoardView<'_, 'p> {
        self.model.view(
            self.world,
            BoardServices {
                history: self.history,
                resources: self.pools,
                facts: self.facts,
            },
        )
    }
}

#[derive(Clone, Copy)]
pub struct CombatInput<'a> {
    pub showdown: ShowdownStart,
    /// The physical battlefield order and effective role Might used for assignment.
    pub roster: &'a [CombatUnit],
    pub outcome: &'a CombatOutcome,
    pub rules: AssignmentRules,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnitBeforeCombatEvent {
    pub lki: LkiSnapshot,
    pub marked: u32,
    pub(crate) buffs: i32,
    pub(crate) traits: u128,
    pub(crate) token: bool,
}

impl UnitBeforeCombatEvent {
    pub fn controller(self) -> SeatId {
        self.lki
            .derived
            .map_or(self.lki.state.controller, |derived| derived.controller)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatHit {
    pub before: UnitBeforeCombatEvent,
    pub assigner: SeatId,
    pub assigned: u32,
    pub placed: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DefeatCandidate {
    pub before: UnitBeforeCombatEvent,
    pub might: u32,
    pub lethal: bool,
}

/// Pure adjudication of already determined prevention and defeat effects.
/// Every damage decision sees the board before the batch of marks. Every
/// defeat decision sees the board after all marks and before any unit leaves.
/// Return `None` when the host must resolve a replacement, payment or ballot.
pub trait CombatPolicy {
    /// Report the minimum assigned damage that would kill this target.
    /// `None` means the target cannot be killed by this assignment.
    fn minimum_assigned_for_lethal(
        &self,
        _board: &BoardView<'_, '_>,
        hit: &CombatHit,
        might: u32,
    ) -> Option<u32> {
        Some(might.saturating_sub(hit.before.marked).max(1))
    }

    fn placed_damage(&self, _board: &BoardView<'_, '_>, hit: &CombatHit) -> Option<u32> {
        Some(hit.assigned)
    }

    fn is_defeated(&self, _board: &BoardView<'_, '_>, candidate: &DefeatCandidate) -> Option<bool> {
        Some(candidate.lethal)
    }

    /// The host can identify a token whose printed definition came from a copy.
    fn ceases_in_trash(&self, _unit: &UnitBeforeCombatEvent, printed_token: bool) -> bool {
        printed_token
    }
}

/// Combat without an active damage or defeat replacement. The host selects
/// this policy only after evaluating any applicable replacement effects.
pub struct OrdinaryCombat;
impl CombatPolicy for OrdinaryCombat {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatDeath {
    pub before: UnitBeforeCombatEvent,
    /// The original owner receives the unit even when another seat controlled it.
    pub trash: ZoneId,
    /// Tokens cross into Trash and then cease to exist, retaining their LKI.
    pub in_trash: Option<EntityRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatRecall {
    pub before: UnitBeforeCombatEvent,
    pub base: ZoneId,
    pub object: EntityRef,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CombatReceipt {
    pub showdown: ShowdownStart,
    pub(crate) members: Vec<EntityRef>,
    pub attack_excess: u32,
    pub(crate) attacking_members: Vec<EntityRef>,
    /// Positive marks in original first-hit order.
    pub damage: Vec<CombatHit>,
    /// One simultaneous death batch in physical battlefield order.
    pub deaths: Vec<CombatDeath>,
    pub(crate) death_replacements: crate::battlefield_effects::CombatReplacements,
    /// Surviving Units healed across both battlefields and both Bases.
    pub healed: Vec<UnitBeforeCombatEvent>,
    pub recalls: Vec<CombatRecall>,
    /// Unit locations and effective controllers before the loss of any peer.
    death_context: Vec<LkiSnapshot>,
    death_event: EventKind,
}

impl CombatReceipt {
    pub fn death_events(&self) -> impl Iterator<Item = Event<CombatDeath>> + '_ {
        self.deaths.iter().copied().map(|death| Event {
            kind: self.death_event,
            intent_kind: IntentKind(self.death_event.0),
            actor: Some(death.before.controller()),
            cause: Some(EventCause {
                actor: death.before.controller(),
                source: death.before.lki.entity,
                chain_item: None,
            }),
            audience: ALL,
            timing: TimingFlag::Last,
            payload: death,
            lki: death_wave_lki(death.before.lki, &self.death_context),
        })
    }
}

pub(crate) fn death_wave_lki(subject: LkiSnapshot, context: &[LkiSnapshot]) -> Vec<LkiSnapshot> {
    std::iter::once(subject)
        .chain(
            context
                .iter()
                .copied()
                .filter(|peer| peer.entity != subject.entity),
        )
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatVictory {
    pub site: ZoneId,
    pub winner: Option<SeatId>,
    pub recalled: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatControl {
    pub previous: BattlefieldControl,
    pub next: BattlefieldControl,
    pub conquer: Option<BattlefieldScore>,
    pub conquer_from_uncontrolled: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CombatRuleStage {
    MarkDamage,
    Defeat,
}

#[derive(Debug)]
pub enum CombatApplyError {
    MissingSymbol(&'static str),
    InvalidSite(ZoneId),
    InvalidSeat(SeatId),
    StaleRoster,
    InvalidOutcome,
    InvalidDamage(EntityRef),
    NeedsHost {
        stage: CombatRuleStage,
        unit: EntityRef,
    },
    OpenSavepoint,
    World(WorldError),
    Vm(VmError),
}

impl fmt::Display for CombatApplyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(symbol) => write!(f, "missing Riftbound combat symbol {symbol}"),
            Self::InvalidSite(zone) => write!(f, "invalid combat battlefield {zone:?}"),
            Self::InvalidSeat(seat) => write!(f, "invalid combat seat {seat:?}"),
            Self::StaleRoster => f.write_str(
                "the physical battlefield or its starting marks changed during assignment",
            ),
            Self::InvalidOutcome => {
                f.write_str("the completed assignment does not match this combat")
            }
            Self::InvalidDamage(unit) => write!(f, "invalid damage counter for {unit:?}"),
            Self::NeedsHost { stage, unit } => {
                write!(f, "combat {stage:?} for {unit:?} needs the rule host")
            }
            Self::OpenSavepoint => {
                f.write_str("combat cannot commit board facts inside a world-only savepoint")
            }
            Self::World(error) => error.fmt(f),
            Self::Vm(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for CombatApplyError {}

impl From<WorldError> for CombatApplyError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}

impl From<VmError> for CombatApplyError {
    fn from(error: VmError) -> Self {
        Self::Vm(error)
    }
}

#[derive(Clone)]
pub struct CombatApplication<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    damage: u32,
    buff: Option<u32>,
    unit_type: u32,
    no_combat_damage: u128,
    non_token_permanent: PrintedCardFilter,
    death_event: EventKind,
}

impl<'p> CombatApplication<'p> {
    pub fn from_archive(
        pack: &'p ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, CombatApplyError> {
        let symbol =
            |kind, name| pack_symbol(pack, kind, name).ok_or(CombatApplyError::MissingSymbol(name));
        let unit_type = symbol("card_type", "unit")?;
        let death_event = u16::try_from(symbol("event", "unit_dies")?)
            .map_err(|_| CombatApplyError::MissingSymbol("unit_dies"))?;
        Ok(Self {
            pack,
            zones,
            unit_type,
            damage: symbol("counter", "damage")?,
            buff: pack_symbol(pack, "counter", "buff"),
            no_combat_damage: pack_symbol(pack, "action", "assign_combat_damage")
                .and_then(|action| 1u128.checked_shl(action))
                .unwrap_or_default(),
            death_event: EventKind(death_event),
            non_token_permanent: PrintedCardFilter {
                card_types: vec![unit_type, symbol("card_type", "gear")?],
                exclude_tokens: true,
                stat_bounds: Vec::new(),
            },
        })
    }

    /// Whether this object's current derived restrictions permit contributing damage.
    pub fn can_assign_damage(&self, board: &BoardView<'_, '_>, unit: EntityRef) -> Option<bool> {
        if !board.has_card_type(unit, self.unit_type)? {
            return None;
        }
        let unrestricted = board.effective(unit)?.restrictions & self.no_combat_damage == 0;
        Some(unrestricted && board.combat_contribution_allowed(unit)?)
    }

    /// Use the identical transition as commitment and roll back the world and
    /// every changed damage counter. The receipt is a trial, never a ledger entry.
    pub fn preview(
        &self,
        state: &mut CombatState<'_, '_>,
        input: CombatInput<'_>,
        policy: &impl CombatPolicy,
    ) -> Result<CombatReceipt, CombatApplyError> {
        self.transact(state, input, policy, false, no_replacements)
    }

    pub fn apply(
        &self,
        state: &mut CombatState<'_, '_>,
        input: CombatInput<'_>,
        policy: &impl CombatPolicy,
    ) -> Result<CombatReceipt, CombatApplyError> {
        if state.world.has_savepoint() {
            return Err(CombatApplyError::OpenSavepoint);
        }
        self.transact(state, input, policy, true, no_replacements)
    }

    pub(crate) fn apply_with_replacements(
        &self,
        state: &mut CombatState<'_, '_>,
        input: CombatInput<'_>,
        policy: &impl CombatPolicy,
        replace: impl FnOnce(
            &mut CombatState<'_, '_>,
            &mut Vec<(EntityRef, i32)>,
            &[(UnitBeforeCombatEvent, bool)],
        )
            -> Result<crate::battlefield_effects::CombatReplacements, CombatApplyError>,
    ) -> Result<CombatReceipt, CombatApplyError> {
        self.transact(state, input, policy, true, replace)
    }

    /// Evaluate combat victory after actual-damage and death triggers finish.
    /// The absence of a combat means the Showdown never emits CombatResolved.
    pub fn victory(
        &self,
        state: &CombatState<'_, '_>,
        receipt: &CombatReceipt,
    ) -> Result<Option<CombatVictory>, CombatApplyError> {
        if !receipt.showdown.combat {
            return Ok(None);
        }
        let site = receipt.showdown.battlefield;
        let winner = if receipt.recalls.is_empty() {
            self.sole_controller(state, site)?
        } else {
            None
        };
        Ok(Some(CombatVictory {
            site,
            winner,
            recalled: receipt.recalls.len(),
        }))
    }

    /// Determine Conquer after any Combat Win triggers have finished. The
    /// host writes the control change and passes the score to `TurnFlow`.
    pub fn control_change(
        &self,
        state: &CombatState<'_, '_>,
        current: BattlefieldControl,
    ) -> Result<CombatControl, CombatApplyError> {
        let controller = self.sole_controller(state, current.site)?;
        let next = BattlefieldControl {
            site: current.site,
            controller,
        };
        let conquer = controller
            .filter(|&seat| Some(seat) != current.controller)
            .map(|actor| BattlefieldScore {
                actor,
                site: current.site,
                kind: UnitScoringKind::Conquer,
            });
        Ok(CombatControl {
            previous: current,
            next,
            conquer,
            conquer_from_uncontrolled: conquer.is_some() && current.controller.is_none(),
        })
    }

    fn transact(
        &self,
        state: &mut CombatState<'_, '_>,
        input: CombatInput<'_>,
        policy: &impl CombatPolicy,
        permanently: bool,
        replace: impl FnOnce(
            &mut CombatState<'_, '_>,
            &mut Vec<(EntityRef, i32)>,
            &[(UnitBeforeCombatEvent, bool)],
        )
            -> Result<crate::battlefield_effects::CombatReplacements, CombatApplyError>,
    ) -> Result<CombatReceipt, CombatApplyError> {
        self.check_input(state, input)?;
        let receipt = board_transaction(state, self.damage, permanently, |state, undo| {
            self.apply_assignment(state, input, policy, undo, replace)
        })?;
        if permanently
            && (!receipt.deaths.is_empty() || !receipt.death_replacements.applied.is_empty())
        {
            crate::battlefield_effects::record_sacrifice_recalls(
                state,
                &receipt.death_replacements.applied,
            );
            state.facts.retain_live(state.world);
        }
        Ok(receipt)
    }

    fn check_input(
        &self,
        state: &CombatState<'_, '_>,
        input: CombatInput<'_>,
    ) -> Result<(), CombatApplyError> {
        let ShowdownStart {
            battlefield,
            attacker,
            previous_controller,
            combat,
        } = input.showdown;
        self.check_site(state.world, battlefield)?;
        self.check_seat(state.world, attacker)?;
        if let Some(previous) = previous_controller {
            self.check_seat(state.world, previous)?;
        }
        if !combat
            && (!input.outcome.damage.is_empty()
                || !input.outcome.defeated.is_empty()
                || !input.outcome.recalled.is_empty()
                || input.outcome.winner.is_some())
        {
            return Err(CombatApplyError::InvalidOutcome);
        }
        let field = self.unit_members(state, battlefield)?;
        if field.len() != input.roster.len() {
            return Err(CombatApplyError::StaleRoster);
        }
        let mut restricted = false;
        for (&unit, profile) in field.iter().zip(input.roster) {
            let before = self.snapshot(state, unit)?;
            let cannot_assign = !self
                .can_assign_damage(&state.view(), unit)
                .ok_or(CombatApplyError::StaleRoster)?;
            if unit != profile.unit
                || before.controller() != profile.controller
                || before.marked != profile.marked
                || (profile.contributes && cannot_assign)
            {
                return Err(CombatApplyError::StaleRoster);
            }
            restricted |= cannot_assign;
        }
        let allowed: BTreeSet<_> = field.into_iter().collect();
        let mut targets = BTreeSet::new();
        for hit in &input.outcome.damage {
            if hit.amount == 0 || !allowed.contains(&hit.target) || !targets.insert(hit.target) {
                return Err(CombatApplyError::InvalidOutcome);
            }
        }
        if restricted {
            check_damage_budgets(&state.view(), input)?;
        }
        let mut departures = BTreeSet::new();
        if input
            .outcome
            .defeated
            .iter()
            .chain(&input.outcome.recalled)
            .any(|&unit| !allowed.contains(&unit) || !departures.insert(unit))
        {
            return Err(CombatApplyError::InvalidOutcome);
        }
        Ok(())
    }

    fn check_site(&self, world: &WorldState, site: ZoneId) -> Result<(), CombatApplyError> {
        if self.zones.is_battlefield(world, site) && world.zone(site).is_some() {
            Ok(())
        } else {
            Err(CombatApplyError::InvalidSite(site))
        }
    }

    pub(crate) fn check_seat(
        &self,
        world: &WorldState,
        seat: SeatId,
    ) -> Result<(), CombatApplyError> {
        if world.seat_count() == 2 && seat.index() < 2 {
            Ok(())
        } else {
            Err(CombatApplyError::InvalidSeat(seat))
        }
    }

    fn apply_assignment(
        &self,
        state: &mut CombatState<'_, '_>,
        input: CombatInput<'_>,
        policy: &impl CombatPolicy,
        undo: &mut Vec<(EntityRef, i32)>,
        replace: impl FnOnce(
            &mut CombatState<'_, '_>,
            &mut Vec<(EntityRef, i32)>,
            &[(UnitBeforeCombatEvent, bool)],
        )
            -> Result<crate::battlefield_effects::CombatReplacements, CombatApplyError>,
    ) -> Result<CombatReceipt, CombatApplyError> {
        let mut receipt = CombatReceipt {
            showdown: input.showdown,
            members: input.roster.iter().map(|unit| unit.unit).collect(),
            attack_excess: 0,
            attacking_members: Vec::new(),
            damage: Vec::new(),
            deaths: Vec::new(),
            death_replacements: crate::battlefield_effects::CombatReplacements::default(),
            healed: Vec::new(),
            recalls: Vec::new(),
            death_context: Vec::new(),
            death_event: self.death_event,
        };
        if !input.showdown.combat {
            return Ok(receipt);
        }

        for assignment in &input.outcome.damage {
            let before = self.snapshot(state, assignment.target)?;
            let mut hit = CombatHit {
                before,
                assigner: opponent(before.controller()),
                assigned: assignment.amount,
                placed: assignment.amount,
            };
            if hit.assigner == input.showdown.attacker {
                let might = input
                    .roster
                    .iter()
                    .find(|profile| profile.unit == assignment.target)
                    .ok_or(CombatApplyError::StaleRoster)?
                    .might;
                if let Some(minimum) =
                    policy.minimum_assigned_for_lethal(&state.view(), &hit, might)
                {
                    receipt.attack_excess = receipt
                        .attack_excess
                        .checked_add(hit.assigned.saturating_sub(minimum))
                        .ok_or(CombatApplyError::InvalidDamage(assignment.target))?;
                }
            }
            hit.placed =
                policy
                    .placed_damage(&state.view(), &hit)
                    .ok_or(CombatApplyError::NeedsHost {
                        stage: CombatRuleStage::MarkDamage,
                        unit: assignment.target,
                    })?;
            if hit.placed > 0 {
                receipt.damage.push(hit);
            }
        }
        if receipt.attack_excess != 0 {
            receipt.attacking_members.extend(
                input
                    .roster
                    .iter()
                    .filter(|profile| profile.controller == input.showdown.attacker)
                    .map(|profile| profile.unit),
            );
        }
        for hit in &receipt.damage {
            let unit = hit.before.lki.entity;
            let marked = hit
                .before
                .marked
                .checked_add(hit.placed)
                .ok_or(CombatApplyError::InvalidDamage(unit))?;
            self.write_damage(state, undo, hit.before, marked)?;
        }

        let mut deaths = Vec::new();
        for profile in input.roster {
            let before = self.snapshot(state, profile.unit)?;
            let lethal = before.marked > 0 && before.marked >= profile.might;
            let candidate = DefeatCandidate {
                before,
                might: profile.might,
                lethal,
            };
            let defeated = policy.is_defeated(&state.view(), &candidate).ok_or(
                CombatApplyError::NeedsHost {
                    stage: CombatRuleStage::Defeat,
                    unit: profile.unit,
                },
            )?;
            if defeated {
                let token = self.is_live_token(state.facts, &before.lki)?;
                deaths.push((before, policy.ceases_in_trash(&before, token)));
            }
        }
        receipt.death_context = self.units_before_deaths(
            state,
            deaths.iter().map(|(before, _)| before.lki.location.zone),
        )?;
        if !deaths.is_empty() {
            receipt.death_replacements = replace(state, undo, &deaths)?;
            deaths.retain(|(before, _)| {
                !receipt.death_replacements.applied.iter().any(|replaced| {
                    replaced.choice.target == before.lki.entity
                        || replaced.choice.sacrifice == Some(before.lki.entity)
                })
            });
        }
        receipt.deaths = self.kill_units(state, undo, deaths)?;
        self.heal_board(state, undo, &mut receipt.healed)?;
        self.recall(state, input, &mut receipt.recalls)?;
        Ok(receipt)
    }

    /// Move the pre-snapshotted deaths in the caller's adjudicated order.
    pub(crate) fn kill_units(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        deaths: Vec<(UnitBeforeCombatEvent, bool)>,
    ) -> Result<Vec<CombatDeath>, CombatApplyError> {
        let mut result = Vec::with_capacity(deaths.len());
        for (before, token) in deaths {
            let unit = before.lki.entity;
            let trash = self.owned(before.lki.state.owner, SeatZone::Trash)?;
            let after = move_to(state.world, unit, trash, IncarnationChange::Advance)?;
            self.write_damage(state, undo, before, 0)?;
            result.push(CombatDeath {
                before,
                trash,
                in_trash: (!token).then_some(after),
            });
        }
        for death in &result {
            if death.in_trash.is_none() {
                let id = death.before.lki.entity.entity;
                let corpse = state
                    .world
                    .bind_entity(id)
                    .ok_or(CombatApplyError::StaleRoster)?;
                state.world.retire_entity(corpse)?;
            }
        }
        Ok(result)
    }

    fn heal_board(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        healed: &mut Vec<UnitBeforeCombatEvent>,
    ) -> Result<(), CombatApplyError> {
        let a = self.owned(SeatId::new(0).unwrap(), SeatZone::Base)?;
        let b = self.owned(SeatId::new(1).unwrap(), SeatZone::Base)?;
        for zone in self.zones.active_battlefields(state.world).chain([a, b]) {
            for unit in self.unit_members(state, zone)? {
                let before = self.snapshot(state, unit)?;
                if before.marked > 0 {
                    self.write_damage(state, undo, before, 0)?;
                    healed.push(before);
                }
            }
        }
        Ok(())
    }

    fn recall(
        &self,
        state: &mut CombatState<'_, '_>,
        input: CombatInput<'_>,
        recalled: &mut Vec<CombatRecall>,
    ) -> Result<(), CombatApplyError> {
        let attacker = input.showdown.attacker;
        let occupants = self.unit_members(state, input.showdown.battlefield)?;
        let (mut attacking, defending): (Vec<_>, Vec<_>) = occupants
            .into_iter()
            .map(|unit| self.snapshot(state, unit))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .partition(|before| before.controller() == attacker);
        if attacking.is_empty() || defending.is_empty() {
            return Ok(());
        }
        if input.rules.recall_defenders_on_tie {
            attacking.extend(defending);
        }
        for before in attacking {
            let base = self.owned(before.controller(), SeatZone::Base)?;
            let object = move_to(
                state.world,
                before.lki.entity,
                base,
                IncarnationChange::Preserve,
            )?;
            recalled.push(CombatRecall {
                before,
                base,
                object,
            });
        }
        Ok(())
    }

    fn sole_controller(
        &self,
        state: &CombatState<'_, '_>,
        site: ZoneId,
    ) -> Result<Option<SeatId>, CombatApplyError> {
        self.check_site(state.world, site)?;
        let mut controller = None;
        for unit in self.unit_members(state, site)? {
            let seat = self.snapshot(state, unit)?.controller();
            match controller {
                Some(previous) if previous != seat => return Ok(None),
                _ => controller = Some(seat),
            }
        }
        Ok(controller)
    }

    fn owned(&self, seat: SeatId, zone: SeatZone) -> Result<ZoneId, CombatApplyError> {
        self.zones
            .owned(seat, zone)
            .ok_or(CombatApplyError::InvalidSeat(seat))
    }

    pub(crate) fn unit_members(
        &self,
        state: &CombatState<'_, '_>,
        zone: ZoneId,
    ) -> Result<Vec<EntityRef>, CombatApplyError> {
        let view = state.view();
        let members = state
            .world
            .members(zone)
            .ok_or(CombatApplyError::InvalidSite(zone))?;
        let mut result = Vec::new();
        for &id in members {
            let unit = state
                .world
                .bind_entity(id)
                .ok_or(CombatApplyError::StaleRoster)?;
            match view.has_card_type(unit, self.unit_type) {
                Some(true) => result.push(unit),
                Some(false) => (),
                None => return Err(CombatApplyError::StaleRoster),
            }
        }
        Ok(result)
    }

    pub(crate) fn units_before_deaths(
        &self,
        state: &CombatState<'_, '_>,
        zones: impl IntoIterator<Item = ZoneId>,
    ) -> Result<Vec<LkiSnapshot>, CombatApplyError> {
        let mut result = Vec::new();
        for zone in zones.into_iter().collect::<BTreeSet<_>>() {
            for unit in self.unit_members(state, zone)? {
                result.push(self.snapshot(state, unit)?.lki);
            }
        }
        Ok(result)
    }

    pub(crate) fn snapshot(
        &self,
        state: &CombatState<'_, '_>,
        unit: EntityRef,
    ) -> Result<UnitBeforeCombatEvent, CombatApplyError> {
        let raw = *state
            .world
            .resolve_entity(unit)
            .ok_or(CombatApplyError::StaleRoster)?;
        let location = state
            .world
            .locate(unit.entity)
            .ok_or(CombatApplyError::StaleRoster)?;
        let view = state.view();
        let derived = view.effective(unit).ok_or(CombatApplyError::StaleRoster)?;
        self.check_seat(state.world, derived.controller)?;
        let count = view
            .counter(unit, self.damage)
            .ok_or(CombatApplyError::InvalidDamage(unit))?;
        let marked = u32::try_from(count).map_err(|_| CombatApplyError::InvalidDamage(unit))?;
        Ok(UnitBeforeCombatEvent {
            lki: LkiSnapshot {
                entity: unit,
                state: raw,
                location,
                derived: Some(derived),
            },
            marked,
            buffs: self
                .buff
                .and_then(|id| view.counter(unit, id))
                .unwrap_or_default(),
            token: view.is_token(unit).ok_or(CombatApplyError::StaleRoster)?,
            traits: view
                .active_traits(unit)
                .ok_or(CombatApplyError::StaleRoster)?,
        })
    }

    pub(crate) fn damage_counter(&self) -> u32 {
        self.damage
    }

    pub(crate) fn write_damage(
        &self,
        state: &mut CombatState<'_, '_>,
        undo: &mut Vec<(EntityRef, i32)>,
        before: UnitBeforeCombatEvent,
        marked: u32,
    ) -> Result<(), CombatApplyError> {
        let unit = before.lki.entity;
        let marked = i32::try_from(marked).map_err(|_| CombatApplyError::InvalidDamage(unit))?;
        undo.push((unit, before.marked as i32));
        state.facts.set_counter(unit, self.damage, marked);
        Ok(())
    }

    pub(crate) fn is_live_token(
        &self,
        facts: &BoardFacts,
        before: &LkiSnapshot,
    ) -> Result<bool, CombatApplyError> {
        Ok(facts.is_copied_token(before.entity)
            || self.is_printed_token(before.state.definition)?)
    }

    pub(crate) fn is_printed_token(&self, id: CardDefId) -> Result<bool, CombatApplyError> {
        let card = self
            .pack
            .cards
            .get(id.0 as usize)
            .ok_or(CombatApplyError::StaleRoster)?;
        let printed_permanent_only = card
            .card_type_mask
            .iter()
            .map(|word| word.to_native().count_ones())
            .sum::<u32>()
            == 1
            && self
                .non_token_permanent
                .card_types
                .iter()
                .any(|&kind| crate::has_type(card, kind));
        Ok(printed_permanent_only && !self.non_token_permanent.matches(self.pack, id)?)
    }
}

fn no_replacements(
    _: &mut CombatState<'_, '_>,
    _: &mut Vec<(EntityRef, i32)>,
    _: &[(UnitBeforeCombatEvent, bool)],
) -> Result<crate::battlefield_effects::CombatReplacements, CombatApplyError> {
    Ok(crate::battlefield_effects::CombatReplacements::default())
}

fn check_damage_budgets(
    board: &BoardView<'_, '_>,
    input: CombatInput<'_>,
) -> Result<(), CombatApplyError> {
    let mut budget = [0u64; 2];
    for profile in input.roster.iter().filter(|profile| profile.contributes) {
        budget[usize::from(profile.controller.index())] += u64::from(profile.might);
    }
    for hit in &input.outcome.damage {
        let target_seat = board
            .controller(hit.target)
            .ok_or(CombatApplyError::InvalidOutcome)?;
        let assigner = usize::from(opponent(target_seat).index());
        budget[assigner] = budget[assigner]
            .checked_sub(u64::from(hit.amount))
            .ok_or(CombatApplyError::InvalidOutcome)?;
    }
    Ok(())
}

fn opponent(seat: SeatId) -> SeatId {
    SeatId::new(seat.index() ^ 1).expect("only two seats participate in combat")
}

/// Transaction for physical moves plus the narrow damage-counter sidecar.
/// A preview restores both, while optional outer trials prohibit nested writes
/// to BoardFacts that a world-only rollback cannot undo.
pub(crate) fn board_transaction<T, E: From<CombatApplyError>>(
    state: &mut CombatState<'_, '_>,
    damage_counter: u32,
    permanently: bool,
    apply: impl FnOnce(&mut CombatState<'_, '_>, &mut Vec<(EntityRef, i32)>) -> Result<T, E>,
) -> Result<T, E> {
    if permanently && state.world.has_savepoint() {
        return Err(CombatApplyError::OpenSavepoint.into());
    }
    let savepoint = state.world.begin().map_err(CombatApplyError::from)?;
    let mut damage_undo = Vec::new();
    let result = apply(state, &mut damage_undo);
    if permanently && result.is_ok() {
        state
            .world
            .commit(savepoint)
            .map_err(CombatApplyError::from)?;
    } else {
        state
            .world
            .rollback(savepoint)
            .map_err(CombatApplyError::from)?;
        for (unit, prior) in damage_undo.into_iter().rev() {
            state.facts.set_counter(unit, damage_counter, prior);
        }
    }
    result
}

pub(crate) fn move_to(
    world: &mut WorldState,
    source: EntityRef,
    zone: ZoneId,
    identity: IncarnationChange,
) -> Result<EntityRef, CombatApplyError> {
    let slot = world
        .members(zone)
        .ok_or(CombatApplyError::InvalidSite(zone))?
        .len() as u16;
    world.move_entity(source.entity, Location { zone, slot }, identity)?;
    world
        .bind_entity(source.entity)
        .ok_or(CombatApplyError::StaleRoster)
}
