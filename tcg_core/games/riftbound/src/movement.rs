//! Standard Move in the active player's neutral Main window.

#[cfg(test)]
mod tests;

use std::fmt;

use tcg_core::{
    EntityRef, IncarnationChange, SeatId, SeatMask, WorldState, ZoneId,
    choice::ChoiceSchema,
    events::{Event, EventCause, EventKind, IntentKind, LkiSnapshot, TimingFlag},
    observation::ActionSpec,
    play::{
        CostBundle, Delivery, Payment, PaymentContext, PaymentReceipt, PlayError, PlayGrant,
        PlayPolicy, PlayRequest, ResourcePools, TargetSelection, TargetSpec, play,
    },
};
use tcg_pack::ArchivedGamePack;

use crate::{
    has_type,
    history::{HistoryError, MovedUnitCandidate},
    pack_symbol,
    priority::Window,
    setup::{READY, SeatZone, Zones},
    turn::{EXHAUSTED, TurnFlow, TurnPhase},
};

const EXHAUST_AND_PLACE: u16 = 0;
const MOVING_UNIT: u32 = 0;
const MAIN: u16 = 0;
const ALL: SeatMask = SeatMask::from_bits(3);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BattlefieldControl {
    pub site: ZoneId,
    pub controller: Option<SeatId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveCommand {
    pub actor: SeatId,
    pub destination: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveCandidate {
    pub unit: EntityRef,
    pub origin: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MoveRoute {
    pub command: MoveCommand,
    pub candidate: MoveCandidate,
}

/// A rule evaluation already applied by the host, including active movement
/// restrictions, a battlefield that admits outside units, or a granted route.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RouteRule {
    pub forbidden: bool,
    pub allow_between_fields: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnitMove {
    pub before: LkiSnapshot,
    pub origin_controller: Option<SeatId>,
    pub destination: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShowdownStart {
    pub battlefield: ZoneId,
    pub attacker: SeatId,
    pub previous_controller: Option<SeatId>,
    pub combat: bool,
}

/// A committed Standard Move. Publish its orientation payment and grouped
/// movement before its control changes. Dispatch individual trigger events
/// before the once-per-Move observer, then recheck the Showdown handoff.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MoveReceipt {
    pub command: MoveCommand,
    /// Individual successful moves in the original offer order.
    pub units: Vec<UnitMove>,
    /// The old control record for each site emptied by the move.
    pub abandoned: Vec<BattlefieldControl>,
    pub payment: PaymentReceipt,
    move_event: EventKind,
    check_showdown: bool,
}

impl MoveReceipt {
    /// Each moved Unit retains its state and position before the exhaust payment.
    pub fn unit_events(&self) -> impl Iterator<Item = Event<UnitMove>> + '_ {
        self.units.iter().copied().map(|payload| Event {
            kind: self.move_event,
            intent_kind: IntentKind(self.move_event.0),
            actor: Some(self.command.actor),
            cause: Some(EventCause {
                actor: self.command.actor,
                source: payload.before.entity,
                chain_item: None,
            }),
            audience: ALL,
            timing: TimingFlag::Last,
            payload,
            lki: vec![payload.before],
        })
    }

    /// Run after move triggers and their Chains. Recheck board presence and
    /// control, since those triggers can remove the mover or change the field.
    pub fn showdown(
        &self,
        movement: &Movement<'_>,
        world: &WorldState,
        fields: &[BattlefieldControl],
    ) -> Option<ShowdownStart> {
        if !self.check_showdown {
            return None;
        }
        movement.showdown_at(world, fields, self.command.actor, self.command.destination)
    }
}

impl Movement<'_> {
    pub(crate) fn showdown_at(
        &self,
        world: &WorldState,
        fields: &[BattlefieldControl],
        actor: SeatId,
        battlefield: ZoneId,
    ) -> Option<ShowdownStart> {
        let previous_controller = fields
            .iter()
            .find(|field| field.site == battlefield)?
            .controller;
        let mut units = self.units(world, battlefield);
        let hostile = units.clone().any(|(_, state)| state.controller != actor);
        (previous_controller != Some(actor) && units.any(|(_, state)| state.controller == actor))
            .then_some(ShowdownStart {
                battlefield,
                attacker: actor,
                previous_controller,
                combat: hostile,
            })
    }
}

#[derive(Clone)]
pub struct PreparedMove {
    max: u16,
    charge: Option<(crate::resources::RuneRules, CostBundle)>,
    command: MoveCommand,
    turn: u32,
    candidates: Vec<MoveCandidate>,
    committed: Option<(Vec<u16>, MoveReceipt)>,
}

impl PreparedMove {
    pub(crate) fn limit(&mut self, max: u16) {
        self.max = self.max.min(max);
    }

    pub(crate) fn quote(&mut self, rules: &crate::resources::RuneRules, cost: Option<CostBundle>) {
        self.charge = cost.map(|cost| (rules.clone(), cost));
    }

    pub(crate) fn needs_price(&self) -> bool {
        self.committed.is_none()
    }

    pub const fn command(&self) -> MoveCommand {
        self.command
    }

    pub fn candidates(&self) -> &[MoveCandidate] {
        &self.candidates
    }

    pub fn schema(&self) -> ChoiceSchema {
        ChoiceSchema::Set {
            min: 1,
            max: self.max,
        }
    }

    pub fn actions(&self, kind: u16) -> impl Iterator<Item = ActionSpec> + '_ {
        self.candidates.iter().map(move |candidate| ActionSpec {
            kind,
            subject: Some(candidate.unit),
            aux: u16::from(candidate.origin.0),
            ..ActionSpec::default()
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MoveCommit<'a> {
    Applied(&'a MoveReceipt),
    Replayed(&'a MoveReceipt),
}

pub struct MoveState<'a, C> {
    pub world: &'a mut WorldState,
    pub turn: &'a mut TurnFlow<C>,
    pub resources: &'a mut ResourcePools,
    /// Active battlefields in board order, including any later-created sites.
    pub fields: &'a mut [BattlefieldControl],
}

#[derive(Debug, Eq, PartialEq)]
pub enum MoveError {
    MissingSymbol(&'static str),
    WrongWindow,
    InvalidBoard,
    InvalidDestination(ZoneId),
    NoCandidates,
    InvalidSelection,
    StaleCandidate(EntityRef),
    AlreadyCommitted,
    Play(PlayError),
    History(HistoryError),
}

impl fmt::Display for MoveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing archived symbol {name}"),
            Self::WrongWindow => {
                f.write_str("Standard Move requires the active player's neutral Main window")
            }
            Self::InvalidBoard => f.write_str("invalid active battlefield configuration"),
            Self::InvalidDestination(zone) => {
                write!(f, "invalid Standard Move destination {}", zone.0)
            }
            Self::NoCandidates => f.write_str("no unit may move to that destination"),
            Self::InvalidSelection => f.write_str("select a nonempty set of offered units"),
            Self::StaleCandidate(unit) => write!(f, "Standard Move unit is unavailable: {unit:?}"),
            Self::AlreadyCommitted => {
                f.write_str("the Standard Move already committed a different selection")
            }
            Self::Play(error) => error.fmt(f),
            Self::History(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for MoveError {}

impl From<PlayError> for MoveError {
    fn from(error: PlayError) -> Self {
        Self::Play(error)
    }
}

impl From<HistoryError> for MoveError {
    fn from(error: HistoryError) -> Self {
        Self::History(error)
    }
}

#[derive(Clone)]
pub struct Movement<'p> {
    granted_units: Vec<EntityRef>,
    pack: &'p ArchivedGamePack,
    zones: Zones,
    unit: u32,
    base: u8,
    battlefield: u8,
    ganking: u8,
    move_event: EventKind,
}

impl<'p> Movement<'p> {
    pub(crate) fn granting_units(mut self, entities: impl Iterator<Item = EntityRef>) -> Self {
        self.granted_units.extend(entities);
        self
    }

    pub fn from_archive(pack: &'p ArchivedGamePack, zones: Zones) -> Result<Self, MoveError> {
        let symbol = |namespace, name| {
            pack_symbol(pack, namespace, name).ok_or(MoveError::MissingSymbol(name))
        };
        let narrow = |value, name| u8::try_from(value).map_err(|_| MoveError::MissingSymbol(name));
        Ok(Self {
            pack,
            zones,
            unit: symbol("card_type", "unit")?,
            granted_units: Vec::new(),
            base: narrow(symbol("zone", "base")?, "base")?,
            battlefield: narrow(symbol("zone", "battlefield")?, "battlefield")?,
            ganking: narrow(symbol("keyword", "Ganking")?, "Ganking")?,
            move_event: EventKind(
                u16::try_from(symbol("event", "move")?)
                    .map_err(|_| MoveError::MissingSymbol("move"))?,
            ),
        })
    }

    pub fn destinations<C>(
        &self,
        world: &WorldState,
        turn: &TurnFlow<C>,
        fields: &[BattlefieldControl],
        actor: SeatId,
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<Vec<ZoneId>, MoveError> {
        let base = self.board(world, fields, actor)?;
        Self::check_window(turn, actor)?;
        Ok(std::iter::once(base)
            .chain(fields.iter().map(|field| field.site))
            .filter(|&destination| {
                self.candidates(
                    world,
                    base,
                    fields,
                    MoveCommand { actor, destination },
                    &rules,
                )
                .next()
                .is_some()
            })
            .collect())
    }

    pub fn prepare<C>(
        &self,
        world: &WorldState,
        turn: &TurnFlow<C>,
        fields: &[BattlefieldControl],
        command: MoveCommand,
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<PreparedMove, MoveError> {
        let base = self.board(world, fields, command.actor)?;
        Self::check_window(turn, command.actor)?;
        Self::check_destination(base, fields, command.destination)?;
        let candidates = self
            .candidates(world, base, fields, command, &rules)
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            return Err(MoveError::NoCandidates);
        }
        Ok(PreparedMove {
            max: candidates.len() as u16,
            charge: None,
            command,
            turn: turn.turn(),
            candidates,
            committed: None,
        })
    }

    pub fn commit<'r, C>(
        &self,
        state: &mut MoveState<'_, C>,
        request: &'r mut PreparedMove,
        picks: &[u16],
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<MoveCommit<'r>, MoveError> {
        let mut ordered = picks.to_vec();
        ordered.sort_unstable();
        if ordered.is_empty()
            || ordered.len() > usize::from(request.max)
            || ordered.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(MoveError::InvalidSelection);
        }
        if request.committed.is_none() {
            let receipt = self.commit_fresh(state, request, &ordered, &rules)?;
            return Ok(MoveCommit::Applied(
                &request.committed.insert((ordered, receipt)).1,
            ));
        }
        match &request.committed {
            Some((previous, receipt)) if *previous == ordered => Ok(MoveCommit::Replayed(receipt)),
            _ => Err(MoveError::AlreadyCommitted),
        }
    }

    fn commit_fresh<C>(
        &self,
        state: &mut MoveState<'_, C>,
        request: &PreparedMove,
        ordered: &[u16],
        rules: &impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<MoveReceipt, MoveError> {
        let command = request.command;
        let base = self.board(state.world, state.fields, command.actor)?;
        Self::check_window(state.turn, command.actor)?;
        if state.turn.turn() != request.turn {
            return Err(MoveError::WrongWindow);
        }
        Self::check_destination(base, state.fields, command.destination)?;
        let units = ordered
            .iter()
            .map(|&index| {
                let candidate = *request
                    .candidates
                    .get(usize::from(index))
                    .ok_or(MoveError::InvalidSelection)?;
                self.pre_move(
                    state.world,
                    state.fields,
                    base,
                    MoveRoute { command, candidate },
                    rules,
                )
                .ok_or(MoveError::StaleCandidate(candidate.unit))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let abandoned = state
            .fields
            .iter()
            .filter(|field| {
                field.controller.is_some()
                    && units
                        .iter()
                        .any(|unit| unit.before.location.zone == field.site)
            })
            .filter(|field| {
                self.units(state.world, field.site)
                    .all(|(unit, _)| units.iter().any(|moving| moving.before.entity == unit))
            })
            .copied()
            .collect::<Vec<_>>();
        let check_showdown = state.fields.iter().any(|field| {
            field.site == command.destination && field.controller != Some(command.actor)
        });

        // Stage history before payment. Only the receipt can raise observers.
        let mut history = state.turn.history().clone();
        for unit in &units {
            history.record_move(
                self.pack,
                state.world,
                MovedUnitCandidate {
                    before: unit.before.state,
                    from: unit.before.location.zone,
                    to: command.destination,
                },
            )?;
        }
        let payment = self.pay_and_place(state.world, state.resources, request, &units)?;
        *state.turn.history_mut() = history;
        for field in state
            .fields
            .iter_mut()
            .filter(|field| abandoned.contains(field))
        {
            field.controller = None;
        }
        Ok(MoveReceipt {
            command,
            units,
            abandoned,
            payment,
            move_event: self.move_event,
            check_showdown,
        })
    }

    fn pay_and_place(
        &self,
        world: &mut WorldState,
        resources: &mut ResourcePools,
        prepared: &PreparedMove,
        units: &[UnitMove],
    ) -> Result<PaymentReceipt, MoveError> {
        let command = prepared.command;
        let objects: Vec<_> = units.iter().map(|unit| unit.before.entity).collect();
        let selection = TargetSelection {
            spec: TargetSpec {
                filter: MOVING_UNIT,
                count: [objects.len() as u16; 2],
                group_constraint: None,
            },
            objects,
        };
        let policy = MovePayment {
            units,
            command,
            runes: prepared.charge.as_ref().map(|(runes, _)| runes),
        };
        let mut costs = prepared
            .charge
            .as_ref()
            .map(|(_, costs)| costs.clone())
            .unwrap_or_default();
        costs.stages.push(vec![Payment::Objects {
            action: EXHAUST_AND_PLACE,
            selection: selection.clone(),
        }]);
        let request = PlayRequest {
            actor: command.actor,
            source: selection.objects[0],
            grant: PlayGrant {
                origin_kinds: vec![self.base, self.battlefield],
                timing: MAIN,
                delivery: Delivery::Immediate { zone: None },
            },
            modes: Vec::new(),
            targets: Vec::new(),
            costs,
        };
        Ok(play(world, resources, &policy, &request)?.receipt)
    }

    fn check_window<C>(turn: &TurnFlow<C>, actor: SeatId) -> Result<(), MoveError> {
        if turn.phase() == TurnPhase::Main
            && turn.active() == actor
            && turn.priority().window() == Window::Main(actor)
        {
            Ok(())
        } else {
            Err(MoveError::WrongWindow)
        }
    }

    fn board(
        &self,
        world: &WorldState,
        fields: &[BattlefieldControl],
        actor: SeatId,
    ) -> Result<ZoneId, MoveError> {
        let base = self
            .zones
            .owned(actor, SeatZone::Base)
            .ok_or(MoveError::InvalidBoard)?;
        if world.seat_count() != 2
            || world
                .zone(base)
                .is_none_or(|zone| zone.kind != self.base || zone.owner != Some(actor))
            || !fields
                .iter()
                .map(|field| field.site)
                .take(2)
                .eq(self.zones.fields)
            || fields
                .windows(2)
                .any(|pair| pair[0].site.0 >= pair[1].site.0)
            || fields.iter().any(|field| {
                field
                    .controller
                    .is_some_and(|seat| seat.index() >= world.seat_count())
                    || world
                        .zone(field.site)
                        .is_none_or(|zone| zone.kind != self.battlefield)
            })
        {
            return Err(MoveError::InvalidBoard);
        }
        Ok(base)
    }

    fn check_destination(
        base: ZoneId,
        fields: &[BattlefieldControl],
        destination: ZoneId,
    ) -> Result<(), MoveError> {
        if destination == base || fields.iter().any(|field| field.site == destination) {
            Ok(())
        } else {
            Err(MoveError::InvalidDestination(destination))
        }
    }

    fn units<'w>(
        &self,
        world: &'w WorldState,
        zone: ZoneId,
    ) -> impl Iterator<Item = (EntityRef, &'w tcg_core::EntityState)> + Clone {
        world
            .members(zone)
            .unwrap_or_default()
            .iter()
            .filter_map(|&id| {
                let state = world.entity(id)?;
                let card = self.pack.cards.get(state.definition.0 as usize)?;
                let object = world.bind_entity(id)?;
                (has_type(card, self.unit) || self.granted_units.contains(&object))
                    .then_some((object, state))
            })
    }

    fn candidates<'a>(
        &'a self,
        world: &'a WorldState,
        base: ZoneId,
        fields: &'a [BattlefieldControl],
        command: MoveCommand,
        rules: &'a impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> impl Iterator<Item = MoveCandidate> + 'a {
        std::iter::once(base)
            .chain(fields.iter().map(|field| field.site))
            .flat_map(move |origin| {
                self.units(world, origin).filter_map(move |(unit, _)| {
                    let candidate = MoveCandidate { origin, unit };
                    let route = MoveRoute { command, candidate };
                    self.pre_move(world, fields, base, route, rules)
                        .map(|_| candidate)
                })
            })
    }

    fn pre_move(
        &self,
        world: &WorldState,
        fields: &[BattlefieldControl],
        base: ZoneId,
        route: MoveRoute,
        rules: &impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Option<UnitMove> {
        let MoveRoute { command, candidate } = route;
        let location = world.locate(candidate.unit.entity)?;
        let state = *world.resolve_entity(candidate.unit)?;
        let card = self.pack.cards.get(state.definition.0 as usize)?;
        let origin_field = fields.iter().find(|field| field.site == candidate.origin);
        if location.zone != candidate.origin
            || location.zone == command.destination
            || (location.zone != base && origin_field.is_none())
            || state.controller != command.actor
            || state.orientation != READY
            || !(has_type(card, self.unit) || self.granted_units.contains(&candidate.unit))
        {
            return None;
        }
        let rule = rules(world, route);
        if rule.forbidden {
            return None;
        }
        let printed = card
            .keyword_mask
            .get(usize::from(self.ganking / 64))
            .is_some_and(|word| word.to_native() & (1 << (self.ganking % 64)) != 0);
        if location.zone != base
            && command.destination != base
            && !(printed || state.keywords.contains(self.ganking) || rule.allow_between_fields)
        {
            return None;
        }
        Some(UnitMove {
            before: LkiSnapshot {
                entity: candidate.unit,
                state,
                location,
                derived: None,
            },
            origin_controller: origin_field.and_then(|field| field.controller),
            destination: command.destination,
        })
    }
}

struct MovePayment<'a> {
    runes: Option<&'a crate::resources::RuneRules>,
    units: &'a [UnitMove],
    command: MoveCommand,
}

impl PlayPolicy for MovePayment<'_> {
    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.runes
            .and_then(|rules| rules.produce(context, actor, ability, source))
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }

    fn timing_allows(&self, _: &WorldState, actor: SeatId, _: EntityRef, timing: u16) -> bool {
        actor == self.command.actor && timing == MAIN
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        _: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        filter == MOVING_UNIT
            && actor == self.command.actor
            && self.units.iter().any(|unit| {
                unit.before.entity == target
                    && world.resolve_entity(target) == Some(&unit.before.state)
                    && world.locate(target.entity) == Some(unit.before.location)
            })
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        if actor != self.command.actor || action != EXHAUST_AND_PLACE {
            return Err(PlayError::UnsupportedPayment(action));
        }
        for &unit in choices {
            context.set_orientation(unit, EXHAUSTED)?;
        }
        for &unit in choices {
            context.move_to_end_with(
                unit,
                self.command.destination,
                IncarnationChange::Preserve,
            )?;
        }
        Ok(())
    }
}
