//! V136's private one-card Predict continuation and deck knowledge.

use std::fmt;

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState, ZoneId,
    ZoneSpec,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, OpaqueHandle},
};
use tcg_ir::vm::{
    ChoiceAnswer, ChoiceKind, ChoiceRequest, HostStep, Origin, OutcomeStatus, ResumePayload,
    TopInspection, TopInspectionDecision, VmError, VmOutcome,
};

use crate::setup::{SeatZone, Zones};

#[cfg(test)]
#[path = "predict/tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum PredictActionKind {
    Keep = 0x240,
    Recycle,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum PredictDecision {
    Keep,
    Recycle,
}

impl PredictDecision {
    const ALL: [Self; 2] = [Self::Keep, Self::Recycle];

    pub const fn answer(self) -> ChoiceAnswer {
        ChoiceAnswer::Mode(self as u32)
    }

    fn spec(self, subject: EntityRef) -> ActionSpec {
        let kind = match self {
            Self::Keep => PredictActionKind::Keep,
            Self::Recycle => PredictActionKind::Recycle,
        };
        ActionSpec {
            kind: kind as u16,
            subject: Some(subject),
            ..ActionSpec::default()
        }
    }

    fn from_mode(answer: &ChoiceAnswer) -> Option<Self> {
        let ChoiceAnswer::Mode(choice) = *answer else {
            return None;
        };
        Self::ALL.get(usize::try_from(choice).ok()?).copied()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredictEventKind {
    Looked,
    Resolved(PredictDecision),
    Recycled,
}

/// A record projected only through the inspecting player's seat.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PredictEvent {
    pub kind: PredictEventKind,
    pub player: SeatId,
    pub deck: ZoneId,
    pub definition: CardDefId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KnownDeckPosition {
    pub handle: OpaqueHandle,
    pub zone: ZoneId,
    pub slot: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Knowledge {
    viewer: SeatId,
    zone: ZoneId,
    object: EntityRef,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Pending {
    origin: Origin,
    inspection: TopInspection,
    actions: [ActionSpec; 2],
}

#[derive(Debug)]
pub enum PredictError {
    WrongDeck,
    WrongPlayer,
    AlreadyPending,
    InvalidChoice,
    StaleChoice,
    OpenSavepoint,
    Vm(VmError),
    World(WorldError),
}

impl fmt::Display for PredictError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongDeck => f.write_str("Predict requires the player's Main Deck"),
            Self::WrongPlayer => f.write_str("Predict belongs to the resolving player"),
            Self::AlreadyPending => f.write_str("a Predict choice already awaits its player"),
            Self::InvalidChoice => {
                f.write_str("select Keep or Recycle on the current Predict choice")
            }
            Self::StaleChoice => f.write_str("the inspected top card changed during Predict"),
            Self::OpenSavepoint => f.write_str("Predict requires committed world state"),
            Self::Vm(error) => error.fmt(f),
            Self::World(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PredictError {}

/// Match-owned state. Its exact references and pending VM payload can be
/// carried through a host checkpoint along with the world and observations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Predict {
    zones: Zones,
    known: Vec<Knowledge>,
    pending: Option<Pending>,
    events: Vec<PredictEvent>,
}

impl Predict {
    pub(crate) fn override_zone_mask(&self) -> u128 {
        self.known
            .iter()
            .fold(0u128, |mask, entry| mask | (1u128 << entry.zone.0))
    }

    pub(crate) fn mark_private_deck_card(
        &mut self,
        viewer: SeatId,
        object: EntityRef,
        zone: ZoneId,
    ) {
        let record = Knowledge {
            viewer,
            zone,
            object,
        };
        if !self.known.contains(&record) {
            self.known.push(record);
        }
    }

    pub(crate) fn mark_public_deck_card(
        &mut self,
        world: &WorldState,
        object: EntityRef,
        zone: ZoneId,
    ) {
        for viewer in (0..world.seat_count()).filter_map(SeatId::new) {
            self.mark_private_deck_card(viewer, object, zone);
        }
    }

    pub const fn new(zones: Zones) -> Self {
        Self {
            zones,
            known: Vec::new(),
            pending: None,
            events: Vec::new(),
        }
    }

    pub fn begin(
        &mut self,
        world: &WorldState,
        origin: Origin,
        player: SeatId,
        zone: ZoneId,
    ) -> Result<HostStep<VmOutcome>, PredictError> {
        if self.pending.is_some() {
            return Err(PredictError::AlreadyPending);
        }
        if world.has_savepoint() {
            return Err(PredictError::OpenSavepoint);
        }
        if origin.actor != player {
            return Err(PredictError::WrongPlayer);
        }
        if self.zones.owned(player, SeatZone::Deck) != Some(zone) {
            return Err(PredictError::WrongDeck);
        }
        let Some(inspection) =
            TopInspection::begin(world, player, zone).map_err(PredictError::Vm)?
        else {
            return Ok(HostStep::Complete(outcome(OutcomeStatus::Fizzled, None)));
        };
        let object = inspection.card();
        let definition = world
            .resolve_entity(object)
            .ok_or(PredictError::StaleChoice)?
            .definition;
        let identity = Knowledge {
            viewer: player,
            zone,
            object,
        };
        if !self.known.contains(&identity) {
            self.known.push(identity);
        }
        self.events.push(PredictEvent {
            kind: PredictEventKind::Looked,
            player,
            deck: zone,
            definition,
        });
        self.pending = Some(Pending {
            origin,
            inspection,
            actions: PredictDecision::ALL.map(|option| option.spec(object)),
        });
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player,
                kind: ChoiceKind::Modes {
                    candidates: PredictDecision::ALL.map(|decision| decision as u32).into(),
                },
            },
            payload: inspection.payload(),
        })
    }

    pub fn resume(
        &mut self,
        world: &mut WorldState,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, PredictError> {
        if world.has_savepoint() {
            return Err(PredictError::OpenSavepoint);
        }
        let pending = self.pending.ok_or(PredictError::InvalidChoice)?;
        let inspection = pending.inspection;
        let decision = PredictDecision::from_mode(answer).ok_or(PredictError::InvalidChoice)?;
        if origin != pending.origin || TopInspection::from_payload(payload) != Some(inspection) {
            return Err(PredictError::InvalidChoice);
        }
        let object = inspection.card();
        let selection = match decision {
            PredictDecision::Keep => Vec::new(),
            PredictDecision::Recycle => vec![object],
        };
        let position = inspection
            .choose(world, &ChoiceAnswer::Entities(selection))
            .map_err(|error| match error {
                VmError::InvalidChoice => PredictError::StaleChoice,
                error => PredictError::Vm(error),
            })?;
        let zone = inspection.zone();
        let definition = world
            .resolve_entity(object)
            .ok_or(PredictError::StaleChoice)?
            .definition;
        let destination = match position {
            TopInspectionDecision::Keep => None,
            TopInspectionDecision::MoveToBottom => {
                let slot = world
                    .members(zone)
                    .and_then(|members| members.len().checked_sub(1))
                    .ok_or(PredictError::StaleChoice)? as u16;
                world
                    .move_entity(
                        object.entity,
                        Location { zone, slot },
                        IncarnationChange::Preserve,
                    )
                    .map_err(PredictError::World)?;
                Some(zone)
            }
        };
        let event = PredictEvent {
            kind: PredictEventKind::Resolved(decision),
            player: inspection.player(),
            deck: zone,
            definition,
        };
        self.events.push(event);
        if decision == PredictDecision::Recycle {
            self.events.push(PredictEvent {
                kind: PredictEventKind::Recycled,
                ..event
            });
        }
        self.pending = None;
        Ok(HostStep::Complete(outcome(
            OutcomeStatus::Applied,
            destination,
        )))
    }

    pub fn pending_player(&self) -> Option<SeatId> {
        self.pending.map(|pending| pending.inspection.player())
    }

    pub fn ballot_for(&self, viewer: SeatId) -> Option<Ballot<'_>> {
        let pending = self
            .pending
            .as_ref()
            .filter(|pending| pending.inspection.player() == viewer)?;
        Some(Ballot {
            active: viewer,
            schema: ChoiceSchema::Option,
            actions: &pending.actions,
        })
    }

    pub fn answer_for(&self, viewer: SeatId, option: u16) -> Result<ChoiceAnswer, PredictError> {
        if self.pending_player() != Some(viewer) {
            return Err(PredictError::InvalidChoice);
        }
        PredictDecision::ALL
            .get(usize::from(option))
            .map(|choice| choice.answer())
            .ok_or(PredictError::InvalidChoice)
    }

    pub fn events_for(&self, viewer: SeatId) -> impl Iterator<Item = &PredictEvent> {
        self.events
            .iter()
            .filter(move |entry| entry.player == viewer)
    }

    pub(crate) fn retain_visible_history(&mut self, viewer: SeatId) {
        self.events.retain(|event| event.player == viewer);
        let known: Vec<_> = self
            .known
            .iter()
            .filter(|record| record.viewer == viewer)
            .map(|record| (record.zone, record.object))
            .collect();
        self.known
            .retain(|record| known.contains(&(record.zone, record.object)));
    }

    /// An observation override reveals faces only. Core still withholds slots
    /// of partially visible zones, so use known_positions for those slots.
    pub fn visibility(
        &self,
        viewer: SeatId,
        object: EntityRef,
        location: Location,
        _: ZoneSpec,
    ) -> Option<bool> {
        self.knows(viewer, object, location.zone).then_some(true)
    }

    /// Join a private known position to its seat-local handle after rebuild.
    /// Positions for other cards in the zone remain concealed.
    pub fn known_positions(
        &self,
        world: &WorldState,
        observer: &ObservationCache,
    ) -> Vec<KnownDeckPosition> {
        let view = observer.observe_view();
        let mut positions = view
            .cards
            .iter()
            .filter_map(|card| {
                let object = observer.resolve_handle(world, card.handle)?;
                let location = world.locate(object.entity)?;
                self.knows(view.viewer, object, location.zone)
                    .then_some(KnownDeckPosition {
                        handle: card.handle,
                        zone: location.zone,
                        slot: location.slot,
                    })
            })
            .collect::<Vec<_>>();
        positions.sort_unstable_by_key(|card| (card.zone, card.slot));
        positions
    }

    /// Private reordering invalidates old positions only for the inspected cards.
    pub(crate) fn forget_cards(&mut self, zone: ZoneId, objects: &[EntityRef]) {
        self.known
            .retain(|r| r.zone != zone || !objects.contains(&r.object));
    }

    /// Call after a private permutation such as a shuffle. Shuffling may
    /// retain the same physical card at the top and still breaks knowledge.
    pub fn forget_zone(&mut self, zone: ZoneId) {
        self.known.retain(|record| record.zone != zone);
        if self
            .pending
            .is_some_and(|pending| pending.inspection.zone() == zone)
        {
            self.pending = None;
        }
    }

    /// Drop inaccessible records after a draw or move to another zone.
    pub fn retain_live(&mut self, world: &WorldState) {
        self.known.retain(|record| {
            world.resolve_entity(record.object).is_some()
                && world
                    .locate(record.object.entity)
                    .is_some_and(|location| location.zone == record.zone)
        });
    }

    fn knows(&self, viewer: SeatId, object: EntityRef, zone: ZoneId) -> bool {
        self.known.contains(&Knowledge {
            viewer,
            object,
            zone,
        })
    }
}

fn outcome(status: OutcomeStatus, destination: Option<ZoneId>) -> VmOutcome {
    VmOutcome {
        status,
        actual_count: i32::from(destination.is_some()),
        excess: 0,
        destination,
        lki: None,
    }
}
