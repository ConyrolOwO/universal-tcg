//! Public resolution snapshots and seat-local viewing permissions.

use std::fmt;

use tcg_core::{
    CardDefId, EntityRef, Location, SeatId, SeatMask, WorldState, ZoneId, ZoneSpec,
    observation::ObservationCache,
};
use tcg_ir::vm::{Audience, VmIntent};

use crate::{
    hidden::{HiddenCards, ObservedHiddenCard},
    priority::{ChainId, Window},
    setup::{SeatZone, Zones},
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HandRevealed {
    pub item: ChainId,
    pub player: SeatId,
    pub audience: SeatMask,
    /// Sorted without retaining physical Hand order or identities.
    pub cards: Vec<CardDefId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HandRevealEnded {
    pub item: ChainId,
    pub player: SeatId,
    pub audience: SeatMask,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FacedownViewingGranted {
    pub viewer: SeatId,
    pub player: SeatId,
    pub turn: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InformationChange {
    HandRevealed(HandRevealed),
    FacedownViewingGranted(FacedownViewingGranted),
    AlreadyGranted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InformationError {
    UnsupportedIntent,
    WrongWindow,
    InvalidSeat,
    InvalidZone,
    AlreadyRevealed,
    UncommittedWorld,
}

impl fmt::Display for InformationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedIntent => f.write_str("unsupported information effect"),
            Self::WrongWindow => {
                f.write_str("information effect requires its resolving Chain item")
            }
            Self::InvalidSeat => f.write_str("information effect names an unavailable seat"),
            Self::InvalidZone => f.write_str("information effect names an unsupported zone"),
            Self::AlreadyRevealed => f.write_str("this item has already revealed a Hand"),
            Self::UncommittedWorld => {
                f.write_str("information effect requires committed world state")
            }
        }
    }
}

impl std::error::Error for InformationError {}

#[derive(Clone, Debug)]
struct HandSnapshot {
    window: HandRevealEnded,
    zone: ZoneId,
    members: Vec<EntityRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FacedownPermission {
    grant: FacedownViewingGranted,
    zone_kind: u8,
}

#[derive(Clone, Default)]
pub struct InformationScopes {
    hands: Vec<HandSnapshot>,
    facedown: Vec<FacedownPermission>,
    public_hand_cards: Vec<(EntityRef, ZoneId)>,
}

impl InformationScopes {
    #[inline]
    pub(crate) fn has_departures_to_prune(&self) -> bool {
        !self.public_hand_cards.is_empty() || !self.hands.is_empty()
    }

    pub(crate) fn remember_public_hand_card(&mut self, card: EntityRef, hand: ZoneId) {
        if !self.public_hand_cards.contains(&(card, hand)) {
            self.public_hand_cards.push((card, hand));
        }
    }

    pub(crate) fn revealed_hand_contains(
        &self,
        item: ChainId,
        player: SeatId,
        viewer: SeatId,
        object: EntityRef,
    ) -> bool {
        self.revealed_hand(item, player, viewer)
            .is_some_and(|cards| cards.contains(&object))
    }

    pub(crate) fn revealed_hand(
        &self,
        item: ChainId,
        player: SeatId,
        viewer: SeatId,
    ) -> Option<&[EntityRef]> {
        self.hands
            .iter()
            .find(|reveal| {
                reveal.window.item == item
                    && reveal.window.player == player
                    && reveal.window.audience.contains(viewer)
            })
            .map(|reveal| reveal.members.as_slice())
    }

    pub(crate) fn publicly_revealed_hand(
        &self,
        world: &WorldState,
        item: ChainId,
        player: SeatId,
    ) -> Option<&[EntityRef]> {
        let everyone = seat_mask(world, &Audience::All).ok()?;
        self.hands
            .iter()
            .find(|reveal| {
                reveal.window.item == item
                    && reveal.window.player == player
                    && reveal.window.audience == everyone
            })
            .map(|reveal| reveal.members.as_slice())
    }

    /// Apply only information intents of the trusted, currently resolving item.
    /// The returned receipt is suitable for the event log under its audience.
    pub fn apply(
        &mut self,
        world: &WorldState,
        zones: Zones,
        window: Window,
        turn: u32,
        intent: &VmIntent,
    ) -> Result<InformationChange, InformationError> {
        let Window::Resolving(item) = window else {
            return Err(InformationError::WrongWindow);
        };
        if world.has_savepoint() {
            return Err(InformationError::UncommittedWorld);
        }
        match intent {
            VmIntent::RevealZoneForResolution { zone, audience } => {
                let player = world
                    .zone(*zone)
                    .and_then(|spec| spec.owner)
                    .filter(|&owner| zones.owned(owner, SeatZone::Hand) == Some(*zone))
                    .ok_or(InformationError::InvalidZone)?;
                let audience = seat_mask(world, audience)?;
                let window = HandRevealEnded {
                    item,
                    player,
                    audience,
                };
                let existing = self.hands.iter_mut().find(|s| s.window.item == item);
                if let Some(previous) = &existing
                    && (previous.window != window || previous.zone != *zone)
                {
                    return Err(InformationError::AlreadyRevealed);
                }
                let mut members = Vec::new();
                let mut cards = Vec::new();
                for &entity in world.members(*zone).ok_or(InformationError::InvalidZone)? {
                    let reference = world
                        .bind_entity(entity)
                        .ok_or(InformationError::InvalidZone)?;
                    let state = world
                        .resolve_entity(reference)
                        .ok_or(InformationError::InvalidZone)?;
                    members.push(reference);
                    cards.push(state.definition);
                }
                cards.sort_unstable_by_key(|definition| definition.0);
                // CR 820.3, 425.3.a. A repeated instruction reveals the current
                // occupants again. One visibility scope still ends at cleanup.
                if let Some(previous) = existing {
                    previous.members = members;
                } else {
                    self.hands.push(HandSnapshot {
                        window,
                        zone: *zone,
                        members,
                    });
                }
                Ok(InformationChange::HandRevealed(HandRevealed {
                    item,
                    player,
                    audience,
                    cards,
                }))
            }
            VmIntent::GrantControlledZoneVisibilityUntilTurnEnd {
                zone_kind,
                controller,
                viewer,
            } => {
                if viewer == controller
                    || [viewer, controller]
                        .iter()
                        .any(|seat| seat.index() >= world.seat_count())
                {
                    return Err(InformationError::InvalidSeat);
                }
                let zone_kind =
                    u8::try_from(*zone_kind).map_err(|_| InformationError::InvalidZone)?;
                if !zones
                    .concealed
                    .iter()
                    .all(|&zone| world.zone(zone).is_some_and(|spec| spec.kind == zone_kind))
                {
                    return Err(InformationError::InvalidZone);
                }
                let grant = FacedownViewingGranted {
                    viewer: *viewer,
                    player: *controller,
                    turn,
                };
                let permission = FacedownPermission { grant, zone_kind };
                if self.facedown.contains(&permission) {
                    return Ok(InformationChange::AlreadyGranted);
                }
                self.facedown.push(permission);
                Ok(InformationChange::FacedownViewingGranted(grant))
            }
            _ => Err(InformationError::UnsupportedIntent),
        }
    }

    /// Close immediately during cleanup, before priority or trigger placement.
    pub fn close_hand_reveals(
        &mut self,
        window: Window,
    ) -> Result<Vec<HandRevealEnded>, InformationError> {
        let Window::CleaningUp(item) = window else {
            return Err(InformationError::WrongWindow);
        };
        let mut ended = Vec::new();
        self.hands.retain(|snapshot| {
            if snapshot.window.item == item {
                ended.push(snapshot.window);
                return false;
            }
            true
        });
        Ok(ended)
    }

    pub fn expire_turn(&mut self, current_turn: u32) -> bool {
        let previous = self.facedown.len();
        self.facedown
            .retain(|permit| permit.grant.turn == current_turn);
        self.facedown.len() != previous
    }

    pub fn end_match(&mut self) -> bool {
        let active = !(self.hands.is_empty()
            && self.facedown.is_empty()
            && self.public_hand_cards.is_empty());
        self.hands.clear();
        self.facedown.clear();
        self.public_hand_cards.clear();
        active
    }

    /// Watch only the original physical Hand occupants. Call after committed
    /// movements to revoke any departed object even if a move preserves identity.
    pub fn prune_departures(&mut self, world: &WorldState) {
        if world.has_savepoint() {
            return;
        }
        self.public_hand_cards.retain(|&(card, zone)| {
            world.resolve_entity(card).is_some()
                && world
                    .locate(card.entity)
                    .is_some_and(|location| location.zone == zone)
        });
        for snapshot in &mut self.hands {
            snapshot.members.retain(|&entity| {
                world.resolve_entity(entity).is_some()
                    && world
                        .locate(entity.entity)
                        .is_some_and(|location| location.zone == snapshot.zone)
            });
        }
    }

    pub fn view<'a, 'p>(
        &'a self,
        world: &'a WorldState,
        hidden: &'a HiddenCards<'p>,
        window: Window,
        turn: u32,
    ) -> InformationView<'a, 'p> {
        InformationView {
            scopes: self,
            world,
            hidden,
            window,
            turn,
            disclosed_facedown: None,
        }
    }
}

pub struct InformationView<'a, 'p> {
    scopes: &'a InformationScopes,
    world: &'a WorldState,
    hidden: &'a HiddenCards<'p>,
    window: Window,
    turn: u32,
    disclosed_facedown: Option<EntityRef>,
}

impl InformationView<'_, '_> {
    pub(crate) fn override_zone_mask(&self) -> u128 {
        let mut mask = self.hidden.override_zone_mask();
        for &(_, zone) in &self.scopes.public_hand_cards {
            mask |= 1u128 << zone.0;
        }
        for snapshot in &self.scopes.hands {
            mask |= 1u128 << snapshot.zone.0;
        }
        mask
    }

    pub(crate) fn with_disclosed_facedown(mut self, source: Option<EntityRef>) -> Self {
        self.disclosed_facedown = source;
        self
    }
    pub fn observed_facedown<'a>(
        &'a self,
        observer: &'a ObservationCache,
    ) -> impl Iterator<Item = ObservedHiddenCard> + 'a {
        self.hidden.observed_with_faces(
            self.world,
            observer,
            move |viewer, entity, location, zone| {
                self.permitted_facedown(viewer, entity, location, zone)
            },
        )
    }

    /// Reuse this callback for the observer and any information-set sample.
    pub fn visibility(
        &self,
        viewer: SeatId,
        entity: EntityRef,
        location: Location,
        zone: ZoneSpec,
    ) -> Option<bool> {
        if let Some(owner_visible) = self.hidden.visibility(viewer, entity, location, zone) {
            return Some(owner_visible || self.permitted_facedown(viewer, entity, location, zone));
        }
        if self
            .scopes
            .public_hand_cards
            .contains(&(entity, location.zone))
        {
            return Some(true);
        }
        self.scopes
            .hands
            .iter()
            .any(|snapshot| {
                self.window == Window::Resolving(snapshot.window.item)
                    && location.zone == snapshot.zone
                    && snapshot.window.audience.contains(viewer)
                    && snapshot.members.contains(&entity)
            })
            .then_some(true)
    }

    fn permitted_facedown(
        &self,
        viewer: SeatId,
        entity: EntityRef,
        location: Location,
        zone: ZoneSpec,
    ) -> bool {
        if self.disclosed_facedown == Some(entity) {
            return self.world.resolve_entity(entity).is_some();
        }
        self.window != Window::Ended
            && self.world.resolve_entity(entity).is_some_and(|state| {
                self.hidden
                    .visibility(state.controller, entity, location, zone)
                    == Some(true)
                    && self.scopes.facedown.contains(&FacedownPermission {
                        grant: FacedownViewingGranted {
                            viewer,
                            player: state.controller,
                            turn: self.turn,
                        },
                        zone_kind: zone.kind,
                    })
            })
    }
}

fn seat_mask(world: &WorldState, audience: &Audience) -> Result<SeatMask, InformationError> {
    match audience {
        Audience::All => Ok(SeatMask::from_bits(
            ((1u16 << world.seat_count()) - 1) as u8,
        )),
        Audience::Players(players) => players.iter().try_fold(SeatMask::EMPTY, |mask, &seat| {
            (seat.index() < world.seat_count())
                .then(|| mask.union(SeatMask::one(seat)))
                .ok_or(InformationError::InvalidSeat)
        }),
    }
}

#[cfg(test)]
mod tests;
