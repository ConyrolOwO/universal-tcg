//! Fixed token plays create physical Chain objects before their producer finishes.

use std::{collections::VecDeque, fmt};

use tcg_core::{EntityState, KeywordBitset};
use tcg_ir::vm::VmTokenDestination;

use super::*;
use crate::{board_view::printed_list, deployment::DeploymentKind, setup::READY, turn::EXHAUSTED};

#[cfg(test)]
#[path = "token_play_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TokenPlayError {
    MissingSymbol(&'static str),
    DestinationChoice,
    InvalidDestination(ZoneId),
    InvalidTemplate(CardDefId),
    InvalidProducer,
    StaleToken(EntityRef),
    ChainCapacity,
    World(WorldError),
}

impl fmt::Display for TokenPlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing token play symbol {name}"),
            Self::DestinationChoice => f.write_str("token destination requires a seat choice"),
            Self::InvalidDestination(zone) => write!(f, "invalid fixed token destination {zone:?}"),
            Self::InvalidTemplate(card) => write!(f, "invalid token template {card:?}"),
            Self::InvalidProducer => f.write_str("token producer is not the resolving Chain item"),
            Self::StaleToken(source) => {
                write!(f, "pending token is no longer on the Chain {source:?}")
            }
            Self::ChainCapacity => f.write_str("token placement exceeds the zone capacity"),
            Self::World(error) => error.fmt(f),
        }
    }
}

impl Error for TokenPlayError {}

impl From<WorldError> for TokenPlayError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}

#[derive(Clone, Copy)]
pub(super) struct TokenRequest {
    pub actor: SeatId,
    pub definition: CardDefId,
    pub destination: ZoneId,
    count: u16,
    ready: bool,
    requires_unit: bool,
}

impl TokenRequest {
    pub(super) fn from_intent(
        intent: &VmIntent,
        locked_zone: Option<ZoneId>,
    ) -> std::result::Result<Self, TokenPlayError> {
        let (actor, definition, count, destination, ready, requires_unit) = match *intent {
            VmIntent::PlayUnitTokens {
                player,
                token_card,
                count,
                destination,
                ready,
            } => {
                let VmTokenDestination::Fixed(destination) =
                    destination.with_locked_zone(locked_zone)
                else {
                    return Err(TokenPlayError::DestinationChoice);
                };
                (player, token_card, count, destination, ready, true)
            }
            VmIntent::QueueTokenPlays {
                player,
                token_card,
                count,
                destination,
                ready,
            } => (player, token_card, count, destination, ready, false),
            _ => return Err(TokenPlayError::InvalidProducer),
        };
        Ok(Self {
            actor,
            definition,
            destination,
            count,
            ready,
            requires_unit,
        })
    }
}

/// A token is not a card response target and never opens a priority window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QueuedTokenPlay {
    pub actor: SeatId,
    pub definition: CardDefId,
    pub object: EntityRef,
    pub destination: ZoneId,
    producer: ChainId,
    requested_ready: bool,
    kind: DeploymentKind,
}

impl QueuedTokenPlay {
    pub const fn producer(&self) -> ChainId {
        self.producer
    }

    /// Preserve the physical allocation and rebind its board incarnation.
    pub(super) fn enter(
        self,
        world: &mut WorldState,
        zones: Zones,
        additional_ready: bool,
    ) -> std::result::Result<EnteredToken, TokenPlayError> {
        let chain = zones
            .owned(self.actor, SeatZone::Chain)
            .ok_or(TokenPlayError::StaleToken(self.object))?;
        let live = world.resolve_entity(self.object).is_some_and(|state| {
            state.definition == self.definition
                && state.owner == self.actor
                && state.controller == self.actor
        }) && world
            .locate(self.object.entity)
            .is_some_and(|location| location.zone == chain);
        if !live {
            return Err(TokenPlayError::StaleToken(self.object));
        }
        let orientation = if self.requested_ready || additional_ready {
            READY
        } else {
            EXHAUSTED
        };
        let destination = self.destination;
        let slot = world
            .members(destination)
            .ok_or(WorldError::NoZone(destination))?
            .len();
        let slot = u16::try_from(slot).map_err(|_| TokenPlayError::ChainCapacity)?;
        let mark = world.begin()?;
        let result = world
            .set_orientation(self.object.entity, orientation)
            .and_then(|()| {
                world.move_entity(
                    self.object.entity,
                    Location {
                        zone: destination,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
            });
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        let object = world
            .bind_entity(self.object.entity)
            .expect("token entry retained the physical allocation");
        Ok(EnteredToken {
            entry: EnteredDeployment {
                object,
                actor: self.actor,
                definition: self.definition,
                kind: self.kind,
                from: chain,
                destination,
                orientation,
            },
        })
    }
}

pub(super) struct EnteredToken {
    pub entry: EnteredDeployment,
}

impl EnteredToken {
    pub(super) fn completed_play(&self) -> CompletedPlay<'static> {
        CompletedPlay {
            actor: self.entry.actor,
            object: self.entry.object,
            definition: self.entry.definition,
            kind: CompletedPlayKind::Token,
        }
    }

    #[cfg(test)]
    pub(super) fn contested_field(
        &self,
        fields: &[BattlefieldControl; 2],
        showdown: Option<ZoneId>,
    ) -> Option<ZoneId> {
        let destination = self.entry.destination;
        if self.entry.kind != DeploymentKind::Unit || showdown == Some(destination) {
            return None;
        }
        fields
            .iter()
            .find(|field| field.site == destination && field.controller != Some(self.entry.actor))
            .map(|field| field.site)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct TokenPlays {
    pending: VecDeque<QueuedTokenPlay>,
}

impl TokenPlays {
    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The signed fixed destination may be hostile or uncontrolled. Inhibition
    /// of unit plays is a separate live rule and suppresses creation altogether.
    pub(super) fn enqueue(
        &mut self,
        pack: &ArchivedGamePack,
        world: &mut WorldState,
        zones: Zones,
        producer: ChainId,
        request: TokenRequest,
        unit_play_restricted: bool,
    ) -> std::result::Result<VmOutcome, TokenPlayError> {
        let actor = request.actor;
        let destination = request.destination;
        if zones.owned(actor, SeatZone::Base) != Some(destination)
            && !zones.fields.contains(&destination)
        {
            return Err(TokenPlayError::InvalidDestination(destination));
        }
        let chain = zones
            .owned(actor, SeatZone::Chain)
            .ok_or(TokenPlayError::InvalidDestination(destination))?;
        let (kind, keywords) = template(pack, request)?;
        if request.count == 0
            || (kind == DeploymentKind::Unit
                && zones.fields.contains(&destination)
                && unit_play_restricted)
        {
            return Ok(applied(0, Some(destination)));
        }
        let occupied = world.members(chain).ok_or(WorldError::NoZone(chain))?.len();
        let end = occupied
            .checked_add(usize::from(request.count))
            .filter(|&end| end <= usize::from(u16::MAX) + 1)
            .ok_or(TokenPlayError::ChainCapacity)?;
        let savepoint = world.begin()?;
        let mut new = Vec::with_capacity(usize::from(request.count));
        for slot in occupied..end {
            let token = world.add_entity(
                EntityState {
                    definition: request.definition,
                    owner: actor,
                    controller: actor,
                    orientation: EXHAUSTED,
                    keywords,
                    ..EntityState::default()
                },
                Location {
                    zone: chain,
                    slot: slot as u16,
                },
            );
            let physical = match token {
                Ok(entity) => entity,
                Err(error) => {
                    world.rollback(savepoint)?;
                    return Err(error.into());
                }
            };
            let object = world
                .bind_entity(physical)
                .expect("new token exists in its Chain");
            new.push(QueuedTokenPlay {
                actor,
                definition: request.definition,
                object,
                destination,
                producer,
                requested_ready: request.ready,
                kind,
            });
        }
        world.commit(savepoint)?;
        self.pending.extend(new);
        Ok(applied(i32::from(request.count), Some(destination)))
    }

    /// Leave the next object queued if priority cannot admit the token.
    pub(super) fn promote<T, E>(
        &mut self,
        promote: impl FnOnce(QueuedTokenPlay) -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E> {
        let Some(&next) = self.pending.front() else {
            return Ok(None);
        };
        let admitted = promote(next)?;
        self.pending.pop_front();
        Ok(Some(admitted))
    }
}

fn template(
    pack: &ArchivedGamePack,
    request: TokenRequest,
) -> std::result::Result<(DeploymentKind, KeywordBitset), TokenPlayError> {
    let invalid = TokenPlayError::InvalidTemplate(request.definition);
    let card = pack
        .cards
        .get(request.definition.0 as usize)
        .ok_or(invalid)?;
    if printed_list(pack, card, "super_types").is_none_or(|types| {
        !types
            .iter()
            .any(|label| label.eq_ignore_ascii_case("token"))
    }) {
        return Err(invalid);
    }
    let has_type = |kind| {
        pack_symbol(pack, "card_type", kind)
            .ok_or(TokenPlayError::MissingSymbol(kind))
            .map(|symbol| crate::has_type(card, symbol))
    };
    let kind = match (has_type("unit")?, has_type("gear")?) {
        (true, false) => DeploymentKind::Unit,
        (false, true) if !request.requires_unit => DeploymentKind::Gear,
        _ => return Err(invalid),
    };
    let keywords = KeywordBitset::from_words(std::array::from_fn(|word| {
        card.keyword_mask
            .get(word)
            .map_or(0, |word| word.to_native())
    }));
    Ok((kind, keywords))
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn validate_fixed_token_route(&self, request: TokenRequest) -> Result<()> {
        let (kind, _) = template(self.pack, request)?;
        self.check_token_contest(request.actor, request.destination, kind)
    }

    fn check_token_contest(&self, actor: SeatId, site: ZoneId, kind: DeploymentKind) -> Result<()> {
        if kind == DeploymentKind::Unit
            && self
                .fields
                .iter()
                .any(|field| field.site == site && field.controller != Some(actor))
            && self
                .turn
                .priority()
                .showdown()
                .is_none_or(|showdown| showdown.battlefield != site)
        {
            return Err(VmError::HostFailure(
                "token placement requires a new battlefield contest".into(),
            )
            .into());
        }
        Ok(())
    }

    pub(super) fn resolve_fixed_token_entry(
        &mut self,
        id: ChainId,
        token: QueuedTokenPlay,
    ) -> Result<ChainProgress> {
        self.check_token_contest(token.actor, token.destination, token.kind)?;
        let zones = self.zones();
        self.turn.priority_mut().begin_resolution(id)?;
        let entered = token.enter(&mut self.entry.world, zones, false)?;
        let entry = entered.entry;
        let play = entered.completed_play();
        let actor = play.actor;
        let sources = self
            .deployment
            .local_play_costs()
            .matching_first_play_sources(
                &self.view(),
                PlayCostDestination {
                    actor,
                    active: self.turn.active(),
                    object: play.object,
                    destination: entry.destination,
                },
            )
            .map_err(DeploymentError::from)?;
        for source in sources {
            self.turn.history_mut().record_permanent_at(actor, source)?;
        }
        self.turn.history_mut().record_play(
            self.pack,
            &self.entry.world,
            &play,
            Some(entry.destination),
        )?;
        self.turn.priority_mut().finish_resolution(id)?;
        self.observe_showdown_move(entry.from, entry.destination)?;
        self.capture_completed_board_play(play, entry, None)?;
        Ok(ChainProgress::CleaningUp {
            id,
            entered: Some(entry),
        })
    }

    /// Queue physical children without changing the current producer's priority.
    pub(super) fn emit_fixed_token_play(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
        locked_zone: Option<ZoneId>,
        unit_play_restricted: bool,
    ) -> Result<VmOutcome> {
        let Window::Resolving(producer) = self.turn.priority().window() else {
            return Err(TokenPlayError::InvalidProducer.into());
        };
        if origin.chain_item != Some(producer.get()) {
            return Err(TokenPlayError::InvalidProducer.into());
        }
        Ok(self.token_plays.enqueue(
            self.pack,
            &mut self.entry.world,
            self.entry.zones,
            producer,
            TokenRequest::from_intent(intent, locked_zone)?,
            unit_play_restricted,
        )?)
    }

    pub(super) fn promote_token_after_cleanup(&mut self, id: ChainId) -> Result<Option<Window>> {
        let priority = self.turn.priority_mut();
        let admitted = self.token_plays.promote(|token| {
            priority.resolve_queued_after_cleanup(id, token.actor, Item::Token(token))
        })?;
        Ok(admitted.map(Window::ReadyToResolve))
    }
}
