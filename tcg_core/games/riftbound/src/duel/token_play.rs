//! Token plays stage physical Chain objects before their producer finishes.

use std::{collections::VecDeque, fmt};

use tcg_core::{EntityState, KeywordBitset, observation::ActionSpec, play::CostBundle};
use tcg_ir::vm::VmTokenDestination;

use super::*;
use crate::{
    board_view::printed_list,
    deployment::{DeploymentAcceleration, DeploymentKind},
    setup::READY,
    turn::EXHAUSTED,
};

#[cfg(test)]
#[path = "tests/features/token_play_tests.rs"]
mod tests;

const TOKEN_DESTINATION_ACTION: u16 = 261;
pub(super) const TOKEN_DUPLICATE: u16 = 1 << 13;
pub(super) const TOKEN_REPLACEMENT: u16 = 1 << 14;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum TokenPlayError {
    MissingSymbol(&'static str),
    DestinationChoice,
    InvalidDestination(ZoneId),
    InvalidTemplate(CardDefId),
    InvalidProducer,
    WrongDestinationSeat,
    StaleDestinationChoice,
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
            Self::WrongDestinationSeat => f.write_str("token destination belongs to another seat"),
            Self::StaleDestinationChoice => f.write_str("stale token destination choice"),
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
    batch: TokenBatch,
    destination: ZoneId,
}

#[derive(Clone, Copy)]
struct TokenBatch {
    actor: SeatId,
    definition: CardDefId,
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
            batch: TokenBatch {
                actor,
                definition,
                count,
                ready,
                requires_unit,
            },
            destination,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct TokenChoiceRequest(TokenBatch);

pub(super) const BATTLEFIELD_GEAR_OPERATION: &str = "choose_battlefield_gear_token";

impl TokenChoiceRequest {
    pub(super) fn from_intent(intent: &VmIntent, locked_zone: Option<ZoneId>) -> Option<Self> {
        let VmIntent::PlayUnitTokens {
            player,
            token_card,
            count,
            destination,
            ready,
        } = *intent
        else {
            return None;
        };
        matches!(
            destination.with_locked_zone(locked_zone),
            VmTokenDestination::ChooseLegal
        )
        .then_some(Self(TokenBatch {
            actor: player,
            definition: token_card,
            count,
            ready,
            requires_unit: true,
        }))
    }

    fn battlefield_gear(actor: SeatId, definition: CardDefId, count: u16) -> Self {
        Self(TokenBatch {
            actor,
            definition,
            count,
            ready: true,
            requires_unit: false,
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
        if !is_chain_token(world, self.object, self.definition, self.actor, chain) {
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
        fields: &[BattlefieldControl],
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
    pending: VecDeque<PendingToken>,
}

pub(super) struct TokenPlacementContext<'a> {
    pub world: &'a WorldState,
    pub zones: Zones,
    pub fields: &'a [BattlefieldControl],
    pub additional_fields: &'a [ZoneId],
    pub window: Window,
    pub accelerations: &'a [(DeploymentAcceleration, CostBundle)],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenDestinationResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct TokenDestinationBallot {
    request: NonZeroU32,
    window: Window,
    token: PendingToken,
    destinations: Vec<ZoneId>,
    actions: Vec<ActionSpec>,
}

impl TokenDestinationBallot {
    pub(super) const fn producer(&self) -> ChainId {
        self.token.producer
    }

    pub(super) const fn token(&self) -> EntityRef {
        self.token.object
    }

    pub(super) const fn actor(&self) -> SeatId {
        self.token.actor
    }

    pub(super) const fn request(&self) -> NonZeroU32 {
        self.request
    }

    const fn window(&self) -> Window {
        self.window
    }

    pub(super) fn options_for(&self, seat: SeatId) -> &[ZoneId] {
        if seat == self.actor() {
            &self.destinations
        } else {
            &[]
        }
    }

    pub(super) fn projection(&self) -> ProjectionBallot<'_> {
        ProjectionBallot {
            active: self.actor(),
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PendingToken {
    replacement: Option<CardDefId>,
    duplicator: Option<EntityRef>,
    actor: SeatId,
    definition: CardDefId,
    object: EntityRef,
    destination: Option<ZoneId>,
    // A zone-kind Gear request elects one field for its entire batch.
    placement_count: u16,
    producer: ChainId,
    requested_ready: bool,
    kind: DeploymentKind,
}

impl PendingToken {
    fn placed(self) -> Option<QueuedTokenPlay> {
        Some(QueuedTokenPlay {
            actor: self.actor,
            definition: self.definition,
            object: self.object,
            destination: self.destination?,
            producer: self.producer,
            requested_ready: self.requested_ready,
            kind: self.kind,
        })
    }
}

fn is_chain_token(
    world: &WorldState,
    object: EntityRef,
    definition: CardDefId,
    actor: SeatId,
    chain: ZoneId,
) -> bool {
    world.resolve_entity(object).is_some_and(|state| {
        state.definition == definition && state.owner == actor && state.controller == actor
    }) && world
        .locate(object.entity)
        .is_some_and(|location| location.zone == chain)
}

impl TokenPlays {
    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    fn has_unplaced_front(&self) -> bool {
        self.pending
            .front()
            .is_some_and(|token| token.destination.is_none())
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
        let actor = request.batch.actor;
        let destination = request.destination;
        if zones.owned(actor, SeatZone::Base) != Some(destination)
            && !zones.is_battlefield(world, destination)
        {
            return Err(TokenPlayError::InvalidDestination(destination));
        }
        let (kind, keywords) = template(pack, request.batch)?;
        if kind == DeploymentKind::Unit
            && zones.is_battlefield(world, destination)
            && unit_play_restricted
        {
            return Ok(applied(0, Some(destination)));
        }
        self.create(
            world,
            zones,
            producer,
            request.batch,
            Some(destination),
            (kind, keywords),
        )
    }

    pub(super) fn enqueue_choose_legal(
        &mut self,
        pack: &ArchivedGamePack,
        world: &mut WorldState,
        zones: Zones,
        producer: ChainId,
        request: TokenChoiceRequest,
    ) -> std::result::Result<VmOutcome, TokenPlayError> {
        self.create(
            world,
            zones,
            producer,
            request.0,
            None,
            template(pack, request.0)?,
        )
    }

    /// Bind the sole legal destination directly; otherwise wait for its controller.
    pub(super) fn prepare_destination(
        &mut self,
        context: TokenPlacementContext<'_>,
        request: NonZeroU32,
        permits_field: impl FnMut(SeatId, ZoneId) -> bool,
    ) -> std::result::Result<Option<TokenDestinationBallot>, TokenPlayError> {
        let Some(ballot) = self.destination_ballot(&context, request, permits_field)? else {
            return Ok(None);
        };
        if let [destination] = ballot.destinations.as_slice() {
            self.bind_destination(Some(*destination));
            return Ok(None);
        }
        Ok(Some(ballot))
    }

    // Keep the original decline rows in board order. Additional rows use the
    // same acceleration flags as a normal unit deployment.
    fn destination_ballot(
        &self,
        context: &TokenPlacementContext<'_>,
        request: NonZeroU32,
        permits_field: impl FnMut(SeatId, ZoneId) -> bool,
    ) -> std::result::Result<Option<TokenDestinationBallot>, TokenPlayError> {
        let Some((token, zones)) = self.available_destinations(context, permits_field)? else {
            return Ok(None);
        };
        let mut actions = Vec::new();
        let mut destinations = Vec::new();
        for acceleration in std::iter::once(DeploymentAcceleration::Declined)
            .chain(context.accelerations.iter().map(|&(mode, _)| mode))
        {
            for &destination in &zones {
                destinations.push(destination);
                actions.push(ActionSpec {
                    kind: TOKEN_DESTINATION_ACTION,
                    subject: Some(token.object),
                    aux: u16::from(destination.0),
                    flags: acceleration as u16,
                    ..ActionSpec::default()
                });
            }
        }
        // The same locations and acceleration elections remain available.
        // The replacement affects just this child, before chain admission.
        let base_len = actions.len();
        if token.replacement.is_some() {
            destinations.extend_from_within(..base_len);
            actions.extend_from_within(..base_len);
            for action in &mut actions[base_len..base_len * 2] {
                action.flags |= TOKEN_REPLACEMENT;
            }
        }
        if token.duplicator.is_some() {
            let current_len = actions.len();
            destinations.extend_from_within(..current_len);
            actions.extend_from_within(..current_len);
            for action in &mut actions[current_len..] {
                action.flags |= TOKEN_DUPLICATE;
            }
        }
        Ok(Some(TokenDestinationBallot {
            token,
            destinations,
            actions,
            request,
            window: context.window,
        }))
    }

    pub(super) fn choose_destination(
        &mut self,
        context: TokenPlacementContext<'_>,
        ballot: &TokenDestinationBallot,
        cache: &ObservationCache,
        response: TokenDestinationResponse,
        permits_field: impl FnMut(SeatId, ZoneId) -> bool,
    ) -> std::result::Result<Option<CostBundle>, TokenPlayError> {
        let view = cache.observe_view();
        if view.viewer != ballot.actor() {
            return Err(TokenPlayError::WrongDestinationSeat);
        }
        let stale = TokenPlayError::StaleDestinationChoice;
        if response.request != ballot.request() || ballot.window != context.window {
            return Err(stale);
        }
        let current = self
            .destination_ballot(&context, response.request, permits_field)?
            .ok_or(stale)?;
        if current != *ballot {
            return Err(stale);
        }
        let index = usize::from(response.option);
        let destination = ballot.destinations.get(index).copied().ok_or(stale)?;
        let flags = ballot.actions[index].flags;
        let candidate = view
            .candidates
            .filter(|choices| {
                view.choice_schema == Some(ChoiceSchema::Option)
                    && choices.len() == ballot.destinations.len()
            })
            .and_then(|choices| choices.get(index))
            .filter(|candidate| {
                candidate.kind == TOKEN_DESTINATION_ACTION
                    && candidate.target.is_none()
                    && candidate.aux == u16::from(destination.0)
                    && candidate.flags == flags
                    && candidate.cost_ref == 0
            })
            .and_then(|candidate| cache.resolve_handle(context.world, candidate.subject?))
            .ok_or(stale)?;
        if candidate != ballot.token.object {
            return Err(stale);
        }
        let payment = context
            .accelerations
            .iter()
            .find(|(mode, _)| *mode as u16 == flags & !(TOKEN_REPLACEMENT | TOKEN_DUPLICATE))
            .map(|(_, cost)| cost.clone());
        self.bind_destination(Some(destination));
        self.pending.front_mut().ok_or(stale)?.requested_ready |= payment.is_some();
        Ok(payment)
    }

    fn available_destinations(
        &self,
        context: &TokenPlacementContext<'_>,
        mut permits_field: impl FnMut(SeatId, ZoneId) -> bool,
    ) -> std::result::Result<Option<(PendingToken, Vec<ZoneId>)>, TokenPlayError> {
        let Some(token) = self.pending.front().copied().filter(|next| {
            next.destination.is_none()
                || !context.accelerations.is_empty()
                || next.replacement.is_some()
                || next.duplicator.is_some()
        }) else {
            return Ok(None);
        };
        if !matches!(context.window, Window::CleaningUp(_)) {
            return Err(TokenPlayError::InvalidProducer);
        }
        let chain = context
            .zones
            .owned(token.actor, SeatZone::Chain)
            .ok_or(TokenPlayError::InvalidProducer)?;
        if !is_chain_token(
            context.world,
            token.object,
            token.definition,
            token.actor,
            chain,
        ) {
            return Err(TokenPlayError::StaleToken(token.object));
        }
        if let Some(fixed) = token.destination {
            return Ok(Some((token, vec![fixed])));
        }
        let mut destinations = Vec::new();
        if token.kind == DeploymentKind::Unit {
            let base = context
                .zones
                .owned(token.actor, SeatZone::Base)
                .ok_or(TokenPlayError::InvalidProducer)?;
            destinations.push(base);
        }
        destinations.extend(
            context
                .zones
                .active_battlefields(context.world)
                .filter(|&site| {
                    token.kind == DeploymentKind::Gear
                        || (context.additional_fields.contains(&site)
                            || context.fields.iter().any(|control| {
                                control.site == site && control.controller == Some(token.actor)
                            }))
                            && permits_field(token.actor, site)
                }),
        );
        Ok(Some((token, destinations)))
    }

    fn bind_destination(&mut self, destination: Option<ZoneId>) {
        let count = self
            .pending
            .front()
            .expect("a pending token owns this placement")
            .placement_count;
        for token in self.pending.iter_mut().take(usize::from(count)) {
            token.destination = destination;
        }
    }

    fn create(
        &mut self,
        world: &mut WorldState,
        zones: Zones,
        producer: ChainId,
        batch: TokenBatch,
        destination: Option<ZoneId>,
        (kind, keywords): (DeploymentKind, KeywordBitset),
    ) -> std::result::Result<VmOutcome, TokenPlayError> {
        if batch.count == 0 {
            return Ok(applied(0, destination));
        }
        let actor = batch.actor;
        let chain = zones
            .owned(actor, SeatZone::Chain)
            .ok_or(TokenPlayError::InvalidProducer)?;
        let occupied = world.members(chain).ok_or(WorldError::NoZone(chain))?.len();
        let end = occupied
            .checked_add(usize::from(batch.count))
            .filter(|&end| end <= usize::from(u16::MAX) + 1)
            .ok_or(TokenPlayError::ChainCapacity)?;
        let savepoint = world.begin()?;
        let mut new = Vec::with_capacity(usize::from(batch.count));
        for slot in occupied..end {
            let token = world.add_entity(
                EntityState {
                    definition: batch.definition,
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
            new.push(PendingToken {
                replacement: None,
                duplicator: None,
                actor,
                definition: batch.definition,
                object,
                destination,
                placement_count: if destination.is_none() && kind == DeploymentKind::Gear {
                    batch.count
                } else {
                    1
                },
                producer,
                requested_ready: batch.ready,
                kind,
            });
        }
        world.commit(savepoint)?;
        #[cfg(test)]
        birth_trace::record(&new);
        self.pending.extend(new);
        Ok(applied(i32::from(batch.count), destination))
    }

    /// Leave the next object queued if priority cannot admit the token.
    pub(super) fn promote<T, E>(
        &mut self,
        promote: impl FnOnce(QueuedTokenPlay) -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E> {
        let Some(next) = self.pending.front().and_then(|next| next.placed()) else {
            return Ok(None);
        };
        let admitted = promote(next)?;
        self.pending.pop_front();
        Ok(Some(admitted))
    }
}

fn template(
    pack: &ArchivedGamePack,
    request: TokenBatch,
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
    pub(super) fn choose_battlefield_gear_token(
        &mut self,
        origin: Origin,
        arguments: &[tcg_ir::vm::Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [
            tcg_ir::vm::Immediate::Card(definition),
            tcg_ir::vm::Immediate::Int(count),
        ] = arguments
        else {
            return Err(VmError::Malformed("battlefield Gear token arguments"));
        };
        let count = u16::try_from(*count).map_err(|_| VmError::InvalidChoice)?;
        self.choose_deployed_tokens(origin, CardDefId(*definition), count)?;
        Ok(HostStep::Complete(()))
    }

    fn choose_deployed_tokens(
        &mut self,
        origin: Origin,
        definition: CardDefId,
        count: u16,
    ) -> std::result::Result<VmOutcome, VmError> {
        let request = TokenChoiceRequest::battlefield_gear(origin.actor, definition, count);
        let (kind, _) = template(self.pack, request.0)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        let deploy = pack_symbol(self.pack, "keyword", "Deploy").ok_or(VmError::InvalidChoice)?;
        let is_deploy = self.pack.cards[definition.0 as usize]
            .keyword_mask
            .get((deploy / 64) as usize)
            .is_some_and(|mask| mask.to_native() & (1 << (deploy % 64)) != 0);
        if kind != DeploymentKind::Gear || !is_deploy {
            return Err(VmError::InvalidChoice);
        }
        self.emit_choose_legal_token_play(origin, request)
            .map_err(|error| VmError::HostFailure(error.to_string()))
    }

    pub(super) fn token_destination(&self) -> Option<&TokenDestinationBallot> {
        match &self.projected_choice {
            ProjectedChoice::TokenDestination(ballot)
                if ballot.window() == self.turn.priority().window() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    // CR 185.2.a,d. A free-location unit token receives ordinary destination
    // permissions. Re-evaluate grants and blockers before committing the ballot.
    fn additional_token_fields(&self, token: &PendingToken) -> Vec<ZoneId> {
        if token.kind != DeploymentKind::Unit || token.destination.is_some() {
            return Vec::new();
        }
        let Some(unit) = pack_symbol(self.pack, "card_type", "unit") else {
            return Vec::new();
        };
        let view = self.view();
        if self.facts.next_unit_any_site[usize::from(token.actor.index())] {
            return self
                .battlefield_control()
                .iter()
                .map(|field| field.site)
                .collect();
        }
        if !view.grants_lone_enemy_play(token.actor, token.object) {
            return Vec::new();
        }
        self.battlefield_control()
            .iter()
            .map(|field| field.site)
            .filter(|&site| {
                crate::deployment::lone_enemy_at(self.world(), &view, token.actor, site, unit)
            })
            .collect()
    }

    /// The current Chain item stays in cleanup while the token controller chooses.
    pub(super) fn open_token_destination(&mut self) -> Result<bool> {
        let Some(token) = self.token_plays.pending.front() else {
            return Ok(false);
        };
        let accelerations = self.token_accelerations(token);
        let replacement = (token.kind == DeploymentKind::Unit)
            .then(|| self.view().unit_token_replacement(token.actor))
            .flatten();
        let duplicator = (token.kind == DeploymentKind::Unit)
            .then(|| {
                self.view()
                    .unused_unit_token_duplicators(token.actor)
                    .into_iter()
                    .next()
            })
            .flatten();
        if token.destination.is_some()
            && accelerations.is_empty()
            && replacement.is_none()
            && duplicator.is_none()
        {
            return Ok(false);
        }
        let front = self.token_plays.pending.front_mut().expect("pending child");
        front.replacement = replacement;
        front.duplicator = duplicator;
        let token = self.token_plays.pending.front().expect("pending child");
        let request = self.next_priority_request()?;
        let view = self.board.view(
            &self.entry.world,
            BoardServices {
                history: self.turn.history(),
                resources: Some(&self.resources),
                facts: &self.facts,
            },
        );
        let ballot = self.token_plays.prepare_destination(
            TokenPlacementContext {
                world: &self.entry.world,
                zones: self.entry.zones,
                additional_fields: &self.additional_token_fields(token),
                fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
                window: self.turn.priority().window(),
                accelerations: &accelerations,
            },
            request,
            |actor, site| !view.restricts_site_action(actor, site, "play_unit"),
        )?;
        let Some(ballot) = ballot else {
            return Ok(false);
        };
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::TokenDestination(ballot);
        Ok(true)
    }

    /// Authenticate the published option and schedule the chosen token for entry.
    pub fn submit_token_destination(
        &mut self,
        actor: SeatId,
        response: TokenDestinationResponse,
    ) -> Result<Window> {
        let window = self.turn.priority().window();
        let Window::CleaningUp(id) = window else {
            return Err(BallotError::StaleRequest.into());
        };
        let ProjectedChoice::TokenDestination(ballot) = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let permitted = self
            .battlefield_control()
            .iter()
            .filter_map(|field| {
                (!self
                    .view()
                    .restricts_site_action(actor, field.site, "play_unit"))
                .then_some(field.site)
            })
            .collect::<Vec<_>>();
        let token = ballot.token;
        let accelerations = self.token_accelerations(&token);
        self.turn
            .priority()
            .check_instructed_announcement(id, actor)?;
        let payment = self.token_plays.choose_destination(
            TokenPlacementContext {
                world: &self.entry.world,
                zones: self.entry.zones,
                additional_fields: &self.additional_token_fields(&token),
                fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
                window,
                accelerations: &accelerations,
            },
            ballot,
            cache,
            response,
            |_, site| permitted.contains(&site),
        )?;
        let flags = ballot.actions[usize::from(response.option)].flags;
        let replace = flags & TOKEN_REPLACEMENT != 0;
        let duplicate = flags & TOKEN_DUPLICATE != 0;
        let result = self.finalize_token_choice(id, token, payment, replace, duplicate);
        if result.is_ok() {
            self.invalidate_priority_ballot();
        } else {
            *self
                .token_plays
                .pending
                .front_mut()
                .expect("failed admission keeps the token queued") = token;
        }
        result
    }

    fn token_accelerations(
        &self,
        token: &PendingToken,
    ) -> Vec<(DeploymentAcceleration, CostBundle)> {
        if token.kind != DeploymentKind::Unit {
            return Vec::new();
        }
        self.grant_acceleration_costs(token.actor, token.object)
            .into_iter()
            .map(|(choice, _, payment)| (choice, payment))
            .collect()
    }

    fn finalize_token_choice(
        &mut self,
        id: ChainId,
        token: PendingToken,
        payment: Option<CostBundle>,
        replace: bool,
        duplicate: bool,
    ) -> Result<Window> {
        let replacement = if replace {
            let definition = token
                .replacement
                .ok_or(TokenPlayError::StaleDestinationChoice)?;
            let (_, keywords) = template(
                self.pack,
                TokenBatch {
                    definition,
                    actor: token.actor,
                    requires_unit: true,
                    count: 1,
                    ready: false,
                },
            )?;
            Some((definition, keywords))
        } else {
            None
        };
        let duplicator = if duplicate {
            Some(
                token
                    .duplicator
                    .ok_or(TokenPlayError::StaleDestinationChoice)?,
            )
        } else {
            None
        };
        let accelerated = payment.is_some();
        // Chain admission has already been checked. Re-quote each child when
        // it reaches the front because its siblings may have spent resources.
        if let Some(costs) = payment {
            self.rules.runes.pay_trigger_cost(
                &mut self.entry.world,
                &mut self.resources,
                token.actor,
                token.object,
                &costs,
            )?;
        }
        if let Some((definition, keywords)) = replacement {
            let child = self
                .token_plays
                .pending
                .front_mut()
                .ok_or(TokenPlayError::StaleDestinationChoice)?;
            self.entry
                .world
                .set_definition(child.object.entity, definition)?;
            self.entry
                .world
                .set_keywords(child.object.entity, keywords)?;
            child.definition = definition;
            child.requested_ready = accelerated;
        }
        if let Some(zilean) = duplicator {
            let (copy_def, copy_keywords, copy_ready) =
                if let Some((definition, keywords)) = replacement {
                    (definition, keywords, false)
                } else {
                    let (_, keywords) = template(
                        self.pack,
                        TokenBatch {
                            definition: token.definition,
                            actor: token.actor,
                            requires_unit: true,
                            count: 1,
                            ready: token.requested_ready,
                        },
                    )?;
                    (token.definition, keywords, token.requested_ready)
                };
            let chain = self
                .entry
                .zones
                .owned(token.actor, SeatZone::Chain)
                .ok_or(TokenPlayError::InvalidProducer)?;
            let slot = u16::try_from(
                self.entry
                    .world
                    .members(chain)
                    .ok_or(WorldError::NoZone(chain))?
                    .len(),
            )
            .map_err(|_| TokenPlayError::ChainCapacity)?;
            let physical = self.entry.world.add_entity(
                EntityState {
                    definition: copy_def,
                    owner: token.actor,
                    controller: token.actor,
                    orientation: EXHAUSTED,
                    keywords: copy_keywords,
                    ..EntityState::default()
                },
                Location { zone: chain, slot },
            )?;
            let copy_object = self
                .entry
                .world
                .bind_entity(physical)
                .expect("new duplicated token exists in its Chain");
            let copy_token = PendingToken {
                replacement: None,
                duplicator: None,
                actor: token.actor,
                definition: copy_def,
                object: copy_object,
                destination: token.destination,
                placement_count: 1,
                producer: token.producer,
                requested_ready: copy_ready,
                kind: token.kind,
            };
            #[cfg(test)]
            birth_trace::record(&[copy_token]);
            self.token_plays.pending.insert(1, copy_token);
            self.facts.used_token_duplicators.insert(zilean);
            if !replace {
                self.duplicate_queued_copy(token.object, copy_object);
            }
            for capture in &mut self.pending_triggers {
                if !capture.is_reflexive()
                    || capture.origin.chain_item != Some(token.producer.get())
                {
                    continue;
                }
                for value in &mut capture.captures {
                    if let tcg_ir::vm::VmValue::EntitySet(objects) = value
                        && objects.contains(&token.object)
                        && !objects.contains(&copy_object)
                    {
                        objects.push(copy_object);
                    }
                }
            }
        }
        self.promote_token_after_cleanup(id)?
            .ok_or_else(|| TokenPlayError::DestinationChoice.into())
    }

    pub(super) fn emit_signed_token_play(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
    ) -> Result<VmOutcome> {
        if let VmIntent::QueueTokenPlaysInKind {
            player,
            token_card,
            count,
            zone_kind,
            ready,
        } = *intent
        {
            if player != origin.actor
                || !ready
                || pack_symbol(self.pack, "zone", "battlefield") != Some(zone_kind)
            {
                return Err(VmError::InvalidChoice.into());
            }
            return Ok(self.choose_deployed_tokens(origin, token_card, count)?);
        }
        let locked_zone = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| Some(entry.id.get()) == origin.chain_item)
            .and_then(|entry| match &entry.payload {
                Item::Spell(spell) => match spell.origin() {
                    crate::spells::SpellOrigin::Concealed { site, .. } => Some(site),
                    _ => None,
                },
                _ => None,
            });
        if let Some(request) = TokenChoiceRequest::from_intent(intent, locked_zone) {
            return self.emit_choose_legal_token_play(origin, request);
        }
        self.emit_fixed_token_play(origin, intent, locked_zone, false)
    }

    pub(super) fn resolve_fixed_token_entry(
        &mut self,
        id: ChainId,
        token: QueuedTokenPlay,
    ) -> Result<ChainProgress> {
        let zones = self.zones();
        let additional_ready = self
            .view()
            .restricts_entry_rule(token.actor, "token_enter_exhausted")
            || token.kind == DeploymentKind::Unit
                && (self.facts.grants_ready_entry(token.actor)
                    || self
                        .view()
                        .restricts_entry_rule(token.actor, "enter_exhausted")
                    || self.view().restricts_site_action(
                        token.actor,
                        token.destination,
                        "enter_exhausted",
                    ));
        self.turn.priority_mut().begin_resolution(id)?;
        let entered = token.enter(&mut self.entry.world, zones, additional_ready)?;
        let entry = entered.entry;
        let play = entered.completed_play();
        let actor = play.actor;
        if token.kind == DeploymentKind::Unit {
            self.facts.next_unit_accelerate[usize::from(actor.index())] = false;
            self.facts.next_unit_any_site[usize::from(actor.index())] = false;
            self.facts.next_unit_ready[usize::from(actor.index())] = false;
            self.turn_effects.ending_units.extend(
                self.facts.next_unit_discounts[usize::from(actor.index())]
                    .drain(..)
                    .map(|(donor, _, _)| (donor, entry.object)),
            );
        }
        let sources = self
            .rules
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
        // A spell can capture the exact objects it just staged on the chain.
        // Rebind only their first entry, never a later incarnation after removal.
        for capture in &mut self.pending_triggers {
            if !capture.is_reflexive() || capture.origin.chain_item != Some(token.producer.get()) {
                continue;
            }
            for value in &mut capture.captures {
                if let tcg_ir::vm::VmValue::EntitySet(objects) = value {
                    for object in objects.iter_mut().filter(|object| **object == token.object) {
                        *object = entry.object;
                    }
                }
            }
        }
        self.observe_showdown_move(entry.from, entry.destination)?;
        if !self.rules.compat.prior_wave_five() {
            self.refresh_witness_layers()?;
        }
        if entry.kind == DeploymentKind::Unit {
            self.queue_move_contest(entry.actor, entry.destination);
        }
        let producer_cause = self.causal.lookup_token_producer(token.producer.get());
        self.with_active_cause(producer_cause, |this| -> Result<()> {
            this.capture_completed_board_play(play, entry, None)?;
            this.capture_copy_token(token, entry.object)
        })?;
        self.observe_live_static_modifiers();
        self.rebuild_observers(None)?;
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
        let producer = self.token_producer(origin)?;
        self.causal
            .record_token_producer(producer.get(), self.causal.active);
        let request = TokenRequest::from_intent(intent, locked_zone)?;
        let unit_play_restricted = unit_play_restricted
            || self.view().restricts_site_action(
                request.batch.actor,
                request.destination,
                "play_unit",
            );
        Ok(self.token_plays.enqueue(
            self.pack,
            &mut self.entry.world,
            self.entry.zones,
            producer,
            request,
            unit_play_restricted,
        )?)
    }

    pub(super) fn emit_choose_legal_token_play(
        &mut self,
        origin: Origin,
        request: TokenChoiceRequest,
    ) -> Result<VmOutcome> {
        let producer = self.token_producer(origin)?;
        self.causal
            .record_token_producer(producer.get(), self.causal.active);
        Ok(self.token_plays.enqueue_choose_legal(
            self.pack,
            &mut self.entry.world,
            self.entry.zones,
            producer,
            request,
        )?)
    }

    fn token_producer(&self, origin: Origin) -> Result<ChainId> {
        let Window::Resolving(producer) = self.turn.priority().window() else {
            return Err(TokenPlayError::InvalidProducer.into());
        };
        if origin.chain_item != Some(producer.get()) {
            return Err(TokenPlayError::InvalidProducer.into());
        }
        Ok(producer)
    }

    pub(super) fn promote_token_after_cleanup(&mut self, id: ChainId) -> Result<Option<Window>> {
        if self.token_plays.has_unplaced_front() {
            return Err(TokenPlayError::DestinationChoice.into());
        }
        let priority = self.turn.priority_mut();
        let admitted = self.token_plays.promote(|token| {
            priority.resolve_queued_after_cleanup(id, token.actor, Item::Token(token))
        })?;
        Ok(admitted.map(Window::ReadyToResolve))
    }
}

impl<'a> DuelObservation<'a> {
    pub fn token_destination(&self) -> Option<(NonZeroU32, &'a [ZoneId])> {
        self.token_destination
    }
}

#[cfg(test)]
pub(crate) mod birth_trace {
    use super::*;
    use std::cell::RefCell;

    pub(crate) struct Birth {
        pub object: EntityRef,
        pub definition: CardDefId,
        pub owner: SeatId,
        pub destination: Option<ZoneId>,
        pub fact: &'static str,
    }

    thread_local! {
        static BIRTHS: RefCell<Option<Vec<Birth>>> = const { RefCell::new(None) };
    }

    pub(crate) struct Capture;

    impl Capture {
        pub(crate) fn start() -> Self {
            BIRTHS.with_borrow_mut(|births| assert!(births.replace(Vec::new()).is_none()));
            Self
        }

        pub(crate) fn drain(&self) -> Vec<Birth> {
            BIRTHS.with_borrow_mut(|births| std::mem::take(births.as_mut().unwrap()))
        }
    }

    impl Drop for Capture {
        fn drop(&mut self) {
            BIRTHS.with_borrow_mut(|births| *births = None);
        }
    }

    pub(super) fn record(tokens: &[PendingToken]) {
        BIRTHS.with_borrow_mut(|births| {
            if let Some(births) = births {
                births.extend(tokens.iter().map(|token| Birth {
                    object: token.object,
                    definition: token.definition,
                    owner: token.actor,
                    destination: token.destination,
                    fact: "TokenPending",
                }));
            }
        });
    }

    pub(crate) fn record_battlefield(field: crate::setup::SelectedBattlefield, owner: SeatId) {
        BIRTHS.with_borrow_mut(|births| {
            if let Some(births) = births {
                births.push(Birth {
                    object: field.card,
                    definition: field.definition,
                    owner,
                    destination: Some(field.site),
                    fact: "BattlefieldCreated",
                });
            }
        });
    }
}
