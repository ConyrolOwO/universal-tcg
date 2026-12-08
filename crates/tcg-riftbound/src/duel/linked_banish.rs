//! Keep linked Banish cards bound to the Gear and card incarnations.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::Immediate;

use super::*;
use crate::{deployment::DeploymentKind, has_type};

const LINK_OPERATION: &str = "link_trash_units_in_banish";
pub(super) const REPLAY_OPERATION: &str = "replay_linked_banished_unit";
const CHOOSE_LINK: u16 = 0x27c;
const COMPLETE_PLAY: u16 = 0x27d;
const DECLINE_PLAY: u16 = 0x27e;
const CHOOSE_DESTINATION: u16 = 0x27f;

#[derive(Clone, Copy)]
pub(super) struct LinkedBanishRules {
    link: Option<u16>,
    replay: Option<u16>,
    unit: u32,
}

impl LinkedBanishRules {
    pub(super) fn read(pack: &ArchivedGamePack) -> Result<Self> {
        let operation = |name| {
            pack_symbol(pack, "dialect_op", name)
                .map(u16::try_from)
                .transpose()
        };
        Ok(Self {
            link: operation(LINK_OPERATION)?,
            replay: operation(REPLAY_OPERATION)?,
            unit: pack_symbol(pack, "card_type", "unit")
                .ok_or(MatchError::MissingSymbol("unit"))?,
        })
    }

    pub(super) fn handles(self, operation: u16) -> bool {
        self.link == Some(operation) || self.replay == Some(operation)
    }
}

#[derive(Clone, Default)]
pub(super) struct LinkedBanish {
    links: Vec<(EntityRef, Vec<EntityRef>)>,
    replay: Option<(ChainId, Origin)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinkedReplayStep {
    Card,
    Confirm,
    Destination,
}

#[derive(Clone)]
pub(super) struct LinkedReplayBallot {
    request: NonZeroU32,
    origin: Origin,
    parent: ChainId,
    step: LinkedReplayStep,
    source: Option<EntityRef>,
    actions: Vec<ActionSpec>,
}

struct LinkedDestination {
    zone: ZoneId,
    cost: ActionCost,
}

impl LinkedReplayBallot {
    pub(super) const fn selected_card(&self) -> Option<EntityRef> {
        self.source
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::LinkedReplay {
            request: self.request,
            actor: self.origin.actor,
            step: self.step,
        }
    }
}

impl DuelObservation<'_> {
    pub const fn linked_replay(&self) -> Option<(NonZeroU32, LinkedReplayStep)> {
        self.linked_replay
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn start_linked_banish(
        &mut self,
        origin: Origin,
        operation: u16,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if !arguments.is_empty() {
            return Err(VmError::Malformed("linked Banish takes no arguments"));
        }
        self.apply_linked_banish(origin, operation)
            .map(HostStep::Complete)
            .map_err(|error| VmError::HostFailure(error.to_string()))
    }

    fn apply_linked_banish(&mut self, origin: Origin, operation: u16) -> Result<()> {
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        };
        if origin.chain_item != Some(id.get()) {
            return Err(BallotError::StaleRequest.into());
        }
        let entry = self
            .turn
            .priority()
            .chain()
            .last()
            .ok_or(BallotError::StaleRequest)?;
        if self.rules.linked_banish.link == Some(operation)
            && matches!(&entry.payload, Item::Trigger { prepared, .. } if prepared.capture.origin == origin_without_chain(origin))
        {
            return self.link_trash_units(origin);
        }
        if self.rules.linked_banish.replay == Some(operation)
            && matches!(&entry.payload, Item::Activation(activation)
                if activation.paid.source == origin.source && activation.paid.actor == origin.actor)
        {
            self.linked_banish.replay = Some((id, origin));
            return Ok(());
        }
        Err(VmError::HostFailure("linked Banish requires its declared Gear ability".into()).into())
    }

    fn link_trash_units(&mut self, origin: Origin) -> Result<()> {
        let zones = self.zones();
        let trash = zones
            .owned(origin.actor, SeatZone::Trash)
            .ok_or(BallotError::StaleRequest)?;
        let banish = zones
            .owned(origin.actor, SeatZone::Banish)
            .ok_or(BallotError::StaleRequest)?;
        let mut units = Vec::new();
        for &id in self
            .world()
            .members(trash)
            .ok_or(WorldError::NoZone(trash))?
        {
            let card = self.world().entity(id).ok_or(WorldError::NoEntity(id))?;
            if card.owner == origin.actor
                && has_type(
                    &self.pack.cards[card.definition.0 as usize],
                    self.rules.linked_banish.unit,
                )
                && !self.rules.combat.is_printed_token(card.definition)?
            {
                units.push(id);
            }
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let moved = units
            .into_iter()
            .map(|id| move_link(world, id, banish))
            .collect::<Result<Vec<_>>>();
        let moved = match moved {
            Ok(moved) => {
                world.commit(mark)?;
                moved
            }
            Err(error) => {
                world.rollback(mark)?;
                return Err(error);
            }
        };
        self.linked_banish
            .links
            .retain(|(gear, _)| world.resolve_entity(*gear).is_some());
        if !moved.is_empty() && world.resolve_entity(origin.source).is_some() {
            self.linked_banish.links.push((origin.source, moved));
        }
        Ok(())
    }

    fn live_link_cards(&self, origin: Origin) -> impl Iterator<Item = EntityRef> + '_ {
        let banish = self.zones().owned(origin.actor, SeatZone::Banish);
        self.linked_banish
            .links
            .iter()
            .filter(move |(gear, _)| {
                *gear == origin.source && self.world().resolve_entity(*gear).is_some()
            })
            .flat_map(|(_, cards)| cards.iter().copied())
            .filter(move |&source| {
                self.world()
                    .resolve_entity(source)
                    .is_some_and(|card| card.owner == origin.actor)
                    && self.world().locate(source.entity).map(|at| at.zone) == banish
            })
    }

    pub(super) fn linked_replay_ballot(&self) -> Option<&LinkedReplayBallot> {
        let ProjectedChoice::LinkedReplay(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::CleaningUp(ballot.parent)).then_some(ballot)
    }

    pub(super) fn visible_linked_replay(
        &self,
        viewer: SeatId,
        current: bool,
    ) -> Option<(NonZeroU32, LinkedReplayStep)> {
        self.linked_replay_ballot()
            .filter(|ballot| current && viewer == ballot.origin.actor)
            .map(|ballot| (ballot.request, ballot.step))
    }

    pub(super) fn open_linked_replay(&mut self, parent: ChainId) -> Result<bool> {
        if self.linked_replay_ballot().is_some() {
            return Ok(true);
        }
        let Some((pending, origin)) = self.linked_banish.replay.take() else {
            return Ok(false);
        };
        if pending != parent {
            return Err(BallotError::StaleRequest.into());
        }
        let actions = self
            .live_link_cards(origin)
            .map(|source| ActionSpec {
                kind: CHOOSE_LINK,
                subject: Some(source),
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        if actions.is_empty() {
            return Ok(false);
        }
        self.publish_linked_replay(origin, parent, LinkedReplayStep::Card, None, actions)?;
        Ok(true)
    }

    fn publish_linked_replay(
        &mut self,
        origin: Origin,
        parent: ChainId,
        step: LinkedReplayStep,
        source: Option<EntityRef>,
        actions: Vec<ActionSpec>,
    ) -> Result<()> {
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: origin.actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::LinkedReplay(Box::new(LinkedReplayBallot {
            request,
            origin,
            parent,
            step,
            source,
            actions,
        }));
        Ok(())
    }

    /// Submit one authenticated linked card, confirmation or destination.
    pub fn submit_linked_replay(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<Option<ChainId>> {
        let ballot = self
            .linked_replay_ballot()
            .ok_or(BallotError::StaleRequest)?;
        let origin = ballot.origin;
        let parent = ballot.parent;
        if actor != origin.actor {
            return Err(BallotError::WrongSeat.into());
        }
        if response.request != ballot.request {
            return Err(BallotError::StaleRequest.into());
        }
        let index = usize::from(response.option);
        let action = *ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let cache = &self.entry.observers[usize::from(actor.index())];
        let valid = cache.is_current(self.world())
            && cache
                .observe_view()
                .candidates
                .and_then(|choices| choices.get(index))
                .is_some_and(|candidate| {
                    candidate.kind == action.kind
                        && candidate.aux == action.aux
                        && candidate
                            .subject
                            .and_then(|handle| cache.resolve_handle(self.world(), handle))
                            == action.subject
                });
        if !valid {
            return Err(BallotError::StaleProjection.into());
        }
        let zones = self.zones();
        let chain = zones
            .owned(actor, SeatZone::Chain)
            .ok_or(BallotError::StaleRequest)?;
        let banish = zones
            .owned(actor, SeatZone::Banish)
            .ok_or(BallotError::StaleRequest)?;
        match ballot.step {
            LinkedReplayStep::Card => {
                let selected = action
                    .subject
                    .filter(|&card| self.live_link_cards(origin).any(|linked| linked == card))
                    .ok_or(BallotError::StaleProjection)?;
                let source = move_link(&mut self.entry.world, selected.entity, chain)?;
                let prices = self.linked_destinations(actor, source)?;
                if prices.is_empty() {
                    self.return_link_to_banish(origin.source, source, banish)?;
                } else if prices
                    .iter()
                    .any(|offer| offer.cost.energy > 0 || offer.cost.power > 0)
                {
                    let actions = [COMPLETE_PLAY, DECLINE_PLAY]
                        .into_iter()
                        .map(|kind| ActionSpec {
                            kind,
                            subject: Some(source),
                            ..ActionSpec::default()
                        })
                        .collect();
                    self.publish_linked_replay(
                        origin,
                        parent,
                        LinkedReplayStep::Confirm,
                        Some(source),
                        actions,
                    )?;
                } else {
                    self.open_linked_destination(origin, parent, source, &prices)?;
                }
                Ok(None)
            }
            LinkedReplayStep::Confirm => {
                let source = ballot.source.ok_or(BallotError::StaleRequest)?;
                let prices = self.linked_destinations(actor, source)?;
                if action.kind == DECLINE_PLAY || prices.is_empty() {
                    self.return_link_to_banish(origin.source, source, banish)?;
                } else {
                    self.open_linked_destination(origin, parent, source, &prices)?;
                }
                Ok(None)
            }
            LinkedReplayStep::Destination => {
                let source = ballot.source.ok_or(BallotError::StaleRequest)?;
                let destination = ZoneId(u8::try_from(action.aux)?);
                let ordinal = self.next_ordinal(actor)?;
                let (history, priority) = self.turn.history_and_priority();
                priority.check_instructed_announcement(parent, actor)?;
                let board = DeploymentBoard {
                    board: &self.board,
                    fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
                    services: BoardServices {
                        history,
                        resources: None,
                        facts: &self.facts,
                    },
                };
                let item = self.rules.deployment.pay_instructed_unit(
                    &mut DeploymentContext {
                        world: &mut self.entry.world,
                        pools: &mut self.resources,
                        runes: &self.rules.runes,
                        board: &board,
                    },
                    priority,
                    DeploymentChoice {
                        actor,
                        source,
                        destination,
                        accelerate: false,
                    },
                )?;
                debug_assert_eq!(item.kind, DeploymentKind::Unit);
                let id =
                    priority.resolve_queued_after_cleanup(parent, actor, Item::Deployment(item))?;
                self.record_announced(actor, id, ordinal)?;
                self.invalidate_priority_ballot();
                self.rebuild_observers(None)?;
                Ok(Some(id))
            }
        }
    }

    fn linked_destinations(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<Vec<LinkedDestination>> {
        let zones = self.zones();
        let base = zones
            .owned(actor, SeatZone::Base)
            .ok_or(BallotError::StaleRequest)?;
        let destinations = std::iter::once(base)
            .chain(zones.active_battlefields(&self.entry.world))
            .collect::<Vec<_>>();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let context = DeploymentContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            runes: &self.rules.runes,
            board: &board,
        };
        let priority = self.turn.priority();
        let mut choices = Vec::new();
        for destination in destinations {
            let choice = DeploymentChoice {
                actor,
                source,
                destination,
                accelerate: false,
            };
            if let Some((energy, power)) = self
                .rules
                .deployment
                .instructed_price(&context, priority, choice)?
            {
                choices.push(LinkedDestination {
                    zone: destination,
                    cost: ActionCost { energy, power },
                });
            }
        }
        Ok(choices)
    }

    fn open_linked_destination(
        &mut self,
        origin: Origin,
        parent: ChainId,
        source: EntityRef,
        prices: &[LinkedDestination],
    ) -> Result<()> {
        let actions = prices
            .iter()
            .map(|offer| ActionSpec {
                kind: CHOOSE_DESTINATION,
                subject: Some(source),
                aux: u16::from(offer.zone.0),
                ..ActionSpec::default()
            })
            .collect();
        self.publish_linked_replay(
            origin,
            parent,
            LinkedReplayStep::Destination,
            Some(source),
            actions,
        )
    }

    fn return_link_to_banish(
        &mut self,
        gear: EntityRef,
        source: EntityRef,
        banish: ZoneId,
    ) -> Result<()> {
        let returned = move_link(&mut self.entry.world, source.entity, banish)?;
        let world = &self.entry.world;
        for (_, links) in self
            .linked_banish
            .links
            .iter_mut()
            .filter(|(object, _)| *object == gear)
        {
            if let Some(link) = links
                .iter_mut()
                .find(|link| world.same_object(returned, **link))
            {
                *link = returned;
            }
        }
        self.invalidate_priority_ballot();
        self.rebuild_observers(None)
    }
}

fn origin_without_chain(origin: Origin) -> Origin {
    Origin {
        chain_item: None,
        ..origin
    }
}

fn move_link(
    world: &mut WorldState,
    card: tcg_core::EntityId,
    destination: ZoneId,
) -> Result<EntityRef> {
    let position = world
        .members(destination)
        .ok_or(WorldError::NoZone(destination))?
        .len();
    world.move_entity(
        card,
        Location {
            zone: destination,
            slot: u16::try_from(position)?,
        },
        IncarnationChange::Advance,
    )?;
    world
        .bind_entity(card)
        .ok_or_else(|| WorldError::NoEntity(card).into())
}
