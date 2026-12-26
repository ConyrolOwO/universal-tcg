//! Exchange the effect source attached to a battlefield without moving its units.

mod election;
mod restore_ballot;

pub use election::{ACCEPT_BATTLEFIELD_EXCHANGE, DECLINE_BATTLEFIELD_EXCHANGE};
pub(super) use election::{ExchangeElection, is_exchange_trigger};
pub use restore_ballot::RESTORE_BATTLEFIELD_SOURCE;
pub(super) use restore_ballot::RestoreBallot;

use tcg_core::{EntityId, EntityState, Incarnation, KeywordBitset};
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate, SelectionVisibility};

use crate::{
    board_view::printed_list,
    has_type,
    setup::{READY, SelectedBattlefield},
};

use super::*;

pub(super) const OPERATION: &str = "battlefield_source_exchange";
const RESUME_TAG: &[u8; 4] = b"BFX1";
const RESUME_BYTES: usize = 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BattlefieldExchangeKind {
    Replace,
    Restore,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BattlefieldExchangeEvent {
    pub kind: BattlefieldExchangeKind,
    pub actor: SeatId,
    pub site: ZoneId,
    pub previous: CardDefId,
    pub current: SelectedBattlefield,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Operation {
    kind: BattlefieldExchangeKind,
    template: CardDefId,
}

impl Operation {
    pub(super) fn read(arguments: &[Immediate]) -> std::result::Result<Self, VmError> {
        let [Immediate::Bool(restore), Immediate::Card(template)] = arguments else {
            return Err(VmError::Malformed("invalid battlefield exchange arguments"));
        };
        Ok(Self {
            kind: if *restore {
                BattlefieldExchangeKind::Restore
            } else {
                BattlefieldExchangeKind::Replace
            },
            template: CardDefId(*template),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RestoreRequest {
    site: ZoneId,
    actor: SeatId,
    chain: u32,
    source: EntityRef,
    template: CardDefId,
}

impl RestoreRequest {
    fn encode(self) -> ResumePayload {
        let mut payload = [0; 64];
        payload[..4].copy_from_slice(RESUME_TAG);
        payload[4] = self.site.0;
        payload[5] = self.actor.index();
        payload[6..10].copy_from_slice(&self.chain.to_le_bytes());
        payload[10..12].copy_from_slice(&self.source.entity.0.to_le_bytes());
        payload[12..16].copy_from_slice(&self.source.incarnation.0.to_le_bytes());
        payload[16..20].copy_from_slice(&self.template.0.to_le_bytes());
        ResumePayload(payload)
    }

    fn decode(payload: ResumePayload) -> std::result::Result<Self, VmError> {
        let (bytes, rest) = payload.0.split_at(RESUME_BYTES);
        if &bytes[..4] != RESUME_TAG || rest.iter().any(|&byte| byte != 0) {
            return Err(VmError::InvalidChoice);
        }
        Ok(Self {
            site: ZoneId(bytes[4]),
            actor: SeatId::new(bytes[5]).ok_or(VmError::InvalidChoice)?,
            chain: u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]),
            source: EntityRef {
                entity: EntityId(u16::from_le_bytes([bytes[10], bytes[11]])),
                incarnation: Incarnation(u32::from_le_bytes([
                    bytes[12], bytes[13], bytes[14], bytes[15],
                ])),
            },
            template: CardDefId(u32::from_le_bytes([
                bytes[16], bytes[17], bytes[18], bytes[19],
            ])),
        })
    }
}

pub(super) struct PerformedExchange {
    event: BattlefieldExchangeEvent,
    banished: Option<(EntityRef, ZoneId)>,
}

pub(super) type ExchangeStep = HostStep<Option<PerformedExchange>>;

/// These links belong to each physical site. Banish incarnations are locked
/// until the linked object leaves Banish or is restored.
#[derive(Clone, Default)]
pub(super) struct BattlefieldExchange {
    previous: [Vec<EntityRef>; 3],
    events: Vec<BattlefieldExchangeEvent>,
}

pub(super) struct ExchangeContext<'a, 'p> {
    pub pack: &'p ArchivedGamePack,
    pub world: &'a mut WorldState,
    pub zones: Zones,
    pub sources: &'a mut [SelectedBattlefield; 2],
    pub additional: &'a mut Option<SelectedBattlefield>,
}

impl BattlefieldExchange {
    #[cfg(test)]
    pub(super) fn seed_history(&mut self, index: usize, history: Vec<EntityRef>) {
        self.previous[index] = history;
    }

    pub(super) fn has_exchanged(&self) -> bool {
        !self.events.is_empty()
    }

    pub(super) fn events(&self) -> &[BattlefieldExchangeEvent] {
        &self.events
    }

    pub(super) fn has_live_history(&self, world: &WorldState, zones: Zones, site: ZoneId) -> bool {
        site_index(world, zones, site).ok().is_some_and(|index| {
            self.previous[index].iter().any(|&linked| {
                world
                    .bind_entity(linked.entity)
                    .is_some_and(|current| world.same_object(current, linked))
            })
        })
    }

    pub(super) fn start(
        &mut self,
        mut context: ExchangeContext<'_, '_>,
        origin: Origin,
        site: ZoneId,
        operation: Operation,
    ) -> std::result::Result<ExchangeStep, VmError> {
        let chain = origin.chain_item.ok_or(VmError::InvalidChoice)?;
        let index = site_index(context.world, context.zones, site)?;
        let previous = context.active(index)?;
        if !context.is_token_battlefield(operation.template)? {
            return Err(VmError::Malformed(
                "battlefield exchange template must be a battlefield token",
            ));
        }
        match operation.kind {
            BattlefieldExchangeKind::Replace => self
                .perform(&mut context, index, origin.actor, operation, None)
                .map(|event| HostStep::Complete(Some(event))),
            BattlefieldExchangeKind::Restore => {
                if previous.card != origin.source || previous.definition != operation.template {
                    return Ok(HostStep::Complete(None));
                }
                match self.valid_history(&context, index).as_slice() {
                    [] => Ok(HostStep::Complete(None)),
                    [card] => self
                        .perform(&mut context, index, origin.actor, operation, Some(*card))
                        .map(|event| HostStep::Complete(Some(event))),
                    candidates => Ok(HostStep::NeedChoice {
                        request: ChoiceRequest {
                            player: origin.actor,
                            kind: ChoiceKind::Entity {
                                candidates: candidates.to_vec(),
                                visibility: SelectionVisibility::Public,
                            },
                        },
                        payload: RestoreRequest {
                            site,
                            actor: origin.actor,
                            chain,
                            source: origin.source,
                            template: operation.template,
                        }
                        .encode(),
                    }),
                }
            }
        }
    }

    pub(super) fn resume(
        &mut self,
        mut context: ExchangeContext<'_, '_>,
        origin: Origin,
        site: ZoneId,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<ExchangeStep, VmError> {
        let request = RestoreRequest::decode(payload)?;
        if request.actor != origin.actor
            || request.source != origin.source
            || Some(request.chain) != origin.chain_item
            || request.site != site
        {
            return Err(VmError::InvalidChoice);
        }
        let index = site_index(context.world, context.zones, site)?;
        let previous = context.active(index)?;
        if previous.card != origin.source
            || previous.definition != request.template
            || !context.is_token_battlefield(previous.definition)?
        {
            return Err(VmError::InvalidChoice);
        }
        let ChoiceAnswer::Entities(selected) = answer else {
            return Err(VmError::InvalidChoice);
        };
        let [selected] = selected.as_slice() else {
            return Err(VmError::InvalidChoice);
        };
        if !self.valid_history(&context, index).contains(selected) {
            return Err(VmError::InvalidChoice);
        }

        self.perform(
            &mut context,
            index,
            origin.actor,
            Operation {
                kind: BattlefieldExchangeKind::Restore,
                template: request.template,
            },
            Some(*selected),
        )
        .map(|event| HostStep::Complete(Some(event)))
    }

    fn valid_history(&self, context: &ExchangeContext<'_, '_>, index: usize) -> Vec<EntityRef> {
        self.previous[index]
            .iter()
            .filter_map(|&linked| {
                let current = context.world.bind_entity(linked.entity)?;
                if !context.world.same_object(current, linked) {
                    return None;
                }
                let entity = context.world.resolve_entity(current)?;
                let banish = context.zones.owned(entity.owner, SeatZone::Banish)?;
                (context.world.locate(current.entity)?.zone == banish).then_some(current)
            })
            .collect()
    }

    fn perform(
        &mut self,
        context: &mut ExchangeContext<'_, '_>,
        index: usize,
        actor: SeatId,
        operation: Operation,
        restore: Option<EntityRef>,
    ) -> std::result::Result<PerformedExchange, VmError> {
        let previous = context.active(index)?;
        let is_token = context.is_token_battlefield(previous.definition)?;
        let owner = context
            .world
            .resolve_entity(previous.card)
            .ok_or(VmError::InvalidChoice)?
            .owner;
        let banish = context
            .zones
            .owned(owner, SeatZone::Banish)
            .ok_or(VmError::InvalidChoice)?;
        let template = context
            .pack
            .cards
            .get(operation.template.0 as usize)
            .ok_or(VmError::Malformed("missing battlefield token template"))?;
        let keywords = KeywordBitset::from_words(std::array::from_fn(|index| {
            template
                .keyword_mask
                .get(index)
                .map_or(0, |word| word.to_native())
        }));

        let savepoint = context.world.begin().map_err(world_failure)?;
        let moved = (|| {
            let banished = if is_token {
                context
                    .world
                    .retire_entity(previous.card)
                    .map_err(world_failure)?;
                None
            } else {
                Some(move_to_end(context.world, previous.card.entity, banish)?)
            };
            let zone = context.zones.battlefield_cards;
            let current = if let Some(restore) = restore {
                move_to_end(context.world, restore.entity, zone)?
            } else {
                let slot = end_slot(context.world, zone)?;
                let entity = context
                    .world
                    .add_entity(
                        EntityState {
                            definition: operation.template,
                            owner: actor,
                            controller: actor,
                            orientation: READY,
                            keywords,
                            ..EntityState::default()
                        },
                        Location { zone, slot },
                    )
                    .map_err(world_failure)?;
                context
                    .world
                    .bind_entity(entity)
                    .ok_or(VmError::InvalidChoice)?
            };
            let definition = context
                .world
                .resolve_entity(current)
                .ok_or(VmError::InvalidChoice)?
                .definition;
            Ok((
                banished,
                SelectedBattlefield {
                    site: previous.site,
                    card: current,
                    definition,
                },
            ))
        })();
        let (banished, current) = match moved {
            Ok(moved) => {
                context.world.commit(savepoint).map_err(world_failure)?;
                moved
            }
            Err(error) => {
                context.world.rollback(savepoint).map_err(world_failure)?;
                return Err(error);
            }
        };
        if restore.is_some() {
            self.previous[index].retain(|&card| !context.world.same_object(current.card, card));
        }
        self.previous[index].extend(banished);
        if index < context.sources.len() {
            context.sources[index] = current;
        } else {
            *context.additional = Some(current);
        }
        let event = BattlefieldExchangeEvent {
            kind: operation.kind,
            actor,
            site: current.site,
            previous: previous.definition,
            current,
        };
        self.events.push(event);
        Ok(PerformedExchange {
            event,
            banished: banished.map(|card| (card, banish)),
        })
    }
}

impl ExchangeContext<'_, '_> {
    fn active(&self, index: usize) -> std::result::Result<SelectedBattlefield, VmError> {
        let (source, expected_site) = if let Some(&source) = self.sources.get(index) {
            (source, Some(self.zones.fields[index]))
        } else if index == 2 {
            let source = (*self.additional).ok_or(VmError::InvalidChoice)?;
            (source, self.zones.additional_battlefield(self.world))
        } else {
            return Err(VmError::InvalidChoice);
        };
        let located = self
            .world
            .locate(source.card.entity)
            .map(|location| location.zone);
        if Some(source.site) != expected_site
            || located != Some(self.zones.battlefield_cards)
            || self
                .world
                .resolve_entity(source.card)
                .map(|object| object.definition)
                != Some(source.definition)
        {
            return Err(VmError::InvalidChoice);
        }
        Ok(source)
    }

    fn is_token_battlefield(&self, definition: CardDefId) -> std::result::Result<bool, VmError> {
        let card = self
            .pack
            .cards
            .get(definition.0 as usize)
            .ok_or(VmError::Malformed("unknown battlefield definition"))?;
        let battlefield = pack_symbol(self.pack, "card_type", "battlefield")
            .ok_or(VmError::Malformed("missing battlefield type"))?;
        if !has_type(card, battlefield) {
            return Err(VmError::Malformed("active source must be a battlefield"));
        }
        let types = printed_list(self.pack, card, "super_types")
            .ok_or(VmError::Malformed("invalid battlefield supertypes"))?;
        Ok(types.iter().any(|kind| kind.eq_ignore_ascii_case("token")))
    }
}

fn site_index(
    world: &WorldState,
    zones: Zones,
    site: ZoneId,
) -> std::result::Result<usize, VmError> {
    if let Some(index) = zones.fields.iter().position(|&field| field == site) {
        return Ok(index);
    }
    if zones.additional_battlefield(world) == Some(site) {
        return Ok(2);
    }
    Err(VmError::InvalidChoice)
}

fn end_slot(world: &WorldState, zone: ZoneId) -> std::result::Result<u16, VmError> {
    let members = world.members(zone).ok_or(VmError::InvalidChoice)?;
    u16::try_from(members.len()).map_err(|_| VmError::InvalidChoice)
}

fn move_to_end(
    world: &mut WorldState,
    entity: EntityId,
    zone: ZoneId,
) -> std::result::Result<EntityRef, VmError> {
    let slot = end_slot(world, zone)?;
    world
        .move_entity(entity, Location { zone, slot }, IncarnationChange::Advance)
        .map_err(world_failure)?;
    world.bind_entity(entity).ok_or(VmError::InvalidChoice)
}

fn world_failure(error: WorldError) -> VmError {
    VmError::HostFailure(error.to_string())
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub fn battlefield_exchange_events(&self) -> &[BattlefieldExchangeEvent] {
        self.battlefield_exchange.events()
    }

    pub(super) fn start_battlefield_exchange(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let site = self.exchange_site(origin, op)?;
        let operation = Operation::read(arguments)?;
        self.transact_exchange(|state, context| state.start(context, origin, site, operation))
    }

    pub(super) fn resume_battlefield_exchange(
        &mut self,
        origin: Origin,
        op: u16,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let site = self.exchange_site(origin, op)?;
        self.transact_exchange(|state, context| {
            state.resume(context, origin, site, payload, answer)
        })
    }

    fn exchange_site(&self, origin: Origin, op: u16) -> std::result::Result<ZoneId, VmError> {
        if self.rules.battlefield_exchange_op != Some(op) {
            return Err(VmError::unsupported_dialect());
        }
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|item| item.id == id && Some(item.id.get()) == origin.chain_item)
            .map(|item| &item.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if prepared.capture.origin.actor != origin.actor
            || prepared.capture.origin.source != origin.source
        {
            return Err(VmError::InvalidChoice);
        }
        let [tcg_ir::vm::VmValue::Zone(site)] = prepared.capture.captures.as_slice() else {
            return Err(VmError::Malformed(
                "battlefield exchange must capture one site",
            ));
        };
        Ok(*site)
    }

    fn transact_exchange(
        &mut self,
        execute: impl FnOnce(
            &mut BattlefieldExchange,
            ExchangeContext<'_, '_>,
        ) -> std::result::Result<ExchangeStep, VmError>,
    ) -> std::result::Result<HostStep<()>, VmError> {
        if self.entry.world.has_savepoint() {
            return Err(VmError::InvalidChoice);
        }
        let relation = self.rules.site_relation;
        let mut world = self.entry.world.clone();
        let mut sources = self.entry.battlefields;
        let mut additional = self.additional_battlefield;
        let mut state = self.battlefield_exchange.clone();
        let exchanged = execute(
            &mut state,
            ExchangeContext {
                pack: self.pack,
                world: &mut world,
                zones: self.zones(),
                sources: &mut sources,
                additional: &mut additional,
            },
        )?;
        match exchanged {
            HostStep::NeedChoice { request, payload } => {
                Ok(HostStep::NeedChoice { request, payload })
            }
            HostStep::Complete(None) => Ok(HostStep::Complete(())),
            HostStep::Complete(Some(performed)) => {
                let event = performed.event;
                let before_world = std::mem::replace(&mut self.entry.world, world);
                let before_sources = std::mem::replace(&mut self.entry.battlefields, sources);
                let before_additional =
                    std::mem::replace(&mut self.additional_battlefield, additional);
                let before_state = std::mem::replace(&mut self.battlefield_exchange, state);
                let before_facts = self.facts.clone();
                self.facts.retain_live(&self.entry.world);
                self.facts
                    .set_associated_zone(event.current.card, relation, Some(event.site));
                self.sync_site_controllers();
                if let Err(error) = self.refresh_witness_layers() {
                    self.entry.world = before_world;
                    self.entry.battlefields = before_sources;
                    self.additional_battlefield = before_additional;
                    self.battlefield_exchange = before_state;
                    self.facts = before_facts;
                    return Err(VmError::HostFailure(error.to_string()));
                }
                if let Some((banished, zone)) = performed.banished
                    && let Err(error) = self.capture_owned_banish(event.actor, banished, zone)
                {
                    self.entry.world = before_world;
                    self.entry.battlefields = before_sources;
                    self.additional_battlefield = before_additional;
                    self.battlefield_exchange = before_state;
                    self.facts = before_facts;
                    return Err(VmError::HostFailure(error.to_string()));
                }
                self.refresh_victory_target();
                self.board_resolution.affects_lethality(event.actor);
                Ok(HostStep::Complete(()))
            }
        }
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn append_exchange_might_layers(
        &self,
        board: &BoardView<'_, '_>,
        has_copy_layer: bool,
        rules: &mut Vec<LayerRule>,
    ) -> Result<()> {
        if self.rules.battlefield_might_auras.is_empty()
            || (self.rules.compat.prior_wave_five() && !self.battlefield_exchange.has_exchanged())
        {
            return Ok(());
        }
        if self.rules.compat.prior_wave_five() {
            for source in self.battlefield_sources() {
                let Some(specs) = self.rules.battlefield_might_auras.get(source.definition) else {
                    continue;
                };
                self.push_battlefield_might_specs(
                    board,
                    source.card,
                    source.site,
                    specs,
                    rules,
                )?;
            }
            return Ok(());
        }
        for &id in self
            .world()
            .members(self.zones().battlefield_cards)
            .unwrap_or_default()
        {
            let Some(state) = self.world().entity(id) else {
                continue;
            };
            if !has_copy_layer && self.rules.battlefield_might_auras.get(state.definition).is_none()
            {
                continue;
            }
            let card = EntityRef {
                entity: id,
                incarnation: state.incarnation,
            };
            let definition = if has_copy_layer {
                let Some(definition) = board.card_definition(card) else {
                    continue;
                };
                definition
            } else {
                state.definition
            };
            let Some(specs) = self.rules.battlefield_might_auras.get(definition) else {
                continue;
            };
            let Some(site) =
                tcg_ir::eval::ExprHost::associated_zone(board, self.rules.site_relation, card)
            else {
                continue;
            };
            self.push_battlefield_might_specs(board, card, site, specs, rules)?;
        }
        Ok(())
    }

    fn push_battlefield_might_specs(
        &self,
        board: &BoardView<'_, '_>,
        card: EntityRef,
        site: ZoneId,
        specs: &[tcg_ir::static_spec::StaticSpecRef<'_>],
        rules: &mut Vec<LayerRule>,
    ) -> Result<()> {
        use tcg_core::derived::{LayerDuration, LayerOp, LayerPredicate};
        use tcg_ir::vm::VmModifier;

        let members = self.world().members(site).unwrap_or_default();
        if members.is_empty() {
            return Ok(());
        }
        let actor = self.controller(card).unwrap_or(self.turn.active());
        for spec in specs {
            let layer = u8::try_from(spec.layer.id)?;
            for &id in members {
                let Some(target) = self.world().bind_entity(id) else {
                    continue;
                };
                for modifier in spec.modifiers_for_actor(board, card, target, actor)? {
                    let VmModifier::AddStat { stat, amount } = modifier else {
                        return Err(
                            VmError::Malformed("unhandled battlefield stat modifier").into()
                        );
                    };
                    rules.push(LayerRule {
                        layer,
                        timestamp: 0,
                        source: Some(card),
                        duration: LayerDuration::Ongoing,
                        predicate: LayerPredicate::Entity(target),
                        operation: LayerOp::AddStat {
                            index: u8::try_from(stat)?,
                            amount,
                        },
                    });
                }
            }
        }
        Ok(())
    }
}
