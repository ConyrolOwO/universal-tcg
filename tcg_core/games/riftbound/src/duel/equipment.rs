//! Target declarations and committed attachments for built-in Equip abilities.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::AttachmentEligibility;

use super::*;
use crate::duel::gear_activations::{ActivationPrice, EquipPrice};

pub const SELECT_EQUIPMENT_HOST: u16 = 0x287;
pub const SELECT_EMPOWER_COST: u16 = 0x28a;
pub const SELECT_EQUIPMENT_RECYCLE: u16 = 0x28b;
pub const SELECT_ACTIVATION_TARGET: u16 = 0x28e;
pub const SELECT_ACTIVATION_EXHAUST_COST: u16 = 0x28f;
pub const SELECT_EQUIPMENT_POWER: u16 = 0x2d0;
pub const SELECT_EQUIPMENT_EXHAUST: u16 = 0x2d1;

#[derive(Clone)]
pub(super) struct EmpowerCostBallot {
    request: NonZeroU32,
    choice: GearActivationOption,
    window: Window,
    prices: Vec<ActivationPrice>,
}

impl EmpowerCostBallot {
    pub(super) const fn source(&self) -> EntityRef {
        self.choice.source
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::EmpowerCost {
            request: self.request,
            actor: self.choice.actor,
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (viewer == self.choice.actor && current).then_some(self.request)
    }
}

#[derive(Clone)]
pub(super) struct EquipmentBallot {
    request: NonZeroU32,
    choice: GearActivationOption,
    window: Window,
    actions: Vec<ActionSpec>,
    stage: EquipmentStage,
}

#[derive(Clone, Copy)]
enum EquipmentStage {
    Host,
    Destination(EntityRef),
    Cost { target: Option<EntityRef> },
}

pub(super) struct EquipmentCostSelection {
    choice: GearActivationOption,
    target: Option<EntityRef>,
    selected: Vec<EntityRef>,
    price: Option<EquipPrice>,
}

impl EquipmentBallot {
    pub(super) const fn source(&self) -> EntityRef {
        self.choice.source
    }

    pub(super) const fn selected_host(&self) -> Option<EntityRef> {
        match self.stage {
            EquipmentStage::Host => None,
            EquipmentStage::Destination(target) => Some(target),
            EquipmentStage::Cost { target } => target,
        }
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        if matches!(self.stage, EquipmentStage::Cost { .. }) {
            PriorityPrompt::EquipmentCost {
                request: self.request,
                actor: self.choice.actor,
            }
        } else {
            PriorityPrompt::EquipmentHost {
                request: self.request,
                actor: self.choice.actor,
            }
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (viewer == self.choice.actor
            && current
            && matches!(
                self.stage,
                EquipmentStage::Host | EquipmentStage::Destination(_)
            ))
        .then_some(self.request)
    }

    pub(super) fn visible_cost_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (viewer == self.choice.actor
            && current
            && matches!(self.stage, EquipmentStage::Cost { .. }))
        .then_some(self.request)
    }
}

impl DuelObservation<'_> {
    pub const fn equipment_host_request(&self) -> Option<NonZeroU32> {
        self.equipment_host_request
    }

    pub const fn empower_cost_request(&self) -> Option<NonZeroU32> {
        self.empower_cost_request
    }

    pub const fn equipment_cost_request(&self) -> Option<NonZeroU32> {
        self.equipment_cost_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn recall_unattached_equipment(&mut self) -> Result<()> {
        let Some(relation) = self.rules.action_observers.attached else {
            return Ok(());
        };
        let Some(gear_type) = self.rules.symbols.card_type_gear else {
            return Ok(());
        };
        let deploy = self.rules.symbols.kw_deploy;
        let fast_printed_types = !self.board.has_copy_layer()
            && (self.board.op_mask_value() & tcg_core::derived::OP_TYPES) == 0;
        let board = self.view();
        let zones = self.zones();
        // CR 107.1.c.1, 149.3 and 718.5.e–g. Control of the host and
        // equipment are independent. An attached card follows its host even
        // into the other base. Any non-Deploy, non-Unit, unattached Gear away
        // from its controller's base is recalled at cleanup.
        let bases = (0..self.world().seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| zones.owned(seat, SeatZone::Base));
        let returning: Vec<_> = self
            .fields
            .iter()
            .take(self.field_count())
            .map(|field| field.site)
            .chain(bases)
            .flat_map(|zone| self.world().members(zone).into_iter().flatten())
            .filter_map(|&id| {
                if fast_printed_types {
                    let state = self.world().entity(id)?;
                    let card = self.pack.cards.get(state.definition.0 as usize)?;
                    if !crate::has_type(card, gear_type) {
                        return None;
                    }
                }
                let gear = self.world().bind_entity(id)?;
                if (!fast_printed_types && board.has_card_type(gear, gear_type) != Some(true))
                    || self.is_unit(gear)
                    || deploy.is_some_and(|kw| board.has_keyword(gear, kw) == Some(true))
                {
                    return None;
                }
                let host = self.facts.relation_target(relation, gear);
                if host.is_some_and(|host| self.attachment_live(gear, host)) {
                    return None;
                }
                let base = zones.owned(board.controller(gear)?, SeatZone::Base)?;
                (self.entity_zone(gear) != Some(base)).then_some((gear, host, base))
            })
            .collect();
        if returning.is_empty() {
            return Ok(());
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        for &(gear, _, base) in &returning {
            if let Err(error) =
                crate::combat_apply::move_to(world, gear, base, IncarnationChange::Preserve)
            {
                world.rollback(mark)?;
                return Err(error.into());
            }
        }
        world.commit(mark)?;
        for (gear, previous, _) in returning {
            if let Some(previous) = previous {
                self.facts.set_relation(relation, gear, previous, false);
            }
            self.facts.attached_this_turn.remove(&gear);
        }
        self.refresh_witness_layers()?;
        self.rebuild_observers(None)
    }

    pub(super) fn move_host_attachments(
        &mut self,
        host: EntityRef,
        destination: ZoneId,
    ) -> Result<()> {
        if !self.is_board_zone(destination) {
            return Ok(());
        }
        let Some(relation) = self.rules.action_observers.attached else {
            return Ok(());
        };
        let moving: Vec<_> = self
            .facts
            .related_sources(relation, host)
            .filter(|&gear| {
                self.entity_zone(gear)
                    .is_some_and(|from| from != destination && self.is_board_zone(from))
            })
            .collect();
        if moving.is_empty() {
            return Ok(());
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        for gear in moving {
            if let Err(error) =
                crate::combat_apply::move_to(world, gear, destination, IncarnationChange::Preserve)
            {
                world.rollback(mark)?;
                return Err(error.into());
            }
        }
        world.commit(mark)?;
        self.refresh_witness_layers()?;
        Ok(())
    }

    pub(super) fn empower_cost_ballot(&self) -> Option<&EmpowerCostBallot> {
        let ProjectedChoice::EmpowerCost(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == ballot.window).then_some(ballot)
    }

    pub(super) fn equipment_ballot(&self) -> Option<&EquipmentBallot> {
        let ProjectedChoice::EquipmentHost(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == ballot.window).then_some(ballot)
    }

    pub(super) fn select_gear_activation(
        &mut self,
        choice: GearActivationOption,
    ) -> Result<PrioritySubmission> {
        if self.rules.granted_equipment.handles(choice.slot) {
            return self.select_granted_attachment(choice);
        }
        let (prices, donors, card_cost) = self.activation_selection_details(choice)?;
        if let Some(prices) = prices {
            let request = self.next_priority_request()?;
            let actions = prices
                .iter()
                .map(|price| {
                    Ok::<_, std::num::TryFromIntError>(ActionSpec {
                        kind: SELECT_EMPOWER_COST,
                        subject: Some(choice.source),
                        aux: u16::try_from(price.energy)?,
                        cost_ref: u16::try_from(price.power)?,
                        ..ActionSpec::default()
                    })
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            self.rebuild_observers(Some(ProjectionBallot {
                active: choice.actor,
                schema: ChoiceSchema::Option,
                actions: &actions,
            }))?;
            self.priority_sequence = request.get();
            self.projected_choice = ProjectedChoice::EmpowerCost(EmpowerCostBallot {
                request,
                choice,
                window: self.turn.priority().window(),
                prices,
            });
            return Ok(PrioritySubmission::EmpowerCost(request));
        }
        let Some(candidates) = self.activation_targets(choice)? else {
            if let Some(donors) = donors {
                return self.publish_activation_exhaust_cost(choice, None, donors);
            }
            if let Some(discard) = card_cost {
                let kind = if discard.is_recycle() {
                    SELECT_EQUIPMENT_RECYCLE
                } else {
                    DISCARD_TRIGGER_FEE
                };
                return self.publish_equipment_ballot(
                    choice,
                    EquipmentStage::Cost { target: None },
                    ChoiceSchema::Set {
                        min: discard.count,
                        max: discard.count,
                    },
                    discard
                        .candidates
                        .into_iter()
                        .map(|card| ActionSpec {
                            kind,
                            subject: Some(card),
                            ..ActionSpec::default()
                        })
                        .collect(),
                );
            }
            let id = self.activate_gear(choice)?;
            self.invalidate_priority_ballot();
            return Ok(PrioritySubmission::Activation(id));
        };
        if candidates.is_empty() {
            return Err(BallotError::StaleRequest.into());
        }
        let pair = self.activation_uses_pair(choice);
        let kind = if donors.is_some() || pair {
            SELECT_ACTIVATION_TARGET
        } else {
            SELECT_EQUIPMENT_HOST
        };
        let actions = candidates
            .into_iter()
            .map(|host| {
                Ok(ActionSpec {
                    kind,
                    subject: Some(host),
                    cost_ref: self.activation_target_tax(choice, host)?,
                    ..ActionSpec::default()
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let schema = if pair {
            ChoiceSchema::Set { min: 2, max: 2 }
        } else {
            ChoiceSchema::Option
        };
        self.publish_equipment_ballot(choice, EquipmentStage::Host, schema, actions)
    }

    fn publish_equipment_ballot(
        &mut self,
        choice: GearActivationOption,
        stage: EquipmentStage,
        schema: ChoiceSchema,
        actions: Vec<ActionSpec>,
    ) -> Result<PrioritySubmission> {
        if actions.is_empty() {
            return Err(BallotError::StaleRequest.into());
        }
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: choice.actor,
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::EquipmentHost(EquipmentBallot {
            request,
            choice,
            actions,
            window: self.turn.priority().window(),
            stage,
        });
        Ok(match stage {
            EquipmentStage::Host | EquipmentStage::Destination(_) => {
                PrioritySubmission::EquipmentHost(request)
            }
            EquipmentStage::Cost { .. } => PrioritySubmission::EquipmentCost(request),
        })
    }

    fn publish_activation_exhaust_cost(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        donors: Vec<EntityRef>,
    ) -> Result<PrioritySubmission> {
        self.publish_equipment_ballot(
            choice,
            EquipmentStage::Cost { target },
            ChoiceSchema::Set { min: 1, max: 1 },
            donors
                .into_iter()
                .map(|donor| ActionSpec {
                    kind: SELECT_ACTIVATION_EXHAUST_COST,
                    subject: Some(donor),
                    ..ActionSpec::default()
                })
                .collect(),
        )
    }

    pub fn submit_empower_cost(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainId> {
        let ballot = self
            .empower_cost_ballot()
            .filter(|ballot| ballot.request == response.request)
            .ok_or(BallotError::StaleRequest)?;
        let choice = ballot.choice;
        if actor != choice.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let index = usize::from(response.option);
        let price = *ballot.prices.get(index).ok_or(BallotError::InvalidOption)?;
        let observer = &self.entry.observers[usize::from(actor.index())];
        if !observer.is_current(self.world())
            || observer
                .observe_view()
                .candidates
                .and_then(|options| options.get(index))
                .is_none_or(|candidate| {
                    (
                        candidate.kind,
                        u32::from(candidate.aux),
                        u32::from(candidate.cost_ref),
                    ) != (SELECT_EMPOWER_COST, price.energy, price.power)
                        || candidate
                            .subject
                            .and_then(|handle| observer.resolve_handle(self.world(), handle))
                            != Some(choice.source)
                })
        {
            return Err(BallotError::StaleProjection.into());
        }
        let id = self.activate_with_election(choice, None, Some(price))?;
        self.invalidate_priority_ballot();
        Ok(id)
    }

    pub fn submit_equipment_host(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainId> {
        let choice = self
            .equipment_ballot()
            .filter(|ballot| {
                ballot.request == response.request
                    && matches!(
                        ballot.stage,
                        EquipmentStage::Host | EquipmentStage::Destination(_)
                    )
            })
            .ok_or(BallotError::StaleRequest)?
            .choice;
        if self.activation_card_cost(choice)?.is_some()
            || self.has_equip_price_election(choice)?
            || self.activation_exhaust_donors(choice)?.is_some()
        {
            return Err(BallotError::InvalidOption.into());
        }
        match self.submit_equipment_host_choice(actor, response)? {
            PrioritySubmission::Activation(id) => Ok(id),
            _ => Err(BallotError::InvalidOption.into()),
        }
    }

    pub fn submit_equipment_target_pair(
        &mut self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<PrioritySubmission> {
        let ballot = self
            .equipment_ballot()
            .filter(|b| {
                b.request == response.request
                    && matches!(b.stage, EquipmentStage::Host)
                    && self.activation_uses_pair(b.choice)
            })
            .ok_or(BallotError::StaleRequest)?;
        let choice = ballot.choice;
        if actor != choice.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let [first, second] = response.options else {
            return Err(BallotError::InvalidOption.into());
        };
        if first >= second {
            return Err(BallotError::InvalidOption.into());
        }
        let observer = &self.entry.observers[usize::from(actor.index())];
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let resolve = |rank: u16| {
            let index = usize::from(rank);
            let action = ballot
                .actions
                .get(index)
                .ok_or(BallotError::InvalidOption)?;
            observer
                .observe_view()
                .candidates
                .and_then(|c| c.get(index))
                .filter(|c| c.kind == action.kind && c.cost_ref == action.cost_ref)
                .and_then(|c| c.subject)
                .and_then(|handle| observer.resolve_handle(self.world(), handle))
                .filter(|&object| Some(object) == action.subject)
                .ok_or(BallotError::StaleProjection)
        };
        let targets = [resolve(*first)?, resolve(*second)?];
        let id = self.activate_with_object_cost(choice, None, None, &targets)?;
        self.invalidate_priority_ballot();
        self.capture_announced_targets(id, actor)?;
        Ok(PrioritySubmission::Activation(id))
    }

    pub fn submit_equipment_host_choice(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        let ballot = self
            .equipment_ballot()
            .filter(|ballot| {
                ballot.request == response.request
                    && matches!(
                        ballot.stage,
                        EquipmentStage::Host | EquipmentStage::Destination(_)
                    )
            })
            .ok_or(BallotError::StaleRequest)?;
        let choice = ballot.choice;
        if actor != choice.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let index = usize::from(response.option);
        let action = ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let observer = &self.entry.observers[usize::from(actor.index())];
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let host = observer
            .observe_view()
            .candidates
            .and_then(|actions| actions.get(index))
            .filter(|candidate| {
                candidate.kind == action.kind && candidate.cost_ref == action.cost_ref
            })
            .and_then(|candidate| candidate.subject)
            .and_then(|subject| observer.resolve_handle(self.world(), subject))
            .filter(|&host| Some(host) == action.subject)
            .ok_or(BallotError::StaleProjection)?;
        if let EquipmentStage::Destination(target) = ballot.stage {
            let id = self.activate_with_object_cost(choice, Some(target), None, &[host])?;
            self.invalidate_priority_ballot();
            self.capture_announced_targets(id, actor)?;
            return Ok(PrioritySubmission::Activation(id));
        }
        if self.chooses_battlefield_from_base(choice, host) {
            let actions = self
                .battlefield_sources()
                .map(|field| ActionSpec {
                    kind: SELECT_ACTIVATION_TARGET,
                    subject: Some(field.card),
                    ..Default::default()
                })
                .collect();
            return self.publish_equipment_ballot(
                choice,
                EquipmentStage::Destination(host),
                ChoiceSchema::Option,
                actions,
            );
        }
        if let Some(mut donors) = self.activation_exhaust_donors(choice)? {
            if self.requires_distinct_donor(choice) {
                donors.retain(|&donor| donor != host);
            }
            return self.publish_activation_exhaust_cost(choice, Some(host), donors);
        }
        let ballot = if let Some(prices) = self.equip_prices(choice, host, false)? {
            let actions = prices
                .into_iter()
                .map(|price| match price {
                    EquipPrice::Power => ActionSpec {
                        kind: SELECT_EQUIPMENT_POWER,
                        cost_ref: u16::try_from(choice.power).unwrap_or(u16::MAX),
                        ..ActionSpec::default()
                    },
                    EquipPrice::Exhaust(unit) => ActionSpec {
                        kind: SELECT_EQUIPMENT_EXHAUST,
                        subject: Some(unit),
                        ..ActionSpec::default()
                    },
                })
                .collect::<Vec<_>>();
            Some((ChoiceSchema::Option, actions))
        } else if let Some(recycle) = self.activation_card_cost(choice)? {
            let actions = recycle
                .candidates
                .into_iter()
                .map(|card| ActionSpec {
                    kind: SELECT_EQUIPMENT_RECYCLE,
                    subject: Some(card),
                    ..ActionSpec::default()
                })
                .collect::<Vec<_>>();
            Some((
                ChoiceSchema::Set {
                    min: recycle.count,
                    max: recycle.count,
                },
                actions,
            ))
        } else {
            None
        };
        if let Some((schema, actions)) = ballot {
            return self.publish_equipment_ballot(
                choice,
                EquipmentStage::Cost { target: Some(host) },
                schema,
                actions,
            );
        }
        let id = self.activate_gear_with_target(choice, Some(host))?;
        self.invalidate_priority_ballot();
        self.capture_announced_targets(id, actor)?;
        Ok(PrioritySubmission::Activation(id))
    }

    pub fn submit_equipment_cost(
        &mut self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<ChainId> {
        match self.submit_equipment_cost_choice(actor, response)? {
            PrioritySubmission::Activation(id) => Ok(id),
            _ => Err(BallotError::InvalidOption.into()),
        }
    }

    pub(super) fn submit_equipment_cost_choice(
        &mut self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<PrioritySubmission> {
        let EquipmentCostSelection {
            choice,
            target,
            selected,
            price,
        } = self.bind_equipment_cost(actor, response)?;
        let payment = self.activate_equipment_payment(choice, target, None, &selected, price)?;
        if let PrioritySubmission::Activation(id) = payment {
            self.invalidate_priority_ballot();
            self.capture_announced_targets(id, actor)?;
        }
        Ok(payment)
    }

    pub(super) fn bind_equipment_cost(
        &self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<EquipmentCostSelection> {
        let ballot = self
            .equipment_ballot()
            .filter(|ballot| ballot.request == response.request)
            .ok_or(BallotError::StaleRequest)?;
        let EquipmentStage::Cost { target } = ballot.stage else {
            return Err(BallotError::StaleRequest.into());
        };
        if actor != ballot.choice.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let observer = &self.entry.observers[usize::from(actor.index())];
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let candidates = observer
            .observe_view()
            .candidates
            .ok_or(BallotError::StaleProjection)?;
        let mut selected = Vec::with_capacity(response.options.len());
        let mut price = None;
        for &index in response.options {
            let index = usize::from(index);
            let action = ballot
                .actions
                .get(index)
                .ok_or(BallotError::InvalidOption)?;
            let candidate = candidates
                .get(index)
                .filter(|candidate| {
                    candidate.kind == action.kind && candidate.cost_ref == action.cost_ref
                })
                .ok_or(BallotError::StaleProjection)?;
            let visible = candidate
                .subject
                .and_then(|handle| observer.resolve_handle(self.world(), handle));
            if visible != action.subject {
                return Err(BallotError::StaleProjection.into());
            }
            if matches!(
                action.kind,
                SELECT_EQUIPMENT_RECYCLE | SELECT_ACTIVATION_EXHAUST_COST | DISCARD_TRIGGER_FEE
            ) && let Some(card) = visible
            {
                if selected.contains(&card) {
                    return Err(BallotError::InvalidOption.into());
                }
                selected.push(card);
            } else if response.options.len() != 1 {
                return Err(BallotError::InvalidOption.into());
            } else {
                price = match action.kind {
                    SELECT_EQUIPMENT_POWER => Some(EquipPrice::Power),
                    SELECT_EQUIPMENT_EXHAUST => Some(EquipPrice::Exhaust(
                        visible.ok_or(BallotError::StaleProjection)?,
                    )),
                    _ => return Err(BallotError::InvalidOption.into()),
                };
            }
        }
        Ok(EquipmentCostSelection {
            choice: ballot.choice,
            target,
            selected,
            price,
        })
    }

    pub(super) fn attachment_live(&self, gear: EntityRef, host: EntityRef) -> bool {
        self.rules
            .action_observers
            .attached
            .is_some_and(|relation| self.facts.relation_target(relation, gear) == Some(host))
            && self.entity_zone(gear).is_some_and(|zone| {
                self.is_board_zone(zone) && self.entity_zone(host) == Some(zone)
            })
    }

    pub(super) fn capture_attached_ending(&mut self, actor: SeatId) -> Result<()> {
        use tcg_ir::trigger_spec::TriggerCapture;

        if !self.facts.has_related() {
            return Ok(());
        }
        let (Some(relation), Some(kind)) = (
            self.rules.action_observers.attached,
            self.event_kind("ending_step"),
        ) else {
            return Ok(());
        };
        let mut captured = Vec::new();
        for gear in self.view().entities() {
            let Some(host) = self.facts.relation_target(relation, gear) else {
                continue;
            };
            if self.controller(host) != Some(actor) || !self.attachment_live(gear, host) {
                continue;
            }
            let event = board_event(kind, actor, Some(host));
            for capture in self.rules.triggers.capture_filtered(
                self.world(),
                &self.view(),
                &event,
                actor,
                |_, _| 0,
                |candidate| candidate == gear,
            )? {
                if self.rules.triggers.declaration(&capture)?.capture
                    == TriggerCapture::SubjectAsSourceWithDonor
                {
                    captured.push(capture);
                }
            }
        }
        self.append_trigger_captures(captured)?;
        Ok(())
    }

    pub(super) fn detach_equipment(
        &mut self,
        actor: SeatId,
        relation: u32,
        gear: EntityRef,
        host: EntityRef,
    ) -> Result<VmOutcome> {
        if self.rules.action_observers.attached != Some(relation)
            || self.facts.relation_target(relation, gear) != Some(host)
            || !self.attachment_live(gear, host)
        {
            return Ok(applied(0, None));
        }
        self.facts.set_relation(relation, gear, host, false);
        if let Err(error) = self.refresh_witness_layers() {
            self.facts.set_relation(relation, gear, host, true);
            return Err(error);
        }
        self.facts.attached_this_turn.remove(&gear);
        self.board_resolution.affects_lethality(actor);
        self.rebuild_observers(None)?;
        Ok(applied(1, self.entity_zone(gear)))
    }

    pub(super) fn apply_attachment(
        &mut self,
        actor: SeatId,
        relation: u32,
        gear: EntityRef,
        host: EntityRef,
        eligibility: AttachmentEligibility,
    ) -> Result<VmOutcome> {
        if eligibility != AttachmentEligibility::Eligible
            || gear == host
            || self.is_unit(gear)
            || self.rules.action_observers.attached != Some(relation)
        {
            return Ok(applied(0, None));
        }
        let (Some(from), Some(destination)) = (self.entity_zone(gear), self.entity_zone(host))
        else {
            return Ok(applied(0, None));
        };
        if !self.is_board_zone(from) || !self.is_board_zone(destination) {
            return Ok(applied(0, None));
        }
        if self.facts.relation_target(relation, gear) == Some(host) {
            return Ok(applied(0, None));
        }
        if from != destination {
            crate::combat_apply::move_to(
                &mut self.entry.world,
                gear,
                destination,
                IncarnationChange::Preserve,
            )?;
        }
        if let Some(previous) = self.facts.relation_target(relation, gear) {
            self.facts.set_relation(relation, gear, previous, false);
        }
        self.equipment_copies.forget_gear(gear);
        self.facts.set_relation(relation, gear, host, true);
        self.snapshot_host_text(gear, host)?;
        self.facts.attached_this_turn.insert(gear);
        self.refresh_witness_layers()?;
        self.board_resolution.affects_lethality(actor);
        self.record_stat_change_cause();
        self.observe_causal_modify_explicit(false, actor, gear, None, host);
        self.rebuild_observers(None)?;
        // The Equipment tag still applies while the attached card's Equip
        // ability is inactive. The attaching player may differ from the host's controller.
        if let Some(kind) = self.event_kind("equipment_attached")
            && let Some(controller) = self.controller(host)
            && self
                .card_definition(gear)
                .and_then(|id| self.pack.cards.get(id.0 as usize))
                .and_then(|card| crate::board_view::printed_list(self.pack, card, "tags"))
                .is_some_and(|tags| tags.contains(&"Equipment"))
        {
            let mut event = self.caused_board_event(kind, actor, None, Some(gear));
            event.payload.subject = Some(TriggerSubject {
                object: host,
                controller,
            });
            self.capture_event(&event, |_, _| 0)?;
        }
        self.observe_live_static_modifiers();
        Ok(applied(1, Some(destination)))
    }
}
