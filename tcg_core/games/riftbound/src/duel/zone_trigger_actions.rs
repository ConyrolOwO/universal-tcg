use tcg_core::observation::entity_visible_to;

use crate::triggers::{
    target_ballot::{
        TriggerPlacementWindow, TriggerTargetError, TriggerTargetRequest, TriggerTargetResponse,
    },
    zone_ballot::{
        DeclaredField, ZoneTargetStage, ZoneTriggerAnswer, ZoneTriggerBallot, ZoneTriggerContext,
        deflect::{DeflectAnswer, DeflectBallot, DeflectFunds, DeflectOffer},
        return_choice::{ReturnChoiceContext, ReturnUnitBallot},
    },
};

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZoneTriggerStep {
    Field,
    Unit,
    Deflect,
    Return,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZoneTriggerPrompt {
    pub request: NonZeroU32,
    pub actor: SeatId,
    pub step: ZoneTriggerStep,
}

#[derive(Clone)]
pub(super) enum ZoneTriggerChoice {
    Declare(ZoneTriggerBallot),
    Deflect(DeflectBallot),
    Return(ReturnUnitBallot),
}

impl ZoneTriggerChoice {
    pub(super) fn prompt(&self) -> ZoneTriggerPrompt {
        match self {
            Self::Declare(ballot) => {
                let request = ballot.request();
                ZoneTriggerPrompt {
                    request: request.request,
                    actor: request.chooser,
                    step: match ballot.stage() {
                        ZoneTargetStage::Zone => ZoneTriggerStep::Field,
                        ZoneTargetStage::Unit => ZoneTriggerStep::Unit,
                    },
                }
            }
            Self::Deflect(ballot) => ZoneTriggerPrompt {
                request: ballot.request().request,
                actor: ballot.request().chooser,
                step: ZoneTriggerStep::Deflect,
            },
            Self::Return(ballot) => ZoneTriggerPrompt {
                request: ballot.request(),
                actor: ballot.actor(),
                step: ZoneTriggerStep::Return,
            },
        }
    }

    fn projection(&self) -> ProjectionBallot<'_> {
        match self {
            Self::Declare(ballot) => ballot.projection(),
            Self::Deflect(ballot) => ballot.projection(),
            Self::Return(ballot) => ballot.projection(),
        }
    }
}

impl DuelObservation<'_> {
    pub fn zone_trigger(&self) -> Option<ZoneTriggerPrompt> {
        self.zone_trigger
    }

    pub fn declared_chain_fields(&self) -> impl Iterator<Item = (ChainId, ZoneId)> + '_ {
        self.chain.iter().filter_map(|entry| match &entry.payload {
            Item::Trigger { prepared, .. } => prepared
                .declared_field()
                .map(|field| (entry.id, field.zone)),
            _ => None,
        })
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn zone_trigger_choice(&self) -> Option<&ZoneTriggerChoice> {
        let ProjectedChoice::TriggerZone(choice) = &self.projected_choice else {
            return None;
        };
        match (choice.as_ref(), self.turn.priority().window()) {
            (
                ZoneTriggerChoice::Declare(_) | ZoneTriggerChoice::Deflect(_),
                Window::PlacingTriggers,
            )
            | (ZoneTriggerChoice::Return(_), Window::Resolving(_)) => Some(choice),
            _ => None,
        }
    }

    pub(super) fn open_sole_zone_trigger(&mut self) -> Result<Option<PriorityPrompt>> {
        let (index, chooser) = {
            let mut options = self.trigger_placement_options();
            let (Some(index), None) = (options.next(), options.next()) else {
                return Ok(None);
            };
            let captured = &self.pending_triggers[index];
            if !captured.has_declaration()
                || self
                    .rules
                    .triggers
                    .declaration(captured)?
                    .zone_target
                    .is_none()
            {
                return Ok(None);
            }
            (index, captured.chooser)
        };
        self.open_zone_trigger(chooser, index)
    }

    /// Select an APNAP capture for a staged field and Unit declaration.
    pub fn open_zone_trigger(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
        if self.zone_trigger_choice().is_some()
            || self.targeted_trigger().is_some()
            || self.opponent_trigger().is_some()
        {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        let request = TriggerTargetRequest {
            request: self.next_priority_request()?,
            index,
            chooser,
        };
        let view = self.view();
        let fields = self.zone_trigger_fields();
        let context = self.zone_trigger_context(&view, &fields[..self.field_count()]);
        let ballot = ZoneTriggerBallot::offer(
            &self.rules.triggers,
            &context,
            request,
            |seat, card, location, zone| self.private_visibility(seat, card, location, zone),
        )?;
        if let Some(ballot) = ballot {
            return Ok(Some(
                self.publish_zone_choice(ZoneTriggerChoice::Declare(ballot))?,
            ));
        }
        self.remove_unavailable_trigger(index)?;
        Ok(None)
    }

    /// Authenticate one field, Unit or fee option using the chooser's latest view.
    pub fn submit_zone_trigger(
        &mut self,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<TriggerTargetSubmission> {
        let choice = self
            .zone_trigger_choice()
            .ok_or(TriggerTargetError::StaleRequest)?;
        let observer = self
            .entry
            .observers
            .get(usize::from(chooser.index()))
            .ok_or(TriggerTargetError::WrongSeat)?;
        let view = self.view();
        let fields = self.zone_trigger_fields();
        let context = self.zone_trigger_context(&view, &fields[..self.field_count()]);
        let deflect = self.rules.symbols.kw_deflect;
        let funds = DeflectFunds {
            runes: &self.rules.runes,
            pools: &self.resources,
            effective_amount: &|_, target| view.effective_deflect(target, deflect?),
        };
        match choice {
            ZoneTriggerChoice::Declare(ballot) => {
                let request = ballot.request();
                match ballot.bind(
                    &self.rules.triggers,
                    &context,
                    observer,
                    chooser,
                    response,
                    |seat, card, location, zone| {
                        self.private_visibility(seat, card, location, zone)
                    },
                )? {
                    ZoneTriggerAnswer::Field(field) => {
                        let ballot = field.into_unit_ballot(
                            self.next_priority_request()?,
                            &self.rules.triggers,
                            &context,
                            &funds,
                        )?;
                        Ok(TriggerTargetSubmission::Choice(
                            self.publish_zone_choice(ZoneTriggerChoice::Declare(ballot))?,
                        ))
                    }
                    ZoneTriggerAnswer::Unit(selection) => {
                        let next = TriggerTargetRequest {
                            request: self.next_priority_request()?,
                            ..request
                        };
                        match DeflectBallot::offer(
                            &self.rules.triggers,
                            &context,
                            &funds,
                            next,
                            selection,
                        )? {
                            DeflectOffer::Free(prepared) => {
                                let chain =
                                    self.finish_prepared_trigger(request.index, Some(prepared))?;
                                self.finish_targeted_trigger(chain)
                            }
                            DeflectOffer::Unaffordable => {
                                self.remove_unavailable_trigger(request.index)
                            }
                            DeflectOffer::Choice(ballot) => Ok(TriggerTargetSubmission::Choice(
                                self.publish_zone_choice(ZoneTriggerChoice::Deflect(ballot))?,
                            )),
                        }
                    }
                    ZoneTriggerAnswer::Unavailable => {
                        self.remove_unavailable_trigger(request.index)
                    }
                }
            }
            ZoneTriggerChoice::Deflect(ballot) => {
                let index = ballot.request().index;
                match ballot.bind(
                    &self.rules.triggers,
                    &context,
                    &funds,
                    observer,
                    chooser,
                    response,
                )? {
                    DeflectAnswer::Declined => self.remove_unavailable_trigger(index),
                    DeflectAnswer::Pay(payment) => {
                        let paid = payment.commit(
                            &mut self.entry.world,
                            &mut self.resources,
                            &self.rules.runes,
                            observer,
                            self.turn.priority(),
                        )?;
                        let chain = self.finish_prepared_trigger(index, Some(paid.prepared))?;
                        self.finish_targeted_trigger(chain)
                    }
                }
            }
            ZoneTriggerChoice::Return(_) => Err(TriggerTargetError::StaleRequest.into()),
        }
    }

    pub fn submit_zone_return(
        &mut self,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<ChainProgress> {
        let Some(ZoneTriggerChoice::Return(ballot)) = self.zone_trigger_choice() else {
            return Err(TriggerTargetError::StaleRequest.into());
        };
        let observer = self
            .entry
            .observers
            .get(usize::from(chooser.index()))
            .ok_or(TriggerTargetError::WrongSeat)?;
        let (ticket, answer) = ballot.bind(
            &self.entry.world,
            self.turn.priority().window(),
            observer,
            chooser,
            response,
        )?;
        self.resume_effect(ticket, chooser, &answer)
    }

    pub(super) fn zone_trigger_has_targets(&self, capture: &CapturedTrigger) -> Result<bool> {
        let view = self.view();
        for field in self.battlefield_sources().map(DeclaredField::from) {
            let targets = self
                .rules
                .triggers
                .zone_target_offers(capture, &view, field)?;
            if targets.iter().any(|&target| {
                entity_visible_to(
                    &self.entry.world,
                    capture.chooser,
                    target,
                    |seat, card, location, zone| {
                        self.private_visibility(seat, card, location, zone)
                    },
                )
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn sync_zone_return(&mut self, progress: &Progress) -> Result<()> {
        let Progress::NeedChoice(vm) = progress else {
            return self.clear_zone_return();
        };
        if matches!(
            self.zone_trigger_choice(),
            Some(ZoneTriggerChoice::Return(_))
        ) {
            return Ok(());
        }
        let Some(entry) = self.turn.priority().chain().last() else {
            return Ok(());
        };
        let Item::Trigger { prepared, declared } = &entry.payload else {
            return Ok(());
        };
        let (Some(field), &[unit]) = (prepared.declared_field(), declared.as_slice()) else {
            return Ok(());
        };
        let request = self.next_priority_request()?;
        let ballot = ReturnUnitBallot::offer(
            self.pack,
            &self.entry.world,
            self.turn.priority().window(),
            ReturnChoiceContext {
                item: entry.id,
                actor: prepared.capture.origin.actor,
                field,
                unit,
            },
            vm,
            request,
        )?;
        if let Some(ballot) = ballot {
            self.publish_zone_choice(ZoneTriggerChoice::Return(ballot))?;
        }
        Ok(())
    }

    pub(super) fn clear_zone_return(&mut self) -> Result<()> {
        if matches!(
            &self.projected_choice,
            ProjectedChoice::TriggerZone(choice) if matches!(choice.as_ref(), ZoneTriggerChoice::Return(_))
        ) {
            self.invalidate_priority_ballot();
            self.rebuild_observers(None)?;
        }
        Ok(())
    }

    fn zone_trigger_fields(&self) -> [crate::setup::SelectedBattlefield; 3] {
        let [first, second] = self.entry.battlefields;
        [first, second, self.additional_battlefield.unwrap_or(first)]
    }

    fn zone_trigger_context<'a, H>(
        &'a self,
        host: &'a H,
        fields: &'a [crate::setup::SelectedBattlefield],
    ) -> ZoneTriggerContext<'a, H> {
        ZoneTriggerContext {
            world: &self.entry.world,
            host,
            placement: TriggerPlacementWindow {
                pending: &self.pending_triggers,
                active: self.trigger_placement_first(),
                window: self.turn.priority().window(),
            },
            zones: self.zones(),
            fields,
        }
    }

    fn publish_zone_choice(&mut self, choice: ZoneTriggerChoice) -> Result<PriorityPrompt> {
        let prompt = choice.prompt();
        self.rebuild_observers(Some(choice.projection()))?;
        self.priority_sequence = prompt.request.get();
        self.projected_choice = ProjectedChoice::TriggerZone(Box::new(choice));
        Ok(PriorityPrompt::TriggerZone(prompt))
    }
}
