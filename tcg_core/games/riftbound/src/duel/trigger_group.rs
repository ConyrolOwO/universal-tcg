use crate::triggers::{
    target_ballot::{TriggerTargetError, TriggerTargetRequest},
    target_group::TriggerTargetGroup,
    zone_ballot::deflect::{DeflectFunds, ZoneDeflectError},
};

use super::*;

pub use crate::triggers::target_group::TriggerTargetGroupResponse;

impl TriggerTargetGroup {
    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::TriggerTarget(trigger_actions::TriggerTargetPrompt {
            request: self.request.request,
            actor: self.request.chooser,
            stage: TriggerTargetStage::Target,
        })
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn targeted_trigger_group(&self) -> Option<&TriggerTargetGroup> {
        let ProjectedChoice::TriggerGroup(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::PlacingTriggers).then_some(ballot)
    }

    #[cfg(test)]
    pub(crate) fn has_per_location_trigger_targets(&self) -> bool {
        self.targeted_trigger_group()
            .is_some_and(TriggerTargetGroup::is_per_location)
    }

    pub(super) fn open_trigger_group(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<TriggerTargetSubmission>> {
        if let Some(ballot) = self.targeted_trigger_group() {
            if ballot.request.chooser != chooser {
                return Err(TriggerTargetError::WrongSeat.into());
            }
            if ballot.request.index != index {
                return Err(TriggerTargetError::StaleRequest.into());
            }
            return Ok(Some(TriggerTargetSubmission::Choice(ballot.prompt())));
        }
        self.make_trigger_group(chooser, index, false)
    }

    pub(super) fn open_paid_trigger_group(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<TriggerTargetSubmission> {
        self.make_trigger_group(chooser, index, true)?
            .ok_or_else(|| TriggerTargetError::Unsupported.into())
    }

    fn make_trigger_group(
        &mut self,
        chooser: SeatId,
        index: usize,
        after_fee: bool,
    ) -> Result<Option<TriggerTargetSubmission>> {
        let request = TriggerTargetRequest {
            request: self.next_priority_request()?,
            index,
            chooser,
        };
        let view = self.view();
        let deflect = pack_symbol(self.pack, "keyword", "Deflect");
        let funds = DeflectFunds {
            runes: &self.rules.runes,
            pools: &self.resources,
            effective_amount: &|_, target| view.effective_deflect(target, deflect?),
        };
        let zones = self.zones();
        let locations = (0..self.world().seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| zones.owned(seat, SeatZone::Base))
            .chain(zones.active_battlefields(self.world()));
        let Some(ballot) = TriggerTargetGroup::offer(
            &self.rules.triggers,
            &self.trigger_target_context(&view),
            request,
            |seat, entity, location, zone| self.private_visibility(seat, entity, location, zone),
            &funds,
            locations,
            after_fee,
        )?
        else {
            return Ok(None);
        };
        self.advance_trigger_group(ballot).map(Some)
    }

    fn advance_trigger_group(
        &mut self,
        mut ballot: TriggerTargetGroup,
    ) -> Result<TriggerTargetSubmission> {
        if ballot.is_per_location() {
            let view = self.view();
            let deflect = pack_symbol(self.pack, "keyword", "Deflect");
            let funds = DeflectFunds {
                runes: &self.rules.runes,
                pools: &self.resources,
                effective_amount: &|_, target| view.effective_deflect(target, deflect?),
            };
            if let Some((announcement, amount)) = ballot.next_location(
                &self.rules.triggers,
                &self.trigger_target_context(&view),
                &funds,
            )? {
                return self.commit_trigger_group(ballot.request.index, announcement, amount);
            }
        }
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = ballot.request.request.get();
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::TriggerGroup(ballot);
        Ok(TriggerTargetSubmission::Choice(prompt))
    }

    pub fn submit_trigger_target_group(
        &mut self,
        chooser: SeatId,
        response: TriggerTargetGroupResponse<'_>,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self
            .targeted_trigger_group()
            .ok_or(TriggerTargetError::StaleRequest)?;
        let observer = self
            .entry
            .observers
            .get(usize::from(chooser.index()))
            .ok_or(TriggerTargetError::WrongSeat)?;
        let index = ballot.request.index;
        if ballot.is_per_location() {
            let mut next = ballot.clone();
            next.bind_location(
                &self.trigger_target_context(&self.view()),
                observer,
                chooser,
                response,
            )?;
            next.request.request = self.next_priority_request()?;
            return self.advance_trigger_group(next);
        }
        let (announcement, amount) = ballot.bind(
            &self.trigger_target_context(&self.view()),
            observer,
            chooser,
            response,
        )?;
        // 普通赛事继续自动支付。显式会话保留已经绑定的整组目标，复用单体法盾的付款窗口。
        if self.rules.explicit_deflect
            && amount > 0
            && !self.pending_triggers[index].payment_required
        {
            let fee = TriggerTargetBallot::deflect(
                TriggerTargetRequest {
                    request: self.next_priority_request()?,
                    ..ballot.request
                },
                self.pending_triggers[index].clone(),
                announcement,
                amount,
                None,
            );
            return Ok(TriggerTargetSubmission::Choice(
                self.publish_trigger_targets(fee)?,
            ));
        }
        self.commit_trigger_group(index, announcement, amount)
    }

    fn commit_trigger_group(
        &mut self,
        index: usize,
        announcement: Announcement,
        amount: u16,
    ) -> Result<TriggerTargetSubmission> {
        let capture = self.pending_triggers[index].clone();
        if capture.payment_required {
            return self.continue_trigger_fee(index, announcement, amount);
        }
        let actor = capture.origin.actor;
        let source = capture.origin.source;
        let view = self.view();
        let prepared = self.rules.triggers.prepare(capture, &view, announcement)?;
        self.turn.priority().check_trigger_placement(actor)?;
        if amount > 0 {
            let deflect = pack_symbol(self.pack, "keyword", "Deflect");
            let funds = DeflectFunds {
                runes: &self.rules.runes,
                pools: &self.resources,
                effective_amount: &|_, target| view.effective_deflect(target, deflect?),
            };
            let payment = funds
                .quote(self.world(), actor, amount)
                .ok_or(ZoneDeflectError::Unaffordable)?;
            self.rules.runes.pay_trigger_cost(
                &mut self.entry.world,
                &mut self.resources,
                actor,
                source,
                &payment,
            )?;
        }
        let chain = self.finish_prepared_trigger(index, prepared)?;
        self.finish_targeted_trigger(chain)
    }
}
