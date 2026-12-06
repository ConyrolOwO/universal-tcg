use crate::spells::{
    OrderedStrikeGroupResponse, OrderedStrikeProgress, OrderedStrikeResponse, PreparedOrderedStrike,
};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn ordered_strike(&self) -> Option<&OrderedStrikeBallot> {
        match &self.projected_choice {
            ProjectedChoice::OrderedStrike { window, ballot }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn publish_ordered_strike(
        &mut self,
        ballot: OrderedStrikeBallot,
    ) -> Result<PrioritySubmission> {
        let request = ballot.request();
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::OrderedStrike {
            window: self.turn.priority().window(),
            ballot,
        };
        Ok(PrioritySubmission::OrderedStrike(request))
    }

    /// Bind the selected target for this role, then advance to the next role or announce.
    pub fn submit_ordered_strike(
        &mut self,
        actor: SeatId,
        response: OrderedStrikeResponse,
    ) -> Result<PrioritySubmission> {
        self.submit_ordered_strike_group(
            actor,
            OrderedStrikeGroupResponse {
                request: response.request,
                options: &[response.option],
            },
        )
    }

    pub fn submit_ordered_strike_group(
        &mut self,
        actor: SeatId,
        response: OrderedStrikeGroupResponse<'_>,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let ProjectedChoice::OrderedStrike { window, ballot } = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        if *window != self.turn.priority().window() {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let request = self.next_priority_request()?;
        let board = self.board.spells(BoardServices {
            history: self.turn.history(),
            resources: None,
            facts: &self.facts,
        });
        let progress = self.rules.spells.declare_ordered_strike_group(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            ballot,
            cache,
            response,
            request,
        )?;
        drop(board);
        match progress {
            OrderedStrikeProgress::Targets(next) => self.publish_ordered_strike(next),
            OrderedStrikeProgress::Ready(prepared) => Ok(PrioritySubmission::Spell(
                self.cast_ordered_strikes(&prepared)?,
            )),
        }
    }

    fn cast_ordered_strikes(&mut self, prepared: &PreparedOrderedStrike) -> Result<ChainId> {
        let actor = prepared.option().actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self.board.spells(BoardServices {
            history,
            resources: None,
            facts: &self.facts,
        });
        let id = self.rules.spells.cast_ordered_strikes(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            prepared,
        )?;
        drop(board);
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        if matches!(
            prepared.option().origin,
            crate::spells::SpellOrigin::Concealed { .. }
        ) {
            self.hidden.prune_moved(&self.entry.world);
            self.rebuild_observers(None)?;
        }
        Ok(id)
    }
}
