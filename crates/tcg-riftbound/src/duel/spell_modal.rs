use crate::spells::{PreparedModalSpell, SpellModalBallot, SpellModalProgress, SpellModalResponse};

use super::*;

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub(super) fn spell_modal(&self) -> Option<&SpellModalBallot> {
        let ProjectedChoice::SpellModal(ballot) = &self.projected_choice else {
            return None;
        };
        (ballot.window() == self.turn.priority().window() && self.pending_triggers.is_empty())
            .then_some(ballot)
    }

    pub(super) fn publish_spell_modal(
        &mut self,
        ballot: SpellModalBallot,
    ) -> Result<PrioritySubmission> {
        let request = ballot.request();
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellModal(Box::new(ballot));
        Ok(PrioritySubmission::SpellModal(request))
    }

    pub fn submit_spell_modal(
        &mut self,
        actor: SeatId,
        response: SpellModalResponse<'_>,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let ProjectedChoice::SpellModal(ballot) = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let request = self.next_priority_request()?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self.board.spells(BoardServices {
            history,
            resources: None,
            facts: &self.facts,
        });
        let step = self.rules.spells.declare_modal(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            ballot,
            cache,
            response,
            request,
        )?;
        drop(board);
        match step {
            SpellModalProgress::Choice(ballot) => self.publish_spell_modal(ballot),
            SpellModalProgress::Ready(prepared) => self.commit_modal_spell(&prepared),
        }
    }

    fn commit_modal_spell(&mut self, prepared: &PreparedModalSpell) -> Result<PrioritySubmission> {
        let actor = prepared.actor();
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self.board.spells(BoardServices {
            history,
            resources: None,
            facts: &self.facts,
        });
        let id = self.rules.spells.cast_modal(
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
        Ok(PrioritySubmission::Spell(id))
    }
}
