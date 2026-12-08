use crate::spells::{ChainSpellBallot, ChainSpellProgress, ChainSpellStage};

use super::*;

impl DuelObservation<'_> {
    pub const fn chain_spell_request(&self) -> Option<(NonZeroU32, ChainSpellStage)> {
        if let Some(ballot) = self.chain_spell {
            Some((ballot.request(), ballot.stage()))
        } else {
            None
        }
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn chain_spell_choice(&self) -> Option<&ChainSpellBallot> {
        let ProjectedChoice::ChainSpell(ballot) = &self.projected_choice else {
            return None;
        };
        (ballot.window() == self.turn.priority().window() && self.pending_triggers.is_empty())
            .then_some(ballot)
    }

    pub(super) fn publish_chain_spell(
        &mut self,
        ballot: ChainSpellBallot,
    ) -> Result<PrioritySubmission> {
        let request = ballot.request();
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::ChainSpell(ballot);
        Ok(PrioritySubmission::ChainSpell(request))
    }

    pub fn submit_chain_spell(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let ballot = self
            .chain_spell_choice()
            .filter(|choice| choice.request() == response.request)
            .ok_or(BallotError::StaleRequest)?
            .clone();
        if ballot.option().actor != actor {
            return Err(BallotError::WrongSeat.into());
        }
        let request = self.next_priority_request()?;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self.board.spells(BoardServices {
            history,
            resources: None,
            facts: &self.facts,
        });
        let cache = &self.entry.observers[usize::from(actor.index())];
        let step = self.rules.spells.declare_chain_spell(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            &ballot,
            cache,
            response.option,
            request,
        )?;
        drop(board);
        match step {
            ChainSpellProgress::Choose(next) => self.publish_chain_spell(next),
            ChainSpellProgress::Committed(id) => {
                self.record_announced(actor, id, ordinal)?;
                self.invalidate_priority_ballot();
                Ok(PrioritySubmission::Spell(id))
            }
        }
    }
}
