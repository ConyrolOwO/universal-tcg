//! Project and authenticate the battlefield-first spell continuation.

use super::*;
use crate::spells::{PreparedZoneFirst, SpellTargetResponse, ZoneFirstBallot, ZoneFirstProgress};

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn spell_zone_first(&self) -> Option<&ZoneFirstBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellZoneFirst(ballot) if self.pending_triggers.is_empty() => {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn publish_spell_zone_first(
        &mut self,
        ballot: Box<ZoneFirstBallot>,
    ) -> Result<PrioritySubmission> {
        let request = ballot.request();
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellZoneFirst(ballot);
        Ok(PrioritySubmission::SpellZoneFirst(request))
    }

    pub fn submit_spell_zone_first(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let ballot = self
            .spell_zone_first()
            .cloned()
            .ok_or(BallotError::StaleRequest)?;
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
        let progress = self.rules.spells.select_zone_first(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            &ballot,
            cache,
            (actor, response),
            request,
        )?;
        drop(board);
        match progress {
            ZoneFirstProgress::Target(ballot) => self.publish_spell_zone_first(ballot),
            ZoneFirstProgress::Ready(prepared) => self
                .cast_zone_first(&prepared)
                .map(PrioritySubmission::Spell),
        }
    }

    fn cast_zone_first(&mut self, prepared: &PreparedZoneFirst) -> Result<ChainId> {
        let actor = prepared.option().actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self.board.spells(BoardServices {
            history,
            resources: None,
            facts: &self.facts,
        });
        let id = self.rules.spells.cast_zone_first(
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
