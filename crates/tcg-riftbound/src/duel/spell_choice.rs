use crate::spells::{SpellDeclaration, SpellDiscovery, SpellOption, SpellTargetResponse};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn discover_spells(&mut self, actor: SeatId) -> Result<SpellDiscovery> {
        let board = self.board.spells(BoardServices {
            history: self.turn.history(),
            resources: None,
            facts: &self.facts,
        });
        Ok(self.spells.discover(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.runes,
                board: &board,
            },
            self.turn.priority(),
            actor,
        )?)
    }

    /// Source gaps require additional rules before they can be quoted.
    /// Only the authoritative host may inspect these private physical objects.
    pub fn priority_spell_gaps(&self) -> &[SpellGap] {
        match &self.projected_choice {
            ProjectedChoice::Priority { spell_gaps, .. } if self.priority_ballot().is_some() => {
                spell_gaps
            }
            _ => &[],
        }
    }

    pub(super) fn spell_target(&self) -> Option<&SpellTargetBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellTarget { window, ballot }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn select_spell(&mut self, option: SpellOption) -> Result<PrioritySubmission> {
        let request = self.next_priority_request()?;
        let board = self.board.spells(BoardServices {
            history: self.turn.history(),
            resources: None,
            facts: &self.facts,
        });
        let declaration = self.spells.begin_declaration(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.runes,
                board: &board,
            },
            self.turn.priority(),
            option,
            request,
        )?;
        drop(board);
        match declaration {
            SpellDeclaration::Ready(prepared) => {
                Ok(PrioritySubmission::Spell(self.cast(prepared.choice())?))
            }
            SpellDeclaration::Target(ballot) => {
                self.rebuild_observers(Some(ballot.projection()))?;
                self.priority_sequence = request.get();
                self.projected_choice = ProjectedChoice::SpellTarget {
                    window: self.turn.priority().window(),
                    ballot,
                };
                Ok(PrioritySubmission::SpellTarget(request))
            }
        }
    }

    /// Bind the actor's private continuation before paying and opening the Chain.
    pub fn submit_spell_target(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<ChainId> {
        self.require_no_pending_triggers()?;
        let ProjectedChoice::SpellTarget { window, ballot } = &self.projected_choice else {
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
        let board = self.board.spells(BoardServices {
            history: self.turn.history(),
            resources: None,
            facts: &self.facts,
        });
        let prepared = self.spells.declare_target(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.runes,
                board: &board,
            },
            self.turn.priority(),
            ballot,
            cache,
            actor,
            response,
        )?;
        drop(board);
        self.cast(prepared.choice())
    }
}
