//! Authenticate the selected Buff donor while retaining the ordinary cast lane.

use crate::spells::{
    SpellOption,
    buff_payment::{BUFF_PAYMENT, BuffElection},
};
use tcg_core::observation::ActionSpec;

use super::*;

#[derive(Clone)]
pub(super) struct SpellBuffBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    actions: Vec<ActionSpec>,
    schema: ChoiceSchema,
}

impl SpellBuffBallot {
    pub(super) const fn source(&self) -> EntityRef {
        self.option.source
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::SpellBuff {
            request: self.request,
            actor: self.option.actor,
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (current && viewer == self.option.actor).then_some(self.request)
    }
}

impl DuelObservation<'_> {
    pub const fn spell_buff_request(&self) -> Option<NonZeroU32> {
        self.spell_buff_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn spell_buff_ballot(&self) -> Option<&SpellBuffBallot> {
        let ProjectedChoice::SpellBuff(ballot) = &self.projected_choice else {
            return None;
        };
        (ballot.window == self.turn.priority().window()).then_some(ballot)
    }

    pub(super) fn open_spell_buff(
        &mut self,
        option: SpellOption,
    ) -> Result<Option<PrioritySubmission>> {
        let board = self.board.spells(BoardServices {
            history: self.turn.history(),
            resources: None,
            facts: &self.facts,
        });
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let offers = self
            .rules
            .spells
            .buff_offers(&context, self.turn.priority(), option)?;
        drop(board);
        let Some(offers) = offers else {
            return Ok(None);
        };
        let request = self.next_priority_request()?;
        let actions = offers
            .donors
            .into_iter()
            .map(|donor| ActionSpec {
                kind: BUFF_PAYMENT,
                subject: Some(donor),
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        let schema = ChoiceSchema::Set {
            min: u16::from(!offers.can_skip),
            max: 1,
        };
        self.rebuild_observers(Some(ProjectionBallot {
            active: option.actor,
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellBuff(SpellBuffBallot {
            request,
            option,
            actions,
            schema,
            window: self.turn.priority().window(),
        });
        Ok(Some(PrioritySubmission::SpellBuff(request)))
    }

    pub fn submit_spell_buff(
        &mut self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<PrioritySubmission> {
        let ballot = self
            .spell_buff_ballot()
            .filter(|ballot| ballot.request == response.request)
            .ok_or(BallotError::StaleRequest)?;
        if actor != ballot.option.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let view = cache.observe_view();
        if view.choice_schema != Some(ballot.schema) {
            return Err(BallotError::StaleProjection.into());
        }
        let donor = match response.options {
            [] if matches!(ballot.schema, ChoiceSchema::Set { min: 0, .. }) => None,
            [index] => {
                let index = usize::from(*index);
                let action = ballot
                    .actions
                    .get(index)
                    .ok_or(BallotError::InvalidOption)?;
                let object = view
                    .candidates
                    .and_then(|candidates| candidates.get(index))
                    .filter(|candidate| candidate.kind == BUFF_PAYMENT)
                    .and_then(|candidate| candidate.subject)
                    .and_then(|handle| cache.resolve_handle(self.world(), handle))
                    .filter(|object| action.subject == Some(*object))
                    .ok_or(BallotError::StaleProjection)?;
                Some(object)
            }
            _ => return Err(BallotError::InvalidOption.into()),
        };
        let option = ballot.option;
        self.facts.buff_election = Some(BuffElection {
            actor,
            spell: option.source,
            donor,
        });
        let result = (|| {
            let fresh = self
                .discover_spells(actor)?
                .options
                .into_iter()
                .find(|candidate| {
                    (candidate.source, candidate.origin) == (option.source, option.origin)
                })
                .ok_or(BallotError::StaleRequest)?;
            self.select_spell(fresh)
        })();
        if result.is_err() {
            self.facts.buff_election = None;
        }
        result
    }

    pub(super) fn take_announced_buff_donor(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Option<EntityRef> {
        let election = self
            .facts
            .buff_election
            .filter(|election| election.actor == actor && election.spell.entity == source.entity)?;
        self.facts.buff_election = None;
        election.donor
    }
}
