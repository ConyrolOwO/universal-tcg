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
    actor: SeatId,
    source: EntityRef,
    option: Option<SpellOption>,
    discount: Option<Box<DiscountReply>>,
    window: Window,
    actions: Vec<ActionSpec>,
    schema: ChoiceSchema,
}

/// An authenticated response held until the player chooses how to reduce the
/// quoted total. The saved projection is private and is discarded on commit.
#[derive(Clone)]
struct DiscountReply {
    prior: ProjectedChoice,
    prompt: PriorityPrompt,
    input: SessionInput,
    request: NonZeroU32,
}

impl SpellBuffBallot {
    pub(super) const fn source(&self) -> EntityRef {
        self.source
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::SpellBuff {
            request: self.request,
            actor: self.actor,
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (current && viewer == self.actor).then_some(self.request)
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

    pub(super) fn offer_target_discount(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        alternatives: &[(u16, u16)],
        prompt: PriorityPrompt,
        old: NonZeroU32,
        input: &SessionInput,
    ) -> Result<PrioritySubmission> {
        let actions = alternatives
            .iter()
            .map(|&(energy, power)| ActionSpec {
                kind: 0x34c,
                subject: Some(source),
                aux: energy,
                cost_ref: power,
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        let discount = DiscountReply {
            prior: self.projected_choice.clone(),
            prompt,
            input: input.clone(),
            request: old,
        };
        let request = self.next_priority_request()?;
        let schema = ChoiceSchema::Option;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellBuff(SpellBuffBallot {
            request,
            actor,
            source,
            option: None,
            discount: Some(Box::new(discount)),
            window: self.turn.priority().window(),
            actions,
            schema,
        });
        Ok(PrioritySubmission::SpellBuff(request))
    }

    pub(super) fn has_target_discount_ballot(&self) -> bool {
        self.spell_buff_ballot()
            .is_some_and(|ballot| ballot.discount.is_some())
    }

    pub(super) fn target_discount_reply(
        &mut self,
        actor: SeatId,
        request: NonZeroU32,
        input: &SessionInput,
    ) -> Result<Option<(PriorityPrompt, NonZeroU32, SessionInput)>> {
        let Some(ballot) = self.spell_buff_ballot() else {
            return Ok(None);
        };
        let Some(reply) = &ballot.discount else {
            return Ok(None);
        };
        let SessionInput::Option(index) = input else {
            return Err(BallotError::InvalidOption.into());
        };
        let cache = &self.entry.observers[usize::from(actor.index())];
        if actor != ballot.actor || request != ballot.request || !cache.is_current(self.world()) {
            return Err(BallotError::StaleRequest.into());
        }
        let action = ballot
            .actions
            .get(usize::from(*index))
            .ok_or(BallotError::InvalidOption)?;
        let view = cache.observe_view();
        let visible = view
            .candidates
            .and_then(|v| v.get(usize::from(*index)))
            .ok_or(BallotError::StaleProjection)?;
        if (visible.kind, visible.aux, visible.cost_ref)
            != (action.kind, action.aux, action.cost_ref)
            || visible
                .subject
                .and_then(|id| cache.resolve_handle(self.world(), id))
                != Some(ballot.source)
        {
            return Err(BallotError::StaleProjection.into());
        }
        let reply = reply.clone();
        self.facts.target_discount = Some((ballot.source, action.aux));
        // A cloned duel has its own world generation. Rebuild the original
        // ballot against that world instead of reusing any older opaque handles.
        let prior = match &reply.prior {
            ProjectedChoice::OrderedStrike { ballot, .. } => ballot.projection(),
            ProjectedChoice::SpellModal(ballot) => ballot.projection(),
            ProjectedChoice::SpellZoneFirst(ballot) => ballot.projection(),
            ProjectedChoice::ChainSpell(ballot) => ballot.projection(),
            ProjectedChoice::InstructedSpell(ballot) => ballot.projection(),
            ProjectedChoice::SpellTarget { ballot, .. } => ballot.projection(),
            ProjectedChoice::SpellRepeatTargets { pending, .. } => pending.projection(),
            ProjectedChoice::SpellObject { ballot, .. } => ballot.projection(),
            _ => return Err(BallotError::StaleRequest.into()),
        };
        self.rebuild_observers(Some(prior))?;
        self.projected_choice = reply.prior;
        Ok(Some((reply.prompt, reply.request, reply.input)))
    }

    pub(super) fn offer_exhaustion(
        &mut self,
        option: SpellOption,
        objects: Vec<EntityRef>,
        schema: ChoiceSchema,
        units: bool,
    ) -> Result<PrioritySubmission> {
        let request = self.next_priority_request()?;
        let actions = objects
            .into_iter()
            .map(|subject| ActionSpec {
                kind: crate::spells::EXHAUST_GROUP,
                subject: Some(subject),
                flags: u16::from(units),
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        self.rebuild_observers(Some(ProjectionBallot {
            active: option.actor,
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellBuff(SpellBuffBallot {
            request,
            actor: option.actor,
            source: option.source,
            option: Some(option),
            discount: None,
            window: self.turn.priority().window(),
            actions,
            schema,
        });
        Ok(PrioritySubmission::SpellBuff(request))
    }

    fn choose_exhaustion(
        &mut self,
        ballot: SpellBuffBallot,
        indices: &[u16],
    ) -> Result<PrioritySubmission> {
        let option = ballot.option.ok_or(BallotError::StaleRequest)?;
        let cache = &self.entry.observers[usize::from(option.actor.index())];
        let view = cache.observe_view();
        let candidates = view.candidates.ok_or(BallotError::StaleProjection)?;
        let Some((donor, units, required, _)) =
            self.view().spell_exhaust_offer(option.actor, option.source)
        else {
            return Err(BallotError::StaleRequest.into());
        };
        let selecting_units = ballot.actions[0].flags != 0;
        let mut selected = vec![];
        for &index in indices {
            let index = usize::from(index);
            let signed = ballot
                .actions
                .get(index)
                .ok_or(BallotError::InvalidOption)?;
            let actual = candidates
                .get(index)
                .filter(|candidate| {
                    candidate.kind == signed.kind && candidate.flags == signed.flags
                })
                .and_then(|candidate| candidate.subject)
                .and_then(|handle| cache.resolve_handle(self.world(), handle))
                .filter(|&object| signed.subject == Some(object) && !selected.contains(&object))
                .ok_or(BallotError::StaleProjection)?;
            selected.push(actual);
        }
        if selecting_units {
            if selected.len() != usize::from(required)
                || selected.iter().any(|object| !units.contains(object))
            {
                return Err(BallotError::InvalidOption.into());
            }
            selected.insert(0, donor);
        } else if selected == [donor] {
            return self.offer_exhaustion(
                option,
                units,
                ChoiceSchema::Set {
                    min: required,
                    max: required,
                },
                true,
            );
        } else if !selected.is_empty() || !matches!(ballot.schema, ChoiceSchema::Set { min: 0, .. })
        {
            return Err(BallotError::InvalidOption.into());
        }
        self.facts.spell_exhaustion = Some((option.source, selected));
        let result = (|| {
            let fresh = self
                .fresh_spell_option(option)?
                .ok_or(BallotError::StaleRequest)?;
            self.select_spell(fresh)
        })();
        if result.is_err() {
            self.facts.spell_exhaustion = None;
        }
        result
    }

    pub(super) fn open_spell_buff(
        &mut self,
        option: SpellOption,
    ) -> Result<Option<PrioritySubmission>> {
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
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
            actor: option.actor,
            source: option.source,
            option: Some(option),
            discount: None,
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
        if actor != ballot.actor {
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
        if ballot
            .actions
            .first()
            .is_some_and(|action| action.kind == crate::spells::EXHAUST_GROUP)
        {
            return self.choose_exhaustion(ballot.clone(), response.options);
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
        let option = ballot.option.ok_or(BallotError::StaleRequest)?;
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
