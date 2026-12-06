use super::*;
use crate::triggers::opponent_ballot::CHOOSE_OPPONENT;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellOpponentResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone)]
pub struct SpellOpponentBallot {
    request: NonZeroU32,
    spell: SpellOption,
    window: Window,
    opponent: SeatId,
    actions: [ActionSpec; 1],
}

pub(super) fn opposing_seat(world: &WorldState, actor: SeatId) -> Option<SeatId> {
    (world.seat_count() == 2 && actor.index() < 2)
        .then(|| SeatId::new(1 - actor.index()))
        .flatten()
}

impl SpellOpponentBallot {
    pub(super) fn new(
        request: NonZeroU32,
        spell: SpellOption,
        window: Window,
        opponent: SeatId,
    ) -> Self {
        Self {
            request,
            spell,
            window,
            opponent,
            actions: [ActionSpec {
                kind: CHOOSE_OPPONENT,
                aux: u16::from(opponent.index()),
                ..ActionSpec::default()
            }],
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }
    pub const fn option(&self) -> SpellOption {
        self.spell
    }
    pub const fn window(&self) -> Window {
        self.window
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.spell.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: SpellOpponentResponse,
    ) -> Result<SeatId, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.spell.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request || !cache.is_current(world) {
            return Err(SpellError::StaleDeclaration);
        }
        let Some([candidate]) = view.candidates else {
            return Err(SpellError::StaleDeclaration);
        };
        if response.option != 0
            || view.choice_schema != Some(ChoiceSchema::Option)
            || candidate.kind != CHOOSE_OPPONENT
            || candidate.aux != u16::from(self.opponent.index())
            || candidate.subject.is_some()
            || candidate.target.is_some()
            || candidate.cost_ref != 0
            || candidate.flags != 0
        {
            return Err(SpellError::WrongTargetShape);
        }
        Ok(self.opponent)
    }
}

impl Spells<'_> {
    pub fn cast_with_opponent(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        ballot: &SpellOpponentBallot,
        cache: &ObservationCache,
        response: SpellOpponentResponse,
    ) -> Result<ChainId, SpellError> {
        if priority.window() != ballot.window {
            return Err(SpellError::StaleDeclaration);
        }
        let opponent = ballot.bind(context.world, cache, response)?;
        let choice = ballot.spell;
        let preview = self.preview_spell(context, priority, choice.actor, choice.source)?;
        if preview.option != choice
            || !matches!(preview.step, PreviewStep::Opponent(expected) if expected == opponent)
            || !preview.payment.can_continue()
        {
            return Err(SpellError::StaleDeclaration);
        }
        let plan = self.prepare_with_costs(
            context,
            priority,
            SpellChoice {
                actor: choice.actor,
                source: choice.source,
                targets: &[],
                chain_target: None,
            },
            object_cost::AdditionalChoice::Opponent(opponent),
        )?;
        self.commit_cast(context, priority, &plan, 1)
    }
}
