//! Optional ordered spell payments with one execution and authenticated targets.

use tcg_core::observation::ActionSpec;
use tcg_ir::{
    eval::EvalContext,
    play_spec::read_play_spec,
    vm::{Bindings, Duration, Immediate, TargetBindings, VmModifier},
};

use super::*;
use crate::spells::OrderedFee;

pub(super) const APPLY_PAID_STAT: &str = "apply_paid_stat";
pub const PAY_OPTIONAL_SPELL_COST: u16 = 0x288;
pub const SKIP_OPTIONAL_SPELL_COST: u16 = 0x289;

#[derive(Clone)]
pub(super) struct OptionalSpellCost {
    ballot: OrderedStrikeBallot,
    fees: Vec<OrderedFee>,
    actions: Vec<ActionSpec>,
    window: Window,
}

impl OptionalSpellCost {
    pub(super) fn strike(&self) -> &OrderedStrikeBallot {
        &self.ballot
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::OptionalSpellCost {
            request: self.ballot.request(),
            actor: self.ballot.option().actor,
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (current && viewer == self.ballot.option().actor).then_some(self.ballot.request())
    }
}

impl DuelObservation<'_> {
    pub const fn optional_spell_cost_request(&self) -> Option<NonZeroU32> {
        self.optional_spell_cost_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn optional_spell_cost(&self) -> Option<&OptionalSpellCost> {
        let ProjectedChoice::OptionalSpellCost(cost) = &self.projected_choice else {
            return None;
        };
        (cost.window == self.turn.priority().window()).then_some(cost)
    }

    pub(super) fn publish_initial_ordered_strike(
        &mut self,
        ballot: OrderedStrikeBallot,
    ) -> Result<PrioritySubmission> {
        if ballot.fee_elected() {
            return self.publish_ordered_strike(ballot);
        }
        let source = ballot.option().source;
        let definition = self
            .card_definition(source)
            .ok_or(BallotError::StaleRequest)?;
        if !read_play_spec(self.pack, definition)?.is_some_and(|spec| {
            spec.repeat_costs
                .iter()
                .any(|fee| fee.extra_resolutions == 0)
        }) {
            return self.publish_ordered_strike(ballot);
        }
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
        let Some(fees) =
            self.rules
                .spells
                .ordered_fee_quotes(&context, self.turn.priority(), &ballot)?
        else {
            drop(board);
            return self.publish_ordered_strike(ballot);
        };
        drop(board);
        let actor = ballot.option().actor;
        let request = ballot.request();
        let mut actions = fees
            .iter()
            .map(|fee| {
                let (energy, power) = fee.price();
                Ok::<_, std::num::TryFromIntError>(ActionSpec {
                    kind: PAY_OPTIONAL_SPELL_COST,
                    aux: energy.try_into()?,
                    cost_ref: power.try_into()?,
                    ..Default::default()
                })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        actions.push(ActionSpec {
            kind: SKIP_OPTIONAL_SPELL_COST,
            ..Default::default()
        });
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::OptionalSpellCost(Box::new(OptionalSpellCost {
            ballot,
            fees,
            actions,
            window: self.turn.priority().window(),
        }));
        Ok(PrioritySubmission::OptionalSpellCost(request))
    }

    pub fn submit_optional_spell_cost(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let cost = self
            .optional_spell_cost()
            .filter(|cost| cost.ballot.request() == response.request)
            .ok_or(BallotError::StaleRequest)?;
        if cost.ballot.option().actor != actor {
            return Err(BallotError::WrongSeat.into());
        }
        let index = usize::from(response.option);
        let action = cost.actions.get(index).ok_or(BallotError::InvalidOption)?;
        let observer = &self.entry.observers[usize::from(actor.index())];
        if !observer.is_current(self.world())
            || observer
                .observe_view()
                .candidates
                .and_then(|options| options.get(index))
                .is_none_or(|candidate| {
                    (candidate.kind, candidate.aux, candidate.cost_ref)
                        != (action.kind, action.aux, action.cost_ref)
                })
        {
            return Err(BallotError::StaleProjection.into());
        }
        let request = self.next_priority_request()?;
        let ballot = cost.ballot.clone();
        let fee = cost.fees.get(index).copied();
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
        let next = self.rules.spells.elect_ordered_fee(
            &context,
            self.turn.priority(),
            &ballot,
            fee,
            request,
        )?;
        drop(board);
        self.publish_spell_declaration(next)
    }

    pub(super) fn apply_paid_stat(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [
            Immediate::Text(component),
            Immediate::Text(role),
            Immediate::Stat(stat),
            Immediate::Int(amount),
        ] = arguments
        else {
            return Err(VmError::Malformed("paid stat arguments"));
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if spell.paid.source != origin.source || spell.paid.actor != origin.actor {
            return Err(VmError::InvalidChoice);
        }
        if !spell.paid.receipt.paid_component(*component) {
            return Ok(HostStep::Complete(()));
        }
        let spec = read_play_spec(self.pack, spell.definition)
            .map_err(host_error)?
            .ok_or(VmError::Malformed("paid stat source has no play"))?;
        let index = spec
            .targets
            .iter()
            .position(|target| target.bind.index == *role)
            .ok_or(VmError::InvalidChoice)?;
        let Some([target]) = spell
            .paid
            .targets
            .get(index)
            .map(|target| target.objects.as_slice())
        else {
            return Err(VmError::InvalidChoice);
        };
        let target = *target;
        let board = self.view();
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &board,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
            actor: origin.actor,
            source: origin.source,
        };
        if self
            .entity_zone(target)
            .is_some_and(|zone| self.is_board_zone(zone))
            && spec.targets[index]
                .matches_resolution(&eval, target)
                .map_err(host_error)?
        {
            let layer = pack_symbol(self.pack, "layer", "add_might")
                .ok_or(VmError::Malformed("missing add_might layer"))?;
            let amount = i32::try_from(*amount).map_err(host_error)?;
            self.add_board_modifiers(
                &[target],
                layer,
                VmModifier::AddStat {
                    stat: *stat,
                    amount,
                },
                Duration::UntilEndOfTurn,
            )
            .map_err(host_error)?;
        }
        Ok(HostStep::Complete(()))
    }
}

fn host_error(error: impl std::fmt::Display) -> VmError {
    VmError::HostFailure(error.to_string())
}
