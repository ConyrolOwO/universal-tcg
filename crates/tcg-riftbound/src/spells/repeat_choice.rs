//! Seat-local Repeat choice and ordered target declarations.

use tcg_core::play::{CostBundle, Payment, ResourceId};
use tcg_ir::play_spec::RepeatCostRef;

use crate::resources::RuneDomain;

use super::*;

pub const SPELL_REPEAT_PAY_ACTION: u16 = 0x221;
pub const SPELL_REPEAT_SKIP_ACTION: u16 = 0x222;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RepeatDecision {
    Pay { energy: u32, power: u32 },
    Skip,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellRepeatResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RepeatQuote {
    energy: u32,
    power: u32,
    domain: RuneDomain,
    payable: bool,
}

/// The paid choice precedes the decline when its combined signed cost is payable.
#[derive(Clone)]
pub struct SpellRepeatBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    quote: RepeatQuote,
    options: Vec<RepeatDecision>,
    actions: Vec<ActionSpec>,
}

impl SpellRepeatBallot {
    pub(super) fn new(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        quote: RepeatQuote,
    ) -> Self {
        let pay = quote.payable.then_some(RepeatDecision::Pay {
            energy: quote.energy,
            power: quote.power,
        });
        let options: Vec<_> = pay.into_iter().chain([RepeatDecision::Skip]).collect();
        let actions = options
            .iter()
            .map(|decision| {
                let (kind, cost_ref) = match decision {
                    RepeatDecision::Pay { .. } => (SPELL_REPEAT_PAY_ACTION, 1),
                    RepeatDecision::Skip => (SPELL_REPEAT_SKIP_ACTION, 0),
                };
                ActionSpec {
                    kind,
                    cost_ref,
                    ..ActionSpec::default()
                }
            })
            .collect();
        Self {
            request,
            option,
            window,
            quote,
            options,
            actions,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub fn options_for(&self, seat: SeatId) -> &[RepeatDecision] {
        if seat == self.option.actor {
            &self.options
        } else {
            &[]
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.option.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: SpellRepeatResponse,
    ) -> Result<RepeatDecision, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.option.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        if view
            .cards
            .first()
            .is_some_and(|card| cache.resolve_handle(world, card.handle).is_none())
        {
            return Err(SpellError::StaleDeclaration);
        }
        let index = usize::from(response.option);
        let expected = self
            .actions
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        let valid = view
            .candidates
            .filter(|options| {
                options.len() == self.actions.len()
                    && view.choice_schema == Some(ChoiceSchema::Option)
            })
            .and_then(|options| options.get(index))
            .is_some_and(|selected| {
                selected.kind == expected.kind
                    && selected.cost_ref == expected.cost_ref
                    && selected.subject.is_none()
                    && selected.target.is_none()
                    && selected.aux == 0
                    && selected.flags == 0
            });
        if !valid {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(self.options[index])
    }
}

pub enum SpellRepeatStep {
    Skip(SpellTargetBallot),
    Pay(SpellRepeatTargets),
}

/// The paid route has two ordered groups. Both must be chosen before payment.
#[derive(Clone)]
pub struct SpellRepeatTargets {
    ballot: SpellTargetBallot,
    quote: RepeatQuote,
    first: Option<Vec<EntityRef>>,
}

impl SpellRepeatTargets {
    pub const fn request(&self) -> NonZeroU32 {
        self.ballot.request()
    }

    pub const fn option(&self) -> SpellOption {
        self.ballot.option()
    }

    pub fn projection(&self) -> Ballot<'_> {
        self.ballot.projection()
    }
}

pub enum SpellRepeatProgress {
    Targets(SpellRepeatTargets),
    Ready(PreparedRepeatedSpell),
}

/// The enclosing resolver may inspect the paid Repeat declaration and keep the
/// two execution groups separate. Preparing it does not mutate game state.
pub struct PreparedRepeatedSpell {
    option: SpellOption,
    window: Window,
    quote: RepeatQuote,
    groups: [Vec<EntityRef>; 2],
}

impl PreparedRepeatedSpell {
    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub const fn fee(&self) -> RepeatDecision {
        RepeatDecision::Pay {
            energy: self.quote.energy,
            power: self.quote.power,
        }
    }

    pub const fn power_domain(&self) -> RuneDomain {
        self.quote.domain
    }

    pub fn groups(&self) -> &[Vec<EntityRef>; 2] {
        &self.groups
    }
}

impl<'p> Spells<'p> {
    /// Bind the optional Repeat fee and construct the first separate target group.
    /// The caller supplies the next request ID when publishing it.
    pub fn declare_repeat(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellRepeatBallot,
        cache: &ObservationCache,
        response: SpellRepeatResponse,
        target_request: NonZeroU32,
    ) -> Result<SpellRepeatStep, SpellError> {
        let decision = ballot.bind(context.world, cache, response)?;
        self.revalidate_repeat(
            context,
            priority,
            ballot.window,
            ballot.option,
            ballot.quote,
        )?;
        let group = self.repeat_target_group(context, priority, ballot.option)?;
        let targets = SpellTargetBallot::new(target_request, ballot.option, ballot.window, group);
        Ok(match decision {
            RepeatDecision::Skip => SpellRepeatStep::Skip(targets),
            RepeatDecision::Pay { .. } => SpellRepeatStep::Pay(SpellRepeatTargets {
                ballot: targets,
                quote: ballot.quote,
                first: None,
            }),
        })
    }

    /// Bind each paid execution separately and preserve the ordered declaration.
    pub fn declare_repeat_targets(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        pending: &SpellRepeatTargets,
        cache: &ObservationCache,
        response: SpellTargetResponse<'_>,
        next_request: NonZeroU32,
    ) -> Result<SpellRepeatProgress, SpellError> {
        let option = pending.ballot.option;
        let window = pending.ballot.window;
        let targets =
            pending
                .ballot
                .bind(context.world, cache, cache.observe_view().viewer, response)?;
        self.revalidate_repeat(context, priority, window, option, pending.quote)?;
        let group = self.repeat_target_group(context, priority, option)?;
        self.recheck_group(context, option, &group, &targets)?;
        if let Some(first) = &pending.first {
            self.recheck_group(context, option, &group, first)?;
            return Ok(SpellRepeatProgress::Ready(PreparedRepeatedSpell {
                option,
                window,
                quote: pending.quote,
                groups: [first.clone(), targets],
            }));
        }
        Ok(SpellRepeatProgress::Targets(SpellRepeatTargets {
            ballot: SpellTargetBallot::new(next_request, option, window, group),
            quote: pending.quote,
            first: Some(targets),
        }))
    }

    /// Quote the whole paid declaration after both groups have been bound.
    pub fn quote_paid_repeat(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        repeated: &PreparedRepeatedSpell,
    ) -> Result<PaymentReceipt, SpellError> {
        let plan = self.prepare_paid_repeat(context, priority, repeated)?;
        let policy = self.policy(context, &plan);
        Ok(play::quote_play(
            context.world,
            context.pools,
            &policy,
            &plan.request,
        )?)
    }

    /// Pay once and queue the original physical spell with both executions.
    pub fn cast_repeated(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        repeated: &PreparedRepeatedSpell,
    ) -> Result<ChainId, SpellError> {
        let plan = self.prepare_paid_repeat(context, priority, repeated)?;
        self.commit_cast(context, priority, &plan, 2)
    }

    fn prepare_paid_repeat(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        repeated: &PreparedRepeatedSpell,
    ) -> Result<SpellPlan<'p>, SpellError> {
        let option = repeated.option;
        self.revalidate_repeat(context, priority, repeated.window, option, repeated.quote)?;
        let group = self.repeat_target_group(context, priority, option)?;
        for selected in &repeated.groups {
            self.recheck_group(context, option, &group, selected)?;
        }
        let combined = BoxCost {
            energy: option
                .energy
                .checked_add(repeated.quote.energy)
                .ok_or(SpellError::Unaffordable)?,
            power: PowerRequirement::OneOf {
                amount: option
                    .power
                    .checked_add(repeated.quote.power)
                    .ok_or(SpellError::Unaffordable)?,
                domains: vec![repeated.quote.domain],
            },
        };
        let mut plan = self.prepare(
            context,
            priority,
            SpellChoice {
                actor: option.actor,
                source: option.source,
                targets: &repeated.groups[..1],
                chain_target: None,
            },
        )?;
        let spending = SpendContext::from_priority(SpendPurpose::Spell, priority);
        plan.request.costs = self
            .legends
            .quote_box(
                context.rune_rules,
                context.world,
                context.pools,
                option.actor,
                &combined,
                spending,
            )
            .ok_or(SpellError::Unaffordable)?;
        let [repeat] = &plan.spec.repeat_costs[..] else {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        };
        mark_repeat_payment(
            &mut plan.request.costs,
            repeat.id.index,
            repeated.quote,
            context.rune_rules,
            &self.legends,
        )?;
        let [target] = &plan.spec.targets[..] else {
            return Err(SpellError::WrongTargetShape);
        };
        plan.request.targets.push(TargetSelection {
            spec: target.into(),
            objects: repeated.groups[1].clone(),
        });
        Ok(plan)
    }

    fn revalidate_repeat(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        window: Window,
        option: SpellOption,
        expected: RepeatQuote,
    ) -> Result<(), SpellError> {
        if priority.window() != window {
            return Err(SpellError::StaleDeclaration);
        }
        let preview = self.preview_spell(context, priority, option.actor, option.source)?;
        if preview.option == option
            && preview.payment.can_continue()
            && matches!(preview.step, PreviewStep::Repeat(quote) if quote == expected)
        {
            Ok(())
        } else {
            Err(SpellError::StaleDeclaration)
        }
    }

    pub(super) fn repeat_target_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
    ) -> Result<SpellTargetGroup, SpellError> {
        let default = self.select_spell(context, priority, option.actor, option.source)?;
        let [target] = &default.spec.targets[..] else {
            return Err(SpellError::WrongTargetShape);
        };
        let empty = Bindings::new();
        let targets = TargetBindings::new();
        let view = context.board.expressions(context.world);
        self.target_group(
            context.world,
            &EvalContext {
                program: default.spec.program(),
                pack: self.pack,
                host: &view,
                registers: &empty,
                inputs: &empty,
                targets: &targets,
                actor: option.actor,
                source: option.source,
            },
            target,
        )
    }

    pub(super) fn repeat_fee(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        base: &BoxCost,
        repeat: &RepeatCostRef<'_>,
        spending: SpendContext,
    ) -> Result<RepeatQuote, SpellError> {
        let unsupported = || SpellError::NeedsRule(SpellGapReason::Declaration);
        if repeat.max_repetitions != 1
            || repeat.extra_resolutions != 1
            || repeat.extra_mode_selections != 0
            || repeat.condition.is_some()
        {
            return Err(unsupported());
        }
        let [stage] = &repeat.cost.stages[..] else {
            return Err(unsupported());
        };
        let [
            PaymentRef::Resource {
                payer: None,
                resource: energy_resource,
                amount: energy,
            },
            PaymentRef::Resource {
                payer: None,
                resource: power_resource,
                amount: power,
            },
        ] = &stage.payments[..]
        else {
            return Err(unsupported());
        };
        if energy_resource.id != self.energy {
            return Err(unsupported());
        }
        let name = power_resource
            .name
            .strip_prefix("power_")
            .ok_or_else(unsupported)?;
        let domain = RuneDomain::ALL
            .into_iter()
            .find(|domain| domain.name() == name)
            .ok_or_else(unsupported)?;
        let energy = u32::try_from(eval.int(energy.index).map_err(VmError::from)?)
            .map_err(|_| unsupported())?;
        let power = u32::try_from(eval.int(power.index).map_err(VmError::from)?)
            .map_err(|_| unsupported())?;
        let base_power = match &base.power {
            PowerRequirement::None => 0,
            PowerRequirement::OneOf { amount, domains } if domains.as_slice() == [domain] => {
                *amount
            }
            _ => return Err(unsupported()),
        };
        let combined = BoxCost {
            energy: base.energy.checked_add(energy).ok_or_else(unsupported)?,
            power: PowerRequirement::OneOf {
                amount: base_power.checked_add(power).ok_or_else(unsupported)?,
                domains: vec![domain],
            },
        };
        let payable = self
            .legends
            .quote_box(
                context.rune_rules,
                context.world,
                context.pools,
                eval.actor,
                &combined,
                spending,
            )
            .is_some();
        Ok(RepeatQuote {
            energy,
            power,
            domain,
            payable,
        })
    }
}

fn mark_repeat_payment(
    costs: &mut CostBundle,
    id: u32,
    quote: RepeatQuote,
    runes: &RuneRules,
    legends: &LegendResources<'_>,
) -> Result<(), SpellError> {
    let [stage] = costs.stages.as_mut_slice() else {
        return Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice));
    };
    let mut remaining_energy = quote.energy;
    let mut remaining_power = quote.power;
    let power = runes.power(quote.domain);
    let mut component = Vec::new();
    for payment in stage.iter_mut().rev() {
        let Payment::Spend {
            payer,
            resource,
            amount,
        } = payment
        else {
            continue;
        };
        let mut pick = |register: &mut u32, resource: ResourceId| {
            let paid = (*register).min(*amount);
            if paid > 0 {
                component.push(Payment::Spend {
                    payer: *payer,
                    resource,
                    amount: paid,
                });
                *register -= paid;
                *amount -= paid;
            }
        };
        if *resource == runes.energy()
            || legends.resource_id(SpendingScope::Showdown) == Some(*resource)
        {
            pick(&mut remaining_energy, *resource);
        } else if *resource == power
            || *resource == runes.wild()
            || legends.resource_id(SpendingScope::Spell) == Some(*resource)
        {
            pick(&mut remaining_power, *resource);
        }
    }
    if remaining_energy != 0 || remaining_power != 0 {
        return Err(SpellError::Unaffordable);
    }
    stage.retain(|payment| !matches!(payment, Payment::Spend { amount: 0, .. }));
    component.reverse();
    stage.push(Payment::Component {
        id,
        bundle: CostBundle {
            stages: vec![component],
        },
    });
    Ok(())
}
