//! Seat-local Repeat choice and ordered target declarations.

use tcg_core::play::{CostBundle, Payment, ResourceId};
use tcg_ir::play_spec::{RepeatCostRef, TargetSpecRef};

use crate::resources::RuneDomain;

use super::ordered_strikes::{ORDERED_DEFLECT_COMPONENT, OrderedCost};
use super::target_payment::{lowest_group_tax, payable_group};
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
    pub(super) energy: u32,
    pub(super) power: u32,
    pub(super) domain: Option<RuneDomain>,
    pub(super) payable: bool,
}

impl RepeatQuote {
    pub(super) fn combined(self, base: &BoxCost) -> Result<BoxCost, SpellError> {
        let extra_domain = (self.power != 0).then_some(self.domain).flatten();
        let power = if let Some(domain) = extra_domain {
            let (printed, domains) = base.power.printed();
            if printed != 0 && domains != [domain] {
                return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
            }
            base.power.with_printed(
                printed
                    .checked_add(self.power)
                    .ok_or(SpellError::Unaffordable)?,
                vec![domain],
            )
        } else {
            base.power.clone()
        };
        Ok(BoxCost {
            energy: base
                .energy
                .checked_add(self.energy)
                .ok_or(SpellError::Unaffordable)?,
            power,
        })
    }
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
    pub(crate) fn first_targets(&self) -> &[EntityRef] {
        self.first.as_deref().unwrap_or_default()
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.ballot.request()
    }

    pub const fn option(&self) -> SpellOption {
        self.ballot.option()
    }

    pub fn projection(&self) -> Ballot<'_> {
        self.ballot.projection()
    }

    pub const fn deflect_cap(&self) -> Option<u32> {
        self.ballot.deflect_cap()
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

    pub const fn power_domain(&self) -> Option<RuneDomain> {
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
        let fee = matches!(decision, RepeatDecision::Pay { .. }).then_some(ballot.quote);
        let group = self.repeat_target_group(context, priority, ballot.option, fee, None)?;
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
        let indices = response.options;
        let targets =
            pending
                .ballot
                .bind(context.world, cache, cache.observe_view().viewer, response)?;
        self.revalidate_repeat(context, priority, window, option, pending.quote)?;
        let group = self.repeat_target_group(
            context,
            priority,
            option,
            Some(pending.quote),
            pending.first.as_deref(),
        )?;
        self.recheck_group(context, option, &group, &targets)?;
        if group.deflect_cap != pending.ballot.deflect_cap
            || targets.iter().zip(indices).any(|(&target, &index)| {
                group.deflect(target) != pending.ballot.actions[usize::from(index)].cost_ref
            })
        {
            return Err(SpellError::StaleDeclaration);
        }
        if let Some(first) = &pending.first {
            return Ok(SpellRepeatProgress::Ready(PreparedRepeatedSpell {
                option,
                window,
                quote: pending.quote,
                groups: [first.clone(), targets],
            }));
        }
        let group = self.repeat_target_group(
            context,
            priority,
            option,
            Some(pending.quote),
            Some(&targets),
        )?;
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
        let [first, second] = &repeated.groups;
        let first_group =
            self.repeat_target_group(context, priority, option, Some(repeated.quote), None)?;
        self.recheck_group(context, option, &first_group, first)?;
        let second_group =
            self.repeat_target_group(context, priority, option, Some(repeated.quote), Some(first))?;
        self.recheck_group(context, option, &second_group, second)?;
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
        let selected = self.select_spell(context, priority, option.actor, option.source)?;
        let spec = &selected.spec;
        let view = context.board.expressions(context.world);
        let empty = Bindings::new();
        let targets = TargetBindings::new();
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &empty,
            inputs: &empty,
            targets: &targets,
            actor: option.actor,
            source: option.source,
        };
        let base = self.box_cost(context, &eval, spec.card, selected.cost_override())?;
        let combined = repeated.quote.combined(&base)?;
        let funding = self.deflect_quote(context, priority, option.actor, &combined);
        let total_tax = first
            .iter()
            .map(|&target| u32::from(first_group.deflect(target)))
            .sum::<u32>()
            + second
                .iter()
                .map(|&target| u32::from(second_group.deflect(target)))
                .sum::<u32>();
        let mut costs = funding
            .plan(context.pools, total_tax)
            .ok_or(SpellError::Unaffordable)?;
        // Attribute printed and Repeat spending before attaching the Deflect component.
        let deflect = (total_tax != 0).then(|| costs.stages.pop()).flatten();
        let [repeat] = &plan.spec.repeat_costs[..] else {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        };
        mark_repeat_payment(
            &mut costs,
            repeat.id.index,
            repeated.quote,
            context.rune_rules,
            &self.legends,
        )?;
        if let Some(deflect) = deflect {
            debug_assert!(matches!(
                deflect.as_slice(),
                [Payment::Component {
                    id: ORDERED_DEFLECT_COMPONENT,
                    ..
                }]
            ));
            costs.stages.push(deflect);
        }
        plan.request.costs = costs;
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
        fee: Option<RepeatQuote>,
        first: Option<&[EntityRef]>,
    ) -> Result<SpellTargetGroup, SpellError> {
        let default = self.select_spell(context, priority, option.actor, option.source)?;
        let [target] = &default.spec.targets[..] else {
            return Err(SpellError::WrongTargetShape);
        };
        let empty = Bindings::new();
        let targets = TargetBindings::new();
        let view = context.board.expressions(context.world);
        let eval = EvalContext {
            program: default.spec.program(),
            pack: self.pack,
            host: &view,
            registers: &empty,
            inputs: &empty,
            targets: &targets,
            actor: option.actor,
            source: option.source,
        };
        let cost = self.box_cost(context, &eval, default.spec.card, default.cost_override())?;
        let candidates =
            self.taxed_targets(context, &eval, target, self.fixed_trash(&eval, target))?;
        let reserve = match first {
            Some(group) => self.group_tax(context, &eval, target, group)?,
            None if fee.is_some() => lowest_group_tax(&candidates, target.count[0])?,
            None => 0,
        };
        let cost = match fee {
            Some(fee) => fee.combined(&cost)?,
            None => cost,
        };
        let funding = self.deflect_quote(context, priority, option.actor, &cost);
        Ok(payable_group(candidates, target.count, |tax| {
            funding.plan(context.pools, reserve + tax).is_some()
        }))
    }

    pub(super) fn repeat_minimum_tax(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &TargetSpecRef<'_>,
    ) -> Result<u32, SpellError> {
        if rule.count[0] == 0 {
            return Ok(0);
        }
        let candidates = self.taxed_targets(context, eval, rule, self.fixed_trash(eval, rule))?;
        lowest_group_tax(&candidates, rule.count[0])
    }

    pub(super) fn repeat_fee(
        &self,
        funding: &OrderedCost<'_, 'p>,
        pools: &ResourcePools,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        repeat: &RepeatCostRef<'_>,
        minimum_tax: u32,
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
            extra @ ..,
        ] = &stage.payments[..]
        else {
            return Err(unsupported());
        };
        if energy_resource.id != self.energy {
            return Err(unsupported());
        }
        let energy = u32::try_from(eval.int(energy.index).map_err(VmError::from)?)
            .map_err(|_| unsupported())?;
        let (power, domain) = match extra {
            [] => (0, None),
            [
                PaymentRef::Resource {
                    payer: None,
                    resource,
                    amount,
                },
            ] => {
                let name = resource
                    .name
                    .strip_prefix("power_")
                    .ok_or_else(unsupported)?;
                let domain = RuneDomain::ALL
                    .into_iter()
                    .find(|domain| domain.name() == name)
                    .ok_or_else(unsupported)?;
                let power = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                    .map_err(|_| unsupported())?;
                (power, Some(domain))
            }
            _ => return Err(unsupported()),
        };
        let mut quote = RepeatQuote {
            energy,
            power,
            domain,
            payable: false,
        };
        let combined = quote.combined(funding.base)?;
        quote.payable = OrderedCost {
            base: &combined,
            ..*funding
        }
        .plan(pools, minimum_tax * 2)
        .is_some();
        Ok(quote)
    }
}

pub(super) fn mark_repeat_payment(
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
    let power = quote.domain.map(|domain| runes.power(domain));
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
        } else if Some(*resource) == power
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
