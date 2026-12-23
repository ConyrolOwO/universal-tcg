//! Seat-local Repeat choice and ordered target declarations.

use tcg_core::play::{CostBundle, Payment, ResourceId};
use tcg_ir::play_spec::{RepeatCostRef, TargetSpecRef};

use crate::resources::RuneDomain;

use super::ordered_strikes::{ORDERED_DEFLECT_COMPONENT, OrderedCost};
use super::target_payment::lowest_group_tax;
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
                crate::resources::DomainList::single(domain),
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
    pub(crate) granted: bool,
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
            granted: false,
            options,
            actions,
        }
    }

    pub(crate) fn granted(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        printed: BoxCost,
        payable: bool,
    ) -> Self {
        let mut ballot = Self::new(
            request,
            option,
            window,
            RepeatQuote {
                energy: printed.energy,
                power: printed.power.total(),
                domain: None,
                payable,
            },
        );
        ballot.granted = true;
        ballot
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

    pub(crate) fn bind(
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

#[derive(Clone, Copy)]
struct Repetition {
    fee: Option<RepeatQuote>,
    concealed: Option<ConcealedRecord>,
    object: Option<PaidSpellObject>,
}

/// One ordered target group per execution, all chosen before payment.
#[derive(Clone)]
pub struct SpellRepeatTargets {
    ballot: SpellTargetBallot,
    repeat: Repetition,
    groups: Vec<Vec<EntityRef>>,
}

impl SpellRepeatTargets {
    pub(super) fn with_object(ballot: SpellTargetBallot, object: Option<PaidSpellObject>) -> Self {
        Self {
            ballot,
            repeat: Repetition {
                fee: None,
                concealed: None,
                object,
            },
            groups: Vec::new(),
        }
    }

    pub(crate) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.groups.iter().flatten().copied()
    }
    pub(crate) fn budget(&self) -> Option<SpellTargetBudget> {
        self.ballot.budget()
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
/// execution groups separate. Preparing it does not mutate game state.
#[derive(Clone)]
pub struct PreparedRepeatedSpell {
    option: SpellOption,
    window: Window,
    repeat: Repetition,
    groups: Vec<Vec<EntityRef>>,
}

impl PreparedRepeatedSpell {
    pub(crate) fn object_cost(&self) -> Option<PaidSpellObject> {
        self.repeat.object
    }

    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub fn fee(&self) -> RepeatDecision {
        self.repeat
            .fee
            .map_or(RepeatDecision::Skip, |fee| RepeatDecision::Pay {
                energy: fee.energy,
                power: fee.power,
            })
    }

    pub fn power_domain(&self) -> Option<RuneDomain> {
        self.repeat.fee.and_then(|fee| fee.domain)
    }

    pub fn groups(&self) -> &[Vec<EntityRef>] {
        &self.groups
    }
}

impl<'p> Spells<'p> {
    pub(super) fn include_base_repeats(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        source: EntityRef,
        card: CardDefId,
        mut cost: BoxCost,
    ) -> Result<BoxCost, SpellError> {
        let mut copies = u32::from(context.board.paid_base_repeats(source));
        let fixed = context.board.paid_fixed_repeat_fee(source);
        if let Some((count, _)) = &fixed {
            copies = copies
                .checked_sub(u32::from(*count))
                .ok_or(SpellError::StaleDeclaration)?;
        }
        if copies == 0 {
            return Self::include_fixed_repeat(cost, fixed);
        }
        let printed = self.printed_cost(card)?;
        let add = |base: u32, fee: u32| {
            fee.checked_mul(copies)
                .and_then(|total| base.checked_add(total))
                .ok_or(SpellError::Unaffordable)
        };
        cost.energy = add(cost.energy, printed.energy)?;
        let (power, domains) = printed.power.printed();
        if power > 0 {
            let extra = power.checked_mul(copies).ok_or(SpellError::Unaffordable)?;
            let (existing, current) = cost.power.printed();
            if existing == 0 || current == domains {
                let total = existing
                    .checked_add(extra)
                    .ok_or(SpellError::Unaffordable)?;
                cost.power = cost.power.with_printed(
                    total,
                    crate::resources::DomainList::from_slice(domains),
                );
            } else if current == RuneDomain::ALL {
                let rainbow = cost
                    .power
                    .rainbow()
                    .checked_add(existing)
                    .ok_or(SpellError::Unaffordable)?;
                cost.power = PowerRequirement::Adjusted {
                    printed: extra,
                    domains: crate::resources::DomainList::from_slice(domains),
                    rainbow,
                    deflect_credit: cost.power.deflect_credit(),
                };
            } else if domains == RuneDomain::ALL {
                let rainbow = cost
                    .power
                    .rainbow()
                    .checked_add(extra)
                    .ok_or(SpellError::Unaffordable)?;
                cost.power = PowerRequirement::Adjusted {
                    printed: existing,
                    domains: crate::resources::DomainList::from_slice(current),
                    rainbow,
                    deflect_credit: cost.power.deflect_credit(),
                };
            } else {
                return Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice));
            }
        }
        Self::include_fixed_repeat(cost, fixed)
    }

    fn include_fixed_repeat(
        mut cost: BoxCost,
        fee: Option<(u16, BoxCost)>,
    ) -> Result<BoxCost, SpellError> {
        if let Some((_, fee)) = fee {
            let (amount, [domain]) = fee.power.printed() else {
                return Err(SpellError::StaleDeclaration);
            };
            cost.energy = cost
                .energy
                .checked_add(fee.energy)
                .ok_or(SpellError::Unaffordable)?;
            cost.power = PowerRequirement::Additional {
                base: Box::new(cost.power),
                amount,
                domain: *domain,
            };
        }
        Ok(cost)
    }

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
        let repeat = Repetition {
            fee,
            concealed: None,
            object: None,
        };
        let group = self.repeat_target_group(context, priority, ballot.option, repeat, &[])?;
        let targets = SpellTargetBallot::new(target_request, ballot.option, ballot.window, group);
        if fee.is_none() && context.board.paid_base_repeats(ballot.option.source) == 0 {
            return Ok(SpellRepeatStep::Skip(targets));
        }
        Ok(SpellRepeatStep::Pay(SpellRepeatTargets {
            ballot: targets,
            repeat,
            groups: Vec::new(),
        }))
    }

    pub(crate) fn begin_granted_targets(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellTargetBallot,
        concealed: Option<ConcealedRecord>,
    ) -> Result<SpellRepeatTargets, SpellError> {
        let repeat = Repetition {
            fee: None,
            concealed,
            object: None,
        };
        let group = self.repeat_target_group(context, priority, ballot.option, repeat, &[])?;
        Ok(SpellRepeatTargets {
            ballot: SpellTargetBallot::new(ballot.request, ballot.option, ballot.window, group),
            repeat,
            groups: Vec::new(),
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
        let mut targets =
            pending
                .ballot
                .bind(context.world, cache, cache.observe_view().viewer, response)?;
        if window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        if let Some(fee) = pending.repeat.fee {
            self.revalidate_repeat(context, priority, window, option, fee)?;
        }
        let group =
            self.repeat_target_group(context, priority, option, pending.repeat, &pending.groups)?;
        self.recheck_group(context, option, &group, &targets)?;
        if group.deflect_cap != pending.ballot.deflect_cap
            || group.deflect_waivers != pending.ballot.deflect_waivers
            || group.requires_waiver != pending.ballot.requires_waiver
            || group.budget != pending.ballot.budget
            || group.payable_pairs != pending.ballot.payable_pairs
            || targets.iter().zip(indices).any(|(&target, &index)| {
                group.deflect(target) != pending.ballot.actions[usize::from(index)].cost_ref
                    || group.weight(target) != pending.ballot.actions[usize::from(index)].aux
            })
        {
            return Err(SpellError::StaleDeclaration);
        }
        let mut groups = pending.groups.clone();
        if group.budget.is_some() {
            targets.sort_by_key(|target| {
                group
                    .candidates
                    .iter()
                    .position(|candidate| candidate == target)
            });
        }
        groups.push(targets);
        let executions = 1
            + usize::from(context.board.paid_base_repeats(option.source))
            + usize::from(pending.repeat.fee.is_some());
        if groups.len() == executions {
            return Ok(SpellRepeatProgress::Ready(PreparedRepeatedSpell {
                option,
                window,
                repeat: pending.repeat,
                groups,
            }));
        }
        let group = self.repeat_target_group(context, priority, option, pending.repeat, &groups)?;
        Ok(SpellRepeatProgress::Targets(SpellRepeatTargets {
            ballot: SpellTargetBallot::new(next_request, option, window, group),
            repeat: pending.repeat,
            groups,
        }))
    }

    /// Quote the whole paid declaration after all groups have been bound.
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

    /// Pay once and queue the original physical spell with all executions.
    pub fn cast_repeated(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        repeated: &PreparedRepeatedSpell,
    ) -> Result<ChainId, SpellError> {
        let plan = self.prepare_paid_repeat(context, priority, repeated)?;
        self.commit_cast(
            context,
            priority,
            &plan,
            1 + u16::from(repeated.repeat.fee.is_some()),
        )
    }

    fn prepare_paid_repeat(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        repeated: &PreparedRepeatedSpell,
    ) -> Result<SpellPlan<'p>, SpellError> {
        let option = repeated.option;
        let repeat = repeated.repeat;
        if let Some(fee) = repeat.fee {
            self.revalidate_repeat(context, priority, repeated.window, option, fee)?;
        }
        let expected = 1
            + usize::from(context.board.paid_base_repeats(option.source))
            + usize::from(repeat.fee.is_some());
        if repeated.groups.len() != expected || repeated.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        for (i, group) in repeated.groups.iter().enumerate() {
            let eligible =
                self.repeat_target_group(context, priority, option, repeat, &repeated.groups[..i])?;
            self.recheck_group(context, option, &eligible, group)?;
        }
        let selected = self.repeat_source(context, priority, option, repeat)?;
        let spec = &selected.spec;
        let [target] = &spec.targets[..] else {
            return Err(SpellError::WrongTargetShape);
        };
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
        let base = self.repeat_base_price(context, &eval, &selected)?;
        let combined = repeat
            .fee
            .map_or(Ok(base.clone()), |fee| fee.combined(&base))?;
        let targeted = self.targeted_costs(
            context,
            &view,
            (option.actor, priority.active(), option.source),
            &combined,
        )?;
        let chosen: Vec<_> = repeated.groups.iter().flatten().copied().collect();
        let mask = self.rebate_mask(&view, option.actor, &targeted, chosen.iter().copied());
        let total_tax = self.group_tax(context, &eval, target, &chosen)?;
        let mut costs = targeted.payment(
            mask,
            0,
            total_tax,
            option.source,
            Some(context.board.target_discount(option.source)),
            |cost| {
                self.deflect_quote(context, priority, option.actor, cost)
                    .plan(context.pools, total_tax)
            },
        )?;
        if let Some(fee) = repeat.fee {
            let [printed] = &spec.repeat_costs[..] else {
                return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
            };
            let deflect = costs
                .stages
                .last()
                .is_some_and(|stage| {
                    matches!(
                        stage.as_slice(),
                        [Payment::Component {
                            id: ORDERED_DEFLECT_COMPONENT,
                            ..
                        }]
                    )
                })
                .then(|| costs.stages.pop())
                .flatten();
            mark_repeat_payment(
                &mut costs,
                printed.id.index,
                fee,
                context.rune_rules,
                &self.legends,
            )?;
            if let Some(deflect) = deflect {
                costs.stages.push(deflect);
            }
        }
        let target_spec = tcg_core::play::TargetSpec::from(target);
        drop(view);
        let mut plan = self.prepare_selected(
            context,
            priority,
            SpellChoice {
                actor: option.actor,
                source: option.source,
                targets: &repeated.groups[..1],
                chain_target: None,
            },
            object_cost::AdditionalChoice::ChainCosts(costs, repeat.object),
            selected,
        )?;
        for group in repeated.groups.iter().skip(1) {
            plan.request.targets.push(TargetSelection {
                spec: target_spec,
                objects: group.clone(),
            });
        }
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

    fn repeat_source(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        repeat: Repetition,
    ) -> Result<SelectedSpell<'p>, SpellError> {
        match repeat.concealed {
            Some(record) => self.select_concealed(context, priority, record),
            None => self.select_spell(context, priority, option.actor, option.source),
        }
    }

    fn repeat_base_price(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        selected: &SelectedSpell<'p>,
    ) -> Result<BoxCost, SpellError> {
        if context
            .board
            .buff_election(eval.actor, eval.source)
            .flatten()
            .is_some()
        {
            return self.box_cost(context, eval, selected.spec.card, &CostOverrideRef::Free);
        }
        self.box_cost(context, eval, selected.spec.card, selected.cost_override())
    }

    pub(super) fn skipped_repeat_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
    ) -> Result<SpellTargetGroup, SpellError> {
        self.repeat_target_group(
            context,
            priority,
            option,
            Repetition {
                fee: None,
                concealed: None,
                object: None,
            },
            &[],
        )
    }

    fn repeat_target_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        repeat: Repetition,
        declared: &[Vec<EntityRef>],
    ) -> Result<SpellTargetGroup, SpellError> {
        let default = self.repeat_source(context, priority, option, repeat)?;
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
        let base = self.repeat_base_price(context, &eval, &default)?;
        let cost = repeat
            .fee
            .map_or(Ok(base.clone()), |fee| fee.combined(&base))?;
        let zone = option
            .origin
            .locked_target_zone(&default.spec)
            .or_else(|| self.fixed_trash(&eval, target));
        let remaining = (usize::from(context.board.paid_base_repeats(option.source))
            + usize::from(repeat.fee.is_some()))
        .checked_sub(declared.len())
        .ok_or(SpellError::StaleDeclaration)?;
        let Some(budget) = target.stat_budget else {
            let preview = self.preview_target_group(
                context,
                priority,
                &eval,
                option,
                target,
                target_payment::TargetPayment {
                    cost: &cost,
                    locked: zone,
                    declared,
                    remaining,
                },
            )?;
            let PreviewStep::Target(group) = preview.step else {
                return Err(SpellError::StaleDeclaration);
            };
            return Ok(group);
        };
        let candidates = self.taxed_targets(context, &eval, target, zone)?;
        let chosen: Vec<_> = declared.iter().flatten().copied().collect();
        let waives =
            |object: EntityRef| context.board.waives_ordered_deflect(context.world, object);
        let waived = chosen.iter().copied().any(waives);
        let waivers: Vec<_> = candidates
            .iter()
            .map(|&(object, _)| object)
            .filter(|&object| waives(object))
            .collect();
        let reserved = self.group_tax(context, &eval, target, &chosen)?;
        let funding = self.deflect_quote(context, priority, option.actor, &cost);
        let free = waived || (remaining > 0 && !waivers.is_empty());
        let affordable = |tax| {
            funding
                .plan(context.pools, if free { 0 } else { reserved + tax })
                .is_some()
        };
        let needs_waiver = !affordable(0);
        if needs_waiver && waivers.is_empty() {
            return Err(SpellError::Unaffordable);
        }
        stat_budget::budget_group(
            eval.host,
            budget,
            candidates,
            waivers,
            u16::from(needs_waiver),
            affordable,
        )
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
        energy_rebate: u32,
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
            .map_err(|_| unsupported())?
            .saturating_sub(energy_rebate);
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
        .plan(pools, minimum_tax)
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
        if legends.is_energy(*resource) {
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
