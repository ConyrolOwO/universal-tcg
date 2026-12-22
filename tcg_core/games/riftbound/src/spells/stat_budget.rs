//! Nonnegative stat-budget declarations and resolution repairs.

use tcg_ir::{
    play_spec::{StatBudgetRef, TargetSpecRef},
    static_spec::read_static_spec,
    vm::VmModifier,
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellTargetBudget {
    pub max_total_stat: u32,
    /// Present when the sum of the individually legal fees exceeds available Power.
    pub max_total_deflect: Option<u32>,
}

pub(super) fn ordinary_budget<'a, 'p>(
    spec: &'a PlaySpecRef<'p>,
) -> Option<(&'a TargetSpecRef<'p>, StatBudgetRef<'p>)> {
    if !spec.repeat_costs.is_empty()
        || spec.additional_cost.is_some()
        || spec.chain_target.is_some()
        || spec.ordered_pair.is_some()
    {
        return None;
    }
    let [target] = spec.targets.as_slice() else {
        return None;
    };
    let budget = target.stat_budget?;
    (!budget.require_same_zone).then_some((target, budget))
}

pub(super) fn budget_group(
    host: &impl ExprHost,
    budget: StatBudgetRef<'_>,
    mut targets: Vec<(EntityRef, u16)>,
    waivers: Vec<EntityRef>,
    min: u16,
    affordable: impl Fn(u32) -> bool,
) -> Result<SpellTargetGroup, SpellError> {
    let mut weights = Vec::with_capacity(targets.len());
    for &(target, _) in &targets {
        let weight = budget
            .weight(host, target)
            .and_then(|weight| u16::try_from(weight.max(0)).ok())
            .ok_or(SpellError::NeedsRule(SpellGapReason::Declaration))?;
        weights.push((target, weight));
    }
    // The waiver and the otherwise unaffordable target must fit in the
    // same execution's stat budget, even if other executions cost nothing.
    if let Some(least) = weights
        .iter()
        .filter_map(|&(target, weight)| waivers.contains(&target).then_some(u32::from(weight)))
        .min()
    {
        targets.retain(|&(target, tax)| {
            affordable(u32::from(tax))
                || waivers.contains(&target)
                || weights.iter().any(|&(object, weight)| {
                    object == target && least + u32::from(weight) <= budget.limit
                })
        });
    }
    let mut group =
        target_payment::payable_group_with_waivers(targets, [min, u16::MAX], waivers, affordable);
    group.weights = weights;
    group.budget = Some(SpellTargetBudget {
        max_total_stat: budget.limit,
        max_total_deflect: group
            .deflect_waivers
            .is_empty()
            .then_some(group.deflect_cap)
            .flatten(),
    });
    Ok(group)
}

impl<'p> Spells<'p> {
    pub(super) fn preview_budget_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        (rule, budget): (&TargetSpecRef<'_>, StatBudgetRef<'_>),
        cost: &BoxCost,
    ) -> Result<SpellPreview, SpellError> {
        let candidates = self.taxed_targets(context, eval, rule, None)?;
        let quote = self.deflect_quote(context, priority, option.actor, cost);
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                quote.plan(pools, 0).is_some()
            })?;
        let waivers = candidates
            .iter()
            .filter_map(|&(object, _)| {
                context
                    .board
                    .waives_ordered_deflect(context.world, object)
                    .then_some(object)
            })
            .collect();
        let group = budget_group(eval.host, budget, candidates, waivers, 0, |tax| {
            payment.can_continue() && quote.plan(context.pools, tax).is_some()
        })?;
        Ok(SpellPreview {
            option,
            step: PreviewStep::Target(group),
            payment,
        })
    }

    pub(super) fn quote_budget_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        picked: &[Vec<EntityRef>],
        cost: &BoxCost,
    ) -> Result<CostBundle, SpellError> {
        let [targets] = picked else {
            return Err(SpellError::WrongTargetShape);
        };
        let waived = targets
            .iter()
            .any(|&target| context.board.waives_ordered_deflect(context.world, target));
        let total = targets.iter().try_fold(0u32, |total, &target| {
            self.budget_target_deflect(context, eval, target)
                .map(|tax| total + u32::from(tax))
        })?;
        let reductions = self.targeted_costs(
            context,
            eval.host,
            (eval.actor, priority.active(), eval.source),
            cost,
        )?;
        let mask = self.rebate_mask(eval.host, eval.actor, &reductions, targets.iter().copied());
        let tax = if waived { 0 } else { total };
        reductions.payment(
            mask,
            0,
            tax,
            eval.source,
            Some(context.board.target_discount(eval.source)),
            |base| {
                self.deflect_quote(context, priority, eval.actor, base)
                    .plan(context.pools, tax)
            },
        )
    }

    // A conditional, signed static keyword can contribute a numeric tax even
    // when the archive correctly excludes it from the unconditional keyword mask.
    pub(super) fn budget_target_deflect(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        target: EntityRef,
    ) -> Result<u16, SpellError> {
        let (printed, waived) = self.target_deflect(context, eval, target)?;
        let keyword = u32::from(self.deflect_keyword);
        let world = &*context.world;
        if waived
            || eval.host.controller(target) == Some(eval.actor)
            || context
                .board
                .effective_deflect_with_pools(world, context.pools, target, keyword)
                .is_some()
        {
            return Ok(printed);
        }
        let definition = world
            .resolve_entity(target)
            .ok_or(SpellError::StaleDeclaration)?
            .definition;
        let card = self
            .pack
            .cards
            .get(definition.0 as usize)
            .ok_or(SpellError::InvalidSource)?;
        let start = card.slots.start.to_native();
        let end = start
            .checked_add(card.slots.len.to_native())
            .ok_or(SpellError::InvalidSource)?;
        let mut tax = printed;
        for slot in start..end {
            let entry = self
                .pack
                .bytecode
                .slots
                .get(slot as usize)
                .ok_or(SpellError::InvalidSource)?;
            if !matches!(entry.kind, ArchivedSlotKind::StaticAbility)
                || !matches!(entry.status, ArchivedSlotStatus::Executable)
            {
                continue;
            }
            let declaration = read_static_spec(self.pack, definition, slot)?;
            if declaration.layer.name != "keywords" {
                continue;
            }
            for modifier in declaration.modifiers_for(eval.host, target, target)? {
                if let VmModifier::AddKeyword {
                    keyword: actual,
                    argument: Some(amount),
                } = modifier
                    && actual == keyword
                {
                    let amount = u16::try_from(amount)
                        .map_err(|_| SpellError::NeedsRule(SpellGapReason::TargetTax))?;
                    tax = tax
                        .checked_add(amount)
                        .ok_or(SpellError::NeedsRule(SpellGapReason::TargetTax))?;
                }
            }
        }
        Ok(tax)
    }
}
