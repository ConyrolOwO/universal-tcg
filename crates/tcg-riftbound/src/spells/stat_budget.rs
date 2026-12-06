//! Non-Repeat, nonnegative stat-budget declarations and resolution repairs.

use tcg_core::play::StatBudgetReselection;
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SpellTargetRepair {
    pub item: ChainId,
    pub actor: SeatId,
    pub limit: u32,
    pub selection: StatBudgetReselection,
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
        let candidates = self.matching_targets(context.world, eval, rule, None)?;
        let quote = self.deflect_quote(context, priority, option.actor, cost);
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                quote.plan(pools, 0).is_some()
            })?;
        let mut legal = Vec::new();
        let mut weights = Vec::new();
        let mut deflect = Vec::new();
        if payment.can_continue() {
            for candidate in candidates {
                let tax = self.budget_target_deflect(context, eval, candidate)?;
                if quote.plan(context.pools, u32::from(tax)).is_none() {
                    continue;
                }
                let weight = budget
                    .weight(eval.host, candidate)
                    .and_then(|weight| u16::try_from(weight.max(0)).ok())
                    .ok_or(SpellError::NeedsRule(SpellGapReason::Declaration))?;
                legal.push(candidate);
                weights.push((candidate, weight));
                if tax != 0 {
                    deflect.push((candidate, tax));
                }
            }
        }
        let total = deflect.iter().map(|&(_, fee)| u32::from(fee)).sum();
        let max_total_deflect = if total != 0 && quote.plan(context.pools, total).is_none() {
            let mut low = 0;
            let mut high = total;
            while low + 1 < high {
                let middle = low + (high - low) / 2;
                if quote.plan(context.pools, middle).is_some() {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            Some(low)
        } else {
            None
        };
        let max = u16::try_from(legal.len()).map_err(|_| SpellError::WrongTargetShape)?;
        Ok(SpellPreview {
            option,
            step: PreviewStep::Target(SpellTargetGroup {
                schema: ChoiceSchema::Set { min: 0, max },
                candidates: legal,
                deflect,
                weights,
                budget: Some(SpellTargetBudget {
                    max_total_stat: budget.limit,
                    max_total_deflect,
                }),
            }),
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
        let total = targets.iter().try_fold(0u32, |total, &target| {
            self.budget_target_deflect(context, eval, target)
                .map(|tax| total + u32::from(tax))
        })?;
        self.deflect_quote(context, priority, eval.actor, cost)
            .plan(context.pools, total)
            .ok_or(SpellError::Unaffordable)
    }

    // A conditional, signed static keyword can contribute a numeric tax even
    // when the archive correctly excludes it from the unconditional keyword mask.
    fn budget_target_deflect(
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
                .effective_deflect(world, target, keyword)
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

    pub(crate) fn resume_target_repair(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        item: &CastSpell,
        repair: &SpellTargetRepair,
        answer: &[EntityRef],
    ) -> Result<Vm<'p>, SpellError> {
        if priority.window() != Window::Resolving(repair.item) || item.paid.actor != repair.actor {
            return Err(SpellError::StaleDeclaration);
        }
        let spec = read_play_spec(self.pack, item.definition)?
            .ok_or(SpellError::Unsupported(item.definition))?;
        let Some((rule, budget)) = ordinary_budget(&spec) else {
            return Err(SpellError::StaleDeclaration);
        };
        if budget.limit != repair.limit {
            return Err(SpellError::StaleDeclaration);
        }
        let policy = SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec: &spec,
            announced: announced_bindings(&spec, &item.paid.targets),
            timing: u16::MAX,
            locked_target: None,
            reveal: None,
        };
        let view = context.board.expressions(context.world);
        let targets = repair
            .selection
            .resolve(context.world, &policy, answer, |target| {
                budget.weight(&view, target)
            })
            .ok_or(SpellError::WrongTargetShape)?;
        self.start_prepared_execution(
            context,
            priority,
            repair.item,
            item,
            PreparedSpellExecution {
                mode: None,
                targets: TargetBindings::from([(rule.bind.index, targets)]),
            },
        )
    }
}
