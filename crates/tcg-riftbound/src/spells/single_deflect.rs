//! Joint printed and Deflect quotes for one mandatory ordinary spell target.

use super::*;
use crate::spells::ordered_strikes::OrderedCost;
use tcg_ir::play_spec::TargetSpecRef;

pub(super) fn mandatory_single_target<'a, 'p>(
    spec: &'a PlaySpecRef<'p>,
) -> Option<&'a TargetSpecRef<'p>> {
    let [target] = spec.targets.as_slice() else {
        return None;
    };
    (target.count == [1, 1]
        && spec.repeat_costs.is_empty()
        && spec.additional_cost.is_none()
        && spec.chain_target.is_none()
        && spec.ordered_pair.is_none())
    .then_some(target)
}

impl<'p> Spells<'p> {
    pub(super) fn preview_single_target(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        rule: &TargetSpecRef<'_>,
        (cost, locked): (&BoxCost, Option<ZoneId>),
    ) -> Result<SpellPreview, SpellError> {
        let trash = self.fixed_trash(eval, rule);
        let mut candidates = self.matching_targets(context.world, eval, rule, locked.or(trash))?;
        if candidates.is_empty() {
            return Err(SpellError::WrongTargetShape);
        }
        let mut deflect = Vec::new();
        if trash.is_none() {
            for &target in &candidates {
                let (tax, _) = self.target_deflect(context, eval, target)?;
                if tax != 0 {
                    deflect.push((target, tax));
                }
            }
        }
        let minimum = if deflect.len() == candidates.len() {
            deflect.iter().map(|&(_, tax)| tax).min().unwrap_or(0)
        } else {
            0
        };
        let quote = self.deflect_quote(context, priority, option.actor, cost);
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                quote.plan(pools, u32::from(minimum)).is_some()
            })?;
        if !payment.can_continue() {
            candidates.clear();
            deflect.clear();
        } else {
            deflect.retain(|&(target, tax)| {
                if quote.plan(context.pools, u32::from(tax)).is_some() {
                    true
                } else {
                    candidates.retain(|&candidate| candidate != target);
                    false
                }
            });
        }
        Ok(SpellPreview {
            option,
            step: PreviewStep::Target(SpellTargetGroup {
                schema: ChoiceSchema::Set { min: 1, max: 1 },
                candidates,
                deflect,
                weights: Vec::new(),
                budget: None,
            }),
            payment,
        })
    }

    pub(super) fn quote_single_target(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &TargetSpecRef<'_>,
        picked: &[Vec<EntityRef>],
        cost: &BoxCost,
    ) -> Result<CostBundle, SpellError> {
        let [group] = picked else {
            return Err(SpellError::WrongTargetShape);
        };
        let [target] = group.as_slice() else {
            return Err(SpellError::WrongTargetShape);
        };
        let tax = if self.fixed_trash(eval, rule).is_some() {
            0
        } else {
            self.target_deflect(context, eval, *target)?.0
        };
        self.deflect_quote(context, priority, eval.actor, cost)
            .plan(context.pools, u32::from(tax))
            .ok_or(SpellError::Unaffordable)
    }

    pub(super) fn deflect_quote<'a>(
        &'a self,
        context: &'a SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        base: &'a BoxCost,
    ) -> OrderedCost<'a, 'p> {
        OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor,
            base,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
        }
    }
}
