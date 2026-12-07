//! Joint printed and Deflect payment for ordinary and repeated target groups.

use super::*;
use crate::spells::ordered_strikes::OrderedCost;
use tcg_ir::play_spec::TargetSpecRef;

pub(super) struct TargetedCosts<'a> {
    base: &'a BoxCost,
    sites: Vec<ZoneId>,
    prices: Vec<BoxCost>,
}

impl TargetedCosts<'_> {
    pub(super) fn is_active(&self) -> bool {
        !self.sites.is_empty()
    }

    pub(super) fn mask(&self, zone: ZoneId) -> usize {
        self.sites
            .iter()
            .position(|&site| site == zone)
            .map_or(0, |index| 1 << index)
    }

    pub(super) fn price(&self, mask: usize) -> &BoxCost {
        self.prices.get(mask).unwrap_or(self.base)
    }

    pub(super) fn count(&self) -> usize {
        self.prices.len()
    }
}

pub(super) fn ordinary_target<'a, 'p>(spec: &'a PlaySpecRef<'p>) -> Option<&'a TargetSpecRef<'p>> {
    let [target] = spec.targets.as_slice() else {
        return None;
    };
    (target.stat_budget.is_none()
        && (spec.additional_cost.is_none()
            || super::buff_payment::free_buff_clause(spec).is_some())
        && spec.chain_target.is_none()
        && spec.ordered_pair.is_none())
    .then_some(target)
}

pub(super) fn is_same_zone_pair(spec: &PlaySpecRef<'_>, target: &TargetSpecRef<'_>) -> bool {
    target.count == [2, 2]
        && target.group_constraint.is_some_and(|group| {
            spec.program()
                .node(group.index)
                .is_ok_and(|node| node.tag.to_native() == tcg_pack::symbol_tag("same_zone"))
        })
}

impl<'p> Spells<'p> {
    pub(super) fn targeted_costs<'a>(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        host: &impl ExprHost,
        (actor, active, spell): (SeatId, SeatId, EntityRef),
        base: &'a BoxCost,
    ) -> Result<TargetedCosts<'a>, SpellError> {
        let mut costs = TargetedCosts {
            base,
            sites: Vec::new(),
            prices: Vec::new(),
        };
        let amount = base.power.total();
        if amount == 0 {
            return Ok(costs);
        }
        let resource = u32::from(context.rune_rules.wild().0);
        let price = |sites: &[ZoneId]| {
            self.local_costs
                .quote_targeted(host, (actor, active, spell), sites, resource, amount)
                .map_err(SpellError::LocalPlayCost)
        };
        for site in self.zones.active_battlefields(context.world) {
            if price(&[site])? != amount {
                costs.sites.push(site);
            }
        }
        if costs.sites.is_empty() {
            return Ok(costs);
        }
        costs.prices.push(base.clone());
        for mask in 1..(1 << costs.sites.len()) {
            let sites: Vec<_> = costs
                .sites
                .iter()
                .enumerate()
                .filter_map(|(index, &site)| (mask & (1 << index) != 0).then_some(site))
                .collect();
            let mut power = base.power.clone();
            power.reduce(amount.saturating_sub(price(&sites)?));
            costs.prices.push(BoxCost {
                power,
                ..base.clone()
            });
        }
        Ok(costs)
    }

    pub(super) fn rebate_mask(
        &self,
        host: &impl ExprHost,
        actor: SeatId,
        costs: &TargetedCosts<'_>,
        targets: impl IntoIterator<Item = EntityRef>,
    ) -> usize {
        if !costs.is_active() {
            return 0;
        }
        targets.into_iter().fold(0, |mask, target| {
            if host.controller(target) != Some(actor)
                || !host
                    .card_definition(target)
                    .is_some_and(|card| has_type(&self.pack.cards[card.0 as usize], self.unit_type))
            {
                return mask;
            }
            mask | host.entity_zone(target).map_or(0, |zone| costs.mask(zone))
        })
    }

    pub(super) fn preview_target_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        rule: &TargetSpecRef<'_>,
        (cost, locked): (&BoxCost, Option<ZoneId>),
    ) -> Result<SpellPreview, SpellError> {
        let trash = self.fixed_trash(eval, rule);
        let targets = self.taxed_targets(context, eval, rule, locked.or(trash))?;
        let targeted = self.targeted_costs(
            context,
            eval.host,
            (option.actor, priority.active(), option.source),
            cost,
        )?;
        if rule.count == [2, 2] {
            let mut pairs = Vec::new();
            for (index, &(first, first_tax)) in targets.iter().enumerate() {
                for (second_index, &(second, second_tax)) in
                    targets.iter().enumerate().skip(index + 1)
                {
                    if eval.host.entity_zone(first) != eval.host.entity_zone(second) {
                        continue;
                    }
                    let mask =
                        self.rebate_mask(eval.host, option.actor, &targeted, [first, second]);
                    pairs.push((
                        index,
                        second_index,
                        u32::from(first_tax) + u32::from(second_tax),
                        mask,
                    ));
                }
            }
            if pairs.is_empty() {
                return Err(SpellError::WrongTargetShape);
            }
            let payable = |pools: &ResourcePools, tax, mask| {
                self.deflect_quote(context, priority, option.actor, targeted.price(mask))
                    .plan(pools, tax)
                    .is_some()
            };
            let payment =
                self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                    pairs
                        .iter()
                        .any(|&(_, _, tax, mask)| payable(pools, tax, mask))
                })?;
            let mut offered = vec![false; targets.len()];
            let mut payable_pairs = Vec::new();
            if payment.can_continue() {
                for &(first, second, tax, mask) in &pairs {
                    if payable(context.pools, tax, mask) {
                        offered[first] = true;
                        offered[second] = true;
                        payable_pairs.push((first, second));
                    }
                }
            }
            let mut indices = vec![0; targets.len()];
            let mut candidates = Vec::new();
            for (index, (target, offered)) in targets.into_iter().zip(offered).enumerate() {
                if offered {
                    indices[index] = u16::try_from(candidates.len())
                        .map_err(|_| SpellError::WrongTargetShape)?;
                    candidates.push(target);
                }
            }
            let mut group = payable_group(candidates, rule.count, |tax| {
                (0..targeted.count().max(1)).any(|mask| payable(context.pools, tax, mask))
            });
            group.payable_pairs = Some(
                payable_pairs
                    .into_iter()
                    .map(|(first, second)| [indices[first], indices[second]])
                    .collect(),
            );
            return Ok(SpellPreview {
                option,
                step: PreviewStep::Target(group),
                payment,
            });
        }
        let minimum = lowest_group_tax(&targets, rule.count[0])?;
        if targeted.is_active() {
            let quoted: Vec<_> = targets
                .iter()
                .map(|&(target, tax)| {
                    let mask = self.rebate_mask(eval.host, option.actor, &targeted, [target]);
                    (
                        target,
                        tax,
                        self.deflect_quote(context, priority, option.actor, targeted.price(mask)),
                    )
                })
                .collect();
            let base = self.deflect_quote(context, priority, option.actor, cost);
            let payment =
                self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                    (rule.count[0] == 0 && base.plan(pools, 0).is_some())
                        || quoted
                            .iter()
                            .any(|(_, tax, quote)| quote.plan(pools, u32::from(*tax)).is_some())
                })?;
            let viable: Vec<_> = quoted
                .into_iter()
                .filter_map(|(target, tax, quote)| {
                    (payment.can_continue() && quote.plan(context.pools, u32::from(tax)).is_some())
                        .then_some((target, tax))
                })
                .collect();
            let group = payable_group(viable, rule.count, |tax| {
                tax == 0
                    || rule.count[1] == 1
                    || (0..targeted.count()).any(|mask| {
                        self.deflect_quote(context, priority, option.actor, targeted.price(mask))
                            .plan(context.pools, tax)
                            .is_some()
                    })
            });
            return Ok(SpellPreview {
                option,
                step: PreviewStep::Target(group),
                payment,
            });
        }
        let quote = self.deflect_quote(context, priority, option.actor, cost);
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                quote.plan(pools, minimum).is_some()
            })?;
        let group = payable_group(targets, rule.count, |tax| {
            payment.can_continue() && quote.plan(context.pools, tax).is_some()
        });
        Ok(SpellPreview {
            option,
            step: PreviewStep::Target(group),
            payment,
        })
    }

    pub(super) fn quote_target_group(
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
        let tax = self.group_tax(context, eval, rule, group)?;
        let targeted = self.targeted_costs(
            context,
            eval.host,
            (eval.actor, priority.active(), eval.source),
            cost,
        )?;
        let mask = self.rebate_mask(eval.host, eval.actor, &targeted, group.iter().copied());
        self.deflect_quote(context, priority, eval.actor, targeted.price(mask))
            .plan(context.pools, tax)
            .ok_or(SpellError::Unaffordable)
    }

    pub(super) fn taxed_targets(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &TargetSpecRef<'_>,
        zone: Option<ZoneId>,
    ) -> Result<Vec<(EntityRef, u16)>, SpellError> {
        let from_trash = self.fixed_trash(eval, rule).is_some();
        self.matching_targets(context.world, eval, rule, zone)?
            .into_iter()
            .map(|target| {
                let tax = if from_trash {
                    0
                } else {
                    self.target_deflect(context, eval, target)?.0
                };
                Ok((target, tax))
            })
            .collect()
    }

    pub(super) fn group_tax(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &TargetSpecRef<'_>,
        group: &[EntityRef],
    ) -> Result<u32, SpellError> {
        if self.fixed_trash(eval, rule).is_some() {
            return Ok(0);
        }
        group.iter().try_fold(0, |total, &target| {
            Ok(total + u32::from(self.target_deflect(context, eval, target)?.0))
        })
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

pub(super) fn lowest_group_tax(targets: &[(EntityRef, u16)], min: u16) -> Result<u32, SpellError> {
    match min {
        0 => Ok(0),
        1 => targets
            .iter()
            .map(|&(_, tax)| u32::from(tax))
            .min()
            .ok_or(SpellError::WrongTargetShape),
        _ => Err(SpellError::NeedsRule(SpellGapReason::Declaration)),
    }
}

pub(super) fn payable_group(
    mut targets: Vec<(EntityRef, u16)>,
    [min, max]: [u16; 2],
    affordable: impl Fn(u32) -> bool,
) -> SpellTargetGroup {
    let base_payable = affordable(0);
    targets.retain(|&(_, tax)| base_payable && (tax == 0 || affordable(u32::from(tax))));
    let max = max.min(u16::try_from(targets.len()).unwrap_or(u16::MAX));
    let cap = if max > 1 {
        let mut taxes = targets
            .iter()
            .map(|&(_, tax)| u32::from(tax))
            .collect::<Vec<_>>();
        taxes.sort_unstable_by(|a, b| b.cmp(a));
        deflect_cap(taxes.into_iter().take(usize::from(max)).sum(), affordable)
    } else {
        None
    };
    SpellTargetGroup {
        schema: ChoiceSchema::Set { min, max },
        candidates: targets.iter().map(|&(target, _)| target).collect(),
        deflect: targets.into_iter().filter(|&(_, tax)| tax != 0).collect(),
        weights: Vec::new(),
        budget: None,
        deflect_cap: cap,
        payable_pairs: None,
    }
}

pub(super) fn deflect_cap(upper: u32, affordable: impl Fn(u32) -> bool) -> Option<u32> {
    if upper == 0 || affordable(upper) {
        return None;
    }
    let mut low = 0;
    let mut high = upper;
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        if affordable(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    Some(low)
}
