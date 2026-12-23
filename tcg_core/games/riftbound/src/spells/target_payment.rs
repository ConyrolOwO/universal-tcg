//! Joint printed and Deflect payment for ordinary and repeated target groups.

use super::*;
use crate::spells::ordered_strikes::OrderedCost;
use tcg_ir::play_spec::TargetSpecRef;

pub(super) struct TargetPayment<'a> {
    pub cost: &'a BoxCost,
    pub locked: Option<ZoneId>,
    pub declared: &'a [Vec<EntityRef>],
    pub remaining: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct TargetPrice {
    pub(super) mask: usize,
    pub(super) tax: u32,
    pub(super) waived: bool,
}

impl TargetPrice {
    pub(super) fn combine(self, other: Self) -> Self {
        let waived = self.waived || other.waived;
        Self {
            mask: self.mask | other.mask,
            tax: if waived {
                0
            } else {
                self.tax.saturating_add(other.tax)
            },
            waived,
        }
    }
}

// Only the cheapest payment for each rebate mask and waiver state matters.
// A repeat can choose the same target again, so do not enumerate target tuples
// across executions.
pub(super) fn completions(
    prior: TargetPrice,
    options: &[TargetPrice],
    remaining: usize,
) -> Vec<TargetPrice> {
    let mut prices = vec![prior];
    for _ in 0..remaining {
        let mut next = std::collections::BTreeMap::new();
        for price in &prices {
            for &option in options {
                let combined = price.combine(option);
                let best = next
                    .entry((combined.mask, combined.waived))
                    .or_insert(combined);
                best.tax = best.tax.min(combined.tax);
            }
        }
        prices = next.into_values().collect();
    }
    prices
}

/// An optional group charged by its declared size. Payment is part of the
/// total cost, not a Deflect tax, so a waiver cannot waive this component.
pub(super) fn count_power(spec: &PlaySpecRef<'_>) -> Option<u32> {
    let [target] = spec.targets.as_slice() else {
        return None;
    };
    if target.count[0] != 0 || target.count[1] <= 1 {
        return None;
    }
    let [stage] = spec.additional_cost.as_ref()?.stages.as_slice() else {
        return None;
    };
    let [
        PaymentRef::AnyResource {
            payer: None,
            resources,
            amount,
        },
    ] = stage.payments.as_slice()
    else {
        return None;
    };
    let domains = [
        "power_fury",
        "power_body",
        "power_calm",
        "power_order",
        "power_chaos",
        "power_mind",
    ];
    (resources.len() == domains.len()
        && domains
            .iter()
            .all(|&domain| resources.iter().any(|r| r.name == domain)))
    .then_some(amount.index)
}

pub(super) struct TargetedCosts<'a> {
    base: &'a BoxCost,
    chosen: Vec<EntityRef>,
    sites: Vec<ZoneId>,
    prices: Vec<BoxCost>,
}

impl TargetedCosts<'_> {
    pub(super) fn has_selected_discount(&self) -> bool {
        !self.chosen.is_empty()
    }

    pub(super) fn is_active(&self) -> bool {
        !self.sites.is_empty() || !self.chosen.is_empty()
    }

    pub(super) fn mask(&self, zone: ZoneId) -> usize {
        self.sites
            .iter()
            .position(|&site| site == zone)
            .map_or(0, |index| 1 << index)
    }

    fn chosen_mask(&self, target: EntityRef) -> usize {
        self.chosen
            .iter()
            .position(|&object| object == target)
            .map_or(0, |i| 1 << (self.sites.len() + i))
    }

    pub(super) fn price(&self, mask: usize) -> &BoxCost {
        let sites = mask & ((1 << self.sites.len()) - 1);
        self.prices.get(sites).unwrap_or(self.base)
    }

    /// Enumerate each achievable energy/power split once. A repeated target
    /// contributes a single bit to the entire cast. Include the additional
    /// rainbow payment before either reduction and carry excess into Deflect.
    pub(super) fn payment<T>(
        &self,
        mask: usize,
        extra: u32,
        tax: u32,
        source: EntityRef,
        election: Option<Option<u16>>,
        mut quote: impl FnMut(&BoxCost) -> Option<T>,
    ) -> Result<T, SpellError> {
        let count = (mask >> self.sites.len()).count_ones();
        let mut base = self.price(mask).clone();
        if extra > 0 {
            base.power.adjust_rainbow(extra, 0);
        }
        if count == 0 {
            return quote(&base).ok_or(SpellError::Unaffordable);
        }
        let mut offers = Vec::new();
        let power = base.power.total().saturating_add(tax);
        let used = count.min(base.energy.saturating_add(power));
        for energy in used.saturating_sub(power)..=used.min(base.energy) {
            let mut cost = base.clone();
            cost.energy -= energy;
            cost.power.adjust_rainbow(0, used - energy);
            if let Some(result) = quote(&cost) {
                if election.is_none() || election == Some(Some(energy as u16)) {
                    return Ok(result);
                }
                offers.push(((energy as u16, (used - energy) as u16), result));
            }
        }
        if election.flatten().is_some() {
            return Err(SpellError::StaleDeclaration);
        }
        match offers.len() {
            0 => Err(SpellError::Unaffordable),
            1 => Ok(offers.remove(0).1),
            _ => Err(SpellError::ChooseDiscount {
                source,
                alternatives: offers.into_iter().map(|(choice, _)| choice).collect(),
            }),
        }
    }
}

pub(super) fn ordinary_target<'a, 'p>(spec: &'a PlaySpecRef<'p>) -> Option<&'a TargetSpecRef<'p>> {
    let [target] = spec.targets.as_slice() else {
        return None;
    };
    (target.stat_budget.is_none() && spec.chain_target.is_none() && spec.ordered_pair.is_none())
        .then_some(target)
}

pub(super) fn is_constrained_pair(target: &TargetSpecRef<'_>) -> bool {
    target.count == [2, 2] && target.group_constraint.is_some()
}

impl<'p> Spells<'p> {
    pub(super) fn targeted_costs<'a>(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        host: &impl ExprHost,
        (actor, active, spell): (SeatId, SeatId, EntityRef),
        base: &'a BoxCost,
    ) -> Result<TargetedCosts<'a>, SpellError> {
        self.targeted_costs_with(context, host, (actor, active, spell), base, None)
    }

    pub(super) fn targeted_costs_with<'a>(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        host: &impl ExprHost,
        (actor, active, spell): (SeatId, SeatId, EntityRef),
        base: &'a BoxCost,
        hints: Option<(bool, bool)>,
    ) -> Result<TargetedCosts<'a>, SpellError> {
        let (has_local_rules, has_chosen_discounts) = hints.unwrap_or_else(|| {
            let copy = context.board.has_copy_layer();
            (
                copy || self.local_costs.has_active_site_rules(context.world),
                copy || self
                    .local_costs
                    .has_active_chosen_sources(context.world, self.zones, actor),
            )
        });
        if !has_chosen_discounts && !has_local_rules {
            return Ok(TargetedCosts {
                base,
                sites: Vec::new(),
                chosen: Vec::new(),
                prices: Vec::new(),
            });
        }
        let mut costs = TargetedCosts {
            base,
            sites: Vec::new(),
            chosen: if has_chosen_discounts {
                self.local_costs
                    .chosen_discounts(
                        host,
                        self.zones
                            .owned(actor, SeatZone::Base)
                            .into_iter()
                            .chain(self.zones.active_battlefields(context.world)),
                        actor,
                        spell,
                        [self.energy, u32::from(context.rune_rules.wild().0)],
                    )
                    .map_err(SpellError::LocalPlayCost)?
            } else {
                Vec::new()
            },
            prices: Vec::new(),
        };
        if costs.chosen.len() + 3 >= usize::BITS as usize {
            return Err(SpellError::WrongTargetShape);
        }
        if !has_local_rules {
            return Ok(costs);
        }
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
            mask | costs.chosen_mask(target)
                | host.entity_zone(target).map_or(0, |zone| costs.mask(zone))
        })
    }

    pub(super) fn preview_target_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        rule: &TargetSpecRef<'_>,
        payment: TargetPayment<'_>,
    ) -> Result<SpellPreview, SpellError> {
        self.preview_target_group_with(
            context, priority, eval, option, rule, payment, None, true, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn preview_target_group_with(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        rule: &TargetSpecRef<'_>,
        TargetPayment {
            cost,
            locked,
            declared,
            remaining,
        }: TargetPayment<'_>,
        discover: Option<DiscoverHints<'_>>,
        needs_group: bool,
        meta: Option<SpellCardMeta>,
    ) -> Result<SpellPreview, SpellError> {
        let targeted = self.targeted_costs_with(
            context,
            eval.host,
            (option.actor, priority.active(), option.source),
            cost,
            discover.map(|d| (d.has_local_rules, d.has_chosen_discounts)),
        )?;
        let quote = self.deflect_quote(context, priority, option.actor, cost);
        if let Some(discover) = discover
            && !targeted.is_active()
        {
            let can_pay_zero = quote.can_pay(context.pools, 0);
            if !can_pay_zero {
                self.preview_payment_with(
                    context,
                    priority,
                    option.actor,
                    cost,
                    true,
                    Some(discover.funding),
                    |pools| quote.can_pay(pools, 0),
                )?;
            } else if !needs_group && rule.count != [2, 2] && remaining == 0 && declared.is_empty() {
                let count_power_idx = match meta {
                    Some(m) => m.count_power_index,
                    None => {
                        let card = eval
                            .host
                            .card_definition(option.source)
                            .ok_or(SpellError::InvalidSource)?;
                        self.cached_meta(card)?.and_then(|m| m.count_power_index)
                    }
                };
                if count_power_idx.is_none() {
                    if rule.count[0] == 0 {
                        return Ok(SpellPreview {
                            option,
                            step: PreviewStep::Ready,
                            payment: super::resource_choice::SpellPaymentPreview::payable_fast(),
                        });
                    }
                    if rule.count[0] == 1 {
                        let trash = if meta.is_some_and(|m| !m.has_in_zone_filter) {
                            None
                        } else {
                            self.fixed_trash(eval, rule)
                        };
                        let from_trash = trash.is_some();
                        let explicit = locked.or(trash);
                        let uses_target = meta.map_or_else(
                            || tcg_ir::eval::program_references_target(eval.program),
                            |m| m.program_uses_target,
                        );
                        let zone_mask = if explicit.is_none() {
                            meta.map_or_else(
                                || {
                                    tcg_ir::eval::filter_zone_kind_mask(
                                        self.pack,
                                        eval.program,
                                        rule.item_filter.index,
                                    )
                                },
                                |m| m.target_zone_mask,
                            )
                        } else {
                            u128::MAX
                        };
                        let mut saw_any_target = false;
                        let mut found = false;
                        self.visit_matching_targets_with(
                            context.world,
                            eval,
                            rule,
                            explicit,
                            uses_target,
                            zone_mask,
                            |target| {
                                saw_any_target = true;
                                let tax = if from_trash {
                                    0
                                } else if rule.stat_budget.is_some() {
                                    self.budget_target_deflect(context, eval, target)?
                                } else {
                                    self.target_deflect(context, eval, target)?.0
                                };
                                if tax == 0 || quote.can_pay(context.pools, u32::from(tax)) {
                                    found = true;
                                    return Ok(false);
                                }
                                Ok(true)
                            },
                        )?;
                        if found {
                            return Ok(SpellPreview {
                                option,
                                step: PreviewStep::Ready,
                                payment: super::resource_choice::SpellPaymentPreview::payable_fast(),
                            });
                        }
                        if !saw_any_target {
                            return Err(SpellError::WrongTargetShape);
                        }
                    }
                }
            }
        }
        let trash = if meta.is_some_and(|m| !m.has_in_zone_filter) {
            None
        } else {
            self.fixed_trash(eval, rule)
        };
        let targets = self.taxed_targets_known_trash(
            context,
            eval,
            rule,
            locked.or(trash),
            trash.is_some(),
        )?;
        let card = eval
            .host
            .card_definition(option.source)
            .ok_or(SpellError::InvalidSource)?;
        if let Some(index) = self.cached_play(card)?.and_then(|spec| count_power(spec)) {
            // The chosen objects determine both the additional payment and
            // reductions. Preserve zero, then quote each attainable group size.
            let mut by_discount = targets.clone();
            by_discount.sort_by_key(|&(object, _)| {
                std::cmp::Reverse(
                    self.rebate_mask(eval.host, option.actor, &targeted, [object])
                        .count_ones(),
                )
            });
            let mut max = 0;
            let mut chosen = Vec::new();
            for &(object, _) in &by_discount {
                chosen.push(object);
                let bindings = TargetBindings::from([(rule.bind.index, chosen.clone())]);
                let bound = EvalContext {
                    targets: &bindings,
                    ..*eval
                };
                let extra = bound.int(index).map_err(VmError::from)?;
                if extra != chosen.len() as i32 {
                    return Err(SpellError::WrongTargetShape);
                }
                let mask =
                    self.rebate_mask(eval.host, option.actor, &targeted, chosen.iter().copied());
                if targeted
                    .payment(mask, extra as u32, 0, option.source, None, |cost| {
                        self.deflect_quote(context, priority, option.actor, cost)
                            .can_pay(context.pools, 0)
                            .then_some(())
                    })
                    .is_ok()
                {
                    max = chosen.len() as u16;
                }
            }
            let payment =
                self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                    self.deflect_quote(context, priority, option.actor, cost)
                        .can_pay(pools, 0)
                        || max > 0
                })?;
            let mut group = payable_group_with_waivers(
                targets,
                [0, max.min(rule.count[1])],
                Vec::new(),
                |_| true,
            );
            group.weights = group.candidates.iter().map(|&object| (object, 1)).collect();
            return Ok(SpellPreview {
                option,
                step: PreviewStep::Target(group),
                payment,
            });
        }
        let pair = rule.count == [2, 2];
        let joint = targeted.is_active() || remaining > 0 || !declared.is_empty();
        if pair || (rule.count[1] == 1 && joint) {
            let price = |(object, tax): (EntityRef, u16)| TargetPrice {
                mask: self.rebate_mask(eval.host, option.actor, &targeted, [object]),
                tax: u32::from(tax),
                waived: context.board.waives_ordered_deflect(context.world, object),
            };
            let prices: Vec<_> = targets.iter().copied().map(price).collect();
            let mut options = Vec::new();
            let mut indices = Vec::new();
            for (i, &(first, _)) in targets.iter().enumerate() {
                if pair {
                    for (j, &(second, _)) in targets.iter().enumerate().skip(i + 1) {
                        let group = rule.group_constraint.ok_or(SpellError::WrongTargetShape)?;
                        if eval
                            .group(group.index, &[first, second])
                            .map_err(VmError::from)?
                        {
                            options.push(prices[i].combine(prices[j]));
                            indices.push((i, j));
                        }
                    }
                } else {
                    options.push(prices[i]);
                    indices.push((i, i));
                }
            }
            // Skipping an optional single target is also a possible completion.
            // It has no index in the projected candidate list.
            if rule.count[0] == 0 {
                options.push(TargetPrice::default());
            }
            if options.is_empty() {
                return Err(SpellError::WrongTargetShape);
            }
            let prior =
                declared
                    .iter()
                    .flatten()
                    .try_fold(TargetPrice::default(), |sum, object| {
                        let index = targets
                            .iter()
                            .position(|(card, _)| card == object)
                            .ok_or(SpellError::StaleDeclaration)?;
                        Ok::<_, SpellError>(sum.combine(prices[index]))
                    })?;
            let suffix = completions(prior, &options, remaining);
            let payable = |pools: &ResourcePools, current: TargetPrice| {
                suffix.iter().any(|later| {
                    let total = later.combine(current);
                    targeted
                        .payment(total.mask, 0, total.tax, option.source, None, |cost| {
                            self.deflect_quote(context, priority, option.actor, cost)
                                .can_pay(pools, total.tax)
                                .then_some(())
                        })
                        .is_ok()
                })
            };
            let payment =
                self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                    options.iter().any(|&current| payable(pools, current))
                })?;
            let mut offered = vec![false; targets.len()];
            let mut payable_pairs = Vec::new();
            if payment.can_continue() {
                for ((first, second), current) in indices.into_iter().zip(options) {
                    if payable(context.pools, current) {
                        offered[first] = true;
                        offered[second] = true;
                        payable_pairs.push((first, second));
                    }
                }
            }
            let mut mapping = vec![0; targets.len()];
            let mut candidates = Vec::new();
            for (index, (target, offered)) in targets.into_iter().zip(offered).enumerate() {
                if offered {
                    mapping[index] = u16::try_from(candidates.len())
                        .map_err(|_| SpellError::WrongTargetShape)?;
                    candidates.push(target);
                }
            }
            let mut count = rule.count;
            if count[0] == 0 && !payable(context.pools, TargetPrice::default()) {
                count[0] = 1;
            }
            let mut group = payable_group_with_waivers(candidates, count, Vec::new(), |_| true);
            if pair {
                group.payable_pairs = Some(
                    payable_pairs
                        .into_iter()
                        .map(|(first, second)| [mapping[first], mapping[second]])
                        .collect(),
                );
            }
            return Ok(SpellPreview {
                option,
                step: PreviewStep::Target(group),
                payment,
            });
        }
        let minimum = lowest_group_tax(&targets, rule.count[0])?;
        let waivers = if rule.count[1] > 1 {
            targets
                .iter()
                .filter_map(|&(target, _)| {
                    context
                        .board
                        .waives_ordered_deflect(context.world, target)
                        .then_some(target)
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if rule.count[0] == 0 && rule.count[1] > 1 && joint {
            // A target in any execution may discount the entire play. Reserve
            // taxes already declared, and allow a later execution to earn the
            // discount or waive them. The final quote uses only actual picks.
            let chosen: Vec<_> = declared.iter().flatten().copied().collect();
            let reserved = self.group_tax(context, eval, rule, &chosen)?;
            let waived = chosen
                .iter()
                .any(|&object| context.board.waives_ordered_deflect(context.world, object))
                || (remaining > 0 && !waivers.is_empty());
            let available = self.rebate_mask(
                eval.host,
                option.actor,
                &targeted,
                chosen
                    .iter()
                    .copied()
                    .chain(targets.iter().map(|&(object, _)| object)),
            );
            let funding =
                self.deflect_quote(context, priority, option.actor, targeted.price(available));
            let quote = |pools: &ResourcePools, tax: u32| {
                let tax = if waived {
                    0
                } else {
                    reserved.saturating_add(tax)
                };
                targeted
                    .payment(available, 0, tax, option.source, None, |cost| {
                        self.deflect_quote(context, priority, option.actor, cost)
                            .can_pay(pools, tax)
                            .then_some(())
                    })
                    .is_ok()
            };
            let payment =
                self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                    quote(pools, 0) || (!waivers.is_empty() && funding.can_pay(pools, 0))
                })?;
            let mut count = rule.count;
            if !quote(context.pools, 0) {
                count[0] = 1;
            }
            let group = payable_group_with_waivers(targets, count, waivers, |tax| {
                payment.can_continue() && quote(context.pools, tax)
            });
            return Ok(SpellPreview {
                option,
                step: PreviewStep::Target(group),
                payment,
            });
        }
        let payment =
            self.preview_payment_with(
                context,
                priority,
                option.actor,
                cost,
                true,
                discover.map(|d| d.funding),
                |pools| quote.can_pay(pools, minimum),
            )?;
        let group = payable_group_with_waivers(targets, rule.count, waivers, |tax| {
            payment.can_continue() && quote.can_pay(context.pools, tax)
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
        let card = eval
            .host
            .card_definition(eval.source)
            .ok_or(SpellError::InvalidSource)?;
        let extra = if let Some(index) = self.cached_play(card)?.and_then(|spec| count_power(spec))
        {
            u32::try_from(eval.int(index).map_err(VmError::from)?)
                .map_err(|_| SpellError::WrongTargetShape)?
        } else {
            0
        };
        targeted.payment(
            mask,
            extra,
            tax,
            eval.source,
            Some(context.board.target_discount(eval.source)),
            |cost| {
                self.deflect_quote(context, priority, eval.actor, cost)
                    .plan(context.pools, tax)
            },
        )
    }

    pub(super) fn taxed_targets(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &TargetSpecRef<'_>,
        zone: Option<ZoneId>,
    ) -> Result<Vec<(EntityRef, u16)>, SpellError> {
        let from_trash = self.fixed_trash(eval, rule).is_some();
        self.taxed_targets_known_trash(context, eval, rule, zone, from_trash)
    }

    fn taxed_targets_known_trash(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &TargetSpecRef<'_>,
        zone: Option<ZoneId>,
        from_trash: bool,
    ) -> Result<Vec<(EntityRef, u16)>, SpellError> {
        self.matching_targets(context.world, eval, rule, zone)?
            .into_iter()
            .map(|target| {
                let tax = if from_trash {
                    0
                } else if rule.stat_budget.is_some() {
                    self.budget_target_deflect(context, eval, target)?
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
        if self.fixed_trash(eval, rule).is_some()
            || group
                .iter()
                .any(|&target| context.board.waives_ordered_deflect(context.world, target))
        {
            return Ok(0);
        }
        group.iter().try_fold(0, |total, &target| {
            let fee = if rule.stat_budget.is_some() {
                self.budget_target_deflect(context, eval, target)?
            } else {
                self.target_deflect(context, eval, target)?.0
            };
            Ok(total + u32::from(fee))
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

pub(super) fn payable_group_with_waivers(
    mut targets: Vec<(EntityRef, u16)>,
    [min, max]: [u16; 2],
    deflect_waivers: Vec<EntityRef>,
    affordable: impl Fn(u32) -> bool,
) -> SpellTargetGroup {
    let base_payable = affordable(0);
    targets.retain(|&(_, tax)| {
        !deflect_waivers.is_empty() || (base_payable && (tax == 0 || affordable(u32::from(tax))))
    });
    let max = max.min(u16::try_from(targets.len()).unwrap_or(u16::MAX));
    let cap = if max > 1 || !deflect_waivers.is_empty() {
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
        deflect_waivers,
        requires_waiver: !base_payable,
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
