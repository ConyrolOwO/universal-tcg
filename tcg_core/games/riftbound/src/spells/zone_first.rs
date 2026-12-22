//! Field-first spell declarations, including authenticated concealed casts.

use tcg_ir::play_spec::declared_zone::{ZoneFirstChoice, ZoneFirstRef};

use super::*;

pub const SPELL_CHOOSE_ZONE: u16 = 0x2c0;

#[derive(Clone, Copy)]
struct Field {
    zone: ZoneId,
    source: EntityRef,
}

// A later execution may satisfy the minimum target count using the same
// object. Prefer a waiver over a zero-tax object, since it covers every group.
fn reserve_targets(
    context: &SpellContext<'_, impl SpellState>,
    choices: &[(EntityRef, u16)],
    count: usize,
    required: bool,
    eligible: impl Fn(EntityRef) -> bool,
) -> Vec<(EntityRef, u16)> {
    if count == 0 {
        return Vec::new();
    }
    let waive = |card| context.board.waives_ordered_deflect(context.world, card);
    let Some(best) = choices
        .iter()
        .copied()
        .filter(|(card, _)| eligible(*card))
        .min_by_key(|&(card, tax)| (!waive(card), tax))
    else {
        return Vec::new();
    };
    if required || waive(best.0) {
        vec![best; count]
    } else {
        Vec::new()
    }
}

pub(super) struct ZoneFirstPreview {
    fields: Vec<Field>,
    concealed: Option<ConcealedRecord>,
}

#[derive(Clone)]
pub struct ZoneFirstBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    concealed: Option<ConcealedRecord>,
    stage: Stage,
    pub(crate) budget: Option<SpellTargetBudget>,
    earlier: Vec<(ZoneId, Vec<EntityRef>)>,
    actions: Vec<ActionSpec>,
}

#[derive(Clone)]
enum Stage {
    Zone(Vec<Field>),
    Target { zone: ZoneId, min: u16 },
}

pub enum ZoneFirstProgress {
    Target(Box<ZoneFirstBallot>),
    Ready(PreparedZoneFirst),
}

pub struct PreparedZoneFirst {
    option: SpellOption,
    window: Window,
    concealed: Option<ConcealedRecord>,
    groups: Vec<(ZoneId, Vec<EntityRef>)>,
}

impl PreparedZoneFirst {
    pub const fn option(&self) -> SpellOption {
        self.option
    }
}

impl ZoneFirstBallot {
    pub(super) fn new(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        preview: ZoneFirstPreview,
    ) -> Self {
        let actions = preview
            .fields
            .iter()
            .map(|field| ActionSpec {
                kind: SPELL_CHOOSE_ZONE,
                subject: Some(field.source),
                aux: u16::from(field.zone.0),
                ..ActionSpec::default()
            })
            .collect();
        Self {
            request,
            option,
            window,
            concealed: preview.concealed,
            stage: Stage::Zone(preview.fields),
            budget: None,
            earlier: Vec::new(),
            actions,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }
    pub const fn option(&self) -> SpellOption {
        self.option
    }
    pub fn selected_zone(&self) -> Option<ZoneId> {
        match self.stage {
            Stage::Zone(_) => None,
            Stage::Target { zone, .. } => Some(zone),
        }
    }

    fn schema(&self) -> ChoiceSchema {
        match self.stage {
            Stage::Zone(_) => ChoiceSchema::Option,
            Stage::Target { min, .. } => ChoiceSchema::Set {
                min,
                max: if self.budget.is_some() {
                    self.actions.len() as u16
                } else {
                    u16::from(!self.actions.is_empty())
                },
            },
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.option.actor,
            schema: self.schema(),
            actions: &self.actions,
        }
    }

    fn validate_response(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        window: Window,
        actor: SeatId,
        response: &SpellTargetResponse<'_>,
    ) -> Result<Vec<EntityRef>, SpellError> {
        let view = cache.observe_view();
        if view.viewer != actor || self.option.actor != actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if self.window != window
            || self.request != response.request
            || !cache.is_current(world)
            || view.choice_schema != Some(self.schema())
        {
            return Err(SpellError::StaleDeclaration);
        }
        let minimum = match self.stage {
            Stage::Zone(_) => 1,
            Stage::Target { min, .. } => usize::from(min),
        };
        let max = if self.budget.is_some() {
            self.actions.len()
        } else {
            1
        };
        if !(minimum..=max).contains(&response.options.len())
            || response
                .options
                .iter()
                .enumerate()
                .any(|(i, x)| response.options[..i].contains(x))
        {
            return Err(SpellError::WrongTargetShape);
        }
        let visible = view.candidates.ok_or(SpellError::StaleDeclaration)?;
        response
            .options
            .iter()
            .map(|&index| {
                let position = usize::from(index);
                let expected = self
                    .actions
                    .get(position)
                    .ok_or(SpellError::WrongTargetShape)?;
                let action = visible.get(position).ok_or(SpellError::StaleDeclaration)?;
                let object = action
                    .subject
                    .and_then(|handle| cache.resolve_handle(world, handle))
                    .filter(|&object| Some(object) == expected.subject)
                    .ok_or(SpellError::StaleDeclaration)?;
                if (action.kind, action.aux, action.cost_ref)
                    != (expected.kind, expected.aux, expected.cost_ref)
                {
                    return Err(SpellError::StaleDeclaration);
                }
                Ok(object)
            })
            .collect()
    }
}

impl<'p> Spells<'p> {
    pub(super) fn preview_zone_first(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        selected: &SelectedSpell<'p>,
        cost: &BoxCost,
    ) -> Result<SpellPreview, SpellError> {
        let rule = selected
            .spec
            .zone_first
            .ok_or(SpellError::WrongTargetShape)?;
        let [target] = selected.spec.targets.as_slice() else {
            return Err(SpellError::WrongTargetShape);
        };
        let field_candidates = self.zone_options(context, eval.host, option, rule);
        let targets = self.taxed_targets(context, eval, target, None)?;
        let prices = self.targeted_costs(
            context,
            eval.host,
            (option.actor, priority.active(), option.source),
            cost,
        )?;
        let reserve = reserve_targets(
            context,
            &targets,
            usize::from(context.board.paid_base_repeats(option.source)),
            target.count[0] > 0,
            |object| {
                field_candidates
                    .iter()
                    .any(|field| rule.allows_target(eval.host, field.zone, object))
            },
        );
        let quote = |pools: &ResourcePools, target: Option<(EntityRef, u16)>| {
            let picks = target.into_iter().chain(reserve.iter().copied());
            let mask =
                self.rebate_mask(eval.host, option.actor, &prices, picks.clone().map(|p| p.0));
            let waived = picks
                .clone()
                .any(|(object, _)| context.board.waives_ordered_deflect(context.world, object));
            let tax = if waived {
                0
            } else {
                picks.map(|(_, tax)| u32::from(tax)).sum()
            };
            prices
                .payment(mask, 0, tax, option.source, None, |cost| {
                    self.deflect_quote(context, priority, option.actor, cost)
                        .plan(pools, tax)
                })
                .is_ok()
        };
        let viable = |field: &Field, pools: &ResourcePools| {
            (target.count[0] == 0 && quote(pools, None))
                || targets.iter().copied().any(|choice| {
                    rule.allows_target(eval.host, field.zone, choice.0)
                        && quote(pools, Some(choice))
                })
        };
        if field_candidates.is_empty() {
            return Err(SpellError::WrongTargetShape);
        }
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                field_candidates.iter().any(|field| viable(field, pools))
            })?;
        let fields = field_candidates
            .into_iter()
            .filter(|field| !payment.can_continue() || viable(field, context.pools))
            .collect();
        Ok(SpellPreview {
            option,
            step: PreviewStep::ZoneFirst(ZoneFirstPreview {
                fields,
                concealed: selected.reveal,
            }),
            payment,
        })
    }

    fn zone_options(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        view: &impl ExprHost,
        option: SpellOption,
        rule: ZoneFirstRef<'_>,
    ) -> Vec<Field> {
        let association = pack_symbol(self.pack, "relation", "site");
        let locked = match option.origin {
            SpellOrigin::Concealed { site, .. } if rule.use_locked_zone => Some(site),
            _ => None,
        };
        let mut result: Vec<Field> = view
            .zone_members(self.zones.battlefield_cards)
            .into_iter()
            .flatten()
            .filter_map(|source| {
                let zone = view.associated_zone(association?, source)?;
                if !self.zones.is_battlefield(context.world, zone)
                    || view.zone_kind(zone) != Some(rule.zone_kind.id)
                    || locked.is_some_and(|locked| locked != zone)
                    || rule.actor_controlled && view.controller(source) != Some(option.actor)
                    || rule.actor_object_type.is_some_and(|kind| {
                        !view.zone_members(zone).into_iter().flatten().any(|object| {
                            view.controller(object) == Some(option.actor)
                                && view.card_definition(object).is_some_and(|card| {
                                    has_type(&self.pack.cards[card.0 as usize], kind.id)
                                })
                        })
                    })
                {
                    return None;
                }
                Some(Field { zone, source })
            })
            .collect();
        if let Some(kind) = rule.opponent_zone_kind
            && let Some(other) = opponent::opposing_seat(context.world, option.actor)
            && let Some(zone) = self.zones.owned(other, SeatZone::Base)
            && view.zone_kind(zone) == Some(kind.id)
        {
            result.push(Field {
                zone,
                source: option.source,
            });
        }
        result
    }

    pub(crate) fn select_zone_first(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &ZoneFirstBallot,
        cache: &ObservationCache,
        (actor, response): (SeatId, SpellTargetResponse<'_>),
        next: NonZeroU32,
    ) -> Result<ZoneFirstProgress, SpellError> {
        let bound =
            ballot.validate_response(context.world, cache, priority.window(), actor, &response)?;
        let option = ballot.option;
        if let Stage::Target { zone, .. } = ballot.stage {
            let mut groups = ballot.earlier.clone();
            groups.push((zone, bound));
            let count = usize::from(context.board.paid_base_repeats(option.source));
            if groups.len() <= count {
                let selected =
                    self.select_zone_first_spell(context, priority, option, ballot.concealed)?;
                let preview =
                    self.preview_selected(context, priority, actor, option.source, &selected)?;
                let PreviewStep::ZoneFirst(mut fields) = preview.step else {
                    return Err(SpellError::StaleDeclaration);
                };
                let mut viable = Vec::new();
                for field in fields.fields {
                    let (actions, min, _) = self.zone_target_actions(
                        context, priority, &selected, option, field, &groups,
                    )?;
                    if !actions.is_empty() || min == 0 {
                        viable.push(field);
                    }
                }
                if viable.is_empty() {
                    return Err(SpellError::Unaffordable);
                }
                fields.fields = viable;
                let mut ballot = ZoneFirstBallot::new(next, option, ballot.window, fields);
                ballot.earlier = groups;
                return Ok(ZoneFirstProgress::Target(Box::new(ballot)));
            }
            return Ok(ZoneFirstProgress::Ready(PreparedZoneFirst {
                option,
                window: ballot.window,
                concealed: ballot.concealed,
                groups,
            }));
        }
        let Stage::Zone(fields) = &ballot.stage else {
            unreachable!("target stage already returned")
        };
        let field = fields
            .get(usize::from(response.options[0]))
            .ok_or(SpellError::WrongTargetShape)?;
        let selected = self.select_zone_first_spell(context, priority, option, ballot.concealed)?;
        let (actions, min, budget) = self.zone_target_actions(
            context,
            priority,
            &selected,
            option,
            *field,
            &ballot.earlier,
        )?;
        if actions.is_empty() && min == 1 {
            return Err(SpellError::Unaffordable);
        }
        Ok(ZoneFirstProgress::Target(Box::new(ZoneFirstBallot {
            request: next,
            option,
            window: ballot.window,
            concealed: ballot.concealed,
            earlier: ballot.earlier.clone(),
            budget,
            stage: Stage::Target {
                zone: field.zone,
                min,
            },
            actions,
        })))
    }

    fn zone_target_actions(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        selected: &SelectedSpell<'_>,
        option: SpellOption,
        field: Field,
        earlier: &[(ZoneId, Vec<EntityRef>)],
    ) -> Result<(Vec<ActionSpec>, u16, Option<SpellTargetBudget>), SpellError> {
        let actor = option.actor;
        let view = context.board.expressions(context.world);
        let eval = EvalContext {
            pack: self.pack,
            program: selected.spec.program(),
            host: &view,
            actor,
            source: option.source,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
        };
        let rule = selected
            .spec
            .zone_first
            .ok_or(SpellError::WrongTargetShape)?;
        let fields = self.zone_options(context, &view, option, rule);
        if !fields
            .iter()
            .any(|entry| entry.zone == field.zone && entry.source == field.source)
        {
            return Err(SpellError::StaleDeclaration);
        }
        let [target] = selected.spec.targets.as_slice() else {
            return Err(SpellError::WrongTargetShape);
        };
        let mut quoted = Vec::new();
        let choices = self.taxed_targets(context, &eval, target, None)?;
        for object in earlier.iter().flat_map(|(_, targets)| targets) {
            quoted.push(
                choices
                    .iter()
                    .copied()
                    .find(|(card, _)| card == object)
                    .ok_or(SpellError::StaleDeclaration)?,
            );
        }
        let remaining = usize::from(context.board.paid_base_repeats(option.source))
            .checked_sub(earlier.len())
            .ok_or(SpellError::StaleDeclaration)?;
        quoted.extend(reserve_targets(
            context,
            &choices,
            remaining,
            target.count[0] > 0,
            |object| {
                fields
                    .iter()
                    .any(|f| rule.allows_target(&view, f.zone, object))
            },
        ));
        let min = if target.count[0] == 0
            && self
                .zone_first_payment(context, priority, &eval, selected, &quoted, false)?
                .is_some()
        {
            0
        } else {
            1
        };
        let mut actions = Vec::new();
        for (object, tax) in choices {
            if !rule.allows_target(&view, field.zone, object) {
                continue;
            }
            quoted.push((object, tax));
            if self
                .zone_first_payment(context, priority, &eval, selected, &quoted, false)?
                .is_some()
            {
                actions.push(ActionSpec {
                    kind: SPELL_TARGET_ACTION,
                    subject: Some(object),
                    cost_ref: tax,
                    aux: target
                        .stat_budget
                        .and_then(|b| b.weight(&view, object))
                        .unwrap_or_default()
                        .max(0) as u16,
                    ..ActionSpec::default()
                });
            }
            quoted.pop();
        }
        let budget = if let Some(b) = target.stat_budget {
            let total = actions
                .iter()
                .map(|action| u32::from(action.cost_ref))
                .sum::<u32>();
            let cost =
                self.box_cost(context, &eval, selected.spec.card, selected.cost_override())?;
            let prices = self.targeted_costs(
                context,
                &view,
                (actor, priority.active(), option.source),
                &cost,
            )?;
            let mask = self.rebate_mask(
                &view,
                actor,
                &prices,
                quoted.iter().map(|&(target, _)| target),
            );
            let prior = quoted.iter().map(|&(_, tax)| u32::from(tax)).sum::<u32>();
            let cap = target_payment::deflect_cap(total, |tax| {
                let tax = prior.saturating_add(tax);
                prices
                    .payment(mask, 0, tax, option.source, None, |cost| {
                        self.deflect_quote(context, priority, actor, cost)
                            .plan(context.pools, tax)
                    })
                    .is_ok()
            });
            Some(SpellTargetBudget {
                max_total_stat: b.limit,
                max_total_deflect: cap,
            })
        } else {
            None
        };
        Ok((actions, min, budget))
    }

    fn select_zone_first_spell(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        concealed: Option<ConcealedRecord>,
    ) -> Result<SelectedSpell<'p>, SpellError> {
        let selected = if let Some(record) = concealed {
            if (record.actor, record.source) != (option.actor, option.source) {
                return Err(SpellError::StaleDeclaration);
            }
            self.select_concealed(context, priority, record)?
        } else {
            self.select_spell(context, priority, option.actor, option.source)?
        };
        if (selected.origin, selected.timing) != (option.origin, option.timing)
            || selected.spec.zone_first.is_none()
        {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(selected)
    }

    fn zone_first_payment(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        selected: &SelectedSpell<'_>,
        targets: &[(EntityRef, u16)],
        finalizing: bool,
    ) -> Result<Option<CostBundle>, SpellError> {
        let cost = self.box_cost(context, eval, selected.spec.card, selected.cost_override())?;
        let prices = self.targeted_costs(
            context,
            eval.host,
            (eval.actor, priority.active(), eval.source),
            &cost,
        )?;
        let mask = self.rebate_mask(
            eval.host,
            eval.actor,
            &prices,
            targets.iter().map(|&(target, _)| target),
        );
        let waived = targets
            .iter()
            .any(|&(object, _)| context.board.waives_ordered_deflect(context.world, object));
        let tax = if waived {
            0
        } else {
            targets.iter().map(|&(_, tax)| u32::from(tax)).sum()
        };
        match prices.payment(
            mask,
            0,
            tax,
            eval.source,
            finalizing.then(|| context.board.target_discount(eval.source)),
            |cost| {
                self.deflect_quote(context, priority, eval.actor, cost)
                    .plan(context.pools, tax)
            },
        ) {
            Ok(cost) => Ok(Some(cost)),
            Err(SpellError::Unaffordable) => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub(crate) fn cast_zone_first(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        prepared: &PreparedZoneFirst,
    ) -> Result<ChainId, SpellError> {
        let option = prepared.option;
        if priority.window() != prepared.window {
            return Err(SpellError::StaleDeclaration);
        }
        let selected =
            self.select_zone_first_spell(context, priority, option, prepared.concealed)?;
        if prepared.groups.len() != 1 + usize::from(context.board.paid_base_repeats(option.source))
        {
            return Err(SpellError::StaleDeclaration);
        }
        let (fields, costs): (Vec<ZoneFirstChoice>, CostBundle) = {
            let view = context.board.expressions(context.world);
            let rule = selected
                .spec
                .zone_first
                .ok_or(SpellError::WrongTargetShape)?;
            let sites = self.zone_options(context, &view, option, rule);
            let mut fields = Vec::new();
            for (zone, targets) in &prepared.groups {
                if !sites.iter().any(|field| field.zone == *zone)
                    || targets
                        .iter()
                        .any(|&target| !rule.allows_target(&view, *zone, target))
                {
                    return Err(SpellError::StaleDeclaration);
                }
                fields.push(
                    rule.bind_choice(&view, *zone)
                        .ok_or(SpellError::StaleDeclaration)?,
                );
            }
            let eval = EvalContext {
                pack: self.pack,
                program: selected.spec.program(),
                host: &view,
                actor: option.actor,
                source: option.source,
                registers: &Bindings::new(),
                inputs: &Bindings::new(),
                targets: &TargetBindings::new(),
            };
            let [target] = selected.spec.targets.as_slice() else {
                return Err(SpellError::WrongTargetShape);
            };
            let choices = self.taxed_targets(context, &eval, target, None)?;
            let quoted: Vec<_> = prepared
                .groups
                .iter()
                .flat_map(|(_, cards)| cards)
                .map(|object| {
                    choices
                        .iter()
                        .copied()
                        .find(|choice| choice.0 == *object)
                        .ok_or(SpellError::StaleDeclaration)
                })
                .collect::<Result<_, _>>()?;
            let costs = self
                .zone_first_payment(context, priority, &eval, &selected, &quoted, true)?
                .ok_or(SpellError::Unaffordable)?;
            (fields, costs)
        };
        let field = fields[0];
        let mut plan = self.prepare_selected(
            context,
            priority,
            SpellChoice {
                actor: option.actor,
                source: option.source,
                targets: std::slice::from_ref(&prepared.groups[0].1),
                chain_target: None,
            },
            super::object_cost::AdditionalChoice::ZoneFirst { field, costs },
            selected,
        )?;
        for (field, (_, group)) in fields.into_iter().zip(&prepared.groups).skip(1) {
            plan.extra_zones.push(ExecutionZone::First(field));
            plan.request.targets.push(TargetSelection {
                spec: (&plan.spec.targets[0]).into(),
                objects: group.clone(),
            });
        }
        self.commit_cast(context, priority, &plan, 1)
    }
}
