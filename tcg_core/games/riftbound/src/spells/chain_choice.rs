//! Public spell targets on the Chain, one per paid execution.

use super::{
    ordered_strikes::OrderedCost,
    repeat_choice::{RepeatQuote, mark_repeat_payment},
    *,
};

pub const SELECT_CHAIN_SPELL: u16 = 0x296;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChainSpellStage {
    Repeat,
    Target { execution: u16 },
    PrecedingTarget,
}

type ChainCandidates = Vec<(ChainTargetChoice, Option<EntityRef>)>;

pub(super) struct ChainQuote {
    candidates: ChainCandidates,
    preceding: Vec<(EntityRef, ChainCandidates)>,
    repeat: Option<RepeatQuote>,
}

#[derive(Clone)]
pub struct ChainSpellBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    stage: ChainSpellStage,
    paid_repeat: bool,
    preceding: Option<EntityRef>,
    prior_units: Vec<EntityRef>,
    chosen: Vec<ChainTargetChoice>,
    candidates: Vec<ChainTargetChoice>,
    actions: Vec<ActionSpec>,
}

impl ChainSpellBallot {
    pub(crate) fn candidate_chain_target(&self, index: usize) -> Option<ChainId> {
        if !matches!(self.stage, ChainSpellStage::Target { .. }) {
            return None;
        }
        self.candidates
            .get(index)
            .map(|choice| ChainId::from_declaration(choice.item()))
    }

    pub(crate) fn preceding_target(&self) -> Option<EntityRef> {
        self.preceding
    }

    pub(crate) fn selected_chain_targets(&self) -> &[ChainTargetChoice] {
        &self.chosen
    }

    pub(super) fn initial(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        details: ChainQuote,
    ) -> Self {
        if !details.preceding.is_empty() {
            return Self {
                request,
                option,
                window,
                stage: ChainSpellStage::PrecedingTarget,
                paid_repeat: false,
                preceding: None,
                prior_units: Vec::new(),
                chosen: Vec::new(),
                candidates: Vec::new(),
                actions: details
                    .preceding
                    .iter()
                    .map(|&(unit, _)| ActionSpec {
                        kind: SPELL_TARGET_ACTION,
                        subject: Some(unit),
                        ..Default::default()
                    })
                    .collect(),
            };
        }
        if let Some(fee) = details.repeat {
            let mut actions = Vec::with_capacity(2);
            if fee.payable {
                actions.push(ActionSpec {
                    kind: SPELL_REPEAT_PAY_ACTION,
                    cost_ref: 1,
                    ..Default::default()
                });
            }
            actions.push(ActionSpec {
                kind: SPELL_REPEAT_SKIP_ACTION,
                ..Default::default()
            });
            Self {
                request,
                option,
                window,
                stage: ChainSpellStage::Repeat,
                paid_repeat: false,
                preceding: None,
                prior_units: Vec::new(),
                chosen: Vec::new(),
                candidates: Vec::new(),
                actions,
            }
        } else {
            Self::targets(
                request,
                option,
                window,
                false,
                None,
                Vec::new(),
                details.candidates,
            )
        }
    }

    fn targets(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        paid_repeat: bool,
        preceding: Option<EntityRef>,
        chosen: Vec<ChainTargetChoice>,
        details: ChainCandidates,
    ) -> Self {
        let execution = chosen.len() as u16;
        let (candidates, actions) = details
            .into_iter()
            .map(|(choice, subject)| {
                (
                    choice,
                    ActionSpec {
                        kind: SELECT_CHAIN_SPELL,
                        subject,
                        aux: execution,
                        ..Default::default()
                    },
                )
            })
            .unzip();
        Self {
            request,
            option,
            window,
            stage: ChainSpellStage::Target { execution },
            paid_repeat,
            preceding,
            prior_units: Vec::new(),
            chosen,
            candidates,
            actions,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }
    pub const fn option(&self) -> SpellOption {
        self.option
    }
    pub const fn window(&self) -> Window {
        self.window
    }
    pub const fn stage(&self) -> ChainSpellStage {
        self.stage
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
        index: u16,
    ) -> Result<ActionSpec, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.option.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        let index = usize::from(index);
        let expected = self
            .actions
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        let choice = view
            .candidates
            .filter(|choices| {
                cache.is_current(world)
                    && view.choice_schema == Some(ChoiceSchema::Option)
                    && choices.len() == self.actions.len()
            })
            .and_then(|choices| choices.get(index))
            .ok_or(SpellError::StaleDeclaration)?;
        if choice.kind != expected.kind
            || choice.cost_ref != expected.cost_ref
            || choice.aux != expected.aux
            || choice.flags != 0
            || choice.target.is_some()
            || choice.subject.is_some() != expected.subject.is_some()
            || choice
                .subject
                .and_then(|handle| cache.resolve_handle(world, handle))
                != expected.subject
        {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(*expected)
    }
}

pub(crate) enum ChainSpellProgress {
    Choose(ChainSpellBallot),
    Committed(ChainId),
}

pub(super) fn supports_chain_declaration(spec: &PlaySpecRef<'_>) -> bool {
    spec.modes.is_none()
        && spec.additional_cost.is_none()
        && spec.chain_target.as_ref().is_some_and(|chain| {
            match (chain.after_target, spec.targets.as_slice()) {
                (None, []) => spec.repeat_costs.len() <= 1,
                (Some(role), [target]) => {
                    target.bind.index == role.index
                        && target.count == [1, 1]
                        && target.group_constraint.is_none()
                        && spec.repeat_costs.is_empty()
                }
                _ => false,
            }
        })
}

impl<'p> Spells<'p> {
    pub(crate) fn energy_add_options(
        &self,
        world: &WorldState,
        board: &impl ExprHost,
        actor: SeatId,
    ) -> Vec<(EntityRef, u16)> {
        let registers = Bindings::new();
        let targets = TargetBindings::new();
        let bases = [SeatZone::Base, SeatZone::Legend]
            .into_iter()
            .filter_map(|zone| self.zones.owned(actor, zone));
        let mut options = Vec::new();
        for zone in bases.chain(self.zones.active_battlefields(world)) {
            let Some(kind) = board.zone_kind(zone) else {
                continue;
            };
            for &id in world.members(zone).unwrap_or_default() {
                let Some(source) = world.bind_entity(id) else {
                    continue;
                };
                let Some(state) = world.resolve_entity(source) else {
                    continue;
                };
                if board.controller(source) != Some(actor)
                    || state.orientation != crate::setup::READY
                {
                    continue;
                }
                let Some(declarations) = self.payment_sources.get(&state.definition) else {
                    continue;
                };
                for declaration in declarations {
                    if !declaration.active_zones.iter().any(|zone| zone.id == kind)
                        || declaration.usage_limit.is_some()
                        || !declaration.body.is_empty()
                        || !declaration.targets.is_empty()
                    {
                        continue;
                    }
                    let [stage] = declaration.cost.stages.as_slice() else {
                        continue;
                    };
                    let [
                        PaymentRef::Object {
                            action: tcg_ir::play_spec::ObjectCostActionRef::Exhaust,
                            candidates,
                            count: [1, 1],
                            bind: None,
                        },
                        PaymentRef::Credit {
                            player,
                            resource,
                            amount,
                        },
                    ] = stage.payments.as_slice()
                    else {
                        continue;
                    };
                    if resource.id != self.energy {
                        continue;
                    }
                    let eval = EvalContext {
                        program: declaration.program(),
                        pack: self.pack,
                        host: board,
                        registers: &registers,
                        inputs: &registers,
                        targets: &targets,
                        actor,
                        source,
                    };
                    if !declaration
                        .condition
                        .is_none_or(|condition| eval.bool(condition.index) == Ok(true))
                        || !eval
                            .filter(candidates.index, source)
                            .is_ok_and(|matches| matches)
                        || !eval
                            .player(player.index)
                            .is_ok_and(|recipient| recipient == actor)
                    {
                        continue;
                    }
                    if let Some(energy) = eval
                        .int(amount.index)
                        .ok()
                        .and_then(|amount| u16::try_from(amount).ok())
                        && energy > 0
                        && !options.contains(&(source, energy))
                    {
                        options.push((source, energy));
                    }
                }
            }
        }
        options
    }

    fn chain_quote(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        cost: &BoxCost,
    ) -> Result<ChainQuote, SpellError> {
        let target = spec
            .chain_target
            .as_ref()
            .ok_or(SpellError::WrongTargetShape)?;
        let items = finalized_items(priority, None);
        let chain_candidates = |eval: &EvalContext<'_, '_, _>| {
            target
                .options(eval, &items)
                .map_err(VmError::from)?
                .into_iter()
                .map(|item| {
                    let choice = target
                        .choose(eval, &items, item)
                        .map_err(VmError::from)?
                        .ok_or(SpellError::StaleDeclaration)?;
                    let physical = priority
                        .chain()
                        .iter()
                        .find(|entry| entry.id.get() == item)
                        .and_then(|entry| entry.payload.physical_card());
                    Ok((choice, physical))
                })
                .collect::<Result<ChainCandidates, SpellError>>()
        };
        let (candidates, preceding) = if let Some(role) = target.after_target {
            let [rule] = spec.targets.as_slice() else {
                return Err(SpellError::WrongTargetShape);
            };
            let mut preceding = Vec::new();
            for unit in self.ordinary_targets(context.world, eval, rule)? {
                let targets = TargetBindings::from([(role.index, vec![unit])]);
                let choices = chain_candidates(&EvalContext {
                    targets: &targets,
                    ..*eval
                })?;
                if !choices.is_empty() {
                    preceding.push((unit, choices));
                }
            }
            (Vec::new(), preceding)
        } else {
            (chain_candidates(eval)?, Vec::new())
        };
        let funding = self.deflect_quote(context, priority, eval.actor, cost);
        let repeat = spec
            .repeat_costs
            .first()
            .map(|cost| {
                let mut fee = self.repeat_fee(
                    &funding,
                    context.pools,
                    eval,
                    cost,
                    0,
                    context
                        .board
                        .repeat_energy_rebates(context.world, eval.actor),
                )?;
                let rebate = context
                    .board
                    .optional_cost_rebates(context.world, eval.actor);
                if fee.power == 0 && rebate != 0 {
                    fee.energy = fee.energy.saturating_sub(rebate);
                    let combined = fee.combined(funding.base)?;
                    fee.payable = OrderedCost {
                        base: &combined,
                        ..funding
                    }
                    .plan(context.pools, 0)
                    .is_some();
                }
                Ok::<_, SpellError>(fee)
            })
            .transpose()?;
        Ok(ChainQuote {
            candidates,
            preceding,
            repeat,
        })
    }

    pub(super) fn preview_chain_spell(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        cost: &BoxCost,
    ) -> Result<SpellPreview, SpellError> {
        let mut details = self.chain_quote(context, priority, spec, eval, cost)?;
        if details.candidates.is_empty() && details.preceding.is_empty() {
            return Err(SpellError::WrongTargetShape);
        }
        let reductions = self.targeted_costs(
            context,
            eval.host,
            (option.actor, priority.active(), option.source),
            cost,
        )?;
        let eligible = |pools: &ResourcePools, unit: Option<EntityRef>| {
            let mask = self.rebate_mask(eval.host, option.actor, &reductions, unit);
            reductions
                .payment(mask, 0, 0, option.source, None, |base| {
                    self.deflect_quote(context, priority, option.actor, base)
                        .plan(pools, 0)
                })
                .is_ok()
        };
        let payment = self.preview_payment(context, priority, eval.actor, cost, true, |pools| {
            eligible(pools, None)
                || details
                    .preceding
                    .iter()
                    .any(|(unit, _)| eligible(pools, Some(*unit)))
        })?;
        if payment.can_continue() {
            details
                .preceding
                .retain(|(unit, _)| eligible(context.pools, Some(*unit)));
        }
        Ok(SpellPreview {
            option,
            step: PreviewStep::Chain(details),
            payment,
        })
    }

    pub(crate) fn declare_chain_spell(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        ballot: &ChainSpellBallot,
        cache: &ObservationCache,
        index: u16,
        next: NonZeroU32,
    ) -> Result<ChainSpellProgress, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let action = ballot.bind(context.world, cache, index)?;
        let option = ballot.option;
        let selected = self.select_spell(context, priority, option.actor, option.source)?;
        let PreviewStep::Chain(details) = self
            .preview_selected(context, priority, option.actor, option.source, &selected)?
            .step
        else {
            return Err(SpellError::StaleDeclaration);
        };
        if ballot.stage == ChainSpellStage::Repeat {
            let repeat = action.kind == SPELL_REPEAT_PAY_ACTION;
            if repeat && details.repeat.is_none_or(|fee| !fee.payable) {
                return Err(SpellError::StaleDeclaration);
            }
            return Ok(ChainSpellProgress::Choose(ChainSpellBallot::targets(
                next,
                option,
                ballot.window,
                repeat,
                None,
                Vec::new(),
                details.candidates,
            )));
        }
        let preceding = if ballot.stage == ChainSpellStage::PrecedingTarget {
            Some(action.subject.ok_or(SpellError::StaleDeclaration)?)
        } else {
            ballot.preceding
        };
        if ballot.stage == ChainSpellStage::PrecedingTarget {
            let candidates = details
                .preceding
                .into_iter()
                .find_map(|(unit, choices)| (Some(unit) == preceding).then_some(choices))
                .ok_or(SpellError::StaleDeclaration)?;
            let mut pending = ChainSpellBallot::targets(
                next,
                option,
                ballot.window,
                false,
                preceding,
                ballot.chosen.clone(),
                candidates,
            );
            pending.prior_units = ballot.prior_units.clone();
            return Ok(ChainSpellProgress::Choose(pending));
        }
        let mut chosen = ballot.chosen.clone();
        chosen.push(
            *ballot
                .candidates
                .get(usize::from(index))
                .ok_or(SpellError::WrongTargetShape)?,
        );
        let mut units = ballot.prior_units.clone();
        units.extend(preceding);
        if chosen.iter().enumerate().any(|(i, choice)| {
            let candidates = units.get(i).map_or(Some(&details.candidates), |unit| {
                details
                    .preceding
                    .iter()
                    .find_map(|(candidate, choices)| (candidate == unit).then_some(choices))
            });
            candidates.is_none_or(|options| !options.iter().any(|(current, _)| current == choice))
        }) {
            return Err(SpellError::StaleDeclaration);
        }
        let executions = 1 + u16::from(ballot.paid_repeat);
        if chosen.len()
            < usize::from(executions) + usize::from(context.board.paid_base_repeats(option.source))
        {
            if preceding.is_some() {
                let mut pending = ChainSpellBallot::initial(next, option, ballot.window, details);
                pending.chosen = chosen;
                pending.prior_units = units;
                return Ok(ChainSpellProgress::Choose(pending));
            }
            return Ok(ChainSpellProgress::Choose(ChainSpellBallot::targets(
                next,
                option,
                ballot.window,
                ballot.paid_repeat,
                preceding,
                chosen,
                details.candidates,
            )));
        }
        let host = context.board.expressions(context.world);
        let empty = Bindings::new();
        let targets = TargetBindings::new();
        let eval = EvalContext {
            program: selected.spec.program(),
            pack: self.pack,
            host: &host,
            registers: &empty,
            inputs: &empty,
            targets: &targets,
            actor: option.actor,
            source: option.source,
        };
        let base = self.box_cost(context, &eval, selected.spec.card, selected.cost_override())?;
        let paid = details.repeat.filter(|_| ballot.paid_repeat);
        let cost = paid.map_or_else(|| Ok(base.clone()), |fee| fee.combined(&base))?;
        let reductions = self.targeted_costs(
            context,
            &host,
            (option.actor, priority.active(), option.source),
            &cost,
        )?;
        let mask = self.rebate_mask(&host, option.actor, &reductions, units.iter().copied());
        let mut costs = reductions.payment(
            mask,
            0,
            0,
            option.source,
            Some(context.board.target_discount(option.source)),
            |base| {
                self.deflect_quote(context, priority, option.actor, base)
                    .plan(context.pools, 0)
            },
        )?;
        if let Some(fee) = paid {
            mark_repeat_payment(
                &mut costs,
                selected.spec.repeat_costs[0].id.index,
                fee,
                context.rune_rules,
                &self.legends,
            )?;
        }
        drop(host);
        let first = priority
            .chain()
            .iter()
            .find(|entry| entry.id.get() == chosen[0].item())
            .map(|entry| entry.id)
            .ok_or(SpellError::StaleDeclaration)?;
        let targets: Vec<_> = units.first().map(|&unit| vec![unit]).into_iter().collect();
        let mut plan = self.prepare_selected(
            context,
            priority,
            SpellChoice {
                actor: option.actor,
                source: option.source,
                targets: &targets,
                chain_target: Some(first),
            },
            object_cost::AdditionalChoice::ChainCosts(costs, None),
            selected,
        )?;
        plan.extra_chain_targets = chosen.into_iter().skip(1).collect();
        for unit in units.into_iter().skip(1) {
            plan.request.targets.push(TargetSelection {
                spec: plan.request.targets[0].spec,
                objects: vec![unit],
            });
        }
        self.commit_cast(context, priority, &plan, executions)
            .map(ChainSpellProgress::Committed)
    }
}
