use tcg_ir::play_spec::{TargetSpecRef, read_inline_play_grant};
use tcg_ir::vm::OfferPlayRequest;

use super::*;
use crate::resources::RuneDomain;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructedSpellPermission {
    pub(crate) parent: ChainId,
    pub(crate) actor: SeatId,
    pub(crate) source: EntityRef,
    pub(crate) origin: SpellOrigin,
    pub(crate) exit: ZoneId,
    pub(crate) energy_reduction: u32,
    pub(crate) waive_energy: bool,
    pub(crate) total_discount: u32,
    pub(crate) staged: bool,
}

impl<'p> Spells<'p> {
    pub(crate) fn quote_instructed_spell(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<SpellOption, SpellError> {
        let selected = self.select_spell(context, priority, actor, source)?;
        let preview = self.preview_selected(context, priority, actor, source, &selected)?;
        if !preview.payment.can_continue() {
            return Err(SpellError::Unaffordable);
        }
        Ok(preview.option)
    }
}

#[derive(Clone)]
pub(crate) struct InstructedReplay {
    pub(crate) actor: SeatId,
    pub(crate) source: EntityRef,
    pub(crate) trash: ZoneId,
    pub(crate) chain: ZoneId,
    definition: CardDefId,
    cost: BoxCost,
}

impl<'p> Spells<'p> {
    /// Check a fixed, same-source Trash replay from the resolving inline grant.
    pub(crate) fn prepare_instructed_replay(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        request: OfferPlayRequest,
    ) -> Result<Option<InstructedReplay>, SpellError> {
        let actor = request.player;
        if !context.board.may_play_spell(actor) {
            return Ok(None);
        }
        let source = request.origin.source;
        let Some(state) = context.world.resolve_entity(source) else {
            return Ok(None);
        };
        let trash = self
            .zones
            .owned(actor, SeatZone::Trash)
            .ok_or(SpellError::InvalidSource)?;
        let chain = self
            .zones
            .owned(actor, SeatZone::Chain)
            .ok_or(SpellError::InvalidSource)?;
        if request.optional
            || request.origin.actor != actor
            || state.owner != actor
            || state.controller != actor
            || context.world.locate(source.entity).map(|at| at.zone) != Some(trash)
        {
            return Ok(None);
        }

        let unsupported = || SpellError::Unsupported(state.definition);
        let program = RuleProgram::new(self.pack, request.grant.slot).map_err(VmError::from)?;
        let grant = read_inline_play_grant(self.pack, request.grant)?;
        let ([origin], CostOverrideRef::Alternative(cost), Some(filter), Some(exit)) = (
            grant.origin_zones.as_slice(),
            &grant.cost_override,
            grant.target_filter,
            grant.exit_replacement,
        ) else {
            return Err(unsupported());
        };
        if origin.id != u32::from(self.trash_kind)
            || grant.condition.is_some()
            || grant.id.is_some()
            || !matches!(grant.timing, TimingRef::Immediate)
            || !matches!(grant.duration, GrantDurationRef::Static)
        {
            return Err(unsupported());
        }
        let [stage] = cost.stages.as_slice() else {
            return Err(unsupported());
        };
        let [
            PaymentRef::AnyResource {
                payer: None,
                resources,
                amount,
            },
        ] = stage.payments.as_slice()
        else {
            return Err(unsupported());
        };
        if resources.len() != RuneDomain::ALL.len()
            || !RuneDomain::ALL.into_iter().all(|domain| {
                let id = u32::from(context.rune_rules.power(domain).0);
                resources.iter().any(|resource| resource.id == id)
            })
        {
            return Err(unsupported());
        }

        let view = context.board.expressions(context.world);
        let eval = EvalContext {
            program,
            pack: self.pack,
            host: &view,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
            actor,
            source,
        };
        let filter_node = program.node(filter.index).map_err(VmError::from)?;
        if filter_node.tag.to_native() != symbol_tag("entity")
            || !eval.filter(filter.index, source).map_err(VmError::from)?
            || eval.zone(exit.index).map_err(VmError::from)? != trash
            || eval.int(amount.index).map_err(VmError::from)? != 1
        {
            return Err(unsupported());
        }
        let mut cost = BoxCost {
            energy: 0,
            power: PowerRequirement::OneOf {
                amount: 1,
                domains: RuneDomain::ALL.to_vec(),
            },
        };
        context
            .board
            .apply_combat_spell_cost(context.world, actor, source, &mut cost)?;
        context
            .board
            .adjust_printed_box(context.world, actor, source, &mut cost);
        Ok(Some(InstructedReplay {
            actor,
            source,
            trash,
            chain,
            definition: state.definition,
            cost,
        }))
    }

    pub(crate) fn instructed_targets(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        staged: &InstructedReplay,
    ) -> Result<Vec<(EntityRef, u16)>, SpellError> {
        let spec = self.instructed_spec(staged.definition)?;
        let rule = &spec.targets[0];
        let view = context.board.expressions(context.world);
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
            actor: staged.actor,
            source: staged.source,
        };
        let funding = self.deflect_quote(context, priority, staged.actor, &staged.cost);
        let mut payable = Vec::new();
        for target in self.matching_targets(context.world, &eval, rule, None)? {
            let (tax, _) = self.target_deflect(context, &eval, target)?;
            if funding.plan(context.pools, u32::from(tax)).is_some() {
                payable.push((target, tax));
            }
        }
        Ok(payable)
    }

    pub(crate) fn pay_instructed_spell(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        staged: &InstructedReplay,
        target: EntityRef,
        announced_tax: u16,
    ) -> Result<CastSpell, SpellError> {
        let StagedSource { kind } = live_staged(context.world, staged)?;
        if !self
            .instructed_targets(context, priority, staged)?
            .contains(&(target, announced_tax))
        {
            return Err(SpellError::StaleDeclaration);
        }
        let spec = self.instructed_spec(staged.definition)?;
        let rule = &spec.targets[0];
        let costs = self
            .deflect_quote(context, priority, staged.actor, &staged.cost)
            .plan(context.pools, u32::from(announced_tax))
            .ok_or(SpellError::Unaffordable)?;
        let definition = &self.pack.cards[staged.definition.0 as usize];
        let start = definition.slots.start.to_native();
        let end = start
            .checked_add(definition.slots.len.to_native())
            .ok_or(SpellError::InvalidSource)?;
        let resolve_slot = self.effect_slot(staged.definition, start..end)?;
        let announced = TargetBindings::from([(rule.bind.index, vec![target])]);
        let timing = self.timing_id[2];
        let request = PlayRequest {
            actor: staged.actor,
            source: staged.source,
            grant: PlayGrant {
                origin_kinds: vec![kind],
                timing,
                delivery: Delivery::DeferredInPlace,
            },
            modes: Vec::new(),
            targets: vec![TargetSelection {
                spec: rule.into(),
                objects: vec![target],
            }],
            costs,
        };
        let policy = SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec,
            announced,
            timing,
            locked_target: None,
            reveal: None,
        };
        let paid = play::play(context.world, context.pools, &policy, &request)?;
        Ok(CastSpell {
            definition: staged.definition,
            announcement_facts: Default::default(),
            origin: SpellOrigin::Trash,
            exit_replacement: Some(SpellExit::Resolution(staged.trash)),
            object_cost: None,
            declared_objects: vec![target],
            paid,
            resolve_slot,
            declared_player: None,
            zone_first: None,
            declared_zone: None,
            chain_target: None,
            extra_chain_targets: Vec::new(),
            execution_count: 1,
            base_repeats: 0,
            extra_zones: Vec::new(),
        })
    }

    fn instructed_spec(&self, definition: CardDefId) -> Result<&PlaySpecRef<'p>, SpellError> {
        let unsupported = || SpellError::Unsupported(definition);
        let spec = self
            .cached_play(definition)?
            .map(Arc::as_ref)
            .ok_or_else(unsupported)?;
        let [rule]: &[TargetSpecRef<'_>] = spec.targets.as_slice() else {
            return Err(unsupported());
        };
        if rule.count != [1, 1]
            || rule.stat_budget.is_some()
            || spec.chain_target.is_some()
            || spec.modes.is_some()
            || spec.ordered_pair.is_some()
            || spec.declared_zone.is_some()
            || spec.additional_cost.is_some()
            || !spec.repeat_costs.is_empty()
        {
            return Err(unsupported());
        }
        Ok(spec)
    }
}

struct StagedSource {
    kind: u8,
}

fn live_staged(world: &WorldState, staged: &InstructedReplay) -> Result<StagedSource, SpellError> {
    let physical = world
        .resolve_entity(staged.source)
        .ok_or(SpellError::InvalidSource)?;
    let at = world
        .locate(staged.source.entity)
        .ok_or(SpellError::InvalidSource)?;
    if physical.definition != staged.definition
        || physical.owner != staged.actor
        || physical.controller != staged.actor
        || at.zone != staged.chain
    {
        return Err(SpellError::InvalidSource);
    }
    let kind = world.zone(at.zone).ok_or(SpellError::InvalidSource)?.kind;
    Ok(StagedSource { kind })
}
