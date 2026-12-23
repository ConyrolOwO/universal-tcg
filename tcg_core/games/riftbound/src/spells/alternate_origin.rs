//! Signed alternate spell routes and spell exits to the physical owner's Banish.

use tcg_ir::play_spec::CostBundleRef;

use super::*;
use crate::resources::RuneDomain;

impl Spells<'_> {
    pub(super) fn trash_grant<'a, 'p>(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        spec: &'a PlaySpecRef<'p>,
        actor: SeatId,
        source: EntityRef,
        owner: SeatId,
    ) -> Result<(usize, &'a PlayGrantRef<'p>, ZoneId), SpellError> {
        let mut candidates = spec.alt_routes.iter().enumerate().filter(|(_, route)| {
            route
                .origin_zones
                .iter()
                .any(|zone| zone.id == u32::from(self.trash_kind))
        });
        let (index, route) = candidates.next().ok_or(SpellError::InvalidSource)?;
        let [only_origin] = &route.origin_zones[..] else {
            return Err(SpellError::Unsupported(spec.card));
        };
        if candidates.next().is_some()
            || only_origin.id != u32::from(self.trash_kind)
            || route.id.is_none_or(|id| id.value != "from_trash")
            || !matches!(route.cost_override, CostOverrideRef::Alternative(_))
            || !spec.repeat_costs.is_empty()
            || spec.chain_target.is_some()
            || (spec.targets.len() > 1 && !super::ordered_strikes::has_ordered_targets(spec))
        {
            return Err(SpellError::Unsupported(spec.card));
        }
        if route.condition.is_none() {
            return Err(SpellError::Unsupported(spec.card));
        }
        let destination = self.owned_banish_exit(context, spec, route, actor, source, owner)?;
        Ok((index, route, destination))
    }

    pub(super) fn owned_banish_exit(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        spec: &PlaySpecRef<'_>,
        route: &PlayGrantRef<'_>,
        actor: SeatId,
        source: EntityRef,
        owner: SeatId,
    ) -> Result<ZoneId, SpellError> {
        let exit = route
            .exit_replacement
            .ok_or(SpellError::Unsupported(spec.card))?;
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
            actor,
            source,
        };
        if let Some(condition) = route.condition
            && !eval.bool(condition.index).map_err(VmError::from)?
        {
            return Err(SpellError::InvalidSource);
        }
        let destination = eval.zone(exit.index).map_err(VmError::from)?;
        if self.zones.owned(owner, SeatZone::Banish) != Some(destination) {
            return Err(SpellError::Unsupported(spec.card));
        }
        Ok(destination)
    }

    pub(super) fn alternate_box(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
        card: CardDefId,
        cost: &CostBundleRef<'_>,
    ) -> Result<BoxCost, SpellError> {
        let unsupported = || SpellError::Unsupported(card);
        let [stage] = &cost.stages[..] else {
            return Err(unsupported());
        };
        let mut energy = None;
        let mut power = None;
        for payment in &stage.payments {
            let PaymentRef::Resource {
                payer: None,
                resource,
                amount,
            } = payment
            else {
                return Err(unsupported());
            };
            let node = eval.program.node(amount.index).map_err(VmError::from)?;
            if node.tag.to_native() != symbol_tag("constant") {
                return Err(unsupported());
            }
            let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                .map_err(|_| unsupported())?;
            if resource.id == self.energy {
                if energy.replace(amount).is_some() {
                    return Err(unsupported());
                }
                continue;
            }
            let runes = context.rune_rules;
            let domains = if resource.id == u32::from(runes.wild().0) {
                crate::resources::DomainList::ALL
            } else {
                crate::resources::DomainList::single(
                    RuneDomain::ALL
                        .into_iter()
                        .find(|&domain| u32::from(runes.power(domain).0) == resource.id)
                        .ok_or_else(unsupported)?,
                )
            };
            if power
                .replace(PowerRequirement::OneOf { amount, domains })
                .is_some()
            {
                return Err(unsupported());
            }
        }
        Ok(BoxCost {
            energy: energy.unwrap_or(0),
            power: power.unwrap_or(PowerRequirement::None),
        })
    }
}
