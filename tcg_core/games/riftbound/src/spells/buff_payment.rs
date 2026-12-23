//! Optional Buff payment before the ordinary spell target declaration.

use super::*;
use tcg_ir::play_spec::{ExprRef, ObjectCostActionRef};

pub(crate) const BUFF_PAYMENT: u16 = 0x2d4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BuffElection {
    pub actor: SeatId,
    pub spell: EntityRef,
    pub donor: Option<EntityRef>,
}

pub(crate) struct BuffOffers {
    pub donors: Vec<EntityRef>,
    pub can_skip: bool,
}

/// This optional, physically selected payment substitutes for the base box.
/// A required counter removal or any other bound object cost uses its own rule.
pub(super) fn free_buff_clause(spec: &PlaySpecRef<'_>) -> Option<(ExprRef, ExprRef)> {
    let [stage] = spec.additional_cost.as_ref()?.stages.as_slice() else {
        return None;
    };
    let [
        PaymentRef::Object {
            action: ObjectCostActionRef::RemoveCounter { counter, amount },
            candidates,
            count: [0, 1],
            bind: Some(bind),
        },
    ] = stage.payments.as_slice()
    else {
        return None;
    };
    (counter.name == "buff"
        && bind.value == "waive_base_price"
        && matches!(spec.targets.as_slice(), [target] if target.count == [1, 1])
        && spec.chain_target.is_none()
        && spec.repeat_costs.is_empty())
    .then_some((*candidates, *amount))
}

impl Spells<'_> {
    pub(crate) fn buff_offers(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
    ) -> Result<Option<BuffOffers>, SpellError> {
        if context
            .board
            .buff_election(option.actor, option.source)
            .is_some()
        {
            return Ok(None);
        }
        let selected = self.select_spell(context, priority, option.actor, option.source)?;
        if free_buff_clause(&selected.spec).is_none() {
            return Ok(None);
        }
        let donors = self.buff_donors(context, option.actor, option.source, &selected.spec)?;
        if donors.is_empty() {
            return Ok(None);
        }
        let can_skip = self
            .preview_selected_cost(
                context,
                priority,
                option.actor,
                option.source,
                &selected,
                false,
                None,
            )
            .is_ok();
        if !can_skip
            && self
                .preview_selected_cost(
                    context,
                    priority,
                    option.actor,
                    option.source,
                    &selected,
                    true,
                    None,
                )
                .is_err()
        {
            return Err(SpellError::Unaffordable);
        }
        Ok(Some(BuffOffers { donors, can_skip }))
    }

    pub(super) fn buff_donors(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        actor: SeatId,
        source: EntityRef,
        spec: &PlaySpecRef<'_>,
    ) -> Result<Vec<EntityRef>, SpellError> {
        let Some((filter, amount)) = free_buff_clause(spec) else {
            return Ok(Vec::new());
        };
        let world = &*context.world;
        let view = context.board.expressions(world);
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            actor,
            source,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
        };
        if eval.int(amount.index).map_err(VmError::from)? != 1 {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let mut donors = Vec::new();
        let zones = (0..world.seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Base))
            .chain(self.zones.active_battlefields(world));
        for zone in zones {
            for card in view.zone_members(zone).unwrap_or_default() {
                if view.controller(card) == Some(actor)
                    && eval.filter(filter.index, card).map_err(VmError::from)?
                {
                    donors.push(card);
                }
            }
        }
        Ok(donors)
    }
}
