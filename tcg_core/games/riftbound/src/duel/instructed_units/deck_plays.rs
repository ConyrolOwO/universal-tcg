//! Deferred finalization of actual banished cards, in instruction order.

use super::*;
use tcg_ir::{
    eval::EvalContext,
    play_spec::{CostOverrideRef, PlayGrantRef, TimingRef},
    vm::{Bindings, OfferPlayRequest, TargetBindings},
};

#[derive(Clone, Copy)]
pub(super) struct PendingPlay {
    pub(super) rules: DirectedUnit,
    source: EntityRef,
    optional: bool,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn queue_banished_play(
        &mut self,
        request: OfferPlayRequest,
        grant: PlayGrantRef<'_>,
        registers: &Bindings,
        inputs: &Bindings,
        targets: &TargetBindings,
    ) -> Result<HostStep<VmOutcome>> {
        let Window::Resolving(parent) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        if request.origin.chain_item != Some(parent.get())
            || !matches!(grant.timing, TimingRef::Immediate)
            || grant.condition.is_some()
            || grant.exit_replacement.is_some()
        {
            return Err(VmError::InvalidChoice.into());
        }
        let player = request.player;
        let source = self
            .zones()
            .owned(player, SeatZone::Banish)
            .ok_or(VmError::InvalidChoice)?;
        let filter = grant.target_filter.ok_or(VmError::InvalidChoice)?;
        let view = self.view();
        let eval = EvalContext {
            actor: player,
            source: request.origin.source,
            host: &view,
            pack: self.pack,
            program: tcg_ir::RuleProgram::new(self.pack, request.grant.slot)?,
            registers,
            inputs,
            targets,
        };
        let energy = u32::from(self.rules.runes.energy().0);
        let payment = match grant.cost_override {
            CostOverrideRef::WaiveBase(resource) if resource.id == energy => {
                InstructedPayment::WaiveEnergy
            }
            CostOverrideRef::Discount(costs) => {
                let [discount] = costs.as_slice() else {
                    return Err(VmError::InvalidChoice.into());
                };
                if discount.resource.id != energy || discount.floor.unwrap_or_default() != 0 {
                    return Err(VmError::InvalidChoice.into());
                }
                InstructedPayment::ReduceEnergy(u32::try_from(eval.int(discount.amount.index)?)?)
            }
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let rules = DirectedUnit {
            player,
            parent,
            instruction: UnitPlayInstruction {
                source,
                location: InstructedLocation::Normal,
                payment,
            },
        };
        let mut linked = Vec::new();
        for card in view.zone_members(source).unwrap_or_default() {
            if eval.filter(filter.index, card)? {
                linked.push(PendingPlay {
                    rules,
                    source: card,
                    optional: request.optional,
                });
            }
        }
        let count = i32::try_from(linked.len())?;
        self.instructed_units.pending.extend(linked);
        Ok(HostStep::Complete(applied(count, None)))
    }

    pub(in crate::duel) fn pending_after_spell(&self, id: ChainId) -> bool {
        self.instructed_units
            .pending
            .iter()
            .any(|play| play.rules.parent == id)
    }

    /// A required play can fail for want of a legal declaration, or when the
    /// player declines a resource payment. Neither undoes the prior banishment.
    pub(in crate::duel) fn open_pending_play(&mut self, parent: ChainId) -> Result<bool> {
        if self.instructed_units.payment.is_some() {
            return Ok(true);
        }
        if self.instructed_units.staged.is_some() || self.facts.instructed_spell.is_some() {
            return Ok(false);
        }
        while let Some(index) = self
            .instructed_units
            .pending
            .iter()
            .position(|play| play.rules.parent == parent)
        {
            let play = self.instructed_units.pending.remove(index);
            let player = play.rules.player;
            let card = play.source;
            if self.entity_zone(card) != Some(play.rules.instruction.source) {
                continue;
            }
            let cost = if self.revealed_spell(card) {
                let Some(quote) = self.preview_banished_spell(
                    parent,
                    player,
                    card,
                    play.rules.instruction.payment,
                )?
                else {
                    continue;
                };
                ActionCost {
                    energy: quote.energy,
                    power: quote.power,
                }
            } else {
                let Some(cost) = self
                    .instructed_destinations(play.rules, card, false)?
                    .first()
                    .map(|dest| dest.cost)
                else {
                    continue;
                };
                cost
            };
            if !play.optional && cost.energy == 0 && cost.power == 0 {
                self.stage_pending_play(play)?;
                break;
            }
            let request = self.next_priority_request()?;
            let actions = vec![
                ActionSpec {
                    kind: SELECT_INSTRUCTED_UNIT,
                    subject: Some(card),
                    cost_ref: u16::try_from(cost.power)?,
                    ..ActionSpec::default()
                },
                ActionSpec {
                    kind: DECLINE_INSTRUCTED_UNIT,
                    ..ActionSpec::default()
                },
            ];
            self.rebuild_observers(Some(ProjectionBallot {
                active: player,
                schema: ChoiceSchema::Option,
                actions: &actions,
            }))?;
            self.priority_sequence = request.get();
            self.instructed_units.payment = Some((request, play, actions));
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn stage_pending_play(&mut self, play: PendingPlay) -> Result<()> {
        let rules = play.rules;
        if self.revealed_spell(play.source) {
            self.stage_banished_spell(
                rules.parent,
                rules.player,
                play.source,
                rules.instruction.payment,
            )
        } else {
            self.stage_instructed_unit(rules, play.source)
        }
    }
}
