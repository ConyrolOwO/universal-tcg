//! Deferred finalization of actual banished cards, in instruction order.

use super::*;
use tcg_ir::{
    eval::EvalContext,
    play_spec::{CostOverrideRef, PaymentRef, PlayGrantRef, TimingRef},
    vm::{Bindings, OfferPlayRequest, TargetBindings},
};

#[derive(Clone, Copy)]
pub(super) struct PendingPlay {
    pub(super) rules: DirectedUnit,
    pub(super) source: EntityRef,
    optional: bool,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// CR Radiance, 2026-10-16. Snapshot the whole group first. All units
    /// leave together, then each owner finalizes their own plays in turn order.
    pub(super) fn banish_for_owner_replay(
        &mut self,
        origin: Origin,
        parent: ChainId,
        group: Vec<(EntityRef, ZoneId)>,
    ) -> Result<()> {
        if group.is_empty() {
            return Ok(());
        }
        let active = self.turn.active();
        let mut cards = Vec::new();
        for &(unit, site) in &group {
            let state = self
                .world()
                .resolve_entity(unit)
                .ok_or(VmError::InvalidChoice)?;
            let banish = self
                .zones()
                .owned(state.owner, SeatZone::Banish)
                .ok_or(VmError::InvalidChoice)?;
            cards.push((
                unit,
                site,
                state.owner,
                banish,
                self.facts.is_copied_token(unit),
                self.rules.combat.is_printed_token(state.definition)?,
            ));
        }
        self.return_to_owners(
            origin.actor,
            &group.iter().map(|pair| pair.0).collect::<Vec<_>>(),
            self.rules.instructed_units.banish_zone,
        )?;
        cards.sort_by_key(|card| card.2 != active);
        for (unit, site, owner, banish, copied, token) in cards {
            self.observe_showdown_move(site, banish)?;
            if copied {
                continue;
            }
            let Some(source) = self.world().bind_entity(unit.entity) else {
                continue;
            };
            if self.entity_zone(source) != Some(banish) {
                continue;
            }
            if token {
                self.entry.world.retire_entity(source)?;
                self.facts.retain_live(&self.entry.world);
                continue;
            }
            self.instructed_units.pending.push(PendingPlay {
                rules: DirectedUnit {
                    parent,
                    player: owner,
                    instruction: UnitPlayInstruction {
                        source: banish,
                        location: InstructedLocation::OriginalOrBase(site),
                        payment: InstructedPayment::Free,
                    },
                },
                source,
                optional: false,
            });
        }
        Ok(())
    }

    pub(in crate::duel) fn queue_zone_play(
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
        let source_zone = match grant.origin_zones.as_slice() {
            [zone] if zone.name == "trash" => SeatZone::Trash,
            [zone] if zone.name == "banish" => SeatZone::Banish,
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let location = match grant.id.map(|id| id.value) {
            Some("include_source_location") => view
                .entity_zone(request.origin.source)
                .filter(|&site| self.zones().is_battlefield(self.world(), site))
                .map_or(InstructedLocation::Normal, InstructedLocation::NormalOrSite),
            None => InstructedLocation::Normal,
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let payment = match grant.cost_override {
            CostOverrideRef::Base => InstructedPayment::Printed,
            CostOverrideRef::Free => InstructedPayment::Free,
            CostOverrideRef::WaiveBase(resource) if resource.id == energy => {
                InstructedPayment::WaiveEnergy
            }
            CostOverrideRef::Alternative(cost) => {
                let [stage] = cost.stages.as_slice() else {
                    return Err(VmError::InvalidChoice.into());
                };
                let [
                    PaymentRef::AnyResource {
                        resources,
                        payer: None,
                        amount,
                    },
                ] = stage.payments.as_slice()
                else {
                    return Err(VmError::InvalidChoice.into());
                };
                if !request.optional
                    || eval.int(amount.index)? != 1
                    || resources.len() != RuneDomain::ALL.len()
                    || !RuneDomain::ALL.iter().all(|&domain| {
                        resources.iter().any(|resource| {
                            resource.id == u32::from(self.rules.runes.power(domain).0)
                        })
                    })
                {
                    return Err(VmError::InvalidChoice.into());
                }
                InstructedPayment::AnyPower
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
        let mut linked = Vec::new();
        // A grant can point to a revealed opponent card. Only the exact
        // allocation identified by the signed grant can change hands.
        for owner in [
            player,
            SeatId::new(1 - player.index()).ok_or(VmError::InvalidChoice)?,
        ] {
            if owner != player
                && (payment != InstructedPayment::Free || source_zone == SeatZone::Trash)
            {
                continue;
            }
            let source = self
                .zones()
                .owned(owner, source_zone)
                .ok_or(VmError::InvalidChoice)?;
            let rules = DirectedUnit {
                player,
                parent,
                instruction: UnitPlayInstruction {
                    source,
                    location,
                    payment,
                },
            };
            for card in view.zone_members(source).unwrap_or_default() {
                if eval.filter(filter.index, card)? {
                    linked.push(PendingPlay {
                        rules,
                        source: card,
                        optional: request.optional,
                    });
                }
            }
        }
        let count = i32::try_from(linked.len())?;
        self.instructed_units.pending.extend(linked);
        Ok(HostStep::Complete(applied(count, None)))
    }

    /// The nested replacement asks whether to play while the original
    /// inspection is still suspended. The normal deployment pipeline handles
    /// the declaration and actual resource payment at finalization.
    pub(in crate::duel) fn inspection_play(
        &mut self,
        card: EntityRef,
    ) -> Result<Option<EntityRef>> {
        let Some(play) = self.instructed_units.pending.last().copied() else {
            return Ok(None);
        };
        if play.source.entity != card.entity
            || !matches!(play.rules.instruction.payment, InstructedPayment::AnyPower)
        {
            return Ok(None);
        }
        if self
            .instructed_destinations(play.rules, play.source, false)?
            .is_empty()
        {
            self.instructed_units.pending.pop();
            return Ok(None);
        }
        Ok(Some(play.source))
    }

    pub(in crate::duel) fn decide_inspection_play(
        &mut self,
        card: EntityRef,
        accepted: bool,
    ) -> Result<()> {
        let play = self
            .instructed_units
            .pending
            .last_mut()
            .filter(|play| {
                play.source == card
                    && matches!(play.rules.instruction.payment, InstructedPayment::AnyPower)
            })
            .ok_or(VmError::InvalidChoice)?;
        if accepted {
            play.optional = false;
        } else {
            self.instructed_units.pending.pop();
        }
        Ok(())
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
            let first = self.instructed_units.pending[index];
            if matches!(
                first.rules.instruction.location,
                InstructedLocation::OriginalOrBase(_)
            ) {
                let mut actions = Vec::new();
                for play in self.instructed_units.pending.clone() {
                    if play.rules.parent == parent
                        && play.rules.player == first.rules.player
                        && matches!(
                            play.rules.instruction.location,
                            InstructedLocation::OriginalOrBase(_)
                        )
                        && self.entity_zone(play.source) == Some(play.rules.instruction.source)
                        && !self
                            .instructed_destinations(play.rules, play.source, false)?
                            .is_empty()
                    {
                        actions.push(ActionSpec {
                            kind: SELECT_INSTRUCTED_UNIT,
                            subject: Some(play.source),
                            ..ActionSpec::default()
                        });
                    }
                }
                if actions.len() > 1 {
                    let request = self.next_priority_request()?;
                    self.rebuild_observers(Some(ProjectionBallot {
                        active: first.rules.player,
                        schema: ChoiceSchema::Option,
                        actions: &actions,
                    }))?;
                    self.priority_sequence = request.get();
                    self.instructed_units.payment = Some((request, first, actions));
                    return Ok(true);
                }
            }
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
            if !play.optional
                && ((cost.energy == 0 && cost.power == 0)
                    || matches!(play.rules.instruction.payment, InstructedPayment::AnyPower))
            {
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
