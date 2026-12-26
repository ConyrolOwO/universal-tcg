//! Counter placement and associated Might for live board objects.

use tcg_ir::vm::{Duration, VmModifier};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Read the buff on the current board unit, including units with granted types.
    pub fn unit_buff(&self, object: EntityRef) -> Option<i32> {
        if !self.is_unit(object) || !self.is_board_zone(self.entity_zone(object)?) {
            return None;
        }
        self.counter(object, self.rules.symbols.ctr_buff?)
    }

    pub(super) fn grant_counter_bonus(
        &mut self,
        player: SeatId,
        counter: u32,
        stat: u32,
        amount: u32,
    ) -> Result<VmOutcome> {
        if Some(counter) != self.rules.symbols.ctr_buff
            || Some(stat) != self.rules.symbols.stat_might
        {
            return Err(VmError::HostFailure("unsupported counter bonus".into()).into());
        }
        let bonus = &mut self.facts.buff_bonus[usize::from(player.index())];
        *bonus = bonus.saturating_add(amount);
        self.refresh_witness_layers()?;
        Ok(applied(1, None))
    }

    pub(super) fn add_counters(
        &mut self,
        origin: Origin,
        targets: &[EntityRef],
        counter: u32,
        amount: u16,
    ) -> Result<VmOutcome> {
        if counter == self.rules.showdown_members.empowered_counter() {
            if amount == 0 || targets.is_empty() {
                return Ok(applied(0, None));
            }
            let mut total = 0i32;
            for &target in targets {
                for _ in 0..amount {
                    let outcome = self.set_board_counter(origin.actor, target, counter, 1)?;
                    if outcome.actual_count == 0 {
                        break;
                    }
                    total = total.saturating_add(outcome.actual_count);
                }
            }
            return Ok(applied(total, None));
        }
        if Some(counter) == self.rules.symbols.ctr_double_damage {
            let mut added = 0;
            let mut modified = Vec::new();
            for &target in targets {
                if let Some(prior) = self.view().counter(target, counter) {
                    self.facts.set_counter(
                        target,
                        counter,
                        prior.saturating_add(i32::from(amount)),
                    );
                    if amount > 0 {
                        modified.push(target);
                    }
                    added += 1;
                }
            }
            self.observe_causal_modify_targets(&modified);
            return Ok(applied(added, None));
        }
        if Some(counter) != self.rules.symbols.ctr_buff {
            return Err(
                VmError::HostFailure(format!("unsupported board counter {counter}")).into(),
            );
        }
        if amount == 0 {
            return Ok(applied(0, None));
        }
        let symbols = &self.rules.symbols;
        let unit = symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        let base = symbols.zone_base.ok_or(MatchError::MissingSymbol("base"))?;
        let battlefield = symbols
            .zone_battlefield
            .ok_or(MatchError::MissingSymbol("battlefield"))?;
        let might = symbols
            .stat_might
            .ok_or(MatchError::MissingSymbol("might"))?;
        let layer = symbols
            .layer_add_might
            .ok_or(MatchError::MissingSymbol("add_might"))?;
        let view = self.view();
        let fresh: Vec<_> = targets
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, target)| {
                (view.has_card_type(target, unit) == Some(true)
                    && (view.counter(target, counter) == Some(0)
                        || view.has_self_trait(target, "unlimited_buffs"))
                    && !targets[..index].contains(&target)
                    && view
                        .entity_zone(target)
                        .and_then(|zone| view.zone_kind(zone))
                        .is_some_and(|kind| kind == base || kind == battlefield))
                .then_some(target)
            })
            .collect();
        let result = self.add_board_modifiers(
            &fresh,
            layer,
            VmModifier::AddStat {
                stat: might,
                amount: 1,
            },
            Duration::Static,
        )?;
        let grant_active = self
            .causal
            .active
            .or_else(|| Some(self.make_active_cause(origin, None)));
        for &target in &fresh {
            let layers = self.facts.buff_layers.entry(target).or_default();
            layers.push(self.layer_sequence);
            let count = i32::try_from(layers.len())?;
            self.facts.set_counter(target, counter, count);
            self.causal.record_buff_grant(target, grant_active);
        }
        if self.facts.buff_bonus != [0; 2] {
            self.refresh_witness_layers()?;
        }
        if !fresh.is_empty() {
            self.record_stat_change_cause();
        }
        if let Some(kind) = self.event_kind("unit_buffed") {
            for target in fresh {
                let controller = self
                    .view()
                    .controller(target)
                    .expect("a committed board Unit has a controller");
                let event = Event {
                    payload: Committed {
                        subject: Some(TriggerSubject {
                            object: target,
                            controller,
                        }),
                        ..Committed::default()
                    },
                    ..self.caused_board_event(kind, origin.actor, None, Some(target))
                };
                self.capture_event(&event, |_, _| 0)?;
            }
        }
        Ok(result)
    }

    pub(super) fn spend_unit_buff(&mut self, target: EntityRef) -> Result<()> {
        let buff = self
            .rules
            .symbols
            .ctr_buff
            .ok_or(MatchError::MissingSymbol("buff"))?;
        let remaining = self
            .view()
            .counter(target, buff)
            .unwrap_or_default()
            .saturating_sub(1)
            .max(0);
        if let Some(timestamp) = self.facts.buff_layers.get_mut(&target).and_then(Vec::pop) {
            if remaining == 0 {
                self.facts.buff_layers.remove(&target);
            }
            self.runtime_layers.retain(|rule| {
                rule.timestamp != timestamp
                    || rule.predicate != tcg_core::derived::LayerPredicate::Entity(target)
            });
        }
        self.facts.set_counter(target, buff, remaining);
        let grant_cause = self.causal.take_buff_grant(target);
        if let Some(actor) = self.controller(target)
            && let Some(kind) = self.event_kind("buff_spent")
        {
            if self.current_event_cause().is_none() && grant_cause.is_some() {
                self.with_active_cause(grant_cause, |this| {
                    this.capture_event(
                        &this.caused_board_event(kind, actor, Some(target), Some(target)),
                        |_, _| 0,
                    )
                })?;
            } else {
                self.capture_event(
                    &self.caused_board_event(kind, actor, Some(target), Some(target)),
                    |_, _| 0,
                )?;
            }
        }
        self.refresh_witness_layers()
    }
}
