//! Observe live Might thresholds and non-zero reductions from continuous abilities.

use super::*;

#[derive(Clone)]
pub(super) struct Mighty {
    thresholds: Vec<(i32, EventKind)>,
    unit: u32,
    might: u32,
    combat_might: u32,
    previous: Vec<(EntityRef, i32)>,
    reduction: Option<EventKind>,
    penalties: Vec<((EntityRef, EntityRef), i32)>,
}

impl Mighty {
    pub(super) fn read(
        symbols: &crate::symbols::ResolvedSymbols,
        world: &WorldState,
        triggers: &Triggers<'_>,
    ) -> Option<Self> {
        let thresholds = [
            (5, symbols.ev_might_threshold_up),
            (10, symbols.ev_might_ten_threshold_up),
        ]
        .into_iter()
        .filter_map(|(value, sym)| {
            let event = EventKind(u16::try_from(sym?).ok()?);
            world
                .entities()
                .any(|(_, object)| triggers.has_event(object.definition, event))
                .then_some((value, event))
        })
        .collect::<Vec<_>>();
        let reduction = symbols
            .ev_might_reduced
            .and_then(|id| u16::try_from(id).ok())
            .map(EventKind)
            .filter(|&event| {
                world
                    .entities()
                    .any(|(_, object)| triggers.has_event(object.definition, event))
            });
        if thresholds.is_empty() && reduction.is_none() {
            return None;
        }
        Some(Self {
            thresholds,
            unit: symbols.card_type_unit?,
            might: symbols.stat_might?,
            combat_might: symbols.stat_combat_might?,
            previous: Vec::new(),
            reduction,
            penalties: Vec::new(),
        })
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_mighty_crossings(&mut self) -> Result<usize> {
        let Some(tracker) = &self.mighty else {
            return Ok(0);
        };
        let in_combat = self.showdown_ledger.is_some();
        let has_copy_or_stat = self.board.has_copy_or_stat_layers();
        let board_flags = self.board.rule_flags(self.world(), &self.facts);
        if !in_combat
            && !has_copy_or_stat
            && tracker.previous.is_empty()
            && tracker.penalties.is_empty()
            && !self.facts.has_combat_might_bonuses()
            && (board_flags
                & (crate::board_view::RULE_SELF_STATS
                    | crate::board_view::RULE_UNIT_STATS
                    | crate::board_view::RULE_COMBAT_STATS))
                == 0
        {
            return Ok(0);
        }
        let view = self.view();
        let world = self.world();
        let has_copy = view.has_copy_layer();
        let mut board_zones = [ZoneId(0); 6];
        let mut zone_count = 0usize;
        for seat_idx in 0..world.seat_count() {
            if let Some(seat) = SeatId::new(seat_idx)
                && let Some(base) = self.zones().owned(seat, SeatZone::Base)
            {
                board_zones[zone_count] = base;
                zone_count += 1;
            }
        }
        for field in self.battlefield_control() {
            board_zones[zone_count] = field.site;
            zone_count += 1;
        }
        let mut values = Vec::with_capacity(tracker.previous.len());
        let mut crossings = Vec::new();
        let mut penalties: Vec<((EntityRef, EntityRef), i32)> = Vec::new();
        let check_reduction =
            tracker.reduction.is_some() && (board_flags & crate::board_view::RULE_UNIT_STATS) != 0;
        let check_thresholds = !tracker.thresholds.is_empty();
        for &field in &board_zones[..zone_count] {
            for &id in world.members(field).unwrap_or_default() {
                let Some(unit) = world.bind_entity(id) else {
                    continue;
                };
                if view.has_card_type(unit, tracker.unit) != Some(true) {
                    continue;
                }
                if check_reduction {
                    // A floor can absorb an entire increase (Ahri / Leona FAQ).
                    // Observe the penalty itself, not just the resulting Might.
                    view.with_stat_reductions(unit, |source, amount| {
                        let key = (source, unit);
                        if let Some((_, sum)) = penalties.iter_mut().find(|(k, _)| *k == key) {
                            *sum += amount;
                        } else {
                            penalties.push((key, amount));
                        }
                    });
                }
                if !check_thresholds {
                    continue;
                }
                let might = if in_combat {
                    view.derived_stat(unit, tracker.combat_might)
                        .or_else(|| view.derived_stat(unit, tracker.might))
                } else {
                    view.derived_stat(unit, tracker.might)
                };
                let Some(might) = might else {
                    continue;
                };
                let printed = view.printed_stat(unit, tracker.might);
                if has_copy || printed != Some(might) {
                    values.push((unit, might));
                }
                if let Some(before) = tracker
                    .previous
                    .iter()
                    .find_map(|&(u, v)| (u == unit).then_some(v))
                    .or(printed)
                    && let Some(controller) = view.controller(unit)
                {
                    for &(threshold, kind) in &tracker.thresholds {
                        if before < threshold && threshold <= might {
                            crossings.push((kind, controller, unit, might));
                        }
                    }
                }
            }
        }
        let mut events = Vec::new();
        if let Some(kind) = tracker.reduction {
            penalties.sort_unstable_by_key(|&(k, _)| k);
            for &((source, unit), amount) in &penalties {
                let before = tracker
                    .penalties
                    .iter()
                    .find_map(|&(k, v)| (k == (source, unit)).then_some(v))
                    .unwrap_or_default();
                if amount < before
                    && let Some(actor) = view.controller(source)
                    && let Some(controller) = view.controller(unit)
                {
                    let mut event = board_event_caused(
                        kind,
                        actor,
                        Some(unit),
                        Some(EventCause {
                            actor,
                            source,
                            chain_item: None,
                        }),
                    );
                    if let Some(subject) = &mut event.payload.subject {
                        subject.controller = controller;
                    }
                    events.push(event);
                }
            }
        }
        let tracker = self
            .mighty
            .as_mut()
            .expect("a Mighty tracker has just been read");
        tracker.previous = values;
        tracker.penalties = penalties;
        let mut captured = 0;
        for event in events {
            captured += self.capture_event(&event, |_, _| 0)?;
        }
        crossings
            .into_iter()
            .try_fold(captured, |total, (kind, controller, unit, might)| {
                let mut event = if self.current_event_cause().is_some() {
                    self.caused_board_event(kind, controller, Some(unit), Some(unit))
                } else if let Some((aura_actor, aura_source)) = self.find_static_might_cause(unit) {
                    board_event_caused(
                        kind,
                        controller,
                        Some(unit),
                        Some(EventCause {
                            actor: aura_actor,
                            source: aura_source,
                            chain_item: None,
                        }),
                    )
                } else {
                    self.caused_board_event(kind, controller, Some(unit), Some(unit))
                };
                event.payload.amount = Some(might);
                Ok(total + self.capture_event(&event, |_, _| 0)?)
            })
    }
}
