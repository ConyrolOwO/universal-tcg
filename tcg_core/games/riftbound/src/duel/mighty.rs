//! Observe live Might thresholds and non-zero reductions from continuous abilities.

use std::collections::BTreeMap;

use super::*;

const THRESHOLDS: [(i32, &str); 2] = [(5, "might_threshold_up"), (10, "might_ten_threshold_up")];

#[derive(Clone)]
pub(super) struct Mighty {
    thresholds: Vec<(i32, EventKind)>,
    unit: u32,
    might: u32,
    combat_might: u32,
    previous: BTreeMap<EntityRef, i32>,
    reduction: Option<EventKind>,
    penalties: BTreeMap<(EntityRef, EntityRef), i32>,
}

impl Mighty {
    pub(super) fn read(
        pack: &ArchivedGamePack,
        world: &WorldState,
        triggers: &Triggers<'_>,
    ) -> Option<Self> {
        let thresholds = THRESHOLDS
            .into_iter()
            .filter_map(|(value, name)| {
                let event = EventKind(u16::try_from(pack_symbol(pack, "event", name)?).ok()?);
                world
                    .entities()
                    .any(|(_, object)| triggers.has_event(object.definition, event))
                    .then_some((value, event))
            })
            .collect::<Vec<_>>();
        let reduction = pack_symbol(pack, "event", "might_reduced")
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
            unit: pack_symbol(pack, "card_type", "unit")?,
            might: pack_symbol(pack, "stat", "might")?,
            combat_might: pack_symbol(pack, "stat", "combat_might")?,
            previous: BTreeMap::new(),
            reduction,
            penalties: BTreeMap::new(),
        })
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_mighty_crossings(&mut self) -> Result<usize> {
        let Some(tracker) = &self.mighty else {
            return Ok(0);
        };
        let view = self.view();
        let world = self.world();
        let mut values = BTreeMap::new();
        let mut crossings = Vec::new();
        let mut penalties = BTreeMap::new();
        for field in (0..world.zone_count())
            .map(ZoneId)
            .filter(|&zone| self.is_board_zone(zone))
        {
            for &id in world.members(field).unwrap_or_default() {
                let Some(unit) = world.bind_entity(id) else {
                    continue;
                };
                if view.has_card_type(unit, tracker.unit) != Some(true) {
                    continue;
                }
                if tracker.reduction.is_some() {
                    // A floor can absorb an entire increase (Ahri / Leona FAQ).
                    // Observe the penalty itself, not just the resulting Might.
                    view.with_stat_reductions(unit, |source, amount| {
                        *penalties.entry((source, unit)).or_insert(0) += amount;
                    });
                }
                if tracker.thresholds.is_empty() {
                    continue;
                }
                let Some(might) = view
                    .derived_stat(unit, tracker.combat_might)
                    .or_else(|| view.derived_stat(unit, tracker.might))
                else {
                    continue;
                };
                values.insert(unit, might);
                if let Some(before) = tracker
                    .previous
                    .get(&unit)
                    .copied()
                    .or_else(|| view.printed_stat(unit, tracker.might))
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
            for (&(source, unit), &amount) in &penalties {
                let before = tracker
                    .penalties
                    .get(&(source, unit))
                    .copied()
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
