//! Observe live Unit Might crossing the Riftbound Mighty threshold.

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
        if thresholds.is_empty() {
            return None;
        }
        Some(Self {
            thresholds,
            unit: pack_symbol(pack, "card_type", "unit")?,
            might: pack_symbol(pack, "stat", "might")?,
            combat_might: pack_symbol(pack, "stat", "combat_might")?,
            previous: BTreeMap::new(),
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
        self.mighty
            .as_mut()
            .expect("a Mighty tracker has just been read")
            .previous = values;
        crossings
            .into_iter()
            .try_fold(0, |total, (kind, controller, unit, might)| {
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
