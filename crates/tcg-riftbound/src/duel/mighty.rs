//! Observe live Unit Might crossing the Riftbound Mighty threshold.

use std::collections::BTreeMap;

use super::*;

const EVENT: &str = "might_threshold_up";
const MIGHTY: i32 = 5;

#[derive(Clone)]
pub(super) struct Mighty {
    event: EventKind,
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
        let event = EventKind(u16::try_from(pack_symbol(pack, "event", EVENT)?).ok()?);
        if !world
            .entities()
            .any(|(_, object)| triggers.has_event(object.definition, event))
        {
            return None;
        }
        Some(Self {
            event,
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
                if might >= MIGHTY
                    && let Some(before) = tracker
                        .previous
                        .get(&unit)
                        .copied()
                        .or_else(|| view.printed_stat(unit, tracker.might))
                    && before < MIGHTY
                    && let Some(controller) = view.controller(unit)
                {
                    let mut event = board_event(tracker.event, controller, Some(unit));
                    event.payload.amount = Some(might);
                    crossings.push(event);
                }
            }
        }
        self.mighty
            .as_mut()
            .expect("a Mighty tracker has just been read")
            .previous = values;
        crossings.iter().try_fold(0, |total, event| {
            Ok(total + self.capture_event(event, |_, _| 0)?)
        })
    }
}
