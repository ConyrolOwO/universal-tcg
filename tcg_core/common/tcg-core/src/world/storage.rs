//! Packed zone membership and the reverse location index.

use std::ops::Range;

use crate::{EntityId, Incarnation, ZoneId};

use super::{ENTITY_CAPACITY, EntityState, Location, ZONE_CAPACITY, ZoneSpec};

const VACANT_LOCATION: Location = Location {
    zone: ZoneId(u8::MAX),
    slot: 0,
};

#[derive(Clone, Copy, Default)]
struct ZoneStorage {
    start: u16,
    len: u16,
    spec: ZoneSpec,
}

impl ZoneStorage {
    fn end(self) -> u16 {
        self.start + self.len
    }

    fn range(self) -> Range<usize> {
        usize::from(self.start)..usize::from(self.end())
    }
}

#[derive(Clone)]
pub(super) struct Storage {
    pub(super) entities: [EntityState; ENTITY_CAPACITY],
    pub(super) locations: [Location; ENTITY_CAPACITY],
    pub(super) allocation_starts: [Incarnation; ENTITY_CAPACITY],
    pub(super) entity_count: u16,
    pub(super) entity_bound: u16,
    pub(super) zone_count: u8,
    order: [EntityId; ENTITY_CAPACITY],
    zones: [ZoneStorage; ZONE_CAPACITY],
}

impl Default for Storage {
    fn default() -> Self {
        Self {
            entities: [EntityState::default(); ENTITY_CAPACITY],
            locations: [VACANT_LOCATION; ENTITY_CAPACITY],
            allocation_starts: [Incarnation::default(); ENTITY_CAPACITY],
            entity_count: 0,
            entity_bound: 0,
            zone_count: 0,
            order: [EntityId::default(); ENTITY_CAPACITY],
            zones: [ZoneStorage::default(); ZONE_CAPACITY],
        }
    }
}

impl Storage {
    #[inline]
    pub(super) fn location(&self, entity: EntityId) -> Option<Location> {
        let location = *self.locations.get(usize::from(entity.0))?;
        (location != VACANT_LOCATION).then_some(location)
    }

    /// Prefer the lowest reusable ID. A slot whose generation is already at
    /// its maximum stays vacant for the rest of this world.
    pub(super) fn available_entity(&self) -> Option<(EntityId, Option<Incarnation>)> {
        if self.entity_count < self.entity_bound {
            for index in 0..usize::from(self.entity_bound) {
                let incarnation = self.entities[index].incarnation;
                if self.locations[index] == VACANT_LOCATION && incarnation.0 != u32::MAX {
                    return Some((EntityId(index as u16), Some(incarnation)));
                }
            }
        }
        (usize::from(self.entity_bound) < ENTITY_CAPACITY)
            .then_some((EntityId(self.entity_bound), None))
    }

    #[inline]
    pub(super) fn entities(&self) -> impl ExactSizeIterator<Item = (EntityId, &EntityState)> {
        LiveEntities {
            storage: self,
            next_index: 0,
            remaining: usize::from(self.entity_count),
        }
    }

    #[inline]
    pub(super) fn zone(&self, zone: ZoneId) -> Option<ZoneSpec> {
        self.live_zones()
            .get(usize::from(zone.0))
            .map(|entry| entry.spec)
    }

    #[inline]
    pub(super) fn members(&self, zone: ZoneId) -> Option<&[EntityId]> {
        let entry = self.live_zones().get(usize::from(zone.0))?;
        Some(&self.order[entry.range()])
    }

    /// Replace a subset of one zone's members with a permutation of those members.
    pub(super) fn permute_slots(
        &mut self,
        zone: ZoneId,
        positions: impl Iterator<Item = (u16, EntityId)>,
    ) {
        let start = self.zones[usize::from(zone.0)].start;
        for (slot, id) in positions {
            self.order[usize::from(start + slot)] = id;
            self.locations[usize::from(id.0)] = Location { zone, slot };
        }
    }

    pub(super) fn add_zone(&mut self, spec: ZoneSpec) -> ZoneId {
        let zone = ZoneId(self.zone_count);
        self.zones[usize::from(zone.0)] = ZoneStorage {
            start: self.used_order_end(),
            len: 0,
            spec,
        };
        self.zone_count += 1;
        zone
    }

    pub(super) fn remove_last_zone(&mut self) {
        let zone = self
            .live_zones()
            .last()
            .expect("an existing zone is required");
        assert_eq!(zone.len, 0, "the last zone must be empty before removal");
        self.zone_count -= 1;
        self.zones[usize::from(self.zone_count)] = ZoneStorage::default();
    }

    /// Insert at a zone-local index in the final order.
    pub(super) fn insert(&mut self, entity: EntityId, location: Location) {
        let zone = usize::from(location.zone.0);
        let at = usize::from(self.zones[zone].start + location.slot);
        let end = usize::from(self.used_order_end());
        self.order.copy_within(at..end, at + 1);
        self.order[at] = entity;
        self.zones[zone].len += 1;
        for following in &mut self.zones[zone + 1..usize::from(self.zone_count)] {
            following.start += 1;
        }
        self.reindex(location.zone, location.slot..self.zones[zone].len);
    }

    pub(super) fn remove(&mut self, entity: EntityId) {
        let entity = usize::from(entity.0);
        let location = self.locations[entity];
        let zone = usize::from(location.zone.0);
        let at = usize::from(self.zones[zone].start + location.slot);
        let end = usize::from(self.used_order_end());
        self.order.copy_within(at + 1..end, at);
        self.order[end - 1] = EntityId::default();
        self.locations[entity] = VACANT_LOCATION;
        self.zones[zone].len -= 1;
        for following in &mut self.zones[zone + 1..usize::from(self.zone_count)] {
            following.start -= 1;
        }
        self.reindex(location.zone, location.slot..self.zones[zone].len);
    }

    /// Move to the destination's local index after removal from the source.
    pub(super) fn move_to(&mut self, entity: EntityId, destination: Location) {
        let source = self.locations[usize::from(entity.0)];
        let from = usize::from(source.zone.0);
        let to = usize::from(destination.zone.0);
        let source_position = usize::from(self.zones[from].start + source.slot);
        let destination_position =
            usize::from(self.zones[to].start + destination.slot) - usize::from(from < to);

        if source_position < destination_position {
            self.order[source_position..=destination_position].rotate_left(1);
        } else if source_position > destination_position {
            self.order[destination_position..=source_position].rotate_right(1);
        }

        if from == to {
            let first = source.slot.min(destination.slot);
            let end = source.slot.max(destination.slot) + 1;
            self.reindex(source.zone, first..end);
            return;
        }

        self.zones[from].len -= 1;
        self.zones[to].len += 1;
        if from < to {
            for zone in &mut self.zones[from + 1..=to] {
                zone.start -= 1;
            }
        } else {
            for zone in &mut self.zones[to + 1..=from] {
                zone.start += 1;
            }
        }
        self.reindex(source.zone, source.slot..self.zones[from].len);
        self.reindex(destination.zone, destination.slot..self.zones[to].len);
    }

    fn live_zones(&self) -> &[ZoneStorage] {
        &self.zones[..usize::from(self.zone_count)]
    }

    fn used_order_end(&self) -> u16 {
        self.live_zones()
            .last()
            .copied()
            .map_or(0, ZoneStorage::end)
    }

    fn reindex(&mut self, zone: ZoneId, slots: Range<u16>) {
        let base = usize::from(self.zones[usize::from(zone.0)].start);
        for slot in slots {
            let entity = self.order[base + usize::from(slot)];
            self.locations[usize::from(entity.0)] = Location { zone, slot };
        }
    }
}

struct LiveEntities<'a> {
    storage: &'a Storage,
    next_index: u16,
    remaining: usize,
}

impl<'a> Iterator for LiveEntities<'a> {
    type Item = (EntityId, &'a EntityState);

    fn next(&mut self) -> Option<Self::Item> {
        while self.next_index < self.storage.entity_bound {
            let entity = EntityId(self.next_index);
            self.next_index += 1;
            if self.storage.location(entity).is_some() {
                self.remaining -= 1;
                return Some((entity, &self.storage.entities[usize::from(entity.0)]));
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for LiveEntities<'_> {}

#[cfg(test)]
mod tests {
    use super::*;

    fn location(zone: u8, slot: u16) -> Location {
        Location {
            zone: ZoneId(zone),
            slot,
        }
    }

    fn assert_zones(storage: &Storage, expected_zones: &[&[u16]]) {
        for (raw_zone, expected) in expected_zones.iter().enumerate() {
            let zone = ZoneId(raw_zone as u8);
            let members = storage.members(zone).unwrap();
            assert!(
                members
                    .iter()
                    .map(|entity| entity.0)
                    .eq(expected.iter().copied())
            );
            for (slot, entity) in members.iter().enumerate() {
                let actual = storage.locations[usize::from(entity.0)];
                assert_eq!((actual.zone, actual.slot), (zone, slot as u16));
            }
        }
    }

    #[test]
    fn moves_keep_zone_local_positions_independent_of_packed_offsets() {
        let mut storage = Storage::default();
        for kind in 0..4 {
            assert_eq!(
                storage.add_zone(ZoneSpec {
                    kind,
                    ..ZoneSpec::default()
                }),
                ZoneId(kind)
            );
        }
        for (id, zone, slot) in [
            (0, 0, 0),
            (1, 0, 1),
            (2, 1, 0),
            (3, 1, 1),
            (4, 3, 0),
            (5, 0, 1),
        ] {
            storage.insert(EntityId(id), location(zone, slot));
        }

        assert_zones(&storage, &[&[0, 5, 1], &[2, 3], &[], &[4]]);
        storage.move_to(EntityId(5), location(0, 2));
        assert_zones(&storage, &[&[0, 1, 5], &[2, 3], &[], &[4]]);
        storage.move_to(EntityId(1), location(3, 1));
        assert_zones(&storage, &[&[0, 5], &[2, 3], &[], &[4, 1]]);
        storage.move_to(EntityId(4), location(0, 1));
        assert_zones(&storage, &[&[0, 4, 5], &[2, 3], &[], &[1]]);
        storage.move_to(EntityId(1), location(2, 0));
        assert_zones(&storage, &[&[0, 4, 5], &[2, 3], &[1], &[]]);
        storage.remove(EntityId(0));
        assert_zones(&storage, &[&[4, 5], &[2, 3], &[1], &[]]);

        assert_eq!(storage.zone(ZoneId(3)).unwrap().kind, 3);
        storage.remove_last_zone();
        assert!(storage.zone(ZoneId(3)).is_none());
        assert!(storage.members(ZoneId(3)).is_none());
        assert_eq!(
            storage.add_zone(ZoneSpec {
                kind: 12,
                ..ZoneSpec::default()
            }),
            ZoneId(3)
        );
        assert_eq!(storage.zone(ZoneId(3)).unwrap().kind, 12);
        assert_zones(&storage, &[&[4, 5], &[2, 3], &[1], &[]]);
    }

    #[test]
    fn moving_at_capacity_needs_no_free_order_cell() {
        let mut storage = Storage::default();
        storage.add_zone(ZoneSpec::default());
        storage.add_zone(ZoneSpec::default());
        for id in 0..ENTITY_CAPACITY as u16 {
            storage.insert(EntityId(id), location(0, id));
        }
        storage.move_to(EntityId(0), location(1, 0));
        assert_eq!(storage.members(ZoneId(1)).unwrap(), &[EntityId(0)]);
        assert_eq!(
            storage.members(ZoneId(0)).unwrap().first(),
            Some(&EntityId(1))
        );
        storage.move_to(EntityId(0), location(0, 0));
        assert!(storage.members(ZoneId(1)).unwrap().is_empty());
        assert_eq!(
            storage.members(ZoneId(0)).unwrap().first(),
            Some(&EntityId(0))
        );
        assert_eq!(storage.members(ZoneId(0)).unwrap().len(), ENTITY_CAPACITY);
    }
}
