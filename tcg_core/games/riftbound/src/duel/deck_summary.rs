//! Optional, seat-scoped inventory of registered main-deck copies.
//! Only the aggregate leaves the rules layer. No physical identity, order,
//! incarnation, or unknown card face is exported.
use super::*;
use std::collections::BTreeMap;
use tcg_core::{CardDefId, EntityRef, observation::entity_visible_to};

type Counts = BTreeMap<CardDefId, u16>;
pub(super) struct RegisteredMain {
    // Assignments can replace unknown faces but never the initial allocations.
    copies: [Vec<EntityRef>; 2],
    lists: [Counts; 2],
}

impl RegisteredMain {
    pub(super) fn contains(&self, world: &WorldState, owner: SeatId, object: EntityRef) -> bool {
        self.copies[usize::from(owner.index())]
            .iter()
            .any(|&original| world.same_object(object, original))
    }

    pub(super) fn with_lists(&self, lists: [&Counts; 2]) -> Self {
        Self {
            copies: self.copies.clone(),
            lists: lists.map(Clone::clone),
        }
    }
}

fn debit(remaining: &mut Counts, card: CardDefId) -> std::result::Result<(), String> {
    let n = remaining
        .get_mut(&card)
        .ok_or("unregistered visible main card")?;
    *n = n.checked_sub(1).ok_or("extra visible registered copy")?;
    Ok(())
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Called before the first turn advances. Keep the original allocation
    /// references, not public handles which may change on every zone transfer.
    pub fn track_main_copies(&mut self, lists: [&Counts; 2]) -> std::result::Result<(), String> {
        if self.registered_main.is_some() {
            return Err("main inventory already registered".into());
        }
        let mut copies = [Vec::new(), Vec::new()];
        for (i, ids) in copies.iter_mut().enumerate() {
            let seat = SeatId::new(i as u8).unwrap();
            let mut expected = lists[i].clone();
            for role in [SeatZone::Hand, SeatZone::Deck, SeatZone::Champion] {
                let zone = self
                    .zones()
                    .owned(seat, role)
                    .ok_or("missing registered zone")?;
                for &id in self
                    .world()
                    .members(zone)
                    .ok_or("missing registered members")?
                {
                    let obj = self.world().bind_entity(id).ok_or("missing opening copy")?;
                    let card = self
                        .world()
                        .resolve_entity(obj)
                        .ok_or("unknown opening copy")?;
                    if card.owner != seat || ids.contains(&obj) {
                        return Err("ambiguous opening copy".into());
                    }
                    debit(&mut expected, card.definition)?;
                    ids.push(obj);
                }
            }
            if expected.values().any(|&n| n != 0) {
                return Err("missing registered main copies".into());
            }
        }
        self.registered_main = Some(Arc::new(RegisteredMain {
            copies,
            lists: lists.map(Clone::clone),
        }));
        Ok(())
    }

    /// The acting seat's list is known. An opponent list must be explicitly
    /// published by the caller, never inferred from the hidden game state.
    pub fn remaining_registered_main(
        &self,
        viewer: SeatId,
        published_other: Option<&Counts>,
    ) -> std::result::Result<Option<[Counts; 2]>, String> {
        let Some(registry) = &self.registered_main else {
            return Ok(None);
        };
        let own = usize::from(viewer.index());
        let mut result = [
            registry.lists[own].clone(),
            published_other.cloned().unwrap_or_default(),
        ];
        for (relative, counts) in result.iter_mut().enumerate() {
            if relative == 1 && published_other.is_none() {
                break;
            }
            let owner = own ^ relative;
            let copies = &registry.copies[owner];
            if counts.values().map(|&n| usize::from(n)).sum::<usize>() != copies.len() {
                return Err("registered copy count mismatch".into());
            }
            // Rebuild from current visibility, so a return to hand stays debited,
            // a shuffle restores a copy and a known deck position debits it once.
            // Generated objects never occur in the original allocation set.
            for &original in copies {
                let current = self
                    .world()
                    .bind_entity(original.entity)
                    .ok_or("missing physical copy")?;
                if !self.world().same_object(current, original) {
                    return Err("retired or reused registered object".into());
                }
                if !entity_visible_to(self.world(), viewer, current, |seat, obj, loc, zone| {
                    self.private_visibility(seat, obj, loc, zone)
                }) {
                    continue;
                }
                let face = self
                    .world()
                    .resolve_entity(current)
                    .ok_or("unknown visible copy")?;
                if usize::from(face.owner.index()) != owner || self.facts.is_copied_token(current) {
                    return Err("ambiguous visible registered copy".into());
                }
                debit(counts, face.definition)?;
            }
            counts.retain(|_, n| *n != 0);
        }
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_and_overdrawn_copies_do_not_saturate() {
        let mut inventory = Counts::from([(CardDefId(5), 1)]);
        assert!(debit(&mut inventory, CardDefId(0)).is_err());
        debit(&mut inventory, CardDefId(5)).unwrap();
        assert!(debit(&mut inventory, CardDefId(5)).is_err());
    }

    #[test]
    #[ignore = "requires the signed V136 tournament pack"]
    fn v136_registered_inventory_follows_allocation_and_visibility() {
        use crate::setup::{Opening, OpeningProgress};
        use tcg_core::random::Xoshiro256PlusPlus as Rng;
        use tcg_pack::{
            DeckSpec,
            game_pack::{PackBytes, read_pack},
        };
        let raw = std::fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
        let mut bytes = PackBytes::with_capacity(raw.len());
        bytes.extend_from_slice(&raw);
        let pack = read_pack(&bytes).unwrap();
        let file: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ))
        .unwrap();
        let spec: DeckSpec = serde_json::from_value(file["deck"].clone()).unwrap();
        let [owner, other] = [0, 1].map(|i| SeatId::new(i).unwrap());
        let mut opening =
            Opening::new(&pack, [&spec, &spec], Some(owner), Rng::from_seed(105)).unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!()
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        opening.finish_empty_beginning().unwrap();
        let mut d = Duel::from_opening(&pack, opening.into_first_main().unwrap()).unwrap();
        let resolved = crate::deck::validate_constructed(&pack, &spec).unwrap();
        let mut main = Counts::new();
        for section in ["main", "chosen_champion"] {
            for row in &resolved.sections[section] {
                *main.entry(row.card).or_default() += row.count;
            }
        }
        let mut invalid = main.clone();
        invalid.remove(main.keys().next().unwrap());
        assert!(d.track_main_copies([&invalid, &main]).is_err());
        d.track_main_copies([&main, &main]).unwrap();
        assert!(d.track_main_copies([&main, &main]).is_err());
        assert!(d.remaining_registered_main(owner, Some(&invalid)).is_err());
        let inventory = |duel: &Duel<'_, Rng>, viewer, side: usize| {
            duel.remaining_registered_main(viewer, Some(&main))
                .unwrap()
                .unwrap()[side]
                .clone()
        };
        let initial = inventory(&d, owner, 0);
        let theirs = inventory(&d, other, 1);
        let [deck, hand, base, grave, banish] = [
            SeatZone::Deck,
            SeatZone::Hand,
            SeatZone::Base,
            SeatZone::Trash,
            SeatZone::Banish,
        ]
        .map(|role| d.zones().owned(owner, role).unwrap());
        let id = d.world().members(deck).unwrap()[0];
        let face = *d.world().entity(id).unwrap();
        assert_eq!(
            initial.values().sum::<u16>() as usize,
            d.world().members(deck).unwrap().len()
        );
        assert!(d.remaining_registered_main(owner, None).unwrap().unwrap()[1].is_empty());
        let minus = |mut counts: Counts| {
            debit(&mut counts, face.definition).unwrap();
            counts.retain(|_, n| *n != 0);
            counts
        };
        let smaller = minus(initial.clone());
        let enemy_smaller = minus(theirs.clone());
        // Extra objects with exactly the same face never debit the registered main.
        d.entry
            .world
            .add_entity(
                face,
                Location {
                    zone: base,
                    slot: 0,
                },
            )
            .unwrap();
        assert_eq!(inventory(&d, owner, 0), initial);
        assert_eq!(inventory(&d, other, 1), theirs);
        for zone in [hand, base, grave, banish, hand, deck] {
            d.entry
                .world
                .move_entity(id, Location { zone, slot: 0 }, IncarnationChange::Advance)
                .unwrap();
            assert_eq!(
                &inventory(&d, owner, 0),
                if zone == deck { &initial } else { &smaller }
            );
            assert_eq!(
                &inventory(&d, other, 1),
                if [deck, hand].contains(&zone) {
                    &theirs
                } else {
                    &enemy_smaller
                }
            );
        }
        let card = d.world().bind_entity(id).unwrap();
        d.predict.mark_private_deck_card(owner, card, deck);
        assert_eq!(inventory(&d, owner, 0), smaller);
        assert_eq!(inventory(&d, other, 1), theirs);
        d.predict.mark_public_deck_card(&d.entry.world, card, deck);
        assert_eq!(inventory(&d, owner, 0), smaller);
        assert_eq!(inventory(&d, other, 1), enemy_smaller);
        d.predict.forget_zone(deck);
        assert_eq!(inventory(&d, owner, 0), initial);
        assert_eq!(inventory(&d, other, 1), theirs);
        d.entry.world.retire_entity(card).unwrap();
        assert!(d.remaining_registered_main(owner, None).is_err());
        let reused = d
            .entry
            .world
            .add_entity(
                face,
                Location {
                    zone: deck,
                    slot: 0,
                },
            )
            .unwrap();
        assert_eq!(reused, id);
        assert!(d.remaining_registered_main(owner, None).is_err());
    }
}
