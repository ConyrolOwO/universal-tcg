//! Ongoing type grants and legends selected from the out-of-play reserve.
use super::*;
use tcg_core::derived::{LayerOp, LayerPredicate};

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    /// Includes temporary type changes on an equipment object.
    pub fn is_unit(&self, object: EntityRef) -> bool {
        self.rules
            .symbols
            .card_type_unit
            .is_some_and(|id| self.has_card_type(object, id) == Some(true))
    }

    pub(super) fn movement(&self) -> Movement<'p> {
        self.rules
            .movement
            .clone()
            .granting_units(self.runtime_layers.iter().filter_map(|rule| {
                let LayerPredicate::Entity(object) = rule.predicate else {
                    return None;
                };
                let LayerOp::ChangeTypes { add, .. } = rule.operation else {
                    return None;
                };
                let unit = self.rules.symbols.card_type_unit?;
                (add & (1 << unit) != 0 && self.has_card_type(object, unit) == Some(true))
                    .then_some(object)
            }))
    }

    // Materialize only after battlefield selection. Reserve cards are visible
    // to their owner, and keep distinct identities across successive grants.
    pub(super) fn prepare_extra_legends(&mut self) -> Result<()> {
        for (i, definitions) in self.entry.extra_legends.iter().enumerate() {
            let owner = SeatId::new(i as u8).unwrap();
            let zone = self
                .entry
                .zones
                .owned(owner, SeatZone::BattlefieldReserve)
                .unwrap();
            for &definition in definitions {
                let card = &self.pack.cards[definition.0 as usize];
                let keywords = tcg_core::KeywordBitset::from_words(std::array::from_fn(|bit| {
                    card.keyword_mask
                        .get(bit)
                        .map_or(0, |word| word.to_native())
                }));
                let slot = u16::try_from(self.entry.world.members(zone).unwrap().len())?;
                self.entry.world.add_entity(
                    tcg_core::EntityState {
                        definition,
                        owner,
                        controller: owner,
                        orientation: crate::setup::READY,
                        keywords,
                        ..Default::default()
                    },
                    Location { zone, slot },
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn add_selected_legend(
        &mut self,
        origin: Origin,
        cards: &[EntityRef],
        to: ZoneId,
    ) -> Result<VmOutcome> {
        let [card] = cards else {
            return Ok(applied(0, None));
        };
        let zone = self
            .zones()
            .owned(origin.actor, SeatZone::BattlefieldReserve);
        if !self.is_live(origin.source)
            || self.entity_zone(*card) != zone
            || !self.card_definition(*card).is_some_and(|definition| {
                self.entry.extra_legends[usize::from(origin.actor.index())].contains(&definition)
            })
        {
            return Ok(applied(0, None));
        }
        let slot = u16::try_from(self.entry.world.members(to).unwrap().len())?;
        self.entry.world.move_entity(
            card.entity,
            Location { zone: to, slot },
            IncarnationChange::Advance,
        )?;
        self.added_legends.push((
            origin.source,
            self.world().bind_entity(card.entity).unwrap(),
        ));
        self.refresh_witness_layers()?;
        Ok(applied(1, Some(to)))
    }

    pub(super) fn release_stale_legends(&mut self) -> Result<()> {
        if self.added_legends.is_empty() {
            return Ok(());
        }
        let mut changed = false;
        for i in (0..self.added_legends.len()).rev() {
            let (source, card) = self.added_legends[i];
            if self.is_live(source) {
                continue;
            }
            self.added_legends.remove(i);
            if let Some(owner) = self.owner(card) {
                let zone = self
                    .zones()
                    .owned(owner, SeatZone::BattlefieldReserve)
                    .unwrap();
                let slot = u16::try_from(self.world().members(zone).unwrap().len())?;
                self.entry.world.move_entity(
                    card.entity,
                    Location { zone, slot },
                    IncarnationChange::Advance,
                )?;
                changed = true;
            }
        }
        if changed {
            self.refresh_witness_layers()?;
        }
        Ok(())
    }
}
