//! Deck replacement, emergency evolution, and rearranging the opposing deck.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn open_transform(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let peek = rule == Search(1, 38);
        let owner = if peek { opponent(seat) } else { seat };
        let mut options = vec![];
        let limit = if peek { 2 } else { CARDS };
        for card in self
            .members(owner, ZoneKind::Deck)
            .iter()
            .copied()
            .take(limit)
            .collect::<Vec<_>>()
        {
            self.known[entity_index(card)] = SeatMask::one(seat);
            let valid = match rule {
                Search(_, 37) => {
                    self.pool.is_basic_pokemon(self.definition(card)?)
                        && self.printed_name(card)? != "百变怪"
                }
                Search(_, 38) => true,
                Search(_, 39) => matches!(self.printed_name(card)?, "高傲雉鸡" | "高傲雉鸡ex"),
                Search(_, 40) => self.pokemon(card).is_ok_and(|p| p.ability == HeroOnly),
                Search(_, 41) => matches!(self.card_rule(card)?, CardRules::Supporter),
                _ => return Err(DuelError::InvalidChoice),
            };
            if valid {
                options.push(card);
            }
        }
        if options.is_empty() {
            return self.finish_transform(seat, source, rule, &[]);
        }
        if !peek {
            options.sort_by_key(|&id| self.definition(id).ok());
        }
        self.offer_ability(seat, source, rule, options, u16::from(peek), 1)
    }

    pub(super) fn finish_transform(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        if rule == Search(1, 38) {
            let owner = opponent(seat);
            let zone = self.zones.get(owner, ZoneKind::Deck).unwrap();
            let slot = self.members(owner, ZoneKind::Deck).len().saturating_sub(1) as u16;
            for id in self
                .members(owner, ZoneKind::Deck)
                .iter()
                .copied()
                .take(2)
                .collect::<Vec<_>>()
            {
                self.known[entity_index(id)] = SeatMask::EMPTY;
                if !cards.contains(&id) {
                    self.world.move_entity(
                        id,
                        Location { zone, slot },
                        IncarnationChange::Preserve,
                    )?;
                }
            }
            return Ok(());
        }
        if let [card] = cards {
            match rule {
                Search(_, 37) => {
                    self.remove_stack(seat, source, ZoneKind::Discard, true)?;
                    self.move_cards(seat, ZoneKind::Deck, ZoneKind::Active, cards)?;
                }
                Search(_, 39) => self.place_evolution(seat, ZoneKind::Deck, *card, source)?,
                Search(_, 40) => self.hero_switch(seat, source, *card)?,
                Search(_, 41) => {
                    self.known[entity_index(*card)] = ALL;
                    self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, cards)?;
                }
                _ => return Err(DuelError::InvalidChoice),
            }
        }
        self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
        Ok(())
    }
    fn hero_switch(
        &mut self,
        seat: SeatId,
        source: EntityId,
        hero: EntityId,
    ) -> Result<(), DuelError> {
        let location = self.world.locate(source).ok_or(DuelError::InvalidWorld)?;
        let i = entity_index(source);
        let j = entity_index(hero);
        let conditions = std::mem::take(&mut self.combat.conditions[i]);
        self.move_cards(seat, ZoneKind::Bench, ZoneKind::Deck, &[source])?;
        self.move_cards(seat, ZoneKind::Deck, ZoneKind::Bench, &[hero])?;
        self.world
            .move_entity(hero, location, IncarnationChange::Preserve)?;
        self.evolution.replace_top(source, hero);
        self.combat.conditions[j] = conditions;
        self.combat.healed[j] = self.combat.healed[i];
        self.combat.promoted[j] = self.combat.promoted[i];
        self.known[j] = SeatMask::EMPTY;
        self.damage[j] = std::mem::take(&mut self.damage[i]);
        self.tools[j] = self.tools[i].take();
        for edge in &mut self.energy {
            if edge.host() == Some(source) {
                *edge = EnergyEdge::new(hero, usize::from(edge.order()));
            }
        }
        Ok(())
    }
}
