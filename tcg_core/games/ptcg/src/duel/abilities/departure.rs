//! Self-removal is not a knockout. Removing the Active may require a
//! promotion and may leave the player without any Pokémon on the board.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn special_options(
        &self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        add: &mut impl FnMut(EntityId),
    ) -> Result<(), DuelError> {
        let active = self.active(seat)?;
        let other = opponent(seat);
        let deck = !self.members(seat, ZoneKind::Deck).is_empty();
        let vulnerable =
            |&id: &EntityId| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities);
        match rule {
            Depart(1) => self.field_cards(other).filter(vulnerable).for_each(add),
            Depart(2) if active != source && deck => add(source),
            Depart(3)
                if active != source
                    && !self.members(other, ZoneKind::Bench).is_empty()
                    && vulnerable(&self.active(other)?) =>
            {
                add(source)
            }
            Depart(4) if deck => add(source),
            Depart(5) if source == active => add(source),
            Revert if source == active && !self.blocks_return(other) => {
                for id in self.field_cards(other) {
                    if !self.evolution.layers(id).is_empty() && vulnerable(&id) {
                        add(id);
                    }
                }
            }
            JanineDraw(n)
                if deck
                    && self.members(seat, ZoneKind::Hand).len() < n.into()
                    && self.played_janine(seat) =>
            {
                add(source)
            }
            Tail if self
                .members(seat, ZoneKind::Hand)
                .iter()
                .any(|&card| self.printed_name(card).ok() == Some("悠闲尾草")) =>
            {
                self.members(other, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .filter(vulnerable)
                    .for_each(add);
            }
            Turbo(_)
                if !self.attached(seat, source).is_empty()
                    || self
                        .members(seat, ZoneKind::Discard)
                        .iter()
                        .any(|&id| self.energy_element(id).is_ok()) =>
            {
                add(source)
            }
            Slime if vulnerable(&self.active(other)?) => add(source),
            Search(_, 37) if deck && source == active && self.turn.number <= 2 => add(source),
            Search(_, 38) if !self.members(other, ZoneKind::Deck).is_empty() => add(source),
            Search(_, 39)
                if deck
                    && self
                        .max_hp(source)?
                        .saturating_sub(self.damage[entity_index(source)])
                        <= 30 =>
            {
                add(source)
            }
            _ => {}
        }
        Ok(())
    }
    fn played_janine(&self, seat: SeatId) -> bool {
        self.events.iter().rev().take_while(|n|!matches!(n.event,DuelEvent::TurnStarted{..})).any(|n|matches!(&n.event,
            DuelEvent::ZoneMoved{seat:owner,from:ZoneKind::Hand,to:ZoneKind::Resolving,cards,..} if *owner==seat && cards.first().is_some_and(|&id|self.pool.name(id)==Some("阿杏的秘招"))))
    }
    pub(super) fn resolve_special(
        &mut self,
        seat: SeatId,
        source: EntityId,
        target: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        let deck = self.zones.get(seat, ZoneKind::Deck).unwrap();
        match rule {
            Search(_, 37..=41) => return self.open_transform(seat, source, rule),
            Depart(1) => {
                self.hit(target, 20)?;
                self.remove_stack(seat, source, ZoneKind::Discard, true)?;
            }
            Depart(2) => {
                let bottom = *self
                    .members(seat, ZoneKind::Deck)
                    .last()
                    .ok_or(DuelError::InvalidChoice)?;
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Discard, &[bottom])?;
                self.remove_stack(seat, source, ZoneKind::Deck, false)?;
                self.world.move_entity(
                    source,
                    Location {
                        zone: deck,
                        slot: 0,
                    },
                    IncarnationChange::Preserve,
                )?;
            }
            Depart(3) => {
                return self.offer_ability(
                    other,
                    source,
                    rule,
                    self.members(other, ZoneKind::Bench).to_vec(),
                    1,
                    1,
                );
            }
            Depart(4 | 5) => {
                if rule == Depart(4) {
                    self.take_top(seat, 3, ZoneKind::Hand)?;
                }
                self.remove_stack(seat, source, ZoneKind::Deck, true)?;
                self.trainer_shuffle(deck)?;
            }
            Revert => self.devolve(other, target, ZoneKind::Hand)?,
            Tail => {
                let cost = self
                    .members(seat, ZoneKind::Hand)
                    .iter()
                    .copied()
                    .find(|&id| self.printed_name(id).ok() == Some("悠闲尾草"))
                    .ok_or(DuelError::InvalidChoice)?;
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[cost])?;
                self.ability_switch(other, target)?;
            }
            JanineDraw(n) => self.take_top(
                seat,
                usize::from(n).saturating_sub(self.members(seat, ZoneKind::Hand).len()),
                ZoneKind::Hand,
            )?,
            Turbo(n) => {
                if self.flip(seat)? {
                    let options = self
                        .members(seat, ZoneKind::Discard)
                        .iter()
                        .copied()
                        .filter(|&id| self.energy_element(id).is_ok())
                        .collect::<Vec<_>>();
                    if !options.is_empty() {
                        self.offer_ability(seat, source, rule, options, 0, n)?;
                    }
                } else {
                    let options = self.attached(seat, source);
                    if !options.is_empty() {
                        self.offer_ability(seat, source, TurboDiscard, options, 1, 1)?;
                    }
                }
            }
            Slime => {
                if self.flip(seat)? {
                    self.ability_modes(seat, source, SlimeChoice, &[1, 2, 3])?;
                }
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        if self.members(seat, ZoneKind::Active).is_empty() {
            self.combat.resume_main = true;
            self.knockouts(false)?;
        }
        Ok(())
    }
    pub(super) fn resume_special(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match rule {
            Search(_, 37..=41) => return self.finish_transform(seat, source, rule, cards),
            Depart(3) => {
                self.ability_switch(other, cards[0])?;
                self.remove_stack(seat, source, ZoneKind::Discard, true)?;
            }
            Turbo(_) => {
                for &id in cards {
                    self.attach_basic(seat, ZoneKind::Discard, id, source)?;
                }
            }
            TurboDiscard => self.discard_energy(seat, cards)?,
            Arrival(29) => {
                self.events.push(Notice {
                    event: DuelEvent::CardsRevealed {
                        cards: self.definitions(cards)?,
                    },
                    viewers: SeatMask::one(seat),
                });
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Deck, cards)?;
                self.trainer_shuffle(self.zones.get(other, ZoneKind::Deck).unwrap())?;
            }
            Arrival(26) => {
                for &id in cards {
                    self.known[entity_index(id)] = ALL;
                }
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Hand, cards)?;
            }
            Arrival(27) => {
                self.move_cards(other, ZoneKind::Discard, ZoneKind::Bench, cards)?;
                self.lifeboat(seat, source, Lifeboat)?;
            }
            Lifeboat => self.move_cards(seat, ZoneKind::Discard, ZoneKind::Bench, cards)?,
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }
}
