//! Transfer attached energy without treating it as played from the hand.
use super::{Ability::*, *};
impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn shift_energy(
        &mut self,
        seat: SeatId,
        card: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let old = self.energy[entity_index(card)]
            .host()
            .ok_or(DuelError::InvalidChoice)?;
        self.energy[entity_index(card)] =
            EnergyEdge::new(target, self.attached(seat, target).len());
        for (i, id) in self.attached(seat, old).into_iter().enumerate() {
            self.energy[entity_index(id)] = EnergyEdge::new(old, i);
        }
        if self.affecting_stadium(target) == Some(stadium::Stadium::Festival) {
            self.combat.conditions[entity_index(target)].flags = 0;
        }
        self.emit(DuelEvent::EnergyAttached {
            seat,
            energy: self.definition(card)?,
            target: self.definition(target)?,
        });
        Ok(())
    }
    pub(super) fn transfer_options(
        &self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        add: &mut impl FnMut(EntityId),
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match rule {
            ChargeSelf => {
                for &card in self.members(seat, ZoneKind::Discard) {
                    if self.energy_element(card).is_ok() {
                        add(card);
                    }
                }
            }
            ShiftBasic if !self.members(seat, ZoneKind::Bench).is_empty() => {
                for id in self.field_cards(seat) {
                    for card in self.attached(seat, id) {
                        if self.energy_element(card).is_ok() {
                            add(card);
                        }
                    }
                }
            }
            Prey(_)
                if self.members(other, ZoneKind::Bench).len() < self.bench_limit(other)
                    && !self.members(other, ZoneKind::Hand).is_empty() =>
            {
                add(source)
            }
            AncientPoison
                if self.tools[entity_index(source)]
                    .is_some_and(|id| self.printed_name(id).ok() == Some("驱劲能量 古代")) =>
            {
                add(source)
            }
            GoldFire(_) if self.energy_in(seat, ZoneKind::Hand, 2).is_some() => {
                for &id in self.members(seat, ZoneKind::Bench) {
                    if self.printed_name(id)?.starts_with("阿响的") {
                        add(id);
                    }
                }
            }
            Salvage(_)
                if self
                    .members(seat, ZoneKind::Discard)
                    .iter()
                    .any(|&id| self.printed_name(id).ok() == Some("吃剩的东西")) =>
            {
                add(source)
            }
            Nest if !self.members(seat, ZoneKind::Hand).is_empty()
                || !self.members(seat, ZoneKind::Deck).is_empty() =>
            {
                add(source)
            }
            _ => {}
        }
        Ok(())
    }
    pub(super) fn transfer_action(
        &mut self,
        seat: SeatId,
        source: EntityId,
        target: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        match rule {
            ChargeSelf => self.attach_basic(seat, ZoneKind::Discard, target, source)?,
            ShiftBasic => {
                let recipients = self
                    .field_cards(seat)
                    .filter(|&id| self.energy[entity_index(target)].host() != Some(id))
                    .collect();
                self.offer_ability(seat, target, rule, recipients, 1, 1)?;
            }
            Prey(_) => return self.start_transfer(seat, source, rule),
            AncientPoison => {
                let foe = self.active(opponent(seat))?;
                self.inflict_status(self.active(seat)?, POISON)?;
                if self.pokemon(foe)?.ability != GuardAbilities {
                    self.inflict_status(foe, POISON)?;
                }
            }
            GoldFire(n) => {
                let cards = self
                    .members(seat, ZoneKind::Hand)
                    .iter()
                    .copied()
                    .filter(|&id| self.energy_element(id).ok() == Some(Element::Fire))
                    .collect();
                self.offer_ability(seat, target, rule, cards, 0, n)?;
            }
            Salvage(n) => {
                let cards = self
                    .members(seat, ZoneKind::Discard)
                    .iter()
                    .copied()
                    .filter(|&id| self.printed_name(id).ok() == Some("吃剩的东西"))
                    .collect();
                self.offer_ability(seat, source, rule, cards, 0, n)?;
            }
            Nest => {
                self.trainer_shuffle(self.zones.get(seat, ZoneKind::Hand).unwrap())?;
                let hand = self.members(seat, ZoneKind::Hand).to_vec();
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Deck, &hand)?;
                self.take_top(seat, 1, ZoneKind::Hand)?;
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }
    pub(super) fn start_transfer(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        let mut options = vec![];
        let mut max = CARDS as u16;
        let mut min = 0;
        match rule {
            Arrival(21 | 22) => {
                if rule == Arrival(22) {
                    self.ability_switch(seat, source)?;
                }
                for &id in self.members(seat, ZoneKind::Bench) {
                    for card in self.attached(seat, id) {
                        if self.accepts_energy(source, card)
                            && (rule == Arrival(22)
                                || self
                                    .provided_energy(seat, id, card)?
                                    .provides(Element::Fire))
                        {
                            options.push(card);
                        }
                    }
                }
            }
            Arrival(23) => {
                let active = self.active(other)?;
                if self.pokemon(active)?.ability != GuardAbilities {
                    options.extend(self.attached(other, active).into_iter().filter(|&energy| {
                        self.members(other, ZoneKind::Bench)
                            .iter()
                            .any(|&id| self.accepts_energy(id, energy))
                    }));
                }
                max = 1;
                min = 1;
            }
            Arrival(24 | 25) | Prey(_) => {
                let hand = self.members(other, ZoneKind::Hand);
                self.events.push(Notice {
                    event: DuelEvent::CardsRevealed {
                        cards: self.definitions(hand)?,
                    },
                    viewers: SeatMask::one(seat),
                });
                for id in self.members(other, ZoneKind::Hand).to_vec() {
                    self.known[entity_index(id)] = ALL;
                    let valid = match rule {
                        Arrival(25) => matches!(
                            self.card_rule(id)?,
                            CardRules::Energy(_) | CardRules::Special(_)
                        ),
                        _ => {
                            self.pool.is_basic_pokemon(self.definition(id)?)
                                && (!matches!(rule, Prey(_)) || self.pokemon(id)?.hp <= 70)
                        }
                    };
                    if valid {
                        options.push(id);
                    }
                }
                match rule {
                    Arrival(24) => {
                        max = self
                            .bench_limit(other)
                            .saturating_sub(self.members(other, ZoneKind::Bench).len())
                            as u16
                    }
                    Arrival(25) => {
                        max = 2.min(options.len() as u16);
                        min = max;
                    }
                    _ => {
                        max = 1;
                        min = 1;
                    }
                }
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        if !options.is_empty() && max > 0 {
            self.offer_ability(seat, source, rule, options, min, max)?;
        }
        Ok(())
    }
    pub(super) fn finish_transfer(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match (rule, cards) {
            (Arrival(21 | 22), _) => {
                for &card in cards {
                    self.shift_energy(seat, card, source)?;
                }
            }
            (Arrival(23), [card]) => {
                let hosts = self
                    .members(other, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .filter(|&id| self.accepts_energy(id, *card))
                    .collect();
                self.offer_ability(seat, *card, Transfer(1), hosts, 1, 1)?;
            }
            (Transfer(1), [id]) => self.shift_energy(other, source, *id)?,
            (Arrival(24) | Prey(_), _) => {
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Bench, cards)?
            }
            (Arrival(25), _) => {
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Deck, cards)?;
                self.trainer_shuffle(self.zones.get(other, ZoneKind::Deck).unwrap())?;
            }
            (ShiftBasic, [id]) => self.shift_energy(seat, source, *id)?,
            (GoldFire(_), _) => {
                for &card in cards {
                    self.attach_basic(seat, ZoneKind::Hand, card, source)?;
                }
            }
            (Salvage(_), _) => {
                for &id in cards {
                    self.known[entity_index(id)] = ALL;
                }
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Hand, cards)?;
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }
}
