//! Reactions to attack damage resolve before any knocked-out stack is removed.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn offer_response(&mut self) -> Result<bool, DuelError> {
        let actor = self.turn.actor;
        let seat = opponent(actor);
        for source in self.field_cards(seat).collect::<Vec<_>>() {
            while self.combat.conditions[entity_index(source)].lightning != 0 {
                let mask = &mut self.combat.conditions[entity_index(source)].lightning;
                let holder = EntityId(mask.trailing_zeros() as u16);
                *mask &= *mask - 1;
                let options = self
                    .attached(seat, source)
                    .into_iter()
                    .filter(|&id| {
                        self.accepts_energy(holder, id)
                            && self
                                .provided_energy(seat, source, id)
                                .is_ok_and(|e| e.provides(Element::Lightning))
                    })
                    .collect::<Vec<_>>();
                if !options.is_empty() {
                    self.offer_ability(seat, holder, AfterDamage(8), options, 0, 1)?;
                    return Ok(true);
                }
            }
            let mode = std::mem::take(&mut self.combat.conditions[entity_index(source)].reaction);
            let mut options = vec![];
            let mut min = 1;
            let mut max = 1;
            match mode {
                0 => continue,
                1 | 3 => {
                    for card in self.members(seat, ZoneKind::Deck).to_vec() {
                        self.known[entity_index(card)] = SeatMask::one(seat);
                        if mode == 3
                            || matches!(self.card_rule(card)?, CardRules::Pokemon(_))
                                && self.printed_name(card)?.contains("瓦斯弹")
                        {
                            options.push(card);
                        }
                    }
                    options.sort_by_key(|&id| self.definition(id).ok());
                    if mode == 1 {
                        min = 0;
                        max = self
                            .bench_limit(seat)
                            .saturating_sub(self.members(seat, ZoneKind::Bench).len())
                            .min(2) as u16;
                    }
                    if options.is_empty() || max == 0 {
                        self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
                        continue;
                    }
                }
                2 => {
                    let active = self.active(actor)?;
                    if self.pokemon(active)?.ability != GuardAbilities {
                        options = self.attached(actor, active);
                    }
                }
                4 => {
                    if self.blocks_return(seat) {
                        continue;
                    }
                    if self
                        .attached(seat, source)
                        .iter()
                        .any(|&id| self.energy_element(id).ok() == Some(Element::Water))
                    {
                        options.push(source);
                    }
                    min = 0;
                }
                5 => {
                    if self.holder_of(seat, AfterDamage(4))
                        && self.pokemon(source)?.element == Element::Water
                    {
                        self.combat.conditions[entity_index(source)].reaction = 4;
                    }
                    options = self
                        .attached(seat, source)
                        .into_iter()
                        .filter(|&id| {
                            self.provided_energy(seat, source, id)
                                .is_ok_and(|e| e.provides(Element::Water))
                                && self
                                    .members(seat, ZoneKind::Bench)
                                    .iter()
                                    .any(|&host| self.accepts_energy(host, id))
                        })
                        .collect();
                    min = 0;
                    max = 2;
                }
                6 => {
                    options = self.members(actor, ZoneKind::Hand).to_vec();
                    min = 2.min(options.len() as u16);
                    max = min;
                }
                _ => return Err(DuelError::InvalidChoice),
            }
            if !options.is_empty() {
                self.offer_ability(seat, source, AfterDamage(mode), options, min, max)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn resume_response(
        &mut self,
        seat: SeatId,
        source: EntityId,
        mode: u16,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let actor = opponent(seat);
        match mode {
            1 | 3 => {
                let to = if mode == 1 {
                    ZoneKind::Bench
                } else {
                    ZoneKind::Hand
                };
                self.move_cards(seat, ZoneKind::Deck, to, cards)?;
                self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
            }
            2 => self.discard_energy(actor, cards)?,
            4 if !cards.is_empty() => {
                let water = self
                    .attached(seat, source)
                    .into_iter()
                    .filter(|&id| self.energy_element(id).ok() == Some(Element::Water))
                    .collect::<Vec<_>>();
                for &id in &water {
                    self.energy[entity_index(id)] = EnergyEdge::default();
                    self.known[entity_index(id)] = ALL;
                }
                self.move_cards(seat, ZoneKind::Attached, ZoneKind::Hand, &water)?;
            }
            5 if !cards.is_empty() => {
                let hosts = self
                    .members(seat, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .filter(|&id| cards.iter().all(|&card| self.accepts_energy(id, card)))
                    .collect();
                for &id in cards {
                    self.combat.conditions[entity_index(id)].charging = true;
                }
                return self.offer_ability(seat, source, AfterDamage(7), hosts, 1, 1);
            }
            4 | 5 => {}
            6 => self.move_cards(actor, ZoneKind::Hand, ZoneKind::Discard, cards)?,
            8 => {
                if let [card] = cards {
                    self.shift_energy(seat, *card, source)?;
                }
            }
            7 => {
                for id in self.attached(seat, source) {
                    if std::mem::take(&mut self.combat.conditions[entity_index(id)].charging) {
                        self.shift_energy(seat, id, cards[0])?;
                    }
                }
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        self.knockouts(false)
    }
}
