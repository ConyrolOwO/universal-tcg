//! Pending optional effects become a bound choice only after the action that
//! caused them has finished. Promotion and prize choices precede a second hit.
use super::{Ability::*, *};
use crate::combat::SLEEP;

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn festival_in_play(&self, source: EntityId) -> Result<bool, DuelError> {
        Ok(self.stadium() == Some(stadium::Stadium::Festival)
            && self.pokemon(source)?.ability == Festival)
    }
    pub(in crate::duel) fn arrival_ability(
        &mut self,
        seat: SeatId,
        source: EntityId,
        evolved: bool,
    ) -> Result<(), DuelError> {
        let rule = self.pokemon(source)?.ability;
        if evolved && self.holder_of(opponent(seat), EvolutionHit(40)) && rule != GuardAbilities {
            self.hit(source, 40)?;
        }
        self.combat.conditions[entity_index(source)].arrival = match rule {
            Arrival(1..=16 | 19 | 20 | 22..=29) => true,
            Search(_, 14) => self
                .field_cards(seat)
                .any(|id| self.pokemon(id).is_ok_and(|p| p.tera)),
            Search(_, 15..=21 | 31 | 36) => true,
            _ => false,
        };
        Ok(())
    }
    pub(in crate::duel) fn promotion_ability(
        &mut self,
        seat: SeatId,
        source: EntityId,
    ) -> Result<(), DuelError> {
        let rule = self.pokemon(source)?.ability;
        if !matches!(self.turn.phase, Phase::Promote(_))
            && rule != GuardAbilities
            && self.holder_of(opponent(seat), BurnSwitch)
        {
            self.inflict_status(source, BURN)?;
        }
        if matches!(rule, Arrival(17 | 18 | 21) | Search(_, 22))
            && self.ability_turn[entity_index(source)] != self.turn.number
            && !matches!(self.turn.phase, Phase::Checkup | Phase::AfterAttack(_))
        {
            self.combat.conditions[entity_index(source)].arrival = true;
        }
        Ok(())
    }
    pub(in crate::duel) fn offer_arrival(&mut self, seat: SeatId) -> Result<bool, DuelError> {
        for id in self.field_cards(seat).collect::<Vec<_>>() {
            if std::mem::take(&mut self.combat.conditions[entity_index(id)].arrival) {
                let rule = self.pokemon(id)?.ability;
                if rule == None
                    || matches!(rule, Arrival(17 | 18 | 21) | Search(_, 22))
                        && self.combat.promoted[entity_index(id)] != self.turn.number
                {
                    continue;
                }
                self.offer_ability(seat, id, Trigger, vec![id], 0, 1)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub(in crate::duel) fn offer_end_draw(&mut self, seat: SeatId) -> Result<bool, DuelError> {
        for id in self.field_cards(seat).collect::<Vec<_>>() {
            if let EndDraw(n) = self.pokemon(id)?.ability
                && self.members(seat, ZoneKind::Hand).len() < n.into()
                && !self.members(seat, ZoneKind::Deck).is_empty()
                && self.combat.conditions[entity_index(id)].end_prompt != self.turn.number
            {
                self.combat.conditions[entity_index(id)].end_prompt = self.turn.number;
                self.offer_ability(seat, id, EndDraw(n), vec![id], 0, 1)?;
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn use_trigger(&mut self, seat: SeatId, source: EntityId) -> Result<(), DuelError> {
        let ability = self
            .pokemon(source)?
            .ability_name
            .ok_or(DuelError::InvalidChoice)?;
        self.ability_turn[entity_index(source)] = self.turn.number;
        self.emit(DuelEvent::AbilityUsed {
            seat,
            card: self.definition(source)?,
            ability,
        });
        Ok(())
    }
    fn start_arrival(&mut self, seat: SeatId, source: EntityId) -> Result<(), DuelError> {
        self.use_trigger(seat, source)?;
        let other = opponent(seat);
        let active = self.active(seat)?;
        let foe = self.active(other)?;
        let rule = self.pokemon(source)?.ability;
        let mut options = vec![];
        let mut min = 1;
        let mut max = 1;
        match rule {
            Search(..) => return self.resolve_extra(seat, source, source, rule),
            Meteor => self.ability_switch(seat, source)?,
            Arrival(19) => {
                min = 2;
                max = 2;
                options.extend(
                    self.field_cards(other)
                        .filter(|&id| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities)),
                );
            }
            Arrival(20) => {
                self.combat.conditions[entity_index(source)].protected =
                    self.turn.number.saturating_add(1)
            }
            Arrival(21..=25) => return self.start_transfer(seat, source, rule),
            Arrival(26..=29) => return self.start_mode(seat, source, rule),
            Arrival(5) if self.blocks_recovery(seat) => return Ok(()),
            Arrival(3) if self.blocks_recovery(other) => return Ok(()),
            Arrival(1 | 7 | 18) => {
                for &id in self.members(other, ZoneKind::Bench) {
                    let p = self.pokemon(id)?;
                    if p.ability == GuardAbilities {
                        continue;
                    }
                    if rule == Arrival(1)
                        && self
                            .max_hp(id)?
                            .saturating_sub(self.damage[entity_index(id)])
                            > 90
                    {
                        continue;
                    }
                    if rule == Arrival(18) && p.stage != 0 {
                        continue;
                    }
                    options.push(id);
                }
            }
            Arrival(2) if self.pokemon(foe)?.ability != GuardAbilities => {
                self.inflict_status(foe, SLEEP)?
            }
            Arrival(3) => options.extend(
                self.members(other, ZoneKind::Discard)
                    .iter()
                    .copied()
                    .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Supporter))),
            ),
            Arrival(4 | 5) => {
                max = 2;
                min = 0;
                let name = if rule == Arrival(4) {
                    "尖钉能量"
                } else {
                    "派帕的三明治"
                };
                options.extend(
                    self.members(seat, ZoneKind::Discard)
                        .iter()
                        .copied()
                        .filter(|&id| self.printed_name(id).ok() == Some(name)),
                );
            }
            Arrival(6 | 17) => options.extend(
                self.field_cards(other)
                    .filter(|&id| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities)),
            ),
            Arrival(8) => options.extend(self.field_cards(seat).filter(|&id| {
                self.damage[entity_index(id)] > 0 && self.heal_allowed(id).unwrap_or(false)
            })),
            Arrival(9) => self.take_top(seat, 3, ZoneKind::Hand)?,
            Arrival(10) => {
                options.extend(
                    self.members(other, ZoneKind::Bench)
                        .iter()
                        .copied()
                        .filter(|&id| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities)),
                );
                min = 2;
                max = 2;
            }
            Arrival(11) if self.pokemon(foe)?.ability != GuardAbilities => options.extend(
                self.attached(other, foe)
                    .into_iter()
                    .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Special(_)))),
            ),
            Arrival(12 | 13) => {
                for id in self.field_cards(seat).collect::<Vec<_>>() {
                    let p = self.pokemon(id)?;
                    let valid = if rule == Arrival(12) {
                        id == active && self.matches_element(id, Element::Grass)?
                    } else {
                        p.stage > 0
                    };
                    if valid && self.damage[entity_index(id)] > 0 && self.heal_allowed(id)? {
                        self.restore_hp(id, u16::MAX)?;
                        self.discard_energy(seat, &self.attached(seat, id))?;
                    }
                }
            }
            Arrival(14) => self.take_top(other, 1, ZoneKind::Discard)?,
            Arrival(15) => self.discard_stadium()?,
            Arrival(16) => {
                max = 2;
                min = 0;
                options.extend(
                    self.members(seat, ZoneKind::Hand)
                        .iter()
                        .copied()
                        .filter(|&id| self.energy_element(id).ok() == Some(Element::Fighting)),
                );
            }
            _ => {}
        }
        if !options.is_empty() && options.len() >= usize::from(min) {
            self.offer_ability(seat, source, rule, options, min, max)?;
        }
        Ok(())
    }
    pub(super) fn distribute_charge(
        &mut self,
        seat: SeatId,
        mode: u16,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        // Every card selected by one of these two searches is the same
        // printed Basic Energy. Keep the chosen identities marked privately.
        for card in self.members(seat, ZoneKind::Deck).to_vec() {
            self.known[entity_index(card)] = SeatMask::EMPTY;
        }
        for &card in cards {
            self.known[entity_index(card)] = SeatMask::one(seat);
        }
        self.next_charge(seat, mode)
    }
    fn next_charge(&mut self, seat: SeatId, mode: u16) -> Result<(), DuelError> {
        if let Some(card) = self
            .members(seat, ZoneKind::Deck)
            .iter()
            .copied()
            .find(|&id| self.known[entity_index(id)].contains(seat))
        {
            let recipients = self
                .field_cards(seat)
                .filter(|&id| {
                    mode == 15 || self.printed_name(id).is_ok_and(|s| s.starts_with("玛俐的"))
                })
                .collect();
            return self.offer_ability(seat, card, ChargeNext(mode, 0), recipients, 1, 1);
        }
        self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
        Ok(())
    }
    pub(super) fn resume_extra(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match (rule, cards) {
            (Trigger, []) => {}
            (Trigger, [_]) => return self.start_arrival(seat, source),
            (EndDraw(n), _) => {
                if !cards.is_empty() {
                    self.use_trigger(seat, source)?;
                    self.take_top(
                        seat,
                        usize::from(n).saturating_sub(self.members(seat, ZoneKind::Hand).len()),
                        ZoneKind::Hand,
                    )?;
                }
                self.turn.phase = Phase::Checkup;
            }
            (Arrival(1 | 7 | 18), [id]) => self.ability_switch(other, *id)?,
            (Arrival(3), _) => self.move_cards(other, ZoneKind::Discard, ZoneKind::Hand, cards)?,
            (Arrival(4 | 16), _) => {
                for &card in cards {
                    self.attach_energy(
                        seat,
                        if rule == Arrival(4) {
                            ZoneKind::Discard
                        } else {
                            ZoneKind::Hand
                        },
                        card,
                        source,
                    )?;
                }
            }
            (Arrival(5), _) => {
                for &id in cards {
                    self.known[entity_index(id)] = ALL;
                }
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Hand, cards)?;
            }
            (Arrival(6 | 17), [id]) => self.hit(*id, 20)?,
            (Arrival(8), [id]) => self.restore_hp(*id, u16::MAX)?,
            (Arrival(10), _) => {
                for &id in cards {
                    self.hit(id, 10)?;
                }
            }
            (Arrival(11), _) => self.discard_energy(other, cards)?,
            (Arrival(19), _) => {
                for &id in cards {
                    self.hit(id, 20)?;
                }
            }
            (
                Arrival(21..=25) | Transfer(_) | ShiftBasic | Prey(_) | GoldFire(_) | Salvage(_),
                _,
            ) => {
                return self.finish_transfer(seat, source, rule, cards);
            }
            (ChargeNext(mode, serial), [id]) if mode >= 20 => {
                return self.attach_next(seat, source, mode, serial, *id);
            }
            (ChargeNext(mode, _), [id]) => {
                self.known[entity_index(source)] = SeatMask::EMPTY;
                self.attach_basic(seat, ZoneKind::Deck, source, *id)?;
                self.next_charge(seat, mode)?;
            }
            (Rebuild(_), _) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, cards)?;
                self.take_top(seat, 1, ZoneKind::Hand)?;
            }
            (MoveDamage(_), _) => {
                let targets = self
                    .field_cards(other)
                    .filter(|&id| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities))
                    .collect();
                self.offer_ability(seat, source, MoveTo(cards.len() as u16), targets, 1, 1)?;
            }
            (MoveTo(n), [id]) => self.move_damage(source, *id, n * 10)?,
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }
}
