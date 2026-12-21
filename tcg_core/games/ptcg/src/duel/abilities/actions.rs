//! Main-phase special actions. Effects that move counters bypass healing and
//! damage prevention. Use the public journal for named once-per-turn effects.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn has_special_attached(&self, owner: SeatId, id: EntityId) -> bool {
        self.attached(owner, id)
            .into_iter()
            .any(|card| matches!(self.card_rule(card), Ok(CardRules::Special(_))))
    }
    pub(super) fn used_named(&self, seat: SeatId, name: &str) -> bool {
        self.events.iter().rev().take_while(|n|!matches!(n.event,DuelEvent::TurnStarted{..})).any(|n|matches!(n.event,DuelEvent::AbilityUsed{seat:s,ability,..}if s==seat && ability==name))
    }
    pub(super) fn turn_fire_bonus(&self, actor: SeatId) -> u16 {
        self.events.iter().rev().take_while(|n|!matches!(n.event,DuelEvent::TurnStarted{..})).filter(|n|matches!(n.event,DuelEvent::AbilityUsed{seat,ability:"爆热高歌",..}if seat==actor)).count() as u16 *60
    }
    fn lost_last_turn(&self, seat: SeatId) -> bool {
        let mut previous = false;
        for notice in self.events.iter().rev() {
            match notice.event {
                DuelEvent::PokemonCheckup { after } if !previous && after != seat => {
                    previous = true
                }
                DuelEvent::TurnStarted { .. } | DuelEvent::PokemonCheckup { .. } if previous => {
                    return false;
                }
                DuelEvent::PokemonKnockedOut { seat: s, .. } if previous && s == seat => {
                    return true;
                }
                _ => {}
            }
        }
        false
    }
    pub(super) fn action_options(
        &self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        add: &mut impl FnMut(EntityId),
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        let hand = self.members(seat, ZoneKind::Hand);
        let can_draw = !self.members(seat, ZoneKind::Deck).is_empty();
        let vulnerable = |id| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities);
        match rule {
            HurtDraw(_) if can_draw => add(source),
            HurtBoost(_) => add(source),
            FirstDraw(_)
                if self.turn.number <= 2 && !self.used_named(seat, "英武重抽") && can_draw =>
            {
                add(source)
            }
            FoeRedraw(_) if source == self.active(seat)? => add(source),
            Comeback(_)
                if can_draw && self.lost_last_turn(seat) && !self.used_named(seat, "化危为吉") =>
            {
                add(source)
            }
            Rebuild(n) if hand.len() >= n.into() && can_draw => add(source),
            DarkSwitch if !self.used_named(seat, "支配锁链") => {
                for &card in self.members(seat, ZoneKind::Bench) {
                    if self.pokemon(card)?.element == Element::Darkness
                        && self.printed_name(card)? != "桃歹郎ex"
                    {
                        add(card)
                    }
                }
            }
            SelfBomb(_) if !SEATS.into_iter().any(|s| self.holder_of(s, Damp)) => {
                for id in self.field_cards(other).filter(|&id| vulnerable(id)) {
                    add(id);
                }
            }
            PoisonField if self.stadium().is_some() && vulnerable(self.active(other)?) => {
                add(self.active(other)?)
            }
            Bouquet(_) if self.energy_in(seat, ZoneKind::Hand, 1).is_some() => {
                for &card in self.members(other, ZoneKind::Bench) {
                    if vulnerable(card) {
                        add(card)
                    }
                }
            }
            Therapy
                if self.combat.history.seal_special != self.turn.number
                    && hand
                        .iter()
                        .any(|&id| self.printed_name(id).ok() == Some("治疗能量")) =>
            {
                self.field_cards(seat)
                    .filter(|&id| self.hand_energy_allowed(id))
                    .for_each(add)
            }
            FireBoost(_) if self.energy_in(seat, ZoneKind::Hand, 2).is_some() => add(source),
            MoveWound(_) | MoveDamage(_) | MoveRocket => {
                for id in self
                    .field_cards(seat)
                    .filter(|&id| self.damage[entity_index(id)] >= 10)
                {
                    match rule {
                        MoveWound(_) if source != id => add(id),
                        MoveDamage(_)
                            if self.has_attached(seat, source, 7)
                                && self.field_cards(other).any(vulnerable) =>
                        {
                            add(id)
                        }
                        MoveRocket
                            if self.printed_name(id)?.starts_with("火箭队的")
                                && self.field_cards(seat).count() >= 2 =>
                        {
                            add(id)
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
    pub(super) fn resolve_action(
        &mut self,
        seat: SeatId,
        source: EntityId,
        target: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match rule {
            HurtDraw(amount) => {
                self.hit(source, amount)?;
                self.take_top(seat, 1, ZoneKind::Hand)?;
            }
            HurtBoost(_) => self.hit(source, 50)?,
            FirstDraw(n) => {
                let hand = self.members(seat, ZoneKind::Hand).to_vec();
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &hand)?;
                self.take_top(seat, n.into(), ZoneKind::Hand)?;
            }
            FoeRedraw(n) => {
                let hand = self.members(other, ZoneKind::Hand).to_vec();
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Deck, &hand)?;
                self.trainer_shuffle(self.zones.get(other, ZoneKind::Deck).unwrap())?;
                self.take_top(other, n.into(), ZoneKind::Hand)?;
            }
            Comeback(n) => self.take_top(seat, n.into(), ZoneKind::Hand)?,
            Rebuild(n) => self.offer_ability(
                seat,
                source,
                rule,
                self.members(seat, ZoneKind::Hand).to_vec(),
                n,
                n,
            )?,
            DarkSwitch => {
                self.ability_switch(seat, target)?;
                self.inflict_status(target, POISON)?;
            }
            SelfBomb(n) => {
                self.hit(target, n)?;
                self.damage[entity_index(source)] = self.max_hp(source)?;
            }
            PoisonField => self.inflict_status(target, POISON)?,
            Bouquet(_) | FireBoost(_) => {
                let card = self
                    .energy_in(
                        seat,
                        ZoneKind::Hand,
                        if matches!(rule, Bouquet(_)) { 1 } else { 2 },
                    )
                    .ok_or(DuelError::InvalidChoice)?;
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[card])?;
                if let Bouquet(n) = rule {
                    self.hit(target, n)?;
                }
            }
            Therapy => {
                let card = self
                    .members(seat, ZoneKind::Hand)
                    .iter()
                    .copied()
                    .find(|&id| self.printed_name(id).ok() == Some("治疗能量"))
                    .ok_or(DuelError::InvalidChoice)?;
                self.attach_energy(seat, ZoneKind::Hand, card, target)?;
            }
            MoveWound(n) => self.move_damage(target, source, n)?,
            MoveRocket => {
                let recipients = self.field_cards(seat).filter(|&id| id != target).collect();
                self.offer_ability(seat, target, MoveTo(1), recipients, 1, 1)?;
            }
            MoveDamage(n) => {
                let max = n.min(self.damage[entity_index(target)] / 10);
                self.offer_ability(seat, target, rule, vec![target; max.into()], 1, max)?;
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }
    pub(super) fn move_damage(
        &mut self,
        from: EntityId,
        to: EntityId,
        n: u16,
    ) -> Result<(), DuelError> {
        let before = self.damage[entity_index(from)];
        self.damage[entity_index(from)] = before.checked_sub(n).ok_or(DuelError::InvalidChoice)?;
        self.hit(to, n)
    }
}
