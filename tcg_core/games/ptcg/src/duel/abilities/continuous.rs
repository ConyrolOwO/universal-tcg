use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    fn attached_count(&self, owner: SeatId, id: EntityId, code: u16) -> Result<u16, DuelError> {
        self.attached(owner, id)
            .iter()
            .filter(|&&card| {
                self.provided_energy(owner, id, card)
                    .is_ok_and(|e| typed_energy(code).is_some_and(|kind| e.provides(kind)))
            })
            .map(|&card| self.energy_units(owner, id, card).map(u16::from))
            .sum()
    }
    pub(super) fn holder_of(&self, owner: SeatId, ability: Ability) -> bool {
        self.field_cards(owner)
            .any(|id| self.pokemon(id).is_ok_and(|p| p.ability == ability))
    }
    pub(in crate::duel) fn max_hp(&self, id: EntityId) -> Result<u16, DuelError> {
        let p = self.pokemon(id)?;
        let mut hp = p.hp + self.tool_hp_bonus(id)?;
        if let Some(owner) = SEATS
            .into_iter()
            .find(|&seat| self.field_cards(seat).any(|card| id == card))
        {
            hp += match p.ability {
                HpGrass(n) if self.attached_count(owner, id, 1)? >= 6 => n,
                HpMetal(n) if self.attached_count(owner, id, 8)? >= 3 => n,
                HpFighting(n) => self.attached_count(owner, id, 6)? * n,
                HpDark(n) if self.has_attached(owner, id, 7) => n,
                HpSpecial(n) if self.has_special_attached(owner, id) => n,
                PrizeHp(n) => {
                    n * 6u16
                        .saturating_sub(self.members(opponent(owner), ZoneKind::Prize).len() as u16)
                }
                _ => 0,
            };
            for card in self.field_cards(owner) {
                if let HpAura(n) = self.pokemon(card)?.ability {
                    hp += n;
                    break;
                }
            }
        }
        self.stadium_hp(id, hp)
    }
    pub(in crate::duel) fn heal_allowed(&self, id: EntityId) -> Result<bool, DuelError> {
        for owner in SEATS {
            let foe = opponent(owner);
            if self.pokemon(id)?.ability == GuardAbilities
                && self.field_cards(foe).any(|card| card == id)
            {
                continue;
            }
            if self.holder_of(owner, HealBlock(0))
                || (self.members(foe, ZoneKind::Active).contains(&id)
                    && self.holder_of(owner, HealBlock(1)))
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
    pub(in crate::duel) fn retained_poison(
        &self,
        seat: SeatId,
        id: EntityId,
    ) -> Result<bool, DuelError> {
        Ok(self.combat.conditions[entity_index(id)].flags & POISON != 0
            && self.holder_of(opponent(seat), KeepPoison))
    }
    pub(in crate::duel) fn wakes_up(
        &mut self,
        owner: SeatId,
        active: EntityId,
    ) -> Result<bool, DuelError> {
        let heads = self.flip(owner)?;
        if self.combat.conditions[entity_index(active)].deep_sleep {
            return Ok(self.flip(owner)? && heads);
        }
        match self.pokemon(active)?.ability {
            SleepHeal if !heads => self.restore_hp(active, u16::MAX)?,
            SleepTwice => return Ok(self.flip(owner)? && heads),
            _ => {}
        }
        Ok(heads)
    }
    pub(in crate::duel) fn prizes_for(
        &mut self,
        owner: SeatId,
        id: EntityId,
        zone: ZoneKind,
    ) -> Result<u8, DuelError> {
        let p = self.pokemon(id)?;
        let mut prizes = p.prizes;
        let ability = p.ability;
        let basic = p.evolves_from.is_none();
        if self.combat.by_damage[entity_index(id)] {
            if let PrizePartner(n) = ability
                && self.has_in_play(owner, "桃歹郎ex")
            {
                prizes = prizes.saturating_sub(n as u8);
            }
            if basic
                && let Ok(source) = self.active(opponent(owner))
                && let PrizeBasic(n) = self.pokemon(source)?.ability
            {
                prizes += n as u8;
            }
            prizes = self.tool_prizes(id, prizes)?;
        }
        if ability == PrizeVoid && self.flip(owner)? {
            return Ok(0);
        }
        if zone == ZoneKind::Active {
            if let PrizeGuard(n) = ability
                && self.flip(owner)?
            {
                prizes = prizes.saturating_sub(n as u8);
            }
            let foe = opponent(owner);
            if self.holder_of(foe, PrizeBonus(1)) && self.flip(foe)? {
                prizes += 1;
            }
        }
        Ok(prizes)
    }
    pub(super) fn on_damaged(
        &mut self,
        actor: SeatId,
        source: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let owner = opponent(actor);
        if self.combat.by_damage[entity_index(target)] {
            let holders = self
                .field_cards(owner)
                .filter(|&id| {
                    id != target && self.pokemon(id).is_ok_and(|p| p.ability == LightningRod)
                })
                .fold(0u128, |mask, id| mask | (1u128 << id.0));
            self.combat.conditions[entity_index(target)].lightning = holders;
        }
        self.combat.conditions[entity_index(target)].reaction = match self.pokemon(target)?.ability
        {
            AfterDamage(m @ (1 | 2)) if target == self.active(owner)? => m,
            AfterDamage(m @ (3 | 6)) if self.combat.by_damage[entity_index(target)] => m,
            AfterDamage(5)
                if target == self.active(owner)? && self.combat.by_damage[entity_index(target)] =>
            {
                5
            }
            _ if self.combat.by_damage[entity_index(target)]
                && self.pokemon(target)?.element == Element::Water
                && self.holder_of(owner, AfterDamage(4)) =>
            {
                4
            }
            _ => 0,
        };
        if let Destiny(mode) = self.pokemon(target)?.ability
            && self.combat.by_damage[entity_index(target)]
            && (mode == 0 || target == self.active(owner)?)
            && self.pokemon(source)?.ability != GuardAbilities
            && self.flip(owner)?
        {
            self.damage[entity_index(source)] = self.max_hp(source)?;
        }
        if let MetalCounter(n) = self.pokemon(target)?.ability {
            let count = self.attached_count(owner, target, 8)?;
            if count > 0 {
                self.hit(source, n * count)?;
            }
        }
        if target == self.active(owner)?
            && matches!(self.printed_name(target)?, "弱丁鱼" | "弱丁鱼ex")
        {
            for holder in self.field_cards(owner).collect::<Vec<_>>() {
                if let FishCounter(n) = self.pokemon(holder)?.ability {
                    self.hit(source, n)?;
                }
            }
        }
        self.tool_retaliation(actor, source, target)
    }
    pub(super) fn effective_weakness(
        &self,
        actor: SeatId,
        target: EntityId,
    ) -> Result<Option<(Element, u8)>, DuelError> {
        let p = self.pokemon(target)?;
        let mut weakness = p.weakness;
        let condition = self.combat.conditions[entity_index(target)];
        if condition.no_weakness == self.turn.number {
            return Ok(Option::None);
        }
        if let Some((through, element)) = condition.shift_weakness
            && through >= self.turn.number
        {
            weakness = Some((element, 2));
        }
        if self.holder_of(opponent(actor), NoWeakness) || self.tool_blocks_weakness(target)? {
            return Ok(Option::None);
        }
        if p.element == Element::Dragon && self.holder_of(actor, DragonWeakness) {
            weakness = Some((Element::Psychic, 2));
        }
        if let Some((_, factor)) = &mut weakness {
            if self.holder_of(actor, WeaknessAura(4)) {
                *factor = 4;
            } else if SEATS.into_iter().any(|seat| {
                self.holder_of(seat, WeaknessAura(3)) && self.has_in_play(seat, "电萤虫")
            }) {
                *factor = 3;
            }
        }
        Ok(weakness)
    }
}
