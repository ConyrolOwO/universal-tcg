//! Shared attack damage pipeline for direct attacks, chosen targets and spread.
//! Effects that place counters (including Checkup) use hit() directly.
use super::{Ability::*, *};
use crate::combat::Technique;

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn guard_effects(
        &self,
        source: EntityId,
        target: EntityId,
    ) -> Result<bool, DuelError> {
        let ability = self.pokemon(target)?.ability;
        let owner = opponent(self.turn.actor);
        if self.holder_of(owner, ChargedGuard) && !self.attached(owner, target).is_empty()
            || self.holder_of(owner, RocketGuard)
                && self.pokemon(target)?.stage == 0
                && self.printed_name(target)?.starts_with("火箭队的")
        {
            return Ok(true);
        }
        Ok(
            self.combat.conditions[entity_index(target)].protected == self.turn.number
                || self.combat.conditions[entity_index(target)].effects == self.turn.number
                || self.special_count(target, super::super::special::Special::Mist) > 0
                || ability == GuardEffects
                || (ability == WardSpecial && self.has_special_attached(self.turn.actor, source))
                || (ability == GuardTera && self.pokemon(source)?.tera),
        )
    }

    fn boost(&self, actor: SeatId, source: EntityId, target: EntityId) -> Result<u16, DuelError> {
        let attacker = self.pokemon(source)?;
        let defender = self.pokemon(target)?;
        let name = self.printed_name(source)?;
        let mut extra = match attacker.ability {
            HpDark(n) if self.has_attached(actor, source, 7) => n,
            HurtBoost(n) if self.ability_turn[entity_index(source)] == self.turn.number => n,
            BoostWounds(x, n) if self.damage[entity_index(source)] >= 10 * n => x,
            BoostVsSkilled(x) if defender.ability != None => x,
            _ => 0,
        };
        if let Some((end, n)) = self.combat.conditions[entity_index(source)].boost
            && end == self.turn.number
        {
            extra = extra.saturating_add(n);
        }
        if let Some((turn, n)) = self.turn.trainer.bonus
            && turn == self.turn.number
            && defender.prizes > 1
        {
            extra = extra.saturating_add(n);
        }
        let mut hop = false;
        for holder in self.field_cards(actor) {
            let Boost(amount, mode) = self.pokemon(holder)?.ability else {
                continue;
            };
            let applies = match mode {
                0 => true,
                1 => attacker.evolves_from.is_none(),
                2 => defender.evolves_from.is_some(),
                3 => matches!(attacker.element, Element::Grass | Element::Fire),
                4 => {
                    self.matches_element(source, Element::Fire)? && attacker.evolves_from.is_some()
                }
                5 => name.starts_with("竹兰的"),
                6 => name.starts_with("赫普的") && !std::mem::replace(&mut hop, true),
                7 => source != holder && name == "嘎啦嘎啦",
                8 => attacker.future && name != "铁头壳ex",
                _ => false,
            };
            if applies {
                extra = extra.saturating_add(amount);
            }
        }
        Ok(extra
            .saturating_add(self.turn_fire_bonus(actor))
            .saturating_add(self.stadium_bonus(source)?)
            .saturating_add(self.tool_bonus(actor, source, target)?))
    }

    fn weaken(&self, actor: SeatId, source: EntityId, mut damage: u16) -> Result<u16, DuelError> {
        if let Debuff(x) = self.pokemon(self.active(opponent(actor))?)?.ability {
            damage = damage.saturating_sub(x);
        }
        if let Some((end, amount)) = self.combat.conditions[entity_index(source)].weakened
            && end == self.turn.number
        {
            damage = damage.saturating_sub(amount);
        }
        Ok(damage)
    }

    pub(in crate::duel) fn active_strike(
        &mut self,
        actor: SeatId,
        source: EntityId,
        target: EntityId,
        mut attack: Attack<'_>,
    ) -> Result<u16, DuelError> {
        if attack.damage == 0 {
            return Ok(0);
        }
        let pierce = matches!(attack.technique, Technique::Pierce | Technique::Shred)
            || self.pokemon(source)?.ability == Piercing;
        let turn = self.turn.number;
        let guard = self.combat.conditions[entity_index(target)];
        let attacker = self.pokemon(source)?;
        let defender = self.pokemon(target)?;
        attack.damage = self.weaken(
            actor,
            source,
            attack
                .damage
                .saturating_add(self.boost(actor, source, target)?),
        )?;
        let mut weakness = self.effective_weakness(actor, target)?;
        let mut adjusted;
        let defender = if matches!(attacker.ability, Dual(_)) {
            if let Some((kind, _)) = &mut weakness
                && self.matches_element(source, *kind)?
            {
                *kind = attacker.element;
            }
            adjusted = defender.clone();
            if let Some((kind, _)) = &mut adjusted.resistance
                && self.matches_element(source, *kind)?
            {
                *kind = attacker.element;
            }
            &adjusted
        } else {
            defender
        };
        let mut damage = attacker
            .damage_against(defender, attack, weakness)
            .ok_or(DuelError::CounterExhausted)?;
        if !pierce {
            if let Some((end, n)) = guard.vulnerable
                && end == turn
                && damage > 0
            {
                damage = damage.saturating_add(n);
            }
            if guard.protected == turn
                || (guard.guard_basic == turn && attacker.evolves_from.is_none())
            {
                damage = 0;
            }
            if let Some((end, n)) = guard.reduction
                && end == turn
            {
                damage = damage.saturating_sub(n);
            }
            damage = self.defend(actor, source, target, damage)?;
            if guard.ancient_guard == turn && self.tagged(source, "ancient") {
                damage = 0;
            }
            if let Some((until, rule, x)) = guard.defense
                && until == turn
            {
                use crate::combat::Effect::*;
                match rule {
                    Threshold if damage <= x => damage = 0,
                    GuardAbility
                        if attacker.ability_name.is_some()
                            && self.printed_name(source)? != "花椰猿" =>
                    {
                        damage = 0
                    }
                    GuardColor if attacker.stage == 0 && attacker.element != Element::Colorless => {
                        damage = 0
                    }
                    ResistEvolution if attacker.stage > 0 => damage = damage.saturating_sub(x),
                    _ => {}
                }
            }
        }
        let ability = defender.ability;
        if !pierce {
            damage = self.consume_defensive_tool(source, target, damage)?;
        }
        let hp = self.max_hp(target)?;
        let amount = self.record_strike(opponent(actor), target, damage, pierce)?;
        if amount > 0 {
            if guard.mirror == turn {
                self.hit(source, amount)?;
            }
            if let Some((end, n)) = guard.counter
                && end == turn
            {
                self.hit(source, n.saturating_mul(10))?;
            }
            let spikes = self.special_count(target, super::super::special::Special::Spiky);
            if spikes > 0 {
                self.hit(source, 20 * spikes)?;
            }
            match ability {
                Retaliate(n, mode) if mode == 0 || self.damage[entity_index(target)] >= hp => {
                    self.hit(source, n)?
                }
                RetaliateStatus(flags) => self.inflict_status(source, flags)?,
                ToolCounter(n) if self.tools[entity_index(target)].is_some() => {
                    self.hit(source, n)?
                }
                FamilyCounter(n) => {
                    let count = self
                        .field_cards(opponent(actor))
                        .filter(|&id| {
                            matches!(self.printed_name(id), Ok("一对鼠" | "一家鼠" | "一家鼠ex"))
                        })
                        .count();
                    if count != 0 {
                        self.hit(source, n * count as u16)?;
                    }
                }
                _ => {}
            }
            self.on_damaged(actor, source, target)?;
        }
        Ok(amount)
    }

    pub(in crate::duel) fn bench_strike(
        &mut self,
        actor: SeatId,
        target: EntityId,
        damage: u16,
    ) -> Result<(), DuelError> {
        let source = self.active(actor)?;
        let owner = opponent(actor);
        let defender = self.pokemon(target)?;
        if defender.tera
            || defender.ability == BenchGuard
            || self.combat.conditions[entity_index(target)].protected == self.turn.number
        {
            return Ok(());
        }
        for holder in self.field_cards(owner) {
            match self.pokemon(holder)?.ability {
                BenchAura(0) => return Ok(()),
                BenchAura(1) if holder == self.active(owner)? => return Ok(()),
                BenchAura(2) if defender.prizes == 1 => return Ok(()),
                _ => {}
            }
        }
        let damage = self.weaken(actor, source, damage)?;
        let damage = self.defend(actor, source, target, damage)?;
        let damage = self.consume_defensive_tool(source, target, damage)?;
        if self.record_strike(owner, target, damage, false)? > 0 {
            self.on_damaged(actor, source, target)?;
        }
        Ok(())
    }

    pub(in crate::duel) fn piercing_strike(
        &mut self,
        actor: SeatId,
        target: EntityId,
        amount: u16,
    ) -> Result<(), DuelError> {
        let source = self.active(actor)?;
        let amount = self.weaken(actor, source, amount)?;
        if self.record_strike(opponent(actor), target, amount, true)? > 0 {
            self.on_damaged(actor, source, target)?;
        }
        Ok(())
    }
    pub(in crate::duel) fn friendly_strike(
        &mut self,
        actor: SeatId,
        target: EntityId,
        damage: u16,
    ) -> Result<(), DuelError> {
        if target != self.active(actor)? && self.pokemon(target)?.tera {
            return Ok(());
        }
        self.record_strike(actor, target, damage, false)?;
        Ok(())
    }

    fn defend(
        &self,
        actor: SeatId,
        source: EntityId,
        target: EntityId,
        mut damage: u16,
    ) -> Result<u16, DuelError> {
        let owner = opponent(actor);
        let attacker = self.pokemon(source)?;
        let defender = self.pokemon(target)?;
        let guarded = match defender.ability {
            WardSpecial => self.has_special_attached(actor, source),
            GuardEx => attacker.prizes > 1,
            GuardBasicEx => attacker.prizes > 1 && attacker.evolves_from.is_none(),
            GuardSkilled => attacker.ability != None,
            GuardTera => attacker.tera,
            GuardEqual => self.energy_total(actor, source)? == self.energy_total(owner, target)?,
            GuardFire => self.matches_element(source, Element::Fire)?,
            GuardLightning => attacker.element == Element::Lightning,
            _ => false,
        };
        if guarded || self.neutral_protects(source, target)? {
            return Ok(0);
        }
        let mut steven = false;
        if self.turn.trainer.guard == self.turn.number {
            damage = damage.saturating_sub(30);
        }
        damage = damage.saturating_sub(self.stadium_reduction(target)?);
        damage = damage.saturating_sub(self.tool_reduction(owner, target)?);
        let mut buffalo = false;
        for holder in self.field_cards(owner) {
            let reduction = match self.pokemon(holder)?.ability {
                ReduceAura(n, 0) => n,
                ReduceAura(n, 3)
                    if !buffalo
                        && defender.element == Element::Colorless
                        && defender.evolves_from.is_none()
                        && self.field_cards(owner).any(|id| {
                            id != holder && self.printed_name(id).ok() == Some("爆炸头水牛")
                        }) =>
                {
                    buffalo = true;
                    n
                }
                ReduceAura(n, 1) if self.has_attached(owner, target, 8) => n,
                ReduceAura(n, 2)
                    if !steven
                        && holder != self.active(owner)?
                        && self.printed_name(target)?.starts_with("大吾的") =>
                {
                    steven = true;
                    n
                }
                _ => 0,
            };
            damage = damage.saturating_sub(reduction);
        }
        Ok(match defender.ability {
            GuardLarge(n) if damage >= n => 0,
            ReduceFull(n) if self.damage[entity_index(target)] == 0 => damage.saturating_sub(n),
            _ => damage,
        })
    }

    // Also applies when a Pokémon's own attack damages itself or its Bench.
    fn record_strike(
        &mut self,
        owner: SeatId,
        target: EntityId,
        mut damage: u16,
        pierce: bool,
    ) -> Result<u16, DuelError> {
        let old = self.damage[entity_index(target)];
        let p = self.pokemon(target)?;
        let hp = self.max_hp(target)?;
        let ability = p.ability;
        if !pierce && damage != 0 {
            damage = match ability {
                Reduce(n) => damage.saturating_sub(n),
                ReduceEnergy(n) if !self.attached(owner, target).is_empty() => {
                    damage.saturating_sub(n)
                }
                Dodge(mode)
                    if (mode == 0
                        || (mode == 1 && self.has_attached(owner, target, 7))
                        || (mode == 2
                            && self.combat.conditions[entity_index(target)].flags
                                & crate::combat::CONFUSION
                                != 0))
                        && self.flip(owner)? =>
                {
                    0
                }
                _ => damage,
            };
            if damage >= hp.saturating_sub(old)
                && ((ability == Sturdy && old == 0) || (ability == Endure && self.flip(owner)?))
            {
                damage = hp.saturating_sub(10).saturating_sub(old);
            }
        }
        if owner != self.turn.actor
            && !pierce
            && self.tagged(target, "future")
            && self.active(owner).is_ok_and(|id| {
                self.combat.conditions[entity_index(id)].future_guard == self.turn.number
            })
            && self
                .active(self.turn.actor)
                .is_ok_and(|id| self.pokemon(id).is_ok_and(|p| p.prizes >= 2))
        {
            damage = 0;
        }
        self.hit(target, damage)?;
        if owner != self.turn.actor && damage > 0 {
            self.combat.history.last_hit[index(owner)] = Some((self.turn.number, target, damage));
        }
        if owner != self.turn.actor && damage > 0 && old < hp && old.saturating_add(damage) >= hp {
            self.combat.by_damage[entity_index(target)] = true;
        }
        Ok(damage)
    }

    pub(in crate::duel) fn checkup_counters(
        &self,
        owner: SeatId,
        flag: u16,
    ) -> Result<u16, DuelError> {
        let foe = opponent(owner);
        let mut damage = if flag == POISON {
            10 * self.combat.conditions[entity_index(self.active(owner)?)]
                .poison_counters
                .max(1)
        } else {
            20
        };
        if flag == POISON
            && self.affecting_stadium(self.active(owner)?)
                == Some(super::super::stadium::Stadium::Jungle)
            && self.pokemon(self.active(owner)?)?.element != Element::Darkness
        {
            damage += 20;
        }
        for holder in self.field_cards(foe) {
            damage += match self.pokemon(holder)?.ability {
                PoisonBonus(n) if flag == POISON && holder == self.active(foe)? => n,
                BurnBonus(n) if flag == BURN => n,
                _ => 0,
            }
        }
        Ok(damage)
    }

    pub(in crate::duel) fn ability_checkup(&mut self, seat: SeatId) -> Result<(), DuelError> {
        for owner in [seat, opponent(seat)] {
            let foe = opponent(owner);
            for holder in self.field_cards(owner).collect::<Vec<_>>() {
                match self.pokemon(holder)?.ability {
                    CheckupHeal(n) => self.heal_team(owner, n)?,
                    CheckupDamage(n, 0)
                        if holder == self.active(owner)?
                            && self.pokemon(self.active(foe)?)?.ability != GuardAbilities =>
                    {
                        self.hit(self.active(foe)?, n)?
                    }
                    CheckupDamage(n, 1) if holder == self.active(owner)? => {
                        for target in self.field_cards(foe).collect::<Vec<_>>() {
                            if self.pokemon(target)?.evolves_from.is_none()
                                && self.pokemon(target)?.ability != GuardAbilities
                            {
                                self.hit(target, n)?;
                            }
                        }
                    }
                    CheckupDamage(n, 2) => {
                        for target in self
                            .field_cards(owner)
                            .chain(self.field_cards(foe))
                            .collect::<Vec<_>>()
                        {
                            if self.pokemon(target)?.ability != None
                                && self.printed_name(target)? != "雪妖女"
                                && (self.pokemon(target)?.ability != GuardAbilities
                                    || self.field_cards(owner).any(|id| id == target))
                            {
                                self.hit(target, n)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}
