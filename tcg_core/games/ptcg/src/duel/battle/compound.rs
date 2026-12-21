//! Resolve printed compound effects around the ordinary attack damage step.
use super::*;
use crate::combat::{
    Distribution,
    Effect::{self, *},
};
use crate::printed::Element;

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn heads_count(&mut self, seat: SeatId, n: u16) -> Result<u16, DuelError> {
        let mut count = 0;
        for _ in 0..n {
            count += u16::from(self.flip(seat)?);
        }
        Ok(count)
    }
    pub(super) fn consecutive(&mut self, seat: SeatId) -> Result<u16, DuelError> {
        let mut n = 0u16;
        while self.flip(seat)? {
            n = n.checked_add(1).ok_or(DuelError::CounterExhausted)?;
        }
        Ok(n)
    }

    // None is attack failure. Some(0) still allows the printed base damage and secondary effects.
    pub(super) fn printed_bonus(
        &mut self,
        seat: SeatId,
        rule: Effect,
        x: u16,
    ) -> Result<Option<u16>, DuelError> {
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let a = entity_index(source);
        let d = entity_index(target);
        let bench = self.members(seat, ZoneKind::Bench);
        let hand = self.members(seat, ZoneKind::Hand).len();
        let failed = match rule {
            FailNew => self.evolution.just_evolved(source, self.turn.number),
            NewTrash => !self.evolution.just_evolved(source, self.turn.number),
            RequireStadium => self.stadium().is_none(),
            NeedConfusion => self.combat.conditions[a].flags & CONFUSION == 0,
            ThreeCards => hand != 3,
            LakeTrio => ["由克希", "亚克诺姆"].into_iter().any(|s| {
                !bench.iter().any(|&id| {
                    self.definition(id).ok().and_then(|id| self.pool.name(id)) == Some(s)
                })
            }),
            FullBench => bench.len() <= 4,
            NeedEx => self.pokemon(target)?.prizes < 2,
            FourOrThree => !matches!(self.members(other, ZoneKind::Prize).len(), 4 | 3),
            NeedPromotion => self.combat.promoted[a] != self.turn.number,
            FailWounded => self.damage[a] >= x * 10,
            NeedBurn => self.combat.conditions[d].flags & BURN == 0,
            NeedEqual => hand != self.members(other, ZoneKind::Hand).len(),
            NeedStadium => self.stadium().is_none(),
            _ => false,
        };
        if failed {
            return Ok(None);
        }
        if let Some(amount) = self.extra_bonus(seat, rule, x)? {
            return Ok(Some(amount));
        }
        let mult = match rule {
            MillHeavy | MillMisty | MillEnergy => {
                let top = match rule {
                    MillHeavy => 5,
                    MillMisty => 7,
                    _ => 3,
                };
                let n = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .take(top)
                    .filter(|&&id| match rule {
                        MillHeavy => self.pokemon(id).is_ok_and(|p| p.retreat == 4),
                        MillMisty => {
                            matches!(self.card_rule(id), Ok(CardRules::Pokemon(_)))
                                && self
                                    .definition(id)
                                    .ok()
                                    .and_then(|id| self.pool.name(id))
                                    .is_some_and(|s| s.starts_with("小霞的"))
                        }
                        _ => matches!(
                            self.card_rule(id),
                            Ok(CardRules::Energy(_) | CardRules::Special(_))
                        ),
                    })
                    .count();
                self.take_top(seat, top, ZoneKind::Discard)?;
                n as u16
            }
            FoeTails => {
                let n = self.members(other, ZoneKind::Bench).len() as u16;
                n - self.heads_count(other, n)?
            }
            RocketPower => (self.special_count(source, special::Special::Rocket) > 0) as u16,
            NewlyEvolved => self.evolution.just_evolved(source, self.turn.number) as u16,
            Balloons => self
                .in_play(seat)
                .iter()
                .filter(|&&id| self.balloon(id))
                .count() as u16,
            JointMill => {
                let mut count = 0;
                for s in [seat, other] {
                    if let Some(&id) = self.members(s, ZoneKind::Deck).first() {
                        count += u16::from(matches!(
                            self.card_rule(id)?,
                            CardRules::Energy(_) | CardRules::Special(_)
                        ));
                        self.take_top(s, 1, ZoneKind::Discard)?;
                    }
                }
                count
            }
            HeadsHeal | HeadsRest | HeadsOrHurt => u16::from(self.flip(seat)?),
            CountOrConfuse => self.consecutive(seat)?,
            HeadsStun | HeadsConfuse => self.heads_count(seat, 2)?,
            FourStun => self.heads_count(seat, 4)?,
            DoubleHeads => u16::from(self.heads_count(seat, 2)? == 2),
            Slash | SlashAlt => {
                let i = usize::from(self.heads_count(seat, 3)?);
                let table = if rule == Slash {
                    [0, 20, 60, 120]
                } else {
                    [0, 20, 50, 80]
                };
                return Ok(Some(table[i]));
            }
            DarkHeads => {
                let n = self
                    .in_play(seat)
                    .iter()
                    .filter(|&&id| {
                        self.pokemon(id)
                            .is_ok_and(|p| p.element == Element::Darkness)
                    })
                    .count() as u16;
                self.heads_count(seat, n)?
            }
            FireHeads | MetalHeads => {
                let n = self.typed_units(seat, source, if rule == FireHeads { 4 } else { 7 })?;
                self.heads_count(seat, n)?
            }
            PowerHeads | ActiveHeads => {
                let n = self.energy_total(seat, source)?
                    + if rule == ActiveHeads {
                        self.energy_total(other, target)?
                    } else {
                        0
                    };
                self.heads_count(seat, n)?
            }
            Scrap | Discharge => {
                let cards = self.of_type(seat, source, if rule == Scrap { 7 } else { 1 });
                self.discard_for_attack(seat, &cards)?;
                cards.len() as u16
            }
            _ => self
                .field_multiplier(rule, seat, source, target)?
                .unwrap_or(0),
        };
        Ok(Some(x.saturating_mul(mult)))
    }
    pub(super) fn of_type(&self, seat: SeatId, id: EntityId, ty: u16) -> Vec<EntityId> {
        self.attached(seat, id)
            .into_iter()
            .filter(|&c| self.attached_type(seat, id, c, ty))
            .collect()
    }

    // Effects causing a knockout do not count as damage (or trigger a damage reward).
    pub(super) fn instant_ko(&mut self, id: EntityId) -> Result<(), DuelError> {
        self.damage[entity_index(id)] = self.max_hp(id)?;
        Ok(())
    }

    pub(super) fn compound(
        &mut self,
        rule: Effect,
        x: u16,
        bonus: u16,
        attack_index: u16,
        blocked: bool,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let a = entity_index(source);
        let d = entity_index(target);
        let next = self.turn.number.saturating_add(1);
        let printed = Technique::Printed(rule, x);
        if rule == RequireStadium {
            self.discard_stadium()?;
        }
        if rule == MillAndDrop {
            if !self.members(other, ZoneKind::Hand).is_empty() {
                self.trainer_shuffle(
                    self.zones
                        .get(other, ZoneKind::Hand)
                        .ok_or(DuelError::InvalidWorld)?,
                )?;
                let id = self.members(other, ZoneKind::Hand)[0];
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Discard, &[id])?;
            }
            self.take_top(other, 1, ZoneKind::Discard)?;
        }
        let mut pick = None;
        let mut own_discard = 0;
        let mut switch = false;
        let mut spread = 0;
        if matches!(
            rule,
            DrainTarget
                | DrainBench
                | DrainEx
                | DrainThree
                | DrainStun
                | DrainShield
                | DrainToBench
                | DrainLock
                | DrainPrize
        ) || (rule == EvolutionDiscard && bonus > 0)
            || (rule == TailsDrain && !self.flip(seat)?)
        {
            self.discard_for_attack(seat, &self.attached(seat, source))?;
        }
        let ko = match rule {
            KoBasic => self.pokemon(target)?.stage == 0,
            KoSleeping => self.combat.conditions[d].flags & SLEEP != 0,
            KoWounded => self.damage[d] >= x * 10,
            KoSpecial => self
                .attached(other, target)
                .iter()
                .any(|&id| matches!(self.card_rule(id), Ok(CardRules::Special(_)))),
            DoubleKo => self.heads_count(seat, 2)? == 2,
            KoRecoil | BothKo => true,
            _ => false,
        };
        if ko && !blocked {
            self.instant_ko(target)?;
        }
        let status = match rule {
            EmptySting if bonus > 0 => POISON | PARALYSIS,
            RevengeStun if bonus > 0 => PARALYSIS,
            EarlyParalysis if self.turn.number == 2 => PARALYSIS,
            LastStun if self.members(seat, ZoneKind::Prize).len() == 1 => PARALYSIS,
            DragonStun if self.pokemon(target)?.element == Element::Dragon => PARALYSIS,
            DrainStun => PARALYSIS,
            ConfuseLock => CONFUSION,
            CountOrConfuse | HeadsConfuse if bonus == 0 => CONFUSION,
            HeadsStun if bonus > 0 => PARALYSIS,
            FourStun if bonus >= 2 * x => PARALYSIS,
            CoinStatus => {
                if self.flip(seat)? {
                    POISON | PARALYSIS
                } else {
                    CONFUSION
                }
            }
            SleepBoth | SleepBoost => SLEEP,
            PoisonBoth | PoisonLock => POISON,
            BurnTrap => BURN,
            ToxicSwitch => POISON | CONFUSION,
            LuckyPoison if self.flip(seat)? => POISON,
            _ => 0,
        };
        if status != 0 && !blocked {
            self.inflict_status(target, status)?;
            if rule == LuckyPoison && self.combat.conditions[d].flags & POISON != 0 {
                self.combat.conditions[d].poison_counters = x;
            }
        }
        match rule {
            KoRecoil => self.friendly_strike(seat, source, x)?,
            BothKo => self.instant_ko(source)?,
            HeadsOrHurt if bonus == 0 => self.friendly_strike(seat, source, x)?,
            HeadsHeal if bonus > 0 => self.restore_hp(source, x)?,
            HeadsRest if bonus == 0 => {
                self.combat.conditions[a].block_attack = next.saturating_add(1)
            }
            DoubleRecoil if self.heads_count(seat, 2)? == 0 => {
                self.friendly_strike(seat, source, x)?
            }
            TailsHurt if !self.flip(seat)? => self.friendly_strike(seat, source, x)?,
            LuckyHeal if self.flip(seat)? => self.restore_hp(source, x)?,
            LuckyTrap if self.flip(seat)? && !blocked => {
                self.combat.conditions[d].block_retreat = next
            }
            BurnTrap if !blocked => self.combat.conditions[d].block_retreat = next,
            LuckyDisable if self.flip(seat)? && !blocked => {
                self.combat.conditions[d].block_attack = next
            }
            DisableEvolved if !blocked && self.pokemon(target)?.stage > 0 => {
                self.combat.conditions[d].block_attack = next
            }
            DoubleFog if !blocked => self.combat.conditions[d].double_fog = next,
            PoisonBoth | SleepBoth | SleepBoost => {
                self.inflict_status(source, status)?;
                if rule == SleepBoost {
                    self.combat.conditions[a].boost = Some((next.saturating_add(1), x));
                }
            }
            ConfuseLock | DrainLock => self.combat.item_lock = next,
            LuckyLock if self.flip(seat)? => self.combat.item_lock = next,
            PoisonLock => {
                self.combat.conditions[a].block_move = Some((next.saturating_add(1), attack_index))
            }
            Repeat => {
                self.combat.conditions[a].repeat = Some((next.saturating_add(1), attack_index, x))
            }
            LastingLock => self.combat.conditions[a].lasting_lock = Some(attack_index),
            KoGuard if self.combat.by_damage[d] => self.combat.conditions[a].protected = next,
            DrainShield => self.combat.conditions[a].reduction = Some((next, x)),
            PrizesRecoil => self.friendly_strike(seat, source, 30)?,
            PrizesDiscard => own_discard = 1,
            LoseTails => own_discard = 3 - self.heads_count(seat, 3)?,
            HealBasics => {
                for id in self.in_play(seat) {
                    if self.pokemon(id)?.stage == 0 {
                        self.restore_hp(id, x)?;
                    }
                }
            }
            DrawBoth => {
                for owner in [seat, other] {
                    self.take_top(owner, x.into(), ZoneKind::Hand)?;
                }
            }
            DrawEqual => {
                let n = self
                    .members(other, ZoneKind::Hand)
                    .len()
                    .saturating_sub(self.members(seat, ZoneKind::Hand).len());
                self.take_top(seat, n, ZoneKind::Hand)?;
            }
            DrawBottom => {
                for _ in 0..x {
                    if let Some(&card) = self.members(seat, ZoneKind::Deck).last() {
                        self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &[card])?;
                    }
                }
            }
            MillHeads | MillPair | FamilyMill => {
                let (n, k) = match rule {
                    MillHeads => (3, x),
                    MillPair => (2, 1),
                    _ => (
                        self.in_play(seat)
                            .iter()
                            .filter(|&&id| {
                                self.definition(id).ok().and_then(|id| self.pool.name(id))
                                    == Some("一家鼠")
                            })
                            .count() as u16,
                        2,
                    ),
                };
                let amount = self.heads_count(seat, n)? * k;
                self.take_top(other, amount.into(), ZoneKind::Discard)?;
            }
            LuckyAttach => {
                let left = self.heads_count(seat, 3)?;
                return self.distribute(Distribution {
                    left,
                    from: ZoneKind::Discard,
                    energy: 1,
                    optional: true,
                    bench: true,
                    same: false,
                    host: None,
                    own: false,
                });
            }
            LuckyCharge => {
                let n = self.consecutive(seat)?;
                if n > 0 {
                    pick = Some(Technique::Charge(n, 1));
                }
            }
            LuckyRecover => {
                let n = self.heads_count(seat, 3)?;
                if n > 0 {
                    pick = Some(Technique::RecoverUpTo(n, 9));
                }
            }
            LuckyFind if self.flip(seat)? => pick = Some(Technique::Find(1, 9)),
            LuckyRemove => {
                let n = self.consecutive(seat)?;
                let options = self.attached(other, target);
                let n = n.min(options.len() as u16);
                if !blocked && n > 0 {
                    return self.choose_effect(seat, Technique::Remove(n, false), options, n, n);
                }
            }
            DrainToBench => pick = Some(Technique::HealBench(u16::MAX)),
            DrainPrize => self.combat.owed[index(seat)] += 1,
            ZapTarget | FireBench => {
                let cards = self.of_type(seat, source, if rule == ZapTarget { 1 } else { 4 });
                self.discard_for_attack(seat, &cards)?;
                pick = Some(printed);
            }
            LuckyTarget if self.flip(seat)? => pick = Some(printed),
            WoundedTargets | DrainTarget | DrainThree | DrainEx | DrainBench => {
                pick = Some(printed)
            }
            Flamigo
                if self.members(seat, ZoneKind::Bench).iter().any(|&id| {
                    self.definition(id).ok().and_then(|id| self.pool.name(id)) == Some("缠红鹤")
                }) =>
            {
                pick = Some(Technique::BenchGroup(x, 1))
            }
            ShortBench if self.members(seat, ZoneKind::Deck).len() <= 3 => {
                pick = Some(Technique::BenchGroup(x, 2))
            }
            SpreadRecoil => {
                spread = x;
                self.friendly_strike(seat, source, 130)?;
            }
            SpreadSwitch => {
                spread = x;
                switch = true;
            }
            ToxicSwitch | ElectricSwitch => switch = true,
            PrizeSpread => spread = x * (6 - self.members(other, ZoneKind::Prize).len() as u16),
            StadiumSpread if self.stadium().is_some() => spread = x,
            SpreadEx | NeutralEx => {
                for card in self.members(other, ZoneKind::Bench).to_vec() {
                    if self.pokemon(card)?.prizes >= 2 {
                        self.bench_strike(seat, card, x)?;
                    }
                }
            }
            WoundedSpread => {
                for owner in [other, seat] {
                    for id in self.members(owner, ZoneKind::Bench).to_vec() {
                        if self.damage[entity_index(id)] > 0 {
                            if owner == seat {
                                self.friendly_strike(seat, id, x)?;
                            } else {
                                self.bench_strike(seat, id, x)?;
                            }
                        }
                    }
                }
            }
            AllWounds | BenchWounds | AllCounters | BenchToHundred => {
                for id in self.in_play(other) {
                    if id == target && matches!(rule, BenchWounds | BenchToHundred) {
                        continue;
                    }
                    let current = self.damage[entity_index(id)];
                    let amount = match rule {
                        BenchToHundred => {
                            self.max_hp(id)?.saturating_sub(current).saturating_sub(100)
                        }
                        AllCounters => 10 * x,
                        _ if current > 0 => 10 * x,
                        _ => 0,
                    };
                    if amount > 0 && !self.guards_counters(source, id)? {
                        self.hit(id, amount)?;
                    }
                }
            }
            _ => {}
        }
        if spread > 0 {
            for id in self.members(other, ZoneKind::Bench).to_vec() {
                self.bench_strike(seat, id, spread)?;
            }
        }
        if matches!(rule, BreakStadium | StadiumSpread) {
            self.discard_stadium()?;
        }
        if switch {
            let mut options = self.members(seat, ZoneKind::Bench).to_vec();
            if rule == ElectricSwitch {
                options.retain(|&id| {
                    self.pokemon(id)
                        .is_ok_and(|p| p.element == Element::Lightning)
                });
            }
            if !options.is_empty() {
                return self.choose_effect(seat, Technique::Switch(false), options, 1, 1);
            }
        }
        if own_discard > 0 {
            let options = self.attached(seat, source);
            let count = own_discard.min(options.len() as u16);
            if count > 0 {
                return self.choose_effect(seat, Technique::Discard(count), options, count, count);
            }
        }
        if let Some(t) = pick
            && self.open_targets(t, blocked)?
        {
            return Ok(());
        }
        self.effect_steps(rule, x, blocked)
    }
}
