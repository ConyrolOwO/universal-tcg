//! Damage, attack choices, Checkup, and simultaneous knockouts.
mod branch;
mod compound;
mod costs;
pub(crate) mod counters;
mod deck_choices;
mod distribution;
pub(crate) mod energy;
mod field;
mod history;
mod modes;
mod selection;
mod stacks;
use super::*;
use crate::{
    RandomAction,
    combat::{BURN, CONFUSION, Condition, PARALYSIS, POISON, SLEEP, Technique},
};
use std::num::NonZeroU16;

#[derive(Clone, Copy)]
pub(super) struct Combat {
    pub history: history::History,
    pub conditions: [Condition; CARDS],
    pub item_lock: u16,
    pub promoted: [u16; CARDS],
    pub healed: [u16; CARDS],
    pub by_damage: [bool; CARDS],
    pub tool_used: [bool; CARDS],
    pub fan_source: Option<EntityId>,
    revenge: [u16; 2],
    legacy_used: [bool; 2],
    tails: u16,
    pub(super) owed: [u8; 2],
    pub(super) after_checkup: bool,
    pub(super) resume_main: bool,
    self_first: bool,
}
impl Default for Combat {
    fn default() -> Self {
        Self {
            conditions: [Condition::default(); CARDS],
            history: history::History::default(),
            item_lock: 0,
            promoted: [0; CARDS],
            healed: [0; CARDS],
            by_damage: [false; CARDS],
            tool_used: [false; CARDS],
            fan_source: None,
            revenge: [0; 2],
            legacy_used: [false; 2],
            tails: 0,
            owed: [0; 2],
            after_checkup: false,
            resume_main: false,
            self_first: false,
        }
    }
}
impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn flip(&mut self, seat: SeatId) -> Result<bool, DuelError> {
        let value = self
            .random
            .choose(RandomAction::CoinFlip, NonZeroU16::new(2).unwrap())?;
        if value > 1 {
            return Err(DuelError::InvalidWorld);
        }
        let heads = value == 0
            && !(self.combat.tails == self.turn.number
                && seat == self.turn.actor
                && !matches!(self.turn.phase, Phase::Checkup));
        self.emit(DuelEvent::Flip { seat, heads });
        Ok(heads)
    }

    pub(in crate::duel) fn hit(&mut self, target: EntityId, amount: u16) -> Result<(), DuelError> {
        self.damage[entity_index(target)] =
            self.damage[entity_index(target)].saturating_add(amount);
        self.emit(DuelEvent::DamageDealt {
            target: self.definition(target)?,
            damage: amount,
        });
        Ok(())
    }

    pub(super) fn attack(
        &mut self,
        seat: SeatId,
        attacker: EntityId,
        attack_index: u16,
    ) -> Result<(), DuelError> {
        use Technique::*;
        let other = opponent(seat);
        let defender = self.active(other)?;
        let mut attack = if attack_index >= u16::MAX - 3 {
            self.machine_attack(seat, attacker, attack_index)?
                .ok_or(DuelError::InvalidChoice)?
        } else {
            self.read_attack(attacker, attack_index)?
        };
        use crate::combat::Effect;
        let mut rule = attack.technique;
        let a = entity_index(attacker);
        let d = entity_index(defender);
        let turn = self.turn.number;
        self.emit(DuelEvent::AttackDeclared {
            seat,
            card: self.definition(attacker)?,
            attack: attack.name,
        });
        let copied = self.combat.history.donor.is_some();
        if (256..u16::MAX - 3).contains(&attack_index) {
            self.combat.history.donor = Some(EntityId((attack_index >> 8) - 1));
        }
        if !copied && self.combat.conditions[a].flags & CONFUSION != 0 && !self.flip(seat)? {
            self.hit(attacker, self.combat.conditions[a].confusion_hit.max(30))?;
            return self.knockouts(false);
        }
        if !copied && self.combat.conditions[a].fog == turn && !self.flip(seat)? {
            return self.knockouts(false);
        }
        if !copied && self.combat.conditions[a].double_fog == turn {
            let first = self.flip(seat)?;
            if !self.flip(seat)? || !first {
                return self.knockouts(false);
            }
        }
        if let Some((until, which, amount)) = self.combat.conditions[a].repeat
            && which == attack_index
            && until == turn
        {
            attack.damage = attack.damage.saturating_add(amount);
        }
        match rule {
            Printed(Effect::RevealPrize, _) => return self.select_mode(Effect::RevealPrize, false),
            Printed(Effect::EarlyCall, n) => rule = Call(n),
            Printed(Effect::EarlyEvolution, _) => rule = Evolve,
            Printed(Effect::LuckyBlind, _) if self.flip(seat)? => rule = BlindDiscard(1),
            Printed(Effect::SpreadRecoil | Effect::SpreadSwitch, n) => attack.damage = n,
            Printed(Effect::SpreadEx | Effect::NeutralEx, n)
                if self.pokemon(defender)?.prizes >= 2 =>
            {
                attack.damage = n
            }
            _ => {}
        }
        if attack_index >= u16::MAX - 3 && attack.damage == 0 {
            return self.launch_machine(seat, attacker, attack_index);
        }
        let blocked = self.guard_effects(attacker, defender)?;
        if let CounterPlay(play) = rule {
            return self.begin_counter_play(play);
        }
        if rule == StripTool && !blocked {
            self.discard_tool(other, defender)?;
        }
        if self.combat.conditions[a].fang == turn && attack.name == "终结门牙" {
            attack.damage = 240;
        }
        if let Printed(effect, x) = rule {
            if self.cost_options(seat, effect, x)? {
                return Ok(());
            }
            match effect {
                Effect::BlindRun => rule = BlindDiscard(self.consecutive(seat)?),
                Effect::BlindCoins => rule = BlindDiscard(self.heads_count(seat, 3)?),
                Effect::StripStun if !blocked && self.tools[d].is_some() => {
                    self.discard_tool(other, defender)?;
                    self.inflict_status(defender, PARALYSIS)?;
                }
                Effect::StripExtras if !blocked => {
                    self.discard_tool(other, defender)?;
                    self.strip_special(other, defender)?;
                }
                Effect::RequireTool => {
                    if self.tools[a].is_none() {
                        return self.knockouts(false);
                    }
                    self.discard_tool(seat, attacker)?;
                }
                Effect::AllHurtSpread if self.damage[d] > 0 => attack.damage = x,
                _ => {}
            }
        }
        let bonus = match rule {
            Printed(effect, x) => match self.printed_bonus(seat, effect, x)? {
                Some(n) => n,
                None => return self.knockouts(false),
            },
            Revenge(x) if self.combat.revenge[index(seat)] == turn => x,
            VsStage(x, n) if u16::from(self.pokemon(defender)?.stage) == n => x,
            StatusCount(x) => x.saturating_mul(self.combat.conditions[d].flags.count_ones() as u16),
            TrashPsychic(x) => x.saturating_mul(
                self.members(seat, ZoneKind::Discard)
                    .iter()
                    .filter(|&&id| {
                        self.pokemon(id)
                            .is_ok_and(|p| p.element == crate::printed::Element::Psychic)
                    })
                    .count() as u16,
            ),
            RocketSupport(x) => x.saturating_mul(
                self.members(seat, ZoneKind::Discard)
                    .iter()
                    .filter(|&&id| {
                        matches!(self.card_rule(id), Ok(CardRules::Supporter))
                            && self
                                .definition(id)
                                .ok()
                                .and_then(|id| self.pool.name(id))
                                .is_some_and(|s| s.contains("火箭队"))
                    })
                    .count() as u16,
            ),
            FailFresh if self.damage[d] == 0 => return self.knockouts(false),
            RiskGuard if !self.flip(seat)? => return self.knockouts(false),
            VsType(x, n)
                if {
                    let e = self.pokemon(defender)?.element;
                    e.energy_index()
                        .unwrap_or(if e == crate::printed::Element::Colorless {
                            8
                        } else {
                            9
                        })
                        == usize::from(n)
                } =>
            {
                x
            }
            HasTool(x) if self.tools[a].is_some() => x,
            CountTools(x) => x.saturating_mul(
                self.in_play(seat)
                    .iter()
                    .filter(|&&id| self.tools[entity_index(id)].is_some())
                    .count() as u16,
            ),
            EqualHand(x)
                if self.members(seat, ZoneKind::Hand).len()
                    == self.members(other, ZoneKind::Hand).len() =>
            {
                x
            }
            VsStatus(x) if self.combat.conditions[d].flags != 0 => x,
            HasSpecial(x)
                if self
                    .attached(seat, attacker)
                    .iter()
                    .any(|&id| matches!(self.card_rule(id), Ok(CardRules::Special(_)))) =>
            {
                x
            }
            AfterSupport(x) if self.turn.supported => x,
            CountHand(x) => x.saturating_mul(self.members(seat, ZoneKind::Hand).len() as u16),
            Wings(x) => x.saturating_mul(
                self.members(seat, ZoneKind::Discard)
                    .iter()
                    .filter(|&&card| {
                        self.pokemon(card)
                            .is_ok_and(|p| p.attacks.iter().any(|other| other.name == "团结之翼"))
                    })
                    .count() as u16,
            ),
            Taken(x) => x.saturating_mul(6 - self.members(seat, ZoneKind::Prize).len() as u16),
            TheirTaken(x) => {
                x.saturating_mul(6 - self.members(other, ZoneKind::Prize).len() as u16)
            }
            TrashedEnergy(x) => x.saturating_mul(
                self.members(seat, ZoneKind::Discard)
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            self.card_rule(id),
                            Ok(CardRules::Special(_) | CardRules::Energy(_))
                        )
                    })
                    .count() as u16,
            ),
            SmallHand(x, n) if self.members(other, ZoneKind::Hand).len() <= n.into() => x,
            HasType(x, ty)
                if self
                    .attached(seat, attacker)
                    .into_iter()
                    .any(|card| self.attached_type(seat, attacker, card, ty)) =>
            {
                x
            }
            BonusHeads(x) if self.flip(seat)? => x,
            FailTails if !self.flip(seat)? => return self.knockouts(false),
            Heads(x, n) => {
                let mut count = 0;
                for _ in 0..n {
                    count += u16::from(self.flip(seat)?)
                }
                x.saturating_mul(count)
            }
            UntilTails(x) => {
                let mut total = 0u16;
                while self.flip(seat)? {
                    total = total.checked_add(x).ok_or(DuelError::CounterExhausted)?;
                }
                total
            }
            OwnDamage(x) => x.saturating_mul(self.damage[a] / 10),
            TheirDamage(x) => x.saturating_mul(self.damage[d] / 10),
            Wounded(x) if self.damage[a] > 0 => x,
            DamagedTarget(x) if self.damage[d] > 0 => x,
            OwnBench(x) => x.saturating_mul(self.members(seat, ZoneKind::Bench).len() as u16),
            TheirBench(x) => x.saturating_mul(self.members(other, ZoneKind::Bench).len() as u16),
            TheirEnergy(x) => x.saturating_mul(self.energy_total(other, defender)?),
            OwnEnergy(x) => x.saturating_mul(self.energy_total(seat, attacker)?),
            VsEx(x) if self.pokemon(defender)?.prizes >= 2 => x,
            VsEvolution(x) if self.pokemon(defender)?.evolves_from.is_some() => x,
            VsBasic(x) if self.pokemon(defender)?.evolves_from.is_none() => x,
            VsPoison(x) if self.combat.conditions[d].flags & POISON != 0 => x,
            Behind(x)
                if self.members(seat, ZoneKind::Prize).len()
                    > self.members(other, ZoneKind::Prize).len() =>
            {
                x
            }
            BenchWounded(x)
                if self
                    .members(seat, ZoneKind::Bench)
                    .iter()
                    .any(|&id| self.damage[entity_index(id)] != 0) =>
            {
                x
            }
            OwnField(x) => x.saturating_mul(1 + self.members(seat, ZoneKind::Bench).len() as u16),
            BothBench(x) => x.saturating_mul(
                (self.members(seat, ZoneKind::Bench).len()
                    + self.members(other, ZoneKind::Bench).len()) as u16,
            ),
            Retreat(x) => x.saturating_mul(self.retreat_cost(other, defender)?.into()),
            FieldEnergy(x) => {
                x.saturating_mul(self.in_play(other).iter().try_fold(0u16, |total, &card| {
                    self.energy_total(other, card).map(|n| total + n)
                })?)
            }
            FieldDamage(x) => x.saturating_mul(
                self.in_play(other)
                    .iter()
                    .map(|&card| self.damage[entity_index(card)] / 10)
                    .sum(),
            ),
            Chorus(x) => x.saturating_mul(
                self.in_play(seat)
                    .iter()
                    .filter(|&&card| {
                        self.pokemon(card)
                            .is_ok_and(|p| p.attacks.iter().any(|other| other.name == attack.name))
                    })
                    .count() as u16,
            ),
            EnergyType(x, ty) => x.saturating_mul(self.typed_units(seat, attacker, ty)?),
            Peek | PeekTrainers(_) => {
                let hand = self.members(other, ZoneKind::Hand);
                let trainers = hand
                    .iter()
                    .filter(|&&card| {
                        matches!(
                            self.card_rule(card),
                            Ok(CardRules::Item
                                | CardRules::Fossil(_)
                                | CardRules::Supporter
                                | CardRules::Tool(_)
                                | CardRules::Stadium(_))
                        )
                    })
                    .count() as u16;
                self.events.push(Notice {
                    event: DuelEvent::CardsRevealed {
                        cards: self.definitions(hand)?,
                    },
                    viewers: SeatMask::one(seat),
                });
                if let PeekTrainers(x) = rule {
                    x.saturating_mul(trainers)
                } else {
                    0
                }
            }
            _ => 0,
        };
        attack.damage = attack.damage.saturating_add(bonus);
        self.record_move(seat, attacker, attack_index);
        if let MinusDamage(x) = rule {
            attack.damage = attack
                .damage
                .saturating_sub((self.damage[a] / 10).saturating_mul(x));
        }
        if let MinusRetreat(x) = rule {
            attack.damage = attack
                .damage
                .saturating_sub(x.saturating_mul(self.retreat_cost(other, defender)?.into()));
        }
        if let SpreadAll(n) = rule {
            attack.damage = n;
        }
        let damage = self.active_strike(seat, attacker, defender, attack)?;
        let next = turn.saturating_add(1);
        match rule {
            Printed(effect, x) => return self.compound(effect, x, bonus, attack_index, blocked),
            ForceTails => self.combat.tails = next,
            Vulnerable(n) if !blocked => {
                self.combat.conditions[d].vulnerable = Some((next.saturating_add(1), n))
            }
            ChargeHeads(n, t) if self.flip(seat)? => {
                if self.open_targets(Charge(n, t), false)? {
                    return Ok(());
                }
            }
            ShiftHeads
                if !blocked
                    && self.flip(seat)?
                    && !self.members(other, ZoneKind::Bench).is_empty() =>
            {
                let options = self.attached(other, defender);
                if !options.is_empty() {
                    return self.choose_effect(seat, rule, options, 1, 1);
                }
            }
            Allocate(n, bench) => return self.allocate(n, bench),
            AllocateEnergy(plan) => return self.distribute(plan),
            EnergyPlay(kind) => return self.begin_energy_attack(kind),
            GuardEffects => self.combat.conditions[a].effects = next,
            Mirror => self.combat.conditions[a].mirror = next,
            ConfuseTrap if !blocked => {
                self.inflict_status(defender, CONFUSION)?;
                self.combat.conditions[d].block_retreat = next;
            }
            ExtraPrize(x) if self.combat.by_damage[d] => self.combat.owed[index(seat)] += x as u8,
            BoostNext(n) => self.combat.conditions[a].boost = Some((next.saturating_add(1), n)),
            Burden(n) if !blocked => self.combat.conditions[d].burden = Some((next, n)),
            MayClear => {
                let field = SEATS
                    .into_iter()
                    .find_map(|owner| self.members(owner, ZoneKind::Stadium).first().copied());
                if let Some(id) = field {
                    return self.choose_effect(seat, rule, vec![id], 0, 1);
                }
            }
            ReturnFoe(x) | MayReturn(x) | RemoveHeads(x) if !blocked => {
                let n = if matches!(rule, RemoveHeads(_)) {
                    let mut heads = 0;
                    for _ in 0..x {
                        heads += u16::from(self.flip(seat)?);
                    }
                    heads
                } else {
                    x
                };
                let options = self.attached(other, defender);
                let count = n.min(options.len() as u16);
                if count > 0 {
                    return self.choose_effect(
                        seat,
                        rule,
                        options,
                        if matches!(rule, MayReturn(_)) {
                            0
                        } else {
                            count
                        },
                        count,
                    );
                }
            }
            SwitchBoth => {
                let own = self.members(seat, ZoneKind::Bench).to_vec();
                if !own.is_empty() {
                    return self.choose_effect(seat, rule, own, 1, 1);
                }
                let foes = self.members(other, ZoneKind::Bench).to_vec();
                if !foes.is_empty() && !blocked {
                    return self.choose_effect(other, ForceSwitch, foes, 1, 1);
                }
            }
            BothDiscard => {
                let hand = self.members(seat, ZoneKind::Hand).to_vec();
                if !hand.is_empty() {
                    return self.choose_effect(seat, rule, hand, 1, 1);
                }
                if self.open_targets(DiscardHand(1), false)? {
                    return Ok(());
                }
            }
            Expire if !blocked => self.combat.conditions[d].expire = next,
            DelayedCounters(n) if !blocked => self.combat.conditions[d].delayed = Some((next, n)),
            ClearStadium => self.discard_stadium()?,
            PoisonTrap if !blocked => {
                self.inflict_status(defender, POISON)?;
                self.combat.conditions[d].block_retreat = next;
            }
            DisableBasic if !blocked && self.pokemon(defender)?.evolves_from.is_none() => {
                self.combat.conditions[d].block_attack = next
            }
            Fog if !blocked => self.combat.conditions[d].fog = next,
            RiskGuard => self.combat.conditions[a].protected = next,
            ItemLock => self.combat.item_lock = next,
            Counter(n) => self.combat.conditions[a].counter = Some((next, n)),
            Toxic(n) if !blocked => {
                self.inflict_status(defender, POISON)?;
                if self.combat.conditions[d].flags & POISON != 0 {
                    self.combat.conditions[d].poison_counters = n;
                }
            }
            HealCure(x) => {
                self.restore_hp(attacker, x)?;
                self.combat.conditions[a].flags = 0;
            }
            HealStationary(x) => {
                self.restore_hp(attacker, x)?;
                self.combat.conditions[a].block_retreat = next.saturating_add(1);
            }
            Place(n) if !blocked => self.hit(defender, n.saturating_mul(10))?,
            DrawTo(n) => self.take_top(
                seat,
                usize::from(n).saturating_sub(self.members(seat, ZoneKind::Hand).len()),
                ZoneKind::Hand,
            )?,
            BlindReturn(n) | BlindDiscard(n) => {
                let hand = self.members(other, ZoneKind::Hand).len();
                if hand > 0 {
                    self.trainer_shuffle(
                        self.zones
                            .get(other, ZoneKind::Hand)
                            .ok_or(DuelError::InvalidWorld)?,
                    )?;
                    let cards = self.members(other, ZoneKind::Hand)[..hand.min(n.into())].to_vec();
                    if matches!(rule, BlindReturn(_)) {
                        self.events.push(Notice {
                            event: DuelEvent::CardsRevealed {
                                cards: self.definitions(&cards)?,
                            },
                            viewers: SeatMask::one(seat),
                        });
                        self.move_cards(other, ZoneKind::Hand, ZoneKind::Deck, &cards)?;
                        self.trainer_shuffle(
                            self.zones
                                .get(other, ZoneKind::Deck)
                                .ok_or(DuelError::InvalidWorld)?,
                        )?;
                    } else {
                        self.move_cards(other, ZoneKind::Hand, ZoneKind::Discard, &cards)?;
                    }
                }
            }
            RemoveSpecial(n) if !blocked => {
                let choices = self
                    .attached(other, defender)
                    .into_iter()
                    .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Special(_))))
                    .collect::<Vec<_>>();
                let count = n.min(choices.len() as u16);
                if count > 0 {
                    return self.choose_effect(seat, rule, choices, count, count);
                }
            }
            DiscardType(n, ty) => {
                let choices = self
                    .attached(seat, attacker)
                    .into_iter()
                    .filter(|&id| self.attached_type(seat, attacker, id, ty))
                    .collect::<Vec<_>>();
                let count = n.min(choices.len() as u16);
                if count > 0 {
                    return self.choose_effect(seat, rule, choices, count, count);
                }
            }
            Draw(n) | Mill(n) | SelfMill(n) => {
                let owner = if matches!(rule, Mill(_)) { other } else { seat };
                let zone = if matches!(rule, Draw(_)) {
                    ZoneKind::Hand
                } else {
                    ZoneKind::Discard
                };
                let cards = self
                    .members(owner, ZoneKind::Deck)
                    .iter()
                    .take(n.into())
                    .copied()
                    .collect::<Vec<_>>();
                self.move_cards(owner, ZoneKind::Deck, zone, &cards)?;
            }
            Heal(_) | SleepHeal(_) | Drain => {
                if matches!(rule, SleepHeal(_)) {
                    self.inflict_status(attacker, SLEEP)?;
                }
                let heal = if let Heal(x) | SleepHeal(x) = rule {
                    x
                } else {
                    damage
                };
                self.restore_hp(attacker, heal)?;
            }
            Recoil(x) => self.friendly_strike(seat, attacker, x)?,
            SelfCondition(flags) => self.inflict_status(attacker, flags)?,
            Cure => self.combat.conditions[a].flags = 0,
            Disable if !blocked => self.combat.conditions[d].block_attack = next,
            Weaken(x) if !blocked => self.combat.conditions[d].weakened = Some((next, x)),
            GuardHeads if self.flip(seat)? => {
                self.combat.conditions[a].reduction = Some((next, u16::MAX))
            }
            GuardBasic => self.combat.conditions[a].guard_basic = next,
            RestTails if !self.flip(seat)? => {
                self.combat.conditions[a].block_attack = next.saturating_add(1)
            }
            LuckyDraw => {
                let mut n = 0u16;
                while self.flip(seat)? {
                    n = n.checked_add(1).ok_or(DuelError::CounterExhausted)?
                }
                let cards = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .take(usize::from(n))
                    .copied()
                    .collect::<Vec<_>>();
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &cards)?;
            }
            FriendlySpread(x) => {
                for card in self.members(seat, ZoneKind::Bench).to_vec() {
                    self.friendly_strike(seat, card, x)?;
                }
            }
            HealTeam(x) => {
                for card in self.in_play(seat) {
                    self.restore_hp(card, x)?;
                }
            }
            BenchGroup(..) | PlaceGroup(..) | RecoverUpTo(..) | HealOne(_) | HealBench(_)
            | FriendlyHit(_) | Targets(..) | Recall(_) | DiscardHand(_) | Find(..)
            | Recover(..) | Charge(..) | Recharge(..) | GustHit(_) | GustHeads => {
                if self.open_targets(rule, blocked)? {
                    return Ok(());
                }
            }
            NoRetreat if !blocked => self.combat.conditions[d].block_retreat = next,
            Shield(x) => self.combat.conditions[a].reduction = Some((next, x)),
            Protect => self.combat.conditions[a].protected = next,
            ProtectHeads if self.flip(seat)? => self.combat.conditions[a].protected = next,
            Rest => self.combat.conditions[a].block_attack = next.saturating_add(1),
            LocksMove => {
                self.combat.conditions[a].block_move = Some((next.saturating_add(1), attack_index))
            }
            Condition(flags, coin) if (!coin || self.flip(seat)?) && !blocked => {
                self.inflict_status(defender, flags)?
            }
            DiscardAll => self.discard_for_attack(seat, &self.attached(seat, attacker))?,
            Discard(n) | Remove(n, _) => {
                let own = matches!(rule, Discard(_));
                if own || ((!matches!(rule, Remove(_, true)) || self.flip(seat)?) && !blocked) {
                    let options = if own {
                        self.attached(seat, attacker)
                    } else {
                        self.attached(other, defender)
                    };
                    let count = n.min(options.len() as u16);
                    if count > 0 {
                        return self.choose_effect(seat, rule, options, count, count);
                    }
                }
            }
            SpreadAll(x) | Spread(x) => {
                for card in self.members(other, ZoneKind::Bench).to_vec() {
                    self.bench_strike(seat, card, x)?;
                }
            }
            Switch(_) | Gust | ForceSwitch | BenchHit(_) => {
                let own = matches!(rule, Switch(_));
                let owner = if own { seat } else { other };
                let choices = self.members(owner, ZoneKind::Bench).to_vec();
                if !choices.is_empty() && (own || !blocked || matches!(rule, BenchHit(_))) {
                    return self.choose_effect(
                        if rule == ForceSwitch { other } else { seat },
                        rule,
                        choices,
                        u16::from(rule != Switch(true)),
                        1,
                    );
                }
            }
            Evolve | Call(_) | CallSteven(_) => {
                let cap = match rule {
                    Call(n) | CallSteven(n) => n.min(
                        self.bench_limit(seat)
                            .saturating_sub(self.members(seat, ZoneKind::Bench).len())
                            as u16,
                    ),
                    _ => 1,
                };
                if cap > 0 && !self.members(seat, ZoneKind::Deck).is_empty() {
                    let mut choices = vec![];
                    let current_name = self.pool.name(self.definition(attacker)?);
                    for card in self.members(seat, ZoneKind::Deck).to_vec() {
                        self.known[entity_index(card)] = SeatMask::one(seat);
                        let id = self.definition(card)?;
                        let valid = match rule {
                            Evolve => self.pokemon(card).is_ok_and(|p| {
                                p.evolves_from == current_name
                                    && p.ability != abilities::Ability::HeroOnly
                            }),
                            CallSteven(_) => {
                                self.pool.is_basic_pokemon(id)
                                    && self.pool.name(id).is_some_and(|s| s.starts_with("大吾的"))
                            }
                            _ => self.pool.is_basic_pokemon(id),
                        };
                        if valid {
                            choices.push(card);
                        }
                    }
                    choices.sort_by_key(|&id| self.definition(id).ok());
                    if !choices.is_empty() {
                        let max = cap.min(choices.len() as u16);
                        return self.choose_effect(seat, rule, choices, 0, max);
                    }
                    self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
                }
            }
            _ => {}
        }
        self.knockouts(false)
    }

    fn choose_effect(
        &mut self,
        seat: SeatId,
        rule: Technique,
        options: Vec<EntityId>,
        min: u16,
        max: u16,
    ) -> Result<(), DuelError> {
        self.turn.phase = Phase::AfterAttack(rule);
        self.offer(
            seat,
            DuelWindow::AttackChoice,
            ChoiceSchema::Set { min, max },
            options.into_iter().map(Decision::AttackChoice).collect(),
        )
    }

    pub(super) fn follow_up(
        &mut self,
        rule: Technique,
        choices: &[Decision],
    ) -> Result<(), DuelError> {
        use Technique::*;
        if let CounterPlay(play) = rule {
            return self.finish_counter_play(play, choices);
        }
        let seat = self.turn.actor;
        let other = opponent(seat);
        if let Modes(effect) = rule {
            return self.resolve_mode(effect, choices);
        }
        let cards = choices
            .iter()
            .map(|c| match c {
                Decision::AttackChoice(id) => Ok(*id),
                _ => Err(DuelError::InvalidChoice),
            })
            .collect::<Result<Vec<_>, _>>()?;
        match (rule, cards.as_slice()) {
            (Pay(effect, x), _) => return self.paid_attack(effect, x, &cards),
            (SelectedDamage(effect, x), _) => {
                for &id in &cards {
                    self.target_damage(effect, x, id)?;
                }
            }
            (SelectEffect(effect, x), _) => return self.attack_cards(effect, x, &cards),
            (SearchEffect(effect, x, used), _) => {
                return self.finish_search(effect, x, used, &cards);
            }
            (OrderTop(owner, offset, end), [card]) => {
                self.position_card(owner, *card, offset)?;
                return self.order_top(owner, offset + 1, end);
            }
            (StackCards, _) => {
                self.shuffle_stack(seat)?;
                for (i, &id) in cards.iter().enumerate() {
                    self.position_card(seat, id, i as u16)?;
                }
                return self.order_top(seat, 0, cards.len() as u16);
            }
            (PickGrow(effect, bits, n), [host]) => return self.grow_target(effect, bits, n, *host),
            (PickGrow(..), []) => self.shuffle_stack(seat)?,
            (Growing(effect, bits, n, host), _) => {
                if let Some(&id) = cards.first() {
                    self.place_evolution(seat, ZoneKind::Deck, id, host)?;
                    self.known[entity_index(id)] = SeatMask::EMPTY;
                }
                return self.grow(effect, bits, n);
            }
            (MoveMarks(from, amount), [to]) => {
                if !self.guards_counters(self.active(seat)?, *to)? {
                    self.damage[entity_index(from)] = 0;
                    self.hit(*to, amount)?;
                }
            }
            (Allocate(n, bench), [target]) => {
                if !self.guards_counters(self.active(seat)?, *target)? {
                    self.hit(*target, 10)?;
                }
                return self.allocate(n - 1, bench);
            }
            (AllocateEnergy(plan), selection) => return self.choose_host(plan, selection),
            (EnergyPick(plan), selection) => return self.apply_energy_pick(plan, selection),
            (ChooseHost(plan, energy), [target]) => return self.assign(plan, energy, *target),
            (MayClear, []) => {}
            (MayClear, [_]) => self.discard_stadium()?,
            (ReturnFoe(_) | MayReturn(_), _) => {
                if self.blocks_return(other) {
                    return self.knockouts(false);
                }
                for &card in &cards {
                    self.energy[entity_index(card)] = EnergyEdge::default();
                    self.known[entity_index(card)] = ALL;
                }
                self.move_cards(other, ZoneKind::Attached, ZoneKind::Hand, &cards)?;
            }
            (RemoveHeads(_), _) => self.discard_energy(other, &cards)?,
            (SwitchBoth, [id]) => {
                let active = self.active(seat)?;
                let blocked = self.guard_effects(active, self.active(other)?)?;
                self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[active])?;
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[*id])?;
                let foes = self.members(other, ZoneKind::Bench).to_vec();
                if !blocked && !foes.is_empty() {
                    return self.choose_effect(other, ForceSwitch, foes, 1, 1);
                }
            }
            (BothDiscard, [card]) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[*card])?;
                if self.open_targets(DiscardHand(1), false)? {
                    return Ok(());
                }
            }
            (ShiftHeads, [card]) => {
                return self.choose_effect(
                    seat,
                    ShiftTarget(*card),
                    self.members(other, ZoneKind::Bench).to_vec(),
                    1,
                    1,
                );
            }
            (ShiftTarget(card), [target]) => {
                let order = self.attached(other, *target).len();
                self.energy[entity_index(card)] = EnergyEdge::new(*target, order);
                self.on_special_attachment(other, ZoneKind::Attached, card, *target)?;
            }
            (Evolve, _) => {
                if let Some(&card) = cards.first() {
                    self.place_evolution(seat, ZoneKind::Deck, card, self.active(seat)?)?;
                    self.known[entity_index(card)] = SeatMask::EMPTY;
                }
                self.trainer_shuffle(
                    self.zones
                        .get(seat, ZoneKind::Deck)
                        .ok_or(DuelError::InvalidWorld)?,
                )?;
            }
            (CallSteven(_) | Call(_), _) => {
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Bench, &cards)?;
                for card in cards {
                    self.known[entity_index(card)] = SeatMask::EMPTY;
                }
                self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
            }
            (DiscardType(..) | Discard(_), _) => self.discard_for_attack(seat, &cards)?,
            (RemoveSpecial(_) | Remove(_, _), _) => self.discard_energy(other, &cards)?,
            (Switch(true), []) => {}
            (Switch(_) | Gust | ForceSwitch, [card]) => {
                let owner = if matches!(rule, Switch(_)) {
                    seat
                } else {
                    other
                };
                let active = self.active(owner)?;
                self.move_cards(owner, ZoneKind::Active, ZoneKind::Bench, &[active])?;
                self.move_cards(owner, ZoneKind::Bench, ZoneKind::Active, &[*card])?;
            }
            (BenchHit(x), [card]) => self.bench_strike(seat, *card, x)?,
            _ => self.apply_targets(rule, &cards)?,
        }
        self.knockouts(false)
    }

    pub(super) fn check_conditions(&mut self, seat: SeatId) -> Result<(), DuelError> {
        if self.turn.trainer.discard_end == self.turn.number {
            self.turn.trainer.discard_end = 0;
            let hand = self.members(seat, ZoneKind::Hand).to_vec();
            if hand.len() >= 5 {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &hand)?;
            }
        }
        let active = self.active(seat)?;
        let i = entity_index(active);
        if self.combat.conditions[i].doom == self.turn.number {
            self.instant_ko(active)?;
            return self.knockouts(false);
        }
        if self.combat.conditions[i].expire == self.turn.number {
            self.discard_energy(seat, &self.attached(seat, active))?;
            self.discard_tool(seat, active)?;
            self.discard_underneath(seat, active)?;
            self.damage[i] = 0;
            self.move_cards(seat, ZoneKind::Active, ZoneKind::Discard, &[active])?;
            return self.knockouts(false);
        }
        if let Some((end, n)) = self.combat.conditions[i].delayed
            && end == self.turn.number
        {
            self.combat.conditions[i].delayed = None;
            self.hit(active, 10 * n)?;
            if self.damage[i] >= self.max_hp(active)? {
                return self.knockouts(false);
            }
        }
        self.tool_end_turn(seat)?;
        if let abilities::Ability::MillEnd(n) = self.pokemon(self.active(seat)?)?.ability {
            self.take_top(seat, n.into(), ZoneKind::Discard)?;
        }
        self.emit(DuelEvent::PokemonCheckup { after: seat });
        for flag in [POISON, BURN, SLEEP, PARALYSIS] {
            for owner in [seat, opponent(seat)] {
                let active = self.active(owner)?;
                let i = entity_index(active);
                if self.combat.conditions[i].flags & flag == 0 {
                    continue;
                }
                match flag {
                    POISON | BURN => self.hit(active, self.checkup_counters(owner, flag)?)?,
                    _ => {}
                }
                if (flag == BURN && self.flip(owner)?)
                    || (flag == SLEEP && self.wakes_up(owner, active)?)
                    || (flag == PARALYSIS && seat == owner)
                {
                    self.combat.conditions[i].flags &= !flag;
                }
            }
        }
        self.ability_checkup(seat)?;
        self.knockouts(true)
    }

    // An evolution or ability can lower maximum HP without ending the turn.
    pub(super) fn resolve_main_knockouts(&mut self) -> Result<bool, DuelError> {
        for owner in SEATS {
            for card in self
                .members(owner, ZoneKind::Active)
                .iter()
                .chain(self.members(owner, ZoneKind::Bench))
                .copied()
            {
                let damage = self.damage[entity_index(card)];
                if damage > 0 && damage >= self.max_hp(card)? {
                    self.combat.resume_main = true;
                    self.knockouts(false)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    // Remove all knocked-out stacks before offering prizes. Pending awards and
    // promotions may belong to either seat, including during Checkup.
    pub(super) fn knockouts(&mut self, after_checkup: bool) -> Result<(), DuelError> {
        self.combat.history.donor = None;
        if !after_checkup && self.offer_response()? {
            return Ok(());
        }
        self.combat.after_checkup = after_checkup;
        if !after_checkup && self.offer_defensive_tools()? {
            return Ok(());
        }
        self.combat.tool_used.fill(false);
        let actor = self.turn.actor;
        for owner in [opponent(actor), actor] {
            for zone in [ZoneKind::Active, ZoneKind::Bench] {
                for card in self.members(owner, zone).to_vec() {
                    if self.damage[entity_index(card)] < self.max_hp(card)? {
                        continue;
                    }
                    let mut prizes = self.prizes_for(owner, card, zone)?;
                    if let Some((at, n)) = self.combat.conditions[entity_index(card)].bounty
                        && at == self.turn.number
                    {
                        prizes = prizes.saturating_add(n as u8);
                    }
                    if self.combat.by_damage[entity_index(card)] {
                        if self.turn.trainer.tera_prize == self.turn.number
                            && zone == ZoneKind::Active
                            && owner != actor
                            && self.pokemon(self.active(actor)?)?.tera
                        {
                            prizes = prizes.saturating_add(1);
                        }
                        self.combat.revenge[index(owner)] = self.turn.number.saturating_add(1);
                        if self.pokemon(card)?.element == crate::printed::Element::Fighting {
                            self.combat.history.fighting[index(owner)] =
                                self.turn.number.saturating_add(1);
                        }
                        if self
                            .pool
                            .name(self.definition(card)?)
                            .is_some_and(|s| s.starts_with("阿响的"))
                        {
                            self.combat.history.ethan[index(owner)] =
                                self.turn.number.saturating_add(1);
                        }
                        if !self.combat.legacy_used[index(owner)]
                            && self.special_count(card, special::Special::Legacy) > 0
                        {
                            self.combat.legacy_used[index(owner)] = true;
                            prizes = prizes.saturating_sub(1);
                        }
                    }
                    if self.pokemon(card)?.prizes > 0 {
                        self.combat.owed[index(opponent(owner))] += prizes;
                    }
                    self.emit(DuelEvent::PokemonKnockedOut {
                        seat: owner,
                        card: self.definition(card)?,
                    });
                    self.discard_energy(owner, &self.attached(owner, card))?;
                    self.discard_tool(owner, card)?;
                    self.discard_underneath(owner, card)?;
                    self.damage[entity_index(card)] = 0;
                    self.move_cards(owner, zone, ZoneKind::Discard, &[card])?;
                }
            }
        }
        self.combat.by_damage.fill(false);
        self.continue_resolution()
    }

    pub(super) fn continue_resolution(&mut self) -> Result<(), DuelError> {
        if self.offer_bench_cut(true)? {
            return Ok(());
        }
        if self.offer_tool_cut(true)? {
            return Ok(());
        }
        let actor = self.turn.actor;
        for owner in [actor, opponent(actor)] {
            let n = std::mem::take(&mut self.combat.owed[index(owner)])
                .min(self.members(owner, ZoneKind::Prize).len() as u8);
            if n > 0 {
                self.turn.phase = Phase::Prizes(owner, n);
                return Ok(());
            }
        }
        let empty = |s| {
            self.members(s, ZoneKind::Active).is_empty()
                && self.members(s, ZoneKind::Bench).is_empty()
        };
        let scores = SEATS.map(|s| {
            u8::from(empty(opponent(s))) + u8::from(self.members(s, ZoneKind::Prize).is_empty())
        });
        if scores[0] > 0 || scores[1] > 0 {
            if scores[0] == scores[1] {
                self.turn.phase = Phase::Tiebreak;
            } else {
                let winner = if scores[0] > scores[1] { A } else { B };
                self.finish(
                    winner,
                    if self.members(winner, ZoneKind::Prize).is_empty() {
                        WinReason::Prizes
                    } else {
                        WinReason::NoPokemon
                    },
                );
            }
            return Ok(());
        }
        let first = if self.combat.after_checkup || std::mem::take(&mut self.combat.self_first) {
            actor
        } else {
            opponent(actor)
        };
        for owner in [first, opponent(first)] {
            if self.members(owner, ZoneKind::Active).is_empty() {
                self.turn.phase = Phase::Promote(owner);
                return Ok(());
            }
        }
        self.turn.phase = if std::mem::take(&mut self.combat.resume_main) {
            Phase::Main
        } else if self.combat.after_checkup {
            Phase::NextTurn
        } else {
            Phase::Checkup
        };
        Ok(())
    }
}
