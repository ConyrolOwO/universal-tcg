//! Facts that persist across a switch or apply to the whole side. Card-local
//! effects instead live in Condition and vanish when the Active leaves.
use super::*;
use crate::combat::{
    Effect::{self, *},
    Technique::*,
};
use crate::printed::Element;

#[derive(Debug, Default, Clone, Copy)]
pub(in crate::duel) struct History {
    pub last_attack: [Option<(u16, EntityId, u16)>; 2],
    pub ancient: [Option<(u16, EntityId)>; 2],
    pub angelite: [u16; 2],
    pub shaken: u16,
    pub no_support: u16,
    pub freeze: u16,
    pub rest_all: [u16; 2],
    pub seal_special: u16,
    pub no_evolve: u16,
    pub supporter: Option<(u16, CardDefId)>,
    pub equipped: u128,
    pub last_hit: [Option<(u16, EntityId, u16)>; 2],
    pub ethan: [u16; 2],
    pub fighting: [u16; 2],
    pub donor: Option<EntityId>,
}

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn tagged(&self, id: EntityId, tag: &str) -> bool {
        self.definition(id)
            .is_ok_and(|d| crate::pool::has_subtype(self.pack, &self.pack.cards[d.0 as usize], tag))
    }
    fn supporting(&self, tag: &str) -> bool {
        self.combat.history.supporter.is_some_and(|(turn, d)| {
            turn == self.turn.number
                && (self.pool.name(d) == Some(tag)
                    || crate::pool::has_subtype(self.pack, &self.pack.cards[d.0 as usize], tag))
        })
    }
    pub(in crate::duel) fn used_last(&self, seat: SeatId, id: EntityId, name: &str) -> bool {
        self.combat.history.last_attack[index(seat)].is_some_and(|(turn, source, i)| {
            turn.checked_add(2) == Some(self.turn.number)
                && source == id
                && self.read_attack(source, i).is_ok_and(|m| m.name == name)
        })
    }
    pub(super) fn record_move(&mut self, seat: SeatId, id: EntityId, code: u16) {
        let turn = self.turn.number;
        self.combat.history.last_attack[index(seat)] = Some((turn, id, code));
        if self.tagged(id, "ancient") {
            self.combat.history.ancient[index(seat)] = Some((turn, id));
        }
    }
    pub(super) fn extra_bonus(
        &mut self,
        seat: SeatId,
        rule: Effect,
        x: u16,
    ) -> Result<Option<u16>, DuelError> {
        let source = self.active(seat)?;
        let turn = self.turn.number;
        let history = &self.combat.history;
        let ok = match rule {
            Giovanni => self.supporting("坂木的领导力"),
            Erika => self.supporting("莉佳的邀请"),
            RocketLeader => self.turn.rocket_supporter,
            FutureSupport => self.supporting("future"),
            Formation => self.used_last(seat, source, "布阵"),
            GasBlast => self.used_last(seat, source, "充斥瓦斯"),
            FreshTool => history.equipped & (1 << source.0) != 0,
            Ethan => history.ethan[index(seat)] == turn,
            FightRevenge => history.fighting[index(seat)] == turn,
            OtherAncient => history.ancient[index(seat)]
                .is_some_and(|(t, id)| t.checked_add(2) == Some(turn) && id != source),
            Excess => {
                let attack = self.printed_attack(source, rule)?;
                let mut energy = vec![];
                for id in self.attached(seat, source) {
                    energy.extend(std::iter::repeat_n(
                        self.provided_energy(seat, source, id)?,
                        usize::from(self.energy_units(seat, source, id)?),
                    ));
                }
                let mut increased = attack;
                increased.total = increased.total.saturating_add(2);
                self.attack_payable(seat, source, increased, &energy)?
            }
            ReturnHit => {
                return Ok(Some(match history.last_hit[index(seat)] {
                    Some((t, id, x)) if t.checked_add(1) == Some(turn) && id == source => x,
                    _ => 0,
                }));
            }
            AncientCount => {
                return Ok(Some(
                    x * self
                        .in_play(seat)
                        .iter()
                        .filter(|&&id| self.tagged(id, "ancient"))
                        .count() as u16,
                ));
            }
            AncientTrash => {
                return Ok(Some(
                    x * self
                        .members(seat, ZoneKind::Discard)
                        .iter()
                        .filter(|&&id| self.tagged(id, "ancient"))
                        .count() as u16,
                ));
            }
            RevealFuture => return Ok(Some(x * self.reveal_mill(seat, 5, true)?)),
            _ => return Ok(None),
        };
        Ok(Some(if ok { x } else { 0 }))
    }

    fn reveal_mill(&mut self, seat: SeatId, n: usize, future: bool) -> Result<u16, DuelError> {
        let top = self
            .members(seat, ZoneKind::Deck)
            .iter()
            .take(n)
            .copied()
            .collect::<Vec<_>>();
        self.emit(DuelEvent::CardsRevealed {
            cards: self.definitions(&top)?,
        });
        let cards = top
            .into_iter()
            .filter(|&id| {
                if future {
                    self.tagged(id, "future")
                } else {
                    matches!(
                        self.card_rule(id),
                        Ok(CardRules::Energy(_) | CardRules::Special(_))
                    )
                }
            })
            .collect::<Vec<_>>();
        self.move_cards(seat, ZoneKind::Deck, ZoneKind::Discard, &cards)?;
        self.shuffle_stack(seat)?;
        Ok(cards.len() as u16)
    }
    pub(super) fn later_effect(
        &mut self,
        rule: Effect,
        x: u16,
        blocked: bool,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let a = entity_index(source);
        let d = entity_index(target);
        let next = self.turn.number.saturating_add(1);
        let later = next.saturating_add(1);
        let mut options = vec![];
        let mut min = 1;
        let mut max = 1;
        match rule {
            CopyActive | CopyTera | CopyHeads | CopyN | CopyDeck | CopyField | CopyByFoe
            | CopyMill | Seal | SpyPrize | ChangeWeak | PickStatus | TrainerLock => {
                return self.select_mode(rule, blocked);
            }
            MimicSupport => return self.copy_supporter(seat),
            OrderSide => options = vec![source, target],
            TrainerCoin => self.combat.history.shaken = next,
            NoSupport => self.combat.history.no_support = next,
            NoStadium => self.combat.history.seal_special = next,
            BlockEvolve => self.combat.history.no_evolve = next,
            FreezeAll => self.combat.history.freeze = next,
            RestAll => self.combat.history.rest_all[index(seat)] = later,
            ShortTurn if !blocked => self.combat.conditions[d].short_turn = next,
            PreventEvolve if !blocked => self.combat.conditions[d].no_evolution = next,
            PreventEnergy if !blocked => {
                self.inflict_status(target, POISON)?;
                self.combat.conditions[d].no_energy = next;
            }
            DeepSleep if !blocked => {
                self.inflict_status(target, SLEEP)?;
                if self.combat.conditions[d].flags & SLEEP != 0 {
                    self.combat.conditions[d].deep_sleep = true;
                }
            }
            WeakBolt | WeakPlain if !blocked => {
                self.combat.conditions[d].shift_weakness = Some((
                    later,
                    if rule == WeakBolt {
                        Element::Lightning
                    } else {
                        Element::Colorless
                    },
                ))
            }
            SteelGuard => self.combat.conditions[a].no_weakness = next,
            FutureGuard => self.combat.conditions[a].future_guard = next,
            AncientGuard => self.combat.conditions[a].ancient_guard = next,
            BonusBounty if !blocked => self.combat.conditions[d].bounty = Some((later, x)),
            MillAncient => self.take_top(
                other,
                if self.supporting("ancient") { 4 } else { 1 },
                ZoneKind::Discard,
            )?,
            RevealPower => {
                let amount = x * self.reveal_mill(seat, 6, false)?;
                return self.choose_effect(
                    seat,
                    SelectedDamage(rule, amount),
                    self.in_play(other),
                    1,
                    1,
                );
            }
            FutureShield if self.has_future_tool(source) => {
                options.extend(self.tools[a]);
                min = 0;
            }
            HealAncient | ShiftAncient => {
                options = self
                    .members(seat, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .filter(|&id| self.tagged(id, "ancient") && self.damage[entity_index(id)] > 0)
                    .collect()
            }
            InstantWin if self.members(seat, ZoneKind::Prize).len() == 1 => {
                self.finish(seat, WinReason::AttackEffect);
                return Ok(());
            }
            Plot if self.supporting("库瑟洛斯奇的企图") && !blocked => {
                options = self.members(other, ZoneKind::Bench).to_vec()
            }
            Angelite => {
                self.combat.history.angelite[index(seat)] = later;
                options = self.members(other, ZoneKind::Bench).to_vec();
                max = 2;
                min = 2;
            }
            SwitchGrow => {
                options = self.members(seat, ZoneKind::Bench).to_vec();
                if options.is_empty() {
                    return self.grow_target(GrowOne, 0, 1, source);
                }
            }
            Transform if self.flip(seat)? => {
                options = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .copied()
                    .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Pokemon(_))))
                    .collect();
                if options.is_empty() {
                    self.shuffle_stack(seat)?;
                }
                options.sort_by_key(|&id| self.definition(id).ok());
                for &id in &options {
                    self.known[entity_index(id)] = SeatMask::one(seat);
                }
                min = 0;
            }
            _ => {}
        }
        if !options.is_empty() {
            max = max.min(options.len() as u16);
            return self.choose_effect(seat, SelectEffect(rule, x), options, min.min(max), max);
        }
        self.knockouts(false)
    }
    pub(in crate::duel) fn has_future_tool(&self, id: EntityId) -> bool {
        self.tools[entity_index(id)].is_some_and(|c| {
            matches!(
                self.card_rule(c),
                Ok(CardRules::Tool(equipment::Tool::Future))
            )
        })
    }
    pub(super) fn transform(
        &mut self,
        seat: SeatId,
        old: EntityId,
        new: EntityId,
    ) -> Result<(), DuelError> {
        let i = entity_index(old);
        let j = entity_index(new);
        let condition = self.combat.conditions[i];
        let old_turn = self.combat.promoted[i];
        let old_healed = self.combat.healed[i];
        self.move_cards(seat, ZoneKind::Active, ZoneKind::Deck, &[old])?;
        self.move_cards(seat, ZoneKind::Deck, ZoneKind::Active, &[new])?;
        self.evolution.replace_top(old, new);
        self.combat.conditions[j] = condition;
        self.combat.promoted[j] = old_turn;
        self.combat.healed[j] = old_healed;
        self.damage[j] = std::mem::take(&mut self.damage[i]);
        self.tools[j] = self.tools[i].take();
        self.extra_tools[j] = std::mem::take(&mut self.extra_tools[i]);
        for edge in &mut self.energy {
            if edge.host() == Some(old) {
                *edge = EnergyEdge::new(new, usize::from(edge.order()));
            }
        }
        self.known[j] = SeatMask::EMPTY;
        Ok(())
    }
}
