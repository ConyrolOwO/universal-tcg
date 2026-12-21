//! Changes to a whole Pokémon stack never manufacture an extra card or a prize.
use super::*;
use crate::combat::{
    Effect::{self, *},
    Technique::*,
};
use crate::printed::Element;
impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn return_energy(
        &mut self,
        seat: SeatId,
        cards: &[EntityId],
        to: ZoneKind,
    ) -> Result<(), DuelError> {
        if to == ZoneKind::Hand && self.blocks_return(seat) {
            return Ok(());
        }
        for &id in cards {
            self.energy[entity_index(id)] = EnergyEdge::default();
            self.known[entity_index(id)] = if to == ZoneKind::Hand {
                ALL
            } else {
                SeatMask::EMPTY
            };
        }
        self.move_cards(seat, ZoneKind::Attached, to, cards)
    }
    pub(in crate::duel) fn remove_stack(
        &mut self,
        seat: SeatId,
        id: EntityId,
        to: ZoneKind,
        keep: bool,
    ) -> Result<(), DuelError> {
        if to == ZoneKind::Hand && self.blocks_return(seat) {
            return Ok(());
        }
        let zone = if self.members(seat, ZoneKind::Active).contains(&id) {
            ZoneKind::Active
        } else {
            ZoneKind::Bench
        };
        let mut layers = self.take_underneath(id);
        if keep {
            layers.extend(self.attached(seat, id));
            layers.extend(self.tools[entity_index(id)].take());
            layers.extend(
                std::mem::take(&mut self.extra_tools[entity_index(id)])
                    .into_iter()
                    .flatten(),
            );
        } else {
            self.discard_energy(seat, &self.attached(seat, id))?;
            self.discard_tool(seat, id)?;
        }
        self.return_energy(seat, &layers, to)?;
        self.damage[entity_index(id)] = 0;
        self.combat.conditions[entity_index(id)] = Default::default();
        self.known[entity_index(id)] = if to == ZoneKind::Hand {
            ALL
        } else {
            SeatMask::EMPTY
        };
        self.move_cards(seat, zone, to, &[id])
    }
    pub(super) fn grow(
        &mut self,
        rule: Effect,
        remaining: u128,
        limit: u16,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let options = self
            .in_play(seat)
            .into_iter()
            .filter(|&id| {
                remaining & (1u128 << id.0) != 0
                    && match rule {
                        GrowBench => self.members(seat, ZoneKind::Bench).contains(&id),
                        GrowDark => self
                            .pokemon(id)
                            .is_ok_and(|p| p.element == Element::Darkness),
                        _ => true,
                    }
            })
            .collect::<Vec<_>>();
        if options.is_empty() || limit == 0 || self.members(seat, ZoneKind::Deck).is_empty() {
            self.shuffle_stack(seat)?;
            return self.knockouts(false);
        }
        let mask = options.iter().fold(0, |bits, id| bits | (1u128 << id.0));
        self.choose_effect(
            seat,
            PickGrow(rule, mask, limit),
            options,
            u16::from(rule != GrowDark),
            1,
        )
    }
    pub(super) fn grow_target(
        &mut self,
        rule: Effect,
        mask: u128,
        n: u16,
        host: EntityId,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let name = self.pool.name(self.definition(host)?);
        let mut options = self
            .members(seat, ZoneKind::Deck)
            .iter()
            .copied()
            .filter(|&id| {
                self.pokemon(id).is_ok_and(|p| {
                    p.evolves_from == name && p.ability != abilities::Ability::HeroOnly
                })
            })
            .collect::<Vec<_>>();
        let rest = mask & !(1u128 << host.0);
        if options.is_empty() {
            return self.grow(rule, rest, n - 1);
        }
        options.sort_by_key(|&id| self.definition(id).ok());
        for &id in &options {
            self.known[entity_index(id)] = SeatMask::one(seat);
        }
        self.choose_effect(seat, Growing(rule, rest, n - 1, host), options, 0, 1)
    }
    pub(super) fn regress(&mut self, other: SeatId, rule: Effect) -> Result<(), DuelError> {
        let list = if rule == Regress {
            vec![self.active(other)?]
        } else {
            self.in_play(other)
        };
        let source = self.active(opponent(other))?;
        let to = if rule == RegressDeck {
            ZoneKind::Deck
        } else {
            ZoneKind::Hand
        };
        for id in list {
            if !self.guard_effects(source, id)? {
                self.devolve(other, id, to)?;
            }
        }
        if to == ZoneKind::Deck {
            self.shuffle_stack(other)?;
        }
        self.knockouts(false)
    }

    pub(super) fn redraw(
        &mut self,
        seat: SeatId,
        n: usize,
        discard: bool,
    ) -> Result<(), DuelError> {
        let hand = self.members(seat, ZoneKind::Hand).to_vec();
        self.move_cards(
            seat,
            ZoneKind::Hand,
            if discard {
                ZoneKind::Discard
            } else {
                ZoneKind::Deck
            },
            &hand,
        )?;
        if !discard {
            self.shuffle_stack(seat)?;
        }
        self.take_top(seat, n, ZoneKind::Hand)
    }
    pub(super) fn pin_hp(&mut self, id: EntityId, hp: u16) -> Result<(), DuelError> {
        let amount = self
            .max_hp(id)?
            .saturating_sub(self.damage[entity_index(id)])
            .saturating_sub(hp);
        if amount > 0 {
            self.hit(id, amount)?;
        }
        Ok(())
    }
    pub(super) fn attack_cards(
        &mut self,
        rule: Effect,
        x: u16,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let yes = !cards.is_empty();
        let next = self.turn.number.saturating_add(1);
        let guarded = self.guard_effects(source, target)?;
        match rule {
            MayShuffle | MayCollect | MayScoop if yes => {
                let to = if rule == MayShuffle {
                    ZoneKind::Deck
                } else {
                    ZoneKind::Hand
                };
                self.remove_stack(seat, source, to, rule != MayCollect)?;
                if to == ZoneKind::Deck {
                    self.shuffle_stack(seat)?;
                }
            }
            ShuffleBench | ScoopBench => {
                let to = if rule == ShuffleBench {
                    ZoneKind::Deck
                } else {
                    ZoneKind::Hand
                };
                self.remove_stack(seat, cards[0], to, true)?;
                if to == ZoneKind::Deck {
                    self.shuffle_stack(seat)?;
                }
            }
            OrderSide => {
                return self.order_top(if cards[0] == source { seat } else { other }, 0, x);
            }
            FutureShield if yes => {
                self.discard_tool(seat, source)?;
                self.combat.conditions[entity_index(source)].reduction = Some((next, x));
            }
            HealAncient => self.restore_hp(cards[0], x)?,
            Transform => {
                if yes {
                    self.transform(seat, source, cards[0])?;
                }
                self.shuffle_stack(seat)?;
            }
            SwitchGrow => {
                self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[source])?;
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, cards)?;
                return self.grow_target(GrowOne, 0, 1, source);
            }
            MutualBench | EarlyShuffle | LuckyBench | LimitBench | Angelite => {
                let mut list = cards.to_vec();
                if rule == LimitBench {
                    list = self
                        .members(other, ZoneKind::Bench)
                        .iter()
                        .copied()
                        .filter(|id| !cards.contains(id))
                        .collect();
                }
                for id in list {
                    if !self.guard_effects(source, id)? {
                        self.remove_stack(other, id, ZoneKind::Deck, true)?;
                    }
                }
                self.shuffle_stack(other)?;
                if rule == MutualBench {
                    self.remove_stack(seat, source, ZoneKind::Deck, true)?;
                    self.shuffle_stack(seat)?;
                }
            }
            RedrawSide => self.redraw(
                if cards[0] == source { seat } else { other },
                x.into(),
                false,
            )?,
            MayDraw | MayFive if yes => {
                let n = if rule == MayFive {
                    x.into()
                } else {
                    usize::from(x).saturating_sub(self.members(seat, ZoneKind::Hand).len())
                };
                self.take_top(seat, n, ZoneKind::Hand)?;
            }
            Refresh | TossDraw | FindOrDrop => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, cards)?;
                let n = if rule == Refresh {
                    usize::from(x).saturating_sub(self.members(seat, ZoneKind::Hand).len())
                } else {
                    x.into()
                };
                self.take_top(seat, n, ZoneKind::Hand)?;
            }
            ReturnHand => {
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Deck, cards)?;
                self.shuffle_stack(other)?;
            }
            MillRecover => self.reveal_to_hand(seat, ZoneKind::Discard, cards)?,
            MayForce if yes => {
                return self.choose_effect(
                    other,
                    ForceSwitch,
                    self.members(other, ZoneKind::Bench).to_vec(),
                    1,
                    1,
                );
            }
            MayShift if yes => {
                return self.choose_effect(
                    seat,
                    ShiftTarget(cards[0]),
                    self.members(other, ZoneKind::Bench).to_vec(),
                    1,
                    1,
                );
            }
            ForceSleep | GustSleep | GustStun | ForceHit | Plot => {
                self.move_cards(other, ZoneKind::Active, ZoneKind::Bench, &[target])?;
                self.move_cards(other, ZoneKind::Bench, ZoneKind::Active, cards)?;
                let id = cards[0];
                if x != 0 {
                    self.target_damage(rule, x, id)?;
                }
                if !self.guard_effects(source, id)? {
                    if matches!(rule, ForceSleep | GustSleep) {
                        self.inflict_status(id, SLEEP)?;
                    }
                    if rule == GustStun && self.flip(seat)? {
                        self.inflict_status(id, PARALYSIS)?;
                    }
                }
            }
            RegressOne => {
                if !self.guard_effects(source, cards[0])? {
                    self.devolve(other, cards[0], ZoneKind::Hand)?;
                }
            }
            KoSix | CoinBasic => {
                if !self.guard_effects(source, cards[0])? {
                    self.instant_ko(cards[0])?;
                }
            }
            PinTarget => {
                if !self.guards_counters(source, cards[0])? {
                    self.pin_hp(cards[0], 30)?;
                }
            }
            BenchPlace | GrassMarks => {
                if !self.guards_counters(source, cards[0])? {
                    self.hit(cards[0], 10 * x)?;
                }
                if rule == GrassMarks {
                    let energy = self
                        .members(seat, ZoneKind::Discard)
                        .iter()
                        .copied()
                        .filter(|&id| self.match_energy(id, 3))
                        .collect::<Vec<_>>();
                    self.move_cards(seat, ZoneKind::Discard, ZoneKind::Deck, &energy)?;
                    self.shuffle_stack(seat)?;
                }
            }
            StripTwo => {
                for &tool in cards {
                    let host = self
                        .in_play(other)
                        .into_iter()
                        .find(|&id| self.equipped(id).any(|t| t == tool))
                        .ok_or(DuelError::InvalidChoice)?;
                    if !self.guard_effects(source, host)? {
                        self.discard_single_tool(other, host, tool)?;
                    }
                }
            }
            ShiftRocket | ShiftBench | ShiftMarks | ShiftAncient => {
                let amount = self.damage[entity_index(cards[0])];
                if rule == ShiftMarks {
                    return self.choose_effect(
                        seat,
                        MoveMarks(cards[0], amount),
                        self.in_play(other),
                        1,
                        1,
                    );
                }
                if !guarded {
                    self.damage[entity_index(cards[0])] = 0;
                    self.hit(target, amount)?;
                }
            }
            PayBench | PayPair | PayTarget | PayLightning | PayFire | PayBounce | PayShield
            | PayDisable | PaySwitch | DropLightning | RocketTrash => {
                self.discard_for_attack(seat, cards)?;
                match rule {
                    PayDisable if !guarded => {
                        self.combat.conditions[entity_index(target)].block_attack = next
                    }
                    PayShield => {
                        self.combat.conditions[entity_index(source)].reduction = Some((next, x))
                    }
                    PaySwitch => {
                        let options = self.members(seat, ZoneKind::Bench).to_vec();
                        if !options.is_empty() {
                            return self.choose_effect(seat, Switch(false), options, 1, 1);
                        }
                    }
                    RocketTrash if yes && !guarded => {
                        self.remove_stack(other, target, ZoneKind::Discard, true)?
                    }
                    PayBounce if !guarded => {
                        self.remove_stack(other, target, ZoneKind::Deck, true)?;
                        self.shuffle_stack(other)?;
                    }
                    PayBench | PayFire | PayPair | PayTarget | PayLightning => {
                        let targets = if matches!(rule, PayBench | PayFire) {
                            self.members(other, ZoneKind::Bench).to_vec()
                        } else {
                            self.in_play(other)
                        };
                        let n = (if rule == PayPair { 2 } else { 1 }).min(targets.len() as u16);
                        if n > 0 {
                            return self.choose_effect(
                                seat,
                                SelectedDamage(rule, x),
                                targets,
                                n,
                                n,
                            );
                        }
                    }
                    _ => {}
                }
            }
            LuckyShuffle => {
                self.return_energy(other, cards, ZoneKind::Deck)?;
                self.shuffle_stack(other)?;
            }
            ReturnStage => self.return_energy(other, cards, ZoneKind::Hand)?,
            MayZap | WashBench if cards == [source] => {
                let (opts, n) = if rule == MayZap {
                    (self.of_type(seat, source, 1), 2)
                } else {
                    (self.attached(seat, source), 3)
                };
                return self.choose_effect(seat, SelectEffect(rule, x), opts, n, n);
            }
            MayZap if yes => {
                self.discard_for_attack(seat, cards)?;
                if !guarded {
                    self.inflict_status(target, PARALYSIS)?;
                }
            }
            WashBench if yes => {
                self.return_energy(seat, cards, ZoneKind::Deck)?;
                self.shuffle_stack(seat)?;
                if self.open_targets(BenchGroup(x, 1), false)? {
                    return Ok(());
                }
            }
            _ if !yes => {}
            _ => return Err(DuelError::InvalidChoice),
        }
        self.knockouts(false)
    }
    pub(super) fn target_damage(
        &mut self,
        rule: Effect,
        x: u16,
        id: EntityId,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let source = self.active(seat)?;
        let amount = if matches!(rule, TargetMarks | BenchMarks) {
            x.saturating_mul(self.damage[entity_index(id)] / 10)
        } else {
            x
        };
        if id == self.active(opponent(seat))? {
            let mut attack = self.printed_attack(source, rule)?;
            attack.damage = amount;
            if matches!(rule, PierceTarget | PiercePair) {
                attack.technique = Shred;
            }
            self.active_strike(seat, source, id, attack)?;
        } else if matches!(rule, PierceTarget | PiercePair) {
            self.piercing_strike(seat, id, amount)?;
        } else {
            self.bench_strike(seat, id, amount)?;
        }
        Ok(())
    }
}
