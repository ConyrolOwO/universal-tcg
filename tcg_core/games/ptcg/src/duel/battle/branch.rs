//! Follow-ups that depend on ownership, a post-damage selection or a board transition.
use super::*;
use crate::combat::{
    Distribution,
    Effect::{self, *},
    Technique::*,
};

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn effect_steps(
        &mut self,
        rule: Effect,
        mut x: u16,
        blocked: bool,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let a = entity_index(source);
        let d = entity_index(target);
        let next = self.turn.number.saturating_add(1);
        let own = self.members(seat, ZoneKind::Bench).to_vec();
        let bench = self.members(other, ZoneKind::Bench).to_vec();
        let hand = self.members(seat, ZoneKind::Hand).to_vec();
        let mut min = 1;
        let mut max = 1;
        let mut chooser = seat;
        let mut follow = SelectEffect(rule, x);
        let mut options = vec![];
        match rule {
            WaterBack | CallClefairy | MixedTeam | RestoreDeck | ReviveDragon | HideItem
            | ForceBench | TopBench | FindMisty | TopDiscard | FindFennel | FindFire | FindDark
            | CallLillie | HideCard | CallGreen | GearBack | Revive | FindSwitch | TopCharge
            | TopBottom | SteelBack | TopDraw | CallBug | CallFrog | StripHand | ReviveWater
            | ReviveName | MatchColor | TopShuffle | PoisonCharge | MixedEnergy | StripGear
            | CallBattery | FindLightning | TrainerBack | CallFamily | HideSupport | FindGrass
            | WaterDeck | GrassBack => return self.card_search(rule, x, 0),
            CallGrass => {
                let count = self.heads_count(seat, 2)?;
                if count > 0 {
                    return self.card_search(rule, count, 0);
                }
            }
            OrderOther | OrderOwn => {
                return self.order_top(if rule == OrderOther { other } else { seat }, 0, x);
            }
            StackTwo => {
                let list = self.members(seat, ZoneKind::Deck).to_vec();
                if !list.is_empty() {
                    for &id in &list {
                        self.known[entity_index(id)] = SeatMask::one(seat);
                    }
                    let mut opts = list;
                    opts.sort_by_key(|&id| self.definition(id).ok());
                    let n = (opts.len() as u16).min(2);
                    return self.choose_effect(seat, StackCards, opts, n, n);
                }
            }
            GrowOne | GrowDark | GrowBench => {
                return self.grow(
                    rule,
                    u128::MAX,
                    match rule {
                        GrowOne => 1,
                        GrowDark => 2,
                        _ => 8,
                    },
                );
            }
            Regress | RegressAll | RegressDeck => return self.regress(other, rule),
            RegressOne => {
                options = self
                    .in_play(other)
                    .into_iter()
                    .filter(|&id| self.evolution.has_layers(id))
                    .collect()
            }
            Redraw => self.redraw(other, x.into(), false)?,
            RefreshEqual => self.redraw(seat, self.members(other, ZoneKind::Hand).len(), false)?,
            RefreshBench => self.redraw(seat, own.len() + bench.len(), false)?,
            RefreshSix | DrawFresh => self.redraw(seat, x.into(), rule == DrawFresh)?,
            Thirty if hand.len() == 30 => {
                self.combat.owed[index(seat)] += 2;
                self.redraw(seat, 0, false)?;
            }
            SleepDraw => {
                self.inflict_status(source, SLEEP)?;
                self.take_top(
                    seat,
                    usize::from(x).saturating_sub(hand.len()),
                    ZoneKind::Hand,
                )?;
            }
            FindByBench if !own.is_empty() => {
                if self.open_targets(Find(own.len() as u16, 9), false)? {
                    return Ok(());
                }
            }
            RedrawSide => options = vec![source, target],
            MayShuffle | MayCollect | MayScoop | MayDraw | MayFive => {
                options = vec![source];
                min = 0;
            }
            MayForce if !blocked && !bench.is_empty() => {
                options = vec![target];
                min = 0;
            }
            MayShift if !blocked && !bench.is_empty() => {
                options = self.attached(other, target);
                min = 0;
            }
            MayZap if self.of_type(seat, source, 1).len() >= 2 => {
                options = vec![source];
                min = 0;
            }
            WashBench if self.attached(seat, source).len() >= 3 => {
                options = vec![source];
                min = 0;
            }
            ReturnStage if !blocked && self.pokemon(target)?.stage == 2 => {
                options = self.attached(other, target);
                min = 0;
                max = x;
            }
            Refresh | TossDraw => {
                min = u16::from(rule == TossDraw);
                max = if rule == Refresh { 60 } else { 1 };
                options = hand;
                if options.is_empty() {
                    self.take_top(seat, x.into(), ZoneKind::Hand)?;
                }
            }
            ReturnHand => {
                chooser = other;
                options = self.members(other, ZoneKind::Hand).to_vec();
                min = x;
                max = x;
            }
            MillRecover => {
                let n = 3.min(self.members(seat, ZoneKind::Deck).len());
                options = self.members(seat, ZoneKind::Deck)[..n].to_vec();
                self.take_top(seat, n, ZoneKind::Discard)?;
                options.retain(|&id| {
                    self.members(seat, ZoneKind::Discard).contains(&id) && self.can_reclaim(id)
                });
            }
            FindOrDrop => {
                if self.flip(seat)? {
                    if self.open_targets(Find(1, 9), false)? {
                        return Ok(());
                    }
                } else {
                    options = hand;
                }
            }
            DropWater | DropFire | DropEx if !blocked => {
                options = match rule {
                    DropWater => self.of_type(other, target, 5),
                    DropFire => self.of_type(other, target, 4),
                    _ if self.pokemon(target)?.prizes >= 2 => self.attached(other, target),
                    _ => vec![],
                };
                follow = Remove(1, false);
            }
            StripTwo => {
                options = self
                    .in_play(other)
                    .into_iter()
                    .flat_map(|id| self.equipped(id))
                    .collect();
                min = 0;
                max = 2;
            }
            StripAllSpecial => {
                for id in self.in_play(other) {
                    if !self.guard_effects(source, id)? {
                        self.strip_special(other, id)?;
                    }
                }
            }
            ZapStrip => {
                if self.flip(seat)? && !blocked {
                    self.inflict_status(target, PARALYSIS)?;
                    options = self.attached(other, target);
                    follow = Remove(1, false);
                }
            }
            LuckyShuffle => {
                let n = self.consecutive(seat)?;
                if !blocked && n > 0 {
                    options = self.attached(other, target);
                    min = n;
                    max = n;
                }
            }
            FightMill => self.take_top(
                other,
                self.typed_units(seat, source, 0)?.into(),
                ZoneKind::Discard,
            )?,
            ElectricPrize => {
                let left = 6u16.saturating_sub(self.members(other, ZoneKind::Prize).len() as u16);
                return self.distribute(Distribution {
                    left,
                    from: ZoneKind::Discard,
                    energy: 1,
                    optional: true,
                    bench: false,
                    same: false,
                    host: None,
                    own: false,
                });
            }
            DropLightning => {
                options = self
                    .in_play(seat)
                    .into_iter()
                    .flat_map(|id| self.of_type(seat, id, 1))
                    .collect();
                min = x;
                max = x;
            }
            PayFire | PayBench | PayBounce | PaySwitch | PayLightning | PayTarget | PayDisable
            | PayPair | PayShield | RocketTrash => {
                options = match rule {
                    PayFire => self.of_type(seat, source, 4),
                    PayLightning => self.of_type(seat, source, 1),
                    RocketTrash => self
                        .attached(seat, source)
                        .into_iter()
                        .filter(|&id| {
                            matches!(
                                self.card_rule(id),
                                Ok(CardRules::Special(special::Special::Rocket))
                            )
                        })
                        .collect(),
                    _ => self.attached(seat, source),
                };
                min = if matches!(rule, PaySwitch | PayDisable | RocketTrash) {
                    1
                } else {
                    2
                };
                max = min;
                if options.is_empty() && rule != RocketTrash {
                    return self.attack_cards(rule, x, &[]);
                }
            }
            MutualBench | EarlyShuffle => options = bench,
            LuckyBench if self.flip(seat)? => options = bench,
            LimitBench if bench.len() > 3 => {
                options = bench;
                max = 3;
                min = 3;
            }
            ScoopBench | ShuffleBench => options = own,
            ShiftBench | ShiftRocket | ShiftMarks => {
                options = own
                    .into_iter()
                    .filter(|&id| {
                        self.damage[entity_index(id)] > 0
                            && (rule != ShiftRocket
                                || self
                                    .definition(id)
                                    .ok()
                                    .and_then(|id| self.pool.name(id))
                                    .is_some_and(|s| s.starts_with("火箭队的")))
                    })
                    .collect()
            }
            Scoop => self.remove_stack(seat, source, ZoneKind::Hand, true)?,
            LuckyScoop if self.flip(seat)? && !blocked => {
                self.remove_stack(other, target, ZoneKind::Hand, true)?
            }
            SelfTrash => self.remove_stack(seat, source, ZoneKind::Discard, true)?,
            NewTrash if !blocked => self.remove_stack(other, target, ZoneKind::Discard, true)?,
            StunShuffle | ShuffleBoth | ShuffleFind => {
                if rule == StunShuffle && !blocked {
                    self.inflict_status(target, PARALYSIS)?;
                }
                if rule == ShuffleBoth && !blocked {
                    self.remove_stack(other, target, ZoneKind::Deck, true)?;
                    self.shuffle_stack(other)?;
                    self.combat.self_first = true;
                }
                self.remove_stack(seat, source, ZoneKind::Deck, true)?;
                if rule == ShuffleFind {
                    if self.open_targets(Find(x, 9), false)? {
                        return Ok(());
                    }
                } else {
                    self.shuffle_stack(seat)?;
                }
            }
            ForceSleep | ForceHit | GustSleep | GustStun if !blocked => {
                if matches!(rule, ForceSleep | ForceHit) {
                    chooser = other;
                }
                options = bench;
            }
            NeutralTarget | PierceTarget | PiercePair | WoundedBench | BenchEx | TargetMarks
            | TargetPower | OwnMarks | BenchMarks | PrizeBench | WingBench => {
                options = match rule {
                    WoundedBench => bench
                        .into_iter()
                        .filter(|&id| self.damage[entity_index(id)] > 0)
                        .collect(),
                    BenchEx => bench
                        .into_iter()
                        .filter(|&id| self.pokemon(id).is_ok_and(|p| p.prizes >= 2))
                        .collect(),
                    BenchMarks | PrizeBench | WingBench => bench,
                    _ => self.in_play(other),
                };
                if rule == PiercePair {
                    min = 2;
                    max = 2;
                }
                x = x.saturating_mul(match rule {
                    TargetPower => self.energy_total(seat, source)?,
                    OwnMarks => self.damage[a] / 10,
                    PrizeBench => 6 - self.members(other, ZoneKind::Prize).len() as u16,
                    WingBench => self
                        .members(seat, ZoneKind::Discard)
                        .iter()
                        .filter(|&&id| {
                            self.pokemon(id)
                                .is_ok_and(|p| p.attacks.iter().any(|m| m.name == "团结之翼"))
                        })
                        .count() as u16,
                    _ => 1,
                });
                follow = SelectedDamage(rule, x);
            }
            Pin | PinHurt => {
                if !blocked {
                    self.pin_hp(target, if rule == PinHurt { 10 } else { x })?;
                }
                if rule == PinHurt {
                    self.friendly_strike(seat, source, x)?;
                }
            }
            PinTarget => options = self.in_play(other),
            KoSix => {
                options = self
                    .in_play(other)
                    .into_iter()
                    .filter(|&id| self.damage[entity_index(id)] == 60)
                    .collect()
            }
            CoinBasic => {
                if self.flip(seat)? {
                    if !blocked && self.pokemon(target)?.stage == 0 {
                        self.instant_ko(target)?;
                    }
                } else {
                    options = bench
                        .into_iter()
                        .filter(|&id| self.pokemon(id).is_ok_and(|p| p.stage == 0))
                        .collect();
                }
            }
            LuckyKo => {
                self.friendly_strike(seat, source, x)?;
                if self.flip(seat)? && !blocked {
                    self.instant_ko(target)?;
                }
            }
            BenchPlace => options = bench,
            PlaceRest => {
                self.combat.conditions[a].block_attack = next.saturating_add(1);
                if self.open_targets(PlaceGroup(x, 1), blocked)? {
                    return Ok(());
                }
            }
            GrassMarks => {
                let n = self
                    .members(seat, ZoneKind::Discard)
                    .iter()
                    .filter(|&&id| self.match_energy(id, 3))
                    .count() as u16;
                if n > 0 {
                    options = self.in_play(other);
                    follow = SelectEffect(rule, n * x);
                }
            }
            FamilyMarks => {
                let n = self
                    .in_play(seat)
                    .iter()
                    .filter(|&&id| {
                        self.definition(id).ok().and_then(|id| self.pool.name(id)) == Some("一家鼠")
                    })
                    .count() as u16;
                for id in self.in_play(other) {
                    if !self.guard_effects(source, id)? && n > 0 {
                        self.hit(id, n * 10)?;
                    }
                }
            }
            AbilityMarks => {
                for owner in [seat, other] {
                    for id in self.in_play(owner) {
                        if self.pokemon(id)?.ability_name.is_some()
                            && (owner == seat || !self.guard_effects(source, id)?)
                        {
                            self.hit(id, x * 10)?;
                        }
                    }
                }
            }
            HealAllBench => {
                for id in own {
                    self.restore_hp(id, x)?;
                }
            }
            BothSpread | AllHurtSpread => {
                for id in own {
                    if rule == BothSpread || self.damage[entity_index(id)] > 0 {
                        self.friendly_strike(seat, id, x)?;
                    }
                }
                for id in bench {
                    if rule == BothSpread || self.damage[entity_index(id)] > 0 {
                        self.bench_strike(seat, id, x)?;
                    }
                }
            }
            Balloons => {
                for id in self.in_play(seat) {
                    if self.balloon(id) {
                        self.friendly_strike(seat, id, 30)?;
                    }
                }
            }
            RecoilMarks => self.friendly_strike(seat, source, self.damage[a])?,
            BurnRecoil => {
                self.friendly_strike(seat, source, x)?;
                if !blocked {
                    self.inflict_status(target, BURN)?;
                }
            }
            ConfusionPlus if !blocked => {
                self.inflict_status(target, CONFUSION)?;
                self.combat.conditions[d].confusion_hit = x;
            }
            Threshold | GuardColor | GuardAbility | ResistEvolution => {
                self.combat.conditions[a].defense = Some((next, rule, x))
            }
            RetreatPlus if !blocked => self.combat.conditions[d].retreat_plus = next,
            AttackPlus if !blocked => self.combat.conditions[d].attack_plus = Some((next, x)),
            Fang => self.combat.conditions[a].fang = next.saturating_add(1),
            SwordDance => self.combat.conditions[a].repeat = Some((next.saturating_add(1), 1, x)),
            Doom | DrainDoom => {
                if rule == DrainDoom {
                    self.discard_for_attack(seat, &self.attached(seat, source))?;
                }
                if !blocked {
                    self.combat.conditions[d].doom = next;
                }
            }
            NewDrop => {
                let n = if self.evolution.just_evolved(source, self.turn.number) {
                    3
                } else {
                    1
                };
                if self.open_targets(DiscardHand(n), false)? {
                    return Ok(());
                }
            }
            _ => return self.later_effect(rule, x, blocked),
        }
        if !options.is_empty() {
            max = max.min(options.len() as u16);
            return self.choose_effect(chooser, follow, options, min.min(max), max);
        }
        self.knockouts(false)
    }

    pub(super) fn strip_special(&mut self, owner: SeatId, host: EntityId) -> Result<(), DuelError> {
        let cards = self
            .attached(owner, host)
            .into_iter()
            .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Special(_))))
            .collect::<Vec<_>>();
        self.discard_energy(owner, &cards)
    }
    pub(super) fn balloon(&self, id: EntityId) -> bool {
        matches!(
            self.definition(id).ok().and_then(|id| self.pool.name(id)),
            Some("飘飘球" | "随风球")
        )
    }
}
