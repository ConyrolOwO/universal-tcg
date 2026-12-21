//! Abilities that reveal a private group, choose a second target or let the
//! opponent make a choice. The same bound handles as attack targets are used.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn extra_options(
        &self,
        seat: SeatId,
        options: &mut Vec<Decision>,
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        let active = self.active(seat)?;
        let hand = self.members(seat, ZoneKind::Hand);
        let deck = self.members(seat, ZoneKind::Deck);
        let bench = self.members(seat, ZoneKind::Bench);
        let foes = self.members(other, ZoneKind::Bench);
        let can_force_active =
            !foes.is_empty() && self.pokemon(self.active(other)?)?.ability != GuardAbilities;
        let room = bench.len() < self.bench_limit(seat);
        if room && self.pokemon(self.active(other)?)?.ability != Glare {
            for &source in hand {
                if let CardRules::Pokemon(p) = self.card_rule(source)? {
                    let allowed = match p.ability {
                        InstantBench(0) => {
                            self.members(seat, ZoneKind::Prize).len()
                                > self.members(other, ZoneKind::Prize).len()
                        }
                        InstantBench(1) => self
                            .field_cards(other)
                            .any(|card| self.pokemon(card).is_ok_and(|p| p.stage == 2)),
                        _ => false,
                    };
                    if allowed {
                        options.push(Decision::Ability {
                            source,
                            target: source,
                        });
                    }
                }
            }
        }
        for source in self.field_cards(seat) {
            let rule = self.pokemon(source)?.ability;
            if !rule.repeatable() && self.ability_turn[entity_index(source)] == self.turn.number {
                continue;
            }
            let mut add = |target| options.push(Decision::Ability { source, target });
            match rule {
                PeekBoth if !deck.is_empty() || !self.members(other, ZoneKind::Deck).is_empty() => {
                    add(source)
                }
                Force(0) if can_force_active => add(source),
                Force(1) if source == active && can_force_active => add(source),
                Force(2) => bench.iter().copied().for_each(add),
                Force(3)
                    if foes
                        .iter()
                        .any(|&id| self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities)) =>
                {
                    add(source)
                }
                Bird(code)
                    if self.energy_in(seat, ZoneKind::Hand, code).is_some()
                        && self.hand_energy_allowed(source)
                        && [(2, "火焰鸟"), (3, "急冻鸟"), (4, "闪电鸟")]
                            .iter()
                            .all(|&(c, name)| c == code || self.has_in_play(seat, name)) =>
                {
                    add(source)
                }
                BurnCost(code) if self.energy_in(seat, ZoneKind::Hand, code).is_some() => {
                    add(self.active(other)?)
                }
                PassFire => {
                    for &id in bench {
                        for card in self.attached(seat, id) {
                            if matches!(
                                self.provided_energy(seat, id, card),
                                Ok(Element::Wild | Element::Fire)
                            ) {
                                add(card);
                            }
                        }
                    }
                }
                ReturnBasic(max) if room && source == active => {
                    for &id in self.members(seat, ZoneKind::Discard) {
                        if self.pool.is_basic_pokemon(self.definition(id)?)
                            && self.pokemon(id)?.hp <= max
                        {
                            add(id);
                        }
                    }
                }
                DrawLightning(n) if !deck.is_empty() && hand.len() < n.into() => {
                    for card in self.attached(seat, source) {
                        if self.energy_element(card).ok() == Some(Element::Lightning) {
                            add(card);
                        }
                    }
                }
                DrawBottom(n) if hand.len() <= n.into() => hand.iter().copied().for_each(add),
                EnergyChoice(mode) => {
                    if mode == 0
                        && !self
                            .field_cards(seat)
                            .any(|id| self.hand_energy_allowed(id))
                    {
                        continue;
                    }
                    let zone = if mode == 0 {
                        ZoneKind::Hand
                    } else {
                        ZoneKind::Discard
                    };
                    for &id in self.members(seat, zone) {
                        if matches!(self.card_rule(id)?, CardRules::Energy(_)) {
                            add(id);
                        }
                    }
                }
                Salvage(_) if self.blocks_recovery(seat) => continue,
                Depart(_)
                | Revert
                | JanineDraw(_)
                | Tail
                | Turbo(_)
                | Slime
                | Search(_, 37..=41) => self.special_options(seat, source, rule, &mut add)?,
                Search(_, mode @ (23 | 24 | 32)) if self.can_charge(seat, mode) => add(source),
                Search(_, mode) if !deck.is_empty() => match mode {
                    10 if self.pokemon(active)?.ability != Festival => continue,
                    11 if self.used_named(seat, "音速搜索") => continue,
                    14..=24 | 31..=33 | 35.. => continue,
                    25 if !self.can_charge(seat, mode) => continue,
                    28 if source != active => continue,
                    30 if self.turn.number > 2 || self.used_named(seat, "风扇呼唤") => continue,
                    2 if source == active => continue,
                    3 if source != active => continue,
                    7 if !room => continue,
                    _ => add(source),
                },
                ChargeSelf | ShiftBasic | Prey(_) | AncientPoison | GoldFire(_) | Salvage(_)
                | Nest => self.transfer_options(seat, source, rule, &mut add)?,
                _ => self.action_options(seat, source, rule, &mut add)?,
            }
        }
        Ok(())
    }

    pub(super) fn offer_ability(
        &mut self,
        chooser: SeatId,
        source: EntityId,
        rule: Ability,
        options: Vec<EntityId>,
        min: u16,
        max: u16,
    ) -> Result<(), DuelError> {
        self.turn.phase = Phase::AbilityChoice(source, rule);
        let blind = matches!(rule, AfterDamage(6) | Arrival(29));
        self.offer(
            chooser,
            DuelWindow::AttackChoice,
            ChoiceSchema::Set {
                min,
                max: max.min(options.len() as u16),
            },
            options
                .into_iter()
                .enumerate()
                .map(|(i, id)| {
                    if blind {
                        Decision::BlindCard(id, i as u16)
                    } else {
                        Decision::AttackChoice(id)
                    }
                })
                .collect(),
        )
    }
    pub(super) fn ability_switch(
        &mut self,
        seat: SeatId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let active = self.active(seat)?;
        self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[active])?;
        self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[target])
    }
    pub(super) fn resolve_extra(
        &mut self,
        seat: SeatId,
        source: EntityId,
        target: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match rule {
            PeekBoth => {
                for owner in [other, seat] {
                    if let Some(&card) = self.members(owner, ZoneKind::Deck).first() {
                        self.events.push(Notice {
                            event: DuelEvent::CardsRevealed {
                                cards: vec![self.definition(card)?],
                            },
                            viewers: SeatMask::one(seat),
                        });
                    }
                }
            }
            Force(mode) => {
                if mode == 2 {
                    self.ability_switch(seat, target)?;
                }
                if mode == 3 && !self.flip(seat)? {
                    return Ok(());
                }
                // The forced-switch effects act on the Active. The targeted
                // variant instead selects one opposing Benched Pokémon.
                if mode != 3 && self.pokemon(self.active(other)?)?.ability == GuardAbilities {
                    return Ok(());
                }
                let cards = self
                    .members(other, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .filter(|&id| {
                        mode != 3 || self.pokemon(id).is_ok_and(|p| p.ability != GuardAbilities)
                    })
                    .collect::<Vec<_>>();
                if !cards.is_empty() {
                    self.offer_ability(
                        if mode == 3 { seat } else { other },
                        source,
                        rule,
                        cards,
                        1,
                        1,
                    )?;
                }
            }
            Bird(code) | BurnCost(code) => {
                let card = self
                    .energy_in(seat, ZoneKind::Hand, code)
                    .ok_or(DuelError::InvalidChoice)?;
                if matches!(rule, Bird(_)) {
                    self.attach_basic(seat, ZoneKind::Hand, card, source)?;
                } else {
                    self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[card])?;
                    self.inflict_status(target, BURN)?;
                }
            }
            PassFire => self.shift_energy(seat, target, self.active(seat)?)?,
            ReturnBasic(_) => {
                self.move_cards(seat, ZoneKind::Discard, ZoneKind::Bench, &[target])?
            }
            InstantBench(_) => self.move_cards(seat, ZoneKind::Hand, ZoneKind::Bench, &[source])?,
            DrawLightning(n) | DrawBottom(n) => {
                if matches!(rule, DrawBottom(_)) {
                    self.move_cards(seat, ZoneKind::Hand, ZoneKind::Deck, &[target])?;
                    self.known[entity_index(target)] = SeatMask::EMPTY;
                } else {
                    self.discard_energy(seat, &[target])?;
                }
                self.take_top(
                    seat,
                    usize::from(n).saturating_sub(self.members(seat, ZoneKind::Hand).len()),
                    ZoneKind::Hand,
                )?;
            }
            EnergyChoice(mode) => {
                let recipients = self
                    .field_cards(seat)
                    .filter(|&id| mode != 0 || self.hand_energy_allowed(id))
                    .collect();
                self.offer_ability(seat, target, rule, recipients, 1, 1)?
            }
            Depart(_) | Revert | JanineDraw(_) | Tail | Turbo(_) | Slime | Search(_, 37..=41) => {
                return self.resolve_special(seat, source, target, rule);
            }
            Search(max, mode @ 20..) => return self.open_charge(seat, source, max, mode),
            ChargeSelf | ShiftBasic | Prey(_) | AncientPoison | GoldFire(_) | Salvage(_) | Nest => {
                return self.transfer_action(seat, source, target, rule);
            }
            Search(max, mode) => {
                if mode == 1 && !self.flip(seat)? {
                    return Ok(());
                }
                let limit = match mode {
                    13 => 1,
                    3 => 6,
                    9 => 2,
                    _ => CARDS,
                };
                let mut cards = vec![];
                for card in self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .take(limit)
                    .copied()
                    .collect::<Vec<_>>()
                {
                    self.known[entity_index(card)] = SeatMask::one(seat);
                    let printed = self.card_rule(card)?;
                    let matches = match mode {
                        0 => self.printed_name(card)? == "坂木的领导力",
                        1 => matches!(printed, CardRules::Pokemon(_)),
                        2 => matches!(printed, CardRules::Energy(Element::Metal)),
                        3 => matches!(printed, CardRules::Supporter),
                        4 => {
                            matches!(printed,CardRules::Pokemon(p) if p.element==Element::Metal && p.evolves_from.is_some())
                        }
                        5 => self.printed_name(card)? == "阿响的冒险",
                        6 => {
                            matches!(printed, CardRules::Pokemon(_))
                                && self.printed_name(card)?.starts_with("竹兰的")
                        }
                        7 => {
                            matches!(printed,CardRules::Pokemon(p) if p.element==Element::Lightning && p.evolves_from.is_none())
                        }
                        8 => matches!(printed, CardRules::Energy(Element::Lightning)),
                        9 | 10 | 11 | 13 => true,
                        12 => matches!(printed, CardRules::Stadium(_)),
                        14 => matches!(
                            printed,
                            CardRules::Stadium(_)
                                | CardRules::Tool(_)
                                | CardRules::Supporter
                                | CardRules::Item
                                | CardRules::Fossil(_)
                        ),
                        15 => matches!(printed, CardRules::Energy(Element::Fire)),
                        16 => matches!(printed, CardRules::Energy(Element::Darkness)),
                        17 => self.printed_name(card)? == "缠红鹤",
                        18 => matches!(printed, CardRules::Tool(_)),
                        19 => matches!(printed, CardRules::Energy(Element::Fighting)),
                        _ => false,
                    };
                    if matches {
                        cards.push(card);
                    }
                }
                if cards.is_empty() {
                    self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
                } else {
                    if mode != 9 {
                        cards.sort_by_key(|&id| self.definition(id).ok());
                    }
                    let max = if mode == 7 {
                        max.min(
                            self.bench_limit(seat)
                                .saturating_sub(self.members(seat, ZoneKind::Bench).len())
                                as u16,
                        )
                    } else {
                        max
                    };
                    self.offer_ability(
                        seat,
                        source,
                        rule,
                        cards,
                        u16::from(matches!(mode, 9..=11)),
                        max,
                    )?;
                }
            }
            _ => return self.resolve_action(seat, source, target, rule),
        }
        Ok(())
    }
    pub(in crate::duel) fn resume_ability(
        &mut self,
        source: EntityId,
        rule: Ability,
        decisions: &[Decision],
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        if matches!(rule, Delivery | SlimeChoice | StatusChoice | Lucky) {
            return self.resume_mode(seat, source, rule, decisions);
        }
        let cards = decisions
            .iter()
            .map(|d| match d {
                Decision::AttackChoice(id) | Decision::BlindCard(id, _) => Ok(*id),
                _ => Err(DuelError::InvalidChoice),
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.turn.phase = Phase::Main;
        match (rule, cards.as_slice()) {
            (
                Depart(3)
                | Turbo(_)
                | TurboDiscard
                | Lifeboat
                | Arrival(26..=29)
                | Search(_, 37..=41),
                _,
            ) => return self.resume_special(seat, source, rule, &cards),
            (AfterDamage(mode), _) => return self.resume_response(other, source, mode, &cards),
            (Search(_, mode @ 20..), _) => return self.choose_charge(seat, source, mode, &cards),
            (EnergyChoice(mode), [id]) => self.attach_basic(
                seat,
                if mode == 0 {
                    ZoneKind::Hand
                } else {
                    ZoneKind::Discard
                },
                source,
                *id,
            )?,
            (Force(mode), [id]) => {
                self.ability_switch(other, *id)?;
                if mode == 3 {
                    self.inflict_status(*id, crate::combat::CONFUSION)?;
                }
            }
            (Search(_, 9), [id]) => {
                let remaining = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .take(2)
                    .copied()
                    .find(|card| card != id);
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &[*id])?;
                if let Some(card) = remaining {
                    self.known[entity_index(card)] = SeatMask::EMPTY;
                    let zone = self.zones.get(seat, ZoneKind::Deck).unwrap();
                    let slot = self.members(seat, ZoneKind::Deck).len() as u16 - 1;
                    self.world.move_entity(
                        card,
                        Location { zone, slot },
                        IncarnationChange::Preserve,
                    )?;
                }
            }
            (Search(_, mode), _) => {
                match mode {
                    10 | 11 => self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &cards)?,
                    13 => {
                        if let Some(&id) = self.members(seat, ZoneKind::Deck).first() {
                            self.known[entity_index(id)] = SeatMask::EMPTY;
                        }
                        return self.move_cards(seat, ZoneKind::Deck, ZoneKind::Discard, &cards);
                    }
                    15 | 16 => return self.distribute_charge(seat, mode, &cards),
                    19 => self.move_cards(seat, ZoneKind::Deck, ZoneKind::Discard, &cards)?,
                    2 | 8 => {
                        for &card in &cards {
                            self.attach_basic(seat, ZoneKind::Deck, card, source)?;
                        }
                    }
                    7 => self.move_cards(seat, ZoneKind::Deck, ZoneKind::Bench, &cards)?,
                    _ => {
                        for &card in &cards {
                            self.known[entity_index(card)] = ALL;
                        }
                        self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &cards)?;
                    }
                }
                self.trainer_shuffle(self.zones.get(seat, ZoneKind::Deck).unwrap())?;
            }
            _ => return self.resume_extra(seat, source, rule, &cards),
        }
        Ok(())
    }
}
