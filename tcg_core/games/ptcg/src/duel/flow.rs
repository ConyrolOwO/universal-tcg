use super::*;
use crate::printed::Element;

impl<'p, R: SetupRandom> Duel<'p, R> {
    pub(super) fn advance_phase(&mut self) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        if matches!(self.turn.phase, Phase::Main) && self.offer_tool_cut(false)? {
            return Ok(());
        }
        if matches!(self.turn.phase, Phase::Main) && self.offer_bench_cut(false)? {
            return Ok(());
        }
        if matches!(self.turn.phase, Phase::Main) && self.resolve_main_knockouts()? {
            return Ok(());
        }
        if matches!(self.turn.phase, Phase::Main) && self.offer_arrival(seat)? {
            return Ok(());
        }
        match self.turn.phase {
            Phase::Main => self.offer(
                seat,
                DuelWindow::Main,
                ChoiceSchema::Option,
                self.main_options(seat)?,
            )?,
            Phase::ItemCost(source) => self.open_item_cost(seat, source)?,
            Phase::ResolveItem => self.resolve_item()?,
            Phase::BenchCut(_) => return Err(DuelError::InvalidWorld),
            Phase::ItemSearch(_) | Phase::StadiumChoice(_) | Phase::EquipmentChoice(_) => {
                return Err(DuelError::InvalidWorld);
            }
            Phase::RetreatEnergy { active, cost, .. } => {
                // Choose one card at a time when Energy can pay several units.
                // A final multi-unit card may exceed the unpaid retreat cost.
                let count = if usize::from(self.energy_total(seat, active)?)
                    > self.attached(seat, active).len()
                {
                    1
                } else {
                    cost
                };
                let choices = self
                    .attached(seat, active)
                    .into_iter()
                    .map(Decision::Energy)
                    .collect();
                self.offer(seat, DuelWindow::RetreatCost, exact(count), choices)?;
            }
            Phase::AfterAttack(_) | Phase::AbilityChoice(..) | Phase::Tiebreak => {
                return Err(DuelError::InvalidWorld);
            }
            Phase::Prizes(seat, count) => {
                let choices = self
                    .members(seat, ZoneKind::Prize)
                    .iter()
                    .enumerate()
                    .map(|(position, &card)| Decision::Prize {
                        card,
                        position: position as u16,
                    })
                    .collect();
                self.offer(seat, DuelWindow::Prizes, exact(count), choices)?;
            }
            Phase::Promote(defender) => {
                let choices = self
                    .members(defender, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .map(Decision::Promote)
                    .collect();
                self.offer(defender, DuelWindow::Promote, ChoiceSchema::Option, choices)?;
            }
            Phase::Checkup => {
                let active = self.active(seat)?;
                if std::mem::take(
                    &mut self.combat.conditions[entity_index(active)].festival_pending,
                ) && self.festival_in_play(active)?
                {
                    let mut second = self.main_options(seat)?;
                    second.retain(|choice| {
                        matches!(choice, Decision::Attack { .. } | Decision::EndTurn)
                    });
                    if second
                        .iter()
                        .any(|choice| matches!(choice, Decision::Attack { .. }))
                    {
                        self.turn.phase = Phase::Main;
                        return self.offer(seat, DuelWindow::Main, ChoiceSchema::Option, second);
                    }
                }
                if self.offer_end_draw(seat)? {
                    return Ok(());
                }
                if self.offer_hourglass(seat)? {
                    return Ok(());
                }
                self.check_conditions(seat)?;
            }
            Phase::NextTurn => {
                self.turn.number = self
                    .turn
                    .number
                    .checked_add(1)
                    .ok_or(DuelError::CounterExhausted)?;
                self.turn.actor = opponent(seat);
                self.turn.phase = Phase::Draw;
                self.turn.attached = false;
                self.combat.history.equipped = 0;
                self.turn.retreated = false;
                self.turn.supported = false;
                self.turn.stadium_played = false;
                self.turn.stadium_used = false;
                self.turn.rocket_supporter = false;
                self.turn.hourglass_used = false;
            }
            Phase::Draw => {
                self.emit(DuelEvent::TurnStarted {
                    seat,
                    turn: self.turn.number,
                });
                if let Some(&card) = self.members(seat, ZoneKind::Deck).first() {
                    self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &[card])?;
                    self.turn.phase = Phase::Main;
                } else {
                    self.finish(opponent(seat), WinReason::DeckOut);
                }
            }
            Phase::Finished(_) => unreachable!("finished duel does not advance"),
        }
        Ok(())
    }

    pub(super) fn accept(&mut self, seat: SeatId, decisions: &[Decision]) -> Result<(), DuelError> {
        match (self.turn.phase, decisions) {
            (Phase::BenchCut(resolving), choices) => {
                self.resolve_bench_cut(seat, resolving, choices)?
            }
            (Phase::Main, [Decision::Bench(card)]) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Bench, &[*card])?;
                self.arrival_ability(seat, *card, false)?;
            }
            (Phase::Main, [Decision::Equip { card, target }]) => {
                self.equip(seat, *card, *target)?;
                self.combat.history.equipped |= 1u128 << target.0;
            }
            (Phase::Main, [Decision::Evolve { card, target }]) => {
                self.evolve(seat, *card, *target)?
            }
            (Phase::Main, [Decision::Attach { card, target }]) => {
                let end =
                    self.combat.conditions[entity_index(*target)].short_turn == self.turn.number;
                self.attach_energy(seat, ZoneKind::Hand, *card, *target)?;
                self.turn.attached = true;
                if end {
                    self.turn.phase = Phase::Checkup;
                }
            }
            (Phase::Main, [Decision::Ability { source, target }]) => {
                self.activate_ability(seat, *source, *target)?;
            }
            (Phase::Main, [Decision::Retreat { source, target }]) => {
                let cost = self.retreat_cost(seat, *source)?;
                if cost == 0 {
                    self.retreat(seat, *source, *target, &[])?;
                } else {
                    self.turn.phase = Phase::RetreatEnergy {
                        active: *source,
                        target: *target,
                        cost,
                    };
                }
            }
            (Phase::Main, [Decision::Attack { source, index }]) => {
                let attacker = if self.members(seat, ZoneKind::Bench).contains(source)
                    && self
                        .pokemon(*source)?
                        .attacks
                        .get(*index as usize)
                        .is_some_and(|m| {
                            matches!(
                                m.technique,
                                crate::combat::Technique::Printed(
                                    crate::combat::Effect::BenchAttack,
                                    _
                                )
                            )
                        }) {
                    *source
                } else {
                    self.active(seat)?
                };
                if self.festival_in_play(attacker)? {
                    let state = &mut self.combat.conditions[entity_index(attacker)];
                    state.festival_pending = state.festival_attack != self.turn.number;
                    state.festival_attack = self.turn.number;
                }
                self.attack(seat, attacker, Self::attack_code(attacker, *source, *index))?
            }
            (Phase::Main, [Decision::PlayStadium(id)]) => self.play_stadium(seat, *id)?,
            (Phase::Main, [Decision::UseStadium(id)]) => self.use_stadium(seat, *id)?,
            (Phase::StadiumChoice(kind), choices) => self.resolve_stadium(seat, kind, choices)?,
            (Phase::EquipmentChoice(kind), choices) => {
                self.resolve_equipment(seat, kind, choices)?
            }
            (Phase::Main, [Decision::DiscardFossil { card, replacement }]) => {
                self.discard_fossil(seat, *card, *replacement)?;
            }
            (Phase::Main, [Decision::PlayItem(source)]) => {
                let source = self
                    .world
                    .bind_entity(*source)
                    .ok_or(DuelError::InvalidWorld)?;
                self.turn.phase = Phase::ItemCost(source);
            }
            (Phase::ItemSearch(ticket), decisions) => self.resume_item(seat, ticket, decisions)?,
            (Phase::ResolveItem, [Decision::TrainerAnswer(value)]) => {
                self.answer_question(*value)?
            }
            (Phase::ResolveItem, [Decision::ItemPayment(_), ..]) => self.pay_copy(decisions)?,
            (Phase::AbilityChoice(source, rule), decisions) => {
                self.resume_ability(source, rule, decisions)?
            }
            (Phase::Main, [Decision::EndTurn]) => self.turn.phase = Phase::Checkup,
            (
                Phase::RetreatEnergy {
                    active,
                    target,
                    cost,
                },
                decisions,
            ) => {
                let energy = decisions
                    .iter()
                    .map(|&decision| match decision {
                        Decision::Energy(card) => Ok(card),
                        _ => Err(DuelError::InvalidChoice),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let paid = energy
                    .iter()
                    .map(|&id| self.energy_units(seat, active, id))
                    .sum::<Result<u8, _>>()?;
                if paid < cost {
                    self.discard_energy(seat, &energy)?;
                    self.turn.phase = Phase::RetreatEnergy {
                        active,
                        target,
                        cost: cost - paid,
                    };
                } else {
                    self.retreat(seat, active, target, &energy)?;
                }
            }
            (Phase::AfterAttack(move_rule), decisions) => self.follow_up(move_rule, decisions)?,
            (Phase::Prizes(_, _), decisions) => {
                let prizes = decisions
                    .iter()
                    .map(|&decision| match decision {
                        Decision::Prize { card, .. } => Ok(card),
                        _ => Err(DuelError::InvalidChoice),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.take_prizes(seat, &prizes)?;
            }
            (Phase::Promote(_), [Decision::Promote(card)]) => {
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[*card])?;
                self.emit(DuelEvent::PokemonPromoted {
                    seat,
                    card: self.definition(*card)?,
                });
                self.continue_resolution()?;
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }

    fn main_options(&self, seat: SeatId) -> Result<Vec<Decision>, DuelError> {
        let active = self.active(seat)?;
        let bench = self.members(seat, ZoneKind::Bench);
        let mut options = Vec::new();
        let enemy_rule = self.pokemon(self.active(opponent(seat))?)?.ability;
        for &card in self.members(seat, ZoneKind::Hand) {
            if self.combat.history.seal_special == self.turn.number
                && matches!(
                    self.card_rule(card)?,
                    CardRules::Special(_) | CardRules::Stadium(_)
                )
            {
                continue;
            }
            if self.blocks_ace(seat, card) {
                continue;
            }
            if enemy_rule == abilities::Ability::LockGear
                && matches!(
                    self.card_rule(card)?,
                    CardRules::Item | CardRules::Fossil(_) | CardRules::Tool(_)
                )
            {
                continue;
            }
            if enemy_rule == abilities::Ability::Glare
                && matches!(self.card_rule(card)?, CardRules::Pokemon(p) if p.ability!=abilities::Ability::None)
                && !self
                    .pool
                    .name(self.definition(card)?)
                    .is_some_and(|name| name.starts_with("火箭队的"))
            {
                continue;
            }
            match self.card_rule(card)? {
                CardRules::Tool(_) => options.extend(
                    self.field_cards(seat)
                        .filter(|&id| self.has_tool_slot(id))
                        .map(|target| Decision::Equip { card, target }),
                ),
                CardRules::Stadium(kind) if self.can_play_stadium(seat, *kind)? => {
                    options.push(Decision::PlayStadium(card))
                }
                CardRules::Pokemon(pokemon) => {
                    if self.pool.is_basic_pokemon(self.definition(card)?) {
                        if bench.len() < self.bench_limit(seat) {
                            options.push(Decision::Bench(card));
                        }
                    } else if let Some(name) = pokemon.evolves_from {
                        for &target in std::iter::once(&active).chain(bench) {
                            if self.hand_evolution(card, target, name)? {
                                options.push(Decision::Evolve { card, target });
                            }
                        }
                    }
                }
                CardRules::Energy(_) | CardRules::Special(_) if !self.turn.attached => {
                    options.extend(
                        std::iter::once(&active)
                            .chain(bench)
                            .filter(|&&target| {
                                self.accepts_energy(target, card)
                                    && self.combat.conditions[entity_index(target)].no_energy
                                        != self.turn.number
                            })
                            .map(|&target| Decision::Attach { card, target }),
                    );
                }
                CardRules::Item | CardRules::Fossil(_) | CardRules::Supporter
                    if self.legal_item(seat, card) =>
                {
                    options.push(Decision::PlayItem(card))
                }
                _ => {}
            }
        }
        let attached = self.attached(seat, active);
        let pokemon = self.pokemon(active)?;
        let conditions = self.combat.conditions[entity_index(active)];
        for card in self.field_cards(seat).filter(|&id| self.is_fossil(id)) {
            if card == active && !bench.is_empty() {
                options.extend(bench.iter().map(|&id| Decision::DiscardFossil {
                    card,
                    replacement: Some(id),
                }));
            } else {
                options.push(Decision::DiscardFossil {
                    card,
                    replacement: None,
                });
            }
        }
        if !self.is_fossil(active)
            && conditions.can_retreat(self.turn.number)
            && !self.turn.retreated
            && self.pokemon(self.active(opponent(seat))?)?.ability
                != abilities::Ability::RetreatLock
            && self.energy_total(seat, active)? >= u16::from(self.retreat_cost(seat, active)?)
        {
            options.extend(bench.iter().map(|&target| Decision::Retreat {
                source: active,
                target,
            }));
        }
        if self.attack_allowed(seat, active)? {
            let mut energy = Vec::new();
            for card in attached {
                energy.extend(std::iter::repeat_n(
                    self.provided_energy(seat, active, card)?,
                    usize::from(self.energy_units(seat, active, card)?),
                ));
            }
            if self.crystal_discount(active)? {
                energy.push(Element::Wild);
            }
            for slot in 0..self.equipped(active).count() {
                let index = u16::MAX - slot as u16;
                if let Some(attack) = self.machine_attack(seat, active, index)?
                    && conditions.can_attack(self.turn.number, index)
                    && self.attack_payable(seat, active, attack, &energy)?
                {
                    options.push(Decision::Attack {
                        source: active,
                        index,
                    });
                }
            }
            for (index, attack) in pokemon.attacks.iter().enumerate() {
                if conditions.can_attack(self.turn.number, index as u16)
                    && self.attack_payable(seat, active, *attack, &energy)?
                {
                    options.push(Decision::Attack {
                        source: active,
                        index: index as u16,
                    });
                }
            }
            self.shared_attacks(seat, active, &energy, &mut options)?;
        }
        for &source in bench {
            let pokemon = self.pokemon(source)?;
            for (i, &attack) in pokemon.attacks.iter().enumerate() {
                if !matches!(
                    attack.technique,
                    crate::combat::Technique::Printed(crate::combat::Effect::BenchAttack, _)
                ) || !self.attack_allowed(seat, source)?
                {
                    continue;
                }
                let mut energy = Vec::new();
                for card in self.attached(seat, source) {
                    energy.extend(std::iter::repeat_n(
                        self.provided_energy(seat, source, card)?,
                        usize::from(self.energy_units(seat, source, card)?),
                    ));
                }
                if self.attack_payable(seat, source, attack, &energy)? {
                    options.push(Decision::Attack {
                        source,
                        index: i as u16,
                    });
                }
            }
        }
        self.ability_options(seat, &mut options)?;
        if let Some(id) = self.usable_stadium(seat)? {
            options.push(Decision::UseStadium(id));
        }
        options.push(Decision::EndTurn);
        Ok(options)
    }

    /// Discarding a Fossil is neither retreat nor Knock Out. The player keeps
    /// the current turn and chooses the replacement in the same action.
    fn discard_fossil(
        &mut self,
        seat: SeatId,
        card: EntityId,
        replacement: Option<EntityId>,
    ) -> Result<(), DuelError> {
        let active = self.active(seat)? == card;
        let bench = self.members(seat, ZoneKind::Bench);
        let valid = match replacement {
            Some(id) => active && bench.contains(&id),
            None if active => bench.is_empty(),
            None => bench.contains(&card),
        };
        if !self.is_fossil(card) || !valid {
            return Err(DuelError::InvalidChoice);
        }
        self.discard_energy(seat, &self.attached(seat, card))?;
        self.discard_tool(seat, card)?;
        self.damage[entity_index(card)] = 0;
        let from = if active {
            ZoneKind::Active
        } else {
            ZoneKind::Bench
        };
        self.move_cards(seat, from, ZoneKind::Discard, &[card])?;
        if let Some(id) = replacement {
            self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[id])?;
            self.emit(DuelEvent::PokemonPromoted {
                seat,
                card: self.definition(id)?,
            });
        } else if active {
            self.finish(opponent(seat), WinReason::NoPokemon);
        }
        Ok(())
    }

    pub(in crate::duel) fn energy_element(&self, card: EntityId) -> Result<Element, DuelError> {
        let CardRules::Energy(element) = self.card_rule(card)? else {
            return Err(DuelError::InvalidWorld);
        };
        Ok(*element)
    }

    pub(super) fn discard_energy(
        &mut self,
        seat: SeatId,
        energy: &[EntityId],
    ) -> Result<(), DuelError> {
        self.move_cards(seat, ZoneKind::Attached, ZoneKind::Discard, energy)?;
        for &card in energy {
            self.energy[entity_index(card)] = EnergyEdge::default();
        }
        Ok(())
    }

    fn retreat(
        &mut self,
        seat: SeatId,
        active: EntityId,
        target: EntityId,
        energy: &[EntityId],
    ) -> Result<(), DuelError> {
        self.discard_energy(seat, energy)?;
        self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[active])?;
        self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[target])?;
        self.turn.phase = Phase::Main;
        self.turn.retreated = true;
        self.emit(DuelEvent::PokemonRetreated {
            seat,
            card: self.definition(active)?,
        });
        Ok(())
    }

    fn take_prizes(&mut self, seat: SeatId, prizes: &[EntityId]) -> Result<(), DuelError> {
        let mut normal = vec![];
        for &id in prizes {
            if seat == self.turn.actor
                && !self.combat.after_checkup
                && self.known[entity_index(id)] != ALL
                && self
                    .pokemon(id)
                    .is_ok_and(|p| p.ability == abilities::Ability::Lucky)
                && self.members(seat, ZoneKind::Bench).len() < self.bench_limit(seat)
            {
                self.combat.conditions[entity_index(id)].lucky = true;
            } else {
                normal.push(id);
            }
        }
        self.move_cards(seat, ZoneKind::Prize, ZoneKind::Hand, &normal)?;
        self.events.push(Notice {
            event: DuelEvent::PrizesTaken {
                seat,
                count: prizes.len() as u16,
                cards: self.definitions(prizes)?,
            },
            viewers: SeatMask::one(seat),
        });
        if self.offer_lucky(seat)? {
            return Ok(());
        }
        self.continue_resolution()
    }

    pub(super) fn finish(&mut self, winner: SeatId, reason: WinReason) {
        let result = DuelResult { winner, reason };
        self.turn.phase = Phase::Finished(result);
        self.emit(DuelEvent::Finished(result));
    }
}

fn exact(cards: u8) -> ChoiceSchema {
    let cards = u16::from(cards);
    ChoiceSchema::Set {
        min: cards,
        max: cards,
    }
}
