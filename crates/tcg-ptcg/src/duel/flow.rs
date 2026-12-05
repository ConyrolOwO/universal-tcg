use super::*;
use crate::printed::Element;

impl<'p, R: SetupRandom> Duel<'p, R> {
    pub(super) fn advance_phase(&mut self) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        match self.turn.phase {
            Phase::Main => self.offer(
                seat,
                DuelWindow::Main,
                ChoiceSchema::Option,
                self.main_options(seat)?,
            )?,
            Phase::ItemCost(source) => self.open_item_cost(seat, source)?,
            Phase::ResolveItem => self.resolve_item()?,
            Phase::ItemSearch(_) => return Err(DuelError::InvalidWorld),
            Phase::RetreatEnergy { active, cost, .. } => {
                let choices = self
                    .attached(seat, active)
                    .into_iter()
                    .map(Decision::Energy)
                    .collect();
                self.offer(seat, DuelWindow::RetreatCost, exact(cost), choices)?;
            }
            Phase::Prizes(count) => {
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
            Phase::Promote => {
                let defender = opponent(seat);
                let choices = self
                    .members(defender, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .map(Decision::Promote)
                    .collect();
                self.offer(defender, DuelWindow::Promote, ChoiceSchema::Option, choices)?;
            }
            Phase::Checkup => {
                self.emit(DuelEvent::PokemonCheckup { after: seat });
                self.turn.number = self
                    .turn
                    .number
                    .checked_add(1)
                    .ok_or(DuelError::CounterExhausted)?;
                self.turn.actor = opponent(seat);
                self.turn.phase = Phase::Draw;
                self.turn.attached = false;
                self.turn.retreated = false;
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
            (Phase::Main, [Decision::Bench(card)]) => {
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Bench, &[*card])?
            }
            (Phase::Main, [Decision::Attach { card, target }]) => {
                let order = self.attached(seat, *target).len();
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Attached, &[*card])?;
                self.energy[entity_index(*card)] = EnergyEdge::new(*target, order);
                self.turn.attached = true;
                self.emit(DuelEvent::EnergyAttached {
                    seat,
                    energy: self.definition(*card)?,
                    target: self.definition(*target)?,
                });
            }
            (Phase::Main, [Decision::Retreat { source, target }]) => {
                let cost = self.pokemon(*source)?.retreat;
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
                self.attack(seat, *source, *index)?
            }
            (Phase::Main, [Decision::PlayItem(source)]) => {
                let source = self
                    .world
                    .bind_entity(*source)
                    .ok_or(DuelError::InvalidWorld)?;
                self.turn.phase = Phase::ItemCost(source);
            }
            (Phase::ItemSearch(ticket), decisions) => self.resume_item(seat, ticket, decisions)?,
            (Phase::Main, [Decision::EndTurn]) => self.turn.phase = Phase::Checkup,
            (Phase::RetreatEnergy { active, target, .. }, decisions) => {
                let energy = decisions
                    .iter()
                    .map(|&decision| match decision {
                        Decision::Energy(card) => Ok(card),
                        _ => Err(DuelError::InvalidChoice),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.retreat(seat, active, target, &energy)?;
            }
            (Phase::Prizes(_), decisions) => {
                let prizes = decisions
                    .iter()
                    .map(|&decision| match decision {
                        Decision::Prize { card, .. } => Ok(card),
                        _ => Err(DuelError::InvalidChoice),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.take_prizes(seat, &prizes)?;
            }
            (Phase::Promote, [Decision::Promote(card)]) => {
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[*card])?;
                self.emit(DuelEvent::PokemonPromoted {
                    seat,
                    card: self.definition(*card)?,
                });
                self.turn.phase = Phase::Checkup;
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }

    fn main_options(&self, seat: SeatId) -> Result<Vec<Decision>, DuelError> {
        let active = self.active(seat)?;
        let bench = self.members(seat, ZoneKind::Bench);
        let mut options = Vec::new();
        for &card in self.members(seat, ZoneKind::Hand) {
            match self.card_rule(card)? {
                CardRules::Pokemon(_) if bench.len() < BENCH_LIMIT => {
                    options.push(Decision::Bench(card))
                }
                CardRules::Energy(_) if !self.turn.attached => {
                    options.extend(
                        std::iter::once(&active)
                            .chain(bench)
                            .map(|&target| Decision::Attach { card, target }),
                    );
                }
                CardRules::Item if self.legal_item(seat, card) => {
                    options.push(Decision::PlayItem(card))
                }
                _ => {}
            }
        }
        let attached = self.attached(seat, active);
        let pokemon = self.pokemon(active)?;
        if !self.turn.retreated && attached.len() >= usize::from(pokemon.retreat) {
            options.extend(bench.iter().map(|&target| Decision::Retreat {
                source: active,
                target,
            }));
        }
        if self.turn.number > 1 {
            let energy = attached
                .iter()
                .map(|&card| self.energy_element(card))
                .collect::<Result<Vec<_>, _>>()?;
            for (index, attack) in pokemon.attacks.iter().enumerate() {
                if attack.can_pay(energy.iter().copied()) {
                    options.push(Decision::Attack {
                        source: active,
                        index: index as u16,
                    });
                }
            }
        }
        options.push(Decision::EndTurn);
        Ok(options)
    }

    fn energy_element(&self, card: EntityId) -> Result<Element, DuelError> {
        let CardRules::Energy(element) = self.card_rule(card)? else {
            return Err(DuelError::InvalidWorld);
        };
        Ok(*element)
    }

    fn discard_energy(&mut self, seat: SeatId, energy: &[EntityId]) -> Result<(), DuelError> {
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

    fn attack(
        &mut self,
        seat: SeatId,
        attacker: EntityId,
        attack_index: u16,
    ) -> Result<(), DuelError> {
        let defender_seat = opponent(seat);
        let defender = self.active(defender_seat)?;
        let attacker_rule = self.pokemon(attacker)?;
        let defender_rule = self.pokemon(defender)?;
        let attack = *attacker_rule
            .attacks
            .get(usize::from(attack_index))
            .ok_or(DuelError::InvalidChoice)?;
        let damage = attacker_rule
            .damage_against(defender_rule, attack)
            .ok_or(DuelError::CounterExhausted)?;
        let defender_hp = defender_rule.hp;
        let prize_reward = defender_rule.prizes;
        let defender_card = self.definition(defender)?;
        self.emit(DuelEvent::AttackDeclared {
            seat,
            card: self.definition(attacker)?,
            attack: attack.name,
        });
        let total = self.damage[entity_index(defender)]
            .checked_add(damage)
            .ok_or(DuelError::CounterExhausted)?;
        self.damage[entity_index(defender)] = total;
        self.emit(DuelEvent::DamageDealt {
            target: defender_card,
            damage,
        });
        if total < defender_hp {
            self.turn.phase = Phase::Checkup;
        } else {
            self.emit(DuelEvent::PokemonKnockedOut {
                seat: defender_seat,
                card: defender_card,
            });
            let energy = self.attached(defender_seat, defender);
            self.discard_energy(defender_seat, &energy)?;
            self.damage[entity_index(defender)] = 0;
            self.move_cards(
                defender_seat,
                ZoneKind::Active,
                ZoneKind::Discard,
                &[defender],
            )?;
            let owned_prizes = self.members(seat, ZoneKind::Prize).len() as u8;
            self.turn.phase = Phase::Prizes(prize_reward.min(owned_prizes));
        }
        Ok(())
    }

    fn take_prizes(&mut self, seat: SeatId, prizes: &[EntityId]) -> Result<(), DuelError> {
        self.move_cards(seat, ZoneKind::Prize, ZoneKind::Hand, prizes)?;
        self.events.push(Notice {
            event: DuelEvent::PrizesTaken {
                seat,
                count: prizes.len() as u16,
                cards: self.definitions(prizes)?,
            },
            viewers: SeatMask::one(seat),
        });
        if self.members(seat, ZoneKind::Prize).is_empty() {
            self.finish(seat, WinReason::Prizes);
        } else if self.members(opponent(seat), ZoneKind::Bench).is_empty() {
            self.finish(seat, WinReason::NoPokemon);
        } else {
            self.turn.phase = Phase::Promote;
        }
        Ok(())
    }

    fn finish(&mut self, winner: SeatId, reason: WinReason) {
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
