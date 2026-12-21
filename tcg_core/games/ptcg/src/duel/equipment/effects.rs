//! Targeted Tools and evolution searches share the normal seat-bound choices.
use super::*;
use crate::combat::{Distribution, Technique};
use crate::printed::Attack;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Machine {
    Turbo,
    Ambush,
    Evolution,
    Devolution,
    Crisis,
    Fluorite,
}

#[derive(Clone, Copy)]
pub(crate) enum EquipmentChoice {
    Ambush(u16),
    EvolveBench,
    Tree,
    Evolution {
        host: EntityId,
        next: Option<EntityId>,
        tree: bool,
    },
    Hourglass(EntityId),
    Hope,
    Duster,
    Reduce(EntityId, bool),
    Share(EntityId),
    Baton {
        host: EntityId,
        left: u8,
    },
    AssignBaton {
        host: EntityId,
        left: u8,
        energy: EntityId,
    },
    Fan {
        source: EntityId,
        left: u8,
    },
    FanHost {
        source: EntityId,
        left: u8,
        energy: EntityId,
    },
}
use EquipmentChoice::*;

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn offer_tool_cut(&mut self, resolving: bool) -> Result<bool, DuelError> {
        for seat in SEATS {
            for host in self.field_cards(seat).collect::<Vec<_>>() {
                let tools = self.equipped(host).collect::<Vec<_>>();
                let excess = tools.len().saturating_sub(self.tool_limit(host)) as u16;
                if excess > 0 {
                    self.tool_choice(seat, Reduce(host, resolving), tools, excess, excess)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
    fn tool_choice(
        &mut self,
        seat: SeatId,
        choice: EquipmentChoice,
        cards: Vec<EntityId>,
        min: u16,
        max: u16,
    ) -> Result<(), DuelError> {
        self.turn.phase = Phase::EquipmentChoice(choice);
        self.offer(
            seat,
            DuelWindow::AttackChoice,
            ChoiceSchema::Set {
                min,
                max: max.min(cards.len() as u16),
            },
            cards.into_iter().map(Decision::AttackChoice).collect(),
        )
    }

    pub(in crate::duel) fn machine_attack(
        &self,
        seat: SeatId,
        host: EntityId,
        index: u16,
    ) -> Result<Option<Attack<'static>>, DuelError> {
        let Some((_, Tool::Machine(machine))) = self
            .working_tools(host)?
            .get(usize::from(u16::MAX - index))
            .copied()
        else {
            return Ok(None);
        };
        let (name, total, damage) = match machine {
            Machine::Crisis if self.members(opponent(seat), ZoneKind::Prize).len() != 1 => {
                return Ok(None);
            }
            Machine::Crisis => ("临危一击", 3, 280),
            Machine::Turbo => ("能量涡轮", 1, 0),
            Machine::Ambush => ("暗中奇袭", 3, 0),
            Machine::Evolution => ("进化", 1, 0),
            Machine::Devolution => ("退化", 1, 0),
            Machine::Fluorite => ("萤石", 3, 0),
        };
        let cost = if machine == Machine::Fluorite {
            [0, 0, 1, 1, 0, 1, 0, 0]
        } else {
            [0; 8]
        };
        Ok(Some(Attack {
            name,
            total,
            cost,
            damage,
            technique: Technique::Hit,
        }))
    }

    pub(in crate::duel) fn launch_machine(
        &mut self,
        seat: SeatId,
        host: EntityId,
        index: u16,
    ) -> Result<(), DuelError> {
        let Some((_, Tool::Machine(machine))) = self
            .working_tools(host)?
            .get(usize::from(u16::MAX - index))
            .copied()
        else {
            return Err(DuelError::InvalidChoice);
        };
        let other = opponent(seat);
        match machine {
            Machine::Turbo => {
                return self.distribute(Distribution {
                    from: ZoneKind::Deck,
                    energy: 8,
                    left: 2,
                    optional: true,
                    bench: true,
                    same: false,
                    host: None,
                    own: false,
                });
            }
            Machine::Ambush => {
                let targets = self
                    .field_cards(other)
                    .filter(|&id| self.damage[entity_index(id)] > 0)
                    .collect::<Vec<_>>();
                if !targets.is_empty() {
                    return self.tool_choice(seat, Ambush(index), targets, 1, 1);
                }
            }
            Machine::Evolution => {
                let targets = self.members(seat, ZoneKind::Bench).to_vec();
                if !targets.is_empty() && !self.members(seat, ZoneKind::Deck).is_empty() {
                    return self.tool_choice(seat, EvolveBench, targets, 0, 2);
                }
            }
            Machine::Devolution => {
                for id in self.field_cards(other).collect::<Vec<_>>() {
                    if !self.guard_effects(host, id)? {
                        self.devolve(other, id, ZoneKind::Hand)?;
                    }
                }
            }
            Machine::Fluorite => {
                self.discard_for_attack(seat, &self.attached(seat, host))?;
                for id in self.field_cards(seat).collect::<Vec<_>>() {
                    if self.pokemon(id)?.tera {
                        self.restore_hp(id, u16::MAX)?;
                    }
                }
            }
            Machine::Crisis => return Err(DuelError::InvalidChoice),
        }
        self.knockouts(false)
    }
    pub(in crate::duel) fn tree_candidates(&self, seat: SeatId) -> Vec<EntityId> {
        self.field_cards(seat)
            .filter(|&id| {
                self.evolution.ready(id, self.turn.number)
                    && self.pokemon(id).is_ok_and(|p| p.stage == 0)
            })
            .collect()
    }
    pub(in crate::duel) fn start_tree(&mut self, seat: SeatId) -> Result<(), DuelError> {
        self.tool_choice(seat, Tree, self.tree_candidates(seat), 1, 1)
    }
    fn offer_evolution(
        &mut self,
        seat: SeatId,
        host: EntityId,
        next: Option<EntityId>,
        tree: bool,
    ) -> Result<(), DuelError> {
        let name = self
            .pool
            .name(self.definition(host)?)
            .ok_or(DuelError::InvalidWorld)?;
        let mut targets = self
            .members(seat, ZoneKind::Deck)
            .iter()
            .copied()
            .filter(|&id| self.pokemon(id).is_ok_and(|p| p.evolves_from == Some(name)))
            .collect::<Vec<_>>();
        if targets.is_empty() {
            return self.continue_evolution(seat, next, tree);
        }
        targets.sort_by_key(|&id| self.definition(id).ok());
        for &id in &targets {
            self.known[entity_index(id)] = SeatMask::one(seat);
        }
        self.tool_choice(seat, Evolution { host, next, tree }, targets, 0, 1)
    }
    fn continue_evolution(
        &mut self,
        seat: SeatId,
        next: Option<EntityId>,
        tree: bool,
    ) -> Result<(), DuelError> {
        if let Some(id) = next {
            return self.offer_evolution(seat, id, None, tree);
        }
        self.trainer_shuffle(
            self.zones
                .get(seat, ZoneKind::Deck)
                .ok_or(DuelError::InvalidWorld)?,
        )?;
        if tree {
            self.turn.phase = Phase::Main;
            Ok(())
        } else {
            self.knockouts(false)
        }
    }

    pub(in crate::duel) fn offer_hourglass(&mut self, seat: SeatId) -> Result<bool, DuelError> {
        let host = self.active(seat)?;
        if self.turn.hourglass_used {
            return Ok(false);
        }
        let count = self
            .working_tools(host)?
            .into_iter()
            .filter(|(_, t)| *t == Tool::Hourglass)
            .count() as u16;
        if count == 0 {
            return Ok(false);
        }
        self.turn.hourglass_used = true;
        let cards = self
            .members(seat, ZoneKind::Discard)
            .iter()
            .copied()
            .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Energy(_))))
            .collect::<Vec<_>>();
        if cards.is_empty() {
            return Ok(false);
        }
        self.tool_choice(seat, Hourglass(host), cards, 0, count)?;
        Ok(true)
    }
    fn shareable(&self, seat: SeatId, host: EntityId) -> Vec<EntityId> {
        self.attached(seat, host)
            .into_iter()
            .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Energy(_))))
            .collect()
    }
    pub(in crate::duel) fn offer_defensive_tools(&mut self) -> Result<bool, DuelError> {
        let actor = self.turn.actor;
        let owner = opponent(actor);
        if let Some(source) = self.combat.fan_source.take() {
            // A spread attack may also damage Benched Fan holders. Only tools
            // flagged by the Active Pokémon's damage trigger take effect.
            let left = self
                .combat
                .tool_used
                .iter()
                .enumerate()
                .filter(|(i, used)| {
                    **used
                        && matches!(
                            self.card_rule(EntityId(*i as u16)),
                            Ok(CardRules::Tool(Tool::Fan))
                        )
                })
                .count() as u8;
            let cards = self.attached(actor, source);
            if !cards.is_empty() && !self.members(actor, ZoneKind::Bench).is_empty() {
                self.tool_choice(owner, Fan { source, left }, cards, 1, 1)?;
                return Ok(true);
            }
        }
        for id in self.field_cards(owner).collect::<Vec<_>>() {
            let i = entity_index(id);
            if !self.combat.by_damage[i] || self.damage[i] < self.max_hp(id)? {
                continue;
            }
            for (card, tool) in self.working_tools(id)? {
                if std::mem::replace(&mut self.combat.tool_used[entity_index(card)], true) {
                    continue;
                }
                match Some(tool) {
                    Some(Tool::Duster) if !self.members(actor, ZoneKind::Hand).is_empty() => {
                        self.trainer_shuffle(
                            self.zones
                                .get(actor, ZoneKind::Hand)
                                .ok_or(DuelError::InvalidWorld)?,
                        )?;
                        let options = self
                            .members(actor, ZoneKind::Hand)
                            .iter()
                            .enumerate()
                            .map(|(pos, &card)| Decision::BlindCard(card, pos as u16))
                            .collect();
                        self.turn.phase = Phase::EquipmentChoice(Duster);
                        self.offer(
                            owner,
                            DuelWindow::AttackChoice,
                            ChoiceSchema::Set { min: 1, max: 1 },
                            options,
                        )?;
                        return Ok(true);
                    }
                    Some(Tool::Hope) if !self.members(owner, ZoneKind::Deck).is_empty() => {
                        let mut targets = self.members(owner, ZoneKind::Deck).to_vec();
                        targets.sort_by_key(|&card| self.definition(card).ok());
                        for &card in &targets {
                            self.known[entity_index(card)] = SeatMask::one(owner);
                        }
                        self.tool_choice(owner, Hope, targets, 0, 3)?;
                        return Ok(true);
                    }
                    Some(Tool::Baton)
                        if self.active(owner)? == id
                            && self.retreat_cost(owner, id)? == 4
                            && !self.members(owner, ZoneKind::Bench).is_empty() =>
                    {
                        let cards = self.shareable(owner, id);
                        if !cards.is_empty() {
                            self.tool_choice(owner, Baton { host: id, left: 3 }, cards, 0, 1)?;
                            return Ok(true);
                        }
                    }
                    _ => {}
                }
            }
            if self.active(owner)? != id {
                continue;
            }
            for target in self.members(owner, ZoneKind::Bench).to_vec() {
                for (card, tool) in self.working_tools(target)? {
                    if tool != Tool::Share
                        || std::mem::replace(&mut self.combat.tool_used[entity_index(card)], true)
                    {
                        continue;
                    }
                    let cards = self.shareable(owner, id);
                    if !cards.is_empty() {
                        self.tool_choice(owner, Share(target), cards, 0, 1)?;
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }
    pub(in crate::duel) fn transfer_energy(
        &mut self,
        owner: SeatId,
        energy: EntityId,
        host: EntityId,
    ) -> Result<(), DuelError> {
        self.energy[entity_index(energy)] = EnergyEdge::new(host, self.attached(owner, host).len());
        self.emit(DuelEvent::EnergyAttached {
            seat: owner,
            energy: self.definition(energy)?,
            target: self.definition(host)?,
        });
        self.on_special_attachment(owner, ZoneKind::Attached, energy, host)
    }
    pub(in crate::duel) fn resolve_equipment(
        &mut self,
        seat: SeatId,
        effect: EquipmentChoice,
        decisions: &[Decision],
    ) -> Result<(), DuelError> {
        let cards = decisions
            .iter()
            .map(|d| match *d {
                Decision::AttackChoice(id) | Decision::BlindCard(id, _) => Ok(id),
                _ => Err(DuelError::InvalidChoice),
            })
            .collect::<Result<Vec<_>, _>>()?;
        match (effect, cards.as_slice()) {
            (Reduce(host, resolving), _) => {
                for &tool in &cards {
                    self.discard_single_tool(seat, host, tool)?;
                }
                if resolving {
                    return self.continue_resolution();
                }
                self.turn.phase = Phase::Main;
                return Ok(());
            }
            (Duster, [card]) => {
                self.move_cards(opponent(seat), ZoneKind::Hand, ZoneKind::Discard, &[*card])?
            }
            (Ambush(index), [target]) => {
                let source = self.active(seat)?;
                if self.active(opponent(seat))? == *target {
                    let mut attack = self
                        .machine_attack(seat, source, index)?
                        .ok_or(DuelError::InvalidChoice)?;
                    attack.damage = 100;
                    self.active_strike(seat, source, *target, attack)?;
                } else {
                    self.bench_strike(seat, *target, 100)?;
                }
            }
            (Tree, [id]) => return self.offer_evolution(seat, *id, None, true),
            (EvolveBench, [first, ..]) => {
                return self.offer_evolution(seat, *first, cards.get(1).copied(), false);
            }
            (Evolution { next, tree, .. }, []) => return self.continue_evolution(seat, next, tree),
            (Evolution { host, next, tree }, [card]) => {
                self.place_evolution(seat, ZoneKind::Deck, *card, host)?;
                let following = if tree && self.pokemon(*card)?.stage == 1 {
                    Some(*card)
                } else {
                    next
                };
                return self.continue_evolution(seat, following, tree);
            }
            (Hourglass(host), _) => {
                for &card in &cards {
                    self.attach_basic(seat, ZoneKind::Discard, card, host)?;
                }
                self.turn.phase = Phase::Checkup;
                return Ok(());
            }
            (Hope, _) => {
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, &cards)?;
                self.trainer_shuffle(
                    self.zones
                        .get(seat, ZoneKind::Deck)
                        .ok_or(DuelError::InvalidWorld)?,
                )?;
            }
            (Share(host), [energy]) => self.transfer_energy(seat, *energy, host)?,
            (Baton { host, left }, [energy]) => {
                return self.tool_choice(
                    seat,
                    AssignBaton {
                        host,
                        left,
                        energy: *energy,
                    },
                    self.members(seat, ZoneKind::Bench).to_vec(),
                    1,
                    1,
                );
            }
            (AssignBaton { host, left, energy }, [target]) => {
                self.transfer_energy(seat, energy, *target)?;
                let remaining = self.shareable(seat, host);
                if left > 1 && !remaining.is_empty() {
                    return self.tool_choice(
                        seat,
                        Baton {
                            host,
                            left: left - 1,
                        },
                        remaining,
                        0,
                        1,
                    );
                }
            }
            (Fan { source, left }, [energy]) => {
                return self.tool_choice(
                    seat,
                    FanHost {
                        source,
                        left,
                        energy: *energy,
                    },
                    self.members(opponent(seat), ZoneKind::Bench).to_vec(),
                    1,
                    1,
                );
            }
            (
                FanHost {
                    source,
                    left,
                    energy,
                },
                [host],
            ) => {
                self.transfer_energy(opponent(seat), energy, *host)?;
                let cards = self.attached(opponent(seat), source);
                if left > 1 && !cards.is_empty() {
                    return self.tool_choice(
                        seat,
                        Fan {
                            source,
                            left: left - 1,
                        },
                        cards,
                        1,
                        1,
                    );
                }
            }
            (Share(_) | Baton { .. } | EvolveBench, []) => {}
            _ => return Err(DuelError::InvalidChoice),
        }
        self.knockouts(false)
    }
}
