//! Decisions with named alternatives have no hidden card reference.
use super::{Ability::*, *};
use crate::combat::{CONFUSION, PARALYSIS, SLEEP};

const CONDITIONS: [u16; 5] = [POISON, BURN, CONFUSION, SLEEP, PARALYSIS];

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn ability_modes(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        modes: &[u16],
    ) -> Result<(), DuelError> {
        self.turn.phase = Phase::AbilityChoice(source, rule);
        self.offer(
            seat,
            DuelWindow::AttackChoice,
            ChoiceSchema::Set {
                min: u16::from(rule != Lucky),
                max: 1,
            },
            modes
                .iter()
                .map(|&mode| Decision::Mode(Option::None, 0x8000 | mode))
                .collect(),
        )
    }
    pub(super) fn resume_mode(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
        decisions: &[Decision],
    ) -> Result<(), DuelError> {
        self.turn.phase = Phase::Main;
        let mode = match decisions {
            [Decision::Mode(Option::None, mode)] => *mode & 0x7fff,
            [] if rule == Lucky => 0,
            _ => return Err(DuelError::InvalidChoice),
        };
        match (rule, mode) {
            (Delivery, 6) => return self.open_transform(seat, source, Search(1, 41)),
            (Delivery, 7) => {
                let cards = self
                    .members(seat, ZoneKind::Discard)
                    .iter()
                    .copied()
                    .filter(|&id| matches!(self.card_rule(id), Ok(CardRules::Supporter)))
                    .collect();
                self.offer_ability(seat, source, Arrival(26), cards, 1, 1)?;
            }
            (SlimeChoice, 1..=3) => self.inflict_status(
                self.active(opponent(seat))?,
                CONDITIONS[usize::from(mode) - 1],
            )?,
            (StatusChoice, 1..=5) => {
                let active = self.active(seat)?;
                self.combat.conditions[entity_index(active)].flags &=
                    !CONDITIONS[usize::from(mode) - 1];
            }
            (Lucky, 0 | 8) => {
                if mode == 8 {
                    self.move_cards(seat, ZoneKind::Prize, ZoneKind::Bench, &[source])?;
                    if self.flip(seat)? {
                        self.combat.owed[index(seat)] += 1;
                    }
                } else {
                    self.move_cards(seat, ZoneKind::Prize, ZoneKind::Hand, &[source])?;
                }
                if !self.offer_lucky(seat)? {
                    self.continue_resolution()?;
                }
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }

    pub(in crate::duel) fn offer_lucky(&mut self, seat: SeatId) -> Result<bool, DuelError> {
        for card in self.members(seat, ZoneKind::Prize).to_vec() {
            if std::mem::take(&mut self.combat.conditions[entity_index(card)].lucky) {
                if self.members(seat, ZoneKind::Bench).len() < self.bench_limit(seat) {
                    self.ability_modes(seat, card, Lucky, &[8])?;
                    return Ok(true);
                }
                self.move_cards(seat, ZoneKind::Prize, ZoneKind::Hand, &[card])?;
            }
        }
        Ok(false)
    }

    pub(super) fn start_mode(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let other = opponent(seat);
        match rule {
            Arrival(26) => {
                let mut modes = vec![];
                if !self.members(seat, ZoneKind::Deck).is_empty() {
                    modes.push(6);
                }
                if !self.blocks_recovery(seat)
                    && self
                        .members(seat, ZoneKind::Discard)
                        .iter()
                        .any(|&id| matches!(self.card_rule(id), Ok(CardRules::Supporter)))
                {
                    modes.push(7);
                }
                if !modes.is_empty() {
                    self.ability_modes(seat, source, Delivery, &modes)?;
                }
            }
            Arrival(27) => self.lifeboat(other, source, rule)?,
            Arrival(28) => {
                let active = self.active(seat)?;
                if self.heal_allowed(active)? {
                    self.restore_hp(active, 30)?;
                }
                let flags = self.combat.conditions[entity_index(active)].flags;
                let modes = CONDITIONS
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &flag)| (flag & flags != 0).then_some((i + 1) as u16))
                    .collect::<Vec<_>>();
                if !modes.is_empty() {
                    self.ability_modes(seat, source, StatusChoice, &modes)?;
                }
            }
            Arrival(29) => {
                let heads = u16::from(self.flip(seat)?) + u16::from(self.flip(seat)?);
                let hand = self.members(other, ZoneKind::Hand);
                let n = heads.min(hand.len() as u16);
                if n > 0 {
                    self.offer_ability(seat, source, rule, hand.to_vec(), n, n)?;
                }
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }

    pub(super) fn lifeboat(
        &mut self,
        seat: SeatId,
        source: EntityId,
        rule: Ability,
    ) -> Result<(), DuelError> {
        let cards = self
            .members(seat, ZoneKind::Discard)
            .iter()
            .copied()
            .filter(|&id| {
                self.definition(id)
                    .is_ok_and(|d| self.pool.is_basic_pokemon(d))
            })
            .collect::<Vec<_>>();
        if self.members(seat, ZoneKind::Bench).len() < self.bench_limit(seat) && !cards.is_empty() {
            self.offer_ability(seat, source, rule, cards, 1, 1)?;
        } else if rule == Arrival(27) {
            self.lifeboat(opponent(seat), source, Lifeboat)?;
        }
        Ok(())
    }
}
