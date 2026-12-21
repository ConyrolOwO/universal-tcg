//! A choice of Energy cards is kept separately from visibility. A second
//! prompt binds each selected card to a legal host before shuffling or milling.
use super::{Ability::*, *};
use crate::RandomAction;
use std::num::NonZeroU16;

fn charge_zone(mode: u16) -> ZoneKind {
    match mode {
        23 | 24 | 31 => ZoneKind::Discard,
        32 | 33 => ZoneKind::Hand,
        _ => ZoneKind::Deck,
    }
}

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn can_charge(&self, seat: SeatId, mode: u16) -> bool {
        match mode {
            23 | 25 => !SEATS.into_iter().any(|s| self.holder_of(s, Damp)),
            24 => self.energy_in(seat, ZoneKind::Discard, 6).is_some(),
            32 => {
                self.field_cards(seat)
                    .any(|id| self.hand_energy_allowed(id))
                    && [2, 6]
                        .into_iter()
                        .any(|code| self.energy_in(seat, ZoneKind::Hand, code).is_some())
            }
            _ => false,
        }
    }
    pub(super) fn open_charge(
        &mut self,
        seat: SeatId,
        source: EntityId,
        max: u16,
        mode: u16,
    ) -> Result<(), DuelError> {
        let zone = charge_zone(mode);
        let limit = match mode {
            20 | 21 | 26 | 27 => usize::from(max),
            _ => CARDS,
        };
        let mut options = vec![];
        for card in self
            .members(seat, zone)
            .iter()
            .take(limit)
            .copied()
            .collect::<Vec<_>>()
        {
            if zone == ZoneKind::Deck {
                self.known[entity_index(card)] = SeatMask::one(seat);
                if matches!(mode, 26 | 27) {
                    self.combat.conditions[entity_index(card)].looked = true;
                }
            }
            let kind = self.card_rule(card)?;
            let energy = self.energy_element(card).ok();
            let legal = match mode {
                20 | 21 | 23 => energy.is_some(),
                22 | 25 => energy == Some(Element::Grass),
                24 | 33 => energy == Some(Element::Fighting),
                26 => {
                    matches!(kind, CardRules::Energy(_) | CardRules::Special(_))
                        && self
                            .field_cards(seat)
                            .any(|id| self.accepts_energy(id, card))
                }
                27 | 31 | 35 => energy == Some(Element::Metal),
                28 => energy == Some(Element::Water),
                29 => matches!(kind, CardRules::Pokemon(_)),
                30 => {
                    matches!(kind,CardRules::Pokemon(p) if p.element==Element::Colorless && p.hp<=100)
                }
                32 => energy == Some(Element::Fire),
                34 => energy == Some(Element::Psychic),
                36 => {
                    matches!(kind, CardRules::Tool(_)) && self.tools[entity_index(source)].is_none()
                }
                _ => return Err(DuelError::InvalidChoice),
            };
            if legal {
                options.push(card);
            }
        }
        if options.is_empty() {
            return self.choose_charge(seat, source, mode, &[]);
        }
        if limit == CARDS && zone == ZoneKind::Deck {
            options.sort_by_key(|&id| self.definition(id).ok());
        }
        self.offer_ability(seat, source, Search(max, mode), options, 0, max)
    }

    pub(super) fn choose_charge(
        &mut self,
        seat: SeatId,
        source: EntityId,
        mode: u16,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        match mode {
            22 => {
                for &card in cards {
                    self.attach_basic(seat, ZoneKind::Deck, card, source)?;
                }
            }
            28..=30 => {
                for &card in cards {
                    self.known[entity_index(card)] = ALL;
                }
                self.move_cards(seat, ZoneKind::Deck, ZoneKind::Hand, cards)?;
            }
            36 => {
                if let [id] = cards {
                    self.move_cards(seat, ZoneKind::Deck, ZoneKind::Attached, cards)?;
                    self.tools[entity_index(source)] = Some(*id);
                    if self.tool_protects_status(source)? {
                        self.combat.conditions[entity_index(source)].flags = 0;
                    }
                }
            }
            _ => {
                for &card in cards {
                    let state = &mut self.combat.conditions[entity_index(card)];
                    state.charging = true;
                    state.looked = false;
                }
            }
        }
        self.continue_charge(seat, source, mode)
    }

    pub(super) fn attach_next(
        &mut self,
        seat: SeatId,
        card: EntityId,
        mode: u16,
        serial: u16,
        target: EntityId,
    ) -> Result<(), DuelError> {
        self.combat.conditions[entity_index(card)].charging = false;
        self.attach_energy(seat, charge_zone(mode), card, target)?;
        self.continue_charge(seat, EntityId(serial), mode)
    }

    fn continue_charge(
        &mut self,
        seat: SeatId,
        source: EntityId,
        mode: u16,
    ) -> Result<(), DuelError> {
        let zone = charge_zone(mode);
        if let Some(card) = self
            .members(seat, zone)
            .iter()
            .copied()
            .find(|&id| self.combat.conditions[entity_index(id)].charging)
        {
            let options = self
                .field_cards(seat)
                .filter(|&id| {
                    self.pokemon(id).is_ok_and(|p| match mode {
                        23 => p.element == Element::Lightning,
                        24 => {
                            p.stage == 0
                                && self.matches_element(id, Element::Fighting).unwrap_or(false)
                        }
                        32 | 33 => self.hand_energy_allowed(id),
                        31 => p.element == Element::Metal,
                        34 | 35 => matches!(p.element, Element::Psychic | Element::Metal),
                        _ => self.accepts_energy(id, card),
                    })
                })
                .collect::<Vec<_>>();
            if options.is_empty() {
                return Err(DuelError::InvalidChoice);
            }
            return self.offer_ability(seat, card, ChargeNext(mode, source.0), options, 1, 1);
        }
        let deck = self.zones.get(seat, ZoneKind::Deck).unwrap();
        match mode {
            32 | 34 => return self.open_charge(seat, source, 1, mode + 1),
            26 | 27 => {
                let mut remaining = self
                    .members(seat, ZoneKind::Deck)
                    .iter()
                    .copied()
                    .filter(|&id| self.combat.conditions[entity_index(id)].looked)
                    .collect::<Vec<_>>();
                for &id in &remaining {
                    self.combat.conditions[entity_index(id)].looked = false;
                    self.known[entity_index(id)] = SeatMask::EMPTY;
                }
                if mode == 26 {
                    return self.move_cards(seat, ZoneKind::Deck, ZoneKind::Discard, &remaining);
                }
                for i in (1..remaining.len()).rev() {
                    let upper = NonZeroU16::new(i as u16 + 1).unwrap();
                    let j = self
                        .random
                        .choose(RandomAction::ShuffleAfterSearch(seat), upper)?;
                    if j >= upper.get() {
                        return Err(DuelError::InvalidWorld);
                    }
                    remaining.swap(i, j.into());
                }
                let slot = self.members(seat, ZoneKind::Deck).len().saturating_sub(1) as u16;
                for id in remaining {
                    self.world.move_entity(
                        id,
                        Location { zone: deck, slot },
                        IncarnationChange::Preserve,
                    )?;
                }
            }
            24 => self.turn.phase = Phase::Checkup,
            _ if zone == ZoneKind::Deck => {
                self.trainer_shuffle(deck)?;
            }
            _ => {}
        }
        if matches!(mode, 23 | 25) {
            self.damage[entity_index(source)] = self.max_hp(source)?;
        }
        Ok(())
    }
}
