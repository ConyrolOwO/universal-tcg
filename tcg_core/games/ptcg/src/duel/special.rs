//! Re-evaluate both quantity and type after every board change.
use super::*;
use crate::{
    combat::{CONFUSION, PARALYSIS, SLEEP},
    printed::Element,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Special {
    Luminous,
    Prism,
    Spiky,
    Therapeutic,
    Jet,
    Medical,
    Mist,
    Boomerang,
    Rich,
    Legacy,
    Ignition,
    Reversal,
    NeoUpper,
    Rocket,
}
impl Special {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        use Special::*;
        Some(match s {
            "luminous" => Luminous,
            "prism" => Prism,
            "spiky" => Spiky,
            "therapeutic" => Therapeutic,
            "jet" => Jet,
            "medical" => Medical,
            "mist" => Mist,
            "boomerang" => Boomerang,
            "rich" => Rich,
            "legacy" => Legacy,
            "ignition" => Ignition,
            "reversal" => Reversal,
            "neo_upper" => NeoUpper,
            "rocket" => Rocket,
            _ => return None,
        })
    }
}
const PROTECTED: u16 = SLEEP | PARALYSIS | CONFUSION;
impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn special_count(&self, host: EntityId, kind: Special) -> u16 {
        self.energy.iter().enumerate().filter(|(i,e)| {
            e.host()==Some(host) && matches!(self.card_rule(EntityId(*i as u16)),Ok(CardRules::Special(k)) if *k==kind)
        }).count() as u16
    }
    pub(super) fn energy_mask(&self, host: EntityId) -> u16 {
        if self.special_count(host, Special::Therapeutic) > 0 {
            PROTECTED
        } else {
            0
        }
    }
    pub(super) fn energy_units(
        &self,
        seat: SeatId,
        host: EntityId,
        id: EntityId,
    ) -> Result<u8, DuelError> {
        use Special::*;
        let p = self.pokemon(host)?;
        Ok(match self.card_rule(id)? {
            CardRules::Special(NeoUpper) if p.stage == 2 => 2,
            CardRules::Special(Rocket) => 2,
            CardRules::Special(Ignition) if p.stage > 0 => 3,
            CardRules::Special(Reversal)
                if p.stage > 0
                    && p.prizes == 1
                    && self.members(seat, ZoneKind::Prize).len()
                        > self.members(opponent(seat), ZoneKind::Prize).len() =>
            {
                3
            }
            CardRules::Special(_) | CardRules::Energy(_) => 1,
            _ => return Err(DuelError::InvalidChoice),
        })
    }
    pub(super) fn energy_total(&self, seat: SeatId, host: EntityId) -> Result<u16, DuelError> {
        self.attached(seat, host)
            .into_iter()
            .map(|id| self.energy_units(seat, host, id).map(u16::from))
            .sum()
    }
    pub(super) fn discard_ignition(&mut self, seat: SeatId) -> Result<(), DuelError> {
        let ids = self
            .members(seat, ZoneKind::Attached)
            .iter()
            .copied()
            .filter(|&id| {
                matches!(
                    self.card_rule(id),
                    Ok(CardRules::Special(Special::Ignition))
                )
            })
            .collect::<Vec<_>>();
        if !ids.is_empty() {
            self.discard_energy(seat, &ids)?;
        }
        Ok(())
    }
    pub(super) fn provided_energy(
        &self,
        seat: SeatId,
        host: EntityId,
        id: EntityId,
    ) -> Result<Element, DuelError> {
        use Special::*;
        Ok(match self.card_rule(id)? {
            CardRules::Energy(element) => *element,
            CardRules::Special(Legacy) => Element::Wild,
            CardRules::Special(Rocket) => Element::Rocket,
            CardRules::Special(NeoUpper | Reversal) if self.energy_units(seat, host, id)? > 1 => {
                Element::Wild
            }
            CardRules::Special(Prism) if self.pokemon(host)?.evolves_from.is_none() => {
                Element::Wild
            }
            CardRules::Special(Luminous)
                if !self
                    .attached(seat, host)
                    .into_iter()
                    .any(|c| c != id && matches!(self.card_rule(c), Ok(CardRules::Special(_)))) =>
            {
                Element::Wild
            }
            CardRules::Special(_) => Element::Colorless,
            _ => return Err(DuelError::InvalidWorld),
        })
    }
    pub(super) fn accepts_energy(&self, host: EntityId, id: EntityId) -> bool {
        !matches!(self.card_rule(id), Ok(CardRules::Special(Special::Rocket)))
            || self.definition(host).is_ok_and(|def| {
                self.pool
                    .name(def)
                    .is_some_and(|s| s.starts_with("火箭队的"))
            })
    }
    pub(super) fn on_special_attachment(
        &mut self,
        seat: SeatId,
        from: ZoneKind,
        id: EntityId,
        host: EntityId,
    ) -> Result<(), DuelError> {
        use Special::*;
        let hand = from == ZoneKind::Hand;
        if !self.accepts_energy(host, id) {
            return self.discard_energy(seat, &[id]);
        }
        match self.affecting_stadium(host) {
            Some(stadium::Stadium::Festival) => {
                self.combat.conditions[entity_index(host)].flags = 0
            }
            Some(stadium::Stadium::Snow)
                if hand
                    && self.pokemon(host)?.stage == 0
                    && self.pokemon(host)?.element != Element::Water =>
            {
                self.hit(host, 20)?
            }
            _ => {}
        }
        match self.card_rule(id)? {
            CardRules::Special(Therapeutic) => {
                self.combat.conditions[entity_index(host)].flags &= !PROTECTED
            }
            CardRules::Special(Jet) if hand && self.active(seat)? != host => {
                let prev = self.active(seat)?;
                self.move_cards(seat, ZoneKind::Active, ZoneKind::Bench, &[prev])?;
                self.move_cards(seat, ZoneKind::Bench, ZoneKind::Active, &[host])?;
            }
            CardRules::Special(Medical) if hand => self.restore_hp(host, 30)?,
            CardRules::Special(Rich) if hand => self.take_top(seat, 4, ZoneKind::Hand)?,
            _ => {}
        }
        Ok(())
    }
    // The attack's own discard effects end here. Retreat costs and effects of
    // an opposing attack deliberately bypass the return trigger.
    pub(super) fn discard_for_attack(
        &mut self,
        seat: SeatId,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let host = self.active(seat)?;
        self.discard_energy(seat, cards)?;
        for &card in cards {
            if matches!(
                self.card_rule(card)?,
                CardRules::Special(Special::Boomerang)
            ) {
                self.attach_energy(seat, ZoneKind::Discard, card, host)?;
            }
        }
        Ok(())
    }
}
