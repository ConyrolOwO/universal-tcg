//! Continuous effects read the unsuppressed card first. None of the helpers
//! used to decide whether a printed ability exists may call pokemon() again.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn has_card_subtype(&self, id: EntityId, kind: &str) -> bool {
        self.definition(id)
            .ok()
            .and_then(|definition| self.pack.cards.get(definition.0 as usize))
            .is_some_and(|card| crate::pool::has_subtype(self.pack, card, kind))
    }

    pub(in crate::duel) fn ability_suppressed(&self, id: EntityId) -> Result<bool, DuelError> {
        let Some(owner) = SEATS
            .into_iter()
            .find(|&seat| self.field_cards(seat).any(|card| card == id))
        else {
            return Ok(false);
        };
        let p = self.pokemon_raw(id)?;
        let active = |seat| self.members(seat, ZoneKind::Active).first().copied();
        let foe = opponent(owner);
        let on_bench = active(owner) != Some(id);
        let raw = |card| {
            self.pokemon_raw(card)
                .map_or(None, |printed| printed.ability)
        };
        // Damp removes the printed ability itself, including for Froslass
        // and Cornerstone Mask, not only its Main-phase activation.
        if matches!(p.ability, SelfBomb(_) | Search(_, 23 | 25)) {
            for seat in SEATS {
                for holder in self.field_cards(seat).filter(|&holder| raw(holder) == Damp) {
                    if !self.ability_suppressed(holder)? {
                        return Ok(true);
                    }
                }
            }
        }
        let active_lock = |holder| {
            let Some(card) = active(holder) else {
                return None;
            };
            let rule = raw(card);
            if !matches!(rule, Suppress(1 | 3..=5)) {
                return None;
            }
            if let Some(enemy) = active(opponent(holder)) {
                let blocker = raw(enemy);
                let blocks = |ability, other| match ability {
                    Suppress(1) => other != Suppress(1),
                    Suppress(3) => other != Suppress(3),
                    Suppress(5) => other == Suppress(4),
                    _ => false,
                };
                // If two mutually exclusive suppressors face each other,
                // the one that was already in the Active Spot takes priority.
                if blocks(blocker, rule)
                    && (!blocks(rule, blocker)
                        || self.combat.promoted[entity_index(enemy)]
                            < self.combat.promoted[entity_index(card)]
                        || (self.combat.promoted[entity_index(enemy)]
                            == self.combat.promoted[entity_index(card)]
                            && holder == self.turn.actor))
                {
                    return None;
                }
            }
            rule
        };
        let opposing = active_lock(foe);
        let own = active_lock(owner);
        let both = |rule| opposing == rule || own == rule;
        if !on_bench && opposing == Suppress(1) && p.ability != Suppress(1)
            || both(Suppress(3)) && p.stage == 0 && p.ability != Suppress(3)
            || both(Suppress(5)) && p.prizes > 1 && !p.future
            || opposing == Suppress(4) && self.damage[entity_index(id)] != 0 && p.prizes == 1
        {
            return Ok(true);
        }
        if on_bench
            && p.stage == 2
            && SEATS.into_iter().any(|seat| {
                self.members(seat, ZoneKind::Bench)
                    .iter()
                    .copied()
                    .any(|holder| {
                        raw(holder) == Suppress(6)
                            && !(active_lock(opponent(seat)) == Suppress(4)
                                && self.damage[entity_index(holder)] > 0)
                    })
            })
        {
            return Ok(true);
        }
        if p.stage == 0
            && self.has_card_subtype(id, "V")
            && SEATS.into_iter().any(|seat| {
                self.field_cards(seat)
                    .any(|holder| raw(holder) == Suppress(2))
            })
        {
            return Ok(true);
        }
        if p.element == Element::Colorless && self.stadium() == Some(stadium::Stadium::Watchtower) {
            return Ok(self.affecting_stadium(id).is_some());
        }
        Ok(false)
    }

    pub(in crate::duel) fn trainer_immune(
        &self,
        actor: SeatId,
        target: EntityId,
        supporter: bool,
    ) -> bool {
        let other = opponent(actor);
        if !self.field_cards(other).any(|id| id == target) {
            return false;
        }
        self.pokemon(target)
            .is_ok_and(|p| p.ability == TrainerGuard)
            || supporter
                && self
                    .active(other)
                    .is_ok_and(|id| self.pokemon(id).is_ok_and(|p| p.ability == SupporterGuard))
    }

    pub(in crate::duel) fn blocks_recovery(&self, owner: SeatId) -> bool {
        self.holder_of(opponent(owner), BlockRecovery)
    }
    pub(super) fn hand_energy_allowed(&self, id: EntityId) -> bool {
        self.combat.conditions[entity_index(id)].no_energy != self.turn.number
    }
    pub(in crate::duel) fn blocks_return(&self, owner: SeatId) -> bool {
        self.holder_of(opponent(owner), BlockReturn)
    }
    pub(in crate::duel) fn blocks_trainer_recycle(&self, owner: SeatId, id: EntityId) -> bool {
        matches!(
            self.card_rule(id),
            Ok(CardRules::Item
                | CardRules::Fossil(_)
                | CardRules::Tool(_)
                | CardRules::Supporter
                | CardRules::Stadium(_))
        ) && self.holder_of(opponent(owner), BlockRecycle)
    }

    pub(in crate::duel) fn blocks_ace(&self, seat: SeatId, id: EntityId) -> bool {
        (self.has_card_subtype(id, "ace_spec") || self.has_card_subtype(id, "ACE SPEC"))
            && self.field_cards(opponent(seat)).any(|holder| {
                self.tools[entity_index(holder)].is_some()
                    && self.pokemon(holder).is_ok_and(|p| p.ability == BlockAce)
            })
    }

    pub(in crate::duel) fn guards_counters(
        &self,
        source: EntityId,
        id: EntityId,
    ) -> Result<bool, DuelError> {
        let owner = opponent(self.turn.actor);
        Ok(self.guard_effects(source, id)?
            || self.members(owner, ZoneKind::Bench).contains(&id)
                && self.pokemon(source)?.stage == 0
                && self.holder_of(owner, StellarVeil))
    }
    pub(in crate::duel) fn matches_element(
        &self,
        id: EntityId,
        kind: Element,
    ) -> Result<bool, DuelError> {
        let p = self.pokemon(id)?;
        Ok(p.element == kind
            || match p.ability {
                Dual(1) => matches!(kind, Element::Grass | Element::Fire),
                Dual(2) => {
                    kind == Element::Fighting
                        && self.tools[entity_index(id)].is_some_and(|card| {
                            self.printed_name(card).ok() == Some("驱劲能量 未来")
                        })
                }
                _ => false,
            })
    }
}
