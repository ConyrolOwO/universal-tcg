//! Attack target selection uses the same seat-local handles as other actions.
use super::*;
use Technique::*;

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn in_play(&self, seat: SeatId) -> Vec<EntityId> {
        self.members(seat, ZoneKind::Active)
            .iter()
            .chain(self.members(seat, ZoneKind::Bench))
            .copied()
            .collect()
    }
    pub(super) fn attached_type(
        &self,
        seat: SeatId,
        host: EntityId,
        id: EntityId,
        ty: u16,
    ) -> bool {
        self.provided_energy(seat, host, id)
            .is_ok_and(|e| e.provides_index(ty.into()))
    }
    pub(super) fn match_energy(&self, id: EntityId, ty: u16) -> bool {
        matches!(self.card_rule(id),Ok(CardRules::Energy(element)) if element.energy_index()==Some(ty.into()))
    }
    pub(in crate::duel) fn restore_hp(&mut self, id: EntityId, x: u16) -> Result<(), DuelError> {
        if !self.heal_allowed(id)? {
            return Ok(());
        }
        let damage = &mut self.damage[entity_index(id)];
        let amount = x.min(*damage);
        *damage -= amount;
        if amount > 0 {
            self.combat.healed[entity_index(id)] = self.turn.number;
            self.emit(DuelEvent::Healed {
                target: self.definition(id)?,
                amount,
            });
        }
        Ok(())
    }
    fn matches_search(&self, id: EntityId, ty: u16) -> bool {
        if ty == 9 {
            return true;
        }
        if ty == 8 {
            return matches!(
                self.card_rule(id),
                Ok(CardRules::Energy(_) | CardRules::Special(_))
            );
        }
        match self.card_rule(id) {
            Ok(CardRules::Pokemon(p)) => {
                ty == 1 || ty == if p.evolves_from.is_none() { 4 } else { 5 }
            }
            Ok(CardRules::Energy(_)) => ty == 0,
            Ok(CardRules::Stadium(_)) => ty == 6,
            Ok(CardRules::Tool(_)) => ty == 7,
            Ok(CardRules::Item | CardRules::Fossil(_)) => ty == 3,
            Ok(CardRules::Supporter) => ty == 2,
            _ => false,
        }
    }
    pub(super) fn open_targets(
        &mut self,
        rule: Technique,
        blocked: bool,
    ) -> Result<bool, DuelError> {
        let actor = self.turn.actor;
        let other = opponent(actor);
        let mut chooser = actor;
        let mut count = 1;
        let mut private = false;
        let mut options = match rule {
            Printed(effect, _) => {
                use crate::combat::Effect::*;
                match effect {
                    DrainTarget | ZapTarget | LuckyTarget => self.in_play(other),
                    DrainThree | WoundedTargets => {
                        count = 3;
                        self.in_play(other)
                            .into_iter()
                            .filter(|&id| effect == DrainThree || self.damage[entity_index(id)] > 0)
                            .collect()
                    }
                    DrainBench | FireBench | DrainEx => self
                        .members(other, ZoneKind::Bench)
                        .iter()
                        .copied()
                        .filter(|&id| {
                            effect != DrainEx || self.pokemon(id).is_ok_and(|p| p.prizes >= 2)
                        })
                        .collect(),
                    _ => return Err(DuelError::InvalidChoice),
                }
            }
            HealOne(_) => self.in_play(actor),
            HealBench(_) | FriendlyHit(_) => self.members(actor, ZoneKind::Bench).to_vec(),
            Targets(_, n) | PlaceGroup(_, n) => {
                count = n;
                self.in_play(other)
            }
            BenchGroup(_, n) => {
                count = n;
                self.members(other, ZoneKind::Bench).to_vec()
            }
            Recall(n) => {
                count = n;
                self.attached(actor, self.active(actor)?)
            }
            DiscardHand(n) => {
                chooser = other;
                count = n;
                self.members(other, ZoneKind::Hand).to_vec()
            }
            GustHeads | GustHit(_) => {
                if blocked || (rule == GustHeads && !self.flip(actor)?) {
                    return Ok(false);
                }
                self.members(other, ZoneKind::Bench).to_vec()
            }
            RecoverUpTo(n, t) | Find(n, t) | Recover(n, t) | Charge(n, t) | Recharge(n, t) => {
                private = matches!(rule, Find(..) | Charge(..));
                let zone = if private {
                    ZoneKind::Deck
                } else {
                    ZoneKind::Discard
                };
                count = n;
                let mut candidates = vec![];
                for id in self.members(actor, zone).to_vec() {
                    if zone == ZoneKind::Discard && !self.can_reclaim(id) {
                        continue;
                    }
                    if private {
                        self.known[entity_index(id)] = SeatMask::one(actor);
                    }
                    if if matches!(rule, Charge(..) | Recharge(..)) {
                        self.match_energy(id, t)
                    } else {
                        self.matches_search(id, t)
                    } {
                        candidates.push(id);
                    }
                }
                if private {
                    candidates.sort_by_key(|&id| self.definition(id).ok());
                    if candidates.is_empty() {
                        self.trainer_shuffle(self.zones.get(actor, ZoneKind::Deck).unwrap())?;
                    }
                }
                candidates
            }
            _ => return Err(DuelError::InvalidChoice),
        };
        if matches!(rule, HealOne(_) | HealBench(_)) {
            options.retain(|&id| self.damage[entity_index(id)] > 0);
        }
        if options.is_empty() {
            return Ok(false);
        }
        let max = count.min(options.len() as u16);
        self.choose_effect(
            chooser,
            rule,
            options,
            if private || matches!(rule, RecoverUpTo(..)) {
                0
            } else {
                max
            },
            max,
        )?;
        Ok(true)
    }
    fn attack_selected(&mut self, id: EntityId, value: u16) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let owner = opponent(actor);
        if id != self.active(owner)? {
            return self.bench_strike(actor, id, value);
        }
        let source = self.active(actor)?;
        let Phase::AfterAttack(rule) = self.turn.phase else {
            return Err(DuelError::InvalidWorld);
        };
        let mut attack = *self
            .pokemon(self.combat.history.donor.unwrap_or(source))?
            .attacks
            .iter()
            .find(|a| a.technique == rule)
            .ok_or(DuelError::InvalidWorld)?;
        attack.damage = value;
        self.active_strike(actor, source, id, attack)?;
        Ok(())
    }
    pub(super) fn apply_targets(
        &mut self,
        rule: Technique,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let other = opponent(actor);
        match (rule, cards) {
            (HealOne(x) | HealBench(x), [id]) => self.restore_hp(*id, x)?,
            (FriendlyHit(x), [id]) => self.friendly_strike(actor, *id, x)?,
            (PlaceGroup(n, _), _) => {
                for &id in cards {
                    if !self.guards_counters(self.active(actor)?, id)? {
                        self.hit(id, 10 * n)?;
                    }
                }
            }
            (BenchGroup(x, _) | Targets(x, _) | Printed(_, x), _) => {
                for &id in cards {
                    self.attack_selected(id, x)?;
                }
            }
            (GustHeads | GustHit(_), [id]) => {
                let old = self.active(other)?;
                self.move_cards(other, ZoneKind::Active, ZoneKind::Bench, &[old])?;
                self.move_cards(other, ZoneKind::Bench, ZoneKind::Active, &[*id])?;
                if let GustHit(x) = rule {
                    self.attack_selected(*id, x)?;
                }
            }
            (Recall(_), _) => {
                if self.blocks_return(actor) {
                    return Ok(());
                }
                for &card in cards {
                    self.energy[entity_index(card)] = EnergyEdge::default();
                    self.known[entity_index(card)] = ALL;
                }
                self.move_cards(actor, ZoneKind::Attached, ZoneKind::Hand, cards)?;
            }
            (DiscardHand(_), _) => {
                self.move_cards(other, ZoneKind::Hand, ZoneKind::Discard, cards)?
            }
            (RecoverUpTo(..) | Find(..) | Recover(..) | Charge(..) | Recharge(..), _) => {
                let deck = matches!(rule, Find(..) | Charge(..));
                let source = if deck {
                    ZoneKind::Deck
                } else {
                    ZoneKind::Discard
                };
                if matches!(rule, Charge(..) | Recharge(..)) {
                    let active = self.active(actor)?;
                    for &id in cards {
                        let position = self.attached(actor, active).len();
                        self.move_cards(actor, source, ZoneKind::Attached, &[id])?;
                        self.energy[entity_index(id)] = EnergyEdge::new(active, position);
                        self.emit(DuelEvent::EnergyAttached {
                            seat: actor,
                            energy: self.definition(id)?,
                            target: self.definition(active)?,
                        });
                    }
                } else {
                    let reveal = !matches!(rule, Find(_, 9));
                    for &id in cards {
                        self.known[entity_index(id)] =
                            if reveal { ALL } else { SeatMask::one(actor) };
                    }
                    if reveal && !cards.is_empty() {
                        self.emit(DuelEvent::CardsRevealed {
                            cards: self.definitions(cards)?,
                        });
                    }
                    self.move_cards(actor, source, ZoneKind::Hand, cards)?;
                }
                if deck {
                    self.trainer_shuffle(self.zones.get(actor, ZoneKind::Deck).unwrap())?;
                }
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        Ok(())
    }
}
