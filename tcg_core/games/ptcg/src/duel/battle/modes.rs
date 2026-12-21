//! Attack selection is distinct from choosing card handles. Blind Prize options
//! only encode a slot, never the underlying definition or entity.
use super::*;
use crate::combat::{
    Effect::{self, *},
    Technique::*,
};
use crate::printed::Element;
impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn select_mode(&mut self, rule: Effect, blocked: bool) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let target = self.active(other)?;
        let mut choices = vec![];
        let mut chooser = seat;
        match rule {
            ChangeWeak if !blocked => choices.extend((5300..5309).map(|n| Decision::Mode(None, n))),
            PickStatus if self.flip(seat)? && !blocked => {
                choices.extend((5400..5405).map(|n| Decision::Mode(None, n)))
            }
            TrainerLock => choices.extend((5500..5502).map(|n| Decision::Mode(None, n))),
            SpyPrize | RevealPrize => {
                let owner = if rule == SpyPrize { other } else { seat };
                for (i, &id) in self.members(owner, ZoneKind::Prize).iter().enumerate() {
                    if self.known[entity_index(id)] != ALL {
                        choices.push(Decision::Mode(None, 5600 + i as u16));
                    }
                }
                if rule == RevealPrize {
                    choices.push(Decision::Mode(None, 5700));
                }
            }
            Seal | CopyActive | CopyTera | CopyN | CopyHeads | CopyField | CopyByFoe | CopyDeck
            | CopyMill => {
                if (rule == Seal && blocked)
                    || (matches!(rule, CopyHeads | CopyField) && !self.flip(seat)?)
                    || (rule == CopyTera && !self.pokemon(target)?.tera)
                {
                    return self.knockouts(false);
                }
                let donors = match rule {
                    CopyN => self
                        .members(seat, ZoneKind::Bench)
                        .iter()
                        .copied()
                        .filter(|&id| {
                            self.definition(id)
                                .ok()
                                .and_then(|id| self.pool.name(id))
                                .is_some_and(|s| s.starts_with("N的"))
                        })
                        .collect(),
                    CopyByFoe => {
                        chooser = other;
                        self.in_play(other)
                    }
                    CopyField => self.in_play(other),
                    CopyDeck => {
                        let top = self
                            .members(other, ZoneKind::Deck)
                            .iter()
                            .take(10)
                            .copied()
                            .collect::<Vec<_>>();
                        self.emit(DuelEvent::CardsRevealed {
                            cards: self.definitions(&top)?,
                        });
                        for &id in &top {
                            self.known[entity_index(id)] = ALL;
                        }
                        top
                    }
                    CopyMill => {
                        let top = self.members(seat, ZoneKind::Deck).first().copied();
                        self.take_top(seat, 1, ZoneKind::Discard)?;
                        top.filter(|&id|matches!(self.card_rule(id),Ok(CardRules::Pokemon(p)) if p.prizes==1)).into_iter().collect()
                    }
                    _ => vec![target],
                };
                for id in donors {
                    if let Ok(CardRules::Pokemon(p)) = self.card_rule(id) {
                        for (i, attack) in p.attacks.iter().enumerate() {
                            if rule != Seal
                                && matches!(
                                    attack.technique,
                                    Printed(
                                        CopyActive
                                            | CopyTera
                                            | CopyN
                                            | CopyHeads
                                            | CopyField
                                            | CopyByFoe
                                            | CopyDeck
                                            | CopyMill,
                                        _
                                    )
                                )
                            {
                                continue;
                            }
                            choices.push(Decision::Mode(Some(id), 5000 + i as u16));
                        }
                    }
                }
                if rule == CopyDeck {
                    choices.push(Decision::Mode(None, 5700));
                }
            }
            _ => {}
        }
        if choices.is_empty() {
            return self.knockouts(false);
        }
        self.turn.phase = Phase::AfterAttack(Modes(rule));
        self.offer(
            chooser,
            DuelWindow::AttackChoice,
            ChoiceSchema::Option,
            choices,
        )
    }
    pub(super) fn resolve_mode(
        &mut self,
        rule: Effect,
        choices: &[Decision],
    ) -> Result<(), DuelError> {
        let [Decision::Mode(card, code)] = choices else {
            return Err(DuelError::InvalidChoice);
        };
        let seat = self.turn.actor;
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let d = entity_index(target);
        let next = self.turn.number.saturating_add(1);
        match rule {
            Seal => self.combat.conditions[d].block_move = Some((next, code - 5000)),
            TrainerLock => {
                if *code == 5500 {
                    self.combat.item_lock = next;
                } else {
                    self.combat.history.no_support = next;
                }
            }
            ChangeWeak => {
                let element = [
                    Element::Fighting,
                    Element::Lightning,
                    Element::Psychic,
                    Element::Grass,
                    Element::Fire,
                    Element::Water,
                    Element::Darkness,
                    Element::Metal,
                    Element::Dragon,
                ][usize::from(code - 5300)];
                self.combat.conditions[d].shift_weakness = Some((u16::MAX, element));
            }
            PickStatus => self.inflict_status(target, 1u16 << (code - 5400))?,
            SpyPrize | RevealPrize => {
                let owner = if rule == SpyPrize { other } else { seat };
                if *code != 5700 {
                    let id = self.members(owner, ZoneKind::Prize)[usize::from(code - 5600)];
                    let viewers = if rule == RevealPrize {
                        self.known[entity_index(id)] = ALL;
                        ALL
                    } else {
                        SeatMask::one(seat)
                    };
                    self.events.push(Notice {
                        event: DuelEvent::CardsRevealed {
                            cards: self.definitions(&[id])?,
                        },
                        viewers,
                    });
                }
                if rule == RevealPrize {
                    let mut attack = self.printed_attack(source, rule)?;
                    if *code != 5700 {
                        attack.damage = attack.damage.saturating_add(80);
                    }
                    self.active_strike(seat, source, target, attack)?;
                }
            }
            _ => {
                if rule == CopyDeck {
                    self.shuffle_stack(other)?;
                }
                if let Some(id) = *card {
                    self.combat.history.donor = Some(id);
                    return self.attack(seat, source, Self::attack_code(source, id, code - 5000));
                }
            }
        }
        self.knockouts(false)
    }
}
