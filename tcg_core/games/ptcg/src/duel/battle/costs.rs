//! Decisions taken before computing attack damage. Every cost is paid only after
//! the complete selection has been validated against the offered handles.
use super::*;
use crate::combat::Effect::{self, *};

impl<'p, R: SetupRandom> Duel<'p, R> {
    pub(super) fn printed_attack(
        &self,
        id: EntityId,
        rule: Effect,
    ) -> Result<crate::printed::Attack<'p>, DuelError> {
        self.pokemon(self.combat.history.donor.unwrap_or(id))?
            .attacks
            .iter()
            .find(|a| matches!(a.technique,Technique::Printed(e,_) if e==rule))
            .copied()
            .ok_or(DuelError::InvalidWorld)
    }
    pub(super) fn cost_options(
        &mut self,
        seat: SeatId,
        rule: Effect,
        x: u16,
    ) -> Result<bool, DuelError> {
        let host = self.active(seat)?;
        let own = self.in_play(seat);
        let bench = self.members(seat, ZoneKind::Bench);
        let hand = self.members(seat, ZoneKind::Hand);
        let mut min = 0;
        let mut max = 60;
        let mut opts = match rule {
            HydroHand | BasicHand | ToolHand | MixedThrow | GrassKo | PayGreen | Flood
            | PayHand | HandToTarget => {
                match rule {
                    HydroHand => max = 2,
                    PayHand => {
                        min = 1;
                        max = 1;
                    }
                    GrassKo => {
                        min = 6;
                        max = 6;
                    }
                    PayGreen => {
                        min = x;
                        max = x;
                    }
                    HandToTarget => max = 3,
                    _ => {}
                }
                hand.iter()
                    .copied()
                    .filter(|&id| match rule {
                        ToolHand => matches!(self.card_rule(id), Ok(CardRules::Tool(_))),
                        HydroHand | Flood => self.match_energy(id, 5),
                        GrassKo | PayGreen => self.match_energy(id, 3),
                        PayHand => true,
                        HandToTarget => matches!(
                            self.card_rule(id),
                            Ok(CardRules::Special(_) | CardRules::Energy(_))
                        ),
                        _ => matches!(self.card_rule(id), Ok(CardRules::Energy(_))),
                    })
                    .collect()
            }
            ThrowTools => own.iter().flat_map(|&id| self.equipped(id)).collect(),
            WaterField | ThrowBench | FieldFour | BasicField | GrassField | ThrowBasic => {
                max = match rule {
                    ThrowBench | ThrowBasic => 2,
                    FieldFour => 4,
                    GrassField => 3,
                    _ => 60,
                };
                let list = if matches!(rule, ThrowBench | ThrowBasic) {
                    bench
                } else {
                    &own
                };
                list.iter()
                    .flat_map(|&p| self.attached(seat, p).into_iter().map(move |c| (p, c)))
                    .filter(|&(id, c)| match rule {
                        WaterField => self.attached_type(seat, id, c, 5),
                        GrassField => self.attached_type(seat, id, c, 3),
                        BasicField | ThrowBasic => {
                            matches!(self.card_rule(c), Ok(CardRules::Energy(_)))
                        }
                        _ => true,
                    })
                    .map(|(_, c)| c)
                    .collect()
            }
            Slug | SteelStrike | MayElectric | MayFight | MayPay => {
                max = match rule {
                    Slug => 5,
                    MayFight => 1,
                    _ => 2,
                };
                match rule {
                    Slug => self.of_type(seat, host, 4),
                    SteelStrike => self.of_type(seat, host, 7),
                    MayElectric => self.of_type(seat, host, 1),
                    MayFight => self.of_type(seat, host, 0),
                    _ => self.attached(seat, host),
                }
            }
            ReturnBee => {
                min = 1;
                max = 1;
                bench
                    .iter()
                    .copied()
                    .filter(|&id| {
                        self.definition(id).ok().and_then(|d| self.pool.name(d)) == Some("三蜜蜂")
                    })
                    .collect()
            }
            MayBreak => {
                max = 1;
                SEATS
                    .into_iter()
                    .find_map(|s| self.members(s, ZoneKind::Stadium).first().copied())
                    .into_iter()
                    .collect()
            }
            MayHurt | MayDrop | MayRest | MayRecycle | ReturnPower => {
                if rule == MayDrop && hand.is_empty()
                    || rule == ReturnPower && self.attached(seat, host).is_empty()
                {
                    return Ok(false);
                }
                max = 1;
                vec![host]
            }
            _ => return Ok(false),
        };
        if rule == MayPay {
            // An indivisible optional cost needs a separate yes/no before choosing the two cards.
            if opts.len() < 2 {
                return Ok(false);
            }
            opts = vec![host];
            max = 1;
        }
        if opts.len() < usize::from(min) {
            self.knockouts(false)?;
            return Ok(true);
        }
        if opts.is_empty() && rule != Flood {
            return Ok(false);
        }
        if opts.is_empty() {
            self.paid_attack(rule, x, &[])?;
        } else {
            let max = max.min(opts.len() as u16);
            self.choose_effect(seat, Technique::Pay(rule, x), opts, min, max)?;
        }
        Ok(true)
    }

    pub(super) fn paid_attack(
        &mut self,
        rule: Effect,
        x: u16,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let source = self.active(seat)?;
        let target = self.active(other)?;
        let mut attack = self.printed_attack(source, rule)?;
        let mut count = cards.len() as u16;
        let yes = !cards.is_empty();
        match rule {
            HydroHand | BasicHand | MixedThrow | ToolHand | GrassKo | PayGreen | PayHand
            | HandToTarget => {
                if rule == MixedThrow {
                    let mut mask = 0u16;
                    for &id in cards {
                        if let CardRules::Energy(e) = self.card_rule(id)? {
                            mask |= 1 << (*e as u8);
                        }
                    }
                    count = mask.count_ones() as u16;
                }
                self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, cards)?;
                if rule == GrassKo && !self.guard_effects(source, target)? {
                    self.instant_ko(target)?;
                }
                if matches!(rule, PayGreen | PayHand | GrassKo) {
                    count = 0;
                }
                if rule == HandToTarget {
                    return self.choose_effect(
                        seat,
                        Technique::SelectedDamage(rule, count * x),
                        self.in_play(other),
                        1,
                        1,
                    );
                }
            }
            Flood => {
                for &id in cards {
                    let order = self.attached(seat, source).len();
                    self.move_cards(seat, ZoneKind::Hand, ZoneKind::Attached, &[id])?;
                    self.energy[entity_index(id)] = EnergyEdge::new(source, order);
                    self.on_special_attachment(seat, ZoneKind::Hand, id, source)?;
                }
                count = self.typed_units(seat, source, 5)?;
            }
            ThrowTools => {
                for &card in cards {
                    let id = self
                        .in_play(seat)
                        .into_iter()
                        .find(|&id| self.equipped(id).any(|c| c == card))
                        .ok_or(DuelError::InvalidChoice)?;
                    self.discard_single_tool(seat, id, card)?;
                }
            }
            ReturnBee => {
                self.remove_stack(seat, cards[0], ZoneKind::Deck, true)?;
                self.shuffle_stack(seat)?;
                count = 0;
            }
            MayBreak => {
                if yes {
                    self.discard_stadium()?;
                }
            }
            MayDrop => {
                if yes {
                    let hand = self.members(seat, ZoneKind::Hand).to_vec();
                    self.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &hand)?;
                }
            }
            MayPay if cards == [source] => {
                return self.choose_effect(
                    seat,
                    Technique::Pay(rule, x),
                    self.attached(seat, source),
                    2,
                    2,
                );
            }
            ReturnPower => {
                if yes {
                    let attached = self.attached(seat, source);
                    self.return_energy(seat, &attached, ZoneKind::Hand)?;
                }
            }
            MayHurt | MayRest | MayRecycle => {}
            _ => {
                self.discard_for_attack(seat, cards)?;
                if rule == MayPay {
                    count = u16::from(yes);
                }
            }
        }
        attack.damage = attack.damage.saturating_add(count.saturating_mul(x));
        self.active_strike(seat, source, target, attack)?;
        if yes {
            match rule {
                MayHurt => self.friendly_strike(seat, source, if x == 120 { 50 } else { 30 })?,
                MayRest => {
                    self.combat.conditions[entity_index(source)].block_attack =
                        self.turn.number.saturating_add(2)
                }
                MayRecycle => {
                    self.remove_stack(seat, source, ZoneKind::Deck, true)?;
                    self.shuffle_stack(seat)?;
                }
                _ => {}
            }
        }
        self.knockouts(false)
    }
}
