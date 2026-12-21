//! Hidden choices that must not project a card handle to the answering seat.

use super::*;

#[derive(Clone, Copy)]
pub(super) enum Question {
    Copy,
    Guess(EntityId),
    Prize,
    Hand(EntityId),
    Exchange { prize: EntityId, hand: EntityId },
}

impl<R: SetupRandom> Duel<'_, R> {
    /// A copied supporter supplies only its effect. Its physical card stays
    /// in the opposing hand and is still affected by whole-hand instructions.
    pub(in crate::duel) fn copy_supporter(&mut self, seat: SeatId) -> Result<(), DuelError> {
        let hand = self.members(opponent(seat), ZoneKind::Hand);
        let mut decisions = vec![Decision::TrainerAnswer(0)];
        for (slot, &card) in hand.iter().enumerate() {
            if !matches!(self.card_rule(card)?, CardRules::Supporter) {
                continue;
            }
            let mut policy = self.item_policy(card)?;
            let item = policy.item;
            let last = if item.rocket_knockout {
                self.turn.last_rocket_knockout[index(seat)]
            } else {
                self.turn.last_knockout[index(seat)]
            };
            if (item.after_knockout || item.rocket_knockout)
                && (last == 0 || last.checked_add(1) != Some(self.turn.number))
            {
                continue;
            }
            policy.state.virtual_source = Some((card, seat));
            policy.state.blocked = self.trainer_guards(item.card, true);
            let source = self
                .world
                .bind_entity(card)
                .ok_or(DuelError::InvalidWorld)?;
            if policy.timing_allows(&self.world, seat, source, item.timing)
                && item.cost.is_none_or(|cost| {
                    !cost.bind
                        && self.item_payment_options(seat, source, policy, cost).len()
                            >= usize::from(cost.count[0])
                })
            {
                decisions.push(Decision::TrainerAnswer(slot as u16 + 1));
            }
        }
        let mut cards = self.definitions(hand)?;
        if cards.is_empty() {
            return self.knockouts(false);
        }
        cards.sort_by_key(|&id| self.pool.key(id));
        self.events.push(Notice {
            event: DuelEvent::CardsRevealed { cards },
            viewers: SeatMask::one(seat),
        });
        self.turn.phase = Phase::ResolveItem;
        self.turn.trainer.question = Some(Question::Copy);
        self.offer(
            seat,
            DuelWindow::ItemSearch,
            ChoiceSchema::Option,
            decisions,
        )
    }

    pub(in crate::duel) fn shown_prizes(&self) -> Result<Vec<(SeatId, u16, CardDefId)>, DuelError> {
        let mut visible = Vec::new();
        for seat in SEATS {
            for (pos, &id) in self.members(seat, ZoneKind::Prize).iter().enumerate() {
                if self.known[entity_index(id)] == ALL {
                    visible.push((seat, pos as u16, self.definition(id)?));
                }
            }
        }
        Ok(visible)
    }

    pub(super) fn offer_question(&mut self, q: Question) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let other = opponent(actor);
        let (chooser, values): (_, Vec<u16>) = match q {
            Question::Copy => return Err(DuelError::InvalidWorld),
            // Always offer the same whole range, independent of the chosen printing.
            Question::Guess(_) => (other, (10..=400).step_by(10).collect()),
            Question::Prize => (
                actor,
                self.members(other, ZoneKind::Prize)
                    .iter()
                    .enumerate()
                    .filter(|&(_, &card)| self.known[entity_index(card)] != ALL)
                    .map(|(i, _)| i as u16)
                    .collect(),
            ),
            Question::Hand(_) => (
                actor,
                (0..self.members(other, ZoneKind::Hand).len() as u16).collect(),
            ),
            Question::Exchange { .. } => (actor, vec![0, 1]),
        };
        if values.is_empty() {
            return Err(DuelError::InvalidWorld);
        }
        self.offer(
            chooser,
            DuelWindow::ItemSearch,
            ChoiceSchema::Option,
            values.into_iter().map(Decision::TrainerAnswer).collect(),
        )
    }

    pub(in crate::duel) fn trainer_labels(&self, viewer: SeatId) -> Result<Vec<String>, DuelError> {
        let (Some(q), Some(pending)) = (
            self.turn.trainer.question,
            self.pending.as_ref().filter(|p| p.seat == viewer),
        ) else {
            return Ok(Vec::new());
        };
        let name = |id| {
            self.pool
                .name(self.definition(id)?)
                .ok_or(DuelError::InvalidWorld)
        };
        pending
            .decisions
            .iter()
            .map(|decision| {
                let Decision::TrainerAnswer(value) = *decision else {
                    return Err(DuelError::InvalidWorld);
                };
                Ok(match q {
                    Question::Copy if value == 0 => "不复制支援者".to_owned(),
                    Question::Copy => format!(
                        "复制「{}」的效果",
                        name(
                            self.members(opponent(viewer), ZoneKind::Hand)[usize::from(value - 1)]
                        )?
                    ),
                    Question::Guess(id) => format!("猜测「{}」的 HP 为 {value}", name(id)?),
                    Question::Prize => format!("查看对手第 {} 张背面奖赏卡", value + 1),
                    Question::Hand(_) => format!("盲选随机排列后的第 {} 张手牌", value + 1),
                    Question::Exchange { prize, hand } => format!(
                        "{} · 奖赏「{}」与手牌「{}」",
                        if value == 1 { "交换" } else { "不交换" },
                        name(prize)?,
                        name(hand)?
                    ),
                })
            })
            .collect()
    }

    pub(in crate::duel) fn answer_question(&mut self, value: u16) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let other = opponent(actor);
        match self
            .turn
            .trainer
            .question
            .take()
            .ok_or(DuelError::InvalidChoice)?
        {
            Question::Copy if value == 0 => return self.knockouts(false),
            Question::Copy => {
                let card = self.members(other, ZoneKind::Hand)[usize::from(value - 1)];
                let item = self.item_program(card)?;
                let source = self
                    .world
                    .bind_entity(card)
                    .ok_or(DuelError::InvalidWorld)?;
                self.turn.trainer.copied = Some(card);
                self.turn.trainer.blocked = self.trainer_guards(item.card, true);
                self.turn.trainer_heads = None;
                self.turn.trainer.switched = false;
                self.turn.trainer.other_heads = None;
                self.item = Some(Vm::new(
                    self.pack,
                    item.card,
                    item.effect,
                    Origin {
                        actor,
                        source,
                        chain_item: None,
                    },
                    Default::default(),
                    Vec::new(),
                )?);
                self.emit(DuelEvent::CardsRevealed {
                    cards: vec![item.card],
                });
                if item.cost.is_some() {
                    return self.open_item_cost(actor, source);
                }
            }
            Question::Guess(card) => {
                let correct = self.pokemon_raw(card)?.hp == value;
                self.known[entity_index(card)] = ALL;
                self.emit(DuelEvent::CardsRevealed {
                    cards: vec![self.definition(card)?],
                });
                self.take_top(if correct { other } else { actor }, 4, ZoneKind::Hand)?;
            }
            Question::Prize => {
                let prize = self.members(other, ZoneKind::Prize)[usize::from(value)];
                self.turn.trainer.question = Some(Question::Hand(prize));
            }
            Question::Hand(prize) => {
                // Shuffle a private permutation, leaving the actual hand untouched.
                let mut hand = self.members(other, ZoneKind::Hand).to_vec();
                for i in (1..hand.len()).rev() {
                    let n = NonZeroU16::new(i as u16 + 1).ok_or(DuelError::InvalidWorld)?;
                    let j = self
                        .random
                        .choose(RandomAction::ShuffleAfterSearch(other), n)?;
                    if j >= n.get() {
                        return Err(DuelError::InvalidWorld);
                    }
                    hand.swap(i, usize::from(j));
                }
                self.turn.trainer.question = Some(Question::Exchange {
                    prize,
                    hand: hand[usize::from(value)],
                });
            }
            Question::Exchange { prize, hand } => {
                let face_up = if value == 1 {
                    let a = self.world.locate(prize).ok_or(DuelError::InvalidWorld)?;
                    let b = self.world.locate(hand).ok_or(DuelError::InvalidWorld)?;
                    self.world
                        .move_entity(prize, b, IncarnationChange::Preserve)?;
                    self.world
                        .move_entity(hand, a, IncarnationChange::Preserve)?;
                    self.known[entity_index(prize)] = SeatMask::one(actor);
                    hand
                } else {
                    prize
                };
                self.known[entity_index(face_up)] = ALL;
                self.emit(DuelEvent::CardsRevealed {
                    cards: vec![self.definition(face_up)?],
                });
            }
        }
        self.resolve_item()
    }

    pub(in crate::duel) fn pay_copy(&mut self, decisions: &[Decision]) -> Result<(), DuelError> {
        let card = self.turn.trainer.copied.ok_or(DuelError::InvalidChoice)?;
        let cost = self
            .item_program(card)?
            .cost
            .ok_or(DuelError::InvalidChoice)?;
        if decisions.len() != usize::from(cost.count[0]) {
            return Err(DuelError::InvalidChoice);
        }
        let mut cards = Vec::new();
        for &choice in decisions {
            let Decision::ItemPayment(id) = choice else {
                return Err(DuelError::InvalidChoice);
            };
            self.known[entity_index(id.entity)] = SeatMask::EMPTY;
            cards.push(id.entity);
        }
        self.move_cards(self.turn.actor, ZoneKind::Hand, ZoneKind::Discard, &cards)?;
        self.resolve_item()
    }
}
