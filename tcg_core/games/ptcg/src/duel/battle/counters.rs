//! Resolve printed attack counters before simultaneous Knock Outs. The
//! movable budget records only counters present before any transfers.
use super::*;
use crate::{combat::Effect, printed::Attack};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CounterPlay {
    Rage(u16),
    Oil,
    Gather,
    Scramble,
    Shots([EntityId; 6], u8),
    Moving {
        remaining: [u16; 9],
        gather: bool,
        from: Option<EntityId>,
        to: Option<EntityId>,
    },
}
use CounterPlay::*;

impl<R: SetupRandom> Duel<'_, R> {
    fn choose_count(&mut self, play: CounterPlay, min: u16, max: u16) -> Result<(), DuelError> {
        let options = (min..=max)
            .map(|n| Decision::Mode(None, 6000 + n))
            .collect();
        self.turn.phase = Phase::AfterAttack(Technique::CounterPlay(play));
        self.offer(
            self.turn.actor,
            DuelWindow::AttackChoice,
            ChoiceSchema::Set { min: 1, max: 1 },
            options,
        )
    }
    fn count_strike(&mut self, actor: SeatId, damage: u16, oil: bool) -> Result<(), DuelError> {
        let active = self.active(actor)?;
        let target = self.active(opponent(actor))?;
        let technique = if oil {
            Technique::Printed(Effect::Neutral, 0)
        } else {
            Technique::Hit
        };
        let action = Attack {
            name: "",
            total: 0,
            cost: [0; 8],
            damage,
            technique,
        };
        self.active_strike(actor, active, target, action)?;
        Ok(())
    }
    pub(super) fn begin_counter_play(&mut self, play: CounterPlay) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let other = opponent(actor);
        let active = self.active(other)?;
        match play {
            Rage(max) => self.choose_count(play, 0, max),
            Oil => self.choose_effect(
                actor,
                Technique::CounterPlay(Shots([active; 6], 0)),
                self.in_play(other),
                1,
                1,
            ),
            Gather | Scramble => {
                if matches!(play, Scramble) && !self.guard_effects(self.active(actor)?, active)? {
                    self.inflict_status(active, CONFUSION)?;
                }
                let mut remaining = [0; 9];
                for (n, id) in self.field_cards(other).enumerate() {
                    if !self.guard_effects(self.active(actor)?, id)?
                        && (!matches!(play, Gather) || id != active)
                    {
                        remaining[n] = self.damage[entity_index(id)] / 10;
                    }
                }
                self.budget_counters(remaining, matches!(play, Gather))
            }
            _ => Err(DuelError::InvalidWorld),
        }
    }
    fn counter_targets(&self, from: EntityId, gather: bool) -> Result<Vec<EntityId>, DuelError> {
        let source = self.active(self.turn.actor)?;
        let other = opponent(self.turn.actor);
        let mut ids = vec![];
        for id in self.field_cards(other) {
            if id != from
                && (!gather || id == self.active(other)?)
                && !self.guards_counters(source, id)?
            {
                ids.push(id);
            }
        }
        Ok(ids)
    }
    fn budget_counters(&mut self, remaining: [u16; 9], gather: bool) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let mut cards = vec![];
        for (i, id) in self.field_cards(opponent(actor)).enumerate() {
            if remaining[i] > 0 && !self.counter_targets(id, gather)?.is_empty() {
                cards.push(id);
            }
        }
        if cards.is_empty() {
            return self.knockouts(false);
        }
        self.choose_effect(
            actor,
            Technique::CounterPlay(Moving {
                remaining,
                gather,
                from: None,
                to: None,
            }),
            cards,
            0,
            1,
        )
    }
    pub(super) fn finish_counter_play(
        &mut self,
        play: CounterPlay,
        answers: &[Decision],
    ) -> Result<(), DuelError> {
        let actor = self.turn.actor;
        let other = opponent(actor);
        match (play, answers) {
            (Rage(_), [Decision::Mode(None, value)]) => {
                let counters = value - 6000;
                self.hit(self.active(actor)?, counters * 10)?;
                self.count_strike(actor, counters * 20, false)?;
            }
            (Shots(mut selected, n), [Decision::AttackChoice(id)]) => {
                selected[n as usize] = *id;
                if n < 5 {
                    return self.choose_effect(
                        actor,
                        Technique::CounterPlay(Shots(selected, n + 1)),
                        self.in_play(other),
                        1,
                        1,
                    );
                }
                for target in self.in_play(other) {
                    let damage = selected.iter().filter(|&&id| id == target).count() as u16 * 20;
                    if damage == 0 {
                        continue;
                    }
                    if target == self.active(other)? {
                        self.count_strike(actor, damage, true)?;
                    } else {
                        self.bench_strike(actor, target, damage)?;
                    }
                }
            }
            (Moving { from: None, .. }, []) => {}
            (
                Moving {
                    remaining,
                    gather,
                    from,
                    to: None,
                },
                [Decision::AttackChoice(id)],
            ) => {
                let source = from.unwrap_or(*id);
                let targets = self.counter_targets(source, gather)?;
                let target = if from.is_some() {
                    *id
                } else if let [only] = targets.as_slice() {
                    *only
                } else {
                    return self.choose_effect(
                        actor,
                        Technique::CounterPlay(Moving {
                            remaining,
                            gather,
                            from: Some(source),
                            to: None,
                        }),
                        targets,
                        1,
                        1,
                    );
                };
                let slot = self
                    .field_cards(other)
                    .position(|x| x == source)
                    .ok_or(DuelError::InvalidChoice)?;
                return self.choose_count(
                    Moving {
                        remaining,
                        gather,
                        from: Some(source),
                        to: Some(target),
                    },
                    1,
                    remaining[slot],
                );
            }
            (
                Moving {
                    mut remaining,
                    gather,
                    from: Some(source),
                    to: Some(target),
                },
                [Decision::Mode(None, value)],
            ) => {
                let counters = value - 6000;
                let slot = self
                    .field_cards(other)
                    .position(|x| x == source)
                    .ok_or(DuelError::InvalidChoice)?;
                remaining[slot] -= counters;
                self.damage[entity_index(source)] -= counters * 10;
                self.hit(target, counters * 10)?;
                return self.budget_counters(remaining, gather);
            }
            _ => return Err(DuelError::InvalidChoice),
        }
        self.knockouts(false)
    }
}
