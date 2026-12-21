//! Each assignment has its own seat-bound choice. No hidden deck ordering is
//! exposed between assignments, and all knockouts wait until the final one.
use super::*;
use crate::combat::Distribution;

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn allocate(&mut self, left: u16, bench: bool) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let other = opponent(seat);
        let options = if bench {
            self.members(other, ZoneKind::Bench).to_vec()
        } else {
            self.in_play(other)
        };
        if left == 0 || options.is_empty() {
            return self.knockouts(false);
        }
        self.choose_effect(seat, Technique::Allocate(left, bench), options, 1, 1)
    }

    fn done(&mut self, plan: Distribution) -> Result<(), DuelError> {
        if plan.from == ZoneKind::Deck {
            let zone = self
                .zones
                .get(self.turn.actor, ZoneKind::Deck)
                .ok_or(DuelError::InvalidWorld)?;
            self.trainer_shuffle(zone)?;
        }
        self.knockouts(false)
    }

    pub(in crate::duel) fn distribute(&mut self, plan: Distribution) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        if plan.left == 0 {
            return self.done(plan);
        }
        if plan.bench && self.members(seat, ZoneKind::Bench).is_empty() {
            return self.knockouts(false);
        }
        let mut options = if plan.from == ZoneKind::Attached {
            self.attached(seat, self.active(seat)?)
        } else {
            self.members(seat, plan.from)
                .iter()
                .copied()
                .filter(|&card| {
                    matches!(self.card_rule(card), Ok(CardRules::Energy(_)))
                        && (plan.energy == 8 || self.match_energy(card, plan.energy))
                })
                .collect::<Vec<_>>()
        };
        if options.is_empty() {
            return self.done(plan);
        }
        if plan.from == ZoneKind::Deck {
            for &id in &options {
                self.known[entity_index(id)] = SeatMask::one(seat);
            }
            options.sort_by_key(|&id| self.definition(id).ok());
        }
        self.choose_effect(
            seat,
            Technique::AllocateEnergy(plan),
            options,
            u16::from(!plan.optional),
            1,
        )
    }

    pub(super) fn choose_host(
        &mut self,
        plan: Distribution,
        chosen: &[EntityId],
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        let Some(&energy) = chosen.first() else {
            return self.done(plan);
        };
        let hosts = if let Some(target) = plan.host {
            vec![target]
        } else if plan.own {
            vec![self.active(seat)?]
        } else if plan.bench {
            self.members(seat, ZoneKind::Bench).to_vec()
        } else {
            self.in_play(seat)
        };
        if let [host] = hosts.as_slice() {
            return self.assign(plan, energy, *host);
        }
        self.choose_effect(seat, Technique::ChooseHost(plan, energy), hosts, 1, 1)
    }

    pub(super) fn assign(
        &mut self,
        mut plan: Distribution,
        energy: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let seat = self.turn.actor;
        if plan.from == ZoneKind::Attached {
            let position = self.attached(seat, target).len();
            self.energy[entity_index(energy)] = EnergyEdge::new(target, position);
            self.on_special_attachment(seat, plan.from, energy, target)?;
            self.emit(DuelEvent::EnergyAttached {
                seat,
                energy: self.definition(energy)?,
                target: self.definition(target)?,
            });
        } else {
            self.attach_basic(seat, plan.from, energy, target)?;
            self.known[entity_index(energy)] = SeatMask::EMPTY;
        }
        if plan.same {
            plan.host = Some(target);
        }
        plan.left -= 1;
        self.distribute(plan)
    }
}
