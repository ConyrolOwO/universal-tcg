//! Resolve a choice between countering and taking control. The same lower
//! item stays on the chain and keeps its original payment and source identity.

use super::*;
use crate::spells::remake::Redeclaration;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, ControlPrice};

pub(super) const CONTROL: ResumePayload = ResumePayload([0xCE; 64]);
const COUNTER: u32 = 0;
const TAKE: u32 = 1;
const KEEP: u32 = 0;
const REMAKE: u32 = 1;

#[derive(Clone)]
pub(super) struct PendingControl {
    origin: Origin,
    id: ChainId,
    destination: u32,
    stage: Stage,
}

#[derive(Clone)]
enum Stage {
    Payment,
    Transfer,
    Election,
    Draft(Vec<ChoiceAnswer>),
}

fn step(actor: SeatId, kind: ChoiceKind) -> HostStep<VmOutcome> {
    HostStep::NeedChoice {
        request: ChoiceRequest {
            player: actor,
            kind,
        },
        payload: CONTROL,
    }
}
fn problem(e: impl std::fmt::Display) -> VmError {
    VmError::HostFailure(e.to_string())
}

impl<R: RngSource + Clone> Duel<'_, R> {
    fn remove_control_target(
        &mut self,
        id: ChainId,
        owner_zone: u32,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let result = self
            .counter_chain_intent(&VmIntent::CounterChainItem {
                item: id.get(),
                owner_zone,
                control_instead: None,
            })
            .map_err(problem)?;
        let removed = matches!(result, Some(CounterResult::Removed { .. }));
        Ok(HostStep::Complete(applied(i32::from(removed), None)))
    }

    pub(super) fn offer_chain_control(
        &mut self,
        origin: Origin,
        target: u32,
        destination: u32,
        price: ControlPrice,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if let ControlPrice::Pay(resource) = price
            && pack_symbol(self.pack, "resource", "power_wild") != Some(resource)
        {
            return Err(VmError::Malformed("unsupported chain control price"));
        }
        let Window::Resolving(current) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        if origin.chain_item != Some(current.get()) || self.pending_control.is_some() {
            return Err(VmError::InvalidChoice);
        }
        let Some(id) = self
            .turn
            .priority()
            .chain()
            .iter()
            .find(|entry| {
                entry.id < current
                    && entry.id.get() == target
                    && matches!(entry.payload, Item::Spell(_))
            })
            .map(|e| e.id)
        else {
            return Ok(HostStep::Complete(applied(0, None)));
        };
        if price == ControlPrice::Unconditional {
            self.pending_control = Some(PendingControl {
                origin,
                id,
                destination,
                stage: Stage::Transfer,
            });
            return self.apply_control_choice(origin, &ChoiceAnswer::Mode(TAKE));
        }
        if self.resolving_price(origin.actor, 1).is_none() {
            return self.remove_control_target(id, destination);
        }
        self.pending_control = Some(PendingControl {
            origin,
            id,
            destination,
            stage: Stage::Payment,
        });
        Ok(step(
            origin.actor,
            ChoiceKind::Modes {
                candidates: vec![COUNTER, TAKE],
            },
        ))
    }

    pub(super) fn resume_chain_control(
        &mut self,
        origin: Origin,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let mut next = self.clone();
        let progress = next.apply_control_choice(origin, answer)?;
        *self = next;
        Ok(progress)
    }

    fn apply_control_choice(
        &mut self,
        origin: Origin,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let mut pending = self
            .pending_control
            .take()
            .filter(|p| p.origin == origin)
            .ok_or(VmError::InvalidChoice)?;
        let id = pending.id;
        let actor = origin.actor;
        let path = match pending.stage {
            Stage::Payment | Stage::Transfer => {
                if matches!(pending.stage, Stage::Payment) {
                    match answer {
                        ChoiceAnswer::Mode(COUNTER) => {
                            return self.remove_control_target(id, pending.destination);
                        }
                        ChoiceAnswer::Mode(TAKE) => {}
                        _ => return Err(VmError::InvalidChoice),
                    }
                    let price = self
                        .resolving_price(actor, 1)
                        .ok_or(VmError::InvalidChoice)?;
                    self.rules
                        .runes
                        .pay_trigger_cost(
                            &mut self.entry.world,
                            &mut self.resources,
                            actor,
                            origin.source,
                            &price,
                        )
                        .map_err(problem)?;
                    self.capture_recycled_runes().map_err(problem)?;
                }
                let chain = self
                    .zones()
                    .owned(actor, SeatZone::Chain)
                    .ok_or(VmError::InvalidChoice)?;
                let entry = self
                    .turn
                    .priority_mut()
                    .resolving_lower_mut(id)
                    .ok_or(VmError::InvalidChoice)?;
                let Item::Spell(spell) = &mut entry.payload else {
                    return Err(VmError::InvalidChoice);
                };
                let source = spell.paid.source;
                if entry.controller != actor {
                    let world = &mut self.entry.world;
                    let slot =
                        u16::try_from(world.members(chain).ok_or(VmError::InvalidChoice)?.len())
                            .map_err(problem)?;
                    world
                        .move_entity(
                            source.entity,
                            Location { zone: chain, slot },
                            IncarnationChange::Preserve,
                        )
                        .map_err(problem)?;
                    world
                        .set_controller(source.entity, actor)
                        .map_err(problem)?;
                    entry.controller = actor;
                    spell.paid.actor = actor;
                }
                None
            }
            Stage::Election => match answer {
                ChoiceAnswer::Mode(KEEP) => return Ok(HostStep::Complete(applied(1, None))),
                ChoiceAnswer::Mode(REMAKE) => Some(vec![]),
                _ => return Err(VmError::InvalidChoice),
            },
            Stage::Draft(mut path) => {
                path.push(answer.clone());
                Some(path)
            }
        };
        let entry = self
            .turn
            .priority()
            .chain()
            .iter()
            .find(|e| e.id == id && e.controller == actor)
            .ok_or(VmError::InvalidChoice)?;
        let Item::Spell(spell) = &entry.payload else {
            return Err(VmError::InvalidChoice);
        };
        let prepared = self.rules.spells.redeclare(
            self.world(),
            &self.view(),
            self.turn.priority(),
            id,
            spell,
            path.as_deref().unwrap_or_default(),
        );
        match (path, prepared) {
            (None, Some(Redeclaration::Offer(_))) => {
                pending.stage = Stage::Election;
                self.pending_control = Some(pending);
                Ok(step(
                    actor,
                    ChoiceKind::Modes {
                        candidates: vec![KEEP, REMAKE],
                    },
                ))
            }
            (None, _) => Ok(HostStep::Complete(applied(1, None))),
            (Some(path), Some(Redeclaration::Offer(kind))) => {
                pending.stage = Stage::Draft(path);
                self.pending_control = Some(pending);
                Ok(step(actor, kind))
            }
            (Some(_), Some(Redeclaration::Complete(spell, secondary))) => {
                self.show_off.remake_secondary(id, secondary)?;
                self.turn
                    .priority_mut()
                    .resolving_lower_mut(id)
                    .ok_or(VmError::InvalidChoice)?
                    .payload = Item::Spell(*spell);
                self.facts.fury_spell_targets.remove(&id.get());
                self.capture_announced_targets(id, actor).map_err(problem)?;
                Ok(HostStep::Complete(applied(1, None)))
            }
            (Some(_), None) => Err(VmError::InvalidChoice),
        }
    }
}
