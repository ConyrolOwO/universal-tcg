//! Let a targeted spell's controller pay while the counter is suspended.

use tcg_core::{observation::ActionSpec, play::CostBundle};
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate};

use super::*;
use crate::resources::{BoxCost, PowerRequirement};

pub(super) const OPERATION: &str = "counter_unless_energy";
pub const PAY_COUNTER_ENERGY: u16 = 0x297;
pub const DECLINE_COUNTER_ENERGY: u16 = 0x298;
pub const ADD_COUNTER_ENERGY: u16 = 0x299;
const PAYER: ResumePayload = ResumePayload([b'C'; 64]);

#[derive(Clone)]
pub(super) struct CounterEnergy {
    origin: Origin,
    actor: SeatId,
    source: EntityRef,
    target: u32,
    owner_zone: u32,
    energy: u32,
    ticket: Option<u64>,
    request: Option<NonZeroU32>,
    actions: Vec<ActionSpec>,
}

impl CounterEnergy {
    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        Some((self.request?, self.actor))
    }
}

impl DuelObservation<'_> {
    pub const fn counter_energy_request(&self) -> Option<NonZeroU32> {
        self.counter_energy_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn friendly_chain_protected(&self, actor: SeatId) -> bool {
        let board = self.view();
        self.friendly_permanents(actor)
            .any(|unit| board.restricts_action_on(actor, unit, unit, "counter_friendly"))
    }

    pub(super) fn counter_chain_intent(
        &mut self,
        intent: &VmIntent,
    ) -> Result<Option<CounterResult<Item>>> {
        let VmIntent::CounterChainItem { item, .. } = *intent else {
            return Ok(None);
        };
        let protected = self.turn.priority().chain().iter().find(|entry| entry.id.get() == item)
            .is_some_and(|entry| {
                self.protected_chain.contains(&entry.id)
                    || (matches!(entry.payload, Item::Spell(_) | Item::Trigger { .. } | Item::Activation(_))
                        && self.friendly_chain_protected(entry.controller))
                    || matches!(&entry.payload, Item::Spell(spell)
                        if self.view().restricts_action_on(entry.controller, spell.paid.source, spell.paid.source, "counter_spell"))
            });
        let target_info = self
            .turn
            .priority()
            .chain()
            .iter()
            .find(|entry| entry.id.get() == item)
            .and_then(|entry| {
                let (entity, def) = match &entry.payload {
                    Item::Spell(spell) => (spell.paid.source, Some(spell.definition)),
                    Item::Deployment(dep) => (dep.paid.source, Some(dep.definition)),
                    Item::Trigger { prepared, .. } => (
                        prepared.capture.origin.source,
                        Some(prepared.capture.donor_definition),
                    ),
                    Item::Activation(act) => (act.paid.source, Some(act.definition)),
                    Item::Token(tok) => (tok.object, self.entity_card_def(tok.object)),
                };
                def.map(|card| (entity, card, entry.controller))
            });
        let outcome = self.rules.spells.counter(
            &mut self.entry.world,
            self.turn.priority_mut(),
            intent,
            |_, _| protected,
        )?;
        if let Some(CounterResult::Removed { moved, .. }) = &outcome {
            if let Some(arrived) = *moved {
                self.capture_chain_recycle(arrived)?;
            }
            self.facts.fury_spell_targets.remove(&item);
            if let Some((target_entity, target_card, target_controller)) = target_info {
                self.observe_causal_answer(
                    "counter_chain_item",
                    None,
                    target_entity,
                    target_card,
                    target_controller,
                );
            }
        }
        Ok(outcome)
    }

    pub(super) fn start_counter_energy(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [Immediate::Int(price), Immediate::Zone(owner_zone)] = arguments else {
            return Err(VmError::Malformed("counter payment arguments"));
        };
        let energy =
            u32::try_from(*price).map_err(|_| VmError::Malformed("counter Energy amount"))?;
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let chain = self.turn.priority().chain();
        let Some(Item::Spell(spell)) = chain
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if spell.paid.actor != origin.actor
            || spell.paid.source != origin.source
            || self.counter_energy.is_some()
        {
            return Err(VmError::InvalidChoice);
        }
        let index = self
            .repeat_execution
            .filter(|execution| execution.id == id)
            .map_or(0, |execution| execution.next - 1);
        let Some(choice) = spell.chain_target(index) else {
            return Err(VmError::InvalidChoice);
        };
        let Some(entry) = chain
            .iter()
            .find(|entry| entry.id < id && entry.id.get() == choice.item())
        else {
            return Ok(HostStep::Complete(()));
        };
        let Item::Spell(target) = &entry.payload else {
            return Err(VmError::InvalidChoice);
        };
        let actor = entry.controller;
        if self.friendly_chain_protected(actor) {
            return Ok(HostStep::Complete(()));
        }
        self.counter_energy = Some(CounterEnergy {
            origin,
            actor,
            source: target.paid.source,
            target: entry.id.get(),
            owner_zone: *owner_zone,
            energy,
            ticket: None,
            request: None,
            actions: Vec::new(),
        });
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: actor,
                kind: ChoiceKind::Modes {
                    candidates: vec![
                        u32::from(PAY_COUNTER_ENERGY),
                        u32::from(DECLINE_COUNTER_ENERGY),
                    ],
                },
            },
            payload: PAYER,
        })
    }

    fn counter_energy_cost(&self, choice: &CounterEnergy) -> Option<CostBundle> {
        self.rules.runes.quote_box(
            self.world(),
            &self.resources,
            choice.actor,
            &BoxCost {
                energy: choice.energy,
                power: PowerRequirement::None,
            },
        )
    }

    pub(super) fn resume_counter_energy(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let choice = self
            .counter_energy
            .as_ref()
            .filter(|choice| choice.origin == origin && payload == PAYER)
            .ok_or(VmError::InvalidChoice)?;
        let actor = choice.actor;
        match answer {
            ChoiceAnswer::Mode(mode) if *mode == u32::from(PAY_COUNTER_ENERGY) => {
                let cost = self
                    .counter_energy_cost(choice)
                    .ok_or(VmError::InvalidChoice)?;
                self.rules
                    .runes
                    .pay_trigger_cost(
                        &mut self.entry.world,
                        &mut self.resources,
                        actor,
                        choice.source,
                        &cost,
                    )
                    .map_err(counter_host_error)?;
            }
            ChoiceAnswer::Mode(mode) if *mode == u32::from(DECLINE_COUNTER_ENERGY) => {
                let intent = VmIntent::CounterChainItem {
                    item: choice.target,
                    owner_zone: choice.owner_zone,
                    control_instead: None,
                };
                self.counter_chain_intent(&intent)
                    .map_err(counter_host_error)?;
            }
            _ => return Err(VmError::InvalidChoice),
        }
        self.counter_energy = None;
        self.rebuild_observers(None).map_err(counter_host_error)?;
        Ok(HostStep::Complete(()))
    }

    pub(super) fn sync_counter_energy(&mut self, progress: &Progress) -> Result<()> {
        let (Some(pending), Progress::NeedChoice(vm)) = (&self.counter_energy, progress) else {
            return Ok(());
        };
        if pending.ticket == Some(vm.ticket) && pending.request.is_some() {
            return Ok(());
        }
        if pending.actor != vm.request.player {
            return Err(BallotError::StaleRequest.into());
        }
        let actor = pending.actor;
        let fee = u16::try_from(pending.energy)?;
        let mut actions = Vec::new();
        if self.counter_energy_cost(pending).is_some() {
            actions.push(ActionSpec {
                kind: PAY_COUNTER_ENERGY,
                subject: Some(pending.source),
                cost_ref: fee,
                ..Default::default()
            });
        }
        actions.push(ActionSpec {
            kind: DECLINE_COUNTER_ENERGY,
            subject: Some(pending.source),
            cost_ref: fee,
            ..Default::default()
        });
        actions.extend(
            self.rules
                .spells
                .energy_add_options(self.world(), &self.view(), actor)
                .into_iter()
                .map(|(source, energy)| ActionSpec {
                    kind: ADD_COUNTER_ENERGY,
                    subject: Some(source),
                    cost_ref: energy,
                    ..Default::default()
                }),
        );
        self.project_counter_energy(vm.ticket, actor, actions)
    }

    fn project_counter_energy(
        &mut self,
        ticket: u64,
        actor: SeatId,
        actions: Vec<ActionSpec>,
    ) -> Result<()> {
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        let pending = self
            .counter_energy
            .as_mut()
            .ok_or(BallotError::StaleRequest)?;
        pending.ticket = Some(ticket);
        pending.request = Some(request);
        pending.actions = actions;
        Ok(())
    }

    pub fn submit_counter_energy(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let pending = self
            .counter_energy
            .as_ref()
            .filter(|pending| pending.request == Some(response.request))
            .ok_or(BallotError::StaleRequest)?;
        if pending.actor != actor {
            return Err(BallotError::WrongSeat.into());
        }
        let index = usize::from(response.option);
        let expected = *pending
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let cache = &self.entry.observers[usize::from(actor.index())];
        let visible = cache.observe_view();
        let candidate = visible
            .candidates
            .filter(|choices| {
                cache.is_current(self.world())
                    && visible.choice_schema == Some(ChoiceSchema::Option)
                    && choices.len() == pending.actions.len()
            })
            .and_then(|choices| choices.get(index))
            .ok_or(BallotError::StaleProjection)?;
        if candidate.kind != expected.kind
            || candidate.aux != expected.aux
            || candidate.cost_ref != expected.cost_ref
            || candidate.target.is_some()
            || candidate.flags != 0
            || candidate
                .subject
                .and_then(|handle| cache.resolve_handle(self.world(), handle))
                != expected.subject
        {
            return Err(BallotError::StaleProjection.into());
        }
        let ticket = pending.ticket.ok_or(BallotError::StaleRequest)?;
        if expected.kind == ADD_COUNTER_ENERGY {
            let source = expected.subject.ok_or(BallotError::InvalidOption)?;
            let amount = expected.cost_ref;
            if !self
                .rules
                .spells
                .energy_add_options(self.world(), &self.view(), actor)
                .contains(&(source, amount))
            {
                return Err(BallotError::StaleRequest.into());
            }
            let energy = self.rules.runes.energy();
            let stored = self
                .resources
                .amount(actor, energy)
                .and_then(|old| old.checked_add(u32::from(amount)))
                .ok_or(BallotError::InvalidOption)?;
            self.set_orientations(actor, &[source], tcg_ir::vm::Orientation::Exhausted)?;
            self.resources.set(actor, energy, stored)?;
            self.counter_energy
                .as_mut()
                .ok_or(BallotError::StaleRequest)?
                .request = None;
            return self.run_effect(|vm, host| vm.advance(host, 0));
        }
        let answer = ChoiceAnswer::Mode(u32::from(expected.kind));
        self.run_effect(|vm, host| vm.resume(host, ticket, actor, &answer))
    }
}

fn counter_host_error(error: impl std::fmt::Display) -> VmError {
    VmError::HostFailure(error.to_string())
}
