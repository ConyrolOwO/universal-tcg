//! Resolve instructed Equip separately from a normal Equipment activation.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{
    AttachmentEligibility, ChoiceKind, ChoiceRequest, Immediate, SelectionVisibility,
};

use super::{
    gear_activations::{EquipPrice, WeaponmasterOffers},
    *,
};

pub(super) const WEAPONMASTER: &str = "resolve_weaponmaster";
pub(super) const BORROW_GEAR: &str = "borrow_declared_gear";
const EQUIP_INSTRUCTION: ResumePayload = ResumePayload([b'W'; 64]);

#[derive(Clone, Default)]
pub(super) struct EquipmentFollowups {
    pub(super) choice: Option<Box<InstructedEquip>>,
    loans: Vec<GearLoan>,
}

#[derive(Clone, Copy)]
struct GearLoan {
    host: EntityRef,
    gear: EntityRef,
    previous_controller: SeatId,
}

#[derive(Clone)]
pub(super) struct InstructedEquip {
    origin: Origin,
    gear: EntityRef,
    ballot: Option<(NonZeroU32, u64)>,
    actions: Vec<ActionSpec>,
}

impl InstructedEquip {
    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        Some((self.ballot?.0, self.origin.actor))
    }
}

impl DuelObservation<'_> {
    pub const fn weaponmaster_request(&self) -> Option<NonZeroU32> {
        self.weaponmaster_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    fn declared_trigger_equipment(
        &self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<Option<EntityRef>, VmError> {
        let [Immediate::Text(bind)] = arguments else {
            return Err(VmError::Malformed("expected declared Gear target role"));
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if (
            prepared.capture.origin.actor,
            prepared.capture.origin.source,
        ) != (origin.actor, origin.source)
        {
            return Err(VmError::InvalidChoice);
        }
        Ok(prepared
            .targets
            .get(bind)
            .and_then(|targets| targets.first().copied()))
    }

    pub(super) fn start_weaponmaster(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let Some(gear) = self.declared_trigger_equipment(origin, arguments)? else {
            return Ok(HostStep::Complete(()));
        };
        let Some(offers) = self
            .weaponmaster_offers(origin.actor, gear, origin.source)
            .map_err(weaponmaster_error)?
        else {
            return Ok(HostStep::Complete(()));
        };
        let (kind, actions) = match offers {
            WeaponmasterOffers::Immediate => {
                return self
                    .finish_weaponmaster(origin, gear, None, &[])
                    .map_err(weaponmaster_error);
            }
            WeaponmasterOffers::Alternatives(prices) => {
                let actions: Vec<_> = prices
                    .into_iter()
                    .map(|price| match price {
                        EquipPrice::Power => ActionSpec {
                            kind: equipment::SELECT_EQUIPMENT_POWER,
                            ..ActionSpec::default()
                        },
                        EquipPrice::Exhaust(unit) => ActionSpec {
                            kind: equipment::SELECT_EQUIPMENT_EXHAUST,
                            subject: Some(unit),
                            ..ActionSpec::default()
                        },
                    })
                    .collect();
                (
                    ChoiceKind::Modes {
                        // Distinguish multiple payers with the same action kind.
                        candidates: (0..actions.len() as u32).collect(),
                    },
                    actions,
                )
            }
            WeaponmasterOffers::Recycle(recycle) => {
                let actions = recycle
                    .candidates
                    .iter()
                    .map(|&card| ActionSpec {
                        kind: equipment::SELECT_EQUIPMENT_RECYCLE,
                        subject: Some(card),
                        ..ActionSpec::default()
                    })
                    .collect();
                let kind = ChoiceKind::Entities {
                    candidates: recycle.candidates,
                    min: recycle.count,
                    max: recycle.count,
                    visibility: SelectionVisibility::Public,
                };
                (kind, actions)
            }
        };
        if self.equipment_followups.choice.is_some() {
            return Err(VmError::InvalidChoice);
        }
        self.equipment_followups.choice = Some(Box::new(InstructedEquip {
            origin,
            gear,
            ballot: None,
            actions,
        }));
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind,
            },
            payload: EQUIP_INSTRUCTION,
        })
    }

    fn finish_weaponmaster(
        &mut self,
        origin: Origin,
        gear: EntityRef,
        price: Option<EquipPrice>,
        recycled: &[EntityRef],
    ) -> Result<HostStep<()>> {
        let Some(relation) = self.rules.action_observers.attached else {
            return Ok(HostStep::Complete(()));
        };
        if !self.pay_weaponmaster(origin.actor, gear, origin.source, price, recycled)? {
            return Ok(HostStep::Complete(()));
        }
        self.attach_with_followup(
            origin,
            relation,
            gear,
            origin.source,
            AttachmentEligibility::Eligible,
        )
        .map(super::equipment_copy::discard_outcome)
    }

    pub(super) fn resume_weaponmaster(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let pending = self
            .equipment_followups
            .choice
            .as_ref()
            .filter(|pending| pending.origin == origin && payload == EQUIP_INSTRUCTION)
            .ok_or(VmError::InvalidChoice)?;
        let (price, recycled) = match answer {
            ChoiceAnswer::Mode(mode) => {
                let action = pending
                    .actions
                    .get(*mode as usize)
                    .ok_or(VmError::InvalidChoice)?;
                let price = match (action.kind, action.subject) {
                    (equipment::SELECT_EQUIPMENT_POWER, None) => EquipPrice::Power,
                    (equipment::SELECT_EQUIPMENT_EXHAUST, Some(unit)) => EquipPrice::Exhaust(unit),
                    _ => return Err(VmError::InvalidChoice),
                };
                (Some(price), &[][..])
            }
            ChoiceAnswer::Entities(cards) => (None, cards.as_slice()),
            _ => return Err(VmError::InvalidChoice),
        };
        let gear = pending.gear;
        let step = self
            .finish_weaponmaster(origin, gear, price, recycled)
            .map_err(weaponmaster_error)?;
        self.equipment_followups.choice = None;
        Ok(step)
    }

    pub(super) fn sync_weaponmaster(&mut self, progress: &Progress) -> Result<()> {
        let (Some(pending), Progress::NeedChoice(choice)) =
            (&self.equipment_followups.choice, progress)
        else {
            return Ok(());
        };
        if pending
            .ballot
            .is_some_and(|(_, ticket)| ticket == choice.ticket)
        {
            return Ok(());
        }
        if choice.request.player != pending.origin.actor {
            return Err(BallotError::StaleRequest.into());
        }
        let actions = pending.actions.clone();
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: pending.origin.actor,
            schema: choice.request.kind.schema(),
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.equipment_followups
            .choice
            .as_mut()
            .expect("pending Equip")
            .ballot = Some((request, choice.ticket));
        Ok(())
    }

    pub fn submit_weaponmaster(
        &mut self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<ChainProgress> {
        let pending = self
            .equipment_followups
            .choice
            .as_ref()
            .filter(|pending| {
                pending
                    .ballot
                    .is_some_and(|(request, _)| request == response.request)
            })
            .ok_or(BallotError::StaleRequest)?;
        if actor != pending.origin.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let view = cache.observe_view();
        let mut cards = Vec::new();
        let mut mode = None;
        for &index in response.options {
            let index = usize::from(index);
            let action = pending
                .actions
                .get(index)
                .ok_or(BallotError::InvalidOption)?;
            let candidate = view
                .candidates
                .and_then(|choices| choices.get(index))
                .filter(|candidate| candidate.kind == action.kind)
                .ok_or(BallotError::StaleProjection)?;
            let subject = candidate
                .subject
                .and_then(|handle| cache.resolve_handle(self.world(), handle));
            if subject != action.subject {
                return Err(BallotError::StaleProjection.into());
            }
            if action.kind == equipment::SELECT_EQUIPMENT_RECYCLE {
                cards.push(subject.ok_or(BallotError::StaleProjection)?);
            } else if response.options.len() == 1 {
                mode = Some(index as u32);
            } else {
                return Err(BallotError::InvalidOption.into());
            }
        }
        let answer = mode.map_or(ChoiceAnswer::Entities(cards), ChoiceAnswer::Mode);
        let (_, ticket) = pending.ballot.expect("authenticated request");
        self.run_effect(|vm, host| vm.resume(host, ticket, actor, &answer))
    }

    pub(super) fn borrow_declared_gear(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if let Some(gear) = self.declared_trigger_equipment(origin, arguments)? {
            return self.borrow_gear(origin, gear).map_err(weaponmaster_error);
        }
        Ok(HostStep::Complete(()))
    }

    fn borrow_gear(&mut self, origin: Origin, gear: EntityRef) -> Result<HostStep<()>> {
        let actor = origin.actor;
        let Some(previous_controller) = self
            .controller(gear)
            .filter(|&controller| controller != actor)
        else {
            return Ok(HostStep::Complete(()));
        };
        let Some(from) = self
            .entity_zone(gear)
            .filter(|&zone| self.is_board_zone(zone))
        else {
            return Ok(HostStep::Complete(()));
        };
        let Some(definition) = self.card_definition(gear) else {
            return Ok(HostStep::Complete(()));
        };
        let gear_type = self
            .rules
            .symbols
            .card_type_gear
            .ok_or(MatchError::MissingSymbol("gear"))?;
        if self.has_card_type(gear, gear_type) != Some(true) {
            return Ok(HostStep::Complete(()));
        }
        let destination = self
            .zones()
            .owned(actor, SeatZone::Base)
            .ok_or(BallotError::WrongSeat)?;
        let source = origin.source;
        let source_live = self
            .entity_zone(source)
            .is_some_and(|zone| self.is_board_zone(zone));
        let relation = self.rules.action_observers.attached;
        let equipment = self.rules.gear_activations.is_equipment(definition)
            || self
                .rules
                .symbols
                .kw_equip
                .is_some_and(|keyword| self.has_keyword(gear, keyword) == Some(true));
        let world = &mut self.entry.world;
        let savepoint = world.begin()?;
        let changed = (|| -> Result<()> {
            if source_live {
                world.set_controller(gear.entity, actor)?;
            }
            if from != destination {
                crate::combat_apply::move_to(
                    world,
                    gear,
                    destination,
                    IncarnationChange::Preserve,
                )?;
            }
            Ok(())
        })();
        if let Err(error) = changed {
            world.rollback(savepoint)?;
            return Err(error);
        }
        world.commit(savepoint)?;
        if source_live {
            self.observe_causal_answer(
                "borrow_gear",
                Some(origin.to_event_cause()),
                gear,
                definition,
                previous_controller,
            );
        }
        if let Some(relation) = relation
            && let Some(previous) = self.facts.relation_target(relation, gear)
        {
            self.facts.set_relation(relation, gear, previous, false);
            self.facts.attached_this_turn.remove(&gear);
        }
        self.observe_board_departure(from, destination, Some(gear))?;
        if source_live {
            self.equipment_followups
                .loans
                .retain(|loan| loan.gear != gear);
            self.equipment_followups.loans.push(GearLoan {
                host: source,
                gear,
                previous_controller,
            });
            if equipment && let Some(relation) = relation {
                return self
                    .attach_with_followup(
                        origin,
                        relation,
                        gear,
                        source,
                        AttachmentEligibility::Eligible,
                    )
                    .map(super::equipment_copy::discard_outcome);
            }
        }
        self.refresh_witness_layers()?;
        self.rebuild_observers(None)?;
        Ok(HostStep::Complete(()))
    }

    pub(super) fn release_borrowed_gear(&mut self, departing: EntityRef) -> Result<()> {
        if self.equipment_followups.loans.is_empty() {
            return Ok(());
        }
        let restoring: Vec<_> = self
            .equipment_followups
            .loans
            .extract_if(.., |loan| loan.host == departing || loan.gear == departing)
            .filter(|loan| loan.host == departing)
            .collect();
        for loan in restoring {
            if self
                .entity_zone(loan.gear)
                .is_some_and(|zone| self.is_board_zone(zone))
            {
                self.entry
                    .world
                    .set_controller(loan.gear.entity, loan.previous_controller)?;
                if let Some(relation) = self.rules.action_observers.attached
                    && self.facts.relation_target(relation, loan.gear) == Some(departing)
                {
                    self.facts
                        .set_relation(relation, loan.gear, departing, false);
                    self.facts.attached_this_turn.remove(&loan.gear);
                }
            }
        }
        self.refresh_witness_layers()
    }
}

fn weaponmaster_error(error: Box<dyn std::error::Error + Send + Sync>) -> VmError {
    VmError::HostFailure(error.to_string())
}
