//! Dual-target attachment abilities on a Legend or granted by a controlled Battlefield.

use tcg_core::{
    observation::ActionSpec,
    play::{CostBundle, Payment, PlayRequest, TargetSelection, TargetSpec},
};
use tcg_ir::{
    activation_spec::{ActivationSpecRef, read_activation_spec},
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef, TimingRef},
    vm::{Bindings, TargetBindings},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use super::*;
use crate::{
    legend_resources::{SpendContext, SpendPurpose},
    priority::Timing,
    resources::{BoxCost, PowerRequirement},
};

pub const CHOOSE_GRANTED_ATTACHMENT_HOST: u16 = 0x2c3;
pub const CHOOSE_GRANTED_ATTACHMENT_GEAR: u16 = 0x2c4;

#[derive(Clone)]
pub(super) struct GrantedEquipment<'p> {
    specs: Vec<(u16, ActivationSpecRef<'p>)>,
}

fn attachment_cost(spec: &ActivationSpecRef<'_>) -> Option<u32> {
    let [stage] = spec.cost.stages.as_slice() else {
        return None;
    };
    let (last, resources) = stage.payments.split_last()?;
    if !resources.is_empty()
        && !matches!(resources, [PaymentRef::Resource { resource, payer: None, .. }] if resource.name == "energy")
    {
        return None;
    }
    let PaymentRef::Object {
        action: ObjectCostActionRef::Exhaust,
        candidates,
        count: [1, 1],
        bind: None,
    } = last
    else {
        return None;
    };
    Some(candidates.index)
}

fn is_single_attachment(spec: &ActivationSpecRef<'_>) -> bool {
    matches!(spec.body.as_slice(), [body] if spec.program().emits_intent_tag(*body, "attach"))
}

impl<'p> GrantedEquipment<'p> {
    pub(super) fn read(pack: &'p ArchivedGamePack) -> Result<Self> {
        let providers = ["battlefield", "legend"].map(|kind| pack_symbol(pack, "card_type", kind));
        let mut specs = Vec::new();
        for (index, card) in pack.cards.iter().enumerate().filter(|(_, card)| {
            providers
                .into_iter()
                .flatten()
                .any(|kind| crate::has_type(card, kind))
        }) {
            let definition = CardDefId(u32::try_from(index)?);
            let start = card.slots.start.to_native();
            for slot in start..start + card.slots.len.to_native() {
                let header = &pack.bytecode.slots[slot as usize];
                if !matches!(header.kind, ArchivedSlotKind::Effect)
                    || !matches!(header.status, ArchivedSlotStatus::Executable)
                {
                    continue;
                }
                let Some(spec) = read_activation_spec(pack, definition, slot)
                    .map_err(|error| VmError::HostFailure(error.to_string()))?
                else {
                    continue;
                };
                if matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
                    && matches!(spec.timing, TimingRef::Named(timing) if timing.name == "own_main_priority")
                    && !spec.allow_consumed_source
                    && !spec.objects_before_targets
                    && spec.usage_limit.is_none()
                    && matches!(spec.targets.as_slice(), [host, equipment]
                        if host.count == [1, 1] && equipment.count == [1, 1]
                            && host.group_constraint.is_none() && equipment.group_constraint.is_none())
                    && attachment_cost(&spec).is_some()
                    && is_single_attachment(&spec)
                {
                    specs.push((u16::try_from(slot)?, spec));
                }
            }
        }
        Ok(Self { specs })
    }

    pub(super) fn provider_cards(&self) -> impl Iterator<Item = CardDefId> + '_ {
        self.specs.iter().map(|(_, spec)| spec.card)
    }

    pub(super) fn handles(&self, slot: u16) -> bool {
        self.spec(slot).is_some()
    }

    fn spec(&self, slot: u16) -> Option<&ActivationSpecRef<'p>> {
        self.specs
            .iter()
            .find_map(|(id, spec)| (*id == slot).then_some(spec))
    }
}

#[derive(Clone)]
pub(super) struct GrantedAttachment {
    pub(super) request: NonZeroU32,
    pub(super) choice: GearActivationOption,
    window: Window,
    host: Option<EntityRef>,
    actions: Vec<ActionSpec>,
}

impl GrantedAttachment {
    pub(super) const fn selected_host(&self) -> Option<EntityRef> {
        self.host
    }

    pub(super) fn choosing_equipment(&self) -> bool {
        self.host.is_some()
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn discover_granted_equipment(
        &self,
        actor: SeatId,
    ) -> Result<Vec<GearActivationOption>> {
        if self.rules.granted_equipment.specs.is_empty()
            || self.turn.priority().window() != Window::Main(actor)
            || (self.board.rule_flags(self.world(), &self.facts)
                & crate::board_view::RULE_GRANTED_EQUIP)
                == 0
        {
            return Ok(Vec::new());
        }
        let Some(legend) = self
            .zones()
            .owned(actor, SeatZone::Legend)
            .and_then(|zone| self.world().members(zone))
            .and_then(|members| members.first())
            .and_then(|&entity| self.world().bind_entity(entity))
        else {
            return Ok(Vec::new());
        };
        let legend_def = self.card_definition(legend);
        let mut options = Vec::new();
        for (slot, spec) in &self.rules.granted_equipment.specs {
            if legend_def != Some(spec.card)
                && !self.battlefield_sources().any(|site| {
                    site.definition == spec.card && self.controller(site.card) == Some(actor)
                })
            {
                continue;
            }
            let Some(energy) = self.attachment_energy(spec) else {
                continue;
            };
            let choice = GearActivationOption {
                actor,
                source: legend,
                slot: *slot,
                energy,
                power: 0,
            };
            if self.grant_is_live(choice, spec)?
                && !self.granted_candidates(choice, spec, 0)?.is_empty()
                && !self.granted_candidates(choice, spec, 1)?.is_empty()
            {
                options.push(choice);
            }
        }
        Ok(options)
    }

    fn attachment_energy(&self, spec: &ActivationSpecRef<'_>) -> Option<u32> {
        let energy = u32::from(self.rules.runes.energy().0);
        u32::try_from(super::activation_receipts::printed_activation_energy(
            spec, energy,
        )?)
        .ok()
    }

    fn attachment_quote(&self, choice: GearActivationOption) -> Option<CostBundle> {
        self.rules.deployment.legend_resources().quote_box(
            &self.rules.runes,
            self.world(),
            &self.resources,
            choice.actor,
            &BoxCost {
                energy: choice.energy,
                power: PowerRequirement::None,
            },
            SpendContext::from_priority(SpendPurpose::Other, self.turn.priority()),
        )
    }

    fn grant_is_live(
        &self,
        choice: GearActivationOption,
        spec: &ActivationSpecRef<'_>,
    ) -> Result<bool> {
        if self.attachment_energy(spec) != Some(choice.energy)
            || choice.power != 0
            || self.turn.priority().window() != Window::Main(choice.actor)
            || self.entity_zone(choice.source) != self.zones().owned(choice.actor, SeatZone::Legend)
            || self.controller(choice.source) != Some(choice.actor)
            || self
                .world()
                .resolve_entity(choice.source)
                .is_none_or(|entity| entity.orientation != READY)
            || (self.card_definition(choice.source) != Some(spec.card)
                && !self.battlefield_sources().any(|site| {
                    site.definition == spec.card && self.controller(site.card) == Some(choice.actor)
                }))
            || self.attachment_quote(choice).is_none()
        {
            return Ok(false);
        }
        let view = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: spec.program(),
            host: &view,
            actor: choice.actor,
            source: choice.source,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
        };
        if let Some(condition) = spec.condition
            && !eval.bool(condition.index).map_err(VmError::from)?
        {
            return Ok(false);
        }
        let filter = attachment_cost(spec).ok_or(BallotError::StaleRequest)?;
        Ok(eval.filter(filter, choice.source).map_err(VmError::from)?)
    }

    fn granted_candidates(
        &self,
        choice: GearActivationOption,
        spec: &ActivationSpecRef<'_>,
        group: usize,
    ) -> Result<Vec<EntityRef>> {
        let view = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: spec.program(),
            host: &view,
            actor: choice.actor,
            source: choice.source,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
        };
        let mut choices = Vec::new();
        for entity in view.entities() {
            if self
                .entity_zone(entity)
                .is_some_and(|zone| self.is_board_zone(zone))
                && spec.targets[group]
                    .matches_announcement(&eval, entity)
                    .map_err(VmError::from)?
            {
                choices.push(entity);
            }
        }
        Ok(choices)
    }

    pub(super) fn granted_attachment_ballot(&self) -> Option<&GrantedAttachment> {
        let ProjectedChoice::GrantedAttachment(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == ballot.window).then_some(ballot)
    }

    pub(super) fn select_granted_attachment(
        &mut self,
        choice: GearActivationOption,
    ) -> Result<PrioritySubmission> {
        self.publish_granted_attachment(choice, None)
    }

    fn publish_granted_attachment(
        &mut self,
        choice: GearActivationOption,
        host: Option<EntityRef>,
    ) -> Result<PrioritySubmission> {
        let spec = self
            .rules
            .granted_equipment
            .spec(choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !self.grant_is_live(choice, spec)? {
            return Err(BallotError::StaleRequest.into());
        }
        let group = usize::from(host.is_some());
        let kind = if host.is_some() {
            CHOOSE_GRANTED_ATTACHMENT_GEAR
        } else {
            CHOOSE_GRANTED_ATTACHMENT_HOST
        };
        let actions: Vec<_> = self
            .granted_candidates(choice, spec, group)?
            .into_iter()
            .map(|entity| ActionSpec {
                kind,
                subject: Some(entity),
                ..ActionSpec::default()
            })
            .collect();
        if actions.is_empty() {
            return Err(BallotError::StaleRequest.into());
        }
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: choice.actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::GrantedAttachment(GrantedAttachment {
            request,
            choice,
            window: self.turn.priority().window(),
            host,
            actions,
        });
        Ok(PrioritySubmission::GrantedAttachment(request))
    }

    pub fn submit_granted_attachment(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        let ballot = self
            .granted_attachment_ballot()
            .ok_or(BallotError::StaleRequest)?;
        if ballot.request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        if ballot.choice.actor != actor {
            return Err(BallotError::WrongSeat.into());
        }
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let index = usize::from(response.option);
        let expected = ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let candidate = cache
            .observe_view()
            .candidates
            .and_then(|actions| actions.get(index))
            .ok_or(BallotError::StaleProjection)?;
        let target = candidate
            .subject
            .and_then(|handle| cache.resolve_handle(self.world(), handle))
            .filter(|&target| Some(target) == expected.subject && candidate.kind == expected.kind)
            .ok_or(BallotError::StaleProjection)?;
        let choice = ballot.choice;
        let Some(host) = ballot.host else {
            return self.publish_granted_attachment(choice, Some(target));
        };
        self.commit_granted_attachment(choice, [host, target])
            .map(PrioritySubmission::Activation)
    }

    fn commit_granted_attachment(
        &mut self,
        choice: GearActivationOption,
        selected: [EntityRef; 2],
    ) -> Result<ChainId> {
        let spec = self
            .rules
            .granted_equipment
            .spec(choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !self.grant_is_live(choice, spec)? {
            return Err(BallotError::StaleRequest.into());
        }
        for (group, target) in selected.into_iter().enumerate() {
            if !self
                .granted_candidates(choice, spec, group)?
                .contains(&target)
            {
                return Err(BallotError::StaleRequest.into());
            }
        }
        self.turn
            .priority()
            .check_announcement(choice.actor, Timing::Main)?;
        let targets = spec
            .targets
            .iter()
            .zip(selected)
            .map(|(rule, target)| (rule.bind.index, vec![target]))
            .collect();
        let declared_targets: Vec<_> = spec
            .targets
            .iter()
            .zip(selected)
            .map(|(rule, target)| TargetSelection {
                spec: rule.into(),
                objects: vec![target],
            })
            .collect();
        let mut costs = self
            .attachment_quote(choice)
            .ok_or(BallotError::StaleRequest)?;
        costs.stages[0].push(Payment::Objects {
            action: gear_activations::SELF_EXHAUST,
            selection: TargetSelection {
                spec: TargetSpec {
                    count: [1, 1],
                    filter: attachment_cost(spec).ok_or(BallotError::StaleRequest)?,
                    group_constraint: None,
                },
                objects: vec![choice.source],
            },
        });
        let request = PlayRequest {
            actor: choice.actor,
            source: choice.source,
            grant: spec.payment_grant(0)?,
            modes: Vec::new(),
            targets: declared_targets,
            costs,
        };
        let definition = spec.card;
        let paid = self.pay_granted_legend_exhaust(&request, &selected)?;
        let mut activation =
            ActivatedGear::granted(paid, definition, choice.slot, targets, selected.to_vec());
        activation.base_energy = i32::try_from(choice.energy).ok();
        let id = self.turn.priority_mut().announce(
            choice.actor,
            Timing::Main,
            Item::Activation(activation),
        )?;
        self.causal.record_chain_card(id.get(), definition);
        self.invalidate_priority_ballot();
        let grant_cause = self.make_entity_cause(choice.actor, choice.source, Some(id.get()));
        self.with_active_cause(Some(grant_cause), |this| -> Result<()> {
            this.capture_orientation_change(choice.actor, choice.source)?;
            this.capture_gear_activation(choice.actor, choice.source)?;
            this.capture_announced_targets(id, choice.actor)?;
            Ok(())
        })?;
        Ok(id)
    }
}
