//! One board object paid separately from the spell's targets.

use tcg_core::play::{Payment, PaymentFact, TargetSpec, TriggerPaymentRequest};
use tcg_ir::play_spec::ObjectCostActionRef;

use super::*;
use crate::battlefield_effects::{DeathReceipt, DepartureKind};

pub const SPELL_OBJECT_COST_ACTION: u16 = 0x228;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum SpellObjectAction {
    Exhaust = 0x229,
    Destroy = 0x22a,
    Return = 0x22c,
    Discard = 0x22d,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PaidSpellObject {
    pub object: EntityRef,
    pub action: SpellObjectAction,
}

impl PaidSpellObject {
    pub(super) fn payment_fact(self) -> PaymentFact {
        PaymentFact::Objects {
            action: self.action as u16,
            selected: vec![self.object],
        }
    }
}

pub struct SpellObjectResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone)]
pub struct SpellObjectBallot {
    request: NonZeroU32,
    spell: SpellOption,
    window: Window,
    action: SpellObjectAction,
    actions: Vec<ActionSpec>,
}

impl SpellObjectBallot {
    pub(super) fn new(
        request: NonZeroU32,
        spell: SpellOption,
        window: Window,
        group: SpellObjectGroup,
    ) -> Self {
        let action = group.action;
        let pairs = if group.pairs.is_empty() {
            group
                .candidates
                .into_iter()
                .map(|card| (card, None))
                .collect::<Vec<_>>()
        } else {
            group
                .pairs
                .into_iter()
                .map(|(card, target)| (card, Some(target)))
                .collect()
        };
        let actions = pairs
            .into_iter()
            .map(|(object, target)| (Some(object), target))
            .chain(group.optional.then_some((None, None)))
            .map(|(subject, target)| ActionSpec {
                kind: SPELL_OBJECT_COST_ACTION,
                subject,
                target,
                aux: action as u16,
                ..ActionSpec::default()
            })
            .collect();
        Self {
            request,
            spell,
            window,
            action,
            actions,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.spell
    }

    pub const fn action(&self) -> SpellObjectAction {
        self.action
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.spell.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: SpellObjectResponse,
    ) -> Result<Option<PaidSpellObject>, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.spell.actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        let index = usize::from(response.option);
        let expected = self
            .actions
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        let candidate = view
            .candidates
            .filter(|choices| {
                view.choice_schema == Some(ChoiceSchema::Option)
                    && choices.len() == self.actions.len()
            })
            .and_then(|choices| choices.get(index))
            .filter(|choice| {
                choice.kind == expected.kind
                    && choice.aux == expected.aux
                    && match (choice.target, expected.target) {
                        (None, None) => true,
                        (Some(handle), Some(target)) => {
                            cache.resolve_handle(world, handle) == Some(target)
                        }
                        _ => false,
                    }
                    && choice.cost_ref == 0
                    && choice.flags == 0
            })
            .ok_or(SpellError::StaleDeclaration)?;
        match (candidate.subject, expected.subject) {
            (None, None) => Ok(None),
            (Some(handle), Some(object)) if cache.resolve_handle(world, handle) == Some(object) => {
                Ok(Some(PaidSpellObject {
                    object,
                    action: self.action,
                }))
            }
            _ => Err(SpellError::StaleDeclaration),
        }
    }
}

#[derive(Clone)]
pub struct PreparedObjectSpell {
    spell: SpellOption,
    window: Window,
    paid: PaidSpellObject,
    targets: Vec<Vec<EntityRef>>,
}

impl PreparedObjectSpell {
    pub const fn option(&self) -> SpellOption {
        self.spell
    }

    pub const fn chosen_object(&self) -> PaidSpellObject {
        self.paid
    }

    fn choice(&self) -> SpellChoice<'_> {
        SpellChoice {
            actor: self.spell.actor,
            source: self.spell.source,
            targets: &self.targets,
            chain_target: None,
        }
    }
}

pub enum SpellObjectPayment {
    Spell(ChainId),
    Destroy(PendingSpellDestroy),
}

/// Paid resources and one locked object. Destruction, including its
/// replacement decision, occurs before the spell is announced.
#[derive(Clone)]
pub struct PendingSpellDestroy {
    prepared: PreparedObjectSpell,
    receipt: PaymentReceipt,
}

impl PendingSpellDestroy {
    pub const fn option(&self) -> SpellOption {
        self.prepared.option()
    }

    pub const fn target(&self) -> EntityRef {
        self.prepared.paid.object
    }
}

pub(super) struct SpellObjectGroup {
    action: SpellObjectAction,
    optional: bool,
    pub(super) candidates: Vec<EntityRef>,
    pub(super) pairs: Vec<(EntityRef, EntityRef)>,
    targets: Option<Box<SpellTargetGroup>>,
}

#[derive(Clone, Copy)]
pub(super) struct ObjectClause {
    pub action: SpellObjectAction,
    destination: Option<u32>,
    pub filter: u32,
    pub target: Option<u32>,
    pub optional: bool,
}

impl ObjectClause {
    pub(super) fn exhaust_payment(self, object: EntityRef) -> Payment {
        Payment::Objects {
            action: self.action as u16,
            selection: TargetSelection {
                spec: TargetSpec {
                    count: [1, 1],
                    filter: self.filter,
                    group_constraint: None,
                },
                objects: vec![object],
            },
        }
    }
}

pub(super) enum AdditionalChoice {
    Ordinary,
    Opponent(SeatId),
    Ordered(CostBundle),
    ZoneFirst {
        field: tcg_ir::play_spec::declared_zone::ZoneFirstChoice,
        costs: CostBundle,
    },
    ChainCosts(CostBundle, Option<PaidSpellObject>),
    Object(PaidSpellObject),
    PaidDestroy {
        object: PaidSpellObject,
        receipt: PaymentReceipt,
    },
}

impl AdditionalChoice {
    pub(super) const fn object(&self) -> Option<PaidSpellObject> {
        match self {
            Self::Object(object) | Self::PaidDestroy { object, .. } => Some(*object),
            Self::ChainCosts(_, object) => *object,
            _ => None,
        }
    }
}

impl Spells<'_> {
    pub(super) fn object_clause(
        &self,
        spec: &PlaySpecRef<'_>,
        origin: SpellOrigin,
    ) -> Result<Option<ObjectClause>, SpellError> {
        if super::buff_payment::free_buff_clause(spec).is_some()
            || super::target_payment::count_power(spec).is_some()
        {
            return Ok(None);
        }
        let Some(cost) = &spec.additional_cost else {
            return Ok(None);
        };
        let gap = || SpellError::NeedsRule(SpellGapReason::Declaration);
        if matches!(origin, SpellOrigin::Concealed { .. })
            || spec.chain_target.is_some()
            || !spec.repeat_costs.is_empty()
        {
            return Err(gap());
        }
        let [stage] = &cost.stages[..] else {
            return Err(gap());
        };
        let [
            PaymentRef::Object {
                action,
                candidates,
                count,
                bind,
            },
        ] = &stage.payments[..]
        else {
            return Err(gap());
        };
        let destination = match action {
            ObjectCostActionRef::Move { destination } => Some(destination.index),
            _ => None,
        };
        let action = match (action, count, bind) {
            (ObjectCostActionRef::Exhaust, [1, 1], None)
            | (ObjectCostActionRef::Exhaust, [0, 1], Some(_)) => SpellObjectAction::Exhaust,
            (ObjectCostActionRef::Destroy, [1, 1], None) => SpellObjectAction::Destroy,
            (ObjectCostActionRef::Move { .. }, [1, 1], None) if !spec.targets.is_empty() => {
                SpellObjectAction::Return
            }
            (ObjectCostActionRef::Discard, [0, 1], Some(_)) if !spec.targets.is_empty() => {
                SpellObjectAction::Discard
            }
            _ => return Err(gap()),
        };
        if !spec.targets.is_empty() && target_payment::ordinary_target(spec).is_none() {
            return Err(gap());
        }
        let target = if action == SpellObjectAction::Destroy && !spec.targets.is_empty() {
            let rule = &spec.targets[0];
            if rule.count != [1, 1] {
                return Err(gap());
            }
            Some(rule.bind.index)
        } else {
            None
        };
        Ok(Some(ObjectClause {
            action,
            destination,
            filter: candidates.index,
            target,
            optional: count[0] == 0,
        }))
    }

    pub(super) fn object_group(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        clause: ObjectClause,
        targets: Option<SpellTargetGroup>,
    ) -> Result<PreviewStep, SpellError> {
        let locations = (0..world.seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Base))
            .chain(self.zones.active_battlefields(world));
        // A public target and a non-target cost object are locked as a pair.
        // Evaluate the signed filter while both original incarnations are live.
        let mut pairs = Vec::new();
        let mut candidates = Vec::new();
        let discarding = clause.action == SpellObjectAction::Discard;
        let hand = self
            .zones
            .owned(eval.actor, SeatZone::Hand)
            .filter(|_| discarding);
        for zone in locations.filter(|_| !discarding).chain(hand) {
            let members = world.members(zone).ok_or(WorldError::NoZone(zone))?;
            for &entity in members {
                let object = world
                    .bind_entity(entity)
                    .ok_or(WorldError::NoEntity(entity))?;
                if object != eval.source
                    && entity_visible_to(world, eval.actor, object, |_, _, _, _| None)
                {
                    if let Some(role) = clause.target {
                        let options = targets.as_ref().ok_or(SpellError::WrongTargetShape)?;
                        let mut bindings = eval.targets.clone();
                        let prior = pairs.len();
                        for &target in &options.candidates {
                            bindings.insert(role, vec![target]);
                            let bound = EvalContext {
                                targets: &bindings,
                                ..*eval
                            };
                            if target != object
                                && bound.filter(clause.filter, object).map_err(VmError::from)?
                            {
                                pairs.push((object, target));
                            }
                        }
                        if pairs.len() == prior {
                            continue;
                        }
                    } else if !eval.filter(clause.filter, object).map_err(VmError::from)? {
                        continue;
                    }
                    if let Some(destination) = clause.destination {
                        let owner = world
                            .resolve_entity(object)
                            .ok_or(WorldError::NoEntity(entity))?
                            .owner;
                        if self.zones.owned(owner, SeatZone::Hand)
                            != Some(
                                eval.zone_for_candidate(destination, object)
                                    .map_err(VmError::from)?,
                            )
                        {
                            return Err(SpellError::WrongTargetShape);
                        }
                    }
                    candidates.push(object);
                }
            }
        }
        if candidates.is_empty() && clause.optional {
            return Ok(targets.map_or(PreviewStep::Ready, PreviewStep::Target));
        }
        if candidates.is_empty()
            || pairs.len() > usize::from(u16::MAX)
            || candidates.len() + usize::from(clause.optional) > usize::from(u16::MAX)
        {
            return Err(SpellError::WrongTargetShape);
        }
        Ok(PreviewStep::Object(SpellObjectGroup {
            action: clause.action,
            optional: clause.optional,
            candidates,
            pairs,
            targets: targets.map(Box::new),
        }))
    }

    pub fn declare_spell_object(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellObjectBallot,
        cache: &ObservationCache,
        response: SpellObjectResponse,
        next_request: NonZeroU32,
    ) -> Result<SpellDeclaration, SpellError> {
        if priority.window() != ballot.window {
            return Err(SpellError::StaleDeclaration);
        }
        let index = usize::from(response.option);
        let paid = ballot.bind(context.world, cache, response)?;
        let spell = ballot.spell;
        let preview = self.preview_spell(context, priority, spell.actor, spell.source)?;
        preview.check_chosen_object(spell, paid)?;
        if let Some(target) = ballot.actions[index].target {
            let paid = paid.ok_or(SpellError::WrongTargetShape)?;
            if !preview.payment.can_continue()
                || !matches!(&preview.step, PreviewStep::Object(group) if group.pairs.contains(&(paid.object, target)))
            {
                return Err(SpellError::StaleDeclaration);
            }
            return Ok(SpellDeclaration::ObjectReady(PreparedObjectSpell {
                spell,
                window: ballot.window,
                paid,
                targets: vec![vec![target]],
            }));
        }
        if preview.payment.relevant {
            let mut play = super::resource_choice::SpellResourcePlay::new(spell, None);
            play.stage = super::resource_choice::SpellResourceStage::Object(paid);
            return Ok(SpellDeclaration::Resources(self.resource_ballot(
                context,
                priority,
                play,
                next_request,
                preview.payment,
            )?));
        }
        preview.finish_object(ballot.window, paid, next_request)
    }

    /// Exhaust finishes inside the ordinary payment transaction. Destroy pays
    /// the printed resources and hands the host its exact death continuation.
    pub fn commit_object_spell(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        prepared: PreparedObjectSpell,
    ) -> Result<SpellObjectPayment, SpellError> {
        let spell = prepared.spell;
        if priority.window() != prepared.window {
            return Err(SpellError::StaleDeclaration);
        }
        let preview = self.preview_spell(context, priority, spell.actor, spell.source)?;
        preview.check_chosen_object(spell, Some(prepared.paid))?;
        if !preview.payment.can_continue() {
            return Err(SpellError::Unaffordable);
        }
        let plan = self.prepare_with_costs(
            context,
            priority,
            prepared.choice(),
            AdditionalChoice::Object(prepared.paid),
        )?;
        match prepared.paid.action {
            SpellObjectAction::Return | SpellObjectAction::Discard => {
                Err(SpellError::WrongTargetShape)
            }
            SpellObjectAction::Exhaust => Ok(SpellObjectPayment::Spell(
                self.commit_cast(context, priority, &plan, 1)?,
            )),
            SpellObjectAction::Destroy => {
                let policy = self.policy(context, &plan);
                let receipt = play::pay_trigger_payment(
                    context.world,
                    context.pools,
                    &policy,
                    &TriggerPaymentRequest {
                        actor: spell.actor,
                        source: spell.source,
                        targets: &plan.request.targets,
                        costs: &plan.request.costs,
                    },
                )?;
                Ok(SpellObjectPayment::Destroy(PendingSpellDestroy {
                    prepared,
                    receipt,
                }))
            }
        }
    }

    /// Complete a paid Destroy only after its actual death or replacement.
    pub fn complete_spell_destroy(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        pending: &PendingSpellDestroy,
        deaths: &DeathReceipt,
    ) -> Result<ChainId, SpellError> {
        let prepared = &pending.prepared;
        if priority.window() != prepared.window {
            return Err(SpellError::StaleDeclaration);
        }
        let target = prepared.paid.object;
        let completed = match (&deaths.original.departures[..], &deaths.replacements[..]) {
            ([death], []) => {
                death.draft.before.lki.entity == target
                    && death.draft.cause == DepartureKind::Destroy
                    && death.draft.actor == prepared.spell.actor
            }
            ([], [replacement]) => replacement.choice.target == target,
            _ => false,
        };
        if !completed {
            return Err(SpellError::StaleDeclaration);
        }
        let plan = self.prepare_with_costs(
            context,
            priority,
            prepared.choice(),
            AdditionalChoice::PaidDestroy {
                object: prepared.paid,
                receipt: pending.receipt.clone(),
            },
        )?;
        self.commit_cast(context, priority, &plan, 1)
    }
}

impl SpellPreview {
    pub(super) fn check_chosen_object(
        &self,
        spell: SpellOption,
        paid: Option<PaidSpellObject>,
    ) -> Result<(), SpellError> {
        let PreviewStep::Object(group) = &self.step else {
            return Err(SpellError::StaleDeclaration);
        };
        let valid = match paid {
            Some(cost) => group.action == cost.action && group.candidates.contains(&cost.object),
            None => group.optional,
        };
        if self.option != spell || !valid {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(())
    }

    pub(super) fn finish_object(
        self,
        window: Window,
        paid: Option<PaidSpellObject>,
        next_request: NonZeroU32,
    ) -> Result<SpellDeclaration, SpellError> {
        self.check_chosen_object(self.option, paid)?;
        if !self.payment.can_continue() {
            return Err(SpellError::Unaffordable);
        }
        if let PreviewStep::Object(SpellObjectGroup {
            targets: Some(group),
            ..
        }) = self.step
        {
            // Preserve one cost choice across all independently taxed
            // executions. Payment happens only after every target is bound.
            let ballot = SpellTargetBallot::new(next_request, self.option, window, *group);
            return Ok(SpellDeclaration::ObjectTargets(Box::new(
                SpellRepeatTargets::with_object(ballot, paid),
            )));
        }
        let Some(paid) = paid else {
            return Ok(SpellDeclaration::Ready(PreparedSpell {
                option: self.option,
                targets: Vec::new(),
            }));
        };
        Ok(SpellDeclaration::ObjectReady(PreparedObjectSpell {
            spell: self.option,
            window,
            paid,
            targets: Vec::new(),
        }))
    }
}
