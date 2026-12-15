//! Immediate Legend Add abilities and restricted payment for V136.

use std::{collections::BTreeMap, fmt};

#[cfg(test)]
use crate::resources::PowerRequirement;

use tcg_core::{
    CardDefId, EntityRef, SeatId, WorldState,
    observation::ActionSpec,
    play::{
        CostBundle, Payment, PaymentContext, PaymentReceipt, PlayError, PlayPolicy, PlayRequest,
        ResourceId, ResourcePools, TargetSelection, TargetSpec, play,
    },
};
use tcg_ir::{
    activation_spec::{ActivationSpecError, ActivationSpecRef, read_activation_spec},
    eval::{EvalContext, EvalError},
    play_spec::{ObjectCostActionRef, PaymentRef, PlaySpecError, TimingRef},
    vm::{Bindings, TargetBindings},
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus};

use crate::{
    deployment::DeploymentState,
    pack_symbol,
    priority::{Priority, ResourcePasses, Timing},
    resources::{BoxCost, RuneRules},
    setup::{READY, SeatZone, Zones},
    turn::EXHAUSTED,
};

#[cfg(test)]
#[path = "legend_resources/tests.rs"]
mod tests;

pub const LEGEND_RESOURCE_ACTION: u16 = 0x260;
const CONSUME_RESOURCE_SOURCE: u16 = 0x267;

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum SpendingScope {
    Spell,
    Gear,
    Showdown,
    Board,
}

impl SpendingScope {
    const ALL: [Self; 3] = [Self::Spell, Self::Gear, Self::Showdown];

    const fn card(self) -> Option<&'static str> {
        match self {
            Self::Spell => Some("riftbound:daughter-of-the-void"),
            Self::Gear => Some("riftbound:fire-below-the-mountain"),
            Self::Showdown => Some("riftbound:scorn-of-the-moon"),
            Self::Board => None,
        }
    }

    pub const fn resource(self) -> &'static str {
        match self {
            Self::Spell => "power_spell",
            Self::Gear => "power_gear",
            Self::Showdown => "energy_showdown",
            Self::Board => "power",
        }
    }

    pub const fn permits(self, context: SpendContext) -> bool {
        match self {
            Self::Spell => matches!(context.purpose, SpendPurpose::Spell),
            Self::Gear => matches!(
                context.purpose,
                SpendPurpose::GearPlay | SpendPurpose::GearAbility
            ),
            Self::Showdown => context.during_showdown,
            Self::Board => true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpendPurpose {
    Spell,
    GearPlay,
    GearAbility,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpendContext {
    pub purpose: SpendPurpose,
    pub during_showdown: bool,
}

impl SpendContext {
    pub const fn from_priority<T>(purpose: SpendPurpose, priority: &Priority<T>) -> Self {
        Self {
            purpose,
            during_showdown: priority.showdown().is_some(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LegendResourceAction {
    pub source: EntityRef,
    pub scope: SpendingScope,
}

impl LegendResourceAction {
    pub fn projection(self) -> ActionSpec {
        ActionSpec {
            kind: LEGEND_RESOURCE_ACTION,
            subject: Some(self.source),
            aux: self.scope as u16,
            ..ActionSpec::default()
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AddedLegendResource {
    pub actor: SeatId,
    pub source: EntityRef,
    pub scope: SpendingScope,
    pub resource: ResourceId,
    pub receipt: PaymentReceipt,
    pub(crate) consumed: Option<(tcg_core::EntityState, tcg_core::Location)>,
}

#[derive(Debug)]
pub enum LegendResourceError {
    MissingSymbol(&'static str),
    InvalidActivation(CardDefId),
    Activation(ActivationSpecError),
    Declaration(PlaySpecError),
    Expression(EvalError),
    Payment(PlayError),
}

impl fmt::Display for LegendResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound symbol {name}"),
            Self::InvalidActivation(card) => write!(
                f,
                "invalid scoped Legend activation on definition {}",
                card.0
            ),
            Self::Activation(error) => error.fmt(f),
            Self::Declaration(error) => error.fmt(f),
            Self::Expression(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for LegendResourceError {}
impl From<PlayError> for LegendResourceError {
    fn from(error: PlayError) -> Self {
        Self::Payment(error)
    }
}
impl From<EvalError> for LegendResourceError {
    fn from(error: EvalError) -> Self {
        Self::Expression(error)
    }
}

#[derive(Clone)]
struct SignedActivation<'p> {
    spec: ActivationSpecRef<'p>,
    scope: SpendingScope,
    resource: ResourceId,
    candidates: u32,
    consume: Option<u32>,
    credit_player: u32,
    credit_amount: u32,
}

impl SignedActivation<'_> {
    fn accepts(
        &self,
        pack: &ArchivedGamePack,
        board: &impl DeploymentState,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<bool, LegendResourceError> {
        let view = board.expressions(world);
        let eval = EvalContext {
            program: self.spec.program(),
            pack,
            host: &view,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
            actor,
            source,
        };
        let condition = self
            .spec
            .condition
            .ok_or(LegendResourceError::InvalidActivation(self.spec.card))?;
        if !eval.bool(condition.index)? || !eval.filter(self.candidates, source)? {
            return Ok(false);
        }
        if let Some(filter) = self.consume
            && !eval.filter(filter, source)?
        {
            return Ok(false);
        }
        if eval.player(self.credit_player)? != actor || eval.int(self.credit_amount)? != 1 {
            return Err(LegendResourceError::InvalidActivation(self.spec.card));
        }
        Ok(true)
    }
}

#[derive(Clone)]
pub struct LegendResources<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    timing: u16,
    resources: [Option<ResourceId>; 3],
    activations: BTreeMap<CardDefId, SignedActivation<'p>>,
}

impl<'p> LegendResources<'p> {
    pub fn from_archive(
        pack: &'p ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, LegendResourceError> {
        let timing = pack_symbol(pack, "timing", "resource_ability")
            .and_then(|value| u16::try_from(value).ok())
            .ok_or(LegendResourceError::MissingSymbol("resource_ability"))?;
        let resources = SpendingScope::ALL.map(|scope| {
            pack_symbol(pack, "resource", scope.resource())
                .and_then(|value| u8::try_from(value).ok())
                .map(ResourceId)
        });
        let mut activations = BTreeMap::new();
        let gear_type = pack_symbol(pack, "card_type", "gear");
        for (index, definition) in pack.cards.iter().enumerate() {
            let key = pack.strings[definition.card_id.to_native() as usize].as_str();
            let legend_scope = SpendingScope::ALL
                .into_iter()
                .find(|scope| scope.card() == Some(key));
            let gear = gear_type.is_some_and(|kind| crate::has_type(definition, kind));
            if legend_scope.is_none() && !gear {
                continue;
            }
            let card = CardDefId(index as u32);
            let start = definition.slots.start.to_native();
            for slot in start..start + definition.slots.len.to_native() {
                let archived = &pack.bytecode.slots[slot as usize];
                if !matches!(archived.kind, ArchivedSlotKind::Effect)
                    || !matches!(archived.status, ArchivedSlotStatus::Executable)
                {
                    continue;
                }
                let spec = read_activation_spec(pack, card, slot)
                    .map_err(LegendResourceError::Activation)?;
                let Some(spec) = spec.filter(|spec| spec.id.value == "rules-0") else {
                    continue;
                };
                let (scope, resource) = if let Some(scope) = legend_scope {
                    let resource = resources[scope as usize]
                        .ok_or(LegendResourceError::MissingSymbol(scope.resource()))?;
                    (scope, resource)
                } else {
                    let Some(resource) = board_credit(&spec, timing, key == "riftbound:gold")
                    else {
                        continue;
                    };
                    (SpendingScope::Board, resource)
                };
                let activation = checked_activation(spec, scope, resource, timing)?;
                if activations.insert(card, activation).is_some() {
                    return Err(LegendResourceError::InvalidActivation(card));
                }
            }
        }
        Ok(Self {
            pack,
            zones,
            timing,
            resources,
            activations,
        })
    }

    pub fn options<T>(
        &self,
        world: &WorldState,
        priority: &Priority<T>,
        actor: SeatId,
        board: &impl DeploymentState,
        payment: Option<SpendContext>,
    ) -> Result<Vec<LegendResourceAction>, LegendResourceError> {
        if !priority.allows(actor, Timing::Resource) {
            return Ok(Vec::new());
        }
        self.payment_options(world, actor, board, payment)
    }

    pub(crate) fn payment_options(
        &self,
        world: &WorldState,
        actor: SeatId,
        board: &impl DeploymentState,
        payment: Option<SpendContext>,
    ) -> Result<Vec<LegendResourceAction>, LegendResourceError> {
        let mut options = Vec::new();
        for zone in self.source_zones(world, actor) {
            let Some(occupants) = world.members(zone) else {
                continue;
            };
            for &id in occupants {
                let Some(source) = world.bind_entity(id) else {
                    continue;
                };
                let Some(activation) = self.live_activation(world, source) else {
                    continue;
                };
                if payment.is_none_or(|context| activation.scope.permits(context))
                    && activation.accepts(self.pack, board, world, actor, source)?
                {
                    options.push(LegendResourceAction {
                        source,
                        scope: activation.scope,
                    });
                }
            }
        }
        Ok(options)
    }

    pub fn commit<T>(
        &self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        priority: &mut Priority<T>,
        actor: SeatId,
        action: LegendResourceAction,
        board: &impl DeploymentState,
    ) -> Result<AddedLegendResource, LegendResourceError> {
        if !priority.allows(actor, Timing::Resource) {
            return Err(PlayError::Timing.into());
        }
        let added = self.commit_activation(world, pools, actor, action, board)?;
        priority
            .resource_committed(actor, ResourcePasses::Preserve)
            .expect("the immediate activation keeps the already verified window");
        Ok(added)
    }

    pub(crate) fn commit_activation(
        &self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        actor: SeatId,
        action: LegendResourceAction,
        board: &impl DeploymentState,
    ) -> Result<AddedLegendResource, LegendResourceError> {
        let activation = self
            .live_activation(world, action.source)
            .filter(|activation| activation.scope == action.scope)
            .ok_or(PlayError::IllegalTarget(action.source))?;
        if !activation.accepts(self.pack, board, world, actor, action.source)? {
            return Err(PlayError::IllegalTarget(action.source).into());
        }
        let object_payment = |kind, filter| Payment::Objects {
            action: kind,
            selection: TargetSelection {
                spec: TargetSpec {
                    count: [1, 1],
                    filter,
                    group_constraint: None,
                },
                objects: vec![action.source],
            },
        };
        let mut stage = vec![object_payment(
            LEGEND_RESOURCE_ACTION,
            activation.candidates,
        )];
        let consumed = if let Some(consume) = activation.consume {
            stage.push(object_payment(CONSUME_RESOURCE_SOURCE, consume));
            Some((
                *world
                    .resolve_entity(action.source)
                    .ok_or(PlayError::StaleEntity(action.source))?,
                world
                    .locate(action.source.entity)
                    .ok_or(PlayError::StaleEntity(action.source))?,
            ))
        } else {
            None
        };
        stage.push(Payment::Credit {
            seat: actor,
            resource: activation.resource,
            amount: 1,
        });
        let request = PlayRequest {
            actor,
            source: action.source,
            grant: activation
                .spec
                .payment_grant(self.timing)
                .map_err(LegendResourceError::Declaration)?,
            modes: Vec::new(),
            targets: Vec::new(),
            costs: CostBundle {
                stages: vec![stage],
            },
        };
        let policy = ExhaustLegend {
            timing: self.timing,
            source: action.source,
            actor,
            consume: activation.consume,
        };
        let paid = play(world, pools, &policy, &request)?;
        Ok(AddedLegendResource {
            actor,
            source: action.source,
            scope: action.scope,
            resource: activation.resource,
            receipt: paid.receipt,
            consumed,
        })
    }

    /// The host calls this at turn cleanup alongside the ordinary rune pool.
    pub fn clear_turn(&self, pools: &mut ResourcePools) -> Result<(), PlayError> {
        for seat in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
            for resource in self.resources.into_iter().flatten() {
                pools.set(seat, resource, 0)?;
            }
        }
        Ok(())
    }

    pub fn resource_id(&self, scope: SpendingScope) -> Option<ResourceId> {
        self.resources.get(scope as usize).copied().flatten()
    }

    pub(crate) fn action_resource(
        &self,
        world: &WorldState,
        action: LegendResourceAction,
    ) -> Option<ResourceId> {
        self.live_activation(world, action.source)
            .filter(|activation| activation.scope == action.scope)
            .map(|activation| activation.resource)
    }

    pub(crate) fn handles_activation(&self, card: CardDefId, slot: u32) -> bool {
        self.activations
            .get(&card)
            .is_some_and(|activation| activation.spec.slot_index == slot)
    }

    /// Spend matching restricted credits before taking ordinary resources or
    /// producing runes. All entries retain their original resource identity
    /// and commit as part of the caller's ordinary payment transaction.
    pub fn quote_box(
        &self,
        runes: &RuneRules,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        cost: &BoxCost,
        context: SpendContext,
    ) -> Option<CostBundle> {
        self.quote_box_for(runes, world, pools, actor, cost, context, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quote_box_for(
        &self,
        runes: &RuneRules,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        cost: &BoxCost,
        context: SpendContext,
        source: Option<EntityRef>,
    ) -> Option<CostBundle> {
        let mut remaining = cost.clone();
        let mut restricted_energy = None;
        let mut restricted_power = None;
        if context.during_showdown {
            let spend =
                self.restricted_spend(pools, actor, SpendingScope::Showdown, remaining.energy);
            if let Some((_, amount)) = spend {
                remaining.energy -= amount;
                restricted_energy = spend;
            }
        }
        if remaining.power.total() != 0 {
            let scope = match context.purpose {
                SpendPurpose::Spell => Some(SpendingScope::Spell),
                SpendPurpose::GearPlay | SpendPurpose::GearAbility => Some(SpendingScope::Gear),
                SpendPurpose::Other => None,
            };
            restricted_power = scope.and_then(|scope| {
                self.restricted_spend(pools, actor, scope, remaining.power.total())
            });
            if let Some((_, spent)) = restricted_power {
                remaining.power.reduce(spent);
            }
        }
        let mut quote = runes.quote_box_for(world, pools, actor, &remaining, source)?;
        let stage = &mut quote.stages[0];
        let spend = |(resource, amount)| Payment::Spend {
            payer: actor,
            resource,
            amount,
        };
        if let Some(credit) = restricted_energy {
            let energy_index = stage
                .iter()
                .position(|entry| matches!(entry, Payment::Spend { .. }))
                .unwrap_or(stage.len());
            stage.insert(energy_index, spend(credit));
        }
        if let Some(credit) = restricted_power {
            let power_index = stage.iter().position(|entry| {
                matches!(entry, Payment::Spend { resource, .. }
                    if *resource != runes.energy() && Some(*resource) != self.resource_id(SpendingScope::Showdown))
            }).unwrap_or(stage.len());
            stage.insert(power_index, spend(credit));
        }
        Some(quote)
    }

    fn legend_zones(&self) -> impl Iterator<Item = tcg_core::ZoneId> {
        (0..2).filter_map(|seat| self.zones.owned(SeatId::new(seat)?, SeatZone::Legend))
    }

    fn source_zones(
        &self,
        world: &WorldState,
        actor: SeatId,
    ) -> impl Iterator<Item = tcg_core::ZoneId> {
        self.legend_zones()
            .chain(self.zones.owned(actor, SeatZone::Base))
            .chain(self.zones.active_battlefields(world))
    }

    fn live_activation(
        &self,
        world: &WorldState,
        source: EntityRef,
    ) -> Option<&SignedActivation<'p>> {
        let state = world.resolve_entity(source)?;
        if state.orientation != READY {
            return None;
        }
        let activation = self.activations.get(&state.definition)?;
        let location = world.locate(source.entity)?;
        let source_allowed = if activation.scope == SpendingScope::Board {
            self.zones.owned(state.controller, SeatZone::Base) == Some(location.zone)
                || self
                    .zones
                    .active_battlefields(world)
                    .any(|site| site == location.zone)
        } else {
            self.legend_zones().any(|zone| zone == location.zone)
        };
        let zone = world.zone(location.zone)?;
        if !source_allowed
            || !activation
                .spec
                .active_zones
                .iter()
                .any(|active| active.id == u32::from(zone.kind))
        {
            return None;
        }
        Some(activation)
    }

    fn restricted_spend(
        &self,
        pools: &ResourcePools,
        actor: SeatId,
        scope: SpendingScope,
        price: u32,
    ) -> Option<(ResourceId, u32)> {
        let resource = self.resource_id(scope)?;
        let spent = pools.amount(actor, resource)?.min(price);
        (spent > 0).then_some((resource, spent))
    }
}

fn board_credit(
    spec: &ActivationSpecRef<'_>,
    timing: u16,
    allow_token_cost: bool,
) -> Option<ResourceId> {
    if !matches!(spec.timing, TimingRef::ImmediateNamed(symbol) if symbol.id == u32::from(timing)) {
        return None;
    }
    let [stage] = spec.cost.stages.as_slice() else {
        return None;
    };
    let resource = match stage.payments.as_slice() {
        [
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                ..
            },
            PaymentRef::Credit { resource, .. },
        ] if !spec.allow_consumed_source => resource,
        [
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                ..
            },
            PaymentRef::Object {
                action: ObjectCostActionRef::Destroy,
                ..
            },
            PaymentRef::Credit { resource, .. },
        ] if allow_token_cost && spec.allow_consumed_source => resource,
        _ => return None,
    };
    if !matches!(
        resource.name,
        "power_body"
            | "power_calm"
            | "power_chaos"
            | "power_fury"
            | "power_mind"
            | "power_order"
            | "power_wild"
    ) {
        return None;
    }
    u8::try_from(resource.id).ok().map(ResourceId)
}

fn checked_activation(
    spec: ActivationSpecRef<'_>,
    scope: SpendingScope,
    resource: ResourceId,
    timing: u16,
) -> Result<SignedActivation<'_>, LegendResourceError> {
    let invalid = LegendResourceError::InvalidActivation(spec.card);
    let active_zones_supported = if scope == SpendingScope::Board {
        !spec.active_zones.is_empty()
            && spec
                .active_zones
                .iter()
                .all(|zone| matches!(zone.name, "base" | "battlefield"))
    } else {
        matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
    };
    if spec.objects_before_targets
        || spec.usage_limit.is_some()
        || !spec.body.is_empty()
        || !spec.targets.is_empty()
        || spec.condition.is_none()
        || !active_zones_supported
        || !matches!(spec.timing, TimingRef::ImmediateNamed(symbol) if symbol.id == u32::from(timing))
    {
        return Err(invalid);
    }
    let [stage] = spec.cost.stages.as_slice() else {
        return Err(invalid);
    };
    let [
        PaymentRef::Object {
            action: ObjectCostActionRef::Exhaust,
            candidates,
            count: [1, 1],
            bind: None,
        },
        middle @ ..,
        PaymentRef::Credit {
            player,
            resource: credit,
            amount,
        },
    ] = stage.payments.as_slice()
    else {
        return Err(invalid);
    };
    let consume = match middle {
        [] if !spec.allow_consumed_source => None,
        [
            PaymentRef::Object {
                action: ObjectCostActionRef::Destroy,
                candidates,
                count: [1, 1],
                bind: None,
            },
        ] if spec.allow_consumed_source && scope == SpendingScope::Board => Some(candidates.index),
        _ => return Err(invalid),
    };
    if credit.id != u32::from(resource.0)
        || (scope != SpendingScope::Board && credit.name != scope.resource())
    {
        return Err(invalid);
    }
    let (candidates, credit_player, credit_amount) = (candidates.index, player.index, amount.index);
    Ok(SignedActivation {
        spec,
        scope,
        resource,
        candidates,
        consume,
        credit_player,
        credit_amount,
    })
}

struct ExhaustLegend {
    timing: u16,
    source: EntityRef,
    actor: SeatId,
    consume: Option<u32>,
}

impl PlayPolicy for ExhaustLegend {
    fn timing_allows(&self, _: &WorldState, actor: SeatId, source: EntityRef, timing: u16) -> bool {
        (actor, source, timing) == (self.actor, self.source, self.timing)
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        actor == self.actor
            && source == self.source
            && target == self.source
            && world
                .resolve_entity(target)
                .is_some_and(|state| state.orientation == READY || self.consume == Some(filter))
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        if actor != self.actor || choices != [self.source] {
            return Err(PlayError::UnsupportedPayment(action));
        }
        match action {
            LEGEND_RESOURCE_ACTION => context.set_orientation(self.source, EXHAUSTED),
            CONSUME_RESOURCE_SOURCE if self.consume.is_some() => context.retire_entity(self.source),
            _ => Err(PlayError::UnsupportedPayment(action)),
        }
    }
}
