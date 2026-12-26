//! Immediate Legend Add abilities and restricted payment for V136.

use std::{fmt, sync::Arc};

use tcg_core::{
    CardDefId, EntityRef, SeatId, WorldState, ZoneId,
    observation::ActionSpec,
    play::{
        CostBundle, Payment, PaymentContext, PaymentReceipt, PlayError, PlayPolicy, PlayRequest,
        ResourceId, ResourcePools, TargetSelection, TargetSpec, play,
    },
};
use tcg_ir::{
    activation_spec::{ActivationSpecError, ActivationSpecRef, read_activation_spec},
    eval::{EvalContext, EvalError, ExprHost},
    play_spec::{ObjectCostActionRef, PaymentRef, PlaySpecError, TimingRef},
    vm::{Bindings, TargetBindings, VmValue},
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus};

use crate::{
    deployment::DeploymentState,
    pack_symbol,
    priority::{Priority, ResourcePasses, Timing},
    resources::{BoxCost, PowerRequirement, RuneDomain, RuneRules},
    setup::{READY, SeatZone, Zones},
    turn::EXHAUSTED,
};

#[cfg(test)]
#[path = "legend_resources/tests.rs"]
mod tests;

pub const LEGEND_RESOURCE_ACTION: u16 = 0x260;
pub(crate) const DIRECT_AMOUNTS: u32 = 64;
const CONSUME_RESOURCE_SOURCE: u16 = 0x267;
const BANISH_RESOURCE_COST: u16 = 0x268;

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum SpendingScope {
    Spell,
    Gear,
    Showdown,
    Board,
    UnitOrGear,
    SpellEnergy,
    UnitEnergy,
}

impl SpendingScope {
    pub(crate) const RESTRICTED: [Self; 5] = [
        Self::Spell,
        Self::Gear,
        Self::Showdown,
        Self::SpellEnergy,
        Self::UnitEnergy,
    ];
    const ENERGY: [Self; 3] = [Self::Showdown, Self::SpellEnergy, Self::UnitEnergy];

    #[cfg(test)]
    const fn card(self) -> Option<&'static str> {
        match self {
            Self::Spell => Some("riftbound:daughter-of-the-void"),
            Self::Gear => Some("riftbound:fire-below-the-mountain"),
            Self::Showdown => Some("riftbound:scorn-of-the-moon"),
            Self::UnitOrGear => Some("riftbound:iron-revenant"),
            Self::SpellEnergy => Some("riftbound:lux-crownguard"),
            Self::UnitEnergy => Some("riftbound:butcher-of-the-sands"),
            Self::Board => None,
        }
    }

    pub const fn resource(self) -> &'static str {
        match self {
            Self::Spell => "power_spell",
            Self::Gear | Self::UnitOrGear => "power_gear",
            Self::Showdown => "energy_showdown",
            Self::SpellEnergy => "energy_spell",
            Self::UnitEnergy => "energy_unit",
            Self::Board => "power",
        }
    }

    pub const fn permits(self, context: SpendContext) -> bool {
        match self {
            Self::Spell | Self::SpellEnergy => matches!(context.purpose, SpendPurpose::Spell),
            Self::UnitEnergy => matches!(
                context.purpose,
                SpendPurpose::UnitPlay | SpendPurpose::UnitAbility
            ),
            Self::Gear => matches!(
                context.purpose,
                SpendPurpose::GearPlay | SpendPurpose::GearAbility
            ),
            Self::Showdown => context.during_showdown,
            Self::UnitOrGear => matches!(
                context.purpose,
                SpendPurpose::UnitPlay | SpendPurpose::GearPlay
            ),
            Self::Board => true,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpendPurpose {
    Spell,
    UnitPlay,
    UnitAbility,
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
    pub credit: ActivationCredit,
    /// Additional object alongside Exhaust. The signed action selects a
    /// card to banish from trash or a permanent to destroy.
    pub banish: Option<EntityRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActivationCredit {
    Fixed(u32),
    WithEnergy,
    Exchange(u32),
    AmountRange {
        first: u32,
        last: u32,
        index: u16,
    },
    Inherited {
        provider: EntityRef,
        credit: InheritedCredit,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InheritedCredit {
    Fixed(u32),
    Exchange(u32),
    WithEnergy,
    AmountRange { first: u32, last: u32, index: u16 },
}

impl LegendResourceAction {
    fn provider(self) -> Option<EntityRef> {
        match self.credit {
            ActivationCredit::Inherited { provider, .. } => Some(provider),
            _ => None,
        }
    }

    pub(crate) fn value(self) -> ActivationCredit {
        match self.credit {
            ActivationCredit::Inherited { credit, .. } => match credit {
                InheritedCredit::Fixed(n) => ActivationCredit::Fixed(n),
                InheritedCredit::WithEnergy => ActivationCredit::WithEnergy,
                InheritedCredit::Exchange(n) => ActivationCredit::Exchange(n),
                InheritedCredit::AmountRange { first, last, index } => {
                    ActivationCredit::AmountRange { first, last, index }
                }
            },
            plain => plain,
        }
    }

    pub(crate) fn with_value(self, value: ActivationCredit) -> Self {
        self.with_provider(self.provider(), value)
    }

    fn with_provider(self, provider: Option<EntityRef>, value: ActivationCredit) -> Self {
        let credit = if let Some(provider) = provider {
            let credit = match value {
                ActivationCredit::Fixed(n) => InheritedCredit::Fixed(n),
                ActivationCredit::WithEnergy => InheritedCredit::WithEnergy,
                ActivationCredit::Exchange(n) => InheritedCredit::Exchange(n),
                ActivationCredit::AmountRange { first, last, index } => {
                    InheritedCredit::AmountRange { first, last, index }
                }
                ActivationCredit::Inherited { credit, .. } => credit,
            };
            ActivationCredit::Inherited { provider, credit }
        } else {
            value
        };
        Self { credit, ..self }
    }

    pub fn projection(self) -> ActionSpec {
        ActionSpec {
            kind: LEGEND_RESOURCE_ACTION,
            subject: Some(self.source),
            target: self.banish.or(self.provider()),
            flags: u16::from(matches!(
                self.value(),
                ActivationCredit::Exchange(_) | ActivationCredit::AmountRange { .. }
            )),
            aux: match self.value() {
                ActivationCredit::Exchange(amount) => amount as u16,
                ActivationCredit::AmountRange { index, .. } => index,
                _ => self.scope as u16,
            },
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
    power_price: Option<u32>,
    exchange: Option<Exchange>,
    destroy: Option<u32>,
    spec: ActivationSpecRef<'p>,
    scope: SpendingScope,
    resource: ResourceId,
    candidates: u32,
    consume: Option<u32>,
    banish: Option<BanishCost>,
    credit_player: u32,
    credit_amount: u32,
    inheritance: Option<u32>,
    golden_income: Option<u32>,
}

#[derive(Clone, Copy)]
struct Exchange {
    register: u32,
    energy: bool,
}

impl Exchange {
    fn price(self, amount: u32) -> BoxCost {
        BoxCost {
            energy: if self.energy { amount } else { 0 },
            power: if self.energy {
                PowerRequirement::None
            } else {
                PowerRequirement::OneOf {
                    amount,
                    domains: crate::resources::DomainList::ALL,
                }
            },
        }
    }
}

#[derive(Clone, Copy)]
struct BanishCost {
    filter: u32,
    destination: u32,
}

impl SignedActivation<'_> {
    #[allow(clippy::too_many_arguments)]
    fn actions(
        &self,
        pack: &ArchivedGamePack,
        board: &impl DeploymentState,
        world: &WorldState,
        zones: Zones,
        actor: SeatId,
        source: EntityRef,
        provider: Option<EntityRef>,
    ) -> Result<Vec<LegendResourceAction>, LegendResourceError> {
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
        let qualified = if let Some(provider) = provider {
            let key = self.inheritance;
            if view.controller(provider) != Some(actor)
                || view.controller(source) != Some(actor)
                || !key.is_some_and(|key| view.has_trait(source, key) == Some(true))
            {
                return Ok(Vec::new());
            }
            eval.inherited_condition(
                condition.index,
                provider,
                self.spec
                    .active_zones
                    .iter()
                    .any(|zone| zone.name == "legend"),
            )?
        } else {
            eval.bool(condition.index)?
        };
        if !qualified || !eval.filter(self.candidates, source)? {
            return Ok(Vec::new());
        }
        if let Some(filter) = self.consume
            && !eval.filter(filter, source)?
        {
            return Ok(Vec::new());
        }
        if eval.player(self.credit_player)? != actor {
            return Err(LegendResourceError::InvalidActivation(self.spec.card));
        }
        let credit = if self.exchange.is_some() {
            ActivationCredit::Exchange(0)
        } else {
            let amount = eval.int(self.credit_amount)?;
            if amount <= 0 {
                return Err(LegendResourceError::InvalidActivation(self.spec.card));
            }
            if self.consume.is_some()
                && self
                    .golden_income
                    .is_some_and(|key| view.has_trait(source, key) == Some(true))
            {
                ActivationCredit::WithEnergy
            } else {
                ActivationCredit::Fixed(amount as u32)
            }
        };
        let action = |banish| {
            LegendResourceAction {
                source,
                scope: self.scope,
                banish,
                credit,
            }
            .with_provider(provider, credit)
        };
        if let Some(filter) = self.destroy {
            let mut options = Vec::new();
            for zone in zones
                .owned(actor, SeatZone::Base)
                .into_iter()
                .chain(zones.active_battlefields(world))
            {
                for &entity in world.members(zone).unwrap_or_default() {
                    if let Some(object) = world.bind_entity(entity)
                        && eval.filter(filter, object)?
                    {
                        options.push(action(Some(object)));
                    }
                }
            }
            return Ok(options);
        }
        let Some(cost) = self.banish else {
            return Ok(vec![action(None)]);
        };
        let trash = zones
            .owned(actor, SeatZone::Trash)
            .ok_or(LegendResourceError::MissingSymbol("trash"))?;
        let mut options = Vec::new();
        for &id in world.members(trash).unwrap_or_default() {
            let Some(object) = world.bind_entity(id) else {
                continue;
            };
            if eval.filter(cost.filter, object)? {
                let destination = eval.zone_for_candidate(cost.destination, object)?;
                if zones.owned(actor, SeatZone::Banish) != Some(destination) {
                    return Err(LegendResourceError::InvalidActivation(self.spec.card));
                }
                options.push(action(Some(object)));
            }
        }
        Ok(options)
    }
}

#[derive(Clone)]
pub struct LegendResources<'p> {
    runes: RuneRules,
    pack: &'p ArchivedGamePack,
    zones: Zones,
    timing: u16,
    resources: [Option<ResourceId>; SpendingScope::RESTRICTED.len()],
    inheritance: Option<u32>,
    activation_index: Arc<[Option<u16>]>,
    activations: Arc<[SignedActivation<'p>]>,
}

impl<'p> LegendResources<'p> {
    #[inline]
    pub(crate) fn card_is_rune_exhaust_sensitive(&self, card: CardDefId) -> bool {
        self.activation_for(card).is_some_and(|act| {
            act.exchange.is_some()
                || act.power_price.is_some()
                || act.scope == SpendingScope::UnitEnergy
        })
    }

    pub(crate) fn activation_cards(&self) -> impl Iterator<Item = CardDefId> + '_ {
        self.activation_index
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.is_some().then_some(CardDefId(idx as u32)))
    }

    #[inline]
    fn activation_for(&self, card: CardDefId) -> Option<&SignedActivation<'p>> {
        let idx = (*self.activation_index.get(card.0 as usize)?)?;
        self.activations.get(usize::from(idx))
    }

    pub fn from_archive(
        pack: &'p ArchivedGamePack,
        zones: Zones,
    ) -> Result<Self, LegendResourceError> {
        let timing = pack_symbol(pack, "timing", "resource_ability")
            .and_then(|value| u16::try_from(value).ok())
            .ok_or(LegendResourceError::MissingSymbol("resource_ability"))?;
        let resources = SpendingScope::RESTRICTED.map(|scope| {
            pack_symbol(pack, "resource", scope.resource())
                .and_then(|value| u8::try_from(value).ok())
                .map(ResourceId)
        });
        let mut activation_index = vec![None; pack.cards.len()];
        let mut activations = Vec::new();
        let inheritance = pack_symbol(pack, "trait", "inherit_exhaust_abilities");
        let golden_income = pack_symbol(pack, "trait", "golden_income");
        let gear_type = pack_symbol(pack, "card_type", "gear");
        let unit_type = pack_symbol(pack, "card_type", "unit");
        let legend_type = pack_symbol(pack, "card_type", "legend");
        for (index, definition) in pack.cards.iter().enumerate() {
            let legend = legend_type.is_some_and(|kind| crate::has_type(definition, kind));
            let gear = gear_type.is_some_and(|kind| crate::has_type(definition, kind));
            let unit = unit_type.is_some_and(|kind| crate::has_type(definition, kind));
            if !legend && !gear && !unit {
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
                let Some(spec) = spec.filter(|spec| {
                    spec.id.value == "rules-0"
                        || legend && spec.id.value == "rules-credit-unit-or-gear"
                }) else {
                    continue;
                };
                let timing = if unit && spec.allow_consumed_source {
                    let TimingRef::ImmediateNamed(symbol) = spec.timing else {
                        continue;
                    };
                    if symbol.name != "action" {
                        continue;
                    }
                    u16::try_from(symbol.id)
                        .map_err(|_| LegendResourceError::InvalidActivation(card))?
                } else {
                    timing
                };
                let payment = spec
                    .cost
                    .stages
                    .last()
                    .and_then(|stage| stage.payments.last());
                let restricted_unit_credit = unit
                    && !spec.allow_consumed_source
                    && matches!(payment, Some(PaymentRef::Credit { resource, .. })
                        if resource.name == SpendingScope::SpellEnergy.resource());
                let is_token = crate::board_view::printed_list(pack, definition, "super_types")
                    .is_some_and(|types| {
                        types
                            .iter()
                            .any(|label| label.eq_ignore_ascii_case("token"))
                    });
                let unrestricted = board_credit(&spec, timing, unit || is_token);
                let (scope, resource) =
                    if (legend && unrestricted.is_none()) || restricted_unit_credit {
                        let Some(PaymentRef::Credit { resource, .. }) = payment else {
                            continue;
                        };
                        let Some(scope) = SpendingScope::RESTRICTED
                            .into_iter()
                            .find(|scope| scope.resource() == resource.name)
                        else {
                            continue;
                        };
                        let id = u8::try_from(resource.id)
                            .map_err(|_| LegendResourceError::InvalidActivation(card))?;
                        let scope = if spec.id.value == "rules-credit-unit-or-gear" {
                            SpendingScope::UnitOrGear
                        } else {
                            scope
                        };
                        (scope, ResourceId(id))
                    } else {
                        let Some(resource) = unrestricted else {
                            continue;
                        };
                        (SpendingScope::Board, resource)
                    };
                let mut activation = checked_activation(spec, scope, resource, timing)?;
                activation.inheritance = inheritance;
                activation.golden_income = golden_income;
                if unit {
                    activation.destroy = activation.consume.take();
                }
                if activation_index[index].is_some() {
                    return Err(LegendResourceError::InvalidActivation(card));
                }
                let idx = u16::try_from(activations.len())
                    .map_err(|_| LegendResourceError::InvalidActivation(card))?;
                activations.push(activation);
                activation_index[index] = Some(idx);
            }
        }
        Ok(Self {
            runes: RuneRules::read_archived(pack, zones)
                .map_err(|_| LegendResourceError::MissingSymbol("energy"))?,
            pack,
            zones,
            timing,
            resources,
            inheritance,
            activation_index: activation_index.into(),
            activations: activations.into(),
        })
    }

    #[inline]
    pub(crate) fn has_scoped_balance(&self, pools: &ResourcePools, actor: SeatId) -> bool {
        self.resources
            .iter()
            .any(|opt| opt.is_some_and(|id| pools.amount(actor, id).unwrap_or(0) > 0))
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
        let mut actions = self.payment_options(world, actor, board, payment)?;
        if payment.is_none() && !priority.allows(actor, Timing::Action) {
            actions.retain(|action| self.destroy_cost(world, *action).is_none());
        }
        Ok(actions)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn funded_options<T>(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        priority: &Priority<T>,
        actor: SeatId,
        board: &impl DeploymentState,
        payment: Option<SpendContext>,
    ) -> Result<Vec<LegendResourceAction>, LegendResourceError> {
        let mut actions = self.options(world, priority, actor, board, payment)?;
        actions.retain(|action| {
            if action.scope != SpendingScope::UnitEnergy {
                return true;
            }
            let mut world = world.clone();
            let mut pools = pools.clone();
            self.commit_activation(
                &mut world,
                &mut pools,
                actor,
                *action,
                board,
                priority.showdown().is_some(),
            )
            .is_ok()
        });
        Ok(self.expand_amounts(
            world,
            pools,
            actor,
            priority.showdown().is_some(),
            actions,
            payment.is_none(),
        ))
    }

    pub(crate) fn expand_amounts(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        showdown: bool,
        actions: Vec<LegendResourceAction>,
        paged: bool,
    ) -> Vec<LegendResourceAction> {
        let mut result = Vec::with_capacity(actions.len());
        for action in actions {
            let Some(exchange) = self
                .action_activation(world, action)
                .and_then(|a| a.exchange)
            else {
                result.push(action);
                continue;
            };
            let output = self.action_resource(world, action).expect("live credit");
            let capacity =
                (u32::MAX - pools.amount(actor, output).unwrap_or_default()).min(i32::MAX as u32);
            let affordable = |amount| {
                self.can_afford_box_for(
                    &self.runes,
                    world,
                    pools,
                    actor,
                    &exchange.price(amount),
                    SpendContext {
                        purpose: SpendPurpose::GearAbility,
                        during_showdown: showdown,
                    },
                )
            };
            for amount in 0..=capacity.min(DIRECT_AMOUNTS) {
                if amount > 0 && !affordable(amount) {
                    break;
                }
                if paged && amount == DIRECT_AMOUNTS && capacity > amount && affordable(amount + 1)
                {
                    // The payment planner is monotone in this single price.
                    // Never allocate one candidate per point of a large pool.
                    let (mut low, mut high) = (amount + 1, capacity);
                    while low < high {
                        let middle = low + (high - low).div_ceil(2);
                        if affordable(middle) {
                            low = middle;
                        } else {
                            high = middle - 1;
                        }
                    }
                    result.push(action.with_value(ActivationCredit::AmountRange {
                        first: amount,
                        last: low,
                        index: amount as u16,
                    }));
                    break;
                }
                result.push(action.with_value(ActivationCredit::Exchange(amount)));
            }
        }
        result
    }

    pub(crate) fn destroy_cost(
        &self,
        world: &WorldState,
        action: LegendResourceAction,
    ) -> Option<EntityRef> {
        let activation = self.action_activation(world, action)?;
        if action.provider().is_some() && activation.consume.is_some() {
            return Some(action.source);
        }
        activation.destroy.and(action.banish)
    }

    pub(crate) fn payment_options(
        &self,
        world: &WorldState,
        actor: SeatId,
        board: &impl DeploymentState,
        payment: Option<SpendContext>,
    ) -> Result<Vec<LegendResourceAction>, LegendResourceError> {
        let mut options = Vec::new();
        if self.activations.is_empty() || !board.has_legend_resources(world) {
            return Ok(options);
        }
        let check_inheritance = self.inheritance.is_some() && board.has_self_traits(world);
        let mut view_cache = None;
        for zone in self.source_zones(world, actor) {
            let Some(occupants) = world.members(zone) else {
                continue;
            };
            for &id in occupants {
                let Some(state) = world.entity(id) else {
                    continue;
                };
                if state.orientation != READY {
                    continue;
                }
                if !check_inheritance && self.activation_for(state.definition).is_none() {
                    continue;
                }
                let source = EntityRef {
                    entity: id,
                    incarnation: state.incarnation,
                };
                if check_inheritance {
                    let view = view_cache.get_or_insert_with(|| board.expressions(world));
                    if self
                        .inheritance
                        .is_some_and(|key| view.has_trait(source, key) == Some(true))
                        && view.controller(source) == Some(actor)
                    {
                        for provider in self
                            .source_zones(world, actor)
                            .flat_map(|z| world.members(z).unwrap_or_default())
                            .filter_map(|&id| world.bind_entity(id))
                        {
                            if provider == source || view.controller(provider) != Some(actor) {
                                continue;
                            }
                            let Some(activation) = self.available_activation(world, provider)
                            else {
                                continue;
                            };
                            if payment.is_none_or(|context| {
                                activation.consume.is_none()
                                    && activation.destroy.is_none()
                                    && activation.scope.permits(context)
                            }) {
                                options.extend(activation.actions(
                                    self.pack,
                                    board,
                                    world,
                                    self.zones,
                                    actor,
                                    source,
                                    Some(provider),
                                )?);
                            }
                        }
                    }
                }
                if self.activation_for(state.definition).is_none() {
                    continue;
                }
                let Some(activation) = self.live_activation(world, source) else {
                    continue;
                };
                if payment.is_none_or(|context| {
                    activation.destroy.is_none() && activation.scope.permits(context)
                }) {
                    options.extend(
                        activation
                            .actions(self.pack, board, world, self.zones, actor, source, None)?,
                    );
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
        if !priority.allows(actor, Timing::Resource)
            || (self.destroy_cost(world, action).is_some()
                && !priority.allows(actor, Timing::Action))
        {
            return Err(PlayError::Timing.into());
        }
        let added = self.commit_activation(
            world,
            pools,
            actor,
            action,
            board,
            priority.showdown().is_some(),
        )?;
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
        showdown: bool,
    ) -> Result<AddedLegendResource, LegendResourceError> {
        let activation = self
            .action_activation(world, action)
            .filter(|activation| activation.scope == action.scope)
            .ok_or(PlayError::IllegalTarget(action.source))?;
        let mut base = action;
        if activation.exchange.is_some() {
            base = action.with_value(ActivationCredit::Exchange(0));
        }
        if !activation
            .actions(
                self.pack,
                board,
                world,
                self.zones,
                actor,
                action.source,
                action.provider(),
            )?
            .contains(&base)
        {
            return Err(PlayError::IllegalTarget(action.source).into());
        }
        let object_payment = |kind, filter, object| Payment::Objects {
            action: kind,
            selection: TargetSelection {
                spec: TargetSpec {
                    count: [1, 1],
                    filter,
                    group_constraint: None,
                },
                objects: vec![object],
            },
        };
        let mut stage = vec![object_payment(
            LEGEND_RESOURCE_ACTION,
            activation.candidates,
            action.source,
        )];
        let banish = if let Some((cost, target)) = activation.banish.zip(action.banish) {
            stage.push(object_payment(BANISH_RESOURCE_COST, cost.filter, target));
            let destination = self
                .zones
                .owned(actor, SeatZone::Banish)
                .ok_or(LegendResourceError::MissingSymbol("banish"))?;
            Some((cost.filter, target, destination))
        } else {
            None
        };
        // An inherited self-destruction is an ordinary permanent death, routed
        // through the same replacement/trigger pipeline as other unit costs.
        let consumed =
            if let Some(consume) = activation.consume.filter(|_| action.provider().is_none()) {
                stage.push(object_payment(
                    CONSUME_RESOURCE_SOURCE,
                    consume,
                    action.source,
                ));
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
        let timing = if let TimingRef::ImmediateNamed(symbol) = activation.spec.timing {
            u16::try_from(symbol.id)
                .map_err(|_| LegendResourceError::InvalidActivation(activation.spec.card))?
        } else {
            self.timing
        };
        if let Some(index) = activation.power_price {
            let view = board.expressions(world);
            let eval = EvalContext {
                program: activation.spec.program(),
                pack: self.pack,
                host: &view,
                registers: &EMPTY_BINDINGS,
                inputs: &EMPTY_BINDINGS,
                targets: &EMPTY_TARGETS,
                actor,
                source: action.source,
            };
            let amount = u32::try_from(eval.int(index)?)
                .map_err(|_| LegendResourceError::InvalidActivation(activation.spec.card))?;
            let price = BoxCost {
                energy: 0,
                power: PowerRequirement::OneOf {
                    amount,
                    domains: crate::resources::DomainList::ALL,
                },
            };
            let quote = self
                .quote_box(
                    &self.runes,
                    world,
                    pools,
                    actor,
                    &price,
                    SpendContext {
                        purpose: SpendPurpose::Other,
                        during_showdown: showdown,
                    },
                )
                .ok_or(PlayError::IllegalTarget(action.source))?;
            stage.splice(0..0, quote.stages.into_iter().flatten());
        }
        let amount = if let Some(exchange) = activation.exchange {
            let ActivationCredit::Exchange(amount) = action.value() else {
                return Err(PlayError::IllegalTarget(action.source).into());
            };
            if amount != 0 {
                let quote = self
                    .quote_box(
                        &self.runes,
                        world,
                        pools,
                        actor,
                        &exchange.price(amount),
                        SpendContext {
                            purpose: SpendPurpose::GearAbility,
                            during_showdown: showdown,
                        },
                    )
                    .ok_or(PlayError::IllegalTarget(action.source))?;
                stage.extend(quote.stages.into_iter().flatten());
            }
            let paid =
                i32::try_from(amount).map_err(|_| PlayError::IllegalTarget(action.source))?;
            let registers = [(exchange.register, VmValue::Int(paid))].into();
            let host = board.expressions(world);
            let eval = EvalContext {
                program: activation.spec.program(),
                pack: self.pack,
                host: &host,
                registers: &registers,
                inputs: &EMPTY_BINDINGS,
                targets: &EMPTY_TARGETS,
                actor,
                source: action.source,
            };
            u32::try_from(eval.int(activation.credit_amount)?)
                .map_err(|_| LegendResourceError::InvalidActivation(activation.spec.card))?
        } else if let ActivationCredit::Fixed(amount) = action.value() {
            amount
        } else {
            stage.push(Payment::Credit {
                seat: actor,
                resource: self.runes.energy(),
                amount: 1,
            });
            1
        };
        if amount != 0 {
            stage.push(Payment::Credit {
                seat: actor,
                resource: activation.resource,
                amount,
            });
        }
        let mut grant = activation
            .spec
            .payment_grant(timing)
            .map_err(LegendResourceError::Declaration)?;
        if action.provider().is_some() {
            let zone = world
                .locate(action.source.entity)
                .and_then(|location| world.zone(location.zone))
                .ok_or(PlayError::IllegalTarget(action.source))?;
            grant.origin_kinds = vec![zone.kind];
        }
        let request = PlayRequest {
            actor,
            source: action.source,
            grant,
            modes: Vec::new(),
            targets: Vec::new(),
            costs: CostBundle {
                stages: vec![stage],
            },
        };
        let policy = ExhaustLegend {
            runes: &self.runes,
            timing,
            source: action.source,
            actor,
            consume: activation.consume,
            banish,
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
        let index = SpendingScope::RESTRICTED
            .iter()
            .position(|s| s.resource() == scope.resource())?;
        self.resources[index]
    }

    pub(crate) fn action_resource(
        &self,
        world: &WorldState,
        action: LegendResourceAction,
    ) -> Option<ResourceId> {
        self.action_activation(world, action)
            .filter(|activation| activation.scope == action.scope)
            .map(|activation| activation.resource)
    }

    pub(crate) fn useful(
        &self,
        world: &WorldState,
        action: LegendResourceAction,
        energy: bool,
        power: bool,
    ) -> bool {
        let grants_energy = self
            .action_resource(world, action)
            .is_some_and(|id| self.is_energy(id));
        if action.value() == ActivationCredit::WithEnergy {
            energy || power
        } else if grants_energy {
            energy
        } else {
            power
        }
    }

    /// Keep instant Add choices separate from the credit preview. A conversion
    /// has no free output, and multiple amounts or object costs still exhaust
    /// the same permanent only once.
    pub(crate) fn preview_credits(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        actions: &[LegendResourceAction],
    ) -> Result<Option<ResourcePools>, PlayError> {
        if actions.is_empty() {
            return Ok(None);
        }
        let mut preview = pools.clone();
        let mut previous = None;
        for &action in actions {
            if previous == Some(action.source) || action.scope == SpendingScope::UnitEnergy {
                continue;
            }
            previous = Some(action.source);
            let amount = match action.value() {
                ActivationCredit::Inherited { .. } => {
                    unreachable!("value unwraps inherited credits")
                }
                ActivationCredit::Exchange(_) | ActivationCredit::AmountRange { .. } => continue,
                ActivationCredit::Fixed(n) => n,
                ActivationCredit::WithEnergy => {
                    let energy = self.runes.energy();
                    let held = preview
                        .amount(actor, energy)
                        .ok_or(PlayError::UnknownResource(energy))?;
                    preview.set(actor, energy, held.saturating_add(1))?;
                    1
                }
            };
            if let Some(id) = self.action_resource(world, action) {
                let held = preview
                    .amount(actor, id)
                    .ok_or(PlayError::UnknownResource(id))?;
                preview.set(actor, id, held.saturating_add(amount))?;
            }
        }
        Ok(Some(preview))
    }

    /// Quote the source payment and its matching credit on an isolated world,
    /// so a tapped / recycled object cannot pay the subsequent price twice.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preview_exchange<T>(
        &self,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        board: &impl DeploymentState,
        showdown: bool,
        actions: &[LegendResourceAction],
        can_pay: impl Fn(&WorldState, &ResourcePools) -> Option<T>,
    ) -> Result<Option<T>, LegendResourceError> {
        for &action in actions {
            if !matches!(action.value(), ActivationCredit::Exchange(1..))
                && action.scope != SpendingScope::UnitEnergy
            {
                continue;
            }
            let mut world = world.clone();
            let mut pools = pools.clone();
            if self
                .commit_activation(&mut world, &mut pools, actor, action, board, showdown)
                .is_ok()
                && let Some(quote) = can_pay(&world, &pools)
            {
                return Ok(Some(quote));
            }
        }
        Ok(None)
    }

    pub(crate) fn handles_activation(&self, card: CardDefId, slot: u32) -> bool {
        self.activation_for(card)
            .is_some_and(|activation| activation.spec.slot_index == slot)
    }

    #[inline]
    pub(crate) fn has_any_restricted_credit(&self, pools: &ResourcePools, actor: SeatId) -> bool {
        self.resources
            .iter()
            .flatten()
            .any(|&id| pools.amount(actor, id).unwrap_or(0) != 0)
    }

    /// Zero-allocation affordability check matching `quote_box_for(...).is_some()`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn can_afford_box_for(
        &self,
        runes: &RuneRules,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
        cost: &BoxCost,
        context: SpendContext,
    ) -> bool {
        if !self.has_any_restricted_credit(pools, actor) {
            return runes.can_afford_box(world, pools, actor, cost);
        }
        let mut remaining_energy = cost.energy;
        for scope in SpendingScope::ENERGY {
            if remaining_energy != 0
                && scope.permits(context)
                && let Some((_, amount)) =
                    self.restricted_spend(pools, actor, scope, remaining_energy)
            {
                remaining_energy -= amount;
            }
        }
        let mut power_reduction = 0u32;
        let power_total = cost.power.total();
        if power_total != 0 {
            let mut rem_power = power_total;
            for scope in [SpendingScope::Spell, SpendingScope::Gear] {
                if rem_power != 0
                    && let Some((_, spent)) = self.restricted_spend(pools, actor, scope, rem_power)
                    && self.credit_scope(world, actor, scope).permits(context)
                {
                    rem_power -= spent;
                    power_reduction += spent;
                }
            }
        }
        if power_reduction == 0 && remaining_energy == cost.energy {
            return runes.can_afford_box(world, pools, actor, cost);
        }
        if power_reduction == 0 {
            let adjusted = BoxCost {
                energy: remaining_energy,
                power: cost.power.clone(),
            };
            return runes.can_afford_box(world, pools, actor, &adjusted);
        }
        let mut remaining = cost.clone();
        remaining.energy = remaining_energy;
        remaining.power.reduce(power_reduction);
        runes.can_afford_box(world, pools, actor, &remaining)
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
        if !self.has_any_restricted_credit(pools, actor) {
            return runes.quote_box_for(world, pools, actor, cost, source);
        }
        let mut remaining = cost.clone();
        let mut restricted_energy = Vec::new();
        let mut restricted_power = Vec::new();
        for scope in SpendingScope::ENERGY {
            if remaining.energy != 0
                && scope.permits(context)
                && let Some(credit @ (_, amount)) =
                    self.restricted_spend(pools, actor, scope, remaining.energy)
            {
                remaining.energy -= amount;
                restricted_energy.push(credit);
            }
        }
        for scope in [SpendingScope::Spell, SpendingScope::Gear] {
            if remaining.power.total() != 0
                && let Some(credit @ (_, spent)) =
                    self.restricted_spend(pools, actor, scope, remaining.power.total())
                && self.credit_scope(world, actor, scope).permits(context)
            {
                remaining.power.reduce(spent);
                restricted_power.push(credit);
            }
        }
        let mut quote = runes.quote_box_for(world, pools, actor, &remaining, source)?;
        let stage = &mut quote.stages[0];
        let spend = |(resource, amount)| Payment::Spend {
            payer: actor,
            resource,
            amount,
        };
        if !restricted_energy.is_empty() {
            let energy_index = stage
                .iter()
                .position(|entry| matches!(entry, Payment::Spend { .. }))
                .unwrap_or(stage.len());
            stage.splice(
                energy_index..energy_index,
                restricted_energy.into_iter().map(spend),
            );
        }
        if !restricted_power.is_empty() {
            let power_index = stage
                .iter()
                .position(|entry| {
                    matches!(entry, Payment::Spend { resource, .. }
                    if !self.is_energy(*resource))
                })
                .unwrap_or(stage.len());
            stage.splice(
                power_index..power_index,
                restricted_power.into_iter().map(spend),
            );
        }
        Some(quote)
    }

    // The two Gear-eligible credits come exclusively from the player's one
    // Legend. Keep the frozen pool layout and use its signed spending policy
    // even after that Legend has exhausted. Never count the same credit twice.
    fn credit_scope(
        &self,
        world: &WorldState,
        actor: SeatId,
        pool: SpendingScope,
    ) -> SpendingScope {
        if pool == SpendingScope::Gear
            && let Some(zone) = self.zones.owned(actor, SeatZone::Legend)
            && world.members(zone).into_iter().flatten().any(|&id| {
                world
                    .entity(id)
                    .and_then(|card| self.activation_for(card.definition))
                    .is_some_and(|activation| activation.scope == SpendingScope::UnitOrGear)
            })
        {
            SpendingScope::UnitOrGear
        } else {
            pool
        }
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
        self.available_activation(world, source)
    }

    fn action_activation(
        &self,
        world: &WorldState,
        action: LegendResourceAction,
    ) -> Option<&SignedActivation<'p>> {
        let Some(provider) = action.provider() else {
            return self.live_activation(world, action.source);
        };
        let state = world.resolve_entity(action.source)?;
        let zone = world.locate(action.source.entity)?.zone;
        if state.orientation != READY
            || action.source == provider
            || (self.zones.owned(state.controller, SeatZone::Base) != Some(zone)
                && !self
                    .zones
                    .active_battlefields(world)
                    .any(|site| site == zone))
        {
            return None;
        }
        self.available_activation(world, provider)
    }

    fn available_activation(
        &self,
        world: &WorldState,
        source: EntityRef,
    ) -> Option<&SignedActivation<'p>> {
        let state = world.resolve_entity(source)?;
        let activation = self.activation_for(state.definition)?;
        let location = world.locate(source.entity)?;
        let source_allowed = if matches!(
            activation.scope,
            SpendingScope::Board | SpendingScope::SpellEnergy
        ) && !activation
            .spec
            .active_zones
            .iter()
            .any(|zone| zone.name == "legend")
        {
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

    pub(crate) fn is_energy(&self, id: ResourceId) -> bool {
        id == self.runes.energy()
            || SpendingScope::ENERGY
                .into_iter()
                .any(|scope| self.resource_id(scope) == Some(id))
    }

    pub(crate) fn spent_energy(&self, payment: &PaymentReceipt, actor: SeatId) -> u32 {
        SpendingScope::ENERGY
            .into_iter()
            .filter_map(|scope| self.resource_id(scope))
            .fold(
                payment.spent_amount(actor, self.runes.energy()),
                |total, id| total.saturating_add(payment.spent_amount(actor, id)),
            )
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
            PaymentRef::VariableResource { .. },
            PaymentRef::Credit { resource, .. },
        ] if !spec.allow_consumed_source => resource,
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
        "energy"
            | "power_body"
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
    let active_zones_supported = if scope == SpendingScope::Board
        && matches!(spec.active_zones.as_slice(), [zone] if zone.name == "legend")
    {
        true
    } else if matches!(scope, SpendingScope::Board | SpendingScope::SpellEnergy) {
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
    let mut exchange = None;
    let mut power_price = None;
    let (consume, banish) = match middle {
        [
            PaymentRef::AnyResource {
                payer: None,
                resources,
                amount,
            },
        ] if scope == SpendingScope::UnitEnergy
            && !spec.allow_consumed_source
            && resources.len() == RuneDomain::ALL.len()
            && RuneDomain::ALL.into_iter().all(|domain| {
                resources
                    .iter()
                    .any(|r| r.name.strip_prefix("power_") == Some(domain.name()))
            }) =>
        {
            power_price = Some(amount.index);
            (None, None)
        }
        [PaymentRef::VariableResource { resources, bind }]
            if !spec.allow_consumed_source && scope == SpendingScope::Board =>
        {
            let energy = matches!(resources.as_slice(), [r] if r.name == "energy");
            let all = [
                "power_body",
                "power_calm",
                "power_chaos",
                "power_fury",
                "power_mind",
                "power_order",
                "power_wild",
            ];
            if !(energy && credit.name == "power_wild"
                || credit.name == "energy"
                    && resources.len() == all.len()
                    && resources.iter().all(|r| all.contains(&r.name)))
            {
                return Err(invalid);
            }
            exchange = Some(Exchange {
                register: bind.index,
                energy,
            });
            (None, None)
        }
        [] if !spec.allow_consumed_source && scope != SpendingScope::UnitEnergy => (None, None),
        [
            PaymentRef::Object {
                action: ObjectCostActionRef::Destroy,
                candidates,
                count: [1, 1],
                bind: None,
            },
        ] if spec.allow_consumed_source && scope == SpendingScope::Board => {
            (Some(candidates.index), None)
        }
        [
            PaymentRef::Object {
                action: ObjectCostActionRef::Move { destination },
                candidates,
                count: [1, 1],
                bind: None,
            },
        ] if !spec.allow_consumed_source => (
            None,
            Some(BanishCost {
                filter: candidates.index,
                destination: destination.index,
            }),
        ),
        _ => return Err(invalid),
    };
    if credit.id != u32::from(resource.0)
        || (scope != SpendingScope::Board && credit.name != scope.resource())
    {
        return Err(invalid);
    }
    let (candidates, credit_player, credit_amount) = (candidates.index, player.index, amount.index);
    Ok(SignedActivation {
        power_price,
        exchange,
        destroy: None,
        spec,
        scope,
        resource,
        candidates,
        consume,
        banish,
        credit_player,
        credit_amount,
        inheritance: None,
        golden_income: None,
    })
}

struct ExhaustLegend<'a> {
    runes: &'a RuneRules,
    timing: u16,
    source: EntityRef,
    actor: SeatId,
    consume: Option<u32>,
    banish: Option<(u32, EntityRef, ZoneId)>,
}

impl PlayPolicy for ExhaustLegend<'_> {
    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.runes
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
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
        if actor != self.actor || source != self.source {
            return false;
        }
        if let Some((cost, object, _)) = self.banish
            && filter == cost
        {
            return target == object && world.resolve_entity(target).is_some();
        }
        target == self.source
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
        if actor != self.actor {
            return Err(PlayError::UnsupportedPayment(action));
        }
        if action == BANISH_RESOURCE_COST
            && let Some((_, object, destination)) = self.banish
            && choices == [object]
        {
            return context.move_to_end(object, destination).map(|_| ());
        }
        if choices != [self.source] {
            return Err(PlayError::UnsupportedPayment(action));
        }
        match action {
            LEGEND_RESOURCE_ACTION => context.set_orientation(self.source, EXHAUSTED),
            CONSUME_RESOURCE_SOURCE if self.consume.is_some() => context.retire_entity(self.source),
            _ => Err(PlayError::UnsupportedPayment(action)),
        }
    }
}
