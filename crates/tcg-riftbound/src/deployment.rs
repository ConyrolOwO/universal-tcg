//! Default Unit and Gear deployment from the archived Constructed rules.

use std::{fmt, num::NonZeroU16};

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState, ZoneId,
    play::{
        self, CostBundle, Delivery, PaidPlay, Payment, PaymentContext, PaymentReceipt, PlayError,
        PlayGrant, PlayPolicy, PlayRequest, ResourceId, ResourcePools,
    },
};
use tcg_ir::{
    RuleProgram,
    eval::{EvalContext, ExprHost},
    play_spec::{
        CostOverrideRef, GrantDurationRef, PaymentRef, PlaySpecError, PlaySpecRef, TimingRef,
        completed_play::{CompletedPlay, CompletedPlayKind, ReceiptPlacement},
        read_play_spec,
    },
    vm::{Bindings, Orientation, PrintedCardFilter, TargetBindings, VmError},
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use crate::{
    has_type, pack_symbol,
    priority::{ChainId, Priority, PriorityError, Timing, Window},
    resources::{BoxCost, PowerRequirement, ResourceError, RuneDomain, RuneRules, printed_box},
    setup::{READY, SeatZone, Zones},
    turn::EXHAUSTED,
};

#[cfg(test)]
#[path = "deployment/tests.rs"]
mod tests;

/// Live rules state used for the default route and continuous play modifiers.
pub trait DeploymentState {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's;

    fn battlefield_controller(&self, world: &WorldState, zone: ZoneId) -> Option<SeatId>;

    /// Apply continuous adjustments to the combined price of the selected play.
    fn adjust_printed_box(
        &self,
        _world: &WorldState,
        _choice: DeploymentChoice,
        _cost: &mut BoxCost,
    ) {
    }

    fn entry_orientation(
        &self,
        _world: &WorldState,
        _item: &AnnouncedDeployment,
        orientation: u8,
    ) -> u8 {
        orientation
    }
}

pub struct DeploymentContext<'a, B> {
    pub world: &'a mut WorldState,
    pub pools: &'a mut ResourcePools,
    pub runes: &'a RuneRules,
    pub board: &'a B,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeploymentKind {
    Unit,
    Gear,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeploymentChoice {
    pub actor: SeatId,
    pub source: EntityRef,
    pub destination: ZoneId,
    pub accelerate: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeploymentOption {
    pub choice: DeploymentChoice,
    pub kind: DeploymentKind,
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnnouncedDeployment {
    pub paid: PaidPlay,
    pub definition: CardDefId,
    pub kind: DeploymentKind,
    pub destination: ZoneId,
    pub placement: ReceiptPlacement,
    orientation: u8,
}

impl AnnouncedDeployment {
    /// The ordinary card play is recorded after payment and ahead of entry.
    pub fn completed_play(&self, ordinal: NonZeroU16) -> CompletedPlay<'_> {
        CompletedPlay {
            actor: self.paid.actor,
            object: self.paid.source,
            definition: self.definition,
            kind: CompletedPlayKind::Card {
                ordinal,
                payment: &self.paid.receipt,
            },
        }
    }
}

/// Exact entry transition for the host's placement and trigger hooks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EnteredDeployment {
    pub object: EntityRef,
    pub actor: SeatId,
    pub definition: CardDefId,
    pub kind: DeploymentKind,
    pub from: ZoneId,
    pub destination: ZoneId,
    pub orientation: u8,
}

#[derive(Debug)]
pub enum DeploymentError {
    MissingSymbol(&'static str),
    Unsupported(CardDefId),
    InvalidSource,
    InvalidDestination,
    UnavailableAccelerate,
    Unaffordable,
    Spec(PlaySpecError),
    Priority(PriorityError),
    Resource(ResourceError),
    Payment(PlayError),
    World(WorldError),
    Vm(VmError),
}

impl fmt::Display for DeploymentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound deployment symbol {name}"),
            Self::Unsupported(card) => write!(
                f,
                "card {} needs a different archived deployment path",
                card.0
            ),
            Self::InvalidSource => f.write_str("deployment source is outside its eligible zone"),
            Self::InvalidDestination => f.write_str("illegal deployment destination"),
            Self::UnavailableAccelerate => {
                f.write_str("the archived Accelerate route is unavailable")
            }
            Self::Unaffordable => f.write_str("insufficient resources for deployment"),
            Self::Spec(error) => error.fmt(f),
            Self::Priority(error) => error.fmt(f),
            Self::Resource(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
            Self::World(error) => error.fmt(f),
            Self::Vm(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for DeploymentError {}

impl From<PlaySpecError> for DeploymentError {
    fn from(error: PlaySpecError) -> Self {
        Self::Spec(error)
    }
}
impl From<PriorityError> for DeploymentError {
    fn from(error: PriorityError) -> Self {
        Self::Priority(error)
    }
}
impl From<ResourceError> for DeploymentError {
    fn from(error: ResourceError) -> Self {
        Self::Resource(error)
    }
}
impl From<PlayError> for DeploymentError {
    fn from(error: PlayError) -> Self {
        Self::Payment(error)
    }
}
impl From<WorldError> for DeploymentError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}
impl From<VmError> for DeploymentError {
    fn from(error: VmError) -> Self {
        Self::Vm(error)
    }
}

pub struct Deployments<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    unit_type: u32,
    printed_types: PrintedCardFilter,
    main_timing: u16,
    deploy_keyword: u8,
}

impl<'p> Deployments<'p> {
    pub fn from_pack(pack: &'p ArchivedGamePack, zones: Zones) -> Result<Self, DeploymentError> {
        let symbol =
            |kind, name| pack_symbol(pack, kind, name).ok_or(DeploymentError::MissingSymbol(name));
        let unit_type = symbol("card_type", "unit")?;
        Ok(Self {
            pack,
            zones,
            unit_type,
            printed_types: PrintedCardFilter {
                card_types: vec![unit_type, symbol("card_type", "gear")?],
                exclude_tokens: true,
                stat_bounds: Vec::new(),
            },
            main_timing: u16::try_from(symbol("timing", "own_main_priority")?)
                .map_err(|_| DeploymentError::MissingSymbol("own_main_priority"))?,
            deploy_keyword: u8::try_from(symbol("keyword", "Deploy")?)
                .map_err(|_| DeploymentError::MissingSymbol("Deploy"))?,
        })
    }

    pub fn options<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        actor: SeatId,
    ) -> Vec<DeploymentOption> {
        if priority.window() != Window::Main(actor) {
            return Vec::new();
        }
        let Some(base) = self.zones.owned(actor, SeatZone::Base) else {
            return Vec::new();
        };
        let destinations = std::iter::once(base)
            .chain(self.zones.fields.into_iter().filter(|&field| {
                context.board.battlefield_controller(context.world, field) == Some(actor)
            }))
            .collect::<Vec<_>>();
        let mut units = Vec::new();
        let mut gear = Vec::new();
        // V136 presents the non-accelerated destinations before the accelerated ones.
        for origin in [SeatZone::Hand, SeatZone::Champion] {
            let Some(cards) = self
                .zones
                .owned(actor, origin)
                .and_then(|zone| context.world.members(zone))
            else {
                continue;
            };
            for &entity in cards {
                let Some(source) = context.world.bind_entity(entity) else {
                    continue;
                };
                for accelerate in [false, true] {
                    for &destination in &destinations {
                        let choice = DeploymentChoice {
                            actor,
                            source,
                            destination,
                            accelerate,
                        };
                        if let Ok(plan) = self.prepare(context, priority, choice) {
                            let list = match plan.kind {
                                DeploymentKind::Unit => &mut units,
                                DeploymentKind::Gear => &mut gear,
                            };
                            list.push(DeploymentOption {
                                choice,
                                kind: plan.kind,
                                energy: plan.energy,
                                power: plan.power,
                            });
                        }
                    }
                }
            }
        }
        units.extend(gear);
        units
    }

    pub fn quote<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
    ) -> Result<PaymentReceipt, DeploymentError> {
        let plan = self.prepare(context, priority, choice)?;
        let payment = DeploymentPayment {
            runes: context.runes,
            timing: self.main_timing,
        };
        Ok(play::quote_play(
            context.world,
            context.pools,
            &payment,
            &plan.request,
        )?)
    }

    pub fn announce<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        choice: DeploymentChoice,
    ) -> Result<ChainId, DeploymentError> {
        let plan = self.prepare(context, priority, choice)?;
        let payment = DeploymentPayment {
            runes: context.runes,
            timing: self.main_timing,
        };
        let paid = play::play(context.world, context.pools, &payment, &plan.request)?;
        let item = AnnouncedDeployment {
            paid,
            definition: plan.definition,
            kind: plan.kind,
            destination: choice.destination,
            placement: ReceiptPlacement {
                origin: plan.origin,
                turn_player: priority.active(),
            },
            orientation: plan.orientation,
        };
        // Preparation checked the exact window, actor and remaining Chain ID.
        Ok(priority.announce_immediate(choice.actor, Timing::Main, item.into())?)
    }

    pub fn finish_entry<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        id: ChainId,
        item: &AnnouncedDeployment,
    ) -> Result<EnteredDeployment, DeploymentError> {
        if priority.window() != Window::Resolving(id) {
            return Err(DeploymentError::Priority(PriorityError::WrongWindow(
                priority.window(),
            )));
        }
        let world = &mut *context.world;
        let actor = item.paid.actor;
        let source = item.paid.source;
        let chain = self
            .zones
            .owned(actor, SeatZone::Chain)
            .ok_or(DeploymentError::InvalidSource)?;
        let origin = world
            .locate(source.entity)
            .ok_or(DeploymentError::InvalidSource)?;
        let entity = world
            .resolve_entity(source)
            .ok_or(DeploymentError::InvalidSource)?;
        if origin.zone != chain
            || entity.controller != actor
            || entity.definition != item.definition
        {
            return Err(DeploymentError::InvalidSource);
        }
        let orientation = context
            .board
            .entry_orientation(world, item, item.orientation);
        let destination = item.destination;
        let members = world
            .members(destination)
            .ok_or(DeploymentError::InvalidDestination)?;
        let to = Location {
            zone: destination,
            slot: members.len() as u16,
        };
        let savepoint = world.begin()?;
        let result = world
            .set_orientation(source.entity, orientation)
            .and_then(|()| world.move_entity(source.entity, to, IncarnationChange::Advance));
        if let Err(error) = result {
            world.rollback(savepoint)?;
            return Err(error.into());
        }
        world.commit(savepoint)?;
        let object = world
            .bind_entity(source.entity)
            .expect("deployment retained its physical object");
        Ok(EnteredDeployment {
            object,
            actor,
            definition: item.definition,
            kind: item.kind,
            from: chain,
            destination,
            orientation,
        })
    }

    fn prepare<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
    ) -> Result<DeploymentPlan, DeploymentError> {
        let DeploymentChoice {
            actor,
            source,
            destination,
            accelerate,
        } = choice;
        priority.check_announcement(actor, Timing::Main)?;
        let world = &*context.world;
        let entity = world
            .resolve_entity(source)
            .ok_or(DeploymentError::InvalidSource)?;
        let origin = world
            .locate(source.entity)
            .ok_or(DeploymentError::InvalidSource)?
            .zone;
        let origin_kind = world
            .zone(origin)
            .ok_or(DeploymentError::InvalidSource)?
            .kind;
        let id = entity.definition;
        let archived = self
            .pack
            .cards
            .get(id.0 as usize)
            .ok_or(DeploymentError::Unsupported(id))?;
        if !self.printed_types.matches(self.pack, id)? {
            return Err(DeploymentError::Unsupported(id));
        }
        let kind = if has_type(archived, self.unit_type) {
            DeploymentKind::Unit
        } else {
            DeploymentKind::Gear
        };
        if entity.owner != actor
            || entity.controller != actor
            || (Some(origin) != self.zones.owned(actor, SeatZone::Hand)
                && !(kind == DeploymentKind::Unit
                    && Some(origin) == self.zones.owned(actor, SeatZone::Champion)))
        {
            return Err(DeploymentError::InvalidSource);
        }
        let deploy = archived
            .keyword_mask
            .get(usize::from(self.deploy_keyword / 64))
            .is_some_and(|mask| mask.to_native() & (1 << (self.deploy_keyword % 64)) != 0);
        if kind == DeploymentKind::Gear && deploy {
            return Err(DeploymentError::Unsupported(id));
        }
        if Some(destination) != self.zones.owned(actor, SeatZone::Base)
            && !(kind == DeploymentKind::Unit
                && self.zones.fields.contains(&destination)
                && context.board.battlefield_controller(world, destination) == Some(actor))
        {
            return Err(DeploymentError::InvalidDestination);
        }

        let spec = read_play_spec(self.pack, id)?;
        let can_inherit_default = self.check_slots(
            id,
            archived.slots.start.to_native(),
            archived.slots.len.to_native(),
        )?;
        let mut orientation = match kind {
            DeploymentKind::Unit => EXHAUSTED,
            DeploymentKind::Gear => READY,
        };
        let mut cost = printed_box(self.pack, id)?;
        let mut acceleration = None;
        if let Some(spec) = &spec {
            let host = context.board.expressions(world);
            let bindings = Bindings::new();
            let targets = TargetBindings::new();
            let eval = EvalContext {
                program: spec.program(),
                pack: self.pack,
                host: &host,
                registers: &bindings,
                inputs: &bindings,
                targets: &targets,
                actor,
                source,
            };
            validate_default(spec, origin_kind, &eval)?;
            if let Some(mask) = spec.entry_orientation {
                orientation = orientation_code(mask, id)?;
            }
            if accelerate {
                if kind != DeploymentKind::Unit {
                    return Err(DeploymentError::UnavailableAccelerate);
                }
                let (entry_orientation, fee) = accelerate_cost(spec, &eval, context.runes)?;
                orientation = entry_orientation;
                fee.add_to(&mut cost)?;
                acceleration = Some(fee);
            }
        } else if !can_inherit_default {
            return Err(DeploymentError::Unsupported(id));
        } else if accelerate {
            return Err(DeploymentError::UnavailableAccelerate);
        }
        context.board.adjust_printed_box(world, choice, &mut cost);
        let mut costs = context
            .runes
            .quote_box(world, context.pools, actor, &cost)
            .ok_or(DeploymentError::Unaffordable)?;
        if let Some(mut fee) = acceleration {
            fee.cap_at_payment(&cost)?;
            fee.mark_payment(&mut costs, context.runes.energy())?;
        }
        let chain = self
            .zones
            .owned(actor, SeatZone::Chain)
            .ok_or(DeploymentError::InvalidSource)?;
        let power = match cost.power {
            PowerRequirement::OneOf { amount, .. } => amount,
            PowerRequirement::None => 0,
        };
        Ok(DeploymentPlan {
            request: PlayRequest {
                actor,
                source,
                grant: PlayGrant {
                    origin_kinds: vec![origin_kind],
                    timing: self.main_timing,
                    delivery: Delivery::Queued { zone: chain },
                },
                modes: Vec::new(),
                targets: Vec::new(),
                costs,
            },
            origin,
            kind,
            definition: id,
            orientation,
            energy: cost.energy,
            power,
        })
    }

    /// Reject unimplemented or executable resolution bodies. Ambient abilities
    /// are installed or captured by the host's existing entry and trigger hooks.
    fn check_slots(&self, card: CardDefId, start: u32, len: u32) -> Result<bool, DeploymentError> {
        let unsupported = || DeploymentError::Unsupported(card);
        let end = start
            .checked_add(len)
            .filter(|end| *end as usize <= self.pack.bytecode.slots.len())
            .ok_or_else(unsupported)?;
        let mut can_inherit_default = false;
        for index in start..end {
            let slot = &self.pack.bytecode.slots[index as usize];
            match slot.status {
                ArchivedSlotStatus::BaseRules => can_inherit_default = true,
                ArchivedSlotStatus::Unimplemented => return Err(unsupported()),
                ArchivedSlotStatus::Executable if matches!(slot.kind, ArchivedSlotKind::Effect) => {
                    let program = RuleProgram::new(self.pack, index).map_err(|_| unsupported())?;
                    let tag = program.root().ok_or_else(unsupported)?.tag.to_native();
                    if ![symbol_tag("activated"), symbol_tag("triggered")].contains(&tag) {
                        return Err(unsupported());
                    }
                    can_inherit_default = true;
                }
                ArchivedSlotStatus::Executable
                    if matches!(
                        slot.kind,
                        ArchivedSlotKind::StaticAbility | ArchivedSlotKind::Replacement
                    ) =>
                {
                    can_inherit_default = true;
                }
                ArchivedSlotStatus::Executable => (),
            }
        }
        Ok(can_inherit_default)
    }
}

struct DeploymentPlan {
    request: PlayRequest,
    origin: ZoneId,
    kind: DeploymentKind,
    definition: CardDefId,
    orientation: u8,
    energy: u32,
    power: u32,
}

fn validate_default(
    spec: &PlaySpecRef<'_>,
    origin: u8,
    eval: &EvalContext<'_, '_, impl ExprHost>,
) -> Result<(), DeploymentError> {
    let unsupported = || DeploymentError::Unsupported(spec.card);
    let grant = spec.default.as_ref().ok_or_else(unsupported)?;
    if spec.additional_cost.is_some()
        || !spec.targets.is_empty()
        || spec.modes.is_some()
        || spec.chain_target.is_some()
        || spec.ordered_pair.is_some()
        || spec.declared_zone.is_some()
        || grant.target_filter.is_some()
        || grant.exit_replacement.is_some()
        || !matches!(grant.cost_override, CostOverrideRef::Base)
        || !matches!(grant.duration, GrantDurationRef::Static)
        || !(matches!(grant.timing, TimingRef::Inherit)
            || matches!(grant.timing, TimingRef::Named(symbol) if symbol.name == "own_main_priority"))
    {
        return Err(unsupported());
    }
    if !grant
        .origin_zones
        .iter()
        .any(|zone| zone.id == u32::from(origin))
    {
        return Err(DeploymentError::InvalidSource);
    }
    if let Some(condition) = grant.condition
        && !eval.bool(condition.index).map_err(VmError::from)?
    {
        return Err(DeploymentError::InvalidSource);
    }
    Ok(())
}

fn orientation_code(orientation: Orientation, card: CardDefId) -> Result<u8, DeploymentError> {
    match orientation {
        Orientation::Ready => Ok(READY),
        Orientation::Exhausted => Ok(EXHAUSTED),
        _ => Err(DeploymentError::Unsupported(card)),
    }
}

struct Acceleration {
    id: u32,
    energy: u32,
    power: Option<(RuneDomain, u32)>,
}

fn accelerate_cost(
    spec: &PlaySpecRef<'_>,
    eval: &EvalContext<'_, '_, impl ExprHost>,
    runes: &RuneRules,
) -> Result<(u8, Acceleration), DeploymentError> {
    let unavailable = || DeploymentError::UnavailableAccelerate;
    let entry = spec.entry_after_cost.ok_or_else(unavailable)?;
    let price = spec
        .repeat_costs
        .iter()
        .find(|repeat| repeat.id.value == "accelerate" && repeat.id == entry.cost)
        .ok_or_else(unavailable)?;
    if price.max_repetitions != 1
        || price.extra_mode_selections != 0
        || price.extra_resolutions != 0
    {
        return Err(unavailable());
    }
    if let Some(condition) = price.condition
        && !eval.bool(condition.index).map_err(VmError::from)?
    {
        return Err(unavailable());
    }
    let mut fee = Acceleration {
        id: price.id.index,
        energy: 0,
        power: None,
    };
    for payment in price.cost.stages.iter().flat_map(|stage| &stage.payments) {
        let PaymentRef::Resource {
            payer,
            resource,
            amount,
        } = payment
        else {
            return Err(unavailable());
        };
        if let Some(payer) = payer
            && eval.player(payer.index).map_err(VmError::from)? != eval.actor
        {
            return Err(unavailable());
        }
        let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
            .map_err(|_| unavailable())?;
        if resource.id == u32::from(runes.energy().0) {
            fee.energy = fee.energy.checked_add(amount).ok_or_else(unavailable)?;
        } else {
            let domain = RuneDomain::ALL
                .into_iter()
                .find(|&domain| resource.id == u32::from(runes.power(domain).0))
                .ok_or_else(unavailable)?;
            let prior = match fee.power {
                Some((known, _)) if known != domain => return Err(unavailable()),
                Some((_, prior)) => prior,
                None => 0,
            };
            fee.power = Some((domain, prior.checked_add(amount).ok_or_else(unavailable)?));
        }
    }
    Ok((orientation_code(entry.orientation, spec.card)?, fee))
}

impl Acceleration {
    fn add_to(&self, cost: &mut BoxCost) -> Result<(), DeploymentError> {
        let unavailable = || DeploymentError::UnavailableAccelerate;
        cost.energy = cost
            .energy
            .checked_add(self.energy)
            .ok_or_else(unavailable)?;
        if let Some((domain, extra)) = self.power {
            match &mut cost.power {
                PowerRequirement::None => {
                    cost.power = PowerRequirement::OneOf {
                        amount: extra,
                        domains: vec![domain],
                    }
                }
                PowerRequirement::OneOf { amount, domains } if domains.as_slice() == [domain] => {
                    *amount = amount.checked_add(extra).ok_or_else(unavailable)?;
                }
                _ => return Err(unavailable()),
            }
        }
        Ok(())
    }

    fn cap_at_payment(&mut self, cost: &BoxCost) -> Result<(), DeploymentError> {
        self.energy = self.energy.min(cost.energy);
        if let Some((domain, taken)) = &mut self.power {
            match &cost.power {
                PowerRequirement::None => *taken = 0,
                PowerRequirement::OneOf { amount, domains } if domains.as_slice() == [*domain] => {
                    *taken = (*taken).min(*amount)
                }
                _ => return Err(DeploymentError::UnavailableAccelerate),
            }
        }
        Ok(())
    }

    fn mark_payment(
        self,
        bundle: &mut CostBundle,
        resource_energy: ResourceId,
    ) -> Result<(), DeploymentError> {
        let Some(stage) = bundle.stages.last_mut() else {
            return Err(DeploymentError::UnavailableAccelerate);
        };
        let mut energy = self.energy;
        let mut power = self.power.map_or(0, |(_, amount)| amount);
        let mut component = Vec::new();
        for payment in stage.iter_mut().rev() {
            let Payment::Spend {
                payer,
                resource,
                amount,
            } = payment
            else {
                continue;
            };
            let remaining = if *resource == resource_energy {
                &mut energy
            } else {
                &mut power
            };
            let optional = (*remaining).min(*amount);
            if optional > 0 {
                component.push(Payment::Spend {
                    payer: *payer,
                    resource: *resource,
                    amount: optional,
                });
                *remaining -= optional;
                *amount -= optional;
            }
        }
        if energy != 0 || power != 0 {
            return Err(DeploymentError::UnavailableAccelerate);
        }
        stage.retain(|payment| !matches!(payment, Payment::Spend { amount: 0, .. }));
        component.reverse();
        stage.push(Payment::Component {
            id: self.id,
            bundle: CostBundle {
                stages: vec![component],
            },
        });
        Ok(())
    }
}

struct DeploymentPayment<'a> {
    runes: &'a RuneRules,
    timing: u16,
}

impl PlayPolicy for DeploymentPayment<'_> {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, timing: u16) -> bool {
        timing == self.timing
    }
    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }
    fn matches_target(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: EntityRef,
    ) -> bool {
        false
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
}
