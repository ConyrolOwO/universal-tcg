//! 按宣告、分段付费、入链或即时启动顺序推进；试算和实付共享路径。

use std::{collections::HashSet, fmt};

use crate::{
    EntityRef, IncarnationChange, KeywordBitset, Location, Savepoint, SeatId, WorldError,
    WorldState, ZONE_CAPACITY, ZoneId,
    random::{RngError, RngSource, shuffle},
};

const RESOURCE_CAPACITY: usize = 64;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct ResourceId(pub u8);

/// 费用系统的整数资源余额。单次打出只记录实际修改的余额。
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ResourcePools {
    amounts: [[u32; RESOURCE_CAPACITY]; SeatId::MAX_SEATS as usize],
    spent: Vec<(SeatId, ResourceId, u32)>,
}

impl Default for ResourcePools {
    fn default() -> Self {
        Self {
            amounts: [[0; RESOURCE_CAPACITY]; SeatId::MAX_SEATS as usize],
            spent: Vec::new(),
        }
    }
}

impl ResourcePools {
    #[inline]
    pub fn has_spent(&self) -> bool {
        !self.spent.is_empty()
    }

    /// Debits committed since the host's last accounting boundary. Credits,
    /// direct balance changes and rolled-back quotes do not count.
    #[inline]
    pub fn spent_since_reset(&self, seat: SeatId, resource: ResourceId) -> u32 {
        self.spent
            .iter()
            .find(|&&(payer, id, _)| (payer, id) == (seat, resource))
            .map_or(0, |&(_, _, n)| n)
    }

    pub fn reset_spending(&mut self) {
        self.spent.clear();
    }

    fn record_debit(&mut self, seat: SeatId, resource: ResourceId, amount: u32) {
        if let Some((_, _, n)) = self
            .spent
            .iter_mut()
            .find(|(payer, id, _)| (*payer, *id) == (seat, resource))
        {
            *n = n.saturating_add(amount);
        } else {
            self.spent.push((seat, resource, amount));
        }
    }

    #[inline]
    pub fn amount(&self, seat: SeatId, resource: ResourceId) -> Option<u32> {
        self.amounts[usize::from(seat.index())]
            .get(usize::from(resource.0))
            .copied()
    }

    /// 初始化余额或在费用事务之外由上层规则更新资源。
    #[inline]
    pub fn set(
        &mut self,
        seat: SeatId,
        resource: ResourceId,
        amount: u32,
    ) -> Result<(), PlayError> {
        let value = self.amounts[usize::from(seat.index())]
            .get_mut(usize::from(resource.0))
            .ok_or(PlayError::UnknownResource(resource))?;
        *value = amount;
        Ok(())
    }
}

/// 同一目标定义供宣告过滤、费用选择和结算重验使用。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetSpec {
    pub count: [u16; 2],
    pub filter: u32,
    pub group_constraint: Option<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TargetSelection {
    pub spec: TargetSpec,
    pub objects: Vec<EntityRef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Payment {
    Spend {
        payer: SeatId,
        resource: ResourceId,
        amount: u32,
    },
    Credit {
        seat: SeatId,
        resource: ResourceId,
        amount: u32,
    },
    Objects {
        action: u16,
        selection: TargetSelection,
    },
    Produce {
        ability: u16,
        source: EntityRef,
    },
    /// Record a named component only when its complete payment plan succeeds.
    /// Rules may quote base and optional payments together inside this bundle.
    Component {
        id: u32,
        bundle: CostBundle,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CostBundle {
    pub stages: Vec<Vec<Payment>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Delivery {
    Immediate {
        zone: Option<ZoneId>,
    },
    Queued {
        zone: ZoneId,
    },
    /// Assumes a deferred item that references the source without moving it.
    DeferredInPlace,
    /// Resolves immediately with the original source reference, even if the cost consumed it.
    ImmediateFromLastKnown,
    /// Queues a resolution that retains the original source reference after a consuming cost.
    DeferredFromLastKnown,
}

impl Delivery {
    fn zone(self) -> Option<ZoneId> {
        match self {
            Self::Immediate { zone } => zone,
            Self::Queued { zone } => Some(zone),
            Self::DeferredInPlace | Self::ImmediateFromLastKnown | Self::DeferredFromLastKnown => {
                None
            }
        }
    }

    fn requires_live_source(self) -> bool {
        !matches!(
            self,
            Self::ImmediateFromLastKnown | Self::DeferredFromLastKnown
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlayGrant {
    /// 游戏字典中的可用来源区域类型。
    pub origin_kinds: Vec<u8>,
    pub timing: u16,
    pub delivery: Delivery,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlayRequest {
    pub actor: SeatId,
    pub source: EntityRef,
    pub grant: PlayGrant,
    pub modes: Vec<u16>,
    pub targets: Vec<TargetSelection>,
    pub costs: CostBundle,
}

/// An already captured trigger's announced targets and selected payment plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerPaymentRequest<'a> {
    pub actor: SeatId,
    /// The captured origin may have left play before the trigger is announced.
    pub source: EntityRef,
    pub targets: &'a [TargetSelection],
    pub costs: &'a CostBundle,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PaidPlay {
    pub actor: SeatId,
    pub source: EntityRef,
    pub modes: Vec<u16>,
    pub targets: Vec<TargetSelection>,
    pub delivery: Delivery,
    pub receipt: PaymentReceipt,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PaymentFact {
    Spent {
        payer: SeatId,
        resource: ResourceId,
        amount: u32,
    },
    Produced {
        seat: SeatId,
        resource: ResourceId,
        amount: u32,
    },
    Objects {
        action: u16,
        selected: Vec<EntityRef>,
    },
    Activated {
        ability: u16,
        source: EntityRef,
    },
    Component {
        id: u32,
        receipt: PaymentReceipt,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PaymentReceipt {
    pub stages: Vec<Vec<PaymentFact>>,
}

impl PaymentReceipt {
    pub fn paid_component(&self, id: u32) -> bool {
        self.stages
            .iter()
            .flatten()
            .any(|fact| matches!(fact, PaymentFact::Component { id: paid, .. } if *paid == id))
    }

    pub fn component_count(&self, id: u32) -> usize {
        self.stages
            .iter()
            .flatten()
            .filter(|fact| matches!(fact, PaymentFact::Component { id: paid, .. } if *paid == id))
            .count()
    }

    /// Count resources actually spent by the specified seat across the complete transaction.
    pub fn spent_amount(&self, payer: SeatId, resource: ResourceId) -> u32 {
        self.stages
            .iter()
            .flatten()
            .map(|fact| match fact {
                PaymentFact::Spent {
                    payer: seat,
                    resource: spent,
                    amount,
                } if *seat == payer && *spent == resource => *amount,
                PaymentFact::Component { receipt, .. } => receipt.spent_amount(payer, resource),
                _ => 0,
            })
            .fold(0, u32::saturating_add)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PlayError {
    State(WorldError),
    Random(RngError),
    MissingPaymentRandomness,
    OpenSavepoint,
    Timing,
    InvalidMode,
    Origin,
    StaleEntity(EntityRef),
    TargetCount {
        selected: usize,
        expected: [u16; 2],
    },
    DuplicateTarget(EntityRef),
    IllegalTarget(EntityRef),
    GroupConstraint(u32),
    UnknownResource(ResourceId),
    InsufficientResource {
        payer: SeatId,
        resource: ResourceId,
        required: u32,
        available: u32,
    },
    ResourceOverflow {
        seat: SeatId,
        resource: ResourceId,
    },
    UnsupportedPayment(u16),
    NestedComponent(u32),
}

impl From<WorldError> for PlayError {
    fn from(error: WorldError) -> Self {
        Self::State(error)
    }
}

impl From<RngError> for PlayError {
    fn from(error: RngError) -> Self {
        Self::Random(error)
    }
}

impl fmt::Display for PlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => error.fmt(f),
            Self::Random(error) => error.fmt(f),
            Self::MissingPaymentRandomness => f.write_str("payment needs a random source"),
            Self::OpenSavepoint => {
                f.write_str("cannot commit resource balances inside a world-only savepoint")
            }
            Self::Timing => f.write_str("play timing is unavailable"),
            Self::InvalidMode => f.write_str("invalid selection of play modes"),
            Self::Origin => f.write_str("source is outside this play grant's allowed zones"),
            Self::StaleEntity(reference) => write!(f, "stale play or payment source {reference:?}"),
            Self::TargetCount { selected, expected } => {
                write!(f, "{selected} targets outside range {expected:?}")
            }
            Self::DuplicateTarget(target) => write!(f, "duplicate selected target {target:?}"),
            Self::IllegalTarget(target) => write!(f, "selected target does not match {target:?}"),
            Self::GroupConstraint(group) => write!(f, "selection fails constraint {group}"),
            Self::UnknownResource(resource) => write!(f, "unknown resource {}", resource.0),
            Self::InsufficientResource {
                payer,
                resource,
                required,
                available,
            } => write!(
                f,
                "seat {} cannot spend {required} of resource {} with {available} available",
                payer.index(),
                resource.0
            ),
            Self::ResourceOverflow { seat, resource } => write!(
                f,
                "resource {} overflow for seat {}",
                resource.0,
                seat.index()
            ),
            Self::UnsupportedPayment(action) => write!(f, "unsupported payment action {action}"),
            Self::NestedComponent(id) => write!(
                f,
                "payment component {id} must belong to the top-level plan"
            ),
        }
    }
}

impl std::error::Error for PlayError {}

/// 游戏通过同一接口提供时机、过滤器和特定费用动作。
/// 回调仅通过 `PaymentContext` 写入试算可撤销的状态。
pub trait PlayPolicy {
    fn timing_allows(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        timing: u16,
    ) -> bool;
    fn modes_allow(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        modes: &[u16],
    ) -> bool;
    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool;
    fn matches_resolution_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        self.matches_target(world, actor, source, filter, target)
    }
    fn matches_group(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        constraint: u32,
        targets: &[EntityRef],
    ) -> bool;

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        let _ = (context, actor, choices);
        Err(PlayError::UnsupportedPayment(action))
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        let _ = (context, actor, source);
        Err(PlayError::UnsupportedPayment(ability))
    }
}

/// 原地执行费用和入链探测，从返回值中仅保留已支付费用的报价凭据。
pub fn quote_play(
    world: &mut WorldState,
    pools: &mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
) -> Result<PaymentReceipt, PlayError> {
    quote_play_transaction(world, pools, policy, request, None)
}

/// Run the same payment as a commit on a copy of the random cursor or state.
pub fn quote_play_with_rng(
    world: &mut WorldState,
    pools: &mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
    rng: &(impl RngSource + Clone),
) -> Result<PaymentReceipt, PlayError> {
    let mut trial_rng = rng.clone();
    quote_play_transaction(world, pools, policy, request, Some(&mut trial_rng))
}

fn quote_play_transaction<'a>(
    world: &'a mut WorldState,
    pools: &'a mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
    rng: Option<&'a mut dyn RngSource>,
) -> Result<PaymentReceipt, PlayError> {
    let mut trial = PaymentContext::new(world, pools, rng)?;
    let result = attempt(&mut trial, policy, request).map(|paid| paid.receipt);
    trial.rollback()?;
    result
}

/// 仅在费用有序支付且入链成功后提交当前打出。
pub fn play(
    world: &mut WorldState,
    pools: &mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
) -> Result<PaidPlay, PlayError> {
    play_transaction(world, pools, policy, request, None)
}

/// Commit the copied random state only after payments and delivery succeed.
pub fn play_with_rng(
    world: &mut WorldState,
    pools: &mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
    rng: &mut (impl RngSource + Clone),
) -> Result<PaidPlay, PlayError> {
    let mut transaction_rng = rng.clone();
    let paid = play_transaction(world, pools, policy, request, Some(&mut transaction_rng))?;
    *rng = transaction_rng;
    Ok(paid)
}

fn play_transaction<'a>(
    world: &'a mut WorldState,
    pools: &'a mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
    rng: Option<&'a mut dyn RngSource>,
) -> Result<PaidPlay, PlayError> {
    if world.has_savepoint() {
        return Err(PlayError::OpenSavepoint);
    }
    let mut transaction = PaymentContext::new(world, pools, rng)?;
    let paid = attempt(&mut transaction, policy, request)?;
    transaction.commit()?;
    Ok(paid)
}

/// Validate the announced targets and run the payment, rolling back world and balances.
pub fn quote_trigger_payment(
    world: &mut WorldState,
    pools: &mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &TriggerPaymentRequest<'_>,
) -> Result<PaymentReceipt, PlayError> {
    let mut trial = PaymentContext::new(world, pools, None)?;
    let result = attempt_trigger_payment(&mut trial, policy, request);
    trial.rollback()?;
    result
}

/// Commit selected trigger fees after target validation. The caller handles timing and delivery.
pub fn pay_trigger_payment(
    world: &mut WorldState,
    pools: &mut ResourcePools,
    policy: &impl PlayPolicy,
    request: &TriggerPaymentRequest<'_>,
) -> Result<PaymentReceipt, PlayError> {
    if world.has_savepoint() {
        return Err(PlayError::OpenSavepoint);
    }
    let mut transaction = PaymentContext::new(world, pools, None)?;
    let receipt = attempt_trigger_payment(&mut transaction, policy, request)?;
    transaction.commit()?;
    Ok(receipt)
}

/// Stage a trigger payment inside an existing world transaction. The caller
/// installs the returned pools only after the outer world transaction commits.
pub fn stage_trigger_payment(
    world: &mut WorldState,
    pools: &ResourcePools,
    policy: &impl PlayPolicy,
    request: &TriggerPaymentRequest<'_>,
) -> Result<ResourcePools, PlayError> {
    let mut staged_pools = pools.clone();
    let mut transaction = PaymentContext::new(world, &mut staged_pools, None)?;
    attempt_trigger_payment(&mut transaction, policy, request)?;
    transaction.commit()?;
    drop(transaction);
    Ok(staged_pools)
}

fn attempt_trigger_payment(
    context: &mut PaymentContext<'_>,
    policy: &impl PlayPolicy,
    request: &TriggerPaymentRequest<'_>,
) -> Result<PaymentReceipt, PlayError> {
    context.check_seat(request.actor)?;
    pay_selected_costs(
        context,
        policy,
        request.actor,
        request.source,
        request.targets,
        request.costs,
    )
}

fn attempt(
    context: &mut PaymentContext<'_>,
    policy: &impl PlayPolicy,
    request: &PlayRequest,
) -> Result<PaidPlay, PlayError> {
    context.check_seat(request.actor)?;
    require_live(context.world, request.source)?;
    let origin = context
        .world
        .locate(request.source.entity)
        .ok_or(PlayError::Origin)?;
    let kind = context
        .world
        .zone(origin.zone)
        .ok_or(PlayError::Origin)?
        .kind;
    if !request.grant.origin_kinds.contains(&kind) {
        return Err(PlayError::Origin);
    }
    if !policy.timing_allows(
        context.world,
        request.actor,
        request.source,
        request.grant.timing,
    ) {
        return Err(PlayError::Timing);
    }
    if !policy.modes_allow(context.world, request.actor, request.source, &request.modes) {
        return Err(PlayError::InvalidMode);
    }
    let receipt = pay_selected_costs(
        context,
        policy,
        request.actor,
        request.source,
        &request.targets,
        &request.costs,
    )?;
    let delivery = request.grant.delivery;
    if delivery.requires_live_source() {
        require_live(context.world, request.source)?;
    }
    let source = match delivery.zone() {
        Some(zone) => context.move_to_end(request.source, zone)?,
        None => request.source,
    };
    Ok(PaidPlay {
        actor: request.actor,
        source,
        modes: request.modes.clone(),
        targets: request.targets.clone(),
        delivery,
        receipt,
    })
}

fn pay_selected_costs(
    context: &mut PaymentContext<'_>,
    policy: &impl PlayPolicy,
    actor: SeatId,
    source: EntityRef,
    targets: &[TargetSelection],
    costs: &CostBundle,
) -> Result<PaymentReceipt, PlayError> {
    for selection in targets {
        validate_selection(context.world, policy, actor, source, selection)?;
    }
    pay_bundle(context, policy, actor, source, costs, false)
}

fn pay_bundle(
    context: &mut PaymentContext<'_>,
    policy: &impl PlayPolicy,
    actor: SeatId,
    source: EntityRef,
    bundle: &CostBundle,
    inside_component: bool,
) -> Result<PaymentReceipt, PlayError> {
    let mut receipt = PaymentReceipt::default();
    for stage in &bundle.stages {
        for payment in stage {
            match payment {
                Payment::Spend {
                    payer,
                    resource,
                    amount,
                } => context.spend(*payer, *resource, *amount)?,
                Payment::Credit {
                    seat,
                    resource,
                    amount,
                } => {
                    context.credit(*seat, *resource, *amount)?;
                }
                Payment::Objects { action, selection } => {
                    validate_selection(context.world, policy, actor, source, selection)?;
                    policy.pay_objects(context, actor, *action, &selection.objects)?;
                    context.facts.push(PaymentFact::Objects {
                        action: *action,
                        selected: selection.objects.clone(),
                    });
                }
                Payment::Produce { ability, source } => {
                    require_live(context.world, *source)?;
                    policy.produce(context, actor, *ability, *source)?;
                    context.facts.push(PaymentFact::Activated {
                        ability: *ability,
                        source: *source,
                    });
                }
                Payment::Component { id, bundle } => {
                    if inside_component {
                        return Err(PlayError::NestedComponent(*id));
                    }
                    let preceding_facts = std::mem::take(&mut context.facts);
                    let component = pay_bundle(context, policy, actor, source, bundle, true);
                    context.facts = preceding_facts;
                    context.facts.push(PaymentFact::Component {
                        id: *id,
                        receipt: component?,
                    });
                }
            }
        }
        receipt.stages.push(std::mem::take(&mut context.facts));
    }
    Ok(receipt)
}

fn require_live(world: &WorldState, entity: EntityRef) -> Result<(), PlayError> {
    world
        .resolve_entity(entity)
        .map(|_| ())
        .ok_or(PlayError::StaleEntity(entity))
}

fn validate_selection(
    world: &WorldState,
    policy: &impl PlayPolicy,
    actor: SeatId,
    source: EntityRef,
    selection: &TargetSelection,
) -> Result<(), PlayError> {
    let [min, max] = selection.spec.count.map(usize::from);
    if !(min..=max).contains(&selection.objects.len()) {
        return Err(PlayError::TargetCount {
            selected: selection.objects.len(),
            expected: selection.spec.count,
        });
    }
    for (index, &target) in selection.objects.iter().enumerate() {
        if selection.objects[..index].contains(&target) {
            return Err(PlayError::DuplicateTarget(target));
        }
        require_live(world, target)?;
        if !policy.matches_target(world, actor, source, selection.spec.filter, target) {
            return Err(PlayError::IllegalTarget(target));
        }
    }
    if let Some(constraint) = selection.spec.group_constraint
        && !policy.matches_group(world, actor, source, constraint, &selection.objects)
    {
        return Err(PlayError::GroupConstraint(constraint));
    }
    Ok(())
}

struct PoolUndo {
    seat: SeatId,
    resource: ResourceId,
    amount: u32,
    debit: u32,
}

/// 给费用宿主的受限原地变更权限。错误或撤销试算时恢复余额与对象。
pub struct PaymentContext<'a> {
    world: &'a mut WorldState,
    pools: &'a mut ResourcePools,
    rng: Option<&'a mut dyn RngSource>,
    mark: Option<Savepoint>,
    undo: Vec<PoolUndo>,
    facts: Vec<PaymentFact>,
}

impl<'a> PaymentContext<'a> {
    fn new(
        world: &'a mut WorldState,
        pools: &'a mut ResourcePools,
        rng: Option<&'a mut dyn RngSource>,
    ) -> Result<Self, PlayError> {
        let mark = world.begin()?;
        Ok(Self {
            world,
            pools,
            rng,
            mark: Some(mark),
            undo: Vec::new(),
            facts: Vec::new(),
        })
    }

    pub fn world(&self) -> &WorldState {
        self.world
    }

    pub fn amount(&self, seat: SeatId, resource: ResourceId) -> Result<u32, PlayError> {
        self.check_seat(seat)?;
        self.pools
            .amount(seat, resource)
            .ok_or(PlayError::UnknownResource(resource))
    }

    pub fn spend(
        &mut self,
        payer: SeatId,
        resource: ResourceId,
        amount: u32,
    ) -> Result<(), PlayError> {
        let available = self.amount(payer, resource)?;
        let left = available
            .checked_sub(amount)
            .ok_or(PlayError::InsufficientResource {
                payer,
                resource,
                required: amount,
                available,
            })?;
        self.change(payer, resource, available, left)?;
        self.facts.push(PaymentFact::Spent {
            payer,
            resource,
            amount,
        });
        Ok(())
    }

    pub fn credit(
        &mut self,
        seat: SeatId,
        resource: ResourceId,
        amount: u32,
    ) -> Result<(), PlayError> {
        let current = self.amount(seat, resource)?;
        let next = current
            .checked_add(amount)
            .ok_or(PlayError::ResourceOverflow { seat, resource })?;
        self.change(seat, resource, current, next)?;
        self.facts.push(PaymentFact::Produced {
            seat,
            resource,
            amount,
        });
        Ok(())
    }

    pub fn move_to_end(&mut self, source: EntityRef, zone: ZoneId) -> Result<EntityRef, PlayError> {
        self.move_to_end_with(source, zone, IncarnationChange::Advance)
    }

    /// The caller supplies the object's lifetime rule for this movement.
    pub fn move_to_end_with(
        &mut self,
        source: EntityRef,
        zone: ZoneId,
        change: IncarnationChange,
    ) -> Result<EntityRef, PlayError> {
        require_live(self.world, source)?;
        let members = self.world.members(zone).ok_or(WorldError::NoZone(zone))?;
        let in_zone = self
            .world
            .locate(source.entity)
            .is_some_and(|location| location.zone == zone);
        let slot = (members.len() - usize::from(in_zone)) as u16;
        self.world
            .move_entity(source.entity, Location { zone, slot }, change)?;
        self.world
            .bind_entity(source.entity)
            .ok_or(PlayError::StaleEntity(source))
    }

    /// Append the selected batch in shuffled order. The caller supplies the
    /// stable pre-shuffle order. Existing destination members keep their order.
    pub fn append_shuffled(
        &mut self,
        choices: &[EntityRef],
        destination: ZoneId,
    ) -> Result<Vec<EntityRef>, PlayError> {
        for &entity in choices {
            require_live(self.world, entity)?;
        }
        let mut ordered = choices.to_vec();
        if ordered.len() > 1 {
            let rng = self
                .rng
                .as_deref_mut()
                .ok_or(PlayError::MissingPaymentRandomness)?;
            shuffle(&mut ordered, rng)?;
        }
        ordered
            .into_iter()
            .map(|entity| self.move_to_end(entity, destination))
            .collect()
    }

    pub fn set_orientation(&mut self, source: EntityRef, orientation: u8) -> Result<(), PlayError> {
        require_live(self.world, source)?;
        self.world.set_orientation(source.entity, orientation)?;
        Ok(())
    }

    /// Update a live object's runtime flags inside the payment savepoint.
    pub fn set_keywords(
        &mut self,
        source: EntityRef,
        keywords: KeywordBitset,
    ) -> Result<(), PlayError> {
        require_live(self.world, source)?;
        self.world.set_keywords(source.entity, keywords)?;
        Ok(())
    }

    /// Retire an exact incarnation as part of the payment transaction.
    pub fn retire_entity(&mut self, source: EntityRef) -> Result<(), PlayError> {
        self.world.retire_entity(source)?;
        Ok(())
    }

    fn check_seat(&self, seat: SeatId) -> Result<(), PlayError> {
        if seat.index() >= self.world.seat_count() {
            return Err(WorldError::SeatUnavailable(seat).into());
        }
        Ok(())
    }

    fn change(
        &mut self,
        seat: SeatId,
        resource: ResourceId,
        prior: u32,
        after: u32,
    ) -> Result<(), PlayError> {
        self.pools.set(seat, resource, after)?;
        self.undo.push(PoolUndo {
            seat,
            resource,
            amount: prior,
            debit: prior.saturating_sub(after),
        });
        Ok(())
    }

    fn commit(&mut self) -> Result<(), PlayError> {
        self.world.commit(self.mark.expect("open payment"))?;
        self.mark = None;
        for entry in &self.undo {
            if entry.debit != 0 {
                self.pools
                    .record_debit(entry.seat, entry.resource, entry.debit);
            }
        }
        Ok(())
    }

    fn rollback(&mut self) -> Result<(), PlayError> {
        if let Some(mark) = self.mark.take() {
            self.world.rollback(mark)?;
            for entry in self.undo.drain(..).rev() {
                self.pools.set(entry.seat, entry.resource, entry.amount)?;
            }
        }
        Ok(())
    }
}

impl Drop for PaymentContext<'_> {
    fn drop(&mut self) {
        let _ = self.rollback();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FizzlePolicy {
    LoseItemIfAllTargetsFail,
    KeepIndependentEffects,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GroupInvalidPolicy {
    LoseGroup,
    Reselect,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CheckedGroup {
    Targets(Vec<EntityRef>),
    NeedsReselection {
        spec: TargetSpec,
        available: Vec<EntityRef>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CheckedTargets {
    CancelItem,
    Resolve(Vec<CheckedGroup>),
}

/// A repair ballot for a single execution whose group constraint is SameZone.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SameZoneReselection {
    actor: SeatId,
    source: EntityRef,
    spec: TargetSpec,
    available: Vec<EntityRef>,
    options: Vec<Vec<EntityRef>>,
}

impl SameZoneReselection {
    /// Only use this for a SameZone constraint identified by the rule interpreter.
    pub fn new(
        world: &WorldState,
        policy: &impl PlayPolicy,
        paid: &PaidPlay,
        group: &CheckedGroup,
    ) -> Option<Self> {
        let CheckedGroup::NeedsReselection { spec, available } = group else {
            return None;
        };
        let mut ballot = Self {
            actor: paid.actor,
            source: paid.source,
            spec: *spec,
            available: available.clone(),
            options: Vec::new(),
        };
        ballot.options = ballot.current_options(world, policy);
        (!ballot.options.is_empty()).then_some(ballot)
    }

    /// Each nonempty option is maximal within its zone. Options and their targets
    /// follow the original announcement order.
    pub fn options(&self) -> &[Vec<EntityRef>] {
        &self.options
    }

    /// Accept an offered set only if it is still eligible and maximal. Return it
    /// in announcement order, independently of the order in the response.
    pub fn resolve(
        &self,
        world: &WorldState,
        policy: &impl PlayPolicy,
        answer: &[EntityRef],
    ) -> Option<Vec<EntityRef>> {
        if answer.is_empty() || answer.len() > self.available.len() {
            return None;
        }
        let selected: HashSet<_> = answer.iter().copied().collect();
        if selected.len() != answer.len() {
            return None;
        }
        let offered = self.options.iter().find(|option| {
            option.len() == selected.len() && option.iter().all(|target| selected.contains(target))
        })?;
        self.current_options(world, policy)
            .into_iter()
            .find(|option| option == offered)
    }

    fn current_options(&self, world: &WorldState, policy: &impl PlayPolicy) -> Vec<Vec<EntityRef>> {
        let Some(constraint) = self.spec.group_constraint else {
            return Vec::new();
        };
        let mut options = Vec::<Vec<EntityRef>>::new();
        let mut groups_by_zone = [usize::MAX; ZONE_CAPACITY];
        for &target in &self.available {
            if !matches_live_target(world, policy, self.actor, self.source, self.spec, target) {
                continue;
            }
            let Some(location) = world.locate(target.entity) else {
                continue;
            };
            let group = &mut groups_by_zone[usize::from(location.zone.0)];
            if *group == usize::MAX {
                *group = options.len();
                options.push(Vec::new());
            }
            options[*group].push(target);
        }
        options.retain(|option| {
            policy.matches_group(world, self.actor, self.source, constraint, option)
        });
        options
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatBudgetCandidate {
    pub target: EntityRef,
    pub weight: u32,
    pub zone: ZoneId,
}

/// A repair ballot constrained by a sum of nonnegative weights, optionally within one zone.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StatBudgetReselection {
    actor: SeatId,
    source: EntityRef,
    spec: TargetSpec,
    limit: u32,
    require_same_zone: bool,
    available: Vec<EntityRef>,
    candidates: Vec<StatBudgetCandidate>,
}

impl StatBudgetReselection {
    /// Use with an identified nonnegative sum cap, optionally combined with SameZone.
    /// A live candidate whose weight is unavailable prevents issuing the ballot.
    pub fn new(
        world: &WorldState,
        policy: &impl PlayPolicy,
        paid: &PaidPlay,
        group: &CheckedGroup,
        limit: u32,
        require_same_zone: bool,
        weight: impl Fn(EntityRef) -> Option<i32>,
    ) -> Option<Self> {
        let CheckedGroup::NeedsReselection { spec, available } = group else {
            return None;
        };
        spec.group_constraint?;
        let mut ballot = Self {
            actor: paid.actor,
            source: paid.source,
            spec: *spec,
            limit,
            require_same_zone,
            available: available.clone(),
            candidates: Vec::new(),
        };
        ballot.candidates =
            ballot.read_candidates(world, policy, available.iter().copied(), &weight)?;
        (!ballot.candidates.is_empty()).then_some(ballot)
    }

    /// Only the still-legal, individually affordable original targets are offered.
    pub fn candidates(&self) -> &[StatBudgetCandidate] {
        &self.candidates
    }

    /// Check the answer against both the offered choices and the current world.
    /// The returned targets follow the original announcement order.
    pub fn resolve(
        &self,
        world: &WorldState,
        policy: &impl PlayPolicy,
        answer: &[EntityRef],
        weight: impl Fn(EntityRef) -> Option<i32>,
    ) -> Option<Vec<EntityRef>> {
        if answer.is_empty() || answer.len() > self.candidates.len() {
            return None;
        }
        let selected: HashSet<_> = answer.iter().copied().collect();
        if selected.len() != answer.len() {
            return None;
        }
        self.maximal_selection(&self.candidates, &selected)?;
        let current =
            self.read_candidates(world, policy, self.available.iter().copied(), &weight)?;
        self.maximal_selection(&current, &selected)
    }

    fn read_candidates(
        &self,
        world: &WorldState,
        policy: &impl PlayPolicy,
        targets: impl Iterator<Item = EntityRef>,
        weight: &impl Fn(EntityRef) -> Option<i32>,
    ) -> Option<Vec<StatBudgetCandidate>> {
        let mut candidates = Vec::new();
        for target in targets {
            if !matches_live_target(world, policy, self.actor, self.source, self.spec, target) {
                continue;
            }
            let zone = world.locate(target.entity)?.zone;
            let weight = weight(target)?.max(0) as u32;
            if weight <= self.limit {
                candidates.push(StatBudgetCandidate {
                    target,
                    weight,
                    zone,
                });
            }
        }
        Some(candidates)
    }

    fn maximal_selection(
        &self,
        candidates: &[StatBudgetCandidate],
        selected: &HashSet<EntityRef>,
    ) -> Option<Vec<EntityRef>> {
        let mut targets = Vec::with_capacity(selected.len());
        let mut remaining = self.limit;
        let mut common_zone = None;
        for candidate in candidates
            .iter()
            .filter(|entry| selected.contains(&entry.target))
        {
            if self.require_same_zone
                && *common_zone.get_or_insert(candidate.zone) != candidate.zone
            {
                return None;
            }
            remaining = remaining.checked_sub(candidate.weight)?;
            targets.push(candidate.target);
        }
        if targets.len() != selected.len()
            || candidates.iter().any(|entry| {
                !selected.contains(&entry.target)
                    && common_zone.is_none_or(|zone| entry.zone == zone)
                    && entry.weight <= remaining
            })
        {
            return None;
        }
        Some(targets)
    }
}

/// 结算前复用宣告谓词及化生版本。需要组重选时保留实际可用对象。
pub fn revalidate_targets(
    world: &WorldState,
    policy: &impl PlayPolicy,
    paid: &PaidPlay,
    fizzle: FizzlePolicy,
    invalid_group: GroupInvalidPolicy,
) -> CheckedTargets {
    revalidate_selected_targets(world, policy, paid, &paid.targets, fizzle, invalid_group)
}

/// Check the part of an announcement used by the current resolution.
pub fn revalidate_selected_targets(
    world: &WorldState,
    policy: &impl PlayPolicy,
    paid: &PaidPlay,
    targets: &[TargetSelection],
    fizzle: FizzlePolicy,
    invalid_group: GroupInvalidPolicy,
) -> CheckedTargets {
    let mut selections = Vec::with_capacity(targets.len());
    let mut had_targets = false;
    let mut has_targets = false;
    for selection in targets {
        had_targets |= !selection.objects.is_empty();
        let mut surviving: Vec<_> = selection
            .objects
            .iter()
            .copied()
            .filter(|&target| {
                matches_live_target(
                    world,
                    policy,
                    paid.actor,
                    paid.source,
                    selection.spec,
                    target,
                )
            })
            .collect();
        if let Some(constraint) = selection.spec.group_constraint
            && !surviving.is_empty()
            && !policy.matches_group(world, paid.actor, paid.source, constraint, &surviving)
        {
            if invalid_group == GroupInvalidPolicy::Reselect {
                has_targets = true;
                selections.push(CheckedGroup::NeedsReselection {
                    spec: selection.spec,
                    available: surviving,
                });
                continue;
            }
            surviving.clear();
        }
        has_targets |= !surviving.is_empty();
        selections.push(CheckedGroup::Targets(surviving));
    }
    if had_targets && !has_targets && fizzle == FizzlePolicy::LoseItemIfAllTargetsFail {
        CheckedTargets::CancelItem
    } else {
        CheckedTargets::Resolve(selections)
    }
}

fn matches_live_target(
    world: &WorldState,
    policy: &impl PlayPolicy,
    actor: SeatId,
    source: EntityRef,
    spec: TargetSpec,
    target: EntityRef,
) -> bool {
    world.resolve_entity(target).is_some()
        && policy.matches_resolution_target(world, actor, source, spec.filter, target)
}

#[cfg(test)]
mod tests;
