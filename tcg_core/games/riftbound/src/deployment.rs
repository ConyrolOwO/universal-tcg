//! Default Unit and Gear deployment from the archived Constructed rules.

use std::{cell::OnceCell, fmt, num::NonZeroU16, sync::Arc};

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
        CostOverrideRef, ExtraDestinationRule, ExtraPlayDestinationRef, GrantDurationRef,
        PaymentRef, PlaySpecError, PlaySpecRef, TimedPlayDestinationRef, TimingRef,
        completed_play::{CompletedPlay, CompletedPlayKind, PlayFacts, ReceiptPlacement},
        read_play_spec,
    },
    vm::{Bindings, Orientation, PrintedCardFilter, TargetBindings, VmError},
};
use tcg_pack::{
    ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus, game_pack::ArchivedCardDef, symbol_tag,
};

use crate::{
    has_type,
    legend_resources::{
        LegendResourceAction, LegendResourceError, LegendResources, SpendContext, SpendPurpose,
        SpendingScope,
    },
    local_play_costs::{LocalPlayCostError, LocalPlayCosts, PlayCostDestination},
    pack_symbol,
    priority::{ChainId, Priority, PriorityError, Timing, Window},
    resources::{BoxCost, PowerRequirement, ResourceError, RuneDomain, RuneRules, printed_box},
    setup::{READY, SeatZone, Zones},
    turn::EXHAUSTED,
};

mod object_cost;
use object_cost::{ObjectCost, ObjectElection, ObjectOption, PaidObject};
#[cfg(test)]
#[path = "deployment/tests.rs"]
mod tests;

pub use object_cost::{
    DEPLOYMENT_OBJECT_COST_ACTION, DeploymentObjectBallot, DeploymentObjectResponse,
    PendingDeploymentDestroy, PreparedDeploymentObject,
};

const OPTIONAL_CALM: &str = "optional_calm";
const OPTIONAL_ENERGY: &str = "optional_energy";
const PRINTED_ENTRY_COST: &str = "printed-entry-cost";
const OPTIONAL_POWER: &str = "optional_power";
const OPTIONAL_EXPERIENCE: &str = "optional_experience";

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

pub(crate) enum SelectedDeployment {
    Resources(PendingDeploymentResources),
    ObjectCost,
    OptionalPayment(PendingDeploymentPayment),
    Ready(Box<DeploymentPlan>),
}

/// Live rules state used for the default route and continuous play modifiers.
pub trait DeploymentState {
    fn permits_trash(&self, _world: &WorldState, _actor: SeatId) -> bool {
        false
    }
    fn permits_name(&self, _world: &WorldState, _actor: SeatId, _source: EntityRef) -> bool {
        true
    }
    fn has_named_plays(&self) -> bool {
        true
    }
    fn has_play_keywords(&self, _world: &WorldState) -> bool {
        true
    }
    fn has_destination_rules(&self, _world: &WorldState) -> bool {
        true
    }
    fn has_lone_enemy_trait(&self, _world: &WorldState) -> bool {
        true
    }
    fn has_target_restrictions(&self, _world: &WorldState) -> bool {
        true
    }
    fn has_copy_layer(&self, _world: &WorldState) -> bool {
        true
    }

    fn has_local_play_costs(&self, _world: &WorldState) -> bool {
        true
    }
    fn has_legend_resources(&self, _world: &WorldState) -> bool {
        true
    }
    fn has_cost_modifiers(&self, _world: &WorldState, _actor: SeatId) -> bool {
        true
    }
    fn destination_affects_price(&self) -> bool {
        true
    }
    fn permits_banished(&self, _actor: SeatId, _source: EntityRef) -> bool {
        false
    }
    fn discount_unit(&self, _actor: SeatId, _price: &mut BoxCost) {}

    fn permits_permanent(&self, _actor: SeatId, _kind: DeploymentKind) -> bool {
        true
    }

    fn next_unit_any_site(&self, _actor: SeatId) -> bool {
        false
    }
    fn next_unit_accelerate(&self, _actor: SeatId) -> bool {
        false
    }
    fn gear_waiver(&self, _actor: SeatId) -> Option<u32> {
        None
    }

    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's;

    /// A staged play is already on the chain when its source-zone discount is rechecked.
    fn grant_expressions<'s>(
        &'s self,
        world: &'s WorldState,
        _pools: &'s ResourcePools,
        _source: EntityRef,
        _staged_origin: Option<ZoneId>,
    ) -> impl ExprHost + 's {
        self.expressions(world)
    }

    fn play_cost_expressions<'s>(
        &'s self,
        world: &'s WorldState,
        _source: EntityRef,
        _card_type: u32,
    ) -> impl ExprHost + 's {
        self.expressions(world)
    }

    fn battlefield_controller(&self, world: &WorldState, zone: ZoneId) -> Option<SeatId>;

    fn has_site_event(&self, _actor: SeatId, _zone: ZoneId, _event: u32) -> bool {
        false
    }

    /// Only an actual combat assigns attacking roles. Quiet showdowns do not.
    fn is_attacking(&self, _actor: SeatId, _site: ZoneId) -> bool {
        false
    }

    fn allows_unit_play(&self, _world: &WorldState, _actor: SeatId, _zone: ZoneId) -> bool {
        true
    }

    fn destination_surcharge(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        _site: ZoneId,
    ) -> Option<u32> {
        None
    }

    fn grants_lone_enemy_play(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
    ) -> bool {
        false
    }

    fn has_self_traits(&self, _world: &WorldState) -> bool {
        true
    }

    fn grants_open_play(&self, _world: &WorldState, _actor: SeatId) -> bool {
        false
    }

    fn adjust_permanent_cost(
        &self,
        _world: &WorldState,
        _choice: DeploymentChoice,
        _kind: DeploymentKind,
        _cost: &mut BoxCost,
    ) -> Result<(), VmError> {
        Ok(())
    }

    fn has_played_permanent_at(&self, _actor: SeatId, _source: EntityRef) -> bool {
        false
    }

    fn adjust_next_card_box(&self, _world: &WorldState, _actor: SeatId, _cost: &mut BoxCost) {}

    fn optional_cost_rebates(&self, _world: &WorldState, _actor: SeatId) -> u32 {
        0
    }

    fn grants_play_keyword(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _card: EntityRef,
        _keyword: u32,
    ) -> bool {
        false
    }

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
        _pools: &ResourcePools,
        _item: &AnnouncedDeployment,
        orientation: u8,
    ) -> u8 {
        orientation
    }

    /// Remaining Power of the signed optional Calm fee after live rebates have
    /// been evaluated by the host. The only available prices are zero and one.
    fn clockwork_calm_price(&self, _world: &WorldState, _choice: DeploymentChoice) -> u32 {
        1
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
    pub acceleration: DeploymentAcceleration,
    pub kind: DeploymentKind,
    pub timing: Timing,
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeploymentResourceOption {
    Activate(LegendResourceAction),
    Continue,
}

/// Locked deployment declaration before electing immediate resource sources.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PendingDeploymentResources {
    choice: DeploymentChoice,
    acceleration: Option<DeploymentAcceleration>,
    definition: CardDefId,
    kind: DeploymentKind,
    window: Window,
}

impl PendingDeploymentResources {
    pub const fn actor(&self) -> SeatId {
        self.choice.actor
    }

    pub const fn choice(&self) -> DeploymentChoice {
        self.choice
    }

    pub const fn acceleration(&self) -> Option<DeploymentAcceleration> {
        self.acceleration
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptionalDeploymentAnswer {
    Pay,
    Skip,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptionalDeploymentOption {
    pub answer: OptionalDeploymentAnswer,
    /// Legacy observation field for the optional amount. Its resource is
    /// determined by the signed deployment fee on the selected card.
    pub calm: Option<u32>,
}

/// Follow-up after the actor selected an eligible printed object and destination.
/// The host associates this ticket with its seat-local outstanding request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PendingDeploymentPayment {
    choice: DeploymentChoice,
    acceleration: Option<DeploymentAcceleration>,
    definition: CardDefId,
    fee: OptionalUnitFee,
    payable: bool,
    options: [OptionalDeploymentOption; 2],
}

impl PendingDeploymentPayment {
    pub const fn actor(&self) -> SeatId {
        self.choice.actor
    }

    pub const fn choice(&self) -> DeploymentChoice {
        self.choice
    }

    pub fn options_for(&self, viewer: SeatId) -> &[OptionalDeploymentOption] {
        if viewer != self.actor() {
            return &[];
        }
        &self.options[usize::from(!self.payable)..]
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnnouncedDeployment {
    pub paid: PaidPlay,
    pub(crate) announcement_facts: PlayFacts,
    pub definition: CardDefId,
    pub kind: DeploymentKind,
    pub destination: ZoneId,
    pub placement: ReceiptPlacement,
    /// The elected remaining fee, including a paid fee reduced to zero.
    pub optional_calm_paid: Option<u32>,
    pub(crate) waived_gear_energy: bool,
    paid_object: Option<EntityRef>,
    pub(crate) returned_energy: Option<i32>,
    orientation: u8,
}

impl AnnouncedDeployment {
    pub(crate) fn grant_ready_entry(&mut self) {
        self.orientation = READY;
    }

    pub(crate) fn revealed_permanent(
        paid: PaidPlay,
        definition: CardDefId,
        destination: ZoneId,
        placement: ReceiptPlacement,
        kind: DeploymentKind,
        accelerated: bool,
    ) -> Self {
        Self {
            paid,
            announcement_facts: PlayFacts::default(),
            definition,
            kind,
            destination,
            placement,
            optional_calm_paid: None,
            waived_gear_energy: false,
            paid_object: None,
            returned_energy: None,
            orientation: match kind {
                DeploymentKind::Unit if accelerated => READY,
                DeploymentKind::Unit => EXHAUSTED,
                DeploymentKind::Gear => READY,
            },
        }
    }

    /// The elected object is an additional payment, not a target of the Unit.
    pub const fn object_cost(&self) -> Option<EntityRef> {
        self.paid_object
    }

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
    OptionalPaymentRequired,
    InvalidOptionalPayment,
    InvalidResourcePayment,
    ObjectPaymentRequired,
    InvalidObjectPayment,
    Unaffordable,
    Spec(PlaySpecError),
    Priority(PriorityError),
    Resource(ResourceError),
    LegendResource(LegendResourceError),
    LocalPlayCost(LocalPlayCostError),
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
            Self::OptionalPaymentRequired => {
                f.write_str("deployment awaits its optional payment choice")
            }
            Self::InvalidOptionalPayment => {
                f.write_str("the optional deployment payment is unavailable")
            }
            Self::InvalidResourcePayment => {
                f.write_str("the deployment resource payment is unavailable")
            }
            Self::ObjectPaymentRequired => {
                f.write_str("deployment awaits its mandatory object cost")
            }
            Self::InvalidObjectPayment => {
                f.write_str("the deployment object payment is unavailable")
            }
            Self::Unaffordable => f.write_str("insufficient resources for deployment"),
            Self::Spec(error) => error.fmt(f),
            Self::Priority(error) => error.fmt(f),
            Self::Resource(error) => error.fmt(f),
            Self::LegendResource(error) => error.fmt(f),
            Self::LocalPlayCost(error) => error.fmt(f),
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
impl From<LegendResourceError> for DeploymentError {
    fn from(error: LegendResourceError) -> Self {
        Self::LegendResource(error)
    }
}
impl From<LocalPlayCostError> for DeploymentError {
    fn from(error: LocalPlayCostError) -> Self {
        Self::LocalPlayCost(error)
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

struct DeploymentProfile<'p> {
    kind: DeploymentKind,
    deploy_gear: bool,
    has_trash_alt_route: bool,
    default_reaction: bool,
    has_timed_dest: bool,
    has_extra_dest: bool,
    has_required_dest: bool,
    has_alt_routes: bool,
    has_entry_after_cost: bool,
    simple_hand_spec: bool,
    simple_champion_spec: bool,
    spec: Option<PlaySpecRef<'p>>,
    slots: (bool, bool),
    printed: BoxCost,
}

#[derive(Clone)]
pub struct Deployments<'p> {
    pub(crate) compat: crate::compat::ReplayCompatEra,
    pack: &'p ArchivedGamePack,
    zones: Zones,
    legends: LegendResources<'p>,
    local_play_costs: LocalPlayCosts<'p>,
    unit_type: u32,
    gear_type: u32,
    printed_types: PrintedCardFilter,
    main_timing: u16,
    reaction_timing: u16,
    action_timing: Option<u16>,
    hand_kind: Option<u32>,
    accelerate_keyword: Option<u32>,
    reaction_keyword: Option<u32>,
    action_keyword: Option<u32>,
    deploy_keyword: u8,
    accelerate_component: Option<u32>,
    profiles: Arc<[Option<DeploymentProfile<'p>>]>,
}

impl<'p> Deployments<'p> {
    pub fn from_pack(pack: &'p ArchivedGamePack, zones: Zones) -> Result<Self, DeploymentError> {
        let symbol =
            |kind, name| pack_symbol(pack, kind, name).ok_or(DeploymentError::MissingSymbol(name));
        let unit_type = symbol("card_type", "unit")?;
        let gear_type = symbol("card_type", "gear")?;
        let printed_types = PrintedCardFilter {
            card_types: vec![unit_type, gear_type],
            exclude_tokens: true,
            stat_bounds: Vec::new(),
        };
        let deploy_keyword = u8::try_from(symbol("keyword", "Deploy")?)
            .map_err(|_| DeploymentError::MissingSymbol("Deploy"))?;
        let profiles = pack
            .cards
            .iter()
            .enumerate()
            .map(|(index, card)| {
                let id = CardDefId(index as u32);
                if !printed_types
                    .matches_including_multiple_types(pack, id)
                    .ok()?
                {
                    return None;
                }
                let kind = if has_type(card, unit_type) {
                    DeploymentKind::Unit
                } else {
                    DeploymentKind::Gear
                };
                let spec = read_play_spec(pack, id).ok()?;
                let has_trash_alt_route = spec.as_ref().is_some_and(|spec| {
                    spec.alt_routes
                        .iter()
                        .any(|route| route.origin_zones.iter().any(|z| z.name == "trash"))
                });
                let default_reaction = spec.as_ref().is_some_and(default_reaction);
                let has_timed_dest = spec.as_ref().is_some_and(|s| s.timed_destination.is_some());
                let has_extra_dest = spec.as_ref().is_some_and(|s| s.extra_destination.is_some());
                let has_required_dest = spec
                    .as_ref()
                    .is_some_and(|s| s.required_destination.is_some());
                let has_alt_routes = spec.as_ref().is_some_and(|s| !s.alt_routes.is_empty());
                let has_entry_after_cost =
                    spec.as_ref().is_some_and(|s| s.entry_after_cost.is_some());
                let simple_spec_base = spec.as_ref().is_none_or(|s| {
                    s.additional_cost.is_none()
                        && s.repeat_costs.is_empty()
                        && s.modes.is_none()
                        && s.targets.is_empty()
                        && s.alt_routes.is_empty()
                        && s.entry_after_cost.is_none()
                        && s.extra_destination.is_none()
                        && s.timed_destination.is_none()
                        && s.required_destination.is_none()
                        && s.chain_target.is_none()
                        && s.declared_zone.is_none()
                        && s.zone_first.is_none()
                        && s.ordered_pair.is_none()
                        && s.default.as_ref().is_none_or(|r| {
                            r.condition.is_none()
                                && matches!(r.cost_override, CostOverrideRef::Base)
                                && r.exit_replacement.is_none()
                                && r.target_filter.is_none()
                                && matches!(r.duration, GrantDurationRef::Static)
                                && matches!(
                                    r.timing,
                                    TimingRef::Inherit
                                        | TimingRef::Named(tcg_ir::play_spec::SymbolRef {
                                            name: "own_main_priority",
                                            ..
                                        })
                                )
                        })
                });
                let simple_hand_spec = simple_spec_base
                    && spec.as_ref().is_none_or(|s| {
                        s.default
                            .as_ref()
                            .is_none_or(|r| r.origin_zones.iter().any(|z| z.name == "hand"))
                    });
                let simple_champion_spec = simple_spec_base
                    && spec.as_ref().is_none_or(|s| {
                        s.default
                            .as_ref()
                            .is_none_or(|r| r.origin_zones.iter().any(|z| z.name == "champion"))
                    });
                Some(DeploymentProfile {
                    kind,
                    deploy_gear: kind == DeploymentKind::Gear
                        && printed_deploy(card, deploy_keyword),
                    has_trash_alt_route,
                    default_reaction,
                    has_timed_dest,
                    has_extra_dest,
                    has_required_dest,
                    has_alt_routes,
                    has_entry_after_cost,
                    simple_hand_spec,
                    simple_champion_spec,
                    spec,
                    slots: Self::check_slots(
                        pack,
                        id,
                        card.slots.start.to_native(),
                        card.slots.len.to_native(),
                    )
                    .ok()?,
                    printed: printed_box(pack, id).ok()?,
                })
            })
            .collect();
        Ok(Self {
            compat: crate::compat::ReplayCompatEra::CURRENT,
            pack,
            zones,
            legends: LegendResources::from_archive(pack, zones)?,
            local_play_costs: LocalPlayCosts::from_archive(pack, zones)?,
            unit_type,
            gear_type,
            printed_types,
            main_timing: u16::try_from(symbol("timing", "own_main_priority")?)
                .map_err(|_| DeploymentError::MissingSymbol("own_main_priority"))?,
            reaction_timing: u16::try_from(symbol("timing", "reaction")?)
                .map_err(|_| DeploymentError::MissingSymbol("reaction"))?,
            action_timing: pack_symbol(pack, "timing", "action")
                .and_then(|id| u16::try_from(id).ok()),
            hand_kind: pack_symbol(pack, "zone", "hand"),
            accelerate_keyword: pack_symbol(pack, "keyword", "Accelerate"),
            reaction_keyword: pack_symbol(pack, "keyword", "Reaction"),
            action_keyword: pack_symbol(pack, "keyword", "Action"),
            deploy_keyword,
            accelerate_component: pack
                .strings
                .iter()
                .position(|s| s.as_str() == "accelerate")
                .map(|i| i as u32),
            profiles,
        })
    }

    fn profile(&self, definition: CardDefId) -> Option<&DeploymentProfile<'p>> {
        self.profiles.get(definition.0 as usize)?.as_ref()
    }

    pub const fn legend_resources(&self) -> &LegendResources<'p> {
        &self.legends
    }

    /// A zero-cost orientation election has one positive answer. It cannot
    /// spend a rebate or masquerade as a paid keyword component.
    pub(crate) fn entry_choices(
        &self,
        card: CardDefId,
        rebates: u32,
    ) -> &'static [DeploymentAcceleration] {
        let entry = self
            .profile(card)
            .and_then(|profile| profile.spec.as_ref()?.entry_after_cost);
        let free = entry.is_some_and(|entry| entry.cost.value != "accelerate");
        DeploymentAcceleration::choices(if free { 0 } else { rebates })
    }

    /// Extra costs for a free unit play that does not use a printed box.
    pub(crate) fn granted_acceleration_costs(
        &self,
        definition: CardDefId,
        rebates: u32,
        quote: impl Fn(&mut BoxCost) -> Option<CostBundle>,
    ) -> Vec<(DeploymentAcceleration, BoxCost, CostBundle)> {
        let Some(card) = self.pack.cards.get(definition.0 as usize) else {
            return Vec::new();
        };

        DeploymentAcceleration::choices(rebates)
            .iter()
            .filter_map(|&choice| {
                let mut fee =
                    DeploymentFee::granted_accelerate(self.pack, card, self.accelerate_component)
                        .ok()?;
                choice.adjust(rebates, &mut fee).ok()?;
                let mut cost = BoxCost {
                    energy: 0,
                    power: PowerRequirement::None,
                };
                fee.add_to(&mut cost).ok()?;
                let mut bundle = quote(&mut cost)?;
                fee.cap_at_payment(&cost).ok()?;
                fee.mark_payment(&mut bundle, &self.legends).ok()?;
                Some((choice, cost, bundle))
            })
            .collect()
    }

    pub(crate) const fn play_card_type(&self, kind: DeploymentKind) -> u32 {
        match kind {
            DeploymentKind::Unit => self.unit_type,
            DeploymentKind::Gear => self.gear_type,
        }
    }

    pub const fn local_play_costs(&self) -> &LocalPlayCosts<'p> {
        &self.local_play_costs
    }

    fn grants_accelerate(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        actor: SeatId,
        source: EntityRef,
    ) -> bool {
        self.accelerate_keyword.is_some_and(|keyword| {
            context
                .board
                .grants_play_keyword(context.world, actor, source, keyword)
        })
    }

    pub fn options<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        actor: SeatId,
    ) -> Vec<DeploymentOption> {
        let window = priority.window();
        if window.seat() != Some(actor) {
            return Vec::new();
        }
        let main = matches!(window, Window::Main(_));
        let Some(base) = self.zones.owned(actor, SeatZone::Base) else {
            return Vec::new();
        };
        let [left, right] = self.zones.fields;
        let extra = self.zones.additional_battlefield(context.world);
        let destinations = [base, left, right, extra.unwrap_or(right)];
        let destinations = &destinations[..3 + usize::from(extra.is_some())];
        let mut normal_unit_destinations = [base; 4];
        let mut normal_count = 1;
        for &field in &destinations[1..] {
            if context.board.battlefield_controller(context.world, field) == Some(actor) {
                normal_unit_destinations[normal_count] = field;
                normal_count += 1;
            }
        }
        let normal_unit_destinations = &normal_unit_destinations[..normal_count];
        let permits_unit = context.board.permits_permanent(actor, DeploymentKind::Unit);
        let permits_gear = context.board.permits_permanent(actor, DeploymentKind::Gear);
        if !permits_unit && !permits_gear {
            return Vec::new();
        }
        let has_play_keywords = context.board.has_play_keywords(context.world);
        if !main && !has_play_keywords {
            let mut any_nonmain = false;
            'scan: for origin in [
                SeatZone::Hand,
                SeatZone::Champion,
                SeatZone::Banish,
                SeatZone::Trash,
            ] {
                let Some(cards) = self
                    .zones
                    .owned(actor, origin)
                    .and_then(|zone| context.world.members(zone))
                else {
                    continue;
                };
                for &entity in cards {
                    let Some(definition) =
                        context.world.entity(entity).map(|state| state.definition)
                    else {
                        continue;
                    };
                    let Some(profile) = self.profile(definition) else {
                        continue;
                    };
                    let allowed = match profile.kind {
                        DeploymentKind::Unit => {
                            permits_unit && (profile.default_reaction || profile.has_timed_dest)
                        }
                        DeploymentKind::Gear => permits_gear && profile.default_reaction,
                    };
                    if allowed {
                        any_nonmain = true;
                        break 'scan;
                    }
                }
            }
            if !any_nonmain {
                return Vec::new();
            }
        }
        let allow_open = context.board.grants_open_play(context.world, actor);
        let next_any_site = context.board.next_unit_any_site(actor);
        let next_accelerate = context.board.next_unit_accelerate(actor);
        let gear_waiver = context.board.gear_waiver(actor);
        let has_named_plays = context.board.has_named_plays();
        let has_dest_rules = context.board.has_destination_rules(context.world);
        let has_lone_enemy = context.board.has_lone_enemy_trait(context.world);
        let has_target_restrictions = context.board.has_target_restrictions(context.world);
        let has_copy = context.board.has_copy_layer(context.world);
        let has_local_play_costs = has_copy
            || (context.board.has_local_play_costs(context.world)
                && self.local_play_costs.has_active_site_rules(context.world));
        let dest_affects_price = has_local_play_costs || context.board.destination_affects_price();
        let has_legend_resources = context.board.has_legend_resources(context.world);
        let has_cost_modifiers = context.board.has_cost_modifiers(context.world, actor);
        let has_restricted_credit = self.legends.has_any_restricted_credit(context.pools, actor);
        let mut units = Vec::new();
        let mut gear = Vec::new();
        let mut equipment = Vec::new();
        let listing = ListingQuotes {
            credits: std::array::from_fn(|_| OnceCell::new()),
            rebates: OnceCell::new(),
            rune_summary: OnceCell::new(),
            has_local_play_costs,
            has_restricted_credit,
            has_legend_resources,
        };
        // V136 presents the non-accelerated destinations before the accelerated ones.
        for origin in [
            SeatZone::Hand,
            SeatZone::Champion,
            SeatZone::Banish,
            SeatZone::Trash,
        ] {
            let Some(cards) = self
                .zones
                .owned(actor, origin)
                .and_then(|zone| context.world.members(zone))
            else {
                continue;
            };
            if cards.is_empty() {
                continue;
            }
            let permits_trash =
                origin == SeatZone::Trash && context.board.permits_trash(context.world, actor);
            for &entity in cards {
                let Some(definition) = context.world.entity(entity).map(|state| state.definition)
                else {
                    continue;
                };
                let Some(profile) = self.profile(definition) else {
                    continue;
                };
                if match profile.kind {
                    DeploymentKind::Unit => !permits_unit,
                    DeploymentKind::Gear => !permits_gear,
                } {
                    continue;
                }
                if !main {
                    match profile.kind {
                        DeploymentKind::Unit
                            if !profile.default_reaction && !profile.has_timed_dest =>
                        {
                            continue;
                        }
                        DeploymentKind::Gear if !has_play_keywords && !profile.default_reaction => {
                            continue;
                        }
                        _ => {}
                    }
                }
                if origin == SeatZone::Trash && !permits_trash && !profile.has_trash_alt_route {
                    continue;
                }
                let Some(source) = context.world.bind_entity(entity) else {
                    continue;
                };
                if origin == SeatZone::Banish && !context.board.permits_banished(actor, source) {
                    continue;
                }
                if has_named_plays && !context.board.permits_name(context.world, actor, source) {
                    continue;
                }
                let has_extra_unit_dest = profile.kind == DeploymentKind::Unit
                    && (allow_open
                        || next_any_site
                        || profile.has_extra_dest
                        || profile.has_timed_dest
                        || (has_lone_enemy
                            && context
                                .board
                                .grants_lone_enemy_play(context.world, actor, source))
                        || (has_dest_rules
                            && destinations[1..].iter().any(|&site| {
                                context
                                    .board
                                    .destination_surcharge(context.world, actor, source, site)
                                    .is_some()
                            })));
                let unit_destinations = if has_extra_unit_dest {
                    destinations
                } else {
                    normal_unit_destinations
                };
                let candidate_destinations = match profile.kind {
                    DeploymentKind::Unit if main || profile.default_reaction => unit_destinations,
                    DeploymentKind::Unit if profile.has_timed_dest => &destinations[1..],
                    DeploymentKind::Unit => continue,
                    DeploymentKind::Gear if profile.deploy_gear => &destinations[1..],
                    DeploymentKind::Gear => &destinations[..1],
                };
                let share_normal_unit_price = profile.kind == DeploymentKind::Unit
                    && !has_extra_unit_dest
                    && !dest_affects_price
                    && !profile.has_required_dest
                    && !has_dest_rules
                    && candidate_destinations.len() > 1;
                let can_waive = profile.kind == DeploymentKind::Gear
                    && origin == SeatZone::Hand
                    && gear_waiver.is_some_and(|max| profile.printed.energy <= max);
                let can_accelerate = main
                    && profile.kind == DeploymentKind::Unit
                    && (next_accelerate
                        || profile.has_entry_after_cost
                        || (origin == SeatZone::Champion
                            && has_play_keywords
                            && self.grants_accelerate(context, actor, source)));
                let alternate = profile.kind == DeploymentKind::Unit && profile.has_alt_routes;
                // Fast path for ordinary Hand/Champion deployments without extra
                // PlaySpec routes, cost modifiers, gear waivers, or extra destinations.
                let simple_origin_spec = (origin == SeatZone::Hand && profile.simple_hand_spec)
                    || (origin == SeatZone::Champion
                        && profile.kind == DeploymentKind::Unit
                        && profile.simple_champion_spec);
                let simple_base_floor = main
                    && simple_origin_spec
                    && profile.slots.0
                    && !can_waive
                    && !alternate
                    && !has_extra_unit_dest
                    && !dest_affects_price
                    && !has_cost_modifiers
                    && !has_restricted_credit
                    && (profile.kind == DeploymentKind::Unit || !has_play_keywords)
                    && context
                        .world
                        .entity(entity)
                        .is_some_and(|state| state.owner == actor && state.controller == actor);
                if simple_base_floor {
                    let summary =
                        listing.rune_summary(context.runes, context.world, context.pools, actor);
                    let affordable = summary.can_afford(&profile.printed, 0);
                    if !affordable && !has_legend_resources {
                        continue;
                    }
                    if affordable && !can_accelerate {
                        let energy = profile.printed.energy;
                        let power = profile.printed.power.total();
                        let list = match profile.kind {
                            DeploymentKind::Unit => &mut units,
                            DeploymentKind::Gear if profile.slots.1 => &mut equipment,
                            DeploymentKind::Gear => &mut gear,
                        };
                        for &destination in candidate_destinations {
                            if profile.kind == DeploymentKind::Unit
                                && destination != base
                                && has_target_restrictions
                                && !context.board.allows_unit_play(
                                    context.world,
                                    actor,
                                    destination,
                                )
                            {
                                continue;
                            }
                            list.push(DeploymentOption {
                                choice: DeploymentChoice {
                                    actor,
                                    source,
                                    destination,
                                    accelerate: false,
                                },
                                acceleration: DeploymentAcceleration::Declined,
                                kind: profile.kind,
                                timing: Timing::Main,
                                energy,
                                power,
                            });
                        }
                        continue;
                    }
                }
                for accelerate in [false, true]
                    .into_iter()
                    .take(1 + usize::from(can_accelerate || can_waive))
                {
                    let mut extra_destinations = Vec::new();
                    let accelerations: &[DeploymentAcceleration] = if accelerate && !can_waive {
                        let rebates = *listing.rebates.get_or_init(|| {
                            context.board.optional_cost_rebates(context.world, actor)
                        });
                        self.entry_choices(definition, rebates)
                    } else {
                        &[DeploymentAcceleration::Declined]
                    };
                    if share_normal_unit_price {
                        // All normal destinations (Base + controlled battlefields) have the
                        // identical price, timing, and legality (up to per-site `allows_unit_play`).
                        // Quote once for `candidate_destinations[0]` (Base) and replicate in
                        // destination-major order to preserve exact option ordering.
                        let base_dest = candidate_destinations[0];
                        let mut base_options = [(
                            DeploymentAcceleration::Declined,
                            DeploymentKind::Unit,
                            Timing::Main,
                            0u32,
                            0u32,
                        ); 8];
                        let mut base_len = 0usize;
                        type QuotedOption =
                            (DeploymentAcceleration, DeploymentKind, Timing, u32, u32);
                        let mut overflow_options: Option<Vec<QuotedOption>> = None;
                        for acceleration in accelerations.iter().copied().flat_map(|mode| {
                            std::iter::once(mode).chain(alternate.then(|| mode.with_alternate()))
                        }) {
                            let choice = DeploymentChoice {
                                actor,
                                source,
                                destination: base_dest,
                                accelerate,
                            };
                            if let Ok(plan) = self.prepare_scoped(
                                context,
                                priority,
                                choice,
                                false,
                                ScopedQuote::Listing {
                                    acceleration,
                                    quotes: &listing,
                                },
                            ) {
                                let entry = (
                                    acceleration,
                                    plan.kind,
                                    plan.timing,
                                    plan.energy,
                                    plan.power,
                                );
                                if let Some(vec) = &mut overflow_options {
                                    vec.push(entry);
                                } else if base_len < base_options.len() {
                                    base_options[base_len] = entry;
                                    base_len += 1;
                                } else {
                                    let mut vec = Vec::with_capacity(16);
                                    vec.extend_from_slice(&base_options);
                                    vec.push(entry);
                                    overflow_options = Some(vec);
                                }
                            }
                        }
                        let quoted: &[(
                            DeploymentAcceleration,
                            DeploymentKind,
                            Timing,
                            u32,
                            u32,
                        )] = match &overflow_options {
                            Some(vec) => vec.as_slice(),
                            None => &base_options[..base_len],
                        };
                        if !quoted.is_empty() {
                            for &dest in candidate_destinations {
                                if dest != base_dest
                                    && has_target_restrictions
                                    && !context.board.allows_unit_play(context.world, actor, dest)
                                {
                                    continue;
                                }
                                for &(acceleration, kind, timing, energy, power) in quoted {
                                    units.push(DeploymentOption {
                                        choice: DeploymentChoice {
                                            actor,
                                            source,
                                            destination: dest,
                                            accelerate,
                                        },
                                        acceleration,
                                        kind,
                                        timing,
                                        energy,
                                        power,
                                    });
                                }
                            }
                        }
                        continue;
                    }
                    for &destination in candidate_destinations {
                        let choice = DeploymentChoice {
                            actor,
                            source,
                            destination,
                            accelerate,
                        };
                        let paid_route = has_dest_rules
                            && profile.kind == DeploymentKind::Unit
                            && destination != base
                            && context
                                .board
                                .destination_surcharge(context.world, actor, source, destination)
                                .is_some();
                        // A replacement for the printed box may still pay optional entry costs.
                        for acceleration in accelerations
                            .iter()
                            .copied()
                            .flat_map(|mode| {
                                std::iter::once(mode)
                                    .chain(alternate.then(|| mode.with_alternate()))
                            })
                            .flat_map(|mode| {
                                std::iter::once(mode)
                                    .chain(paid_route.then(|| mode.with_destination_fee()))
                            })
                        {
                            if let Ok(plan) = self.prepare_scoped(
                                context,
                                priority,
                                choice,
                                false,
                                ScopedQuote::Listing {
                                    acceleration,
                                    quotes: &listing,
                                },
                            ) {
                                let list = match plan.kind {
                                    DeploymentKind::Unit if plan.extra_destination => {
                                        &mut extra_destinations
                                    }
                                    DeploymentKind::Unit => &mut units,
                                    DeploymentKind::Gear if plan.equipment => &mut equipment,
                                    DeploymentKind::Gear => &mut gear,
                                };
                                list.push(DeploymentOption {
                                    choice,
                                    acceleration,
                                    kind: plan.kind,
                                    timing: plan.timing,
                                    energy: plan.energy,
                                    power: plan.power,
                                });
                            }
                        }
                    }
                    units.extend(extra_destinations);
                }
            }
        }
        units.extend(gear);
        units.extend(equipment);
        units
    }

    pub fn quote<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
    ) -> Result<PaymentReceipt, DeploymentError> {
        let plan = self.prepare(context, priority, choice, false)?;
        if plan.object_cost.is_some() {
            return Err(DeploymentError::ObjectPaymentRequired);
        }
        let payment = DeploymentPayment {
            runes: context.runes,
            timing: plan.request.grant.timing,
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
        self.announce_selected(context, priority, choice, None)
    }

    pub(crate) fn announce_selected<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<ChainId, DeploymentError> {
        let plan = self.prepare_scoped(
            context,
            priority,
            choice,
            false,
            ScopedQuote::selected(false, acceleration),
        )?;
        if plan.optional_fee.is_some() {
            return Err(DeploymentError::OptionalPaymentRequired);
        }
        self.commit(context, priority, choice, plan, None)
    }

    /// Reuse the base price and priority rules while previewing ready scoped
    /// sources. Opening this ballot spends no resources or orientation.
    pub fn resource_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
    ) -> Result<Option<PendingDeploymentResources>, DeploymentError> {
        self.selected_resource_payment(context, priority, choice, None)
    }

    pub(crate) fn begin_selected_deployment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<SelectedDeployment, DeploymentError> {
        let plan = self.prepare_scoped(
            context,
            priority,
            choice,
            false,
            ScopedQuote::selected(true, acceleration),
        )?;
        if plan.scoped_payment {
            return Ok(SelectedDeployment::Resources(PendingDeploymentResources {
                choice,
                acceleration,
                definition: plan.definition,
                kind: plan.kind,
                window: priority.window(),
            }));
        }
        if plan.object_cost.is_some() {
            return Ok(SelectedDeployment::ObjectCost);
        }
        if let Some(fee) = plan.optional_fee {
            let quote = ScopedQuote::selected(false, acceleration);
            let payable = match self.prepare_scoped(context, priority, choice, true, quote) {
                Ok(_) => true,
                Err(DeploymentError::Unaffordable) => false,
                Err(error) => return Err(error),
            };
            return Ok(SelectedDeployment::OptionalPayment(
                PendingDeploymentPayment {
                    choice,
                    acceleration,
                    definition: plan.definition,
                    fee,
                    payable,
                    options: [
                        OptionalDeploymentOption {
                            answer: OptionalDeploymentAnswer::Pay,
                            calm: Some(fee.remaining),
                        },
                        OptionalDeploymentOption {
                            answer: OptionalDeploymentAnswer::Skip,
                            calm: None,
                        },
                    ],
                },
            ));
        }
        Ok(SelectedDeployment::Ready(Box::new(plan)))
    }

    pub(crate) fn commit_prepared<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        choice: DeploymentChoice,
        plan: DeploymentPlan,
    ) -> Result<ChainId, DeploymentError> {
        if plan.optional_fee.is_some() {
            return Err(DeploymentError::OptionalPaymentRequired);
        }
        self.commit(context, priority, choice, plan, None)
    }

    pub(crate) fn selected_resource_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<Option<PendingDeploymentResources>, DeploymentError> {
        let plan = self.prepare_scoped(
            context,
            priority,
            choice,
            false,
            ScopedQuote::selected(true, acceleration),
        )?;
        Ok(plan.scoped_payment.then_some(PendingDeploymentResources {
            choice,
            acceleration,
            definition: plan.definition,
            kind: plan.kind,
            window: priority.window(),
        }))
    }

    /// Rebuild after each committed immediate resource action. Continue only
    /// when the live pool can pay the locked price with its ordinary runes.
    pub fn resource_payment_options<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        pending: &PendingDeploymentResources,
        viewer: SeatId,
    ) -> Result<Vec<DeploymentResourceOption>, DeploymentError> {
        if viewer != pending.actor() {
            return Ok(Vec::new());
        }
        self.check_resource_pending(context, priority, pending, viewer)?;
        let actions = self.legends.funded_options(
            context.world,
            context.pools,
            priority,
            viewer,
            context.board,
            Some(deployment_scope(pending.kind, priority)),
        )?;
        let mut options = Vec::with_capacity(actions.len() + 1);
        for action in actions {
            // A conversion can spend the resources reserved by the original
            // play. Offer it only if this declaration still has a legal price.
            if matches!(
                action.value(),
                crate::legend_resources::ActivationCredit::Exchange(_)
            ) || action.scope == SpendingScope::UnitEnergy
            {
                let mut world = context.world.clone();
                let mut pools = context.pools.clone();
                self.legends.commit_activation(
                    &mut world,
                    &mut pools,
                    viewer,
                    action,
                    context.board,
                    priority.showdown().is_some(),
                )?;
                let projected = DeploymentContext {
                    world: &mut world,
                    pools: &mut pools,
                    runes: context.runes,
                    board: context.board,
                };
                if self
                    .prepare_scoped(
                        &projected,
                        priority,
                        pending.choice,
                        false,
                        ScopedQuote::selected(true, pending.acceleration),
                    )
                    .is_err()
                {
                    continue;
                }
            }
            options.push(DeploymentResourceOption::Activate(action));
        }
        match self.prepare_scoped(
            context,
            priority,
            pending.choice,
            false,
            ScopedQuote::selected(false, pending.acceleration),
        ) {
            Ok(_) => options.push(DeploymentResourceOption::Continue),
            Err(DeploymentError::Unaffordable) => {}
            Err(error) => return Err(error),
        }
        Ok(options)
    }

    pub fn continue_resource_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        pending: &PendingDeploymentResources,
        actor: SeatId,
    ) -> Result<DeploymentChoice, DeploymentError> {
        self.check_resource_pending(context, priority, pending, actor)?;
        self.prepare_scoped(
            context,
            priority,
            pending.choice,
            false,
            ScopedQuote::selected(false, pending.acceleration),
        )?;
        Ok(pending.choice)
    }

    fn check_resource_pending<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        pending: &PendingDeploymentResources,
        actor: SeatId,
    ) -> Result<(), DeploymentError> {
        if pending.actor() != actor
            || pending.window != priority.window()
            || context
                .world
                .resolve_entity(pending.choice.source)
                .is_none_or(|source| source.definition != pending.definition)
        {
            return Err(DeploymentError::InvalidResourcePayment);
        }
        Ok(())
    }

    /// Quote the separate payment ballot after the actor declares the object
    /// and destination. The declaration leaves resources and the world intact.
    pub fn optional_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
    ) -> Result<Option<PendingDeploymentPayment>, DeploymentError> {
        self.selected_optional_payment(context, priority, choice, None)
    }

    pub(crate) fn selected_optional_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<Option<PendingDeploymentPayment>, DeploymentError> {
        let quote = ScopedQuote::selected(false, acceleration);
        let base = self.prepare_scoped(context, priority, choice, false, quote)?;
        let Some(fee) = base.optional_fee else {
            return Ok(None);
        };
        let payable = match self.prepare_scoped(context, priority, choice, true, quote) {
            Ok(_) => true,
            Err(DeploymentError::Unaffordable) => false,
            Err(error) => return Err(error),
        };
        Ok(Some(PendingDeploymentPayment {
            choice,
            acceleration,
            definition: base.definition,
            fee,
            payable,
            options: [
                OptionalDeploymentOption {
                    answer: OptionalDeploymentAnswer::Pay,
                    calm: Some(fee.remaining),
                },
                OptionalDeploymentOption {
                    answer: OptionalDeploymentAnswer::Skip,
                    calm: None,
                },
            ],
        }))
    }

    /// Revalidate the locked declaration against the current board and commit
    /// the full base payment and any elected fee in one payment transaction.
    pub fn submit_optional_payment<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        pending: &PendingDeploymentPayment,
        actor: SeatId,
        answer: OptionalDeploymentAnswer,
    ) -> Result<ChainId, DeploymentError> {
        if !pending
            .options_for(actor)
            .iter()
            .any(|option| option.answer == answer)
        {
            return Err(DeploymentError::InvalidOptionalPayment);
        }
        let plan = self.prepare_scoped(
            context,
            priority,
            pending.choice,
            answer == OptionalDeploymentAnswer::Pay,
            ScopedQuote::selected(false, pending.acceleration),
        )?;
        if plan.definition != pending.definition || plan.optional_fee != Some(pending.fee) {
            return Err(DeploymentError::InvalidOptionalPayment);
        }
        self.commit(context, priority, pending.choice, plan, None)
    }

    fn commit<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        choice: DeploymentChoice,
        mut plan: DeploymentPlan,
        paid_object: Option<PaidObject>,
    ) -> Result<ChainId, DeploymentError> {
        if plan.object_cost.is_some() != paid_object.is_some() {
            return Err(DeploymentError::ObjectPaymentRequired);
        }
        let parent = if let Some(route) = plan.instructed {
            let Window::CleaningUp(parent) = priority.window() else {
                return Err(DeploymentError::InvalidSource);
            };
            priority.check_instructed_announcement(parent, choice.actor)?;
            plan.origin = route.instruction.source;
            Some(parent)
        } else {
            None
        };
        if paid_object.is_some() {
            plan.request.costs = CostBundle::default();
        }
        let payment = DeploymentPayment {
            runes: context.runes,
            timing: plan.request.grant.timing,
        };
        let mut paid = play::play(context.world, context.pools, &payment, &plan.request)?;
        let returned_energy = paid_object.as_ref().and_then(PaidObject::returned_energy);
        let object = paid_object.and_then(|object| {
            let (object, receipt) = object.into_receipt();
            paid.receipt = receipt;
            object
        });
        let item = AnnouncedDeployment {
            paid,
            announcement_facts: PlayFacts::default(),
            definition: plan.definition,
            kind: plan.kind,
            destination: choice.destination,
            placement: ReceiptPlacement {
                origin: plan.origin,
                turn_player: priority.active(),
            },
            optional_calm_paid: plan.optional_calm_paid,
            waived_gear_energy: plan.kind == DeploymentKind::Gear && choice.accelerate,
            paid_object: object,
            returned_energy,
            orientation: plan.orientation,
        };
        // Preparation checked the exact window, actor and remaining Chain ID.
        if let Some(parent) = parent {
            return Ok(priority.resolve_queued_after_cleanup(parent, choice.actor, item.into())?);
        }
        Ok(priority.announce_immediate(choice.actor, plan.timing, item.into())?)
    }

    pub fn finish_entry<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        id: ChainId,
        item: &AnnouncedDeployment,
    ) -> Result<EnteredDeployment, DeploymentError> {
        self.finish_entry_at(context, priority, id, item, None, false)
    }

    pub(crate) fn finish_entry_at<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        id: ChainId,
        item: &AnnouncedDeployment,
        redirected: Option<ZoneId>,
        disclosed: bool,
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
        let mut orientation = item.orientation;
        if disclosed
            && let Some(mask) = self
                .profile(item.definition)
                .and_then(|profile| profile.spec.as_ref()?.object_disclosure?.entry_orientation)
        {
            orientation = orientation_code(mask, item.definition)?;
        }
        let orientation = context
            .board
            .entry_orientation(world, context.pools, item, orientation);
        let destination = redirected.unwrap_or(item.destination);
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

    pub(crate) fn offers_experience(&self, card: CardDefId) -> bool {
        self.profile(card)
            .and_then(|profile| profile.spec.as_ref())
            .is_some_and(|spec| {
                spec.repeat_costs
                    .iter()
                    .any(|fee| fee.id.value == OPTIONAL_EXPERIENCE)
            })
    }

    pub(crate) fn quote_instructed_unit<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        instruction: UnitPlayInstruction,
        staged: bool,
    ) -> Result<Option<(u32, u32)>, DeploymentError> {
        let quote = ScopedQuote::Instructed {
            instruction,
            staged,
            acceleration: DeploymentAcceleration::Declined,
        };
        self.quote_instructed(context, priority, choice, quote)
    }

    pub(crate) fn quote_instructed_acceleration<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        instruction: UnitPlayInstruction,
        acceleration: DeploymentAcceleration,
    ) -> Result<Option<(u32, u32)>, DeploymentError> {
        self.quote_instructed(
            context,
            priority,
            choice,
            ScopedQuote::Instructed {
                instruction,
                staged: true,
                acceleration,
            },
        )
    }

    fn quote_instructed<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        quote: ScopedQuote<'_>,
    ) -> Result<Option<(u32, u32)>, DeploymentError> {
        match self.prepare_scoped(context, priority, choice, false, quote) {
            Ok(plan) => Ok(Some((plan.energy, plan.power))),
            Err(
                DeploymentError::Unsupported(_)
                | DeploymentError::InvalidDestination
                | DeploymentError::InvalidSource
                | DeploymentError::InvalidObjectPayment
                | DeploymentError::UnavailableAccelerate
                | DeploymentError::Unaffordable,
            ) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn commit_instructed_unit<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        choice: DeploymentChoice,
        instruction: UnitPlayInstruction,
        acceleration: DeploymentAcceleration,
        request: std::num::NonZeroU32,
    ) -> Result<InstructedCommit, DeploymentError> {
        let route = StagedRoute {
            instruction,
            acceleration,
        };
        let plan = self.prepare_scoped(context, priority, choice, false, route.quote())?;
        if plan.object_cost.is_some() {
            let ballot = self.object_ballot(plan, priority.window(), choice, request)?;
            return Ok(InstructedCommit::Object(
                ballot.ok_or(DeploymentError::InvalidObjectPayment)?,
            ));
        }
        self.commit(context, priority, choice, plan, None)
            .map(InstructedCommit::Paid)
    }

    pub(crate) fn linked_instruction(
        &self,
        actor: SeatId,
    ) -> Result<UnitPlayInstruction, DeploymentError> {
        Ok(UnitPlayInstruction {
            source: self
                .zones
                .owned(actor, SeatZone::Banish)
                .ok_or(DeploymentError::InvalidSource)?,
            location: InstructedLocation::Normal,
            payment: InstructedPayment::Printed,
        })
    }

    fn prepare<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        elect_optional: bool,
    ) -> Result<DeploymentPlan, DeploymentError> {
        self.prepare_scoped(context, priority, choice, elect_optional, ScopedQuote::Held)
    }

    fn prepare_scoped<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        elect_optional: bool,
        quote: ScopedQuote<'_>,
    ) -> Result<DeploymentPlan, DeploymentError> {
        self.prepare_object(
            context,
            priority,
            choice,
            elect_optional,
            quote,
            ObjectElection::Discover,
        )
    }

    fn prepare_object<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        elect_optional: bool,
        quote: ScopedQuote<'_>,
        election: ObjectElection,
    ) -> Result<DeploymentPlan, DeploymentError> {
        let DeploymentChoice {
            actor,
            source,
            destination,
            accelerate,
        } = choice;
        let instruction = match quote {
            ScopedQuote::Instructed {
                instruction,
                staged,
                ..
            } => Some((instruction, staged)),
            ScopedQuote::Held
            | ScopedQuote::Preview
            | ScopedQuote::Selected { .. }
            | ScopedQuote::Listing { .. } => None,
        };
        let instructed = instruction.is_some();
        let ignore_all =
            instruction.is_some_and(|(rule, _)| rule.payment == InstructedPayment::IgnoreAll);
        let elect_optional = elect_optional
            || instructed && quote.acceleration() == Some(DeploymentAcceleration::Experience);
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
        let profile = self.profile(id);
        if profile.is_none()
            && !self
                .printed_types
                .matches_including_multiple_types(self.pack, id)?
        {
            return Err(DeploymentError::Unsupported(id));
        }
        let kind = profile.map_or_else(
            || {
                if has_type(archived, self.unit_type) {
                    DeploymentKind::Unit
                } else {
                    DeploymentKind::Gear
                }
            },
            |profile| profile.kind,
        );
        if !context.board.permits_permanent(actor, kind)
            || !context.board.permits_name(world, actor, source)
        {
            return Err(DeploymentError::InvalidSource);
        }
        let alternative = quote
            .acceleration()
            .is_some_and(|choice| choice as u16 & DeploymentAcceleration::Alternate as u16 != 0);
        let from_trash = !instructed
            && alternative
            && kind == DeploymentKind::Unit
            && Some(origin) == self.zones.owned(actor, SeatZone::Trash)
            && profile.is_some_and(|profile| profile.spec.is_some());
        let permitted = (Some(origin) == self.zones.owned(actor, SeatZone::Banish)
            && context.board.permits_banished(actor, source))
            || (Some(origin) == self.zones.owned(actor, SeatZone::Trash)
                && context.board.permits_trash(world, actor));
        let (owns_origin, owner, controller) = if let Some((instruction, staged)) = instruction {
            let intended_origin = if staged {
                self.zones.owned(actor, SeatZone::Chain)
            } else {
                Some(instruction.source)
            };
            let owner = world.zone(instruction.source).and_then(|zone| zone.owner);
            (
                (kind == DeploymentKind::Unit
                    || (kind == DeploymentKind::Gear
                        && [SeatZone::Hand, SeatZone::Trash].into_iter().any(|zone| {
                            self.zones.owned(actor, zone) == Some(instruction.source)
                        }))
                    || (instruction.payment == InstructedPayment::Free
                        && owner.and_then(|seat| self.zones.owned(seat, SeatZone::Banish))
                            == Some(instruction.source))
                    || [SeatZone::Deck, SeatZone::Banish]
                        .into_iter()
                        .any(|zone| self.zones.owned(actor, zone) == Some(instruction.source)))
                    && (!accelerate || staged)
                    && (!staged || matches!(priority.window(), Window::CleaningUp(_)))
                    && Some(origin) == intended_origin,
                owner,
                if staged { Some(actor) } else { owner },
            )
        } else {
            (
                Some(origin) == self.zones.owned(actor, SeatZone::Hand)
                    || from_trash
                    || permitted
                    || (kind == DeploymentKind::Unit
                        && Some(origin) == self.zones.owned(actor, SeatZone::Champion)),
                Some(actor),
                Some(actor),
            )
        };
        if Some(entity.owner) != owner || Some(entity.controller) != controller || !owns_origin {
            return Err(DeploymentError::InvalidSource);
        }
        let at_base = Some(destination) == self.zones.owned(actor, SeatZone::Base);
        let at_field = self.zones.is_battlefield(world, destination);
        let deploy_gear = profile.map_or_else(
            || kind == DeploymentKind::Gear && printed_deploy(archived, self.deploy_keyword),
            |profile| profile.deploy_gear,
        );
        let fallback_spec;
        let spec = if let Some(profile) = profile {
            profile.spec.as_ref()
        } else {
            fallback_spec = read_play_spec(self.pack, id)?;
            fallback_spec.as_ref()
        };
        let extra = spec.and_then(|spec| spec.extra_destination);
        let timed = spec.and_then(|spec| spec.timed_destination);
        if (kind != DeploymentKind::Unit && (extra.is_some() || timed.is_some()))
            || timed.is_some_and(|grant| grant.timing.id != u32::from(self.reaction_timing))
        {
            return Err(DeploymentError::Unsupported(id));
        }
        let in_main = instructed || matches!(priority.window(), Window::Main(_));
        let unrestricted_reaction = spec.is_some_and(default_reaction);
        let unit_timing = if kind == DeploymentKind::Unit
            && !in_main
            && (unrestricted_reaction || timed.is_some())
        {
            Timing::Reaction
        } else {
            Timing::Main
        };
        if kind == DeploymentKind::Unit && !instructed {
            priority.check_announcement(actor, unit_timing)?;
        }
        let controller = at_field
            .then(|| context.board.battlefield_controller(world, destination))
            .flatten();
        let default_timing = in_main || unrestricted_reaction;
        let normal_destination = match kind {
            DeploymentKind::Unit => {
                default_timing && (at_base || (at_field && controller == Some(actor)))
            }
            DeploymentKind::Gear if deploy_gear => at_field,
            DeploymentKind::Gear => at_base,
        };
        let extra_destination = !normal_destination
            && at_field
            && ((default_timing
                && ((kind == DeploymentKind::Unit && context.board.next_unit_any_site(actor))
                    || (kind == DeploymentKind::Unit
                        && context.board.grants_lone_enemy_play(world, actor, source)
                        && lone_enemy_at(
                            world,
                            &context.board.expressions(world),
                            actor,
                            destination,
                            self.play_card_type(kind),
                        ))
                    || extra.is_some_and(|grant| {
                        extra_unit_destination(context, choice, controller, grant)
                    })
                    || (kind == DeploymentKind::Unit
                        && controller.is_none()
                        && context.board.grants_open_play(world, actor)
                        && destination_has_type(
                            context,
                            destination,
                            self.play_card_type(kind),
                        ) == Some(false))))
                || timed.is_some_and(|grant| {
                    timed_destination_with_presence(
                        world,
                        &context.board.expressions(world),
                        choice,
                        grant,
                    )
                }));
        // A player may elect the paid route even when ordinary deployment
        // reaches the same site. Never silently convert a locked declaration.
        let paid_route = match quote {
            ScopedQuote::Listing { acceleration, .. }
            | ScopedQuote::Selected { acceleration, .. } => acceleration.has_destination_fee(),
            _ => !normal_destination && !extra_destination,
        };
        let additional = (paid_route
            && kind == DeploymentKind::Unit
            && at_field
            && default_timing
            && instruction.is_none_or(|(rule, _)| {
                matches!(
                    rule.location,
                    InstructedLocation::Normal | InstructedLocation::NormalOrSite(_)
                )
            }))
        .then(|| {
            context
                .board
                .destination_surcharge(world, actor, source, destination)
        })
        .flatten();
        if quote
            .acceleration()
            .is_some_and(DeploymentAcceleration::has_destination_fee)
            && additional.is_none()
        {
            return Err(DeploymentError::InvalidDestination);
        }
        let extra_destination = extra_destination || additional.is_some();
        let allowed = match instruction.map(|(rules, _)| rules.location) {
            Some(InstructedLocation::Base) => at_base,
            Some(InstructedLocation::NormalOrSite(site)) => {
                normal_destination
                    || extra_destination
                    || (kind == DeploymentKind::Unit && at_field && destination == site)
            }
            Some(InstructedLocation::Battlefields) => at_field,
            Some(InstructedLocation::OriginalOrBase(site)) => {
                at_base || (at_field && destination == site)
            }
            Some(InstructedLocation::ControlledSites(locked)) => {
                at_field
                    && controller == Some(actor)
                    && locked.is_none_or(|site| destination == site)
            }
            Some(InstructedLocation::Fixed(site)) => destination == site && (at_base || at_field),
            Some(InstructedLocation::Normal) | None => normal_destination || extra_destination,
        };
        // A play instruction can change the offered sites, but cannot waive a
        // restriction printed on the object (CR 355.17.b).
        if !allowed
            || spec
                .and_then(|spec| spec.required_destination)
                .is_some_and(|rule| {
                    world
                        .zone(destination)
                        .is_none_or(|zone| u32::from(zone.kind) != rule.zone_kind.id)
                        || !context
                            .board
                            .has_site_event(actor, destination, rule.event.id)
                })
        {
            return Err(DeploymentError::InvalidDestination);
        }
        if kind == DeploymentKind::Unit
            && at_field
            && !context.board.allows_unit_play(world, actor, destination)
        {
            return Err(DeploymentError::InvalidDestination);
        }

        let (can_inherit_default, equipment) = profile.map_or_else(
            || {
                Self::check_slots(
                    self.pack,
                    id,
                    archived.slots.start.to_native(),
                    archived.slots.len.to_native(),
                )
            },
            |profile| Ok(profile.slots),
        )?;
        let mut orientation = match kind {
            DeploymentKind::Unit => EXHAUSTED,
            DeploymentKind::Gear => READY,
        };
        let mut cost = profile.map_or_else(
            || printed_box(self.pack, id),
            |profile| Ok(profile.printed.clone()),
        )?;
        if let Some((rules, _)) = instruction {
            match rules.payment {
                InstructedPayment::Printed | InstructedPayment::ReduceEnergy(_) => {}
                InstructedPayment::WaiveEnergy => cost.energy = 0,
                InstructedPayment::Free | InstructedPayment::IgnoreAll => {
                    cost = BoxCost {
                        energy: 0,
                        power: PowerRequirement::None,
                    };
                }
                InstructedPayment::AnyPower => {
                    cost = BoxCost {
                        energy: 0,
                        power: PowerRequirement::OneOf {
                            amount: 1,
                            domains: crate::resources::DomainList::ALL,
                        },
                    };
                }
                InstructedPayment::SinglePower(domain) => {
                    cost = BoxCost {
                        energy: 0,
                        power: PowerRequirement::OneOf {
                            amount: 1,
                            domains: crate::resources::DomainList::single(domain),
                        },
                    };
                }
            }
        }
        let mut timing = Timing::Main;
        let mut acceleration = None;
        let mut optional_fee = None;
        let mut board_object_cost = None;
        if let Some(spec) = spec {
            let staged_origin =
                instruction.and_then(|(rule, staged)| staged.then_some(rule.source));
            let host = context
                .board
                .grant_expressions(world, context.pools, source, staged_origin);
            let eval = EvalContext {
                program: spec.program(),
                pack: self.pack,
                host: &host,
                registers: &EMPTY_BINDINGS,
                inputs: &EMPTY_BINDINGS,
                targets: &EMPTY_TARGETS,
                actor,
                source,
            };
            timing = validate_default(
                spec,
                origin_kind,
                &eval,
                instructed || permitted || from_trash,
            )?;
            let grant = spec.default.as_ref().expect("validated default route");
            if alternative {
                let [route] = spec.alt_routes.as_slice() else {
                    return Err(DeploymentError::InvalidSource);
                };
                if instructed
                    || kind != DeploymentKind::Unit
                    || !matches!(route.timing, TimingRef::Inherit)
                    || !matches!(route.duration, GrantDurationRef::Static)
                    || route.exit_replacement.is_some()
                    || route.target_filter.is_some()
                    || !route
                        .origin_zones
                        .iter()
                        .any(|zone| zone.id == u32::from(origin_kind))
                    || !eval
                        .bool(route.condition.ok_or(DeploymentError::InvalidSource)?.index)
                        .map_err(VmError::from)?
                {
                    return Err(DeploymentError::InvalidSource);
                }
                let CostOverrideRef::Alternative(bundle) = &route.cost_override else {
                    return Err(DeploymentError::Unsupported(id));
                };
                let [stage] = bundle.stages.as_slice() else {
                    return Err(DeploymentError::Unsupported(id));
                };
                let (energy, rest) = match stage.payments.as_slice() {
                    [
                        PaymentRef::Resource {
                            payer: None,
                            resource,
                            amount,
                        },
                        rest @ ..,
                    ] if resource.id == u32::from(context.runes.energy().0) => (
                        u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                            .map_err(|_| DeploymentError::Unsupported(id))?,
                        rest,
                    ),
                    other => (0, other),
                };
                let [
                    PaymentRef::Resource {
                        payer: None,
                        resource,
                        amount,
                    },
                ] = rest
                else {
                    return Err(DeploymentError::Unsupported(id));
                };
                let domain = RuneDomain::ALL
                    .into_iter()
                    .find(|d| u32::from(context.runes.power(*d).0) == resource.id)
                    .ok_or(DeploymentError::Unsupported(id))?;
                let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                    .map_err(|_| DeploymentError::Unsupported(id))?;
                cost = BoxCost {
                    energy,
                    power: PowerRequirement::OneOf {
                        amount,
                        domains: crate::resources::DomainList::single(domain),
                    },
                };
            }
            if spec.additional_cost.is_some() && !ignore_all {
                if kind != DeploymentKind::Unit
                    || elect_optional
                    || !instructed
                        && !permitted
                        && ![SeatZone::Hand, SeatZone::Champion]
                            .into_iter()
                            .any(|zone| Some(origin) == self.zones.owned(actor, zone))
                    || !spec.repeat_costs.is_empty() && spec.entry_after_cost.is_none()
                {
                    return Err(DeploymentError::Unsupported(id));
                }
                board_object_cost = Some(self.object_cost_options(world, spec, &eval, election)?);
            } else if !ignore_all
                && spec
                    .repeat_costs
                    .iter()
                    .any(|fee| fee.id.value == "exchange_energy")
            {
                board_object_cost = Some(ObjectCost::exchange(spec, &eval, election)?);
            }
            match &grant.cost_override {
                CostOverrideRef::Base => (),
                CostOverrideRef::Discount(_)
                    if board_object_cost
                        .as_ref()
                        .is_some_and(ObjectCost::is_optional) => {}
                CostOverrideRef::Discount(_) if kind == DeploymentKind::Unit => {
                    cost = Self::discounted_unit_price(
                        context.runes,
                        id,
                        &grant.cost_override,
                        &eval,
                        cost,
                    )?;
                }
                _ => return Err(DeploymentError::Unsupported(id)),
            }
            if (!instructed || elect_optional)
                && spec.repeat_costs.iter().any(|fee| {
                    matches!(
                        fee.id.value,
                        OPTIONAL_CALM | OPTIONAL_POWER | OPTIONAL_ENERGY | OPTIONAL_EXPERIENCE
                    ) || (!self.compat.prior_wave_four() && fee.id.value == PRINTED_ENTRY_COST
                        && matches!(fee.cost.stages.as_slice(), [stage] if matches!(stage.payments.as_slice(),
                            [PaymentRef::Resource { resource, .. }] if resource.id == u32::from(context.runes.energy().0))))
                })
            {
                if kind != DeploymentKind::Unit {
                    return Err(DeploymentError::Unsupported(id));
                }
                let remaining = context.board.clockwork_calm_price(world, choice);
                let mut fee = read_optional_unit_fee(spec, &eval, context.runes, remaining)?;
                // CR 356.5.a also waives non-standard costs (e.g. experience).
                if ignore_all {
                    fee.remaining = 0;
                }
                optional_fee = Some(fee);
            }
            if let Some(mask) = spec.entry_orientation {
                orientation = orientation_code(mask, id)?;
            }
            if accelerate && spec.entry_after_cost.is_some() {
                if kind != DeploymentKind::Unit {
                    return Err(DeploymentError::UnavailableAccelerate);
                }
                let (entry_orientation, fee) = accelerate_cost(spec, &eval, context.runes)?;
                orientation = entry_orientation;
                acceleration = Some(fee);
            }
        } else if !can_inherit_default {
            return Err(DeploymentError::Unsupported(id));
        }
        if accelerate && kind == DeploymentKind::Gear {
            if instructed
                || Some(origin) != self.zones.owned(actor, SeatZone::Hand)
                || !context
                    .board
                    .gear_waiver(actor)
                    .is_some_and(|max| cost.energy <= max)
            {
                return Err(DeploymentError::UnavailableAccelerate);
            }
            cost.energy = 0;
        } else if accelerate && acceleration.is_none() {
            // A staged card has already left its origin for the chain.
            let from = instruction.map_or(origin, |(rule, _)| rule.source);
            if kind != DeploymentKind::Unit
                || !context.board.next_unit_accelerate(actor)
                    && (world
                        .zone(from)
                        .is_none_or(|zone| Some(u32::from(zone.kind)) == self.hand_kind)
                        || !self.grants_accelerate(context, actor, source))
            {
                return Err(DeploymentError::UnavailableAccelerate);
            }
            acceleration = Some(DeploymentFee::granted_accelerate(
                self.pack,
                archived,
                self.accelerate_component,
            )?);
            orientation = READY;
        }
        if let Some(fee) = &mut acceleration {
            if let Some(acceleration) = quote.acceleration() {
                let rebates = quote.listing().map_or_else(
                    || context.board.optional_cost_rebates(world, actor),
                    |quotes| {
                        *quotes
                            .rebates
                            .get_or_init(|| context.board.optional_cost_rebates(world, actor))
                    },
                );
                let rebates = if fee.energy == 0 && fee.power.is_none() {
                    0
                } else {
                    rebates
                };
                acceleration.entry_fee().adjust(rebates, fee)?;
            }
            fee.add_to(&mut cost)?;
        }
        if let Some((
            UnitPlayInstruction {
                payment: InstructedPayment::ReduceEnergy(amount),
                ..
            },
            _,
        )) = instruction
        {
            cost.energy = cost.energy.saturating_sub(amount);
        }
        context.board.adjust_next_card_box(world, actor, &mut cost);
        if kind == DeploymentKind::Unit {
            timing = unit_timing;
        } else if !instructed {
            // Static permissions can disappear between listing and payment.
            // Reevaluate against the actual card in its origin zone both times.
            let granted = |keyword: Option<u32>| {
                keyword.is_some_and(|keyword| {
                    context
                        .board
                        .grants_play_keyword(world, actor, source, keyword)
                })
            };
            if granted(self.reaction_keyword) {
                timing = Timing::Reaction;
            } else if timing == Timing::Main && granted(self.action_keyword) {
                timing = Timing::Action;
            }
        }
        if !instructed {
            priority.check_announcement(actor, timing)?;
        }
        let timing_id = match timing {
            Timing::Reaction => self.reaction_timing,
            Timing::Action => self
                .action_timing
                .ok_or(DeploymentError::MissingSymbol("action"))?,
            Timing::Main => self.main_timing,
            Timing::Resource => return Err(DeploymentError::Unsupported(id)),
        };
        let experience = optional_fee
            .filter(|_| elect_optional)
            .and_then(|fee| fee.experience.map(|id| (fee, id)));
        let mut optional_payment = if elect_optional && experience.is_none() {
            let elected = optional_fee.ok_or(DeploymentError::InvalidOptionalPayment)?;
            let payment = elected.payment();
            payment
                .add_to(&mut cost)
                .map_err(|_| DeploymentError::InvalidOptionalPayment)?;
            Some(payment)
        } else {
            None
        };
        let scope = deployment_scope(kind, priority);
        let preview_instructed = !self.compat.prior_wave_five()
            && matches!(
                quote,
                ScopedQuote::Instructed {
                    instruction,
                    acceleration: DeploymentAcceleration::Declined,
                    ..
                } if matches!(instruction.payment, InstructedPayment::AnyPower)
            );
        let is_listing = matches!(quote, ScopedQuote::Listing { .. });
        let check_local_play_costs = quote
            .listing()
            .is_none_or(|quotes| quotes.has_local_play_costs);
        let price_box = |mut price: BoxCost, preview_scoped: bool| {
            context.board.adjust_printed_box(world, choice, &mut price);
            context
                .board
                .adjust_permanent_cost(world, choice, kind, &mut price)?;
            if check_local_play_costs {
                price.energy = self.local_play_costs.quote(
                    &context
                        .board
                        .play_cost_expressions(world, source, self.play_card_type(kind)),
                    PlayCostDestination {
                        actor,
                        active: priority.active(),
                        object: source,
                        destination,
                    },
                    u32::from(context.runes.energy().0),
                    price.energy,
                    |battlefield| context.board.has_played_permanent_at(actor, battlefield),
                )?;
            }
            if let Some(amount) = additional {
                price.power.adjust_rainbow(amount, 0);
            }
            if kind == DeploymentKind::Unit {
                context.board.discount_unit(actor, &mut price);
            }
            if ignore_all {
                price = BoxCost {
                    energy: 0,
                    power: PowerRequirement::None,
                };
            }
            let ordinary = |world: &WorldState, pools: &ResourcePools| {
                if is_listing {
                    let affordable = if let Some(quotes) = quote.listing()
                        && !quotes.has_restricted_credit
                        && std::ptr::eq(pools, context.pools)
                    {
                        quotes
                            .rune_summary(context.runes, world, pools, actor)
                            .can_afford(&price, 0)
                    } else {
                        self.legends.can_afford_box_for(
                            context.runes,
                            world,
                            pools,
                            actor,
                            &price,
                            scope,
                        )
                    };
                    affordable.then(CostBundle::default)
                } else {
                    self.legends.quote_box_for(
                        context.runes,
                        world,
                        pools,
                        actor,
                        &price,
                        scope,
                        Some(source),
                    )
                }
            };
            if is_listing && let Some(paid) = ordinary(world, context.pools) {
                return Ok::<_, DeploymentError>(Some((price, paid, false)));
            }
            let scratch;
            let preview = match (preview_scoped, quote.listing()) {
                (false, _) => None,
                (true, Some(quotes)) if !quotes.has_legend_resources => None,
                (true, Some(quotes)) => quotes.preview(scope, &price, || {
                    self.preview_scoped_credits(
                        context,
                        priority,
                        actor,
                        scope,
                        &price,
                        preview_instructed,
                    )
                })?,
                (true, None) => {
                    scratch = self.preview_scoped_credits(
                        context,
                        priority,
                        actor,
                        scope,
                        &price,
                        preview_instructed,
                    )?;
                    scratch.as_ref()
                }
            };
            let mut paid = if is_listing {
                preview.and_then(|pools| ordinary(world, pools))
            } else {
                ordinary(world, context.pools)
                    .or_else(|| preview.and_then(|pools| ordinary(world, pools)))
            };
            if paid.is_none()
                && let Some(pools) = preview
            {
                let choices = self.legends.funded_options(
                    world,
                    pools,
                    priority,
                    actor,
                    context.board,
                    Some(scope),
                )?;
                paid = self.legends.preview_exchange(
                    world,
                    pools,
                    actor,
                    context.board,
                    scope.during_showdown,
                    &choices,
                    ordinary,
                )?;
            }
            Ok::<_, DeploymentError>(paid.map(|paid| (price, paid, preview.is_some())))
        };
        let (cost, mut costs, scoped_payment, object_cost) =
            if let Some(objects) = board_object_cost {
                let preview_scoped = quote.previews_resources() || preview_instructed;
                self.quote_object_price(
                    context,
                    spec.expect("declared object cost"),
                    choice,
                    objects,
                    cost,
                    |cost| price_box(cost, preview_scoped),
                )?
            } else {
                let (cost, costs, scoped) =
                    price_box(cost, quote.previews_resources() || preview_instructed)?
                        .ok_or(DeploymentError::Unaffordable)?;
                (cost, costs, scoped, None)
            };

        // Non-standard costs follow the final discounted box, even for a
        // free instructed play. Keep the signed component in the receipt.
        if let Some((fee, resource)) = experience {
            if context.pools.amount(actor, resource).unwrap_or_default() < fee.remaining {
                return Err(DeploymentError::Unaffordable);
            }
            if !is_listing {
                costs.stages.push(vec![Payment::Component {
                    id: fee.component,
                    bundle: CostBundle {
                        stages: vec![vec![Payment::Spend {
                            payer: actor,
                            resource,
                            amount: fee.remaining,
                        }]],
                    },
                }]);
            }
        }
        if let Some(mut fee) = acceleration {
            fee.cap_at_payment(&cost)?;
            if !is_listing {
                fee.mark_payment(&mut costs, &self.legends)?;
            }
        }
        if let Some(fee) = optional_payment.as_mut() {
            fee.cap_at_payment(&cost)
                .map_err(|_| DeploymentError::InvalidOptionalPayment)?;
        }
        if let Some(fee) = optional_payment
            && !is_listing
        {
            fee.mark_payment(&mut costs, &self.legends)
                .map_err(|_| DeploymentError::InvalidOptionalPayment)?;
        }
        let chain = self
            .zones
            .owned(actor, SeatZone::Chain)
            .ok_or(DeploymentError::InvalidSource)?;
        let power = cost.power.total();
        Ok(DeploymentPlan {
            instructed: instruction.map(|(instruction, _)| StagedRoute {
                instruction,
                acceleration: quote.acceleration().expect("instructed quote"),
            }),
            request: PlayRequest {
                actor,
                source,
                grant: PlayGrant {
                    origin_kinds: if is_listing {
                        Vec::new()
                    } else {
                        vec![origin_kind]
                    },
                    timing: timing_id,
                    delivery: if instructed {
                        Delivery::DeferredInPlace
                    } else {
                        Delivery::Queued { zone: chain }
                    },
                },
                modes: Vec::new(),
                targets: Vec::new(),
                costs,
            },
            origin,
            kind,
            extra_destination,
            equipment,
            timing,
            definition: id,
            orientation,
            energy: cost.energy,
            power,
            scoped_payment,
            optional_fee,
            optional_calm_paid: optional_fee
                .filter(|fee| elect_optional && fee.domain.is_some())
                .map(|fee| fee.remaining),
            object_cost,
        })
    }

    fn preview_scoped_credits<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        actor: SeatId,
        scope: SpendContext,
        cost: &BoxCost,
        instructed_payment: bool,
    ) -> Result<Option<ResourcePools>, DeploymentError> {
        if !context.board.has_legend_resources(context.world) {
            return Ok(None);
        }
        let (needs_energy, needs_power) = scoped_credit_needs(cost);
        if !needs_energy && !needs_power {
            return Ok(None);
        }
        let mut actions = if instructed_payment {
            self.legends
                .payment_options(context.world, actor, context.board, Some(scope))?
        } else {
            self.legends
                .options(context.world, priority, actor, context.board, Some(scope))?
        };
        actions.retain(|&action| {
            (!instructed_payment
                || action.banish.is_none()
                    && matches!(
                        action.value(),
                        crate::legend_resources::ActivationCredit::Fixed(_)
                    ))
                && self
                    .legends
                    .useful(context.world, action, needs_energy, needs_power)
        });
        Ok(self
            .legends
            .preview_credits(context.world, context.pools, actor, &actions)?)
    }

    /// Reject unimplemented or executable resolution bodies. Ambient abilities
    /// are installed or captured by the host's existing entry and trigger hooks.
    pub(crate) fn check_slots(
        pack: &ArchivedGamePack,
        card: CardDefId,
        start: u32,
        len: u32,
    ) -> Result<(bool, bool), DeploymentError> {
        let unsupported = || DeploymentError::Unsupported(card);
        let end = start
            .checked_add(len)
            .filter(|end| *end as usize <= pack.bytecode.slots.len())
            .ok_or_else(unsupported)?;
        let mut can_inherit_default = false;
        let mut equipment = false;
        for index in start..end {
            let slot = &pack.bytecode.slots[index as usize];
            match slot.status {
                ArchivedSlotStatus::BaseRules => can_inherit_default = true,
                ArchivedSlotStatus::Unimplemented => return Err(unsupported()),
                ArchivedSlotStatus::Executable if matches!(slot.kind, ArchivedSlotKind::Effect) => {
                    let program = RuleProgram::new(pack, index).map_err(|_| unsupported())?;
                    let tag = program.root().ok_or_else(unsupported)?.tag.to_native();
                    if ![symbol_tag("activated"), symbol_tag("triggered")].contains(&tag) {
                        let operation = pack_symbol(
                            pack,
                            "dialect_op",
                            crate::duel::dynamic_battlefield::ADD_BATTLEFIELD,
                        )
                        .and_then(|index| u16::try_from(index).ok())
                        .ok_or_else(unsupported)?;
                        if !matches!(
                            tcg_ir::vm::single_dialect_invocation(pack, program, operation)
                                .map_err(|_| unsupported())?
                                .as_deref(),
                            Some([tcg_ir::vm::Immediate::Card(_)])
                        ) {
                            return Err(unsupported());
                        }
                    }
                    equipment |= tag == symbol_tag("activated")
                        && slot.binding.as_ref().is_some_and(|binding| {
                            pack.strings[binding.to_native() as usize].as_str() == "rules-equip"
                        });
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
        Ok((can_inherit_default, equipment))
    }
}

#[derive(Clone)]
pub(crate) struct DeploymentPlan {
    instructed: Option<StagedRoute>,
    request: PlayRequest,
    origin: ZoneId,
    kind: DeploymentKind,
    extra_destination: bool,
    equipment: bool,
    timing: Timing,
    definition: CardDefId,
    orientation: u8,
    energy: u32,
    power: u32,
    scoped_payment: bool,
    optional_fee: Option<OptionalUnitFee>,
    optional_calm_paid: Option<u32>,
    object_cost: Option<Vec<ObjectOption>>,
}

fn printed_deploy(card: &ArchivedCardDef, keyword: u8) -> bool {
    card.keyword_mask
        .get(usize::from(keyword / 64))
        .is_some_and(|mask| mask.to_native() & (1 << (keyword % 64)) != 0)
}

fn extra_unit_destination(
    context: &DeploymentContext<'_, impl DeploymentState>,
    choice: DeploymentChoice,
    controller: Option<SeatId>,
    grant: ExtraPlayDestinationRef<'_>,
) -> bool {
    let world = &*context.world;
    if world
        .zone(choice.destination)
        .is_none_or(|zone| u32::from(zone.kind) != grant.zone_kind.id)
    {
        return false;
    }
    let (card_type, require_presence) = match grant.rule {
        ExtraDestinationRule::ActorAttacking => {
            return context.board.is_attacking(choice.actor, choice.destination);
        }
        ExtraDestinationRule::UncontrolledWithout(kind) if controller.is_none() => (kind, false),
        ExtraDestinationRule::OpponentWith(kind)
            if controller.is_some_and(|seat| seat != choice.actor) =>
        {
            (kind, true)
        }
        _ => return false,
    };
    destination_has_type(context, choice.destination, card_type.id) == Some(require_presence)
}

// CR 740.2.a counts only units friendly to the one being checked.
pub(crate) fn lone_enemy_at(
    world: &WorldState,
    host: &impl ExprHost,
    actor: SeatId,
    destination: ZoneId,
    unit_type: u32,
) -> bool {
    world.members(destination).is_some_and(|members| {
        members
            .iter()
            .filter_map(|&id| world.bind_entity(id))
            .filter(|&unit| {
                host.has_card_type(unit, unit_type) == Some(true)
                    && host.controller(unit).is_some_and(|player| player != actor)
            })
            .take(2)
            .count()
            == 1
    })
}

fn destination_has_type(
    context: &DeploymentContext<'_, impl DeploymentState>,
    destination: ZoneId,
    card_type: u32,
) -> Option<bool> {
    let world = &*context.world;
    let view = context.board.expressions(world);
    world.members(destination).and_then(|members| {
        members.iter().try_fold(false, |occupied, &id| {
            let entity = world.bind_entity(id)?;
            view.has_card_type(entity, card_type)
                .map(|matches| occupied || matches)
        })
    })
}

fn timed_destination_with_presence(
    world: &WorldState,
    view: &impl ExprHost,
    choice: DeploymentChoice,
    grant: TimedPlayDestinationRef<'_>,
) -> bool {
    world
        .zone(choice.destination)
        .is_some_and(|zone| u32::from(zone.kind) == grant.zone_kind.id)
        && world.members(choice.destination).is_some_and(|members| {
            members
                .iter()
                .filter_map(|&id| world.bind_entity(id))
                .any(|entity| {
                    (grant.any_controller || view.controlled_by(entity, choice.actor) == Some(true))
                        && view.has_card_type(entity, grant.card_type.id) == Some(true)
                })
        })
}

fn scoped_credit_needs(cost: &BoxCost) -> (bool, bool) {
    (cost.energy > 0, cost.power.total() > 0)
}

/// Resource offers depend on the current board, payment purpose, and requested resource kinds.
/// Keep them only while discovering options for one immutable priority position.
struct ListingQuotes {
    credits: [OnceCell<Option<ResourcePools>>; 8],
    rebates: OnceCell<u32>,
    rune_summary: OnceCell<crate::resources::RuneSummary>,
    has_local_play_costs: bool,
    has_restricted_credit: bool,
    has_legend_resources: bool,
}

impl ListingQuotes {
    #[inline]
    fn rune_summary(
        &self,
        runes: &RuneRules,
        world: &WorldState,
        pools: &ResourcePools,
        actor: SeatId,
    ) -> &crate::resources::RuneSummary {
        self.rune_summary
            .get_or_init(|| crate::resources::RuneSummary::read(runes, world, pools, actor))
    }

    fn preview(
        &self,
        scope: SpendContext,
        cost: &BoxCost,
        build: impl FnOnce() -> Result<Option<ResourcePools>, DeploymentError>,
    ) -> Result<Option<&ResourcePools>, DeploymentError> {
        let (energy, power) = scoped_credit_needs(cost);
        let index = 4 * usize::from(scope.purpose == SpendPurpose::GearPlay)
            + 2 * usize::from(energy)
            + usize::from(power);
        let slot = &self.credits[index];
        if let Some(available) = slot.get() {
            return Ok(available.as_ref());
        }
        let available = build()?;
        Ok(slot.get_or_init(|| available).as_ref())
    }
}

#[derive(Clone, Copy)]
enum ScopedQuote<'a> {
    Held,
    Preview,
    Listing {
        acceleration: DeploymentAcceleration,
        quotes: &'a ListingQuotes,
    },
    Selected {
        preview: bool,
        acceleration: DeploymentAcceleration,
    },
    Instructed {
        instruction: UnitPlayInstruction,
        staged: bool,
        acceleration: DeploymentAcceleration,
    },
}

impl<'a> ScopedQuote<'a> {
    const fn selected(preview: bool, acceleration: Option<DeploymentAcceleration>) -> Self {
        match acceleration {
            Some(acceleration) => Self::Selected {
                preview,
                acceleration,
            },
            None if preview => Self::Preview,
            None => Self::Held,
        }
    }

    const fn acceleration(self) -> Option<DeploymentAcceleration> {
        match self {
            Self::Listing { acceleration, .. }
            | Self::Selected { acceleration, .. }
            | Self::Instructed { acceleration, .. } => Some(acceleration),
            Self::Held | Self::Preview => None,
        }
    }

    const fn previews_resources(self) -> bool {
        matches!(
            self,
            Self::Preview | Self::Listing { .. } | Self::Selected { preview: true, .. }
        )
    }

    const fn listing(self) -> Option<&'a ListingQuotes> {
        match self {
            Self::Listing { quotes, .. } => Some(quotes),
            _ => None,
        }
    }
}

/// Optional fees elected with a deployment destination. The destination
/// bit is independent of the acceleration fee and its possible discounts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum DeploymentAcceleration {
    Declined = 0,
    Experience = 1 << 13,
    Printed = crate::ballots::ACCELERATE,
    RebateEnergy = crate::ballots::ACCELERATE | (1 << 4),
    RebatePower = crate::ballots::ACCELERATE | (1 << 5),
    RebateBoth = crate::ballots::ACCELERATE | (1 << 4) | (1 << 5),
    Alternate = 1 << 7,
    AlternatePrinted = Self::Alternate as u16 | Self::Printed as u16,
    AlternateRebateEnergy = Self::Alternate as u16 | Self::RebateEnergy as u16,
    AlternateRebatePower = Self::Alternate as u16 | Self::RebatePower as u16,
    AlternateRebateBoth = Self::Alternate as u16 | Self::RebateBoth as u16,
    DestinationAlternatePrinted =
        crate::ballots::UNIT_DESTINATION_FEE | Self::AlternatePrinted as u16,
    DestinationAlternateRebateEnergy =
        crate::ballots::UNIT_DESTINATION_FEE | Self::AlternateRebateEnergy as u16,
    DestinationAlternateRebatePower =
        crate::ballots::UNIT_DESTINATION_FEE | Self::AlternateRebatePower as u16,
    DestinationAlternateRebateBoth =
        crate::ballots::UNIT_DESTINATION_FEE | Self::AlternateRebateBoth as u16,
    DestinationAlternate = crate::ballots::UNIT_DESTINATION_FEE | Self::Alternate as u16,
    Destination = crate::ballots::UNIT_DESTINATION_FEE,
    DestinationPrinted = crate::ballots::UNIT_DESTINATION_FEE | Self::Printed as u16,
    DestinationRebateEnergy = crate::ballots::UNIT_DESTINATION_FEE | Self::RebateEnergy as u16,
    DestinationRebatePower = crate::ballots::UNIT_DESTINATION_FEE | Self::RebatePower as u16,
    DestinationRebateBoth = crate::ballots::UNIT_DESTINATION_FEE | Self::RebateBoth as u16,
}

impl DeploymentAcceleration {
    pub(crate) const fn choices(rebates: u32) -> &'static [Self] {
        match rebates {
            0 => &[Self::Printed],
            1 => &[Self::RebateEnergy, Self::RebatePower],
            _ => &[Self::RebateBoth],
        }
    }

    pub const fn from_flags(flags: u16) -> Option<Self> {
        let mode = match flags & !crate::ballots::UNIT_DESTINATION_FEE {
            flags if flags == Self::Alternate as u16 => Some(Self::Alternate),
            flags if flags == Self::AlternatePrinted as u16 => Some(Self::AlternatePrinted),
            flags if flags == Self::AlternateRebateEnergy as u16 => {
                Some(Self::AlternateRebateEnergy)
            }
            flags if flags == Self::AlternateRebatePower as u16 => Some(Self::AlternateRebatePower),
            flags if flags == Self::AlternateRebateBoth as u16 => Some(Self::AlternateRebateBoth),
            flags if flags == Self::Declined as u16 => Some(Self::Declined),
            flags if flags == Self::Experience as u16 => Some(Self::Experience),
            flags if flags == Self::Printed as u16 => Some(Self::Printed),
            flags if flags == Self::RebateEnergy as u16 => Some(Self::RebateEnergy),
            flags if flags == Self::RebatePower as u16 => Some(Self::RebatePower),
            flags if flags == Self::RebateBoth as u16 => Some(Self::RebateBoth),
            _ => None,
        };
        match mode {
            Some(mode) if flags & crate::ballots::UNIT_DESTINATION_FEE != 0 => {
                Some(mode.with_destination_fee())
            }
            _ => mode,
        }
    }

    const fn has_destination_fee(self) -> bool {
        self as u16 & crate::ballots::UNIT_DESTINATION_FEE != 0
    }

    const fn with_alternate(self) -> Self {
        match self {
            Self::Declined => Self::Alternate,
            Self::Printed => Self::AlternatePrinted,
            Self::RebateEnergy => Self::AlternateRebateEnergy,
            Self::RebatePower => Self::AlternateRebatePower,
            Self::RebateBoth => Self::AlternateRebateBoth,
            mode => mode,
        }
    }

    const fn with_destination_fee(self) -> Self {
        match self {
            Self::Alternate => Self::DestinationAlternate,
            Self::AlternatePrinted => Self::DestinationAlternatePrinted,
            Self::AlternateRebateEnergy => Self::DestinationAlternateRebateEnergy,
            Self::AlternateRebatePower => Self::DestinationAlternateRebatePower,
            Self::AlternateRebateBoth => Self::DestinationAlternateRebateBoth,
            Self::Declined => Self::Destination,
            Self::Printed => Self::DestinationPrinted,
            Self::RebateEnergy => Self::DestinationRebateEnergy,
            Self::RebatePower => Self::DestinationRebatePower,
            Self::RebateBoth => Self::DestinationRebateBoth,
            mode => mode,
        }
    }

    const fn entry_fee(self) -> Self {
        match self {
            Self::Alternate | Self::DestinationAlternate => Self::Declined,
            Self::AlternatePrinted | Self::DestinationAlternatePrinted => Self::Printed,
            Self::AlternateRebateEnergy | Self::DestinationAlternateRebateEnergy => {
                Self::RebateEnergy
            }
            Self::AlternateRebatePower | Self::DestinationAlternateRebatePower => Self::RebatePower,
            Self::AlternateRebateBoth | Self::DestinationAlternateRebateBoth => Self::RebateBoth,
            Self::Destination => Self::Declined,
            Self::DestinationPrinted => Self::Printed,
            Self::DestinationRebateEnergy => Self::RebateEnergy,
            Self::DestinationRebatePower => Self::RebatePower,
            Self::DestinationRebateBoth => Self::RebateBoth,
            mode => mode,
        }
    }

    pub const fn elected(self) -> bool {
        self as u16 & crate::ballots::ACCELERATE != 0
    }

    pub const fn rebated_price(self) -> Option<[u32; 2]> {
        match self.entry_fee() {
            Self::RebateEnergy => Some([0, 1]),
            Self::RebatePower => Some([1, 0]),
            Self::RebateBoth => Some([0, 0]),
            _ => None,
        }
    }

    fn adjust(self, rebates: u32, fee: &mut DeploymentFee) -> Result<(), DeploymentError> {
        if !Self::choices(rebates).contains(&self) {
            return Err(DeploymentError::UnavailableAccelerate);
        }
        if self == Self::Printed {
            return Ok(());
        }
        let Some((_, power)) = fee.power.as_mut() else {
            return Err(DeploymentError::UnavailableAccelerate);
        };
        if fee.energy != 1 || *power != 1 {
            return Err(DeploymentError::UnavailableAccelerate);
        }
        fee.energy = u32::from(matches!(self, Self::RebatePower));
        *power = u32::from(matches!(self, Self::RebateEnergy));
        Ok(())
    }
}

pub(crate) enum InstructedCommit {
    Paid(ChainId),
    Object(DeploymentObjectBallot),
}

/// Keep the granted box and optional fee locked through a second-stage
/// object payment, even when a replacement effect suspends that payment.
#[derive(Clone, Copy)]
struct StagedRoute {
    instruction: UnitPlayInstruction,
    acceleration: DeploymentAcceleration,
}

impl StagedRoute {
    fn quote(self) -> ScopedQuote<'static> {
        ScopedQuote::Instructed {
            instruction: self.instruction,
            staged: true,
            acceleration: self.acceleration,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct UnitPlayInstruction {
    pub source: ZoneId,
    pub location: InstructedLocation,
    pub payment: InstructedPayment,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum InstructedLocation {
    ControlledSites(Option<ZoneId>),
    Normal,
    Base,
    Battlefields,
    OriginalOrBase(ZoneId),
    NormalOrSite(ZoneId),
    Fixed(ZoneId),
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum InstructedPayment {
    ReduceEnergy(u32),
    Printed,
    WaiveEnergy,
    Free,
    IgnoreAll,
    SinglePower(RuneDomain),
    AnyPower,
}

fn deployment_scope<T>(kind: DeploymentKind, priority: &Priority<T>) -> SpendContext {
    let purpose = match kind {
        DeploymentKind::Unit => SpendPurpose::UnitPlay,
        DeploymentKind::Gear => SpendPurpose::GearPlay,
    };
    SpendContext::from_priority(purpose, priority)
}

fn validate_default(
    spec: &PlaySpecRef<'_>,
    origin: u8,
    eval: &EvalContext<'_, '_, impl ExprHost>,
    instructed: bool,
) -> Result<Timing, DeploymentError> {
    let unsupported = || DeploymentError::Unsupported(spec.card);
    let grant = spec.default.as_ref().ok_or_else(unsupported)?;
    if !spec.targets.is_empty()
        || spec.modes.is_some()
        || spec.chain_target.is_some()
        || spec.ordered_pair.is_some()
        || spec.declared_zone.is_some()
        || grant.target_filter.is_some()
        || grant.exit_replacement.is_some()
        || !matches!(grant.duration, GrantDurationRef::Static)
    {
        return Err(unsupported());
    }
    if !instructed
        && !grant
            .origin_zones
            .iter()
            .any(|zone| zone.id == u32::from(origin))
    {
        return Err(DeploymentError::InvalidSource);
    }
    if (!instructed
        || grant
            .id
            .is_some_and(|id| id.value == "always_check_condition"))
        && let Some(condition) = grant.condition
        && !eval.bool(condition.index).map_err(VmError::from)?
    {
        return Err(DeploymentError::InvalidSource);
    }
    match grant.timing {
        TimingRef::Inherit => Ok(Timing::Main),
        TimingRef::Named(symbol) if symbol.name == "own_main_priority" => Ok(Timing::Main),
        TimingRef::Named(symbol) if symbol.name == "reaction" => Ok(Timing::Reaction),
        _ => Err(unsupported()),
    }
}

fn default_reaction(spec: &PlaySpecRef<'_>) -> bool {
    spec.default.as_ref().is_some_and(
        |grant| matches!(grant.timing, TimingRef::Named(symbol) if symbol.name == "reaction"),
    )
}

fn orientation_code(orientation: Orientation, card: CardDefId) -> Result<u8, DeploymentError> {
    match orientation {
        Orientation::Ready => Ok(READY),
        Orientation::Exhausted => Ok(EXHAUSTED),
        _ => Err(DeploymentError::Unsupported(card)),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct OptionalUnitFee {
    component: u32,
    experience: Option<ResourceId>,
    remaining: u32,
    domain: Option<RuneDomain>,
}

impl OptionalUnitFee {
    fn payment(self) -> DeploymentFee {
        DeploymentFee {
            id: self.component,
            energy: if self.domain.is_none() {
                self.remaining
            } else {
                0
            },
            power: self
                .domain
                .filter(|_| self.remaining > 0)
                .map(|domain| (Some(domain), self.remaining)),
        }
    }
}

fn read_optional_unit_fee(
    spec: &PlaySpecRef<'_>,
    eval: &EvalContext<'_, '_, impl ExprHost>,
    runes: &RuneRules,
    remaining: u32,
) -> Result<OptionalUnitFee, DeploymentError> {
    let unsupported = || DeploymentError::Unsupported(spec.card);
    let [fee] = spec.repeat_costs.as_slice() else {
        return Err(unsupported());
    };
    let [stage] = fee.cost.stages.as_slice() else {
        return Err(unsupported());
    };
    let [
        PaymentRef::Resource {
            payer: None,
            resource,
            amount,
        },
    ] = stage.payments.as_slice()
    else {
        return Err(unsupported());
    };
    if fee.max_repetitions != 1
        || fee.condition.is_some()
        || fee.extra_mode_selections != 0
        || fee.extra_resolutions != 0
        || spec.entry_after_cost.is_some()
    {
        return Err(unsupported());
    }
    let signed =
        u32::try_from(eval.int(amount.index).map_err(VmError::from)?).map_err(|_| unsupported())?;
    let domain = RuneDomain::ALL
        .into_iter()
        .find(|&domain| resource.id == u32::from(runes.power(domain).0));
    let remaining = match fee.id.value {
        OPTIONAL_EXPERIENCE if resource.name == "experience" && signed > 0 => signed,
        OPTIONAL_CALM if domain == Some(RuneDomain::Calm) && signed == 1 && remaining <= 1 => {
            remaining
        }
        OPTIONAL_POWER if domain.is_some() && signed > 0 => signed,
        OPTIONAL_ENERGY | PRINTED_ENTRY_COST
            if resource.id == u32::from(runes.energy().0) && signed > 0 =>
        {
            signed
        }
        _ => return Err(DeploymentError::InvalidOptionalPayment),
    };
    Ok(OptionalUnitFee {
        component: fee.id.index,
        experience: (fee.id.value == OPTIONAL_EXPERIENCE).then_some(ResourceId(resource.id as u8)),
        remaining,
        domain,
    })
}

struct DeploymentFee {
    id: u32,
    energy: u32,
    // A fee can be absent, domain-specific or Rainbow.
    power: Option<(Option<RuneDomain>, u32)>,
}

fn accelerate_cost(
    spec: &PlaySpecRef<'_>,
    eval: &EvalContext<'_, '_, impl ExprHost>,
    runes: &RuneRules,
) -> Result<(u8, DeploymentFee), DeploymentError> {
    let unavailable = || DeploymentError::UnavailableAccelerate;
    let entry = spec.entry_after_cost.ok_or_else(unavailable)?;
    let price = spec
        .repeat_costs
        .iter()
        .find(|repeat| repeat.id == entry.cost)
        .ok_or_else(unavailable)?;
    if (!matches!(price.id.value, "accelerate" | "optional_ready") && !price.cost.stages.is_empty())
        || price.max_repetitions != 1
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
    let mut fee = DeploymentFee {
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
                Some((known, _)) if known != Some(domain) => return Err(unavailable()),
                Some((_, prior)) => prior,
                None => 0,
            };
            fee.power = Some((
                Some(domain),
                prior.checked_add(amount).ok_or_else(unavailable)?,
            ));
        }
    }
    Ok((orientation_code(entry.orientation, spec.card)?, fee))
}

impl DeploymentFee {
    fn granted_accelerate(
        pack: &ArchivedGamePack,
        card: &ArchivedCardDef,
        component: Option<u32>,
    ) -> Result<Self, DeploymentError> {
        // The Accelerate symbol follows the unit's sole domain, or Rainbow
        // for a domainless or multi-domain unit (Radiance FAQ).
        let domain = match crate::resources::printed_domains(pack, card).as_deref() {
            Some([label]) => RuneDomain::ALL
                .into_iter()
                .find(|domain| domain.name() == *label),
            _ => None,
        };
        Ok(Self {
            id: component.ok_or(DeploymentError::UnavailableAccelerate)?,
            energy: 1,
            power: Some((domain, 1)),
        })
    }

    fn add_to(&self, cost: &mut BoxCost) -> Result<(), DeploymentError> {
        let unavailable = || DeploymentError::UnavailableAccelerate;
        cost.energy = cost
            .energy
            .checked_add(self.energy)
            .ok_or_else(unavailable)?;
        if let Some((domain, extra)) = self.power
            && extra != 0
        {
            let Some(domain) = domain else {
                cost.power.adjust_rainbow(extra, 0);
                return Ok(());
            };
            match &mut cost.power {
                PowerRequirement::None => {
                    cost.power = PowerRequirement::OneOf {
                        amount: extra,
                        domains: crate::resources::DomainList::single(domain),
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
        if let Some((domain, taken)) = &mut self.power
            && *taken != 0
        {
            let Some(domain) = domain else {
                *taken = (*taken).min(cost.power.rainbow());
                return Ok(());
            };
            match &cost.power {
                PowerRequirement::None => *taken = 0,
                PowerRequirement::OneOf { amount, domains }
                | PowerRequirement::Adjusted {
                    printed: amount,
                    domains,
                    ..
                } if domains.as_slice() == [*domain] => *taken = (*taken).min(*amount),
                _ => return Err(DeploymentError::UnavailableAccelerate),
            }
        }
        Ok(())
    }

    fn mark_payment(
        self,
        bundle: &mut CostBundle,
        legends: &LegendResources<'_>,
    ) -> Result<(), DeploymentError> {
        if bundle.stages.is_empty() && self.energy == 0 && self.power.is_none() {
            bundle.stages.push(Vec::new());
        }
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
            let remaining = if legends.is_energy(*resource) {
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
