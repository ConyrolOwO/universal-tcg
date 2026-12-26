//! Archived default-route spells and their Chain entry receipts.

mod alternate_origin;
pub(crate) mod buff_payment;
mod chain_choice;
mod concealed;
mod instructed_replay;
mod modal;
mod modal_cost;
mod object_cost;
mod opponent;
mod ordered_strikes;
pub(crate) mod remake;
mod repeat_choice;
mod resource_choice;
mod stat_budget;
mod target_payment;
mod target_repair;
mod zone_first;
pub(crate) use chain_choice::ChainSpellProgress;
pub use chain_choice::{ChainSpellBallot, ChainSpellStage, SELECT_CHAIN_SPELL};
pub use stat_budget::SpellTargetBudget;
pub(crate) use target_repair::{SpellTargetRepair, TargetRepairSelection};
pub use zone_first::{PreparedZoneFirst, SPELL_CHOOSE_ZONE, ZoneFirstBallot, ZoneFirstProgress};
mod target_origin;
#[cfg(test)]
mod tests;

pub(crate) use instructed_replay::InstructedReplay;
pub use instructed_replay::InstructedSpellPermission;
pub use modal::{
    PreparedModalSpell, SPELL_MODE_ACTION, SPELL_MODE_FEE_ACTION, SPELL_MODE_TARGET_ACTION,
    SpellModalBallot, SpellModalProgress, SpellModalResponse, SpellModalStage,
};
pub use object_cost::{
    PaidSpellObject, PendingSpellDestroy, PreparedObjectSpell, SPELL_OBJECT_COST_ACTION,
    SpellObjectAction, SpellObjectBallot, SpellObjectPayment, SpellObjectResponse,
};
pub use opponent::{SpellOpponentBallot, SpellOpponentResponse};
pub(crate) use ordered_strikes::OrderedFee;
pub(crate) use ordered_strikes::printed_deflect;
pub use ordered_strikes::{
    ORDERED_DEFLECT_COMPONENT, OrderedStrikeBallot, OrderedStrikeGroupResponse,
    OrderedStrikeOption, OrderedStrikeProgress, OrderedStrikeResponse, PreparedOrderedStrike,
    SELECT_ORDERED_DESTINATION, SKIP_ORDERED_TARGET,
};
pub use repeat_choice::{
    PreparedRepeatedSpell, RepeatDecision, SPELL_REPEAT_PAY_ACTION, SPELL_REPEAT_SKIP_ACTION,
    SpellRepeatBallot, SpellRepeatProgress, SpellRepeatResponse, SpellRepeatStep,
    SpellRepeatTargets,
};
pub use resource_choice::{
    CONTINUE_SPELL_PAYMENT, SpellResourceBallot, SpellResourceOption, SpellResourceResponse,
    SpellResourceSelection,
};

use std::{
    collections::BTreeMap,
    fmt,
    num::NonZeroU32,
    ops::Range,
    sync::{Arc, OnceLock},
};

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState, ZoneId,
    choice::ChoiceSchema,
    concealed::ConcealedRecord,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
    play::{
        self, CheckedGroup, CheckedTargets, CostBundle, Delivery, FizzlePolicy, GroupInvalidPolicy,
        PaidPlay, PaymentContext, PaymentReceipt, PlayError, PlayGrant, PlayPolicy, PlayRequest,
        ResourcePools, TargetSelection,
    },
};
use tcg_ir::{
    RuleProgram,
    activation_spec::{ActivationSpecError, ActivationSpecRef, read_activation_spec},
    eval::{EvalContext, ExprHost},
    play_spec::{
        CostOverrideRef, GrantDurationRef, PaymentRef, PlayGrantRef, PlaySpecError, PlaySpecRef,
        RevealTargetScope, TimingRef,
        chain_target::{ChainEntryKind, ChainResolution, ChainTargetChoice, FinalizedChainItem},
        read_play_spec,
    },
    vm::{Bindings, Origin, TargetBindings, Vm, VmError, VmIntent},
};
use tcg_pack::{
    ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus, game_pack::ArchivedCardDef, symbol_tag,
};

use crate::{
    has_type,
    legend_resources::{
        LegendResourceError, LegendResources, SpendContext, SpendPurpose, SpendingScope,
    },
    local_play_costs::{LocalPlayCostError, LocalPlayCosts},
    pack_symbol,
    priority::{ChainEntry, ChainId, Priority, PriorityError, Timing, Window},
    resources::{BoxCost, PowerRequirement, ResourceError, RuneRules, printed_box},
    setup::{SeatZone, Zones},
};

/// Views used for live target predicates, continuous timing and cost effects.
pub trait SpellState {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's;

    /// Additional printed-price executions elected before declaring this card.
    fn paid_base_repeats(&self, _source: EntityRef) -> u16 {
        0
    }

    fn paid_fixed_repeat_fee(&self, _source: EntityRef) -> Option<(u16, BoxCost)> {
        None
    }

    fn permits_trash(&self, _world: &WorldState, _actor: SeatId) -> bool {
        false
    }

    fn permits_name(&self, _world: &WorldState, _actor: SeatId, _source: EntityRef) -> bool {
        true
    }

    fn has_named_plays(&self) -> bool {
        true
    }

    fn has_copy_layer(&self) -> bool {
        true
    }

    fn has_local_play_costs(&self, _world: &WorldState) -> bool {
        true
    }

    fn has_chosen_spell_costs(&self, _world: &WorldState) -> bool {
        true
    }

    fn has_unhandled_payment_sources(&self, _world: &WorldState) -> bool {
        true
    }

    fn has_legend_resources(&self, _world: &WorldState) -> bool {
        true
    }

    fn has_spell_cost_modifiers(&self, _world: &WorldState, _actor: SeatId) -> bool {
        true
    }

    fn may_upgrade_timing(&self, _world: &WorldState) -> bool {
        true
    }

    fn may_play_spell(&self, _actor: SeatId) -> bool {
        true
    }

    fn spell_exhaustion(&self, _source: EntityRef) -> Option<&[EntityRef]> {
        None
    }

    fn target_discount(&self, _source: EntityRef) -> Option<u16> {
        None
    }

    fn buff_election(&self, _actor: SeatId, _source: EntityRef) -> Option<Option<EntityRef>> {
        None
    }

    fn optional_cost_rebates(&self, _world: &WorldState, _actor: SeatId) -> u32 {
        0
    }

    fn repeat_energy_rebates(&self, _world: &WorldState, _actor: SeatId) -> u32 {
        0
    }

    fn instructed_spell(
        &self,
        _actor: SeatId,
        _source: EntityRef,
    ) -> Option<InstructedSpellPermission> {
        None
    }

    fn permits_banished(&self, _actor: SeatId, _source: EntityRef) -> bool {
        false
    }

    fn has_banished_permissions(&self) -> bool {
        true
    }

    fn has_temporary_flow(&self, _actor: SeatId, _source: EntityRef) -> bool {
        false
    }

    fn has_any_temporary_flow(&self) -> bool {
        true
    }

    fn effective_timing(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        timing: Timing,
    ) -> Timing {
        timing
    }

    fn adjust_printed_box(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        _cost: &mut BoxCost,
    ) {
    }

    /// Report a separately adjudicated resource choice before target declaration.
    fn needs_payment_choice(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        _cost: &BoxCost,
        _has_target: bool,
    ) -> bool {
        false
    }

    /// Supply the effective numeric Deflect contribution for a live target
    /// when the host tracks grants separately from the printed keyword.
    fn effective_deflect(
        &self,
        _world: &WorldState,
        _target: EntityRef,
        _keyword: u32,
    ) -> Option<u16> {
        None
    }

    /// Include conditional keyword grants that use live player resources.
    fn effective_deflect_with_pools(
        &self,
        world: &WorldState,
        _pools: &ResourcePools,
        target: EntityRef,
        keyword: u32,
    ) -> Option<u16> {
        self.effective_deflect(world, target, keyword)
    }

    /// Some Battlefield rules suppress the whole Deflect charge if any
    /// selected strike target is on that Battlefield.
    fn waives_ordered_deflect(&self, _world: &WorldState, _target: EntityRef) -> bool {
        false
    }

    fn waives_source_deflect(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
    ) -> bool {
        false
    }

    fn allows_hidden_reveal(&self, _world: &WorldState, _actor: SeatId, _site: ZoneId) -> bool {
        true
    }

    fn apply_combat_spell_cost(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _spell: EntityRef,
        _cost: &mut BoxCost,
    ) -> Result<(), VmError> {
        Ok(())
    }
}

pub struct SpellChoice<'a> {
    pub actor: SeatId,
    pub source: EntityRef,
    /// Chosen objects in the order of the archive's target declarations.
    pub targets: &'a [Vec<EntityRef>],
    pub chain_target: Option<ChainId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpellOrigin {
    Banish,
    Hand,
    InstructedHand,
    Trash,
    InstructedTrash,
    InstructedBanish,
    Concealed { site: ZoneId, private_zone: ZoneId },
}

impl SpellOrigin {
    pub(crate) fn instructed(self) -> bool {
        matches!(
            self,
            Self::InstructedHand | Self::InstructedTrash | Self::InstructedBanish
        )
    }

    fn locked_target_zone(self, spec: &PlaySpecRef<'_>) -> Option<ZoneId> {
        match self {
            Self::Concealed { site, .. }
                if spec.concealed.as_ref()?.target_scope == RevealTargetScope::LockedZone =>
            {
                Some(site)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellOption {
    pub actor: SeatId,
    pub source: EntityRef,
    pub origin: SpellOrigin,
    pub timing: Timing,
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpellGapReason {
    Declaration,
    PaymentChoice,
    TargetTax,
    TargetReselection,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellGap {
    pub source: EntityRef,
    pub reason: SpellGapReason,
}

/// Gaps describe discovered source cards, with legality left to their rule host.
#[derive(Debug, Default)]
pub struct SpellDiscovery {
    pub options: Vec<SpellOption>,
    pub gaps: Vec<SpellGap>,
}

pub enum SpellDeclaration {
    Ready(PreparedSpell),
    Chain(Box<ChainSpellBallot>),
    ZoneFirst(Box<ZoneFirstBallot>),
    Opponent(SpellOpponentBallot),
    Modal(SpellModalBallot),
    Target(SpellTargetBallot),
    Repeat(SpellRepeatBallot),
    Resources(SpellResourceBallot),
    Ordered(OrderedStrikeBallot),
    ObjectCost(SpellObjectBallot),
    ObjectTargets(Box<SpellRepeatTargets>),
    ObjectReady(PreparedObjectSpell),
}

/// A finalized ordinary declaration ready for the native commit and Chain.
#[derive(Clone)]
pub struct PreparedSpell {
    option: SpellOption,
    targets: Vec<Vec<EntityRef>>,
}

pub(crate) enum SpellExecutionStart {
    Fizzled,
    Ready(PreparedSpellExecution),
    Repair(SpellTargetRepair),
}

pub(crate) struct PreparedSpellExecution {
    mode: Option<u32>,
    targets: TargetBindings,
    chain_index: u16,
}

impl PreparedSpell {
    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub fn choice(&self) -> SpellChoice<'_> {
        SpellChoice {
            actor: self.option.actor,
            source: self.option.source,
            targets: &self.targets,
            chain_target: None,
        }
    }
}

pub const SPELL_TARGET_ACTION: u16 = 0x220;

pub struct SpellTargetResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

/// One declared target group, kept off the Chain until its actor answers.
#[derive(Clone)]
pub struct SpellTargetBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    schema: ChoiceSchema,
    budget: Option<SpellTargetBudget>,
    deflect_cap: Option<u32>,
    deflect_waivers: Vec<EntityRef>,
    requires_waiver: bool,
    payable_pairs: Option<Vec<[u16; 2]>>,
    actions: Vec<ActionSpec>,
}

// Both prefix search and final binding must use the same key space.
fn payable_pair_allowed(
    schema: ChoiceSchema,
    pairs: Option<&[[u16; 2]]>,
    [a, b]: [u16; 2],
) -> bool {
    let key = match schema {
        ChoiceSchema::Set { .. } => [a.min(b), a.max(b)],
        _ => [a, b],
    };
    pairs.is_none_or(|pairs| pairs.binary_search(&key).is_ok())
}

#[cfg(test)]
mod pair_key_tests {
    use super::*;
    #[test]
    fn ordered_payments_preserve_direction() {
        let pairs = Some([[0, 1]].as_slice());
        for (schema, reversed) in [
            (ChoiceSchema::Set { min: 2, max: 2 }, true),
            (ChoiceSchema::Ordered { min: 2, max: 2 }, false),
        ] {
            assert!(payable_pair_allowed(schema, pairs, [0, 1]));
            assert_eq!(payable_pair_allowed(schema, pairs, [1, 0]), reversed);
        }
    }
}

impl SpellTargetBallot {
    fn new(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        group: SpellTargetGroup,
    ) -> Self {
        Self {
            request,
            option,
            window,
            schema: group.schema,
            budget: group.budget,
            deflect_cap: group.deflect_cap,
            actions: group
                .candidates
                .iter()
                .map(|&target| ActionSpec {
                    kind: SPELL_TARGET_ACTION,
                    subject: Some(target),
                    cost_ref: group.deflect(target),
                    aux: group.weight(target),
                    ..ActionSpec::default()
                })
                .collect(),
            deflect_waivers: group.deflect_waivers,
            requires_waiver: group.requires_waiver,
            payable_pairs: group.payable_pairs,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub const fn budget(&self) -> Option<SpellTargetBudget> {
        self.budget
    }

    pub const fn deflect_cap(&self) -> Option<u32> {
        // A more expensive prefix can still be completed by a waiving target.
        // Only expose a linear cap when it applies to all legal selections.
        if self.deflect_waivers.is_empty() {
            self.deflect_cap
        } else {
            None
        }
    }

    /// Exact jointly payable pairs in projected candidate order, when available.
    pub(crate) fn accepts_payable_pair(&self, [a, b]: [u16; 2]) -> bool {
        payable_pair_allowed(self.schema, self.payable_pairs(), [a, b])
    }

    pub fn payable_pairs(&self) -> Option<&[[u16; 2]]> {
        self.payable_pairs.as_deref()
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.option.actor,
            schema: self.schema,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        seat: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<Vec<EntityRef>, SpellError> {
        let view = cache.observe_view();
        if seat != self.option.actor || view.viewer != seat {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        let visible = view
            .candidates
            .filter(|choices| {
                choices.len() == self.actions.len() && view.choice_schema == Some(self.schema)
            })
            .ok_or(SpellError::StaleDeclaration)?;
        if view
            .cards
            .first()
            .is_some_and(|card| cache.resolve_handle(world, card.handle).is_none())
        {
            return Err(SpellError::StaleDeclaration);
        }
        let indices: Vec<_> = (0..self.actions.len()).map(|index| index as u16).collect();
        if !self.schema.accepts_selection(&indices, response.options) {
            return Err(SpellError::WrongTargetShape);
        }
        if let [first, second] = response.options
            && !self.accepts_payable_pair([*first, *second])
        {
            return Err(SpellError::WrongTargetShape);
        }
        let tax = response
            .options
            .iter()
            .map(|&index| u32::from(self.actions[usize::from(index)].cost_ref))
            .sum::<u32>();
        if (self.requires_waiver || self.deflect_cap.is_some_and(|cap| tax > cap))
            && !response.options.iter().any(|&index| {
                self.actions[usize::from(index)]
                    .subject
                    .is_some_and(|target| self.deflect_waivers.contains(&target))
            })
        {
            return Err(SpellError::Unaffordable);
        }
        response
            .options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                visible
                    .get(index)
                    .filter(|choice| {
                        choice.kind == self.actions[index].kind
                            && choice.target.is_none()
                            && choice.cost_ref == self.actions[index].cost_ref
                            && choice.aux == self.actions[index].aux
                            && choice.flags == 0
                    })
                    .and_then(|choice| choice.subject)
                    .and_then(|handle| cache.resolve_handle(world, handle))
                    .filter(|&target| self.actions[index].subject == Some(target))
                    .ok_or(SpellError::StaleDeclaration)
            })
            .collect()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastSpell {
    /// Finalization is immutable. The active actor and current choices can change.
    pub finalized_by: SeatId,
    pub definition: CardDefId,
    pub paid: PaidPlay,
    pub(crate) announcement_facts: tcg_ir::play_spec::completed_play::PlayFacts,
    origin: SpellOrigin,
    exit_replacement: Option<SpellExit>,
    object_cost: Option<PaidSpellObject>,
    pub(crate) resolve_slot: u32,
    declared_player: Option<SeatId>,
    zone_first: Option<tcg_ir::play_spec::declared_zone::ZoneFirstChoice>,
    declared_zone: Option<tcg_ir::play_spec::declared_zone::DeclaredZoneChoice>,
    chain_target: Option<ChainTargetChoice>,
    extra_chain_targets: Vec<ChainTargetChoice>,
    execution_count: u16,
    base_repeats: u16,
    extra_zones: Vec<ExecutionZone>,
    declared_objects: Vec<EntityRef>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExecutionZone {
    First(tcg_ir::play_spec::declared_zone::ZoneFirstChoice),
    Declared(tcg_ir::play_spec::declared_zone::DeclaredZoneChoice),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SpellExit {
    Resolution(ZoneId),
    LeavesChain(ZoneId),
}

impl SpellExit {
    fn destination(self) -> ZoneId {
        match self {
            Self::Resolution(zone) | Self::LeavesChain(zone) => zone,
        }
    }
}

impl CastSpell {
    fn execution_zone(&self, index: u16) -> Option<ExecutionZone> {
        if index == 0 {
            self.zone_first
                .map(ExecutionZone::First)
                .or_else(|| self.declared_zone.map(ExecutionZone::Declared))
        } else {
            self.extra_zones.get(usize::from(index - 1)).copied()
        }
    }
    pub(crate) const fn base_repeats(&self) -> u16 {
        self.base_repeats
    }

    pub(crate) fn preselected_zone(&self) -> Option<ZoneId> {
        self.zone_first
            .map(|zone| zone.destination())
            .or_else(|| self.declared_zone.map(|zone| zone.destination()))
    }
    pub(crate) fn chain_target(&self, execution: u16) -> Option<ChainTargetChoice> {
        if execution == 0 {
            self.chain_target
        } else {
            self.extra_chain_targets
                .get(usize::from(execution - 1))
                .copied()
        }
    }

    pub const fn declared_player(&self) -> Option<SeatId> {
        self.declared_player
    }
    pub const fn origin(&self) -> SpellOrigin {
        self.origin
    }

    pub const fn object_cost(&self) -> Option<PaidSpellObject> {
        self.object_cost
    }

    pub const fn execution_count(&self) -> u16 {
        self.execution_count
    }

    /// Save a subsequent public target declaration for other spells that inspect this Chain item.
    pub fn record_target_declarations(&mut self, objects: &[EntityRef]) {
        self.declared_objects.extend_from_slice(objects);
    }
}

/// A match can use its own payload for units, abilities and triggers alongside spells.
pub trait SpellChainItem: From<CastSpell> {
    fn finalized(&self, id: ChainId, controller: SeatId) -> Option<FinalizedChainItem<'_>>;

    /// The physical object of a Card entry. Activated and triggered entries have no exit.
    fn physical_card(&self) -> Option<EntityRef>;

    /// Physical exit retained from the paid route when a counter ends it.
    fn exit_replacement(&self) -> Option<ZoneId> {
        None
    }
}

impl SpellChainItem for CastSpell {
    fn finalized(&self, id: ChainId, controller: SeatId) -> Option<FinalizedChainItem<'_>> {
        Some(FinalizedChainItem {
            id: id.get(),
            controller,
            card: self.definition,
            kind: ChainEntryKind::Card,
            declared_objects: &self.declared_objects,
        })
    }

    fn physical_card(&self) -> Option<EntityRef> {
        Some(self.paid.source)
    }

    fn exit_replacement(&self) -> Option<ZoneId> {
        match self.exit_replacement {
            Some(SpellExit::LeavesChain(zone)) => Some(zone),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CounterResult<C> {
    Unavailable,
    Prevented,
    Removed {
        entry: ChainEntry<C>,
        moved: Option<EntityRef>,
    },
}

#[derive(Debug)]
pub enum SpellError {
    ChooseDiscount {
        source: EntityRef,
        alternatives: Vec<(u16, u16)>,
    },
    Unsupported(CardDefId),
    MissingSymbol(&'static str),
    InvalidSource,
    WrongTargetShape,
    WrongTargetSeat,
    ExecutionIndex(u16),
    StaleDeclaration,
    NeedsRule(SpellGapReason),
    Unaffordable,
    Spec(PlaySpecError),
    Activation(ActivationSpecError),
    LegendResource(LegendResourceError),
    LocalPlayCost(LocalPlayCostError),
    Payment(PlayError),
    Priority(PriorityError),
    Resource(ResourceError),
    Vm(VmError),
}

impl fmt::Display for SpellError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(card) => write!(
                f,
                "spell {} needs another archived declaration path",
                card.0
            ),
            Self::MissingSymbol(name) => write!(f, "missing Riftbound archive symbol {name}"),
            Self::InvalidSource => f.write_str("spell source is outside its eligible zone"),
            Self::WrongTargetShape => f.write_str("spell targets do not match the declaration"),
            Self::WrongTargetSeat => f.write_str("spell target request belongs to another seat"),
            Self::ExecutionIndex(index) => {
                write!(f, "spell execution index {index} is unavailable")
            }
            Self::StaleDeclaration => f.write_str("spell declaration is no longer current"),
            Self::NeedsRule(reason) => write!(f, "spell declaration needs {reason:?} handling"),
            Self::ChooseDiscount { .. } => {
                f.write_str("choose the energy or power reduction after declaring targets")
            }
            Self::Unaffordable => f.write_str("insufficient resources for this spell"),
            Self::Spec(error) => error.fmt(f),
            Self::Activation(error) => error.fmt(f),
            Self::LegendResource(error) => error.fmt(f),
            Self::LocalPlayCost(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
            Self::Priority(error) => error.fmt(f),
            Self::Resource(error) => error.fmt(f),
            Self::Vm(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SpellError {}

impl From<PlaySpecError> for SpellError {
    fn from(error: PlaySpecError) -> Self {
        Self::Spec(error)
    }
}
impl From<ActivationSpecError> for SpellError {
    fn from(error: ActivationSpecError) -> Self {
        Self::Activation(error)
    }
}
impl From<LegendResourceError> for SpellError {
    fn from(error: LegendResourceError) -> Self {
        Self::LegendResource(error)
    }
}
impl From<PlayError> for SpellError {
    fn from(error: PlayError) -> Self {
        Self::Payment(error)
    }
}
impl From<PriorityError> for SpellError {
    fn from(error: PriorityError) -> Self {
        Self::Priority(error)
    }
}
impl From<ResourceError> for SpellError {
    fn from(error: ResourceError) -> Self {
        Self::Resource(error)
    }
}
impl From<VmError> for SpellError {
    fn from(error: VmError) -> Self {
        Self::Vm(error)
    }
}
impl From<WorldError> for SpellError {
    fn from(error: WorldError) -> Self {
        Self::Payment(error.into())
    }
}

static EMPTY_BINDINGS: Bindings = Bindings::new();
static EMPTY_TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone)]
pub struct Spells<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    cards: Arc<[SpellCardCache<'p>]>,
    spell_type: u32,
    unit_type: u32,
    hand_kind: u8,
    trash_kind: u8,
    timing_id: [u16; 3],
    action_keyword: u8,
    reaction_keyword: u8,
    deflect_keyword: u8,
    energy: u32,
    site_relation: Option<u32>,
    battlefield_kind: Option<u32>,
    object_disclosed: Option<u32>,
    local_damage_bonus: Option<u32>,
    payment_sources: BTreeMap<CardDefId, Vec<ActivationSpecRef<'p>>>,
    has_unhandled_payment_sources: bool,
    legends: LegendResources<'p>,
    local_costs: LocalPlayCosts<'p>,
}

#[derive(Clone, Copy)]
pub(super) struct DiscoverHints<'a> {
    pub(super) funding: &'a std::cell::OnceCell<Vec<crate::legend_resources::LegendResourceAction>>,
    pub(super) has_local_rules: bool,
    pub(super) has_chosen_discounts: bool,
}

#[derive(Clone, Copy)]
pub(super) struct SpellCardMeta {
    pub(super) has_trash_route: bool,
    /// Bit 0 = Main, bit 1 = Action, bit 2 = Reaction, bit 7 = Inherit/dynamic.
    pub(super) trash_route_timing_mask: u8,
    pub(super) program_uses_target: bool,
    pub(super) has_in_zone_filter: bool,
    pub(super) target_zone_mask: u128,
    pub(super) count_power_index: Option<u32>,
    /// Pre-validated default route timing for Hand fast-skip when non-main:
    /// `Some(None)` = valid Hand default route with `TimingRef::Inherit`,
    /// `Some(Some(t))` = valid Hand default route with fixed `TimingRef::Named(t)`,
    /// `None` = route might return `Unsupported` or fail static checks.
    pub(super) hand_default_timing: Option<Option<Timing>>,
    pub(super) has_free_buff_clause: bool,
    pub(super) base_cost_floor: bool,
    pub(super) simple_hand_route: bool,
    pub(super) simple_has_target: bool,
    pub(super) simple_target_min: u16,
}

#[derive(Default)]
struct SpellCardCache<'p> {
    play: OnceLock<Result<Option<Arc<PlaySpecRef<'p>>>, PlaySpecError>>,
    meta: OnceLock<Option<SpellCardMeta>>,
    effect: OnceLock<(u32, bool, bool)>,
    printed: OnceLock<BoxCost>,
}

impl<'p> Spells<'p> {
    pub fn from_pack(pack: &'p ArchivedGamePack, zones: Zones) -> Result<Self, SpellError> {
        let symbol =
            |kind, name| pack_symbol(pack, kind, name).ok_or(SpellError::MissingSymbol(name));
        let narrow = |kind, name| {
            u8::try_from(symbol(kind, name)?).map_err(|_| SpellError::MissingSymbol(name))
        };
        let timing_ids = ["own_main_priority", "action", "reaction"].map(|name| {
            u16::try_from(symbol("timing", name)?).map_err(|_| SpellError::MissingSymbol(name))
        });
        let [main, action, reaction] = timing_ids;
        let mut rules = Self {
            pack,
            zones,
            cards: (0..pack.cards.len())
                .map(|_| SpellCardCache::default())
                .collect(),
            spell_type: symbol("card_type", "spell")?,
            unit_type: symbol("card_type", "unit")?,
            hand_kind: narrow("zone", "hand")?,
            trash_kind: narrow("zone", "trash")?,
            timing_id: [main?, action?, reaction?],
            action_keyword: narrow("keyword", "Action")?,
            reaction_keyword: narrow("keyword", "Reaction")?,
            deflect_keyword: narrow("keyword", "Deflect")?,
            energy: symbol("resource", "energy")?,
            site_relation: pack_symbol(pack, "relation", "site"),
            battlefield_kind: pack_symbol(pack, "zone", "battlefield"),
            object_disclosed: pack_symbol(pack, "counter", "object_disclosed"),
            local_damage_bonus: pack_symbol(pack, "counter", "local_damage_bonus"),
            payment_sources: signed_payment_sources(pack)?,
            has_unhandled_payment_sources: false,
            legends: LegendResources::from_archive(pack, zones)?,
            local_costs: LocalPlayCosts::from_archive(pack, zones)
                .map_err(SpellError::LocalPlayCost)?,
        };
        rules.has_unhandled_payment_sources = rules.payment_sources.iter().any(|(&card, rows)| {
            rows.iter().any(|activation| {
                !rules
                    .legends
                    .handles_activation(card, activation.slot_index)
            })
        });
        Ok(rules)
    }

    pub(crate) fn unhandled_payment_source_cards(&self) -> impl Iterator<Item = CardDefId> + '_ {
        self.payment_sources.iter().filter_map(|(&card, rows)| {
            rows.iter()
                .any(|activation| !self.legends.handles_activation(card, activation.slot_index))
                .then_some(card)
        })
    }

    fn cached_card(&self, card: CardDefId) -> Result<&SpellCardCache<'p>, PlaySpecError> {
        self.cards
            .get(card.0 as usize)
            .ok_or(PlaySpecError::UnknownCard(card))
    }

    fn cached_play(&self, card: CardDefId) -> Result<Option<&Arc<PlaySpecRef<'p>>>, SpellError> {
        self.cached_card(card)?
            .play
            .get_or_init(|| read_play_spec(self.pack, card).map(|play| play.map(Arc::new)))
            .as_ref()
            .map(Option::as_ref)
            .map_err(|error| (*error).into())
    }

    fn cached_meta(&self, card: CardDefId) -> Result<Option<SpellCardMeta>, SpellError> {
        let slot = self.cached_card(card)?;
        if let Some(&meta) = slot.meta.get() {
            return Ok(meta);
        }
        let meta = if let Some(spec) = self.cached_play(card)? {
            let program = spec.program();
            let mut has_trash_route = false;
            let mut trash_route_timing_mask = 0u8;
            for route in &spec.alt_routes {
                if route
                    .origin_zones
                    .iter()
                    .any(|z| z.id == u32::from(self.trash_kind))
                {
                    has_trash_route = true;
                    trash_route_timing_mask |= match route.timing {
                        TimingRef::Named(name) => match name.name {
                            "own_main_priority" => 1 << 0,
                            "action" => 1 << 1,
                            "reaction" => 1 << 2,
                            _ => 1 << 7,
                        },
                        TimingRef::Inherit => 1 << 7,
                        _ => 1 << 7,
                    };
                }
            }
            let program_uses_target = tcg_ir::eval::program_references_target(program);
            let has_in_zone_filter = program.has_node_tag(symbol_tag("in_zone"));
            let target_zone_mask = spec.targets.first().map_or(u128::MAX, |rule| {
                tcg_ir::eval::filter_zone_kind_mask(self.pack, program, rule.item_filter.index)
            });
            let count_power_index = target_payment::count_power(spec);
            let hand_default_timing = self.compute_hand_default_timing(spec);
            let has_free_buff_clause = buff_payment::free_buff_clause(spec).is_some();
            let base_cost_floor = self.compute_base_cost_floor(
                card,
                spec,
                hand_default_timing,
                count_power_index,
                has_free_buff_clause,
            );
            let (simple_hand_route, simple_has_target, simple_target_min) = self
                .compute_simple_hand_route(
                    card,
                    spec,
                    hand_default_timing,
                    count_power_index,
                    has_free_buff_clause,
                );
            Some(SpellCardMeta {
                has_trash_route,
                trash_route_timing_mask,
                program_uses_target,
                has_in_zone_filter,
                target_zone_mask,
                count_power_index,
                hand_default_timing,
                has_free_buff_clause,
                base_cost_floor,
                simple_hand_route,
                simple_has_target,
                simple_target_min,
            })
        } else {
            None
        };
        let _ = slot.meta.set(meta);
        Ok(meta)
    }

    fn compute_hand_default_timing(&self, spec: &PlaySpecRef<'_>) -> Option<Option<Timing>> {
        let route = spec.default.as_ref()?;
        if route.condition.is_some()
            || !matches!(
                route.cost_override,
                CostOverrideRef::Base | CostOverrideRef::Discount(_)
            )
            || route.exit_replacement.is_some()
        {
            return None;
        }
        let modal = spec.modes.is_some();
        if (spec.declared_zone.is_some() && !ordered_strikes::has_ordered_targets(spec))
            || (modal
                && (!spec.targets.is_empty()
                    || !spec.alt_routes.is_empty()
                    || spec.additional_cost.is_some()
                    || spec.chain_target.is_some()
                    || spec.ordered_pair.is_some()
                    || !matches!(route.cost_override, CostOverrideRef::Base)))
            || (spec.ordered_pair.is_some()
                && (!ordered_strikes::has_ordered_targets(spec)
                    || !matches!(route.cost_override, CostOverrideRef::Base)))
            || route.target_filter.is_some()
            || !matches!(route.duration, GrantDurationRef::Static)
            || !route
                .origin_zones
                .iter()
                .any(|zone| zone.id == u32::from(self.hand_kind))
            || (spec
                .targets
                .iter()
                .any(|target| target.stat_budget.is_some())
                && stat_budget::ordinary_budget(spec).is_none())
        {
            return None;
        }
        if self.object_clause(spec, SpellOrigin::Hand).is_err() {
            return None;
        }
        match route.timing {
            TimingRef::Inherit => Some(None),
            TimingRef::Named(name) => match name.name {
                "own_main_priority" => Some(Some(Timing::Main)),
                "action" => Some(Some(Timing::Action)),
                "reaction" => Some(Some(Timing::Reaction)),
                _ => None,
            },
            _ => None,
        }
    }

    fn compute_base_cost_floor(
        &self,
        card: CardDefId,
        spec: &PlaySpecRef<'_>,
        hand_default_timing: Option<Option<Timing>>,
        count_power_index: Option<u32>,
        has_free_buff_clause: bool,
    ) -> bool {
        let Some(_) = hand_default_timing else {
            return false;
        };
        let Some(route) = spec.default.as_ref() else {
            return false;
        };
        if !matches!(route.cost_override, CostOverrideRef::Base)
            || has_free_buff_clause
            || spec.additional_cost.is_some()
            || count_power_index.is_some()
            || spec.alt_routes.iter().any(|alt| {
                alt.origin_zones
                    .iter()
                    .any(|zone| zone.id == u32::from(self.hand_kind))
            })
            || (spec.chain_target.is_some() && !chain_choice::supports_chain_declaration(spec))
        {
            return false;
        }
        let ordered = ordered_strikes::has_ordered_targets(spec);
        let valid_targets = match spec.targets.as_slice() {
            [] => true,
            [target] => {
                matches!(target.count, [0, 1..=u16::MAX] | [1, 1])
                    || target_payment::is_constrained_pair(target)
                    || ordered
            }
            _ => ordered,
        };
        if !valid_targets {
            return false;
        }
        let Some(definition) = self.pack.cards.get(card.0 as usize) else {
            return false;
        };
        if !self
            .spell_effect(card, definition, spec.modes.is_some())
            .is_ok_and(|(_, _, uses_alloc)| !uses_alloc)
        {
            return false;
        }
        self.printed_cost_ref(card).is_ok()
    }

    fn compute_simple_hand_route(
        &self,
        card: CardDefId,
        spec: &PlaySpecRef<'_>,
        hand_default_timing: Option<Option<Timing>>,
        count_power_index: Option<u32>,
        has_free_buff_clause: bool,
    ) -> (bool, bool, u16) {
        let Some(_) = hand_default_timing else {
            return (false, false, 0);
        };
        let Some(route) = spec.default.as_ref() else {
            return (false, false, 0);
        };
        if !matches!(route.cost_override, CostOverrideRef::Base)
            || route.condition.is_some()
            || spec.additional_cost.is_some()
            || !spec.repeat_costs.is_empty()
            || spec.modes.is_some()
            || spec.chain_target.is_some()
            || spec.declared_zone.is_some()
            || spec.zone_first.is_some()
            || spec.ordered_pair.is_some()
            || ordered_strikes::has_ordered_targets(spec)
            || stat_budget::ordinary_budget(spec).is_some()
            || count_power_index.is_some()
            || has_free_buff_clause
            || spec.alt_routes.iter().any(|alt| {
                alt.origin_zones
                    .iter()
                    .any(|zone| zone.id == u32::from(self.hand_kind))
            })
            || self
                .object_clause(spec, SpellOrigin::Hand)
                .ok()
                .flatten()
                .is_some()
        {
            return (false, false, 0);
        }
        let Some(definition) = self.pack.cards.get(card.0 as usize) else {
            return (false, false, 0);
        };
        let Ok((_, opponent, uses_alloc)) = self.spell_effect(card, definition, false) else {
            return (false, false, 0);
        };
        if uses_alloc {
            return (false, false, 0);
        }
        if opponent && (!spec.targets.is_empty() || !spec.repeat_costs.is_empty()) {
            return (false, false, 0);
        }
        if self.printed_cost_ref(card).is_err() {
            return (false, false, 0);
        }
        match spec.targets.as_slice() {
            [] => (true, opponent, 0),
            [target]
                if target.stat_budget.is_none()
                    && matches!(target.count, [0, 1..=u16::MAX] | [1, 1]) =>
            {
                (true, true, target.count[0])
            }
            _ => (false, false, 0),
        }
    }

    fn spell_effect(
        &self,
        card: CardDefId,
        definition: &ArchivedCardDef,
        modal: bool,
    ) -> Result<(u32, bool, bool), SpellError> {
        let cached = &self.cached_card(card)?.effect;
        if let Some(&effect) = cached.get() {
            return Ok(effect);
        }
        let effect = if modal {
            let slot = definition
                .play_slot
                .as_ref()
                .ok_or(SpellError::Unsupported(card))?;
            let slot = slot.to_native();
            (slot, false, uses_allocation(self.pack, slot))
        } else {
            let start = definition.slots.start.to_native();
            let end = start
                .checked_add(definition.slots.len.to_native())
                .ok_or(SpellError::Unsupported(card))?;
            let slot = self.effect_slot(card, start..end)?;
            let program = RuleProgram::new(self.pack, slot).map_err(VmError::from)?;
            let opponent = tcg_ir::trigger_spec::read_player_target(self.pack, program)?.is_some();
            (slot, opponent, uses_allocation(self.pack, slot))
        };
        let _ = cached.set(effect);
        Ok(effect)
    }

    fn printed_cost_ref(&self, card: CardDefId) -> Result<&BoxCost, SpellError> {
        let cached = &self.cached_card(card)?.printed;
        if let Some(cost) = cached.get() {
            return Ok(cost);
        }
        let cost = printed_box(self.pack, card)?;
        let _ = cached.set(cost);
        Ok(cached.get().expect("initialized printed cost"))
    }

    fn printed_cost(&self, card: CardDefId) -> Result<BoxCost, SpellError> {
        Ok(self.printed_cost_ref(card)?.clone())
    }

    /// Quote the acting Hand, followed by authorized alternate Trash routes,
    /// preserving the physical order within each zone.
    pub fn discover(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
    ) -> Result<SpellDiscovery, SpellError> {
        let mut discovery = SpellDiscovery::default();
        if priority.window().seat() != Some(actor)
            || !context.board.may_play_spell(actor)
            || !priority.allows(actor, Timing::Reaction)
        {
            return Ok(discovery);
        }
        let world = &*context.world;
        let allows_main = priority.allows(actor, Timing::Main);
        let allows_action = priority.allows(actor, Timing::Action);
        let allows_mask: u8 = u8::from(allows_main) | (u8::from(allows_action) << 1) | (1 << 2);
        let can_upgrade_timing = !allows_main && context.board.may_upgrade_timing(world);
        let has_named_plays = context.board.has_named_plays();
        let has_copy = context.board.has_copy_layer();
        let has_local_rules = has_copy
            || (context.board.has_local_play_costs(world)
                && self.local_costs.has_active_site_rules(world));
        let has_chosen_discounts = has_copy
            || (context.board.has_chosen_spell_costs(world)
                && self
                    .local_costs
                    .has_active_chosen_sources(world, self.zones, actor));
        let has_any_temp_flow = context.board.has_any_temporary_flow();
        let has_banished_perms = context.board.has_banished_permissions();
        let permits_trash_base = std::cell::OnceCell::new();
        let has_unhandled_payment = self.has_unhandled_payment_sources
            && context.board.has_unhandled_payment_sources(world);
        let has_legend_sources = context.board.has_legend_resources(world);
        let no_cost_mods = !has_local_rules
            && !has_chosen_discounts
            && !has_unhandled_payment
            && !context.board.has_spell_cost_modifiers(world, actor)
            && !self.legends.has_scoped_balance(context.pools, actor);
        let rune_summary = std::cell::OnceCell::new();
        let funding_cache = std::cell::OnceCell::new();
        let hints = DiscoverHints {
            funding: &funding_cache,
            has_local_rules,
            has_chosen_discounts,
        };
        for origin in [SeatZone::Hand, SeatZone::Trash, SeatZone::Banish] {
            if origin == SeatZone::Banish && !has_banished_perms {
                continue;
            }
            let zone = self
                .zones
                .owned(actor, origin)
                .ok_or(SpellError::InvalidSource)?;
            let members = world.members(zone).ok_or(WorldError::NoZone(zone))?;
            if members.is_empty() {
                continue;
            }
            for &id in members {
                let entity = world.entity(id).ok_or(WorldError::NoEntity(id))?;
                if entity.controller != actor {
                    continue;
                }
                let definition = self
                    .pack
                    .cards
                    .get(entity.definition.0 as usize)
                    .ok_or(SpellError::InvalidSource)?;
                if !has_type(definition, self.spell_type) {
                    continue;
                }
                let source = EntityRef {
                    entity: id,
                    incarnation: entity.incarnation,
                };
                if origin == SeatZone::Banish && !context.board.permits_banished(actor, source) {
                    continue;
                }
                let meta = self.cached_meta(entity.definition).ok().flatten();
                if origin == SeatZone::Trash
                    && !*permits_trash_base
                        .get_or_init(|| context.board.permits_trash(world, actor))
                    && !(has_any_temp_flow && context.board.has_temporary_flow(actor, source))
                {
                    let Some(m) = meta.filter(|m| m.has_trash_route) else {
                        continue;
                    };
                    if !allows_main && !can_upgrade_timing {
                        let route_mask = m.trash_route_timing_mask;
                        let card_timing = if entity.keywords.contains(self.reaction_keyword) {
                            1u8 << 2
                        } else if entity.keywords.contains(self.action_keyword) {
                            1u8 << 1
                        } else {
                            1u8 << 0
                        };
                        let effective_mask = (route_mask & 0x07)
                            | if (route_mask & 0x80) != 0 {
                                card_timing
                            } else {
                                0
                            };
                        if (effective_mask & allows_mask) == 0 {
                            continue;
                        }
                    }
                }
                let hand_timing = if origin == SeatZone::Hand
                    && !can_upgrade_timing
                    && let Some(default_timing) = meta.and_then(|m| m.hand_default_timing)
                {
                    let timing = default_timing.unwrap_or_else(|| {
                        if entity.keywords.contains(self.reaction_keyword) {
                            Timing::Reaction
                        } else if entity.keywords.contains(self.action_keyword) {
                            Timing::Action
                        } else {
                            Timing::Main
                        }
                    });
                    if !allows_main
                        && (timing == Timing::Main || (timing == Timing::Action && !allows_action))
                    {
                        continue;
                    }
                    Some(timing)
                } else {
                    None
                };
                if has_named_plays && !context.board.permits_name(world, actor, source) {
                    continue;
                }
                if origin == SeatZone::Hand
                    && no_cost_mods
                    && let Some(timing) = hand_timing
                    && let Some(m) = meta
                    && (m.simple_hand_route || m.base_cost_floor)
                    && let Ok(cost) = self.printed_cost_ref(entity.definition)
                    && !context.board.needs_payment_choice(
                        world,
                        actor,
                        source,
                        cost,
                        if m.simple_hand_route {
                            m.simple_has_target
                        } else {
                            true
                        },
                    )
                {
                    let summary = *rune_summary.get_or_init(|| {
                        crate::resources::RuneSummary::read(
                            context.rune_rules,
                            world,
                            context.pools,
                            actor,
                        )
                    });
                    let base_payable = summary.can_afford(cost, 0);
                    if !base_payable {
                        if !has_legend_sources {
                            continue;
                        }
                        let funding = funding_cache.get_or_init(|| {
                            self.legends
                                .funded_options(
                                    world,
                                    context.pools,
                                    priority,
                                    actor,
                                    &resource_choice::ScopedSpellBoardRef(context.board),
                                    Some(SpendContext::from_priority(
                                        SpendPurpose::Spell,
                                        priority,
                                    )),
                                )
                                .unwrap_or_default()
                        });
                        if funding.is_empty() {
                            continue;
                        }
                    } else if m.simple_hand_route && m.simple_target_min == 0 {
                        discovery.options.push(SpellOption {
                            actor,
                            source,
                            origin: SpellOrigin::Hand,
                            timing,
                            energy: cost.energy,
                            power: power_amount(&cost.power),
                        });
                        continue;
                    } else if m.simple_hand_route
                        && m.simple_target_min == 1
                        && let Ok(Some(spec)) = self.cached_play(entity.definition)
                        && let Some(rule) = spec.targets.first()
                    {
                        let view = context.board.expressions(world);
                        let owned_unbound;
                        let unbound: &TargetBindings = if !m.program_uses_target {
                            &EMPTY_TARGETS
                        } else {
                            owned_unbound = TargetBindings::from([(rule.bind.index, Vec::new())]);
                            &owned_unbound
                        };
                        let eval = EvalContext {
                            program: spec.program(),
                            pack: self.pack,
                            host: &view,
                            registers: &EMPTY_BINDINGS,
                            inputs: &EMPTY_BINDINGS,
                            targets: unbound,
                            actor,
                            source,
                        };
                        let trash = if !m.has_in_zone_filter {
                            None
                        } else {
                            self.fixed_trash(&eval, rule)
                        };
                        let from_trash = trash.is_some();
                        let zone_mask = if trash.is_none() {
                            m.target_zone_mask
                        } else {
                            u128::MAX
                        };
                        let mut saw_any = false;
                        let mut found = false;
                        let scan = self.visit_matching_targets_with(
                            world,
                            &eval,
                            rule,
                            trash,
                            m.program_uses_target,
                            zone_mask,
                            |target| {
                                saw_any = true;
                                let tax = if from_trash {
                                    0
                                } else {
                                    self.target_deflect(context, &eval, target)?.0
                                };
                                if tax == 0 || summary.can_afford(cost, u32::from(tax)) {
                                    found = true;
                                    return Ok(false);
                                }
                                Ok(true)
                            },
                        );
                        if let Ok(()) = scan {
                            if found {
                                discovery.options.push(SpellOption {
                                    actor,
                                    source,
                                    origin: SpellOrigin::Hand,
                                    timing,
                                    energy: cost.energy,
                                    power: power_amount(&cost.power),
                                });
                                continue;
                            }
                            if !saw_any {
                                continue;
                            }
                        }
                    }
                }
                match self.preview_spell_with(context, priority, actor, source, Some(hints)) {
                    Ok(preview) => {
                        let play = resource_choice::SpellResourcePlay::new(preview.option, None);
                        if self.can_finish_payment(context, priority, play, &preview.payment)? {
                            discovery.options.push(preview.option);
                        }
                    }
                    Err(
                        SpellError::WrongTargetShape
                        | SpellError::Unaffordable
                        | SpellError::Priority(PriorityError::IllegalTiming(_)),
                    ) => {}
                    Err(SpellError::InvalidSource) if origin == SeatZone::Trash => {}
                    Err(SpellError::Unsupported(_)) => discovery.gaps.push(SpellGap {
                        source,
                        reason: SpellGapReason::Declaration,
                    }),
                    Err(SpellError::NeedsRule(reason)) => {
                        discovery.gaps.push(SpellGap { source, reason })
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(discovery)
    }

    /// Recheck the posted fee and open the next signed spell declaration.
    pub fn begin_declaration(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        request: NonZeroU32,
    ) -> Result<SpellDeclaration, SpellError> {
        let preview = self.preview_spell(context, priority, option.actor, option.source)?;
        self.open_preview(context, priority, preview, (option, None), request)
    }

    fn open_preview(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        preview: SpellPreview,
        (option, concealed): (SpellOption, Option<ConcealedRecord>),
        request: NonZeroU32,
    ) -> Result<SpellDeclaration, SpellError> {
        let window = priority.window();
        if preview.option != option {
            return Err(SpellError::StaleDeclaration);
        }
        if matches!(&preview.step, PreviewStep::Object(group) if group.pairs.is_empty())
            && let PreviewStep::Object(group) = preview.step
        {
            return Ok(SpellDeclaration::ObjectCost(SpellObjectBallot::new(
                request, option, window, group,
            )));
        }
        if matches!(&preview.step, PreviewStep::Ordered(step) if step.optional_cost) {
            return preview.into_declaration(request, window);
        }
        if preview.payment.relevant {
            let play = resource_choice::SpellResourcePlay::new(option, concealed);
            return Ok(SpellDeclaration::Resources(self.resource_ballot(
                context,
                priority,
                play,
                request,
                preview.payment,
            )?));
        }
        preview.into_declaration(request, window)
    }

    /// Bind one projected target group and re-quote against the live board.
    pub fn declare_target(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellTargetBallot,
        cache: &ObservationCache,
        seat: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<PreparedSpell, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let indices = response.options;
        let targets = ballot.bind(context.world, cache, seat, response)?;
        let option = ballot.option;
        let preview = self.preview_spell(context, priority, option.actor, option.source)?;
        self.prepare_declared_target(
            context,
            priority,
            option,
            preview,
            (ballot, indices, targets),
        )
    }

    fn prepare_declared_target(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        preview: SpellPreview,
        (ballot, indices, mut targets): (&SpellTargetBallot, &[u16], Vec<EntityRef>),
    ) -> Result<PreparedSpell, SpellError> {
        if preview.option != option || !preview.payment.can_continue() {
            return Err(SpellError::StaleDeclaration);
        }
        let group = match preview.step {
            PreviewStep::Target(group) => group,
            PreviewStep::Repeat(_) => self.skipped_repeat_group(context, priority, option)?,
            PreviewStep::Ready
            | PreviewStep::Chain(_)
            | PreviewStep::ZoneFirst(_)
            | PreviewStep::Opponent(_)
            | PreviewStep::Modal(_)
            | PreviewStep::Ordered(_)
            | PreviewStep::Object(_) => {
                return Err(SpellError::StaleDeclaration);
            }
        };
        self.recheck_group(context, option, &group, &targets)?;
        if group.budget != ballot.budget
            || group.deflect_cap != ballot.deflect_cap
            || group.deflect_waivers != ballot.deflect_waivers
            || group.requires_waiver != ballot.requires_waiver
            || group.payable_pairs != ballot.payable_pairs
        {
            return Err(SpellError::StaleDeclaration);
        }
        for (&target, &index) in targets.iter().zip(indices) {
            let expected = ballot.actions[usize::from(index)];
            if group.deflect(target) != expected.cost_ref || group.weight(target) != expected.aux {
                return Err(SpellError::StaleDeclaration);
            }
        }
        if group.budget.is_some() {
            targets.sort_by_key(|target| {
                group
                    .candidates
                    .iter()
                    .position(|candidate| candidate == target)
            });
        }
        Ok(PreparedSpell {
            option,
            targets: vec![targets],
        })
    }

    fn preview_spell(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<SpellPreview, SpellError> {
        self.preview_spell_with(context, priority, actor, source, None)
    }

    fn preview_spell_with(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
        discover: Option<DiscoverHints<'_>>,
    ) -> Result<SpellPreview, SpellError> {
        let selected = self.select_spell(context, priority, actor, source)?;
        self.preview_selected_with(context, priority, actor, source, &selected, discover)
    }

    fn preview_selected(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
        selected: &SelectedSpell<'p>,
    ) -> Result<SpellPreview, SpellError> {
        self.preview_selected_with(context, priority, actor, source, selected, None)
    }

    fn preview_selected_with(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
        selected: &SelectedSpell<'p>,
        discover: Option<DiscoverHints<'_>>,
    ) -> Result<SpellPreview, SpellError> {
        if !context.board.may_play_spell(actor)
            || (context.board.has_named_plays()
                && !context.board.permits_name(context.world, actor, source))
        {
            return Err(SpellError::InvalidSource);
        }
        let election = context.board.buff_election(actor, source);
        let preview = self.preview_selected_cost(
            context,
            priority,
            actor,
            source,
            selected,
            election.flatten().is_some(),
            discover,
        );
        if preview.is_err()
            && election.is_none()
            && self
                .cached_meta(selected.spec.card)
                .ok()
                .flatten()
                .is_none_or(|m| m.has_free_buff_clause)
            && !self
                .buff_donors(context, actor, source, &selected.spec)?
                .is_empty()
        {
            return self
                .preview_selected_cost(context, priority, actor, source, selected, true, discover);
        }
        preview
    }

    #[allow(clippy::too_many_arguments)]
    fn preview_selected_cost(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
        selected: &SelectedSpell<'p>,
        waived: bool,
        discover: Option<DiscoverHints<'_>>,
    ) -> Result<SpellPreview, SpellError> {
        let spec = &selected.spec;
        let cost_override = selected.cost_override();
        let ordered = ordered_strikes::has_ordered_targets(spec);
        let target = match (&spec.targets[..], cost_override) {
            ([], _) => None,
            (
                [target],
                CostOverrideRef::Base
                | CostOverrideRef::Alternative(_)
                | CostOverrideRef::Discount(_)
                | CostOverrideRef::Free,
            ) if matches!(target.count, [0, 1..=u16::MAX] | [1, 1])
                || target_payment::is_constrained_pair(target) =>
            {
                Some(target)
            }
            (
                _,
                CostOverrideRef::Base | CostOverrideRef::Free | CostOverrideRef::Alternative(_),
            ) if ordered => None,
            _ => return Err(SpellError::NeedsRule(SpellGapReason::Declaration)),
        };
        if spec.chain_target.is_some() && !chain_choice::supports_chain_declaration(spec) {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let world = &*context.world;
        let view = context.board.expressions(world);
        let meta = self.cached_meta(spec.card)?;
        let owned_unbound;
        let unbound: &TargetBindings =
            if spec.targets.is_empty() || meta.is_some_and(|m| !m.program_uses_target) {
                &EMPTY_TARGETS
            } else {
                owned_unbound = spec
                    .targets
                    .iter()
                    .map(|rule| (rule.bind.index, Vec::new()))
                    .collect::<TargetBindings>();
                &owned_unbound
            };
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: unbound,
            actor,
            source,
        };
        let cost = if waived {
            self.box_cost(context, &eval, spec.card, &CostOverrideRef::Free)?
        } else {
            self.box_cost(context, &eval, spec.card, cost_override)?
        };
        let has_target = target.is_some()
            || ordered
            || selected.opponent
            || spec.modes.is_some()
            || spec.chain_target.is_some();
        self.check_payment_source(context, &eval, &cost, has_target)?;
        let option = SpellOption {
            actor,
            source,
            origin: selected.origin,
            timing: selected.timing,
            energy: cost.energy,
            power: power_amount(&cost.power),
        };
        if spec.chain_target.is_some() {
            return self.preview_chain_spell(context, priority, spec, &eval, option, &cost);
        }
        if spec.zone_first.is_some() {
            return self.preview_zone_first(context, priority, &eval, option, selected, &cost);
        }
        if spec.modes.is_some() {
            return self.preview_modal(context, priority, spec, &eval, option, &cost);
        }
        if ordered {
            return self.preview_ordered_strikes(context, priority, spec, &eval, option, &cost);
        }
        if let Some(rule) = target_payment::ordinary_target(spec)
            && spec.repeat_costs.is_empty()
        {
            let locked = option.origin.locked_target_zone(spec);
            // A discount may read the public object selected before payment.
            // Quote each eligible card using the same binding as finalization.
            if !waived
                && matches!(cost_override, CostOverrideRef::Discount(_))
                && rule.count == [1, 1]
                && let Some(trash) = self.fixed_trash(&eval, rule)
            {
                let mut prices = Vec::new();
                for object in self.matching_targets(world, &eval, rule, Some(trash))? {
                    let targets = TargetBindings::from([(rule.bind.index, vec![object])]);
                    let bound = EvalContext {
                        targets: &targets,
                        ..eval
                    };
                    prices.push((
                        object,
                        self.box_cost(context, &bound, spec.card, cost_override)?,
                    ));
                }
                let payable = |pools: &ResourcePools, price: &BoxCost| {
                    self.deflect_quote(context, priority, actor, price)
                        .can_pay(pools, 0)
                };
                let payment =
                    self.preview_payment(context, priority, actor, &cost, true, |pools| {
                        prices.iter().any(|(_, price)| payable(pools, price))
                    })?;
                let candidates = prices
                    .into_iter()
                    .filter(|(_, price)| payable(context.pools, price))
                    .map(|(object, _)| (object, 0))
                    .collect();
                return Ok(SpellPreview {
                    option,
                    step: PreviewStep::Target(target_payment::payable_group_with_waivers(
                        candidates,
                        rule.count,
                        vec![],
                        |_| true,
                    )),
                    payment,
                });
            }
            let object_clause = self.object_clause(spec, selected.origin)?;
            let mut preview = self.preview_target_group_with(
                context,
                priority,
                &eval,
                option,
                rule,
                target_payment::TargetPayment {
                    cost: &cost,
                    locked,
                    declared: &[],
                    remaining: usize::from(context.board.paid_base_repeats(source)),
                },
                discover,
                object_clause.is_some(),
                meta,
            )?;
            if let Some(clause) = object_clause {
                let PreviewStep::Target(group) = preview.step else {
                    return Err(SpellError::WrongTargetShape);
                };
                preview.step = self.object_group(world, &eval, clause, Some(group))?;
            }
            return Ok(preview);
        }
        if let Some(budget) = stat_budget::ordinary_budget(spec) {
            return self.preview_budget_group(context, priority, &eval, option, budget, &cost);
        }
        let minimum_tax = match (&spec.repeat_costs[..], target) {
            ([_], Some(rule)) => self.repeat_minimum_tax(context, &eval, rule)?,
            _ => 0,
        };
        let quote = self.deflect_quote(context, priority, actor, &cost);
        let power_decision = has_target || power_amount(&cost.power) > 0;
        let chosen_discount = !spec.repeat_costs.is_empty()
            && self
                .targeted_costs(context, &view, (actor, priority.active(), source), &cost)?
                .has_selected_discount();
        let payment = if let ([_], Some(rule)) = (&spec.repeat_costs[..], target)
            && chosen_discount
            && rule.stat_budget.is_none()
        {
            self.preview_target_group(
                context,
                priority,
                &eval,
                option,
                rule,
                target_payment::TargetPayment {
                    cost: &cost,
                    locked: option.origin.locked_target_zone(spec),
                    declared: &[],
                    remaining: usize::from(context.board.paid_base_repeats(source)),
                },
            )?
            .payment
        } else {
            self.preview_payment_with(
                context,
                priority,
                actor,
                &cost,
                power_decision,
                discover.map(|d| d.funding),
                |pools| {
                    let executions = 1 + u32::from(context.board.paid_base_repeats(source));
                    quote.can_pay(pools, minimum_tax.saturating_mul(executions))
                },
            )?
        };
        let step = match (&spec.repeat_costs[..], target) {
            ([], None) if selected.opponent => PreviewStep::Opponent(
                opponent::opposing_seat(world, actor).ok_or(SpellError::WrongTargetShape)?,
            ),
            ([], None) => match self.object_clause(spec, selected.origin)? {
                Some(clause) => self.object_group(world, &eval, clause, None)?,
                None => PreviewStep::Ready,
            },
            ([], Some(rule)) => PreviewStep::Target(self.target_group(world, &eval, rule)?),
            ([repeat], Some(rule)) if matches!(rule.count, [0, 3] | [1, 1]) => {
                let mut fee = self.repeat_fee(
                    &quote,
                    context.pools,
                    &eval,
                    repeat,
                    minimum_tax
                        .saturating_mul(2 + u32::from(context.board.paid_base_repeats(source))),
                    context.board.repeat_energy_rebates(world, actor),
                )?;
                if !fee.payable && chosen_discount && rule.stat_budget.is_none() {
                    let combined = fee.combined(&cost)?;
                    fee.payable = self
                        .preview_target_group(
                            context,
                            priority,
                            &eval,
                            option,
                            rule,
                            target_payment::TargetPayment {
                                cost: &combined,
                                locked: option.origin.locked_target_zone(spec),
                                declared: &[],
                                remaining: 1 + usize::from(context.board.paid_base_repeats(source)),
                            },
                        )
                        .is_ok_and(|preview| preview.payment.can_continue());
                }
                PreviewStep::Repeat(fee)
            }
            _ => return Err(SpellError::NeedsRule(SpellGapReason::Declaration)),
        };
        Ok(SpellPreview {
            option,
            step,
            payment,
        })
    }

    fn target_group(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
    ) -> Result<SpellTargetGroup, SpellError> {
        let candidates = self.ordinary_targets(world, eval, rule)?;
        let available =
            u16::try_from(candidates.len()).map_err(|_| SpellError::WrongTargetShape)?;
        let [min, max] = rule.count;
        if available < min {
            return Err(SpellError::WrongTargetShape);
        }
        Ok(SpellTargetGroup {
            candidates,
            deflect: Vec::new(),
            deflect_waivers: Vec::new(),
            requires_waiver: false,
            weights: Vec::new(),
            budget: None,
            deflect_cap: None,
            payable_pairs: None,
            schema: ChoiceSchema::Set {
                min,
                max: max.min(available),
            },
        })
    }

    fn recheck_group(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        option: SpellOption,
        group: &SpellTargetGroup,
        chosen: &[EntityRef],
    ) -> Result<(), SpellError> {
        if !group.schema.accepts_selection(&group.candidates, chosen) {
            return Err(SpellError::StaleDeclaration);
        }
        let source = context
            .world
            .resolve_entity(option.source)
            .ok_or(SpellError::StaleDeclaration)?;
        let spec = self
            .cached_play(source.definition)?
            .ok_or(SpellError::Unsupported(source.definition))?;
        let [rule] = &spec.targets[..] else {
            return Err(SpellError::WrongTargetShape);
        };
        let Some(constraint) = rule.group_constraint else {
            return Ok(());
        };
        let view = context.board.expressions(context.world);
        let empty = Bindings::new();
        let bindings = TargetBindings::from([(rule.bind.index, chosen.to_vec())]);
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &empty,
            inputs: &empty,
            targets: &bindings,
            actor: option.actor,
            source: option.source,
        };
        if !eval
            .group(constraint.index, chosen)
            .map_err(VmError::from)?
        {
            return Err(SpellError::WrongTargetShape);
        }
        Ok(())
    }

    fn check_payment_source(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        cost: &BoxCost,
        has_target: bool,
    ) -> Result<(), SpellError> {
        let world = &*context.world;
        if self.available_payment_source(context, world, eval, cost, has_target)?
            || context
                .board
                .needs_payment_choice(world, eval.actor, eval.source, cost, has_target)
        {
            return Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice));
        }
        Ok(())
    }

    fn available_payment_source(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        cost: &BoxCost,
        has_target: bool,
    ) -> Result<bool, SpellError> {
        let uses_power = has_target || cost.power.total() != 0;
        if !self.has_unhandled_payment_sources
            || (cost.energy == 0 && !uses_power)
            || !context.board.has_unhandled_payment_sources(world)
        {
            return Ok(false);
        }
        let actor_zones = [SeatZone::Base, SeatZone::Legend]
            .into_iter()
            .filter_map(|role| self.zones.owned(eval.actor, role));
        for zone in actor_zones.chain(self.zones.active_battlefields(world)) {
            let kind = u32::from(world.zone(zone).ok_or(WorldError::NoZone(zone))?.kind);
            for &id in world.members(zone).ok_or(WorldError::NoZone(zone))? {
                let (Some(source), Some(state)) = (world.bind_entity(id), world.entity(id)) else {
                    continue;
                };
                let Some(activations) = self.payment_sources.get(&state.definition) else {
                    continue;
                };
                let controller = eval.host.controller(source).unwrap_or(state.controller);
                if controller != eval.actor || state.orientation != crate::setup::READY {
                    continue;
                }
                if activations.iter().any(|activation| {
                    !self
                        .legends
                        .handles_activation(state.definition, activation.slot_index)
                        && activation
                            .active_zones
                            .iter()
                            .any(|active| active.id == kind)
                        && self.relevant_credit(
                            activation,
                            source,
                            eval,
                            cost.energy > 0,
                            uses_power,
                        )
                }) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn relevant_credit(
        &self,
        activation: &ActivationSpecRef<'_>,
        source: EntityRef,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        uses_energy: bool,
        uses_power: bool,
    ) -> bool {
        let candidate = EvalContext {
            program: activation.program(),
            source,
            ..*eval
        };
        if let Some(condition) = activation.condition
            && matches!(candidate.bool(condition.index), Ok(false))
        {
            return false;
        }
        activation
            .cost
            .stages
            .iter()
            .flat_map(|stage| &stage.payments)
            .any(|payment| {
                let PaymentRef::Credit {
                    resource, amount, ..
                } = payment
                else {
                    return false;
                };
                let contributes = if resource.id == self.energy {
                    uses_energy
                } else {
                    uses_power && resource.name.starts_with("power_")
                };
                let scoped = SpendingScope::RESTRICTED
                    .iter()
                    .any(|scope| scope.resource() == resource.name);
                !scoped
                    && contributes
                    && !candidate.int(amount.index).is_ok_and(|amount| amount <= 0)
            })
    }

    fn ordinary_targets(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
    ) -> Result<Vec<EntityRef>, SpellError> {
        let explicit_trash = self.fixed_trash(eval, rule);
        let targets = self.matching_targets(world, eval, rule, explicit_trash)?;
        if explicit_trash.is_some() {
            return Ok(targets);
        }
        for &object in &targets {
            let state = world
                .resolve_entity(object)
                .ok_or(SpellError::InvalidSource)?;
            let controller = eval.host.controller(object).unwrap_or(state.controller);
            let taxes = eval
                .host
                .has_keyword(object, u32::from(self.deflect_keyword))
                .unwrap_or_else(|| state.keywords.contains(self.deflect_keyword));
            if controller != eval.actor && taxes {
                return Err(SpellError::NeedsRule(SpellGapReason::TargetTax));
            }
        }
        Ok(targets)
    }

    fn fixed_trash(
        &self,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
    ) -> Option<ZoneId> {
        if !eval.program.has_node_tag(symbol_tag("in_zone")) {
            return None;
        }
        [Some(eval.actor), eval.host.opponent(eval.actor)]
            .into_iter()
            .flatten()
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Trash))
            .find(|&trash| target_origin::requires_owned_zone(eval, rule.item_filter.index, trash))
    }

    fn at_site(&self, host: &impl ExprHost, object: EntityRef, site: ZoneId) -> bool {
        host.entity_zone(object) == Some(site)
            || (host.entity_zone(object) == Some(self.zones.battlefield_cards)
                && self
                    .site_relation
                    .and_then(|relation| host.associated_zone(relation, object))
                    == Some(site))
    }

    pub(super) fn visit_matching_targets(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
        explicit_zone: Option<ZoneId>,
        visit: impl FnMut(EntityRef) -> Result<bool, SpellError>,
    ) -> Result<(), SpellError> {
        let uses_target = tcg_ir::eval::program_references_target(eval.program);
        let zone_mask = if explicit_zone.is_none() {
            tcg_ir::eval::filter_zone_kind_mask(self.pack, eval.program, rule.item_filter.index)
        } else {
            u128::MAX
        };
        self.visit_matching_targets_with(
            world,
            eval,
            rule,
            explicit_zone,
            uses_target,
            zone_mask,
            visit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn visit_matching_targets_with(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
        explicit_zone: Option<ZoneId>,
        uses_target: bool,
        zone_mask: u128,
        mut visit: impl FnMut(EntityRef) -> Result<bool, SpellError>,
    ) -> Result<(), SpellError> {
        let board_zones = (0..world.seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Base))
            .chain(self.zones.active_battlefields(world))
            .chain(std::iter::once(self.zones.battlefield_cards))
            .filter(|&z| {
                explicit_zone.is_none()
                    || (z == self.zones.battlefield_cards
                        && explicit_zone.is_some_and(|site| self.zones.is_battlefield(world, site)))
            });
        let need_bind = uses_target || rule.group_constraint.is_some();
        let mut bound = if !need_bind || eval.targets.is_empty() {
            TargetBindings::new()
        } else {
            eval.targets.clone()
        };
        for zone in explicit_zone.into_iter().chain(board_zones) {
            if explicit_zone.is_none() && zone_mask != u128::MAX {
                let kind = u32::from(world.zone(zone).ok_or(WorldError::NoZone(zone))?.kind);
                if kind < 128 && (zone_mask & (1u128 << kind)) == 0 {
                    continue;
                }
            }
            let members = world.members(zone).ok_or(WorldError::NoZone(zone))?;
            if members.is_empty() {
                continue;
            }
            for &id in members {
                let object = world.bind_entity(id).ok_or(WorldError::NoEntity(id))?;
                if !entity_visible_to(world, eval.actor, object, |_, _, _, _| None) {
                    continue;
                }
                if zone == self.zones.battlefield_cards
                    && let Some(site) = explicit_zone
                    && !self.at_site(eval.host, object, site)
                {
                    continue;
                }
                if need_bind {
                    let selected = [object];
                    let binding = bound.entry(rule.bind.index).or_default();
                    binding.clear();
                    binding.push(object);
                    let candidate = EvalContext {
                        targets: &bound,
                        ..*eval
                    };
                    if !rule
                        .matches_announcement(&candidate, object)
                        .map_err(VmError::from)?
                    {
                        continue;
                    }
                    if let Some(group) = rule.group_constraint
                        && rule.count_at_most_stat.is_none()
                        && !candidate
                            .group(group.index, &selected)
                            .map_err(VmError::from)?
                    {
                        continue;
                    }
                } else if !rule
                    .matches_announcement(eval, object)
                    .map_err(VmError::from)?
                {
                    continue;
                }
                if !visit(object)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn matching_targets(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
        explicit_zone: Option<ZoneId>,
    ) -> Result<Vec<EntityRef>, SpellError> {
        let mut targets = Vec::new();
        self.visit_matching_targets(world, eval, rule, explicit_zone, |object| {
            targets.push(object);
            Ok(true)
        })?;
        Ok(targets)
    }

    pub fn quote(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
    ) -> Result<PaymentReceipt, SpellError> {
        let plan = self.prepare(context, priority, choice)?;
        let policy = self.policy(context, &plan);
        Ok(play::quote_play(
            context.world,
            context.pools,
            &policy,
            &plan.request,
        )?)
    }

    pub fn cast(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
    ) -> Result<ChainId, SpellError> {
        let plan = self.prepare(context, priority, choice)?;
        self.commit_cast(context, priority, &plan, 1)
    }

    fn commit_cast(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        plan: &SpellPlan<'p>,
        execution_count: u16,
    ) -> Result<ChainId, SpellError> {
        let instruction = context
            .board
            .instructed_spell(plan.request.actor, plan.request.source);
        if let Some(permission) = instruction {
            if !permission.staged {
                return Err(SpellError::InvalidSource);
            }
            priority.check_instructed_announcement(permission.parent, plan.request.actor)?;
        }
        let base_repeats = context.board.paid_base_repeats(plan.request.source);
        let execution_count = execution_count
            .checked_add(base_repeats)
            .ok_or(SpellError::WrongTargetShape)?;
        let policy = self.policy(context, plan);
        let mut staged;
        let request = if let Some(donors) = context
            .board
            .spell_exhaustion(plan.request.source)
            .filter(|v| !v.is_empty())
        {
            staged = plan.request.clone();
            let count = u16::try_from(donors.len()).map_err(|_| SpellError::WrongTargetShape)?;
            staged.costs.stages.push(vec![play::Payment::Objects {
                action: EXHAUST_GROUP,
                selection: TargetSelection {
                    spec: play::TargetSpec {
                        count: [count, count],
                        filter: EXHAUST_GROUP_FILTER,
                        group_constraint: None,
                    },
                    objects: donors.to_vec(),
                },
            }]);
            &staged
        } else {
            &plan.request
        };
        let mut paid = play::play(context.world, context.pools, &policy, request)?;
        if let Some(Some(donor)) = context
            .board
            .buff_election(plan.request.actor, plan.request.source)
            && buff_payment::free_buff_clause(&plan.spec).is_some()
        {
            paid.receipt.stages.push(vec![play::PaymentFact::Objects {
                action: buff_payment::BUFF_PAYMENT,
                selected: vec![donor],
            }]);
        }
        if let Some(object) = plan.object_cost
            && matches!(
                object.action,
                SpellObjectAction::Return | SpellObjectAction::Discard
            )
        {
            paid.receipt.stages.push(vec![object.payment_fact()]);
        }
        if let Some(printed) = &plan.prepaid_resources {
            let object = plan
                .object_cost
                .expect("only Destroy prepays the printed price");
            paid.receipt = printed.clone();
            paid.receipt.stages.push(vec![object.payment_fact()]);
        }
        let item = CastSpell {
            finalized_by: paid.actor,
            definition: plan.spec.card,
            announcement_facts: Default::default(),
            origin: plan.origin,
            exit_replacement: plan.exit_replacement,
            object_cost: plan.object_cost,
            declared_objects: paid
                .targets
                .iter()
                .flat_map(|target| target.objects.iter().copied())
                .collect(),
            paid,
            resolve_slot: plan.resolve_slot,
            declared_player: plan.declared_player,
            zone_first: plan.zone_first,
            declared_zone: plan.declared_zone,
            chain_target: plan.chain_target,
            extra_chain_targets: plan.extra_chain_targets.clone(),
            execution_count,
            base_repeats,
            extra_zones: plan.extra_zones.clone(),
        };
        // The insertion was checked during preparation with this exclusive borrow.
        if let Some(permission) = instruction {
            Ok(priority.announce_instructed_spell(
                permission.parent,
                plan.request.actor,
                item.into(),
            )?)
        } else {
            Ok(priority.announce(plan.request.actor, plan.timing, item.into())?)
        }
    }

    /// Revalidate the exact announced objects and start the archived body.
    /// The caller selects the effect's fizzle policy and runs the VM to completion.
    pub fn start_resolution(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        item: &CastSpell,
        fizzle: FizzlePolicy,
    ) -> Result<Option<Vm<'p>>, SpellError> {
        self.start_execution(context, priority, id, item, 0, fizzle)
    }

    /// Start this execution against the current world. A subsequent Repeat
    /// execution starts after the previous VM ends, while the item still resolves.
    pub fn start_execution(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        item: &CastSpell,
        index: u16,
        fizzle: FizzlePolicy,
    ) -> Result<Option<Vm<'p>>, SpellError> {
        match self.prepare_execution(context, priority, id, item, index, fizzle)? {
            SpellExecutionStart::Fizzled => Ok(None),
            SpellExecutionStart::Ready(prepared) => self
                .start_prepared_execution(context, priority, id, item, prepared)
                .map(Some),
            SpellExecutionStart::Repair(_) => {
                Err(SpellError::NeedsRule(SpellGapReason::TargetReselection))
            }
        }
    }

    pub(crate) fn prepare_execution(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        item: &CastSpell,
        index: u16,
        fizzle: FizzlePolicy,
    ) -> Result<SpellExecutionStart, SpellError> {
        if index >= item.execution_count() {
            return Err(SpellError::ExecutionIndex(index));
        }
        if index != 0 && priority.window() != Window::Resolving(id) {
            return Err(PriorityError::WrongWindow(priority.window()).into());
        }
        let spec = self
            .cached_play(item.definition)?
            .map(Arc::as_ref)
            .ok_or(SpellError::Unsupported(item.definition))?;
        if spec.modes.is_some() {
            return self.prepare_modal_execution(context, item, spec, index);
        }
        let mut expanded;
        let spec = if let [target] = spec.targets.as_slice()
            && let Some(paid) = item.paid.targets.first()
            && target.count[1] < paid.spec.count[1]
            && uses_allocation(self.pack, item.resolve_slot)
        {
            // Preserve the verified declaration's bound, even if a bonus left play.
            expanded = read_play_spec(self.pack, item.definition)?
                .ok_or(SpellError::Unsupported(item.definition))?;
            expanded.targets[0].count[1] = paid.spec.count[1];
            &expanded
        } else {
            spec
        };
        let targets = spec
            .resolution_targets_with_extra(
                &item.paid.receipt,
                &item.paid.targets,
                item.base_repeats,
            )?
            .nth(usize::from(index))
            .ok_or(SpellError::ExecutionIndex(index))?;
        let policy = SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec,
            announced: announced_bindings(spec, targets),
            timing: u16::MAX,
            locked_target: item.origin.locked_target_zone(spec).or_else(|| {
                spec.zone_first
                    .filter(|rule| rule.target_in_selected_zone)
                    .and_then(|_| match item.execution_zone(index) {
                        Some(ExecutionZone::First(choice)) => Some(choice.destination()),
                        _ => None,
                    })
            }),
            reveal: None,
        };
        let recheck;
        let targets = if spec
            .targets
            .iter()
            .any(|role| role.count_at_most_stat.is_some())
        {
            recheck = spec
                .targets
                .iter()
                .zip(targets)
                .map(|(role, selection)| {
                    let mut selection = selection.clone();
                    if role.count_at_most_stat.is_some() {
                        selection.spec.group_constraint = None;
                    }
                    selection
                })
                .collect::<Vec<_>>();
            recheck.as_slice()
        } else {
            targets
        };
        let CheckedTargets::Resolve(groups) = play::revalidate_selected_targets(
            context.world,
            &policy,
            &item.paid,
            targets,
            if item.chain_target.is_some()
                || spec.ordered_pair.is_some()
                || spec.zone_first.is_some()
                || spec.declared_zone.is_some()
                || spec
                    .object_disclosure
                    .is_some_and(|rule| rule.secondary.is_some())
                || spec.targets.iter().all(|target| target.count[0] == 0)
            {
                FizzlePolicy::KeepIndependentEffects
            } else {
                fizzle
            },
            if spec.repeat_costs.is_empty() && stat_budget::ordinary_budget(spec).is_none() {
                GroupInvalidPolicy::LoseGroup
            } else {
                GroupInvalidPolicy::Reselect
            },
        ) else {
            return Ok(SpellExecutionStart::Fizzled);
        };
        if let [group @ CheckedGroup::NeedsReselection { .. }] = groups.as_slice() {
            let selection = self
                .repair_selection(context, item, spec, &policy, group)
                .ok_or(SpellError::NeedsRule(SpellGapReason::TargetReselection))?;
            return Ok(SpellExecutionStart::Repair(SpellTargetRepair {
                item: id,
                actor: item.paid.actor,
                execution: index,
                selection,
            }));
        }
        let mut targets = TargetBindings::new();
        for (spec, group) in spec.targets.iter().zip(groups) {
            let CheckedGroup::Targets(group) = group else {
                return Err(SpellError::NeedsRule(SpellGapReason::TargetReselection));
            };
            targets.insert(spec.bind.index, group);
        }
        if let Some(pair) = spec.ordered_pair.filter(|p| p.same_location) {
            let view = context.board.expressions(context.world);
            // The second role depends on the first. Losing the second does not cancel the first.
            if !pair.announced(&targets).is_some_and(|[a, b]| {
                view.entity_zone(a)
                    .is_some_and(|z| view.entity_zone(b) == Some(z))
            }) {
                targets.insert(pair.second.index, Vec::new());
            }
        }
        Ok(SpellExecutionStart::Ready(PreparedSpellExecution {
            mode: None,
            targets,
            chain_index: index,
        }))
    }

    pub(crate) fn start_prepared_execution(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        item: &CastSpell,
        prepared: PreparedSpellExecution,
    ) -> Result<Vm<'p>, SpellError> {
        let PreparedSpellExecution {
            mode,
            targets,
            chain_index,
        } = prepared;
        let origin = Origin {
            actor: item.paid.actor,
            source: item.paid.source,
            chain_item: Some(id.get()),
        };
        let vm = if let Some(mode) = mode {
            let spec = self
                .cached_play(item.definition)?
                .ok_or(SpellError::WrongTargetShape)?;
            let options = &spec
                .modes
                .as_ref()
                .ok_or(SpellError::WrongTargetShape)?
                .options;
            let selected = options
                .iter()
                .find(|option| option.id.index == mode)
                .ok_or(SpellError::WrongTargetShape)?;
            if selected.declared_zone.is_none() && selected.chain_target.is_none() {
                Vm::new_play_mode(self.pack, item.definition, mode, origin, targets)?
            } else {
                // Each kind of input is stored densely, including repeated modes.
                let preceding = item
                    .paid
                    .modes
                    .iter()
                    .take(usize::from(chain_index))
                    .filter_map(|&index| options.get(usize::from(index)));
                let zone_index = preceding
                    .clone()
                    .filter(|m| m.declared_zone.is_some())
                    .count() as u16;
                let target_index = preceding.filter(|m| m.chain_target.is_some()).count() as u16;
                let zone = match item.execution_zone(zone_index) {
                    Some(ExecutionZone::Declared(choice)) if selected.declared_zone.is_some() => {
                        Some(choice)
                    }
                    _ => None,
                };
                let items = finalized_items(priority, Some(id));
                let host = context.board.expressions(context.world);
                let chain = selected
                    .chain_target
                    .as_ref()
                    .and_then(|_| item.chain_target(target_index))
                    .map(|choice| ChainResolution {
                        choice,
                        items: &items,
                        host: &host,
                    });
                Vm::new_declared_play_mode(
                    self.pack,
                    item.definition,
                    selected,
                    origin,
                    targets,
                    zone,
                    chain,
                )?
            }
        } else if let Some(choice) = item.chain_target(chain_index) {
            let items = finalized_items(priority, Some(id));
            let host = context.board.expressions(context.world);
            Vm::new_with_declared_chain(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                ChainResolution {
                    choice,
                    items: &items,
                    host: &host,
                },
            )?
        } else if let Some(ExecutionZone::Declared(zone)) = item.execution_zone(chain_index) {
            Vm::new_with_declared_zone(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                zone,
            )?
        } else if let Some(ExecutionZone::First(zone)) = item.execution_zone(chain_index) {
            Vm::new_with_preselected_zone(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                zone,
            )?
        } else if let Some(spec) = self.cached_play(item.definition)?
            && self
                .object_clause(spec, item.origin)?
                .is_some_and(|clause| clause.optional)
        {
            // An extra execution repeats only the effect. It did not pay the
            // original additional object cost again.
            let objects = item
                .object_cost
                .filter(|_| chain_index == 0)
                .map(|paid| paid.object)
                .into_iter()
                .collect();
            Vm::new_with_object_payment(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                objects,
            )?
        } else {
            Vm::new(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                item.declared_player
                    .into_iter()
                    .map(tcg_ir::vm::VmValue::Player)
                    .collect(),
            )?
        };
        Ok(vm)
    }

    /// Move a still-present spell from the Chain to its paid exit or owner's Trash.
    pub fn discard_resolved(
        &self,
        world: &mut WorldState,
        item: &CastSpell,
    ) -> Result<Option<EntityRef>, SpellError> {
        let source = item.paid.source;
        let Some(entity) = world.resolve_entity(source) else {
            return Ok(None);
        };
        let chain = self
            .zones
            .owned(item.paid.actor, SeatZone::Chain)
            .ok_or(SpellError::InvalidSource)?;
        if world
            .locate(source.entity)
            .is_none_or(|location| location.zone != chain)
        {
            return Ok(None);
        }
        let destination = item
            .exit_replacement
            .map(SpellExit::destination)
            .or_else(|| self.zones.owned(entity.owner, SeatZone::Trash))
            .ok_or(SpellError::InvalidSource)?;
        let slot = world
            .members(destination)
            .ok_or(WorldError::NoZone(destination))?
            .len() as u16;
        world.move_entity(
            source.entity,
            Location {
                zone: destination,
                slot,
            },
            IncarnationChange::Advance,
        )?;
        if let Some(owner) = world.entity(source.entity).map(|card| card.owner) {
            world.set_controller(source.entity, owner)?;
        }
        Ok(world.bind_entity(source.entity))
    }

    /// Apply a resolving counter after the host's prevention query. Moving a
    /// physical card and removing the same lower item have one commit boundary.
    pub fn counter<C: SpellChainItem>(
        &self,
        world: &mut WorldState,
        priority: &mut Priority<C>,
        intent: &VmIntent,
        prevented: impl FnOnce(&WorldState, &ChainEntry<C>) -> bool,
    ) -> Result<Option<CounterResult<C>>, SpellError> {
        let VmIntent::CounterChainItem {
            item, owner_zone, ..
        } = *intent
        else {
            return Ok(None);
        };
        let Window::Resolving(resolving) = priority.window() else {
            return Err(PriorityError::WrongWindow(priority.window()).into());
        };
        let Some(entry) = priority
            .chain()
            .iter()
            .find(|entry| entry.id < resolving && entry.id.get() == item)
        else {
            return Ok(Some(CounterResult::Unavailable));
        };
        if prevented(world, entry) {
            return Ok(Some(CounterResult::Prevented));
        }
        let id = entry.id;
        let moved = if let Some(physical) = entry.payload.physical_card() {
            let owner = world
                .resolve_entity(physical)
                .ok_or(SpellError::InvalidSource)?
                .owner;
            let chain = self
                .zones
                .owned(entry.controller, SeatZone::Chain)
                .ok_or(SpellError::InvalidSource)?;
            if world
                .locate(physical.entity)
                .is_none_or(|location| location.zone != chain)
            {
                return Err(SpellError::InvalidSource);
            }
            let destination = entry
                .payload
                .exit_replacement()
                .or_else(|| {
                    (0..world.zone_count()).map(ZoneId).find(|&id| {
                        world.zone(id).is_some_and(|spec| {
                            spec.owner == Some(owner) && u32::from(spec.kind) == owner_zone
                        })
                    })
                })
                .ok_or(SpellError::InvalidSource)?;
            let slot = world
                .members(destination)
                .ok_or(WorldError::NoZone(destination))?
                .len() as u16;
            let mark = world.begin()?;
            if let Err(error) = world
                .move_entity(
                    physical.entity,
                    Location {
                        zone: destination,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .and_then(|()| world.set_controller(physical.entity, owner))
            {
                world.rollback(mark)?;
                return Err(error.into());
            }
            world.commit(mark)?;
            world.bind_entity(physical.entity)
        } else {
            None
        };
        let entry = priority.remove_lower(id)?;
        Ok(Some(CounterResult::Removed { entry, moved }))
    }

    fn prepare(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
    ) -> Result<SpellPlan<'p>, SpellError> {
        self.prepare_with_costs(
            context,
            priority,
            choice,
            object_cost::AdditionalChoice::Ordinary,
        )
    }

    fn prepare_with_costs(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
        additional: object_cost::AdditionalChoice,
    ) -> Result<SpellPlan<'p>, SpellError> {
        let selected = self.select_spell(context, priority, choice.actor, choice.source)?;
        self.prepare_selected(context, priority, choice, additional, selected)
    }

    fn prepare_selected(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
        additional: object_cost::AdditionalChoice,
        selected: SelectedSpell<'p>,
    ) -> Result<SpellPlan<'p>, SpellError> {
        if !context.board.may_play_spell(choice.actor)
            || !context
                .board
                .permits_name(context.world, choice.actor, choice.source)
        {
            return Err(SpellError::InvalidSource);
        }
        let spec = &selected.spec;
        if spec.modes.is_some() {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let declared_player = match additional {
            object_cost::AdditionalChoice::Opponent(seat)
                if selected.opponent
                    && opponent::opposing_seat(context.world, choice.actor) == Some(seat) =>
            {
                Some(seat)
            }
            object_cost::AdditionalChoice::Opponent(_) => return Err(SpellError::StaleDeclaration),
            _ if selected.opponent => {
                return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
            }
            _ => None,
        };
        if ordered_strikes::has_ordered_targets(spec)
            != matches!(additional, object_cost::AdditionalChoice::Ordered(_))
        {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let zone_first = match &additional {
            object_cost::AdditionalChoice::ZoneFirst { field, .. } if spec.zone_first.is_some() => {
                Some(*field)
            }
            _ if spec.zone_first.is_some() => {
                return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
            }
            _ => None,
        };
        let clause = self.object_clause(spec, selected.origin)?;
        let object_cost = additional.object();
        if clause.map(|cost| cost.action) != object_cost.map(|cost| cost.action)
            && !(object_cost.is_none() && clause.is_some_and(|cost| cost.optional))
        {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let world = &context.world;
        let actor = choice.actor;
        let source = choice.source;
        let cost_override = selected.cost_override();
        if choice.targets.len() != spec.targets.len() {
            return Err(SpellError::WrongTargetShape);
        }
        let mut targets = spec
            .targets
            .iter()
            .zip(choice.targets)
            .map(|(target, objects)| TargetSelection {
                spec: target.into(),
                objects: objects.clone(),
            })
            .collect::<Vec<_>>();
        if stat_budget::ordinary_budget(spec).is_some() {
            let zones = (0..world.seat_count())
                .filter_map(SeatId::new)
                .filter_map(|seat| self.zones.owned(seat, SeatZone::Base))
                .chain(self.zones.active_battlefields(world))
                .collect::<Vec<_>>();
            targets[0].objects.sort_by_key(|object| {
                world.locate(object.entity).and_then(|location| {
                    zones
                        .iter()
                        .position(|&zone| zone == location.zone)
                        .map(|position| (position, location.slot))
                })
            });
        }
        let announced = announced_bindings(spec, &targets);
        let view = context.board.expressions(world);
        let empty = Bindings::new();
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &empty,
            inputs: &empty,
            targets: &announced,
            actor,
            source,
        };
        if let (Some(clause), Some(object)) = (clause, object_cost)
            && matches!(
                object.action,
                SpellObjectAction::Return | SpellObjectAction::Discard
            )
            && !matches!(self.object_group(world, &eval, clause, None)?, PreviewStep::Object(group) if group.candidates.contains(&object.object))
        {
            return Err(SpellError::StaleDeclaration);
        }
        let chain_target = match (&spec.chain_target, choice.chain_target) {
            (None, None) => None,
            (Some(target), Some(id)) => Some(
                target
                    .choose(&eval, &finalized_items(priority, None), id.get())
                    .map_err(VmError::from)?
                    .ok_or(SpellError::WrongTargetShape)?,
            ),
            _ => return Err(SpellError::WrongTargetShape),
        };
        let (mut costs, prepaid_resources) = match additional {
            object_cost::AdditionalChoice::Ordered(costs)
            | object_cost::AdditionalChoice::ZoneFirst { costs, .. } => (costs, None),
            object_cost::AdditionalChoice::ChainCosts(costs, _) => (costs, None),
            object_cost::AdditionalChoice::PaidDestroy { receipt, .. } => {
                (CostBundle::default(), Some(receipt))
            }
            _ => {
                if let (Some(clause), Some(object)) = (clause, object_cost)
                    && !eval
                        .filter(clause.filter, object.object)
                        .map_err(VmError::from)?
                {
                    return Err(SpellError::StaleDeclaration);
                }
                let cost = if let Some(Some(donor)) = context.board.buff_election(actor, source) {
                    if !self
                        .buff_donors(context, actor, source, spec)?
                        .contains(&donor)
                    {
                        return Err(SpellError::StaleDeclaration);
                    }
                    self.box_cost(context, &eval, spec.card, &CostOverrideRef::Free)?
                } else {
                    self.box_cost(context, &eval, spec.card, cost_override)?
                };
                let costs = if let Some(rule) = target_payment::ordinary_target(spec) {
                    self.quote_target_group(context, priority, &eval, rule, choice.targets, &cost)?
                } else if stat_budget::ordinary_budget(spec).is_some() {
                    self.quote_budget_group(context, priority, &eval, choice.targets, &cost)?
                } else {
                    self.legends
                        .quote_box_for(
                            context.rune_rules,
                            world,
                            context.pools,
                            actor,
                            &cost,
                            SpendContext::from_priority(SpendPurpose::Spell, priority),
                            Some(source),
                        )
                        .ok_or(SpellError::Unaffordable)?
                };
                (costs, None)
            }
        };
        if let (Some(clause), Some(object)) = (clause, object_cost)
            && object.action == SpellObjectAction::Exhaust
        {
            costs
                .stages
                .push(vec![clause.exhaust_payment(object.object)]);
        }
        let delivery = if selected.origin.instructed() {
            Delivery::DeferredInPlace
        } else {
            Delivery::Queued {
                zone: selected.chain,
            }
        };
        let grant = if let Some(record) = selected.reveal {
            costs
                .stages
                .push(vec![crate::hidden::reveal_payment(record)]);
            spec.concealed
                .as_ref()
                .ok_or(SpellError::InvalidSource)?
                .reveal_grant(world, &record, selected.timing_id, delivery)?
        } else {
            PlayGrant {
                origin_kinds: vec![selected.origin_kind],
                timing: selected.timing_id,
                delivery,
            }
        };
        let request = PlayRequest {
            actor,
            source,
            grant,
            modes: Vec::new(),
            targets,
            costs,
        };
        Ok(SpellPlan {
            spec: selected.spec,
            zone_first,
            declared_zone: None,
            extra_zones: Vec::new(),
            timing: selected.timing,
            timing_id: selected.timing_id,
            resolve_slot: selected.resolve_slot,
            declared_player,
            extra_chain_targets: Vec::new(),
            origin: selected.origin,
            reveal: selected.reveal,
            exit_replacement: selected.exit_replacement,
            object_cost,
            prepaid_resources,
            request,
            announced,
            chain_target,
        })
    }

    fn select_spell(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<SelectedSpell<'p>, SpellError> {
        let world = &context.world;
        let entity = world
            .resolve_entity(source)
            .ok_or(SpellError::InvalidSource)?;
        let foreign_grant = context
            .board
            .instructed_spell(actor, source)
            .filter(|grant| grant.waive_power && grant.origin == SpellOrigin::InstructedBanish);
        if entity.controller != actor
            && !foreign_grant
                .is_some_and(|grant| !grant.staged && entity.controller == entity.owner)
        {
            return Err(SpellError::InvalidSource);
        }
        let origin = world
            .locate(source.entity)
            .ok_or(SpellError::InvalidSource)?
            .zone;
        let permission = context.board.instructed_spell(actor, source);
        let (origin, origin_kind) = if let Some(permission) = permission {
            let expected = match (permission.staged, permission.origin) {
                (true, _) => SeatZone::Chain,
                (false, SpellOrigin::InstructedHand) => SeatZone::Hand,
                (false, SpellOrigin::InstructedTrash) => SeatZone::Trash,
                // Preview before the chosen card is banished and staged.
                (false, SpellOrigin::InstructedBanish)
                    if self.zones.owned(entity.owner, SeatZone::Banish) == Some(origin) =>
                {
                    SeatZone::Banish
                }
                (false, SpellOrigin::InstructedBanish) => SeatZone::Deck,
                _ => return Err(SpellError::InvalidSource),
            };
            let zone_owner = if permission.staged {
                actor
            } else {
                entity.owner
            };
            if (entity.owner != actor && (foreign_grant.is_none() || expected == SeatZone::Deck))
                || self.zones.owned(zone_owner, expected) != Some(origin)
            {
                return Err(SpellError::InvalidSource);
            }
            (
                permission.origin,
                world.zone(origin).ok_or(SpellError::InvalidSource)?.kind,
            )
        } else if self.zones.owned(actor, SeatZone::Banish) == Some(origin)
            && context.board.permits_banished(actor, source)
        {
            (
                SpellOrigin::Banish,
                world.zone(origin).ok_or(SpellError::InvalidSource)?.kind,
            )
        } else if self.zones.owned(actor, SeatZone::Hand) == Some(origin) {
            (SpellOrigin::Hand, self.hand_kind)
        } else if self.zones.owned(actor, SeatZone::Trash) == Some(origin) {
            (SpellOrigin::Trash, self.trash_kind)
        } else {
            return Err(SpellError::InvalidSource);
        };
        let card = entity.definition;
        let definition = self
            .pack
            .cards
            .get(card.0 as usize)
            .ok_or(SpellError::InvalidSource)?;
        if !has_type(definition, self.spell_type) {
            return Err(SpellError::Unsupported(card));
        }
        let spec = self.cached_play(card)?.ok_or(match origin {
            SpellOrigin::Hand | SpellOrigin::InstructedHand | SpellOrigin::Banish => {
                SpellError::Unsupported(card)
            }
            SpellOrigin::Trash
            | SpellOrigin::InstructedTrash
            | SpellOrigin::InstructedBanish
            | SpellOrigin::Concealed { .. } => SpellError::InvalidSource,
        })?;
        let granted_trash =
            origin == SpellOrigin::Trash && context.board.permits_trash(world, actor);
        let temporary_flow = origin == SpellOrigin::Trash
            && context.board.has_temporary_flow(actor, source)
            && !spec.alt_routes.iter().any(|route| {
                route
                    .origin_zones
                    .iter()
                    .any(|zone| zone.id == u32::from(self.trash_kind))
            });
        let (alt_index, route, exit_replacement) = match origin {
            SpellOrigin::Trash if granted_trash => {
                let route = spec.default.as_ref().ok_or(SpellError::InvalidSource)?;
                let exit = route
                    .exit_replacement
                    .map(|_| {
                        self.owned_banish_exit(context, spec, route, actor, source, entity.owner)
                            .map(SpellExit::Resolution)
                    })
                    .transpose()?;
                (None, route, exit)
            }
            SpellOrigin::Hand
            | SpellOrigin::InstructedHand
            | SpellOrigin::Banish
            | SpellOrigin::InstructedBanish => {
                let route = spec.default.as_ref().ok_or(SpellError::Unsupported(card))?;
                if route.condition.is_some()
                    || !matches!(
                        route.cost_override,
                        CostOverrideRef::Base | CostOverrideRef::Discount(_)
                    )
                {
                    return Err(SpellError::Unsupported(card));
                }
                let exit = route
                    .exit_replacement
                    .map(|_| {
                        self.owned_banish_exit(context, spec, route, actor, source, entity.owner)
                            .map(SpellExit::Resolution)
                    })
                    .transpose()?;
                (None, route, exit)
            }
            SpellOrigin::Trash if temporary_flow => {
                let route = spec.default.as_ref().ok_or(SpellError::Unsupported(card))?;
                if route.condition.is_some()
                    || !matches!(
                        route.cost_override,
                        CostOverrideRef::Base | CostOverrideRef::Discount(_)
                    )
                {
                    return Err(SpellError::Unsupported(card));
                }
                let exit = self
                    .zones
                    .owned(entity.owner, SeatZone::Banish)
                    .ok_or(SpellError::InvalidSource)?;
                (None, route, Some(SpellExit::LeavesChain(exit)))
            }
            SpellOrigin::Trash => {
                let (index, route, exit) =
                    self.trash_grant(context, spec, actor, source, entity.owner)?;
                (Some(index), route, Some(SpellExit::LeavesChain(exit)))
            }
            SpellOrigin::InstructedTrash => {
                let permission = permission.ok_or(SpellError::InvalidSource)?;
                let route = spec.default.as_ref().ok_or(SpellError::Unsupported(card))?;
                (None, route, Some(SpellExit::LeavesChain(permission.exit)))
            }
            SpellOrigin::Concealed { .. } => return Err(SpellError::InvalidSource),
        };
        let modal = spec.modes.is_some();
        if (spec.declared_zone.is_some() && !ordered_strikes::has_ordered_targets(spec))
            || (modal
                && ((!granted_trash
                    && !matches!(
                        origin,
                        SpellOrigin::Hand
                            | SpellOrigin::InstructedHand
                            | SpellOrigin::Banish
                            | SpellOrigin::InstructedBanish
                    ))
                    || !spec.targets.is_empty()
                    || !spec.alt_routes.is_empty()
                    || spec.additional_cost.is_some()
                    || spec.chain_target.is_some()
                    || spec.ordered_pair.is_some()
                    || !matches!(route.cost_override, CostOverrideRef::Base)))
            || (spec.ordered_pair.is_some()
                && (!ordered_strikes::has_ordered_targets(spec)
                    || !matches!(route.cost_override, CostOverrideRef::Base)))
            || route.target_filter.is_some()
            || !matches!(route.duration, GrantDurationRef::Static)
            || (permission.is_none()
                && origin != SpellOrigin::Banish
                && !temporary_flow
                && !granted_trash
                && !route
                    .origin_zones
                    .iter()
                    .any(|zone| zone.id == u32::from(origin_kind)))
            || (spec
                .targets
                .iter()
                .any(|target| target.stat_budget.is_some())
                && stat_budget::ordinary_budget(spec).is_none())
        {
            return Err(SpellError::Unsupported(card));
        }
        self.object_clause(spec, origin)?;
        let printed = if entity.keywords.contains(self.reaction_keyword) {
            Timing::Reaction
        } else if entity.keywords.contains(self.action_keyword) {
            Timing::Action
        } else {
            Timing::Main
        };
        let declared = match route.timing {
            TimingRef::Inherit => printed,
            TimingRef::Named(name) => match name.name {
                "own_main_priority" => Timing::Main,
                "action" => Timing::Action,
                "reaction" => Timing::Reaction,
                _ => return Err(SpellError::Unsupported(card)),
            },
            _ => return Err(SpellError::Unsupported(card)),
        };
        let timing = context
            .board
            .effective_timing(world, actor, source, declared);
        if let Some(permission) = permission {
            if !matches!(priority.window(), Window::Resolving(id) | Window::CleaningUp(id) if id == permission.parent)
            {
                return Err(SpellError::InvalidSource);
            }
        } else {
            priority.check_announcement(actor, timing)?;
        }
        let timing_id = match timing {
            Timing::Main => self.timing_id[0],
            Timing::Action => self.timing_id[1],
            Timing::Reaction => self.timing_id[2],
            Timing::Resource => return Err(SpellError::Unsupported(card)),
        };
        let chain = self
            .zones
            .owned(actor, SeatZone::Chain)
            .ok_or(SpellError::InvalidSource)?;
        let (resolve_slot, opponent, slot_uses_allocation) =
            self.spell_effect(card, definition, modal)?;
        if opponent
            && (!matches!(origin, SpellOrigin::Hand | SpellOrigin::Banish)
                || !spec.targets.is_empty()
                || !spec.repeat_costs.is_empty()
                || spec.chain_target.is_some()
                || spec.additional_cost.is_some()
                || !matches!(route.cost_override, CostOverrideRef::Base))
        {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let mut spec = Arc::clone(spec);
        // CR 355.14 / 715.3. Bonus damage extends the announcement ceiling
        // of a split. The VM recalculates the budget after the response window.
        if slot_uses_allocation
            && matches!(spec.targets.as_slice(),[target] if target.count[0]==0 && target.group_constraint.is_some())
            && let Some(counter) = self.local_damage_bonus
        {
            let bonus = context
                .board
                .expressions(world)
                .counter(source, counter)
                .unwrap_or_default();
            if bonus > 0 {
                let mut expanded =
                    read_play_spec(self.pack, card)?.ok_or(SpellError::Unsupported(card))?;
                expanded.targets[0].count[1] = expanded.targets[0].count[1]
                    .saturating_add(u16::try_from(bonus).unwrap_or(u16::MAX));
                spec = Arc::new(expanded);
            }
        }
        Ok(SelectedSpell {
            spec,
            timing,
            timing_id,
            resolve_slot,
            opponent,
            chain,
            origin,
            origin_kind,
            alt_index,
            reveal: None,
            exit_replacement,
        })
    }

    fn box_cost(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
        card: CardDefId,
        cost_override: &CostOverrideRef<'_>,
    ) -> Result<BoxCost, SpellError> {
        let mut cost = match cost_override {
            CostOverrideRef::Free => BoxCost {
                energy: 0,
                power: PowerRequirement::None,
            },
            CostOverrideRef::Alternative(cost) => self.alternate_box(context, eval, card, cost)?,
            _ => self.printed_cost(card)?,
        };
        let permission = context.board.instructed_spell(eval.actor, eval.source);
        if permission.is_some_and(|grant| grant.waive_power) {
            cost.power = PowerRequirement::None;
        }
        if permission.is_some_and(|grant| grant.waive_energy) {
            cost.energy = 0;
        }
        context
            .board
            .apply_combat_spell_cost(context.world, eval.actor, eval.source, &mut cost)?;
        if matches!(cost_override, CostOverrideRef::Free) {
            return self.include_base_repeats(context, eval.source, card, cost);
        }
        context
            .board
            .adjust_printed_box(context.world, eval.actor, eval.source, &mut cost);
        match cost_override {
            CostOverrideRef::Base | CostOverrideRef::Alternative(_) => (),
            CostOverrideRef::Discount(discounts)
                if discounts
                    .iter()
                    .all(|discount| discount.resource.id == self.energy) =>
            {
                cost.energy = cost_override
                    .discounted_base_amount(eval, self.energy, cost.energy)
                    .map_err(VmError::from)?
                    .ok_or(SpellError::Unsupported(card))?;
            }
            _ => return Err(SpellError::Unsupported(card)),
        }
        let mut cost = self.include_base_repeats(context, eval.source, card, cost)?;
        if let Some(grant) = permission {
            cost.energy = cost.energy.saturating_sub(grant.total_discount);
        }
        Ok(cost)
    }

    fn effect_slot(&self, card: CardDefId, slots: Range<u32>) -> Result<u32, SpellError> {
        let mut matching = None;
        for slot in slots {
            let program = RuleProgram::new(self.pack, slot).map_err(VmError::from)?;
            if matches!(program.slot().status, ArchivedSlotStatus::Unimplemented) {
                return Err(SpellError::Unsupported(card));
            }
            if program
                .root()
                .is_some_and(|root| tcg_ir::is_resolve_tag(root.tag.to_native()))
                && matching.replace(slot).is_some()
            {
                return Err(SpellError::Unsupported(card));
            }
        }
        matching.ok_or(SpellError::Unsupported(card))
    }

    fn policy<'a, B: SpellState>(
        &'a self,
        context: &SpellContext<'a, B>,
        plan: &'a SpellPlan<'p>,
    ) -> SpellPolicy<'a, 'p, B> {
        SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec: &plan.spec,
            announced: plan.announced.clone(),
            timing: plan.timing_id,
            locked_target: plan.origin.locked_target_zone(&plan.spec),
            reveal: plan.reveal,
        }
    }
}

pub struct SpellContext<'a, B> {
    pub world: &'a mut WorldState,
    pub pools: &'a mut ResourcePools,
    pub rune_rules: &'a RuneRules,
    pub board: &'a B,
}

struct SelectedSpell<'p> {
    spec: Arc<PlaySpecRef<'p>>,
    timing: Timing,
    timing_id: u16,
    resolve_slot: u32,
    opponent: bool,
    chain: ZoneId,
    origin: SpellOrigin,
    origin_kind: u8,
    alt_index: Option<usize>,
    reveal: Option<ConcealedRecord>,
    exit_replacement: Option<SpellExit>,
}

impl<'p> SelectedSpell<'p> {
    fn cost_override(&self) -> &CostOverrideRef<'p> {
        if self.reveal.is_some() {
            &self
                .spec
                .concealed
                .as_ref()
                .expect("validated reveal route")
                .reveal_base_cost
        } else {
            &self.grant().cost_override
        }
    }

    fn grant(&self) -> &PlayGrantRef<'p> {
        match self.alt_index {
            Some(index) => &self.spec.alt_routes[index],
            None => self.spec.default.as_ref().expect("validated default route"),
        }
    }
}

struct SpellPreview {
    option: SpellOption,
    step: PreviewStep,
    payment: resource_choice::SpellPaymentPreview,
}

impl SpellPreview {
    fn into_declaration(
        self,
        request: NonZeroU32,
        window: Window,
    ) -> Result<SpellDeclaration, SpellError> {
        // An ordered optional fee is elected before collecting the payment for its targets.
        if !self.payment.can_continue()
            && !matches!(&self.step, PreviewStep::Ordered(step) if step.optional_cost)
        {
            return Err(SpellError::Unaffordable);
        }
        let option = self.option;
        Ok(match self.step {
            PreviewStep::Ready => SpellDeclaration::Ready(PreparedSpell {
                option,
                targets: Vec::new(),
            }),
            PreviewStep::Opponent(seat) => {
                SpellDeclaration::Opponent(SpellOpponentBallot::new(request, option, window, seat))
            }
            PreviewStep::Chain(details) => SpellDeclaration::Chain(Box::new(
                ChainSpellBallot::initial(request, option, window, details),
            )),
            PreviewStep::ZoneFirst(preview) => SpellDeclaration::ZoneFirst(Box::new(
                ZoneFirstBallot::new(request, option, window, preview),
            )),
            PreviewStep::Modal(ballot) => SpellDeclaration::Modal(ballot.with_request(request)),
            PreviewStep::Target(group) => {
                SpellDeclaration::Target(SpellTargetBallot::new(request, option, window, group))
            }
            PreviewStep::Repeat(quote) => {
                SpellDeclaration::Repeat(SpellRepeatBallot::new(request, option, window, quote))
            }
            PreviewStep::Ordered(step) => SpellDeclaration::Ordered(OrderedStrikeBallot::new(
                request,
                option,
                window,
                Vec::new(),
                step,
            )),
            PreviewStep::Object(group) => {
                SpellDeclaration::ObjectCost(SpellObjectBallot::new(request, option, window, group))
            }
        })
    }
}

struct SpellTargetGroup {
    schema: ChoiceSchema,
    candidates: Vec<EntityRef>,
    deflect: Vec<(EntityRef, u16)>,
    deflect_waivers: Vec<EntityRef>,
    requires_waiver: bool,
    weights: Vec<(EntityRef, u16)>,
    budget: Option<SpellTargetBudget>,
    deflect_cap: Option<u32>,
    payable_pairs: Option<Vec<[u16; 2]>>,
}

impl SpellTargetGroup {
    fn weight(&self, target: EntityRef) -> u16 {
        self.weights
            .iter()
            .find_map(|&(card, weight)| (card == target).then_some(weight))
            .unwrap_or(0)
    }

    fn deflect(&self, target: EntityRef) -> u16 {
        self.deflect
            .iter()
            .find_map(|&(card, amount)| (card == target).then_some(amount))
            .unwrap_or(0)
    }
}

enum PreviewStep {
    Ready,
    Chain(chain_choice::ChainQuote),
    ZoneFirst(zone_first::ZoneFirstPreview),
    Opponent(SeatId),
    Modal(SpellModalBallot),
    Target(SpellTargetGroup),
    Repeat(repeat_choice::RepeatQuote),
    Ordered(ordered_strikes::OrderedStep),
    Object(object_cost::SpellObjectGroup),
}

fn power_amount(power: &PowerRequirement) -> u32 {
    power.total()
}

fn signed_payment_sources(
    pack: &ArchivedGamePack,
) -> Result<BTreeMap<CardDefId, Vec<ActivationSpecRef<'_>>>, SpellError> {
    let mut sources: BTreeMap<CardDefId, Vec<_>> = BTreeMap::new();
    for (index, card) in pack.cards.iter().enumerate() {
        let definition = CardDefId(index as u32);
        let start = card.slots.start.to_native();
        for id in start..start + card.slots.len.to_native() {
            let program = RuleProgram::new(pack, id).map_err(VmError::from)?;
            if !matches!(program.slot().kind, ArchivedSlotKind::Effect)
                || !matches!(program.slot().status, ArchivedSlotStatus::Executable)
                || !program
                    .root()
                    .is_some_and(|root| root.tag.to_native() == symbol_tag("activated"))
            {
                continue;
            }
            let Some(spec) = read_activation_spec(pack, definition, id)? else {
                continue;
            };
            if matches!(spec.timing, TimingRef::ImmediateNamed(timing) if timing.name == "resource_ability")
            {
                sources.entry(definition).or_default().push(spec);
            }
        }
    }
    Ok(sources)
}

struct SpellPlan<'p> {
    spec: Arc<PlaySpecRef<'p>>,
    extra_zones: Vec<ExecutionZone>,
    timing: Timing,
    timing_id: u16,
    resolve_slot: u32,
    declared_player: Option<SeatId>,
    zone_first: Option<tcg_ir::play_spec::declared_zone::ZoneFirstChoice>,
    declared_zone: Option<tcg_ir::play_spec::declared_zone::DeclaredZoneChoice>,
    origin: SpellOrigin,
    reveal: Option<ConcealedRecord>,
    exit_replacement: Option<SpellExit>,
    object_cost: Option<PaidSpellObject>,
    prepaid_resources: Option<PaymentReceipt>,
    request: PlayRequest,
    announced: TargetBindings,
    chain_target: Option<ChainTargetChoice>,
    extra_chain_targets: Vec<ChainTargetChoice>,
}

struct SpellPolicy<'a, 'p, B> {
    rules: &'a Spells<'p>,
    board: &'a B,
    rune_rules: &'a RuneRules,
    spec: &'a PlaySpecRef<'p>,
    announced: TargetBindings,
    timing: u16,
    locked_target: Option<ZoneId>,
    reveal: Option<ConcealedRecord>,
}

impl<B: SpellState> SpellPolicy<'_, '_, B> {
    fn allows_location(&self, world: &WorldState, target: EntityRef) -> bool {
        self.locked_target.is_none_or(|site| {
            world.resolve_entity(target).is_some()
                && self
                    .rules
                    .at_site(&self.board.expressions(world), target, site)
        })
    }

    fn evaluate(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        query: impl FnOnce(
            &EvalContext<'_, '_, dyn ExprHost + '_>,
        ) -> Result<bool, tcg_ir::eval::EvalError>,
    ) -> bool {
        let host = self.board.expressions(world);
        let empty = Bindings::new();
        let context = EvalContext {
            program: self.spec.program(),
            pack: self.rules.pack,
            host: &host as &dyn ExprHost,
            registers: &empty,
            inputs: &empty,
            targets: &self.announced,
            actor,
            source,
        };
        query(&context).unwrap_or(false)
    }
}

pub(crate) const EXHAUST_GROUP: u16 = 0x35b;
const EXHAUST_GROUP_FILTER: u32 = u32::MAX - 1;
impl<B: SpellState> PlayPolicy for SpellPolicy<'_, '_, B> {
    fn timing_allows(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        timing: u16,
    ) -> bool {
        timing == self.timing
            && self.reveal.is_none_or(|record| {
                record.actor == actor
                    && record.source == source
                    && crate::hidden::current(world, record)
            })
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, source: EntityRef, modes: &[u16]) -> bool {
        let Some(selection) = &self.spec.modes else {
            return modes.is_empty();
        };
        let original = modes
            .len()
            .saturating_sub(usize::from(self.board.paid_base_repeats(source)));
        original > 0
            && modes.iter().enumerate().all(|(index, mode)| {
                usize::from(*mode) < selection.options.len()
                    && (index >= original || !modes[..index].contains(mode))
            })
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        if filter == EXHAUST_GROUP_FILTER {
            return self
                .board
                .spell_exhaustion(source)
                .is_some_and(|group| group.contains(&target))
                && world
                    .resolve_entity(target)
                    .is_some_and(|state| state.orientation == crate::setup::READY)
                && self.board.expressions(world).controller(target) == Some(actor);
        }
        if filter == crate::hidden::REVEAL_PAYMENT_FILTER {
            return self.reveal.is_some_and(|record| {
                record.actor == actor && record.source == source && target == source
            });
        }
        self.allows_location(world, target)
            && self.evaluate(world, actor, source, |context| {
                context.target_filter(filter, target)
            })
    }

    fn matches_resolution_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        self.allows_location(world, target)
            && self.evaluate(world, actor, source, |context| {
                context.filter_at_resolution(filter, target)
            })
    }

    fn matches_group(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        constraint: u32,
        targets: &[EntityRef],
    ) -> bool {
        self.evaluate(world, actor, source, |context| {
            context.group(constraint, targets)
        })
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> Result<(), PlayError> {
        if action == EXHAUST_GROUP {
            for &donor in choices {
                context.set_orientation(donor, crate::turn::EXHAUSTED)?;
            }
            return Ok(());
        }
        if let Some(record) = self.reveal {
            return crate::hidden::apply_reveal_payment(context, record, actor, action, choices);
        }
        let [selected] = choices else {
            return Err(PlayError::UnsupportedPayment(action));
        };
        if action != SpellObjectAction::Exhaust as u16 {
            return Err(PlayError::UnsupportedPayment(action));
        }
        context.set_orientation(*selected, crate::turn::EXHAUSTED)
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.rune_rules
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
}

pub(crate) fn uses_allocation(pack: &ArchivedGamePack, slot: u32) -> bool {
    RuleProgram::new(pack, slot).is_ok_and(|program| program.contains_allocate_budget())
}

fn announced_bindings(spec: &PlaySpecRef<'_>, choices: &[TargetSelection]) -> TargetBindings {
    spec.targets
        .iter()
        .zip(choices)
        .map(|(spec, choice)| (spec.bind.index, choice.objects.clone()))
        .collect()
}

fn finalized_items<C: SpellChainItem>(
    priority: &Priority<C>,
    before: Option<ChainId>,
) -> Vec<FinalizedChainItem<'_>> {
    priority
        .chain()
        .iter()
        .filter(|entry| before.is_none_or(|current| entry.id < current))
        .filter_map(|entry| entry.payload.finalized(entry.id, entry.controller))
        .collect()
}
