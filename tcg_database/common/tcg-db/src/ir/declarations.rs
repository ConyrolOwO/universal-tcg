//! 打出路径、持续修正、替代与牌效注册声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::expr::{BoolExpr, EntityExpr, FilterExpr, GroupExpr, IntExpr, PlayerExpr, ZoneExpr};
use super::instructions::{Instruction, Orientation, RegisterType};

/// 一张卡的打出路径、声明目标和可选模式。
#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlaySpec {
    #[serde(default)]
    pub default: Option<PlayGrant>,
    #[serde(default)]
    pub alt_routes: Vec<PlayGrant>,
    #[serde(default)]
    pub additional_cost: Option<CostBundle>,
    #[serde(default)]
    pub repeat_costs: Vec<RepeatCost>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_after_cost: Option<EntryAfterCost>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_orientation: Option<Orientation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concealed: Option<ConcealedPlaySpec>,
    /// Adds legal destinations for the default play.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_destination: Option<ExtraPlayDestination>,
    /// Restrict otherwise legal placements to a zone where the actor caused
    /// the specified event this turn, including plays offered by another effect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_destination: Option<RequiredPlayDestination>,
    /// Adds zones containing a card of this type controlled by the actor.
    /// The added timing permits only destinations meeting that condition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timed_destination: Option<TimedPlayDestination>,
    #[serde(default)]
    pub targets: Vec<TargetSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_zone: Option<DeclaredZoneSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone_first: Option<ZoneFirstSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordered_pair: Option<OrderedTargetPair>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_disclosure: Option<ObjectDisclosure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_target: Option<ChainTarget>,
    #[serde(default)]
    pub modes: Option<ModeSelection>,
}

/// Optional selection of a hand card to disclose or a controlled board object.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ObjectDisclosure {
    /// Match the disclosed card before paying, independently of the play's targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<FilterExpr>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trait_id: Option<String>,
    /// Orientation on entry after the authenticated disclosure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_orientation: Option<Orientation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyword: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub non_token: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_face_down: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary: Option<DisclosureSecondarySelection>,
}

/// Objects chosen after the ordinary targets when a disclosure was elected.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DisclosureSecondarySelection {
    pub zone_kind: String,
    pub card_type: String,
    pub maximum: u16,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RequiredPlayDestination {
    pub zone_kind: String,
    pub event: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TimedPlayDestination {
    pub timing: String,
    pub zone_kind: String,
    pub card_type: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub any_controller: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExtraPlayDestination {
    /// The zone where the acting player currently holds the attacking role.
    ActorAttacking { zone_kind: String },
    UncontrolledWithout {
        zone_kind: String,
        card_type: String,
    },
    OpponentWith {
        zone_kind: String,
        card_type: String,
    },
}

/// Select a physical zone after the named target is announced. Its binding is
/// available to the resolution after intervening actions and target rechecks.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeclaredZoneSelection {
    pub target: String,
    pub bind: String,
    pub public_zones: Vec<String>,
    pub target_controller_zones: Vec<String>,
    pub exclude_current: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub following_target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub following_bind: Option<String>,
    /// An auxiliary role with count [0, 1] that must be chosen if its filter matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_if_available: Option<String>,
}

/// Lock a location first, then declare an object in the required location.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ZoneFirstSelection {
    pub bind: String,
    pub target: String,
    pub zone_kind: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub actor_controlled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor_object_type: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub use_locked_zone: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub target_in_selected_zone: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_target_in_any_zone: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opponent_zone_kind: Option<String>,
}

/// Select a physical zone before choosing the associated required target.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TriggerZoneTargetSpec {
    pub bind: String,
    pub zone_kind: String,
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_play_lock: Option<CompletedPlayZoneLock>,
}

/// If the original play began in this kind of zone, constrain the declared
/// zone to the witnessed landing. A live-source requirement follows that play.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompletedPlayZoneLock {
    pub origin_kind: String,
    pub require_live_source: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_card_type: Option<String>,
}

/// Two distinct objects with required roles selected in order before quoting.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderedTargetPair {
    pub first: String,
    pub second: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub distinct_locations: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub same_controller: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub same_location: bool,
}

/// A finalized item declared before commitment and revalidated for resolution.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChainTarget {
    pub bind: String,
    pub valid: String,
    pub controlled_by_actor: Option<String>,
    pub kinds: Vec<ChainEntryKind>,
    pub card_type: Option<String>,
    pub opponent_only: bool,
    pub after_target: Option<String>,
    pub printed_limits: Vec<ChainPrintedLimit>,
    pub read_printed_stat: Option<ChainPrintedRead>,
    pub objects: Option<ChainTargetObjects>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChainEntryKind {
    Card,
    Activated,
    Triggered,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChainPrintedLimit {
    pub stat: String,
    pub minimum: u16,
    pub maximum: u16,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChainPrintedRead {
    pub stat: String,
    pub bind: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChainTargetObjects {
    pub filter: FilterExpr,
    pub minimum: u16,
    pub maximum: u16,
    pub includes_previous_target: bool,
}

/// A private placement in an eligible zone, followed by a play on a later turn.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConcealedPlaySpec {
    pub origin_zones: Vec<String>,
    pub locked_zone: String,
    pub private_zone: String,
    pub cover_timing: TimingOverride,
    pub cover_cost: CostBundle,
    pub reveal_timing: TimingOverride,
    pub reveal_base_cost: CostOverride,
    pub target_scope: RevealTargetScope,
    /// Require an available reveal target even when the minimum selection is zero.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reveal_requires_target_candidate: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RevealTargetScope {
    Declared,
    LockedZone,
}

/// Override the entry orientation after the named optional cost commits.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EntryAfterCost {
    pub cost: String,
    pub orientation: Orientation,
}

/// 允许适用实体从指定区域走同一打出流程。
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlayGrant {
    #[serde(default)]
    pub id: Option<String>,
    pub origin_zones: Vec<String>,
    /// 省略时只适用于此牌效所属的实体。
    #[serde(default)]
    pub target_filter: Option<FilterExpr>,
    #[serde(default)]
    pub timing: TimingOverride,
    #[serde(default)]
    pub cost_override: CostOverride,
    #[serde(default)]
    pub condition: Option<BoolExpr>,
    #[serde(default)]
    pub exit_replacement: Option<ZoneExpr>,
    #[serde(default)]
    pub duration: GrantDuration,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TimingOverride {
    Inherit {},
    Named { timing: String },
    Immediate {},
    ImmediateNamed { timing: String },
}

impl Default for TimingOverride {
    fn default() -> Self {
        Self::Inherit {}
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CostOverride {
    /// 基础费用由当前快照的玩法定义提供。
    Base {},
    Alternative {
        cost: CostBundle,
    },
    Free {},
    /// 指定资源的基础费用归零，其他资源与后续追加费用保持原规则。
    WaiveBase {
        resource: String,
    },
    Discount {
        adjustments: Vec<ResourceDiscount>,
    },
}

impl Default for CostOverride {
    fn default() -> Self {
        Self::Base {}
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResourceDiscount {
    pub resource: String,
    pub amount: IntExpr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GrantDuration {
    Static {},
    UntilEndOfNextTurn {},
    UntilEndOfTurn {},
    UntilEvent { event: Box<EventFilter> },
    OneShotImmediate {},
}

impl Default for GrantDuration {
    fn default() -> Self {
        Self::Static {}
    }
}

/// 按顺序支付各阶段的费用。
#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CostBundle {
    #[serde(default)]
    pub stages: Vec<CostStage>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CostStage {
    pub payments: Vec<Cost>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Cost {
    Resource {
        /// 省略时由正在打出或启动能力的玩家支付。
        #[serde(default)]
        payer: Option<PlayerExpr>,
        resource: String,
        amount: IntExpr,
    },
    /// Pay the amount from any combination of the named resources.
    AnyResource {
        #[serde(default)]
        payer: Option<PlayerExpr>,
        resources: Vec<String>,
        amount: IntExpr,
    },
    /// Pay any affordable nonnegative amount, binding the total actually spent.
    VariableResource {
        resources: Vec<String>,
        bind: String,
    },
    /// Credit a resource as part of an atomic payment or production transaction.
    Credit {
        player: PlayerExpr,
        resource: String,
        amount: IntExpr,
    },
    Object {
        action: ObjectCostAction,
        candidates: FilterExpr,
        count: [u16; 2],
        #[serde(default)]
        bind: Option<String>,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObjectCostAction {
    Discard {},
    Sacrifice {},
    Destroy {},
    Exhaust {},
    Reveal {},
    Move {
        destination: ZoneExpr,
    },
    /// Shuffle only the selected objects and append them to the destination.
    Recycle {
        destination: ZoneExpr,
    },
    RemoveCounter {
        counter: String,
        amount: IntExpr,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RepeatCost {
    pub id: String,
    pub cost: CostBundle,
    pub max_repetitions: u16,
    #[serde(default)]
    pub condition: Option<BoolExpr>,
    /// 每支付一次该费用，可以额外选择的模式数量。
    #[serde(default)]
    pub extra_mode_selections: u16,
    /// 每支付一次该费用，增加的独立目标声明及结算次数。
    #[serde(default, skip_serializing_if = "is_zero")]
    pub extra_resolutions: u16,
}

fn is_zero(value: &u16) -> bool {
    *value == 0
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModeSelection {
    /// 额外费用增加选择额度前的最小和最大选择数量。
    pub count: [u16; 2],
    pub distinct: bool,
    pub options: Vec<PlayMode>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlayMode {
    /// Choices that are required only if this particular mode was selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_target: Option<ChainTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_zone: Option<DeclaredZoneSelection>,
    pub id: String,
    #[serde(default)]
    pub condition: Option<BoolExpr>,
    #[serde(default)]
    pub additional_cost: Option<CostBundle>,
    #[serde(default)]
    pub targets: Vec<TargetSpec>,
    pub body: Vec<Instruction>,
}

/// 供宣告选择与结算重验共同使用的目标槽。
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TargetSpec {
    pub bind: String,
    /// 最少与最多需要声明的目标数量，按闭区间解释。
    pub count: [u16; 2],
    pub item_filter: FilterExpr,
    #[serde(default)]
    pub group_constraint: Option<GroupExpr>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaticAbility {
    pub id: String,
    pub active_zones: Vec<String>,
    pub filter: FilterExpr,
    #[serde(default)]
    pub condition: Option<BoolExpr>,
    pub layer: String,
    pub modifiers: Vec<Modifier>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Modifier {
    Stat {
        stat: String,
        operation: StatOperation,
        amount: IntExpr,
    },
    SwapStats {
        left: String,
        right: String,
    },
    AddKeyword {
        keyword: String,
        #[serde(default)]
        argument: Option<IntExpr>,
    },
    RemoveKeyword {
        keyword: String,
    },
    RemoveAllAbilities {},
    /// As this attachment first binds its host, have its controller choose a
    /// different friendly object to copy until the attachment ends.
    CopyOnAttach {},
    AddTrait {
        trait_id: String,
    },
    RemoveTrait {
        trait_id: String,
    },
    AddType {
        card_type: String,
    },
    RemoveType {
        card_type: String,
    },
    SetTypes {
        card_types: Vec<String>,
    },
    SetController {
        player: PlayerExpr,
    },
    Restrict {
        restriction: Restriction,
    },
    GrantPlay {
        grant: Box<PlayGrant>,
    },
    /// Make the named activated effect available on each matching object.
    /// The static filter is evaluated for the player requesting activation.
    GrantActivation {
        ability_id: String,
    },
    PlayCostDiscount {
        adjustment: ResourceDiscount,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        destination: Option<ZoneExpr>,
        active_turn_only: bool,
        first_matching_play_each_turn: bool,
    },
    PlayCostIncrease {
        resource: String,
        amount: IntExpr,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StatOperation {
    Set {},
    Add {},
    Multiply {},
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Restriction {
    Target {
        #[serde(default)]
        by: Option<PlayerExpr>,
        #[serde(default)]
        source: Option<FilterExpr>,
    },
    Action {
        action: String,
        #[serde(default)]
        by: Option<PlayerExpr>,
        #[serde(default)]
        condition: Option<BoolExpr>,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct IntentFilter {
    pub intent: String,
    #[serde(default)]
    pub actor: Option<PlayerExpr>,
    #[serde(default)]
    pub subject: Option<FilterExpr>,
    #[serde(default)]
    pub source: Option<EntityExpr>,
    #[serde(default)]
    pub from: Option<ZoneExpr>,
    #[serde(default)]
    pub to: Option<ZoneExpr>,
    #[serde(default)]
    pub condition: Option<BoolExpr>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Replacement {
    pub id: String,
    pub active_zones: Vec<String>,
    pub filter: IntentFilter,
    /// Only a resolved registration can activate a rule with this flag.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub requires_registration: bool,
    /// Supplies the affected object to the replacement body without a target choice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bind_subject: Option<String>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub chooser: Option<PlayerExpr>,
    pub body: Vec<Instruction>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EventFilter {
    pub event: String,
    #[serde(default)]
    pub player: Option<PlayerExpr>,
    #[serde(default)]
    pub subject: Option<FilterExpr>,
    #[serde(default)]
    pub from: Option<ZoneExpr>,
    #[serde(default)]
    pub to: Option<ZoneExpr>,
    #[serde(default)]
    pub condition: Option<BoolExpr>,
    #[serde(default)]
    pub require_last_timing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_play: Option<CompletedPlayFilter>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CompletedPlayFilter {
    #[serde(default)]
    pub card_type: Option<String>,
    #[serde(default)]
    pub card_only: bool,
    #[serde(default)]
    pub exclude_source: bool,
    #[serde(default)]
    pub minimum_printed: Vec<PrintedThreshold>,
    #[serde(default)]
    pub minimum_paid: Vec<PaidResourceThreshold>,
    #[serde(default)]
    pub ordinal: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_zone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded_origin_zone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_player: Option<PlayTurnRelation>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paid_components: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required_facts: Vec<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlayTurnRelation {
    Own,
    Other,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrintedThreshold {
    pub stat: String,
    pub minimum: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PaidResourceThreshold {
    pub resource: String,
    pub minimum: u32,
}

/// Selects the state used for the source's identity, active zone and controller.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TriggerCapture {
    #[default]
    Current,
    /// Declare one of the modal effects from this source for the same event.
    /// Each alternative has its own targets and usage limit.
    Modal,
    SourceLastKnown,
    /// Use the original source snapshot and bind its last occupied zone.
    SourceLastKnownOrigin,
    /// Capture the committed event's origin zone as the `event_origin` input.
    EventOrigin,
    /// Capture the committed event's selected destination as `event_destination`.
    EventDestination,
    /// Capture the committed event's numerical amount as `event_amount`.
    EventAmount,
    /// Bind both committed endpoints as `event_origin` and `event_destination`.
    EventRoute,
    /// Bind the committed event's subject as the `event_subject` input.
    EventSubject,
    /// Capture the event's subject and its destination independently.
    EventDestinationSubject,
    /// Use the committed event actor while retaining the ability's source.
    EventActor,
    /// Use the event actor and bind the subject as `event_actor_subject`.
    EventActorSubject,
    /// The declaration belongs to a donor, but the triggered ability comes from its event subject.
    SubjectAsSource,
    /// Project the event subject into the source and bind the original donor.
    SubjectAsSourceWithDonor,
}

impl TriggerCapture {
    fn is_current(&self) -> bool {
        matches!(self, Self::Current)
    }
}

/// Player declared by the controller before an effect enters the chain.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlayerTargetSpec {
    Opponent { bind: String },
    AnyPlayer { bind: String },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Effect {
    ResolveWithPlayerTarget {
        id: String,
        player_target: PlayerTargetSpec,
        body: Vec<Instruction>,
    },
    Resolve {
        id: String,
        #[serde(default)]
        active_zones: Vec<String>,
        #[serde(default)]
        targets: Vec<TargetSpec>,
        #[serde(default)]
        condition: Option<BoolExpr>,
        #[serde(default)]
        usage_limit: Option<UsageLimit>,
        body: Vec<Instruction>,
    },
    Triggered {
        id: String,
        active_zones: Vec<String>,
        event: Box<EventFilter>,
        #[serde(default, skip_serializing_if = "TriggerCapture::is_current")]
        capture: TriggerCapture,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keyword: Option<String>,
        #[serde(default)]
        optional: bool,
        #[serde(default)]
        chooser: Option<PlayerExpr>,
        /// Pay these costs before announcing the captured trigger.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        finalization_cost: Option<CostBundle>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        player_target: Option<PlayerTargetSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        zone_target: Option<TriggerZoneTargetSpec>,
        #[serde(default)]
        targets: Vec<TargetSpec>,
        #[serde(default)]
        condition: Option<BoolExpr>,
        #[serde(default)]
        usage_limit: Option<UsageLimit>,
        body: Vec<Instruction>,
    },
    Activated {
        id: String,
        active_zones: Vec<String>,
        timing: TimingOverride,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        allow_consumed_source: bool,
        /// Lock object cost choices before declaring targets. Payment still
        /// commits only once both sets of choices have been validated.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        objects_before_targets: bool,
        #[serde(default)]
        cost: CostBundle,
        #[serde(default)]
        targets: Vec<TargetSpec>,
        /// 宣告时检查，结算过程中由指令自身重验所需对象。
        #[serde(default)]
        condition: Option<BoolExpr>,
        #[serde(default)]
        usage_limit: Option<UsageLimit>,
        body: Vec<Instruction>,
    },
}

/// 计数聚合身份与重置时点独立声明。
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UsageLimit {
    PerIncarnation {
        count: u16,
        reset: UsageReset,
    },
    /// Reserve a live trigger's use when its event is captured.
    PerIncarnationOnCapture {
        count: u16,
        reset: UsageReset,
    },
    PerEntity {
        count: u16,
        reset: UsageReset,
    },
    /// Reserve the ability's use for this physical entity when the event is captured.
    PerEntityOnCapture {
        count: u16,
        reset: UsageReset,
    },
    PerCardDefPerPlayer {
        count: u16,
        reset: UsageReset,
    },
    PerEntityPerPlayer {
        count: u16,
        reset: UsageReset,
    },
    /// Reserve the ability's use for this player when the event is captured.
    PerEntityPerPlayerOnCapture {
        count: u16,
        reset: UsageReset,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum UsageReset {
    Never {},
    PerTurn {},
    PerRound {},
    OnEvent { event: Box<EventFilter> },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Subroutine {
    pub id: String,
    #[serde(default)]
    pub parameters: Vec<SubroutineParameter>,
    #[serde(default)]
    pub return_type: Option<RegisterType>,
    pub body: Vec<Instruction>,
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubroutineParameter {
    pub name: String,
    pub register_type: RegisterType,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_fields_on_empty_declaration_variants() {
        assert!(serde_json::from_str::<CostOverride>(r#"{"kind":"base"}"#).is_ok());
        assert!(serde_json::from_str::<CostOverride>(r#"{"kind":"base","cost":3}"#).is_err());
        assert!(
            serde_json::from_str::<Modifier>(r#"{"kind":"remove_all_abilities","layer":"other"}"#)
                .is_err()
        );
        assert!(serde_json::from_str::<UsageReset>(r#"{"kind":"per_turn","player":1}"#).is_err());
    }
}
