//! 牌效结算指令、意图与有类型的调用参数。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{
    declarations::{EventFilter, GrantDuration, Modifier, PlayGrant, PlayMode},
    expr::{
        BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, GroupExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
};

/// 子程序参数与结算局部寄存器的值类型。
#[derive(Clone, Copy, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RegisterType {
    Int,
    Bool,
    Entity,
    EntitySet,
    Player,
    Zone,
    IntentOutcome,
    Mode,
    Allocation,
    ChainItem,
}

/// 只能引用调用帧的输入或同一结算体中已声明的寄存器。
#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BindingRef {
    Register { name: String },
    Input { name: String },
}

/// 调用或触发捕获的参数，每种参数明确携带自己的表达式类型。
#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operand {
    Int { value: IntExpr },
    Bool { value: BoolExpr },
    Entity { value: EntityExpr },
    EntitySet { value: EntitySetExpr },
    Player { value: PlayerExpr },
    Zone { value: ZoneExpr },
    IntentOutcome { value: BindingRef },
    Mode { value: BindingRef },
    Allocation { value: BindingRef },
    ChainItem { value: ChainItemExpr },
}

/// 方言算子的立即数参数。符号使用目标游戏注册表解释。
#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ImmediateArg {
    Int { value: i64 },
    Bool { value: bool },
    Text { value: String },
    Card { id: String },
    Zone { id: String },
    Stat { id: String },
    Trait { id: String },
    Keyword { id: String },
    Resource { id: String },
    Event { id: String },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChainItemExpr {
    Current {},
    Register { name: String },
    Input { name: String },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DamageTarget {
    Entity { entity: EntityExpr },
    Player { player: PlayerExpr },
}

/// A hit attributed to its named source in a simultaneous damage batch.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DirectedDamage {
    pub source: EntityExpr,
    pub target: EntityExpr,
    pub amount: IntExpr,
}

/// A fixed-amount slice in a simultaneous multi-group damage allocation.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DamageGroup {
    pub targets: EntitySetExpr,
    pub amount: IntExpr,
}

/// Resolve each entity and destination before the host processes the move group.
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DirectedMove {
    pub entity: EntityExpr,
    pub destination: ZoneExpr,
}

/// 区分先公开展示再自动选择和先私看再可选公开展示。
#[derive(Clone, Copy, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PrefixSelection {
    RevealThenAutomatic {},
    LookThenOptionalRevealOne {},
    /// Offer up to one matching card as a private draw, without revealing it.
    LookThenOptionalDrawOne {},
    /// After private-look reactions, take exactly one surviving card as a draw.
    LookThenChooseOne {},
    /// Place the chosen card in the selected zone without recording a draw.
    LookThenTakeOne {},
}

#[derive(Clone, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PrefixRemainder {
    RandomizedBottom {},
    /// Put the remaining inspected cards into this zone in original order.
    ToZone {
        zone: ZoneExpr,
    },
}

/// 只匹配恰有一种印刷类型，且该类型属于列举范围的牌定义。
#[derive(Clone, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PrintedCardFilter {
    pub card_types: Vec<String>,
    #[serde(default)]
    pub exclude_tokens: bool,
    #[serde(default)]
    pub stat_bounds: Vec<PrintedStatBounds>,
}

/// 边界包含端点。没有印刷整数值时使用 missing，未提供时该条件不匹配。
#[derive(Clone, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PrintedStatBounds {
    pub stat: String,
    #[serde(default)]
    pub min: Option<i32>,
    #[serde(default)]
    pub max: Option<i32>,
    #[serde(default)]
    pub missing: Option<i32>,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MoveReason {
    Effect,
    Discard,
    Return,
    Recall,
    Relocate,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    Top,
    Bottom,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    Ready,
    Exhausted,
    FaceUp,
    FaceDown,
    Attack,
    Defense,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RevealAudience {
    All {},
    Players { players: Vec<PlayerExpr> },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TokenDestination {
    ChooseLegal {},
    /// Use the original play's verified concealed site, when one was recorded.
    LockedZoneOrChooseLegal {},
    Fixed {
        zone: ZoneExpr,
    },
}

impl Default for TokenDestination {
    fn default() -> Self {
        Self::ChooseLegal {}
    }
}

impl TokenDestination {
    fn chooses_legal(&self) -> bool {
        matches!(self, Self::ChooseLegal {})
    }
}

/// 本回合限定的玩家级出牌修正。由宿主按合法出牌收据消耗一次性效果。
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlayModifier {
    EntryOrientation {
        orientation: Orientation,
    },
    GrantKeyword {
        keyword: String,
    },
    BonusDamage {
        amount: u32,
    },
    WaiveResource {
        resource: String,
        maximum: u32,
    },
    CounterBonus {
        counter: String,
        stat: String,
        amount: u32,
    },
    ExtraDestination {
        zone_kind: String,
    },
    WaivePlacementCost {
        zone_kind: String,
    },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ControlAlternative {
    /// Without a resource the transfer is unconditional, with no counter option.
    pub resource: Option<String>,
}

/// 提交给替代与提交管线的状态变化。牌面基础定义仍由卡库快照提供。
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Intent {
    /// Commit a variable resource payment during resolution. Its receipt exposes the amount.
    PayCost {
        cost: Box<super::declarations::Cost>,
    },
    RestrictPlayUntilTurnEnd {
        player: PlayerExpr,
        card_type: String,
    },
    /// Counter the preceding chain item and route its physical card to its owner.
    CounterChainItem {
        item: ChainItemExpr,
        owner_zone: String,
        /// The actor may spend one of this resource instead to take control
        /// and optionally redeclare the entire finalized item.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        control_instead: Option<ControlAlternative>,
    },
    DealDamage {
        target: DamageTarget,
        amount: IntExpr,
        #[serde(default)]
        source: Option<EntityExpr>,
    },
    /// 向每个成员施加同一伤害值，成员共用一次提交窗口。
    DealGroupDamage {
        targets: EntitySetExpr,
        amount: IntExpr,
        #[serde(default)]
        source: Option<EntityExpr>,
    },
    DealAllocatedDamage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        allocation: Option<BindingRef>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        groups: Vec<DamageGroup>,
        #[serde(default)]
        source: Option<EntityExpr>,
    },
    DealDamageBatch {
        hits: Vec<DirectedDamage>,
    },
    Draw {
        player: PlayerExpr,
        count: IntExpr,
    },
    /// Discard this many cards from the top of the player's draw pile through
    /// the game's deck-exhaustion policy.
    DiscardDeckTop {
        player: PlayerExpr,
        count: IntExpr,
    },
    /// Award match points through the game's scoring policy.
    AwardPoints {
        player: PlayerExpr,
        count: IntExpr,
    },
    /// 本回合下一次打出指定类型牌时，可额外支付其印刷费用，独立再执行一次。
    GrantNextPlayRepeatUntilTurnEnd {
        player: PlayerExpr,
        card_type: String,
    },
    GrantPlayModifierUntilTurnEnd {
        player: PlayerExpr,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        card_type: Option<String>,
        next_only: bool,
        modifier: PlayModifier,
    },
    /// 私下查看玩家所属区域的顶牌，可保持原位或移至同一区域的底部。
    InspectTop {
        player: PlayerExpr,
        zone: ZoneExpr,
    },
    /// 私下查看有序区域前若干张，任选置底，余下自行排序。
    InspectReorder {
        player: PlayerExpr,
        zone: ZoneExpr,
        max_count: u16,
    },
    WinGame {
        player: PlayerExpr,
    },
    /// 从同一区域有序取得最多四张，按印刷条件选至多一张并移动，其余按指定规则放回。
    InspectPrefix {
        player: PlayerExpr,
        zone: ZoneExpr,
        max_count: u16,
        selection: PrefixSelection,
        filter: PrintedCardFilter,
        selected_to: ZoneExpr,
        remainder: PrefixRemainder,
    },
    /// 按顺序登记待打出的单位衍生物，再逐个结算部署和入场规则。
    PlayUnitTokens {
        player: PlayerExpr,
        token_card: String,
        count: IntExpr,
        #[serde(default, skip_serializing_if = "TokenDestination::chooses_legal")]
        destination: TokenDestination,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        ready: bool,
    },
    /// Queue token plays at a fixed destination or let the player choose
    /// a legal destination of the specified zone kind for each token.
    QueueTokenPlays {
        player: PlayerExpr,
        token_card: String,
        count: IntExpr,
        destination: ZoneExpr,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        ready: bool,
    },
    Move {
        cards: EntitySetExpr,
        to: ZoneExpr,
        #[serde(default)]
        position: Option<Placement>,
        #[serde(default)]
        reason: Option<MoveReason>,
        #[serde(default)]
        preserve_orientation: bool,
    },
    /// Apply separate routes in declaration order within one movement observation window.
    MoveAlongRoutes {
        routes: Vec<DirectedMove>,
        reason: MoveReason,
        #[serde(default)]
        preserve_orientation: bool,
    },
    /// 依原顺序移动来源区的顶端一批牌，以同一个提交确定入场朝向。
    MovePrefix {
        player: PlayerExpr,
        from: ZoneExpr,
        to: ZoneExpr,
        count: IntExpr,
        orientation: Orientation,
    },
    /// 同批返回至各实体所有者的对应区域，应用返回事件及对象离区政策。
    ReturnToOwner {
        cards: EntitySetExpr,
        zone: String,
    },
    /// 将牌按起点和原所有者分组，作为一次指令移入相应区域。
    MoveToOwner {
        cards: EntitySetExpr,
        zone: String,
    },
    /// 重验两个原对象，再由宿主在同一个提交中更新位置及关系边。
    Attach {
        relation: String,
        attachment: EntityExpr,
        host: EntityExpr,
        attachment_filter: Box<FilterExpr>,
        host_filter: Box<FilterExpr>,
    },
    /// Remove the specified relation edge if it still links these objects.
    Detach {
        relation: String,
        attachment: EntityExpr,
        host: EntityExpr,
    },
    Destroy {
        cards: EntitySetExpr,
    },
    /// 指定实际执行消灭动作的玩家，保留原效果来源。
    DestroyBy {
        player: PlayerExpr,
        cards: EntitySetExpr,
    },
    /// Install this card's replacement for the original subject until turn end.
    /// A host finishes any pending damage choices before accepting this intent.
    RegisterTurnReplacement {
        rule_ref: String,
        subject: EntityExpr,
    },
    /// Schedule a turn before the next ordinary turn without moving its cursor.
    QueueExtraTurn {
        player: PlayerExpr,
    },
    AddResource {
        player: PlayerExpr,
        resource: String,
        count: IntExpr,
    },
    ChangeKeyword {
        target: EntityExpr,
        keyword: String,
        present: bool,
        duration: Box<GrantDuration>,
    },
    /// 向仍合格的不同对象一并授予关键字，并以单个事件报告整批结果。
    GrantKeywords {
        targets: EntitySetExpr,
        grants: Vec<KeywordGrant>,
        active_zones: Vec<String>,
        card_type: String,
        duration: Box<GrantDuration>,
    },
    AddModifier {
        target: EntityExpr,
        layer: String,
        modifier: Box<Modifier>,
        duration: Box<GrantDuration>,
    },
    /// 将同一修正应用于整组实体，只提交一次事件。
    AddGroupModifier {
        targets: EntitySetExpr,
        layer: String,
        modifier: Box<Modifier>,
        duration: Box<GrantDuration>,
    },
    SetCounter {
        target: EntityExpr,
        counter: String,
        amount: IntExpr,
    },
    /// 按规则定义的容量向合格对象添加计数器，再发布整个批次的事件。
    AddCounters {
        targets: EntitySetExpr,
        counter: String,
        amount: IntExpr,
    },
    SetOrientation {
        target: EntityExpr,
        orientation: Orientation,
    },
    /// 在同一事件内改变每个合格成员的朝向。
    SetGroupOrientation {
        targets: EntitySetExpr,
        orientation: Orientation,
    },
    Reveal {
        cards: EntitySetExpr,
        audience: RevealAudience,
        /// 执行展示的玩家。未指定时由规则集判定。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        revealer: Option<PlayerExpr>,
    },
    /// Reveal a zone's current members while this chain item resolves.
    RevealZoneForResolution {
        zone: ZoneExpr,
        audience: RevealAudience,
    },
    /// Let the viewer see current and future cards in the specified controlled
    /// zone kind until the current turn ends. The host checks eligible cards.
    GrantControlledZoneVisibilityUntilTurnEnd {
        zone: String,
        controller: PlayerExpr,
        viewer: PlayerExpr,
    },
    Shuffle {
        zone: ZoneExpr,
    },
    GainLife {
        player: PlayerExpr,
        amount: IntExpr,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct KeywordGrant {
    pub keyword: String,
    #[serde(default)]
    pub argument: Option<IntExpr>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionVisibility {
    #[default]
    Public,
    PrivateSearch,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TriggerDuration {
    NextOccurrence {},
    UntilEndOfTurn {},
    UntilEvent {
        event: Box<EventFilter>,
    },
    NextOccurrences {
        count: u16,
        #[serde(rename = "event")]
        expires: Box<EventFilter>,
    },
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexiveSourceExit {
    pub zone: String,
    #[serde(default)]
    pub optional: bool,
    /// 可选反身触发在加入连锁时由控制者支付的资源。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optional_fee: Option<ReflexiveFee>,
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReflexiveFee {
    pub resource: String,
    pub amount: u32,
}

/// 牌效源码的结算指令。控制流使用嵌套的类型化作用域。
#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Instruction {
    /// 把表达式值写入局部寄存器，供后续指令或触发捕获使用。
    Bind { bind: String, value: Operand },
    /// 提交意图，可把结果绑定为 IntentOutcome。
    EmitIntent {
        intent: Box<Intent>,
        #[serde(default)]
        bind: Option<String>,
    },
    /// 替代效果可以取消当前待提交的意图。
    ReplaceOriginal {},
    /// 在结算过程中选取实体，绑定 EntitySet。
    SelectCards {
        player: PlayerExpr,
        filter: Box<FilterExpr>,
        count: [u16; 2],
        #[serde(default)]
        group_constraint: Option<Box<GroupExpr>>,
        #[serde(default)]
        visibility: SelectionVisibility,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        ordered: bool,
        bind: String,
    },
    /// 选择并运行模式，可将选中模式的标识绑定为 Mode。
    ChooseMode {
        player: PlayerExpr,
        modes: Vec<PlayMode>,
        #[serde(default)]
        bind: Option<String>,
    },
    /// 向候选实体分配预算，绑定 Allocation。
    AllocateBudget {
        player: PlayerExpr,
        candidates: EntitySetExpr,
        budget: IntExpr,
        #[serde(default)]
        min_each: Option<Box<IntExpr>>,
        #[serde(default)]
        max_each: Option<Box<IntExpr>>,
        #[serde(default)]
        allow_unused: bool,
        bind: String,
    },
    /// 通过统一打牌管线处理即时打出提议，可绑定 IntentOutcome。
    OfferPlay {
        player: PlayerExpr,
        grant: Box<PlayGrant>,
        #[serde(default)]
        optional: bool,
        #[serde(default)]
        bind: Option<String>,
    },
    Branch {
        condition: Box<BoolExpr>,
        then: Vec<Instruction>,
        #[serde(default, rename = "else")]
        otherwise: Vec<Instruction>,
    },
    /// 在每次迭代的局部作用域中绑定该次处理的 Entity。
    ForEach {
        entities: EntitySetExpr,
        bind: String,
        body: Vec<Instruction>,
    },
    /// 按连锁项原先声明的目标条件验证替换结果。
    RetargetChainItem {
        item: ChainItemExpr,
        target_slot: String,
        replacement: EntitySetExpr,
    },
    RegisterDelayedTrigger {
        event: Box<EventFilter>,
        duration: TriggerDuration,
        body_ref: String,
        #[serde(default)]
        capture_regs: Vec<Operand>,
        /// Append each matching event's committed subject to the body inputs.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        capture_event_subject: bool,
    },
    EmitReflexiveTrigger {
        body_ref: String,
        #[serde(default)]
        capture_regs: Vec<Operand>,
        /// Deliver after the parent finishes. Rebind the source only from its
        /// actual exit into the configured zone.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        after_source_exit: Option<ReflexiveSourceExit>,
    },
    CallSubroutine {
        name: String,
        #[serde(default)]
        args: Vec<Operand>,
        #[serde(default)]
        bind: Option<String>,
    },
    Return {
        #[serde(default)]
        value: Option<Operand>,
    },
    DialectOp {
        op_id: String,
        #[serde(default)]
        imm_args: Vec<ImmediateArg>,
    },
}
