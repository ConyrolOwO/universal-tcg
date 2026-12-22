//! 通用牌效的实体、区域、数值与条件表达式。

use super::instructions::Orientation;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 读取单个实体。过滤器把当前候选实体绑定到 current_target。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EntityExpr {
    #[serde(rename = "self")]
    SelfEntity {},
    CurrentTarget {},
    /// The outermost candidate, retained while a nested predicate scans other entities.
    RootCandidate {},
    Register {
        name: String,
    },
    Target {
        bind: String,
    },
    Input {
        name: String,
    },
}

/// 读取完整目标槽、命名实体集合，或按过滤器选择实体。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EntitySetExpr {
    Register {
        name: String,
    },
    Target {
        bind: String,
    },
    Input {
        name: String,
    },
    Entities {
        entities: Vec<EntityExpr>,
    },
    Matching {
        filter: Box<FilterExpr>,
    },
    /// Retain matching live objects in the original collection order.
    Filtered {
        entities: Box<EntitySetExpr>,
        filter: Box<FilterExpr>,
    },
    /// 取指定区域内满足过滤器的对象，保留它们的区内顺序。
    ZoneMembers {
        zone: ZoneExpr,
        filter: Box<FilterExpr>,
    },
    /// First N cards in zone order. A short zone yields all its current members.
    ZonePrefix {
        zone: ZoneExpr,
        count: u16,
        /// 在首个匹配对象后停止，保留该对象。没有匹配时仍取至数量上限。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_after: Option<Box<FilterExpr>>,
    },
}

/// 读取玩家身份或从实体关系取得玩家。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PlayerExpr {
    Actor {},
    Opponent { player: Box<PlayerExpr> },
    Controller { entity: EntityExpr },
    Owner { entity: EntityExpr },
    Register { name: String },
    Input { name: String },
    OutcomeLkiController { outcome: String },
    OutcomeLkiOwner { outcome: String },
}

/// 通过模式字典、玩家归属、实体位置或结果寄存器选择区域。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ZoneExpr {
    ZoneKind {
        zone: String,
    },
    Owned {
        zone: String,
        owner: PlayerExpr,
    },
    EntityZone {
        entity: EntityExpr,
    },
    Associated {
        entity: EntityExpr,
        relation: String,
    },
    Register {
        name: String,
    },
    Input {
        name: String,
    },
    OutcomeDestination {
        outcome: String,
    },
    OutcomeLkiZone {
        outcome: String,
    },
}

/// 匹配当前候选实体。RelatedTo 和 RelatedFrom 区分关系边的方向。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum FilterExpr {
    Any {},
    /// Match an object that performed a Move in the current turn.
    MovedThisTurn {},
    /// Token identity is retained when an object copies a printed card.
    IsToken {},
    /// 按当前卡牌定义的目录标识匹配，包含复制该定义的实体。
    CardIdentity {
        card: String,
    },
    Entity {
        entity: EntityExpr,
    },
    /// Match a live candidate from the same allocation, across incarnation changes.
    SameAllocation {
        entity: EntityExpr,
    },
    /// Match another live object's current logical card definition.
    SameDefinition {
        entity: EntityExpr,
    },
    /// Match the normalized printed name of another live object's definition.
    SamePrintedName {
        entity: EntityExpr,
    },
    /// Match a printed list entry, optionally by a text field within the entry.
    PrintedListContains {
        field: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        item_field: Option<String>,
        value: String,
    },
    InSet {
        entities: EntitySetExpr,
    },
    InZone {
        zone: ZoneExpr,
    },
    ZoneKind {
        zone: String,
    },
    CardType {
        card_type: String,
    },
    Trait {
        trait_name: String,
    },
    Keyword {
        keyword: String,
    },
    Orientation {
        orientation: Orientation,
    },
    ControlledBy {
        player: PlayerExpr,
    },
    OwnedBy {
        player: PlayerExpr,
    },
    RelatedTo {
        relation: String,
        entity: EntityExpr,
    },
    RelatedFrom {
        relation: String,
        entity: EntityExpr,
    },
    Compare {
        comparison: Comparison,
        left: IntExpr,
        right: IntExpr,
    },
    All {
        filters: Vec<FilterExpr>,
    },
    AnyOf {
        filters: Vec<FilterExpr>,
    },
    Not {
        filter: Box<FilterExpr>,
    },
    /// Restrict a target when declaring it. This conjunct is skipped once the target has been announced.
    AtDeclaration {
        filter: Box<FilterExpr>,
    },
}

/// 读取整数值、计数、派生属性或意图结果，并在这些值上求值。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum IntExpr {
    Constant {
        value: i32,
    },
    Register {
        name: String,
    },
    Input {
        name: String,
    },
    Count {
        entities: EntitySetExpr,
    },
    /// Read the highest value in the collection. An empty collection gives zero.
    MaxStat {
        entities: Box<EntitySetExpr>,
        stat: String,
    },
    SumStat {
        entities: Box<EntitySetExpr>,
        stat: String,
    },
    SumPrintedStat {
        entities: Box<EntitySetExpr>,
        stat: String,
    },
    If {
        condition: Box<BoolExpr>,
        then: Box<IntExpr>,
        #[serde(rename = "else")]
        otherwise: Box<IntExpr>,
    },
    DerivedStat {
        entity: EntityExpr,
        stat: String,
    },
    /// Read the definition's numeric value, with omitted values treated as zero.
    PrintedStat {
        entity: EntityExpr,
        stat: String,
    },
    Counter {
        entity: EntityExpr,
        counter: String,
    },
    PlayerResource {
        player: PlayerExpr,
        resource: String,
    },
    PlayerMetric {
        player: PlayerExpr,
        metric: String,
    },
    OutcomeActualCount {
        outcome: String,
    },
    OutcomeExcess {
        outcome: String,
    },
    OutcomeLkiStat {
        outcome: String,
        stat: String,
    },
    Add {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Subtract {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Multiply {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Divide {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Remainder {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Min {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Max {
        left: Box<IntExpr>,
        right: Box<IntExpr>,
    },
    Negate {
        value: Box<IntExpr>,
    },
}

/// 声明条件、结算分支与结构化结果的布尔判断。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BoolExpr {
    Constant {
        value: bool,
    },
    Register {
        name: String,
    },
    Input {
        name: String,
    },
    Not {
        value: Box<BoolExpr>,
    },
    All {
        conditions: Vec<BoolExpr>,
    },
    Any {
        conditions: Vec<BoolExpr>,
    },
    Compare {
        comparison: Comparison,
        left: IntExpr,
        right: IntExpr,
    },
    /// Check whether this player currently holds the turn.
    IsActivePlayer {
        player: PlayerExpr,
    },
    ZoneEquals {
        left: ZoneExpr,
        right: ZoneExpr,
    },
    ZoneHasKind {
        zone: ZoneExpr,
        zone_kind: String,
    },
    Matches {
        entity: EntityExpr,
        filter: Box<FilterExpr>,
    },
    HasPlayerHistory {
        player: PlayerExpr,
        history: String,
        excluding: EntityExpr,
    },
    EntityEventThisTurn {
        entity: EntityExpr,
        event: String,
    },
    OutcomeStatus {
        outcome: String,
        status: OutcomeStatus,
    },
    HasOutcomeDestination {
        outcome: String,
    },
    HasOutcomeLki {
        outcome: String,
    },
}

/// 对目标槽整体求值。SumStat 针对该槽内各候选实体的派生属性求和。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GroupExpr {
    SameZone {},
    DistinctControllers {},
    DistinctZones {
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        lock_at_announcement: bool,
    },
    CountAtMostStat {
        stat: String,
        source: EntityExpr,
    },
    SumStat {
        stat: String,
        comparison: Comparison,
        right: IntExpr,
    },
    /// Clamp each member's contribution to zero before summing.
    SumNonnegativeStat {
        stat: String,
        comparison: Comparison,
        right: IntExpr,
    },
    All {
        constraints: Vec<GroupExpr>,
    },
    Any {
        constraints: Vec<GroupExpr>,
    },
    Not {
        constraint: Box<GroupExpr>,
    },
}

/// 整数比较运算。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Comparison {
    Equal {},
    NotEqual {},
    Less {},
    LessOrEqual {},
    Greater {},
    GreaterOrEqual {},
}

/// 提交意图后记录的结算状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OutcomeStatus {
    Applied {},
    Replaced {},
    Fizzled {},
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_fields_on_stateless_and_nested_selectors() {
        assert!(serde_json::from_str::<EntityExpr>(r#"{"kind":"self","unrecognized":0}"#).is_err());
        assert!(
            serde_json::from_str::<FilterExpr>(
                r#"{
                "kind":"compare",
                "comparison":{"kind":"less","unexpected":true},
                "left":{"kind":"constant","value":2},
                "right":{"kind":"constant","value":3}
            }"#
            )
            .is_err()
        );
    }

    #[test]
    fn round_trips_counting_a_named_target_set() {
        let source = r#"{"kind":"count","entities":{"kind":"target","bind":"victims"}}"#;
        let expression: IntExpr = serde_json::from_str(source).unwrap();
        assert_eq!(
            expression,
            IntExpr::Count {
                entities: EntitySetExpr::Target {
                    bind: "victims".into(),
                }
            }
        );
        assert_eq!(serde_json::to_string(&expression).unwrap(), source);
    }
}
