//! 游戏无关的卡牌端口签名、抽象对象域与 16 位协同关系矩阵数据模型。

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tcg_pack::CardDefId;

use crate::ir::{declarations::CompletedPlayFilter, expr::FilterExpr};

/// 16 位协同关系位布局（对齐《构筑协同关系图方案》第 5 节）。
pub mod syn_bits {
    pub const TRIGGERS_FWD: u16 = 1 << 0;
    pub const TRIGGERS_REV: u16 = 1 << 1;
    pub const ENABLES_FWD: u16 = 1 << 2;
    pub const ENABLES_REV: u16 = 1 << 3;
    pub const MODIFIES_FWD: u16 = 1 << 4;
    pub const MODIFIES_REV: u16 = 1 << 5;
    pub const FETCHES_FWD: u16 = 1 << 6;
    pub const FETCHES_REV: u16 = 1 << 7;
    pub const ANSWERS_FWD: u16 = 1 << 8;
    pub const ANSWERS_REV: u16 = 1 << 9;
    /// 静态离线表恒置 0，运行时动态层按合法目标填入。
    pub const NOW: u16 = 1 << 10;
    /// 消费端过滤式在非衍生物卡池中的命中率 <= 25%。
    pub const SPECIFIC: u16 = 1 << 11;
    /// 边位于特异性 `TRIGGERS | ENABLES` 有向图的非平凡强连通分量上。
    pub const LOOP: u16 = 1 << 12;
    pub const SUPPRESSES_FWD: u16 = 1 << 13;
    pub const SUPPRESSES_REV: u16 = 1 << 14;

    pub const SAME_SEAT_RELATIONS: u16 = TRIGGERS_FWD
        | TRIGGERS_REV
        | ENABLES_FWD
        | ENABLES_REV
        | MODIFIES_FWD
        | MODIFIES_REV
        | FETCHES_FWD
        | FETCHES_REV;
    pub const CROSS_SEAT_RELATIONS: u16 =
        ANSWERS_FWD | ANSWERS_REV | SUPPRESSES_FWD | SUPPRESSES_REV;
}

/// 玩家头节点规则行为压制掩码（供 `SUPPRESSES` 指向对手玩家头时使用）。
pub mod rule_suppression_bits {
    pub const SCORE: u8 = 1 << 0;
    pub const ATTACK: u8 = 1 << 1;
    pub const DRAW: u8 = 1 << 2;
    pub const ABILITY: u8 = 1 << 3;
    pub const PLAY_CARD: u8 = 1 << 4;
    pub const RESOURCE: u8 = 1 << 5;
    pub const MOVE: u8 = 1 << 6;
}

/// 跨游戏共享的 14 类通用事件分类。
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventClass {
    Play,
    Enter,
    Leave,
    Move,
    Attack,
    Defend,
    CombatResult,
    ControlZone,
    Score,
    Draw,
    Resource,
    Counter,
    Stat,
    Phase,
}

/// 端口在 AST 中的提取来源。
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PortVia {
    SelfLifecycle,
    EffectBody,
    Trigger,
    Target,
    Condition,
    Cost,
    PlayGrant,
}

/// 端口生效时点。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Timing {
    #[default]
    Immediate,
    Delayed,
    NextTurn,
}

/// 相对效果控制者的阵营归属。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SeatRel {
    Own,
    Opp,
    #[default]
    Any,
}

impl SeatRel {
    pub fn invert(self) -> Self {
        match self {
            Self::Own => Self::Opp,
            Self::Opp => Self::Own,
            Self::Any => Self::Any,
        }
    }

    pub fn join(self, other: Self) -> Self {
        if self == other { self } else { Self::Any }
    }

    pub fn meet(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Any, x) | (x, Self::Any) => Some(x),
            (a, b) if a == b => Some(a),
            _ => None,
        }
    }
}

/// 两张卡牌在关系判定时的控制者对齐方式。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SeatAlignment {
    /// 构筑内己方协同（A 与 B 由同一玩家控制）。
    SameSeat,
    /// 跨玩家对抗（A 与 B 由互为对手的两名玩家控制）。
    OppositeSeat,
}

impl SeatAlignment {
    /// 将相对于 A 的阵营投影到相对于 B 的阵营坐标系。
    pub fn project_a_to_b(self, rel_a: SeatRel) -> SeatRel {
        match self {
            Self::SameSeat => rel_a,
            Self::OppositeSeat => rel_a.invert(),
        }
    }
}

/// Kleene 三值逻辑真值。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatchTruth {
    Yes,
    Maybe,
    No,
}

impl MatchTruth {
    #[inline]
    pub fn negate(self) -> Self {
        match self {
            Self::Yes => Self::No,
            Self::No => Self::Yes,
            Self::Maybe => Self::Maybe,
        }
    }

    #[inline]
    pub fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::No, _) | (_, Self::No) => Self::No,
            (Self::Yes, Self::Yes) => Self::Yes,
            _ => Self::Maybe,
        }
    }

    #[inline]
    pub fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::Yes, _) | (_, Self::Yes) => Self::Yes,
            (Self::No, Self::No) => Self::No,
            _ => Self::Maybe,
        }
    }

    #[inline]
    pub fn may_hold(self) -> bool {
        self != Self::No
    }
}

/// 闭区间整数抽象域 `[min, max]`。
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct Interval {
    pub min: i32,
    pub max: i32,
}

impl Default for Interval {
    fn default() -> Self {
        Self::ANY
    }
}

impl Interval {
    pub const ANY: Self = Self {
        min: i32::MIN / 4,
        max: i32::MAX / 4,
    };

    pub const fn exact(value: i32) -> Self {
        Self {
            min: value,
            max: value,
        }
    }

    pub const fn at_least(min: i32) -> Self {
        Self {
            min,
            max: Self::ANY.max,
        }
    }

    pub const fn at_most(max: i32) -> Self {
        Self {
            min: Self::ANY.min,
            max,
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        Self {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }

    pub fn union_hull(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub const fn is_empty(self) -> bool {
        self.min > self.max
    }

    pub const fn is_exact(self) -> Option<i32> {
        if self.min == self.max {
            Some(self.min)
        } else {
            None
        }
    }
}

/// 三值标签/特征集合：前 128 个字典符号走位掩码，超界符号走驻留字符串（兼容 MTG 数百子类型）。
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
pub struct TagSet {
    /// 位 i = 1 表示已知标签 i 是否存在；位 i = 0 表示未知（`Maybe`）。
    pub known_mask: u128,
    /// 在 `known_mask` 位 i = 1 的前提下，位 i = 1 表示存在，0 表示不存在。
    pub present_mask: u128,
    /// `extra_known` 之外的字符串视为未知；在 `extra_known` 内则由布尔值表示存在或缺失。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_known: BTreeMap<String, bool>,
}

impl TagSet {
    /// 未知任意对象（所有标签均为 `Maybe`）。
    pub fn unknown() -> Self {
        Self::default()
    }

    /// 印刷卡面确定集合：给定出现集合，其余全部已知为 `false`。
    pub fn exact_printed(
        present_bits: u128,
        all_known_bits: u128,
        extra_present: BTreeSet<String>,
    ) -> Self {
        let mut extra_known = BTreeMap::new();
        for item in extra_present {
            extra_known.insert(item, true);
        }
        Self {
            known_mask: all_known_bits,
            present_mask: present_bits,
            extra_known,
        }
    }

    pub fn require_tag(&mut self, bit: Option<u32>, raw_lower: &str, present: bool) {
        if let Some(id) = bit
            && id < 128
        {
            let mask = 1u128 << id;
            self.known_mask |= mask;
            if present {
                self.present_mask |= mask;
            } else {
                self.present_mask &= !mask;
            }
            return;
        }
        self.extra_known.insert(raw_lower.to_owned(), present);
    }

    pub fn test(&self, bit: Option<u32>, raw_lower: &str, complete_printed: bool) -> MatchTruth {
        if let Some(id) = bit
            && id < 128
        {
            let mask = 1u128 << id;
            if self.known_mask & mask != 0 {
                return if self.present_mask & mask != 0 {
                    MatchTruth::Yes
                } else {
                    MatchTruth::No
                };
            }
            return MatchTruth::Maybe;
        }
        if let Some(&present) = self.extra_known.get(raw_lower) {
            return if present {
                MatchTruth::Yes
            } else {
                MatchTruth::No
            };
        }
        if complete_printed {
            MatchTruth::No
        } else {
            MatchTruth::Maybe
        }
    }

    pub fn union_overapprox(&self, other: &Self) -> Self {
        let same_values = !(self.present_mask ^ other.present_mask);
        let known_mask = self.known_mask & other.known_mask & same_values;
        let present_mask = self.present_mask & known_mask;
        let mut extra_known = BTreeMap::new();
        for (k, &v) in &self.extra_known {
            if other.extra_known.get(k) == Some(&v) {
                extra_known.insert(k.clone(), v);
            }
        }
        Self {
            known_mask,
            present_mask,
            extra_known,
        }
    }
}

/// 涉及对象的过近似抽象描述（对齐《构筑协同关系图方案》第 4 节 `ObjDesc`）。
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub struct ObjDesc {
    pub card_types: u32,
    pub controller: SeatRel,
    pub zone_from: u32,
    pub zone_to: u32,
    pub kw_known: u64,
    pub kw_may: u64,
    pub tags: TagSet,
    pub stats: [Interval; 4],
    pub identity: Option<u32>,
    pub is_token: Option<bool>,
    /// 是否代表完整已知的印刷卡面定义（未出现的字符串标签可直接判 `No`）。
    pub complete_printed: bool,
}

impl ObjDesc {
    pub const ALL_BITS_32: u32 = u32::MAX;
    pub const ALL_BITS_64: u64 = u64::MAX;

    pub fn any(all_card_types: u32, all_zones: u32) -> Self {
        Self {
            card_types: if all_card_types == 0 {
                Self::ALL_BITS_32
            } else {
                all_card_types
            },
            controller: SeatRel::Any,
            zone_from: if all_zones == 0 {
                Self::ALL_BITS_32
            } else {
                all_zones
            },
            zone_to: if all_zones == 0 {
                Self::ALL_BITS_32
            } else {
                all_zones
            },
            kw_known: 0,
            kw_may: Self::ALL_BITS_64,
            tags: TagSet::unknown(),
            stats: [Interval::ANY; 4],
            identity: None,
            is_token: None,
            complete_printed: false,
        }
    }

    pub fn union_overapprox(&self, other: &Self) -> Self {
        let same_kw = !(self.kw_may ^ other.kw_may);
        let kw_known = self.kw_known & other.kw_known & same_kw;
        Self {
            card_types: self.card_types | other.card_types,
            controller: self.controller.join(other.controller),
            zone_from: self.zone_from | other.zone_from,
            zone_to: self.zone_to | other.zone_to,
            kw_known,
            kw_may: self.kw_may | other.kw_may,
            tags: self.tags.union_overapprox(&other.tags),
            stats: std::array::from_fn(|i| self.stats[i].union_hull(other.stats[i])),
            identity: if self.identity == other.identity {
                self.identity
            } else {
                None
            },
            is_token: if self.is_token == other.is_token {
                self.is_token
            } else {
                None
            },
            complete_printed: self.complete_printed
                && other.complete_printed
                && self.identity == other.identity,
        }
    }
}

/// 产出或消费端口。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Port {
    pub event_class: EventClass,
    pub dialect_event: u16,
    pub event_name: String,
    pub obj: ObjDesc,
    pub player: SeatRel,
    pub via: PortVia,
    pub timing: Timing,
    pub optional: bool,
    pub usage_limited: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub self_subject_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource: Option<String>,
    #[serde(skip)]
    pub filter_ast: Option<FilterExpr>,
    #[serde(skip)]
    pub completed_play_filter: Option<CompletedPlayFilter>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModPolarity {
    Positive,
    Suppress,
}

/// 持续或临时修正端口（`MODIFIES` / `SUPPRESSES`）。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModPort {
    pub polarity: ModPolarity,
    pub target: ObjDesc,
    pub layer: String,
    pub boosts_might: bool,
    pub suppressed_rule_bits: u8,
    #[serde(skip)]
    pub filter_ast: Option<FilterExpr>,
}

/// 检索或回手/坟墓回场端口（`FETCHES`）。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FetchPort {
    pub target: ObjDesc,
    /// 是否带有牌种/属性/标签选择条件（区分定向检索/坟墓回场与无过滤普通抽牌）。
    pub is_filtered_or_recursion: bool,
    #[serde(skip)]
    pub filter_ast: Option<FilterExpr>,
}

/// 跨玩家解场/反击/伤害/夺取/回手端口（`ANSWERS`）。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct AnswerPort {
    pub kind: String,
    pub target: ObjDesc,
    #[serde(skip)]
    pub filter_ast: Option<FilterExpr>,
}

/// 单张卡的离线静态协同签名。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CardSignature {
    pub card_def_id: u32,
    pub card_id: String,
    pub is_playable_pool_card: bool,
    pub printed: ObjDesc,
    pub produces: Vec<Port>,
    pub consumes: Vec<Port>,
    pub modifies: Vec<ModPort>,
    pub fetches: Vec<FetchPort>,
    pub answers: Vec<AnswerPort>,
    pub suppressed_rules_mask: u8,
    pub has_escape_hatch: bool,
    pub escape_hatch_ops: Vec<String>,
}

impl CardSignature {
    pub fn def_id(&self) -> CardDefId {
        CardDefId(self.card_def_id)
    }
}

/// 游戏符号词汇表索引（由 `SchemaDict` + 可选 `.tcgpak` 构建，跨游戏共享）。
#[derive(Clone, Debug, Default)]
pub struct SynergyVocab {
    pub game_id: String,
    pub card_types: BTreeMap<String, u32>,
    pub zones: BTreeMap<String, u32>,
    pub keywords: BTreeMap<String, u32>,
    pub traits: BTreeMap<String, u32>,
    pub events: BTreeMap<String, u16>,
    /// 最多 4 个核心数值属性槽位（如 `[energy, power, might, bonus/hp]`）。
    pub stat_slots: BTreeMap<String, usize>,
    pub card_ids: BTreeMap<String, u32>,
    pub basic_resources: BTreeSet<String>,
    pub all_card_types_mask: u32,
    pub all_zones_mask: u32,
    pub all_traits_mask: u128,
    pub board_zones_mask: u32,
}

impl SynergyVocab {
    pub fn card_type_bit(&self, name: &str) -> u32 {
        self.card_types
            .get(name)
            .and_then(|&id| (id < 32).then(|| 1u32 << id))
            .unwrap_or(0)
    }

    pub fn zone_bit(&self, name: &str) -> u32 {
        self.zones
            .get(name)
            .and_then(|&id| (id < 32).then(|| 1u32 << id))
            .unwrap_or(0)
    }

    pub fn keyword_bit(&self, name: &str) -> Option<u64> {
        self.keywords
            .get(name)
            .and_then(|&id| (id < 64).then(|| 1u64 << id))
    }

    pub fn trait_id(&self, name: &str) -> Option<u32> {
        self.traits
            .iter()
            .find_map(|(k, &id)| k.eq_ignore_ascii_case(name).then_some(id))
    }

    pub fn is_basic_resource(&self, resource: &str) -> bool {
        self.basic_resources.contains(resource)
    }
}
