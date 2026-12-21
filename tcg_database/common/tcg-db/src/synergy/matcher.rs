//! Kleene 三值逻辑抽象求值器：`may_match(filter, ObjDesc) -> MatchTruth { Yes, Maybe, No }`。
//!
//! 严格遵守三值逻辑真值表（`All / AnyOf / Not`），对运行时动态状态与未识别表达式一律返回 `Maybe`，
//! 确保可靠过近似（宁可多连，绝不漏连）。

use super::model::{Interval, MatchTruth, ObjDesc, SeatAlignment, SeatRel, SynergyVocab};
use crate::ir::{
    declarations::CompletedPlayFilter,
    expr::{Comparison, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
};

/// 供抽象求值使用的上下文参数。
#[derive(Clone, Copy, Debug)]
pub struct MatchContext<'a> {
    pub vocab: &'a SynergyVocab,
    /// 消费端卡牌定义 ID（用于处理 `CardIdentity` 与 `self` 引用）。
    pub consumer_card: Option<u32>,
    /// 是否来自 `TriggerCapture::SubjectAsSource*`（此时触发体内 `self` 指向宿主而非装备本体）。
    pub subject_as_source: bool,
    /// 消费端与产出端的阵营对齐关系（`SameSeat` 己方协同 / `OppositeSeat` 跨玩家对抗）。
    pub alignment: SeatAlignment,
}

pub fn eval_player_rel(expr: &PlayerExpr, subject_as_source: bool) -> SeatRel {
    match expr {
        PlayerExpr::Actor {} => SeatRel::Own,
        PlayerExpr::Opponent { player } => eval_player_rel(player, subject_as_source).invert(),
        PlayerExpr::Controller { entity } | PlayerExpr::Owner { entity } => match entity {
            EntityExpr::SelfEntity {} if !subject_as_source => SeatRel::Own,
            _ => SeatRel::Any,
        },
        PlayerExpr::Register { .. }
        | PlayerExpr::Input { .. }
        | PlayerExpr::OutcomeLkiController { .. }
        | PlayerExpr::OutcomeLkiOwner { .. } => SeatRel::Any,
    }
}

pub fn eval_zone_mask_and_owner(
    zone: &ZoneExpr,
    vocab: &SynergyVocab,
    subject_as_source: bool,
) -> (u32, SeatRel) {
    match zone {
        ZoneExpr::ZoneKind { zone } => {
            let bit = vocab.zone_bit(zone);
            (
                if bit == 0 { vocab.all_zones_mask } else { bit },
                SeatRel::Any,
            )
        }
        ZoneExpr::Owned { zone, owner } => {
            let bit = vocab.zone_bit(zone);
            (
                if bit == 0 { vocab.all_zones_mask } else { bit },
                eval_player_rel(owner, subject_as_source),
            )
        }
        ZoneExpr::Associated { relation, .. } if relation == "site" => {
            let bf = vocab.zone_bit("battlefield");
            (
                if bf != 0 { bf } else { vocab.all_zones_mask },
                SeatRel::Any,
            )
        }
        ZoneExpr::EntityZone { .. }
        | ZoneExpr::Associated { .. }
        | ZoneExpr::Register { .. }
        | ZoneExpr::Input { .. }
        | ZoneExpr::OutcomeDestination { .. }
        | ZoneExpr::OutcomeLkiZone { .. } => (vocab.all_zones_mask, SeatRel::Any),
    }
}

fn eval_printed_int_interval(
    expr: &IntExpr,
    obj: &ObjDesc,
    vocab: &SynergyVocab,
) -> Option<Interval> {
    match expr {
        IntExpr::Constant { value } => Some(Interval::exact(*value)),
        IntExpr::PrintedStat {
            entity: EntityExpr::CurrentTarget {} | EntityExpr::RootCandidate {},
            stat,
        } => {
            let &slot = vocab.stat_slots.get(stat)?;
            Some(obj.stats[slot])
        }
        IntExpr::PrintedStat { .. } => None,
        IntExpr::Add { left, right } => {
            let l = eval_printed_int_interval(left, obj, vocab)?;
            let r = eval_printed_int_interval(right, obj, vocab)?;
            if l == Interval::ANY || r == Interval::ANY {
                None
            } else {
                Some(Interval {
                    min: l.min.saturating_add(r.min),
                    max: l.max.saturating_add(r.max),
                })
            }
        }
        IntExpr::Subtract { left, right } => {
            let l = eval_printed_int_interval(left, obj, vocab)?;
            let r = eval_printed_int_interval(right, obj, vocab)?;
            if l == Interval::ANY || r == Interval::ANY {
                None
            } else {
                Some(Interval {
                    min: l.min.saturating_sub(r.max),
                    max: l.max.saturating_sub(r.min),
                })
            }
        }
        // DerivedStat、Counter、Count、PlayerMetric 等受运行时层与状态影响，一律返回 None -> Maybe
        _ => None,
    }
}

pub fn compare_intervals(cmp: Comparison, left: Interval, right: Interval) -> MatchTruth {
    if left.is_empty() || right.is_empty() {
        return MatchTruth::No;
    }
    if left == Interval::ANY || right == Interval::ANY {
        return MatchTruth::Maybe;
    }
    match cmp {
        Comparison::Equal {} => {
            if left.max < right.min || right.max < left.min {
                MatchTruth::No
            } else if left.min == left.max && right.min == right.max && left.min == right.min {
                MatchTruth::Yes
            } else {
                MatchTruth::Maybe
            }
        }
        Comparison::NotEqual {} => {
            if left.max < right.min || right.max < left.min {
                MatchTruth::Yes
            } else if left.min == left.max && right.min == right.max && left.min == right.min {
                MatchTruth::No
            } else {
                MatchTruth::Maybe
            }
        }
        Comparison::Less {} => {
            if left.max < right.min {
                MatchTruth::Yes
            } else if left.min >= right.max {
                MatchTruth::No
            } else {
                MatchTruth::Maybe
            }
        }
        Comparison::LessOrEqual {} => {
            if left.max <= right.min {
                MatchTruth::Yes
            } else if left.min > right.max {
                MatchTruth::No
            } else {
                MatchTruth::Maybe
            }
        }
        Comparison::Greater {} => {
            if left.min > right.max {
                MatchTruth::Yes
            } else if left.max <= right.min {
                MatchTruth::No
            } else {
                MatchTruth::Maybe
            }
        }
        Comparison::GreaterOrEqual {} => {
            if left.min >= right.max {
                MatchTruth::Yes
            } else if left.max < right.min {
                MatchTruth::No
            } else {
                MatchTruth::Maybe
            }
        }
    }
}

fn match_seat_rel(
    expected_in_b: SeatRel,
    actual_in_a: SeatRel,
    alignment: SeatAlignment,
) -> MatchTruth {
    if expected_in_b == SeatRel::Any {
        return MatchTruth::Yes;
    }
    let projected = alignment.project_a_to_b(actual_in_a);
    match (expected_in_b, projected) {
        (SeatRel::Own, SeatRel::Own) | (SeatRel::Opp, SeatRel::Opp) => MatchTruth::Yes,
        (SeatRel::Own, SeatRel::Opp) | (SeatRel::Opp, SeatRel::Own) => MatchTruth::No,
        (_, SeatRel::Any) => MatchTruth::Maybe,
        (SeatRel::Any, _) => MatchTruth::Yes,
    }
}

fn is_runtime_state_keyword(keyword: &str) -> bool {
    matches!(
        keyword,
        "Empowered"
            | "Mighty"
            | "Buff"
            | "Stun"
            | "Assault"
            | "Shield"
            | "Deflect"
            | "Ganking"
            | "Tank"
            | "Temporary"
            | "Reaction"
            | "Accelerate"
            | "Disarm"
            | "Backline"
            | "Flow"
    )
}

/// 可靠过近似的三值过滤式匹配：`may_match(filter, ObjDesc) -> MatchTruth`。
pub fn may_match_filter(filter: &FilterExpr, obj: &ObjDesc, ctx: MatchContext<'_>) -> MatchTruth {
    match filter {
        FilterExpr::Any {} => MatchTruth::Yes,
        FilterExpr::All { filters } => filters.iter().fold(MatchTruth::Yes, |acc, sub| {
            if acc == MatchTruth::No {
                MatchTruth::No
            } else {
                acc.and(may_match_filter(sub, obj, ctx))
            }
        }),
        FilterExpr::AnyOf { filters } => filters.iter().fold(MatchTruth::No, |acc, sub| {
            if acc == MatchTruth::Yes {
                MatchTruth::Yes
            } else {
                acc.or(may_match_filter(sub, obj, ctx))
            }
        }),
        FilterExpr::Not { filter: inner } => may_match_filter(inner, obj, ctx).negate(),
        FilterExpr::AtDeclaration { filter: inner } => may_match_filter(inner, obj, ctx),

        FilterExpr::CardType { card_type } => {
            let bit = ctx.vocab.card_type_bit(card_type);
            if bit == 0 {
                return MatchTruth::Maybe;
            }
            if obj.card_types & bit == 0 {
                MatchTruth::No
            } else if obj.complete_printed || obj.card_types == bit {
                MatchTruth::Yes
            } else {
                MatchTruth::Maybe
            }
        }

        FilterExpr::CardIdentity { card } => {
            let Some(&target_id) = ctx.vocab.card_ids.get(card) else {
                return MatchTruth::Maybe;
            };
            match obj.identity {
                Some(id) if id == target_id => MatchTruth::Yes,
                Some(_) => MatchTruth::No,
                None => MatchTruth::Maybe,
            }
        }

        FilterExpr::Entity { entity } | FilterExpr::SameAllocation { entity } => match entity {
            // 两两关系始终建模两个不同的物理游戏对象（entity_a != entity_b）。
            EntityExpr::SelfEntity {} if !ctx.subject_as_source => MatchTruth::No,
            _ => MatchTruth::Maybe,
        },

        FilterExpr::SameDefinition { entity } | FilterExpr::SamePrintedName { entity } => {
            match (entity, ctx.consumer_card, obj.identity) {
                (EntityExpr::SelfEntity {}, Some(self_id), Some(obj_id))
                    if !ctx.subject_as_source =>
                {
                    if self_id == obj_id {
                        MatchTruth::Yes
                    } else {
                        MatchTruth::No
                    }
                }
                _ => MatchTruth::Maybe,
            }
        }

        FilterExpr::IsToken {} => match obj.is_token {
            Some(true) => MatchTruth::Yes,
            Some(false) => MatchTruth::No,
            None => MatchTruth::Maybe,
        },

        FilterExpr::Trait { trait_name } => {
            let bit = ctx.vocab.trait_id(trait_name);
            let lower = trait_name.to_ascii_lowercase();
            obj.tags.test(bit, &lower, obj.complete_printed)
        }

        FilterExpr::PrintedListContains { field, value, .. } => {
            if field == "keywords" {
                if let Some(bit) = ctx.vocab.keyword_bit(value)
                    && obj.kw_known & bit != 0
                {
                    return if obj.kw_may & bit != 0 {
                        MatchTruth::Yes
                    } else {
                        MatchTruth::No
                    };
                }
                return MatchTruth::Maybe;
            }
            if matches!(
                field.as_str(),
                "tags" | "domains" | "super_types" | "supertypes" | "subtypes" | "traits"
            ) {
                let bit = ctx.vocab.trait_id(value);
                let lower = value.to_ascii_lowercase();
                return obj.tags.test(bit, &lower, obj.complete_printed);
            }
            MatchTruth::Maybe
        }

        FilterExpr::Keyword { keyword } => {
            let Some(bit) = ctx.vocab.keyword_bit(keyword) else {
                return MatchTruth::Maybe;
            };
            if obj.kw_known & bit != 0 && obj.kw_may & bit != 0 {
                return MatchTruth::Yes;
            }
            if is_runtime_state_keyword(keyword) {
                let unit_bit = ctx.vocab.card_type_bit("unit");
                if unit_bit != 0 && (obj.card_types & unit_bit == 0) && obj.kw_known & bit != 0 {
                    return MatchTruth::No;
                }
                return MatchTruth::Maybe;
            }
            if obj.kw_known & bit != 0 {
                MatchTruth::No
            } else {
                MatchTruth::Maybe
            }
        }

        FilterExpr::ControlledBy { player } | FilterExpr::OwnedBy { player } => {
            let expected = eval_player_rel(player, ctx.subject_as_source);
            match_seat_rel(expected, obj.controller, ctx.alignment)
        }

        FilterExpr::ZoneKind { zone } => {
            let bit = ctx.vocab.zone_bit(zone);
            if bit == 0 {
                return MatchTruth::Maybe;
            }
            let active_zones = obj.zone_from | obj.zone_to;
            if active_zones & bit == 0 {
                MatchTruth::No
            } else if active_zones == bit {
                MatchTruth::Yes
            } else {
                MatchTruth::Maybe
            }
        }

        FilterExpr::InZone { zone } => {
            let (mask, owner_rel) =
                eval_zone_mask_and_owner(zone, ctx.vocab, ctx.subject_as_source);
            let active_zones = obj.zone_from | obj.zone_to;
            let zone_truth = if active_zones & mask == 0 {
                MatchTruth::No
            } else if active_zones == mask && mask.count_ones() == 1 {
                MatchTruth::Yes
            } else {
                MatchTruth::Maybe
            };
            if zone_truth == MatchTruth::No {
                return MatchTruth::No;
            }
            let owner_truth = match_seat_rel(owner_rel, obj.controller, ctx.alignment);
            // 公共战场无固定 owner，仅在私有/基地等明确阵营区域才收紧 owner_truth。
            let battlefield_bit =
                ctx.vocab.zone_bit("battlefield") | ctx.vocab.zone_bit("battlefields");
            if mask & battlefield_bit != 0 {
                zone_truth.and(if owner_truth == MatchTruth::No {
                    MatchTruth::Maybe
                } else {
                    owner_truth
                })
            } else {
                zone_truth.and(owner_truth)
            }
        }

        FilterExpr::Compare {
            comparison,
            left,
            right,
        } => {
            let (Some(l), Some(r)) = (
                eval_printed_int_interval(left, obj, ctx.vocab),
                eval_printed_int_interval(right, obj, ctx.vocab),
            ) else {
                return MatchTruth::Maybe;
            };
            compare_intervals(*comparison, l, r)
        }

        FilterExpr::MovedThisTurn {}
        | FilterExpr::Orientation { .. }
        | FilterExpr::InSet { .. }
        | FilterExpr::RelatedTo { .. }
        | FilterExpr::RelatedFrom { .. } => MatchTruth::Maybe,
    }
}

/// 检查 `CompletedPlayFilter` 与产出对象的兼容性（过近似）。
pub fn may_match_completed_play(
    cp: &CompletedPlayFilter,
    obj: &ObjDesc,
    vocab: &SynergyVocab,
) -> MatchTruth {
    let mut truth = MatchTruth::Yes;
    if let Some(ct) = &cp.card_type {
        let bit = vocab.card_type_bit(ct);
        if bit != 0 {
            if obj.card_types & bit == 0 {
                return MatchTruth::No;
            }
            if !obj.complete_printed && obj.card_types != bit {
                truth = truth.and(MatchTruth::Maybe);
            }
        }
    }
    if cp.card_only && obj.is_token == Some(true) {
        return MatchTruth::No;
    }
    if cp.card_only && obj.is_token.is_none() {
        truth = truth.and(MatchTruth::Maybe);
    }
    for thresh in &cp.minimum_printed {
        if let Some(&slot) = vocab.stat_slots.get(&thresh.stat) {
            let stat_iv = obj.stats[slot];
            let cmp = compare_intervals(
                Comparison::GreaterOrEqual {},
                stat_iv,
                Interval::exact(i32::try_from(thresh.minimum).unwrap_or(i32::MAX / 4)),
            );
            if cmp == MatchTruth::No {
                return MatchTruth::No;
            }
            truth = truth.and(cmp);
        } else {
            truth = truth.and(MatchTruth::Maybe);
        }
    }
    // origin_zone / excluded_origin_zone / required_facts / ordinal / minimum_paid 等
    // 可由外部 PlayGrant（如 Flow 从坟墓施放法术）或回合出牌序数在运行时满足，统一降级为 Maybe。
    if cp.origin_zone.is_some()
        || cp.excluded_origin_zone.is_some()
        || cp.ordinal.is_some()
        || !cp.minimum_paid.is_empty()
        || !cp.paid_components.is_empty()
        || !cp.required_facts.is_empty()
        || cp.turn_player.is_some()
    {
        truth = truth.and(MatchTruth::Maybe);
    }
    truth
}
