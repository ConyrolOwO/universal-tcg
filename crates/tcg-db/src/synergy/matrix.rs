//! 两两关系判定、特异度计算（<=25% 卡池命中率）、Tarjan 强连通分量环标记与统计报告。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{
    matcher::{MatchContext, compare_intervals, may_match_completed_play, may_match_filter},
    model::{
        AnswerPort, CardSignature, FetchPort, Interval, ModPolarity, ModPort, ObjDesc, PortVia,
        SeatAlignment, SynergyVocab, syn_bits,
    },
};
use crate::ir::expr::{Comparison, FilterExpr};

/// 每种关系的离线静态统计摘要。
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RelationStaticSummary {
    pub directed_edges: usize,
    pub density: f64,
    pub specific_edges: usize,
    pub specific_ratio: f64,
}

/// 整份卡池协同图的统计与审计摘要。
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SynergyMatrixSummary {
    pub game_id: String,
    pub pack_sha256: String,
    pub total_cards: usize,
    pub playable_pool_cards: usize,
    pub total_ordered_pairs: usize,
    pub non_zero_cells: usize,
    pub overall_non_zero_density: f64,
    pub specific_cells: usize,
    pub loop_directed_edges: usize,
    pub loop_scc_count: usize,
    pub raw_unfiltered_scc_edges: usize,
    pub escape_hatch_cards: usize,
    pub escape_hatch_ratio: f64,
    pub escape_hatch_op_counts: BTreeMap<String, usize>,
    pub uncovered_escape_hatch_ops: Vec<String>,
    pub relations: BTreeMap<String, RelationStaticSummary>,
    pub filter_hit_rate_quantiles: FilterHitRateQuantiles,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct FilterHitRateQuantiles {
    pub evaluated_filters: usize,
    pub specific_le_25pct_count: usize,
    pub p10: f64,
    pub p25: f64,
    pub p50: f64,
    pub p75: f64,
    pub p90: f64,
}

/// 检查两个抽象对象描述在类型、阵营、身份、衍生物属性、标签与印刷属性区间上是否可能相交。
pub fn obj_compatible(expected_b: &ObjDesc, actual_a: &ObjDesc, alignment: SeatAlignment) -> bool {
    if expected_b.card_types & actual_a.card_types == 0 {
        return false;
    }
    if let (Some(id_b), Some(id_a)) = (expected_b.identity, actual_a.identity)
        && id_b != id_a
    {
        return false;
    }
    if let (Some(tok_b), Some(tok_a)) = (expected_b.is_token, actual_a.is_token)
        && tok_b != tok_a
    {
        return false;
    }
    let projected_ctrl = alignment.project_a_to_b(actual_a.controller);
    if expected_b.controller.meet(projected_ctrl).is_none() {
        return false;
    }
    // 已知标签冲突检查
    let both_known = expected_b.tags.known_mask & actual_a.tags.known_mask;
    if (expected_b.tags.present_mask ^ actual_a.tags.present_mask) & both_known != 0 {
        return false;
    }
    for (k, &v_b) in &expected_b.tags.extra_known {
        if let Some(&v_a) = actual_a.tags.extra_known.get(k) {
            if v_b != v_a {
                return false;
            }
        } else if actual_a.complete_printed && v_b {
            return false;
        }
    }
    // 已知关键词冲突检查（仅在 expected_b 要求某印刷关键词必选而 actual_a 完整印刷缺失时排除）
    let req_kw_b = expected_b.kw_known & expected_b.kw_may;
    if actual_a.complete_printed {
        let missing_on_a = req_kw_b & actual_a.kw_known & !actual_a.kw_may;
        if missing_on_a != 0 {
            return false;
        }
    }
    for i in 0..4 {
        if expected_b.stats[i].intersect(actual_a.stats[i]).is_empty() {
            return false;
        }
    }
    true
}

fn filter_pool_hit_rate(
    filter: Option<&FilterExpr>,
    fallback_obj: &ObjDesc,
    consumer_card: u32,
    alignment: SeatAlignment,
    playable_cards: &[&CardSignature],
    vocab: &SynergyVocab,
) -> f64 {
    if playable_cards.is_empty() {
        return 1.0;
    }
    let ctx = MatchContext {
        vocab,
        consumer_card: Some(consumer_card),
        subject_as_source: false,
        alignment,
    };
    let hits = playable_cards
        .iter()
        .filter(|cand| {
            if !obj_compatible(fallback_obj, &cand.printed, alignment) {
                return false;
            }
            match filter {
                Some(f) => may_match_filter(f, &cand.printed, ctx).may_hold(),
                None => true,
            }
        })
        .count();
    hits as f64 / playable_cards.len() as f64
}

/// 判定 `A` 的产出端口是否能在给定阵营对齐方式下触发 `B` 的触发消费端口，并返回 `(matched, consumer_hit_rate)`。
pub fn check_triggers_directed(
    a: &CardSignature,
    b: &CardSignature,
    alignment: SeatAlignment,
    b_trigger_rates: &[f64],
    vocab: &SynergyVocab,
) -> (bool, bool) {
    let mut matched = false;
    let mut specific = false;
    let ctx = MatchContext {
        vocab,
        consumer_card: Some(b.card_def_id),
        subject_as_source: false,
        alignment,
    };

    for (cons_idx, cons) in b.consumes.iter().enumerate() {
        if cons.via != PortVia::Trigger || cons.event_name.is_empty() {
            continue;
        }
        let rate = b_trigger_rates.get(cons_idx).copied().unwrap_or(1.0);
        for prod in &a.produces {
            if prod.event_name != cons.event_name {
                continue;
            }
            if cons.self_subject_only && prod.via == PortVia::SelfLifecycle {
                continue;
            }
            // 事件发起玩家兼容检查
            let proj_player = alignment.project_a_to_b(prod.player);
            if cons.player.meet(proj_player).is_none() {
                continue;
            }
            // 起止区域兼容检查
            if cons.obj.zone_from != 0
                && prod.obj.zone_from != 0
                && (cons.obj.zone_from & prod.obj.zone_from == 0)
            {
                // 注意：外部 PlayGrant 可让原手牌卡从坟墓/放逐打出，故仅在非 play 事件上硬剪 zone_from
                if cons.event_class != super::model::EventClass::Play {
                    continue;
                }
            }
            if cons.obj.zone_to != 0
                && prod.obj.zone_to != 0
                && (cons.obj.zone_to & prod.obj.zone_to == 0)
            {
                continue;
            }
            if let Some(cp) = &cons.completed_play_filter
                && !may_match_completed_play(cp, &prod.obj, vocab).may_hold()
            {
                continue;
            }
            if cons.self_subject_only {
                // 外部效果作用于 B 本体：要求产出目标描述能覆盖 B 的印刷卡面
                if !obj_compatible(&prod.obj, &b.printed, alignment) {
                    continue;
                }
            } else {
                if !obj_compatible(&cons.obj, &prod.obj, alignment) {
                    continue;
                }
                if let Some(f) = &cons.filter_ast
                    && !may_match_filter(f, &prod.obj, ctx).may_hold()
                {
                    continue;
                }
            }
            matched = true;
            if rate <= 0.25 {
                specific = true;
            }
        }
    }
    (matched, specific)
}

/// 判定 `A` 是否 `ENABLES` `B`（满足 B 的非基础资源条件、特定目标、对象费用或墓地/放逐打出区域）。
fn check_enables_directed(
    a: &CardSignature,
    b: &CardSignature,
    b_consume_rates: &[f64],
    vocab: &SynergyVocab,
) -> (bool, bool) {
    let mut matched = false;
    let mut specific = false;
    let trash_banish = vocab.zone_bit("trash")
        | vocab.zone_bit("banish")
        | vocab.zone_bit("discard")
        | vocab.zone_bit("graveyard");
    let ctx = MatchContext {
        vocab,
        consumer_card: Some(b.card_def_id),
        subject_as_source: false,
        alignment: SeatAlignment::SameSeat,
    };

    for (cons_idx, cons) in b.consumes.iter().enumerate() {
        if cons.via == PortVia::Trigger {
            continue;
        }
        let rate = b_consume_rates.get(cons_idx).copied().unwrap_or(1.0);

        // 1. 计数器依赖（如 add_counters(buff/empowered) -> 读取 buff/empowered 条件或费用，或监听 buff_spent）
        if let Some(req_counter) = &cons.counter {
            let produces_counter = a
                .produces
                .iter()
                .any(|p| p.counter.as_deref() == Some(req_counter.as_str()));
            if produces_counter {
                matched = true;
                specific = true;
            }
            continue;
        }

        // 2. 非基础机制资源依赖（如 add_resource(experience) -> condition 读取 experience >= 6）
        if let Some(req_res) = &cons.resource {
            if !vocab.is_basic_resource(req_res)
                && a.produces
                    .iter()
                    .any(|p| p.resource.as_deref() == Some(req_res.as_str()))
            {
                matched = true;
                specific = true;
            }
            continue;
        }

        // 3. 墓地/放逐区喂牌（弃牌/磨牌 -> PlayGrant 从坟墓/放逐打出，或条件/目标要求墓地有特定牌）
        if cons.via == PortVia::PlayGrant
            || (cons.obj.zone_from & trash_banish != 0 && cons.obj.zone_from & !trash_banish == 0)
        {
            for prod in &a.produces {
                if prod.via == PortVia::SelfLifecycle {
                    continue;
                }
                if (prod.obj.zone_to & cons.obj.zone_from & trash_banish != 0)
                    && obj_compatible(&cons.obj, &prod.obj, SeatAlignment::SameSeat)
                {
                    matched = true;
                    if rate <= 0.25 {
                        specific = true;
                    }
                }
            }
            continue;
        }

        // 4. 造特定衍生物/永久物 或 特定高特异度前置（如造装备/造沙兵/造新兵 -> 需要装备/沙兵/献祭对象）
        // 为防泛化，仅当消费端命中率 <= 25% 或产出端是造衍生物/费用献祭时连 ENABLES！
        let is_cost_or_specific = cons.via == PortVia::Cost || rate <= 0.25;
        if !is_cost_or_specific {
            continue;
        }
        for prod in &a.produces {
            // 仅效果体新造入场对象，或带高特异度特征/身份的卡面本身满足高特异度前置
            let relevant_producer = (prod.via == PortVia::EffectBody
                && matches!(
                    prod.event_class,
                    super::model::EventClass::Play | super::model::EventClass::Enter
                ))
                || (rate <= 0.25
                    && prod.via == PortVia::SelfLifecycle
                    && matches!(
                        prod.event_class,
                        super::model::EventClass::Play | super::model::EventClass::Enter
                    ));
            if !relevant_producer {
                continue;
            }
            if !obj_compatible(&cons.obj, &prod.obj, SeatAlignment::SameSeat) {
                continue;
            }
            if let Some(f) = &cons.filter_ast
                && !may_match_filter(f, &prod.obj, ctx).may_hold()
            {
                continue;
            }
            matched = true;
            if rate <= 0.25 {
                specific = true;
            }
        }
    }

    // 5. `add_counters(buff)` 对监听 `buff_spent` 的触发卡连 ENABLES（规格 5.1 adaptatron 硬要求）
    let a_adds_buff = a
        .produces
        .iter()
        .any(|p| p.via != PortVia::SelfLifecycle && p.counter.as_deref() == Some("buff"));
    if a_adds_buff
        && b.consumes
            .iter()
            .any(|c| c.via == PortVia::Trigger && c.event_name == "buff_spent")
    {
        matched = true;
        specific = true;
    }

    (matched, specific)
}

/// 判定 `A` 是否 `MODIFIES`（正向）或 `SUPPRESSES`（压制）`B`。
pub fn check_modifies_or_suppresses_directed(
    a: &CardSignature,
    b: &CardSignature,
    polarity: ModPolarity,
    alignment: SeatAlignment,
    a_mod_rates: &[f64],
    vocab: &SynergyVocab,
) -> (bool, bool) {
    // 非卡牌场面/手牌实体（如战场、传奇、基础符文）不作为常规单位/法术/装备修正受体，除非过滤式显式包含该类型
    let mut matched = false;
    let mut specific = false;
    let ctx = MatchContext {
        vocab,
        consumer_card: Some(a.card_def_id),
        subject_as_source: false,
        alignment,
    };
    let default_playable_types = vocab.card_type_bit("unit")
        | vocab.card_type_bit("gear")
        | vocab.card_type_bit("spell")
        | vocab.card_type_bit("creature")
        | vocab.card_type_bit("artifact")
        | vocab.card_type_bit("enchantment")
        | vocab.card_type_bit("pokemon")
        | vocab.card_type_bit("trainer");

    for (idx, m) in a.modifies.iter().enumerate() {
        if m.polarity != polarity {
            continue;
        }
        if m.target.card_types == vocab.all_card_types_mask
            && default_playable_types != 0
            && (b.printed.card_types & default_playable_types == 0)
        {
            continue;
        }
        if !obj_compatible(&m.target, &b.printed, alignment) {
            continue;
        }
        if let Some(f) = &m.filter_ast
            && !may_match_filter(f, &b.printed, ctx).may_hold()
        {
            continue;
        }
        matched = true;
        if a_mod_rates.get(idx).copied().unwrap_or(1.0) <= 0.25 {
            specific = true;
        }
    }
    (matched, specific)
}

/// 判定 `A` 是否 `FETCHES` `B`。
fn check_fetches_directed(
    a: &CardSignature,
    b: &CardSignature,
    a_fetch_rates: &[f64],
    vocab: &SynergyVocab,
) -> (bool, bool) {
    if !b.is_playable_pool_card {
        return (false, false);
    }
    let mut matched = false;
    let mut specific = false;
    let ctx = MatchContext {
        vocab,
        consumer_card: Some(a.card_def_id),
        subject_as_source: false,
        alignment: SeatAlignment::SameSeat,
    };
    for (idx, f) in a.fetches.iter().enumerate() {
        let rate = a_fetch_rates.get(idx).copied().unwrap_or(1.0);
        // 反泛化：来自牌库的无过滤普通抽牌不连全池泛化 FETCHES 边；定向检索（命中率 < 80%）或墓地/放逐/回手递归正常连边
        if !f.is_filtered_or_recursion && rate >= 0.80 {
            continue;
        }
        if !obj_compatible(&f.target, &b.printed, SeatAlignment::SameSeat) {
            continue;
        }
        if let Some(ast) = &f.filter_ast
            && !may_match_filter(ast, &b.printed, ctx).may_hold()
        {
            continue;
        }
        matched = true;
        if rate <= 0.25 {
            specific = true;
        }
    }
    (matched, specific)
}

/// 判定 `A` 是否跨玩家 `ANSWERS` `B`。
pub fn check_answers_directed(
    a: &CardSignature,
    b: &CardSignature,
    a_answer_rates: &[f64],
    vocab: &SynergyVocab,
) -> (bool, bool) {
    // 基础符文与辅助占位槽不会被常规离场/伤害/反击解掉
    let never_answerable = vocab.card_type_bit("rune") | vocab.card_type_bit("other");
    if never_answerable != 0 && (b.printed.card_types & !never_answerable == 0) {
        return (false, false);
    }
    let legend_or_site = vocab.card_type_bit("battlefield") | vocab.card_type_bit("legend");
    let b_is_legend_or_site = legend_or_site != 0 && (b.printed.card_types & !legend_or_site == 0);
    let mut matched = false;
    let mut specific = false;
    let ctx = MatchContext {
        vocab,
        consumer_card: Some(a.card_def_id),
        subject_as_source: false,
        alignment: SeatAlignment::OppositeSeat,
    };
    for (idx, ans) in a.answers.iter().enumerate() {
        // 非反击类场面解牌不会解纯法术，也不会解战场/传奇；反击类异能仅能反击带启动/触发能力的战场或传奇
        let spell_only = vocab.card_type_bit("spell") | vocab.card_type_bit("trainer");
        let is_counter = ans.kind.contains("counter");
        if b_is_legend_or_site {
            if !is_counter || (b.produces.is_empty() && b.consumes.is_empty()) {
                continue;
            }
        } else if !is_counter && spell_only != 0 && (b.printed.card_types & !spell_only == 0) {
            continue;
        }
        if !obj_compatible(&ans.target, &b.printed, SeatAlignment::OppositeSeat) {
            continue;
        }
        if let Some(ast) = &ans.filter_ast
            && !may_match_filter(ast, &b.printed, ctx).may_hold()
        {
            continue;
        }
        matched = true;
        if a_answer_rates.get(idx).copied().unwrap_or(1.0) <= 0.25 {
            specific = true;
        }
    }
    (matched, specific)
}

/// Tarjan 强连通分量算法：返回每个节点所属的 SCC 编号与各 SCC 大小。
fn tarjan_scc(n: usize, adj: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    struct State {
        index: usize,
        indices: Vec<usize>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        comp_id: Vec<usize>,
        comp_sizes: Vec<usize>,
    }

    fn strongconnect(v: usize, adj: &[Vec<usize>], st: &mut State) {
        st.indices[v] = st.index;
        st.lowlink[v] = st.index;
        st.index += 1;
        st.stack.push(v);
        st.on_stack[v] = true;

        for &w in &adj[v] {
            if st.indices[w] == usize::MAX {
                strongconnect(w, adj, st);
                st.lowlink[v] = st.lowlink[v].min(st.lowlink[w]);
            } else if st.on_stack[w] {
                st.lowlink[v] = st.lowlink[v].min(st.indices[w]);
            }
        }

        if st.lowlink[v] == st.indices[v] {
            let cid = st.comp_sizes.len();
            let mut size = 0usize;
            while let Some(w) = st.stack.pop() {
                st.on_stack[w] = false;
                st.comp_id[w] = cid;
                size += 1;
                if w == v {
                    break;
                }
            }
            st.comp_sizes.push(size);
        }
    }

    let mut st = State {
        index: 0,
        indices: vec![usize::MAX; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        comp_id: vec![0; n],
        comp_sizes: Vec::new(),
    };

    for v in 0..n {
        if st.indices[v] == usize::MAX {
            strongconnect(v, adj, &mut st);
        }
    }

    (st.comp_id, st.comp_sizes)
}

fn compute_quantiles(mut rates: Vec<f64>) -> FilterHitRateQuantiles {
    if rates.is_empty() {
        return FilterHitRateQuantiles::default();
    }
    rates.sort_by(f64::total_cmp);
    let specific_le_25pct_count = rates.iter().filter(|&&r| r <= 0.25).count();
    let pick = |q: f64| -> f64 {
        let idx = ((rates.len() - 1) as f64 * q).round() as usize;
        rates[idx.min(rates.len() - 1)]
    };
    FilterHitRateQuantiles {
        evaluated_filters: rates.len(),
        specific_le_25pct_count,
        p10: pick(0.10),
        p25: pick(0.25),
        p50: pick(0.50),
        p75: pick(0.75),
        p90: pick(0.90),
    }
}

/// 构建完整 `N × N` 16 位协同关系矩阵及其统计摘要。
pub fn build_pairwise_matrix(
    signatures: &[CardSignature],
    vocab: &SynergyVocab,
    pack_sha256: &str,
) -> (Vec<u16>, SynergyMatrixSummary) {
    let n = signatures.len();
    let playable_cards: Vec<&CardSignature> = signatures
        .iter()
        .filter(|s| s.is_playable_pool_card)
        .collect();

    let mut all_filter_rates = Vec::new();
    let consume_rates: Vec<Vec<f64>> = signatures
        .iter()
        .map(|sig| {
            sig.consumes
                .iter()
                .map(|c| {
                    let r = if c.counter.is_some() || c.resource.is_some() {
                        // 特定计数器/机制资源条件属于高特异度机制
                        0.05
                    } else if let Some(cp) = &c.completed_play_filter
                        && (!cp.required_facts.is_empty()
                            || !cp.minimum_printed.is_empty()
                            || cp.origin_zone.is_some()
                            || cp.card_type.is_some())
                    {
                        let hits = playable_cards
                            .iter()
                            .filter(|cand| {
                                if !cp.required_facts.is_empty() || cp.origin_zone.is_some() {
                                    // `played_outside_hand` / `object_disclosed` 等仅对非手牌路径或特定机制成立
                                    return false;
                                }
                                may_match_completed_play(cp, &cand.printed, vocab).may_hold()
                            })
                            .count();
                        hits as f64 / playable_cards.len().max(1) as f64
                    } else {
                        let r_same = filter_pool_hit_rate(
                            c.filter_ast.as_ref(),
                            &c.obj,
                            sig.card_def_id,
                            SeatAlignment::SameSeat,
                            &playable_cards,
                            vocab,
                        );
                        let r_opp = filter_pool_hit_rate(
                            c.filter_ast.as_ref(),
                            &c.obj,
                            sig.card_def_id,
                            SeatAlignment::OppositeSeat,
                            &playable_cards,
                            vocab,
                        );
                        r_same.max(r_opp)
                    };
                    all_filter_rates.push(r);
                    r
                })
                .collect()
        })
        .collect();

    let mod_rates: Vec<Vec<f64>> = signatures
        .iter()
        .map(|sig| {
            sig.modifies
                .iter()
                .map(|m: &ModPort| {
                    let r_same = filter_pool_hit_rate(
                        m.filter_ast.as_ref(),
                        &m.target,
                        sig.card_def_id,
                        SeatAlignment::SameSeat,
                        &playable_cards,
                        vocab,
                    );
                    let r_opp = filter_pool_hit_rate(
                        m.filter_ast.as_ref(),
                        &m.target,
                        sig.card_def_id,
                        SeatAlignment::OppositeSeat,
                        &playable_cards,
                        vocab,
                    );
                    let r = if m.polarity == ModPolarity::Positive {
                        r_same.max(r_opp)
                    } else {
                        r_opp
                    };
                    all_filter_rates.push(r);
                    r
                })
                .collect()
        })
        .collect();

    let fetch_rates: Vec<Vec<f64>> = signatures
        .iter()
        .map(|sig| {
            sig.fetches
                .iter()
                .map(|f: &FetchPort| {
                    let r = filter_pool_hit_rate(
                        f.filter_ast.as_ref(),
                        &f.target,
                        sig.card_def_id,
                        SeatAlignment::SameSeat,
                        &playable_cards,
                        vocab,
                    );
                    all_filter_rates.push(r);
                    r
                })
                .collect()
        })
        .collect();

    let answer_rates: Vec<Vec<f64>> = signatures
        .iter()
        .map(|sig| {
            sig.answers
                .iter()
                .map(|ans: &AnswerPort| {
                    let r = filter_pool_hit_rate(
                        ans.filter_ast.as_ref(),
                        &ans.target,
                        sig.card_def_id,
                        SeatAlignment::OppositeSeat,
                        &playable_cards,
                        vocab,
                    );
                    all_filter_rates.push(r);
                    r
                })
                .collect()
        })
        .collect();

    let mut forward_bits = vec![0u16; n * n];
    let mut specific_pair = vec![false; n * n];

    let mut raw_adj = vec![Vec::<usize>::new(); n];
    let mut specific_adj = vec![Vec::<usize>::new(); n];

    let mut trig_edges = 0usize;
    let mut trig_spec = 0usize;
    let mut enab_edges = 0usize;
    let mut enab_spec = 0usize;
    let mut mod_edges = 0usize;
    let mut mod_spec = 0usize;
    let mut fetch_edges = 0usize;
    let mut fetch_spec = 0usize;
    let mut ans_edges = 0usize;
    let mut ans_spec = 0usize;
    let mut sup_edges = 0usize;
    let mut sup_spec = 0usize;

    for i in 0..n {
        let a = &signatures[i];
        for j in 0..n {
            let b = &signatures[j];
            let mut bits = 0u16;
            let mut is_spec = false;

            let (trig_same, trig_same_s) =
                check_triggers_directed(a, b, SeatAlignment::SameSeat, &consume_rates[j], vocab);
            let (trig_opp, trig_opp_s) = check_triggers_directed(
                a,
                b,
                SeatAlignment::OppositeSeat,
                &consume_rates[j],
                vocab,
            );
            let trig = trig_same || trig_opp;
            let trig_s = (trig_same && trig_same_s) || (trig_opp && trig_opp_s);
            if trig {
                bits |= syn_bits::TRIGGERS_FWD;
                is_spec |= trig_s;
                trig_edges += 1;
                if trig_s {
                    trig_spec += 1;
                }
            }

            let (enab, enab_s) = check_enables_directed(a, b, &consume_rates[j], vocab);
            if enab {
                bits |= syn_bits::ENABLES_FWD;
                is_spec |= enab_s;
                enab_edges += 1;
                if enab_s {
                    enab_spec += 1;
                }
            }

            // Tarjan 环检测仅在同控制者（己方构筑）TRIGGERS / ENABLES 有向图上计算
            if (trig_same || enab) && i != j {
                raw_adj[i].push(j);
                if (trig_same && trig_same_s) || enab_s {
                    specific_adj[i].push(j);
                }
            }

            let (modi_same, modi_same_s) = check_modifies_or_suppresses_directed(
                a,
                b,
                ModPolarity::Positive,
                SeatAlignment::SameSeat,
                &mod_rates[i],
                vocab,
            );
            let (modi_opp, modi_opp_s) = check_modifies_or_suppresses_directed(
                a,
                b,
                ModPolarity::Positive,
                SeatAlignment::OppositeSeat,
                &mod_rates[i],
                vocab,
            );
            let modi = modi_same || modi_opp;
            let modi_s = (modi_same && modi_same_s) || (modi_opp && modi_opp_s);
            if modi {
                bits |= syn_bits::MODIFIES_FWD;
                is_spec |= modi_s;
                mod_edges += 1;
                if modi_s {
                    mod_spec += 1;
                }
            }

            let (fet, fet_s) = check_fetches_directed(a, b, &fetch_rates[i], vocab);
            if fet {
                bits |= syn_bits::FETCHES_FWD;
                is_spec |= fet_s;
                fetch_edges += 1;
                if fet_s {
                    fetch_spec += 1;
                }
            }

            let (ans, ans_s) = check_answers_directed(a, b, &answer_rates[i], vocab);
            if ans {
                bits |= syn_bits::ANSWERS_FWD;
                is_spec |= ans_s;
                ans_edges += 1;
                if ans_s {
                    ans_spec += 1;
                }
            }

            let (sup, sup_s) = check_modifies_or_suppresses_directed(
                a,
                b,
                ModPolarity::Suppress,
                SeatAlignment::OppositeSeat,
                &mod_rates[i],
                vocab,
            );
            if sup {
                bits |= syn_bits::SUPPRESSES_FWD;
                is_spec |= sup_s;
                sup_edges += 1;
                if sup_s {
                    sup_spec += 1;
                }
            }

            forward_bits[i * n + j] = bits;
            specific_pair[i * n + j] = is_spec;
        }
    }

    let (raw_comp, raw_sizes) = tarjan_scc(n, &raw_adj);
    let mut raw_unfiltered_scc_edges = 0usize;
    for (i, neighbors) in raw_adj.iter().enumerate() {
        for &j in neighbors {
            if raw_comp[i] == raw_comp[j] && raw_sizes[raw_comp[i]] >= 2 {
                raw_unfiltered_scc_edges += 1;
            }
        }
    }

    let (spec_comp, spec_sizes) = tarjan_scc(n, &specific_adj);
    let loop_scc_count = spec_sizes.iter().filter(|&&sz| sz >= 2).count();
    let mut loop_directed_edges = 0usize;
    let mut loop_edge_mask = vec![false; n * n];
    for (i, neighbors) in specific_adj.iter().enumerate() {
        for &j in neighbors {
            if spec_comp[i] == spec_comp[j] && spec_sizes[spec_comp[i]] >= 2 {
                loop_edge_mask[i * n + j] = true;
                loop_directed_edges += 1;
            }
        }
    }

    // 合成对称正反位与单元格级 SPECIFIC / LOOP 标志（NOW 静态置 0）
    let mut matrix = vec![0u16; n * n];
    let mut non_zero_cells = 0usize;
    let mut specific_cells = 0usize;

    for i in 0..n {
        for j in 0..n {
            let fwd = forward_bits[i * n + j];
            let rev = forward_bits[j * n + i];
            let mut cell = fwd;
            if rev & syn_bits::TRIGGERS_FWD != 0 {
                cell |= syn_bits::TRIGGERS_REV;
            }
            if rev & syn_bits::ENABLES_FWD != 0 {
                cell |= syn_bits::ENABLES_REV;
            }
            if rev & syn_bits::MODIFIES_FWD != 0 {
                cell |= syn_bits::MODIFIES_REV;
            }
            if rev & syn_bits::FETCHES_FWD != 0 {
                cell |= syn_bits::FETCHES_REV;
            }
            if rev & syn_bits::ANSWERS_FWD != 0 {
                cell |= syn_bits::ANSWERS_REV;
            }
            if rev & syn_bits::SUPPRESSES_FWD != 0 {
                cell |= syn_bits::SUPPRESSES_REV;
            }
            if cell != 0 && (specific_pair[i * n + j] || specific_pair[j * n + i]) {
                cell |= syn_bits::SPECIFIC;
                specific_cells += 1;
            }
            if loop_edge_mask[i * n + j] || loop_edge_mask[j * n + i] {
                cell |= syn_bits::LOOP;
            }
            debug_assert_eq!(cell & syn_bits::NOW, 0);
            if cell != 0 {
                non_zero_cells += 1;
            }
            matrix[i * n + j] = cell;
        }
    }

    let total_pairs = (n * n).max(1);
    let mk_rel = |edges: usize, spec: usize| RelationStaticSummary {
        directed_edges: edges,
        density: edges as f64 / total_pairs as f64,
        specific_edges: spec,
        specific_ratio: if edges == 0 {
            0.0
        } else {
            spec as f64 / edges as f64
        },
    };

    let mut relations = BTreeMap::new();
    relations.insert("TRIGGERS".to_owned(), mk_rel(trig_edges, trig_spec));
    relations.insert("ENABLES".to_owned(), mk_rel(enab_edges, enab_spec));
    relations.insert("MODIFIES".to_owned(), mk_rel(mod_edges, mod_spec));
    relations.insert("FETCHES".to_owned(), mk_rel(fetch_edges, fetch_spec));
    relations.insert("ANSWERS".to_owned(), mk_rel(ans_edges, ans_spec));
    relations.insert("SUPPRESSES".to_owned(), mk_rel(sup_edges, sup_spec));

    let mut escape_hatch_cards = 0usize;
    let mut escape_hatch_op_counts = BTreeMap::new();
    for sig in signatures {
        if sig.has_escape_hatch {
            escape_hatch_cards += 1;
            for op in &sig.escape_hatch_ops {
                *escape_hatch_op_counts.entry(op.clone()).or_insert(0) += 1;
            }
        }
    }
    let _ = (compare_intervals, Comparison::Equal {}, Interval::ANY);

    let summary = SynergyMatrixSummary {
        game_id: vocab.game_id.clone(),
        pack_sha256: pack_sha256.to_owned(),
        total_cards: n,
        playable_pool_cards: playable_cards.len(),
        total_ordered_pairs: n * n,
        non_zero_cells,
        overall_non_zero_density: non_zero_cells as f64 / total_pairs as f64,
        specific_cells,
        loop_directed_edges,
        loop_scc_count,
        raw_unfiltered_scc_edges,
        escape_hatch_cards,
        escape_hatch_ratio: if n == 0 {
            0.0
        } else {
            escape_hatch_cards as f64 / n as f64
        },
        escape_hatch_op_counts,
        uncovered_escape_hatch_ops: Vec::new(),
        relations,
        filter_hit_rate_quantiles: compute_quantiles(all_filter_rates),
    };

    (matrix, summary)
}
