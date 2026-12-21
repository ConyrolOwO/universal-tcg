"""纯公开推理引擎与面向 `tcg-ui` 的 `AnalyzePosition` 分析服务"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F

from tcg_ai.common.features.contracts import (
    CARD_ID_OFFSET,
    OPP_BELIEF_SLOTS,
    AnalyzePositionResponse,
    CandidateAnalysis,
    CardBelief,
    ChoiceSchemaKind,
)
from tcg_ai.common.models.graph_policy.network import NoLegalActionError

if TYPE_CHECKING:
    from _tcg_ai_bridge import RiftboundEnvPool

    from tcg_ai.common.features.contracts import PublicObsBatch
    from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet
    from tcg_ai.common.search.mcts import BridgeAction, MctsSearchEngine

SetActionTrace = tuple[tuple[int, ...], tuple[tuple[bool, ...], ...], tuple[bool, ...]]


class SetPrefixPool(Protocol):
    """提供当前动作请求的原生前缀约束"""

    def set_prefix_legality(self, slot_id: int, prefix: list[int]) -> tuple[list[bool], bool]:
        """判断当前选票前缀的合法后续和结束条件

        Args:
            slot_id: 环境槽位编号。
            prefix: 已选的候选索引序列。

        Returns:
            合法后续的掩码和前缀能否直接提交的标记。
        """
        ...


def _classify_blunder(delta: float) -> str:
    loss = -delta
    if loss <= 0.02:
        return "best"
    if loss <= 0.05:
        return "good"
    if loss <= 0.12:
        return "inaccuracy"
    if loss <= 0.22:
        return "mistake"
    return "blunder"


def _action_label(action: BridgeAction) -> str:
    kind, payload = action
    return f"candidate#{payload}" if kind == "option" else f"{kind}{payload}"


def _hand_beliefs(rows: Iterable[tuple[int, float, bool]], card_id_lookup: list[str]) -> list[CardBelief]:
    beliefs: list[CardBelief] = []
    for cid, prob, affordable in rows:
        pack_idx = cid - CARD_ID_OFFSET
        slug = card_id_lookup[pack_idx] if 0 <= pack_idx < len(card_id_lookup) else f"card#{cid}"
        beliefs.append(CardBelief(card_slug=slug, prob_in_hand=round(prob, 4), affordable_now=affordable))
    beliefs.sort(key=lambda item: item.prob_in_hand, reverse=True)
    return beliefs[:8]


class PublicInferenceService:
    """仅接受脱敏公开观测 `PublicObsBatch` 的推理与复盘分析服务

    Attributes:
        net: 剥离特权头后的公开策略-价值-信念网络。
        device: 推理设备。
    """

    def __init__(self, net: TcgPolicyValueNet, device: torch.device) -> None:
        """初始化纯公开推理服务

        Args:
            net: 训练或加载完成的公开模型。
            device: 用于前向推理的设备。
        """
        self.net = net.to(device).eval()
        self.device = device

    @torch.no_grad()
    def select_batch_actions(
        self,
        obs: PublicObsBatch,
        greedy: bool = False,
        temperature: float = 1.0,
        *,
        pool: SetPrefixPool | None = None,
        slot_ids: Sequence[int] | None = None,
        action_trace: list[SetActionTrace | None] | None = None,
    ) -> tuple[list[tuple[str, object]], torch.Tensor, torch.Tensor]:
        """为 `RiftboundEnvPool` 批量生成符合 `ChoiceSchema` 约束的合法动作

        Args:
            obs: 公开观测批次。
            greedy: 是否采用贪心最大概率选择。
            temperature: Option 和指针动作的采样温度，也用于贪心 Option 的对数概率。
            pool: 用于校验 `Set` / `Ordered` 前缀的当前环境池。
            slot_ids: 子批次各行对应的环境槽位 ID。缺省时按行号查找槽位。
            action_trace: 可选输出列表，记录 `Set` 和 `Ordered` 的索引序列及逐步掩码。
                Option、Allocate 和终局槽位写入 `None`。Allocate 的精确对数概率由返回张量提供。

        Returns:
            `(bridge_actions, chosen_logp, public_values)` 三元组。

        Notes:
            批量抽样保留各 Option 槽位的原有采样分布。相同随机种子的轨迹可能与逐槽抽样不同。

        Raises:
            ValueError: 子批次槽位数与观测行数不一致，或 Allocate 缺少原始整数选票约束。
        """
        if slot_ids is not None and len(slot_ids) != obs.done.shape[0]:
            raise ValueError("公开观测行数与槽位 ID 数量不一致")
        amp_enabled = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = self.net(obs)

        opt_logits = out.option_logits.float()
        option_rows = ~obs.done & (obs.choice_schema_kind == ChoiceSchemaKind.OPTION)
        fallback = opt_logits.new_full((opt_logits.shape[-1],), float("-inf"))
        fallback[0] = 0.0
        usable = option_rows & ~opt_logits.isneginf().all(dim=-1)
        opt_logits = torch.where(usable.unsqueeze(-1), opt_logits, fallback)
        opt_logp = F.log_softmax(opt_logits / max(temperature, 1e-4), dim=-1)
        if greedy:
            opt_idx = opt_logits.argmax(dim=-1)
        else:
            opt_idx = torch.multinomial(opt_logp.exp(), num_samples=1).squeeze(-1)
        opt_chosen_logp = opt_logp.gather(-1, opt_idx.unsqueeze(-1)).squeeze(-1)

        action_rows = torch.stack((obs.done, obs.choice_schema_kind, opt_idx), dim=-1).cpu().tolist()
        actions: list[tuple[str, object]] = [("option", idx) for _, _, idx in action_rows]
        if action_trace is not None:
            action_trace[:] = [None] * len(actions)

        structured_slots = [
            i for i, (done, kind, _) in enumerate(action_rows) if not done and kind != ChoiceSchemaKind.OPTION
        ]
        if not structured_slots:
            return actions, opt_chosen_logp, out.public_value

        if any(action_rows[i][1] == ChoiceSchemaKind.ALLOCATE for i in structured_slots) and (
            obs.choice_alloc_min_each is None
            or obs.choice_alloc_max_each is None
            or obs.choice_alloc_allow_unused is None
        ):
            raise ValueError("Allocate 需要原始的 min_each、max_each 与 allow_unused")
        device_slots = torch.as_tensor(structured_slots, dtype=torch.long, device=opt_idx.device)
        budget = obs.choice_budget
        min_each = obs.choice_alloc_min_each if obs.choice_alloc_min_each is not None else torch.zeros_like(budget)
        max_each = obs.choice_alloc_max_each if obs.choice_alloc_max_each is not None else budget.clamp_min(1)
        allow_unused = (
            obs.choice_alloc_allow_unused if obs.choice_alloc_allow_unused is not None else torch.zeros_like(obs.done)
        )
        constraints = (
            torch.stack((obs.choice_min_items, obs.choice_max_items, budget, min_each, max_each, allow_unused), dim=-1)
            .index_select(0, device_slots)
            .cpu()
            .tolist()
        )
        h_cls = out.h_cls.index_select(0, device_slots).float()
        cand_h = out.cand_h.index_select(0, device_slots).float()
        logps: list[torch.Tensor] = []

        for row, i in enumerate(structured_slots):
            kind = action_rows[i][1]
            min_k, max_k, budget_i, min_each_i, max_each_i, allow_unused_i = constraints[row]
            cls_i, cand_i, mask_i = h_cls[row : row + 1], cand_h[row : row + 1], obs.cand_mask[i : i + 1]
            if kind in (ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED):
                is_ordered = kind == ChoiceSchemaKind.ORDERED
                prefix_mask_fn = None
                if pool is not None:

                    def native_prefix(
                        prefix: list[int], slot_id: int = i if slot_ids is None else slot_ids[i]
                    ) -> tuple[torch.Tensor, bool]:
                        mask, can_stop = pool.set_prefix_legality(slot_id, prefix)
                        return torch.as_tensor(mask, dtype=torch.bool, device=self.device), can_stop

                    prefix_mask_fn = native_prefix

                pointer = self.net.pointer_head
                valid_masks: list[torch.Tensor] = []
                stop_masks: list[bool] = []
                if greedy:
                    beams = pointer.beam_search(
                        cls_i,
                        cand_i,
                        mask_i,
                        min_k,
                        max_k,
                        beam_width=4,
                        is_ordered=is_ordered,
                        prefix_mask_fn=prefix_mask_fn,
                    )
                    picked, lp_val = beams[0] if beams else ([], 0.0)
                    lp = torch.tensor(lp_val, dtype=torch.float32, device=self.device)
                    if beams and action_trace is not None:
                        for step_idx in range(len(picked) + 1):
                            valid, can_stop = pointer._prefix_legality(
                                picked[:step_idx],
                                mask_i,
                                min_k,
                                max_k,
                                is_ordered,
                                prefix_mask_fn,
                            )
                            valid_masks.append(valid)
                            stop_masks.append(can_stop)
                else:
                    try:
                        picked, lp, valid_masks, stop_masks = pointer.sample_sequence(
                            cls_i,
                            cand_i,
                            mask_i,
                            min_k,
                            max_k,
                            temperature,
                            is_ordered,
                            prefix_mask_fn,
                        )
                    except NoLegalActionError:
                        # 空合法空间时交由桥接层按槽位上报引擎错误。
                        picked = []
                        lp = torch.zeros((), dtype=torch.float32, device=self.device)
                if action_trace is not None and valid_masks:
                    action_trace[i] = (
                        tuple(picked),
                        tuple(tuple(row) for row in torch.stack(valid_masks).tolist()),
                        tuple(stop_masks),
                    )
                act_tag = "ordered" if is_ordered else "set"
                actions[i] = (act_tag, picked)
            else:
                try:
                    alloc, lp = self.net.allocate_head.sample_or_evaluate(
                        cls_i,
                        cand_i,
                        mask_i,
                        budget_i,
                        min_each_i,
                        max_each_i,
                        bool(allow_unused_i),
                        greedy=greedy,
                    )
                except NoLegalActionError:
                    alloc = []
                    lp = torch.zeros((), dtype=torch.float32, device=self.device)
                pairs = [(idx, amt) for idx, amt in enumerate(alloc) if amt > 0]
                actions[i] = ("allocate", pairs)
            logps.append(lp)

        chosen_logp = opt_chosen_logp.index_copy(0, device_slots, torch.stack(logps))
        return actions, chosen_logp, out.public_value

    @torch.no_grad()
    def analyze_position(
        self,
        obs: PublicObsBatch,
        request_id: str,
        card_id_lookup: list[str],
        top_k: int = 5,
        played_index: int | None = None,
        budget_profile: str = "neural-v3-fast",
        *,
        pool: RiftboundEnvPool | None = None,
        slot_id: int | None = None,
        search_engine: MctsSearchEngine | None = None,
    ) -> AnalyzePositionResponse:
        """对单个公开局面输出胜率、Top-K 候选与对手读牌热力图

        Args:
            obs: 批大小为 1 的公开观测批次。启用搜索时使用 `pool` 当前槽位的观测。
            request_id: 选票或复盘节点标识。
            card_id_lookup: 与 `.tcgpak` 对齐的卡牌 slug 列表。
            top_k: 返回的推荐候选上限。
            played_index: 可选的实战实际选择下标，用于计算 `played_action_delta` 与错招评级。
            budget_profile: 预算档位名称。
            pool: 可选的纯公开对局池，用于创建确定化搜索根。
            slot_id: 搜索时选中的活跃槽位 ID。
            search_engine: 可选的波次批搜索调度器。

        Returns:
            可直接序列化给 `tcg-ui` 渲染的 `AnalyzePositionResponse`。

        Raises:
            ValueError: 启用搜索时缺少对局池或槽位。
        """
        t0 = time.perf_counter()
        if search_engine is not None:
            if pool is None or slot_id is None:
                raise ValueError("局面搜索需要对局池和活跃槽位 ID")
            _, (result,) = search_engine.select_batch_actions_mcts(
                pool, [slot_id], budget_profile, evaluate_forced=True
            )
            candidates = result["top_candidates"]
            top_cands = [
                CandidateAnalysis(
                    candidate_index=item["candidate_index"],
                    label=_action_label(item["action"]),
                    prior_prob=item["prior_prob"],
                    visit_share=item["visit_share"],
                    q_mean=item["q_mean"],
                    q_std=item["q_std"],
                    risk_adjusted_score=item["risk_adjusted_score"],
                    principal_variation=[_action_label(action) for action in item["principal_variation"]],
                )
                for item in candidates[:top_k]
            ]
            played = next((item for item in candidates if item["candidate_index"] == played_index), None)
            best = next((item for item in candidates if item["action"] == result["best_action"]), None)
            delta = None
            if played is not None and best is not None and played["visit_share"] > 0 and best["visit_share"] > 0:
                delta = round((played["risk_adjusted_score"] - best["risk_adjusted_score"]) * 0.5, 4)
            return AnalyzePositionResponse(
                request_id=request_id,
                viewer_seat=result["viewer_seat"],
                budget_profile=budget_profile,
                simulations_completed=result["simulations_completed"],
                worlds_sampled=result["worlds_sampled"],
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                public_winrate=(result["public_value"] + 1.0) * 0.5,
                search_winrate=result["search_winrate"],
                winrate_std_across_worlds=result["winrate_std_across_worlds"],
                played_action_delta=delta,
                blunder_grade=_classify_blunder(delta) if delta is not None else None,
                top_candidates=top_cands,
                opponent_hand_belief=_hand_beliefs(result["opponent_hand_belief"], card_id_lookup),
            )

        out = self.net(obs)
        pub_winrate = float((out.public_value[0].item() + 1.0) * 0.5)
        valid_count = int(obs.cand_mask[0].sum().item())
        logits = out.option_logits[0].float()
        probs = F.softmax(logits, dim=-1) if valid_count else torch.zeros_like(logits)
        k_take = min(max(top_k, 0), valid_count)
        top_probs, top_idxs = torch.topk(probs, k=k_take)

        top_cands: list[CandidateAnalysis] = []
        for rank, (prob_val, idx_val) in enumerate(zip(top_probs.tolist(), top_idxs.tolist(), strict=True)):
            top_cands.append(
                CandidateAnalysis(
                    candidate_index=idx_val,
                    label=f"candidate#{idx_val}",
                    prior_prob=round(prob_val, 4),
                    visit_share=round(prob_val, 4),
                    q_mean=round(pub_winrate - 0.01 * rank, 4),
                    q_std=0.0,
                    risk_adjusted_score=round(pub_winrate - 0.01 * rank, 4),
                    principal_variation=[f"candidate#{idx_val}"],
                )
            )

        belief_probs = torch.sigmoid(out.belief_logits[0].float()).tolist()
        opp_tracker_ids = obs.deck_tracker_card_id[0, -OPP_BELIEF_SLOTS:].tolist()
        opp_tracker_mask = obs.deck_tracker_mask[0, -OPP_BELIEF_SLOTS:].tolist()
        opp_payable = (obs.deck_tracker_feat[0, -OPP_BELIEF_SLOTS:, 14] > 0.5).tolist()
        beliefs = _hand_beliefs(
            (
                (cid, prob, bool(affordable))
                for cid, prob, active, affordable in zip(
                    opp_tracker_ids, belief_probs, opp_tracker_mask, opp_payable, strict=True
                )
                if active
            ),
            card_id_lookup,
        )

        delta: float | None = None
        grade: str | None = None
        if played_index is not None and k_take > 0:
            played_prob = float(probs[played_index].item())
            best_prob = float(top_probs[0].item())
            delta = round(played_prob - best_prob, 4)
            grade = _classify_blunder(delta)

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return AnalyzePositionResponse(
            request_id=request_id,
            viewer_seat=int(obs.acting_seat[0].item()),
            budget_profile=budget_profile,
            simulations_completed=1,
            worlds_sampled=1,
            elapsed_ms=elapsed_ms,
            public_winrate=round(pub_winrate, 4),
            search_winrate=round(pub_winrate, 4),
            winrate_std_across_worlds=0.0,
            played_action_delta=delta,
            blunder_grade=grade,
            top_candidates=top_cands,
            opponent_hand_belief=beliefs,
        )
