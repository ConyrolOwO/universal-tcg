"""纯公开推理引擎与面向 `tcg-ui` 的 Stockfish 风格 `AnalyzePosition` 分析服务"""

from __future__ import annotations

import time
from typing import Protocol

import torch
import torch.nn.functional as F

from tcg_ai.contracts import (
    AnalyzePositionResponse,
    CandidateAnalysis,
    CardBelief,
    ChoiceSchemaKind,
    PublicObsBatch,
)
from tcg_ai.model.network import NoLegalActionError, TcgPolicyValueNet

SetActionTrace = tuple[tuple[int, ...], tuple[tuple[bool, ...], ...], tuple[bool, ...]]


class SetPrefixPool(Protocol):
    """提供当前动作请求的原生前缀约束"""

    def set_prefix_legality(self, slot_id: int, prefix: list[int]) -> tuple[list[bool], bool]:
        """判断指定槽位前缀的合法后续和结束条件"""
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


class PublicInferenceService:
    """仅接受脱敏公开观测 `PublicObsBatch` 的推理与复盘分析服务

    Attributes:
        net: 剥离特权头后的公开策略-价值-信念网络。
        device: 推理设备。
    """

    def __init__(self, net: TcgPolicyValueNet, device: torch.device) -> None:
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
        action_trace: list[SetActionTrace | None] | None = None,
    ) -> tuple[list[tuple[str, object]], torch.Tensor, torch.Tensor]:
        """为 `RiftboundEnvPool` 批量生成符合 `ChoiceSchema` 约束的合法动作

        Args:
            obs: 公开观测批次。
            greedy: 是否采用贪心最大概率选择。
            temperature: 采样温度（仅非贪心生效）。
            pool: 用于校验 `Set` / `Ordered` 前缀的当前环境池。
            action_trace: 可选输出列表，按槽位保存 `Set` 动作及逐步掩码，其他槽位写入 `None`。

        Returns:
            `(bridge_actions, chosen_logp, public_values)` 三元组。
        """
        amp_enabled = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = self.net(obs)
        h_cls = out.h_cls.float()
        cand_h = out.cand_h.float()
        bsz = obs.batch_size
        actions: list[tuple[str, object]] = []
        logps: list[torch.Tensor] = []
        if action_trace is not None:
            action_trace[:] = [None] * bsz

        for i in range(bsz):
            if bool(obs.done[i].item()):
                actions.append(("option", 0))
                logps.append(torch.zeros((), device=self.device))
                continue

            kind = int(obs.choice_schema_kind[i].item())
            if kind == ChoiceSchemaKind.OPTION:
                logits_i = out.option_logits[i].float()
                log_p = F.log_softmax(logits_i / max(temperature, 1e-4), dim=-1)
                if greedy:
                    idx = int(torch.argmax(logits_i).item())
                else:
                    idx = int(torch.multinomial(log_p.exp(), num_samples=1).item())
                actions.append(("option", idx))
                logps.append(log_p[idx])
            elif kind in (ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED):
                is_ordered = kind == ChoiceSchemaKind.ORDERED
                min_k = int(obs.choice_min_items[i].item())
                max_k = int(obs.choice_max_items[i].item())
                prefix_mask_fn = None
                if pool is not None:

                    def native_prefix(prefix: list[int], slot_id: int = i) -> tuple[torch.Tensor, bool]:
                        mask, can_stop = pool.set_prefix_legality(slot_id, prefix)
                        return torch.as_tensor(mask, dtype=torch.bool, device=self.device), can_stop

                    prefix_mask_fn = native_prefix

                pointer = self.net.pointer_head
                cls_i, cand_i, mask_i = h_cls[i : i + 1], cand_h[i : i + 1], obs.cand_mask[i : i + 1]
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
                    if beams and action_trace is not None and not is_ordered:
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
                if action_trace is not None and valid_masks and not is_ordered:
                    action_trace[i] = (
                        tuple(picked),
                        tuple(tuple(row) for row in torch.stack(valid_masks).tolist()),
                        tuple(stop_masks),
                    )
                act_tag = "ordered" if is_ordered else "set"
                actions.append((act_tag, picked))
                logps.append(lp)
            else:
                budget = int(obs.choice_budget[i].item())
                min_each = int(obs.choice_alloc_min_each[i].item()) if obs.choice_alloc_min_each is not None else 0
                max_each = (
                    int(obs.choice_alloc_max_each[i].item())
                    if obs.choice_alloc_max_each is not None
                    else max(budget, 1)
                )
                allow_unused = obs.choice_alloc_allow_unused is not None and bool(
                    obs.choice_alloc_allow_unused[i].item()
                )
                try:
                    alloc, lp = self.net.allocate_head.sample_or_evaluate(
                        h_cls[i : i + 1],
                        cand_h[i : i + 1],
                        obs.cand_mask[i : i + 1],
                        budget,
                        min_each,
                        max_each,
                        allow_unused,
                        greedy=greedy,
                    )
                except NoLegalActionError:
                    alloc = []
                    lp = torch.zeros((), dtype=torch.float32, device=self.device)
                pairs = [(idx, amt) for idx, amt in enumerate(alloc) if amt > 0]
                actions.append(("allocate", pairs))
                logps.append(lp)

        return actions, torch.stack(logps), out.public_value

    @torch.no_grad()
    def analyze_position(
        self,
        obs: PublicObsBatch,
        request_id: str,
        card_id_lookup: list[str],
        top_k: int = 5,
        played_index: int | None = None,
        budget_profile: str = "neural-v2-fast",
    ) -> AnalyzePositionResponse:
        """对单个公开局面输出 Stockfish 风格分析快照（胜率、Top-K 候选与对手读牌热力图）

        Args:
            obs: 批大小为 1 的公开观测批次。
            request_id: 选票或复盘节点标识。
            card_id_lookup: 与 `.tcgpak` 对齐的卡牌 slug 列表。
            top_k: 返回的推荐候选上限。
            played_index: 可选的实战实际选择下标，用于计算 `played_action_delta` 与错招评级。
            budget_profile: 预算档位名称。

        Returns:
            可直接序列化给 `tcg-ui` 渲染的 `AnalyzePositionResponse`。
        """
        t0 = time.perf_counter()
        out = self.net(obs)
        pub_winrate = float((out.public_value[0].item() + 1.0) * 0.5)
        probs = F.softmax(out.option_logits[0].float(), dim=-1)
        valid_count = int(obs.cand_mask[0].sum().item())
        k_take = min(top_k, max(valid_count, 1))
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
        opp_tracker_ids = obs.deck_tracker_card_id[0, -24:].tolist()
        opp_tracker_mask = obs.deck_tracker_mask[0, -24:].tolist()
        beliefs: list[CardBelief] = []
        for cid, prob, active in zip(opp_tracker_ids, belief_probs, opp_tracker_mask, strict=True):
            if not active:
                continue
            pack_idx = cid - 2
            slug = card_id_lookup[pack_idx] if 0 <= pack_idx < len(card_id_lookup) else f"card#{cid}"
            beliefs.append(CardBelief(card_slug=slug, prob_in_hand=round(prob, 4), affordable_now=True))
        beliefs.sort(key=lambda item: item.prob_in_hand, reverse=True)

        delta: float | None = None
        grade: str | None = None
        if played_index is not None and valid_count > 0:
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
            opponent_hand_belief=beliefs[:8],
        )
