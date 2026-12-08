"""用公开网络批量估值 Rust 确定化搜索的待展开叶节点"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from tcg_ai.contracts import OPP_BELIEF_SLOTS, ChoiceSchemaKind, PublicObsBatch
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.model.network import TcgPolicyValueNet

if TYPE_CHECKING:
    from _tcg_ai_bridge import RiftboundEnvPool

    from tcg_ai.inference.service import SetPrefixPool
    from tcg_ai.model.network import PublicForwardOutput

BridgeAction = tuple[str, int | list[int] | list[tuple[int, int]]]


@dataclass(frozen=True)
class SearchBudget:
    """单个根局面的搜索预算

    Attributes:
        num_worlds: 确定化世界数量。
        sims_per_world: 每个世界的模拟上限。
        deadline_ms: Rust 搜索阶段的截止时长，单位为毫秒。
        risk_lambda: 跨世界价值标准差的惩罚系数。
    """

    num_worlds: int
    sims_per_world: int
    deadline_ms: int
    risk_lambda: float = 0.10


SEARCH_BUDGETS = {
    "ex-it-train": SearchBudget(4, 24, 500),
    "neural-v2-fast": SearchBudget(8, 32, 300),
    "neural-v2-tournament": SearchBudget(16, 64, 2_000),
}


class MctsCandidate(TypedDict):
    """带真实搜索统计的单个根分支"""

    candidate_index: int
    action: BridgeAction
    prior_prob: float
    visit_share: float
    q_mean: float
    q_std: float
    risk_adjusted_score: float
    principal_variation: list[BridgeAction]


class MctsSearchOutput(TypedDict):
    """单个根的原生搜索结果与公开网络输出"""

    slot_id: int
    best_action: BridgeAction
    improved_policy: list[tuple[BridgeAction, float]]
    search_winrate: float
    winrate_std_across_worlds: float
    simulations_completed: int
    worlds_sampled: int
    elapsed_ms: int
    diagnostics: list[str]
    top_candidates: list[MctsCandidate]
    public_value: float
    viewer_seat: int
    opponent_hand_belief: list[tuple[int, float, bool]]


class MctsSearchEngine:
    """调度公开模型的根估值与多对局叶节点波次

    Args:
        inference: 已载入公开策略、价值和信念头的推理服务或网络。直接传入网络时沿用其设备。
        beam_width: 根层组合选票的束宽。
        leaf_beam_width: 深层组合选票的束宽，默认为贪心展开。
    """

    def __init__(
        self,
        inference: PublicInferenceService | TcgPolicyValueNet,
        *,
        beam_width: int = 6,
        leaf_beam_width: int = 1,
    ) -> None:
        if beam_width < 1 or leaf_beam_width < 1:
            raise ValueError("组合选票的束宽必须为正数")
        if isinstance(inference, TcgPolicyValueNet):
            inference = PublicInferenceService(inference, device=next(inference.parameters()).device)
        self.inference = inference
        self.beam_width = beam_width
        self.leaf_beam_width = leaf_beam_width

    def _forward(self, raw: dict[str, np.ndarray]) -> tuple[PublicObsBatch, PublicForwardOutput]:
        device = self.inference.device
        obs = PublicObsBatch.from_bridge_dict(raw, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return obs, self.inference.net(obs)

    def _branches(
        self,
        raw: dict[str, np.ndarray],
        obs: PublicObsBatch,
        out: PublicForwardOutput,
        prefix_pool: SetPrefixPool,
        row_ids: Sequence[int],
        beam_width: int,
    ) -> tuple[list[list[BridgeAction]], list[list[float]]]:
        all_actions: list[list[BridgeAction]] = []
        all_priors: list[list[float]] = []
        option_logits = out.option_logits.float().cpu().numpy()
        for row, row_id in enumerate(row_ids):
            kind = ChoiceSchemaKind(raw["choice_schema_kind"][row])
            if kind == ChoiceSchemaKind.OPTION:
                indices = np.flatnonzero(raw["cand_mask"][row])
                actions: list[BridgeAction] = [("option", int(index)) for index in indices]
                priors = option_logits[row, indices].tolist()
            else:
                count = int(raw["choice_candidate_count"][row])
                cls = out.h_cls[row : row + 1].float()
                cand = out.cand_h[row : row + 1, :count].float()
                mask = obs.cand_mask[row : row + 1, :count]
                if kind == ChoiceSchemaKind.ALLOCATE:
                    allocations = self.inference.net.allocate_head.beam_search(
                        cls,
                        cand,
                        mask,
                        int(raw["choice_budget"][row]),
                        int(raw["choice_alloc_min_each"][row]),
                        int(raw["choice_alloc_max_each"][row]),
                        bool(raw["choice_alloc_allow_unused"][row]),
                        beam_width=beam_width,
                    )
                    actions = [
                        ("allocate", [(idx, amount) for idx, amount in enumerate(alloc) if amount > 0])
                        for alloc, _ in allocations
                    ]
                    priors = [score for _, score in allocations]
                else:
                    ordered = kind == ChoiceSchemaKind.ORDERED

                    def native_prefix(
                        prefix: list[int], ballot: int = row_id, width: int = count
                    ) -> tuple[torch.Tensor, bool]:
                        valid, can_stop = prefix_pool.set_prefix_legality(ballot, prefix)
                        valid_mask = torch.as_tensor(valid[:width], dtype=torch.bool, device=obs.cand_mask.device)
                        return valid_mask, can_stop

                    branches = self.inference.net.pointer_head.beam_search(
                        cls,
                        cand,
                        mask,
                        int(raw["choice_min_items"][row]),
                        int(raw["choice_max_items"][row]),
                        beam_width=beam_width,
                        is_ordered=ordered,
                        prefix_mask_fn=native_prefix,
                    )
                    tag = "ordered" if ordered else "set"
                    actions = [(tag, indices) for indices, _ in branches]
                    priors = [score for _, score in branches]
            if not actions:
                raise RuntimeError(f"公开选票 {row_id} 的 {kind.name} 没有可提交的完整动作")
            all_actions.append(actions)
            all_priors.append(priors)
        return all_actions, all_priors

    @torch.no_grad()
    def select_batch_actions_mcts(
        self,
        pool: RiftboundEnvPool,
        slot_ids: Sequence[int],
        budget_profile: str = "neural-v2-fast",
        *,
        seed: int = 0,
        num_worlds: int | None = None,
        sims_per_world: int | None = None,
        deadline_ms: int | None = None,
        risk_lambda: float | None = None,
        vote_mode: str | None = None,
        c_scale: float | None = None,
        c_puct: float | None = None,
        evaluate_forced: bool = False,
    ) -> tuple[list[BridgeAction], list[MctsSearchOutput]]:
        """为指定活跃槽位合批选招，一波待估叶执行一次公开前向

        Args:
            pool: 关闭特权观测的原生对局池。
            slot_ids: 待搜索的槽位 ID，输出沿用此顺序。
            budget_profile: 搜索预算档位。
            seed: 与真实对局随机流独立的搜索种子。
            num_worlds: 可选的确定化世界数量覆写。
            sims_per_world: 可选的逐世界模拟上限覆写。
            deadline_ms: 可选的 Rust 阶段截止时长覆写，单位为毫秒。
            risk_lambda: 可选的跨世界风险惩罚系数覆写。
            vote_mode: 可选的跨世界投票模式覆写（`improved` 或 `visits`）。
            c_scale: 可选的 `sigma(q)` 尺度系数覆写。
            c_puct: 可选的 PUCT 探索常数覆写。
            evaluate_forced: 局面分析可为唯一 Option 动作计算公开估值和信念。缺省时跳过该行的神经网络计算。

        Returns:
            `(actions, search_outputs)`，分别为合法动作和逐槽位搜索结果。

        Raises:
            ValueError: 预算参数无效、槽位重复或已结束，或者环境池启用了特权观测。
        """
        if pool.enable_privileged:
            raise ValueError("MCTS 需要 enable_privileged=False 的环境池")
        slots = list(slot_ids)
        if not slots:
            return [], []
        if len(set(slots)) != len(slots):
            raise ValueError("搜索槽位不能重复")
        profile = SEARCH_BUDGETS.get(budget_profile)
        if profile is None:
            raise ValueError(f"未知搜索预算档位 {budget_profile!r}")
        worlds = profile.num_worlds if num_worlds is None else num_worlds
        simulations = profile.sims_per_world if sims_per_world is None else sims_per_world
        deadline = profile.deadline_ms if deadline_ms is None else deadline_ms
        risk = profile.risk_lambda if risk_lambda is None else risk_lambda
        if worlds < 1 or simulations < 1 or deadline < 0 or not math.isfinite(risk) or risk < 0:
            raise ValueError("搜索世界数、模拟次数、截止时长或风险惩罚系数无效")

        root_raw = pool.observe_public_slots(slots)
        if root_raw["done"].any():
            raise ValueError("搜索只接受活跃槽位")
        forced = (root_raw["choice_schema_kind"] == ChoiceSchemaKind.OPTION) & (root_raw["choice_candidate_count"] == 1)
        scored_rows = np.arange(len(slots)) if evaluate_forced else np.flatnonzero(~forced)
        root_actions: list[list[BridgeAction]] = [[] for _ in slots]
        root_priors: list[list[float]] = [[] for _ in slots]
        root_values = [0.0] * len(slots)
        root_beliefs = [[0.0] * OPP_BELIEF_SLOTS for _ in slots]
        for row in np.flatnonzero(forced):
            index = int(root_raw["cand_mask"][row].argmax())
            root_actions[row] = [("option", index)]
            root_priors[row] = [0.0]
        if len(scored_rows):
            scored_raw = (
                root_raw
                if len(scored_rows) == len(slots)
                else {name: raw[scored_rows] for name, raw in root_raw.items()}
            )
            scored_obs, scored_eval = self._forward(scored_raw)
            actions, priors = self._branches(
                scored_raw, scored_obs, scored_eval, pool, [slots[row] for row in scored_rows], self.beam_width
            )
            values = scored_eval.public_value.float().tolist()
            beliefs = torch.sigmoid(scored_eval.belief_logits.float()).tolist()
            for row, row_actions, row_priors, value, belief in zip(
                scored_rows, actions, priors, values, beliefs, strict=True
            ):
                root_actions[row] = row_actions
                root_priors[row] = row_priors
                root_values[row] = value
                root_beliefs[row] = belief
        runner = pool.init_mcts_search(
            slots,
            root_actions,
            root_priors,
            root_values,
            root_beliefs,
            budget_profile,
            seed,
            num_worlds=worlds,
            sims_per_world=simulations,
            deadline_ms=deadline,
            risk_lambda=risk,
            vote_mode=vote_mode,
            c_scale=c_scale,
            c_puct=c_puct,
        )
        while not runner.is_done():
            leaf_raw, leaf_meta = runner.observe_leaves()
            if leaf_meta:
                leaf_obs, leaf_eval = self._forward(leaf_raw)
                leaf_actions, leaf_priors = self._branches(
                    leaf_raw, leaf_obs, leaf_eval, runner, range(len(leaf_meta)), self.leaf_beam_width
                )
                leaf_values = leaf_eval.public_value.float().tolist()
                del leaf_obs, leaf_eval
                if runner.apply_leaf_evaluations(leaf_actions, leaf_priors, leaf_values):
                    break

        outputs: list[MctsSearchOutput] = runner.finish()
        for row, output in enumerate(outputs):
            opp_tracker_ids = root_raw["deck_tracker_card_id"][row, -OPP_BELIEF_SLOTS:]
            opp_tracker_mask = root_raw["deck_tracker_mask"][row, -OPP_BELIEF_SLOTS:]
            payable = root_raw["deck_tracker_feat"][row, -OPP_BELIEF_SLOTS:, 10]
            output["public_value"] = root_values[row]
            output["viewer_seat"] = int(root_raw["acting_seat"][row])
            output["opponent_hand_belief"] = [
                (int(card_id), prob, bool(affordable))
                for card_id, prob, active, affordable in zip(
                    opp_tracker_ids, root_beliefs[row], opp_tracker_mask, payable, strict=True
                )
                if active and (evaluate_forced or not forced[row])
            ]
        return [output["best_action"] for output in outputs], outputs
