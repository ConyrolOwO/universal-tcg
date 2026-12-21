"""Belief 验证集拟合、跨手牌张数配对与信息边界回归。"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tcg_ai.common.training.learner.belief_metrics import (
    _Frame,
    _games,
    _prior_marginal,
    calibrate_belief,
    evaluate_belief,
    fit_temperature,
    hand_metrics,
)


def test_prior_and_residual_temperature():
    """先验非均匀、标签有噪声时，验证拟合只缩放残差且忽略补位"""
    # 真实频率 3/4，先验 log odds 为 log(1.5)，残差为 2 log(2)，故最优温度为 2。
    scores = SimpleNamespace(
        prior=torch.tensor([[[math.log(0.6), math.log(0.4)], [0.0, -math.inf]]] * 4, dtype=torch.float64),
        delta=torch.tensor([[[math.log(4), 0.0], [10000.0, 0.0]]] * 4, dtype=torch.float64),
        targets=torch.tensor([[0, 0], [0, 0], [0, 0], [1, 0]]),
        valid=torch.tensor([[True, False]] * 4),
    )
    assert fit_temperature([scores]) == pytest.approx(2, abs=1e-10)
    scores.delta.zero_()
    assert fit_temperature([scores]) == 1
    scores.valid.zero_()
    with pytest.raises(ValueError):
        fit_temperature([scores])


def test_pair_counts_brier_ece_and_ties():
    """直接枚举正负对检验同张数和跨张数分解，含同分、空分母及概率端点"""
    y = np.array([1, 0, 1, 0, 0, 1])
    p = np.array([1.0, 0.9, 0.2, 0.2, 0.0, 0.1])
    h = np.array([1, 1, 2, 2, 2, 1])
    stats = hand_metrics(y, p, h)
    for name, same in (("same_hand_size", True), ("different_hand_size", False)):
        pairs = [(i, j) for i in np.flatnonzero(y) for j in np.flatnonzero(1 - y) if (h[i] == h[j]) == same]
        assert stats[name]["pairs"] == len(pairs)
        assert stats[name]["auc"] == pytest.approx(
            np.mean([float(p[i] > p[j]) + 0.5 * (p[i] == p[j]) for i, j in pairs])
        )
        endpoints = np.ravel(pairs)
        assert stats[name]["brier"] == pytest.approx(np.mean((p[endpoints] - y[endpoints]) ** 2))
    assert stats["ece_10"] == pytest.approx((0.9 + 0.6 + 0.9) / 6)
    assert stats["positive"] == 3 and stats["pairs"] == 9
    assert hand_metrics([0], [0], [0])["auc"] is None
    assert hand_metrics([0, 1], [0, 1], [1, 1])["different_hand_size"]["ece_10"] is None
    with pytest.raises(ValueError):
        hand_metrics([1], [1.1], [1])


def test_every_game_weights_once():
    """长局与短局等权，缺乏可比正负对的帧只参与 NLL"""

    def frame(key, p, truth=(True, False)):
        return _Frame(
            key,
            "codex",
            1,
            False,
            np.array(truth),
            {"calibrated": np.array(p), "hypergeom": np.array([0.5, 0.5])},
            {"calibrated": (0.0, 0.4), "physical": (0.0, 0.8)},
        )

    rows = [frame("a", [0.8, 0.2])] * 9 + [frame("b", [0.1, 0.9]), frame("c", [0.0, 0.0], (False, False))]
    result = _games(rows, 2000, 13)
    assert result["delta_auc"] == {"games": 2, "mean": 0.0, "ci95": [-0.5, 0.5]}
    assert result["delta_joint_nll"]["games"] == 3
    assert result["delta_joint_nll"]["mean"] == pytest.approx(-0.4)
    assert _games(rows[:1], 100, 1)["delta_auc"]["ci95"] is None


def test_visible_positives_never_supply_nll_or_negatives(packed_world):
    """单视角事件只报告揭示正例，不调用教师强制，不把未揭示当成负例"""

    class PublicModel(torch.nn.Module):
        temperature = 1.0

        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def encode(self, batch, specs):
            return batch

        def marginals(self, memory, specs, **kwargs):
            return [np.array([0.4, 0.6])] * len(specs)

    spec = SimpleNamespace(card_ids=[1, 2], inventory=[(1, 3), (2, 1)], hand_size=1)
    row = SimpleNamespace(
        supervision="visible",
        observation=packed_world(),
        spec=spec,
        revealed=[2],
        split="test",
        source="codex",
        game_id="a",
    )
    model = PublicModel()
    result = evaluate_belief(model, [row])
    assert result["overall"]["full_frames"] == 0
    assert result["visible_only"]["codex"]["mean_assigned_probability"] == {
        "hypergeom": 0.25,
        "uncalibrated": 0.6,
        "calibrated": 0.6,
    }
    with pytest.raises(ValueError, match="validation"):
        calibrate_belief(model, [row])
    row.split = "validation"
    with pytest.raises(ValueError, match="full"):
        calibrate_belief(model, [row])
    spec.hand_size = 2
    np.testing.assert_allclose(_prior_marginal(spec), [1.0, 0.5])


def test_calibration_and_zero_hand_evaluation(ext, packed_world):
    """空手牌、受限槽和普通手牌混批，校准选择与完整似然均使用相同物理基线"""
    from dataclasses import replace

    from tcg_ai.common.models.belief_net import BeliefNet
    from tcg_ai.common.training.rollout.belief_data import BeliefExample

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        model = BeliefNet(torch.rand(32, 1088))
    cases = [([], []), ([1], []), ([2], [3]), ([], [1, 1])]
    rows = []
    for i, (slots, hand) in enumerate(cases):
        inventory = [(1, 2), (2, 1), (3, 1)]
        spec = ext.Feat4Belief(inventory, [[1, 2]] if slots else [], len(hand))
        world = packed_world(request=i + 1)
        world["opp_pool"] = np.array([[0, card, count] for card, count in inventory])
        world["global_player"][1, 9] = len(hand)
        rows.append(
            BeliefExample(
                world, spec, "validation-game", i, "tactical", "opponent", ("a", "b"), "validation", "full", slots, hand
            )
        )
    result = calibrate_belief(model, rows, batch_size=4, draws=8, seed=43)
    assert result["temperature"] == 1.0 and len(result["candidates"]) == 1
    test_rows = [replace(r, split="test", game_id=f"test-{i}") for i, r in enumerate(rows)]
    stats = evaluate_belief(model, test_rows, batch_size=4, draws=8, seed=43)["overall"]
    assert stats["full_frames"] == 4 and stats["concealed_frames"] == 2
    assert stats["hand"]["calibrated"]["by_hand_size"]["0"]["brier"] == 0
    assert stats["within_frame"]["delta_auc"]["games"] == 2
    assert stats["nll"]["physical"] == pytest.approx(stats["nll"]["calibrated"], abs=1e-10)
