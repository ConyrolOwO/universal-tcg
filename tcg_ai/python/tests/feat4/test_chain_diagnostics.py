"""链窗配对统计和输入通道隔离的回归。"""

import numpy as np
import pytest

from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import ablate, greedy_leaf, label_paired


def test_paired_confidence_rejects_ties_and_separates_benefit():
    assert label_paired([0] * 64)["label"] == "uncertain"
    positives = [1] * 14 + [-1] * 2 + [0] * 48
    yes = label_paired(positives)
    no = label_paired([-x for x in positives])
    assert yes["lo"] > 0
    assert yes["hi"] == pytest.approx(-no["lo"])
    assert no["label"] == "negative"


def test_ablation_integrity_preserves_native_relation_checks():
    obs = {
        "rel_bitmask_u16": np.array([192, 3072], dtype=np.uint16),
        "ordered_targets": np.ones((1, 5), dtype=int),
        "entity_dyn": np.ones((2, 40), dtype=int),
    }
    out = ablate(obs, "target", ordered=False, numeric=True)
    assert out["_ablate_mask"] & 192 == 0
    assert out["_ablate_mask"] & 3072 == 3072
    assert out["ordered_targets"] is obs["ordered_targets"]
    np.testing.assert_array_equal(out["rel_bitmask_u16"], obs["rel_bitmask_u16"])
    np.testing.assert_array_equal(out["entity_dyn"][:, [15, 26]], 0)
    assert obs["entity_dyn"].all()


def test_token_greedy_aggregates_target_siblings():
    paths = [[(0, 1), (0, 0)], [(0, 5), (1, 2), (0, 0)], [(0, 5), (1, 3), (0, 0)]]
    rows = [[k, v, 0, 0] for p in paths for k, v in p]
    csr = {"symbols": np.asarray(rows), "offsets": np.array([0, 2, 5, 8])}
    assert greedy_leaf([0.4, 0.35, 0.25], csr) == 1
