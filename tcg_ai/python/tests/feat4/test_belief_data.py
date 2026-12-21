"""离线 Belief 划分、监督口径与公开表持久化回归。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from tcg_ai.common.training.rollout.belief_data import BeliefExample, load_dataset, save_dataset


@pytest.fixture
def example(ext, pack_path, decks_dir):
    """从启用训练侧表的真实环境提取一个行动席样本"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_privileged=True)
    pool.reset([(2, 3, 123)])
    for _ in range(2):
        pool.step(pool.tactical_actions())
    obs = pool.observe()
    spec, _ = ext.Feat4MctsBatchSearch.belief_plan(pool, 0)
    cards = pool.observe_privileged(top_k=0)["cards"]
    return BeliefExample(
        obs,
        spec,
        "game",
        0,
        "self_play",
        "snapshot",
        tuple(pool.deck_ids[2:4]),
        "train",
        "full",
        cards[cards[:, 1] == 1, 0].tolist(),
        sorted(cards[cards[:, 1] == 0, 0].tolist()),
    )


def test_public_tables_round_trip_and_label_boundary(tmp_path, example):
    """所有公开数值表逐位往返，原生先验与标签保持隔离并检测文件损坏"""
    save_dataset(tmp_path, [example])
    (row,) = load_dataset(tmp_path, "train")
    assert not load_dataset(tmp_path, "test")
    assert row.spec.inventory == example.spec.inventory
    assert row.spec.score(row.concealed, row.hand) == example.spec.score(example.concealed, example.hand)
    assert set(row.observation) == set(example.observation)
    for name, values in row.observation.items():
        np.testing.assert_array_equal(values, example.observation[name])
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf8"))
    assert not {"hand", "concealed", "revealed", "seed", "cards", "winner"}.intersection(manifest["rows"][0])
    with np.load(tmp_path / "public.npz", allow_pickle=False) as public:
        assert not {"hand", "concealed", "revealed", "seed", "cards", "winner"}.intersection(public.files)
    (tmp_path / "labels.json").write_text("[]", encoding="utf8")
    with pytest.raises(ValueError, match="content mismatch"):
        load_dataset(tmp_path)


def test_split_and_visible_event_boundaries(tmp_path, example):
    """整局、对手和任一侧构筑不得跨分区，可见正例不得充当整手负样本"""
    other = replace(example, game_id="another", decks=("c", "d"), opponent="another_policy", split="test")
    for cross in (
        replace(other, game_id=example.game_id),
        replace(other, decks=("c", example.decks[0])),
        replace(other, opponent=example.opponent),
    ):
        with pytest.raises(ValueError, match="cross-split"):
            save_dataset(tmp_path, [example, cross])
    with pytest.raises(ValueError, match="duplicate"):
        save_dataset(tmp_path, [example, example])
    with pytest.raises(ValueError, match="visible-only"):
        save_dataset(tmp_path, [replace(example, supervision="visible", revealed=example.hand[:1])])
    visible = replace(other, supervision="visible", hand=[], concealed=[], revealed=example.hand[:1])
    save_dataset(tmp_path, [example, visible])
    (row,) = load_dataset(tmp_path, "test")
    assert row.supervision == "visible" and row.revealed == example.hand[:1]
    assert not row.hand and not row.concealed and row.spec.hand_size > 0
