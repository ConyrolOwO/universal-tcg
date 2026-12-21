"""V136 真实提交的离线后果回归。轨迹用合法原生动作序号表示，无需实验输出或模型。"""

import numpy as np
import pytest

from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

PASS = [[0, 1, 0, 0], [0, 0, 0, 0]]
EMPTY = {"score": False, "alive": [False, False], "control": False, "combat": False}
RELAY = "00000000010001000900000000000100"


def _paths(pool):
    seq = pool.legal_sequences(0, 4096)
    assert seq["exhaustive"]
    return [p.tolist() for p in split_paths(seq)]


def _setup(pool, decks, seed, history, first=None):
    pool.reset([(*map(pool.deck_ids.index, decks), seed)], first_seat=first)
    for i in bytes.fromhex(history):
        assert pool.step([(0, _paths(pool)[i])]) == [None]


@pytest.fixture
def pool(ext, pack_path, decks_dir):
    """启用离线权限的开表池。"""
    return ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_privileged=True)


def test_explicit_privilege_and_stale_scopes(ext, pack_path, decks_dir, pool):
    """默认关闭。非本帧指针、非战场指针和错误跟踪席位均拒绝。"""
    regular = ext.Feat4EnvPool(pack_path, decks_dir, 1)
    with pytest.raises(ValueError, match="enable_privileged"):
        regular.collect_consequence(0, PASS)
    _setup(pool, ["budapest-master-yi", "manila-riven"], 1, RELAY, 0)
    wire = _paths(pool)[1]
    with pytest.raises(ValueError, match="entities"):
        pool.collect_consequence(0, wire, entities=[15, 22])
    with pytest.raises(ValueError, match="battlefield"):
        pool.collect_consequence(0, wire, battlefield=22)
    wire[1][3] += 1
    with pytest.raises(ValueError, match="scoped"):
        pool.collect_consequence(0, wire)


def test_complete_incomplete_and_independent_fields(pool):
    """参数分叉前停下，只有完备请求可得到结算标签。全程不得修改池。"""
    _setup(pool, ["budapest-master-yi", "manila-riven"], 1, RELAY[:-4], 0)
    incomplete = pool.collect_consequence(0, _paths(pool)[1])
    assert (incomplete["reason"], incomplete["request"], incomplete["mask"]) == ("choice", 15, EMPTY)
    for i in [1, 0]:
        assert pool.step([(0, _paths(pool)[i])]) == [None]
    original = pool.observe()
    wire = _paths(pool)[1]
    cap = pool.collect_consequence(0, wire, max_steps=1)
    assert cap["reason"] == "step_limit" and cap["mask"] == EMPTY and cap["steps"] == 1
    args = dict(entities=[22, 15], battlefield=21)
    row = pool.collect_consequence(0, wire, **args)
    assert row == pool.collect_consequence(0, wire, **args)
    assert row["reason"] == "quiet" and row["request"] == 20
    assert row["chain"] == row["pending_triggers"] == 0 and row["showdown"] is None
    assert row["battle"]["might"] == [6, 5]
    assert row["labels"] == dict(score=[0, 0], alive=[1, 0], control=1, combat=3)
    assert row["mask"] == dict(score=True, alive=[True, True], control=True, combat=True)
    assert row["tracked"][0]["id"] != row["tracked"][1]["id"]
    partial = pool.collect_consequence(0, wire, entities=[None, 15])
    assert partial["mask"] == dict(score=True, alive=[False, True], control=False, combat=True)
    current = pool.observe()
    assert current.keys() == original.keys()
    assert all(np.array_equal(v, current[k]) for k, v in original.items())
    assert not {"incarnation", "tracked", "snapshot", "mask"} & current.keys()


def test_physical_copies_and_recast_generation(pool):
    """同名两张不同实体，放逐重打后物理副本相同而代次递增。"""
    _setup(pool, ["manila-10"] * 2, 0, "0000", 0)
    wire = _paths(pool)[0]
    a, b = [pool.collect_consequence(0, wire, entities=[i, None], max_steps=0)["tracked"][0] for i in (18, 19)]
    assert a["definition"] == b["definition"] and a["id"] != b["id"]
    _setup(pool, ["shanghai-nasus", "budapest-10"], 229, "0000020000040000000400030000000002", 0)
    wire = [[0, 23, 0, 0], [1, 18, 0, 16], [0, 0, 0, 0]]
    mid = pool.collect_consequence(0, wire, entities=[18, None], max_steps=3)
    end = pool.collect_consequence(0, wire, entities=[18, None])
    assert end["reason"] == "quiet" and end["labels"]["alive"][0] == 1
    assert end["mask"]["alive"] == [True, False] and end["labels"]["combat"] == 0
    assert mid["tracked"][0]["id"] == end["tracked"][0]["id"]
    obj = end["tracked"][0]
    assert obj["incarnation"] < mid["tracked"][0]["end_incarnation"] < obj["end_incarnation"]


def test_first_combat_known_before_nonunique_assignment(pool):
    """双守非唯一分配仅保留已冻结的战力差。"""
    _setup(
        pool,
        ["manila-12", "budapest-04"],
        4512007,
        "08000200040001030001000001000000000000000301000f00000500010000010000000001000200"
        "00000000000000000000000001030000000700",
    )
    row = pool.collect_consequence(0, PASS)
    assert row["reason"] == "choice" and row["request"] == 62
    assert row["mask"] == {**EMPTY, "combat": True}
    assert len(row["battle"]["roster"]) == 3 and row["battle"]["might"] == [3, 2]
    assert row["labels"]["combat"] == 3


def test_same_step_terminal_information_and_scores(pool):
    """相同终局分开验证无事件得分和同一步抽牌，保留终局前后的完整快照。"""
    _setup(pool, ["manila-evelynn", "shanghai-nasus"], 4512001, "0a09000301000100")
    event = pool.collect_consequence(0, PASS)
    assert event["reason"] == "random_reveal" and event["mask"] == EMPTY and event["events"]["deck_changed"]
    _setup(
        pool,
        ["shanghai-nasus"] * 2,
        202602,
        "000a0200000002010000000200000200000000040200000400000001000001000000050001000000090101000002020000"
        "0000000007000000690000010000010000000100070101010000000101020100000100000001000100000000000b000000"
        "0000000200170000000c0001000100000100000000000b0000020000000000000000030002002c00000201010300000003"
        "030d00000106000008000000750000050102060000000000",
        0,
    )
    row = pool.collect_consequence(0, PASS, snapshot=True)
    assert row["reason"] == "terminal" and row["winner"] == 1 and row["mask"]["score"]
    assert row["pre_terminal"]["scores"] == [7, 7] and row["snapshot"]["scores"] == [7, 8]
    assert row["labels"]["score"] == [0, 1]
    for snap in [row["pre_terminal"], row["snapshot"]]:
        assert bytes(snap["world"]).startswith(b"TCGWLD") and len(snap["rng"]) == 32
        assert len(snap["seats"]) == 2 and all(snap["seats"])
    _setup(
        pool,
        ["budapest-10", "budapest-12"],
        4512031,
        "000a0100020301000000080001000100030000000300000000000000010000030201000005000200000101000001000000"
        "00000100010000000000070000000701000003000100020000000001000102010000010200050001010001000000000001"
        "0000010000020f000000010400000101010000000000020100040000020002000300000000020002000003000001010005"
        "0402010000020001030301010000000301000009000100010d000000000505001c00000102010000030304080404000400"
        "0001030000000000020100090100000000000001020001010100000000000001050000000a000000000001020100020000"
        "04000006010000001909000000030001010000010000050700000002010101000000000100000000000001000000000b06"
        "000000",
    )
    row = pool.collect_consequence(0, PASS, snapshot=True)
    assert row["reason"] == "terminal" and row["winner"] == 0
    assert row["events"]["deck_action"] and row["events"]["deck_changed"]
    assert row["mask"] == EMPTY and row["snapshot"]["scores"] == [8, 6]
