"""V7 固定评测的 CPU 回归，不依赖私有权重或本机动态库。"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tcg_ai.common.cli.device as gpu
import tcg_ai.common.evaluation.eval_common as common
import tcg_ai.common.evaluation.ood as ood
import tcg_ai.games.riftbound.evaluation.anchors as anchors


@pytest.fixture(scope="module")
def decks():
    """读取仓内全部 OOD 与主赛构筑"""
    return ood._decks(ood._OOD, 94), ood._decks(common.DECKS, 36)


def test_recursive_manifest(decks, tmp_path):
    """核对真实清单、数量、重复 ID 与嵌套路径"""
    targets, rivals = decks
    assert len({d["deck_id"] for d in targets + rivals}) == 130
    assert len({d["deck"]["sections"]["legend"][0]["card_id"] for d in targets}) > 1
    common._write(tmp_path / "city/a.json", targets[0])
    with pytest.raises(ValueError, match="expected 94"):
        ood._decks(tmp_path, 94)
    common._write(tmp_path / "other/b.json", targets[0])
    with pytest.raises(ValueError, match="duplicate"):
        ood._decks(tmp_path, 2)


def test_preflight_checks_even_the_last_sideboard(decks):
    """预检覆盖全部 130 套构筑及备牌，原生槽顺序保持不变"""
    targets, rivals = decks
    all_decks = targets + rivals
    cards = {c["card_id"] for d in all_decks for section in d["deck"]["sections"].values() for c in section}
    seen = []

    def create(pack, folder, count, **kwargs):
        assert count == 1 and kwargs["known_to_viewer"]
        ids = [json.loads(path.read_text(encoding="utf-8"))["deck_id"] for path in sorted(Path(folder).glob("*.json"))]
        return SimpleNamespace(deck_ids=ids, card_ids=cards, reset_slots=seen.extend, **common.RULES.pool_kwargs())

    ext = SimpleNamespace(Feat4EnvPool=create)
    ood._pool(ext, "test", all_decks, 1, False)
    assert [row[1] for row in seen] == list(range(130))
    bad = json.loads(json.dumps(all_decks[-1]))
    bad["deck"]["sections"]["sideboard"] = [{"card_id": "unknown", "count": 1}]
    with pytest.raises(ValueError, match="unknown card"):
        ood._pool(ext, "test", all_decks[:-1] + [bad], 1, False)


def test_deal_count_rotation_and_anchor_isolation(decks):
    """覆盖四局簇、换席、36 套轮转及正式和冒烟种子互斥"""
    targets, rivals = decks
    deals = ood._schedule(targets, rivals, 12, 94, development=False)
    assert deals == ood._schedule(targets, rivals, 12, 94, development=False)
    assert len(deals) == 1128
    assert set(Counter(d["deck"] for d in deals).values()) == {12}
    assert sorted(Counter(d["opponent"] for d in deals).values()) == [31] * 24 + [32] * 12
    games = ood._games(deals)
    assert len(games) == 4512
    for index, deal in enumerate(deals):
        rows = games[4 * index : 4 * index + 4]
        assert {g["seed"] for g in rows} == {deal["seed"]}
        assert {g[f"d{g['seat']}"] for g in rows} == {deal["target"]}
        assert {g[f"d{1 - g['seat']}"] for g in rows} == {deal["opponent"]}
        assert [(g["arm"], g["seat"]) for g in rows] == [
            ("candidate", 0),
            ("baseline", 0),
            ("candidate", 1),
            ("baseline", 1),
        ]

    plans = anchors._plans(anchors._ANCHORS, False)
    seeds = [d["seed"] for d in deals]
    for key, count in (("v5_50k", 2304), ("v3_u40000", 216), ("armB_15gpuh", 2304)):
        _, rows = plans[key]
        assert len(rows) == count
        assert set(Counter(g[f"d{g['cand_seat']}"] for g in rows).values()) == {count // 36}
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (a["cand_seat"], b["cand_seat"]) == (0, 1)
            assert all(a[k] == b[k] for k in ("d0", "d1", "seed"))
            seeds.append(a["seed"])
    seeds.extend(g["seed"] for g in ood._schedule(targets, rivals, 12, 94, development=True))
    seeds.extend(rows[0]["seed"] for _, rows in anchors._plans(anchors._ANCHORS, True).values())
    assert len(seeds) == len(set(seeds))
    assert common._check_seeds(seeds)["overlap"] == 0


def test_protocol_lock_and_collision(tmp_path):
    """拦截重复发牌、历史区间冲突和被替换的锁定文件"""
    seed = common.SEED_BASE
    with pytest.raises(ValueError, match="duplicate"):
        common._check_seeds([seed, seed], tmp_path)
    with pytest.raises(ValueError, match="namespace"):
        common._check_seeds([961215669053214], tmp_path)
    path = tmp_path / "v6-history/lock.json"
    common._write(path, {"stages": {"1": {"jobs": {"mirror": {"seed_base": seed, "pairs": 2}}}}})
    with pytest.raises(ValueError, match="overlap"):
        common._check_seeds([seed + 127], tmp_path)
    common._write(path.with_name("seeds.json"), {"ok": True, "overlap": 0, "lock_sha256": "0" * 64})
    with pytest.raises(ValueError, match="historical seed audit"):
        common._check_seeds([seed + 1000], tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        common._asset({"ood_pack": {"path": str(path), "sha256": "0" * 64}}, "ood_pack")
    assert common._asset({}, "v3_u40000", optional=True) is None
    with pytest.raises(ValueError, match="missing"):
        common._asset({}, "v5_50k")


def test_cluster_bootstrap_and_failed_games(decks):
    """验证同席翻转的配对区间，拒绝错位和不完整发牌簇"""
    deals = ood._schedule(*decks, 2, 1, development=True)
    games = ood._games(deals)
    for game in games:
        game.update(opening=game["seat"], won=int(game["seat"] == (game["arm"] == "candidate")))
    result = ood._report(deals, games)
    assert result["overall"]["flips"] == {"gain": 2, "loss": 2, "same": 0}
    assert result["overall"]["net_ci95_pp"] == [0, 0]
    assert result["overall"]["net_pp"] == 0.0
    with pytest.raises(ValueError):
        ood._report(deals, games[:-1])
    games[0]["opening"] = "wrong"
    with pytest.raises(ValueError, match="opening mismatch"):
        ood._report(deals, games)
    games[0]["cap"] = True
    games[1]["error"] = "bad"
    result = ood._report(deals, games)
    assert not result["valid"] and "overall" not in result
    assert result["arms"]["candidate"]["cap"] == result["arms"]["baseline"]["err"] == 1


class _Pool:
    """模拟原生槽，交错完赛以覆盖不足一批、尾批和槽复用。"""

    def __init__(self, size):
        self.num_envs = size
        self.active = {}

    def reset_slots(self, resets):
        for slot, d0, d1, seed in resets:
            assert slot not in self.active
            self.active[slot] = (d0, d1, seed, 0)

    def active_actors(self):
        return {
            "slot_ids": np.array(list(self.active)),
            "actors": np.array([row[-1] for row in self.active.values()]),
        }

    def step_resilient(self, actions):
        winners = []
        for slot, role in actions:
            d0, d1, seed, actor = self.active.pop(slot)
            if role == "rival":
                self.active[slot] = (d0, d1, seed, 1)
                winners.append(None)
            else:
                winners.append(actor if role == "candidate" else 1 - actor)
        return winners, [None] * len(actions)


@pytest.mark.parametrize("num_envs", [1, 3, 11])
def test_tail_batch_and_json_contract(decks, num_envs, tmp_path, monkeypatch):
    """在少槽和不齐尾批运行多簇，复核预登记及逐套和传奇 JSON"""
    deals = ood._schedule(*decks, 3, 2, development=True)
    games = ood._games(deals)
    pool = _Pool(num_envs)
    models = {k: k for k in ("candidate", "baseline", "rival")}

    def choose(pool, role, slots, **options):
        assert options["decode_mode"] == "step_greedy" and options["greedy"]
        return [(slot, role) for slot in slots], set()

    monkeypatch.setattr(common.arena, "_choose_model_actions", choose)
    monkeypatch.setattr(common.arena, "_opening_digest", lambda pool, slot: pool.active[slot])
    out = tmp_path / "report.json"
    record = {"schema": "v7-ood/1", "scheduled_games": len(games)}
    common._register(out, record, deals)
    assert json.loads((tmp_path / "report.prereg/seeds.json").read_text(encoding="utf-8")) == deals
    assert (tmp_path / "report.prereg/protocol.md").is_file()
    ood._play(pool, models, games, torch.device("cpu"))
    assert not pool.active
    common._write(out, dict(record, **ood._report(deals, games)))
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["valid"] and result["valid_games"] == 24
    assert result["error_games"] == result["cap_games"] == 0
    assert result["overall"]["net_pp"] == 100
    assert result["overall"]["net_ci95_pp"] == [100, 100]
    assert result["overall"]["flips"] == {"gain": 12, "loss": 0, "same": 0}
    assert len(result["per_deck"]) == 2
    assert all(row["net_pp"] == 100 for row in result["by_legend"].values())
    assert sum(row["clusters"] for row in result["by_legend"].values()) == 6


@pytest.mark.parametrize("status,apps", [("1,GPU-other,0,10", ""), ("1,GPU-x,5,10", ""), ("1,GPU-x,0,90", "pid")])
def test_remote_gpu_preflight_blocks_wrong_or_busy_device(tmp_path, monkeypatch, status, apps):
    """错误 UUID、非零利用率或在跑进程都必须在启动前拦截"""
    monkeypatch.setattr(gpu, "_query", lambda index, fields: apps if fields.startswith("compute") else status)
    monkeypatch.setattr(subprocess, "run", lambda *args, **options: pytest.fail("unexpected launch"))
    (tmp_path / "fake.so").touch()
    with pytest.raises(RuntimeError):
        gpu._run(1, "GPU-x", tmp_path / "run", "ood", tmp_path / "fake.so", None)


@pytest.mark.parametrize("fail", [False, True])
def test_remote_gpu_exit_audit(tmp_path, monkeypatch, fail):
    """正常退出和评测失败均须隔离设备、复查进程、记录卡时与放卡结果"""
    folder = tmp_path / "run"
    extension = tmp_path / "bridge.so"
    extension.touch()
    responses = iter(["1,GPU-x,0,10", "", "1,GPU-x,2,20", "GPU-x,123,10", "1,GPU-x,0,10", ""])
    monkeypatch.setattr(gpu, "_query", lambda index, fields: next(responses))
    monkeypatch.setattr(gpu.time, "sleep", lambda _: None)

    def launch(cmd, *, env, **options):
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-x" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
        assert env["TCG_FEAT4_EXTENSION"] == str(extension.resolve())
        assert cmd[-1] == str(folder / "ood.json")
        if fail:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", launch)
    args = (1, "GPU-x", folder, "ood", extension, None)
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            gpu._run(*args)
    else:
        gpu._run(*args)
    assert (folder / "release.log").read_text(encoding="utf-8").endswith("idle\n")
    cost = json.loads((folder / "cost.json").read_text(encoding="utf-8"))
    assert cost["released"] and cost["completed"] != fail and cost["gpu_hours"] >= 0
    with pytest.raises(FileExistsError):
        gpu._run(*args)


def test_failed_release_query_is_not_idle(tmp_path, monkeypatch):
    """核空命令持续失败时保留日志，不能把未核验记作已放卡"""
    folder = tmp_path / "run"
    extension = tmp_path / "bridge.so"
    extension.touch()
    replies = iter(["1,GPU-x,0,10", ""])

    def query(index, fields):
        reply = next(replies, None)
        if reply is None:
            raise subprocess.TimeoutExpired("nvidia-smi", 15)
        return reply

    monkeypatch.setattr(gpu, "_query", query)
    monkeypatch.setattr(gpu.time, "sleep", lambda _: None)
    monkeypatch.setattr(subprocess, "run", lambda *args, **options: None)
    with pytest.raises(subprocess.TimeoutExpired):
        gpu._run(1, "GPU-x", folder, "ood", extension, None)
    assert "nvidia-smi failed" in (folder / "release.log").read_text(encoding="utf-8")
    cost = json.loads((folder / "cost.json").read_text(encoding="utf-8"))
    assert cost["completed"] and not cost["released"]
