"""V7 阶段 1A.2 · 轨 A E4 纯 CPU MCTS 协同续招首访三套件四臂对照评测"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))

import v5_fixtures as v5f  # noqa: E402
import v5_fixtures_eval as v5fe  # noqa: E402
import v5_p0_search as v5p0s  # noqa: E402

from scripts.v7 import v7_eval_common as common  # noqa: E402
from tcg_ai.contracts import compute_file_sha256  # noqa: E402
from tcg_ai.v4.config import FEAT4_ABI_VERSION  # noqa: E402
from tcg_ai.v4.diagnostics.chain_frames import action_names, split_paths  # noqa: E402
from tcg_ai.v4.inference import evaluate_mcts_wave  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]

EXPECTED_ARMB_SHA256 = "0fedd920a03890cae7782ccd92b3fb1bfc13e9e8f72db63dc2f6d8a81873e53a"
PERMUTE_SEED = 20261218
TOURNAMENT_SAMPLE_SEED = 20261218
TOURNAMENT_SAMPLE_SIZE = 96
SEARCH_SEED_BASE = 100
END_TURN_VERB = 2
PASS_VERB = 1
WASTE_FIELD = "forbidding-waste"

DEFAULT_MAINLINE_ROOT = Path(r"E:\notes\universal-tcg-v2-v4")
DEFAULT_STAGE1A_ROOT = Path(r"E:\notes\universal-tcg-v2-v4-v7-1a")


@dataclass(frozen=True)
class SearchArmSpec:
    """单臂搜索对照配置模型

    Attributes:
        name: 对照臂标识名（A0_baseline / A1_synergy_fv / A2_synergy_perm / A3_synergy_dfs）。
        synergy_continuation: 是否开启同回合协同续招首访与名额保护。
        synergy_quota: 首访预算内为高优先级协同续招保留的名额上限。
        synergy_dfs_proposal: 是否开启根节点有界可负担组合线 DFS 提议。
        use_sidecar: 是否向搜索器挂载包绑定的 TCGSYN01 协同侧车。
        permute_seed: 随机重排协同矩阵卡槽索引的确定性种子，真实侧车臂为 None。
    """

    name: str
    synergy_continuation: bool
    synergy_quota: int
    synergy_dfs_proposal: bool
    use_sidecar: bool
    permute_seed: int | None = None


def build_arms(synergy_quota: int, *, include_a3: bool = True) -> list[SearchArmSpec]:
    """构造统一超参下的三臂或四臂搜索对照清单

    Args:
        synergy_quota: 协同续招保护名额上限。
        include_a3: 是否追加独立的 A3_synergy_dfs 根节点提议臂。

    Returns:
        按固定顺序排列的对照臂配置列表。
    """
    arms = [
        SearchArmSpec(
            name="A0_baseline",
            synergy_continuation=False,
            synergy_quota=0,
            synergy_dfs_proposal=False,
            use_sidecar=False,
            permute_seed=None,
        ),
        SearchArmSpec(
            name="A1_synergy_fv",
            synergy_continuation=True,
            synergy_quota=synergy_quota,
            synergy_dfs_proposal=False,
            use_sidecar=True,
            permute_seed=None,
        ),
        SearchArmSpec(
            name="A2_synergy_perm",
            synergy_continuation=True,
            synergy_quota=synergy_quota,
            synergy_dfs_proposal=False,
            use_sidecar=True,
            permute_seed=PERMUTE_SEED,
        ),
    ]
    if include_a3:
        arms.append(
            SearchArmSpec(
                name="A3_synergy_dfs",
                synergy_continuation=True,
                synergy_quota=synergy_quota,
                synergy_dfs_proposal=True,
                use_sidecar=True,
                permute_seed=None,
            )
        )
    return arms


def make_search_options(
    arm: SearchArmSpec,
    *,
    sims_per_world: int,
    first_budget: int = 12,
    fast_pass: int = 10,
    stage_quota: int | None = None,
    deadline_ms: int = 180000,
) -> dict[str, Any]:
    """生成传给 Feat4MctsBatchSearch 的字典参数，四臂共享完全一致的基础预算

    Args:
        arm: 当前评估的对照臂规格。
        sims_per_world: 每个采样确定化世界的固定模拟次数。
        first_budget: 单节点首访覆盖预算上限。
        fast_pass: 响应窗口零推理条件 Pass 推进步数上限。
        stage_quota: 同回合多步主阶段沉降复核配额，None 时按半预算规则自动推导。
        deadline_ms: 纯 CPU 离线等模拟防挂超时毫秒数。

    Returns:
        可直接传入 Feat4MctsBatchSearch 的 options 字典。
    """
    spare = max(0, sims_per_world - min(first_budget, sims_per_world // 2))
    resolved_stage = min(sims_per_world // 2, spare) if stage_quota is None else stage_quota
    return {
        "sims_per_world": sims_per_world,
        "max_depth": 64,
        "quiescence_depth": 0,
        "deadline_ms": deadline_ms,
        "exploration": "first_visit",
        "first_budget": first_budget,
        "unified_fold": True,
        "skip_forced": True,
        "local_parameters": True,
        "pass_extension": False,
        "parallel_worlds": True,
        "fast_pass": fast_pass,
        "stage_quota": resolved_stage,
        "split_visits": False,
        "synergy_continuation": arm.synergy_continuation,
        "synergy_quota": arm.synergy_quota,
        "synergy_dfs_proposal": arm.synergy_dfs_proposal,
    }


def load_frozen_cpu_controller(
    ext: Any,
    lock: dict[str, Any],
    pack_path: Path,
    decks_dir: Path,
    weights_path: Path,
    *,
    ood_pack: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """在纯 CPU 设备上严格校验并加载冻结的 armB_15gpuh 模型

    Args:
        ext: 已加载的本地 _tcg_ai_bridge 扩展模块。
        lock: v7_stage0_lock.json 解析后的资产锁字典。
        pack_path: 目标卡包路径（V6 生产包或 Batch 10 OOD 包）。
        decks_dir: 用于初始化卡表特征的构筑目录。
        weights_path: 冻结的 armB_15gpuh.inference.safetensors 路径。
        ood_pack: 是否按 Batch 10 OOD 跨包模式对齐结构特征与卡号表。

    Returns:
        处于 eval 模式的纯 CPU V4Model 实例及核验元数据字典。

    Raises:
        RuntimeError: 若检测到 CUDA 仍可用或模型权重偏离预期 SHA-256。
    """
    if torch.cuda.is_available():
        raise RuntimeError("违反纯 CPU 红线：CUDA 设备未被屏蔽")
    actual_sha = compute_file_sha256(weights_path)
    if actual_sha != EXPECTED_ARMB_SHA256:
        raise RuntimeError(f"冻结模型 SHA-256 失配：{actual_sha} != {EXPECTED_ARMB_SHA256}")

    pack_key = "ood_pack" if ood_pack else "main_pack"
    expected_pack_sha = lock[pack_key]["sha256"]
    actual_pack_sha = compute_file_sha256(pack_path)
    if actual_pack_sha != expected_pack_sha:
        raise RuntimeError(f"{pack_key} SHA-256 失配：{actual_pack_sha} != {expected_pack_sha}")

    emb_path = ROOT / lock["embeddings"]["path"]
    emb_meta_path = ROOT / lock["embeddings_meta"]["path"]
    pool = ext.Feat4EnvPool(str(pack_path), str(decks_dir), 1, known_to_viewer=True)
    files = {
        pack_key: pack_path,
        "embeddings": emb_path,
        "embeddings_meta": emb_meta_path,
        "armB_15gpuh": weights_path,
    }
    record: dict[str, Any] = {
        "card_ids_sha256": lock["card_ids_sha256"],
        "card_table_sha256": lock[pack_key]["card_table_sha256"],
        "cards": lock["card_count"],
        "pack_sha256": actual_pack_sha,
        "weights_sha256": actual_sha,
    }
    table = common._table(pool, files, record)
    model = common._controller(
        "armB_15gpuh",
        pool,
        files,
        table,
        torch.device("cpu"),
        record,
        cross_pack=ood_pack,
    )
    assert next(model.parameters()).device.type == "cpu"
    return model, record


@torch.inference_mode()
def run_cpu_mcts_batch(
    ext: Any,
    model: Any,
    pool: Any,
    slots: list[int],
    opts: dict[str, Any],
    *,
    num_worlds: int,
    seed: int,
    sidecar_path: Path | None = None,
    permute_seed: int | None = None,
) -> tuple[Any, list[dict[str, Any]], float, int, int]:
    """在纯 CPU 上执行一次单根或多根 MCTS 波次循环并返回计时与诊断对象

    Args:
        ext: 原生桥扩展模块。
        model: 纯 CPU 冻结 V4Model。
        pool: 已推进至目标根局面的 Feat4EnvPool。
        slots: 待搜索的活动槽位列表。
        opts: V4SearchBudget 配置字典。
        num_worlds: 每槽采样世界数。
        seed: 搜索基础随机种子。
        sidecar_path: 可选的协同侧车文件路径。
        permute_seed: 可选的协同卡槽随机重排种子。

    Returns:
        (搜索器实例, finish 结果字典列表, 耗时毫秒, 累计评估叶行数, 波次数)。
    """
    kwargs: dict[str, Any] = {
        "num_worlds": num_worlds,
        "seed": seed,
        "options": opts,
    }
    if sidecar_path is not None:
        kwargs["synergy_sidecar"] = str(sidecar_path)
    if permute_seed is not None:
        kwargs["synergy_permute_seed"] = permute_seed

    t0 = time.perf_counter()
    search = ext.Feat4MctsBatchSearch(pool, slots, **kwargs)
    eval_rows = 0
    waves = 0
    while not search.is_done():
        wave = search.observe_leaves()
        rows = wave["rows"]
        if not rows and search.is_done():
            break
        eval_rows += len(rows)
        waves += 1
        replies = evaluate_mcts_wave(model, search, wave)
        search.apply_leaf_evaluations(replies)
    results = search.finish()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return search, results, wall_ms, eval_rows, waves


# ============================================================================
# Suite 1 · 剑圣 req 7 第二招（Charm）首访评测
# ============================================================================


def _build_variant_pool(ext: Any, pack_path: Path, base_decks_dir: Path, variant: str, count: int, fold: bool) -> Any:
    if variant == "base":
        return ext.Feat4EnvPool(
            str(pack_path),
            str(base_decks_dir),
            count,
            known_to_viewer=True,
            fold_equivalent_runes=fold,
            skip_forced=fold,
        )
    with tempfile.TemporaryDirectory(prefix=f"v7-1a2-yi-{variant}-") as tmp:
        tmp_dir = Path(tmp)
        for src in sorted(base_decks_dir.glob("*.json")):
            raw = src.read_text(encoding="utf-8")
            if src.name == "manila-riven.json":
                raw = raw.replace(f"riftbound:{variant}", f"riftbound:{WASTE_FIELD}")
            (tmp_dir / src.name).write_text(raw, encoding="utf-8")
        return ext.Feat4EnvPool(
            str(pack_path),
            str(tmp_dir),
            count,
            known_to_viewer=True,
            fold_equivalent_runes=fold,
            skip_forced=fold,
        )


def evaluate_suite1_yi_req7(
    ext: Any,
    model: Any,
    pack_path: Path,
    decks_dir: Path,
    relay_cases_path: Path,
    sidecar_path: Path,
    arms: list[SearchArmSpec],
    *,
    num_worlds: int,
    sims_per_world: int,
    synergy_quota: int,
    limit_cases: int = 0,
) -> dict[str, Any]:
    """执行 Suite 1 剑圣 req 7 全部 58 例（33 普通场 + 25 禁忌荒原）四臂对照评测

    Args:
        ext: 原生桥扩展模块。
        model: 纯 CPU 冻结 armB_15gpuh 模型。
        pack_path: V6 生产冻结卡包路径。
        decks_dir: 36 套赛事构筑目录。
        relay_cases_path: V5 冻结 relay_cases.json 路径。
        sidecar_path: V6 生产包协同侧车路径。
        arms: 待运行的对照臂列表。
        num_worlds: 每根采样世界数。
        sims_per_world: 每世界模拟数。
        synergy_quota: 协同保护名额。
        limit_cases: 冒烟调试截断例数，0 表示跑满全部 58 例。

    Returns:
        包含历史 V5 基线、逐臂汇总、普通/荒原分组对比、关态逐位核验与逐例明细的字典。
    """
    cases = json.loads(relay_cases_path.read_text(encoding="utf-8"))
    if limit_cases > 0:
        cases = cases[:limit_cases]

    batches = list(v5p0s.partitions(cases)) if limit_cases == 0 else [cases]
    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm.name: [] for arm in arms}
    bit_exact_checks = 0

    for arm in arms:
        opts = make_search_options(arm, sims_per_world=sims_per_world)
        sc = sidecar_path if arm.use_sidecar else None
        for batch_idx, chunk in enumerate(batches):
            # 单根逐槽计时，保证每例 ms_per_root 精确且与批宽解耦，同时保持 search_seed=100+i 与 v5_p0_search 一致。
            for slot_offset, case in enumerate(chunk):
                pool = _build_variant_pool(
                    ext,
                    pack_path,
                    decks_dir,
                    case["variant"],
                    1,
                    opts["unified_fold"],
                )
                v5p0s.prepare(pool, [case], req=7)
                root_seed = SEARCH_SEED_BASE + slot_offset
                search, results, wall_ms, eval_rows, waves = run_cpu_mcts_batch(
                    ext,
                    model,
                    pool,
                    [0],
                    opts,
                    num_worlds=num_worlds,
                    seed=root_seed,
                    sidecar_path=sc,
                    permute_seed=arm.permute_seed,
                )
                res = results[0]
                if not res["reached_target_sims"]:
                    raise RuntimeError(f"Suite 1 未达到目标模拟数：{arm.name} seed={case['seed']}")
                trees = dict(search.diagnostic_tree())
                # 关态逐位一致核验：对首个分批前 4 例额外核验挂载真实 sidecar 但关闭开关时逐位完全一致。
                if arm.name == "A0_baseline" and batch_idx == 0 and slot_offset < 4:
                    pool_chk = _build_variant_pool(
                        ext,
                        pack_path,
                        decks_dir,
                        case["variant"],
                        1,
                        opts["unified_fold"],
                    )
                    v5p0s.prepare(pool_chk, [case], req=7)
                    s_chk, r_chk_list, _, _, _ = run_cpu_mcts_batch(
                        ext,
                        model,
                        pool_chk,
                        [0],
                        opts,
                        num_worlds=num_worlds,
                        seed=root_seed,
                        sidecar_path=sidecar_path,
                        permute_seed=None,
                    )
                    r_chk = r_chk_list[0]
                    assert res["best_action"] == r_chk["best_action"]
                    assert res["per_world_visits"] == r_chk["per_world_visits"]
                    assert res["per_world_q"] == r_chk["per_world_q"]
                    np.testing.assert_array_equal(res["log_pi"], r_chk["log_pi"])
                    np.testing.assert_array_equal(res["improved_policy"], r_chk["improved_policy"])
                    assert trees == dict(s_chk.diagnostic_tree())
                    bit_exact_checks += 1

                row = v5p0s.audit(case, 7, trees[0], res)
                row.update(
                    arm=arm.name,
                    search_seed=root_seed,
                    worlds=num_worlds,
                    sims_per_world=sims_per_world,
                    completed_sims=int(res["completed_sims"]),
                    evaluations=eval_rows,
                    waves=waves,
                    wall_ms=round(wall_ms, 3),
                    **v5p0s.counted_tree(trees[0]),
                )
                per_arm_rows[arm.name].append(row)

        done_rows = per_arm_rows[arm.name]
        print(
            f"[Suite 1] {arm.name}: n={len(done_rows)} req7_vis={sum(r['visited'] for r in done_rows)} "
            f"claimed={sum(r['claimed'] for r in done_rows)} charm_in={sum(r['charm_in'] for r in done_rows)} "
            f"charm_vis={sum(r['charm_visited'] for r in done_rows)} "
            f"resolved={sum(r['resolved'] for r in done_rows)} chosen={sum(r['chosen'] for r in done_rows)} "
            f"median_ms={median(r['wall_ms'] for r in done_rows):.1f}",
            flush=True,
        )

    def summarize_yi(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        normal = [r for r in rows if r["field"] != WASTE_FIELD]
        waste = [r for r in rows if r["field"] == WASTE_FIELD]
        charm_firsts = [r["charm_first"] for r in rows if r["charm_first"] is not None]
        wall_list = [r["wall_ms"] for r in rows]
        return {
            "count": n,
            "normal_count": len(normal),
            "waste_count": len(waste),
            "req7_in_tree": sum(bool(r["in_tree"]) for r in rows),
            "req7_visited": sum(bool(r["visited"]) for r in rows),
            "claimed_main_req13": sum(bool(r["claimed"]) for r in rows),
            "charm_in": sum(bool(r["charm_in"]) for r in rows),
            "charm_visited": sum(bool(r["charm_visited"]) for r in rows),
            "charm_visited_rate": sum(bool(r["charm_visited"]) for r in rows) / max(n, 1),
            "charm_visited_normal": sum(bool(r["charm_visited"]) for r in normal),
            "charm_visited_waste": sum(bool(r["charm_visited"]) for r in waste),
            "charm_first_median": float(median(charm_firsts)) if charm_firsts else None,
            "destination_reached": sum(bool(r["destination"]) for r in rows),
            "combat_reached": sum(bool(r["combat"]) for r in rows),
            "resolved": sum(bool(r["resolved"]) for r in rows),
            "resolved_rate": sum(bool(r["resolved"]) for r in rows) / max(n, 1),
            "resolved_normal": sum(bool(r["resolved"]) for r in normal),
            "resolved_waste": sum(bool(r["resolved"]) for r in waste),
            "chosen_hit": sum(bool(r["chosen"]) for r in rows),
            "chosen_hit_rate": sum(bool(r["chosen"]) for r in rows) / max(n, 1),
            "chosen_hit_normal": sum(bool(r["chosen"]) for r in normal),
            "chosen_hit_waste": sum(bool(r["chosen"]) for r in waste),
            "mean_ms": float(np.mean(wall_list)) if wall_list else 0.0,
            "median_ms": float(median(wall_list)) if wall_list else 0.0,
            "p95_ms": float(np.percentile(wall_list, 95)) if wall_list else 0.0,
        }

    summary_by_arm = {arm.name: summarize_yi(per_arm_rows[arm.name]) for arm in arms}
    a0_actions = [r["best"] for r in per_arm_rows["A0_baseline"]]
    for arm in arms:
        cur_actions = [r["best"] for r in per_arm_rows[arm.name]]
        agree = sum(x == y for x, y in zip(a0_actions, cur_actions, strict=True))
        summary_by_arm[arm.name]["action_agreement_with_a0"] = agree / max(len(a0_actions), 1)

    return {
        "suite": "e4_suite1_yi_req7",
        "dataset_path": str(relay_cases_path),
        "dataset_sha256": compute_file_sha256(relay_cases_path),
        "sidecar_path": str(sidecar_path),
        "sidecar_sha256": compute_file_sha256(sidecar_path),
        "budget": {
            "num_worlds": num_worlds,
            "sims_per_world": sims_per_world,
            "total_sims_per_root": num_worlds * sims_per_world,
            "synergy_quota": synergy_quota,
            "permute_seed": PERMUTE_SEED,
        },
        "historical_v5_p0_baseline": {
            "model": "stage2_v45_relay_u12k/rnad_u002000 (u14000)",
            "D1+_4x32": {"claimed_main_req13": 0, "charm_in": 0, "charm_visited": 0, "resolved": 0, "chosen_hit": 0},
            "D2+_P6_4x32": {
                "claimed_main_req13": 58,
                "charm_in": 58,
                "charm_visited": 0,
                "resolved": 0,
                "chosen_hit": 0,
            },
        },
        "off_mode_bit_exact_spot_checks": bit_exact_checks,
        "summary": summary_by_arm,
        "rows_by_arm": per_arm_rows,
    }


# ============================================================================
# Suite 2 · V5 6 道 3–4 步组合技夹具评测
# ============================================================================


def evaluate_suite2_v5_fixtures(
    ext: Any,
    model: Any,
    pack_path: Path,
    decks_dir: Path,
    fixtures_path: Path,
    sidecar_path: Path,
    arms: list[SearchArmSpec],
    *,
    num_worlds: int,
    sims_per_world: int,
    synergy_quota: int,
) -> dict[str, Any]:
    """执行 Suite 2 V5 6 道 3–4 步组合技夹具（burst/clear/dance/bloom/crew/brawl）四臂对照评测

    Args:
        ext: 原生桥扩展模块。
        model: 纯 CPU 冻结 armB_15gpuh 模型。
        pack_path: V6 生产冻结卡包路径。
        decks_dir: 36 套赛事构筑目录。
        fixtures_path: V5 冻结 fixtures.json 路径。
        sidecar_path: V6 生产包协同侧车路径。
        arms: 待运行的对照臂列表。
        num_worlds: 每根采样世界数。
        sims_per_world: 每世界模拟数。
        synergy_quota: 协同保护名额。

    Returns:
        包含历史 V5 基线、逐臂汇总与逐题审计明细的字典。
    """
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm.name: [] for arm in arms}
    bit_exact_checks = 0

    for arm in arms:
        opts = make_search_options(arm, sims_per_world=sims_per_world)
        sc = sidecar_path if arm.use_sidecar else None
        for fx_idx, fixture in enumerate(fixtures):
            pool = ext.Feat4EnvPool(
                str(pack_path),
                str(decks_dir),
                1,
                known_to_viewer=True,
                fold_equivalent_runes=opts["unified_fold"],
                skip_forced=opts["skip_forced"],
            )
            v5p0s.prepare(
                pool,
                [
                    {
                        "first": fixture["first_seat"],
                        "setup": [*map(pool.deck_ids.index, fixture["decks"]), fixture["seed"]],
                        "history": fixture["history"],
                    }
                ],
            )
            obs = pool.observe()
            seq = pool.legal_sequences(0, 4096)
            paths = [p.tolist() for p in split_paths(seq)]
            names = action_names(obs, seq, pool.card_ids)
            assert seq["exhaustive"] and all(p in paths for p in fixture["first_moves"])
            assert not v5f.is_solved(fixture, obs)

            search, results, wall_ms, eval_rows, waves = run_cpu_mcts_batch(
                ext,
                model,
                pool,
                [0],
                opts,
                num_worlds=num_worlds,
                seed=SEARCH_SEED_BASE,
                sidecar_path=sc,
                permute_seed=arm.permute_seed,
            )
            res = results[0]
            if not res["reached_target_sims"]:
                raise RuntimeError(f"Suite 2 未达到目标模拟数：{arm.name} id={fixture['id']}")

            if arm.name == "A0_baseline" and fx_idx < 2:
                pool_chk = ext.Feat4EnvPool(
                    str(pack_path),
                    str(decks_dir),
                    1,
                    known_to_viewer=True,
                    fold_equivalent_runes=opts["unified_fold"],
                    skip_forced=opts["skip_forced"],
                )
                v5p0s.prepare(
                    pool_chk,
                    [
                        {
                            "first": fixture["first_seat"],
                            "setup": [*map(pool_chk.deck_ids.index, fixture["decks"]), fixture["seed"]],
                            "history": fixture["history"],
                        }
                    ],
                )
                s_chk, r_chk_list, _, _, _ = run_cpu_mcts_batch(
                    ext,
                    model,
                    pool_chk,
                    [0],
                    opts,
                    num_worlds=num_worlds,
                    seed=SEARCH_SEED_BASE,
                    sidecar_path=sidecar_path,
                    permute_seed=None,
                )
                r_chk = r_chk_list[0]
                assert res["best_action"] == r_chk["best_action"]
                assert res["per_world_visits"] == r_chk["per_world_visits"]
                assert res["per_world_q"] == r_chk["per_world_q"]
                assert dict(search.diagnostic_tree()) == dict(s_chk.diagnostic_tree())
                bit_exact_checks += 1

            best = v5fe._wire(res["best_action"])
            aud = v5fe._audit(search, fixture, best)
            first_hit = best in fixture["first_moves"]
            row = {
                "id": fixture["id"],
                "steps": fixture["steps"],
                "arm": arm.name,
                "best_name": None if best is None else names[paths.index(best)],
                "best_wire": best,
                "accepted_first_moves": [names[paths.index(p)] for p in fixture["first_moves"]],
                "first_hit": first_hit,
                "worlds": num_worlds,
                "sims_per_world": sims_per_world,
                "completed_sims": int(res["completed_sims"]),
                "evaluations": eval_rows,
                "waves": waves,
                "wall_ms": round(wall_ms, 3),
                **aud,
            }
            per_arm_rows[arm.name].append(row)

        done_rows = per_arm_rows[arm.name]
        solved_ids = [r["id"] for r in done_rows if r["solved_any"]]
        print(
            f"[Suite 2] {arm.name}: solved_any={len(solved_ids)}/{len(done_rows)} ({solved_ids}) "
            f"solved_worlds_sum={sum(r['solved_worlds'] for r in done_rows)} "
            f"chosen_branch={sum(r['solved_chosen_branch'] for r in done_rows)} "
            f"first_hit={sum(r['first_hit'] for r in done_rows)} "
            f"median_ms={median(r['wall_ms'] for r in done_rows):.1f}",
            flush=True,
        )

    def summarize_fixtures(rows: list[dict[str, Any]]) -> dict[str, Any]:
        wall_list = [r["wall_ms"] for r in rows]
        return {
            "count": len(rows),
            "first_visited_worlds_total": sum(int(r["first_visited_worlds"]) for r in rows),
            "first_hit_count": sum(bool(r["first_hit"]) for r in rows),
            "max_active_settled_peak": max((int(r["max_active_settled"]) for r in rows), default=0),
            "max_active_settled_by_id": {r["id"]: int(r["max_active_settled"]) for r in rows},
            "solved_any_count": sum(bool(r["solved_any"]) for r in rows),
            "solved_any_ids": [r["id"] for r in rows if r["solved_any"]],
            "solved_worlds_total": sum(int(r["solved_worlds"]) for r in rows),
            "solved_worlds_by_id": {r["id"]: int(r["solved_worlds"]) for r in rows},
            "solved_exact_steps_count": sum(bool(r["solved_exact_steps"]) for r in rows),
            "solved_within_steps_count": sum(bool(r["solved_within_steps"]) for r in rows),
            "solved_chosen_branch_count": sum(bool(r["solved_chosen_branch"]) for r in rows),
            "mean_ms": float(np.mean(wall_list)) if wall_list else 0.0,
            "median_ms": float(median(wall_list)) if wall_list else 0.0,
            "p95_ms": float(np.percentile(wall_list, 95)) if wall_list else 0.0,
        }

    summary_by_arm = {arm.name: summarize_fixtures(per_arm_rows[arm.name]) for arm in arms}
    a0_actions = [r["best_wire"] for r in per_arm_rows["A0_baseline"]]
    for arm in arms:
        cur_actions = [r["best_wire"] for r in per_arm_rows[arm.name]]
        agree = sum(x == y for x, y in zip(a0_actions, cur_actions, strict=True))
        summary_by_arm[arm.name]["action_agreement_with_a0"] = agree / max(len(a0_actions), 1)

    return {
        "suite": "e4_suite2_v5_fixtures",
        "dataset_path": str(fixtures_path),
        "dataset_sha256": compute_file_sha256(fixtures_path),
        "sidecar_path": str(sidecar_path),
        "sidecar_sha256": compute_file_sha256(sidecar_path),
        "budget": {
            "num_worlds": num_worlds,
            "sims_per_world": sims_per_world,
            "total_sims_per_root": num_worlds * sims_per_world,
            "synergy_quota": synergy_quota,
            "permute_seed": PERMUTE_SEED,
        },
        "historical_v5_baseline": {
            "P0_D2+_16x64": {"solved_any_count": 0, "solved_chosen_branch_count": 0, "first_hit_count": 2},
        },
        "off_mode_bit_exact_spot_checks": bit_exact_checks,
        "summary": summary_by_arm,
        "rows_by_arm": per_arm_rows,
    }


# ============================================================================
# Suite 3 · 阶段 1A.1 自动挖题（赛事分层回归集 & OOD 一次性留出集）
# ============================================================================


def sample_stratified_tournament_problems(
    problems: list[dict[str, Any]],
    *,
    target_total: int = TOURNAMENT_SAMPLE_SIZE,
    seed: int = TOURNAMENT_SAMPLE_SEED,
) -> list[dict[str, Any]]:
    """按边长 3/4/5 分层确定性抽取赛事组合挖题，100% 保留全部 >= 4 跳稀缺长链题

    Args:
        problems: auto_mined_combos_tournament.json 中的原始问题列表。
        target_total: 目标总抽样题数（位于 64–128 区间）。
        seed: 固定确定性随机种子。

    Returns:
        按原 problem_id 字典序排列的分层抽样子集。
    """
    if target_total >= len(problems):
        return sorted(problems, key=lambda p: p["problem_id"])
    by_len: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for prob in sorted(problems, key=lambda p: p["problem_id"]):
        by_len[int(prob["chain_edge_count"])].append(prob)

    selected: list[dict[str, Any]] = []
    for edge_len in sorted(by_len.keys(), reverse=True):
        if edge_len >= 4:
            selected.extend(by_len[edge_len])
    rng = random.Random(seed)
    if len(selected) > target_total:
        selected = rng.sample(selected, target_total)
        return sorted(selected, key=lambda p: p["problem_id"])
    remaining_quota = max(0, target_total - len(selected))
    pool_3 = by_len.get(3, [])
    if remaining_quota < len(pool_3):
        selected.extend(rng.sample(pool_3, remaining_quota))
    else:
        selected.extend(pool_3)
    return sorted(selected, key=lambda p: p["problem_id"])


def _encode_bridge_action(pool: Any, slot: int, action_obj: dict[str, Any]) -> Any:
    if len(action_obj) != 1:
        raise ValueError(f"非法 BridgeAction JSON 对象：{action_obj}")
    key, val = next(iter(action_obj.items()))
    kind = key.lower()
    if kind in ("option", "amount"):
        return pool.encode(slot, kind, [int(val)])
    if kind in ("set", "ordered"):
        return pool.encode(slot, kind, [int(x) for x in val])
    if kind == "allocate":
        flat: list[int] = []
        for idx, amt in val:
            flat.extend([int(idx), int(amt)])
        return pool.encode(slot, "allocate", flat)
    raise ValueError(f"未知 BridgeAction 变体：{key}")


def _replay_mined_problem_to_target(pool: Any, deck_index: dict[str, int], problem: dict[str, Any]) -> dict[str, Any]:
    d0 = deck_index[problem["deck_0_id"]]
    d1 = deck_index[problem["deck_1_id"]]
    # 回放期关闭符文折叠投影以确保原生候选下标 1:1 精确对齐，到达目标帧后再开启统一折叠。
    pool.diagnostic_rune_projection(False)
    pool.reset([(d0, d1, int(problem["seed"]))], first_seat=None)
    for step_idx, mull_indices in enumerate(problem["mulligan_actions"]):
        wire = pool.encode(0, "set", [int(x) for x in mull_indices])
        if pool.step([(0, wire)]) != [None]:
            raise RuntimeError(f"{problem['problem_id']} 换牌阶段第 {step_idx} 步异常结束")
    for act_idx, bridge_act in enumerate(problem["replay_actions_to_start"]):
        wire = _encode_bridge_action(pool, 0, bridge_act)
        if pool.step([(0, wire)]) != [None]:
            raise RuntimeError(f"{problem['problem_id']} 回放前缀第 {act_idx} 步提前终局")

    obs = pool.observe()
    tf = problem["target_frame"]
    actual_actor = int(obs["frames"][0, 0])
    actual_req = int(obs["frames"][0, 1])
    actual_turn = int(obs["global"][0, 0])
    if actual_actor != int(tf["actor_seat"]) or actual_req != int(tf["request_id"]) or actual_turn != int(tf["turn"]):
        raise RuntimeError(
            f"{problem['problem_id']} 目标帧失配：actual=(turn={actual_turn}, actor={actual_actor}, req={actual_req}) "
            f"!= expected={tf}"
        )
    pool.diagnostic_rune_projection(True)
    return pool.observe()


def _board_snapshot_from_obs(obs: dict[str, Any]) -> dict[str, int]:
    """从单帧 feat4 公开观察提取与 ComboTurnSwing 对齐的盘面快照"""
    hdr = obs["token_header"]
    dyn = obs["entity_dyn"]
    n = len(hdr)
    rel = obs["rel_bitmask_u16"].reshape(n, n) if n > 0 else np.zeros((0, 0), dtype=np.uint16)

    points_own = int(obs["global_player"][0, 1])
    points_opp = int(obs["global_player"][1, 1])
    bf_mask = hdr[:, 0] == 4
    held_own = int(np.sum(bf_mask & (dyn[:, 16] == 1)))
    held_opp = int(np.sum(bf_mask & (dyn[:, 16] == 0)))

    field_zones = np.flatnonzero((hdr[:, 0] == 3) | (hdr[:, 0] == 4))
    friendly_might = 0
    enemy_units = 0
    if len(field_zones) > 0:
        in_field = (rel[:, field_zones] & 1).any(axis=1)
        is_card = hdr[:, 0] == 10
        # EntityRole::Unit == 0, EntityRole::Champion == 4（在场英雄单位）；
        # dyn[:, 9] == is_resource_card，dyn[:, 13] == is_face_down_hidden。
        is_unit = is_card & np.isin(hdr[:, 1], [0, 4]) & (dyn[:, 9] == 0) & (dyn[:, 13] == 0) & in_field
        own_units = is_unit & (dyn[:, 8] == 1)
        opp_units = is_unit & (dyn[:, 8] == 0)
        friendly_might = int(np.maximum(dyn[own_units, 0], 0).sum())
        enemy_units = int(np.sum(opp_units))

    # 收集当前公开在场 + 坟墓可见卡牌定义集合，用于识别树内新触发/进场/解场的因果跳卡牌。
    visible_defs = set(int(d) for d in hdr[(hdr[:, 4] >= 0) & (dyn[:, 13] == 0), 4].tolist())
    board_or_grave_zones = np.flatnonzero(np.isin(hdr[:, 0], [3, 4, 8]))
    active_zone_defs: set[int] = set()
    for b_idx in np.flatnonzero(bf_mask):
        if hdr[b_idx, 4] >= 0:
            active_zone_defs.add(int(hdr[b_idx, 4]))
    if len(board_or_grave_zones) > 0:
        in_bg = (rel[:, board_or_grave_zones] & 1).any(axis=1)
        for c_idx in np.flatnonzero((hdr[:, 0] == 10) & in_bg & (hdr[:, 4] >= 0) & (dyn[:, 13] == 0)):
            active_zone_defs.add(int(hdr[c_idx, 4]))

    return {
        "points_own": points_own,
        "points_opp": points_opp,
        "net_sites": held_own - held_opp,
        "friendly_might": friendly_might,
        "enemy_units": enemy_units,
        "visible_defs": visible_defs,
        "active_zone_defs": active_zone_defs,
    }


def _matches_target_swing(
    ref_swing: dict[str, Any],
    *,
    won: bool,
    d_points: int,
    d_net_sites: int,
    d_might: int,
    d_enemy_units: int,
) -> tuple[bool, bool]:
    """判定同回合沉降局面是否达成通用显著跃迁以及原题参考主跃迁"""
    meaningful = won or d_points >= 1 or d_net_sites >= 1 or d_enemy_units <= -1 or d_might >= 4
    if won:
        return True, True
    if ref_swing.get("won_on_turn"):
        return meaningful, False
    if int(ref_swing.get("points_delta", 0)) >= 1:
        matched = d_points >= int(ref_swing["points_delta"])
    elif int(ref_swing.get("net_held_sites_delta", 0)) >= 1:
        matched = d_net_sites >= int(ref_swing["net_held_sites_delta"])
    elif int(ref_swing.get("enemy_units_delta", 0)) <= -1:
        matched = d_enemy_units <= int(ref_swing["enemy_units_delta"])
    elif int(ref_swing.get("friendly_might_delta", 0)) >= 4:
        matched = d_might >= int(ref_swing["friendly_might_delta"])
    else:
        matched = meaningful
    return meaningful, matched


def _audit_mined_combo_search(
    search: Any,
    problem: dict[str, Any],
    root_obs: dict[str, Any],
    card_ids: list[str],
    best_wire: list[list[int]] | None,
) -> dict[str, Any]:
    """事后审计自动挖题搜索树的同回合目标组合链续招第 2/3 跳首访与盘面显著跃迁达成率"""
    nodes = dict(search.diagnostic_tree())[0]
    actor = int(problem["target_frame"]["actor_seat"])
    target_turn = int(problem["target_frame"]["turn"])
    root_snap = _board_snapshot_from_obs(root_obs)

    card_to_def = {cid: i for i, cid in enumerate(card_ids)}
    chain_defs = {card_to_def[c] for c in problem["chain_cards"] if c in card_to_def}
    hops = problem["causal_hops"]
    hop2_defs = (
        {card_to_def[c] for c in (hops[1]["cause_card"], hops[1]["target_card"]) if c in card_to_def}
        if len(hops) >= 2
        else set()
    )
    hop3_defs = (
        {card_to_def[c] for c in (hops[2]["cause_card"], hops[2]["target_card"]) if c in card_to_def}
        if len(hops) >= 3
        else set()
    )

    # 第一遍扫描诊断树：记录所有根席非终局节点以便一次批量调用 diagnostic_positions 解析指针对应的公开卡定义。
    actor_nodes_by_world: dict[int, list[int]] = defaultdict(list)
    for w, i, seat, _, _, _ in nodes:
        if seat == actor:
            actor_nodes_by_world[w].append(i)

    node_obs_map: dict[tuple[int, int], dict[str, Any]] = {}
    for w, nids in actor_nodes_by_world.items():
        if not nids:
            continue
        batch_obs = search.diagnostic_positions(0, w, nids)
        for idx_in_batch, nid in enumerate(nids):
            node_obs_map[w, nid] = v5fe._slice(batch_obs, idx_in_batch)

    # 第二遍同回合有向树遍历：追踪每条已访问路径的动作步数、命中目标链卡数、第 2/3 跳触及与沉降盘面跃迁。
    # 状态元组：(active_steps, chain_hit_steps, touched_chain_defs_frozenset, root_head_wire)
    states: dict[tuple[int, int], tuple[int, int, frozenset[int], list[list[int]] | None]] = {}
    step2_chain_worlds: set[int] = set()
    step3_chain_worlds: set[int] = set()
    hop2_card_worlds: set[int] = set()
    hop3_card_worlds: set[int] = set()
    meaningful_worlds: set[int] = set()
    matched_worlds: set[int] = set()
    matched_chosen = False
    meaningful_chosen = False
    max_active_settled = 0

    for w, i, seat, actions, used, _ in nodes:
        if i == 0:
            states[w, 0] = (0, 0, frozenset(), None)
        if (w, i) not in states:
            continue
        act_steps, chain_steps, touched_defs, head = states[w, i]
        cur_obs = node_obs_map.get((w, i))
        if cur_obs is not None and int(cur_obs["global"][0, 0]) != target_turn:
            continue

        is_main = seat == actor and any(p[0][1] == END_TURN_VERB for p in actions)
        if is_main and act_steps > 0 and cur_obs is not None:
            max_active_settled = max(max_active_settled, act_steps)
            snap = _board_snapshot_from_obs(cur_obs)
            new_bg_defs = snap["active_zone_defs"] - root_snap["active_zone_defs"]
            all_touched = set(touched_defs) | (new_bg_defs & chain_defs)
            if len(all_touched) >= 2 and (all_touched & hop2_defs):
                hop2_card_worlds.add(w)
            if len(all_touched) >= 3 and (all_touched & hop3_defs):
                hop3_card_worlds.add(w)

            meaningful, matched = _matches_target_swing(
                problem["swing"],
                won=False,
                d_points=snap["points_own"] - root_snap["points_own"],
                d_net_sites=snap["net_sites"] - root_snap["net_sites"],
                d_might=snap["friendly_might"] - root_snap["friendly_might"],
                d_enemy_units=snap["enemy_units"] - root_snap["enemy_units"],
            )
            if meaningful:
                meaningful_worlds.add(w)
                if head == best_wire:
                    meaningful_chosen = True
            if matched:
                matched_worlds.add(w)
                if head == best_wire:
                    matched_chosen = True

        hdr = cur_obs["token_header"] if cur_obs is not None else None
        dyn = cur_obs["entity_dyn"] if cur_obs is not None else None

        for j, child, _, visits in used:
            if not visits:
                continue
            move = v5fe._wire(actions[j])
            verb = move[0][1]
            if verb == END_TURN_VERB:
                continue
            is_active = int(is_main and len(actions) > 1 and verb in v5p0s.ACTIVE)
            next_act = act_steps + is_active
            next_head = head if head is not None else (move if i == 0 else None)

            action_defs: set[int] = set()
            if seat == actor and verb not in (PASS_VERB, END_TURN_VERB) and hdr is not None and dyn is not None:
                for sym in move:
                    if sym[0] == 1 and 0 <= sym[1] < len(hdr):
                        def_id = int(hdr[sym[1], 4])
                        if def_id >= 0 and int(dyn[sym[1], 13]) == 0:
                            action_defs.add(def_id)

            hit_chain_on_step = int(bool(action_defs & chain_defs) and (is_active == 1 or seat == actor))
            next_chain_steps = chain_steps + (1 if (is_active and (action_defs & chain_defs)) else 0)
            next_touched = frozenset(set(touched_defs) | (action_defs & chain_defs))

            if next_act >= 2 and (next_chain_steps >= 2 or (len(next_touched) >= 2 and hit_chain_on_step)):
                step2_chain_worlds.add(w)
            if next_act >= 3 and (next_chain_steps >= 3 or (len(next_touched) >= 3 and hit_chain_on_step)):
                step3_chain_worlds.add(w)
            if len(next_touched) >= 2 and (next_touched & hop2_defs):
                hop2_card_worlds.add(w)
            if len(next_touched) >= 3 and (next_touched & hop3_defs):
                hop3_card_worlds.add(w)

            if child < 0:
                winner_seat = -child - 1
                max_active_settled = max(max_active_settled, next_act)
                if winner_seat == actor:
                    meaningful_worlds.add(w)
                    matched_worlds.add(w)
                    if next_head == best_wire:
                        meaningful_chosen = True
                        matched_chosen = True
                continue
            states[w, child] = (next_act, next_chain_steps, next_touched, next_head)

    return {
        "max_active_settled": max_active_settled,
        "chain_step2_visited": bool(step2_chain_worlds),
        "chain_step2_worlds": len(step2_chain_worlds),
        "chain_step3_visited": bool(step3_chain_worlds),
        "chain_step3_worlds": len(step3_chain_worlds),
        "hop2_card_visited": bool(hop2_card_worlds),
        "hop2_card_worlds": len(hop2_card_worlds),
        "hop3_card_visited": bool(hop3_card_worlds),
        "hop3_card_worlds": len(hop3_card_worlds),
        "meaningful_swing_any": bool(meaningful_worlds),
        "meaningful_swing_worlds": len(meaningful_worlds),
        "meaningful_swing_chosen_branch": meaningful_chosen,
        "target_swing_matched_any": bool(matched_worlds),
        "target_swing_matched_worlds": len(matched_worlds),
        "target_swing_chosen_branch": matched_chosen,
    }


def _prepare_combined_decks_dir(tour_dir: Path, ood_dir: Path | None, dest_dir: Path) -> None:
    seen: set[str] = set()
    sources = sorted(tour_dir.rglob("*.json"))
    if ood_dir is not None and ood_dir.exists():
        sources.extend(sorted(ood_dir.rglob("*.json")))
    for idx, src in enumerate(sources):
        data = json.loads(src.read_text(encoding="utf-8"))
        did = data["deck_id"]
        if did in seen:
            continue
        seen.add(did)
        shutil.copyfile(src, dest_dir / f"{idx:03d}_{did}.json")


def evaluate_suite3_mined_combos(
    ext: Any,
    model: Any,
    pack_path: Path,
    tour_decks_dir: Path,
    ood_decks_dir: Path | None,
    dataset_path: Path,
    sidecar_path: Path,
    arms: list[SearchArmSpec],
    *,
    suite_name: str,
    is_ood_holdout: bool,
    num_worlds: int,
    sims_per_world: int,
    synergy_quota: int,
    sample_size: int = 0,
) -> dict[str, Any]:
    """执行 Suite 3 自动挖题回归集（赛事分层集或 OOD 一次性零样本留出集）四臂对照评测

    Args:
        ext: 原生桥扩展模块。
        model: 纯 CPU 冻结 armB_15gpuh 模型（OOD 时已按 card_ids_json 映射）。
        pack_path: 对应卡包路径（V6 生产包或 Batch 10 OOD 包）。
        tour_decks_dir: 36 套赛事构筑目录。
        ood_decks_dir: 94 套 OOD 构筑目录（仅 OOD 集需要）。
        dataset_path: auto_mined_combos_{tournament,ood}.json 路径。
        sidecar_path: 绑定该包的协同侧车路径。
        arms: 对照臂配置列表。
        suite_name: 套件标识名。
        is_ood_holdout: 是否为 OOD 零样本留出集。
        num_worlds: 每根采样世界数。
        sims_per_world: 每世界模拟次数。
        synergy_quota: 协同保护名额。
        sample_size: 赛事集分层抽样题数；OOD 留出集传 0 表示全量不抽样。

    Returns:
        包含分层分布、逐臂汇总与逐题审计明细的完整报告字典。
    """
    raw_ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    expected_sha = compute_file_sha256(pack_path)
    if raw_ds["pack_sha256"] != expected_sha:
        raise RuntimeError(f"{dataset_path} pack_sha256 失配：{raw_ds['pack_sha256']} != {expected_sha}")

    all_problems = raw_ds["problems"]
    if is_ood_holdout:
        problems = list(all_problems)
    else:
        problems = sample_stratified_tournament_problems(
            all_problems,
            target_total=sample_size if sample_size > 0 else TOURNAMENT_SAMPLE_SIZE,
            seed=TOURNAMENT_SAMPLE_SEED,
        )

    edge_dist = Counter(str(p["chain_edge_count"]) for p in problems)
    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm.name: [] for arm in arms}

    with tempfile.TemporaryDirectory(prefix=f"v7-1a2-{suite_name}-") as tmp:
        flat_decks = Path(tmp)
        _prepare_combined_decks_dir(tour_decks_dir, ood_decks_dir if is_ood_holdout else None, flat_decks)
        pool = ext.Feat4EnvPool(
            str(pack_path),
            str(flat_decks),
            1,
            known_to_viewer=True,
            fold_equivalent_runes=True,
            skip_forced=True,
            payment_version=0,
        )
        deck_index = {did: idx for idx, did in enumerate(pool.deck_ids)}
        card_ids = list(pool.card_ids)

        for arm in arms:
            opts = make_search_options(arm, sims_per_world=sims_per_world)
            sc = sidecar_path if arm.use_sidecar else None
            for prob_idx, prob in enumerate(problems):
                root_obs = _replay_mined_problem_to_target(pool, deck_index, prob)
                root_obs["abi"] = FEAT4_ABI_VERSION
                seq = pool.legal_sequences(0, 4096)
                paths = [p.tolist() for p in split_paths(seq)]
                names = action_names(root_obs, seq, card_ids)

                search, results, wall_ms, eval_rows, waves = run_cpu_mcts_batch(
                    ext,
                    model,
                    pool,
                    [0],
                    opts,
                    num_worlds=num_worlds,
                    seed=SEARCH_SEED_BASE + prob_idx,
                    sidecar_path=sc,
                    permute_seed=arm.permute_seed,
                )
                res = results[0]
                if not res["reached_target_sims"] and not res["is_forced_single_action"]:
                    raise RuntimeError(f"{suite_name} 未达到目标模拟数：{arm.name} id={prob['problem_id']}")
                best = v5fe._wire(res["best_action"])
                best_name = names[paths.index(best)] if (best is not None and best in paths) else None
                aud = _audit_mined_combo_search(search, prob, root_obs, card_ids, best)
                row = {
                    "problem_id": prob["problem_id"],
                    "split": prob["split"],
                    "chain_edge_count": prob["chain_edge_count"],
                    "distinct_cards_in_chain": prob["distinct_cards_in_chain"],
                    "chain_cards": prob["chain_cards"],
                    "reference_swing": prob["swing"],
                    "arm": arm.name,
                    "best_wire": best,
                    "best_name": best_name,
                    "worlds": num_worlds,
                    "sims_per_world": sims_per_world,
                    "completed_sims": int(res["completed_sims"]),
                    "evaluations": eval_rows,
                    "waves": waves,
                    "wall_ms": round(wall_ms, 3),
                    **aud,
                }
                per_arm_rows[arm.name].append(row)

            done = per_arm_rows[arm.name]
            print(
                f"[{suite_name}] {arm.name}: n={len(done)} "
                f"step2={sum(r['chain_step2_visited'] for r in done)} "
                f"step3={sum(r['chain_step3_visited'] for r in done)} "
                f"hop2={sum(r['hop2_card_visited'] for r in done)} "
                f"hop3={sum(r['hop3_card_visited'] for r in done)} "
                f"meaningful_swing={sum(r['meaningful_swing_any'] for r in done)} "
                f"target_swing={sum(r['target_swing_matched_any'] for r in done)} "
                f"median_ms={median(r['wall_ms'] for r in done):.1f}",
                flush=True,
            )

    def summarize_mined(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(rows), 1)
        wall_list = [r["wall_ms"] for r in rows]
        by_edge: dict[str, dict[str, Any]] = {}
        for edge_k in sorted({int(r["chain_edge_count"]) for r in rows}):
            sub = [r for r in rows if int(r["chain_edge_count"]) == edge_k]
            sn = max(len(sub), 1)
            by_edge[str(edge_k)] = {
                "count": len(sub),
                "hop2_card_visited": sum(bool(r["hop2_card_visited"]) for r in sub),
                "hop2_card_visited_rate": sum(bool(r["hop2_card_visited"]) for r in sub) / sn,
                "hop3_card_visited": sum(bool(r["hop3_card_visited"]) for r in sub),
                "hop3_card_visited_rate": sum(bool(r["hop3_card_visited"]) for r in sub) / sn,
                "chain_step2_visited": sum(bool(r["chain_step2_visited"]) for r in sub),
                "chain_step3_visited": sum(bool(r["chain_step3_visited"]) for r in sub),
                "target_swing_matched_any": sum(bool(r["target_swing_matched_any"]) for r in sub),
                "target_swing_matched_rate": sum(bool(r["target_swing_matched_any"]) for r in sub) / sn,
            }
        return {
            "count": len(rows),
            "chain_step2_visited": sum(bool(r["chain_step2_visited"]) for r in rows),
            "chain_step2_visited_rate": sum(bool(r["chain_step2_visited"]) for r in rows) / n,
            "chain_step3_visited": sum(bool(r["chain_step3_visited"]) for r in rows),
            "chain_step3_visited_rate": sum(bool(r["chain_step3_visited"]) for r in rows) / n,
            "hop2_card_visited": sum(bool(r["hop2_card_visited"]) for r in rows),
            "hop2_card_visited_rate": sum(bool(r["hop2_card_visited"]) for r in rows) / n,
            "hop3_card_visited": sum(bool(r["hop3_card_visited"]) for r in rows),
            "hop3_card_visited_rate": sum(bool(r["hop3_card_visited"]) for r in rows) / n,
            "meaningful_swing_any": sum(bool(r["meaningful_swing_any"]) for r in rows),
            "meaningful_swing_rate": sum(bool(r["meaningful_swing_any"]) for r in rows) / n,
            "meaningful_swing_chosen_branch": sum(bool(r["meaningful_swing_chosen_branch"]) for r in rows),
            "target_swing_matched_any": sum(bool(r["target_swing_matched_any"]) for r in rows),
            "target_swing_matched_rate": sum(bool(r["target_swing_matched_any"]) for r in rows) / n,
            "target_swing_chosen_branch": sum(bool(r["target_swing_chosen_branch"]) for r in rows),
            "target_swing_chosen_rate": sum(bool(r["target_swing_chosen_branch"]) for r in rows) / n,
            "max_active_settled_mean": float(np.mean([r["max_active_settled"] for r in rows])) if rows else 0.0,
            "by_edge_length": by_edge,
            "mean_ms": float(np.mean(wall_list)) if wall_list else 0.0,
            "median_ms": float(median(wall_list)) if wall_list else 0.0,
            "p95_ms": float(np.percentile(wall_list, 95)) if wall_list else 0.0,
        }

    summary_by_arm = {arm.name: summarize_mined(per_arm_rows[arm.name]) for arm in arms}
    a0_actions = [r["best_wire"] for r in per_arm_rows["A0_baseline"]]
    for arm in arms:
        cur_actions = [r["best_wire"] for r in per_arm_rows[arm.name]]
        agree = sum(x == y for x, y in zip(a0_actions, cur_actions, strict=True))
        summary_by_arm[arm.name]["action_agreement_with_a0"] = agree / max(len(a0_actions), 1)

    return {
        "suite": suite_name,
        "is_ood_zero_shot_holdout": is_ood_holdout,
        "dataset_path": str(dataset_path),
        "dataset_sha256": compute_file_sha256(dataset_path),
        "pack_path": str(pack_path),
        "pack_sha256": expected_sha,
        "sidecar_path": str(sidecar_path),
        "sidecar_sha256": compute_file_sha256(sidecar_path),
        "sampled_problem_count": len(problems),
        "source_total_problems": len(all_problems),
        "sampled_edge_length_distribution": dict(sorted(edge_dist.items())),
        "budget": {
            "num_worlds": num_worlds,
            "sims_per_world": sims_per_world,
            "total_sims_per_root": num_worlds * sims_per_world,
            "synergy_quota": synergy_quota,
            "permute_seed": PERMUTE_SEED,
        },
        "summary": summary_by_arm,
        "rows_by_arm": per_arm_rows,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> str:
    """以 UTF-8 原子写入 JSON 评测产物并返回文件 SHA-256

    Args:
        path: 目标 JSON 绝对或相对路径。
        payload: 待序列化的评测结果字典。

    Returns:
        落盘文件的 64 位小写十六进制 SHA-256 摘要。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    """解析命令行参数，默认隔离 OOD 留出集直至显式传入冻结评测确认标志

    Returns:
        解析后的命令行命名空间。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=ROOT / "ai/configs/v7_stage0_lock.json")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_MAINLINE_ROOT / "target/v6-stagec-distill-rl-20261217/armB_15gpuh.inference.safetensors",
    )
    parser.add_argument(
        "--relay-cases",
        type=Path,
        default=DEFAULT_MAINLINE_ROOT / "target/v5-p0-feasibility/relay_cases.json",
    )
    parser.add_argument(
        "--v5-fixtures",
        type=Path,
        default=DEFAULT_MAINLINE_ROOT / "target/v5-p0-feasibility/fixtures.json",
    )
    parser.add_argument(
        "--v6-sidecar",
        type=Path,
        default=DEFAULT_STAGE1A_ROOT / "target/v7-1a/riftbound_v136_tournament-validation.synergy.bin",
    )
    parser.add_argument(
        "--b10-sidecar",
        type=Path,
        default=DEFAULT_STAGE1A_ROOT / "target/v7-1a/riftbound_v136_cards-batch10-953.synergy.bin",
    )
    parser.add_argument(
        "--mined-tournament",
        type=Path,
        default=DEFAULT_STAGE1A_ROOT / "target/v7-1a/auto_mined_combos_tournament.json",
    )
    parser.add_argument(
        "--mined-ood",
        type=Path,
        default=DEFAULT_STAGE1A_ROOT / "target/v7-1a/auto_mined_combos_ood.json",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "target/v7-1a2")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("suite1", "suite2", "suite3_tour", "suite3_ood"),
        default=["suite1", "suite2", "suite3_tour"],
    )
    parser.add_argument(
        "--confirm-frozen-ood",
        action="store_true",
        help="显式确认全部超参已冻结，允许执行一次性 OOD 零样本留出集评测",
    )
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--sims-per-world", type=int, default=32)
    parser.add_argument("--suite2-worlds", type=int, default=8)
    parser.add_argument("--suite2-sims-per-world", type=int, default=48)
    parser.add_argument("--synergy-quota", type=int, default=4)
    parser.add_argument("--tournament-sample-size", type=int, default=TOURNAMENT_SAMPLE_SIZE)
    parser.add_argument("--limit-suite1", type=int, default=0)
    parser.add_argument("--no-a3", action="store_true", help="跳过可选的第四臂 A3_synergy_dfs")
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--rayon-threads", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    """统一执行 V7 阶段 1A.2 E4 纯 CPU 搜索续招首访对照评测并落盘产物"""
    args = parse_args()
    if "suite3_ood" in args.suites and not args.confirm_frozen_ood:
        raise ValueError("留出集保护拦截：运行 suite3_ood 必须显式附加 --confirm-frozen-ood")

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("OMP_NUM_THREADS", str(args.omp_threads))
    os.environ.setdefault("RAYON_NUM_THREADS", str(args.rayon_threads))
    torch.set_num_threads(args.omp_threads)

    ext_default = ROOT / "crates/tcg-ai-bridge/target/release/_tcg_ai_bridge.dll"
    if "TCG_FEAT4_EXTENSION" not in os.environ and ext_default.is_file():
        os.environ["TCG_FEAT4_EXTENSION"] = str(ext_default)

    ext = common.bridge(training=False)
    bridge_path = Path(ext.__file__).resolve()
    bridge_sha = compute_file_sha256(bridge_path)

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    v6_pack = ROOT / lock["main_pack"]["path"]
    b10_pack = ROOT / lock["ood_pack"]["path"]
    tour_decks = ROOT / "decks/reference/tournament"
    ood_decks = ROOT / "decks/reference/tournament-ood"

    arms = build_arms(args.synergy_quota, include_a3=not args.no_a3)
    artifacts_sha: dict[str, str] = {}
    suite_summaries: dict[str, Any] = {}

    need_v6 = any(s in args.suites for s in ("suite1", "suite2", "suite3_tour"))
    v6_model = None
    v6_meta: dict[str, Any] = {}
    if need_v6:
        v6_model, v6_meta = load_frozen_cpu_controller(
            ext,
            lock,
            v6_pack,
            tour_decks,
            args.weights,
            ood_pack=False,
        )

    if "suite1" in args.suites:
        r1 = evaluate_suite1_yi_req7(
            ext,
            v6_model,
            v6_pack,
            tour_decks,
            args.relay_cases,
            args.v6_sidecar,
            arms,
            num_worlds=args.worlds,
            sims_per_world=args.sims_per_world,
            synergy_quota=args.synergy_quota,
            limit_cases=args.limit_suite1,
        )
        p1 = args.out_dir / "e4_suite1_yi_req7.json"
        artifacts_sha[p1.name] = write_json_atomic(p1, r1)
        suite_summaries["suite1_yi_req7"] = r1["summary"]

    if "suite2" in args.suites:
        r2 = evaluate_suite2_v5_fixtures(
            ext,
            v6_model,
            v6_pack,
            tour_decks,
            args.v5_fixtures,
            args.v6_sidecar,
            arms,
            num_worlds=args.suite2_worlds,
            sims_per_world=args.suite2_sims_per_world,
            synergy_quota=args.synergy_quota,
        )
        p2 = args.out_dir / "e4_suite2_v5_fixtures.json"
        artifacts_sha[p2.name] = write_json_atomic(p2, r2)
        suite_summaries["suite2_v5_fixtures"] = r2["summary"]

    if "suite3_tour" in args.suites:
        r3_tour = evaluate_suite3_mined_combos(
            ext,
            v6_model,
            v6_pack,
            tour_decks,
            None,
            args.mined_tournament,
            args.v6_sidecar,
            arms,
            suite_name="e4_suite3_mined_tournament",
            is_ood_holdout=False,
            num_worlds=args.worlds,
            sims_per_world=args.sims_per_world,
            synergy_quota=args.synergy_quota,
            sample_size=args.tournament_sample_size,
        )
        p3_tour = args.out_dir / "e4_suite3_mined_tournament.json"
        artifacts_sha[p3_tour.name] = write_json_atomic(p3_tour, r3_tour)
        suite_summaries["suite3_mined_tournament"] = r3_tour["summary"]

    if "suite3_ood" in args.suites:
        with tempfile.TemporaryDirectory(prefix="v7-1a2-b10-init-") as tmp_b10:
            flat_b10 = Path(tmp_b10)
            _prepare_combined_decks_dir(tour_decks, ood_decks, flat_b10)
            b10_model, _ = load_frozen_cpu_controller(
                ext,
                lock,
                b10_pack,
                flat_b10,
                args.weights,
                ood_pack=True,
            )
        r3_ood = evaluate_suite3_mined_combos(
            ext,
            b10_model,
            b10_pack,
            tour_decks,
            ood_decks,
            args.mined_ood,
            args.b10_sidecar,
            arms,
            suite_name="e4_suite3_mined_ood_holdout",
            is_ood_holdout=True,
            num_worlds=args.worlds,
            sims_per_world=args.sims_per_world,
            synergy_quota=args.synergy_quota,
            sample_size=0,
        )
        p3_ood = args.out_dir / "e4_suite3_mined_ood_holdout.json"
        artifacts_sha[p3_ood.name] = write_json_atomic(p3_ood, r3_ood)
        suite_summaries["suite3_mined_ood_holdout"] = r3_ood["summary"]

    # 若之前已落盘其他套件产物，也在 e4_summary.json 中自动聚合完整四份产物的结果，避免覆盖丢失。
    for fname, key in (
        ("e4_suite1_yi_req7.json", "suite1_yi_req7"),
        ("e4_suite2_v5_fixtures.json", "suite2_v5_fixtures"),
        ("e4_suite3_mined_tournament.json", "suite3_mined_tournament"),
        ("e4_suite3_mined_ood_holdout.json", "suite3_mined_ood_holdout"),
    ):
        existing = args.out_dir / fname
        if key not in suite_summaries and existing.is_file():
            loaded = json.loads(existing.read_text(encoding="utf-8"))
            suite_summaries[key] = loaded["summary"]
            artifacts_sha[fname] = compute_file_sha256(existing)

    summary_payload = {
        "schema": "v7-stage1a2-e4-summary/1",
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "torch_version": str(torch.__version__),
        "bridge_dll": str(bridge_path),
        "bridge_sha256": bridge_sha,
        "frozen_weights_path": str(args.weights),
        "frozen_weights_sha256": EXPECTED_ARMB_SHA256,
        "v6_controller_meta": v6_meta,
        "arms": [arm.__dict__ for arm in arms],
        "hyperparameters": {
            "suite1_worlds": args.worlds,
            "suite1_sims_per_world": args.sims_per_world,
            "suite2_worlds": args.suite2_worlds,
            "suite2_sims_per_world": args.suite2_sims_per_world,
            "suite3_worlds": args.worlds,
            "suite3_sims_per_world": args.sims_per_world,
            "synergy_quota": args.synergy_quota,
            "permute_seed": PERMUTE_SEED,
            "tournament_sample_seed": TOURNAMENT_SAMPLE_SEED,
            "tournament_sample_size": args.tournament_sample_size,
        },
        "artifacts_sha256": artifacts_sha,
        "suites": suite_summaries,
    }
    write_json_atomic(args.out_dir / "e4_summary.json", summary_payload)
    print(f"[Done] Wrote summary to {args.out_dir / 'e4_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
