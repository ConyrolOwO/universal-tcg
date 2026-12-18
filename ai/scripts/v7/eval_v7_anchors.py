"""V7 同发牌双席锚点。V5、armB 各 2,304 局，V3 用既有 feat3/feat4 原生锁步协议跑 216 局。"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.v7 import v7_eval_common as common
from tcg_ai.contracts import ModelConfig
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.v4.checkpoint import read_v4_config_from_safetensors

_ANCHORS = {"v5_50k": 1152, "v3_u40000": 108, "armB_15gpuh": 1152}


def _plans(files: dict, smoke: bool):
    base = common.ANCHOR_BASE + (common.DEV_OFFSET if smoke else 0)
    plans = {}
    for index, (key, pairs) in enumerate(_ANCHORS.items(), start=1):
        if key in files:
            seed = base + index * 1_000_000
            plans[key] = (seed, common.arena._make_balanced_swap_schedule(36, 1 if smoke else pairs, seed))
    return plans


@torch.inference_mode()
def _v3(ext, files, table, candidate, device, games, envs, *, synergy_kwargs=None):
    # feat3 的选票无法用于 V2 自动支付。沿用 V5 的双引擎逐请求校验，仅对 feat4 侧过滤基础符文。
    from v5_relay_v3 import _games, _raw_bridge, _select

    from scripts._common import load_public_net_from_weights

    pack = files["main_pack"]
    config = ModelConfig.from_yaml(common.ROOT / "ai/configs/model_v3_base.yaml")
    net = load_public_net_from_weights(config, table, files["v3_u40000"], device, pack_path=pack)
    service = PublicInferenceService(net, device=device)

    # _games 通过旧版脚本默认路径创建池，在此显式绑定锁定资产，不改写旧脚本全局变量。
    def bind(factory, **extra):
        def create(_pack, _directory, count, **options):
            return factory(str(pack), str(common.DECKS), count, **options, **extra)

        return create

    proxy = _raw_bridge(
        SimpleNamespace(
            Feat4EnvPool=bind(
                ext.Feat4EnvPool,
                use_deck_summary=candidate.config.use_deck_summary,
                **({"enable_transition": True} if candidate.config.transition_dim else {}),
                **(synergy_kwargs if candidate.config.num_syn_bits and synergy_kwargs else {}),
            ),
            RiftboundEnvPool=bind(ext.RiftboundEnvPool),
        )
    )
    choose = partial(_select, step=True, suppress=True)
    plan = [(g["d0"], g["d1"], g["seed"], g["cand_seat"]) for g in games]
    rows = []
    sync = 0
    for start in range(0, len(plan), envs):
        chunk, stats = _games(
            proxy, candidate, service, plan[start : start + envs], start, "learned_open", device, choose_v4=choose
        )
        rows.extend(chunk)
        sync += stats["sync"]
    rows.sort(key=lambda r: r["game"])
    if [(r["deck0"], r["deck1"], r["seed"], r["seat"]) for r in rows] != plan:
        raise ValueError("invalid V3 paired schedule")
    rates = [(a["win"] + b["win"]) / 2 for a, b in zip(rows[::2], rows[1::2], strict=True)]
    wins = sum(r["win"] for r in rows)
    return {
        "mode": "feat3_lockstep",
        "action_rules": {"payment_version": 0, "fold_equivalent_runes": False, "suppress_basic_runes": "feat4_only"},
        "decode_mode": "learned_open_then_leaf_greedy"
        if candidate.config.transition_dim
        else "learned_open_then_step_greedy",
        "synced_requests": sync,
        "scheduled_games": len(plan),
        "valid_games": len(rows),
        "deal_clusters": len(rates),
        "wins": wins,
        "losses": len(rows) - wins,
        "winrate": round(wins / len(rows), 6),
        "cluster_ci95": common.arena._bootstrap_cluster_ci95(rates, reps=common.REPS, seed=common.BOOT_SEED),
        "error_games": 0,
        "cap_games": 0,
    }


def main(argv: list[str] | None = None) -> None:
    """调度锁定锚点换席赛并输出单份汇总

    Args:
        argv: 命令行参数。缺省读取进程参数。

    Raises:
        FileNotFoundError: 正式评测缺少必备锚点或依赖资产。
        ValueError: 资产或对局校验失败。
        RuntimeError: 原生引擎失步、出错或达到限步。
    """
    args = common._parser(__doc__).parse_args(argv)
    if args.smoke:
        args.num_envs = min(args.num_envs, 2)
    device, files, ext, record = common._setup(args, ood=False)
    plans = _plans(files, args.smoke)
    configs = {key: read_v4_config_from_safetensors(files[key]) for key in ("candidate", *plans) if key != "v3_u40000"}
    record.update(common.arena._decode_report("step_greedy", **configs))
    synergy_kwargs = common._synergy_pool_kwargs(files["main_pack"], configs, args, record)
    pool = ext.Feat4EnvPool(
        str(files["main_pack"]),
        str(common.DECKS),
        args.num_envs,
        known_to_viewer=True,
        use_deck_summary=any(c.use_deck_summary for c in configs.values()),
        **({"enable_transition": True} if any(c.transition_dim for c in configs.values()) else {}),
        **synergy_kwargs,
        **common.RULES.pool_kwargs(),
    )
    common.RULES.check_pool(pool)
    ids = list(pool.deck_ids)
    if len(ids) != 36 or len(set(ids)) != 36:
        raise ValueError("expected 36 unique tournament decks")
    table = common._table(pool, files, record)
    candidate = common._controller("candidate", pool, files, table, device, record)
    record["skipped"] = {key: "missing weights" for key in _ANCHORS if key not in plans}
    record["scheduled_games"] = sum(len(games) for _, games in plans.values())
    deals = [
        dict(anchor=key, deck0=ids[g["d0"]], deck1=ids[g["d1"]], seed=g["seed"])
        for key, (_, games) in plans.items()
        for g in games[::2]
    ]
    common._register(args.out_json, record, deals)
    record["anchors"] = {}
    for key, (seed, games) in plans.items():
        if key == "v3_u40000":
            result = _v3(ext, files, table, candidate, device, games, args.num_envs, synergy_kwargs=synergy_kwargs)
        else:
            rival = common._controller(key, pool, files, table, device, record)
            result = common.arena.run_heterogeneous_swap_arena(
                pool,
                candidate,
                rival,
                num_pairs=len(games) // 2,
                num_envs=args.num_envs,
                greedy=True,
                seed=seed,
                bootstrap_reps=common.REPS,
                bootstrap_seed=common.BOOT_SEED,
                device=device,
                use_bf16=record["bf16"],
                max_steps=4096,
            )
        record["anchors"][key] = result
        if result["error_games"] or result["cap_games"] or result["valid_games"] != len(games):
            common._write(args.out_json, dict(record, valid=False))
            raise RuntimeError(f"invalid anchor: {key}")
        print(key, result["wins"], "/", result["valid_games"], "err=0 cap=0", flush=True)
    common._write(args.out_json, dict(record, valid=True))


if __name__ == "__main__":
    main()
