"""合并受版本控制的训练配方、当前发行和命令行参数"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from tcg_ai.common.assets import (
    CONFIG_DIR,
    DEFAULT_GAME,
    asset_path,
    data_root,
    decks_dir,
    load_release,
    release_entry,
)

RECIPES = CONFIG_DIR.parent / "recipes"
_SHARED = {
    "payment_version": int,
    "fold_equivalent_runes": bool,
    "suppress_basic_runes": bool,
    "threaded_prefetch": bool,
}
_MAIN = {
    **_SHARED,
    "tier": str,
    "enable_transition": bool,
    "pub_vtrace_weight": float,
    "pub_value_smoothing": float,
    "self_play_prob": float,
    "history_prob": float,
    "exploiter_prob": float,
    "exploiter_eviction": str,
    "exploiter_hole_patch_prob": float,
    "async_dual_stream": bool,
    "async_max_lag": int,
}
_WORKER = {
    **_SHARED,
    "use_lora": bool,
    "lora_rank": int,
    "beta_anc": float,
    "reg_sync_interval": int,
    "lr": float,
    "entropy_coef": float,
    "entropy_floor": float,
    "entropy_decay_frac": float,
}
_DE_OPTIONS = {"forced_deck": str, "min_steps_before_grad": int, "baseline_games": int}
_V3 = {**_SHARED, "exploiter_v3": bool}


def _schema(raw: dict, worker: bool) -> dict:
    kinds = ("de", "me") if worker else ("main",)
    if not isinstance(raw, dict) or raw.get("kind") not in kinds:
        raise ValueError(f"recipe kind must be one of {kinds}")
    if raw.get("game_id") != DEFAULT_GAME or type(raw.get("version")) is not int or raw["version"] != 1:
        raise ValueError("invalid recipe version or game_id")
    kind = raw["kind"]
    fields = {"version", "game_id", "kind", "options", "initial_model"}
    if not worker:
        fields.add("anchors")
    if set(raw) != fields or not isinstance(raw["initial_model"], str) or not raw["initial_model"]:
        raise ValueError(f"invalid recipe fields {set(raw) ^ fields}")
    opts = raw["options"]
    v3 = worker and isinstance(opts, dict) and opts.get("exploiter_v3") is True
    spec = (_V3 if v3 else _WORKER) if worker else _MAIN
    if kind == "de":
        spec = {**spec, **_DE_OPTIONS}
    if not isinstance(opts, dict) or set(opts) != set(spec):
        raise ValueError(f"unexpected or missing options for {kind}")
    for key, typ in spec.items():
        value = opts[key]
        if type(value) is not typ or (typ is float and not math.isfinite(value)):
            raise ValueError(f"invalid recipe value {key}={value!r}")
    if worker and not v3:
        if not opts["use_lora"] or (opts["lora_rank"], opts["beta_anc"], opts["reg_sync_interval"], opts["lr"]) != (
            16,
            0.02,
            50,
            1e-4,
        ):
            raise ValueError("invalid LoRA / PMD profile")
        if opts["entropy_coef"] != 0.005 or opts["entropy_floor"] != 0.005:
            raise ValueError("entropy must remain 0.005")
    if kind == "de" and (not opts["forced_deck"].strip() or opts["min_steps_before_grad"] < 350):
        raise ValueError("DE requires a deck and at least 350 steps before graduation")
    if not worker and (not opts["async_dual_stream"] or not opts["enable_transition"]):
        raise ValueError("main requires dual streams and transition features")
    return opts


def _expand(raw: dict, worker: bool, provided: set[str], release: dict) -> list[str]:
    opts = _schema(raw, worker).copy()
    run = data_root() / "runs" / raw["game_id"]
    flags: list[str] = []
    resume = "--resume" in provided
    if resume and "--reset-league" not in provided:
        # 续训继承断点。配方中的联赛初值只用于新建或明确重建联赛。
        for key in (
            "exploiter_eviction",
            "exploiter_hole_patch_prob",
            "self_play_prob",
            "history_prob",
            "exploiter_prob",
        ):
            opts.pop(key, None)
    for key, value in opts.items():
        flag = "--" + key.replace("_", "-")
        if flag in provided or "--no-" + flag[2:] in provided:
            continue
        if isinstance(value, bool):
            if value:
                flags.append(flag)
        else:
            flags += [flag, str(value)]
    for flag, key in [("--pack", "main_pack"), ("--embeddings", "embeddings")]:
        if flag not in provided:
            flags += [flag, str(asset_path(key, release=release))]
    if "--decks" not in provided:
        flags += ["--decks", str(decks_dir())]
    if "--out-dir" not in provided:
        flags += ["--out-dir", str(run / raw["kind"])]
    init_key = "--initial-target" if worker else "--init-checkpoint"
    if not resume and init_key not in provided:
        flags += [init_key, str(asset_path(raw["initial_model"], release=release))]
    if worker:
        if "--graduates-dir" not in provided:
            flags += ["--graduates-dir", str(run / "graduates")]
    else:
        if raw["anchors"] != release["league_anchors"] or len(set(raw["anchors"])) != 4:
            raise ValueError("recipe anchors differ from release")
        if "--external-exploiter-dir" not in provided:
            flags += ["--external-exploiter-dir", str(run / "graduates")]
        for anchor in raw["anchors"]:
            entry = release_entry(release, anchor)
            if not entry["pinned"]:
                raise ValueError(f"anchor is not pinned {anchor}")
            path = asset_path(anchor, release=release)
            flags.extend(["--external-anchor", f"{anchor}={path}@{entry['sha256']}"])
    return flags


def parse_recipe(cli: argparse.ArgumentParser, argv: Sequence[str] | None, *, worker: bool) -> argparse.Namespace:
    """解析统一配方，命令行中的显式参数优先

    Args:
        cli: 训练器原有的参数定义。
        argv: 调用参数，缺省读取进程命令行。
        worker: 是否为独立克星入口。

    Returns:
        通过原有参数类型和配方约束校验的命名空间。
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--recipe", type=Path)
    cli.add_argument("--recipe", type=Path, help="内置配方名或显式 YAML 路径")
    cli.add_argument("--dry-run", action="store_true", help="验证并输出实际参数，不启动训练")
    known, _ = probe.parse_known_args(tokens)
    if known.recipe is None or "--help" in tokens or "-h" in tokens:
        return cli.parse_args(tokens)
    recipe = known.recipe
    if recipe.parent == Path(".") and not recipe.is_file():
        recipe = RECIPES / recipe.with_suffix(".yaml").name
    try:
        raw = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        provided = {t.split("=", 1)[0] for t in tokens if t.startswith("--")}
        release = load_release()
        flags = _expand(raw, worker, provided, release)
    except (ValueError, KeyError, OSError, TypeError, yaml.YAMLError) as err:
        cli.error(f"{recipe}: {err}")
    args = cli.parse_args([*flags, *tokens])
    args.recipe = recipe
    args.recipe_kind = raw["kind"]
    if worker:
        if not raw["options"].get("exploiter_v3"):
            if not args.use_lora:
                cli.error("LoRA PMD requires LoRA")
            if not (args.entropy_coef == args.entropy_floor == 0.005):
                cli.error("LoRA PMD entropy is locked to 0.005")
            if args.recipe_kind == "de" and args.min_steps_before_grad < 350:
                cli.error("DE requires at least 350 steps before graduation")
        if args.recipe_kind == "de" and (
            not args.forced_deck or len(args.forced_deck) != 1 or not args.forced_deck[0].strip()
        ):
            cli.error("DE requires exactly one deck")
        if args.recipe_kind == "me" and args.forced_deck:
            cli.error("use the DE recipe for a fixed deck")
    try:
        asset_path("main_pack", args.pack, release=release)
        asset_path("embeddings", args.embeddings, release=release)
        if worker or not args.resume:
            asset_path(raw["initial_model"], args.initial_target if worker else args.init_checkpoint, release=release)
        elif not args.resume.is_file():
            raise FileNotFoundError(f"missing --resume {args.resume}, TCG_DATA_DIR={data_root()}")
        if not args.decks.is_dir():
            raise FileNotFoundError(f"missing --decks {args.decks}, TCG_DATA_DIR={data_root()}")
    except (ValueError, KeyError, OSError) as err:
        cli.error(str(err))
    return args


def dry_run(args: argparse.Namespace) -> bool:
    """仅显示解析结果，不写训练输出或占用设备

    Args:
        args: 入口的最终参数。

    Returns:
        是否在当前调用中跳过训练。
    """
    if not args.dry_run:
        return False
    print(json.dumps(vars(args), default=str, sort_keys=True, ensure_ascii=False))
    return True
