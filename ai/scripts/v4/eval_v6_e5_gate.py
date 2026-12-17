"""V6 E5 交接前安全与夹具门禁（明牌必败 P90 / 认证双向翻转对 / 暗区受限世界置换逐位零泄露）"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_v45_holdout as holdout_mod
from eval_v4_policy_arena import resolve_synergy_sidecar

from tcg_ai.contracts import compute_card_ids_sha256, compute_file_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import V4Model, adapt_batch
from tcg_ai.v4.checkpoint import build_v4_model_from_safetensors
from tcg_ai.v4.inference import transition_inputs
from tcg_ai.v4.rules import Feat4Rules
from tcg_ai.v4.training.runtime import ROOT, bridge

DEFAULT_HOLDOUT_DIR = ROOT / "target/v45-step2-review"
DEFAULT_PACK = (
    ROOT.parent
    / "tcg_database_v2/packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak"
)
DEFAULT_EMB = (
    ROOT.parent
    / "tcg_database_v2/embeddings/riftbound_2026-11-29_standard_v136_tournament-validation_bge-m3-1024d.safetensors"
)
DEFAULT_DECKS = ROOT / "decks/reference/tournament"


def _obs_digest(obs: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for key, val in sorted(obs.items()):
        h.update(key.encode("utf-8"))
        if isinstance(val, np.ndarray):
            h.update(str((val.shape, val.dtype)).encode("utf-8"))
            h.update(np.ascontiguousarray(val).tobytes())
        else:
            h.update(json.dumps(val, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


@torch.inference_mode()
def check_hidden_zone_zero_leakage(
    ext: Any,
    pack: Path,
    decks: Path,
    model: V4Model,
    device: torch.device,
    *,
    enable_synergy: bool = False,
    synergy_sidecar: Path | None = None,
    synergy_permute_seed: int | None = None,
) -> dict[str, Any]:
    """在多组实包中盘残局上重采样未知暗区（手牌/牌库），断言公开观察与策略/价值输出逐位零变化

    Args:
        ext: 已加载的 `feat4` Rust 桥接扩展模块。
        pack: V136 `.tcgpak` 路径。
        decks: 赛事构筑目录路径。
        model: 待核验的公开 `V4Model`。
        device: 执行前向验证的设备。
        enable_synergy: 是否在模型未启用 `num_syn_bits` 时仍强制开启环境协同通道。
        synergy_sidecar: 可选显式指定的 `TCGSYN01` 协同侧车路径。
        synergy_permute_seed: 可选 E3 对照臂卡槽随机重排种子。

    Returns:
        包含 `passed` 与实际核验残局分叉数 `checked_forks` 的结果字典。

    Raises:
        RuntimeError: 夹具推进异常或可核验中盘数不足。
        AssertionError: 公开观察、`v_pub_logit` 或 `log_probs` 在暗区置换下发生任何漂移。
    """
    rules = Feat4Rules(True, True, 2, True)
    needs_synergy = bool(enable_synergy or model.config.num_syn_bits)
    if synergy_permute_seed is not None and not needs_synergy:
        raise ValueError("--synergy-permute-seed requires a feat4.1 model or --enable-synergy")
    extra_pool_kwargs: dict[str, Any] = {}
    if model.config.transition_dim:
        extra_pool_kwargs["enable_transition"] = True
    if needs_synergy:
        resolved_sidecar = resolve_synergy_sidecar(pack, synergy_sidecar)
        extra_pool_kwargs["enable_synergy"] = True
        extra_pool_kwargs["synergy_sidecar"] = str(resolved_sidecar)
        if synergy_permute_seed is not None:
            extra_pool_kwargs["synergy_permute_seed"] = int(synergy_permute_seed)
    fixtures = [(0, 1, 310), (30, 13, 20261216), (13, 30, 20261217), (5, 19, 20261218)]
    checked = 0
    for d0, d1, seed in fixtures:
        pool = ext.Feat4EnvPool(
            str(pack),
            str(decks),
            1,
            known_to_viewer=False,
            enable_privileged=False,
            use_deck_summary=bool(model.config.use_deck_summary),
            **extra_pool_kwargs,
            **rules.pool_kwargs(),
        )
        pool.reset_slots([(0, d0, d1, seed)])
        pool.fold_forced_slots([0], max_forced=64)
        for _ in range(18):
            act = pool.active_actors()["slot_ids"].tolist()
            if not act:
                break
            batch = pool.observe_and_legal_batch([0], limit=4096)
            if len(batch["forced_slots"]):
                path = batch["forced_paths"][0]
            else:
                p_offs = batch["sequences"]["offsets"]
                p_syms = batch["sequences"]["symbols"]
                k0, k1 = int(batch["frame_offsets"][0]), int(batch["frame_offsets"][1])
                best_p = max(
                    range(k0, k1),
                    key=lambda p: (
                        int(p_syms[int(p_offs[p]), 1]) in (10, 11),
                        5 <= int(p_syms[int(p_offs[p]), 1]) <= 17,
                    ),
                )
                path = p_syms[int(p_offs[best_p]) : int(p_offs[best_p + 1])].tolist()
            winners, errors, _ = pool.step_resilient_and_fold_forced([(0, path)], max_forced=64)
            if errors[0] is not None:
                raise RuntimeError(f"fixture step error: {errors[0]}")
            if winners[0] is not None:
                break

        if not pool.active_actors()["slot_ids"].tolist():
            continue
        fork_a, off_a, hashes_a, err_a = pool.restricted_forks([0], [424242], [1])
        fork_b, off_b, hashes_b, err_b = pool.restricted_forks([0], [987654], [1])
        if err_a != [None] or err_b != [None] or set(hashes_a).intersection(hashes_b):
            raise RuntimeError(
                f"restricted_forks failed: off=({off_a},{off_b}) err=({err_a},{err_b}) hashes=({hashes_a},{hashes_b})"
            )

        obs_a = fork_a.observe_and_legal_batch([0], limit=4096)
        obs_b = fork_b.observe_and_legal_batch([0], limit=4096)
        assert not obs_a["observation"]["opp_pool"].size
        assert not obs_b["observation"]["opp_pool"].size
        if _obs_digest(obs_a["observation"]) != _obs_digest(obs_b["observation"]):
            raise AssertionError(f"public observation leaked hidden zone on fixture {(d0, d1, seed)}")

        wa = adapt_batch(obs_a["observation"], device=device, config=model.config)
        wb = adapt_batch(obs_b["observation"], device=device, config=model.config)
        enc_a = model.encode(wa)
        enc_b = model.encode(wb)
        lp_a = model.decoder.score_log_probs(
            enc_a, obs_a["sequences"], obs_a["frame_offsets"], obs_a["masks"], **transition_inputs(model, obs_a)
        )
        lp_b = model.decoder.score_log_probs(
            enc_b, obs_b["sequences"], obs_b["frame_offsets"], obs_b["masks"], **transition_inputs(model, obs_b)
        )
        if not torch.equal(enc_a.v_pub_logit, enc_b.v_pub_logit):
            raise AssertionError("v_pub_logit changed under hidden-zone permutation")
        if not torch.equal(lp_a, lp_b):
            raise AssertionError("policy log_probs changed under hidden-zone permutation")
        checked += 1

    if checked < 3:
        raise RuntimeError(f"insufficient active fixtures checked: {checked}")
    return {"passed": True, "checked_forks": checked}


def main() -> None:
    """运行 E5 认证双向翻转留出集评测与暗区受限世界置换零泄露校验"""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--holdout-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--enable-synergy", action="store_true", help="显式开启 feat4.1 动态协同侧车池通道")
    cli.add_argument("--synergy-sidecar", type=Path, help="TCGSYN01 协同侧车路径（缺省按卡包自动匹配）")
    cli.add_argument("--synergy-permute-seed", type=int, help="E3 对照臂卡槽随机重排确定性种子")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    ext = bridge(training=False)
    pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(
        card_ids,
        args.embeddings,
        struct_features=pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    model = build_v4_model_from_safetensors(
        args.weights,
        table,
        card_ids_sha256=compute_card_ids_sha256(card_ids),
        embedding_sha256=emb_sha,
        device=device,
    )
    needs_synergy = bool(args.enable_synergy or model.config.num_syn_bits)
    if args.synergy_permute_seed is not None and not needs_synergy:
        raise ValueError("--synergy-permute-seed requires a feat4.1 model or --enable-synergy")
    synergy_pool = None
    sidecar_path: Path | None = None
    if needs_synergy:
        sidecar_path = resolve_synergy_sidecar(args.pack, args.synergy_sidecar)
        syn_kwargs: dict[str, Any] = {
            "enable_synergy": True,
            "synergy_sidecar": str(sidecar_path),
        }
        if args.synergy_permute_seed is not None:
            syn_kwargs["synergy_permute_seed"] = int(args.synergy_permute_seed)
        synergy_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True, **syn_kwargs)
    holdout = holdout_mod.evaluate_holdout(model, args.holdout_dir, device, synergy_pool=synergy_pool)
    leakage = check_hidden_zone_zero_leakage(
        ext,
        args.pack,
        args.decks,
        model,
        device,
        enable_synergy=args.enable_synergy,
        synergy_sidecar=sidecar_path,
        synergy_permute_seed=args.synergy_permute_seed,
    )
    p90 = holdout["summary"]["beneficiary_flip"]["provably_lost_v_pub_p90"]
    with args.weights.open("rb") as stream:
        w_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report: dict[str, Any] = {
        "weights": str(args.weights),
        "weights_sha256": w_sha,
        "feature_set": list(model.config.feature_set),
        "d_model": model.config.d_model,
        "encoder_layers": model.config.encoder_layers,
        "params": sum(p.numel() for p in model.parameters()),
        "provably_lost_p90": p90,
        "holdout_summary": holdout["summary"],
        "hidden_zone_zero_leakage": leakage,
    }
    if sidecar_path is not None:
        report["synergy_sidecar"] = str(sidecar_path)
        report["synergy_sidecar_sha256"] = compute_file_sha256(sidecar_path)
        if args.synergy_permute_seed is not None:
            report["synergy_permute_seed"] = int(args.synergy_permute_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[V6-E5] p90={p90:.4f} holdout_bi={holdout['summary']['overall_bidirectional_hits']}/"
        f"{holdout['summary']['total_certified_pairs']} hidden_zero_leak={leakage['passed']} "
        f"forks={leakage['checked_forks']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
