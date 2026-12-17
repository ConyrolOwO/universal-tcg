"""V6 Stage A 单构筑轻量 LoRA 专精高吞吐 R-NaD 训练入口（兼容 6.21M tiny 与 35.5M base）

核心契约：
1. 冻结通用母本公开主干与特权评论器主干，挂载零初始化秩 8/16 LoRA 旁路；
2. 强制核验第 0 步与合并导出相对母本在 `v_pub_logit` 与 `log_pi` 上逐位零误差（`max_error == 0`）；
3. 支持从同节点完整 Stage 2 断点（如 `armB_tiny_route/latest.pt`）继承已预热 `PrivilegedCritic` 与 `AllPassAuxHead`；
4. 单活跃对手 64 局整块轮换 50/30/20 混合池（50% 冻结母本 + 30% 同牌专精历史 + 20% 冻结早期锚点，硬拦截留出集）；
5. 默认开启 Learner 单遍主网留图（`--keep-k-chunks -1`）、`D1` 纯评分剪枝与延后 `v_probs` D2H，
   支持 `--max-wall-seconds` 等算力分段推进与 `--resume-delta` 增量断点续训。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_v4_stage2_rnad as s2

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import PrivilegedCritic, V4Model, adapt_batch
from tcg_ai.v4.checkpoint import (
    _public as public_param_dict,
)
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
)
from tcg_ai.v4.inference import transition_inputs
from tcg_ai.v4.rules import Feat4Rules, add_rule_arguments
from tcg_ai.v4.training import ChainDiagnostics, ValueReservoir
from tcg_ai.v4.training import v6_adapter as adapter
from tcg_ai.v4.training.aux_heads import AllPassAuxHead
from tcg_ai.v4.training.chain_supervision import OnlineAllPassPool
from tcg_ai.v4.training.distributed import broadcast_modules, cleanup_distributed, init_distributed
from tcg_ai.v4.training.runtime import ROOT, bridge
from tcg_ai.v4.training.stage2_runner import CompiledSnapshotCache, run_chunked_rnad_update
from tcg_ai.v4.training.stage2_timing import Stage2Timing
from tcg_ai.v4.training.v6_pool import (
    SHA256_TINY_ARMB_5GPUH,
    SHA256_TINY_ARMB_15GPUH,
    OpponentPool,
)


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _state_digest(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _sync_objects(value: Any, world_size: int) -> list[Any]:
    if world_size <= 1:
        return [value]
    items: list[Any] = [None] * world_size
    dist.all_gather_object(items, value)
    return items


def _atomic_torch_save(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(dict(state), tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def verify_public_parity(
    adapted_model: V4Model,
    plain_model: V4Model,
    pool: Any,
    device: torch.device,
    *,
    num_envs: int,
    limit: int,
    use_bf16: bool,
) -> dict[str, int | float]:
    """在真实环境请求上逐位核对 LoRA 模型与常规合并副本的 `v_pub_logit` 和全部合法路径 `log_pi`"""
    was_training = adapted_model.training
    adapted_model.eval()
    plain_model.eval()
    try:
        batch = pool.observe_and_legal_batch(list(range(num_envs)), limit=limit)
        if batch["errors"] or len(batch["model_slots"]) == 0:
            raise RuntimeError(f"parity batch failed: errors={batch['errors']} slots={len(batch['model_slots'])}")
        wb = adapt_batch(batch["observation"], device=device, config=adapted_model.config)

        def _forward(net: V4Model) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            encoded = net.encode(wb)
            args = encoded, batch["sequences"], batch["frame_offsets"], batch["masks"]
            extra = transition_inputs(net, batch)
            seq_out = net.decoder.score_sequences(*args, **extra)
            d1_lp = net.decoder.score_log_probs(*args, **extra)
            return encoded.v_pub_logit, seq_out.log_pi, d1_lp

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lhs_v, lhs_seq, lhs_d1 = _forward(adapted_model)
            rhs_v, rhs_seq, rhs_d1 = _forward(plain_model)

        for name, lhs, rhs in (
            ("v_pub_logit", lhs_v, rhs_v),
            ("score_sequences.log_pi", lhs_seq, rhs_seq),
            ("score_log_probs", lhs_d1, rhs_d1),
        ):
            if not torch.isfinite(lhs).all() or lhs.dtype != rhs.dtype or not torch.equal(lhs, rhs):
                diff = float((lhs.float() - rhs.float()).abs().max().item())
                raise AssertionError(f"parity mismatch on {name}: max_abs_diff={diff}")
        if not torch.equal(lhs_seq, lhs_d1):
            diff = float((lhs_seq.float() - lhs_d1.float()).abs().max().item())
            raise AssertionError(f"D1 score_log_probs drifted from score_sequences: max_abs_diff={diff}")
        return {
            "requests": len(batch["model_slots"]),
            "paths": int(lhs_seq.numel()),
            "value_max_error": 0.0,
            "policy_max_error": 0.0,
            "d1_max_error": 0.0,
        }
    finally:
        adapted_model.train(was_training)


def _verify_frozen_backbone(
    frozen_model_cpu: Mapping[str, torch.Tensor],
    frozen_critic_cpu: Mapping[str, torch.Tensor],
    model: V4Model,
    critic: PrivilegedCritic,
) -> None:
    for net, ref in ((model, frozen_model_cpu), (critic, frozen_critic_cpu)):
        adapter.assert_isolated(net)
        cur = net.state_dict()
        trainable = {name for name, p in net.named_parameters() if p.requires_grad}
        for name, expected in ref.items():
            if name not in trainable and not torch.equal(expected, cur[name].detach().cpu()):
                raise AssertionError(f"frozen backbone parameter mutated: {name}")


def _export_specialist_snapshot(
    out_dir: Path,
    update: int,
    *,
    model: V4Model,
    critic: PrivilegedCritic,
    plain: V4Model,
    base_sha256: str,
    target_deck: str,
    metadata: Mapping[str, str],
    card_ids: Sequence[str],
) -> Path:
    folder = out_dir / "snapshots"
    folder.mkdir(parents=True, exist_ok=True)
    snap_path = folder / f"rnad_u{update:06d}.inference.safetensors"
    latest_inf = out_dir / "specialist_latest.inference.safetensors"
    if plain.config.transition_dim or plain.config.num_syn_bits:
        metadata = dict(metadata, parent_sha256=base_sha256)
    save_v4_inference_safetensors(snap_path, plain, card_ids=card_ids, **metadata)
    save_v4_inference_safetensors(latest_inf, plain, card_ids=card_ids, **metadata)

    loaded_public = load_file(str(snap_path))
    expected_public = public_param_dict(plain)
    if set(loaded_public) != set(expected_public):
        raise AssertionError(
            f"exported public tensor keys mismatch: got {len(loaded_public)}, expected {len(expected_public)}"
        )
    for key, tensor in loaded_public.items():
        if not torch.equal(tensor, expected_public[key].detach().cpu()):
            raise AssertionError(f"exported public tensor drifted: {key}")

    for tag, net in (("public", model), ("training_critic", critic)):
        adapter_path = folder / f"{tag}_u{update:06d}.safetensors"
        adapter.save_adapter(adapter_path, net, base_sha256=base_sha256, deck_id=target_deck)
        top_enc = None if tag != "public" else adapter._infer_top_encoder_layers(model, set(adapter._layers(model)))
        replica = adapter.inject(
            adapter.merged_copy(net),
            rank=next(iter(adapter._layers(net).values())).lora_a.size(0),
            seed=312,
            top_encoder_layers=top_enc,
        )
        adapter.load_adapter(adapter_path, replica, base_sha256=base_sha256, deck_id=target_deck)
        if _state_digest(adapter.adapter_state_dict(replica)) != _state_digest(adapter.adapter_state_dict(net)):
            raise AssertionError(f"adapter roundtrip digest mismatch for {tag} at u{update:06d}")
    return snap_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 V6 Stage A 单构筑轻量 LoRA 专精训练命令行参数"""
    cli = argparse.ArgumentParser(
        description="V6 Stage A 单构筑轻量 LoRA 专精 R-NaD 训练（兼容 6.21M tiny / 35.5M base）"
    )
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--decks", type=Path, default=ROOT / "decks/reference/tournament")
    cli.add_argument("--embeddings", type=Path, required=True, help="BGE-M3 外置卡文 .safetensors 路径")
    cli.add_argument("--target-deck", required=True, help="专精目标牌表标识或索引（如 budapest-irelia 或 13）")
    cli.add_argument("--parent-weights", type=Path, required=True, help="50% 冻结通用基座 .inference.safetensors")
    cli.add_argument("--legacy-weights", type=Path, required=True, help="20% 冻结早期锚点 .inference.safetensors")
    cli.add_argument(
        "--base-checkpoint",
        type=Path,
        help="同节点完整 Stage 2 断点 .pt（继承已预热评论器与全让过头，并核验与 parent-weights 逐位一致）",
    )
    cli.add_argument(
        "--parent-sha256", default=SHA256_TINY_ARMB_15GPUH, help="期望母本公开推理权重 SHA-256（空串跳过指定比对）"
    )
    cli.add_argument(
        "--legacy-sha256", default=SHA256_TINY_ARMB_5GPUH, help="期望早期锚点公开推理权重 SHA-256（空串跳过指定比对）"
    )
    cli.add_argument("--parent-update", type=int, default=1427, help="母本基准更新步号（armB_15gpuh 为 1427）")
    cli.add_argument("--legacy-update", type=int, default=467, help="早期锚点更新步号（armB_5gpuh 为 467）")
    cli.add_argument("--lora-rank", type=int, choices=(8, 16), default=8)
    cli.add_argument(
        "--top-encoder-layers", type=int, default=None, help="编码器顶层挂载层数（缺省取 depth//2：tiny=2，base=4）"
    )
    cli.add_argument("--schedule-block", type=int, default=64, help="单活跃对手整块轮换新局数（默认 64）")
    cli.add_argument("--allow-any-deck", action="store_true", help="允许 36 套内任意构筑作为专精目标")
    cli.add_argument("--synergy-sidecar", type=Path, help="feat4.1 模型对应的 TCGSYN01 .synergy.bin 路径")
    cli.add_argument("--synergy-permute-seed", type=int, default=None, help="E3 对照臂协同卡位置换种子")
    cli.add_argument("--resume-delta", type=Path, help="恢复已有增量断点 specialist.pt")
    cli.add_argument("--auto-resume", action="store_true", help="若 out-dir/specialist.pt 存在则自动恢复增量断点")

    cli.add_argument("--num-envs", type=int, default=256)
    cli.add_argument("--unroll-steps", type=int, default=16)
    cli.add_argument("--learner-chunk-steps", type=int, default=2)
    cli.add_argument("--keep-k-chunks", type=int, default=-1, help="单遍主网留图块数（-1 保留全部块，0 回退双遍）")
    cli.add_argument("--total-updates", type=int, default=50000)
    cli.add_argument("--max-wall-seconds", type=float, default=0.0, help="本段最大运行墙钟秒数（>0 到点同步落盘退出）")
    cli.add_argument(
        "--critic-warmup-updates", type=int, default=0, help="未传 base-checkpoint 时的评论器冷启动预热步数"
    )

    cli.add_argument("--lr", type=float, default=5e-5, help="LoRA 旁路固定学习率")
    cli.add_argument("--aux-lr", type=float, default=1.5e-5, help="AllPassAuxHead 辅助头固定学习率")
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--rnad-eta", type=float, default=0.20)
    cli.add_argument("--policy-mode", choices=("vtrace_pg", "neurd"), default="vtrace_pg")
    cli.add_argument("--neurd-p-min", type=float, default=0.05)
    cli.add_argument("--log-ratio-clip", type=float, default=5.0)
    cli.add_argument("--vtrace-value-clip", type=float, default=1.5)
    cli.add_argument("--adv-clip", type=float, default=2.0)
    cli.add_argument("--neg-prob-floor", type=float, default=0.01)
    cli.add_argument("--entropy-coef", type=float, default=0.005)
    cli.add_argument("--z-loss-weight", type=float, default=1e-3)
    cli.add_argument("--logit-l2-weight", type=float, default=1e-3)
    cli.add_argument("--grad-clip", type=float, default=1.0)
    cli.add_argument("--reg-update-interval", type=int, default=100)
    cli.add_argument("--reg-sync-max-kl", type=float, default=0.25)
    cli.add_argument("--reg-sync-max-z-loss", type=float, default=10.0)

    cli.add_argument("--temperature", type=float, default=1.0)
    cli.add_argument("--epsilon-chain", type=float, default=0.03)
    cli.add_argument("--proposal-mode", choices=("uniform", "hierarchical", "response"), default="response")
    add_rule_arguments(cli, search=False)

    cli.add_argument("--online-all-pass", action="store_true", default=True)
    cli.add_argument("--disable-online-all-pass", dest="online_all_pass", action="store_false")
    cli.add_argument("--online-all-pass-capacity", type=int, default=2048)
    cli.add_argument("--online-all-pass-neutral-keep", type=float, default=0.10)
    cli.add_argument("--online-all-pass-min-ready", type=int, default=16)
    cli.add_argument("--all-pass-aux-weight", type=float, default=0.25)
    cli.add_argument("--all-pass-batch", type=int, default=32)
    cli.add_argument("--all-pass-interval", type=int, default=2)
    cli.add_argument("--provably-lost-pub-weight", type=float, default=0.5)

    cli.add_argument("--pub-value-mode", choices=("reservoir", "onpolicy_vtrace", "hybrid"), default="hybrid")
    cli.add_argument("--pub-vtrace-weight", type=float, default=0.5)
    cli.add_argument("--pub-value-weight", type=float, default=0.25)
    cli.add_argument("--pub-value-smoothing", type=float, default=0.03)
    cli.add_argument("--pub-value-interval", type=int, default=4)
    cli.add_argument("--value-batch", type=int, default=128)
    cli.add_argument("--reservoir-capacity", type=int, default=8192)
    cli.add_argument("--reservoir-tau", type=float, default=0.35)
    cli.add_argument("--reservoir-eviction", choices=("reservoir", "fifo"), default="fifo")

    cli.add_argument("--snapshot-gpu-cache", type=int, default=8)
    cli.add_argument("--snapshot-interval", type=int, default=100)
    cli.add_argument("--checkpoint-interval", type=int, default=100)
    cli.add_argument("--log-interval", type=int, default=10)
    cli.add_argument("--limit", type=int, default=4096)
    cli.add_argument("--beam-width", type=int, default=32)
    cli.add_argument("--max-game-steps", type=int, default=1024)
    cli.add_argument("--max-forced", type=int, default=64)
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--profile-timing", action="store_true")
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261217)
    args = cli.parse_args(argv)

    if (
        min(
            args.num_envs,
            args.unroll_steps,
            args.learner_chunk_steps,
            args.total_updates,
            args.schedule_block,
            args.reg_update_interval,
            args.snapshot_interval,
            args.checkpoint_interval,
            args.log_interval,
            args.snapshot_gpu_cache,
        )
        < 1
    ):
        cli.error("environment, interval, and block sizes must be >= 1")
    if not math.isfinite(args.lr) or args.lr <= 0.0 or not math.isfinite(args.aux_lr) or args.aux_lr <= 0.0:
        cli.error("learning rates must be positive and finite")
    if not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds < 0.0:
        cli.error("--max-wall-seconds must be finite and nonnegative")
    return args


def _run(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.set_float32_matmul_precision("high")

    root = args.out_dir
    if rank == 0:
        (root / "snapshots").mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    ext = bridge(training=True)
    rules = Feat4Rules.from_args(args)
    cfg_from_inf = read_v4_config_from_safetensors(args.parent_weights)
    if cfg_from_inf.use_deck_summary:
        raise ValueError("V6 specialist requires disabled use_deck_summary")
    syn_kwargs: dict[str, Any] = {}
    if cfg_from_inf.num_syn_bits:
        sidecar_path = args.synergy_sidecar
        if sidecar_path is None:
            default_sc = ROOT / "target/v7-1a/riftbound_v136_tournament-validation.synergy.bin"
            if default_sc.is_file():
                sidecar_path = default_sc
            else:
                raise ValueError("feat4.1 parent-weights requires --synergy-sidecar")
        syn_kwargs["enable_synergy"] = True
        syn_kwargs["synergy_sidecar"] = str(sidecar_path)
        if args.synergy_permute_seed is not None:
            syn_kwargs["synergy_permute_seed"] = int(args.synergy_permute_seed)
    elif args.synergy_permute_seed is not None:
        raise ValueError("--synergy-permute-seed requires a feat4.1 parent model")
    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        args.num_envs,
        known_to_viewer=True,
        enable_privileged=True,
        use_deck_summary=False,
        **({"enable_transition": True} if cfg_from_inf.transition_dim else {}),
        **syn_kwargs,
        **rules.pool_kwargs(),
    )
    rules.check_pool(pool)
    card_ids = list(pool.card_ids)
    deck_ids = list(pool.deck_ids)
    target_idx = s2.resolve_deck_index(str(args.target_deck), deck_ids)
    target_deck = deck_ids[target_idx]

    table = load_aligned_card_features(
        card_ids,
        args.embeddings,
        struct_features=pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    pack_sha256 = s2._sha256_file(args.pack)
    card_ids_sha256 = compute_card_ids_sha256(card_ids)
    embedding_sha256 = (
        table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    )
    meta = {"card_ids_sha256": card_ids_sha256, "embedding_sha256": embedding_sha256}

    parent_sha_arg = args.parent_sha256.strip().lower() or None
    legacy_sha_arg = args.legacy_sha256.strip().lower() or None
    actual_parent_sha = s2._sha256_file(args.parent_weights)
    if parent_sha_arg is not None and actual_parent_sha != parent_sha_arg:
        raise ValueError(f"parent-weights SHA-256 mismatch: actual={actual_parent_sha} expected={parent_sha_arg}")

    # 保持 card_id_dropout=0.0 确保训练期与推理期配置一致，同时保留与推理 safetensors 元数据兼容。
    loaded_parent = build_v4_model_from_safetensors(
        args.parent_weights,
        table,
        card_ids_sha256=card_ids_sha256,
        embedding_sha256=embedding_sha256,
        device="cpu",
    )
    cfg = loaded_parent.config
    tier_name = s2._infer_tier_name(cfg)

    model = V4Model(cfg, table).to(device)
    model.load_state_dict(loaded_parent.state_dict())
    plain = V4Model(cfg, table).to(device).requires_grad_(False).eval()
    plain.load_state_dict(loaded_parent.state_dict())
    reg = V4Model(cfg, table).to(device).requires_grad_(False).eval()
    reg.load_state_dict(loaded_parent.state_dict())

    critic = PrivilegedCritic(cfg).to(device)
    head = AllPassAuxHead(cfg).to(device) if (args.online_all_pass and args.all_pass_aux_weight > 0.0) else None
    aux: torch.optim.AdamW | None = None
    if head is not None:
        torch.nn.init.zeros_(head.mlp[-1].weight)
        torch.nn.init.zeros_(head.mlp[-1].bias)
        aux = torch.optim.AdamW(
            head.parameters(), lr=args.aux_lr, weight_decay=args.weight_decay, fused=device.type == "cuda"
        )

    base_anchor_sha = actual_parent_sha
    start_update = args.parent_update
    inherited_critic = False
    if args.base_checkpoint is not None:
        ck = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
        if ck.get("feat_abi_version") != "feat4" or ck.get("card_ids_sha256") != card_ids_sha256:
            raise ValueError("base-checkpoint ABI or card_ids_sha256 mismatch")
        if ck.get("embedding_sha256") != embedding_sha256:
            raise ValueError("base-checkpoint embedding_sha256 mismatch")
        if ck.get("action_rules") != rules.metadata():
            raise ValueError(f"base-checkpoint action_rules mismatch: {ck.get('action_rules')} vs {rules.metadata()}")
        if int(ck["update"]) != args.parent_update:
            raise ValueError(f"base-checkpoint update {ck['update']} != --parent-update {args.parent_update}")
        # 严格校验完整断点中的公开主干与 parent-weights 100% 逐位一致。
        parent_cpu = loaded_parent.state_dict()
        for key, val in parent_cpu.items():
            if not torch.equal(val, ck["model"][key].cpu()):
                raise ValueError(f"base-checkpoint model tensor {key} differs from parent-weights")
        critic.load_state_dict(ck["critic"])
        inherited_critic = True
        if head is not None and aux is not None and ck.get("all_pass_aux") is not None:
            head.load_state_dict(ck["all_pass_aux"]["head"])
            s2._load_optimizer_state(aux, ck["all_pass_aux"]["optimizer"])
            for grp in aux.param_groups:
                grp["lr"] = args.aux_lr
        del ck
    del loaded_parent

    frozen_model_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    frozen_critic_cpu = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}

    adapter.inject(model, args.lora_rank, seed=args.seed, top_encoder_layers=args.top_encoder_layers)
    adapter.inject(critic, args.lora_rank, seed=args.seed + 1)
    opt = torch.optim.AdamW(
        adapter.trainable_parameters(model) + adapter.trainable_parameters(critic),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=device.type == "cuda",
    )

    mgr = OpponentPool(
        deck_ids,
        target_deck,
        args.parent_weights,
        args.legacy_weights,
        seed=args.seed,
        block=args.schedule_block,
        rank=rank,
        world_size=world_size,
        parent_update=args.parent_update,
        legacy_update=args.legacy_update,
        parent_sha256=actual_parent_sha,
        legacy_sha256=legacy_sha_arg,
        allow_any_tournament_deck=args.allow_any_deck,
    )

    top_enc_actual = adapter._infer_top_encoder_layers(model, set(adapter._layers(model)))
    identity = {
        "parent_sha256": actual_parent_sha,
        "legacy_sha256": mgr.legacy_sha256,
        "parent_update": args.parent_update,
        "legacy_update": args.legacy_update,
        "tier": tier_name,
        "deck": target_deck,
        "deck_index": target_idx,
        "lora_rank": args.lora_rank,
        "top_encoder_layers": top_enc_actual,
        "seed": args.seed,
        "world_size": world_size,
        "lr": args.lr,
        "aux_lr": args.aux_lr,
        "rules": rules.metadata(),
        "block": args.schedule_block,
    }

    rng = random.Random(args.seed + rank * 100_003 + start_update)
    gen = torch.Generator(device="cpu").manual_seed(args.seed + rank * 100_003 + start_update)
    completed = 0
    cumulative_gpu_seconds = 0.0
    counters: Counter[str] = Counter()

    resume_path = args.resume_delta
    if resume_path is None and args.auto_resume and (root / "specialist.pt").is_file():
        resume_path = root / "specialist.pt"

    if resume_path is not None:
        delta = torch.load(resume_path, map_location="cpu", weights_only=False)
        if delta.get("identity") != identity:
            raise ValueError(f"resume-delta identity mismatch: saved={delta.get('identity')} current={identity}")
        start_update = int(delta["update"])
        cumulative_gpu_seconds = float(delta.get("cumulative_gpu_seconds", 0.0))
        adapter.load_adapter_state_dict(model, delta["public"])
        adapter.load_adapter_state_dict(critic, delta["private"])
        adapter.merge_into_plain(model, plain)
        reg.load_state_dict(delta["reg"])
        s2._load_optimizer_state(opt, delta["opt"])
        for grp in opt.param_groups:
            grp["lr"] = args.lr
        if head is not None and aux is not None and delta.get("head") is not None and delta.get("aux") is not None:
            head.load_state_dict(delta["head"])
            s2._load_optimizer_state(aux, delta["aux"])
            for grp in aux.param_groups:
                grp["lr"] = args.aux_lr
        worker_state = delta["workers"][rank]
        mgr.load_state_dict(worker_state["schedule"])
        rng.setstate(worker_state["rng"])
        gen.set_state(worker_state["actions"])
        completed = int(worker_state["completed"])
        counters = Counter(worker_state["counters"])
        if _state_digest(plain.state_dict()) != delta["merged"]:
            raise AssertionError("resumed merged plain digest mismatch")
        del delta

    if start_update >= args.total_updates:
        raise ValueError(f"start_update ({start_update}) >= total_updates ({args.total_updates})")

    if world_size > 1:
        broadcast_modules(model, critic, reg)
        if head is not None:
            broadcast_modules(head)
        adapter.merge_into_plain(model, plain)

    if start_update == args.parent_update:
        if _state_digest(adapter.merged_state_dict(model)) != _state_digest(frozen_model_cpu):
            raise AssertionError("step-0 merged public state differs from frozen parent")
        if _state_digest(adapter.merged_state_dict(critic)) != _state_digest(frozen_critic_cpu):
            raise AssertionError("step-0 merged critic state differs from frozen critic")
    _verify_frozen_backbone(frozen_model_cpu, frozen_critic_cpu, model, critic)

    policy_scalars = adapter.assert_isolated(model, None)
    critic_scalars = adapter.assert_isolated(critic, None)
    episodes = [s2._SlotEpisode() for _ in range(args.num_envs)]
    gid = [rank * 100_000_000_000 + start_update * 10_000]
    err_init, done_init = s2._reset_and_fold_slots(
        pool,
        list(range(args.num_envs)),
        episodes,
        num_decks=len(deck_ids),
        rng=rng,
        next_game_id=gid,
        league=None,
        opp_mgr=mgr,
        exploiter_mode=False,
        max_forced=args.max_forced,
    )
    if err_init != 0:
        raise RuntimeError(f"initial slot reset encountered {err_init} errors")
    completed += done_init

    parity_before = verify_public_parity(
        model,
        plain,
        pool,
        device,
        num_envs=args.num_envs,
        limit=args.limit,
        use_bf16=use_bf16,
    )
    check_open = {
        "start_update": start_update,
        "identity": identity,
        "inherited_critic": inherited_critic,
        "public_tensors": len(public_param_dict(plain)),
        "public_lora_layers": len(adapter._layers(model)),
        "critic_lora_layers": len(adapter._layers(critic)),
        "policy_trainable_scalars": policy_scalars,
        "critic_trainable_scalars": critic_scalars,
        "parity_before": parity_before,
        "malloc_mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
        "malloc_trim_threshold": os.environ.get("MALLOC_TRIM_THRESHOLD_"),
    }
    _append_jsonl(root / f"checks_rank{rank}.jsonl", check_open)
    if rank == 0:
        print(
            f"[V6-Specialist] tier={tier_name} deck={target_deck}(#{target_idx}) world_size={world_size} "
            f"envs={args.num_envs} unroll={args.unroll_steps} chunk={args.learner_chunk_steps} "
            f"keep_k={args.keep_k_chunks} lr={args.lr} aux_lr={args.aux_lr} "
            f"lora=(rank={args.lora_rank},pub_layers={len(adapter._layers(model))},pub_params={policy_scalars:,},"
            f"priv_params={critic_scalars:,}) inherited_critic={inherited_critic} "
            f"parity_zero_err=True ({parity_before['requests']} reqs, {parity_before['paths']} paths) "
            f"start=u{start_update} -> target=u{args.total_updates}",
            flush=True,
        )

    cache = CompiledSnapshotCache(cfg, table, device, gpu_cache_size=args.snapshot_gpu_cache, metadata=meta)
    reservoir = ValueReservoir(
        tau=args.reservoir_tau,
        seed=args.seed + rank * 1337,
        capacity_per_stratum=args.reservoir_capacity,
        eviction=args.reservoir_eviction,
    )
    ap_pool = (
        OnlineAllPassPool(
            capacity_per_cat=args.online_all_pass_capacity,
            neutral_keep_prob=args.online_all_pass_neutral_keep,
            seed=args.seed + rank * 7919,
        )
        if head is not None
        else None
    )
    diag = ChainDiagnostics()
    critic_warmup_until = (
        args.parent_update + args.critic_warmup_updates
        if (not inherited_critic and args.critic_warmup_updates > 0)
        else 0
    )

    t_segment_start = time.perf_counter()
    t_window = t_segment_start
    window_frames = 0
    final_update = start_update
    last_hashes: tuple[str, str, str] = ("", "", "")
    profile_path = root / (f"profile_timing_rank{rank}.jsonl" if world_size > 1 else "profile_timing.jsonl")

    for u in range(start_update + 1, args.total_updates + 1):
        final_update = u
        step_t0 = time.perf_counter()
        timing = Stage2Timing(device) if args.profile_timing else None
        in_warmup = u <= critic_warmup_until

        rollout, r_stats = s2._collect_unroll(
            pool,
            episodes,
            learner_model=plain,
            main_frozen_model=None,
            snapshot_cache=cache,
            reservoir=reservoir,
            league=None,
            opp_mgr=mgr,
            exploiter_mode=False,
            unroll_steps=args.unroll_steps,
            temperature=args.temperature,
            epsilon_chain=args.epsilon_chain,
            proposal_mode=args.proposal_mode,
            limit=args.limit,
            beam_width=args.beam_width,
            max_game_steps=args.max_game_steps,
            max_forced=args.max_forced,
            device=device,
            use_bf16=use_bf16,
            rng=rng,
            torch_rng=gen,
            next_game_id=gid,
            diagnostics=diag,
            online_ap_pool=ap_pool,
            timing=timing,
            error_log=root / f"rejected_rank{rank}.jsonl",
            error_rules=rules,
        )
        if r_stats["error_games"] != 0 or r_stats["cap_games"] != 0:
            raise RuntimeError(
                f"u{u:06d} rank{rank} encountered non-zero error/cap games: "
                f"err={r_stats['error_games']} cap={r_stats['cap_games']}"
            )

        completed += int(r_stats["completed_games"])
        for role_name, won in r_stats["league_results"]:
            counters[role_name] += 1
            counters[f"{role_name}_wins"] += int(won >= 0.5)
        active_seen = int(rollout.policy_mask.sum())
        if not (0 < active_seen < rollout.policy_mask.size and bool(rollout.valid_mask.all())):
            raise RuntimeError(f"u{u:06d} invalid policy_mask count={active_seen} or valid_mask failure")
        counters["policy_frames"] += active_seen
        counters["frames"] += int(rollout.policy_mask.size)

        ap_samples = None
        if head is not None and ap_pool is not None and not in_warmup and u % args.all_pass_interval == 0:
            ready = int(ap_pool.total() >= args.online_all_pass_min_ready)
            if world_size > 1:
                ready_t = torch.tensor([ready], dtype=torch.int64, device=device)
                dist.all_reduce(ready_t, op=dist.ReduceOp.MIN)
                ready = int(ready_t.item())
            if ready:
                ap_samples = ap_pool.sample(args.all_pass_batch, rng, min_ready=args.online_all_pass_min_ready)

        val_sample = None
        if (
            not in_warmup
            and args.pub_value_mode != "onpolicy_vtrace"
            and args.pub_value_weight > 0.0
            and u % args.pub_value_interval == 0
        ):
            n_res = int(reservoir.counts.sum())
            if world_size > 1:
                n_t = torch.tensor([n_res], dtype=torch.int64, device=device)
                dist.all_reduce(n_t, op=dist.ReduceOp.MIN)
                n_res = int(n_t.item())
            if n_res >= 8:
                val_sample = reservoir.sample(min(args.value_batch, n_res))

        metrics = run_chunked_rnad_update(
            model,
            reg,
            critic,
            opt,
            rollout,
            device=device,
            chunk_steps=args.learner_chunk_steps,
            use_bf16=use_bf16,
            policy_mode=args.policy_mode,
            eta=args.rnad_eta,
            neurd_p_min=args.neurd_p_min,
            log_ratio_clip=args.log_ratio_clip,
            vtrace_value_clip=args.vtrace_value_clip,
            adv_clip=args.adv_clip,
            neg_prob_floor=args.neg_prob_floor,
            entropy_coef=args.entropy_coef,
            z_weight=args.z_loss_weight,
            logit_l2_weight=args.logit_l2_weight,
            value_sample=val_sample,
            pub_value_mode=args.pub_value_mode,
            pub_vtrace_weight=args.pub_vtrace_weight,
            pub_value_weight=args.pub_value_weight,
            pub_value_smoothing=args.pub_value_smoothing,
            pub_value_interval=args.pub_value_interval,
            update=u,
            critic_warmup=in_warmup,
            grad_clip=args.grad_clip,
            timing=timing,
            all_pass_head=head,
            all_pass_optimizer=aux,
            all_pass_samples=ap_samples,
            all_pass_weight=args.all_pass_aux_weight,
            provably_lost_pub_weight=args.provably_lost_pub_weight,
            keep_k_chunks=args.keep_k_chunks,
        )

        if any(not math.isfinite(float(val)) for val in metrics.values()):
            raise RuntimeError(f"u{u:06d} non-finite learner metric: {metrics}")
        if metrics["kl_to_reg"] > 0.25 or metrics["z_loss"] > 10.0:
            raise RuntimeError(
                f"u{u:06d} guardrail tripped: kl_to_reg={metrics['kl_to_reg']:.5f} z_loss={metrics['z_loss']:.3f}"
            )

        # 跨 rank 归约 Learner 侧当前链响应 ESS。
        chain_vec = torch.tensor(
            [metrics["learner_chain_sum_w"], metrics["learner_chain_sum_w2"], metrics["learner_chain_count"]],
            dtype=torch.float64,
            device=device,
        )
        if world_size > 1:
            dist.all_reduce(chain_vec, op=dist.ReduceOp.SUM)
        g_sw, g_sw2, g_cnt = chain_vec.tolist()
        global_learner_chain_ess = (g_sw * g_sw) / max(g_cnt * g_sw2, 1e-30) if g_cnt > 0.0 else 1.0
        if g_cnt >= 32.0 and global_learner_chain_ess < 0.90:
            raise RuntimeError(
                f"u{u:06d} Learner current_chain_ess={global_learner_chain_ess:.4f} fell below 0.90 guardrail"
            )

        diag_row = diag.metrics()
        if diag.windows >= 1000 and diag_row["chain_ess_fraction"] < 0.90:
            raise RuntimeError(
                f"u{u:06d} Actor chain_ess_fraction={diag_row['chain_ess_fraction']:.4f} fell below 0.90 guardrail"
            )

        adapter.merge_into_plain(model, plain)
        if u % args.reg_update_interval == 0:
            if s2._should_sync_reg_net(
                metrics,
                max_kl=args.reg_sync_max_kl,
                max_z_loss=args.reg_sync_max_z_loss,
                device=device,
                world_size=world_size,
            ):
                reg.load_state_dict(plain.state_dict())

        if timing is not None:
            _append_jsonl(profile_path, {"update": u, **timing.metrics()})

        wall_budget_reached = False
        if args.max_wall_seconds > 0.0:
            stop_t = torch.tensor(
                [int((time.perf_counter() - t_segment_start) >= args.max_wall_seconds) if rank == 0 else 0],
                dtype=torch.int64,
                device=device,
            )
            if world_size > 1:
                dist.broadcast(stop_t, src=0)
            wall_budget_reached = bool(stop_t.item())
        is_final_update = u == args.total_updates or wall_budget_reached

        window_frames += args.num_envs * args.unroll_steps * world_size
        step_elapsed = time.perf_counter() - step_t0
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

        total_completed = completed
        if world_size > 1:
            cg_t = torch.tensor([completed], dtype=torch.int64, device=device)
            dist.all_reduce(cg_t, op=dist.ReduceOp.SUM)
            total_completed = int(cg_t.item())

        row: dict[str, Any] = {
            "update": u,
            "specialist_steps": u - args.parent_update,
            "elapsed": round(step_elapsed, 4),
            "local_games": completed,
            "global_games": total_completed,
            "policy_frames": active_seen,
            "errors": 0,
            "cap": 0,
            "peak_vram_gb": round(peak_vram_gb, 3),
            "global_learner_chain_ess": round(global_learner_chain_ess, 5),
            **{k: round(float(v), 6) for k, v in metrics.items()},
            **{k: round(float(v), 5) for k, v in diag_row.items()},
        }
        _append_jsonl(root / f"metrics_rank{rank}.jsonl", row)

        if u % args.log_interval == 0 or is_final_update:
            now = time.perf_counter()
            sps = window_frames / max(now - t_window, 1e-6)
            t_window = now
            window_frames = 0
            if rank == 0:
                seg_gpuh = (now - t_segment_start) * world_size / 3600.0
                tot_gpuh = (cumulative_gpu_seconds + (now - t_segment_start) * world_size) / 3600.0
                print(
                    f"[V6-Spec {target_deck} u{u:05d} (+{u - args.parent_update})] "
                    f"sps={sps:.0f} games={total_completed} gpuh={tot_gpuh:.3f} (+{seg_gpuh:.3f}) "
                    f"loss={metrics['loss_total']:.3f} kl={metrics['kl_to_reg']:.5f} z={metrics['z_loss']:.2f} "
                    f"l_ess={global_learner_chain_ess:.4f} a_ess={diag_row['chain_ess_fraction']:.4f} "
                    f"vram={peak_vram_gb:.2f}G",
                    flush=True,
                )

        do_snap = (u % args.snapshot_interval == 0) or is_final_update
        do_ckpt = (u % args.checkpoint_interval == 0) or is_final_update
        if do_snap or do_ckpt:
            _verify_frozen_backbone(frozen_model_cpu, frozen_critic_cpu, model, critic)
            pub_state = adapter.adapter_state_dict(model)
            priv_state = adapter.adapter_state_dict(critic)
            head_digest = _state_digest(head.state_dict()) if head is not None else "no_ap"
            last_hashes = (_state_digest(pub_state), _state_digest(priv_state), head_digest)
            if len(set(_sync_objects(last_hashes, world_size))) != 1:
                raise AssertionError(f"DDP adapter parameter digest diverged across ranks at u{u:06d}")

            movement = adapter.adapter_movement_metrics(model, frozen_model_cpu)
            if do_snap:
                snap_file = root / "snapshots" / f"rnad_u{u:06d}.inference.safetensors"
                if rank == 0:
                    _export_specialist_snapshot(
                        root,
                        u,
                        model=model,
                        critic=critic,
                        plain=plain,
                        base_sha256=base_anchor_sha,
                        target_deck=target_deck,
                        metadata=meta,
                        card_ids=card_ids,
                    )
                if world_size > 1:
                    dist.barrier()
                mgr.add_history(u, snap_file)

            if do_ckpt:
                worker_payloads = _sync_objects(
                    {
                        "schedule": mgr.state_dict(),
                        "rng": rng.getstate(),
                        "actions": gen.get_state(),
                        "completed": completed,
                        "counters": dict(counters),
                    },
                    world_size,
                )
                now_cum_gpu_sec = cumulative_gpu_seconds + (time.perf_counter() - t_segment_start) * world_size
                if rank == 0:
                    _atomic_torch_save(
                        root / "specialist.pt",
                        {
                            "identity": identity,
                            "update": u,
                            "cumulative_gpu_seconds": now_cum_gpu_sec,
                            "public": pub_state,
                            "private": priv_state,
                            "reg": reg.state_dict(),
                            "opt": opt.state_dict(),
                            "head": head.state_dict() if head is not None else None,
                            "aux": aux.state_dict() if aux is not None else None,
                            "workers": worker_payloads,
                            "merged": _state_digest(plain.state_dict()),
                            "movement": movement,
                        },
                    )
                _append_jsonl(
                    root / f"pool_rank{rank}.jsonl",
                    {
                        "update": u,
                        "specialist_steps": u - args.parent_update,
                        "movement": movement,
                        "stats": mgr.stats(),
                        "counters": dict(counters),
                        "hashes": last_hashes,
                    },
                )
                if world_size > 1:
                    dist.barrier()

        if wall_budget_reached:
            break

    seg_elapsed = time.perf_counter() - t_segment_start
    final_cum_gpu_sec = cumulative_gpu_seconds + seg_elapsed * world_size
    parity_after = verify_public_parity(
        model,
        plain,
        pool,
        device,
        num_envs=args.num_envs,
        limit=args.limit,
        use_bf16=use_bf16,
    )
    final_movement = adapter.adapter_movement_metrics(model, frozen_model_cpu)
    close_row = {
        "end_update": final_update,
        "specialist_steps": final_update - args.parent_update,
        "segment_seconds": round(seg_elapsed, 2),
        "cumulative_gpu_hours": round(final_cum_gpu_sec / 3600.0, 4),
        "parity_after": parity_after,
        "movement": final_movement,
        "frozen_verified": True,
        "hashes": last_hashes,
        "pool_stats": mgr.stats(),
        "counters": dict(counters),
    }
    _append_jsonl(root / f"checks_rank{rank}.jsonl", close_row)

    total_games_end = completed
    if world_size > 1:
        cg_end = torch.tensor([completed], dtype=torch.int64, device=device)
        dist.all_reduce(cg_end, op=dist.ReduceOp.SUM)
        total_games_end = int(cg_end.item())

    if rank == 0:
        latest_inf_path = root / "specialist_latest.inference.safetensors"
        summary = {
            "feat_abi_version": "feat4",
            "mode": "v6_stage_a_specialist",
            "tier": tier_name,
            "target_deck": target_deck,
            "target_deck_index": target_idx,
            "lora_rank": args.lora_rank,
            "top_encoder_layers": top_enc_actual,
            "public_tensors": len(public_param_dict(plain)),
            "policy_trainable_scalars": policy_scalars,
            "critic_trainable_scalars": critic_scalars,
            "parent_update": args.parent_update,
            "total_updates": final_update,
            "specialist_steps": final_update - args.parent_update,
            "wall_budget_reached": args.max_wall_seconds > 0.0 and final_update < args.total_updates,
            "segment_seconds": round(seg_elapsed, 2),
            "segment_gpu_hours": round(seg_elapsed * world_size / 3600.0, 4),
            "cumulative_gpu_hours": round(final_cum_gpu_sec / 3600.0, 4),
            "completed_games": total_games_end,
            "error_games": 0,
            "cap_games": 0,
            "lr": args.lr,
            "aux_lr": args.aux_lr,
            "num_envs": args.num_envs,
            "learner_chunk_steps": args.learner_chunk_steps,
            "keep_k_chunks": args.keep_k_chunks,
            "movement": final_movement,
            "latest_delta_checkpoint": str(root / "specialist.pt"),
            "inference_weights": str(latest_inf_path),
            "inference_sha256": s2._sha256_file(latest_inf_path) if latest_inf_path.is_file() else None,
            "parent_sha256": actual_parent_sha,
            "legacy_sha256": mgr.legacy_sha256,
            "pack_sha256": pack_sha256,
            "action_rules": rules.metadata(),
            **meta,
        }
        (root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[V6-Specialist Complete] deck={target_deck} u{final_update} (+{final_update - args.parent_update}) "
            f"games={total_games_end} gpuh={summary['cumulative_gpu_hours']:.4f} "
            f"pub_move={final_movement['public_rel_fro_pct']:.4f}% "
            f"dec_move={final_movement['decoder_rel_fro_pct']:.4f}%",
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> None:
    """初始化单卡或分布式上下文并运行 V6 Stage A 单构筑专精训练"""
    args = parse_args(argv)
    rank, _local_rank, world_size, device = init_distributed(args.device)
    try:
        _run(args, rank, world_size, device)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
