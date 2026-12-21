"""同一批原生决策在 feat3 和 feat4 上的公开前向、反传与分项耗时。"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from tcg_ai.common.assets import CONFIG_DIR
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch, unpack_relations
from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import MAX_CANDIDATES, ModelConfig, PublicObsBatch
from tcg_ai.common.models.graph_policy import TcgPolicyValueNet
from tcg_ai.common.training.rollout.runner import AllocateDecisions, PointerDecisions, TrainingBundle
from tcg_ai.common.training.rollout.trajectory import Decision, merge_observations, merge_paths, pack_paths
from tcg_ai.common.training.runtime import bridge


@dataclass
class _Sample:
    game: int
    step: int
    record: Decision
    legacy: dict
    native: tuple
    prefixes: list

    @property
    def bucket(self):
        return int(self.record.observation["frames"][0, 6])


def _capture(args):
    ext = bridge(training=False)
    params = (args.pack, args.decks, 1)
    v4 = ext.Feat4EnvPool(*params, known_to_viewer=True)
    # 由公开教师选出同一原生动作。关闭旧桥的两种折叠才能逐请求对齐。
    v3 = ext.RiftboundEnvPool(*params, expose_mulligan=True, fold_equivalent_runes=False, fold_forced_single=False)
    if len(v4.deck_ids) != 36 or v4.deck_ids != v3.deck_ids() or v4.card_ids != v3.card_ids():
        raise ValueError("expected the same 36 tournament decks and card vocabulary")
    struct = v4.card_struct_features()
    if not np.array_equal(struct, v3.card_struct_features()):
        raise ValueError("feat4 card_struct_features disagrees with feat3 bridge")
    table = load_aligned_card_features(v4.card_ids, args.embeddings, struct_features=struct)
    draws = random.Random(args.seed)
    stream, games = [], []
    seen = 0
    for i in range(18):
        game = (i, 18 + i, args.seed + i)
        v3.reset([game])
        v4.reset([game])
        for step in range(4096):
            action = v3.select_tactical_actions(0.6, 0.02)[0]
            kind, value = action
            if kind in ("option", "amount"):
                values = [value]
            elif kind == "allocate":
                values = [x for pair in value for x in pair]
            else:
                values = value
            path = v4.encode(0, kind, values)
            # 对所有完整对局中的自然帧做等概率、不放回抽样，禁止按桶挑局面。
            j = seen if seen < args.frames else draws.randrange(seen + 1)
            seen += 1
            if j < args.frames:
                obs, raw = v4.observe(), v3.observe_public()
                if obs["frames"][0, 0] != raw["acting_seat"][0] or obs["global"][0, 11] != raw["choice_schema_kind"][0]:
                    raise ValueError(f"request mismatch at {game}, step {step}")
                masks = v4.prefix_masks([(0, path[:k]) for k in range(len(path))])
                prefixes = []
                if kind in ("set", "ordered"):
                    prefixes = [v3.set_prefix_legality(0, value[:k]) for k in range(len(value) + 1)]
                sample = _Sample(i, step, Decision(obs, path, masks), raw, action, prefixes)
                if j < len(stream):
                    stream[j] = sample
                else:
                    stream.append(sample)
            winner = v4.step([(0, path)])[0]
            out = v3.step([action])
            if out["errors"][0] or bool(out["done"][0]) != (winner is not None) or out["folded_steps"][0]:
                raise ValueError(f"native replay mismatch at {game}, step {step}: {out}")
            if winner is not None:
                if v3.observe_public()["winner_code"][0] != winner + 1:
                    raise ValueError(f"winner mismatch at {game}")
                games.append({"matchup": game, "steps": step + 1, "winner": winner})
                break
        else:
            raise RuntimeError(f"no winner in 4096 decisions at {game}")
    if len(stream) != args.frames:
        raise ValueError(f"requested {args.frames} samples from only {seen} real decisions")
    stream.sort(key=lambda r: (r.game, r.step))
    manifest = {
        "seed": args.seed,
        "deck_ids": v4.deck_ids,
        "games": games,
        "frames": [
            {
                "game": row.game,
                "step": row.step,
                "actor": row.record.actor,
                "n": int(row.record.observation["frames"][0, 4]),
                "bucket": row.bucket,
                "wire": row.record.path,
                "native": row.native,
            }
            for row in stream
        ],
    }
    binary = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    (args.out_dir / "stream.json").write_bytes(binary)
    description = {
        "sha256": hashlib.sha256(binary).hexdigest(),
        "decisions_seen": seen,
        "games": len(games),
        "decks": len(v4.deck_ids),
        "sampled_games": len({r.game for r in stream}),
        "length_counts": dict(sorted(Counter(f["n"] for f in manifest["frames"]).items())),
        "action_counts": dict(Counter(r.native[0] for r in stream)),
        "bucket_counts": dict(sorted(Counter(r.bucket for r in stream).items())),
    }
    if args.expect_stream_sha256 and args.expect_stream_sha256 != description["sha256"]:
        raise ValueError(f"fixed deployment stream changed, got {description['sha256']}")
    return stream, games, table, description


@dataclass
class _Batch:
    frames: int
    world: dict
    paths: tuple
    legacy: dict
    options: np.ndarray
    pointers: tuple | None
    allocate: tuple | None
    outcome: np.ndarray


def _collate(rows, games):
    # 两边都从原生批表出发。此处仅模拟桥一次输出一批，张量校验和设备传输仍在计时段内。
    world = merge_observations([r.record.observation for r in rows])
    paths = (
        pack_paths([r.record.path for r in rows]),
        np.arange(len(rows) + 1, dtype=np.uint64),
        merge_paths([r.record.masks for r in rows]),
    )
    legacy = {k: np.concatenate([r.legacy[k] for r in rows]) for k in rows[0].legacy if k != "feat_abi_version"}
    legacy["feat_abi_version"] = rows[0].legacy["feat_abi_version"]
    options = np.asarray([r.native[1] if r.native[0] == "option" else 0 for r in rows], dtype=np.int64)
    pointer = None
    idx = np.asarray([i for i, r in enumerate(rows) if r.prefixes], dtype=np.int64)
    if len(idx):
        width = max(len(rows[i].prefixes) for i in idx)
        selected = np.full((len(idx), width - 1), -1, dtype=np.int64)
        masks = np.zeros((len(idx), width, MAX_CANDIDATES), dtype=bool)
        stop = np.zeros((len(idx), width), dtype=bool)
        for j, i in enumerate(idx):
            kind, picks = rows[i].native
            selected[j, : len(picks)] = picks
            for k, (valid, can_stop) in enumerate(rows[i].prefixes):
                masks[j, k] = valid
                stop[j, k] = can_stop
        pointer = idx, selected, masks, stop, np.array([rows[i].native[0] == "ordered" for i in idx])
    allocate = None
    idx = np.asarray([i for i, r in enumerate(rows) if r.native[0] in ("amount", "allocate")], dtype=np.int64)
    if len(idx):
        targets = np.zeros((len(idx), MAX_CANDIDATES), dtype=np.int64)
        for j, i in enumerate(idx):
            kind, value = rows[i].native
            for position, amount in [(0, value)] if kind == "amount" else value:
                targets[j, position] = amount
        allocate = idx, targets
    outcome = np.array([float(r.record.actor == games[r.game]["winner"]) for r in rows], dtype=np.float32)
    return _Batch(len(rows), world, paths, legacy, options, pointer, allocate, outcome)


def _v3_forward(model, batch, device):
    obs = PublicObsBatch.from_bridge_dict(batch.legacy, device)
    out = model(obs)
    chosen = torch.as_tensor(batch.options, device=device)
    # 非单选行走项目原生指针 / 分配头，保留所有实际 STOP 和合法掩码。
    pointer = alloc = None
    if batch.pointers is not None:
        pointer = PointerDecisions(*(torch.as_tensor(x, device=device) for x in batch.pointers))
    if batch.allocate is not None:
        idx, targets = (torch.as_tensor(x, device=device) for x in batch.allocate)
        alloc = AllocateDecisions(
            idx,
            targets,
            obs.choice_budget[idx],
            obs.choice_alloc_min_each[idx],
            obs.choice_alloc_max_each[idx],
            obs.choice_alloc_allow_unused[idx],
        )
    structured, joint, _, _ = TrainingBundle.evaluate_structured(model, out, pointer, alloc, cand_mask=obs.cand_mask)
    logits = out.option_logits.float().masked_fill(structured[:, None], 0)
    option = logits.log_softmax(-1).gather(1, chosen[:, None]).squeeze(1)
    return torch.where(structured, joint, option), out.public_value_logit.float()


def _v4_forward(model, batch, device):
    world = model.encode(adapt_batch(batch.world, device=device))
    scores = model.decoder.score_sequences(world, *batch.paths)
    return scores.log_pi, world.v_pub_logit


def _v4_gather(model, batch, device):
    # 同进程参照。强制回读布局并展开真实的每帧 KV，其他计算、权重和样本次序不变。
    world = model.encode(adapt_batch(batch.world, device=device))
    actions = ActionBatch.pack(replace(world, host_keys=None), *batch.paths)
    logits = model.decoder(world.h, world.valid, actions.frames, actions.targets)
    return model.decoder._scores(logits, actions, batch.frames).log_pi, world.v_pub_logit


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(model, batches, args, train, forward, *, repeats=None):
    device = next(model.parameters()).device
    model.train(train)

    def run():
        losses = []
        for batch in batches:
            if train:
                model.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.dtype == "bf16"):
                logp, value = forward(model, batch, device)
                target = torch.as_tensor(batch.outcome, device=device)
                loss = F.binary_cross_entropy_with_logits(value, target) - logp.mean()
            if train:
                loss.backward()
            losses.append(loss.detach())
        return losses

    with torch.set_grad_enabled(train):
        # 每个实测形状均预热，避免首轮编译或算法初始化污染总墙钟。
        warm = run()
        if not torch.stack(warm).isfinite().all():
            raise ValueError("non-finite loss on real replay")
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        repeats = repeats or args.repeats
        start = perf_counter()
        losses = []
        for _ in range(repeats):
            losses.extend(run())
        _sync(device)
        elapsed = perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        checksum = torch.stack(losses).sum().item()
        if not np.isfinite(checksum):
            raise ValueError("non-finite measured loss")
    model.zero_grad(set_to_none=True)
    n = sum(b.frames for b in batches) * repeats
    return {"samples": n, "seconds": elapsed, "sps": n / elapsed, "peak_bytes": peak, "loss_sum": checksum}


def _components(model, batches, args):
    # 诊断独立执行，避免在主墙钟路径上挂钩或逐层同步。
    device = next(model.parameters()).device
    cpu_world = cpu_actions = bias_forward = bias_backward = 0.0
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    for b in batches:
        started = perf_counter()
        batch = adapt_batch(b.world)
        cpu_world += perf_counter() - started
        started = perf_counter()
        ActionBatch.pack(batch, *b.paths)
        cpu_actions += perf_counter() - started
        for group in batch.groups:
            hot = unpack_relations(group.relations.to(device), dtype)
            weights = [layer.rel_bias.weight for layer in model.encoder.layers]
            grad = torch.ones((*hot.shape[:-1], model.config.nhead), device=device, dtype=dtype)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                _sync(device)
                started = perf_counter()
                biases = [layer.rel_bias(hot) for layer in model.encoder.layers]
                _sync(device)
                bias_forward += perf_counter() - started
            started = perf_counter()
            torch.autograd.grad(biases, weights, [grad] * len(weights))
            _sync(device)
            bias_backward += perf_counter() - started
    return {
        "batch_cpu_ms": cpu_world * 1e3,
        "actions_cpu_ms": cpu_actions * 1e3,
        "bias_gemm_ms": bias_forward * 1e3,
        "bias_backward_ms": bias_backward * 1e3,
    }


def benchmark(args):
    """在相同原生决策序列上比较两代完整公开模型

    Args:
        args: CLI 解析出的 CPU/CUDA、精度、帧数、批大小和预热后重复次数等参数。

    Returns:
        固定流指纹、实际批次布局、墙钟分母、吞吐、显存与独立分项计时。
    """
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples, games, table, description = _capture(args)
    batches = [_collate(samples[i : i + args.batch_size], games) for i in range(0, len(samples), args.batch_size)]
    device = torch.device(args.device)
    report = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "dtype": args.dtype,
        "compile": args.compile,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "frames": args.frames,
        "threads": args.threads,
        "seed": args.seed,
        "embedding_sha256": table.embedding_sha256,
        "stream": description,
        "batches": [b.frames for b in batches],
        "scope": "raw bridge batch to selected joint NLL + public BCE, incl packing and H2D, no optimizer",
    }
    model = V4Model(V4ModelConfig.base(), table).to(device)
    if args.compile:
        model.enable_compile()
    report["v4"] = {
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "inference": _measure(model, batches, args, False, _v4_forward),
        "training": _measure(model, batches, args, True, _v4_forward),
    }
    # autograd.grad 的首次显式梯度调用可能加载符号形状模块，提前运行以避免计入分项。
    _components(model, batches[:1], args)
    buckets = {}
    for size in sorted(set(model.config.buckets) | set(description["bucket_counts"])):
        rows = [r for r in samples if r.bucket == size]
        measures = {"frames": len(rows), "share": len(rows) / len(samples)}
        if rows:
            parts = [_collate(rows[i : i + args.batch_size], games) for i in range(0, len(rows), args.batch_size)]
            measures.update(
                inference=_measure(model, parts, args, False, _v4_forward, repeats=1),
                training=_measure(model, parts, args, True, _v4_forward, repeats=1),
                **_components(model, parts, args),
            )
        buckets[size] = measures
    report["by_bucket_isolated"] = buckets
    report["components_one_pass_eager"] = _components(model, batches, args)
    if args.compare_gather:
        report["v4_gather_reference"] = {
            "inference": _measure(model, batches, args, False, _v4_gather),
            "training": _measure(model, batches, args, True, _v4_gather),
        }
        report["optimized_over_gather"] = {
            k: report["v4"][k]["sps"] / report["v4_gather_reference"][k]["sps"] for k in ("inference", "training")
        }
    del model
    if args.compare_v3:
        model = TcgPolicyValueNet(ModelConfig.from_yaml(CONFIG_DIR / "model_v3_base.yaml"), table).to(device)
        if args.compile:
            model.enable_compile()
        report["v3"] = {
            "parameters": model.parameter_count(),
            "inference": _measure(model, batches, args, False, _v3_forward),
            "training": _measure(model, batches, args, True, _v3_forward),
        }
        report["v4_over_v3"] = {k: report["v4"][k]["sps"] / report["v3"][k]["sps"] for k in ("inference", "training")}
    return report
