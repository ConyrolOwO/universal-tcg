"""闭表 V5 推理教师。独立确定化，整根回退，按同一候选聚合四世界。"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors
from tcg_ai.common.evaluation.arena import _pick_step_greedy
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK
from tcg_ai.common.feat4 import V4Model, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training.runtime import ROOT, bridge, inference_config

RULES = Feat4Rules(True, True, 2, True)
TAUS = (0.025, 0.05, 0.10)
CAP = 128


def _pool(ext, size):
    pool = ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(DEFAULT_DECKS),
        size,
        known_to_viewer=False,
        enable_privileged=False,
        use_deck_summary=False,
        **RULES.pool_kwargs(),
    )
    RULES.check_pool(pool)
    return pool


def _load(snapshot, device):
    dll = Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True)
    if dll.is_relative_to(ROOT / "crates"):
        raise ValueError("要求独立构建目录")
    ext = bridge(training=False)
    if Path(ext.__file__).resolve() != dll or not hasattr(ext.Feat4EnvPool, "restricted_forks"):
        raise RuntimeError("需显式加载受限推理扩展")
    cfg = inference_config(snapshot)
    if cfg.use_deck_summary:
        raise ValueError("禁止构筑摘要")
    pool = _pool(ext, 1)
    table = load_aligned_card_features(
        pool.card_ids, DEFAULT_EMB, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    model = V4Model(cfg, table)
    load_v4_inference_safetensors(
        snapshot,
        model,
        card_ids_sha256=compute_card_ids_sha256(pool.card_ids),
        embedding_sha256=table.embedding_sha256,
    )
    return ext, model.requires_grad_(False).eval().to(device)


def _seed(namespace, ordinal, request):
    # 探针与真实牌局的随机种子分开。只传独立试验序号与公开请求号。
    text = f"closed-v1/{namespace}/{ordinal}/{request}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


@dataclass
class _Root:
    slot: int
    seat: int
    request: int
    kind: str
    paths: list
    logp: np.ndarray
    a: int
    reason: str = ""
    values: np.ndarray | None = None
    fingerprints: tuple = ()
    terminals: int = 0
    switched: int = 0
    look_ms: float = 0.0
    batch_width: int = 0

    @property
    def heads(self):
        """返回各动作首动词"""
        return [int(p[0][1]) for p in self.paths]

    def select(self, mode, tau=0.05, guard=True):
        """按对照组取得动作下标

        Args:
            mode: A 逐符号，B 联合先验，C 公开价值，D 融合。
            tau: 胜率尺度温度。
            guard: 是否保护逐符号首选让过。

        Returns:
            当前路径下标。
        """
        if mode == "A" or self.values is None:
            return self.a
        if mode == "B":
            return int(self.logp.argmax())
        if mode == "C":
            return int(self.values.mean(axis=0).argmax())
        if mode != "D":
            raise ValueError(mode)
        k = int(_fusion(self.logp, self.values, tau).argmax())
        if (
            guard
            and self.heads[self.a] == 1
            and self.heads[k] != 1
            and not (self.values[:, k] > self.values[:, self.a]).all()
        ):
            return self.a
        return k


def _fusion(logp, values, tau):
    if tau <= 0 or values.shape != (4, len(logp)) or not np.isfinite(values).all():
        raise ValueError("不完整的四世界评估或温度无效")
    q = values.mean(axis=0, dtype=np.float32)
    z = logp + (q - q.max()) / np.float32(tau)
    mass = np.exp(z - z.max())
    return mass / mass.sum()


@torch.inference_mode()
def _policy(pool, slots, model, device, limit=4096, *, bf16=True):
    batch = pool.observe_and_legal_batch(slots, limit=limit)
    if batch["errors"]:
        raise ValueError(batch["errors"])
    forced = dict(zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True))
    ids = batch["model_slots"].tolist()
    if not ids:
        return forced, []
    obs = batch["observation"]
    if obs["opp_pool"].size:
        raise RuntimeError("闭表出现对手牌池")
    tensors = adapt_batch(obs, device=device, config=model.config)
    seq = batch["sequences"]
    syms, offsets = seq["symbols"], seq["offsets"]
    frames = batch["frame_offsets"]
    roots = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
        encoded = model.encode(tensors)
        if int(frames[-1]):
            scores = model.decoder.score_sequences(encoded, seq, frames, batch["masks"])
            cpu = torch.cat((scores.log_pi[:, None], scores.log_p_t), dim=1).float().cpu().numpy()
        for j, (slot, kind) in enumerate(zip(ids, pool.restricted_windows(ids), strict=True)):
            seat, req = map(int, obs["frames"][j, :2])
            if not batch["exhaustive"][j]:
                single = encoded.select(torch.tensor([j], device=device))
                choices = beam_search(
                    model.decoder, single, lambda ps, s=slot: pool.prefix_masks([(s, p) for p in ps]), 1
                )
                path = max(choices, key=lambda x: x[1])[0]
                roots.append(_Root(slot, seat, req, kind, [path], np.empty(0), 0, "incomplete"))
                continue
            lo, hi = map(int, frames[j : j + 2])
            a = _pick_step_greedy(syms, offsets, cpu[:, 1:], lo, hi)
            logp = cpu[lo:hi, 0].copy()
            if not np.isclose(np.exp(logp).sum(), 1.0, atol=2e-5):
                raise ValueError("完整路径先验未归一")
            paths = [syms[int(offsets[k]) : int(offsets[k + 1])].tolist() for k in range(lo, hi)]
            root = _Root(slot, seat, req, kind, paths, logp, a)
            if kind in {"chain", "battle"} and (1 not in root.heads or not any(5 <= v <= 17 for v in root.heads)):
                root.kind = "other"
            if hi - lo > CAP:
                root.reason = "width"
            roots.append(root)
    return forced, roots


def _aligned_rollout(pool, roots, seeds, paths):
    forks, offsets, fingerprints, errors = pool.restricted_forks(
        [r.slot for r in roots], seeds, [len(p) for p in paths]
    )
    actions = []
    pos = 0
    for i, (root, group, error) in enumerate(zip(roots, paths, errors, strict=True)):
        count = offsets[i + 1] - offsets[i]
        if error is not None:
            if count:
                raise RuntimeError("失败根包含部分世界")
            root.reason = error
            continue
        if count != 4 * len(group) or offsets[i] != len(actions):
            raise RuntimeError("世界与动作索引错位")
        root.fingerprints = tuple(fingerprints[pos : pos + 4])
        pos += 4
        actions.extend(enumerate(group * 4, start=offsets[i]))
    if pos != len(fingerprints):
        raise RuntimeError("世界指纹错位")
    return forks, offsets, actions


@torch.inference_mode()
def _look(pool, roots, seeds, model, device, *, bf16=True, audit_digest=None):
    if not roots:
        return
    start = perf_counter()
    if any(r.reason or r.values is not None or len(r.paths) > CAP for r in roots):
        raise ValueError("前瞻只接受尚未展开的完整根")
    forks, offsets, actions = _aligned_rollout(pool, roots, seeds, [r.paths for r in roots])
    if actions:
        winners, errors, folded = forks.step_resilient_and_fold_forced(actions, max_forced=64)
        live = []
        index = {}
        values = np.full(len(actions), np.nan, np.float32)
        for i, root in enumerate(roots):
            for row in range(offsets[i], offsets[i + 1]):
                if errors[row] is not None or folded[row] >= 64:
                    root.reason = errors[row] or "forced_limit"
                elif winners[row] is None:
                    live.append(row)
                    index[row] = root
                else:
                    values[row] = float(winners[row] == root.seat)
                    root.terminals += 1
        for start_row in range(0, len(live), 128):
            rows = live[start_row : start_row + 128]
            obs = forks.observe_for_slots(rows)
            if obs["opp_pool"].size or obs["slot_ids"].tolist() != rows:
                raise RuntimeError("后继表可见性或顺序异常")
            if audit_digest is not None:
                for key, val in sorted(obs.items()):
                    if isinstance(val, np.ndarray):
                        audit_digest.update(key.encode())
                        audit_digest.update(val.tobytes())
            tensors = adapt_batch(obs, device=device, config=model.config)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
                prob = model.encode(tensors).v_pub_logit.float().sigmoid().flatten().cpu().numpy()
            for row, actor, v in zip(rows, obs["frames"][:, 0], prob, strict=True):
                r = index[row]
                flipped = int(actor) != r.seat
                r.switched += int(flipped)
                values[row] = 1.0 - v if flipped else v
        for i, root in enumerate(roots):
            if not root.reason:
                matrix = values[offsets[i] : offsets[i + 1]].reshape(4, len(root.paths))
                if np.isfinite(matrix).all():
                    root.values = matrix.copy()
                else:
                    root.reason = "nonfinite"
    elapsed = (perf_counter() - start) * 1000
    for root in roots:
        root.look_ms = elapsed
        root.batch_width = len(roots)
