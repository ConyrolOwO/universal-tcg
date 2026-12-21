"""独立冻结模型线性读出、构筑残差和公开信息审计。"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import torch
from safetensors import safe_open

from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import CARD_ID_OFFSET, compute_card_ids_sha256
from tcg_ai.games.riftbound.evaluation.diagnostics.p1 import EMB, PACK, SOURCE, WEIGHT, _capture, _save


def _load(pool):
    with safe_open(str(WEIGHT), framework="pt") as f:
        config = json.loads(f.metadata()["model_config_json"])
    config["buckets"] = tuple(config["buckets"])
    table = load_aligned_card_features(pool.card_ids, EMB, struct_features=pool.card_struct_features())
    model = V4Model(V4ModelConfig(**config), table)
    load_v4_inference_safetensors(
        WEIGHT, model, card_ids_sha256=compute_card_ids_sha256(pool.card_ids), embedding_sha256=table.embedding_sha256
    )
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def _encode(net, obs, seqs, masks, index):
    batch = adapt_batch(obs, device="cpu", config=net.config)
    world = net.encode(batch)
    zs = []
    hook = net.decoder.norm.register_forward_hook(lambda mod, args, y: zs.append(y))
    try:
        scores = net.decoder.score_sequences(world, seqs, np.array([0, len(seqs["offsets"]) - 1]), masks)
    finally:
        hook.remove()
    last = int(scores.valid[index].sum()) - 1
    assert list(seqs["symbols"][int(seqs["offsets"][index]) + last, :2]) == [0, 0]
    # 教师强制右移一位，最后一个有效位置已读入全部参数，但未读入 STOP 本身。
    z = zs[0][index, last]
    return torch.cat([z, world.h[0, 0], world.v_pub_logit, torch.tensor(obs["global_player"][:, 1])]).numpy().copy()


def _ridge(features, labels, seeds):
    # 按原始局种子划分五折，同一起点分叉不可跨折。固定 L2 系数，不由测试折调参。
    labels = np.asarray(labels, dtype=np.float64)
    x = np.asarray(features, dtype=np.float64)
    predictions = np.zeros(len(labels))
    for fold in range(5):
        test = np.array([seed % 5 == fold for seed in seeds])
        if not test.any():
            continue
        train = ~test
        centered = x - x[train].mean(axis=0)
        scale = float(np.square(centered[train]).sum(axis=1).mean())
        centered /= max(scale, 1e-10) ** 0.5
        gram = centered[train] @ centered[train].T
        mu = labels[train].mean()
        coef = np.linalg.solve(gram + 0.1 * np.eye(len(gram)), labels[train] - mu)
        predictions[test] = mu + centered[test] @ centered[train].T @ coef
    return predictions


def _metrics(scores, labels):
    pos = labels > 0
    diff = scores[pos, None] - scores[~pos][None, :]
    return {
        "n": len(scores),
        "positive": int(pos.sum()),
        "accuracy": float(np.mean((scores > 0.5) == pos)),
        "balanced_acc": float(((scores[pos] > 0.5).mean() + (scores[~pos] <= 0.5).mean()) / 2),
        "auc": float(((diff > 0).astype(float) + 0.5 * (diff == 0)).mean()),
        "brier_clipped": float(np.square(np.clip(scores, 0, 1) - labels).mean()),
    }


def _readout(data, features, labels):
    seeds = [r["seed"] for r in data]
    matrices = {
        "z": features[:, :512],
        "world": features[:, 512:1024],
        "value": features[:, 1024:1025],
        "score_only": features[:, 1025:],
    }
    result = {}
    for key, matrix in matrices.items():
        preds = _ridge(matrix, labels, seeds)
        result[key] = _metrics(preds, labels)
        if "field" in data[0]:
            result[key]["paired_order"] = float((preds[::2] > preds[1::2]).mean())
        result[key]["oof"] = preds.tolist()
    return result


def _probe(cases, case_z, chains, chain_z):
    selected = [i for i, row in enumerate(cases) if row["primary"]]
    charmed = [cases[i] for i in selected]
    # 只保留 25 对，战力、存活、控场和分差都由同一二分类变量确定。
    label = np.array([row["alive"][0] for row in charmed], dtype=int)
    assert all(
        row["might"][0] == 4 + 2 * y
        and row["alive"][1] != y
        and row["controller"] == 1 - y
        and row["scores"][1] == 1 - y
        for row, y in zip(charmed, label, strict=True)
    )
    valid = [r for r in chains if r["valid"]]
    scored = np.array([r["start"] != r["scores"] for r in valid], dtype=int)
    detail = {"charm": _readout(charmed, case_z[selected], label), "chain": _readout(valid, chain_z, scored)}
    _save("predictions", detail)
    for group in detail.values():
        for model in group.values():
            model.pop("oof")
    return detail


def _remaining_counts(original, known):
    # known 来自已确定离开未知牌库的本方原始副本，以稳定物理标识为键，同一对象跨区只扣一次。
    counts = Counter(original)
    for card, zone in known.values():
        if zone in {"outside", "known_position", "hand", "field", "grave", "banish", "return_hand", "champion"}:
            if counts[card] <= 0:
                raise ValueError("可见原始副本超过注册数")
            counts[card] -= 1
        elif zone not in {"unknown_deck", "generated"}:
            raise ValueError("身份或去向不确定，本样本不能生成构筑池")
    return +counts


def _own_inventory(obs, registered):
    # 开局换牌前无衍生物或转移，当前帧的可见行可唯一标识各张物理副本。
    if int(obs["frames"][0, 1]) < 2**32:
        raise ValueError("中盘须由原生副本台账提供数据")
    seen = {
        i: (int(h[4]), "outside")
        for i, (h, d) in enumerate(zip(obs["token_header"], obs["entity_dyn"], strict=True))
        if h[0] == 10 and d[8] == 1 and h[1] != 3 and d[9] != 1
    }
    counts = _remaining_counts(registered, seen)
    assert sum(counts.values()) == int(obs["global_player"][0, 10])
    return counts


def _vectors(net, obs, registered):
    def mean(counter):
        if not counter:
            return torch.zeros(net.config.d_model)
        idx = torch.tensor(sorted(counter))
        count = torch.tensor([counter[i] for i in sorted(counter)], dtype=torch.float32)
        return (net.encoder.tokens.project_cards(idx + CARD_ID_OFFSET) * count[:, None]).sum(0) / count.sum()

    own = _own_inventory(obs, registered)
    other = {int(i): int(c) for _, i, c in obs["opp_pool"]}
    if int(obs["frames"][0, 2]) != 0 and other:
        raise ValueError("闭表禁止传入真实对手牌表")
    return torch.stack([mean(own), mean(other)])


def _append_zero_tokens(batch):
    # 单帧单页，利用桶末尾空位加入两个参与注意力的节点。真实节点和全部合法动作指针保持不变。
    (group,) = batch.groups
    n = batch.valid.shape[1]
    assert n + 2 <= group.valid.shape[1] and group.valid[0, :n].all()
    valid = group.valid.clone()
    valid[:, n : n + 2] = True
    owners = torch.cat([group.owners, torch.tensor([[n, n], [n + 1, n + 1]])])
    group = replace(group, valid=valid, owners=owners)
    return replace(batch, groups=(group,), valid=valid[:, : n + 2])


@torch.inference_mode()
def _forward(net, frame, registered, *, gate=None, zeros=False):
    obs, seqs, masks = frame
    batch = adapt_batch(obs, device="cpu", config=net.config)
    n = batch.valid.shape[1]
    if zeros:
        batch = _append_zero_tokens(batch)
    residual = _vectors(net, obs, registered) if gate is not None else None

    def inject(module, args, result):
        update = result.clone()
        if residual is not None:
            update[:, 1:3] += gate * residual
        if zeros:
            update[:, n : n + 2] = 0
        return update

    if zeros or gate is not None:
        handle = net.encoder.tokens.register_forward_hook(inject)
        try:
            world = net.encode(batch)
        finally:
            handle.remove()
    else:
        world = net.encode(batch)
    scores = net.decoder.score_sequences(world, seqs, np.array([0, len(seqs["offsets"]) - 1]), masks)
    return torch.cat([world.v_pub_logit, scores.log_pi]).numpy()


def _registered(cards, deck):
    sections = json.loads((SOURCE / f"{deck}.json").read_text(encoding="utf8"))["deck"]["sections"]
    registered = Counter()
    for section in ("chosen_champion", "main"):
        for row in sections[section]:
            registered[cards.index(row["card_id"])] += row["count"]
    return registered


def _open_frame(pool, opponent, seed, first):
    pool.reset([(pool.deck_ids.index("budapest-06"), pool.deck_ids.index(opponent), seed)], first_seat=first)
    obs, seq, masks = _capture(pool)
    if obs["frames"][0, 0] != 0:
        assert seq["offsets"][1] == 2
        pool.step([(0, seq["symbols"][:2].tolist())])
        obs, seq, masks = _capture(pool)
    assert obs["frames"][0, 0] == 0
    return obs, seq, masks


def _difference(a, b):
    return [abs(float(a[0] - b[0])), float(np.abs(a[1:] - b[1:]).max())]


def _opening(ext, net):
    rows = []
    for public in (False, True):
        pool = ext.Feat4EnvPool(str(PACK), str(SOURCE), 1, known_to_viewer=public)
        registered = _registered(pool.card_ids, "budapest-06")
        for seed in range(100, 120):
            for first in (0, 1):
                ref = _open_frame(pool, "budapest-05", seed, first)
                baseline = _forward(net, ref, registered)
                gated = _forward(net, ref, registered, gate=0.0)
                active = _forward(net, ref, registered, gate=1.0)
                tokens = _forward(net, ref, registered, zeros=True)
                assert np.array_equal(baseline, gated)
                for opp in ("manila-09", "manila-12", "shanghai-03"):
                    frame = _open_frame(pool, opp, seed, first)
                    for a, b in zip(ref, frame, strict=True):
                        for key in a:
                            if public and key == "opp_pool":
                                continue
                            assert np.array_equal(a[key], b[key]), key
                    result = _forward(net, frame, registered, gate=1.0)
                    if not public:
                        assert np.array_equal(active, result)
                    rows.append(
                        {
                            "seed": seed,
                            "first": first,
                            "open": public,
                            "opponent": opp,
                            "gate0": _difference(baseline, gated),
                            "two_zeros": _difference(baseline, tokens),
                            "swap_gate1": _difference(active, result),
                        }
                    )
    _save("opening", rows)
    return {
        mode: {
            key: np.max([r[key] for r in rows if r["open"] == flag], axis=0).tolist()
            for key in ("gate0", "two_zeros", "swap_gate1")
        }
        for mode, flag in (("closed", False), ("open", True))
    }
