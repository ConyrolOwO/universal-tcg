"""冻结策略链窗口的完整动作、关系消融与重编号对照。"""

from __future__ import annotations

from dataclasses import replace
from math import comb
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.features.batch import FEAT4_COLUMNS


def split_paths(packed):
    """按原生 CSR 边界拆出完整动作，保留全部指针与费用

    Args:
        packed: 包含 symbols 和 offsets 的规范路径数组。

    Returns:
        逐叶符号数组列表。
    """
    return [packed["symbols"][a:b] for a, b in zip(packed["offsets"][:-1], packed["offsets"][1:], strict=True)]


def load_frame(path: Path):
    """读取离线帧的公开观察、序列和掩码

    Args:
        path: 由 save_frame 写出的 NPZ 文件。

    Returns:
        观察表、完整叶 CSR、前缀掩码 CSR 和动作名称。
    """
    with np.load(path, allow_pickle=False) as buf:
        obs, seqs, masks = (
            {k[len(prefix) :]: buf[k] for k in buf if k.startswith(prefix)} for prefix in ("obs_", "seq_", "mask_")
        )
        obs["abi"] = str(obs["abi"].item())
        return obs, seqs, masks, buf["action_names"].tolist()


def action_names(obs, seqs, cards):
    """生成含动词、实体指针与参数的可读动作名

    Args:
        obs: 单帧公开观察。
        seqs: 规范完整叶。
        cards: 与规则包对齐的卡牌目录。

    Returns:
        与原生叶顺序相同的名称列表。
    """
    verbs = (
        "Stop Pass EndTurn AcceptOrPay DeclineOrSkip Play PlayAlt1 PlayAlt2 HideOrSet RevealOrFlip Move Attack "
        "Block EquipOrAttach ChangeStance Activate1 Activate2 Activate3 ResourceTap ResourceRecycle PaySacOrDiscard "
        "SelectTarget MulliganSwap ChooseSet ChooseOrder ChooseAllocate Mode1 Mode2 Mode3 Mode4 Reserved0 Reserved1"
    ).split()
    result = []
    for path in split_paths(seqs):
        name = []
        for kind, value, _, _ in path[:-1].tolist():
            if kind == 1:
                raw = int(obs["token_header"][value, 4])
                name.append(f"#{value} {cards[raw]}" if raw >= 0 else f"#{value}")
            else:
                name.append(verbs[value] if kind == 0 else str(value))
        result.append(" ".join(name))
    return result


def save_frame(path, obs, seqs, masks, names):
    """将公开观察与原生合法掩码存为不含 pickle 的压缩包

    Args:
        path: 目标 NPZ 路径。
        obs: 单帧公开观察。
        seqs: 原生完整叶。
        masks: 逐前缀合法掩码。
        names: 与各叶对齐的名称。
    """
    fields = {
        prefix + k: v
        for prefix, data in (("obs_", obs), ("seq_", seqs), ("mask_", masks))
        for k, v in data.items()
        if k != "exhaustive"
    }
    np.savez_compressed(path, **fields, action_names=np.array(names))


def ablate(obs, relation=None, *, ordered=False, numeric=False):
    """准备关系、有序边与节点冗余标记的独立或联合消融

    Args:
        obs: 完整单帧公开观察。
        relation: target、score、both、all 或 None。
        ordered: 是否移除有序目标边。
        numeric: 是否清除节点的两项冗余标记。

    Returns:
        新观察字典，保留原始关系供适配器先完成完整性验证。
    """
    out = dict(obs)
    clear = {None: 0, "target": 3 << 6, "score": 3 << 10, "both": (3 << 6) | (3 << 10), "all": 65535}[relation]
    if clear:
        out["_ablate_mask"] = 65535 ^ clear
    if ordered:
        out["ordered_targets"] = obs["ordered_targets"][:0]
    if numeric:
        out["entity_dyn"] = obs["entity_dyn"].copy()
        for col in ("incoming_chain_target_count", "is_scoring_or_win_trigger"):
            out["entity_dyn"][:, FEAT4_COLUMNS["entity_dyn"].index(col)] = 0
    return out


def permute_unordered(obs, seqs, masks, seed):
    """在各无序区内重编号并同步替换所有侧表和动作指针

    Args:
        obs: 单帧公开观察。
        seqs: 完整叶。
        masks: 每步合法掩码。
        seed: 重编号随机种子。

    Returns:
        重编号的三组数组和发生变化的实体数。
    """
    n = len(obs["token_header"])
    if len(obs["frames"]) != 1:
        raise ValueError("仅支持完整单帧")
    h = obs["token_header"]
    rel = obs["rel_bitmask_u16"].reshape(n, n)
    groups = {}
    for i in np.flatnonzero((h[:, 0] == 10) & (h[:, 2] == 0)):
        zones = tuple(np.flatnonzero(rel[i] & 1).tolist())
        groups.setdefault(zones, []).append(i)
    new_to_old = np.arange(n)
    rng = np.random.default_rng(seed)
    for ids in groups.values():
        new_to_old[ids] = rng.permutation(ids)
    old_to_new = np.argsort(new_to_old)
    out = dict(obs)
    for k in ("token_header", "entity_dyn"):
        out[k] = obs[k][new_to_old]
    out["rel_bitmask_u16"] = rel[np.ix_(new_to_old, new_to_old)].reshape(-1)
    refs = {
        "history_event": (0,),
        "quotes": (0,),
        "activation_quotes": (0,),
        "cost_modifiers": (0, 2),
        "already_selected_order": (0,),
        "produced_energy": (0,),
        "ordered_targets": (1, 4),
        "page_keys": (2,),
        "global": (8,),
    }
    for key, columns in refs.items():
        out[key] = obs[key].copy()
        for col in columns:
            valid = out[key][:, col] >= 0
            out[key][valid, col] = old_to_new[out[key][valid, col].astype(int)]
    # 改变页内排列，同步保持唯一归属；单页及跨页的原始页边界不动。
    for _, start, length, _ in out["pages"].astype(int):
        rows = out["page_keys"][start : start + length]
        idx = np.flatnonzero(h[new_to_old[rows[:, 2].astype(int)], 0] == 10)
        if len(idx) > 1:
            rows[idx] = rows[idx][rng.permutation(len(idx))]

    def remap(data):
        new = dict(data)
        symbols = data["symbols"].copy()
        ptr = symbols[:, 0] == 1
        symbols[ptr, 1] = old_to_new[symbols[ptr, 1].astype(int)]
        new["symbols"] = symbols
        return new

    return out, remap(seqs), remap(masks), int(np.count_nonzero(new_to_old != np.arange(n)))


@torch.inference_mode()
def score_frame(model, obs, seqs, masks):
    """计算完整合法叶的 FP32 联合对数概率和公开胜率

    Args:
        model: 冻结的公开模型。
        obs: 原生或消融观察。
        seqs: 完整规范动作。
        masks: 完整合法前缀掩码。

    Returns:
        逐叶联合 log π 与本席公开胜率。
    """
    device = next(model.parameters()).device
    batch = adapt_batch(obs, device=device, config=model.config)
    if "_ablate_mask" in obs:
        keep = obs["_ablate_mask"]
        cross = batch.cross_relations.clone()
        cross[:, 3] &= keep
        batch = replace(
            batch,
            groups=tuple(replace(g, relations=g.relations.to(torch.int32).bitwise_and(keep)) for g in batch.groups),
            cross_relations=cross,
        )
    world = model.encode(batch)
    lp = model.decoder.score_sequences(world, seqs, np.array([0, len(seqs["offsets"]) - 1]), masks).log_pi.float()
    if abs(float(lp.logsumexp(0))) > 2e-4:
        raise ValueError("完整动作概率质量异常")
    return lp.cpu().numpy(), float(world.v_pub_logit.float().sigmoid().item())


def contrast(logp, seqs, obs):
    """比较施放反应与 Pass 的概率，并单列资源微动作

    Args:
        logp: 完整动作的联合对数概率。
        seqs: 规范动作路径。
        obs: 原始有序目标链接所在的观察。

    Returns:
        反应概率、对数赔率、最高概率完整叶及各组原生索引。
    """
    paths = split_paths(seqs)
    roots = np.array([int(p[0, 1]) for p in paths])
    react = np.isin(roots, [5, 6, 7, 9, 15, 16, 17])
    passed = roots == 1
    lp = np.asarray(logp, dtype=float)
    odds = (
        float(np.logaddexp.reduce(lp[react]) - np.logaddexp.reduce(lp[passed]))
        if react.any() and passed.any()
        else None
    )
    targets = sorted(set(int(i) for i in obs["ordered_targets"][:, 4]))
    # 仅计入响应动作中实际绑定到当前链目标的指针。
    hit = [idx for idx, p in enumerate(paths) if react[idx] and any(int(t[1]) in targets for t in p[1:] if t[0] == 1)]
    return {
        "log_odds": odds,
        "react_mass": float(np.exp(lp[react]).sum()),
        "target_mass": float(np.exp(lp[hit]).sum()),
        "top_leaf": int(lp.argmax()),
        "react_indices": np.flatnonzero(react).tolist(),
        "pass_indices": np.flatnonzero(passed).tolist(),
    }


def label_paired(deltas, *, fixed_holdout=False):
    """用配对不一致概率的同时区间确定胜率差符号

    Args:
        deltas: 各配对终局胜负差，取值为 −1、0、1。
        fixed_holdout: 是否使用独立固定样本的单次观察置信规则。

    Returns:
        配对均值、置信区间、样本数及正负或未定标签。
    """

    d = np.asarray(deltas, dtype=int)
    if not len(d) or not np.isin(d, [-1, 0, 1]).all():
        raise ValueError("须输入非空配对胜负差")
    # 三次观察进行 alpha spending。对非零概率与其条件胜出概率各建一个精确区间。
    # 两者乘积界定 E[D]，同分结果不被误当作不利事件。
    alpha = 0.05 if fixed_holdout else {8: 0.01, 32: 0.01, 64: 0.03}.get(len(d), 0.01)

    def lower(k, n, tail):
        if k == 0:
            return 0.0
        low, high = 0.0, 1.0
        for _ in range(55):
            mid = (low + high) / 2
            prob = sum(comb(n, j) * mid**j * (1 - mid) ** (n - j) for j in range(k, n + 1))
            if prob < tail:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    def limits(k, n, alpha_part):
        return lower(k, n, alpha_part / 2), 1 - lower(n - k, n, alpha_part / 2)

    count = int((d != 0).sum())
    # 固定留出优先检验不一致对的方向，少量误差预算仅用于界定覆盖率。
    q_share = 0.05 if fixed_holdout else 0.5
    rate = limits(count, len(d), alpha * q_share)
    conditional = limits(int((d > 0).sum()), count, alpha * (1 - q_share)) if count else (0.0, 1.0)
    endpoints = [r * (2 * p - 1) for r in rate for p in conditional]
    lo, hi = min(endpoints), max(endpoints)
    return {
        "n": len(d),
        "delta": float(d.mean()),
        "lo": lo,
        "hi": hi,
        "label": "positive" if lo > 0 else "negative" if hi < 0 else "uncertain",
    }


def greedy_leaf(probs, seqs):
    """按前缀汇总完整概率质量，复原逐 token 贪心动作

    Args:
        probs: 同一完整根的动作概率。
        seqs: 同一原生顺序的规范动作叶。

    Returns:
        选中完整动作的原生索引，并列沿用第一次出现顺序。
    """
    paths = split_paths(seqs)
    candidates = list(range(len(paths)))
    step = 0
    while len(candidates) > 1:
        groups = {}
        for i in candidates:
            groups.setdefault(tuple(paths[i][step]), []).append(i)
        candidates = max(groups.values(), key=lambda group: sum(float(probs[i]) for i in group))
        step += 1
    return candidates[0]
