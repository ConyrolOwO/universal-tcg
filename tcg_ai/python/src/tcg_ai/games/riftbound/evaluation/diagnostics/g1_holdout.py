"""冻结跨卡族干预对，每折整族留出，预测时不提供引擎标签或副本编号。"""

import json
from collections import Counter
from itertools import product

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import load_frame, save_frame
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_data import HOLD, Assets, dump, frame, make_pool

# 仅生成离线评测板，卡号、战场和结果均未传入网络或搜索配置。
FAMILIES = {
    "poro": ("veteran-poro", "pouty-poro"),
    "legion": ("legion-rearguard", "legion-quartermaster"),
    "monk": ("gust-monk", "kinkou-monk"),
    "vanguard": ("vanguard-captain", "vanguard-attendant"),
    "guardian": ("sunlit-guardian", "crescent-guardian"),
    "scout": ("navori-scout", "sai-scout"),
}


def position(pool, spec):
    """生成额外单位并施加有时限的战力修正。随后只读取规则签发的真实请求。"""
    attacker = "riftbound:" + spec["attacker"]
    defender = "riftbound:" + spec["defender"]
    base = list(
        pool.diagnostic_combat(
            pool.deck_ids.index(spec["deck"]),
            spec["seed"],
            spec["site"],
            attacker,
            [defender] * spec["count"],
            spec["bonus"],
        )
    )
    f = frame(pool)
    hdr = f.obs["token_header"]
    fields = np.flatnonzero(hdr[:, 0] == 4).tolist()
    field = fields[spec["site"]]
    candidates = [j for j, p in enumerate(f.paths) if p[0][1] == 10 and p[1][1] == field]
    if len(candidates) != 1:
        raise ValueError((spec, f.names))
    j = candidates[0]
    # 场上物件在手牌之前。按棋盘区域限定检索，不能误拿手牌里的同名牌。
    end = int(np.flatnonzero(hdr[:, 0] == 5)[0])
    entities = [
        next(k for k in range(end) if hdr[k, 0] == 10 and hdr[k, 4] >= 0 and pool.card_ids[hdr[k, 4]] == name)
        for name in (attacker, defender)
    ]
    result = pool.collect_consequence(0, f.paths[j], entities=entities, battlefield=field)
    if not result["mask"]["combat"] or not result["battle"]:
        raise ValueError(("no deterministic battle", spec, result["reason"]))
    row = dict(
        spec=spec,
        base=base,
        battlefield=pool.card_ids[hdr[field, 4]],
        scores=f.obs["global_player"][:, 1].tolist(),
        index=j,
        wire=f.paths[j],
        reason=result["reason"],
        labels=result["labels"],
        mask=result["mask"],
        might=result["battle"]["might"],
    )
    return row, f


def pairs(pool):
    """先测零修正战力差，再在两侧各偏移一点，所有样本以引擎战斗记录为准。"""
    for family, (left, right) in FAMILIES.items():
        for reverse, count, site in product((0, 1), (1, 2), (0, 1)):
            a, d = (right, left) if reverse else (left, right)
            spec = dict(deck="budapest-ornn", seed=83, attacker=a, defender=d, count=count, site=site, bonus=0)
            base, _ = position(pool, spec)
            offset = base["might"][1] - base["might"][0]
            pair = []
            for shift in (-1, 1):
                row, f = position(pool, {**spec, "bonus": offset + shift})
                row.update(family=family, pair=f"{family}-{reverse}-{count}-{site}")
                pair.append((row, f))
            neg, pos = [r for r, _ in pair]
            assert (neg["labels"]["combat"], pos["labels"]["combat"]) == (1, 3)
            assert neg["battlefield"] == pos["battlefield"] and neg["scores"] == pos["scores"]
            yield from pair


def _fit(x, y, train, test):
    # 每折仅从训练族计算中心、尺度和参数。多输出岭回归，固定正则。
    a = x[train]
    c = a.mean(0)
    scale = max(1e-9, np.sqrt(np.mean(np.sum((a - c) ** 2, axis=1))))
    a = (a - c) / scale
    b = (x[test] - c) / scale
    mean = y[train].mean(0)
    return mean + (b @ a.T) @ np.linalg.solve(a @ a.T + 0.1 * np.eye(len(a)), y[train] - mean)


def readout(rows, features):
    """六折整族外推。首战二分类覆盖全体，联合标签只使用完全有效的子集。"""
    x = np.asarray(features, dtype=np.float64)
    groups = np.array([r["family"] for r in rows])
    labels = [r["labels"] for r in rows]
    valid = np.array([all(np.all(v) for v in r["mask"].values()) for r in rows])
    y = np.asarray([[int(r["combat"] == 3), *r["alive"], *np.eye(3)[r["control"]], *r["score"]] for r in labels])
    predictions = np.zeros_like(y)
    joint = np.zeros(len(y), dtype=bool)
    for held in sorted(set(groups)):
        test = groups == held
        predictions[test, :1] = _fit(x, y[:, :1], ~test, test)
        predictions[test, 1:] = _fit(x, y[:, 1:], (~test) & valid, test)
        # 联合分类只从训练折观察过的结果中选最近者。以固定顺序打破同分，
        # 避免把两个 0.5 都向下取整，凭空预测双方都死亡。
        possible = np.unique(y[(~test) & valid], axis=0)
        d2 = np.square(predictions[test, None, :] - possible[None, :, :]).sum(2)
        joint[test] = (possible[d2.argmin(1)] == y[test]).all(1)
    correct = (predictions[:, 0] > 0.5) == y[:, 0]
    independent = (
        correct
        & ((predictions[:, 1:3] > 0.5) == y[:, 1:3]).all(1)
        & (predictions[:, 3:6].argmax(1) == y[:, 3:6].argmax(1))
        & (np.rint(predictions[:, 6:]) == y[:, 6:]).all(1)
    )
    rank = predictions[1::2, 0] - predictions[::2, 0]
    return dict(
        combat=int(correct.sum()),
        n=len(x),
        combat_acc=float(correct.mean()),
        joint=int(joint[valid].sum()),
        complete=int(valid.sum()),
        joint_acc=float(joint[valid].mean()),
        independent_joint=int(independent[valid].sum()),
        pair_rank=int((rank > 1e-9).sum()),
        ties=int((abs(rank) <= 1e-9).sum()),
        pairs=len(rank),
        by_family={g: float(correct[groups == g].mean()) for g in sorted(set(groups))},
        predictions=predictions.tolist(),
    )


def _baseline(rows):
    fields = sorted({r["battlefield"] for r in rows})
    return [[*r["scores"], *(int(r["battlefield"] == f) for f in fields)] for r in rows]


@torch.inference_mode()
def evaluate(ext, net, *, freeze=False):
    """用原生引擎重建冻结输入，逐项验证标注与指针后重测公开纯网。"""
    pool = make_pool(ext, closed=True, privileged=True, deck=net.config.use_deck_summary)
    if freeze:
        (HOLD / "frames").mkdir(parents=True, exist_ok=True)
        items = list(pairs(pool))
        rows = [row for row, _ in items]
        dump(HOLD / "manifest.json", rows)
        for i, (_, f) in enumerate(items):
            save_frame(HOLD / "frames" / f"{i:03}.npz", f.obs, f.seqs, f.masks, f.names)
    else:
        rows = json.loads((HOLD / "manifest.json").read_text(encoding="utf8"))
        items = []
        for i, row in enumerate(rows):
            fresh, f = position(pool, row["spec"])
            assert all(row[k] == v for k, v in fresh.items())
            obs, seqs, masks, names = load_frame(HOLD / "frames" / f"{i:03}.npz")
            assert names == f.names
            # 外挂的己方副本表只供构筑开关组使用。固定列、全路径和掩码逐项比对。
            for src, rebuilt in ((obs, f.obs), (seqs, f.seqs), (masks, f.masks)):
                assert set(src) == set(rebuilt) - {"exhaustive", "own_pool"}
                for k, v in src.items():
                    assert np.array_equal(v, rebuilt[k]), (i, k)
            items.append((row, f))
    zs = []
    for row, f in items:
        s = net.score_actions(*f.inputs(net), return_stop=True)
        zs.append(s.z_a[row["index"]].cpu().numpy())
    features = np.stack(zs)
    if freeze:
        np.save(HOLD / "stop.npy", features, allow_pickle=False)
    return dict(
        field_score=readout(rows, _baseline(rows)),
        stop=readout(rows, features),
        reasons=dict(Counter(r["reason"] for r in rows)),
    )


def main():
    """本地冻结基线，不更新权重。"""
    torch.set_num_threads(1)
    ext = lib.local_bridge()
    assets = Assets(ext)
    result = evaluate(ext, assets.load(), freeze=True)
    rows = json.loads((HOLD / "manifest.json").read_text(encoding="utf8"))
    result["bonus_only"] = readout(rows, [[r["spec"]["bonus"]] for r in rows])
    result["bonus_count"] = readout(rows, [[r["spec"]["bonus"], r["spec"]["count"]] for r in rows])
    result["assets"] = assets.digest
    dump(HOLD / "baseline.json", result)
    for name in ("field_score", "stop", "bonus_only", "bonus_count"):
        print(name, {k: v for k, v in result[name].items() if k != "predictions"})


if __name__ == "__main__":
    main()
