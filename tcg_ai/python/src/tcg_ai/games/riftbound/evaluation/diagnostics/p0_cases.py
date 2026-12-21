"""V5 离线诊断的可复现 T5 起点与冻结网络读数。"""

import csv
import json

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.models.config import FEAT4_ABI_VERSION
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, score_frame, split_paths

OUT = lib.ROOT / "target/v5-p0-feasibility"
CSV = lib.DATA_ROOT / "replays/riftbound/V5_剑圣独守与禁忌荒原_配对诊断_20261212.csv"
WASTE = "forbidding-waste"
YI = "master-yi-tempered"
RIVEN = "riven-deserter"
DECKS = lib.DEFAULT_DECKS_DIR
RUNS = lib.DATA_ROOT / "runs/riftbound"


def write_json(name, data):
    """以 UTF-8 写入本地实验目录。"""
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def read_json(name):
    """从实验目录读回实验数据。"""
    return json.loads((OUT / name).read_text(encoding="utf8"))


def load_model(ext, anchor=False, device="cpu"):
    """加载指定权重，校验卡表并恢复 l1_local 的快照路径。"""
    prev = lib.SNAPS
    lib.SNAPS = RUNS / ("stage2_v45_fresh" if anchor else "stage2_v45_relay_u12k") / "snapshots"
    try:
        return lib.frozen_model(lib.world_pool(ext, 1), 12000 if anchor else 2000, device)
    finally:
        lib.SNAPS = prev


def env(ext, count=1, variant="base", fold=False):
    """构造开表环境。反事实副本仅替换指定战场，不改变其他牌和种子。"""
    decks = DECKS
    if variant != "base":
        decks = OUT / "decks" / variant
        decks.mkdir(parents=True, exist_ok=True)
        for file in DECKS.glob("*.json"):
            dest = decks / file.name
            raw = file.read_text(encoding="utf8")
            if file.name == "manila-riven.json":
                raw = raw.replace(f"riftbound:{variant}", f"riftbound:{WASTE}")
            if not dest.exists() or dest.read_text(encoding="utf8") != raw:
                dest.write_text(raw, encoding="utf8")
    return ext.Feat4EnvPool(
        str(lib.DEFAULT_PACK_PATH), str(decks), count, known_to_viewer=True, fold_equivalent_runes=fold
    )


def frame(pool):
    """提取单个活动槽的请求、原生路径与可读名，唯一动作也保留原生编码。"""
    b = pool.observe_and_legal_batch([0], limit=4096)
    if len(b["forced_slots"]):
        p = b["forced_paths"][0]
        return pool.observe(), [list(map(list, p))], ["Pass" if p[0][1] == 1 else "forced"], b
    o = b["observation"]
    o["abi"] = FEAT4_ABI_VERSION
    seq = b["sequences"]
    names = [n.replace("riftbound:", "") for n in action_names(o, seq, pool.card_ids)]
    return o, [p.tolist() for p in split_paths(seq)], names, b


def capture(pool, seed, field, model):
    """逐步强制占场、施法和落点，记录决策前读数与独立原生轨迹。"""
    pool.reset([(14, 31, seed)], first_seat=0)
    history = []
    trace = []
    probs = {}
    for _ in range(40):
        o, paths, names, b = frame(pool)
        req = int(o["frames"][0, 1])
        if o["global"][0, 0] < 5:
            i = next((j for j, n in enumerate(names) if n.startswith("Play") and (YI in n or RIVEN in n)), 0)
            history.append(paths[i])
            pool.step([(0, paths[i])])
            continue
        if req in (7, 13, 15, 18, 19, 20):
            lp, v = score_frame(model, o, b["sequences"], b["masks"])
            probs[f"v{req}"] = v
            probs[f"top{req}"] = names[int(lp.argmax())]
            if req == 20:
                probs["score"] = o["global_player"][:, 1].tolist()
                assert probs["score"] == [1, int(field == WASTE)], (field, seed, probs)
                break
        if len(names) == 1:
            indices = [0]
        elif req == 7:
            indices = [j for j, n in enumerate(names) if n.startswith("Move") and field in n]
        elif req == 13:
            indices = [j for j, n in enumerate(names) if n.startswith("Play ") and "charm" in n]
        elif req == 15:
            indices = [j for j, n in enumerate(names) if field in n]
        else:
            indices = [names.index("Pass")]
        if not indices:
            raise ValueError((seed, field, req, names))
        if req in (7, 13, 15):
            probs[f"p{req}"] = float(np.exp(lp[indices]).sum())
            probs[f"hit{req}"] = int(lp.argmax() in indices)
        trace.append({"req": req, "names": names, "actions": paths, "targets": [paths[j] for j in indices]})
        pool.step([(0, paths[indices[0]])])
    assert [t["req"] for t in trace] == list(range(7, 20))
    return {"seed": seed, "setup": [14, 31, seed], "history": history, "trace": trace, **probs}


@torch.inference_mode()
def main():
    """重建基线与反事实并逐帧交叉验证旧 CSV。"""
    torch.set_num_threads(3)
    ext = lib.local_bridge()
    with CSV.open(encoding="utf-8-sig") as f:
        src = list(csv.DictReader(f))
    pools = {k: env(ext, variant=k) for k in sorted({"base", *(r["field"] for r in src)})}
    for anchor in (False, True):
        model = load_model(ext, anchor)
        cases = []
        errors = []
        for row in src:
            for waste in [False, True] if int(row["primary_pair"]) else [False]:
                variant = row["field"] if waste else "base"
                field = WASTE if waste else row["field"]
                c = capture(pools[variant], int(row["seed"]), field, model)
                c.update(variant=variant, primary=int(row["primary_pair"]), field=field)
                if anchor:
                    for k, ref in [
                        (7, "initial"),
                        (13, "after_claim"),
                        (15, "destination"),
                        (19, "combat"),
                        (20, "resolved"),
                    ]:
                        errors.append(abs(c[f"v{k}"] - float(row[("waste" if waste else "base") + "_v_" + ref])))
                cases.append(c)
        name = "anchor" if anchor else "relay"
        print(name, len(cases), "max_abs", max(errors, default=0), cases[0]["p13"], flush=True)
        write_json(f"{name}_cases.json", cases)
        with (OUT / f"{name}_pure.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(
                f, [k for k in cases[0] if k not in ("trace", "history", "setup")], extrasaction="ignore"
            )
            w.writeheader()
            w.writerows(cases)
        if anchor:
            assert max(errors) < 2e-5, max(errors)


if __name__ == "__main__":
    main()
