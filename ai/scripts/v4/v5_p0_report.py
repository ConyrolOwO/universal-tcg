"""汇总 V5 开发矩阵与配对续局。每次检查所有分母，防止使用部分分片。"""

import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

OUT = Path(__file__).resolve().parents[3] / "target/v5-p0-feasibility"
GROUPS = ["A", "B", "C1", "C2", "D1", "D2", "D1+", "D2+"]


def read(name):
    """读取已完成的离线数据。"""
    return json.loads((OUT / name).read_text(encoding="utf8"))


def paired(rows):
    """按原起点种子取交集，剔除 8 个同时影响费用的战场。"""
    base = {r["seed"]: r for r in rows if r["variant"] == "base"}
    wast = {r["seed"]: r for r in rows if r["variant"] != "base"}
    assert len(base) == 33 and len(wast) == 25
    return [(base[i], r) for i, r in sorted(wast.items())]


def csv_out(name, rows):
    """将嵌套记录以标准 JSON 单元格写入 CSV。"""
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def med(rows, k):
    """计算成功样本上的中位数，缺失与零次分开报告。"""
    valid = [r[k] for r in rows if r[k] is not None]
    return median(valid) if valid else None


def pure():
    """汇总 33 个普通场与 25 个配对的概率和估值差。"""
    result = []
    free = read("free.json")
    for name in ["anchor", "relay"]:
        rows = read(name + "_cases.json")
        pairs = paired(rows)
        normal = [r for r in rows if r["variant"] == "base"]
        assert len(normal) == 33
        result.append(
            dict(
                name=name,
                p1=normal[0]["p13"],
                move=sum(r["hit7"] for r in normal),
                cast=sum(r["hit13"] for r in normal),
                free=sum(r["charm"] for r in free if r["anchor"] == (name == "anchor")),
                prob=[[100 * median(r[s][k] for r in pairs) for s in (0, 1)] for k in ("p13", "p15")],
                gaps=[100 * median(a[k] - b[k] for a, b in pairs) for k in ("v7", "v13", "v15", "v19", "v20")],
            )
        )
    return result


def compare(matrix, req, group, q, rates):
    """分开统计根、树内、严格前缀和最终实选的不同分母。"""
    part = [r for r in matrix if r["req"] == req and r["group"] == group and r["q"] == q]
    assert len(part) == 58 and all(r["sims"] == 128 and not r["timeout"] for r in part)
    pairs = paired(part)
    assert all(a["search_seed"] == b["search_seed"] for a, b in pairs)
    for r in part:
        r["return_rate"] = rates[r["variant"], r["seed"], req, group + ":" + str(q)]

    def chosen(r):
        return r["best_name"].replace(r["field"], "paired-site")

    out = []
    for name, test in [("base", True), ("waste", False)]:
        rows = [r for r in part if (r["variant"] == "base") == test]
        counts = {
            k: sum(r[k] for r in rows)
            for k in (
                "target_legal",
                "in_tree",
                "visited",
                "claimed",
                "charm_in",
                "charm_visited",
                "destination",
                "combat",
                "combat_own_view",
                "resolved",
                "chosen",
            )
        }
        costs = {
            k: mean(r[k] for r in rows)
            for k in (
                "native",
                "multi",
                "multi_nodes",
                "settled",
                "max_settled",
                "evaluations",
                "active",
                "auto",
                "qsteps",
                "legal",
                "admitted",
                "max_active",
                "max_multi",
            )
        }
        out.append(
            dict(
                req=req,
                group=group,
                q=q,
                variant=name,
                n=len(rows),
                **counts,
                **costs,
                first=med(rows, "sim_first"),
                charm_first=med(rows, "charm_first"),
                combat_first=med(rows, "combat_sim"),
                resolution_first=med(rows, "resolved_sim"),
                flips=sum(chosen(a) != chosen(b) for a, b in pairs),
                strict_flip=sum(a["chosen"] and not b["chosen"] for a, b in pairs),
                final=mean(r["return_rate"] for r in rows),
                matched=mean(pair[0 if test else 1]["return_rate"] for pair in pairs),
            )
        )
    return out


def contrast(rollouts):
    """同一世界、相同教师随机流按起点成对自举。"""
    output = []
    rng = np.random.default_rng(32026)
    for req, arms in [
        (13, ["target_one", "cast_field", "target_complete", "D2+:0", "D2+:-6"]),
        (7, ["target_one", "claim_only", "target_complete", "D2+:0", "D2+:-6"]),
    ]:
        pairs = {arm: paired([r for r in rollouts if r["req"] == req and r["group"] == arm]) for arm in ["A:0", *arms]}
        for s in (0, 1):
            a = np.array([p[s]["rate"] for p in pairs["A:0"]])
            for arm in arms:
                b = np.array([p[s]["rate"] for p in pairs[arm]])
                delta = b - a
                lo, hi = np.quantile(rng.choice(delta, (10000, len(a))).mean(axis=1), [0.025, 0.975])
                output.append(
                    dict(
                        req=req,
                        arm=arm,
                        variant=["base", "waste"][s],
                        n=len(a),
                        a=float(a.mean()),
                        b=float(b.mean()),
                        delta=float(delta.mean()),
                        lo=float(lo),
                        hi=float(hi),
                    )
                )
    return output


def safety():
    """对照已认证且需主动救牌的起点，避免把无须出手的帧当错例。"""
    valid = {r["id"] for r in read("task3_star.json") if r["certified_rescue"]}
    data = []
    for key in ("quiet", "rescue"):
        results = read(key + ".json")
        for group in ["A", "D2+"]:
            for q in (0, 2, -6):
                r = [
                    x for x in results if x["group"] == group and x["q"] == q and (key == "rescue" or x["id"] in valid)
                ]
                assert len(r) == (4 if key == "rescue" else 3)
                data.append(
                    dict(
                        suite=key,
                        group=group,
                        q=q,
                        n=len(r),
                        passed=sum(x["best"] == "Pass" for x in r),
                        save=sum(x["correct_first"] for x in r),
                        actions=[x["best"] for x in r],
                    )
                )
    return data


def main():
    """检查完整分片后写入逐组、逐局和配对终局汇总。"""
    matrix = []
    for part in ("p0", "quiet_matrix"):
        for path in sorted((OUT / part).glob("*.json")):
            original = read(path)
            if "settled" in original[0]:
                matrix.extend(original)
                continue
            # 首轮未按父节点去重。补采时逐字段验证其他诊断和投票完全一致。
            repeat = read(OUT / "audit" / path.name)
            for a, b in zip(original, repeat, strict=True):
                assert all(a[k] == b[k] for k in a if k != "batch_s"), (path, a["seed"])
            matrix.extend(repeat)
    rollouts = read("returns.json")
    rates = {(r["variant"], r["seed"], r["req"], r["group"]): r["rate"] for r in rollouts}
    assert len(matrix) == 1160 and len(rates) == len(rollouts) == 1508
    assert all(len(r["winners"]) == 8 and set(r["winners"]) <= {0, 1} for r in rollouts)
    details = []
    for req in [13, 7]:
        for group, q in [(g, 0) for g in GROUPS] + [("D2+", 2), ("D2+", -6)]:
            details.extend(compare(matrix, req, group, q, rates))
    returns = contrast(rollouts)
    csv_out("p0_roots.csv", matrix)
    csv_out("p0_funnel.csv", details)
    csv_out("paired_outcomes.csv", returns)
    csv_out("safety.csv", safety())
    if (OUT / "seed1").exists():
        seed_rows = [read(p)[0] for p in sorted((OUT / "seed1").glob("*.json"))]
        assert len(seed_rows) == 20 and all(r["sims"] == 1024 and r["seed"] == 1 for r in seed_rows)
        csv_out("seed1.csv", seed_rows)
    (OUT / "summary.json").write_text(
        json.dumps(dict(pure=pure(), groups=details, contrasts=returns, safety=safety()), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
