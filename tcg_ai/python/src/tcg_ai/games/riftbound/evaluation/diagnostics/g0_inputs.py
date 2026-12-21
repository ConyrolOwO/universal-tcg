"""G0 单根墙钟测试的冻结局面与采样轨迹"""

from __future__ import annotations

import json

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.assets import optional_default
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import read_json

OUT = local.ROOT / "target/v5-g0-impl"


PREVIOUS = optional_default("relay_cases").parent


def _mine():
    ext = local.local_bridge()
    n = 72
    pool = ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH), str(local.DEFAULT_DECKS_DIR), n, known_to_viewer=True, fold_equivalent_runes=False
    )
    games = [(i % 36, (i * 7 + 5) % 36, 1280000 + i) for i in range(n)]
    pool.reset(games, first_seat=0)
    histories = [[] for _ in games]
    slots = list(range(n))
    frames = []
    for t in range(400):
        if not slots:
            break
        if t >= 40 and t % 2 == 0:
            batch = pool.observe_for_slots(slots)
            for j, slot in enumerate(slots):
                row = batch["frames"][j]
                turn = int(batch["global"][j, 0])
                if turn < 5:
                    continue
                paths = pool.legal_sequences(slot, 4096)
                k = len(paths["offsets"]) - 1
                if paths["exhaustive"] and k > 1:
                    frames.append((slot, t, turn, int(row[4]), int(row[9]), k))
        actions = pool.tactical_actions_for_slots(slots, temperature=0.65, epsilon=0.05)
        winners = pool.step(actions)
        slots = []
        for (slot, action), winner in zip(actions, winners, strict=True):
            histories[slot].append(action)
            if winner is None:
                slots.append(slot)

    used = set()
    extra = []
    for label, candidates in (
        ("wide", sorted((r for r in frames if r[-1] > 64), key=lambda r: (-r[-1], -r[3]))),
        ("large", sorted((r for r in frames if 6 <= r[-1] <= 64), key=lambda r: (-r[4], -r[3]))),
    ):
        for slot, t, turn, tokens, pages, k in candidates:
            if slot in used:
                continue
            used.add(slot)
            setup = games[slot]
            extra.append(
                dict(
                    id=f"{label}-{slot}",
                    kind=label,
                    seed=setup[2],
                    setup=setup,
                    first=0,
                    history=histories[slot][:t],
                    turn=turn,
                    tokens=tokens,
                    pages=pages,
                    legal=k,
                )
            )
            if sum(row["kind"] == label for row in extra) >= 2:
                break

    output = {
        "count": len(frames),
        "peak_tokens": max(r[3] for r in frames),
        "peak_pages": max(r[4] for r in frames),
        "peak_legal": max(r[5] for r in frames),
        "wide_count": sum(r[5] > 64 for r in frames),
        "extra": extra,
    }
    print({k: v for k, v in output.items() if k != "extra"})
    print([{k: v for k, v in row.items() if k != "history"} for row in extra])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "taskC_inputs.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def positions():
    """载入六题、不同种子的普通场与荒原起点及独立中盘局面

    Returns:
        起点及原生回放参数列表，每个起点都能单独重置。
    """
    fixtures = [dict(id=x["id"], kind="fixture", seed=x["seed"], fixture=x) for x in read_json("fixtures.json")]
    extra = json.loads((OUT / "taskC_inputs.json").read_text(encoding="utf-8"))["extra"]
    cases = read_json("relay_cases.json")
    used = set()
    duel = []
    for i in range(24 - len(fixtures) - len(extra)):
        waste = i % 2 == 1
        req = 7 if i % 4 < 2 else 13
        case = next(c for c in cases if (c["variant"] != "base") == waste and c["seed"] not in used)
        used.add(case["seed"])
        kind = "waste" if waste else "normal"
        duel.append(dict(case, id=f"{kind}-{case['seed']}-r{req}", req=req, kind=kind))
    roots = [*fixtures, *extra, *duel]
    assert len(roots) == len({row["id"] for row in roots}) == 24
    return roots


def environment(ext, row, fold):
    """从既有只读牌表构造可独立重置的单槽环境

    Args:
        ext: 已验证的本机隔离桥。
        row: 冻结起点记录。
        fold: 本次测量的等价符文折叠开关。

    Returns:
        单槽原生环境。
    """
    variant = row.get("variant", "base")
    deck_dir = local.DEFAULT_DECKS_DIR if variant == "base" else PREVIOUS / "decks" / variant
    return ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH),
        str(deck_dir),
        1,
        known_to_viewer=True,
        fold_equivalent_runes=fold,
        payment_version=0,
        skip_forced=fold,
    )


if __name__ == "__main__":
    _mine()
