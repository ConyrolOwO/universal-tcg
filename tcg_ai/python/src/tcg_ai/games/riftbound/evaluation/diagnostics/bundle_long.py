"""从实包原生长局中采集独立的高 token 多选局面"""

import json

import numpy as np

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local

OUT = local.ROOT / "target/v5-g0-g1-bundle"


def _prolong(pool, slots, t):
    # 只在离线选样中使用。优先发展场面和结束回合，不主动移动或攻击。
    moves = []
    for slot in slots:
        paths = pool.legal_sequences(slot, 4096)
        begins = paths["offsets"][:-1]
        verbs = paths["symbols"][begins, 1]
        order = (1, 5, 6, 7, 2) if t % 5 else (1, 2, 5, 6, 7)
        i = next((int(np.argmax(verbs == v)) for v in order if v in verbs), 0)
        a, b = paths["offsets"][i : i + 2]
        moves.append((slot, paths["symbols"][a:b].tolist()))
    return moves


def _mine(ext, start, n, epsilon):
    pool = ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH), str(local.DEFAULT_DECKS_DIR), n, known_to_viewer=True, fold_equivalent_runes=False
    )
    games = [(i % 36, (11 * i + 7) % 36, start + i) for i in range(n)]
    slots = list(range(n))
    histories = [[] for _ in slots]
    best = {}
    count = 0
    pool.reset(games, first_seat=0)
    for t in range(1600):
        if not slots:
            break
        if t >= 100 and t % 10 == 0:
            obs = pool.observe_for_slots(slots)
            for i, slot in enumerate(slots):
                tokens, pages = (int(obs["frames"][i, k]) for k in (4, 9))
                count += 1
                if tokens <= best.get(slot, {}).get("tokens", 0):
                    continue
                paths = pool.legal_sequences(slot, 4096)
                k = len(paths["offsets"]) - 1
                if not paths["exhaustive"] or k <= 1:
                    continue
                best[slot] = dict(
                    id=f"long-{start + slot}",
                    kind="long",
                    seed=start + slot,
                    setup=games[slot],
                    first=0,
                    steps=t,
                    tokens=tokens,
                    pages=pages,
                    turn=int(obs["global"][i, 0]),
                    legal=k,
                    epsilon=epsilon,
                )
        moves = (
            pool.tactical_actions_for_slots(slots, temperature=1.2, epsilon=epsilon)
            if epsilon is not None
            else _prolong(pool, slots, t)
        )
        results = pool.step(moves)
        slots = []
        for (slot, action), winner in zip(moves, results, strict=True):
            histories[slot].append(action)
            if winner is None:
                slots.append(slot)
    candidates = sorted(best.items(), key=lambda r: (-r[1]["pages"], -r[1]["tokens"], -r[1]["turn"]))
    return {
        "seed_start": start,
        "games": n,
        "observations": count,
        "eligible_games": len(best),
        "max_steps": max(map(len, histories)),
        "roots": [dict(case, history=histories[i][: case["steps"]]) for i, case in candidates[:2]],
    }


def _main():
    ext = local.local_bridge()
    OUT.mkdir(exist_ok=True, parents=True)
    data = []
    for i, eps in enumerate((1.0, 0.6, None)):
        batch = _mine(ext, 2_502_000 + i * 200, 96 if eps is not None else 24, eps)
        data.append(batch)
        print(batch["observations"], [(r["id"], r["tokens"], r["steps"]) for r in batch["roots"]], flush=True)
        (OUT / "timing_long_inputs.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    _main()
