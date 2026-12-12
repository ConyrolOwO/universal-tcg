"""在可见选票上寻找全 Pass 立即输掉、主动响应可以继续对局的赛点。"""

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from v5_p1 import PACK, SOURCE, _extension, _frame, _quiet, _save, _scores

REACT = {5, 6, 7, 9, 15, 16, 17}


def _continue(pool, cards, source, scratch, seat, acts, limit=18):
    pool.diagnostic_copy_slots(source, [scratch])
    trace = []
    for step in range(limit):
        obs, paths, names = _frame(pool, scratch, cards)
        g = obs["global"][0]
        verbs = [p[0][1] for p in paths]
        actor = int(obs["frames"][0, 0])
        if step >= len(acts):
            if _quiet(obs, verbs):
                return {"status": "quiet", "score": _scores(obs), "trace": trace}
            if "Pass" in names:
                index = names.index("Pass")
            elif len(paths) == 1:
                index = 0
            elif actor == seat and step < 6:
                return {"status": "parameters", "prefix": [r["wire"] for r in trace], "paths": paths}
            else:
                return {"status": "undecided"}
        else:
            index = paths.index(acts[step])
        path = paths[index]
        trace.append(
            {
                "actor": actor,
                "name": names[index],
                "wire": path,
                "request": int(obs["frames"][0, 1]),
                "chain": int(g[6]),
                "site": int(g[8]),
                "score": _scores(obs),
            }
        )
        winner = pool.step([(scratch, path)])[0]
        if winner is not None:
            return {"status": "terminal", "winner": winner, "trace": trace}
    return {"status": "horizon"}


def _try_frame(pool, source, scratch, cards):
    obs, paths, names = _frame(pool, source, cards)
    if "Pass" not in names:
        return None
    seat = int(obs["frames"][0, 0])
    reacts = [p for p in paths if p[0][1] in REACT]
    if not reacts:
        return None
    passed = _continue(pool, cards, source, scratch, seat, [paths[names.index("Pass")]])
    if passed.get("winner") != 1 - seat:
        return None
    choices = [[p] for p in reacts]
    success = []
    for _ in range(100):
        if not choices:
            break
        acts = choices.pop(0)
        result = _continue(pool, cards, source, scratch, seat, acts)
        if result["status"] == "parameters":
            choices.extend(result["prefix"] + [p] for p in result["paths"][:16])
        if result.get("winner") == seat or (result["status"] == "quiet" and result["score"][1 - seat] < 8):
            success.append(result)
    if not success:
        return None
    top = np.flatnonzero((obs["token_header"][:, 0] == 11) & (obs["entity_dyn"][:, 5] == 1))
    targets = obs["ordered_targets"][:, 4].tolist()
    token = int(top[0]) if len(top) else None
    top_id = int(obs["token_header"][token, 4]) if len(top) else -1
    return {
        "actor": seat,
        "request": int(obs["frames"][0, 1]),
        "top_card": cards[top_id] if top_id >= 0 else None,
        "top_token": token,
        "target_tokens": targets,
        "response_indices": [paths.index(p) for p in reacts],
        "reaction_names": [names[paths.index(p)] for p in reacts],
        "expected_wire_paths": [r["wire"] for r in success[0]["trace"]],
        "pass_wire_paths": [r["wire"] for r in passed["trace"]],
        "pass": passed,
        "responses": success,
    }


def _construct(pool, cards, seed):
    # 以原生出牌和移动制造双方各占一个战场的局面。第七分到手后尝试夺另一场。
    setup = (pool.deck_ids.index("budapest-master-yi"), pool.deck_ids.index("budapest-05"), seed)
    pool.reset_slots([(0, *setup)], first_seat=0)
    history = []
    held = False
    for step in range(90):
        obs, paths, names = _frame(pool, 0, cards)
        actor = int(obs["frames"][0, 0])
        turn = int(obs["global"][0, 0])
        score = _scores(obs)
        fields = [cards[h[4]] for h in obs["token_header"] if h[0] == 4]
        opts = []
        if "EndTurn" in names:
            if actor == 0:
                if turn < 7:
                    opts = ["Play .*master-yi-tempered", "Play .*scuttle-crab", "Play .*lonely-poro"]
                elif not held:
                    opts = ["Move .*" + fields[0]]
                elif score[0] == 7:
                    opts = ["Move .*" + fields[1]]
            elif turn < 8:
                opts = ["Play .*lillia-fae-fawn"]
            elif not score[1]:
                opts = ["Move .*" + fields[1]]
        elif names[0].startswith("Move"):
            opts = ["Move .*master-yi-tempered" if held else "Move .*scuttle-crab", "Move .*lonely-poro"]
            if actor == 0:
                held = True
        idx = next((i for pat in opts for i, n in enumerate(names) if re.match(pat, n)), 0)
        if score[0] == 7 and actor == 1 and "Pass" in names:
            result = _try_frame(pool, 0, 1, cards)
            if result:
                return dict(
                    id=f"rescue_{seed}_{step}",
                    setup=setup,
                    first=0,
                    history=history,
                    seed=seed,
                    step=step,
                    tags=["near_terminal", "rescue"],
                    **result,
                )
        history.append(paths[idx])
        if pool.step([(0, paths[idx])])[0] is not None:
            break
    return None


if __name__ == "__main__":
    ext = _extension()
    env = ext.Feat4EnvPool(str(PACK), str(SOURCE), 2, known_to_viewer=True)
    rows = [_construct(env, env.card_ids, s) for s in range(1, 9)]
    _save("rescue", [r for r in rows if r])
