"""在四个可枚举世界和真实 V136 局面检查联合先验、监督学习及 MCTS 接受性。"""

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4 import evaluate_mcts_wave
from tcg_ai.v4.training.belief import JointBelief
from tcg_ai.v4.training.runtime import build_model, parser, report, setup


def main():
    """训练一个独立小网络，再用无拒绝的联合样本驱动两世界搜索"""
    cli = parser(__doc__)
    cli.add_argument("--steps", type=int)
    args = cli.parse_args()
    ext, pool = setup(args, privileged=True)
    pool.reset([(0, 1, args.seed)])
    for _ in range(2):
        pool.step([(0, pool.encode(0, "set", []))])
    public = pool.observe()["global"][0]
    search = ext.Feat4MctsBatchSearch
    spec, _ = search.belief_plan(pool, 0)
    hidden = pool.observe_privileged()["cards"]
    labels = (hidden[hidden[:, 1] == 1, 0].tolist(), sorted(hidden[hidden[:, 1] == 0, 0].tolist()))
    small = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1)
    model = JointBelief(len(pool.card_ids)).to(args.device)
    empty = [0] * 19
    marginal = [0.0] * 3
    with torch.no_grad():
        for a, b in ((1, 2), (1, 3), (2, 1), (2, 3)):
            c, h, _ = model(small, empty, labels=([a], [b]))
            mass = (-(c + h)).exp().item()
            if abs(mass - 0.25) > 1e-12:
                raise ValueError("four-world prior mismatch")
            marginal[b - 1] += mass
        c, h, _ = model(spec, public, labels=labels)
        prior_error = abs((c + h).item() + spec.score(*labels)["log_p_joint"])
        if prior_error > 1e-10:
            raise ValueError("real-game zero residual differs from the physical prior")

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    history = []
    steps = args.steps if args.steps is not None else (5 if args.smoke else 30)
    for i in range(steps + 1):
        tc, th, _ = model(small, empty, labels=([1], [3]))
        c, h, _ = model(spec, public, labels=labels)
        loss = c + h + tc + th
        history.append([float((tc + th).detach()), float((c + h).detach())])
        if i < steps:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    if any(b >= a for a, b in zip(history[0], history[-1], strict=True)):
        raise ValueError("joint belief loss failed to decrease")
    policy, _ = build_model(pool, args)
    worlds = []
    with torch.no_grad():
        for i in range(2):
            seed = args.seed + i
            _, _, draw = model(spec, public, seed=seed)
            # 教师评分使用单调手牌，多重集落入物理手牌槽前均匀洗牌。
            hand = draw["hand"].tolist()
            random.Random(seed ^ 0x7A57).shuffle(hand)
            worlds.append(search.materialize(pool, 0, draw["concealed"], hand, draw["deck"], seed=seed))
    mcts = search(pool, [0], assignments=[worlds], options={"sims_per_world": 1, "deadline_ms": 10000})
    while not mcts.is_done():
        mcts.apply_leaf_evaluations(evaluate_mcts_wave(policy.eval(), mcts))
    (result,) = mcts.finish()
    if result["worlds_validated"] != len(worlds) or not result["reached_target_sims"]:
        raise ValueError("joint samples did not complete search")
    pool.step([(0, result["best_action"])])
    report(
        args.out_dir / "belief.json",
        prior=marginal,
        prior_error=prior_error,
        loss_history=history,
        worlds_validated=result["worlds_validated"],
        sampled_worlds=len(worlds),
        completed_sims=result["completed_sims"],
    )


if __name__ == "__main__":
    main()
