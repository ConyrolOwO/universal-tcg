"""在四个可枚举世界和真实 V136 局面检查联合先验、监督学习及 MCTS 接受性。"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4 import adapt_batch, evaluate_mcts_wave
from tcg_ai.v4.inference import sample_belief_worlds
from tcg_ai.v4.training.runtime import ROOT, build_belief_model, build_model, parser, report, setup
from tcg_ai.v4.training.trajectory import merge_observations


def main():
    """训练独立图信念模型，再用无拒绝的联合样本驱动两世界搜索"""
    cli = parser(__doc__)
    cli.set_defaults(out_dir=ROOT / "target/feat43-review")
    cli.add_argument("--steps", type=int)
    args = cli.parse_args()
    ext, pool = setup(args, privileged=True)
    pool.reset([(0, 1, args.seed)])
    for _ in range(2):
        pool.step([(0, pool.encode(0, "set", []))])
    public = pool.observe()
    search = ext.Feat4MctsBatchSearch
    spec, _ = search.belief_plan(pool, 0)
    hidden = pool.observe_privileged()["cards"]
    labels = (hidden[hidden[:, 1] == 1, 0].tolist(), sorted(hidden[hidden[:, 1] == 0, 0].tolist()))
    small = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1)
    model, _ = build_belief_model(pool, args)
    toy = dict(public)
    toy["opp_pool"] = np.array([[0, c, 1] for c in (1, 2, 3)], dtype=np.int64)
    toy["global_player"] = public["global_player"].copy()
    toy["global_player"][1, 8:10] = 1
    batch = adapt_batch(merge_observations([toy, public]), device=args.device)
    marginal = [0.0] * 3
    with torch.no_grad():
        memory = model.eval().encode(batch, [small, spec])
        synthetic = memory.select(torch.zeros(1, dtype=torch.long, device=args.device))
        for a, b in ((1, 2), (1, 3), (2, 1), (2, 3)):
            mass = (-model.score(synthetic, [small], [([a], [b])]).joint).exp().item()
            if abs(mass - 0.25) > 1e-12:
                raise ValueError("four-world prior mismatch")
            marginal[b - 1] += mass
        real = memory.select(torch.ones(1, dtype=torch.long, device=args.device))
        prior_error = abs(model.score(real, [spec], [labels]).joint.item() + spec.score(*labels)["log_p_joint"])
        if prior_error > 1e-10:
            raise ValueError("real-game zero residual differs from the physical prior")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
    history = []
    steps = args.steps if args.steps is not None else (5 if args.smoke else 30)
    for i in range(steps + 1):
        # 固定相同两帧，关闭 ID dropout 以核对可重复的拟合曲线。
        scores = model(batch, [small, spec], [([1], [3]), labels])
        loss = scores.joint.mean()
        history.append(scores.joint.detach().tolist())
        if i < steps:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    if any(b >= a for a, b in zip(history[0], history[-1], strict=True)):
        raise ValueError("joint belief loss failed to decrease")
    policy, _ = build_model(pool, args)
    worlds = sample_belief_worlds(model.eval(), pool, 0, 2, args.seed)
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
