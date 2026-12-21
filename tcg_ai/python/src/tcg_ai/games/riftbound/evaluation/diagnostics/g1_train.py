"""G1 离线短程消融，所有评测从纯网文件重新加载，不使用辅助头。"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.training.learner.consequence import MODES, SCOPES, G1Training, PairedReturns
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import options
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import _asset, search
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_data import OUT, Assets, dump, frame, make_pool
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_eval import evaluate
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_holdout import FAMILIES, position
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_holdout import evaluate as holdout
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_pairs import TACTICAL, _snapshot, arm_digest


def _interval(r):
    """对完整配对重新计算区间。不能从缺失槽、隐藏续策或不明来源生成监督。"""
    if r["tactical"] != TACTICAL or len(r["worlds"]) != len(r["scores"]):
        raise ValueError("teacher or world mismatch")
    if r["left"] == r["right"]:
        raise ValueError("need distinct sibling actions")
    for side, outcomes, checksum in zip(("left", "right"), r["arms"], r["arm_sha256"], strict=True):
        if arm_digest(r["root_sha256"], r["worlds"], r[side], r["tactical"], outcomes) != checksum:
            raise ValueError("action, worlds or teacher differ from sampled outcomes")
    if any(None in x for x in r["scores"]):
        return [float("nan")] * 3
    policy = json.dumps(TACTICAL, sort_keys=True)
    arms = []
    for i, outcomes in enumerate(zip(*r["scores"], strict=True)):
        if not all(
            row["error"] is None and row["winner"] in (0, 1) and int(row["winner"] == r["actor"]) == v
            for row, v in zip(r["arms"][i], outcomes, strict=True)
        ):
            raise ValueError("outcomes differ from sampled terminations")
        arms.append(PairedReturns(tuple(r["worlds"]), policy, tuple(outcomes)))
    interval = arms[0].difference(arms[1])
    if not np.allclose(interval, [r["delta"], *r["ci95"]], atol=1e-10, rtol=0):
        raise ValueError("paired interval mismatch")
    return interval


def training_set(ext, assets):
    """相同的 F 局面、Q 根与公开教师动作供全部消融组复用。"""
    data = json.loads((OUT / "q_pairs.json").read_text(encoding="utf8"))
    if data["dll_sha256"] != assets.digest["dll"] or data["rules"] != dict(
        known_to_viewer=True, use_deck_summary=True, payment_version=0, fold_equivalent_runes=False
    ):
        raise ValueError("wrong world sampler or rules")
    pool = make_pool(ext, deck=True, privileged=True)
    train = []
    for r in data["cases"]:
        ci = _interval(r)
        pool.reset([tuple(r["game"])], first_seat=r["first"])
        for wire in r["history"]:
            assert pool.step([(0, wire)]) == [None]
        digest, batch = _snapshot(pool, 0)
        if digest != r["root_sha256"] or batch["observation"]["frames"][0, :2].tolist() != [r["actor"], r["request"]]:
            raise ValueError("stale public Q frame")
        f = frame(pool)
        arm = [f.paths.index(r[key]) for key in ("left", "right")]
        teacher = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)[0][1]
        teacher = f.paths.index([list(v) for v in teacher])
        train.append((r["case"], f, arm, ci, teacher))
    held = {name for pair in FAMILIES.values() for name in pair}
    board = make_pool(ext, deck=True, closed=True, privileged=True)
    truths = []
    # 每步在同一场地、同一组实体和同一动作上跨过战力阈值。
    # 两个单防对覆盖完整正负标签，双防对保留非唯一选参的部分掩码。
    for a, d, site, count in [
        ("elnuk-herd", "ravenbloom-student", 0, 1),
        ("eager-apprentice", "clockwork-keeper", 1, 1),
        ("elnuk-herd", "ravenbloom-student", 1, 2),
    ]:
        assert not {a, d} & held
        spec = dict(attacker=a, defender=d, deck="budapest-ornn", site=site, seed=191, count=count, bonus=0)
        base, _ = position(board, spec)
        offset = base["might"][1] - base["might"][0]
        pair = [position(board, {**spec, "bonus": offset + shift}) for shift in (-1, 1)]
        assert [r["labels"]["combat"] for r, _ in pair] == [1, 3]
        assert pair[0][0]["wire"] == pair[1][0]["wire"]
        if count == 1:
            for k in ("score", "alive", "control"):
                assert all(np.all(r["mask"][k]) for r, _ in pair)
                assert pair[0][0]["labels"][k] != pair[1][0]["labels"][k]
        truths.extend(pair)
    # 只检查烟雾集确有监督，排序与目标方向无关。每步含一条未决负控。
    certain = [x for x in train if x[3][1] > 0 or x[3][2] < 0]
    masked = [x for x in train if not (x[3][1] > 0 or x[3][2] < 0)]
    if not certain or not masked:
        raise ValueError("smoke needs both masked and informative pairs")
    return truths, certain, masked


def _gradients(train, losses):
    net = train.backbone
    probes = {"decoder": net.decoder.start, "encoder": net.encoder.layers[-1].qkv.weight}
    if net.config.use_deck_summary:
        probes["gate"] = net.encoder.deck_gate
    live = {k: p for k, p in probes.items() if p.requires_grad}
    report = {}
    for key, loss in losses.items():
        if not live:
            report[key] = {}
            continue
        gradients = torch.autograd.grad(loss, list(live.values()), retain_graph=True)
        report[key] = {name: float(g.norm()) for name, g in zip(live, gradients, strict=True)}
        assert all(np.isfinite(x) and x > 0 for x in report[key].values()), report
    return report


def _update(train, dataset, step, opt):
    truths, certain, masked = dataset
    if opt:
        opt.zero_grad(set_to_none=True)
    rows = [truths[(step * 2 + i) % len(truths)] for i in range(2)]
    pairs = [certain[step % len(certain)], masked[step % len(masked)]]
    net = train.backbone
    selected = []
    for row, f in rows:
        s = train(*f.inputs(net))
        selected.append(s.z_a[row["index"]])
    z = torch.stack(selected)
    losses = {}
    if train.consequence:

        def stack(key):
            return {k: torch.tensor([r[key][k] for r, _ in rows]) for k in rows[0][0][key]}

        fields = train.consequence.losses(z, stack("labels"), stack("mask"))
        losses["F"] = sum(fields.values()) / 4
    bc = []
    zs = []
    for _, f, arm, _ci, teacher in pairs:
        s = train(*f.inputs(net))
        bc.append(-s.log_pi[teacher])
        zs.append(s.z_a[arm])
    if train.continuation:
        losses["Q"] = train.continuation.loss(
            torch.cat(zs),
            torch.arange(4).view(2, 2),
            torch.tensor([0, 0, 1, 1]),
            torch.tensor([ci for _, _, _, ci, _ in pairs]),
        )
    grads = _gradients(train, losses) if step == 0 else {}
    losses["BC"] = torch.stack(bc).mean()
    total = sum(losses.values())
    if opt:
        total.backward()
        assert all(p.grad is None for p in train.parameters() if not p.requires_grad)
        for head in (train.consequence, train.continuation):
            if head is not None:
                assert sum(float(p.grad.norm()) for p in head.parameters()) > 0
        torch.nn.utils.clip_grad_norm_(train.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return dict(
        step=step,
        loss={k: float(v.detach()) for k, v in losses.items()},
        gradient=grads,
        q_roots=[x[0] for x in pairs],
        f_rows=[r["spec"] for r, _ in rows],
    )


@torch.inference_mode()
def retest(ext, net):
    """重载后评估留出族、25 对、10 个安全窗口，并经桥真实提交一次搜索动作。"""
    from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import read_json
    from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare

    case = next(c for c in read_json("relay_cases.json") if c["primary"] and c["variant"] == "base")
    pool = make_pool(ext, deck=net.config.use_deck_summary)
    prepare(pool, [case], 13)
    before = frame(pool)
    rs, _ = search(
        ext, net, pool, 1, options("A", sims=2, deadline=60000), worlds=2, seed=6001, autocast=False, submit=True
    )
    r = rs[0]
    assert r["best_action"] in before.paths and r["completed_sims"] == 4
    return dict(
        mcts=dict(sims=r["completed_sims"], selected=before.names[before.paths.index(r["best_action"])]),
        holdout=holdout(ext, net),
        pure=evaluate(ext, net),
    )


def run(ext, assets, dataset, mode, scope, deck, args):
    """每组重置所有共享权重、头、批次和优化器。"""
    net = assets.load(deck)
    torch.manual_seed(4107)
    train = G1Training(net, mode=mode, scope=scope)
    live = [p for p in train.parameters() if p.requires_grad]
    # 空探针对照保留同一批次的读数，不能伪造一次参数更新。
    opt = torch.optim.AdamW(live, lr=args.lr, weight_decay=0.0) if live else None
    steps = [_update(train, dataset, i, opt) for i in range(args.steps)]
    key = f"{mode}_{scope}_deck{int(deck)}"
    path = OUT / "ablation" / ((key if args.keep_exports else "latest") + ".inference.safetensors")
    train.export(path, **assets.meta)
    with safe_open(path, framework="pt") as archive:
        keys = set(archive.keys())
        assert keys == set(dict(net.named_parameters()))
        assert all(k.startswith(("encoder.", "decoder.")) for k in keys)
    pure = assets.load(deck, path)
    assert all(torch.equal(v, pure.get_parameter(k)) for k, v in net.named_parameters())
    gate = float(pure.encoder.deck_gate.detach()) if deck else None
    if deck:
        assert (gate != 0) == (scope == "partial")
    if scope == "probe":
        ref = assets.load(deck)
        assert all(torch.equal(v, ref.get_parameter(k)) for k, v in pure.named_parameters())
    row = dict(
        key=key,
        scope=scope,
        mode=mode,
        deck=deck,
        gate=gate,
        seed=4107,
        steps=steps,
        updates=len(steps) if opt else 0,
        lr=args.lr,
        trainable=sum(p.numel() for p in live),
        exported_keys=len(keys),
        residual_keys=0,
        sha256=_asset(path),
        assets=assets.digest,
    )
    row["metrics"] = retest(ext, pure)
    dump(OUT / "ablation" / (key + ".json"), row)
    return row


def main():
    """本地极短控制实验，单组 FQ 或 24 组完整矩阵，也可只重测某个导出。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--keep-exports", action="store_true")
    parser.add_argument("--mode", choices=MODES, default="FQ")
    parser.add_argument("--scope", choices=SCOPES, default="partial")
    parser.add_argument("--deck", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--eval-only", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("positive steps and learning rate required")
    torch.set_num_threads(1)
    ext = lib.local_bridge()
    assets = Assets(ext)
    if args.eval_only:
        with safe_open(args.eval_only, framework="pt") as src:
            deck = json.loads(src.metadata()["model_config_json"]).get("use_deck_summary", False)
        dump(OUT / "retest.json", retest(ext, assets.load(deck, args.eval_only)))
        return
    dataset = training_set(ext, assets)
    dump(
        OUT / "ablation" / "inputs.json",
        dict(
            q_sha=_asset(OUT / "q_pairs.json"),
            f=[r for r, _ in dataset[0]],
            certain=[x[0] for x in dataset[1]],
            masked=[x[0] for x in dataset[2]],
        ),
    )
    jobs = product(MODES, SCOPES, (False, True)) if args.matrix else [(args.mode, args.scope, args.deck)]
    table = []
    for mode, scope, deck in jobs:
        r = run(ext, assets, dataset, mode, scope, deck, args)
        m = r["metrics"]
        summary = {
            k: r[k] for k in ("key", "mode", "scope", "deck", "gate", "trainable", "updates", "residual_keys", "sha256")
        }
        summary.update(
            mcts=m["mcts"]["sims"], joint=m["holdout"]["stop"]["joint_acc"], combat=m["holdout"]["stop"]["combat_acc"]
        )
        table.append(summary)
        print(summary, flush=True)
        name = "matrix" if args.matrix else "smoke"
        with (OUT / "ablation" / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=list(summary))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
