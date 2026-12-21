"""只将两种冻结续演策略均支持的排序分支交给训练，未被认可的样本原样保留在审计集。"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tcg_ai.common.training import ChainSupervisionDataset
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_pairs import arm_digest
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import RULES, _accepted, _difference
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_score import SPLITS


def _check(proof, row, teacher):
    if (
        row["split"] != proof["split"]
        or row["category"] != proof["category"]
        or not _accepted(row["screen"], row["confirm"])
    ):
        raise ValueError("inconsistent source label")
    seeds = proof["seeds"]
    if len(seeds) != teacher["worlds"] or len(set(seeds)) != len(seeds) or len(seeds) < 32:
        raise ValueError("second teacher requires independent worlds")
    if not set(seeds).isdisjoint([*row["screen"]["seeds"], *row["confirm"]["seeds"]]):
        raise ValueError("overlap with teacher worlds")
    wires = [row["arms"][row["preferred"] ^ i] for i in (0, 1)]
    if any(len(v) != len(seeds) for v in proof["results"]):
        raise ValueError("missing results")
    checksums = [
        arm_digest(row["root_sha256"], seeds, wire, teacher, res)
        for wire, res in zip(wires, proof["results"], strict=True)
    ]
    if proof["checksums"] != checksums:
        raise ValueError("mismatched teacher or rollout digest")
    d = _difference(proof["results"], row["actor"])
    if any(proof[k] != v for k, v in d.items()):
        raise ValueError("reported teacher score does not reproduce")
    if not d["complete"]:
        return "incomplete"
    if d["delta"] < 0:
        return "reverse"
    if d["delta"] == 0:
        return "tie"
    if d["delta"] < 0.125:
        return "small"
    return "keep"


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--proofs", type=Path, nargs="+", required=True)
    cli.add_argument("--weights", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    manifest = args.data / "accepted.jsonl"
    with manifest.open(encoding="utf8") as stream:
        evidence = {r["frame_id"]: r for r in map(json.loads, stream)}
    identity = _hash(args.weights)
    reasons = defaultdict(Counter)
    matched = {}
    keep = {}
    proof_fingerprints = {}
    teacher = None
    for path in args.proofs:
        data = json.loads(path.read_text(encoding="utf8"))
        t = data["teacher"]
        if t["sha256"] != identity or t["mode"] != "step_greedy" or not t["bf16"]:
            raise ValueError("wrong independent teacher")
        if t.get("action_rules") != RULES.metadata() or not t.get("deck_ids"):
            raise ValueError("missing or inconsistent teacher rules")
        for field in ("dll_sha256", "pack_sha256", "emb_sha256"):
            if len(bytes.fromhex(t.get(field, ""))) != 32:
                raise ValueError(f"missing teacher identity {field}")
        active = {k: v for k, v in t.items() if k != "weights"}
        if teacher is not None and teacher != active:
            raise ValueError("mixed teacher runtime or asset versions")
        if path.name in proof_fingerprints:
            raise ValueError("duplicate proof name")
        teacher = active
        if data["verified"] != data["planned"] or len(data["rows"]) != data["verified"]:
            raise ValueError("partial verification")
        proof_fingerprints[path.name] = _hash(path)
        for proof in data["rows"]:
            key = proof["frame"]
            if key in matched:
                raise ValueError("duplicate verification")
            row = evidence[key]
            flag = _check(proof, row, t)
            reasons[row["split"]][flag] += 1
            matched[key] = flag
            if flag == "keep":
                keep[key] = {**row, "neural_delta": proof["delta"], "neural_p": proof["p"]}
    if matched.keys() != evidence.keys():
        raise ValueError("missing verification")
    samples = {}
    for split in SPLITS:
        if (args.data / split / "manifest.json").exists():
            dataset = ChainSupervisionDataset.load(args.data / split)
            group = [x for x in dataset.forks if x.frame_id in keep]
            for x in group:
                row = keep[x.frame_id]
                if row["split"] != split or row["seed"] != x.source_seed:
                    raise ValueError("split or origin mismatch")
                if (
                    row["arms"][row["preferred"]] != x.preferred_path.tolist()
                    or row["arms"][1 - row["preferred"]] != x.disfavored_path.tolist()
                ):
                    raise ValueError("rank order mismatch")
            if group:
                samples[split] = group
    if "train" not in samples or sum(map(len, samples.values())) != len(keep):
        raise ValueError("no training evidence or a missing frame")
    summary = dict(
        teacher=identity,
        teacher_runtime=teacher,
        source_sha256=_hash(manifest),
        proofs=proof_fingerprints,
        min_delta=0.125,
        action_rules=RULES.metadata(),
        reasons=reasons,
        splits={k: dict(Counter(x.category for x in v)) for k, v in samples.items()},
    )
    args.out.mkdir(parents=True, exist_ok=False)
    for split, group in samples.items():
        ChainSupervisionDataset(fork_samples=group).save(args.out / split, extra_meta={**summary, "split": split})
    (args.out / "accepted.jsonl").write_text(
        "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in keep.values()), encoding="utf8"
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(len(matched), len(keep), summary["splits"])


if __name__ == "__main__":
    _main()
