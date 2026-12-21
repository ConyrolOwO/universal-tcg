"""用 36 帧 CPU FP32 基线逐字节核验 M1 前向，并验证 armB 热切。

Windows 使用归档基线，Linux 使用在验收机由旧版源码和同一桥生成的独立基线。
严格复现原始重置、换牌和评分顺序。预期张量只读，缺失或摘要不符时中止。
"""

import argparse
import hashlib
import json
import os
import platform
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

import torch

from tcg_ai.common.assets import asset_path, decks_dir
from tcg_ai.common.checkpoint.weights import build_v4_model_from_safetensors
from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.training.learner.stage2_runner import CompiledSnapshotCache
from tcg_ai.common.training.runtime import bridge

BASELINE_SHA256 = "8290e95406aab90bdae5add5fc1fa5be0ece5958d1f09af04197f09448c26dd2"
SOURCE_COMMIT = "7d5bc943e4bb2ff6f35fdfa2b0a0c72e9edde891"
INPUTS = {
    "main_pack": "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3",
    "embeddings": "5954bcbda6161455d0698bd31a865ea1644e2fc5a7aac5f0d67b278c1bc681b3",
    "M1_star_pureB": "2e4d6df2be6423dfe6f8cd2b6612d9998fa2723895260bb98c81b4f59b72bbaa",
    "armB_15gpuh": "0fedd920a03890cae7782ccd92b3fb1bfc13e9e8f72db63dc2f6d8a81873e53a",
}


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _checked(path: Path, expected: str) -> Path:
    digest = _sha256(path)
    if digest != expected:
        raise ValueError(f"36 帧基线输入不符 {path}，实际 {digest}，预期 {expected}")
    return path


def _baseline(ext, linux_reference: Path | None) -> tuple[dict, dict]:
    if sys.platform == "win32" and linux_reference is None:
        path = _checked(asset_path("reference"), BASELINE_SHA256)
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        return tensors, {"reference_kind": "Windows original.pt", "baseline_sha256": BASELINE_SHA256}
    if sys.platform != "linux" or linux_reference is None:
        raise ValueError("Windows 只能使用原始基线，Linux 必须提供同机生成的 --linux-reference")
    native = sys.modules.get(f"{ext.__name__}._tcg_ai_bridge", ext)
    path = Path(native.__file__)
    if not any(path.name.endswith(suffix) for suffix in EXTENSION_SUFFIXES):
        raise RuntimeError(f"未能确认实际加载的桥扩展 {path}")
    baseline = torch.load(linux_reference, map_location="cpu", weights_only=True)
    metadata = {
        "source_commit": SOURCE_COMMIT,
        "host": platform.node(),
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "threads": torch.get_num_threads(),
        "bridge_git_sha": ext.BRIDGE_GIT_SHA,
        "bridge_sha256": _sha256(path),
        "inputs": {key: value for key, value in INPUTS.items() if key != "armB_15gpuh"},
    }
    if baseline.get("metadata") != metadata:
        raise ValueError(f"基线与本机验收环境不一致 {baseline.get('metadata')}，预期 {metadata}")
    return baseline["results"], {
        "reference_kind": "Linux local",
        "reference_environment": metadata,
        "baseline_sha256": _sha256(linux_reference),
    }


def _compare(key: str, actual: torch.Tensor, expected: torch.Tensor) -> float:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{key} 形状或类型漂移")
    diff = (actual - expected).abs().max().item()
    if diff != 0.0 or not torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
        raise AssertionError(f"{key} 逐字节比较失败，max_abs_diff={diff}")
    return diff


def _verify(linux_reference: Path | None) -> dict:
    files = {key: _checked(asset_path(key), digest) for key, digest in INPUTS.items()}
    slots = list(range(36))
    ext = bridge()
    expected, reference = _baseline(ext, linux_reference)
    pool = ext.Feat4EnvPool(
        str(files["main_pack"]), str(decks_dir()), len(slots), known_to_viewer=True, enable_transition=True
    )
    table = load_aligned_card_features(
        pool.card_ids,
        files["embeddings"],
        struct_features=pool.card_struct_features(),
    )
    pool.reset([(i, (i + 1) % 36, 99000 + i) for i in slots], first_seat=0)
    for _ in range(2):
        errors = pool.step([(i, pool.encode(i, "set", [])) for i in slots])
        if any(errors):
            raise RuntimeError(f"换牌失败 {errors}")
    batch = pool.observe_and_legal_batch(slots, limit=4096)
    valid = int(batch["trans_valid"].sum())
    if valid != 36 or list(batch["model_slots"]) != slots or batch["errors"]:
        raise RuntimeError(f"有效帧不完整 {valid}/36，错误 {batch['errors']}")
    weights = files["M1_star_pureB"]
    model = build_v4_model_from_safetensors(weights, table, card_ids=pool.card_ids)
    if model.config.transition_dim != 28:
        raise AssertionError("M1 缺少 28 维重排头")

    with torch.inference_mode():
        world = adapt_batch(batch["observation"], config=model.config)
        encoded = model.encode(world)
        actions = (world, batch["sequences"], batch["frame_offsets"], batch["masks"])
        transitions = {"transition_feat": batch["transition_feat"], "trans_valid": batch["trans_valid"]}
        scores = model.score_actions(*actions, **transitions)
        results = {"h": encoded.h, "v_pub_logit": encoded.v_pub_logit, "delta": scores.delta, "log_pi": scores.log_pi}
        diffs = {name: _compare(name, tensor, expected[name]) for name, tensor in results.items()}
        if not scores.delta.count_nonzero():
            raise AssertionError("36 帧未覆盖非零重排项")

        cache = CompiledSnapshotCache(
            model.config,
            table,
            torch.device("cpu"),
            gpu_cache_size=1,
            metadata={"card_ids_sha256": table.card_ids_sha256, "embedding_sha256": table.embedding_sha256},
        )
        live = cache.get_runner("m1", weights)
        if not live.decoder.reranker.out.weight.count_nonzero():
            raise AssertionError("M1 快照未载入非零重排头")
        anchor = files["armB_15gpuh"]
        frozen = cache.get_runner("armB", anchor)
        if frozen is not live or frozen.decoder.reranker.out.weight.count_nonzero():
            raise AssertionError("单个缓存槽热切后未清空重排输出权重")
        native = build_v4_model_from_safetensors(anchor, table)
        if native.config.transition_dim != 0 or frozen.config.transition_dim != 28:
            raise AssertionError("armB 未覆盖 0 到 28 维的补齐路径")
        base = native.score_actions(*actions)
        warm = frozen.score_actions(*actions, **transitions)
        if warm.delta.count_nonzero():
            raise AssertionError("armB 补齐后重排增量非零")
        anchor_diff = _compare("armB.log_pi", warm.log_pi, base.log_pi)
    return {
        "device": "cpu",
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "bridge_git_sha": ext.BRIDGE_GIT_SHA,
        **reference,
        "input_sha256": INPUTS,
        "valid_frames": valid,
        "max_abs_diff": diffs,
        "delta_nonzero": int(scores.delta.count_nonzero()),
        "armB_0_to_28_log_pi_max_abs_diff": anchor_diff,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linux-reference", type=Path, help="Linux 同机、同桥、同版本 PyTorch 生成的基线")
    parser.add_argument("--out", type=Path, help="可选 JSON 验收回执")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = json.dumps(_verify(args.linux_reference), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(report + "\n")
    print(report)


if __name__ == "__main__":
    _main()
