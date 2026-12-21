"""在 Linux 验收机用迁移前的 Git 源码和已安装的新桥生成本机 36 帧参考。

在新仓根执行。只解包指定提交的模型代码与参考牌表，输出限定在 target 下且不覆盖已有文件。
"""

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

SOURCE_COMMIT = "7d5bc943e4bb2ff6f35fdfa2b0a0c72e9edde891"
TRAIN_DECKS = "tcg_database/games/riftbound/decks/tournament"


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _bridge_sha256(ext) -> str:
    native = sys.modules.get(f"{ext.__name__}._tcg_ai_bridge", ext)
    path = Path(native.__file__)
    if not any(path.name.endswith(suffix) for suffix in EXTENSION_SUFFIXES):
        raise RuntimeError(f"未能确认实际加载的桥扩展 {path}")
    return _sha256(path)


def _compute(output: Path, bridge_commit: str) -> None:
    # 只有导出目录中的独立解释器进程走此分支。禁止回退到新模型给自己生成真值。
    import torch

    import tcg_ai

    package = Path.cwd() / "tcg_ai"
    if Path(tcg_ai.__file__).resolve() != package / "__init__.py":
        raise RuntimeError(f"没有导入指定 Git 版本的模型 {tcg_ai.__file__}")
    from tcg_ai.embeddings import load_aligned_card_features
    from tcg_ai.v4 import adapt_batch
    from tcg_ai.v4.checkpoint import build_v4_model_from_safetensors
    from tcg_ai.v4.training.runtime import bridge

    root = Path(os.environ["TCG_DATA_DIR"]).resolve()
    release = json.loads((root / "manifests/riftbound/current.json").read_bytes())
    (m1,) = [item for item in release["models"] if item["model_id"] == "M1_star_pureB"]
    files = {}
    for key, item in (("main_pack", release["pack"]), ("embeddings", release["embeddings"]), ("M1_star_pureB", m1)):
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root) or _sha256(path) != item["sha256"]:
            raise ValueError(f"参考输入与发行清单不符 {key}")
        files[key] = path

    ext = bridge()
    if ext.BRIDGE_GIT_SHA != bridge_commit:
        raise RuntimeError("参考进程未加载当前提交构建的桥")
    slots = list(range(36))
    decks = Path.cwd().parent / TRAIN_DECKS
    pool = ext.Feat4EnvPool(str(files["main_pack"]), str(decks), 36, known_to_viewer=True, enable_transition=True)
    table = load_aligned_card_features(
        pool.card_ids,
        files["embeddings"],
        struct_features=pool.card_struct_features(),
    )
    pool.reset([(i, (i + 1) % 36, 99000 + i) for i in slots], first_seat=0)
    for _ in range(2):
        if any(pool.step([(i, pool.encode(i, "set", [])) for i in slots])):
            raise RuntimeError("参考帧换牌失败")
    batch = pool.observe_and_legal_batch(slots, limit=4096)
    if int(batch["trans_valid"].sum()) != 36 or list(batch["model_slots"]) != slots or batch["errors"]:
        raise RuntimeError("参考帧应有 36 个有效槽位")
    model = build_v4_model_from_safetensors(files["M1_star_pureB"], table, card_ids=pool.card_ids)
    with torch.inference_mode():
        world = adapt_batch(batch["observation"], config=model.config)
        enc = model.encode(world)
        scores = model.score_actions(
            world,
            batch["sequences"],
            batch["frame_offsets"],
            batch["masks"],
            transition_feat=batch["transition_feat"],
            trans_valid=batch["trans_valid"],
        )
        if model.config.transition_dim != 28 or not scores.delta.count_nonzero():
            raise AssertionError("迁移前 M1 未产生有效的 28 维重排结果")
        results = {"h": enc.h, "v_pub_logit": enc.v_pub_logit, "delta": scores.delta, "log_pi": scores.log_pi}
    if any(
        not Path(module.__file__).resolve().is_relative_to(package)
        for name, module in sys.modules.items()
        if name.startswith("tcg_ai.") and getattr(module, "__file__", None)
    ):
        raise RuntimeError("参考进程混入导出目录以外的 tcg_ai 代码")
    metadata = {
        "source_commit": SOURCE_COMMIT,
        "host": platform.node(),
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "threads": torch.get_num_threads(),
        "bridge_git_sha": ext.BRIDGE_GIT_SHA,
        "bridge_sha256": _bridge_sha256(ext),
        "inputs": {key: _sha256(path) for key, path in files.items()},
    }
    with output.open("xb") as handle:
        torch.save({"metadata": metadata, "results": results}, handle)
    print(json.dumps({**metadata, "frames": 36, "reference_sha256": _sha256(output)}, indent=2))


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="新建的 Linux 基准文件，必须在本仓 target 下")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("此生成器仅用于 Linux 同机对照")
    git = ["git", "--no-optional-locks"]
    root = Path(subprocess.check_output([*git, "rev-parse", "--show-toplevel"], text=True).strip())
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    target = root / "target"
    output = args.out.resolve()
    if not output.is_relative_to(target) or output.exists():
        parser.error("请指定本仓 target 下尚不存在的输出文件")
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(
        [*git, "archive", SOURCE_COMMIT, "--", "ai/tcg_ai", TRAIN_DECKS],
        cwd=root,
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1"),
    )
    with tempfile.TemporaryDirectory(dir=target, prefix="m1-source-") as temp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(temp, filter="data")
        # 子进程以导出的 ai 为工作目录，使用同一个 Python 环境和安装好的桥。
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        env.pop("PYTHONPATH", None)
        env.pop("TCG_FEAT4_EXTENSION", None)
        command = (
            "import runpy, sys\n"
            "from pathlib import Path\n"
            "runpy.run_path(sys.argv[1])['_compute'](Path(sys.argv[2]), sys.argv[3])"
        )
        subprocess.run(
            [sys.executable, "-B", "-c", command, str(Path(__file__).resolve()), str(output), head],
            cwd=Path(temp) / "ai",
            env=env,
            check=True,
        )


if __name__ == "__main__":
    _main()
