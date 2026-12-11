"""冻结诊断使用的资产解析、DLL 校验和模型加载接口。"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import (
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    load_card_table,
    load_public_net_from_weights,
    make_artifact_metadata,
)

from tcg_ai.contracts import ModelConfig, compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.v4 import V4Model, V4ModelConfig
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors
from tcg_ai.v4.training.runtime import bridge

AI = Path(__file__).resolve().parents[2]
ROOT = AI.parent
OUT = ROOT / "target/v45-l1-review"
SNAPS = ROOT / "runs/v4_base_feat4_3x4090/stage2_rnad/snapshots"
V3 = ROOT.parent / "universal-tcg-v2/runs/v3_audit_followup_20261209/rnad_u005000.inference.safetensors"


def local_bridge():
    """加载显式指定的隔离诊断 DLL 并核对实际模块路径

    Returns:
        已验证 ABI 和路径的扩展模块。
    """
    expected = ROOT / "crates/tcg-ai-bridge/target-l1/release/_tcg_ai_bridge.dll"
    if Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True) != expected.resolve(strict=True):
        raise ValueError("请使用本仓库 target-l1 下的 release 扩展")
    ext = bridge(training=False)
    if Path(ext.__file__).resolve() != expected.resolve():
        raise RuntimeError("实际加载路径与隔离 DLL 不一致")
    return ext


def world_pool(ext, count):
    """构造本地开表环境池

    Args:
        ext: 已校验的本地扩展。
        count: 环境数。

    Returns:
        符文战场环境池。
    """
    return ext.Feat4EnvPool(str(DEFAULT_PACK_PATH), str(DEFAULT_DECKS_DIR), count, known_to_viewer=True)


def frozen_model(pool, step, device):
    """按文件内配置严格加载 V4 推理快照

    Args:
        pool: 提供实际卡牌表及结构特征的环境。
        step: 快照更新步。
        device: 推理设备。

    Returns:
        处于 eval 模式的模型。
    """
    path = SNAPS / f"rnad_u{step:06d}.inference.safetensors"
    with safe_open(str(path), framework="pt") as handle:
        cfg = json.loads(handle.metadata()["model_config_json"])
    cfg["buckets"] = tuple(cfg["buckets"])
    table = load_aligned_card_features(pool.card_ids, DEFAULT_EMB_PATH, struct_features=pool.card_struct_features())
    model = V4Model(V4ModelConfig(**cfg), table)
    load_v4_inference_safetensors(
        path, model, card_ids_sha256=compute_card_ids_sha256(pool.card_ids), embedding_sha256=table.embedding_sha256
    )
    return model.to(device).eval()


def frozen_v3(pool, device):
    """加载固定的 V3 u5000 对手

    Args:
        pool: 提供有序卡牌表的环境。
        device: 推理设备。

    Returns:
        V3 公开推理服务。
    """
    cfg = ModelConfig.from_yaml(AI / "configs/model_v3_base.yaml")
    table = load_card_table(pool.card_ids, DEFAULT_EMB_PATH, struct_features=pool.card_struct_features())
    meta = make_artifact_metadata(cfg, table, DEFAULT_PACK_PATH, card_ids=pool.card_ids)
    net = load_public_net_from_weights(cfg, table, V3, device, pack_path=DEFAULT_PACK_PATH, expected_metadata=meta)
    return PublicInferenceService(net, device=device)


def save_result(name, payload):
    """原子写入带 DLL 摘要的本地结果

    Args:
        name: 输出文件名。
        payload: 含统计及原始结果的 JSON 对象。
    """
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / name
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    payload["dll"] = os.environ["TCG_FEAT4_EXTENSION"]
    with Path(payload["dll"]).open("rb") as file:
        payload["dll_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    payload["torch"] = str(torch.__version__)
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)
