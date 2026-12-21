"""在独立诊断 DLL 上加载冻结权重并保存完整合法动作帧。"""

import hashlib
import json

import numpy as np

from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training.runtime import DATA_ROOT, ROOT
from tcg_ai.common.training.runtime import DEFAULT_EMB as EMB
from tcg_ai.common.training.runtime import DEFAULT_PACK as PACK
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, save_frame, split_paths

DEFAULT = ROOT / "target/v45-l1-review"
WEIGHTS = DATA_ROOT / "runs/riftbound/stage2_rnad/snapshots/rnad_u008000.inference.safetensors"
BUCKETS = ("hostile_target", "hostile_nontarget", "own_top", "near_terminal")


def _write(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def _pool(ext, n=1):
    return ext.Feat4EnvPool(
        str(PACK), str(ROOT / "tcg_database/games/riftbound/decks/tournament"), n, known_to_viewer=True
    )


def _model(pool, device):
    ids = list(pool.card_ids)
    table = load_aligned_card_features(ids, EMB, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    net = V4Model(V4ModelConfig.base(), table)
    load_v4_inference_safetensors(
        WEIGHTS,
        net,
        card_ids_sha256=compute_card_ids_sha256(ids),
        embedding_sha256=table.embedding_sha256
        or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest(),
    )
    return net.to(device).eval()


def _read(pool, slot=0, limit=8192):
    batch = pool.observe_and_legal_batch([slot], limit)
    if any(batch["errors"]):
        raise ValueError(batch["errors"])
    if len(batch["forced_slots"]):
        return None
    if not batch["exhaustive"][0]:
        return None
    return batch["observation"], batch["sequences"], batch["masks"]


def _classify(obs, seqs, cards):
    if not int(obs["global"][0, 18]) or not int(obs["global"][0, 6]):
        return None
    pos = np.flatnonzero((obs["token_header"][:, 0] == 11) & (obs["entity_dyn"][:, 5] == 1))
    if len(pos) != 1:
        return None
    top = int(pos[0])
    own = bool(obs["entity_dyn"][top, 8])
    links = obs["ordered_targets"]
    targets = links[links[:, 1] == top, 4].astype(int)
    paths = split_paths(seqs)
    if not any(p[0, 1] == 1 for p in paths):
        return None
    acts = [i for i, p in enumerate(paths) if p[0, 1] in (5, 6, 7, 9, 15, 16, 17)]
    reactive_cards = {
        cards[int(obs["token_header"][int(p[1, 1]), 4])]
        for p in [paths[i] for i in acts]
        if len(p) > 2 and p[1, 0] == 1 and obs["token_header"][int(p[1, 1]), 4] >= 0
    }
    score = bool(obs["entity_dyn"][top, 15])
    d = int(obs["token_header"][top, 4])
    tags = []
    if score and int(obs["global_player"][int(not own), 3]) <= 1:
        tags.append("near_terminal")
    if own and acts:
        tags.append("own_top")
    if not own and len(targets) and any(obs["entity_dyn"][i, 8] for i in targets) and acts:
        tags.append("hostile_target")
    if not own and not len(targets) and acts:
        tags.append("hostile_nontarget")
    return {
        "tags": tags,
        "response_indices": acts,
        "target_tokens": targets.tolist(),
        "top_token": top,
        "top_card": cards[d] if d >= 0 else None,
        "reactive_cards": sorted(reactive_cards),
    }


def _persist(out, manifest, key, fields, record, cards):
    obs, seqs, masks = record
    names = action_names(obs, seqs, cards)
    file = f"frames/{key}.npz"
    save_frame(out / file, obs, seqs, masks, names)
    manifest[key] = {
        **fields,
        "id": key,
        "file": file,
        "actor": int(obs["frames"][0, 0]),
        "request": int(obs["frames"][0, 1]),
    }
    _write(out / "frame_manifest.json", list(manifest.values()))
