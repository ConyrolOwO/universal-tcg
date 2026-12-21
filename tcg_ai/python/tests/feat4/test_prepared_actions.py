"""单路径快速分支和多路径回退在相同真实张量布局上的等价性。"""

import numpy as np
import pytest
import torch

from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.training.rollout.trajectory import merge_observations, pack_paths


def _two_paths():
    verb, stop = [0, 21, 0, 0], [0, 0, 0, 0]
    paths = []
    masks = []
    for slot in range(2):
        pointers = [[1, index, slot, 72 + slot] for index in [5, 6, 7]]
        paths.append([verb, pointers[slot], stop])
        masks.extend([[verb], pointers, [stop]])
    return pack_paths(paths), np.arange(3), pack_paths(masks)


def test_identity_batch_matches_gather_and_gradients(make_model, packed_world):
    """每帧一条路径时，对拍真实 KV 视图和显式 gather 的逐步分数与反向梯度"""
    raw = merge_observations([packed_world(12, 72), packed_world(15, 73, viewer=1)])
    paths = _two_paths()
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        model = make_model(16).to(device)
        inputs = adapt_batch(raw, device=device)
        world = model(inputs)
        action = ActionBatch.pack(inputs, *paths)
        assert action.aligned and action.frames.tolist() == [0, 1]
        direct = model.decoder.score_sequences(world, *paths)
        logits = model.decoder(world.h, world.valid, action.frames, action.targets)
        reference = model.decoder._scores(logits, action, 2)
        for key in ("log_p_t", "log_pi", "entropy", "z_loss"):
            torch.testing.assert_close(getattr(direct, key), getattr(reference, key), rtol=0, atol=1e-5)
        params = (world.h, model.decoder.layers[0].memory_kv.weight, model.encoder.layers[0].qkv.weight)
        left = torch.autograd.grad(direct.log_pi.sum(), params, retain_graph=True)
        right = torch.autograd.grad(reference.log_pi.sum(), params)
        for a, b in zip(left, right, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        if device == "cuda":
            assert world.host_keys is not None and world.host_keys.device.type == "cpu"
        stale = _two_paths()
        stale[2]["symbols"][1, 3] = 99
        with pytest.raises(ValueError, match="scope"):
            ActionBatch.pack(world, *stale)
        swapped = world.select(torch.tensor([1, 0], device=device))
        assert swapped.host_keys is None
        with pytest.raises(ValueError, match="scope"):
            ActionBatch.pack(swapped, *paths)


def test_equal_counts_are_not_enough_for_aligned_kv(make_model, packed_world):
    """路径总数等于帧数时仍须逐帧检查零条与多条路径"""
    raw = merge_observations([packed_world(12, 72), packed_world(15, 73, viewer=1)])
    world = make_model(16)(adapt_batch(raw))
    paths, _, masks = _two_paths()
    for csr in (paths, masks):
        symbols = csr["symbols"]
        symbols[symbols[:, 0] == 1, 2:] = [1, 73]
    batch = ActionBatch.pack(world, paths, np.array([0, 0, 2]), masks)
    assert not batch.aligned and batch.frames.tolist() == [1, 1]
