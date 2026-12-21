"""V4 主干、图偏置、跨页概率和实机同构门禁。"""

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.encoder import unpack_relations
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.models.privileged import PrivilegedCritic
from tcg_ai.common.training.rollout.trajectory import merge_observations


def _paths(pointers, request=71):
    # 所有路径只在目标指针处发生分支，避免用页内条件概率掩盖错误。
    verb, stop = [0, 21, 0, 0], [0, 0, 0, 0]
    ptrs = [[1, i, 0, request] for i in pointers]
    paths = [[verb, p, stop] for p in ptrs]
    masks = [[verb], ptrs, [stop]] * len(ptrs)

    def csr(rows):
        return {
            "offsets": np.cumsum([0, *map(len, rows)], dtype=np.uint64),
            "symbols": np.array([symbol for row in rows for symbol in row], dtype=np.uint64),
        }

    return csr(paths), np.array([0, len(paths)]), csr(masks)


def _ordered(obs, *links):
    obs["ordered_targets"] = np.array([[0, *link] for link in links], dtype=np.int64).reshape(-1, 5)
    matrix = obs["rel_bitmask_u16"].reshape(len(obs["entity_dyn"]), -1)
    for source, _, _, target in links:
        matrix[source, target] |= 1 << 6
        matrix[target, source] |= 1 << 7
    return obs


@pytest.mark.parametrize(
    ("preset", "dims", "estimate"),
    [
        ("tiny", (4, 256, 8, 688), 6_100_000),
        ("base", (8, 512, 8, 1376), 35_100_000),
        ("large", (12, 768, 12, 2048), 107_000_000),
    ],
)
def test_tiers_forward_backward(preset, dims, estimate, packed_world):
    """校验三档的矩阵精确参数量、整网预算和策略价值联合反传"""
    cfg = getattr(V4ModelConfig, preset)()
    assert (cfg.encoder_layers, cfg.d_model, cfg.nhead, cfg.d_ff) == dims
    table = load_aligned_card_features([str(i) for i in range(16)])
    table.frozen_embeddings[2:].normal_(generator=torch.Generator().manual_seed(110))
    model = V4Model(cfg, table)
    assert len(model.decoder.layers) == 2
    assert model.decoder.verb_embedding is model.encoder.tokens.verb_embedding
    matrices = sum(
        m.weight.numel() for layer in model.encoder.layers for m in (layer.qkv, layer.out, layer.gate_up, layer.down)
    )
    layers, d, _, ff = dims
    assert matrices == layers * (4 * d**2 + 3 * d * ff)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CAPACITY {preset} matrices={matrices} public_trainable={total}")
    assert abs(total - estimate) < 0.1 * estimate
    encoded = model(adapt_batch(packed_world()))
    scores = model.decoder.score_sequences(encoded, *_paths([5, 7]))
    assert encoded.h.shape == (1, 12, d) and encoded.v_pub_logit.shape == (1,)
    assert ((encoded.value >= -1) & (encoded.value <= 1)).all()
    (encoded.v_pub_logit.sum() - scores.log_pi[0]).backward()
    for param in (
        model.encoder.layers[0].qkv.weight,
        model.encoder.tokens.card_projection.weight,
        model.encoder.tokens.card_id_embedding.weight,
        model.decoder.action_query.weight,
        model.encoder.value_head.q_val,
    ):
        assert torch.isfinite(param.grad).all() and param.grad.abs().max() > 0
    assert model.encoder.tokens.card_id_embedding.weight.grad[:2].count_nonzero() == 0


def test_multi_hot_and_public_scoring_gradient(make_model, packed_world):
    """零初始化时以梯度区分得分边，更新后检查公开胜率的非零变化"""
    model = make_model(16).eval()
    layers = model.encoder.layers
    assert len({id(layer.rel_bias.weight) for layer in layers}) == len(layers)
    assert all(torch.count_nonzero(layer.rel_bias.weight) == 0 for layer in layers)
    plain = model(adapt_batch(packed_world())).v_pub_logit
    obs = packed_world()
    rel = obs["rel_bitmask_u16"].reshape(12, 12)
    rel[3, 1], rel[1, 3] = 1 << 10, 1 << 11
    marked = model(adapt_batch(obs)).v_pub_logit
    torch.testing.assert_close(plain, marked, rtol=0, atol=0)
    marked.sum().backward()
    w = layers[0].rel_bias.weight
    assert (w.grad[:, 10:12].abs().sum(0) > 0).all()
    with torch.no_grad():
        w[:, 10:12].copy_(w.grad[:, 10:12].sign())
        w[:, 6].fill_(0.375)
        bits = torch.tensor([64, 1024, 1088, 32768], dtype=torch.uint16)
        multi_hot = unpack_relations(bits)
        assert multi_hot[3].sum() == multi_hot[3, 15] == 1
        a, b, both, _ = layers[0].rel_bias(multi_hot)
        torch.testing.assert_close(a + b, both, atol=1e-6, rtol=0)
        shift = (model(adapt_batch(obs)).v_pub_logit - plain).abs().item()
        print(f"SCORES_FOR value_shift={shift:.8g} grad={w.grad[:, 10:12].abs().max().item():.8g}")
        assert shift > 1e-7


def test_ordered_bias_local_swaps_and_overflow(make_model, packed_world):
    """单一端点位图下检验链内顺序，含同端点重复边和超过第 32 条的溢出序号"""
    model = make_model(16)
    first = [(3, 1, 0, 5), (3, 1, 1, 6), (4, 1, 0, 6), (4, 1, 1, 5)]
    second = [(s, r, 1 - o, t) for s, r, o, t in first]
    left, right = (_ordered(packed_world(), *links) for links in (first, second))
    np.testing.assert_array_equal(left["rel_bitmask_u16"], right["rel_bitmask_u16"])
    delta = (model(adapt_batch(left)).h - model(adapt_batch(right)).h).abs().max()
    assert delta.item() > 1e-5
    links = [(3, 2, i, 5 + i % 4) for i in range(45)]
    batch = adapt_batch(_ordered(packed_world(), *links))
    assert batch.groups[0].links.shape == (45, 5)
    # 仅交换同属溢出桶的最后两个序号，基础矩阵和每个端点的重数保持不变。
    changed = [(s, r, 87 - o if o >= 43 else o, t) for s, r, o, t in links]
    alternate = adapt_batch(_ordered(packed_world(), *changed))
    assert torch.equal(batch.groups[0].relations, alternate.groups[0].relations)
    result = model(batch)
    shift = (result.h - model(alternate).h).abs().max().item()
    assert shift > 1e-5
    result.v_pub_logit.sum().backward()
    layer = model.encoder.layers[0]
    assert layer.ordered.overflow.weight.grad.abs().max() > 0
    print(f"ORDERED swap={delta.item():.8g} overflow={shift:.8g} links={len(links)}")


def test_ordered_targets_keep_frame_and_row_order_when_interleaved(packed_world):
    """帧间交错时保留公开原始顺序、各页边顺序和跨页边校验"""
    first = _ordered(packed_world(), (3, 1, 4, 5), (4, 2, 2, 6), (3, 1, 1, 5))
    middle = packed_world(request=72)
    last = _ordered(packed_world(270, request=73), (3, 1, 8, 262), (3, 2, 1, 7), (5, 1, 0, 263), (5, 2, 3, 4))
    grouped = merge_observations([first, middle, last])
    expected = adapt_batch(grouped)
    targets = grouped["ordered_targets"][[3, 0, 4, 1, 5, 2, 6]]
    interleaved = {**grouped, "ordered_targets": targets}
    actual = adapt_batch(interleaved)

    np.testing.assert_array_equal(actual.links.numpy(), targets)
    np.testing.assert_array_equal(targets, grouped["ordered_targets"][[3, 0, 4, 1, 5, 2, 6]])
    assert actual.cross_links.shape == (2, 5)
    torch.testing.assert_close(actual.cross_links, expected.cross_links, rtol=0, atol=0)
    torch.testing.assert_close(actual.cross_relations, expected.cross_relations, rtol=0, atol=0)
    for actual_group, expected_group in zip(actual.groups, expected.groups, strict=True):
        torch.testing.assert_close(actual_group.links, expected_group.links, rtol=0, atol=0)
        torch.testing.assert_close(actual_group.relations, expected_group.relations, rtol=0, atol=0)

    bad_frames = targets.copy()
    bad_frames[3, 0] = len(grouped["frames"])
    with pytest.raises(ValueError, match="invalid frame in ordered_targets"):
        adapt_batch({**interleaved, "ordered_targets": bad_frames})
    reversed_bit_missing = grouped["rel_bitmask_u16"].copy()
    frame = grouped["frames"][2]
    reversed_bit_missing[int(frame[7] + 262 * frame[4] + 3)] = 0
    with pytest.raises(ValueError, match="Targets bit"):
        adapt_batch({**interleaved, "rel_bitmask_u16": reversed_bit_missing})


@torch.no_grad()
def test_cross_page_one_pointer_distribution(make_model, packed_world):
    """跨页指针作为一个完整候选轴，拒绝上一个请求的旧键"""
    model = make_model(16).eval()
    obs = _ordered(packed_world(270), (3, 2, 39, 262), (3, 2, 40, 263))
    paged = adapt_batch(obs)
    assert len(paged.groups) == 2 and max(g.valid.size(1) for g in paged.groups) <= 256
    assert paged.cross_links.shape == (2, 5) and paged.cross_relations.shape == (4, 4)
    merged = model(paged)
    exact = model(adapt_batch(obs, paged=False))
    assert merged.h.shape == exact.h.shape == (1, 270, 256)
    assert merged.valid.all() and (merged.h.norm(dim=-1) > 0).all()
    changed = _ordered(packed_world(270), (3, 2, 40, 262), (3, 2, 39, 263))
    delta = (model(adapt_batch(changed)).h - merged.h).abs().max().item()
    assert delta > 1e-5
    paths = _paths(range(270))
    scores = model.decoder.score_sequences(merged, *paths)
    mass = scores.log_pi.double().exp()
    assert mass.shape == (270,) and (mass > 0).all()
    assert abs(mass.sum().item() - 1) < 1e-6
    assert 0 < mass[256:].sum().item() < 1
    # 独立地将同一前缀的全部指针 logits 一次归一化，核对每个指针。
    raw = model.decoder(merged.h, merged.valid, torch.tensor([0]), torch.tensor([[21, 32]]))
    ref = raw[0, 1, 32 : 32 + 270].float().log_softmax(-1)
    torch.testing.assert_close(scores.log_pi, ref, atol=1e-5, rtol=0)
    hidden = model(adapt_batch(packed_world(269, request=72)))
    returned = model(adapt_batch(packed_world(270, request=73)))
    with pytest.raises(ValueError, match="out of range"):
        model.decoder.score_sequences(hidden, *paths)
    # 使用在三帧都合法的索引，单独隔离过期请求号的拒绝条件。
    for world in (hidden, returned):
        with pytest.raises(ValueError, match="scope|stale"):
            model.decoder.score_sequences(world, *_paths([5, 268]))
    fresh = model.decoder.score_sequences(returned, *_paths([5, 269], request=73))
    assert abs(fresh.log_pi.exp().sum().item() - 1) < 1e-6
    print(f"PAGES targets={mass.numel()} mass_error={abs(mass.sum().item() - 1):.8g} cross_shift={delta:.8g}")


def test_privileged_gradient_isolation_after_learning(packed_world):
    """零初始化和更新后分别反传，防止零输出权重掩盖错误的共享梯度"""
    torch.manual_seed(71)
    model = V4Model(V4ModelConfig.tiny(), torch.randn(18, 1024))
    critic = PrivilegedCritic(model.config)
    opt = torch.optim.SGD(critic.parameters(), lr=0.05)
    batch = adapt_batch(packed_world())
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        world = model(batch)
        private = model.encoder.tokens.project_cards(torch.tensor([[4, 5, 6]]))
        private.retain_grad()
        world.h.retain_grad()
        valid = torch.tensor([[True, True, False]])
        value = critic(world, private, valid)
        if not step:
            assert torch.equal(value, world.value)
        else:
            assert not torch.equal(value, world.value)
            alternate = critic(world, private.flip(1), valid)
            assert not torch.equal(value, alternate)
        (value - 0.85).square().mean().backward()
        assert world.h.grad is None and private.grad is None
        assert all(p.grad is None or not p.grad.count_nonzero() for p in model.parameters())
        assert critic.delta[-1].weight.grad.abs().max() > 0
        if step:
            assert critic.private_proj.weight.grad.abs().max() > 0
            assert critic.public_proj.weight.grad.abs().max() > 0
        opt.step()


def test_dynamic_fullgraph_capture(make_model, packed_world):
    """用 eager 后端验证动态图的整图捕获和反传，无需 Triton"""
    model = make_model(16)
    batch = adapt_batch(_ordered(packed_world(), (3, 1, 0, 6), (4, 2, 41, 7)))
    paths = _paths([5, 7])
    expected = model(batch)
    ref = model.decoder.score_sequences(expected, *paths)
    keys = set(model.state_dict())
    model.enable_compile(backend="eager")
    with torch.no_grad():
        compiled = model(batch)
        scores = model.decoder.score_sequences(compiled, *paths)
    torch.testing.assert_close(compiled.h, expected.h)
    torch.testing.assert_close(scores.log_pi, ref.log_pi)
    assert set(model.state_dict()) == keys

    # 训练路径将整帧组装、价值读出和策略前向放在同一张图里，CSR 校验留在图外。
    actions = ActionBatch.pack(expected, *paths)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def joint(inputs, frames, targets):
        encoded = model(inputs)
        return encoded, model.decoder(encoded.h, encoded.valid, frames, targets)

    trained, logits = joint(batch, actions.frames, actions.targets)
    trained.h.retain_grad()
    policy = model.decoder._scores(logits, actions, 1)
    torch.testing.assert_close(policy.log_pi, ref.log_pi)
    torch.testing.assert_close(trained.v_pub_logit, expected.v_pub_logit)
    (trained.v_pub_logit.sum() - policy.log_pi[0]).backward()
    assert trained.h.grad.isfinite().all() and trained.h.grad.abs().max() > 0
    assert model.encoder.layers[0].rel_bias.weight.grad.abs().max() > 0
    assert model.decoder.action_query.weight.grad.abs().max() > 0


def test_cpu_cuda_same_graph(ext, pack_path, decks_dir, make_model):
    """对同一实包观察使用相同权重和 SDPA 路径，检查公开价值、策略及反传"""
    from tcg_ai.common.inference.policy import enumerate_actions

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True)
    pool.reset([(0, 1, 3011), (3, 4, 3012)])
    obs = pool.observe()
    paths = enumerate_actions(pool, obs)
    model = make_model(len(pool.card_ids))
    baseline = None
    for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        model.to(device).zero_grad(set_to_none=True)
        batch = adapt_batch(obs, ext.FEAT4_COLUMNS, device=device)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        world = model(batch)
        scores = model.decoder.score_sequences(world, *paths)
        (world.v_pub_logit.mean() - scores.log_pi.mean()).backward()
        if device == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        assert model.encoder.layers[0].qkv.weight.grad.abs().max() > 0
        assert torch.isfinite(model.decoder.action_query.weight.grad).all()
        outputs = torch.cat((world.value, scores.log_pi)).detach().cpu()
        assert outputs.isfinite().all()
        if baseline is None:
            baseline = outputs
        torch.testing.assert_close(outputs, baseline, rtol=2e-5, atol=2e-5)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
        err = (outputs - baseline).abs().max().item()
        print(f"SMOKE {device} frames=2 actions={len(scores.log_pi)} ms={ms:.2f} cuda_MiB={peak:.2f} max_abs={err:.8g}")


def test_empty_observation(make_model, packed_world):
    """全部环境均已结束时，编码器返回空的公开批次"""
    raw = {key: value[:0] if isinstance(value, np.ndarray) else value for key, value in packed_world().items()}
    result = make_model(16)(adapt_batch(raw))
    assert result.h.shape == (0, 0, 256) and result.value.shape == (0,)


def test_autocast_ordered_and_optional_card_table(ext, pack_path, decks_dir, packed_world):
    """以可用卡文表检查混合精度下的重边累加、跨页注意力和策略梯度"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    path = os.environ.get("TCG_EMB_PATH")
    table = load_aligned_card_features(pool.card_ids, Path(path) if path else None, fallback_emb_dim=1024)
    assert table.matched_count == (len(pool.card_ids) if path else 0)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    model = V4Model(V4ModelConfig.tiny(), table).to(device)
    obs = _ordered(packed_world(270), (3, 1, 0, 5), (3, 2, 33, 5), (4, 2, 44, 263))
    batch = adapt_batch(obs, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        world = model(batch)
        scores = model.decoder.score_sequences(world, *_paths([5, 263]))
        loss = world.v_pub_logit.mean() - scores.log_pi[0]
    assert scores.log_pi.dtype == torch.float32 and torch.isfinite(loss)
    assert abs(scores.log_pi.exp().sum().item() - 1) < 1e-6
    loss.backward()
    grad = model.encoder.layers[-1].ordered.overflow.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    print(f"BF16 {device} matched={table.matched_count}/{table.total_cards} emb_dim={table.emb_dim}")
