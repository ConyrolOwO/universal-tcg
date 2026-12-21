"""V4.3 公开信念的物理基线、因果训练、温度、闭表权限与多世界回归。"""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tcg_ai.common.checkpoint.weights import load_v4_belief_safetensors, save_v4_belief_safetensors
from tcg_ai.common.feat4 import adapt_batch, evaluate_mcts_wave
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.inference.policy import sample_belief_worlds
from tcg_ai.common.models.belief_net import BeliefNet, BeliefScores
from tcg_ai.common.training.learner.belief import supervision_loss
from tcg_ai.common.training.learner.belief_metrics import fit_temperature
from tcg_ai.common.training.rollout.belief_data import BeliefExample
from tcg_ai.common.training.rollout.trajectory import merge_observations


def _model(pool=None):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        table = (
            torch.randn(1108, 1088)
            if pool is None
            else load_aligned_card_features(pool.card_ids, struct_features=pool.card_struct_features())
        )
        return BeliefNet(table).eval()


def _toy(packed_world, n=12):
    obs = packed_world(n)
    obs["opp_pool"] = np.array([[0, card, 1] for card in (1, 2, 3)], dtype=np.int64)
    obs["global_player"][1, 8:10] = 1
    return obs


def _real(ext, pack_path, decks_dir):
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_privileged=True)
    pool.reset([(pool.deck_ids.index("budapest-08"), pool.deck_ids.index("budapest-10"), 43001)])
    for _ in range(2):
        pool.step(pool.tactical_actions())
    for _ in range(51):
        pool.step(pool.tactical_actions(0.85, 0.08))
    spec, _ = ext.Feat4MctsBatchSearch.belief_plan(pool, 0)
    cards = pool.observe_privileged(top_k=0)["cards"]
    labels = (cards[cards[:, 1] == 1, 0].tolist(), sorted(cards[cards[:, 1] == 0, 0].tolist()))
    assert len(spec.eligible) == len(labels[0]) == 1 and spec.hand_size > 1
    return pool, spec, labels


def test_architecture_four_world_and_public_features(ext, packed_world):
    """四层编码器和两层解码器仅使用公开图，精确区分整手先验与受限后验"""
    model = _model()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 4_000_000 <= count <= 6_000_000
    assert (model.config.d_model, model.config.nhead, len(model.layers), len(model.decoder)) == (256, 8, 4, 2)
    assert torch.count_nonzero(model.tokens.card_id_embedding.weight) == 0
    spec = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1)
    obs = _toy(packed_world)
    mem = model.encode(adapt_batch(obs))
    np.testing.assert_allclose(mem.pool_features[0, :, 2].tolist(), [1 / 3] * 3, atol=1e-12)
    labels = [([a], [b]) for a, b in [(1, 2), (1, 3), (2, 1), (2, 3)]]
    scores = model.score(mem.select(torch.zeros(4, dtype=torch.long)), [spec] * 4, labels)
    probabilities = (-scores.joint).exp()
    np.testing.assert_allclose(probabilities.tolist(), [0.25] * 4, atol=1e-12)
    assert (scores.joint - scores.loss_con - scores.loss_hand).abs().max() < 1e-12
    marginal = np.bincount([p[1][0] for p in labels], weights=probabilities.tolist())[1:]
    np.testing.assert_allclose(marginal, [0.25, 0.25, 0.5], atol=1e-12)
    print("BELIEF_PARAMS", count, "FOUR_WORLD", marginal.tolist())
    # 仅对手控制的实牌增加总量。历史留费应影响候选 token，且历史出现不重复计数。
    obs["token_header"][5, 4] = 2
    obs["rel_bitmask_u16"].reshape(12, 12)[5, 2] = 4
    obs["token_header"][6] = [12, 1, 1, 0, -1]
    obs["history_event"] = np.array([[6, 0, 5, 0, 1, 3, 1, 1, 2, 3, 0, 4, 0, 0]])
    totals = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1, public_totals=[1, 2, 1])
    a = model.encode(adapt_batch(obs), [totals])
    obs["history_event"][0, 10] = 4
    b = model.encode(adapt_batch(obs), [totals])
    assert a.pool_features[0, 1].tolist() == pytest.approx([0.25, 0.5, 1 / 3])
    # 公开场面再出现一个同名复制体时，构筑总量仍然来自物理先验。
    obs["token_header"][7, 4] = 2
    obs["rel_bitmask_u16"].reshape(12, 12)[7, 2] = 4
    copied = model.encode(adapt_batch(obs), [totals])
    assert torch.equal(copied.pool_features, a.pool_features)
    with pytest.raises(ValueError, match="multiplicities"):
        model.score(mem, [totals], [labels[0]])
    assert (a.h[0, -3:] - b.h[0, -3:]).abs().max() > 1e-7
    paged = model.encode(adapt_batch(merge_observations([_toy(packed_world, 270), obs])))
    assert paged.valid.sum(1).tolist() == [273, 15]
    with pytest.raises(ValueError, match="illegal"):
        model.score(mem, [spec], [([1], [1])])


def test_true_concealed_prefix_parallel_incremental_and_rust(ext, pack_path, decks_dir):
    """实包盖伏和手牌的前缀掩码、增量缓存、并行监督与 Rust 联合评分对齐"""
    pool, spec, labels = _real(ext, pack_path, decks_dir)
    net = _model(pool)
    world = adapt_batch(pool.observe())
    memory = net.encode(world, [spec])
    prior = net.score(memory, [spec], [labels])
    base = spec.score(*labels)
    zero_error = abs(prior.joint.item() + base["log_p_joint"])
    assert zero_error < 1e-9
    torch.nn.init.normal_(net.query.weight, std=0.004)
    net.temperature = 1.63
    result = net.score(memory, [spec], [labels])
    con, hand = labels
    keys, _ = net._candidates(memory, [spec])
    context = net._context(memory)
    previous = net.start.view(1, 1, -1)
    past = None
    residuals = []
    errors = []
    for j, card in enumerate(con + hand):
        stage = torch.tensor([[int(j >= len(con))]])
        inc, past = net._decode(previous, stage, keys, context, memory.valid[:, None, None, :], past, j)
        errors.append((inc[0, 0] - result.delta[0, j]).abs().max().item())
        delta = (result.delta[0, j] / net.temperature).tolist()
        step = spec.step(con[:j], hand[: max(0, j - len(con))], delta)
        expected = (result.prior[0, j] + result.delta[0, j] / net.temperature).log_softmax(-1)
        np.testing.assert_allclose(expected.tolist(), step["log_prob"], atol=1e-9, rtol=0)
        assert np.array_equal(torch.isfinite(expected).numpy(), step["mask"])
        residuals.append(delta)
        previous = keys[:, [spec.card_ids.index(card)]]
    assert max(errors) < 1e-6
    for checked in (spec.score(con, hand, residuals), spec.complete(con, hand, 17, residuals)):
        assert abs(result.loss_con.item() + checked["log_p_con"]) < 1e-7
        assert abs(result.loss_hand.item() + checked["log_p_hand"]) < 1e-7
        assert abs(result.joint.item() + checked["log_p_joint"]) < 1e-7
    draws = net.sample(memory, [spec], draws=16, seed=12)[0]
    for draw in draws:
        assert draw["hand"].tolist() == sorted(draw["hand"].tolist())
        assert Counter([*draw["concealed"], *draw["hand"], *draw["deck"]]) == Counter(dict(spec.inventory))
    result.joint.mean().backward()
    assert net.tokens.card_projection.weight.grad.norm() > 0 and net.layers[0].rel_bias.weight.grad.norm() > 0
    print("BELIEF_RUST zero=", zero_error, "serial_max=", max(errors), "steps=", len(errors))


def test_unknown_list_one_card_exact_invariance(ext, pack_path, decks_dir, tmp_path):
    """原生闭表只换对手未揭示的一张牌，非零网络记忆、残差与同种子世界逐位相同"""
    source = Path(decks_dir) / "budapest-04.json"
    original = json.loads(source.read_text(encoding="utf8"))
    alternate = json.loads(source.read_text(encoding="utf8"))
    alternate["deck_id"] = "one-card-alternate"
    for card in alternate["deck"]["sections"]["main"]:
        card["count"] += {"riftbound:orianna-exquisite": -1, "riftbound:reckless-innovator": 1}.get(card["card_id"], 0)
    for i, record in enumerate([original, alternate]):
        (tmp_path / f"deck{i}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
    pool = ext.Feat4EnvPool(pack_path, str(tmp_path), 1, known_to_viewer=False, enable_privileged=True)
    own = pool.deck_ids.index(original["deck_id"])
    model = _model(pool)
    torch.nn.init.normal_(model.query.weight, std=0.007)
    snapshots = []
    for opp in (own, 1 - own):
        pool.reset([(own, opp, 311)], first_seat=0)
        for _ in range(2):
            pool.step([(0, pool.encode(0, "set", []))])
        obs = pool.observe()
        assert obs["frames"][0, 0] == 0 and not len(obs["opp_pool"])
        spec, _ = ext.Feat4MctsBatchSearch.belief_plan(pool, 0, hypothesis=own)
        assert spec.public_totals is None
        mem = model.encode(adapt_batch(obs), [spec])
        assert mem.pool_ids.numel() == mem.pool_features.numel() == 0
        draw = spec.sample(7)
        score = model.score(mem, [spec], [(draw["concealed"], draw["hand"])])
        assert (score.prior[torch.isfinite(score.prior)] == 0).all()
        samples = model.sample(mem, [spec], draws=16, seed=13)[0]
        # 仅在推理完成后读取独立侧表以确认两份测试输入的真实隐藏区确有一张差异。
        truth = pool.observe_privileged(top_k=40)["cards"]
        hidden = Counter(truth[truth[:, 2] == 0, 0].tolist())
        snapshots.append((mem.h, score.delta, score.joint, [s["hand"].tolist() for s in samples], hidden))
    a, b = snapshots
    for left, right in zip(a[:3], b[:3], strict=True):
        assert torch.equal(left, right)
    assert a[3] == b[3] and sum((a[4] - b[4]).values()) == sum((b[4] - a[4]).values()) == 1
    with pytest.raises(ValueError):
        pool.reset([(own, own, 311)], first_seat=2)
    with pytest.raises(ValueError):
        ext.Feat4Belief([(1, 1)], [], 1, known_to_viewer=False, public_totals=[2])
    print("CLOSED_LIST swapped=1 draws=16 exact=True")


def test_event_likelihood_and_calibration(ext, packed_world):
    """只监督一张可见手牌事件，边际化盖伏并检验残差缩温严格降损"""
    model = _model()
    spec = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1)
    row = BeliefExample(
        _toy(packed_world), spec, "game", 7, "visible", "observer", ("x", "y"), "train", "visible", revealed=[3]
    )
    loss = supervision_loss(model, [row], event_draws=8, seed=88)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-10)
    loss.backward()
    assert model.query.weight.grad.norm() > 0
    valid = torch.ones(4, 1, dtype=torch.bool)
    delta = torch.tensor([[[4.0, 0.0]]] * 4, dtype=torch.double)
    targets = torch.tensor([[0], [0], [0], [1]])
    scores = BeliefScores(delta, torch.zeros_like(delta), targets, valid, ~valid, 1.0)
    t = fit_temperature([scores])
    assert t == pytest.approx(4 / math.log(3), abs=1e-6)
    assert scores.nll(t).mean() < scores.joint.mean()
    for invalid in [0.0, -1.0, math.inf, math.nan]:
        with pytest.raises(ValueError):
            scores.nll(invalid)


def test_independent_atomic_checkpoint(tmp_path):
    """拒绝串载、元数据错配与损坏末端张量，加载失败不能污染旧模型或温度"""
    net = _model()
    net.temperature = 2.75
    path = tmp_path / "belief.safetensors"
    hashes = {"card_ids_sha256": "a" * 64, "embedding_sha256": "b" * 64}
    save_v4_belief_safetensors(path, net, **hashes)
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
        weights = {k: f.get_tensor(k).clone() for k in f.keys()}
    assert not any("card_table" in k or "critic" in k or "private" in k for k in weights)
    assert float(meta["temperature"]) == 2.75
    target = _model()
    load_v4_belief_safetensors(path, target, **hashes)
    for left, right in zip(net.parameters(), target.parameters(), strict=True):
        assert torch.equal(left, right)
    assert target.temperature == net.temperature
    target.train()
    target.temperature = 1.7
    with torch.no_grad():
        target.start.fill_(17)
    before = {k: v.detach().clone() for k, v in target.named_parameters()}
    invalid = tmp_path / "invalid.safetensors"
    for field, value in (
        ("feat_abi_version", "feat3"),
        ("belief_config_json", "{}"),
        ("temperature", "0"),
        ("card_ids_sha256", "c" * 64),
        ("embedding_sha256", "c" * 64),
        ("card_table_sha256", "c" * 64),
        ("temperature", "nan"),
        ("temperature", None),
    ):
        bad = {**meta, field: value}
        if value is None:
            del bad[field]
        save_file(weights, invalid, metadata=bad)
        with pytest.raises(ValueError):
            load_v4_belief_safetensors(invalid, target, **hashes)
    for corrupt in (
        dict(weights, extra=torch.zeros(1)),
        {k: v for k, v in weights.items() if k != "start"},
        dict(weights, **{"query.weight": torch.full_like(weights["query.weight"], torch.nan)}),
    ):
        save_file(corrupt, invalid, metadata=meta)
        with pytest.raises(ValueError):
            load_v4_belief_safetensors(invalid, target, **hashes)
    assert target.training and target.temperature == 1.7
    for k, p in target.named_parameters():
        assert torch.equal(p, before[k])
    target.tokens.card_table[5, 0] += 1
    with pytest.raises(ValueError, match="card_table_sha256"):
        load_v4_belief_safetensors(path, target, **hashes)


def test_sixteen_world_submission(ext, pack_path, decks_dir, make_model):
    """真实有盖伏根一次生成十六份完整合法分配，搜索逐份验收后提交动作"""
    pool, _, _ = _real(ext, pack_path, decks_dir)
    net = _model(pool)
    worlds = sample_belief_worlds(net, pool, 0, 16, 43)
    search = ext.Feat4MctsBatchSearch(
        pool, [0], assignments=[worlds], options={"sims_per_world": 1, "deadline_ms": 30000, "quiescence_depth": 2}
    )
    policy = make_model(len(pool.card_ids)).eval()
    while not search.is_done():
        search.apply_leaf_evaluations(evaluate_mcts_wave(policy, search))
    (result,) = search.finish()
    assert result["worlds_validated"] == result["completed_sims"] == len(worlds) == 16
    pool.step([(0, result["best_action"])])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 分块边际评测")
def test_cuda_chunk_preserves_prefix_rng(ext, packed_world):
    """两个根分别抽取非整块的 257 个世界，分块与原始联合采样逐位一致"""
    model = _model().cuda()
    spec = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1)
    batch = adapt_batch(merge_observations([_toy(packed_world), _toy(packed_world)]), device="cuda")
    with torch.inference_mode():
        memory = model.encode(batch, [spec, spec])
        expected = model._generate(memory, [spec, spec], 257, 55, 1.0, complete=False)
        actual = model.marginals(memory, [spec, spec], draws=257, seed=55)
    np.testing.assert_array_equal(actual, expected)
