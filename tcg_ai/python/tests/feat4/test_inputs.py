"""V4 Token ABI、公开历史、分桶和动态特征的定向回归。"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.embeddings import TokenEncoder


def _encoder(**options):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(81)
        return TokenEncoder(V4ModelConfig.tiny(**options), torch.randn(16, 32))


def test_contract_and_live_bridge(ext, pack_path, decks_dir):
    """从真实开局检查 19 张世界表与动作表的顺序和作用域"""
    assert len(FEAT4_COLUMNS) == 20
    for name, cols in FEAT4_COLUMNS.items():
        assert cols == tuple(ext.FEAT4_COLUMNS[name])
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True)
    pool.reset([(0, 1, 3000), (1, 0, 3001)])
    obs = pool.observe()
    batch = adapt_batch(obs, ext.FEAT4_COLUMNS)
    assert batch.opp_pool.shape[0] > 0
    assert batch.frames.shape == (2, 10)
    assert torch.equal(batch.valid.sum(1), batch.frames[:, 4])
    assert torch.equal(batch.scope, batch.frames[:, :2])
    assert sum(len(g.owners) for g in batch.groups) == int(batch.valid.sum())
    struct = pool.card_struct_features()
    legacy_pool = ext.RiftboundEnvPool(pack_path, decks_dir, 1)
    assert struct.shape == (len(pool.card_ids) + 2, 64) and struct.dtype == np.float32
    assert np.count_nonzero(struct) > 0 and np.array_equal(struct, legacy_pool.card_struct_features())
    table = load_aligned_card_features(pool.card_ids, struct_features=struct, fallback_emb_dim=1024)
    enc = TokenEncoder(V4ModelConfig(), table)
    assert enc.card_projection.in_features == 1024 + table.struct_features.shape[1]
    assert not enc.card_table.requires_grad
    for group in batch.groups:
        h = enc(group)
        assert torch.isfinite(h).all()
        assert h[~group.valid].count_nonzero() == 0


def test_card_offsets_draw_redaction_and_keyword_sign_bit(packed_world):
    """核对定义号 0、两种哨兵及最高关键词位，抓牌不依赖支付原型"""
    obs = packed_world()
    obs["token_header"][5:8, 4] = [-1, 0, 1]
    obs["token_header"][8:11, 0] = 12
    obs["history_event"] = np.array(
        [
            [8, 1, -1, 1, 0, 1, 4, 0, -2, 0, 2, 3, 0, 0],
            [9, 0, 3, 1, 0, 1, 4, 0, -1, 0, 2, 3, 0, 0],
            [10, 0, 5, 0, 1, 7, 4, 1, 0, 2, 2, 3, 1, 0],
        ],
        dtype=np.int64,
    )
    obs["entity_dyn"][5:8, 34] = [np.iinfo(np.int64).min + 1, -1, 1 << 62]
    group = adapt_batch({"observation": obs}).groups[0]
    assert group.card_ids[0, 5:11].tolist() == [0, 2, 3, 1, 0, 2]
    assert group.keywords[0, 5].nonzero().flatten().tolist() == [0, 63]
    assert group.keywords[0, 6].sum() == 64
    assert group.keywords[0, 7].nonzero().flatten().tolist() == [62]
    enc = _encoder()
    before = enc(group)
    with torch.no_grad():
        enc.verb_embedding.weight[3].add_(1)
    after = enc(group)
    torch.testing.assert_close(before[0, 8], after[0, 8])
    assert not torch.equal(before[0, 9], after[0, 9])
    obs["history_event"][0, 8] = 0
    with pytest.raises(ValueError, match="unredacted"):
        adapt_batch(obs)


def test_side_tables_and_three_state_switches_affect_only_their_token(packed_world):
    """核对各侧表单独接入，并区分 None、False 与 True"""
    obs = packed_world()
    enc = _encoder()
    first = adapt_batch(obs).groups[0]
    clean = enc(first)
    for key, rows in {
        "quotes": [[5, 4, 2], [5, 3, 1]],
        "activation_quotes": [[5, 15, 0, 1]],
        "cost_modifiers": [[5, 1, 4, 1, 7, 2, 1, 1, 0], [5, 1, 4, 2, 7, 3, 0, 0, 0], [5, 1, 4, 2, 7, 5, 0, 0, 1]],
        "already_selected_order": [[5, 0], [5, 3]],
        "produced_energy": [[5, 1], [5, 4]],
    }.items():
        group = adapt_batch({**obs, key: np.asarray(rows, dtype=np.int64)}).groups[0]
        out = enc(group)
        assert not torch.equal(out[0, 5], clean[0, 5])
        torch.testing.assert_close(out[0, 6:], clean[0, 6:])
        if key == "cost_modifiers":
            assert group.summary[0, 5, -2:].tolist() == [3.0, 2.0]
    assert len({id(m) for m in enc.bool_embeddings}) == 7
    for i in (8, 10, 11, 12, 13, 14, 15):
        entity = first.entity.expand(3, -1, -1).clone()
        entity[:, 5, i] = torch.tensor([-1, 0, 1])
        variants = enc._dynamic(replace(first, entity=entity, summary=first.summary.expand(3, -1, -1)))
        assert torch.unique(variants[:, 5], dim=0).shape[0] == 3


def test_heads_share_weights_and_only_ordered_positions_change(packed_world):
    """玩家交换时共享投影保持等变，无序实体不依赖局部编号"""
    group = adapt_batch(packed_world()).groups[0]
    enc = _encoder()
    clean = enc(group)
    swapped = enc(replace(group, players=group.players.flip(1)))
    torch.testing.assert_close(clean[:, 1:3], swapped[:, 1:3].flip(1))
    header = group.header.clone()
    header[:, :, 3] += 17
    moved = enc(replace(group, header=header))
    torch.testing.assert_close(clean[:, 5:], moved[:, 5:])
    assert not torch.equal(clean[:, 3:5], moved[:, 3:5])
    assert enc.film.weight.count_nonzero() == enc.film.bias.count_nonzero() == 0
    plain = _encoder(use_film=False, use_thermometer=False)
    assert plain.film is None and plain.dynamic[0].in_features + 72 == enc.dynamic[0].in_features
    assert plain(group).shape == clean.shape


@pytest.mark.parametrize(("length", "bucket"), [(64, 64), (65, 128), (129, 192), (193, 256), (256, 256), (270, 270)])
def test_buckets_exact_overflow_and_column_alignment(packed_world, length, bucket):
    """精确长度路径按原始帧顺序输出，列重排通过显式列契约还原"""
    raw = packed_world(n=length)
    cols = {**FEAT4_COLUMNS, "entity_dyn": FEAT4_COLUMNS["entity_dyn"][::-1]}
    swapped = {**raw, "entity_dyn": raw["entity_dyn"][:, ::-1]}
    batch = adapt_batch(swapped, cols, paged=False)
    assert batch.valid.shape == (1, length)
    group = batch.groups[0]
    assert group.valid.shape == (1, bucket)
    np.testing.assert_array_equal(group.entity[0, :length].numpy(), raw["entity_dyn"])


def test_reject_bad_scope_inventory_and_relation(packed_world):
    """拒绝跨请求拼页、闭表库存、残缺有序边及 ABI 不匹配"""
    obs = packed_world(270)
    with pytest.raises(ValueError, match="feat4"):
        adapt_batch({**obs, "abi": "feat3"})
    obs["frames"][0, 2] = 1
    with pytest.raises(ValueError, match="closed list"):
        adapt_batch({**obs, "opp_pool": np.array([[0, 1, 2]])})
    with pytest.raises(ValueError, match="Targets bit"):
        adapt_batch({**obs, "ordered_targets": np.array([[0, 3, 0, 30, 267]])})
    obs["page_keys"][-1, 1] += 1
    with pytest.raises(ValueError, match="scope"):
        adapt_batch(obs)


@torch.no_grad()
def test_unordered_sites_remap_references(packed_world, make_model):
    """同步交换无序战场和所有引用后，节点保持等变，估值和动作概率保持不变"""
    raw = packed_world()
    raw["token_header"][5:7, :3] = [4, 6, 0]
    raw["global"][0, 8] = 5
    raw["cost_modifiers"] = np.array([[7, 1, 6, 1, 7, 2, 1, 1, 0]])
    model = make_model(16).eval()
    before = model(adapt_batch(raw))
    perm = np.arange(12)
    perm[5:7] = [6, 5]
    for name in ("entity_dyn", "token_header"):
        raw[name] = raw[name][perm]
    raw["global"][0, 8] = 6
    raw["cost_modifiers"][0, 2] = 5
    batch = adapt_batch(raw)
    after = model(batch)
    torch.testing.assert_close(after.h, before.h[:, perm], rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(after.value, before.value, rtol=1e-5, atol=2e-6)
    assert batch.groups[0].summary[0, 6, -6] == 1
    assert batch.groups[0].summary[0, 5, -5:-2].tolist() == [1, 0, 2]

    def pointer_probabilities(world):
        logits = model.decoder(world.h, world.valid, torch.tensor([0]), torch.tensor([[21, 37]]))
        return logits[0, 1, 37:39].softmax(0)

    torch.testing.assert_close(pointer_probabilities(after), pointer_probabilities(before).flip(0))
    raw["global"][0, 8] = 5
    assert not torch.allclose(model(adapt_batch(raw)).h, after.h)


def test_extreme_head_scalars_preserve_bf16_flags(packed_world):
    """大整数预算和折扣经对数压缩后，BF16 下仍有限且不淹没同头布尔标志"""
    enc = _encoder().eval()
    raw = packed_world()
    raw["global"][0, 14] = (1 << 31) - 1
    raw["global"][0, 15] = -(1 << 31)
    raw["global_player"][0, 16] = (1 << 32) - 1
    alt_game = {**raw, "global": raw["global"].copy()}
    alt_game["global"][0, 2] = 0
    alt_player = {**raw, "global_player": raw["global_player"].copy()}
    alt_player["global_player"][0, 4] = 0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        base = enc(adapt_batch(raw).groups[0])
        flipped_game = enc(adapt_batch(alt_game).groups[0])
        flipped_player = enc(adapt_batch(alt_player).groups[0])
    assert torch.isfinite(base).all()
    assert not torch.equal(base[0, 0], flipped_game[0, 0])
    assert not torch.equal(base[0, 1], flipped_player[0, 1])


def test_entity_residual_full_width_and_card_id_embedding(packed_world):
    """实体编码去除 d/4 窄口并保留残差旁路；可学习卡牌 ID 嵌入零初始化、屏蔽保留槽并区分近义卡"""
    cfg = V4ModelConfig.base(card_id_dropout=0.5)
    # 故意把卡表全部置为相同向量，验证仅凭可学习 ID 嵌入即可区分同卡文卡牌。
    shared = torch.ones(18, 32)
    enc = TokenEncoder(cfg, shared).eval()
    assert enc.card_projection.out_features == cfg.d_model
    assert enc.out.in_features == cfg.d_model
    assert torch.count_nonzero(enc.card_id_embedding.weight) == 0

    raw = packed_world()
    raw["token_header"][5:9, 4] = [-1, 0, 1, -1]
    raw["token_header"][8, 0] = 12
    raw["history_event"] = np.array([[8, 1, -1, 1, 0, 1, 4, 0, -2, 0, 2, 3, 0, 0]], dtype=np.int64)
    raw["entity_dyn"][6] = raw["entity_dyn"][7]
    raw["token_header"][6, :4] = raw["token_header"][7, :4]
    group = adapt_batch(raw).groups[0]
    assert group.card_ids[0, 5:9].tolist() == [0, 2, 3, 1]

    # 即使将融合分支输出权重置零，动态属性变化仍经由满宽残差旁路无损传递。
    with torch.no_grad():
        enc.out.weight.zero_()
        enc.out.bias.zero_()
        before = enc(group)
        alt = {**raw, "entity_dyn": raw["entity_dyn"].copy()}
        alt["entity_dyn"][6, 0] += 5
        after = enc(adapt_batch(alt).groups[0])
    assert not torch.allclose(before[0, 6], after[0, 6])

    # 零初始化时两张同卡文不同 ID 的实体完全一致；注入 ID 嵌入后立刻区分，而 0/1 保留槽完全免疫。
    torch.testing.assert_close(before[0, 6], before[0, 7], rtol=0, atol=0)
    with torch.no_grad():
        enc.card_id_embedding.weight[0].fill_(9.0)
        enc.card_id_embedding.weight[1].fill_(-9.0)
        enc.card_id_embedding.weight[2].fill_(0.5)
        enc.card_id_embedding.weight[3].fill_(-0.5)
        shifted = enc(group)
    torch.testing.assert_close(shifted[0, 5], before[0, 5], rtol=0, atol=0)
    torch.testing.assert_close(shifted[0, 8], before[0, 8], rtol=0, atol=0)
    assert not torch.allclose(shifted[0, 6], shifted[0, 7])

    # 反传时仅真实卡槽获得非零梯度，保留槽 0/1 梯度恒为零。
    enc.zero_grad(set_to_none=True)
    enc(group).sum().backward()
    grad = enc.card_id_embedding.weight.grad
    assert grad[:2].count_nonzero() == 0
    assert grad[2].abs().max() > 0 and grad[3].abs().max() > 0

    # eval 模式确定；train 模式开启整卡 ID dropout 后应随机回退至卡文分支。
    eval_a, eval_b = enc.eval()(group), enc.eval()(group)
    torch.testing.assert_close(eval_a, eval_b, rtol=0, atol=0)
    enc.train()
    torch.manual_seed(7)
    draws = [enc(group)[0, 6].detach() for _ in range(12)]
    assert any(not torch.allclose(draws[0], d) for d in draws[1:])
