"""验证主训编译图的数目上界、数值等价性与断点键兼容。"""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch._dynamo.utils import counters

from tcg_ai.v4.batch import adapt_batch
from tcg_ai.v4.config import V4ModelConfig
from tcg_ai.v4.model import V4Model
from tcg_ai.v4.training.stage2_compile import Stage2Compiler
from tcg_ai.v4.training.stage2_runner import merge_frame_records_to_obs, split_obs_to_frame_records


def _batch(packed_world, nodes, edge_count):
    records = []
    path = np.empty((0, 4), dtype=np.uint64)
    lengths = np.empty(0, dtype=np.uint64)
    for i, n in enumerate(nodes):
        obs = packed_world(n, request=71 + i)
        obs["ordered_targets"] = np.asarray([(0, 3, 1, k, 6) for k in range(edge_count)], dtype=np.int64).reshape(-1, 5)
        if edge_count:
            relations = obs["rel_bitmask_u16"].reshape(n, n)
            relations[3, 6] = 64
            relations[6, 3] = 128
        records.extend(split_obs_to_frame_records(obs, [path], [(path, lengths)]))
    return adapt_batch(merge_frame_records_to_obs(records))


@pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason="有界编译需要 PyTorch 2.6")
@pytest.mark.parametrize(("scope", "max_total_graphs"), [("none", 0), ("encoder", 4), ("learner", 4), ("all", 8)])
def test_stage2_compile_graph_bound_and_equivalence(packed_world, scope, max_total_graphs):
    """交替改变桶、帧数、边数和动作长度，暖机后图数严格受限于上界且梯度一致"""
    # eager 后端只需清 Dynamo 代码缓存，避免全局 reset 引入无关的 Inductor 模块。
    torch._dynamo.reset_code_caches()
    counters.clear()
    try:
        cfg = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            original = V4Model(cfg, torch.randn(16, 8))
            with torch.no_grad():
                original.encoder.tokens.card_id_embedding.weight.normal_()
            model = deepcopy(original)
            compiler = Stage2Compiler(model, scope, backend="eager")
            cases = [
                (_batch(packed_world, [11, 13, 15], 2), 3),
                (_batch(packed_world, [12, 14], 0), 1),
                (_batch(packed_world, [65, 80, 12, 148], 1), 4),
                (_batch(packed_world, [257], 3), 2),
                (_batch(packed_world, [15], 0), 5),
            ]
            warmup_graphs = 0
            for i, (batch, steps) in enumerate([*cases, cases[0], cases[2], cases[1], cases[0]]):
                targets = torch.arange(steps).expand(len(batch.valid), -1).contiguous()
                original.eval()
                model.eval()
                eval_context = torch.inference_mode if i % 2 == 0 else torch.no_grad
                with eval_context():
                    eager_world = original.encode(batch)
                    compiled_world = model.encode(batch)
                    torch.testing.assert_close(compiled_world.h, eager_world.h, rtol=0, atol=0)
                    eager_logits = original.decoder(eager_world.h, eager_world.valid, None, targets)
                    eval_logits = model.decoder(compiled_world.h, compiled_world.valid, None, targets)
                    torch.testing.assert_close(eval_logits, eager_logits, rtol=0, atol=0)

                original.train().zero_grad(set_to_none=True)
                model.train().zero_grad(set_to_none=True)
                torch.manual_seed(900 + i)
                eager_world = original.encode(batch)
                eager_logits = original.decoder(eager_world.h, eager_world.valid, None, targets)
                (eager_logits.square().mean() + eager_world.v_pub_logit.mean()).backward()
                torch.manual_seed(900 + i)
                compiled_world, compiled_logits = compiler.forward(batch, targets)
                (compiled_logits.square().mean() + compiled_world.v_pub_logit.mean()).backward()
                torch.testing.assert_close(compiled_logits, eager_logits, rtol=0, atol=0)
                torch.testing.assert_close(compiled_world.v_pub_logit, eager_world.v_pub_logit, rtol=0, atol=0)
                for expected, actual in zip(original.parameters(), model.parameters(), strict=True):
                    torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)
                assert counters["stats"]["unique_graphs"] <= max_total_graphs
                if i >= len(cases):
                    assert counters["stats"]["unique_graphs"] == warmup_graphs
                elif i == len(cases) - 1:
                    warmup_graphs = counters["stats"]["unique_graphs"]
                assert not counters["graph_break"]

            assert model.state_dict().keys() == original.state_dict().keys()
            model.load_state_dict(original.state_dict(), strict=True)
    finally:
        torch._dynamo.reset_code_caches()
        counters.clear()


@pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason="有界编译需要 PyTorch 2.6")
def test_stage2_compile_hits_both_empty_and_nonempty_ordered_links(packed_world):
    """首步无有序边后，后续含链有序边的重桶仍能编译命中而不静默退回 eager"""
    torch._dynamo.reset_code_caches()
    counters.clear()
    try:
        cfg = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1)
        model = V4Model(cfg, torch.randn(16, 8)).train()
        hits: list[int] = []

        def counting_backend(gm, _example_inputs):
            def run(*args):
                hits.append(1)
                return gm.forward(*args)

            return run

        compiler = Stage2Compiler(model, "encoder", backend=counting_backend, max_graphs=4)
        b_empty = _batch(packed_world, [11, 13], 0)
        b_links = _batch(packed_world, [11, 13], 2)
        t0 = torch.zeros((2, 2), dtype=torch.long)

        hits.clear()
        compiler.forward(b_empty, t0)
        assert len(hits) == 1
        hits.clear()
        compiler.forward(b_links, t0)
        assert len(hits) == 1
        after_two = counters["stats"]["unique_graphs"]
        assert 1 <= after_two <= 2
        hits.clear()
        compiler.forward(b_empty, t0)
        compiler.forward(b_links, t0)
        assert len(hits) == 2
        assert counters["stats"]["unique_graphs"] == after_two
    finally:
        torch._dynamo.reset_code_caches()
        counters.clear()
