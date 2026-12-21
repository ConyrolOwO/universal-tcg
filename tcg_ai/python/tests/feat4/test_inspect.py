"""白盒探针的 FP32 重放、节点干预和离线导出回归。"""

import base64
import json
import zlib

import numpy as np
import torch

from tcg_ai.common.evaluation.inspect import _trace_encoder, export_inspector_html, inspect_v4_frame
from tcg_ai.common.features.batch import adapt_batch


def _array(blob):
    return np.frombuffer(zlib.decompress(base64.b64decode(blob["zlib_f32le"])), "<f4").reshape(blob["shape"])


def _pack(rows):
    return {
        "symbols": np.asarray([item for row in rows for item in row], np.uint64),
        "offsets": np.asarray([0, *np.cumsum([len(row) for row in rows])], np.uint64),
    }


def test_probe_probabilities_gradients_and_offline_report(make_model, packed_world, tmp_path):
    """用真实算子和手工置零对照各层读出，验证调用不写参数梯度"""
    model = make_model(16).eval()
    raw = packed_world()
    rel = raw["rel_bitmask_u16"].reshape(12, 12)
    rel[3, 6], rel[6, 3] = 64, 128
    raw["ordered_targets"] = np.array([[0, 3, 0, 0, 6]])
    world = adapt_batch(raw)
    stop, pas, play = [(0, x, 0, 0) for x in (0, 1, 5)]
    seq = _pack([[pas, stop], [play, stop]])
    masks = _pack([[pas, play], [stop], [pas, play], [stop]])
    with torch.inference_mode():
        data = inspect_v4_frame(model, world, sequences=seq, masks=masks, action_names=["Pass", "<play>"])
    with torch.no_grad():
        reference = model.encode(world)
        h = reference.h.clone()
        h[:, 3] = 0
        delta = (model.encoder.value_head(h, reference.valid).sigmoid() - reference.v_pub_logit.sigmoid()).item()
        score = model.decoder.score_sequences(reference, seq, np.array([0, 2]), masks)
    assert abs(data["attribution"]["value_loo"][3] - delta) < 1e-5
    assert data["h_max_error"] < 1e-5 and data["value_logit_error"] < 1e-5
    assert abs(data["v_pub"] - reference.v_pub_logit.sigmoid().item()) < 1e-6
    assert data["edges"] == [[3, 6, 64], [6, 3, 128]] and data["ordered"] == [[3, 0, 0, 6]]
    focus = _array(data["focus"])
    np.testing.assert_allclose(focus.sum(axis=-1), 1, atol=1e-6)
    pg = data["pages"][0]
    roll = np.eye(12)
    heads = np.repeat(roll[None], model.config.nhead, axis=0)
    for layer in pg["layers"]:
        att = _array(layer["attention"])
        logits = _array(layer["content"]) + _array(layer["bias"])
        exp = np.exp(logits - logits.max(-1, keepdims=True))
        np.testing.assert_allclose(att, exp / exp.sum(-1, keepdims=True), atol=1e-6)
        roll = ((np.eye(12) + att.mean(0)) / 2) @ roll
        heads = ((np.eye(12) + att) / 2) @ heads
    np.testing.assert_allclose(heads, _array(pg["rollout_heads"]), atol=1e-6)
    np.testing.assert_allclose(roll, _array(pg["rollout"]), atol=1e-6)
    for act in data["actions"]:
        np.testing.assert_allclose(act["log_p_t"], score.log_p_t[act["index"]].numpy(), atol=1e-6)
        np.testing.assert_allclose(_array(act["cross"]).sum(axis=-1), 1, atol=1e-6)
    assert all(p.grad is None for p in model.parameters())
    assert _array(data["attribution"]["contrast"]).shape == (12, model.config.d_model)
    assert _array(data["attribution"]["value"]).shape == (12, model.config.d_model)
    path = tmp_path / "result.html"
    export_inspector_html(path, {"frame </script>": data}, model=model, previous_model=model)
    doc = path.read_text(encoding="utf-8")
    raw_json = doc.split('id="data">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(raw_json)
    assert "frame </script>" in payload["frames"] and len(payload["weights"]) == 2


def test_page_ownership_and_rollout(make_model, packed_world):
    """重复页头只归属一次，并在独立页执行残差连乘与原生跨页补偿"""
    model = make_model(16).eval()
    raw = packed_world(258)
    bits = raw["rel_bitmask_u16"].reshape(258, 258)
    bits[3, 257], bits[257, 3] = 64, 128
    raw["ordered_targets"] = np.array([[0, 3, 1, 0, 257]])
    with torch.no_grad():
        _, data = _trace_encoder(model, adapt_batch(raw), {})
    assert len(data["pages"]) == 2 and len(data["nodes"]) == 258
    assert [3, 257, 64] in data["edges"]
    assert sum(sum(page["owned"]) for page in data["pages"]) == 258
