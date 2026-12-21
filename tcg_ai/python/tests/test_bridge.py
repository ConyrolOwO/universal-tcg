"""原生桥能力声明与接口漂移的负向回归"""

from types import SimpleNamespace

import pytest

from tcg_ai.common import bridge


class _OldPool:
    def __init__(self, pack_path, decks_dir, num_envs, *, enable_transition=False):
        pass

    def observe_and_legal_batch(self, slots, *, compute_transition=True):
        pass


def _old_search(pool, slots, *, num_worlds=16):
    pass


def _old_describe(self, slot_id):
    pass


def _old_extension():
    return SimpleNamespace(
        __file__=__file__,
        FEAT4_ABI_VERSION="feat4",
        BRIDGE_CAPABILITIES=list(bridge.REQUIRED_CAPABILITIES),
        Feat4EnvPool=_OldPool,
        Feat4MctsBatchSearch=_old_search,
        RiftboundEnvPool=SimpleNamespace(describe_public_slot=_old_describe),
    )


def test_legacy_binary_reports_all_eleven_missing_signatures():
    """旧二进制即使声明全部能力也必须逐项报告缺失的接口"""
    errors = bridge.validate_capabilities(_old_extension(), bridge.REQUIRED_CAPABILITIES)
    assert len(errors) == 11
    for symbol in (
        "save_snapshot",
        "load_snapshot_exact",
        "load_snapshot_resampled",
        "mutate_slot_worldplan",
        "mutate_slot_deck_order",
        "slot_turns_and_actors",
        "endgame_metrics_for_slots",
        "slot_board_summary",
        "exact_world",
        "enable_transition",
        "viewer_seat",
    ):
        assert any(symbol in error for error in errors), symbol


def test_missing_capability_list_blocks_entry(monkeypatch):
    """缺失编译期能力清单的扩展不能进入指定任务"""
    ext = _old_extension()
    assert bridge.validate_capabilities(ext, ["feat4"]) == []
    del ext.BRIDGE_CAPABILITIES
    monkeypatch.setattr(bridge, "load_bridge", lambda: ext)
    with pytest.raises(ValueError, match="BRIDGE_CAPABILITIES"):
        bridge.require_bridge(["feat4"])


def test_signature_rejects_changed_order_and_positional_only_viewer():
    """公开视角所需的关键字参数必须接受实际的调用方式"""
    ext = _old_extension()

    def wrong_order(self, viewer_seat, slot_id):
        pass

    def positional_only(self, slot_id, viewer_seat, /):
        pass

    for method in (wrong_order, positional_only):
        ext.RiftboundEnvPool.describe_public_slot = method
        errors = bridge.validate_capabilities(ext, ["viewer_public_projection"])
        assert len(errors) == 1
        assert "describe_public_slot" in errors[0]


def test_native_path_uses_extension_inside_maturin_package():
    """自检应指向原生动态库文件"""
    native = SimpleNamespace(__file__=__file__)
    package = SimpleNamespace(__file__="__init__.py", _tcg_ai_bridge=native)
    assert bridge.bridge_path(package) == bridge.bridge_path(native)
