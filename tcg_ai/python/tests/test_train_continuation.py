"""主训续训与重排头热启动的合成断点回归"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tcg_ai.common.cli.train as train


def _args(*extra):
    return train.parse_args(["--out-dir", "run", "--pack", "game.tcgpak", "--device", "cpu", *extra])


def test_new_and_legacy_leagues_use_fifo_without_hole_patch():
    """未配置淘汰和补洞时，新联赛与不含对应字段的旧断点都使用原始默认值"""
    args = _args()
    assert args.exploiter_eviction is None
    assert args.exploiter_hole_patch_prob is None
    fresh = train._league_config(args)
    state = fresh.state_dict()
    del state["exploiter_eviction_mode"], state["hole_patch_prob"]
    restored = train._league_config(args, state)
    for league in (fresh, restored):
        assert (league.exploiter_eviction_mode, league.hole_patch_prob) == ("fifo", 0.0)


@pytest.mark.parametrize(
    ("flags", "mode", "prob"),
    [
        ([], "strength", 0.1),
        (["--exploiter-eviction", "fifo"], "fifo", 0.1),
        (["--exploiter-hole-patch-prob", "0"], "strength", 0.0),
        (["--exploiter-eviction", "fifo", "--exploiter-hole-patch-prob", "0.05"], "fifo", 0.05),
    ],
)
def test_resume_preserves_unmentioned_league_fields(flags, mode, prob):
    """续训仅改写命令行明确指定的参数，显式零值有效"""
    saved = train.PFSPLeague(
        self_play_prob=0.45,
        history_prob=0.2,
        exploiter_prob=0.35,
        exploiter_eviction_mode="strength",
        hole_patch_prob=0.1,
    ).state_dict()
    args = _args("--resume", "latest.pt", *flags)
    league = train._league_config(args, saved)
    assert (league.exploiter_eviction_mode, league.hole_patch_prob) == (mode, prob)
    assert (league.self_play_prob, league.history_prob, league.exploiter_prob) == (0.45, 0.2, 0.35)


@pytest.mark.parametrize("tier", ["tiny", "auto"])
@pytest.mark.parametrize("source", ["--resume", "--init-checkpoint"])
@pytest.mark.parametrize(
    ("retired", "digest", "error"),
    [
        ({"num_syn_bits": 16}, "current", "retired backbone"),
        ({"use_deck_summary": True}, "current", "retired backbone"),
        ({}, "wrong", "embedding_sha256"),
        ({}, None, "embedding_sha256"),
    ],
)
def test_rejects_incompatible_pt_before_model_construction(monkeypatch, tmp_path, tier, source, retired, digest, error):
    """显式档位与自动档位都要在模型构造前拒绝退役骨干及错误或缺失的向量摘要"""
    args = _args("--tier", tier, source, "saved.pt")
    args.out_dir = tmp_path
    saved = {"model_config": retired, "feat_abi_version": "feat4"}
    if digest is not None:
        saved["embedding_sha256"] = digest
    pool = SimpleNamespace(card_ids=["test"], deck_ids=["one"], card_struct_features=lambda: None)
    ext = SimpleNamespace(Feat4EnvPool=Mock(return_value=pool))
    table = SimpleNamespace(embedding_sha256="current")
    monkeypatch.setattr(train, "parse_args", Mock(return_value=args))
    monkeypatch.setattr(train, "init_distributed", lambda device: (0, 0, 1, torch.device("cpu")))
    monkeypatch.setattr(train, "cleanup_distributed", lambda: None)
    monkeypatch.setattr(train, "bridge", Mock(return_value=ext))
    monkeypatch.setattr(train, "load_aligned_card_features", Mock(return_value=table))
    monkeypatch.setattr(train, "_sha256_file", lambda path: "pack")
    monkeypatch.setattr(train.torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(train.torch, "load", Mock(return_value=saved))
    monkeypatch.setattr(train, "V4Model", Mock(side_effect=AssertionError("must validate first")))

    with pytest.raises(ValueError, match=error):
        train.main()


@pytest.mark.parametrize("warmup,detach", [(100, 50), (5, 17)])
def test_mature_reranker_skips_both_warmup_windows_unless_reheated(warmup, detach):
    """成熟重排头默认跳过学习率与表征隔离两段预热，显式复热才重新计时"""
    flags = [
        "--init-checkpoint",
        "parent.pt",
        "--enable-transition",
        "--reranker-warmup-updates",
        str(warmup),
        "--reranker-detach-z-updates",
        str(detach),
    ]
    args = _args(*flags)
    assert train._warmup_origin(args, 28) == -max(warmup, detach)
    assert train._warmup_origin(args, 0) == 0
    reheated = _args(*flags, "--reheat-reranker")
    assert train._warmup_origin(reheated, 28) == 0
    with pytest.raises(ValueError, match="mature"):
        train._warmup_origin(reheated, 0)


@pytest.mark.parametrize(
    "flags", [["--resume", "latest.pt", "--enable-transition"], ["--init-checkpoint", "parent.pt"]]
)
def test_reheat_requires_hot_start_and_transition(flags):
    """复热不得改变正常续训或无重排头训练"""
    with pytest.raises(SystemExit) as exc:
        _args(*flags, "--reheat-reranker")
    assert exc.value.code == 2


def test_pt_hot_start_preserves_mature_weights_and_only_adds_zero_head_for_plain_backbone():
    """成熟权重保持不变，普通骨干升级仅附加零输出的重排头"""
    meta = {"card_ids_sha256": "cards", "embedding_sha256": "current"}
    state = {"decoder.reranker.out.weight": torch.ones(1)}
    saved = dict(meta, feat_abi_version="feat4", model_config={"transition_dim": 28}, model=state)
    head = SimpleNamespace(
        out=SimpleNamespace(weight=torch.zeros(1)), state_dict=lambda: {"out.weight": torch.zeros(1)}
    )
    model = SimpleNamespace(
        config=SimpleNamespace(transition_dim=28),
        decoder=SimpleNamespace(reranker=head),
        load_state_dict=Mock(),
    )
    train._init_from_pt(saved, model, meta)
    assert model.load_state_dict.call_args.args[0] is state
    plain = {"encoder.weight": torch.ones(1)}
    train._init_from_pt(dict(saved, model_config={"transition_dim": 0}, model=plain), model, meta)
    upgraded = model.load_state_dict.call_args.args[0]
    assert upgraded["encoder.weight"] is plain["encoder.weight"]
    assert torch.count_nonzero(upgraded["decoder.reranker.out.weight"]) == 0
