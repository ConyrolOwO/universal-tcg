"""``engine.decks`` 的单元测试。

覆盖卡组合并目录的同步、组牌器卡组的校验、自定义卡组的保存与删除，以及
外部新增卡组的热更新；其中保存与热更新都用真实引擎（Rust 扩展）验证：
自定义卡组能被 `RiftboundEnvPool` 加载并开出对局。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ..backend.bridge import load_bridge
from ..backend.config import load_config
from ..backend.engine.decks import DeckStore

#: 工作台运行配置（赛事卡组目录与规则卡包都从这里取）。
CONFIG = load_config(no_ai=True)
#: 赛事卡组源目录（只读）。
TOURNAMENT_DIR = CONFIG.tournament_decks_dir
#: 用作自定义卡组卡牌来源的赛事卡组。
SOURCE_DECK = "budapest-04"


@pytest.fixture
def store(tmp_path: Path) -> DeckStore:
    """使用 pytest 隔离的卡组仓库"""
    return DeckStore(TOURNAMENT_DIR, tmp_path)


@pytest.fixture(scope="module")
def tournament_payload() -> dict:
    """读取一套真实赛事卡组，作为自定义卡组的卡牌来源。"""
    path = TOURNAMENT_DIR / f"{SOURCE_DECK}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def builder_deck(payload: dict, name: str) -> dict:
    """把赛事卡组转成组牌器形状的卡组。

    Args:
        payload: 赛事卡组文件的内容。
        name: 自定义卡组名称。

    Returns:
        组牌器形状的卡组字典。
    """
    sections = payload["deck"]["sections"]
    champion = sections["chosen_champion"][0]["card_id"]
    main = [entry["card_id"] for entry in sections["main"] for _ in range(entry["count"])]
    main.append(champion)
    return {
        "name": name,
        "legend": sections["legend"][0]["card_id"],
        "champion": champion,
        "main": main,
        "runes": [entry["card_id"] for entry in sections["runes"] for _ in range(entry["count"])],
        "battlefields": [entry["card_id"] for entry in sections["battlefields"]],
    }


def make_pool(decks_dir: Path):
    """用真实引擎加载合并目录。

    Args:
        decks_dir: 合并目录路径。

    Returns:
        `RiftboundEnvPool` 实例。
    """
    bridge = load_bridge(CONFIG)
    return bridge.RiftboundEnvPool(str(CONFIG.pack_path), str(decks_dir), 1, enable_privileged=False)


def test_refresh_syncs_tournament_decks(store: DeckStore) -> None:
    """首次刷新把 36 套赛事卡组同步进合并目录。"""
    assert store.refresh() is True
    ids = store.deck_ids()
    assert len(ids) == 36
    assert SOURCE_DECK in ids
    assert ids == sorted(ids)
    summaries = store.list_summaries()
    assert len(summaries) == 36
    assert {summary.source for summary in summaries} == {"tournament"}
    assert all(summary.legend_id and summary.champion_id for summary in summaries)


def test_list_summaries_uses_legend_name(store: DeckStore) -> None:
    """传奇中文名回调能把 slug 翻成展示名。"""
    store.refresh()
    named = store.list_summaries(lambda legend_id: "刀锋舞者")
    assert all(summary.name.endswith("· 刀锋舞者") for summary in named)
    plain = store.list_summaries()
    assert plain[0].name == f"{plain[0].id} · {plain[0].legend_id}"


def test_refresh_is_idempotent(store: DeckStore) -> None:
    """目录没有变化时刷新不重复同步。"""
    assert store.refresh() is True
    assert store.refresh() is False


def test_pool_deck_ids_match_store(store: DeckStore) -> None:
    """引擎看到的卡组列表与仓库一致。"""
    store.refresh()
    pool = make_pool(store.merged_dir)
    assert pool.deck_ids() == store.deck_ids()


def test_custom_deck_is_playable(store: DeckStore, tournament_payload: dict) -> None:
    """保存自定义卡组后无需重建仓库，引擎能直接开对局。"""
    store.refresh()
    deck = builder_deck(tournament_payload, "测试卡组")
    summary = store.save_custom(deck)
    assert summary.id.startswith("custom-")
    assert summary.source == "custom"
    assert summary.legend_id == deck["legend"]
    assert summary.champion_id == deck["champion"]
    assert summary.id in store.deck_ids()
    assert (store.custom_dir / f"{summary.id}.json").is_file()

    pool = make_pool(store.merged_dir)
    assert pool.deck_ids() == store.deck_ids()
    index = pool.deck_ids().index(summary.id)
    pool.reset([(index, index, 12345)], first_seat=0)
    frame = json.loads(pool.describe_public_slot(0))
    assert frame["done"] is False
    assert frame["phase"] == "Main"
    assert frame["starting_seat"] == 0


def test_saved_custom_deck_file_shape(store: DeckStore, tournament_payload: dict) -> None:
    """写出的卡组文件与引擎文件形状一致：主牌 39 张加一张自选英雄。"""
    store.refresh()
    summary = store.save_custom(builder_deck(tournament_payload, "形状卡组"))
    payload = json.loads((store.custom_dir / f"{summary.id}.json").read_text(encoding="utf-8"))
    assert payload["deck_id"] == summary.id
    deck = payload["deck"]
    assert deck["game_id"] == "riftbound"
    assert deck["target_format"] == "standard"
    assert deck["metadata"]["origin_kind"] == "custom"
    sections = deck["sections"]
    assert sections["legend"][0]["count"] == 1
    assert sections["chosen_champion"][0]["card_id"] == builder_deck(tournament_payload, "形状卡组")["champion"]
    main_total = sum(entry["count"] for entry in sections["main"])
    assert main_total + sections["chosen_champion"][0]["count"] == 40
    assert sum(entry["count"] for entry in sections["runes"]) == 12
    assert len(sections["battlefields"]) == 3


def test_validate_rejects_wrong_main_size(store: DeckStore, tournament_payload: dict) -> None:
    """主牌张数不对时校验不通过。"""
    deck = builder_deck(tournament_payload, "少一张卡组")
    deck["main"] = deck["main"][:-2] + [deck["champion"]]
    errors = store.validate(deck)
    assert any("40" in error for error in errors)
    with pytest.raises(ValueError, match="主牌组"):
        store.save_custom(deck)


def test_validate_rejects_copy_limit(store: DeckStore, tournament_payload: dict) -> None:
    """同名卡牌超过三张时校验不通过。"""
    deck = builder_deck(tournament_payload, "超编卡组")
    main = deck["main"]
    deck["main"] = main[:3] + [main[0], main[0], main[0]] + main[3:]
    errors = store.validate(deck)
    assert any("同名上限" in error for error in errors)
    with pytest.raises(ValueError, match="同名上限"):
        store.save_custom(deck)


def test_validate_rejects_missing_legend(store: DeckStore, tournament_payload: dict) -> None:
    """缺少传奇时校验不通过。"""
    deck = builder_deck(tournament_payload, "缺传奇卡组")
    deck["legend"] = ""
    errors = store.validate(deck)
    assert any("传奇" in error for error in errors)
    with pytest.raises(ValueError, match="传奇"):
        store.save_custom(deck)


def test_valid_deck_has_no_errors(store: DeckStore, tournament_payload: dict) -> None:
    """合法卡组没有错误。"""
    deck = builder_deck(tournament_payload, "合法卡组")
    assert store.validate(deck) == []


def test_delete_custom_only_removes_custom(store: DeckStore, tournament_payload: dict) -> None:
    """删除只影响自定义卡组，赛事卡组保持不动。"""
    store.refresh()
    summary = store.save_custom(builder_deck(tournament_payload, "待删除卡组"))
    assert summary.id in store.deck_ids()
    assert store.delete_custom(SOURCE_DECK) is False
    assert SOURCE_DECK in store.deck_ids()
    assert (TOURNAMENT_DIR / f"{SOURCE_DECK}.json").is_file()
    assert store.delete_custom(summary.id) is True
    assert summary.id not in store.deck_ids()
    assert len(store.deck_ids()) == 36
    assert not (store.custom_dir / f"{summary.id}.json").exists()


def test_external_custom_file_is_picked_up(store: DeckStore, tournament_payload: dict) -> None:
    """外部直接放进自定义目录的卡组会被热更新收录。"""
    store.refresh()
    summary = store.save_custom(builder_deck(tournament_payload, "外部卡组"))
    baseline = len(store.deck_ids())
    payload = json.loads((store.custom_dir / f"{summary.id}.json").read_text(encoding="utf-8"))
    payload["deck_id"] = "custom-external"
    external = store.custom_dir / "custom-external.json"
    external.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    assert store.refresh() is True
    ids = store.deck_ids()
    assert "custom-external" in ids
    assert len(ids) == baseline + 1
    summary = next(item for item in store.list_summaries() if item.id == "custom-external")
    assert summary.source == "custom"


def test_external_custom_file_is_playable(store: DeckStore, tournament_payload: dict) -> None:
    """热更新收录的自定义卡组同样能被引擎加载并开对局。"""
    store.refresh()
    summary = store.save_custom(builder_deck(tournament_payload, "外部可用卡组"))
    payload = json.loads((store.custom_dir / f"{summary.id}.json").read_text(encoding="utf-8"))
    payload["deck_id"] = "custom-external"
    (store.custom_dir / "custom-external.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    store.refresh()
    pool = make_pool(store.merged_dir)
    index = pool.deck_ids().index("custom-external")
    pool.reset([(index, index, 2024)], first_seat=0)
    frame = json.loads(pool.describe_public_slot(0))
    assert frame["done"] is False
    assert frame["phase"] == "Main"


def test_engine_rejects_invalid_deck(store: DeckStore, tournament_payload: dict) -> None:
    """引擎会拒绝不合法的卡组，说明上面的接受断言不是空断言。"""
    store.refresh()
    deck = builder_deck(tournament_payload, "引擎拒绝卡组")
    deck["main"] = deck["main"][:-2] + [deck["champion"]]
    spec = store._engine_spec(deck, "引擎拒绝卡组")
    (store.custom_dir / "custom-invalid.json").write_text(
        json.dumps({"deck_id": "custom-invalid", "deck": spec}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    store.refresh()
    pool = make_pool(store.merged_dir)
    index = pool.deck_ids().index("custom-invalid")
    pool.reset([(index, index, 99)], first_seat=0)
    with pytest.raises(ValueError):
        pool.describe_public_slot(0)
