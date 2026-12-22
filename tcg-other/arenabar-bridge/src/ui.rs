//! 工作台复盘的匿名视图。session.history 直接使用 engine/actions.py 的
//! [kind, payload]，session.decisions 与 DecisionRecord.to_json 对齐。
//! 认输是外部终止信号，决策流只到认输点，无虚构的内核认输动作。
//!
//! service.import_replay 会从本地目录解析 deck slug，并以 u64 重洗。
//! 仅在 ui_compatibility.importable 为 true 且安装了配套牌表时可直接导入。
//! 在独立工作台 RIFTBOUND_WORKBENCH_DIR/custom_decks/ 放入 ui/decks/ 下
//! required_deck_files 列出的两份原始文件，然后在同版本工作台导入 ui/ 下的复盘。
//! 不要重新格式化牌表，工作台会按字节核对 SHA-256。目录下标由 slug 重新解析。
//! 其余记录保留可读历史，使用 arenabar-bridge inspect 对应的 kernel_replay.json
//! 按磁带重放，不能用 ArenaBar 原始种子或任意常数代替。
use anyhow::{Context, Result};
use serde_json::{Value, json};
use tcg_core::{
    SeatId, ZoneId,
    random::{ScriptedRng, Xoshiro256PlusPlus, shuffle, uniform_below},
};
use tcg_pack::PackView;
use tcg_riftbound::duel::{
    RiftboundSession, SessionProgress,
    checkpoint::{CheckpointRandom, CheckpointRng, MatchOrigin, observation_bytes},
};

use crate::driver::{Decision, Replay};

fn session(first: u8, decisions: &[Decision]) -> Value {
    let history: Vec<_> = decisions.iter().map(|d| &d.action).collect();
    let records: Vec<_> = decisions
        .iter()
        .enumerate()
        .map(|(previous, d)| {
            json!({
                "step": d.step, "seat": d.seat, "turn": d.turn,
                "phase": if d.window == "Mulligan" {"Mulligan"} else {&d.phase},
                "window": d.window, "request_id": d.request_id,
                "action": d.action, "total_decisions": previous,
            })
        })
        .collect();
    json!({
        "seed": null,
        "first_seat": first,
        "deck_indices": [],
        "engine_options": {
            "fold_forced_single": false,
            "fold_equivalent_runes": false,
            "expose_mulligan": true,
            "record_trace": false
        },
        "history": history,
        "decisions": records
    })
}

pub fn export(replay: &Replay) -> Value {
    let key = format!("{}_{}", replay.series, replay.slot);
    json!({
        "scope": "full_replay",
        "game_id": "riftbound",
        "pack_sha256": replay.pack_sha256,
        "bridge_git_sha": null,
        "match_id": key,
        "revision": replay.decisions.len(),
        "mode": "replay",
        "created_at": null,
        "decks": [],
        "deck_file_sha256": null,
        "seats": [
            {"agent":"human","budget":""},
            {"agent":"human","budget":""}
        ],
        "session": session(replay.opening.first, &replay.decisions),
        "source": "arenabar",
        "source_replay_sha256": replay.source_replay_sha256,
        "desensitized": true,
        "banlist_waived": replay.banlist_waived,
        "banned_cards_present": replay.banned_cards_present,
        "terminal_reason": replay.terminal_reason,
        "winner_seat": replay.winner_seat,
        "final_scores": replay.verification.final_scores,
        "bridge_terminal_decline_steps": replay.terminal_declines(),
        "ui_compatibility": {
            "schema_version": 1,
            "importable": false,
            "reason": if replay.banned_cards_present.is_empty() {
                "no_verified_seeded_replay_within_ui_limits"
            } else {
                "banlist_waived"
            },
            "opening_source": "kernel_replay",
            "kernel_replay_file": format!("{key}.kernel_replay.json"),
            "external_concession": replay.concession.is_some()
        }
    })
}

/// 与对应工作台发布版的 RiftboundEnvPool 容量相同，超限时只导出原生记录和可读历史。
const UI_CANDIDATES: usize = 64;
const UI_DECISIONS: usize = 1024;
pub type DeckFiles = [(String, Vec<u8>); 2];

/// 将每个物理副本放在工作台洗牌前的位置。洗牌后仍按源牌序从顶到底抽取。
fn prearrange<T: Clone>(pile: &mut [T], rng: &mut Xoshiro256PlusPlus) -> Result<()> {
    let mut positions: Vec<_> = (0..pile.len()).collect();
    shuffle(&mut positions, rng)?;
    for (position, card) in positions.into_iter().zip(pile.to_vec()) {
        pile[position] = card;
    }
    Ok(())
}

/// 保留原始战场列表顺序与两个调度顺序，未找到等价种子时回退到磁带。
fn seeded_origin(origin: &MatchOrigin, seed: u64) -> Result<Option<MatchOrigin>> {
    let CheckpointRandom::Scripted(words) = &origin.random else {
        return Ok(None);
    };
    let mut source = ScriptedRng::new(words);
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    // 先验证本次选场和调度是否一致，再分配整副牌的副本。
    for deck in &origin.decks {
        for key in ["main", "runes"] {
            let pile = deck.sections.get(key).context("missing UI deck section")?;
            let mut positions: Vec<_> = (0..pile.len()).collect();
            shuffle(&mut positions, &mut source)?;
            if !positions.is_sorted() {
                return Ok(None);
            }
            shuffle(&mut positions, &mut rng)?;
        }
    }
    for choices in [3, 3].into_iter().chain(
        origin
            .mulligans
            .iter()
            .filter(|items| items.len() == 2)
            .map(|_| 2),
    ) {
        if uniform_below(&mut source, choices)? != uniform_below(&mut rng, choices)? {
            return Ok(None);
        }
    }
    let mut result = origin.clone();
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    for deck in &mut result.decks {
        for key in ["main", "runes"] {
            prearrange(
                deck.sections
                    .get_mut(key)
                    .context("missing UI deck section")?,
                &mut rng,
            )?;
        }
    }
    result.random = CheckpointRandom::Seed(seed);
    Ok(Some(result))
}

/// 不同的初始实体编号可以表示同一局面。逐区逐槽核对所有实体状态，
/// 再比较双方投影与按序选票，防止同一个动作下标指向另一张牌。
fn equal_views(
    a: &RiftboundSession<'_, CheckpointRng>,
    b: &RiftboundSession<'_, CheckpointRng>,
) -> Result<bool> {
    let wa = a.duel().world();
    let wb = b.duel().world();
    if wa.zone_count() != wb.zone_count() {
        return Ok(false);
    }
    for id in (0..wa.zone_count()).map(ZoneId) {
        let left = wa.members(id).context("missing scripted zone")?;
        let right = wb.members(id).context("missing seeded zone")?;
        if !left
            .iter()
            .map(|&e| wa.entity(e))
            .eq(right.iter().map(|&e| wb.entity(e)))
        {
            return Ok(false);
        }
    }
    for seat in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
        if observation_bytes(a, seat)? != observation_bytes(b, seat)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn parallel_replay(
    pack: &PackView<'_>,
    game: &Replay,
    origin: &MatchOrigin,
    candidate: &MatchOrigin,
    view: &mut Value,
) -> Result<bool> {
    let mut native = origin.start(pack)?;
    let mut ui = candidate.start(pack)?;
    native.enable_explicit_deflect()?;
    ui.enable_explicit_deflect()?;
    if !equal_views(&native, &ui)? {
        return Ok(false);
    }
    let mut remaining = game.decisions.iter().enumerate().skip(2);
    loop {
        let expected = native.advance().map_err(anyhow::Error::from_boxed)?;
        let Ok(observed) = ui.advance() else {
            return Ok(false);
        };
        if observed != expected || !equal_views(&native, &ui)? {
            return Ok(false);
        }
        let Some((index, step)) = remaining.next() else {
            let scores = [0, 1].map(|s| {
                ui.duel()
                    .turn()
                    .scores()
                    .points(SeatId::new(s).unwrap())
                    .unwrap()
            });
            if scores != game.verification.final_scores {
                return Ok(false);
            }
            return Ok(match observed {
                SessionProgress::Finished { winner } => {
                    game.concession.is_none() && winner.index() == game.winner_seat
                }
                SessionProgress::Choice(_) => game.concession.is_some(),
            });
        };
        let SessionProgress::Choice(q) = expected else {
            return Ok(false);
        };
        // UI 记录回合阶段，内核权威记录保留更细粒度的当前投票类型。
        view["session"]["decisions"][index]["phase"] =
            json!(format!("{:?}", ui.duel().turn().phase()));
        let input = crate::driver::decode(&step.action)?;
        native
            .submit(q.actor, q.request, &input)
            .map_err(anyhow::Error::from_boxed)?;
        if ui.submit(q.actor, q.request, &input).is_err() {
            return Ok(false);
        }
    }
}

/// 为每局建立专用的工作台牌表。把这两个 JSON 原样放入该工作台的合并牌组目录，
/// 在同一规则包下导入 UI JSON。牌表会包含双方完整牌序，应限制为授权本地查看。
pub fn seeded(game: &Replay, pack: &PackView<'_>) -> Result<Option<(Value, DeckFiles)>> {
    // MatchService 通过严格的 PreparedOpening 加载牌组，禁卡局只保留匿名历史。
    if !game.banned_cards_present.is_empty()
        || game.decisions.len() >= UI_DECISIONS
        || game.decisions.iter().any(|d| d.legal_count > UI_CANDIDATES)
    {
        return Ok(None);
    }
    let origin = game.opening.origin()?;
    let mut view = export(game);
    for seed in 0..1024 {
        let Some(candidate) = seeded_origin(&origin, seed)? else {
            continue;
        };
        if !parallel_replay(pack, game, &origin, &candidate, &mut view)? {
            continue;
        }
        let ids = [0, 1].map(|s| format!("arenabar-{}-{}-seat-{s}", game.series, game.slot));
        let to_file = |s: usize| -> Result<_> {
            let bytes = serde_json::to_vec(&json!({"deck_id":ids[s],"deck":candidate.decks[s]}))?;
            Ok((format!("{}.json", ids[s]), bytes))
        };
        let files = [to_file(0)?, to_file(1)?];
        view["decks"] = json!(ids);
        view["deck_file_sha256"] = json!(
            files
                .each_ref()
                .map(|(_, bytes)| crate::archive::digest(bytes))
        );
        view["session"]["seed"] = json!(seed.to_string());
        view["session"]["deck_indices"] = json!([0, 1]);
        let info = &mut view["ui_compatibility"];
        info["importable"] = json!(true);
        info["reason"] = Value::Null;
        info["opening_source"] = json!("seed_and_decks");
        info["seed_origin"] = json!("verified_prearranged_decks");
        info["required_deck_files"] = json!(files.each_ref().map(|(name, _)| name));
        return Ok(Some((view, files)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intent::Source;

    #[test]
    fn seeded_shuffle_preserves_exact_copy_order() {
        for seed in 0..8 {
            let mut deck: Vec<_> = (0..39).collect();
            let mut runes: Vec<_> = (0..12).collect();
            let mut rng = Xoshiro256PlusPlus::from_seed(seed);
            prearrange(&mut deck, &mut rng).unwrap();
            prearrange(&mut runes, &mut rng).unwrap();
            let mut workbench = Xoshiro256PlusPlus::from_seed(seed);
            shuffle(&mut deck, &mut workbench).unwrap();
            shuffle(&mut runes, &mut workbench).unwrap();
            assert!(deck.is_sorted());
            assert!(runes.is_sorted());
        }
    }

    #[test]
    fn ui_history_is_unfolded_and_omits_source_fields() {
        let decision = Decision {
            step: 1,
            seat: 1,
            turn: 0,
            phase: "Opening".into(),
            window: "Mulligan".into(),
            request_id: 1,
            bridge_action: None,
            action: json!(["set", [0, 2]]),
            legal_count: 4,
            source: Source {
                source_command_id: "synthetic".into(),
                source_event_seq_range: [0, 1],
                command_type: "submitMulligan".into(),
                command_index: 0,
            },
        };
        let output = session(1, &[decision]);
        assert_eq!(output["history"], json!([["set", [0, 2]]]));
        assert_eq!(output["decisions"][0]["action"], output["history"][0]);
        assert_eq!(output["decisions"][0]["total_decisions"], 0);
        assert_eq!(output["decisions"][0]["phase"], "Mulligan");
        assert_eq!(output["engine_options"]["expose_mulligan"], true);
        assert_eq!(output["engine_options"]["fold_forced_single"], false);
        assert!(output["seed"].is_null());
        assert!(!output.to_string().contains("synthetic"));
    }
}
