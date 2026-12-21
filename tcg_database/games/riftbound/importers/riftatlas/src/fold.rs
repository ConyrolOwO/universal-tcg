//! Fold `rewind_last_action` frames into the effective linear history.
//!
//! RiftAtlas rewinds restore the *semantic* board state to the snapshot before
//! the author's last action and append a rewind entry to the log. We identify
//! that snapshot by comparing a volatility-free semantic signature of each
//! candidate state (log, rewind bookkeeping and wall-clock fields excluded),
//! then truncate the retained history to the target frame.
//!
//! The log is capped (100 entries) and shrinks on rewind, so the effective log
//! is accumulated outside the frame states keyed by entry id.

use crate::model::{Card, LogEntry, Replay, State};

#[derive(Clone, Debug)]
pub struct Step {
    /// Index into `Replay::frames`.
    pub raw_index: usize,
    pub action_type: String,
    /// Log entries introduced by this frame (newest first).
    pub new_log: Vec<LogEntry>,
}

#[derive(Clone, Debug)]
pub struct RewindRecord {
    pub raw_index: usize,
    pub target_raw: Option<usize>,
    /// Actions dropped from the effective history (kept frames strictly after target).
    pub discarded_steps: usize,
    /// Raw frames skipped by this rewind (`raw_index - target_raw - 1`).
    pub discarded_frames: usize,
}

#[derive(Clone, Debug)]
pub struct Folded {
    pub base_raw: usize,
    pub steps: Vec<Step>,
    pub rewinds: Vec<RewindRecord>,
    pub effective_log: Vec<LogEntry>,
    pub log_len_at: Vec<usize>,
    /// True when a rewind frame had no matching prior semantic state.
    pub unresolved: Vec<usize>,
}

fn card_signature(card: &Card) -> serde_json::Value {
    serde_json::json!([
        card.id,
        card.card_code,
        card.name,
        card.exhausted,
        card.hidden,
        card.red_counter,
        card.white_counter,
        card.attached_to_card_id,
        card.keywords,
    ])
}

fn zone_signature(cards: &[Card]) -> serde_json::Value {
    serde_json::Value::Array(cards.iter().map(card_signature).collect())
}

/// Order-sensitive board signature with volatile bookkeeping removed.
pub fn semantic_signature(state: &State) -> String {
    let players: Vec<serde_json::Value> = state
        .seats()
        .iter()
        .map(|seat| match seat {
            Some(player) => serde_json::json!({
                "id": player.id,
                "seat": player.seat,
                "selectedBattlefield": player.selected_battlefield,
                "selectedBattlefieldCardCode": player.selected_battlefield_card_code,
                "board": {
                    "deck": zone_signature(&player.board.deck),
                    "hand": zone_signature(&player.board.hand),
                    "trash": zone_signature(&player.board.trash),
                    "banished": zone_signature(&player.board.banished),
                    "base": zone_signature(&player.board.base),
                    "battlefieldA": zone_signature(&player.board.battlefield_a),
                    "battlefieldB": zone_signature(&player.board.battlefield_b),
                    "battlefieldC": zone_signature(&player.board.battlefield_c),
                    "battlefieldToken": zone_signature(&player.board.battlefield_token),
                    "runeDeck": zone_signature(&player.board.rune_deck),
                    "runeArea": zone_signature(&player.board.rune_area),
                    "champion": zone_signature(&player.board.champion),
                    "legend": zone_signature(&player.board.legend),
                    "score": player.board.score,
                    "legendXp": player.board.legend_xp,
                    "floatingEnergy": player.board.floating_energy,
                    "floatingPower": player.board.floating_power,
                },
            }),
            None => serde_json::Value::Null,
        })
        .collect();
    let value = serde_json::json!({
        "players": players,
        "turnNumber": state.turn_number,
        "firstPlayerId": state.first_player_id,
        "firstPlayerChooserId": state.first_player_chooser_id,
        "activeTurnPlayerId": state.active_turn_player_id,
        "activeTurnStep": state.active_turn_step,
        "usedBattlefields": state.used_battlefields_by_player_id,
        "playerTurnCounts": state.player_turn_counts,
        "battlefieldScoredThisTurn": state.battlefield_scored_this_turn_by_player,
        "beginningPresence": state.beginning_battlefield_unit_presence_by_player,
        "postBeginningPresence": state.post_beginning_battlefield_unit_presence_by_player,
        "chainEntries": state.chain_entries,
        "initiativeRound": state.initiative_round,
        "sideboardInProgress": state.sideboard_in_progress_player_ids,
    });
    serde_json::to_string(&value).expect("semantic signature serializes")
}

pub fn fold(replay: &Replay) -> Folded {
    let frames = &replay.frames;
    let mut folded = Folded {
        base_raw: 0,
        steps: Vec::new(),
        rewinds: Vec::new(),
        effective_log: Vec::new(),
        log_len_at: vec![0; frames.len()],
        unresolved: Vec::new(),
    };
    if frames.is_empty() {
        return folded;
    }
    let mut signatures: Vec<String> = Vec::with_capacity(frames.len());
    for frame in frames {
        let signature = semantic_signature(&frame.state);
        signatures.push(signature);
    }
    folded.base_raw = 0;
    // The base frame is a state snapshot, not a decision. Its log is normally
    // empty; if it is not, absorb it as a step-like log delta.
    for entry in leading_new_entries(&frames[0].state.log, &folded.effective_log) {
        folded.effective_log.insert(0, entry);
    }
    folded.log_len_at[0] = folded.effective_log.len();

    for raw in 1..frames.len() {
        let frame = &frames[raw];
        let action = frame.action_type.as_deref().unwrap_or("undefined");
        if action == "rewind_last_action" {
            let mut target = None;
            for candidate in (0..raw).rev() {
                if signatures[candidate] == signatures[raw] {
                    target = Some(candidate);
                    break;
                }
            }
            let before = folded.steps.len();
            if let Some(target) = target {
                folded.steps.retain(|step| step.raw_index <= target);
                let target_log_len = folded.log_len_at[target];
                let keep = target_log_len.min(folded.effective_log.len());
                folded.effective_log.truncate(keep);
            } else {
                folded.unresolved.push(raw);
            }
            // The rewind's own entry (and anything else new) is appended to the
            // restored log so following frames diff cleanly.
            let introduced = leading_new_entries(&frame.state.log, &folded.effective_log);
            for entry in introduced {
                folded.effective_log.insert(0, entry);
            }
            folded.log_len_at[raw] = folded.effective_log.len();
            folded.rewinds.push(RewindRecord {
                raw_index: raw,
                target_raw: target,
                discarded_steps: before.saturating_sub(folded.steps.len()),
                discarded_frames: target.map_or(0, |target| raw - target - 1),
            });
            continue;
        }
        let introduced = leading_new_entries(&frame.state.log, &folded.effective_log);
        for entry in &introduced {
            folded.effective_log.insert(0, entry.clone());
        }
        folded.log_len_at[raw] = folded.effective_log.len();
        folded.steps.push(Step {
            raw_index: raw,
            action_type: action.to_owned(),
            new_log: introduced,
        });
    }
    folded
}

/// Newest-first log convention: entries are prepended. New entries are the
/// leading entries whose ids are not already in the accumulated log.
fn leading_new_entries(raw: &[LogEntry], accumulated: &[LogEntry]) -> Vec<LogEntry> {
    let known: std::collections::HashSet<&str> = accumulated
        .iter()
        .filter_map(|entry| entry.id.as_deref())
        .collect();
    let mut introduced = Vec::new();
    for entry in raw {
        match entry.id.as_deref() {
            Some(id) if known.contains(id) => break,
            _ => introduced.push(entry.clone()),
        }
    }
    introduced
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Frame;

    fn card(id: &str, name: &str) -> Card {
        Card {
            id: id.to_owned(),
            card_code: None,
            name: name.to_owned(),
            card_type: None,
            owner_player_id: None,
            source: None,
            exhausted: false,
            hidden: false,
            red_counter: 0,
            white_counter: 0,
            effective_might: None,
            attached_to_card_id: None,
            keywords: Vec::new(),
            accelerate_available: false,
            is_placeholder: false,
            has_when_you_play_me: false,
        }
    }

    fn state_with(hand: Vec<Card>, log: Vec<LogEntry>) -> State {
        serde_json::from_value(serde_json::json!({
            "turnNumber": 1,
            "players": [
                {"id": "p0", "seat": 0, "board": {"hand": hand}},
                {"id": "p1", "seat": 1, "board": {}},
            ],
            "log": log,
        }))
        .unwrap()
    }

    fn entry(id: &str, action: &str) -> LogEntry {
        LogEntry {
            id: Some(id.to_owned()),
            action_type: Some(action.to_owned()),
            action_kind: None,
            author_player_id: None,
            turn_number: Some(1),
            turn_player_id: None,
            text: Some(action.to_owned()),
        }
    }

    fn frame(action: &str, state: State) -> Frame {
        Frame {
            index: 0,
            action_type: Some(action.to_owned()),
            active_player_id: None,
            actor_player_id: None,
            state,
        }
    }

    #[test]
    fn plain_history_keeps_every_step() {
        let replay = Replay {
            replay_id: None,
            can_switch_perspective: true,
            players: Vec::new(),
            frames: vec![
                frame("game_start", state_with(vec![card("a", "A")], vec![])),
                frame("move_card", state_with(vec![], vec![entry("l1", "move")])),
                frame("end_turn", state_with(vec![], vec![entry("l2", "end")])),
            ],
        };
        let folded = fold(&replay);
        assert_eq!(folded.steps.len(), 2);
        assert_eq!(folded.effective_log.len(), 2);
        assert!(folded.rewinds.is_empty());
    }

    #[test]
    fn rewind_restores_target_state_and_truncates_steps() {
        let base = state_with(vec![card("a", "A")], vec![]);
        let after_first = state_with(vec![], vec![entry("l1", "move")]);
        // Both rewind and the (pre-rewind) third frame share the after_first board.
        let replay = Replay {
            replay_id: None,
            can_switch_perspective: true,
            players: Vec::new(),
            frames: vec![
                frame("game_start", base),
                frame("move_card", after_first.clone()),
                frame(
                    "move_card",
                    state_with(
                        vec![card("b", "B")],
                        vec![entry("l1", "move"), entry("l2", "move2")],
                    ),
                ),
                frame(
                    "rewind_last_action",
                    state_with(vec![], vec![entry("rw", "rewind"), entry("l1", "move")]),
                ),
            ],
        };
        let folded = fold(&replay);
        assert_eq!(folded.steps.len(), 1);
        assert_eq!(folded.rewinds.len(), 1);
        let rewind = &folded.rewinds[0];
        assert_eq!(rewind.target_raw, Some(1));
        assert_eq!(rewind.discarded_steps, 1);
        assert_eq!(folded.effective_log.len(), 2); // l1 + rewind marker
    }

    #[test]
    fn consecutive_rewinds_walk_further_back() {
        let base = state_with(vec![card("a", "A")], vec![]);
        let s1 = state_with(vec![card("b", "B")], vec![entry("l1", "one")]);
        let s2 = state_with(
            vec![card("c", "C")],
            vec![entry("l1", "one"), entry("l2", "two")],
        );
        let replay = Replay {
            replay_id: None,
            can_switch_perspective: true,
            players: Vec::new(),
            frames: vec![
                frame("game_start", base),
                frame("move_card", s1.clone()),
                frame("move_card", s2),
                frame("rewind_last_action", s1),
                frame(
                    "rewind_last_action",
                    state_with(
                        vec![card("a", "A")],
                        vec![entry("l1", "one"), entry("rw2", "rewind2")],
                    ),
                ),
            ],
        };
        let folded = fold(&replay);
        assert_eq!(folded.steps.len(), 0);
        assert_eq!(folded.rewinds.len(), 2);
        assert_eq!(folded.rewinds[1].target_raw, Some(0));
        assert!(folded.unresolved.is_empty());
    }

    #[test]
    fn log_dedupes_by_id_across_frames() {
        let a = frame("game_start", state_with(vec![], vec![]));
        let b = frame("move_card", state_with(vec![], vec![entry("l1", "one")]));
        let c = frame(
            "move_card",
            state_with(vec![], vec![entry("l2", "two"), entry("l1", "one")]),
        );
        let replay = Replay {
            replay_id: None,
            can_switch_perspective: true,
            players: Vec::new(),
            frames: vec![a, b, c],
        };
        let folded = fold(&replay);
        assert_eq!(folded.steps[1].new_log.len(), 1);
        assert_eq!(folded.effective_log.len(), 2);
        assert_eq!(folded.effective_log[0].id.as_deref(), Some("l2"));
    }
}
