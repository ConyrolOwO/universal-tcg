//! Reconstruct the exact kernel opening from a full-information replay.
//!
//! RiftAtlas board arrays are **bottom-first**: `deck[0]` is the bottom card and
//! the last element is the top. The kernel's `DeckSpec` section order is
//! top-first (the first dealt entry becomes the top card). The observed
//! post-shuffle, post-draw, pre-mulligan deck array therefore injects as:
//!
//! `kernel_deck = opening_hand_order ++ reverse(replay_deck_array)`
//!
//! With a scripted RNG tape whose every shuffle draw is `u64::MAX`, the kernel's
//! Fisher–Yates performs only no-op swaps, so the injected order is preserved.
//! `u64::MAX` likewise selects the last battlefield from the three-card reserve,
//! which lets us place the recorded battlefield last. Two-card mulligans use a
//! hidden coin (`uniform_below(.., 2)`); we choose the tape word (MAX reverses,
//! 0 preserves) so the recycled pair lands in the recorded bottom order.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use tcg_pack::CardDefId;
use tcg_pack::{DeckEntry, DeckMeta, DeckSpec};

use crate::model::{Card, DeckSectionEntry, Player, Replay};
use crate::pack_index::{CardIndex, normalize_name};

pub const SHUFFLE_LAST: u64 = u64::MAX;

#[derive(Clone, Debug, Default)]
pub struct MulliganPlan {
    pub count: usize,
    /// Card ids selected for mulligan, in the opening hand's member order.
    pub selected_ids: Vec<String>,
    /// Card ids drawn as replacements, in draw order.
    pub refill_ids: Vec<String>,
    /// The recycled pair order observed at the bottom of the deck after submission.
    pub recycle_bottom_order: Vec<String>,
    /// Whether the kernel's private coin must reverse the selected pair.
    pub reverse: Option<bool>,
    pub playback_redraw_count: Option<u64>,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SeatOpening {
    pub hand: Vec<Card>,
    /// Bottom-first deck array exactly as recorded at the opening snapshot.
    pub deck: Vec<Card>,
    pub rune_deck: Vec<Card>,
    pub mulligan: MulliganPlan,
    /// Kernel-ordered three battlefields: two unselected first, recorded one last.
    pub battlefields: Vec<(CardDefId, String)>,
    pub chosen_battlefield: String,
    pub spec: DeckSpec,
    pub deck_size_main: usize,
    pub rune_size: usize,
}

#[derive(Clone, Debug)]
pub struct Reconstruction {
    pub game: String,
    pub first_seat: u8,
    pub opening_raw: usize,
    pub in_game_raw: usize,
    /// Last `submit_mulligan` frame: the state after both seats submitted.
    pub post_mulligan_raw: usize,
    pub seats: [SeatOpening; 2],
    pub rng_tape: Vec<u64>,
    /// Effective submission order: kernel forces the first player to mulligan first.
    pub mulligan_order: [u8; 2],
    pub notes: Vec<String>,
}

impl Reconstruction {
    pub fn deck_specs(&self) -> [&DeckSpec; 2] {
        [&self.seats[0].spec, &self.seats[1].spec]
    }
}

pub fn decode_replay_file(path: &Path) -> Result<(Replay, serde_json::Value), String> {
    let document = crate::replay::load_document(path)?;
    let decoded = crate::replay::decode_document(&document)?;
    let value = serde_json::Value::Object(decoded);
    let replay: Replay = serde_json::from_value(value.clone()).map_err(|error| {
        format!(
            "replay {} does not match typed schema: {error}",
            path.display()
        )
    })?;
    Ok((replay, value))
}

pub fn reconstruct(
    game: &str,
    replay: &Replay,
    index: &CardIndex<'_>,
) -> Result<Reconstruction, String> {
    if !replay.can_switch_perspective {
        return Err("replay is not full-information (canSwitchPerspective=false)".into());
    }
    let frames = &replay.frames;
    let opening_raw = frames
        .iter()
        .position(|frame| frame.state.phase.as_deref() == Some("mulligan"))
        .ok_or_else(|| "no mulligan phase frame".to_string())?;
    let in_game_raw = frames
        .iter()
        .position(|frame| frame.state.phase.as_deref() == Some("in_game"))
        .ok_or_else(|| "no in_game frame".to_string())?;
    let post_mulligan_raw = frames
        .iter()
        .enumerate()
        .filter(|(_, frame)| frame.action_type.as_deref() == Some("submit_mulligan"))
        .map(|(raw, _)| raw)
        .max()
        .unwrap_or(in_game_raw);
    let mut notes = Vec::new();
    let first_seat = replay
        .players
        .iter()
        .find(|player| {
            frames[opening_raw..]
                .iter()
                .filter_map(|frame| frame.state.first_player_id.as_deref())
                .next()
                == Some(player.id.as_str())
        })
        .map(|player| player.seat)
        .ok_or_else(|| "first player not recorded".to_string())?;

    let opening_state = &frames[opening_raw].state;
    let opening_seats = opening_state.seats();
    let mut seat_openings: Vec<SeatOpening> = Vec::with_capacity(2);
    for seat in 0u8..2 {
        let player = opening_seats[usize::from(seat)]
            .ok_or_else(|| format!("opening snapshot lacks seat {seat}"))?;
        let hand = player.board.hand.clone();
        let deck = player.board.deck.clone();
        let rune_deck = player.board.rune_deck.clone();
        if hand.len() != 4 {
            return Err(format!(
                "seat {seat} opening hand has {} cards, expected 4",
                hand.len()
            ));
        }
        if deck.len() != 35 {
            return Err(format!(
                "seat {seat} opening deck has {} cards, expected 35 after the opening draw",
                deck.len()
            ));
        }
        if rune_deck.len() != 12 {
            return Err(format!(
                "seat {seat} rune deck has {} cards, expected 12",
                rune_deck.len()
            ));
        }
        let mulligan = detect_mulligan(replay, opening_raw, in_game_raw, seat)?;
        let sections = deck_sections(player);
        let chosen = chosen_battlefield(replay, seat, opening_raw)?;
        let battlefields = order_battlefields(index, &sections, &chosen)
            .map_err(|error| format!("seat {seat} battlefields: {error}"))?;
        let (spec, spec_notes) = build_deck_spec(
            game,
            seat,
            index,
            &sections,
            player,
            &hand,
            &deck,
            &rune_deck,
            &battlefields,
        )?;
        notes.extend(spec_notes);
        seat_openings.push(SeatOpening {
            hand,
            deck,
            rune_deck,
            mulligan,
            battlefields,
            chosen_battlefield: chosen,
            deck_size_main: spec
                .sections
                .get("main")
                .map(|entries| entries.iter().map(|entry| usize::from(entry.count)).sum())
                .unwrap_or(0),
            rune_size: spec
                .sections
                .get("runes")
                .map(|entries| entries.iter().map(|entry| usize::from(entry.count)).sum())
                .unwrap_or(0),
            spec,
        });
    }
    let seats: [SeatOpening; 2] = seat_openings
        .try_into()
        .map_err(|_| "opening reconstruction produced the wrong seat count".to_string())?;

    let mulligan_order = [first_seat, other(first_seat)];
    let tape = build_tape(&seats, first_seat, &mut notes);
    Ok(Reconstruction {
        game: game.to_owned(),
        first_seat,
        opening_raw,
        in_game_raw,
        post_mulligan_raw,
        seats,
        rng_tape: tape,
        mulligan_order,
        notes,
    })
}

fn other(seat: u8) -> u8 {
    1 - seat
}

fn deck_sections(player: &Player) -> crate::model::DeckSections {
    player
        .registered_deck
        .as_ref()
        .map(|registered| registered.sections.clone())
        .unwrap_or_default()
}

fn chosen_battlefield(replay: &Replay, seat: u8, opening_raw: usize) -> Result<String, String> {
    let player_id = replay
        .players
        .iter()
        .find(|player| player.seat == seat)
        .map(|player| player.id.clone())
        .ok_or_else(|| format!("no player at seat {seat}"))?;
    for frame in replay.frames.iter().skip(opening_raw) {
        if let Some(player) = frame.state.seats()[usize::from(seat)]
            && let Some(name) = player
                .selected_battlefield
                .as_deref()
                .filter(|name| !name.is_empty())
        {
            return Ok(name.to_owned());
        }
    }
    // Fall back to the recorded `usedBattlefieldsByPlayerId` map.
    for frame in replay.frames.iter().skip(opening_raw) {
        let Some(value) = frame.state.used_battlefields_by_player_id.as_ref() else {
            continue;
        };
        if let Some(list) = value.get(&player_id).and_then(|list| list.as_array())
            && let Some(name) = list.first().and_then(|name| name.as_str())
        {
            return Ok(name.to_owned());
        }
    }
    Err(format!("no selected battlefield recorded for seat {seat}"))
}

fn resolve_section(
    index: &CardIndex<'_>,
    entries: &[DeckSectionEntry],
    section: &str,
) -> Result<Vec<(CardDefId, u8)>, String> {
    let mut resolved = Vec::with_capacity(entries.len());
    for entry in entries {
        let name = entry.name.as_deref().unwrap_or_default();
        if name.is_empty() {
            return Err(format!("{section} entry without a card name"));
        }
        let definition = index
            .resolve_named(name, entry.card_code.as_deref())
            .map_err(|error| format!("{section}: {error}"))?;
        resolved.push((definition, u8::try_from(entry.count).unwrap_or(u8::MAX)));
    }
    Ok(resolved)
}

fn order_battlefields(
    index: &CardIndex<'_>,
    sections: &crate::model::DeckSections,
    chosen: &str,
) -> Result<Vec<(CardDefId, String)>, String> {
    let resolved = resolve_section(index, &sections.battlefields, "battlefields")?;
    if resolved.len() != 3 {
        return Err(format!(
            "deck lists {} battlefields, expected 3",
            resolved.len()
        ));
    }
    let chosen_key = normalize_name(chosen);
    let mut chosen_entry = None;
    let mut others = Vec::new();
    for (definition, count) in resolved {
        if count != 1 {
            return Err(format!("battlefield copies must be 1, found {count}"));
        }
        let name = index.card_name(definition);
        if normalize_name(name) == chosen_key {
            chosen_entry = Some((definition, name.to_owned()));
        } else {
            others.push((definition, name.to_owned()));
        }
    }
    let chosen_entry = chosen_entry
        .ok_or_else(|| format!("chosen battlefield {chosen:?} is not in the deck list"))?;
    if others.len() != 2 {
        return Err(format!(
            "after removing the chosen battlefield {} remain, expected 2",
            others.len()
        ));
    }
    let mut ordered = others;
    ordered.push(chosen_entry);
    Ok(ordered)
}

#[allow(clippy::too_many_arguments)]
fn build_deck_spec(
    game: &str,
    seat: u8,
    index: &CardIndex<'_>,
    sections: &crate::model::DeckSections,
    player: &crate::model::Player,
    hand: &[Card],
    deck: &[Card],
    rune_deck: &[Card],
    battlefields: &[(CardDefId, String)],
) -> Result<(DeckSpec, Vec<String>), String> {
    let mut notes = Vec::new();
    // The recorded board is authoritative for the physical deck actually
    // played: bo3 replays can apply a sideboard after registration, so the
    // decklist text may legitimately differ from the cards on the table.
    let legend_from_board = player
        .board
        .legend
        .first()
        .map(|card| index.resolve(card))
        .transpose()?;
    let champion_from_board = player
        .board
        .champion
        .first()
        .map(|card| index.resolve(card))
        .transpose()?;
    let legend = match legend_from_board {
        Some(definition) => definition,
        None => {
            let listed = resolve_section(index, &sections.legend, "legend")?;
            if listed.len() != 1 || listed[0].1 != 1 {
                return Err("deck must list exactly one Legend".into());
            }
            listed[0].0
        }
    };
    let champion = match champion_from_board {
        Some(definition) => definition,
        None => {
            let listed = resolve_section(index, &sections.champion, "champion")?;
            if listed.len() != 1 || listed[0].1 != 1 {
                return Err("deck must list exactly one chosen champion".into());
            }
            listed[0].0
        }
    };
    let main_counts = deck_multiset(hand.iter().chain(deck.iter()), index)?;
    let rune_counts = deck_multiset(rune_deck.iter(), index)?;
    let listed_main = section_multiset(index, &sections.main_deck, "main")?;
    let listed_runes = section_multiset(index, &sections.runes, "runes")?;
    let listed_matches = main_counts == listed_main && rune_counts == listed_runes;
    if !listed_matches {
        let mut delta = Vec::new();
        for definition in main_counts.keys().chain(listed_main.keys()) {
            let observed = main_counts.get(definition).copied().unwrap_or(0);
            let listed = listed_main.get(definition).copied().unwrap_or(0);
            if observed != listed {
                delta.push(format!(
                    "{}: board {observed} vs register {listed}",
                    index.card_slug(*definition)
                ));
            }
        }
        delta.sort();
        delta.dedup();
        notes.push(format!(
            "seat {seat} played a deck that differs from the registered list (sideboard applied?): {}",
            delta.join(", ")
        ));
    }

    // Kernel order: opening hand (member order) then the reversed deck array.
    let mut main_order: Vec<(CardDefId, u8)> = Vec::with_capacity(39);
    for card in hand {
        main_order.push((index.resolve(card)?, 1));
    }
    for card in deck.iter().rev() {
        main_order.push((index.resolve(card)?, 1));
    }
    let rune_order: Vec<(CardDefId, u8)> = rune_deck
        .iter()
        .rev()
        .map(|card| index.resolve(card).map(|definition| (definition, 1)))
        .collect::<Result<Vec<_>, _>>()?;

    let mut spec_sections: BTreeMap<String, Vec<DeckEntry>> = BTreeMap::new();
    spec_sections.insert("legend".into(), vec![entry(index.card_slug(legend), 1)]);
    spec_sections.insert(
        "chosen_champion".into(),
        vec![entry(index.card_slug(champion), 1)],
    );
    spec_sections.insert(
        "main".into(),
        main_order
            .into_iter()
            .map(|(definition, count)| entry(index.card_slug(definition), count))
            .collect(),
    );
    spec_sections.insert(
        "runes".into(),
        rune_order
            .into_iter()
            .map(|(definition, count)| entry(index.card_slug(definition), count))
            .collect(),
    );
    spec_sections.insert(
        "battlefields".into(),
        battlefields
            .iter()
            .map(|(definition, _)| entry(index.card_slug(*definition), 1))
            .collect(),
    );
    // The sideboard is inert for the kernel; include it only when the register
    // agrees with the physical deck, otherwise copy-limit checks would see
    // stale duplicate copies.
    if listed_matches {
        let sideboard = resolve_section(index, &sections.sideboard, "sideboard")?;
        if !sideboard.is_empty() {
            spec_sections.insert(
                "sideboard".into(),
                coalesce(sideboard)
                    .into_iter()
                    .map(|(definition, count)| entry(index.card_slug(definition), count))
                    .collect(),
            );
        }
        let extra_legends = resolve_section(index, &sections.extra_legends, "extra_legends")?;
        if !extra_legends.is_empty() {
            spec_sections.insert(
                "extra_legends".into(),
                coalesce(extra_legends)
                    .into_iter()
                    .map(|(definition, count)| entry(index.card_slug(definition), count))
                    .collect(),
            );
        }
    }
    Ok((
        DeckSpec {
            game_id: "riftbound".into(),
            name: format!("riftatlas {game} seat {seat}"),
            target_format: Some("standard".into()),
            sections: spec_sections,
            metadata: DeckMeta {
                origin_kind: "riftatlas-public-replay".into(),
                source_ref: Some(game.to_owned()),
                ..DeckMeta::default()
            },
        },
        notes,
    ))
}

fn entry(card_id: &str, count: u8) -> DeckEntry {
    DeckEntry {
        card_id: card_id.to_owned(),
        count,
        preferred_printing_id: None,
    }
}

fn coalesce(entries: Vec<(CardDefId, u8)>) -> Vec<(CardDefId, u8)> {
    let mut order: Vec<CardDefId> = Vec::new();
    let mut counts: BTreeMap<CardDefId, u8> = BTreeMap::new();
    for (definition, count) in entries {
        if !counts.contains_key(&definition) {
            order.push(definition);
        }
        *counts.entry(definition).or_default() += count;
    }
    order
        .into_iter()
        .map(|definition| (definition, counts[&definition]))
        .collect()
}

fn deck_multiset<'a>(
    cards: impl Iterator<Item = &'a Card>,
    index: &CardIndex<'_>,
) -> Result<BTreeMap<CardDefId, i64>, String> {
    let mut counts: BTreeMap<CardDefId, i64> = BTreeMap::new();
    for card in cards {
        *counts.entry(index.resolve(card)?).or_default() += 1;
    }
    Ok(counts)
}

fn section_multiset(
    index: &CardIndex<'_>,
    entries: &[DeckSectionEntry],
    section: &str,
) -> Result<BTreeMap<CardDefId, i64>, String> {
    let mut counts: BTreeMap<CardDefId, i64> = BTreeMap::new();
    for (definition, count) in resolve_section(index, entries, section)? {
        *counts.entry(definition).or_default() += i64::from(count);
    }
    Ok(counts)
}

fn detect_mulligan(
    replay: &Replay,
    opening_raw: usize,
    in_game_raw: usize,
    seat: u8,
) -> Result<MulliganPlan, String> {
    let mut plan = MulliganPlan::default();
    if let Some(count) = playback_redraw_count(replay, opening_raw, in_game_raw, seat) {
        plan.playback_redraw_count = Some(count);
    }
    let opening_hand = ids_of(
        &replay.frames[opening_raw].state.seats()[usize::from(seat)]
            .ok_or_else(|| format!("opening frame lacks seat {seat}"))?
            .board
            .hand,
    );
    let mut previous = opening_hand;
    for (raw, frame) in replay
        .frames
        .iter()
        .enumerate()
        .take(in_game_raw + 1)
        .skip(opening_raw + 1)
    {
        let Some(player) = frame.state.seats()[usize::from(seat)] else {
            continue;
        };
        let current = ids_of(&player.board.hand);
        if current == previous {
            continue;
        }
        if current.len() < 4 || previous.len() < 4 {
            continue;
        }
        let previous_set: std::collections::HashSet<&str> =
            previous.iter().map(String::as_str).collect();
        let current_set: std::collections::HashSet<&str> =
            current.iter().map(String::as_str).collect();
        if previous_set == current_set {
            previous = current;
            continue;
        }
        // The frame may merge the second mulligan submission with the first
        // player's beginning step, so the hand can grow to 4 + replacement +
        // (one beginning draw). The discarded cards are unaffected by that.
        let selected: Vec<String> = previous
            .iter()
            .filter(|id| !current_set.contains(id.as_str()))
            .cloned()
            .collect();
        let new_cards: Vec<String> = current
            .iter()
            .filter(|id| !previous_set.contains(id.as_str()))
            .cloned()
            .collect();
        if new_cards.len() < selected.len() {
            return Err(format!(
                "seat {seat} mulligan frame {raw}: {} selected vs {} new cards",
                selected.len(),
                new_cards.len()
            ));
        }
        let extra = new_cards.len() - selected.len();
        if extra > 1 {
            plan.notes.push(format!(
                "seat {seat} mulligan frame {raw}: {} new cards for {} selected (more than one non-mulligan draw)",
                new_cards.len(),
                selected.len()
            ));
        }
        let refills: Vec<String> = new_cards.iter().take(selected.len()).cloned().collect();
        let beginning_draws: Vec<String> = new_cards.iter().skip(selected.len()).cloned().collect();
        if selected.len() > 2 {
            plan.notes.push(format!(
                "seat {seat} mulliganed {} cards; kernel schema allows at most 2",
                selected.len()
            ));
        }
        let deck_front: Vec<String> = player
            .board
            .deck
            .iter()
            .take(selected.len())
            .map(|card| card.id.clone())
            .collect();
        let reverse = if selected.len() == 2 {
            // Kernel deck slots: slot 0 is the top, the last slot is the bottom.
            // `move_batch` appends recycled cards at the bottom in list order, so
            // the observed bottom-first replay array is the *reverse* of the
            // kernel's recycle list R. The private coin either keeps the ballot
            // order or reverses it: R = ballot, or R = reverse(ballot).
            if deck_front == selected {
                Some(true)
            } else {
                let mut reversed = selected.clone();
                reversed.reverse();
                if deck_front == reversed {
                    Some(false)
                } else {
                    plan.notes.push(format!(
                        "seat {seat} recycled order {deck_front:?} matches neither selected order {selected:?} nor its reverse"
                    ));
                    None
                }
            }
        } else {
            None
        };
        if let Some(count) = plan.playback_redraw_count
            && count as usize != selected.len()
        {
            plan.notes.push(format!(
                "seat {seat} playback redrawCount {count} differs from hand delta {}",
                selected.len()
            ));
        }
        plan.count = selected.len();
        plan.selected_ids = selected;
        plan.refill_ids = refills;
        if !beginning_draws.is_empty() {
            plan.notes.push(format!(
                "seat {seat} beginning draw merged into the final mulligan frame: {beginning_draws:?}"
            ));
        }
        plan.recycle_bottom_order = deck_front;
        plan.reverse = reverse;
        // Later hand changes in the same frame window are beginning draws or
        // effects; the single mulligan submission per seat is already recorded.
        break;
    }
    if plan.count == 0
        && let Some(count) = plan.playback_redraw_count
        && count != 0
    {
        plan.notes.push(format!(
            "seat {seat} playback reports {count} redraws but the hand never changed"
        ));
    }
    Ok(plan)
}

fn ids_of(cards: &[Card]) -> Vec<String> {
    cards.iter().map(|card| card.id.clone()).collect()
}

fn playback_redraw_count(
    replay: &Replay,
    opening_raw: usize,
    in_game_raw: usize,
    seat: u8,
) -> Option<u64> {
    let player_id = replay
        .players
        .iter()
        .find(|player| player.seat == seat)
        .map(|player| player.id.as_str())?;
    replay
        .frames
        .iter()
        .take(in_game_raw.saturating_add(1))
        .skip(opening_raw)
        .find_map(|frame| {
            frame
                .state
                .mulligan_playback_by_player_id
                .as_ref()?
                .get(player_id)?
                .get("redrawCount")?
                .as_u64()
        })
}

fn build_tape(seats: &[SeatOpening; 2], first_seat: u8, notes: &mut Vec<String>) -> Vec<u64> {
    let mut tape = Vec::new();
    // Opening::start shuffles seat 0 deck, seat 0 rune deck, seat 1 deck,
    // seat 1 rune deck; each identity shuffle consumes len-1 words.
    tape.extend(std::iter::repeat_n(SHUFFLE_LAST, 38));
    tape.extend(std::iter::repeat_n(SHUFFLE_LAST, 11));
    tape.extend(std::iter::repeat_n(SHUFFLE_LAST, 38));
    tape.extend(std::iter::repeat_n(SHUFFLE_LAST, 11));
    // select_field for A then B (three-card reserve, MAX picks index 2).
    tape.push(SHUFFLE_LAST);
    tape.push(SHUFFLE_LAST);
    // Mulligan private coins in kernel submission order: first player, then other.
    for seat in [first_seat, other(first_seat)] {
        let plan = &seats[usize::from(seat)].mulligan;
        if plan.count == 2 {
            match plan.reverse {
                Some(true) => tape.push(SHUFFLE_LAST),
                Some(false) => tape.push(0),
                None => {
                    notes.push(format!(
                        "seat {seat} two-card mulligan order is ambiguous; assuming the coin reverses"
                    ));
                    tape.push(SHUFFLE_LAST);
                }
            }
        }
    }
    // In-game randomness is not reconstructed yet; a long MAX tail keeps the
    // kernel deterministic and free of rejection loops.
    tape.extend(std::iter::repeat_n(SHUFFLE_LAST, 8192));
    tape
}

/// Write private reconstructed deck fixtures under a caller-selected review directory.
pub fn write_deck_fixtures(
    reconstruction: &Reconstruction,
    root: &Path,
) -> Result<PathBuf, String> {
    let game = &reconstruction.game;
    if game.is_empty()
        || !game
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err("invalid replay id for deck output".into());
    }
    let directory = root.join("decks").join(game);
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("create {}: {error}", directory.display()))?;
    for (seat, opening) in reconstruction.seats.iter().enumerate() {
        let fixture = serde_json::json!({
            "deck_id": format!("{}-seat{}", reconstruction.game, seat),
            "deck": opening.spec,
        });
        let path = directory.join(format!("seat{seat}.json"));
        use std::io::Write;
        let data = serde_json::to_vec_pretty(&fixture).map_err(|error| error.to_string())?;
        std::fs::File::create_new(&path)
            .and_then(|mut file| file.write_all(&data))
            .map_err(|error| format!("write {}: {error}", path.display()))?;
    }
    Ok(directory)
}
