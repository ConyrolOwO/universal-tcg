//! Typed view of a decoded `riftatlas-replay` v2 document.
//!
//! Only the fields Track A consumes are typed; everything else in the wire
//! document is ignored. All fields are optional/defaulted so that one schema
//! drift cannot abort a whole corpus run.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Replay {
    pub replay_id: Option<String>,
    #[serde(default)]
    pub can_switch_perspective: bool,
    #[serde(default)]
    pub players: Vec<PlayerRef>,
    #[serde(default)]
    pub frames: Vec<Frame>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayerRef {
    pub id: String,
    pub seat: u8,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Frame {
    #[serde(default)]
    pub index: u64,
    pub action_type: Option<String>,
    pub active_player_id: Option<String>,
    pub actor_player_id: Option<String>,
    #[serde(default)]
    pub state: State,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct State {
    pub phase: Option<String>,
    pub turn_number: Option<u32>,
    pub first_player_id: Option<String>,
    pub first_player_chooser_id: Option<String>,
    pub active_turn_player_id: Option<String>,
    pub active_turn_step: Option<String>,
    #[serde(default)]
    pub players: Vec<Player>,
    #[serde(default)]
    pub log: Vec<LogEntry>,
    #[serde(default)]
    pub used_battlefields_by_player_id: Option<Value>,
    #[serde(default)]
    pub mulligan_playback_by_player_id: Option<Value>,
    #[serde(default)]
    pub player_turn_counts: Option<Value>,
    #[serde(default)]
    pub battlefield_scored_this_turn_by_player: Option<Value>,
    #[serde(default)]
    pub beginning_battlefield_unit_presence_by_player: Option<Value>,
    #[serde(default)]
    pub post_beginning_battlefield_unit_presence_by_player: Option<Value>,
    #[serde(default)]
    pub chain_entries: Option<Value>,
    pub target_arrows_by_player: Option<Value>,
    pub game_outcome: Option<GameOutcome>,
    #[serde(default)]
    pub initiative_rolls: Option<Value>,
    #[serde(default)]
    pub initiative_round: Option<Value>,
    #[serde(default)]
    pub sideboard_in_progress_player_ids: Option<Value>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GameOutcome {
    pub reason: Option<String>,
    #[serde(default)]
    pub winner_player_ids: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Player {
    pub id: String,
    pub seat: u8,
    #[serde(default)]
    pub board: Board,
    #[serde(default)]
    pub selected_battlefield: Option<String>,
    #[serde(default)]
    pub selected_battlefield_card_code: Option<String>,
    #[serde(default)]
    pub registered_deck: Option<RegisteredDeck>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Board {
    #[serde(default)]
    pub deck: Vec<Card>,
    #[serde(default)]
    pub hand: Vec<Card>,
    #[serde(default)]
    pub trash: Vec<Card>,
    #[serde(default)]
    pub banished: Vec<Card>,
    #[serde(default)]
    pub base: Vec<Card>,
    #[serde(default)]
    pub battlefield_a: Vec<Card>,
    #[serde(default)]
    pub battlefield_b: Vec<Card>,
    #[serde(default)]
    pub battlefield_c: Vec<Card>,
    #[serde(default)]
    pub battlefield_token: Vec<Card>,
    #[serde(default)]
    pub rune_deck: Vec<Card>,
    #[serde(default)]
    pub rune_area: Vec<Card>,
    #[serde(default)]
    pub champion: Vec<Card>,
    #[serde(default)]
    pub legend: Vec<Card>,
    #[serde(default)]
    pub score: u32,
    #[serde(default)]
    pub legend_xp: i64,
    #[serde(default)]
    pub floating_energy: Option<i64>,
    #[serde(default)]
    pub floating_power: i64,
    #[serde(default)]
    pub hand_reveal_to_opponent: Option<Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Card {
    pub id: String,
    #[serde(default)]
    pub card_code: Option<String>,
    #[serde(default)]
    pub name: String,
    #[serde(rename = "type", default)]
    pub card_type: Option<String>,
    #[serde(default)]
    pub owner_player_id: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub exhausted: bool,
    #[serde(default)]
    pub hidden: bool,
    #[serde(default)]
    pub red_counter: i64,
    #[serde(default)]
    pub white_counter: i64,
    /// Explicit effective total, when the replay supplies one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_might: Option<i64>,
    #[serde(default)]
    pub attached_to_card_id: Option<String>,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub accelerate_available: bool,
    #[serde(default)]
    pub is_placeholder: bool,
    #[serde(default)]
    pub has_when_you_play_me: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LogEntry {
    pub id: Option<String>,
    pub action_type: Option<String>,
    pub action_kind: Option<String>,
    pub author_player_id: Option<String>,
    pub turn_number: Option<u32>,
    pub turn_player_id: Option<String>,
    pub text: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegisteredDeck {
    #[serde(default)]
    pub sections: DeckSections,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeckSections {
    #[serde(default)]
    pub legend: Vec<DeckSectionEntry>,
    #[serde(default)]
    pub champion: Vec<DeckSectionEntry>,
    #[serde(default)]
    pub main_deck: Vec<DeckSectionEntry>,
    #[serde(default)]
    pub battlefields: Vec<DeckSectionEntry>,
    #[serde(default)]
    pub runes: Vec<DeckSectionEntry>,
    #[serde(default)]
    pub sideboard: Vec<DeckSectionEntry>,
    #[serde(default)]
    pub extra_legends: Vec<DeckSectionEntry>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeckSectionEntry {
    pub card_code: Option<String>,
    pub name: Option<String>,
    #[serde(default)]
    pub count: u16,
}

impl Replay {
    pub fn seat_of(&self, player_id: &str) -> Option<u8> {
        self.players
            .iter()
            .find(|player| player.id == player_id)
            .map(|player| player.seat)
    }
}

impl Player {
    pub fn card_by_id(&self, card_id: &str) -> Option<&Card> {
        self.board
            .all_zones()
            .flat_map(|(_, cards)| cards.iter())
            .find(|card| card.id == card_id)
    }
}

impl Board {
    /// All card-bearing board zones with stable names matching the wire format.
    pub fn all_zones(&self) -> impl Iterator<Item = (&'static str, &Vec<Card>)> {
        [
            ("deck", &self.deck),
            ("hand", &self.hand),
            ("trash", &self.trash),
            ("banished", &self.banished),
            ("base", &self.base),
            ("battlefieldA", &self.battlefield_a),
            ("battlefieldB", &self.battlefield_b),
            ("battlefieldC", &self.battlefield_c),
            ("battlefieldToken", &self.battlefield_token),
            ("runeDeck", &self.rune_deck),
            ("runeArea", &self.rune_area),
            ("champion", &self.champion),
            ("legend", &self.legend),
        ]
        .into_iter()
    }
}

impl State {
    /// Players sorted by seat so that positional comparisons are stable.
    pub fn seats(&self) -> [Option<&Player>; 2] {
        let mut seats: [Option<&Player>; 2] = [None, None];
        for player in &self.players {
            if let Some(slot) = seats.get_mut(usize::from(player.seat)) {
                *slot = Some(player);
            }
        }
        seats
    }
}
