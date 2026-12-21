//! Seat-local world and decoder ABI. Token indices are local to a single frame.
pub mod belief;
pub mod mcts;
pub mod numbers;
pub mod pack;

use serde::Serialize;
use std::collections::BTreeMap;

pub const FEAT_ABI_VERSION: &str = "feat4";
pub const MAX_TOKENS: usize = 256;
pub const BUCKETS: [usize; 4] = [64, 128, 192, 256];

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verb {
    Stop = 0,
    Pass,
    EndTurn,
    AcceptOrPay,
    DeclineOrSkip,
    Play,
    PlayAlt1,
    PlayAlt2,
    HideOrSet,
    RevealOrFlip,
    Move,
    Attack,
    Block,
    EquipOrAttach,
    ChangeStance,
    Activate1,
    Activate2,
    Activate3,
    ResourceTap,
    ResourceRecycle,
    PaySacOrDiscard,
    SelectTarget,
    MulliganSwap,
    ChooseSet,
    ChooseOrder,
    ChooseAllocate,
    Mode1,
    Mode2,
    Mode3,
    Mode4,
    Reserved0,
    Reserved1,
}

impl Serialize for Verb {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u8(*self as u8)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum EntityRole {
    Unit,
    Spell,
    Gear,
    Legend,
    Champion,
    Battlefield,
    Container,
    TempOption,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum ZoneTopology {
    UnorderedSet,
    Ordered1D,
    Grid2D,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum OppDecklistVisibility {
    KnownToViewer,
    UnknownToViewer,
}

/// Sideband address. The enclosing match scopes the request sequence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
pub struct RequestEntityKey {
    pub viewer: u8,
    pub request: u64,
    pub index: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum TokenKind {
    GameState,
    Player,
    LegendChampion,
    Base,
    Battlefield,
    Hand,
    Chain,
    Temporary,
    Graveyard,
    History,
    Card,
    ChainItem,
    Event,
    ChoiceOption,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct WorldTokenHeader {
    pub kind: TokenKind,
    pub role: EntityRole,
    pub topology: ZoneTopology,
    pub local_position: usize,
    pub definition: Option<u32>,
}
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct GlobalStateVec {
    pub turn: u32,
    pub starting_seat_is_own: Option<bool>,
    pub is_my_turn: bool,
    pub has_priority: bool,
    pub phase_id: u8,
    pub window_type: u8,
    pub chain_len: usize,
    pub steps_in_turn: Option<u32>,
    pub showdown_site: Option<usize>,
    pub attacker_is_own: Option<bool>,
    pub focus_is_own: Option<bool>,
    pub shape: u8,
    pub min: u16,
    pub max: u16,
    pub budget: i32,
    pub min_each: i32,
    pub max_each: i32,
    pub allow_unused: bool,
    pub is_chain_window: bool,
}
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct PlayerHeaderVec {
    pub is_own: bool,
    pub score: u32,
    pub win_target: u32,
    pub distance_to_win: u32,
    pub is_match_point: bool,
    pub pending_hold_score: Option<u32>,
    pub total_resources: u32,
    pub available_resources: u32,
    pub hand_count: u16,
    pub hidden_hand_count: u16,
    pub deck_left: u16,
    pub graveyard_count: u16,
    pub concealed_count: usize,
    pub acted_this_turn: Option<bool>,
    /// Available on the next paid announcement, expires at end of turn.
    pub one_shot_discount: Option<u32>,
    pub one_shot_power_discount: Option<u32>,
    /// Largest repeatable reduction on a single route and destination, before floors.
    pub persistent_discount: Option<u32>,
    pub persistent_power_discount: Option<u32>,
    pub dialect: [i32; 15],
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
pub struct PublicDiscount {
    pub beneficiary_is_own: bool,
    pub destination: usize,
    pub route: u8,
    pub resource: u32,
    pub amount: u32,
    pub floor: u32,
    pub once_per_turn: bool,
    pub consumed: bool,
}
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct EntityTokenVec {
    pub curr_atk: i32,
    pub curr_hp: i32,
    pub remaining_hp: i32,
    pub damage_taken: i32,
    pub curr_cost: i32,
    pub chain_pos_from_top: usize,
    pub atk_delta: i32,
    pub cost_delta: i32,
    pub is_own: bool,
    pub is_resource_card: bool,
    pub is_exhausted: bool,
    pub summoning_sick: Option<bool>,
    pub can_act_now: bool,
    pub is_face_down_hidden: bool,
    pub is_on_chain: bool,
    pub is_scoring_or_win_trigger: bool,
    pub controller_is_own: Option<bool>,
    pub has_scored: [bool; 2],
    pub concealed_slots: [usize; 2],
    /// Standard and alternative play prices only, in (energy, power) order.
    pub quotes: Vec<(u32, u32)>,
    pub hide_quote: Option<(u32, u32)>,
    /// Relative ability verb and its price, independent of playing the card.
    pub activation_quotes: Vec<(Verb, (u32, u32))>,
    pub can_afford: Option<bool>,
    pub alternate_cost: bool,
    pub cost_modifiers: Vec<PublicDiscount>,
    pub is_prompt_source: bool,
    pub already_selected_order: Vec<usize>,
    pub incoming_chain_target_count: usize,
    pub zone_kind: Option<u8>,
    pub chain_kind: Option<u8>,
    pub is_reflexive: bool,
    pub selected_mode: Option<u16>,
    pub turns_on_board: Option<u32>,
    pub acted_count: Option<u32>,
    pub counters: i32,
    pub keywords: u64,
    pub option_parameters: Option<[u16; 3]>,
    pub produced_energy: Vec<u16>,
    pub stack_count: u32,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub enum HistoryCard {
    HiddenCard,
    Public(u32),
    None,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct HistoryEventVec {
    pub is_draw: bool,
    /// None denotes an automatic draw, outside the 32 action slots.
    pub verb: Option<Verb>,
    pub actor_is_own: bool,
    pub turns_ago: u32,
    pub steps_ago: u32,
    pub phase_id: u8,
    pub is_chain_response: bool,
    pub card: HistoryCard,
    pub cost_paid: u32,
    pub open_resources_after: u32,
    pub hand_size_after: u16,
    pub score_delta: i32,
    pub units_destroyed: u32,
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct WorldToken {
    pub header: WorldTokenHeader,
    pub entity: EntityTokenVec,
    pub event: Option<HistoryEventVec>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct OrderedTargetLink {
    pub source_chain_idx: usize,
    pub role_id: u8,
    pub ordinal: usize,
    pub target_idx: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Relation {
    InZone = 0,
    ControlledBy = 2,
    AdjacentNext = 4,
    Targets = 6,
    AttachedTo = 8,
    ScoresFor = 10,
    EffectSource = 12,
    HistTarget = 14,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct RelBitmaskMatrix {
    stride: usize,
    pub bits: Vec<u16>,
}
impl RelBitmaskMatrix {
    pub fn new(len: usize) -> Self {
        Self {
            stride: len,
            bits: vec![0; len * len],
        }
    }
    pub fn add(&mut self, from: usize, to: usize, rel: Relation) {
        self.bits[from * self.stride + to] |= 1 << (rel as u8);
        self.bits[to * self.stride + from] |= 2 << (rel as u8);
    }
    pub fn get(&self, from: usize, to: usize) -> u16 {
        self.bits[from * self.stride + to]
    }
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct UniversalWorldIr {
    pub abi: &'static str,
    pub viewer: u8,
    pub request: u64,
    pub global: GlobalStateVec,
    pub players: [PlayerHeaderVec; 2],
    pub tokens: Vec<WorldToken>,
    pub relations: RelBitmaskMatrix,
    pub ordered_targets: Vec<OrderedTargetLink>,
    pub decklist_visibility: OppDecklistVisibility,
    pub opp_pool: BTreeMap<u32, u16>,
    /// None is the legacy layout. Some(empty) is an enabled, exhausted pool.
    pub own_pool: Option<BTreeMap<u32, u16>>,
    /// Optional `feat4.1` additive dynamic synergy matrix `[N * N]` aligned 1:1 with `relations.bits`.
    pub syn_bitmask_u16: Option<Vec<u16>>,
    /// Optional `feat4.1` additive per-token synergy summary `[N, 5]`.
    pub syn_entity_scalars: Option<Vec<[f32; 5]>>,
    /// (own deck, slot, definition), independent of rolling history.
    pub known_deck_positions: Vec<(bool, u16, u32)>,
    /// Publicly revealed faces, without asserting that their old location still holds.
    pub revealed_faces: Vec<(bool, u32)>,
    pub untrimmed_len: usize,
}
impl UniversalWorldIr {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.abi != FEAT_ABI_VERSION {
            return Err("unexpected feature ABI");
        }
        if self.tokens.len() < 3
            || self.tokens[0].header.kind != TokenKind::GameState
            || self.tokens[1..3]
                .iter()
                .any(|t| t.header.kind != TokenKind::Player)
        {
            return Err("invalid world headers");
        }
        if self.relations.stride != self.tokens.len()
            || self.tokens.len().checked_mul(self.tokens.len()) != Some(self.relations.bits.len())
        {
            return Err("invalid relation dimensions");
        }
        if self.syn_bitmask_u16.is_some() != self.syn_entity_scalars.is_some() {
            return Err("mismatched feat4.1 synergy channels");
        }
        if let Some(ref syn) = self.syn_bitmask_u16
            && self.tokens.len().checked_mul(self.tokens.len()) != Some(syn.len())
        {
            return Err("invalid syn_bitmask_u16 dimensions");
        }
        if let Some(ref sc) = self.syn_entity_scalars
            && (sc.len() != self.tokens.len()
                || sc.iter().any(|row| row.iter().any(|v| !v.is_finite())))
        {
            return Err("invalid syn_entity_scalars dimensions or non-finite value");
        }
        if self.decklist_visibility == OppDecklistVisibility::UnknownToViewer
            && !self.opp_pool.is_empty()
        {
            return Err("closed list contains deck inventory");
        }
        if self.ordered_targets.iter().any(|l| {
            l.source_chain_idx >= self.tokens.len()
                || l.target_idx >= self.tokens.len()
                || self.relations.get(l.source_chain_idx, l.target_idx) & (1 << 6) == 0
        }) {
            return Err("invalid ordered target");
        }
        Ok(())
    }
    pub fn key(&self, index: usize) -> Option<RequestEntityKey> {
        (index < self.tokens.len()).then_some(RequestEntityKey {
            viewer: self.viewer,
            request: self.request,
            index,
        })
    }
    pub fn resolve(&self, key: RequestEntityKey) -> Option<usize> {
        (self.key(key.index) == Some(key)).then_some(key.index)
    }
    pub fn bucket_or_exact(&self) -> usize {
        BUCKETS
            .into_iter()
            .find(|&b| b >= self.tokens.len())
            .unwrap_or(self.tokens.len())
    }
    /// Context is replicated. Only the owner page contributes a pointer's logit.
    pub fn pages(&self) -> Vec<WorldPage> {
        let context: Vec<_> = self
            .tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| *i < 3 || t.entity.is_prompt_source)
            .map(|(i, _)| i)
            .collect();
        let rest: Vec<_> = (0..self.tokens.len())
            .filter(|i| context.binary_search(i).is_err())
            .collect();
        if rest.is_empty() {
            return vec![WorldPage {
                indices: context.clone(),
                owned: context,
            }];
        }
        if context.len() >= MAX_TOKENS {
            // The replicated context alone consumes the bucket. Use exact length.
            let all: Vec<_> = (0..self.tokens.len()).collect();
            return vec![WorldPage {
                indices: all.clone(),
                owned: all,
            }];
        }
        rest.chunks(MAX_TOKENS - context.len())
            .enumerate()
            .map(|(page, chunk)| {
                let mut indices = context.clone();
                indices.extend_from_slice(chunk);
                let owned = if page == 0 {
                    indices.clone()
                } else {
                    chunk.to_vec()
                };
                WorldPage { indices, owned }
            })
            .collect()
    }
}
pub struct WorldPage {
    pub indices: Vec<usize>,
    pub owned: Vec<usize>,
}

/// Merge disjoint page outputs in key order and normalize once over all legal pointers.
pub fn pointer_log_softmax(
    world: &UniversalWorldIr,
    legal: &[RequestEntityKey],
    pages: &[Vec<(RequestEntityKey, f64)>],
) -> Result<BTreeMap<RequestEntityKey, f64>, &'static str> {
    let expected: std::collections::BTreeSet<_> = legal.iter().copied().collect();
    if expected.is_empty() || expected.len() != legal.len() {
        return Err("empty or duplicate pointer domain");
    }
    let layout = world.pages();
    if layout.len() != pages.len() {
        return Err("incorrect page count");
    }
    let mut logits = BTreeMap::new();
    for (page, rows) in layout.iter().zip(pages) {
        for &(key, value) in rows {
            if !expected.contains(&key)
                || !value.is_finite()
                || world.resolve(key).is_none_or(|i| !page.owned.contains(&i))
                || logits.insert(key, value).is_some()
            {
                return Err("invalid pointer logit");
            }
        }
    }
    if logits.len() != expected.len() {
        return Err("missing pointer");
    }
    let max = logits.values().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_sum = logits.values().map(|&x| (x - max).exp()).sum::<f64>().ln();
    for value in logits.values_mut() {
        *value = (*value - max) - log_sum
    }
    Ok(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wire_verb_slots_and_bidirectional_edges() {
        use Verb::*;
        let verbs = [
            Stop,
            Pass,
            EndTurn,
            AcceptOrPay,
            DeclineOrSkip,
            Play,
            PlayAlt1,
            PlayAlt2,
            HideOrSet,
            RevealOrFlip,
            Move,
            Attack,
            Block,
            EquipOrAttach,
            ChangeStance,
            Activate1,
            Activate2,
            Activate3,
            ResourceTap,
            ResourceRecycle,
            PaySacOrDiscard,
            SelectTarget,
            MulliganSwap,
            ChooseSet,
            ChooseOrder,
            ChooseAllocate,
            Mode1,
            Mode2,
            Mode3,
            Mode4,
            Reserved0,
            Reserved1,
        ];
        for (slot, verb) in verbs.into_iter().enumerate() {
            assert_eq!(serde_json::to_string(&verb).unwrap(), slot.to_string());
        }
        use Relation::*;
        let mut matrix = RelBitmaskMatrix::new(2);
        for (n, r) in [
            InZone,
            ControlledBy,
            AdjacentNext,
            Targets,
            AttachedTo,
            ScoresFor,
            EffectSource,
            HistTarget,
        ]
        .into_iter()
        .enumerate()
        {
            matrix.add(0, 1, r);
            assert_eq!(matrix.get(0, 1) & (1 << (2 * n)), 1 << (2 * n));
            assert_eq!(matrix.get(1, 0) & (2 << (2 * n)), 2 << (2 * n));
        }
        assert_eq!(matrix.get(0, 1), 0x5555);
        assert_eq!(matrix.get(1, 0), 0xaaaa);
    }
}
