//! Lossless endgame snapshots, controlled legal deck-order mutations, and generic
//! board-complexity telemetry for forced-win puzzle generation and replay.
use super::*;
use crate::riftbound::{
    adapter::feat3::public_resource_summary,
    feat4::belief::{OpponentDeck, WorldAssignment, WorldPlan},
    pack_store::LoadedDeck,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tcg_core::{CardDefId, EntityId, SnapshotIdentity, random::shuffle};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    duel::{
        DeterminizationDeck, HiddenPlacement, PriorityPrompt, SessionPhase,
        checkpoint::observation_bytes,
    },
    setup::READY,
};

const SNAPSHOT_MAGIC: [u8; 8] = *b"TCGENDG\0";
const SNAPSHOT_VERSION: u16 = 1;
const CHECKSUM_BYTES: usize = 32;
const MAX_SNAPSHOT_BYTES: usize = 8 * 1024 * 1024;
const MAX_TRACE_ENTRIES: usize = 16_384;
const MAX_OVERLAY_ZONES: usize = 64;
const MAX_OVERLAY_CARDS: usize = 256;

/// Copy-on-write replay record retained on each live slot so any real or legally
/// mutated state can be serialized and losslessly restored into `EnvPool`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TraceEntry {
    Mulligan(Vec<u16>),
    Action(BridgeAction),
    Overlay {
        actor: u8,
        assignment: WorldAssignment,
        world_seed: u64,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct BoundaryProof {
    request_actor: u8,
    request_id: u32,
    turn: u32,
    scores: [u32; 2],
    world_sha256: [u8; 32],
    rng_le_bytes: [u8; 32],
    seat_obs_sha256: [[u8; 32]; 2],
    deck_orders_sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DecodedSnapshot {
    pack_sha256: [u8; 32],
    ir_abi_version: u16,
    dialect_abi_version: u16,
    payment_version: u8,
    suppress_basic_runes: bool,
    deck_ids: [String; 2],
    deck_hashes: [[u8; 32]; 2],
    fixed_first_seat: Option<u8>,
    seed: u64,
    trace: Vec<TraceEntry>,
    boundary: BoundaryProof,
}

/// Generic, card-agnostic complexity and state metrics for an active post-mulligan slot.
#[derive(Clone, Debug, Serialize)]
pub struct EndgameMetrics {
    pub slot_id: usize,
    pub actor: u8,
    pub turn: u32,
    pub request_id: u32,
    pub scores: [u32; 2],
    pub win_target: u32,
    pub points_to_win_actor: u32,
    pub points_to_win_opp: u32,
    pub min_points_to_win: u32,
    pub board_entities: u32,
    pub board_units: u32,
    pub board_gear: u32,
    pub concealed_count: u32,
    pub chain_len: u32,
    pub is_chain_window: bool,
    pub is_showdown: bool,
    pub occupied_battlefields: u32,
    pub contested_battlefields: u32,
    pub total_hand: u32,
    pub actor_hand: u32,
    pub opp_hand: u32,
    pub actor_available_resources: u32,
    pub opp_available_resources: u32,
    pub actor_total_resources: u32,
    pub opp_total_resources: u32,
    pub actor_deck_left: u32,
    pub opp_deck_left: u32,
    pub legal_action_count: u32,
    pub phase_tag: &'static str,
    pub deck_ids: [String; 2],
    pub public_board_fingerprint: String,
    pub exact_state_fingerprint: String,
    pub deck_orders_sha256: String,
    pub deck_actions_count: usize,
    pub battlefield_controllers: Vec<i8>,
}

/// Human-readable public (and optional privileged) board summary for puzzle inspection.
#[derive(Clone, Debug, Serialize)]
pub struct BattlefieldSummary {
    pub index: usize,
    pub card_id: Option<String>,
    pub controller: Option<u8>,
    pub units: [Vec<String>; 2],
    pub concealed: [u32; 2],
}

#[derive(Clone, Debug, Serialize)]
pub struct BoardSummary {
    pub turn: u32,
    pub actor: u8,
    pub scores: [u32; 2],
    pub win_target: u32,
    pub phase_tag: &'static str,
    pub deck_ids: [String; 2],
    pub chain_items: Vec<String>,
    pub battlefields: Vec<BattlefieldSummary>,
    pub bases: [Vec<String>; 2],
    pub hand_counts: [usize; 2],
    pub hands: [Vec<String>; 2],
    pub available_resources: [u32; 2],
    pub total_resources: [u32; 2],
    pub deck_left: [usize; 2],
    pub deck_top3: Option<[Vec<String>; 2]>,
}

fn pack_identity(pack: &LoadedPack) -> SnapshotIdentity {
    SnapshotIdentity {
        pack_sha256: pack.view.header.content_sha256,
        ir_abi_version: pack.view.header.ir_abi_version,
        dialect_abi_version: pack.view.header.dialect_abi_version,
    }
}

fn deck_fingerprint(deck: &LoadedDeck) -> [u8; 32] {
    let mut h = Sha256::new();
    for (tag, map) in [
        (b"main".as_slice(), &deck.main_counts),
        (b"runes".as_slice(), &deck.rune_counts),
        (b"fields".as_slice(), &deck.battlefield_counts),
    ] {
        h.update(tag);
        h.update((map.len() as u32).to_le_bytes());
        for (&def, &count) in map {
            h.update(def.0.to_le_bytes());
            h.update(count.to_le_bytes());
        }
    }
    h.finalize().into()
}

fn deck_orders_digest(session: &Session) -> Result<[u8; 32], String> {
    let duel = session.duel();
    let world = duel.world();
    let zones = duel.zones();
    let mut h = Sha256::new();
    for seat_idx in 0..2u8 {
        let seat = SeatId::new(seat_idx).ok_or("invalid seat")?;
        for role in [SeatZone::Deck, SeatZone::RuneDeck] {
            let zone = zones.owned(seat, role).ok_or("missing deck zone")?;
            let members = world.members(zone).ok_or("missing deck members")?;
            h.update([seat_idx, role as u8]);
            h.update((members.len() as u32).to_le_bytes());
            for &eid in members {
                let def = world.entity(eid).ok_or("missing deck card")?.definition.0;
                h.update(def.to_le_bytes());
            }
        }
    }
    Ok(h.finalize().into())
}

fn compute_boundary(
    session: &Session,
    request: SessionRequest,
    pack: &LoadedPack,
) -> Result<BoundaryProof, String> {
    let duel = session.duel();
    let world_bytes = duel
        .world()
        .snapshot(pack_identity(pack))
        .map_err(|e| e.to_string())?;
    let world_sha256: [u8; 32] = Sha256::digest(&world_bytes).into();
    let rng_le_bytes = duel.rng().to_le_bytes();
    let s0 = SeatId::new(0).unwrap();
    let s1 = SeatId::new(1).unwrap();
    let obs0 = observation_bytes(session, s0).map_err(|e| e.to_string())?;
    let obs1 = observation_bytes(session, s1).map_err(|e| e.to_string())?;
    let seat_obs_sha256 = [Sha256::digest(&obs0).into(), Sha256::digest(&obs1).into()];
    let scores = [
        duel.turn().scores().points(s0).unwrap_or(0),
        duel.turn().scores().points(s1).unwrap_or(0),
    ];
    let deck_orders_sha256 = deck_orders_digest(session)?;
    Ok(BoundaryProof {
        request_actor: request.actor.index(),
        request_id: request.request.get(),
        turn: duel.turn().turn(),
        scores,
        world_sha256,
        rng_le_bytes,
        seat_obs_sha256,
        deck_orders_sha256,
    })
}

fn phase_tag_for(session: &Session, request: SessionRequest) -> &'static str {
    let view = session.observe(request.actor);
    match request.phase {
        SessionPhase::Priority(PriorityPrompt::Choice { .. }) => {
            if session.duel().turn().priority().showdown().is_some() {
                "battle"
            } else if view.is_some_and(|v| !v.public_chain_items().is_empty()) {
                "chain"
            } else {
                "main"
            }
        }
        SessionPhase::Effect | SessionPhase::Move | SessionPhase::Combat => "choice",
        SessionPhase::TriggerOrder | SessionPhase::TriggerOptional => "trigger",
        SessionPhase::Priority(_) => "choice",
    }
}

fn visible_entities_in_zone(
    session: &Session,
    viewer: SeatId,
    zone: ZoneId,
) -> Result<BTreeSet<EntityId>, String> {
    let view = session
        .observe(viewer)
        .ok_or("missing viewer observation")?;
    let duel = session.duel();
    let mut visible = BTreeSet::new();
    for card in view.cards_in(zone).into_iter().flatten() {
        if let Some(obj) = duel.visible_choice_entity(viewer, card.handle) {
            visible.insert(obj.entity);
        }
    }
    Ok(visible)
}

fn det_deck(deck: &LoadedDeck) -> DeterminizationDeck<'_> {
    DeterminizationDeck {
        main: &deck.main_counts,
        runes: &deck.rune_counts,
        battlefields: &deck.battlefield_counts,
    }
}

#[derive(Default)]
struct BinWriter(Vec<u8>);

impl BinWriter {
    fn raw(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.raw(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.raw(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.raw(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.raw(&v.to_le_bytes());
    }
    fn str(&mut self, s: &str) -> Result<(), String> {
        let len = u32::try_from(s.len()).map_err(|_| "string length overflow")?;
        self.u32(len);
        self.raw(s.as_bytes());
        Ok(())
    }
    fn u16_slice(&mut self, xs: &[u16]) -> Result<(), String> {
        let len = u32::try_from(xs.len()).map_err(|_| "slice length overflow")?;
        self.u32(len);
        for &x in xs {
            self.u16(x);
        }
        Ok(())
    }
    fn finish_with_checksum(mut self) -> Vec<u8> {
        let digest = Sha256::digest(&self.0);
        self.raw(&digest);
        self.0
    }
}

struct BinReader<'a>(&'a [u8]);

impl<'a> BinReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| "truncated endgame snapshot".to_owned())?;
        self.0 = tail;
        Ok(head)
    }
    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take(N)?
            .try_into()
            .map_err(|_| "truncated fixed field".to_owned())
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.fixed::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.fixed()?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.fixed()?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.fixed()?))
    }
    fn str(&mut self) -> Result<String, String> {
        let len = self.u32()? as usize;
        if len > 4096 {
            return Err("snapshot string exceeds limit".into());
        }
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec()).map_err(|_| "invalid UTF-8 in snapshot".to_owned())
    }
    fn u16_vec(&mut self, max_len: usize) -> Result<Vec<u16>, String> {
        let len = self.u32()? as usize;
        if len > max_len || len * 2 > self.0.len() {
            return Err("snapshot u16 list exceeds limit".into());
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.u16()?);
        }
        Ok(out)
    }
}

fn encode_snapshot(snap: &DecodedSnapshot) -> Result<Vec<u8>, String> {
    let mut w = BinWriter::default();
    w.raw(&SNAPSHOT_MAGIC);
    w.u16(SNAPSHOT_VERSION);
    w.raw(&snap.pack_sha256);
    w.u16(snap.ir_abi_version);
    w.u16(snap.dialect_abi_version);
    w.u8(snap.payment_version);
    w.u8(u8::from(snap.suppress_basic_runes));
    for id in &snap.deck_ids {
        w.str(id)?;
    }
    for hash in &snap.deck_hashes {
        w.raw(hash);
    }
    w.u8(snap.fixed_first_seat.unwrap_or(u8::MAX));
    w.u64(snap.seed);
    if snap.trace.len() > MAX_TRACE_ENTRIES {
        return Err("snapshot trace exceeds limit".into());
    }
    w.u32(snap.trace.len() as u32);
    for entry in &snap.trace {
        match entry {
            TraceEntry::Mulligan(indices) => {
                w.u8(0);
                w.u16_slice(indices)?;
            }
            TraceEntry::Action(action) => {
                w.u8(1);
                match action {
                    BridgeAction::Option(idx) => {
                        w.u8(0);
                        w.u16(*idx);
                    }
                    BridgeAction::Amount(val) => {
                        w.u8(1);
                        w.u32(*val);
                    }
                    BridgeAction::Set(xs) => {
                        w.u8(2);
                        w.u16_slice(xs)?;
                    }
                    BridgeAction::Ordered(xs) => {
                        w.u8(3);
                        w.u16_slice(xs)?;
                    }
                    BridgeAction::Allocate(pairs) => {
                        w.u8(4);
                        w.u32(pairs.len() as u32);
                        for &(idx, amt) in pairs {
                            w.u16(idx);
                            w.i32(amt);
                        }
                    }
                }
            }
            TraceEntry::Overlay {
                actor,
                assignment,
                world_seed,
            } => {
                w.u8(2);
                w.u8(*actor);
                w.u64(*world_seed);
                if assignment.len() > MAX_OVERLAY_ZONES {
                    return Err("overlay zone count exceeds limit".into());
                }
                w.u32(assignment.len() as u32);
                for (&zone, cards) in assignment {
                    if cards.len() > MAX_OVERLAY_CARDS {
                        return Err("overlay zone cards exceed limit".into());
                    }
                    w.u8(zone);
                    w.u32(cards.len() as u32);
                    for &def in cards {
                        w.u32(def);
                    }
                }
            }
        }
    }
    let b = &snap.boundary;
    w.u8(b.request_actor);
    w.u32(b.request_id);
    w.u32(b.turn);
    w.u32(b.scores[0]);
    w.u32(b.scores[1]);
    w.raw(&b.world_sha256);
    w.raw(&b.rng_le_bytes);
    w.raw(&b.seat_obs_sha256[0]);
    w.raw(&b.seat_obs_sha256[1]);
    w.raw(&b.deck_orders_sha256);
    let bytes = w.finish_with_checksum();
    if bytes.len() > MAX_SNAPSHOT_BYTES {
        return Err("encoded endgame snapshot exceeds maximum size".into());
    }
    Ok(bytes)
}

fn decode_snapshot(bytes: &[u8]) -> Result<DecodedSnapshot, String> {
    if bytes.len() > MAX_SNAPSHOT_BYTES {
        return Err("endgame snapshot exceeds maximum size".into());
    }
    let payload_len = bytes
        .len()
        .checked_sub(CHECKSUM_BYTES)
        .ok_or_else(|| "truncated endgame snapshot checksum".to_owned())?;
    let (payload, checksum) = bytes.split_at(payload_len);
    if Sha256::digest(payload).as_slice() != checksum {
        return Err("endgame snapshot checksum mismatch".into());
    }
    let mut r = BinReader(payload);
    if r.fixed::<8>()? != SNAPSHOT_MAGIC {
        return Err("invalid endgame snapshot magic".into());
    }
    let version = r.u16()?;
    if version != SNAPSHOT_VERSION {
        return Err(format!("unsupported endgame snapshot version {version}"));
    }
    let pack_sha256 = r.fixed()?;
    let ir_abi_version = r.u16()?;
    let dialect_abi_version = r.u16()?;
    let payment_version = r.u8()?;
    let flags = r.u8()?;
    if flags & !1 != 0 {
        return Err("unknown endgame snapshot flags".into());
    }
    let suppress_basic_runes = (flags & 1) != 0;
    let deck_ids = [r.str()?, r.str()?];
    let deck_hashes = [r.fixed()?, r.fixed()?];
    let fixed_first_seat = match r.u8()? {
        s @ (0 | 1) => Some(s),
        u8::MAX => None,
        _ => return Err("invalid snapshot fixed_first_seat".into()),
    };
    let seed = r.u64()?;
    let trace_len = r.u32()? as usize;
    if trace_len > MAX_TRACE_ENTRIES {
        return Err("snapshot trace exceeds limit".into());
    }
    let mut trace = Vec::with_capacity(trace_len);
    for _ in 0..trace_len {
        let entry = match r.u8()? {
            0 => TraceEntry::Mulligan(r.u16_vec(64)?),
            1 => {
                let action = match r.u8()? {
                    0 => BridgeAction::Option(r.u16()?),
                    1 => BridgeAction::Amount(r.u32()?),
                    2 => BridgeAction::Set(r.u16_vec(128)?),
                    3 => BridgeAction::Ordered(r.u16_vec(128)?),
                    4 => {
                        let n = r.u32()? as usize;
                        if n > 128 || n * 6 > r.0.len() {
                            return Err("snapshot allocate length exceeds limit".into());
                        }
                        let mut pairs = Vec::with_capacity(n);
                        for _ in 0..n {
                            pairs.push((r.u16()?, r.i32()?));
                        }
                        BridgeAction::Allocate(pairs)
                    }
                    other => return Err(format!("invalid snapshot action tag {other}")),
                };
                TraceEntry::Action(action)
            }
            2 => {
                let actor = r.u8()?;
                if actor > 1 {
                    return Err("invalid overlay actor".into());
                }
                let world_seed = r.u64()?;
                let n_zones = r.u32()? as usize;
                if n_zones > MAX_OVERLAY_ZONES {
                    return Err("overlay zone count exceeds limit".into());
                }
                let mut assignment = BTreeMap::new();
                for _ in 0..n_zones {
                    let zone = r.u8()?;
                    let n_cards = r.u32()? as usize;
                    if n_cards > MAX_OVERLAY_CARDS || n_cards * 4 > r.0.len() {
                        return Err("overlay card list exceeds limit".into());
                    }
                    let mut cards = Vec::with_capacity(n_cards);
                    for _ in 0..n_cards {
                        cards.push(r.u32()?);
                    }
                    if assignment.insert(zone, cards).is_some() {
                        return Err("duplicate zone in snapshot overlay".into());
                    }
                }
                TraceEntry::Overlay {
                    actor,
                    assignment,
                    world_seed,
                }
            }
            other => return Err(format!("invalid snapshot trace entry tag {other}")),
        };
        trace.push(entry);
    }
    let boundary = BoundaryProof {
        request_actor: r.u8()?,
        request_id: r.u32()?,
        turn: r.u32()?,
        scores: [r.u32()?, r.u32()?],
        world_sha256: r.fixed()?,
        rng_le_bytes: r.fixed()?,
        seat_obs_sha256: [r.fixed()?, r.fixed()?],
        deck_orders_sha256: r.fixed()?,
    };
    if !r.0.is_empty() {
        return Err("trailing bytes in endgame snapshot".into());
    }
    Ok(DecodedSnapshot {
        pack_sha256,
        ir_abi_version,
        dialect_abi_version,
        payment_version,
        suppress_basic_runes,
        deck_ids,
        deck_hashes,
        fixed_first_seat,
        seed,
        trace,
        boundary,
    })
}

/// Default hidden-zone freedom thresholds for online endgame resampling.
#[allow(dead_code)]
pub const DEFAULT_MIN_OPP_UNKNOWN_HAND: usize = 2;
#[allow(dead_code)]
pub const DEFAULT_MIN_OPP_UNKNOWN_DECK: usize = 8;

/// Measured hidden-zone freedom degrees for a post-mulligan slot from the acting seat's view.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct HiddenFreedomStats {
    pub actor: u8,
    pub opp_unknown_hand: usize,
    pub opp_unknown_deck: usize,
    pub opp_unknown_concealed: usize,
    pub passes_gate: bool,
}

/// Configurable gate rejecting degenerate states where hidden-zone resampling collapses.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HiddenFreedomGate {
    pub min_opp_unknown_hand: usize,
    pub min_opp_unknown_deck: usize,
}

impl Default for HiddenFreedomGate {
    fn default() -> Self {
        Self {
            min_opp_unknown_hand: DEFAULT_MIN_OPP_UNKNOWN_HAND,
            min_opp_unknown_deck: DEFAULT_MIN_OPP_UNKNOWN_DECK,
        }
    }
}

#[allow(dead_code)]
impl HiddenFreedomGate {
    /// Returns `true` when opponent unknown hand or deck size meets the resampling threshold.
    pub fn accepts(&self, opp_unknown_hand: usize, opp_unknown_deck: usize) -> bool {
        opp_unknown_hand >= self.min_opp_unknown_hand
            || opp_unknown_deck >= self.min_opp_unknown_deck
    }
}

/// Cached in-memory prototype of a validated post-mulligan slot for O(1) online resets.
#[allow(dead_code)]
#[derive(Clone)]
pub struct PrototypeEntry {
    pub id: String,
    pub deck_ids: [String; 2],
    pub turn: u32,
    pub actor: u8,
    pub freedom: HiddenFreedomStats,
    slot: Slot,
}

/// In-memory bank of validated post-mulligan `Slot` prototypes (supporting both catalog decks
/// and ArenaBar `custom_decks`) enabling O(1) `Slot::clone` resets without Turn-0 replay.
#[allow(dead_code)]
#[derive(Clone, Default)]
pub struct EndgamePrototypeBank {
    gate: HiddenFreedomGate,
    prototypes: Vec<PrototypeEntry>,
    index_by_id: BTreeMap<String, usize>,
}

#[allow(dead_code)]
impl EndgamePrototypeBank {
    /// Create an empty bank with the default hidden-freedom gate (`opp_hand >= 2 || opp_deck >= 8`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty bank with a custom hidden-freedom gate.
    pub fn with_gate(gate: HiddenFreedomGate) -> Self {
        Self {
            gate,
            prototypes: Vec::new(),
            index_by_id: BTreeMap::new(),
        }
    }

    /// Return the configured hidden-zone freedom gate.
    pub fn gate(&self) -> HiddenFreedomGate {
        self.gate
    }

    /// Number of registered prototypes.
    pub fn len(&self) -> usize {
        self.prototypes.len()
    }

    /// Returns `true` if no prototypes are registered.
    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }

    /// Borrow prototype metadata by index.
    pub fn get(&self, proto_idx: usize) -> Option<&PrototypeEntry> {
        self.prototypes.get(proto_idx)
    }

    /// Look up a prototype index by its unique identifier.
    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.index_by_id.get(id).copied()
    }

    /// Measure opponent unknown hidden-zone freedom degrees on an active post-mulligan slot.
    pub fn measure_slot_hidden_freedom(
        pool: &EnvPool,
        slot_id: usize,
        gate: HiddenFreedomGate,
    ) -> Result<HiddenFreedomStats, String> {
        let slot = pool.slot(slot_id)?;
        let State::Main(session, req) = &slot.state else {
            return Err("hidden-freedom check requires an active post-mulligan slot".into());
        };
        let actor = req.actor;
        let other = SeatId::new(1 - actor.index()).ok_or("invalid opponent")?;
        let decks = [
            det_deck(EnvPool::slot_deck(&pool.catalog, slot, 0)),
            det_deck(EnvPool::slot_deck(&pool.catalog, slot, 1)),
        ];
        let layout = session
            .duel()
            .assignment_layout(actor, decks)
            .map_err(|e| e.to_string())?;
        let mut opp_unknown_hand = 0usize;
        let mut opp_unknown_deck = 0usize;
        let mut opp_unknown_concealed = 0usize;
        for oz in &layout.zones {
            if oz.seat == other {
                match oz.placement {
                    HiddenPlacement::Hand => opp_unknown_hand += oz.slots,
                    HiddenPlacement::Deck => opp_unknown_deck += oz.slots,
                    HiddenPlacement::Concealed => opp_unknown_concealed += oz.slots,
                    _ => {}
                }
            }
        }
        let passes_gate = gate.accepts(opp_unknown_hand, opp_unknown_deck);
        Ok(HiddenFreedomStats {
            actor: actor.index(),
            opp_unknown_hand,
            opp_unknown_deck,
            opp_unknown_concealed,
            passes_gate,
        })
    }

    /// Validate hidden-zone freedom and `WorldPlan` compatibility on `slot_id`, then cache an
    /// in-memory `Slot` clone under `id` for O(1) subsequent resets.
    pub fn register_prototype_from_slot(
        &mut self,
        pool: &EnvPool,
        slot_id: usize,
        id: impl Into<String>,
    ) -> Result<usize, String> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err("prototype id must be non-empty".into());
        }
        if self.index_by_id.contains_key(&id) {
            return Err(format!("duplicate prototype id '{id}'"));
        }
        let freedom = Self::measure_slot_hidden_freedom(pool, slot_id, self.gate)?;
        if !freedom.passes_gate {
            return Err(format!(
                "slot {slot_id} failed hidden-freedom gate: opp_unknown_hand={} (min {}), opp_unknown_deck={} (min {})",
                freedom.opp_unknown_hand,
                self.gate.min_opp_unknown_hand,
                freedom.opp_unknown_deck,
                self.gate.min_opp_unknown_deck
            ));
        }
        let slot = pool.slot(slot_id)?;
        let State::Main(session, req) = &slot.state else {
            return Err(
                "register_prototype_from_slot requires an active post-mulligan slot".into(),
            );
        };
        let actor = req.actor;
        let own = EnvPool::slot_deck(&pool.catalog, slot, usize::from(actor.index()));
        let opp = EnvPool::slot_deck(&pool.catalog, slot, 1 - usize::from(actor.index()));
        let opponent = match pool.visibility {
            OppDecklistVisibility::KnownToViewer => OpponentDeck::KnownToViewer(opp),
            OppDecklistVisibility::UnknownToViewer => OpponentDeck::UnknownToViewer(Some(opp)),
        };
        let _ = WorldPlan::new(
            session,
            *req,
            pool.pack,
            Some(slot.first),
            slot.history.for_viewer(actor),
            own,
            opponent,
        )?;
        let deck_ids = [
            EnvPool::slot_deck(&pool.catalog, slot, 0).deck_id.clone(),
            EnvPool::slot_deck(&pool.catalog, slot, 1).deck_id.clone(),
        ];
        let entry = PrototypeEntry {
            id: id.clone(),
            deck_ids,
            turn: session.duel().turn().turn(),
            actor: actor.index(),
            freedom,
            slot: slot.clone(),
        };
        let idx = self.prototypes.len();
        self.prototypes.push(entry);
        self.index_by_id.insert(id, idx);
        Ok(idx)
    }

    /// O(1) clone of a cached prototype into `dest_slot` without Turn-0 replay.
    pub fn clone_prototype_into_slot(
        &self,
        pool: &mut EnvPool,
        proto_idx: usize,
        dest_slot: usize,
    ) -> Result<(), String> {
        if dest_slot >= pool.slots.len() {
            return Err("destination slot out of range".into());
        }
        let entry = self
            .prototypes
            .get(proto_idx)
            .ok_or("prototype index out of range")?;
        let mut cloned = entry.slot.clone();
        cloned.suppress_basic_runes = pool.suppress_basic_runes;
        pool.slots[dest_slot] = Some(cloned);
        Ok(())
    }

    /// O(1) clone of a cached prototype into `dest_slot`, immediately followed by legal
    /// `WorldPlan` hidden-zone and deck-order resampling.
    pub fn clone_prototype_resampled(
        &self,
        pool: &mut EnvPool,
        proto_idx: usize,
        dest_slot: usize,
        sample_seed: u64,
        world_seed: u64,
    ) -> Result<(), String> {
        if dest_slot >= pool.slots.len() {
            return Err("destination slot out of range".into());
        }
        let entry = self
            .prototypes
            .get(proto_idx)
            .ok_or("prototype index out of range")?;
        let mut cloned = entry.slot.clone();
        let (actor, assignment) = {
            let State::Main(session, req) = &cloned.state else {
                return Err("prototype requires an active main request".into());
            };
            let actor = req.actor;
            let own = EnvPool::slot_deck(&pool.catalog, &cloned, usize::from(actor.index()));
            let opp = EnvPool::slot_deck(&pool.catalog, &cloned, 1 - usize::from(actor.index()));
            let opponent = match pool.visibility {
                OppDecklistVisibility::KnownToViewer => OpponentDeck::KnownToViewer(opp),
                OppDecklistVisibility::UnknownToViewer => OpponentDeck::UnknownToViewer(Some(opp)),
            };
            let plan = WorldPlan::new(
                session,
                *req,
                pool.pack,
                Some(cloned.first),
                cloned.history.for_viewer(actor),
                own,
                opponent,
            )?;
            let assignment = plan.sample(sample_seed)?;
            (actor.index(), assignment)
        };
        apply_overlay_to_slot(
            pool.pack,
            &pool.catalog,
            pool.visibility,
            &mut cloned,
            actor,
            &assignment,
            world_seed,
        )?;
        cloned.suppress_basic_runes = pool.suppress_basic_runes;
        pool.slots[dest_slot] = Some(cloned);
        Ok(())
    }
}

fn push_trace(slot: &mut Slot, entry: TraceEntry) {
    if let Some(trace) = slot.trace.as_mut() {
        Arc::make_mut(trace).push(entry);
    }
}

fn apply_overlay_to_slot(
    pack: &'static LoadedPack,
    catalog: &[LoadedDeck],
    visibility: OppDecklistVisibility,
    slot: &mut Slot,
    actor_idx: u8,
    assignment: &WorldAssignment,
    world_seed: u64,
) -> Result<(), String> {
    let (fork, actor, req_copy) = {
        let State::Main(session, req) = &slot.state else {
            return Err("overlay requires an active post-mulligan slot".into());
        };
        if req.actor.index() != actor_idx {
            return Err("overlay actor disagrees with active request actor".into());
        }
        let actor = req.actor;
        let own = EnvPool::slot_deck(catalog, slot, usize::from(actor.index()));
        let opp = EnvPool::slot_deck(catalog, slot, 1 - usize::from(actor.index()));
        let opponent = match visibility {
            OppDecklistVisibility::KnownToViewer => OpponentDeck::KnownToViewer(opp),
            OppDecklistVisibility::UnknownToViewer => OpponentDeck::UnknownToViewer(Some(opp)),
        };
        let plan = WorldPlan::new(
            session,
            *req,
            pack,
            Some(slot.first),
            slot.history.for_viewer(actor),
            own,
            opponent,
        )?;
        let fork = plan.submit(assignment, world_seed)?;
        (fork, actor, *req)
    };
    let history = slot.history.for_search(&fork, actor);
    slot.history = history;
    slot.state = State::Main(Box::new(fork), req_copy);
    slot.seed = world_seed;
    push_trace(
        slot,
        TraceEntry::Overlay {
            actor: actor_idx,
            assignment: assignment.clone(),
            world_seed,
        },
    );
    Ok(())
}

impl EnvPool {
    /// Save an active post-mulligan slot as a checksummed, versioned binary snapshot
    /// covering exact deck order, both hands, concealed cards, 20-step public history,
    /// and exact RNG state.
    pub fn save_snapshot(&self, slot_id: usize) -> Result<Vec<u8>, String> {
        let slot = self.slot(slot_id)?;
        let State::Main(session, req) = &slot.state else {
            return Err("save_snapshot requires an active post-mulligan slot".into());
        };
        if slot.custom_decks.is_some() {
            return Err(
                "cannot save catalog-indexed TCGENDG snapshot for a custom_decks/human-replay slot; register it in EndgamePrototypeBank instead"
                    .into(),
            );
        }
        let trace = slot
            .trace
            .as_ref()
            .ok_or("cannot snapshot synthetic, human-replay, or untracked slot (trace is None)")?;
        let d0 = Self::slot_deck(&self.catalog, slot, 0);
        let d1 = Self::slot_deck(&self.catalog, slot, 1);
        let id = pack_identity(self.pack);
        let boundary = compute_boundary(session, *req, self.pack)?;
        let snap = DecodedSnapshot {
            pack_sha256: id.pack_sha256,
            ir_abi_version: id.ir_abi_version,
            dialect_abi_version: id.dialect_abi_version,
            payment_version: self.rules.payment_version() as u8,
            suppress_basic_runes: slot.suppress_basic_runes,
            deck_ids: [d0.deck_id.clone(), d1.deck_id.clone()],
            deck_hashes: [deck_fingerprint(d0), deck_fingerprint(d1)],
            fixed_first_seat: slot.fixed_first.map(SeatId::index),
            seed: slot.opening_seed,
            trace: trace.as_ref().clone(),
            boundary,
        };
        encode_snapshot(&snap)
    }

    fn decode_and_replay_exact(&self, blob: &[u8]) -> Result<Slot, String> {
        let snap = decode_snapshot(blob)?;
        let expected_id = pack_identity(self.pack);
        if snap.pack_sha256 != expected_id.pack_sha256
            || snap.ir_abi_version != expected_id.ir_abi_version
            || snap.dialect_abi_version != expected_id.dialect_abi_version
        {
            return Err("endgame snapshot belongs to another rules pack or ABI".into());
        }
        if snap.payment_version != self.rules.payment_version() as u8 {
            return Err(format!(
                "endgame snapshot payment_version {} disagrees with pool payment_version {}",
                snap.payment_version,
                self.rules.payment_version() as u8
            ));
        }
        let mut deck_indices = [0usize; 2];
        for i in 0..2 {
            let idx = self
                .catalog
                .iter()
                .position(|d| d.deck_id == snap.deck_ids[i])
                .ok_or_else(|| {
                    format!(
                        "snapshot deck_id '{}' not found in pool catalog",
                        snap.deck_ids[i]
                    )
                })?;
            if deck_fingerprint(&self.catalog[idx]) != snap.deck_hashes[i] {
                return Err(format!(
                    "snapshot deck '{}' contents differ from pool catalog",
                    snap.deck_ids[i]
                ));
            }
            deck_indices[i] = idx;
        }
        let first = snap
            .fixed_first_seat
            .map(|s| SeatId::new(s).ok_or_else(|| "invalid fixed_first_seat".to_owned()))
            .transpose()?;
        let mut slot = Self::build_slot(
            self.pack,
            &self.catalog,
            &self.rules,
            deck_indices,
            snap.seed,
            first,
            [0, 0],
            self.use_deck_summary,
            snap.suppress_basic_runes,
            self.allow_banned,
        )?;
        for (idx, entry) in snap.trace.iter().enumerate() {
            match entry {
                TraceEntry::Mulligan(chosen) => {
                    let path = {
                        let codec = Self::decision_for(
                            self.pack,
                            &self.catalog,
                            self.visibility,
                            false,
                            &slot,
                        )
                        .map_err(|e| format!("replay step {idx} mulligan encode: {e}"))?;
                        codec
                            .encode(&BridgeAction::Set(chosen.clone()))
                            .ok_or_else(|| format!("replay step {idx}: illegal mulligan choice"))?
                    };
                    Self::advance_slot(self.pack, &self.catalog, self.visibility, &mut slot, &path)
                        .map_err(|e| format!("replay step {idx} mulligan advance: {e}"))?;
                }
                TraceEntry::Action(action) => {
                    let path = {
                        let State::Main(session, req) = &slot.state else {
                            return Err(format!(
                                "replay step {idx}: expected main state before action"
                            ));
                        };
                        let codec = encode_request(
                            session,
                            *req,
                            self.pack,
                            Some(slot.first),
                            Self::opponent_for_slot(
                                &self.catalog,
                                self.visibility,
                                &slot,
                                req.actor,
                            ),
                            slot.history.for_viewer(req.actor),
                        )
                        .map_err(|e| format!("replay step {idx} encode_request: {e}"))?;
                        codec.encode(action).ok_or_else(|| {
                            format!("replay step {idx}: illegal main action {action:?}")
                        })?
                    };
                    Self::advance_slot(self.pack, &self.catalog, self.visibility, &mut slot, &path)
                        .map_err(|e| format!("replay step {idx} advance: {e}"))?;
                }
                TraceEntry::Overlay {
                    actor,
                    assignment,
                    world_seed,
                } => {
                    apply_overlay_to_slot(
                        self.pack,
                        &self.catalog,
                        OppDecklistVisibility::KnownToViewer,
                        &mut slot,
                        *actor,
                        assignment,
                        *world_seed,
                    )
                    .map_err(|e| format!("replay step {idx} overlay: {e}"))?;
                }
            }
        }
        let State::Main(session, req) = &slot.state else {
            return Err("replayed snapshot did not land on an active main request".into());
        };
        let actual = compute_boundary(session, *req, self.pack)?;
        if actual != snap.boundary {
            return Err("replayed snapshot boundary proof diverged".into());
        }
        slot.suppress_basic_runes = self.suppress_basic_runes;
        Ok(slot)
    }

    /// Losslessly restore the exact physical world (including exact deck order,
    /// both hands, concealed cards, 20-step public history, and RNG) into `slot_id`.
    pub fn load_snapshot_exact(&mut self, slot_id: usize, blob: &[u8]) -> Result<(), String> {
        if slot_id >= self.slots.len() {
            return Err("slot out of range".into());
        }
        let slot = self.decode_and_replay_exact(blob)?;
        self.slots[slot_id] = Some(slot);
        Ok(())
    }

    /// Restore the exact public board and 20-step public history into `slot_id`,
    /// then legally resample hidden zones and deck orders via `WorldPlan`.
    pub fn load_snapshot_resampled(
        &mut self,
        slot_id: usize,
        blob: &[u8],
        sample_seed: u64,
        world_seed: u64,
    ) -> Result<(), String> {
        if slot_id >= self.slots.len() {
            return Err("slot out of range".into());
        }
        let mut slot = self.decode_and_replay_exact(blob)?;
        let (actor, assignment) = {
            let State::Main(session, req) = &slot.state else {
                return Err("snapshot requires an active main request".into());
            };
            let actor = req.actor;
            let own = Self::slot_deck(&self.catalog, &slot, usize::from(actor.index()));
            let opp = Self::slot_deck(&self.catalog, &slot, 1 - usize::from(actor.index()));
            let opponent = match self.visibility {
                OppDecklistVisibility::KnownToViewer => OpponentDeck::KnownToViewer(opp),
                OppDecklistVisibility::UnknownToViewer => OpponentDeck::UnknownToViewer(Some(opp)),
            };
            let plan = WorldPlan::new(
                session,
                *req,
                self.pack,
                Some(slot.first),
                slot.history.for_viewer(actor),
                own,
                opponent,
            )?;
            let assignment = plan.sample(sample_seed)?;
            (actor.index(), assignment)
        };
        apply_overlay_to_slot(
            self.pack,
            &self.catalog,
            self.visibility,
            &mut slot,
            actor,
            &assignment,
            world_seed,
        )?;
        self.slots[slot_id] = Some(slot);
        Ok(())
    }

    /// Way A mutation: legally resample unknown hidden zones and deck orders via `WorldPlan`.
    /// Returns `true` if the hidden/deck state actually changed.
    pub fn mutate_slot_worldplan(
        &mut self,
        source: usize,
        dest: usize,
        sample_seed: u64,
        world_seed: u64,
    ) -> Result<bool, String> {
        if !self.enable_privileged {
            return Err("mutate_slot_worldplan requires enable_privileged=True".into());
        }
        if dest >= self.slots.len() {
            return Err("destination slot out of range".into());
        }
        let mut dst = self.slot(source)?.clone();
        let before_world =
            Self::decision_for(self.pack, &self.catalog, self.visibility, false, &dst)?
                .into_world();
        let (before_digest, actor, assignment) = {
            let State::Main(session, req) = &dst.state else {
                return Err("mutation requires an active post-mulligan slot".into());
            };
            let before_digest = compute_boundary(session, *req, self.pack)?.world_sha256;
            let actor = req.actor;
            let own = Self::slot_deck(&self.catalog, &dst, usize::from(actor.index()));
            let opp = Self::slot_deck(&self.catalog, &dst, 1 - usize::from(actor.index()));
            let opponent = match self.visibility {
                OppDecklistVisibility::KnownToViewer => OpponentDeck::KnownToViewer(opp),
                OppDecklistVisibility::UnknownToViewer => OpponentDeck::UnknownToViewer(Some(opp)),
            };
            let plan = WorldPlan::new(
                session,
                *req,
                self.pack,
                Some(dst.first),
                dst.history.for_viewer(actor),
                own,
                opponent,
            )?;
            let assignment = plan.sample(sample_seed)?;
            (before_digest, actor.index(), assignment)
        };
        apply_overlay_to_slot(
            self.pack,
            &self.catalog,
            self.visibility,
            &mut dst,
            actor,
            &assignment,
            world_seed,
        )?;
        let after_world =
            Self::decision_for(self.pack, &self.catalog, self.visibility, false, &dst)?
                .into_world();
        if after_world != before_world {
            return Err("WorldPlan mutation changed public feat4 observation".into());
        }
        let State::Main(session, req) = &dst.state else {
            return Err("mutated slot lost main state".into());
        };
        let after_digest = compute_boundary(session, *req, self.pack)?.world_sha256;
        self.slots[dest] = Some(dst);
        Ok(after_digest != before_digest)
    }

    /// Way B mutation: deterministically permute ONLY the unrevealed portions of both players'
    /// main decks (and optionally rune decks) while preserving BOTH players' exact hands,
    /// concealed cards, known deck positions, and public feat4 observation bit-for-bit.
    /// Returns `true` if the deck order actually changed.
    pub fn mutate_slot_deck_order(
        &mut self,
        source: usize,
        dest: usize,
        permute_seed: u64,
        world_seed: u64,
        include_rune_decks: bool,
    ) -> Result<bool, String> {
        if !self.enable_privileged {
            return Err("mutate_slot_deck_order requires enable_privileged=True".into());
        }
        if dest >= self.slots.len() {
            return Err("destination slot out of range".into());
        }
        let mut dst = self.slot(source)?.clone();
        let before_world =
            Self::decision_for(self.pack, &self.catalog, self.visibility, false, &dst)?
                .into_world();
        let (before_decks, actor, assignment) = {
            let State::Main(session, req) = &dst.state else {
                return Err("deck mutation requires an active post-mulligan slot".into());
            };
            let before_decks = deck_orders_digest(session)?;
            let actor = req.actor;
            let other = SeatId::new(1 - actor.index()).ok_or("invalid opponent")?;
            let decks = [
                det_deck(Self::slot_deck(&self.catalog, &dst, 0)),
                det_deck(Self::slot_deck(&self.catalog, &dst, 1)),
            ];
            let duel = session.duel();
            let world = duel.world();
            let layout = duel
                .assignment_layout(actor, decks)
                .map_err(|e| e.to_string())?;
            let mut rng = Rng::from_seed(permute_seed);
            let mut assignment: WorldAssignment = BTreeMap::new();
            for oz in &layout.zones {
                let members = world.members(oz.zone).ok_or("missing layout zone")?;
                match oz.placement {
                    HiddenPlacement::Deck | HiddenPlacement::RuneDeck => {
                        let vis_actor = visible_entities_in_zone(session, actor, oz.zone)?;
                        let vis_other = visible_entities_in_zone(session, other, oz.zone)?;
                        let mut defs: Vec<u32> = members
                            .iter()
                            .map(|&id| {
                                world
                                    .entity(id)
                                    .map(|e| e.definition.0)
                                    .ok_or_else(|| "missing deck card".to_owned())
                            })
                            .collect::<Result<_, _>>()?;
                        let do_permute = oz.placement == HiddenPlacement::Deck
                            || (include_rune_decks && oz.placement == HiddenPlacement::RuneDeck);
                        if do_permute {
                            let free_indices: Vec<usize> = (0..members.len())
                                .filter(|&i| {
                                    !oz.fixed.contains_key(&i)
                                        && !vis_actor.contains(&members[i])
                                        && !vis_other.contains(&members[i])
                                })
                                .collect();
                            let orig_free: Vec<u32> =
                                free_indices.iter().map(|&i| defs[i]).collect();
                            let has_distinct = orig_free.len() >= 2
                                && orig_free.iter().any(|&x| x != orig_free[0]);
                            if has_distinct {
                                let mut shuffled = orig_free.clone();
                                for _ in 0..8 {
                                    shuffle(&mut shuffled, &mut rng).map_err(|e| e.to_string())?;
                                    if shuffled != orig_free {
                                        break;
                                    }
                                }
                                if shuffled == orig_free
                                    && let Some(j) = shuffled.iter().position(|&x| x != shuffled[0])
                                {
                                    shuffled.swap(0, j);
                                }
                                for (k, &slot_idx) in free_indices.iter().enumerate() {
                                    defs[slot_idx] = shuffled[k];
                                }
                            }
                        }
                        assignment.insert(oz.zone.0, defs);
                    }
                    HiddenPlacement::Hand
                    | HiddenPlacement::Concealed
                    | HiddenPlacement::Reserve => {
                        let vis_actor = visible_entities_in_zone(session, actor, oz.zone)?;
                        let mut hidden_defs = Vec::with_capacity(oz.slots);
                        for &id in members {
                            if !vis_actor.contains(&id) {
                                let def =
                                    world.entity(id).ok_or("missing hidden card")?.definition.0;
                                hidden_defs.push(def);
                            }
                        }
                        if hidden_defs.len() != oz.slots {
                            return Err(format!(
                                "hidden slot count mismatch in zone {}: {} != {}",
                                oz.zone.0,
                                hidden_defs.len(),
                                oz.slots
                            ));
                        }
                        assignment.insert(oz.zone.0, hidden_defs);
                    }
                }
            }
            (before_decks, actor.index(), assignment)
        };
        apply_overlay_to_slot(
            self.pack,
            &self.catalog,
            self.visibility,
            &mut dst,
            actor,
            &assignment,
            world_seed,
        )?;
        let after_world =
            Self::decision_for(self.pack, &self.catalog, self.visibility, false, &dst)?
                .into_world();
        if after_world != before_world {
            return Err("deck-order mutation changed public feat4 observation".into());
        }
        let State::Main(session, _) = &dst.state else {
            return Err("mutated slot lost main state".into());
        };
        let after_decks = deck_orders_digest(session)?;
        self.slots[dest] = Some(dst);
        Ok(after_decks != before_decks)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_endgame_metrics_for(
        pack: &'static LoadedPack,
        catalog: &[LoadedDeck],
        visibility: OppDecklistVisibility,
        fold_runes: bool,
        id: usize,
        slot: &Slot,
        compute_fingerprints: bool,
        compute_legal_count: bool,
    ) -> Result<EndgameMetrics, String> {
        let State::Main(session, req) = &slot.state else {
            let deck_ids = [
                Self::slot_deck(catalog, slot, 0).deck_id.clone(),
                Self::slot_deck(catalog, slot, 1).deck_id.clone(),
            ];
            let actor = match &slot.state {
                State::Mulligan(o, _) => match o.advance() {
                    OpeningProgress::Mulligan { actor, .. } => actor.index(),
                    _ => 0,
                },
                _ => return Err(format!("slot {id} is not active")),
            };
            return Ok(EndgameMetrics {
                slot_id: id,
                actor,
                turn: 0,
                request_id: 0,
                scores: [0, 0],
                win_target: 8,
                points_to_win_actor: 8,
                points_to_win_opp: 8,
                min_points_to_win: 8,
                board_entities: 0,
                board_units: 0,
                board_gear: 0,
                concealed_count: 0,
                chain_len: 0,
                is_chain_window: false,
                is_showdown: false,
                occupied_battlefields: 0,
                contested_battlefields: 0,
                total_hand: 0,
                actor_hand: 0,
                opp_hand: 0,
                actor_available_resources: 0,
                opp_available_resources: 0,
                actor_total_resources: 0,
                opp_total_resources: 0,
                actor_deck_left: 0,
                opp_deck_left: 0,
                legal_action_count: 0,
                phase_tag: "mulligan",
                deck_ids,
                public_board_fingerprint: String::new(),
                exact_state_fingerprint: String::new(),
                deck_orders_sha256: String::new(),
                deck_actions_count: 0,
                battlefield_controllers: Vec::new(),
            });
        };
        let actor = req.actor;
        let opp = SeatId::new(1 - actor.index()).ok_or("invalid opponent")?;
        let duel = session.duel();
        let world = duel.world();
        let zones = duel.zones();
        let view = session.observe(actor).ok_or("missing actor observation")?;
        let s0 = SeatId::new(0).unwrap();
        let s1 = SeatId::new(1).unwrap();
        let scores = [
            duel.turn().scores().points(s0).unwrap_or(0),
            duel.turn().scores().points(s1).unwrap_or(0),
        ];
        let win_target = duel.turn().scores().victory_target();
        let points_to_win_actor = win_target.saturating_sub(scores[usize::from(actor.index())]);
        let points_to_win_opp = win_target.saturating_sub(scores[usize::from(opp.index())]);
        let min_points_to_win = points_to_win_actor.min(points_to_win_opp);

        let mut board_units = 0u32;
        let mut board_gear = 0u32;
        let mut occupied_battlefields = 0u32;
        let mut contested_battlefields = 0u32;
        let mut pub_board_rows: Vec<(u8, u8, u32, u8, i32, i32)> = Vec::new();

        let count_zone = |z: ZoneId,
                          z_tag: u8,
                          units: &mut u32,
                          gear: &mut u32,
                          rows: &mut Vec<(u8, u8, u32, u8, i32, i32)>|
         -> [u32; 2] {
            let mut per_seat_units = [0u32; 2];
            for &eid in world.members(z).into_iter().flatten() {
                let Some(card) = world.entity(eid) else {
                    continue;
                };
                let meta = pack.quick_meta(card.definition);
                let eref = world.bind_entity(eid);
                let is_unit =
                    meta.is_unit || (meta.is_gear && eref.is_some_and(|e| duel.is_unit(e)));
                if is_unit {
                    *units += 1;
                    per_seat_units[usize::from(card.controller.index())] += 1;
                } else if meta.is_gear {
                    *gear += 1;
                } else {
                    continue;
                }
                let might = pack
                    .might_stat
                    .and_then(|st| eref.and_then(|e| duel.derived_stat(e, st)))
                    .unwrap_or(i32::from(meta.might));
                let dmg = pack
                    .damage_counter
                    .and_then(|k| eref.and_then(|e| duel.counter(e, k)))
                    .unwrap_or(0);
                rows.push((
                    z_tag,
                    card.controller.index(),
                    card.definition.0,
                    card.orientation,
                    might,
                    dmg,
                ));
            }
            per_seat_units
        };

        for (i, seat) in [s0, s1].into_iter().enumerate() {
            if let Some(base) = zones.owned(seat, SeatZone::Base) {
                count_zone(
                    base,
                    i as u8,
                    &mut board_units,
                    &mut board_gear,
                    &mut pub_board_rows,
                );
            }
        }
        let concealed_backs: Vec<_> = view.hidden_backs().collect();
        let concealed_count = concealed_backs.len() as u32;
        let bf_controls = duel.battlefield_control();
        let mut battlefield_controllers = Vec::with_capacity(bf_controls.len());
        let showdown_site = duel.turn().priority().showdown().map(|s| s.battlefield);
        for (bf_idx, ctrl) in bf_controls.iter().enumerate() {
            battlefield_controllers.push(ctrl.controller.map_or(-1, |s| s.index() as i8));
            let per_seat = count_zone(
                ctrl.site,
                (10 + bf_idx) as u8,
                &mut board_units,
                &mut board_gear,
                &mut pub_board_rows,
            );
            let bf_concealed = concealed_backs
                .iter()
                .filter(|b| b.site == ctrl.site)
                .count();
            if per_seat[0] + per_seat[1] > 0 || bf_concealed > 0 {
                occupied_battlefields += 1;
            }
            if (per_seat[0] > 0 && per_seat[1] > 0) || showdown_site == Some(ctrl.site) {
                contested_battlefields += 1;
            }
        }

        let chain_len = view.public_chain_items().len() as u32;
        let is_chain_window = chain_len > 0;
        let is_showdown = showdown_site.is_some();
        let board_entities = board_units + board_gear + concealed_count + chain_len;

        let hand_count = |seat| {
            zones
                .owned(seat, SeatZone::Hand)
                .and_then(|z| view.zone_total(z))
                .unwrap_or(0) as u32
        };
        let deck_left = |seat| {
            zones
                .owned(seat, SeatZone::Deck)
                .and_then(|z| view.zone_total(z))
                .unwrap_or(0) as u32
        };
        let actor_hand = hand_count(actor);
        let opp_hand = hand_count(opp);
        let total_hand = actor_hand + opp_hand;
        let actor_deck_left = deck_left(actor);
        let opp_deck_left = deck_left(opp);

        let actor_res = public_resource_summary(duel, pack, zones, &view, actor);
        let opp_res = public_resource_summary(duel, pack, zones, &view, opp);
        let actor_runes_total = zones
            .owned(actor, SeatZone::Runes)
            .and_then(|z| view.zone_total(z))
            .unwrap_or(0) as u32;
        let opp_runes_total = zones
            .owned(opp, SeatZone::Runes)
            .and_then(|z| view.zone_total(z))
            .unwrap_or(0) as u32;
        let actor_available_resources = actor_res.total_ready_runes + actor_res.energy;
        let opp_available_resources = opp_res.total_ready_runes + opp_res.energy;
        let actor_total_resources = actor_runes_total + actor_res.energy;
        let opp_total_resources = opp_runes_total + opp_res.energy;

        let legal_action_count = if compute_legal_count {
            let codec = Self::decision_for(pack, catalog, visibility, fold_runes, slot)?;
            let (paths, _) = codec.legal_sequences(256);
            paths.len() as u32
        } else {
            0
        };
        let phase_tag = phase_tag_for(session, *req);
        let deck_ids = [
            Self::slot_deck(catalog, slot, 0).deck_id.clone(),
            Self::slot_deck(catalog, slot, 1).deck_id.clone(),
        ];

        let (public_board_fingerprint, exact_state_fingerprint, deck_orders_sha256) =
            if compute_fingerprints {
                // Canonical public board fingerprint for deduplicating near-identical states.
                pub_board_rows.sort_unstable();
                let mut pub_hash = Sha256::new();
                for did in &deck_ids {
                    pub_hash.update((did.len() as u32).to_le_bytes());
                    pub_hash.update(did.as_bytes());
                }
                pub_hash.update(duel.turn().turn().to_le_bytes());
                pub_hash.update([actor.index(), u8::from(is_showdown)]);
                pub_hash.update(scores[0].to_le_bytes());
                pub_hash.update(scores[1].to_le_bytes());
                pub_hash.update(chain_len.to_le_bytes());
                pub_hash.update(concealed_count.to_le_bytes());
                pub_hash.update(actor_hand.to_le_bytes());
                pub_hash.update(opp_hand.to_le_bytes());
                pub_hash.update(actor_available_resources.to_le_bytes());
                pub_hash.update(opp_available_resources.to_le_bytes());
                for &c in &battlefield_controllers {
                    pub_hash.update([c as u8]);
                }
                for (z_tag, ctrl, def, ori, might, dmg) in &pub_board_rows {
                    pub_hash.update([*z_tag, *ctrl, *ori]);
                    pub_hash.update(def.to_le_bytes());
                    pub_hash.update(might.to_le_bytes());
                    pub_hash.update(dmg.to_le_bytes());
                }
                let pub_fp = hex_lower(&pub_hash.finalize());

                let boundary = compute_boundary(session, *req, pack)?;
                let mut exact_hash = Sha256::new();
                exact_hash.update(boundary.world_sha256);
                exact_hash.update(boundary.rng_le_bytes);
                let exact_fp = hex_lower(&exact_hash.finalize());
                let deck_fp = hex_lower(&boundary.deck_orders_sha256);
                (pub_fp, exact_fp, deck_fp)
            } else {
                (String::new(), String::new(), String::new())
            };

        Ok(EndgameMetrics {
            slot_id: id,
            actor: actor.index(),
            turn: duel.turn().turn(),
            request_id: req.request.get(),
            scores,
            win_target,
            points_to_win_actor,
            points_to_win_opp,
            min_points_to_win,
            board_entities,
            board_units,
            board_gear,
            concealed_count,
            chain_len,
            is_chain_window,
            is_showdown,
            occupied_battlefields,
            contested_battlefields,
            total_hand,
            actor_hand,
            opp_hand,
            actor_available_resources,
            opp_available_resources,
            actor_total_resources,
            opp_total_resources,
            actor_deck_left,
            opp_deck_left,
            legal_action_count,
            phase_tag,
            deck_ids,
            public_board_fingerprint,
            exact_state_fingerprint,
            deck_orders_sha256,
            deck_actions_count: duel.deck_actions().len(),
            battlefield_controllers,
        })
    }

    /// Ultra-fast O(1) per-slot scan of `(turn, actor, is_main)` with zero graph encoding or hashing.
    pub fn slot_turns_and_actors(&self, slots: &[usize]) -> Result<Vec<(u32, u8, bool)>, String> {
        let mut out = Vec::with_capacity(slots.len());
        for &id in slots {
            let slot = self.slot(id)?;
            match &slot.state {
                State::Main(session, req) => {
                    out.push((session.duel().turn().turn(), req.actor.index(), true));
                }
                State::Mulligan(o, _) => {
                    let actor = match o.advance() {
                        OpeningProgress::Mulligan { actor, .. } => actor.index(),
                        _ => 0,
                    };
                    out.push((0, actor, false));
                }
                _ => return Err(format!("slot {id} is not active")),
            }
        }
        Ok(out)
    }

    /// Parallel generic board-complexity metrics for a caller-selected subset of active slots.
    pub fn endgame_metrics_for_slots(
        &mut self,
        slots: &[usize],
    ) -> Result<Vec<EndgameMetrics>, String> {
        self.endgame_metrics_for_slots_with_options(slots, true, true)
    }

    /// Parallel generic board-complexity metrics with opt-out toggles for expensive fingerprints / legal counts.
    pub fn endgame_metrics_for_slots_with_options(
        &mut self,
        slots: &[usize],
        compute_fingerprints: bool,
        compute_legal_count: bool,
    ) -> Result<Vec<EndgameMetrics>, String> {
        let mut order_pos = BTreeMap::new();
        for (pos, &id) in slots.iter().enumerate() {
            if order_pos.insert(id, pos).is_some() {
                return Err("duplicate slot in endgame_metrics_for_slots".into());
            }
            if self.slot_winner_code(id)? != -1 {
                return Err(format!("slot {id} is not active"));
            }
        }
        let pack = self.pack;
        let catalog = &self.catalog;
        let visibility = self.visibility;
        let fold_runes = self.fold_equivalent_runes;
        let mut work: Vec<(usize, usize, &mut Slot)> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(id, opt)| {
                order_pos
                    .get(&id)
                    .map(|&pos| (pos, id, opt.as_mut().expect("validated slot")))
            })
            .collect();
        let run =
            |item: &mut (usize, usize, &mut Slot)| -> Result<(usize, EndgameMetrics), String> {
                let (pos, id, ref slot) = *item;
                Ok((
                    pos,
                    Self::compute_endgame_metrics_for(
                        pack,
                        catalog,
                        visibility,
                        fold_runes,
                        id,
                        slot,
                        compute_fingerprints,
                        compute_legal_count,
                    )?,
                ))
            };
        let mut keyed: Vec<(usize, EndgameMetrics)> = if work.len() >= 8 {
            work.par_iter_mut()
                .map(run)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            work.iter_mut().map(run).collect::<Result<Vec<_>, _>>()?
        };
        keyed.sort_unstable_by_key(|(pos, _)| *pos);
        Ok(keyed.into_iter().map(|(_, m)| m).collect())
    }

    /// Render a generic JSON summary of an active slot's board, hands, resources, and chain.
    pub fn slot_board_summary(&self, slot_id: usize) -> Result<String, String> {
        let slot = self.slot(slot_id)?;
        let State::Main(session, req) = &slot.state else {
            return Err("slot_board_summary requires an active post-mulligan slot".into());
        };
        let duel = session.duel();
        let world = duel.world();
        let zones = duel.zones();
        let s0 = SeatId::new(0).unwrap();
        let s1 = SeatId::new(1).unwrap();
        let view = session.observe(req.actor).ok_or("missing observation")?;
        let card_name = |def: CardDefId| -> String {
            self.pack
                .card_ids
                .get(def.0 as usize)
                .cloned()
                .unwrap_or_else(|| format!("def#{}", def.0))
        };
        let format_permanent = |eid: EntityId| -> Option<String> {
            let card = world.entity(eid)?;
            let meta = self.pack.quick_meta(card.definition);
            let eref = world.bind_entity(eid);
            let is_unit = meta.is_unit || (meta.is_gear && eref.is_some_and(|e| duel.is_unit(e)));
            if !is_unit && !meta.is_gear {
                return None;
            }
            let name = card_name(card.definition);
            let exhausted = if card.orientation != READY { "E" } else { "R" };
            if is_unit {
                let might = self
                    .pack
                    .might_stat
                    .and_then(|st| eref.and_then(|e| duel.derived_stat(e, st)))
                    .unwrap_or(i32::from(meta.might));
                let dmg = self
                    .pack
                    .damage_counter
                    .and_then(|k| eref.and_then(|e| duel.counter(e, k)))
                    .unwrap_or(0);
                if dmg > 0 {
                    Some(format!("{name}({might}M,{dmg}D,{exhausted})"))
                } else {
                    Some(format!("{name}({might}M,{exhausted})"))
                }
            } else {
                Some(format!("{name}[gear,{exhausted}]"))
            }
        };

        let mut bases = [Vec::new(), Vec::new()];
        for (i, seat) in [s0, s1].into_iter().enumerate() {
            if let Some(base) = zones.owned(seat, SeatZone::Base) {
                for &eid in world.members(base).into_iter().flatten() {
                    if let Some(desc) = format_permanent(eid) {
                        bases[i].push(desc);
                    }
                }
            }
        }
        let backs: Vec<_> = view.hidden_backs().collect();
        let mut battlefields = Vec::new();
        for (bf_idx, ctrl) in duel.battlefield_control().iter().enumerate() {
            let bf_card = duel
                .battlefield_sources()
                .find(|s| s.site == ctrl.site)
                .map(|s| card_name(s.definition));
            let mut units = [Vec::new(), Vec::new()];
            for &eid in world.members(ctrl.site).into_iter().flatten() {
                let Some(card) = world.entity(eid) else {
                    continue;
                };
                if let Some(desc) = format_permanent(eid) {
                    units[usize::from(card.controller.index())].push(desc);
                }
            }
            let mut concealed = [0u32; 2];
            for b in backs.iter().filter(|b| b.site == ctrl.site) {
                concealed[usize::from(b.actor.index())] += 1;
            }
            battlefields.push(BattlefieldSummary {
                index: bf_idx,
                card_id: bf_card,
                controller: ctrl.controller.map(SeatId::index),
                units,
                concealed,
            });
        }
        let chain_items: Vec<String> = view
            .public_chain_items()
            .iter()
            .map(|item| {
                let label = item
                    .declared_card_def
                    .map(&card_name)
                    .unwrap_or_else(|| format!("{:?}", item.kind));
                format!("P{}:{label}", item.controller.index())
            })
            .collect();

        let mut hand_counts = [0usize; 2];
        let mut hands = [Vec::new(), Vec::new()];
        let mut available_resources = [0u32; 2];
        let mut total_resources = [0u32; 2];
        let mut deck_left = [0usize; 2];
        for (i, seat) in [s0, s1].into_iter().enumerate() {
            let hz = zones.owned(seat, SeatZone::Hand).ok_or("missing hand")?;
            let h_members = world.members(hz).unwrap_or_default();
            hand_counts[i] = h_members.len();
            if self.enable_privileged || seat == req.actor {
                hands[i] = h_members
                    .iter()
                    .filter_map(|&eid| world.entity(eid).map(|c| card_name(c.definition)))
                    .collect();
            }
            let res = public_resource_summary(duel, self.pack, zones, &view, seat);
            let runes_total = zones
                .owned(seat, SeatZone::Runes)
                .and_then(|z| view.zone_total(z))
                .unwrap_or(0) as u32;
            available_resources[i] = res.total_ready_runes + res.energy;
            total_resources[i] = runes_total + res.energy;
            deck_left[i] = zones
                .owned(seat, SeatZone::Deck)
                .and_then(|z| world.members(z))
                .map_or(0, <[EntityId]>::len);
        }
        let deck_top3 = if self.enable_privileged {
            let top = |seat: SeatId| -> Vec<String> {
                zones
                    .owned(seat, SeatZone::Deck)
                    .and_then(|z| world.members(z))
                    .into_iter()
                    .flatten()
                    .take(3)
                    .filter_map(|&eid| world.entity(eid).map(|c| card_name(c.definition)))
                    .collect()
            };
            Some([top(s0), top(s1)])
        } else {
            None
        };

        let summary = BoardSummary {
            turn: duel.turn().turn(),
            actor: req.actor.index(),
            scores: [
                duel.turn().scores().points(s0).unwrap_or(0),
                duel.turn().scores().points(s1).unwrap_or(0),
            ],
            win_target: duel.turn().scores().victory_target(),
            phase_tag: phase_tag_for(session, *req),
            deck_ids: [
                Self::slot_deck(&self.catalog, slot, 0).deck_id.clone(),
                Self::slot_deck(&self.catalog, slot, 1).deck_id.clone(),
            ],
            chain_items,
            battlefields,
            bases,
            hand_counts,
            hands,
            available_resources,
            total_resources,
            deck_left,
            deck_top3,
        };
        serde_json::to_string(&summary).map_err(|e| e.to_string())
    }

    pub(super) fn record_slot_trace(slot: &mut Slot, entry: TraceEntry) {
        push_trace(slot, entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::features::mcts::V4SearchBudget;
    use crate::riftbound::feat4::mcts::{self, SearchInput, Worlds};
    use std::time::Duration;

    fn sample_snapshot() -> DecodedSnapshot {
        let mut assignment = BTreeMap::new();
        assignment.insert(3, vec![10, 20, 30]);
        DecodedSnapshot {
            pack_sha256: [7; 32],
            ir_abi_version: 4,
            dialect_abi_version: 2,
            payment_version: 2,
            suppress_basic_runes: true,
            deck_ids: ["deck-a".into(), "deck-b".into()],
            deck_hashes: [[1; 32], [2; 32]],
            fixed_first_seat: Some(1),
            seed: 987_654_321,
            trace: vec![
                TraceEntry::Mulligan(vec![0, 2]),
                TraceEntry::Mulligan(vec![]),
                TraceEntry::Action(BridgeAction::Option(3)),
                TraceEntry::Action(BridgeAction::Amount(5)),
                TraceEntry::Action(BridgeAction::Set(vec![1, 4])),
                TraceEntry::Action(BridgeAction::Ordered(vec![2, 0])),
                TraceEntry::Action(BridgeAction::Allocate(vec![(0, 2), (1, 3)])),
                TraceEntry::Overlay {
                    actor: 0,
                    assignment,
                    world_seed: 42,
                },
            ],
            boundary: BoundaryProof {
                request_actor: 0,
                request_id: 19,
                turn: 5,
                scores: [6, 5],
                world_sha256: [3; 32],
                rng_le_bytes: [4; 32],
                seat_obs_sha256: [[5; 32], [6; 32]],
                deck_orders_sha256: [8; 32],
            },
        }
    }

    #[test]
    fn snapshot_codec_roundtrips_and_rejects_corruption() {
        let snap = sample_snapshot();
        let bytes = encode_snapshot(&snap).unwrap();
        assert_eq!(decode_snapshot(&bytes).unwrap(), snap);

        let mut flipped = bytes.clone();
        flipped[12] ^= 0x55;
        assert!(
            decode_snapshot(&flipped)
                .unwrap_err()
                .contains("checksum mismatch")
        );

        assert!(
            decode_snapshot(&bytes[..bytes.len() - 1])
                .unwrap_err()
                .contains("checksum")
        );

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode_snapshot(&trailing).unwrap_err().contains("checksum"));
    }

    fn advance_n_tactical(pool: &mut EnvPool, slot: usize, steps: usize) {
        for _ in 0..steps {
            if pool.winner(slot).unwrap().is_some() {
                break;
            }
            let replies = pool.tactical_actions(0.2, 0.0, false).unwrap();
            let Some((_, wire)) = replies.into_iter().find(|(s, _)| *s == slot) else {
                break;
            };
            let path = from_wire(&wire).unwrap();
            pool.step(&[(slot, path)]).unwrap();
        }
    }

    fn deck_faces(pool: &EnvPool, slot: usize, seat: u8, role: SeatZone) -> Vec<u32> {
        let root = pool.root(slot).unwrap();
        let z = root
            .session
            .duel()
            .zones()
            .owned(SeatId::new(seat).unwrap(), role)
            .unwrap();
        let w = root.session.duel().world();
        w.members(z)
            .unwrap()
            .iter()
            .map(|&eid| w.entity(eid).unwrap().definition.0)
            .collect()
    }

    fn multiset(xs: &[u32]) -> BTreeMap<u32, usize> {
        let mut m = BTreeMap::new();
        for &x in xs {
            *m.entry(x).or_default() += 1;
        }
        m
    }

    #[test]
    #[ignore = "requires signed V136 card data"]
    fn endgame_snapshot_exact_and_resampled_and_deck_mutation_invariants() {
        let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().expect("V136 required");
        let mut pool = EnvPool::new_with_payment(
            &pack,
            &decks,
            4,
            OppDecklistVisibility::KnownToViewer,
            PaymentVersion::Auto,
        )
        .unwrap()
        .with_privileged(true)
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true);

        pool.reset(&[(0, 1, 7777), (0, 1, 7777), (0, 1, 7777), (0, 1, 7777)])
            .unwrap();
        advance_n_tactical(&mut pool, 0, 28);
        assert!(pool.winner(0).unwrap().is_none());

        // 1. Exact snapshot save -> restore bit-exact equality & continuation determinism.
        let blob = pool.save_snapshot(0).unwrap();
        let orig_world = pool.decision(0).unwrap().into_world();
        let orig_metrics = pool.endgame_metrics_for_slots(&[0]).unwrap().remove(0);

        let mut closed_pool = EnvPool::new_with_payment(
            &pack,
            &decks,
            2,
            OppDecklistVisibility::UnknownToViewer,
            PaymentVersion::Auto,
        )
        .unwrap()
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true);
        closed_pool.load_snapshot_exact(0, &blob).unwrap();
        let closed_metrics = closed_pool
            .endgame_metrics_for_slots(&[0])
            .unwrap()
            .remove(0);
        assert_eq!(
            closed_metrics.exact_state_fingerprint,
            orig_metrics.exact_state_fingerprint
        );
        assert_eq!(
            closed_metrics.deck_orders_sha256,
            orig_metrics.deck_orders_sha256
        );

        pool.load_snapshot_exact(1, &blob).unwrap();
        assert_eq!(pool.decision(1).unwrap().into_world(), orig_world);
        assert_eq!(
            pool.endgame_metrics_for_slots(&[1]).unwrap()[0].exact_state_fingerprint,
            orig_metrics.exact_state_fingerprint
        );

        // 2. Way B deck-order-only mutation preserves public IR, hands, concealed, and deck multisets,
        //    while changing exact deck order.
        let hand0_before = deck_faces(&pool, 0, 0, SeatZone::Hand);
        let hand1_before = deck_faces(&pool, 0, 1, SeatZone::Hand);
        let deck0_before = deck_faces(&pool, 0, 0, SeatZone::Deck);
        let deck1_before = deck_faces(&pool, 0, 1, SeatZone::Deck);

        let changed = pool
            .mutate_slot_deck_order(0, 2, 12345, 54321, false)
            .unwrap();
        assert!(changed);
        assert_eq!(pool.decision(2).unwrap().into_world(), orig_world);
        assert_eq!(deck_faces(&pool, 2, 0, SeatZone::Hand), hand0_before);
        assert_eq!(deck_faces(&pool, 2, 1, SeatZone::Hand), hand1_before);
        assert_eq!(
            multiset(&deck_faces(&pool, 2, 0, SeatZone::Deck)),
            multiset(&deck0_before)
        );
        assert_eq!(
            multiset(&deck_faces(&pool, 2, 1, SeatZone::Deck)),
            multiset(&deck1_before)
        );
        assert!(
            deck_faces(&pool, 2, 0, SeatZone::Deck) != deck0_before
                || deck_faces(&pool, 2, 1, SeatZone::Deck) != deck1_before
        );

        // Mutated slot can ALSO be saved & losslessly restored!
        let mut_blob = pool.save_snapshot(2).unwrap();
        let mut_metrics = pool.endgame_metrics_for_slots(&[2]).unwrap().remove(0);
        pool.load_snapshot_exact(3, &mut_blob).unwrap();
        assert_eq!(
            pool.endgame_metrics_for_slots(&[3]).unwrap()[0].exact_state_fingerprint,
            mut_metrics.exact_state_fingerprint
        );
        assert_eq!(
            pool.endgame_metrics_for_slots(&[3]).unwrap()[0].deck_orders_sha256,
            mut_metrics.deck_orders_sha256
        );

        // 3. load_snapshot_resampled preserves public IR on closed pool while changing hidden state.
        let closed_world_exact = closed_pool.decision(0).unwrap().into_world();
        closed_pool
            .load_snapshot_resampled(1, &blob, 8888, 9999)
            .unwrap();
        assert_eq!(
            closed_pool.decision(1).unwrap().into_world(),
            closed_world_exact
        );
        assert_ne!(
            closed_pool.endgame_metrics_for_slots(&[1]).unwrap()[0].deck_orders_sha256,
            closed_metrics.deck_orders_sha256
        );

        // 4. Way A WorldPlan mutation preserves public IR and can be saved/restored losslessly.
        let wp_changed = pool.mutate_slot_worldplan(0, 3, 24680, 13579).unwrap();
        assert!(wp_changed);
        assert_eq!(pool.decision(3).unwrap().into_world(), orig_world);
        let wp_blob = pool.save_snapshot(3).unwrap();
        let wp_metrics = pool.endgame_metrics_for_slots(&[3]).unwrap().remove(0);
        pool.load_snapshot_exact(1, &wp_blob).unwrap();
        assert_eq!(
            pool.endgame_metrics_for_slots(&[1]).unwrap()[0].exact_state_fingerprint,
            wp_metrics.exact_state_fingerprint
        );

        // 5. Privacy/isolation checks on non-privileged closed pool.
        assert!(closed_pool.root_exact(0).is_err());
        assert!(
            closed_pool
                .mutate_slot_deck_order(0, 1, 1, 2, false)
                .is_err()
        );
        assert!(closed_pool.mutate_slot_worldplan(0, 1, 1, 2).is_err());

        // 6. Exact-world MCTS search runs directly on slot 2 without resampling its mutated deck.
        let (root, seat_decks) = pool.root_exact(2).unwrap();
        let search = mcts::start_exact(
            root,
            seat_decks,
            SearchInput {
                worlds: Worlds::ExactCurrent,
                weights: None,
                hypotheses: None,
                seed: 7,
                budget: V4SearchBudget {
                    sims_per_world: 4,
                    ..Default::default()
                },
                elapsed: Duration::ZERO,
                synergy: None,
            },
        )
        .unwrap();
        assert_eq!(search.leaves().len(), 1);

        // 7. Multi-step exact continuation determinism: restored slot matches original step-for-step.
        pool.load_snapshot_exact(1, &mut_blob).unwrap();
        for _ in 0..12 {
            if pool.winner(2).unwrap().is_some() {
                break;
            }
            let replies = pool.tactical_actions(0.0, 0.0, false).unwrap();
            let p2 = replies
                .iter()
                .find(|(s, _)| *s == 2)
                .map(|(_, w)| from_wire(w).unwrap())
                .unwrap();
            let p1 = replies
                .iter()
                .find(|(s, _)| *s == 1)
                .map(|(_, w)| from_wire(w).unwrap())
                .unwrap();
            assert_eq!(p1, p2);
            pool.step(&[(1, p1), (2, p2)]).unwrap();
            assert_eq!(pool.winner(1).unwrap(), pool.winner(2).unwrap());
            if pool.winner(2).unwrap().is_none() {
                let m = pool.endgame_metrics_for_slots(&[1, 2]).unwrap();
                assert_eq!(m[0].exact_state_fingerprint, m[1].exact_state_fingerprint);
            }
        }
    }

    #[test]
    fn hidden_freedom_gate_boundary_checks() {
        let gate = HiddenFreedomGate::default();
        assert_eq!(gate.min_opp_unknown_hand, 2);
        assert_eq!(gate.min_opp_unknown_deck, 8);
        assert!(gate.accepts(2, 0));
        assert!(gate.accepts(1, 8));
        assert!(gate.accepts(0, 8));
        assert!(gate.accepts(2, 8));
        assert!(!gate.accepts(1, 7));
        assert!(!gate.accepts(0, 0));

        let strict = HiddenFreedomGate {
            min_opp_unknown_hand: 3,
            min_opp_unknown_deck: 12,
        };
        assert!(!strict.accepts(2, 11));
        assert!(strict.accepts(3, 0));
        assert!(strict.accepts(0, 12));
    }

    #[test]
    fn prototype_bank_empty_defaults() {
        let bank = EndgamePrototypeBank::new();
        assert!(bank.is_empty());
        assert_eq!(bank.len(), 0);
        assert_eq!(bank.gate(), HiddenFreedomGate::default());
        assert!(bank.get(0).is_none());
        assert!(bank.index_of("missing").is_none());
    }

    #[test]
    #[ignore = "requires signed V136 card data"]
    fn prototype_bank_custom_decks_o1_clone_and_resampled_invariants() {
        let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().expect("V136 required");
        let mut pool = EnvPool::new_with_payment(
            &pack,
            &decks,
            4,
            OppDecklistVisibility::KnownToViewer,
            PaymentVersion::Auto,
        )
        .unwrap()
        .with_privileged(true)
        .with_fold_equivalent_runes(true)
        .with_skip_forced(true);

        // Use two non-zero catalog decks so a bug reading catalog[0] is immediately exposed.
        let d0_idx = usize::from(pool.catalog.len() > 1);
        let d1_idx = if pool.catalog.len() > 2 { 2 } else { d0_idx };
        pool.reset(&[
            (d0_idx, d1_idx, 20261225),
            (0, 0, 1),
            (0, 0, 2),
            (0, 0, 3),
        ])
        .unwrap();
        advance_n_tactical(&mut pool, 0, 22);
        assert!(pool.winner(0).unwrap().is_none());

        // Attach custom_decks and clear trace/decks just like load_human_replay_game does.
        let mut custom0 = pool.catalog[d0_idx].clone();
        let mut custom1 = pool.catalog[d1_idx].clone();
        custom0.deck_id = "human_custom_seat0".into();
        custom1.deck_id = "human_custom_seat1".into();
        {
            let slot = pool.slots[0].as_mut().unwrap();
            slot.decks = [0, 0];
            slot.custom_decks = Some(Arc::new([custom0, custom1]));
            slot.trace = None;
        }

        // Verify all fixed catalog-indexing helpers honor custom_decks instead of catalog[0].
        let metrics = pool.endgame_metrics_for_slots(&[0]).unwrap().remove(0);
        assert_eq!(
            metrics.deck_ids,
            [
                "human_custom_seat0".to_owned(),
                "human_custom_seat1".to_owned()
            ]
        );
        let summary_json = pool.slot_board_summary(0).unwrap();
        assert!(summary_json.contains("human_custom_seat0"));
        assert!(summary_json.contains("human_custom_seat1"));
        assert!(
            pool.save_snapshot(0)
                .unwrap_err()
                .contains("EndgamePrototypeBank")
        );

        let orig_world = pool.decision(0).unwrap().into_world();
        assert!(pool.mutate_slot_worldplan(0, 1, 11111, 22222).unwrap());
        assert_eq!(pool.decision(1).unwrap().into_world(), orig_world);
        assert!(
            pool.mutate_slot_deck_order(0, 2, 33333, 44444, false)
                .unwrap()
        );
        assert_eq!(pool.decision(2).unwrap().into_world(), orig_world);

        // Hidden-freedom gate rejects impossible thresholds and accepts default thresholds.
        let mut strict_bank = EndgamePrototypeBank::with_gate(HiddenFreedomGate {
            min_opp_unknown_hand: 99,
            min_opp_unknown_deck: 99,
        });
        assert!(
            strict_bank
                .register_prototype_from_slot(&pool, 0, "impossible")
                .unwrap_err()
                .contains("hidden-freedom gate")
        );

        let mut bank = EndgamePrototypeBank::new();
        let idx = bank
            .register_prototype_from_slot(&pool, 0, "human_proto_0")
            .unwrap();
        assert_eq!(idx, 0);
        assert_eq!(bank.len(), 1);
        assert_eq!(bank.index_of("human_proto_0"), Some(0));
        assert!(bank.get(0).unwrap().freedom.passes_gate);
        assert!(
            bank.register_prototype_from_slot(&pool, 0, "human_proto_0")
                .unwrap_err()
                .contains("duplicate prototype id")
        );

        // O(1) exact clone into slot 3 preserves exact state and custom_decks bit-for-bit.
        bank.clone_prototype_into_slot(&mut pool, idx, 3).unwrap();
        assert_eq!(pool.decision(3).unwrap().into_world(), orig_world);
        let m_exact = pool.endgame_metrics_for_slots(&[3]).unwrap().remove(0);
        assert_eq!(
            m_exact.exact_state_fingerprint,
            metrics.exact_state_fingerprint
        );
        assert_eq!(m_exact.deck_ids, metrics.deck_ids);

        // O(1) resampled clone preserves public feat4 IR while changing hidden deck order.
        bank.clone_prototype_resampled(&mut pool, idx, 3, 55555, 66666)
            .unwrap();
        assert_eq!(pool.decision(3).unwrap().into_world(), orig_world);
        let m_resamp = pool.endgame_metrics_for_slots(&[3]).unwrap().remove(0);
        assert_eq!(m_resamp.deck_ids, metrics.deck_ids);
        assert_ne!(m_resamp.deck_orders_sha256, metrics.deck_orders_sha256);
    }
}
