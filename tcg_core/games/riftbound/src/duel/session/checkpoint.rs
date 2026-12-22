//! Trusted, versioned checkpoints reconstructed by authenticated native submissions.

mod codec;
mod projection;
#[cfg(test)]
mod tests;

use std::{collections::BTreeSet, error::Error, fmt, num::NonZeroU32, sync::Arc};

use sha2::{Digest, Sha256};
use tcg_core::{
    SeatId, SnapshotIdentity,
    deck_validator::LegalityPolicy,
    random::{RngError, RngSource, Xoshiro256PlusPlus},
};
use tcg_ir::vm::{ChoiceAnswer, ChoiceKind};
use tcg_pack::{ArchivedLegalityStatus, DeckSpec, game_pack::PackView};

use crate::{
    duel::Duel,
    setup::{OpeningProgress, PreparedOpening},
};

use super::{Decision, RiftboundSession, SessionInput, SessionProgress, SessionRequest};
use codec::{Reader, Writer};
pub use projection::observation_bytes;

const MAGIC: &[u8; 8] = b"TCGRBCK\0";
// Keep all Standard prefixes byte-for-byte stable, including the checksum.
const STANDARD_VERSION: u16 = 1;
const WAIVED_VERSION: u16 = 2;
const BANLIST_WAIVED: u8 = 1;
const CHECKSUM_BYTES: usize = 32;

type Result<T> = std::result::Result<T, CheckpointError>;

#[derive(Debug)]
pub enum CheckpointError {
    Format(&'static str),
    IdentityMismatch,
    ChecksumMismatch,
    Diverged(&'static str),
    Engine(Box<dyn Error + Send + Sync>),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(detail) => write!(f, "invalid Riftbound checkpoint: {detail}"),
            Self::IdentityMismatch => f.write_str("Riftbound checkpoint pack or ABI differs"),
            Self::ChecksumMismatch => f.write_str("Riftbound checkpoint checksum differs"),
            Self::Diverged(detail) => write!(f, "Riftbound checkpoint replay diverged: {detail}"),
            Self::Engine(error) => error.fmt(f),
        }
    }
}

impl Error for CheckpointError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Engine(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

fn engine(error: impl Into<Box<dyn Error + Send + Sync>>) -> CheckpointError {
    CheckpointError::Engine(error.into())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CheckpointRandom {
    Seed(u64),
    Scripted(Vec<u64>),
}

/// The seats and section entries retain the exact order supplied to the opening.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MatchOrigin {
    pub decks: [DeckSpec; 2],
    pub first: Option<SeatId>,
    pub random: CheckpointRandom,
    /// Candidate indices in the order the two mulligan requests were offered.
    pub mulligans: [Vec<u16>; 2],
}

/// Owns a finite tape after restoration. Scripted draws consume one word each.
#[derive(Clone)]
pub struct CheckpointRng {
    state: ReplayRandom,
}

#[derive(Clone)]
enum ReplayRandom {
    Seeded(Xoshiro256PlusPlus),
    Scripted { words: Arc<[u64]>, cursor: usize },
}

impl RngSource for CheckpointRng {
    fn next_u64(&mut self) -> std::result::Result<u64, RngError> {
        match &mut self.state {
            ReplayRandom::Seeded(random) => random.next_u64(),
            ReplayRandom::Scripted { words, cursor } => {
                let word = *words
                    .get(*cursor)
                    .ok_or(RngError::TapeExhausted { cursor: *cursor })?;
                *cursor += 1;
                Ok(word)
            }
        }
    }
}

impl MatchOrigin {
    /// Sorted, distinct banned card IDs across all registered sections of both decks.
    /// This is an audit of the locked pack, independent of construction validation.
    pub fn banned_cards(&self, pack: &PackView<'_>) -> Vec<String> {
        let mut hits = BTreeSet::new();
        for (card, legality) in pack.body.cards.iter().zip(pack.body.legality.cards.iter()) {
            if !matches!(legality.status, ArchivedLegalityStatus::Banned) {
                continue;
            }
            let Some(id) = pack.body.strings.get(card.card_id.to_native() as usize) else {
                continue; // Construction validation rejects invalid pack indices.
            };
            if self
                .decks
                .iter()
                .flat_map(|d| d.sections.values().flatten())
                .any(|entry| entry.count > 0 && entry.card_id == id.as_str())
            {
                hits.insert(id.as_str().to_owned());
            }
        }
        hits.into_iter().collect()
    }

    pub fn start<'p>(&self, pack: &PackView<'p>) -> Result<RiftboundSession<'p, CheckpointRng>> {
        self.start_with_policy(pack, LegalityPolicy::Standard)
    }

    /// Reconstruct a replay under an explicit deck policy, including both mulligans.
    pub fn start_with_policy<'p>(
        &self,
        pack: &PackView<'p>,
        policy: LegalityPolicy,
    ) -> Result<RiftboundSession<'p, CheckpointRng>> {
        let state = match &self.random {
            CheckpointRandom::Seed(seed) => {
                ReplayRandom::Seeded(Xoshiro256PlusPlus::from_seed(*seed))
            }
            CheckpointRandom::Scripted(words) => ReplayRandom::Scripted {
                words: Arc::from(words.as_slice()),
                cursor: 0,
            },
        };
        let mut opening = PreparedOpening::new_with_policy(pack, self.decks.each_ref(), policy)
            .and_then(|prepared| prepared.start(self.first, CheckpointRng { state }))
            .map_err(engine)?;
        for selected in &self.mulligans {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                return Err(CheckpointError::Diverged("mulligan window"));
            };
            let options = opening
                .observe(actor)
                .and_then(|view| view.candidates())
                .ok_or(CheckpointError::Diverged("mulligan candidates"))?;
            let handles = selected
                .iter()
                .map(|&index| {
                    options
                        .get(usize::from(index))
                        .and_then(|option| option.subject)
                        .ok_or(CheckpointError::Format("mulligan candidate index"))
                })
                .collect::<Result<Vec<_>>>()?;
            opening
                .submit_mulligan(actor, request_id, &handles)
                .map_err(engine)?;
        }
        let entry = opening
            .into_beginning()
            .ok_or(CheckpointError::Diverged("opening handoff"))?;
        Ok(RiftboundSession::new(
            Duel::from_opening(pack, entry).map_err(engine)?,
        ))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JournalChoice {
    actor: SeatId,
    request: NonZeroU32,
    offer_sha256: [u8; 32],
    selection: Selection,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum Selection {
    Option(u16),
    Set(Vec<u16>),
    Allocate(Vec<(u16, i32)>),
}

fn effect_kind<'a, R>(session: &'a RiftboundSession<'_, R>) -> Result<&'a ChoiceKind> {
    if let Some((_, Decision::Effect(ballot))) = &session.pending {
        return Ok(&ballot.request.kind);
    }
    Err(CheckpointError::Diverged("effect ballot"))
}

fn index_of<T: PartialEq>(candidates: &[T], value: &T) -> Result<u16> {
    candidates
        .iter()
        .position(|candidate| candidate == value)
        .and_then(|index| u16::try_from(index).ok())
        .ok_or(CheckpointError::Format("candidate index"))
}

fn index_vm(kind: &ChoiceKind, answer: &ChoiceAnswer) -> Result<Selection> {
    match (kind, answer) {
        (ChoiceKind::Entity { candidates, .. }, ChoiceAnswer::Entities(selected)) => {
            let [entity] = selected.as_slice() else {
                return Err(CheckpointError::Format("single effect candidate"));
            };
            Ok(Selection::Option(index_of(candidates, entity)?))
        }
        (
            ChoiceKind::Entities { candidates, .. } | ChoiceKind::Ordered { candidates, .. },
            ChoiceAnswer::Entities(selected),
        ) => Ok(Selection::Set(
            selected
                .iter()
                .map(|entity| index_of(candidates, entity))
                .collect::<Result<_>>()?,
        )),
        (ChoiceKind::Modes { candidates }, ChoiceAnswer::Mode(mode)) => {
            Ok(Selection::Option(index_of(candidates, mode)?))
        }
        (ChoiceKind::Allocation { candidates, .. }, ChoiceAnswer::Allocation(selected)) => {
            Ok(Selection::Allocate(
                selected
                    .iter()
                    .map(|(entity, amount)| Ok((index_of(candidates, entity)?, *amount)))
                    .collect::<Result<_>>()?,
            ))
        }
        _ => Err(CheckpointError::Format("effect answer shape")),
    }
}

impl JournalChoice {
    fn replay<R: RngSource + Clone>(&self, session: &mut RiftboundSession<'_, R>) -> Result<()> {
        let SessionProgress::Choice(offered) = session.advance().map_err(engine)? else {
            return Err(CheckpointError::Diverged("journal extends past terminal"));
        };
        if (offered.actor, offered.request) != (self.actor, self.request) {
            return Err(CheckpointError::Diverged("journal actor or request"));
        }
        if offer_sha256(session, self.actor)? != self.offer_sha256 {
            return Err(CheckpointError::Diverged("journal candidate projection"));
        }
        let input = match &self.selection {
            Selection::Option(index) => SessionInput::Option(*index),
            Selection::Set(indices) => SessionInput::Set(indices.clone()),
            Selection::Allocate(indices) => {
                let ChoiceKind::Allocation { candidates, .. } = effect_kind(session)? else {
                    return Err(CheckpointError::Diverged("allocation ballot"));
                };
                let selected = indices
                    .iter()
                    .map(|&(index, amount)| {
                        candidates
                            .get(usize::from(index))
                            .map(|&entity| (entity, amount))
                            .ok_or(CheckpointError::Format("allocation candidate index"))
                    })
                    .collect::<Result<_>>()?;
                SessionInput::Vm(ChoiceAnswer::Allocation(selected))
            }
        };
        session
            .submit(self.actor, self.request, &input)
            .map_err(engine)
    }
}

fn offer_sha256<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
) -> Result<[u8; 32]> {
    Ok(Sha256::digest(observation_bytes(session, actor)?).into())
}

/// Authenticate against the currently offered request. Only accepted answers are recorded.
pub fn submit_journaled<R: RngSource + Clone>(
    session: &mut RiftboundSession<'_, R>,
    request: SessionRequest,
    input: &SessionInput,
    journal: &mut Vec<JournalChoice>,
) -> Result<()> {
    if session.request(request.actor) != Some(request) {
        return Err(CheckpointError::Diverged("journal actor or request"));
    }
    let selection = match input {
        SessionInput::Option(index) => Selection::Option(*index),
        SessionInput::Set(indices) => Selection::Set(indices.clone()),
        SessionInput::Vm(answer) => index_vm(effect_kind(session)?, answer)?,
        SessionInput::Amount(amount) => {
            let index = session
                .observe(request.actor)
                .and_then(|view| view.candidates())
                .and_then(|options| {
                    let kind = match request.phase {
                        super::SessionPhase::Combat => 0x348,
                        super::SessionPhase::Priority(super::PriorityPrompt::SplitDamage {
                            ..
                        }) => super::ASSIGN_SPLIT_AMOUNT,
                        _ => return None,
                    };
                    options
                        .iter()
                        .position(|option| option.kind == kind && u32::from(option.aux) == *amount)
                })
                .and_then(|index| u16::try_from(index).ok())
                .ok_or(CheckpointError::Format("amount candidate index"))?;
            Selection::Option(index)
        }
    };
    let offer_sha256 = offer_sha256(session, request.actor)?;
    session
        .submit(request.actor, request.request, input)
        .map_err(engine)?;
    journal.push(JournalChoice {
        actor: request.actor,
        request: request.request,
        offer_sha256,
        selection,
    });
    Ok(())
}

pub(super) fn identity(pack: &PackView<'_>) -> SnapshotIdentity {
    SnapshotIdentity {
        pack_sha256: pack.header.content_sha256,
        ir_abi_version: pack.header.ir_abi_version,
        dialect_abi_version: pack.header.dialect_abi_version,
    }
}

fn boundary<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack_id: SnapshotIdentity,
    random: &CheckpointRandom,
) -> Result<Vec<u8>> {
    let mut proof = Writer::default();
    if session.pending.is_none() && session.duel().turn().winner().is_none() {
        return Err(CheckpointError::Format(
            "expected a pending request or terminal",
        ));
    }
    proof.seat(session.duel().turn().winner());
    for seat in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
        proof.bytes(&observation_bytes(session, seat)?)?;
    }
    let world = session.duel().world().snapshot(pack_id).map_err(engine)?;
    proof.bytes(&world)?;
    encode_random_position(&mut proof, session.duel().entry.rng.clone(), random)?;
    Ok(proof.finish())
}

fn encode_random_position(
    proof: &mut Writer,
    mut random: impl RngSource,
    origin: &CheckpointRandom,
) -> Result<()> {
    match origin {
        CheckpointRandom::Seed(_) => {
            for _ in 0..4 {
                proof.u64(random.next_u64().map_err(engine)?);
            }
        }
        CheckpointRandom::Scripted(words) => {
            let mut remaining = Vec::new();
            for _ in 0..=words.len() {
                match random.next_u64() {
                    Ok(word) => remaining.push(word),
                    Err(RngError::TapeExhausted { cursor }) if cursor == words.len() => {
                        if !words.ends_with(&remaining) {
                            return Err(CheckpointError::Diverged("scripted RNG suffix"));
                        }
                        proof.count(remaining.len())?;
                        return Ok(());
                    }
                    Err(error) => return Err(engine(error)),
                }
            }
            return Err(CheckpointError::Diverged("scripted RNG length"));
        }
    }
    Ok(())
}

/// Save a complete replay prefix and its expected trusted and seat-visible boundary.
pub fn save<R: RngSource + Clone>(
    pack: &PackView<'_>,
    session: &RiftboundSession<'_, R>,
    origin: &MatchOrigin,
    journal: &[JournalChoice],
) -> Result<Vec<u8>> {
    save_with_policy(pack, session, origin, journal, LegalityPolicy::Standard)
}

/// Record the waiver only when a banned card actually occurs in the registered decks.
/// Ordinary decks retain the original v1 wire format and checkpoint digest.
pub fn save_with_policy<R: RngSource + Clone>(
    pack: &PackView<'_>,
    session: &RiftboundSession<'_, R>,
    origin: &MatchOrigin,
    journal: &[JournalChoice],
    policy: LegalityPolicy,
) -> Result<Vec<u8>> {
    let pack_id = identity(pack);
    if session.duel().rules.pack_sha256 != pack_id.pack_sha256 {
        return Err(CheckpointError::IdentityMismatch);
    }
    let mut checkpoint = Writer::default();
    checkpoint.raw(MAGIC);
    if origin.banned_cards(pack).is_empty() {
        checkpoint.u16(STANDARD_VERSION);
    } else if policy == LegalityPolicy::AllowBanned {
        checkpoint.u16(WAIVED_VERSION);
        checkpoint.u8(BANLIST_WAIVED);
    } else {
        return Err(CheckpointError::Format("banned card without waiver"));
    }
    checkpoint.identity(pack_id);
    checkpoint.origin(origin)?;
    checkpoint.list(journal, Writer::journal_choice)?;
    checkpoint.bytes(&boundary(session, pack_id, &origin.random)?)?;
    let mut bytes = checkpoint.finish();
    bytes.extend_from_slice(&Sha256::digest(&bytes));
    Ok(bytes)
}

/// Restore into a freshly opened match, verifying the supplied pack and every response.
pub fn restore<'p>(
    pack: &PackView<'p>,
    bytes: &[u8],
) -> Result<RiftboundSession<'p, CheckpointRng>> {
    let checksum_offset = bytes
        .len()
        .checked_sub(CHECKSUM_BYTES)
        .ok_or(CheckpointError::Format("truncated checksum"))?;
    let (payload, checksum) = bytes.split_at(checksum_offset);
    if Sha256::digest(payload).as_slice() != checksum {
        return Err(CheckpointError::ChecksumMismatch);
    }
    let mut checkpoint = Reader::new(payload);
    if checkpoint.take(MAGIC.len())? != MAGIC {
        return Err(CheckpointError::Format("header"));
    }
    let policy = match checkpoint.u16()? {
        STANDARD_VERSION => LegalityPolicy::Standard,
        WAIVED_VERSION if checkpoint.take(1)? == [BANLIST_WAIVED] => LegalityPolicy::AllowBanned,
        WAIVED_VERSION => return Err(CheckpointError::Format("banlist_waived flag")),
        _ => return Err(CheckpointError::Format("version")),
    };
    let pack_id = identity(pack);
    if checkpoint.identity()? != pack_id {
        return Err(CheckpointError::IdentityMismatch);
    }
    let origin = checkpoint.origin()?;
    if policy == LegalityPolicy::AllowBanned && origin.banned_cards(pack).is_empty() {
        return Err(CheckpointError::Format("waiver without banned card"));
    }
    let journal = checkpoint.list(38, Reader::journal_choice)?;
    let expected = checkpoint.bytes()?;
    if !checkpoint.is_empty() {
        return Err(CheckpointError::Format("trailing bytes"));
    }
    let mut session = origin.start_with_policy(pack, policy)?;
    for choice in journal {
        choice.replay(&mut session)?;
    }
    session.advance().map_err(engine)?;
    if boundary(&session, pack_id, &origin.random)? != expected {
        return Err(CheckpointError::Diverged("request, observation, or world"));
    }
    Ok(session)
}
