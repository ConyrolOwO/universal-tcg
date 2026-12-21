//! Verify the feat4 representation of decisions reconstructed from the replay.

use std::{path::Path, sync::Arc};

use bridge::common::features::{FEAT_ABI_VERSION, OppDecklistVisibility, UniversalWorldIr, Verb};
use bridge::common::schema::BridgeAction;
use bridge::riftbound::feat4::env::{from_wire, to_wire};
use bridge::riftbound::feat4::{Decklist, PublicHistory, Symbol, encode_opening, encode_request};
use bridge::riftbound::pack_store::{LoadedPack, load_pack_and_decks};
use sha2::{Digest, Sha256};
use tcg_core::choice::ChoiceSchema;
use tcg_core::observation::CandidateAction;
use tcg_core::random::RngSource;
use tcg_core::{EntityRef, SeatId, ZoneId};
use tcg_ir::vm::ChoiceAnswer;
use tcg_riftbound::duel::checkpoint::observation_bytes;
use tcg_riftbound::duel::{
    Duel, PriorityPrompt, RiftboundSession, SessionInput, SessionPhase, SessionRequest,
};
use tcg_riftbound::setup::{Opening, OpeningProgress, SeatZone};

use crate::kernel_setup::{self, TapeRng};
use crate::pack_index::CardIndex;
use crate::recon::{self, Reconstruction};
use crate::snapshot;
use crate::{bootstrap_decks_dir, game_id_from_path, pack_path, replay_path};

const LEGAL_SEQUENCE_LIMIT: usize = 64;
// The public feat4 opening codec scopes its request IDs above the native u32 range.
const OPENING_REQUEST_NAMESPACE: u64 = 1 << 32;

/// Evidence for the exact native selection and its closed-list feat4 projection.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct DecisionProof {
    pub stage: String,
    pub request_actor: Option<u8>,
    pub ir_tokens: usize,
    pub ir_viewer: u8,
    pub ir_request: u64,
    pub ir_serialized_bytes: usize,
    pub ir_sha256: String,
    pub legal_sequence_count: usize,
    pub legal_sequence_truncated: bool,
    pub chosen_path: Vec<String>,
    pub wire_path: Vec<[u64; 4]>,
    pub roundtrip_bijection: bool,
    pub path_legal: bool,
    pub ir_validated: bool,
    pub notes: Vec<String>,
    #[serde(skip)]
    world: Option<Arc<UniversalWorldIr>>,
}

/// Allowlisted output for an eligible replay decision. The caller supplies
/// a numeric cohort index and only uses decisions anchored to verified frames.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetRow<'a> {
    game: usize,
    decision: usize,
    ir: &'a UniversalWorldIr,
    wire_path: &'a [[u64; 4]],
}

impl DecisionProof {
    pub fn dataset_row(&self, game: usize, decision: usize) -> Result<DatasetRow<'_>, String> {
        let ir = self
            .world
            .as_deref()
            .ok_or("missing validated actor world")?;
        if !self.roundtrip_bijection
            || !self.path_legal
            || !self.ir_validated
            || Some(ir.viewer) != self.request_actor
            || ir.viewer != self.ir_viewer
            || ir.request != self.ir_request
            || ir.decklist_visibility != OppDecklistVisibility::UnknownToViewer
            || !ir.opp_pool.is_empty()
            || ir.own_pool.is_some()
            || ir.syn_bitmask_u16.is_some()
            || ir.syn_entity_scalars.is_some()
        {
            return Err("decision has no validated closed-list actor decision".into());
        }
        Ok(DatasetRow {
            game,
            decision,
            ir,
            wire_path: &self.wire_path,
        })
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ProofReport {
    pub ok: bool,
    pub game: String,
    pub opening: Vec<DecisionProof>,
    pub main: Vec<DecisionProof>,
    pub notes: Vec<String>,
}

/// Prove exactly the recorded mulligans on the reconstructed opening.
pub fn run_opening_proof(game: &str) -> Result<ProofReport, String> {
    let replay_path = replay_path(game);
    let id = game_id_from_path(&replay_path);
    let (replay, _) = recon::decode_replay_file(&replay_path)?;
    let (pack, _) = load_pack_and_decks(Path::new(&pack_path()), &bootstrap_decks_dir())?;
    let index = CardIndex::new(pack.view.body);
    let reconstruction = recon::reconstruct(&id, &replay, &index)?;
    let mut replayed = kernel_setup::start_opening(&pack.view, &reconstruction)?;
    let mut native = replayed.clone();
    kernel_setup::submit_mulligans(&reconstruction, &index, &mut native)?;

    let mut opening = Vec::with_capacity(reconstruction.mulligan_order.len());
    for &seat in &reconstruction.mulligan_order {
        let actor = SeatId::new(seat).ok_or_else(|| format!("invalid mulligan seat {seat}"))?;
        opening.push(prove_opening_decision(
            &mut replayed,
            pack,
            &reconstruction,
            actor,
        )?);
    }
    compare_opening_states(&native, &replayed, &index)?;

    Ok(ProofReport {
        ok: opening.len() == 2,
        game: id,
        opening,
        main: Vec::new(),
        notes: vec!["Recorded mulligan paths reproduce the native opening state.".into()],
    })
}

/// Verify the actual input selected by the replay driver against the live ballot.
pub fn prove_session_decision<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    input: &SessionInput,
    pack: &LoadedPack,
    first: SeatId,
    history: &PublicHistory,
) -> Result<(DecisionProof, Vec<Symbol>), String> {
    let view = session.observe(request.actor).ok_or("missing actor view")?;
    let schema = view.choice_schema().ok_or("missing choice schema")?;
    let candidates = view.candidates().ok_or("missing live candidates")?;
    let action = action_for_input(request.phase, schema, candidates, input, |entity| {
        let index = candidates.iter().position(|candidate| {
            candidate.subject.is_some_and(|handle| {
                session.duel().visible_choice_entity(request.actor, handle) == Some(entity)
            })
        })?;
        u16::try_from(index).ok()
    })?;

    let codec = encode_request(
        session,
        request,
        pack,
        Some(first),
        Decklist::UnknownToViewer,
        history.for_viewer(request.actor),
    )?;
    let path = codec.encode(&action).ok_or_else(|| {
        format!(
            "cannot encode selected action {action:?} at {:?}",
            request.phase
        )
    })?;
    let decoded = codec
        .decode(&path)
        .ok_or("selected feat4 path does not decode")?;
    if canonical_action(decoded.clone()) != canonical_action(action)
        || codec.encode(&decoded).as_ref() != Some(&path)
    {
        return Err(format!("feat4 roundtrip changed selected input {input:?}"));
    }

    let mut native = session.clone();
    native
        .submit(request.actor, request.request, input)
        .map_err(|e| format!("native selected input rejected: {e}"))?;
    let mut replayed = codec
        .replay(&path)
        .map_err(|e| format!("feat4 selected input rejected: {e}"))?;
    let native_next = native
        .advance()
        .map_err(|e| format!("native advance: {e}"))?;
    let feat4_next = replayed
        .advance()
        .map_err(|e| format!("feat4 advance: {e}"))?;
    if native_next != feat4_next || !same_advanced_state(&native, &replayed)? {
        return Err("feat4 path and selected native input produce different next state".into());
    }

    let (legal, exhaustive) = codec.legal_sequences(LEGAL_SEQUENCE_LIMIT);
    if exhaustive && !legal.contains(&path) {
        return Err("canonical action absent from exhaustive feat4 sequence enumeration".into());
    }
    let proof = summarize(
        &format!("{:?}", request.phase),
        &codec.world,
        request.actor,
        u64::from(request.request.get()),
        &path,
        |prefix| codec.mask(prefix),
        (legal.len(), exhaustive),
    )?;
    Ok((proof, path))
}

fn same_advanced_state<R: RngSource + Clone>(
    native: &RiftboundSession<'_, R>,
    feat4: &RiftboundSession<'_, R>,
) -> Result<bool, String> {
    let left = native.duel().world();
    let right = feat4.duel().world();
    if !left.entities().eq(right.entities())
        || left.zone_count() != right.zone_count()
        || (0..left.zone_count())
            .any(|zone| left.members(ZoneId(zone)) != right.members(ZoneId(zone)))
    {
        return Ok(false);
    }
    for seat_index in [0, 1] {
        let seat = SeatId::new(seat_index).expect("duel seat");
        if observation_bytes(native, seat).map_err(|e| e.to_string())?
            != observation_bytes(feat4, seat).map_err(|e| e.to_string())?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn canonical_action(mut action: BridgeAction) -> BridgeAction {
    match &mut action {
        BridgeAction::Set(items) => items.sort_unstable(),
        BridgeAction::Allocate(items) => {
            items.retain(|&(_, amount)| amount != 0);
            items.sort_unstable();
        }
        _ => {}
    }
    action
}

fn action_for_input(
    phase: SessionPhase,
    schema: ChoiceSchema,
    candidates: &[CandidateAction],
    input: &SessionInput,
    entity_index: impl Fn(EntityRef) -> Option<u16>,
) -> Result<BridgeAction, String> {
    let option = |index: u16| {
        let candidate = candidates
            .get(usize::from(index))
            .ok_or("native option is outside the live ballot")?;
        // These are the two indexed amount ballots also accepted as
        // SessionInput::Amount by the authoritative Riftbound session.
        let indexed_amount = matches!(
            (phase, candidate.kind),
            (
                SessionPhase::Priority(PriorityPrompt::SplitDamage { .. }),
                0x285
            ) | (SessionPhase::Combat, 0x348)
        );
        Ok(if indexed_amount {
            BridgeAction::Amount(u32::from(candidate.aux))
        } else {
            BridgeAction::Option(index)
        })
    };
    let index_of = |entity| entity_index(entity).ok_or("VM choice has no eligible visible index");
    let make_set = |items: Vec<u16>| match schema {
        ChoiceSchema::Set { .. } => Ok(BridgeAction::Set(items)),
        ChoiceSchema::Ordered { .. } => Ok(BridgeAction::Ordered(items)),
        _ => Err("native set does not match the live choice schema"),
    };

    let action = match input {
        SessionInput::Option(index) if schema == ChoiceSchema::Option => option(*index),
        SessionInput::Amount(amount) if schema == ChoiceSchema::Option => {
            Ok(BridgeAction::Amount(*amount))
        }
        SessionInput::Set(items) => make_set(items.clone()),
        SessionInput::Vm(ChoiceAnswer::Allocation(pairs))
            if matches!(phase, SessionPhase::Effect)
                && matches!(schema, ChoiceSchema::Allocate { .. }) =>
        {
            pairs
                .iter()
                .map(|&(entity, amount)| index_of(entity).map(|index| (index, amount)))
                .collect::<Result<Vec<_>, _>>()
                .map(BridgeAction::Allocate)
        }
        SessionInput::Vm(ChoiceAnswer::Entities(entities))
            if matches!(phase, SessionPhase::Effect) =>
        {
            let items = entities
                .iter()
                .copied()
                .map(index_of)
                .collect::<Result<Vec<_>, _>>()?;
            if let (ChoiceSchema::Option, [index]) = (schema, items.as_slice()) {
                option(*index)
            } else {
                make_set(items)
            }
        }
        SessionInput::Vm(ChoiceAnswer::Mode(mode))
            if matches!(phase, SessionPhase::Effect) && schema == ChoiceSchema::Option =>
        {
            let mut indices = candidates
                .iter()
                .enumerate()
                .filter(|(_, candidate)| u32::from(candidate.aux) == *mode);
            let Some((index, _)) = indices.next() else {
                return Err(format!("VM mode {mode} has no visible candidate"));
            };
            if indices.next().is_some() {
                return Err(format!(
                    "VM mode {mode} is ambiguous on the projected ballot"
                ));
            }
            let index = u16::try_from(index).map_err(|_| "native index overflow")?;
            option(index)
        }
        _ => Err("native input does not match the live choice schema"),
    }?;
    Ok(action)
}

fn prove_opening_decision(
    opening: &mut Opening<TapeRng>,
    pack: &LoadedPack,
    reconstruction: &Reconstruction,
    expected_actor: SeatId,
) -> Result<DecisionProof, String> {
    let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
        return Err("expected the next recorded mulligan".into());
    };
    if actor != expected_actor {
        return Err(format!(
            "expected mulligan seat {}, offered {}",
            expected_actor.index(),
            actor.index()
        ));
    }

    let codec = encode_opening(opening, pack, Decklist::UnknownToViewer)?;
    let expected = recorded_mulligan_indices(opening, reconstruction, actor)?;
    let path = codec
        .encode(&expected)
        .ok_or("recorded mulligan indices are not a legal feat4 selection")?;
    let decoded = codec
        .decode(&path)
        .ok_or("recorded mulligan path does not decode")?;
    let BridgeAction::Set(indices) = decoded else {
        return Err("recorded mulligan path has the wrong action shape".into());
    };
    if indices != expected || codec.encode(&indices).as_ref() != Some(&path) {
        return Err("feat4 roundtrip changed recorded mulligan selection".into());
    }

    let (legal, exhaustive) =
        enumerate_legal_paths(|prefix| codec.mask(prefix), LEGAL_SEQUENCE_LIMIT);
    if exhaustive && !legal.contains(&path) {
        return Err("recorded mulligan absent from exhaustive sequence enumeration".into());
    }
    let proof = summarize(
        "opening_mulligan",
        &codec.world,
        actor,
        OPENING_REQUEST_NAMESPACE + u64::from(request_id),
        &path,
        |prefix| codec.mask(prefix),
        (legal.len(), exhaustive),
    )?;
    codec.submit(opening, &path)?;
    Ok(proof)
}

fn summarize(
    stage: &str,
    world: &UniversalWorldIr,
    actor: SeatId,
    request: u64,
    path: &[Symbol],
    mask: impl Fn(&[Symbol]) -> Vec<Symbol>,
    (legal_sequence_count, exhaustive): (usize, bool),
) -> Result<DecisionProof, String> {
    world
        .validate()
        .map_err(|e| format!("invalid feat4 world: {e:?}"))?;
    if world.abi != FEAT_ABI_VERSION || world.viewer != actor.index() || world.request != request {
        return Err("feat4 world ABI, viewer or request does not match the live ballot".into());
    }
    if world.tokens.is_empty() || legal_sequence_count == 0 {
        return Err("feat4 world or legal sequence sample is empty".into());
    }
    if path.last() != Some(&Symbol::Verb(Verb::Stop))
        || path
            .iter()
            .enumerate()
            .any(|(i, symbol)| !mask(&path[..i]).contains(symbol))
    {
        return Err("selected path is not accepted by all feat4 prefix masks through STOP".into());
    }
    let wire_path = to_wire(path);
    if from_wire(&wire_path)?.as_slice() != path {
        return Err("feat4 wire roundtrip changed the complete action path".into());
    }
    let mut canonical = serde_json::to_value(world).map_err(|error| error.to_string())?;
    canonical.sort_all_objects();
    let bytes = serde_json::to_vec(&canonical).map_err(|error| error.to_string())?;
    Ok(DecisionProof {
        stage: stage.to_owned(),
        request_actor: Some(actor.index()),
        ir_tokens: world.tokens.len(),
        ir_viewer: world.viewer,
        ir_request: world.request,
        ir_serialized_bytes: bytes.len(),
        ir_sha256: format!("{:x}", Sha256::digest(bytes)),
        legal_sequence_count,
        legal_sequence_truncated: !exhaustive,
        chosen_path: path.iter().map(symbol_name).collect(),
        wire_path,
        roundtrip_bijection: true,
        path_legal: true,
        ir_validated: true,
        notes: Vec::new(),
        world: Some(Arc::new(world.clone())),
    })
}

/// Map the recorded mulligan plan to native candidate indices on the live
/// opening ballot. Mirrors `kernel_setup::submit_mulligans`: selected positions
/// in the recorded opening-hand member order, physical identity via handles.
fn recorded_mulligan_indices(
    opening: &Opening<TapeRng>,
    reconstruction: &Reconstruction,
    actor: SeatId,
) -> Result<Vec<u16>, String> {
    let seat = usize::from(actor.index());
    let plan = &reconstruction.seats[seat].mulligan;
    let hand = &reconstruction.seats[seat].hand;
    let positions: Vec<usize> = hand
        .iter()
        .enumerate()
        .filter(|(_, card)| plan.selected_ids.contains(&card.id))
        .map(|(position, _)| position)
        .collect();
    if positions.len() != plan.selected_ids.len() {
        return Err(format!(
            "seat {} planned {} mulligan cards but only {} are in the recorded opening hand",
            actor.index(),
            plan.selected_ids.len(),
            positions.len()
        ));
    }
    let view = opening
        .observe(actor)
        .ok_or_else(|| format!("no opening observation for seat {}", actor.index()))?;
    let hand_zone = opening
        .zones()
        .owned(actor, SeatZone::Hand)
        .ok_or_else(|| format!("no hand zone for seat {}", actor.index()))?;
    let observed = view
        .cards_in(hand_zone)
        .ok_or_else(|| format!("hand is not visible for seat {}", actor.index()))?;
    let candidates = view
        .candidates()
        .ok_or_else(|| format!("no mulligan ballot for seat {}", actor.index()))?;
    let mut indices = Vec::with_capacity(positions.len());
    for position in positions {
        let card = observed.get(position).ok_or_else(|| {
            format!(
                "seat {} mulligan position {position} is outside the real hand",
                actor.index()
            )
        })?;
        // Same fallback the kernel-setup helper uses for handle-less candidates.
        let handle = candidates
            .get(position)
            .and_then(|candidate| candidate.subject)
            .unwrap_or(card.handle);
        let index = candidates
            .iter()
            .position(|candidate| candidate.subject == Some(handle))
            .ok_or_else(|| {
                format!(
                    "seat {} mulligan handle at position {position} is not on the ballot",
                    actor.index()
                )
            })?;
        indices
            .push(u16::try_from(index).map_err(|_| "mulligan ballot index overflow".to_string())?);
    }
    indices.sort_unstable();
    Ok(indices)
}

/// DFS over a `mask(prefix) -> legal next symbols` oracle. A path is complete
/// exactly when it reaches `Verb::Stop`; returns `(paths, exhaustive)`.
fn enumerate_legal_paths(
    mask: impl Fn(&[Symbol]) -> Vec<Symbol>,
    limit: usize,
) -> (Vec<Vec<Symbol>>, bool) {
    let mut leaves = Vec::new();
    let mut stack: Vec<(Vec<Symbol>, usize)> = vec![(Vec::new(), 0)];
    while let Some((prefix, position)) = stack.last_mut() {
        let next = mask(prefix.as_slice());
        if *position >= next.len() {
            stack.pop();
            continue;
        }
        let symbol = next[*position];
        *position += 1;
        let mut child = prefix.clone();
        child.push(symbol);
        if symbol == Symbol::Verb(Verb::Stop) {
            if leaves.len() == limit {
                return (leaves, false);
            }
            leaves.push(child);
        } else {
            stack.push((child, 0));
        }
    }
    (leaves, true)
}

/// Compare the opening state reached by the feat4-driven stem against the
/// trusted `kernel_setup::submit_mulligans` stem (both are at `Beginning`).
fn compare_opening_states(
    kernel: &Opening<TapeRng>,
    feat4: &Opening<TapeRng>,
    index: &CardIndex<'_>,
) -> Result<(), String> {
    let no_duel: Option<&Duel<'static, TapeRng>> = None;
    let kernel_snapshot = snapshot::Snapshot::from_kernel::<TapeRng>(
        kernel.world(),
        kernel.zones(),
        index,
        no_duel,
        None,
    );
    let feat4_snapshot = snapshot::Snapshot::from_kernel::<TapeRng>(
        feat4.world(),
        feat4.zones(),
        index,
        no_duel,
        None,
    );
    let differences = snapshot::diff_seats(&kernel_snapshot, &feat4_snapshot, 16);
    if differences.is_empty() {
        return Ok(());
    }
    let detail: Vec<String> = differences
        .iter()
        .take(4)
        .map(|difference| format!("{:?}", difference))
        .collect();
    Err(format!(
        "{} seat difference(s): {}",
        differences.len(),
        detail.join("; ")
    ))
}

fn symbol_name(symbol: &Symbol) -> String {
    match symbol {
        Symbol::Verb(verb) => format!("{verb:?}"),
        Symbol::Pointer(key) => format!(
            "Ptr(viewer={},request={},index={})",
            key.viewer, key.request, key.index
        ),
        Symbol::Integer(digit) => format!("Int({digit})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EMPTY_CANDIDATE: CandidateAction = CandidateAction {
        subject: None,
        target: None,
        kind: 0,
        aux: 0,
        flags: 0,
        cost_ref: 0,
    };

    #[test]
    fn keeps_the_actual_option_and_ordered_selection() {
        let candidates = vec![EMPTY_CANDIDATE; 3];
        let no_entities = |_| None;
        assert_eq!(
            action_for_input(
                SessionPhase::TriggerOptional,
                ChoiceSchema::Option,
                &candidates,
                &SessionInput::Option(1),
                no_entities,
            )
            .unwrap(),
            BridgeAction::Option(1)
        );
        assert_eq!(
            action_for_input(
                SessionPhase::Effect,
                ChoiceSchema::Ordered { min: 2, max: 2 },
                &candidates,
                &SessionInput::Set(vec![2, 0]),
                no_entities,
            )
            .unwrap(),
            BridgeAction::Ordered(vec![2, 0])
        );
    }

    #[test]
    fn canonicalizes_combat_overflow_as_an_amount() {
        let candidates = [
            CandidateAction {
                kind: 0x348,
                aux: 1,
                ..EMPTY_CANDIDATE
            },
            CandidateAction {
                kind: 0x348,
                aux: 2,
                ..EMPTY_CANDIDATE
            },
        ];
        let action = action_for_input(
            SessionPhase::Combat,
            ChoiceSchema::Option,
            &candidates,
            &SessionInput::Option(1),
            |_| None,
        )
        .unwrap();
        assert_eq!(action, BridgeAction::Amount(2));
    }

    #[test]
    #[ignore = "requires the local release pack and RiftAtlas fixtures"]
    fn feat4_proof_covers_both_recorded_mulligans() {
        let game =
            std::env::var("RIFTATLAS_PROOF_GAME").unwrap_or_else(|_| "ZYSVS7BZCLLF".to_owned());
        assert!(replay_path(&game).is_file(), "missing fixture {game}");
        assert!(
            Path::new(&pack_path()).is_file(),
            "missing feat4 pack fixture"
        );
        let report = run_opening_proof(&game).expect("recorded mulligan proof");
        assert!(report.ok);
        assert!(report.main.is_empty());
        assert_eq!(report.opening.len(), 2);
        for proof in report.opening {
            assert!(proof.ir_validated && proof.path_legal && proof.roundtrip_bijection);
            assert!(proof.ir_serialized_bytes > 0);
            assert_eq!(proof.chosen_path.last().map(String::as_str), Some("Stop"));
        }
    }

    #[test]
    #[ignore = "requires the local release pack and RiftAtlas fixtures"]
    fn feat4_proof_keeps_a_nonfirst_live_action() {
        let path = replay_path("ZYSVS7BZCLLF");
        let pack_file = pack_path();
        assert!(path.is_file(), "missing fixture {}", path.display());
        assert!(
            Path::new(&pack_file).is_file(),
            "missing feat4 pack fixture"
        );
        let (replay, _) = recon::decode_replay_file(&path).unwrap();
        let (pack, _) = load_pack_and_decks(Path::new(&pack_file), &bootstrap_decks_dir()).unwrap();
        let index = CardIndex::new(pack.view.body);
        let reconstructed = recon::reconstruct("ZYSVS7BZCLLF", &replay, &index).unwrap();
        let first = SeatId::new(reconstructed.first_seat).unwrap();
        let mut opening = kernel_setup::start_opening(&pack.view, &reconstructed).unwrap();
        kernel_setup::submit_mulligans(&reconstructed, &index, &mut opening).unwrap();
        let duel = kernel_setup::finish_beginning(&pack.view, opening).unwrap();
        let mut session = RiftboundSession::new(duel);
        let tcg_riftbound::duel::SessionProgress::Choice(request) = session.advance().unwrap()
        else {
            panic!("expected a choice after the recorded mulligans");
        };

        let history = PublicHistory::from_opening();
        let codec = encode_request(
            &session,
            request,
            pack,
            Some(first),
            Decklist::UnknownToViewer,
            history.for_viewer(request.actor),
        )
        .unwrap();
        let (sequences, _) = codec.legal_sequences(LEGAL_SEQUENCE_LIMIT);
        let Some((wanted, selected)) = sequences.iter().skip(1).rev().find_map(|path| match codec
            .decode(path)?
        {
            BridgeAction::Option(index) => Some((path, index)),
            _ => None,
        }) else {
            panic!("fixture needs a second executable option");
        };
        let (proof, actual_path) = prove_session_decision(
            &session,
            request,
            &SessionInput::Option(selected),
            pack,
            first,
            &history,
        )
        .unwrap();
        assert_ne!(actual_path, sequences[0]);
        assert_eq!(&actual_path, wanted);
        let wire_decoded = from_wire(&proof.wire_path).unwrap();
        assert_eq!(
            codec.decode(&wire_decoded),
            Some(BridgeAction::Option(selected))
        );
        assert!(proof.ir_validated && proof.path_legal && proof.roundtrip_bijection);

        let audit = serde_json::to_value(&proof).unwrap();
        assert!(audit.get("world").is_none());
        assert!(audit.get("ir").is_none());

        let row = serde_json::to_value(proof.dataset_row(0, 3).unwrap()).unwrap();
        assert_eq!(
            row.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["decision", "game", "ir", "wirePath"],
        );
        assert_eq!(row["game"], 0);
        assert_eq!(row["decision"], 3);
        assert_eq!(row["ir"]["viewer"], request.actor.index());
        assert_eq!(row["ir"]["decklist_visibility"], "UnknownToViewer");
        assert_eq!(row["ir"]["opp_pool"], serde_json::json!({}));
        let mut canonical = row["ir"].clone();
        canonical.sort_all_objects();
        assert_eq!(
            audit["ir_sha256"],
            format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&canonical).unwrap())
            )
        );
        assert_eq!(row["wirePath"], serde_json::json!(proof.wire_path));
        for field in 0..3 {
            let mut modified = proof.clone();
            let ir = std::sync::Arc::make_mut(modified.world.as_mut().unwrap());
            match field {
                0 => ir.own_pool = Some(Default::default()),
                1 => ir.syn_bitmask_u16 = Some(vec![]),
                _ => ir.syn_entity_scalars = Some(vec![]),
            }
            assert!(modified.dataset_row(0, 3).is_err());
        }
    }
}
