//! Evidence-gated labeling and conservative rejoin markers for segmented replay.

use sha2::{Digest, Sha256};
use tcg_core::SnapshotIdentity;
use tcg_ir::eval::ExprHost;
use tcg_riftbound::duel::checkpoint::observation_bytes;

use super::selection::Choice;
use super::*;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecoverySite {
    pub gap_raw: usize,
    pub window_end_raw: usize,
    pub candidates: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct RecoveryTrial {
    pub site: RecoverySite,
    pub candidate: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rejoin {
    pub raw: usize,
    pub digest: String,
}

pub(super) fn eligible_recovery(
    phase: SessionPhase,
    schema: Option<ChoiceSchema>,
    candidate_count: usize,
    root_hits: &[usize],
    target: &TargetState,
    endpoint: &TargetState,
) -> Option<RecoverySite> {
    // A closed whole-turn window lets every offered target run through normal
    // chain resolution and expiry. Never leap directly to a later desk state.
    let exhaustive = matches!(
        schema,
        Some(ChoiceSchema::Option | ChoiceSchema::Set { min: 1, max: 1 })
    ) && (2..=4).contains(&candidate_count)
        && root_hits.iter().copied().eq(0..candidate_count);
    let turn_handoff = target.step.action_type == "end_turn"
        && endpoint.snapshot.phase == "main"
        && endpoint.snapshot.turn == target.snapshot.turn;
    if !exhaustive
        || !turn_handoff
        || !matches!(
            phase,
            SessionPhase::Priority(tcg_riftbound::duel::PriorityPrompt::TriggerTarget(_))
        )
    {
        return None;
    }
    Some(RecoverySite {
        gap_raw: target.step.raw_index,
        window_end_raw: endpoint.step.raw_index,
        candidates: root_hits.to_vec(),
    })
}

/// Compare visible requests, exact physical world, resources and scripted RNG.
/// This is a rejoin witness, not a full equivalence test of Duel internals.
/// The caller keeps all native trials separate and intersects later proofs.
pub(super) fn rejoin(
    session: &RiftboundSession<'_, TapeRng>,
    pack: &tcg_pack::PackView<'static>,
    raw: usize,
) -> Option<Rejoin> {
    let duel = session.duel();
    if !duel.pending_triggers().is_empty()
        || !matches!(
            duel.turn().priority().window(),
            tcg_riftbound::priority::Window::Main(_)
        )
    {
        return None;
    }
    let identity = SnapshotIdentity {
        pack_sha256: pack.header.content_sha256,
        ir_abi_version: pack.header.ir_abi_version,
        dialect_abi_version: pack.header.dialect_abi_version,
    };
    let mut digest = Sha256::new();
    digest.update(duel.world().snapshot(identity).ok()?);
    digest.update(duel.rng().cursor().to_le_bytes());
    for viewer in [seat(0), seat(1)] {
        digest.update(observation_bytes(session, viewer).ok()?);
        for symbol in pack.body.schema.symbols.iter() {
            if pack.body.strings[symbol.kind.to_native() as usize].as_str() == "resource" {
                let resource = symbol.id.to_native();
                let amount = duel.resource_amount(viewer, resource);
                digest.update(amount.unwrap_or_default().to_le_bytes());
                digest.update([u8::from(amount.is_some())]);
            }
        }
    }
    Some(Rejoin {
        raw,
        digest: format!("{:x}", digest.finalize()),
    })
}

/// The native choice must be directly described by an actor-authenticated
/// tabletop action. Bare rune operations and priority passes are not labels.
pub(super) fn human_source_raw(
    replay: &Replay,
    actor: u8,
    intent: &MacroIntent,
    choice: &Choice,
    after_raw: usize,
) -> Option<usize> {
    let label = choice.label.split_whitespace().next()?;
    let wanted: &[&str] = match (label, intent.kind.as_str()) {
        ("end_turn", "end_turn") => &["end_turn"],
        ("play_unit", "play_unit") | ("play_gear", "play_gear") => &["move_card"],
        ("play_spell", "play_spell") => &["chain_add", "move_card"],
        ("hide", "hide_card") => &["move_card"],
        _ => return None,
    };
    if intent.actor != Some(actor) {
        return None;
    }
    intent.frames.iter().copied().find(|&raw| {
        let frame = &replay.frames[raw];
        raw > after_raw
            && frame
                .action_type
                .as_deref()
                .is_some_and(|action| wanted.contains(&action))
            && frame
                .actor_player_id
                .as_deref()
                .and_then(|player| replay.seat_of(player))
                == Some(actor)
    })
}
