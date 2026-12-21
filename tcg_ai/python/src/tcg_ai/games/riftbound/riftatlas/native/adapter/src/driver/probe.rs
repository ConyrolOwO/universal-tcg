//! Run legal continuations on private copies until the recorded operation has an exact anchor.

use super::selection::{Choice, choose_submission, single_selection};
use super::*;

const MAX_ACTIONS: usize = 16;
const MAX_DEPTH: usize = 12;
const MAX_SUBMISSIONS: usize = 160;

pub(super) enum Probe {
    Unique(Choice),
    Ambiguous(Vec<usize>),
    NoMatch,
    Incomplete,
}

#[derive(Clone, Copy)]
pub(super) struct ProbeWindow<'a> {
    pub replay: &'a Replay,
    pub targets: &'a [TargetState],
    pub intents: &'a [MacroIntent],
    pub logs: &'a [serde_json::Value],
    pub mapping: Option<usize>,
}

fn branch_phase(phase: SessionPhase) -> bool {
    use tcg_riftbound::duel::PriorityPrompt::*;
    matches!(
        phase,
        SessionPhase::TriggerOrder
            | SessionPhase::TriggerOptional
            | SessionPhase::Combat
            | SessionPhase::Priority(
                TriggerTarget(_)
                    | TriggerFee { .. }
                    | TriggerObjectFee { .. }
                    | OptionalSpellCost { .. }
                    | DeploymentObject { .. }
                    | DeploymentPayment { .. }
                    | EquipmentCost { .. }
                    | EquipmentHost { .. }
                    | EquipmentDetach { .. }
                    | SpellTarget { .. }
                    | RevealedHand { .. }
            )
    )
}

/// A token can be logged separately from the activation that paid for it.
/// Require a recorded legend exhaust, one offered activation on that exact
/// entity, and an exact replay anchor after both native priority passes.
fn legend_token<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    index: &CardIndex<'_>,
    symbols: &Symbols,
    window: &ProbeWindow<'_>,
) -> Option<Choice> {
    use tcg_riftbound::{duel::PriorityPrompt, turn::EXHAUSTED};

    let target = window.targets.first()?;
    if target.step.action_type != "create_token"
        || !matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        )
    {
        return None;
    }
    let frame = window.replay.frames.get(target.step.raw_index)?;
    let actor = request.actor;
    let player = frame
        .state
        .players
        .iter()
        .find(|p| p.seat == actor.index())?;
    let [legend] = player.board.legend.as_slice() else {
        return None;
    };
    if frame.actor_player_id.as_ref() != Some(&player.id) || !legend.exhausted {
        return None;
    }

    let duel = session.duel();
    let zone = duel.zones().owned(actor, SeatZone::Legend)?;
    let &[source] = duel.world().members(zone)? else {
        return None;
    };
    let entity = duel.world().entity(source)?;
    if entity.orientation == EXHAUSTED || index.resolve(legend).ok()? != entity.definition {
        return None;
    }
    let view = session.observe(actor)?;
    let offered = view.candidates()?;
    let mut activations = offered.iter().enumerate().filter(|(_, action)| {
        action.kind == PRIORITY_ACTIVATE_GEAR
            && action
                .subject
                .and_then(|handle| duel.visible_choice_entity(actor, handle))
                .is_some_and(|reference| reference.entity == source)
    });
    let (slot, _) = activations.next()?;
    if activations.next().is_some() {
        return None;
    }
    let input = single_selection(view.choice_schema()?, offered.len(), slot)?;
    let mut branch = session.clone();
    branch.submit(actor, request.request, &input).ok()?;
    for expected_actor in [actor, seat(actor.index() ^ 1)] {
        let SessionProgress::Choice(pass) = branch.advance().ok()? else {
            return None;
        };
        if pass.actor != expected_actor
            || !matches!(
                pass.phase,
                SessionPhase::Priority(PriorityPrompt::Choice { .. })
            )
        {
            return None;
        }
        let view = branch.observe(pass.actor)?;
        let offered = view.candidates()?;
        let mut passes = offered
            .iter()
            .enumerate()
            .filter(|(_, action)| action.kind == PRIORITY_PASS);
        let (position, _) = passes.next()?;
        if passes.next().is_some() {
            return None;
        }
        let selection = single_selection(view.choice_schema()?, offered.len(), position)?;
        branch.submit(pass.actor, pass.request, &selection).ok()?;
    }
    branch.advance().ok()?;
    let (after, _) = kernel_snapshot(&branch, index, symbols, window.mapping);
    if branch.duel().world().entity(source)?.orientation != EXHAUSTED
        || we_match(&target.snapshot, &after, window.mapping, None) != 0
        || target
            .snapshot
            .seats
            .iter()
            .zip(&after.seats)
            .any(|(expected, actual)| snapshot::observed_energy_diff(expected, actual) != 0)
    {
        return None;
    }
    Some(Choice {
        label: "verified_legend_token".into(),
        input_label: format!("{input:?}"),
        input,
    })
}

pub(super) fn resolve<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    schema: Option<ChoiceSchema>,
    candidate_count: usize,
    index: &CardIndex<'_>,
    symbols: &Symbols,
    window: ProbeWindow<'_>,
) -> Probe {
    if !branch_phase(request.phase) {
        return legend_token(session, request, index, symbols, &window)
            .map_or(Probe::NoMatch, Probe::Unique);
    }
    if candidate_count == 0 {
        return Probe::NoMatch;
    }
    if candidate_count > MAX_ACTIONS {
        return Probe::Incomplete;
    }
    let Some(schema) = schema else {
        return Probe::Incomplete;
    };
    let root = offered_inputs(schema, candidate_count);
    if root.is_empty() {
        return Probe::Incomplete;
    }
    let mut remaining = MAX_SUBMISSIONS;
    let mut hits = Vec::new();
    let mut uncertain = false;
    for (position, input) in root {
        let mut branch = session.clone();
        if branch
            .submit(request.actor, request.request, &input)
            .is_err()
        {
            continue;
        }
        match reaches_anchor(
            &mut branch,
            index,
            symbols,
            &window,
            &mut remaining,
            MAX_DEPTH,
        ) {
            Some(true) => hits.push((position, input)),
            Some(false) => {}
            None => uncertain = true,
        }
    }
    if hits.len() > 1 {
        return Probe::Ambiguous(hits.into_iter().map(|(index, _)| index).collect());
    }
    if uncertain {
        return Probe::Incomplete;
    }
    match hits.pop() {
        Some((slot, input)) => Probe::Unique(Choice {
            input_label: format!("{input:?}"),
            label: format!("unique_replay_anchor option {slot}"),
            input,
        }),
        None => Probe::NoMatch,
    }
}

fn reaches_anchor<R: RngSource + Clone>(
    session: &mut RiftboundSession<'_, R>,
    index: &CardIndex<'_>,
    symbols: &Symbols,
    window: &ProbeWindow<'_>,
    remaining: &mut usize,
    depth: usize,
) -> Option<bool> {
    *remaining = remaining.checked_sub(1)?;
    let progress = session.advance().ok()?;
    let (snapshot, _) = kernel_snapshot(session, index, symbols, window.mapping);
    let explicit_float = window.logs.iter().any(|entry| {
        entry.get("actionType").and_then(serde_json::Value::as_str)
            == Some("adjust_floating_resource")
    });
    let matched =
        window.targets.iter().rposition(|target| {
            we_match(&target.snapshot, &snapshot, window.mapping, None) == 0
                && (!explicit_float
                    || target.snapshot.seats.iter().zip(&snapshot.seats).all(
                        |(expected, actual)| snapshot::observed_energy_diff(expected, actual) == 0,
                    ))
        });
    let rest = matched.map_or(window.targets, |position| &window.targets[position + 1..]);
    if rest.is_empty() {
        return Some(true);
    }
    let followup = ProbeWindow {
        targets: rest,
        ..*window
    };
    let SessionProgress::Choice(request) = progress else {
        return Some(false);
    };
    let target = rest.first()?;
    if snapshot.turn > window.targets.last()?.snapshot.turn {
        return Some(false);
    }
    if depth == 0 {
        return None;
    }
    let view = session.observe(request.actor)?;
    let schema = view.choice_schema()?;
    let candidates = view.candidates()?;
    let intent = target.intent.and_then(|at| window.intents.get(at));
    let guided = choose_submission(
        session,
        index,
        request,
        Some(schema),
        candidates,
        &snapshot,
        &target.snapshot,
        &target.step.action_type,
        rest,
        window.mapping,
        intent,
        window.logs,
    );
    let options = match guided {
        Some(choice) => vec![(0, choice.input)],
        None if branch_phase(request.phase) && candidates.len() <= MAX_ACTIONS => {
            offered_inputs(schema, candidates.len())
        }
        None => return None,
    };
    if options.is_empty() {
        return None;
    }
    let mut uncertain = false;
    for (_, input) in options {
        let mut branch = session.clone();
        if branch
            .submit(request.actor, request.request, &input)
            .is_err()
        {
            continue;
        }
        match reaches_anchor(&mut branch, index, symbols, &followup, remaining, depth - 1) {
            Some(true) => return Some(true),
            Some(false) => {}
            None => uncertain = true,
        }
    }
    (!uncertain).then_some(false)
}

/// Limit speculative enumeration to ballots whose entire offered action set fits
/// in this probe. Complex ordered/multi-object decisions remain explicit gaps.
fn offered_inputs(schema: ChoiceSchema, count: usize) -> Vec<(usize, SessionInput)> {
    match schema {
        ChoiceSchema::Option
        | ChoiceSchema::Set { max: 1, .. }
        | ChoiceSchema::Ordered { max: 1, .. } => {
            let mut legal: Vec<_> = (0..count)
                .filter_map(|index| {
                    single_selection(schema, count, index).map(|input| (index, input))
                })
                .collect();
            if matches!(
                schema,
                ChoiceSchema::Set { min: 0, .. } | ChoiceSchema::Ordered { min: 0, .. }
            ) {
                legal.push((count, SessionInput::Set(Vec::new())));
            }
            legal
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NativeJournal;

    impl DecisionJournal for NativeJournal {
        type Proof = ();

        fn rejoin(&mut self) {}

        fn submit(
            &mut self,
            session: &mut RiftboundSession<'_, TapeRng>,
            request: SessionRequest,
            input: &SessionInput,
            _first: SeatId,
        ) -> Result<((), SessionProgress), String> {
            session
                .submit(request.actor, request.request, input)
                .map_err(|e| e.to_string())?;
            Ok(((), session.advance().map_err(|e| e.to_string())?))
        }
    }

    #[test]
    #[ignore = "requires RIFTATLAS_PACK and RIFTATLAS_REPLAYS with the public replay"]
    fn legend_token_requires_exhaust_and_exact_native_successor() {
        use std::{env, fs, path::PathBuf};

        let game = "GYP3RWV64XCC";
        let bytes = fs::read(env::var_os("RIFTATLAS_PACK").unwrap()).unwrap();
        let pack = Box::leak(Box::new(
            tcg_pack::game_pack::read_pack(bytes.leak()).unwrap(),
        ));
        let path = PathBuf::from(env::var_os("RIFTATLAS_REPLAYS").unwrap())
            .join(format!("{game}.replay.json"));
        let (replay, _) = riftatlas_import::recon::decode_replay_file(&path).unwrap();
        let run = |replay| {
            run_branch(
                game.into(),
                replay,
                pack,
                &DriverOptions {
                    max_decisions: 19,
                    verbose: false,
                },
                None,
                NativeJournal,
            )
            .unwrap()
        };
        let report = run(replay.clone());
        let activation = report
            .decisions_log
            .iter()
            .find(|d| d.chosen.as_deref() == Some("verified_legend_token"))
            .expect("recorded activation before Sand Soldier");
        assert_eq!(activation.target_raw, Some(22));
        let reached = &report.decisions_log[activation.decision + 2];
        assert_eq!(reached.matched_raw, Some(22));
        assert_eq!(reached.distance_after, Some(0));
        assert!(report.proofs.iter().all(|p| p.error.is_none()));
        for mismatch in ["legend", "energy", "score"] {
            let mut altered = replay.clone();
            let board = &mut altered.frames[22]
                .state
                .players
                .iter_mut()
                .find(|p| p.seat == 0)
                .unwrap()
                .board;
            match mismatch {
                "legend" => board.legend[0].exhausted = false,
                "energy" => board.floating_energy = Some(9),
                _ => board.score += 1,
            }
            let rejected = run(altered);
            assert_eq!(rejected.classification, "CONVERTER_GAP", "{mismatch}");
            assert_eq!(
                rejected.divergence.unwrap().target_raw,
                Some(22),
                "{mismatch}"
            );
            assert!(
                rejected
                    .decisions_log
                    .iter()
                    .all(|d| d.chosen.as_deref() != Some("verified_legend_token"))
            );
        }
    }

    #[test]
    fn bounded_probe_represents_optional_empty_and_rejects_partial_multi_sets() {
        assert_eq!(
            offered_inputs(ChoiceSchema::Set { min: 0, max: 1 }, 2),
            [
                (0, SessionInput::Set(vec![0])),
                (1, SessionInput::Set(vec![1])),
                (2, SessionInput::Set(vec![]))
            ]
        );
        assert!(offered_inputs(ChoiceSchema::Ordered { min: 1, max: 2 }, 2).is_empty());
    }
}
