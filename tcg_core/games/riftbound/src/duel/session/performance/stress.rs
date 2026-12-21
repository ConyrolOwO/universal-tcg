//! Varied tournament seeds with independent submission of each affected fee option.

use super::*;

const WAVES: [u64; 8] = [
    30_000, 100_000, 137_909, 290_537, 420_271, 650_011, 809_789, 974_069,
];

fn play_seed<'p>(
    workload: &Workload<'p>,
    pair: &Pair<'p>,
    seed: u64,
    checked_options: &mut usize,
) -> Result<(SeatId, usize)> {
    let mut session = workload.start_with_mulligans(pair, seed, [&[], &[]])?;
    let mut policy = Policy::default();
    let mut previous = None;
    for decision in 0..DECISION_LIMIT {
        let request = match session.advance() {
            Ok(SessionProgress::Finished { winner }) => return Ok((winner, decision)),
            Ok(SessionProgress::Choice(request)) => request,
            Err(error) => {
                return Err(format!("advance at {decision} after {previous:?}: {error}").into());
            }
        };
        if matches!(
            request.phase,
            SessionPhase::Priority(
                PriorityPrompt::SpellResources { .. }
                    | PriorityPrompt::OrderedStrike { .. }
                    | PriorityPrompt::TriggerFee { .. }
                    | PriorityPrompt::TriggerObjectFee { .. }
                    | PriorityPrompt::TriggerCostReplacement { .. }
            )
        ) {
            let view = session
                .observe(request.actor)
                .ok_or(BallotError::WrongSeat)?;
            let count = match request.phase {
                SessionPhase::Priority(PriorityPrompt::TriggerCostReplacement { .. }) => view
                    .death_replacement()
                    .ok_or(BallotError::StaleProjection)?
                    .1
                    .len(),
                _ if view.choice_schema() == Some(ChoiceSchema::Option) => {
                    view.candidates().ok_or(BallotError::StaleProjection)?.len()
                }
                // Multi-target groups are submitted together by the main policy.
                SessionPhase::Priority(PriorityPrompt::OrderedStrike { .. }) => 0,
                _ => return Err(BallotError::StaleProjection.into()),
            };
            for option in 0..u16::try_from(count)? {
                let mut fork = session.clone();
                fork.submit(
                    request.actor,
                    request.request,
                    &SessionInput::Option(option),
                )
                .and_then(|()| fork.advance().map(|_| ()))
                .map_err(|error| {
                    format!("branch option {option} at {decision} {request:?}: {error}")
                })?;
                *checked_options += 1;
            }
        }
        let (answer, action) = policy
            .answer(&session, request)
            .map_err(|error| format!("policy at {decision} {request:?}: {error}"))?;
        session
            .submit(request.actor, request.request, &answer)
            .map_err(|error| format!("submit {answer:?} at {decision} {request:?}: {error}"))?;
        previous = Some((request, action));
    }
    Err(format!("no terminal reached after {DECISION_LIMIT} decisions").into())
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK for the actual tournament lists"]
fn v136_tournament_native_session_stress() {
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();
    let mut failures = Vec::new();
    let mut completed = 0;
    let mut decisions = 0;
    let mut checked_options = 0;
    for base in WAVES {
        for pair in &workload.pairs {
            let seed = base + pair.seed;
            match play_seed(&workload, pair, seed, &mut checked_options) {
                Ok((_, played)) => {
                    completed += 1;
                    decisions += played;
                    if seed == 100_409 || seed == 31_186 {
                        println!(
                            "regression decks={:?} seed={seed} completed decisions={played}",
                            pair.names
                        );
                    }
                }
                Err(error) => failures.push(format!("{:?} seed={seed}: {error}", pair.names)),
            }
        }
    }
    println!(
        "stress matches={completed}/{} decisions={decisions} checked_branch_options={checked_options}",
        WAVES.len() * GAMES
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(completed, WAVES.len() * GAMES);
}
