//! Deterministic native workload using every tournament list and the session API.

use std::{
    cmp::Reverse,
    collections::BTreeMap,
    fs,
    hint::black_box,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use tcg_core::random::Xoshiro256PlusPlus;
use tcg_pack::{DeckSpec, PackBytes, read_pack};

use crate::{
    ballots::PriorityActionKind,
    legend_resources::LEGEND_RESOURCE_ACTION,
    resources::RuneActionKind,
    setup::{OpeningProgress, PreparedOpening},
};

use super::*;

#[path = "performance/audit.rs"]
mod audit;
#[path = "performance/batch2_ood.rs"]
mod batch2_ood;
#[path = "performance/batch3_ood.rs"]
mod batch3_ood;
#[path = "performance/batch4_ood.rs"]
mod batch4_ood;
#[path = "performance/batch5a_ood.rs"]
mod batch5a_ood;
#[path = "performance/batch5b_ood.rs"]
mod batch5b_ood;
#[path = "performance/batch6_ood.rs"]
mod batch6_ood;
#[path = "performance/determinization.rs"]
mod determinization;
#[path = "performance/ood.rs"]
mod ood;
#[path = "performance/stress.rs"]
mod stress;

const GAMES: usize = 36;
const DECISION_LIMIT: usize = 4096;
const OPEN_ACTIONS_PER_TURN: usize = 96;

type NativeSession<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

struct Pair<'p> {
    names: [String; 2],
    seed: u64,
    decks: [DeckSpec; 2],
    opening: PreparedOpening<'p>,
}

struct Workload<'p> {
    pack: &'p PackView<'p>,
    pairs: Vec<Pair<'p>>,
    rules: Arc<DuelRules<'p>>,
}

impl<'p> Workload<'p> {
    fn load(pack: &'p PackView<'p>, directory: &Path) -> Result<Self> {
        let mut paths = fs::read_dir(directory)?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.retain(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        });
        paths.sort_unstable();
        let decks = paths
            .into_iter()
            .map(|path| {
                let fixture: Value = serde_json::from_slice(&fs::read(&path)?)?;
                let name = fixture["deck_id"]
                    .as_str()
                    .ok_or("reference deck has no deck_id")?
                    .to_owned();
                if path.file_stem().is_none_or(|stem| stem != name.as_str()) {
                    return Err(format!("deck_id disagrees with fixture path: {path:?}").into());
                }
                let spec = serde_json::from_value::<DeckSpec>(fixture["deck"].clone())?;
                Ok((name, spec))
            })
            .collect::<Result<Vec<_>>>()?;
        if decks.len() != GAMES {
            return Err(format!("expected {GAMES} tournament decks, found {}", decks.len()).into());
        }
        let pairs = (0..GAMES)
            .map(|index| {
                let opponent = (index + 1) % GAMES;
                let (left, right) = (&decks[index], &decks[opponent]);
                Ok(Pair {
                    names: [left.0.clone(), right.0.clone()],
                    seed: (index * GAMES + opponent + 1) as u64,
                    decks: [left.1.clone(), right.1.clone()],
                    opening: PreparedOpening::new(pack, [&left.1, &right.1])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let zones = pairs[0]
            .opening
            .start(None, Xoshiro256PlusPlus::from_seed(0))?
            .zones();
        let rules = DuelRules::prepare(pack, zones)?;
        Ok(Self { pack, pairs, rules })
    }

    fn start(&self, pair: &Pair<'p>, seed: u64) -> Result<NativeSession<'p>> {
        self.start_with_mulligans(pair, seed, [&[2, 0], &[1]])
    }

    fn start_with_mulligans(
        &self,
        pair: &Pair<'p>,
        seed: u64,
        mulligans: [&[usize]; 2],
    ) -> Result<NativeSession<'p>> {
        let mut opening = pair
            .opening
            .start(None, Xoshiro256PlusPlus::from_seed(seed))?;
        for indices in mulligans {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                return Err("expected two tournament mulligans".into());
            };
            let view = opening.observe(actor).ok_or(BallotError::WrongSeat)?;
            let candidates = view.candidates().ok_or(BallotError::StaleProjection)?;
            let answer = indices
                .iter()
                .map(|&index| candidates.get(index).and_then(|action| action.subject))
                .collect::<Option<Vec<_>>>()
                .ok_or(BallotError::InvalidOption)?;
            opening.submit_mulligan(actor, request_id, &answer)?;
        }
        let entry = opening.into_beginning().ok_or("opening did not begin")?;
        Ok(RiftboundSession::new(Duel::from_prepared(
            self.pack,
            entry,
            Arc::clone(&self.rules),
        )?))
    }
}

#[derive(Default)]
struct Policy {
    turn: u32,
    opening_actions: usize,
}

impl Policy {
    fn answer<R: RngSource + Clone>(
        &mut self,
        session: &RiftboundSession<'_, R>,
        request: SessionRequest,
    ) -> Result<(SessionInput, Option<u16>)> {
        let view = session
            .observe(request.actor)
            .ok_or(BallotError::WrongSeat)?;
        if self.turn != view.turn {
            self.turn = view.turn;
            self.opening_actions = 0;
        }
        let (schema, candidates) = match request.phase {
            SessionPhase::Priority(PriorityPrompt::DeploymentPayment { .. }) => (
                ChoiceSchema::Option,
                view.deployment_payment()
                    .ok_or(BallotError::StaleProjection)?
                    .1
                    .len(),
            ),
            SessionPhase::Priority(
                PriorityPrompt::DeploymentCostReplacement { .. }
                | PriorityPrompt::SpellCostReplacement { .. }
                | PriorityPrompt::TriggerCostReplacement { .. }
                | PriorityPrompt::DeathReplacement { .. }
                | PriorityPrompt::CombatDeathReplacement { .. },
            ) => (
                ChoiceSchema::Option,
                view.death_replacement()
                    .ok_or(BallotError::StaleProjection)?
                    .1
                    .len(),
            ),
            _ => (
                view.choice_schema().ok_or(BallotError::StaleProjection)?,
                view.candidates().ok_or(BallotError::StaleProjection)?.len(),
            ),
        };

        let mut selected_kind = None;
        let answer = match schema {
            ChoiceSchema::Option
                if matches!(
                    request.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ) =>
            {
                let bounded = self.opening_actions >= OPEN_ACTIONS_PER_TURN;
                let (index, action) = view
                    .candidates()
                    .ok_or(BallotError::StaleProjection)?
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, action)| {
                        Reverse(rank(session.duel(), request.actor, action, bounded))
                    })
                    .ok_or(BallotError::InvalidOption)?;
                self.opening_actions += 1;
                selected_kind = Some(action.kind);
                SessionInput::Option(u16::try_from(index)?)
            }
            ChoiceSchema::Option if candidates > 0 => {
                selected_kind = view
                    .candidates()
                    .and_then(|actions| actions.first())
                    .map(|action| action.kind);
                SessionInput::Option(0)
            }
            ChoiceSchema::Option => return Err(BallotError::InvalidOption.into()),
            ChoiceSchema::Set { min, max } | ChoiceSchema::Ordered { min, max } => {
                let available = u16::try_from(candidates)?.min(max);
                if min > available {
                    return Err(BallotError::InvalidOption.into());
                }
                let count = if matches!(request.phase, SessionPhase::Move) {
                    available
                } else {
                    min
                };
                SessionInput::Set((0..count).collect())
            }
            ChoiceSchema::Allocate {
                budget,
                min_each,
                max_each,
                allow_unused,
            } => {
                let Some((_, Decision::Effect(ballot))) = &session.pending else {
                    return Err(BallotError::StaleProjection.into());
                };
                let ChoiceKind::Allocation { candidates, .. } = &ballot.request.kind else {
                    return Err(BallotError::StaleProjection.into());
                };
                let minimum = min_each
                    .checked_mul(i32::try_from(candidates.len())?)
                    .ok_or(BallotError::InvalidOption)?;
                let mut remaining = budget
                    .checked_sub(minimum)
                    .filter(|&amount| amount >= 0)
                    .ok_or(BallotError::InvalidOption)?;
                let mut selected = Vec::with_capacity(candidates.len());
                for &candidate in candidates {
                    let extra = remaining.min(max_each - min_each);
                    selected.push((candidate, min_each + extra));
                    remaining -= extra;
                }
                if remaining != 0 && !allow_unused {
                    return Err(BallotError::InvalidOption.into());
                }
                SessionInput::Vm(ChoiceAnswer::Allocation(selected))
            }
        };
        Ok((answer, selected_kind))
    }
}

fn rank<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    actor: SeatId,
    action: &CandidateAction,
    bounded: bool,
) -> i16 {
    use PriorityActionKind as Action;

    let kind = action.kind;
    if kind == Action::EndTurn as u16 || kind == Action::Pass as u16 {
        return if bounded { 200 } else { 20 };
    }
    let field = duel
        .battlefield_control()
        .iter()
        .find(|field| u16::from(field.site.0) == action.aux);
    match kind {
        k if k == Action::Move as u16 => match field {
            Some(field) if field.controller.is_none() => 125,
            Some(field) if field.controller != Some(actor) => 120,
            Some(_) => 36,
            None => 10,
        },
        k if k == Action::PlayUnit as u16 => 100 + i16::from(field.is_some()),
        k if k == Action::PlayGear as u16 => 85,
        k if k == Action::ActivateGear as u16 => 80,
        k if k == Action::PlaySpell as u16 => 75,
        k if k == Action::Hide as u16 => 55,
        LEGEND_RESOURCE_ACTION => 50,
        k if k == RuneActionKind::Exhaust as u16 => 40,
        k if k == RuneActionKind::Recycle as u16 => 15,
        _ => 0,
    }
}

#[derive(Default)]
struct Counts {
    decisions: usize,
    windows: BTreeMap<&'static str, usize>,
    actions: BTreeMap<u16, usize>,
}

fn window_name(phase: SessionPhase) -> &'static str {
    match phase {
        SessionPhase::Priority(PriorityPrompt::Choice { .. }) => "open_priority",
        SessionPhase::Priority(_) => "typed_priority",
        SessionPhase::Move => "move_units",
        SessionPhase::TriggerOrder => "trigger_order",
        SessionPhase::TriggerOptional => "trigger_optional",
        SessionPhase::Combat => "combat_assignment",
        SessionPhase::Effect => "effect",
    }
}

fn play(session: &mut NativeSession<'_>, counts: &mut Counts) -> Result<SeatId> {
    let (winner, _) = drive(session, |request, action| {
        *counts
            .windows
            .entry(window_name(request.phase))
            .or_default() += 1;
        if let Some(kind) = action {
            *counts.actions.entry(kind).or_default() += 1;
        }
        counts.decisions += 1;
    })?;
    Ok(winner)
}

fn drive(
    session: &mut NativeSession<'_>,
    mut report: impl FnMut(SessionRequest, Option<u16>),
) -> Result<(SeatId, usize)> {
    let mut policy = Policy::default();
    let mut last = None;
    for decision in 0..DECISION_LIMIT {
        let request = match session.advance() {
            Ok(SessionProgress::Finished { winner }) => return Ok((winner, decision)),
            Ok(SessionProgress::Choice(request)) => request,
            Err(error) => {
                return Err(
                    format!("advance at decision {decision}, after {last:?}: {error}").into(),
                );
            }
        };
        let (answer, action) = policy
            .answer(session, request)
            .map_err(|error| format!("policy at decision {decision}, {request:?}: {error}"))?;
        session
            .submit(request.actor, request.request, &answer)
            .map_err(|error| {
                format!("submit at decision {decision}, {request:?}, answer {answer:?}: {error}")
            })?;
        report(request, action);
        last = Some((request, answer, action));
    }
    Err(format!("no terminal result after {DECISION_LIMIT} native decisions").into())
}

fn tournament_pack_bytes() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("set TCG_RIFTBOUND_V136_PACK");
    let bytes = fs::read(path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn tournament_decks() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament")
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK for the actual tournament lists"]
fn v136_tournament_native_full_session_smoke() {
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();

    let mut wins = [0; 2];
    let mut failures = 0;
    for pair in &workload.pairs {
        let mut session = match workload.start(pair, pair.seed) {
            Ok(session) => session,
            Err(error) => {
                failures += 1;
                println!(
                    "{}",
                    json!({"decks": pair.names, "seed": pair.seed, "error": format!("opening: {error}")})
                );
                continue;
            }
        };
        let mut counts = Counts::default();
        let result = play(&mut session, &mut counts);
        let turn = session.duel().turn();
        let points = [0, 1].map(|index| turn.scores().points(SeatId::new(index).unwrap()).unwrap());
        let mut row = json!({
            "decks": pair.names, "seed": pair.seed, "turn": turn.turn(), "points": points,
            "phase": format!("{:?}", turn.phase()), "window": format!("{:?}", turn.priority().window()),
            "decisions": counts.decisions, "windows": counts.windows, "action_kinds": counts.actions,
        });
        match result {
            Ok(winner) => {
                wins[usize::from(winner.index())] += 1;
                row["winner"] = json!(winner.index());
            }
            Err(error) => {
                failures += 1;
                row["error"] = json!(error.to_string());
            }
        }
        println!("{row}");
    }
    println!(
        "{}",
        json!({"games": GAMES, "native_wins": wins, "failures": failures})
    );
    assert_eq!(failures, 0, "see match-specific failure rows");
    assert_eq!(wins.into_iter().sum::<usize>(), GAMES);
}

const THROUGHPUT_SAMPLES: usize = 5;
const ROUNDS_PER_SAMPLE: usize = 12;
const MIN_GAMES_PER_SECOND: f64 = 500.0;
const CLONE_SAMPLES: usize = 9;
const CLONES_PER_SAMPLE: usize = 8192;
const MAX_CLONE_US: f64 = 5.0;

fn throughput_round(workload: &Workload<'_>) -> (usize, [usize; 2]) {
    let mut decisions = 0;
    let mut wins = [0; 2];
    for pair in &workload.pairs {
        let mut session = workload.start(pair, pair.seed).unwrap();
        let (winner, played) = drive(&mut session, |_, _| {}).unwrap();
        decisions += played;
        wins[usize::from(winner.index())] += 1;
        black_box(session);
    }
    (decisions, wins)
}

#[test]
#[ignore = "run with --release, one CPU and TCG_RIFTBOUND_V136_PACK"]
fn v136_tournament_release_session_throughput() {
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();
    let warmup = throughput_round(&workload);
    let games_per_sample = GAMES * ROUNDS_PER_SAMPLE;
    let mut rates = [0.0; THROUGHPUT_SAMPLES];
    for (index, rate) in rates.iter_mut().enumerate() {
        let mut decisions = 0;
        let mut wins = [0; 2];
        let started = Instant::now();
        for _ in 0..ROUNDS_PER_SAMPLE {
            let (played, per_round) = throughput_round(&workload);
            decisions += played;
            for (wins, per_round) in wins.iter_mut().zip(per_round) {
                *wins += per_round;
            }
        }
        let seconds = started.elapsed().as_secs_f64();
        *rate = games_per_sample as f64 / seconds;
        assert_eq!(decisions, warmup.0 * ROUNDS_PER_SAMPLE);
        assert_eq!(wins, warmup.1.map(|wins| wins * ROUNDS_PER_SAMPLE));
        println!(
            "throughput_sample={} games={games_per_sample} decisions={decisions} seconds={seconds:.6} games_per_second={rate:.2} wins={wins:?}",
            index + 1
        );
    }
    rates.sort_by(f64::total_cmp);
    let median = rates[THROUGHPUT_SAMPLES / 2];
    println!(
        "throughput_games={} warmup_games={GAMES} median_games_per_second={median:.2} min_games_per_second={:.2} max_games_per_second={:.2}",
        games_per_sample * THROUGHPUT_SAMPLES,
        rates[0],
        rates[THROUGHPUT_SAMPLES - 1]
    );
    assert!(
        median >= MIN_GAMES_PER_SECOND,
        "release throughput {median:.2} < {MIN_GAMES_PER_SECOND:.0} games/s"
    );
}

fn clone_samples(duel: &Duel<'_, Xoshiro256PlusPlus>) -> [f64; CLONE_SAMPLES] {
    const BATCH: usize = 64;
    let mut copies = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        black_box(black_box(duel).clone());
    }
    let mut samples = [0.0; CLONE_SAMPLES];
    for sample in &mut samples {
        let mut elapsed = Duration::ZERO;
        for _ in 0..CLONES_PER_SAMPLE / BATCH {
            let started = Instant::now();
            for _ in 0..BATCH {
                copies.push(black_box(black_box(duel).clone()));
            }
            elapsed += started.elapsed();
            copies.clear();
        }
        *sample = elapsed.as_secs_f64() * 1e6 / CLONES_PER_SAMPLE as f64;
    }
    samples.sort_by(f64::total_cmp);
    samples
}

fn project_first_main(session: &mut NativeSession<'_>) -> Result<()> {
    let mut policy = Policy::default();
    for _ in 0..DECISION_LIMIT {
        let SessionProgress::Choice(request) = session.advance()? else {
            return Err("duel ended before the first Main priority".into());
        };
        if matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) && matches!(session.duel().turn().priority().window(), Window::Main(_))
        {
            return Ok(());
        }
        let (answer, _) = policy.answer(session, request)?;
        session.submit(request.actor, request.request, &answer)?;
    }
    Err("no first Main priority within the decision limit".into())
}

#[test]
#[ignore = "run with --release, one CPU and TCG_RIFTBOUND_V136_PACK"]
fn v136_tournament_release_duel_clone() {
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();
    let mut min_median = f64::INFINITY;
    let mut max_median = 0.0_f64;
    let mut max_sample = 0.0_f64;
    for pair in &workload.pairs {
        let mut session = workload.start(pair, pair.seed).unwrap();
        let beginning = clone_samples(session.duel());
        project_first_main(&mut session).unwrap();
        let main = clone_samples(session.duel());
        for (state, samples) in [("beginning", beginning), ("projected_main", main)] {
            let median = samples[CLONE_SAMPLES / 2];
            min_median = min_median.min(median);
            max_median = max_median.max(median);
            max_sample = max_sample.max(samples[CLONE_SAMPLES - 1]);
            println!(
                "clone seed={} state={state} median_us={median:.3} max_sample_us={:.3}",
                pair.seed,
                samples[CLONE_SAMPLES - 1]
            );
        }
    }
    println!(
        "clone_pairs={GAMES} states_per_pair=2 samples_per_state={CLONE_SAMPLES} clones_per_sample={CLONES_PER_SAMPLE} total_timed_clones={} min_median_us={min_median:.3} max_median_us={max_median:.3} max_sample_us={max_sample:.3} inline_bytes={}",
        GAMES * 2 * CLONE_SAMPLES * CLONES_PER_SAMPLE,
        size_of::<Duel<'static, Xoshiro256PlusPlus>>()
    );
    assert!(
        max_median <= MAX_CLONE_US,
        "release clone median {max_median:.3} > {MAX_CLONE_US:.0} µs"
    );
}
