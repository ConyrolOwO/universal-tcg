//! Deterministic native workload using every tournament list and the session API.

use std::{
    cmp::Reverse,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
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

const GAMES: usize = 36;
const DECISION_LIMIT: usize = 4096;
const OPEN_ACTIONS_PER_TURN: usize = 96;

type NativeSession<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

struct Pair<'p> {
    names: [String; 2],
    seed: u64,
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
        let mut opening = pair
            .opening
            .start(None, Xoshiro256PlusPlus::from_seed(seed))?;
        for indices in [&[2, 0][..], &[1][..]] {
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
    fn answer(
        &mut self,
        session: &NativeSession<'_>,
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

fn rank(duel: &MatchDuel<'_>, actor: SeatId, action: &CandidateAction, bounded: bool) -> i16 {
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

type MatchDuel<'p> = Duel<'p, Xoshiro256PlusPlus>;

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
    let mut policy = Policy::default();
    let mut last = None;
    for decision in 0..DECISION_LIMIT {
        let request = match session.advance() {
            Ok(SessionProgress::Finished { winner }) => return Ok(winner),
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
        *counts
            .windows
            .entry(window_name(request.phase))
            .or_default() += 1;
        if let Some(kind) = action {
            *counts.actions.entry(kind).or_default() += 1;
        }
        counts.decisions += 1;
        last = Some((request, answer, action));
    }
    Err(format!("no terminal result after {DECISION_LIMIT} native decisions").into())
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK for the actual tournament lists"]
fn v136_tournament_native_full_session_smoke() {
    let pack_path = std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap();
    let bytes = fs::read(pack_path).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let decks = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../decks/reference/tournament");
    let workload = Workload::load(&pack, &decks).unwrap();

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
