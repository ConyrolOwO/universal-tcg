use std::{fs, hint::black_box, time::Instant};

use tcg_core::random::Xoshiro256PlusPlus;
use tcg_ir::vm::{ChoiceKind, TargetBindings};
use tcg_pack::game_pack::{PackBytes, read_pack};

use crate::{
    ballots::PriorityActionKind,
    combat::{
        AssignmentAnswer, AssignmentChoice, AssignmentRules, Combat, CombatCatalog, CombatProgress,
    },
    combat_apply::OrdinaryCombat,
    movement::{MoveCommit, ShowdownStart},
    scoring::UnitScoringKind,
    setup::{Opening, OpeningProgress, PreparedOpening},
    turn::TurnPhase,
};

use super::*;

type Match<'p> = Duel<'p, Xoshiro256PlusPlus>;

const A: SeatId = match SeatId::new(0) {
    Some(seat) => seat,
    None => unreachable!(),
};

const B: SeatId = match SeatId::new(1) {
    Some(seat) => seat,
    None => unreachable!(),
};

const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;
const TRIALS: usize = 512;

fn standard_route(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

#[derive(Default)]
struct Counts {
    turns: u32,
    choices: usize,
    deployments: usize,
    movements: usize,
    combats: usize,
    results: [usize; 2],
}

fn start<'p>(
    pack: &PackView<'p>,
    deck: &tcg_pack::DeckSpec,
    seed: u64,
    prepared: Option<(&PreparedOpening<'p>, &Arc<DuelRules<'p>>)>,
) -> Match<'p> {
    let first = if seed.is_multiple_of(2) { A } else { B };
    let rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut opening = if let Some((decks, _)) = prepared {
        decks.start(Some(first), rng).unwrap()
    } else {
        Opening::new(pack, [deck, deck], Some(first), rng).unwrap()
    };
    for _ in 0..2 {
        let OpeningProgress::Mulligan {
            actor, request_id, ..
        } = opening.advance()
        else {
            panic!("the opening must offer both mulligans");
        };
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    let entry = opening.into_beginning().unwrap();
    if let Some((_, rules)) = prepared {
        Duel::from_prepared(pack, entry, Arc::clone(rules)).unwrap()
    } else {
        Duel::from_opening(pack, entry).unwrap()
    }
}

fn pass_choice(duel: &mut Match<'_>, actor: SeatId, counts: &mut Counts) {
    let PriorityPrompt::Choice {
        request,
        actor: offered,
    } = duel.open_priority(standard_route, &[]).unwrap()
    else {
        panic!("expected a pass option");
    };
    assert_eq!(actor, offered);
    let index = duel
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|choice| choice.kind == PriorityActionKind::Pass as u16)
        .unwrap();
    counts.choices += 1;
    assert!(matches!(
        duel.submit_priority(
            actor,
            PriorityResponse {
                request,
                option: u16::try_from(index).unwrap()
            },
            standard_route
        )
        .unwrap(),
        PrioritySubmission::Passed(_),
    ));
}

fn through_chain(duel: &mut Match<'_>, counts: &mut Counts) {
    loop {
        if !duel.pending_triggers().is_empty() {
            duel.begin_trigger_placement().unwrap();
            loop {
                let Some(index) = duel.trigger_placement_options().next() else {
                    break;
                };
                let pending = &duel.pending_triggers()[index];
                let spec = duel.rules.triggers.declaration(pending).unwrap();
                assert!(spec.targets.is_empty() && spec.finalization_cost.is_none());
                let chooser = pending.chooser;
                let accepted = !pending.optional;
                duel.place_trigger(
                    chooser,
                    index,
                    Announcement {
                        accepted,
                        targets: TargetBindings::new(),
                        payment: None,
                    },
                )
                .unwrap();
            }
            duel.finish_trigger_placement().unwrap();
        }
        match duel.turn.priority().window() {
            Window::SpellPriority(actor) | Window::ShowdownFocus(actor) => {
                pass_choice(duel, actor, counts)
            }
            Window::ReadyToResolve(_) => {
                duel.begin_chain_resolution(FIZZLE).unwrap();
            }
            Window::Resolving(_) => match duel.advance_effect(64).unwrap() {
                ChainProgress::Effect(Progress::Running) | ChainProgress::CleaningUp { .. } => {}
                ChainProgress::Effect(Progress::NeedChoice(ballot)) => {
                    let answer = match ballot.request.kind {
                        ChoiceKind::Modes { candidates } => ChoiceAnswer::Mode(candidates[0]),
                        ChoiceKind::Entity { candidates, .. } => {
                            ChoiceAnswer::Entities(vec![candidates[0]])
                        }
                        ChoiceKind::Entities {
                            mut candidates,
                            min,
                            ..
                        }
                        | ChoiceKind::Ordered {
                            mut candidates,
                            min,
                            ..
                        } => {
                            candidates.truncate(usize::from(min));
                            ChoiceAnswer::Entities(candidates)
                        }
                        ChoiceKind::Allocation { .. } => panic!("unexpected effect allocation"),
                    };
                    counts.choices += 1;
                    duel.resume_effect(ballot.ticket, ballot.request.player, &answer)
                        .unwrap();
                }
                progress => panic!("unhandled continuation in baseline policy: {progress:?}"),
            },
            Window::CleaningUp(id) => {
                duel.finish_chain_cleanup(id).unwrap();
            }
            _ => return,
        }
    }
}

fn finish_showdown(duel: &mut Match<'_>, counts: &mut Counts) {
    let showdown = duel.turn.priority().showdown().unwrap();
    let site = showdown.battlefield;
    let attacker = showdown.attacker;
    let previous_controller = duel
        .fields
        .iter()
        .find(|field| field.site == site)
        .unwrap()
        .controller;
    let view = duel.view();
    let catalog = CombatCatalog::from_archive(duel.pack).unwrap();
    let unit_type = pack_symbol(duel.pack, "card_type", "unit").unwrap();
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let damage = pack_symbol(duel.pack, "counter", "damage").unwrap();
    let roster = view
        .zone_members(site)
        .unwrap()
        .into_iter()
        .filter(|&entity| view.has_card_type(entity, unit_type) == Some(true))
        .map(|entity| {
            let print = catalog.read(view.card_definition(entity).unwrap()).unwrap();
            let mut unit = print
                .unit_with_base(
                    entity,
                    view.controller(entity).unwrap(),
                    attacker,
                    u32::try_from(view.counter(entity, damage).unwrap_or(0).max(0)).unwrap(),
                    u32::try_from(view.derived_stat(entity, might).unwrap().max(0)).unwrap(),
                )
                .unwrap();
            unit.contributes = duel.can_assign_combat_damage(entity).unwrap();
            unit
        })
        .collect::<Vec<_>>();
    let contested = roster.iter().any(|unit| unit.controller == attacker)
        && roster.iter().any(|unit| unit.controller != attacker);
    if contested {
        counts.combats += 1;
        let rules = AssignmentRules::default();
        let mut combat = Combat::new(
            attacker,
            previous_controller,
            true,
            roster.iter().copied(),
            rules,
        )
        .unwrap();
        let outcome = loop {
            match combat.advance().unwrap() {
                CombatProgress::Resolved(outcome) => break outcome,
                CombatProgress::Awaiting(request) => {
                    let answer = match &request.choice {
                        AssignmentChoice::Priority { options, .. } => {
                            AssignmentAnswer::Priority(options[0])
                        }
                        AssignmentChoice::Allocate(options) => {
                            AssignmentAnswer::Allocate(options[0])
                        }
                        AssignmentChoice::OverflowTarget(options) => {
                            AssignmentAnswer::OverflowTarget(options[0])
                        }
                        AssignmentChoice::OverflowAmount { max, .. } => {
                            AssignmentAnswer::OverflowAmount(*max)
                        }
                    };
                    counts.choices += 1;
                    let (seat, id) = (request.seat, request.id);
                    combat.submit(seat, id, answer).unwrap();
                }
            }
        };
        let receipt = duel
            .apply_combat(
                CombatInput {
                    showdown: ShowdownStart {
                        battlefield: site,
                        attacker,
                        previous_controller,
                        combat: true,
                    },
                    roster: &roster,
                    outcome,
                    rules,
                },
                &OrdinaryCombat,
            )
            .unwrap();
        duel.capture_combat_deaths(&receipt).unwrap();
        through_chain(duel, counts);
        duel.combat_victory(&receipt).unwrap();
        through_chain(duel, counts);
    }
    if let Some(conquer) = duel.update_showdown_control().unwrap().conquer {
        duel.score(conquer, score_policy()).unwrap();
        through_chain(duel, counts);
    }
    if duel.turn.priority().window() != Window::Ended {
        duel.finish_showdown().unwrap();
        through_chain(duel, counts);
    }
}

fn score_policy() -> ScorePolicy {
    ScorePolicy {
        threshold: NonZeroU32::new(8).unwrap(),
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    }
}

fn baseline_unit(duel: &Match<'_>, actor: SeatId, action: &CandidateAction) -> bool {
    let Some(source) = action.subject.and_then(|handle| {
        duel.entry.observers[usize::from(actor.index())].resolve_handle(duel.world(), handle)
    }) else {
        return false;
    };
    let definition = duel.world().resolve_entity(source).unwrap().definition;
    let card = &duel.pack.cards[definition.0 as usize];
    let slug = duel.pack.strings[card.card_id.to_native() as usize].as_str();
    matches!(
        slug,
        "riftbound:lonely-poro"
            | "riftbound:mournful-witness"
            | "riftbound:mutated-mouser"
            | "riftbound:stalwart-poro"
            | "riftbound:watchful-sentry"
    )
}

fn main_choice(
    duel: &mut Match<'_>,
    actor: SeatId,
    played: bool,
    moved: bool,
    rng: &mut Xoshiro256PlusPlus,
    counts: &mut Counts,
) -> PrioritySubmission {
    let PriorityPrompt::Choice {
        request,
        actor: offered,
    } = duel.open_priority(standard_route, &[]).unwrap()
    else {
        panic!("Main must offer a choice to {actor:?}");
    };
    assert_eq!(actor, offered);
    let base = duel.zones().owned(actor, SeatZone::Base).unwrap();
    let view = duel.observe(actor).unwrap();
    let candidates = view.candidates().unwrap();
    let start = (rng.next_u64().unwrap() as usize) % candidates.len();
    let mut play = None;
    let mut movement = None;
    let mut end = None;
    for index in (start..candidates.len()).chain(0..start) {
        let candidate = &candidates[index];
        if !played
            && candidate.kind == PriorityActionKind::PlayUnit as u16
            && candidate.aux == u16::from(base.0)
            && candidate.flags == 0
            && baseline_unit(duel, actor, candidate)
        {
            play.get_or_insert(index);
        }
        if !moved
            && candidate.kind == PriorityActionKind::Move as u16
            && duel.fields.iter().any(|field| {
                u16::from(field.site.0) == candidate.aux && field.controller != Some(actor)
            })
        {
            movement.get_or_insert(index);
        }
        if candidate.kind == PriorityActionKind::EndTurn as u16 {
            end = Some(index);
        }
    }
    let index = play.or(movement).or(end).unwrap();
    counts.choices += 1;
    duel.submit_priority(
        actor,
        PriorityResponse {
            request,
            option: u16::try_from(index).unwrap(),
        },
        standard_route,
    )
    .unwrap()
}

fn simulate(duel: &mut Match<'_>, seed: u64, counts: &mut Counts) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x8f06_9134_cadf_275b);
    while duel.turn.phase() != TurnPhase::Finished {
        assert!(duel.turn.turn() <= 200, "seed {seed} did not complete");
        counts.turns += 1;
        let actor = duel.turn.active();
        if duel.turn.turn() != 1 {
            duel.awaken(false).unwrap();
        }
        duel.capture_beginning().unwrap();
        through_chain(duel, counts);
        for field in duel.fields {
            if field.controller == Some(actor) {
                duel.score(
                    BattlefieldScore {
                        actor,
                        site: field.site,
                        kind: UnitScoringKind::Hold,
                    },
                    score_policy(),
                )
                .unwrap();
                through_chain(duel, counts);
            }
        }
        duel.finish_beginning().unwrap();
        if duel.turn.phase() == TurnPhase::Finished {
            break;
        }
        duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
        duel.draw_for_turn().unwrap();
        through_chain(duel, counts);
        if duel.turn.phase() == TurnPhase::Finished {
            break;
        }
        duel.finish_draw().unwrap();
        let mut played = false;
        let mut moved = false;
        loop {
            through_chain(duel, counts);
            match duel.turn.priority().window() {
                Window::FinishShowdown => finish_showdown(duel, counts),
                Window::Ended => break,
                Window::Main(_) => {
                    match main_choice(duel, actor, played, moved, &mut rng, counts) {
                        PrioritySubmission::Deployment(_) => {
                            counts.deployments += 1;
                            played = true;
                        }
                        PrioritySubmission::Move(mut choice) => {
                            let index =
                                (rng.next_u64().unwrap() as usize) % choice.candidates().len();
                            let MoveCommit::Applied(receipt) = duel
                                .commit_move(
                                    &mut choice,
                                    &[u16::try_from(index).unwrap()],
                                    standard_route,
                                )
                                .unwrap()
                            else {
                                panic!("the selected group must move")
                            };
                            counts.movements += 1;
                            moved = true;
                            duel.capture_moved(receipt).unwrap();
                            through_chain(duel, counts);
                            duel.open_move_showdown(receipt, false).unwrap();
                        }
                        PrioritySubmission::EndTurn => break,
                        _ => panic!("baseline policy selected a non-ordinary action"),
                    }
                }
                window => panic!("unhandled match window {window:?}"),
            }
        }
        if duel.turn.phase() != TurnPhase::Finished {
            through_chain(duel, counts);
            duel.finish_ending().unwrap();
        }
    }
    counts.results[usize::from(duel.turn.winner().unwrap().index())] += 1;
}

#[test]
#[ignore = "single-worker optimized throughput baseline with the frozen editorial candidate"]
fn v136_release_full_duel_baseline() {
    if let Some(path) = std::env::var_os("TCG_PERF_START_BARRIER") {
        let cutoff = Instant::now() + std::time::Duration::from_secs(20);
        while !std::path::Path::new(&path).exists() {
            assert!(
                Instant::now() < cutoff,
                "CPU-affinity launcher did not release the test"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_SETUP_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let deck = crate::setup::tests::deck();
    let decks = PreparedOpening::new(&pack, [&deck, &deck]).unwrap();
    let zones = decks
        .start(Some(A), Xoshiro256PlusPlus::from_seed(0))
        .unwrap()
        .zones();
    let rules = DuelRules::prepare(&pack, zones).unwrap();
    let prepared = std::env::var_os("TCG_PERF_REBUILD_RULES")
        .is_none()
        .then_some((&decks, &rules));
    println!("reuse_validated_opening_and_rules={}", prepared.is_some());
    let mut warm = Counts::default();
    for seed in 1..=16 {
        simulate(&mut start(&pack, &deck, seed, prepared), seed, &mut warm);
    }
    let mut baseline = Counts::default();
    let started = Instant::now();
    let mut setup_time = std::time::Duration::ZERO;
    for seed in 1..=TRIALS as u64 {
        let before_setup = Instant::now();
        let mut duel = start(&pack, &deck, seed, prepared);
        setup_time += before_setup.elapsed();
        simulate(&mut duel, seed, &mut baseline);
        black_box(duel);
    }
    let elapsed = started.elapsed();
    let match_seconds = (elapsed - setup_time).as_secs_f64();
    println!(
        "setup_seconds={:.6} match_seconds={match_seconds:.6} games_per_sec_excluding_setup={:.2}",
        setup_time.as_secs_f64(),
        TRIALS as f64 / match_seconds,
    );
    assert_eq!(baseline.results.iter().sum::<usize>(), TRIALS);
    assert!(baseline.combats > 0 && baseline.movements > 0 && baseline.deployments > 0);
    println!(
        "games={TRIALS} seconds={:.6} games_per_sec={:.2} turns={} choices={} deployments={} moves={} combats={} winners={:?} duel_bytes={} observation_bytes={} world_bytes={}",
        elapsed.as_secs_f64(),
        TRIALS as f64 / elapsed.as_secs_f64(),
        baseline.turns,
        baseline.choices,
        baseline.deployments,
        baseline.movements,
        baseline.combats,
        baseline.results,
        size_of::<Match<'static>>(),
        size_of::<DuelObservation<'static>>(),
        size_of::<WorldState>(),
    );
}
