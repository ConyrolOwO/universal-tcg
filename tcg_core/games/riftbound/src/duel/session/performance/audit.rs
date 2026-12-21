//! Checkpoint, parallel replay, and private-information audits for the tournament workload.

use std::thread;

use tcg_core::{
    EntityId, IncarnationChange, Location,
    observation::{ActionSpec, Ballot as ProjectionBallot, entity_visible_to},
    random::{shuffle, uniform_below},
};

use super::*;
use crate::setup::SeatZone;

const WORKERS: usize = 4;
const CHECKPOINTS: [usize; 3] = [0, 23, 67];
const SEATS: [SeatId; 2] = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];

type Observations = [Vec<u8>; 2];

#[derive(Eq, PartialEq)]
struct DecisionTrace {
    request: SessionRequest,
    observations: Observations,
    answer: SessionInput,
    rng: [u8; 32],
}

#[derive(Eq, PartialEq)]
struct MatchTrace {
    decisions: Vec<DecisionTrace>,
    winner: SeatId,
    observations: Observations,
    world: Vec<u8>,
    rng: [u8; 32],
}

fn with_workload<T>(check: impl FnOnce(&Workload<'_>) -> T) -> T {
    let raw = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut bytes = PackBytes::with_capacity(raw.len());
    bytes.extend_from_slice(&raw);
    let pack = read_pack(&bytes).unwrap();
    let decks = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament");
    check(&Workload::load(&pack, &decks).unwrap())
}

fn observations<R: RngSource + Clone>(session: &RiftboundSession<'_, R>) -> Result<Observations> {
    Ok([
        checkpoint::observation_bytes(session, SEATS[0])?,
        checkpoint::observation_bytes(session, SEATS[1])?,
    ])
}

fn match_trace<'p>(
    workload: &Workload<'p>,
    pair: &Pair<'p>,
    audit_checkpoints: bool,
) -> Result<MatchTrace> {
    let mut session = workload.start(pair, pair.seed)?;
    let origin = checkpoint::MatchOrigin {
        decks: pair.decks.clone(),
        first: None,
        random: checkpoint::CheckpointRandom::Seed(pair.seed),
        mulligans: [vec![2, 0], vec![1]],
    };
    let mut journal = Vec::new();
    let mut policy = Policy::default();
    let mut decisions = Vec::new();
    let mut restored = 0;
    for index in 0..DECISION_LIMIT {
        let request = match session.advance()? {
            SessionProgress::Choice(request) => request,
            SessionProgress::Finished { winner } => {
                if audit_checkpoints && restored != CHECKPOINTS.len() {
                    return Err(format!("only restored {restored} pending choices").into());
                }
                return Ok(MatchTrace {
                    decisions,
                    winner,
                    observations: observations(&session)?,
                    world: session
                        .duel()
                        .world()
                        .snapshot(checkpoint::identity(workload.pack))?,
                    rng: session.duel().rng().to_le_bytes(),
                });
            }
        };
        let view = observations(&session)?;
        let rng = session.duel().rng().to_le_bytes();
        let (answer, _) = policy.answer(&session, request)?;
        if audit_checkpoints && CHECKPOINTS.contains(&index) {
            let saved = checkpoint::save(workload.pack, &session, &origin, &journal)?;
            let mut resumed = checkpoint::restore(workload.pack, &saved)?;
            assert_eq!(resumed.request(request.actor), Some(request));
            assert!(
                observations(&resumed)? == view,
                "seed {}, checkpoint {index}",
                pair.seed
            );
            assert!(checkpoint::save(workload.pack, &resumed, &origin, &journal)? == saved);
            let mut resumed_journal = journal.clone();
            checkpoint::submit_journaled(&mut resumed, request, &answer, &mut resumed_journal)?;
            checkpoint::submit_journaled(&mut session, request, &answer, &mut journal)?;
            assert_eq!(resumed.advance()?, session.advance()?);
            assert!(observations(&resumed)? == observations(&session)?);
            assert!(
                checkpoint::save(workload.pack, &resumed, &origin, &resumed_journal)?
                    == checkpoint::save(workload.pack, &session, &origin, &journal)?,
                "seed {}, resumed checkpoint {index}",
                pair.seed,
            );
            restored += 1;
        } else if audit_checkpoints {
            checkpoint::submit_journaled(&mut session, request, &answer, &mut journal)?;
        } else {
            session.submit(request.actor, request.request, &answer)?;
        }
        decisions.push(DecisionTrace {
            request,
            observations: view,
            answer,
            rng,
        });
    }
    Err(format!("seed {} never completed", pair.seed).into())
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK for the actual tournament lists"]
fn v136_tournament_checkpoint_and_parallel_determinism() {
    with_workload(|workload| {
        let serial = workload
            .pairs
            .iter()
            .map(|pair| {
                match_trace(workload, pair, true)
                    .unwrap_or_else(|error| panic!("seed {}: {error}", pair.seed))
            })
            .collect::<Vec<_>>();
        let parallel = thread::scope(|scope| {
            let workers = workload
                .pairs
                .chunks(GAMES.div_ceil(WORKERS))
                .map(|pairs| {
                    scope.spawn(move || {
                        pairs
                            .iter()
                            .map(|pair| {
                                match_trace(workload, pair, false)
                                    .unwrap_or_else(|error| panic!("seed {}: {error}", pair.seed))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(parallel.len(), serial.len());
        for (pair, (serial, parallel)) in workload.pairs.iter().zip(serial.iter().zip(&parallel)) {
            assert_eq!(
                serial.decisions.len(),
                parallel.decisions.len(),
                "seed {}",
                pair.seed
            );
            for (index, (left, right)) in
                serial.decisions.iter().zip(&parallel.decisions).enumerate()
            {
                assert!(
                    left == right,
                    "seed {}, decision {index} diverged",
                    pair.seed
                );
            }
            assert_eq!(serial.winner, parallel.winner, "seed {}", pair.seed);
            assert!(
                serial.observations == parallel.observations
                    && serial.world == parallel.world
                    && serial.rng == parallel.rng,
                "seed {} terminal diverged",
                pair.seed
            );
        }
        println!(
            "{}",
            json!({
                "games": serial.len(), "workers": WORKERS, "restores": serial.len() * CHECKPOINTS.len(),
                "compared_decisions": serial.iter().map(|game| game.decisions.len()).sum::<usize>(),
            })
        );
    });
}

#[derive(Default)]
struct PrivateChanges {
    hand: usize,
    concealed: usize,
    deck: usize,
}

fn unknown(d: &Duel<'_, Xoshiro256PlusPlus>, viewer: SeatId, card: EntityRef) -> bool {
    !entity_visible_to(d.world(), viewer, card, |seat, card, location, zone| {
        d.private_visibility(seat, card, location, zone)
    })
}

fn unknown_members(
    d: &Duel<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    zone: ZoneId,
) -> Vec<EntityId> {
    d.world()
        .members(zone)
        .unwrap_or_default()
        .iter()
        .copied()
        .filter(|&id| {
            d.world()
                .bind_entity(id)
                .is_some_and(|card| unknown(d, viewer, card))
        })
        .collect()
}

fn swap_faces(d: &mut Duel<'_, Xoshiro256PlusPlus>, left: EntityId, right: EntityId) -> Result<()> {
    let world = &mut d.entry.world;
    let a = *world.entity(left).unwrap();
    let b = *world.entity(right).unwrap();
    world.set_definition(left, b.definition)?;
    world.set_definition(right, a.definition)?;
    world.set_keywords(left, b.keywords)?;
    world.set_keywords(right, a.keywords)?;
    Ok(())
}

fn swap_unknown_face(
    d: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityId,
    pool: &[EntityId],
    requires_keyword: Option<u8>,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<bool> {
    let definition = d.world().entity(source).unwrap().definition;
    let alternatives = pool
        .iter()
        .copied()
        .filter(|&id| {
            d.world().entity(id).is_some_and(|card| {
                card.definition != definition
                    && requires_keyword.is_none_or(|keyword| card.keywords.contains(keyword))
            })
        })
        .collect::<Vec<_>>();
    if alternatives.is_empty() {
        return Ok(false);
    }
    let index = usize::try_from(uniform_below(rng, u64::try_from(alternatives.len())?)?)?;
    swap_faces(d, source, alternatives[index])?;
    Ok(true)
}

fn permute_private_state(
    d: &mut Duel<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<PrivateChanges> {
    let enemy = SeatId::new(1 - viewer.index()).unwrap();
    let zones = d.zones();
    let hand = zones.owned(enemy, SeatZone::Hand).unwrap();
    let deck = zones.owned(enemy, SeatZone::Deck).unwrap();
    let hand_cards = unknown_members(d, viewer, hand);
    let deck_cards = unknown_members(d, viewer, deck);
    let pool = hand_cards
        .iter()
        .chain(&deck_cards)
        .copied()
        .collect::<Vec<_>>();
    let mut changes = PrivateChanges::default();
    for card in hand_cards {
        changes.hand += usize::from(swap_unknown_face(d, card, &pool, None, rng)?);
    }
    let hidden =
        crate::pack_symbol(d.pack, "keyword", "Hidden").and_then(|id| u8::try_from(id).ok());
    let concealed = (0..d.world().zone_count())
        .map(ZoneId)
        .filter(|&zone| zones.is_concealed(d.world(), zone))
        .flat_map(|zone| unknown_members(d, viewer, zone))
        .filter(|&id| d.world().entity(id).is_some_and(|card| card.owner == enemy))
        .collect::<Vec<_>>();
    if let Some(keyword) = hidden {
        for card in concealed {
            changes.concealed +=
                usize::from(swap_unknown_face(d, card, &pool, Some(keyword), rng)?);
        }
    }
    for seat in SEATS {
        for role in [SeatZone::Deck, SeatZone::RuneDeck] {
            let zone = zones.owned(seat, role).unwrap();
            let mut cards = unknown_members(d, viewer, zone);
            if cards.len() < 2 {
                continue;
            }
            let mut order = d.world().members(zone).unwrap().to_vec();
            let known_positions = order
                .iter()
                .map(|card| cards.contains(card))
                .collect::<Vec<_>>();
            shuffle(&mut cards, rng)?;
            let mut shuffled = cards.into_iter();
            for (id, replace) in order.iter_mut().zip(known_positions) {
                if replace {
                    *id = shuffled.next().unwrap();
                }
            }
            if order.as_slice() == d.world().members(zone).unwrap() {
                continue;
            }
            changes.deck += 1;
            for (index, id) in order.into_iter().enumerate() {
                d.entry.world.move_entity(
                    id,
                    Location {
                        zone,
                        slot: u16::try_from(index)?,
                    },
                    IncarnationChange::Preserve,
                )?;
            }
        }
    }
    Ok(changes)
}

fn verify_private_projection(
    session: &NativeSession<'_>,
    request: SessionRequest,
    viewer: SeatId,
    answer: &SessionInput,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<PrivateChanges> {
    let original = checkpoint::observation_bytes(session, viewer)?;
    let mut shadow = session.clone();
    let changes = permute_private_state(&mut shadow.duel, viewer, rng)?;
    if viewer == request.actor
        && let SessionPhase::Priority(prompt @ PriorityPrompt::Choice { request, .. }) =
            request.phase
    {
        shadow.duel.projected_choice = ProjectedChoice::None;
        shadow.duel.priority_sequence = request.get() - 1;
        assert_eq!(shadow.duel.open_priority(standard_route, &[])?, prompt);
    } else {
        let view = session
            .observe(request.actor)
            .ok_or(BallotError::WrongSeat)?;
        let specs = view.candidates().map(|actions| {
            let resolve = |handle| view.observer.resolve_handle(view.world, handle);
            actions
                .iter()
                .map(|choice| ActionSpec {
                    kind: choice.kind,
                    subject: choice.subject.and_then(resolve),
                    target: choice.target.and_then(resolve),
                    aux: choice.aux,
                    flags: choice.flags,
                    cost_ref: choice.cost_ref,
                })
                .collect::<Vec<_>>()
        });
        let ballot = specs
            .as_deref()
            .zip(view.choice_schema())
            .map(|(actions, schema)| ProjectionBallot {
                active: request.actor,
                schema,
                actions,
            });
        shadow.duel.rebuild_observers(ballot)?;
    }
    if original != checkpoint::observation_bytes(&shadow, viewer)? {
        return Err(format!(
            "private permutation changed the observation or legal ballot for {viewer:?} at {request:?}"
        )
        .into());
    }
    if viewer == request.actor {
        shadow
            .submit(request.actor, request.request, answer)
            .map_err(|error| {
                format!(
                    "the permuted position rejected the original answer to {request:?}: {error}"
                )
            })?;
    } else {
        assert!(shadow.request(viewer).is_none());
        assert!(shadow.observe(viewer).unwrap().candidates().is_none());
    }
    Ok(changes)
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK for the actual tournament lists"]
fn v136_tournament_dark_zone_permutations() {
    with_workload(|workload| {
        let mut totals = PrivateChanges::default();
        let mut checked = 0;
        let mut rebuilt_priority = 0;
        let mut reprojected_typed = 0;
        let mut concealed_games = 0;
        for pair in &workload.pairs {
            let mut session = workload.start(pair, pair.seed).unwrap();
            let mut rng = Xoshiro256PlusPlus::from_seed(pair.seed.wrapping_mul(2).wrapping_add(1));
            let mut policy = Policy::default();
            let mut changes = PrivateChanges::default();
            let mut terminal = false;
            for _ in 0..DECISION_LIMIT {
                let SessionProgress::Choice(request) = session.advance().unwrap() else {
                    terminal = true;
                    break;
                };
                let (answer, _) = policy.answer(&session, request).unwrap();
                for viewer in SEATS {
                    let progress =
                        verify_private_projection(&session, request, viewer, &answer, &mut rng)
                            .unwrap_or_else(|error| panic!("seed {}: {error}", pair.seed));
                    changes.hand += progress.hand;
                    changes.concealed += progress.concealed;
                    changes.deck += progress.deck;
                    checked += 1;
                }
                if matches!(
                    request.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ) {
                    rebuilt_priority += 1;
                } else {
                    reprojected_typed += 1;
                }
                session
                    .submit(request.actor, request.request, &answer)
                    .unwrap();
            }
            assert!(
                terminal && changes.hand > 0 && changes.deck > 0,
                "seed {}",
                pair.seed
            );
            totals.hand += changes.hand;
            totals.concealed += changes.concealed;
            totals.deck += changes.deck;
            concealed_games += usize::from(changes.concealed > 0);
        }
        assert!(
            totals.concealed > 0,
            "workload never permuted a concealed identity"
        );
        println!(
            "{}",
            json!({
                "games": workload.pairs.len(), "checked_observations": checked, "hand_swaps": totals.hand,
                "concealed_swaps": totals.concealed, "concealed_games": concealed_games, "deck_permutations": totals.deck,
                "rebuilt_priority_ballots": rebuilt_priority, "reprojected_typed_ballots": reprojected_typed,
            })
        );
    });
}
