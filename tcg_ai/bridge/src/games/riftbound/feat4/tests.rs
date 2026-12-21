use super::*;
use crate::{
    common::{folding::FoldingConfig, schema::BridgeAction},
    riftbound::adapter::{RiftboundEnvPoolCore, to_session_input},
};
use std::collections::{BTreeMap, BTreeSet};
use tcg_core::{ZoneId, choice::ChoiceSchema, random::Xoshiro256PlusPlus};
use tcg_riftbound::duel::{RiftboundSession, SessionPhase, SessionRequest};

type Session = RiftboundSession<'static, Xoshiro256PlusPlus>;
fn equivalent(left: &Session, right: &Session) {
    let a = left.duel();
    let b = right.duel();
    assert_eq!(a.rng(), b.rng());
    assert!(a.world().entities().eq(b.world().entities()));
    assert_eq!(a.world().zone_count(), b.world().zone_count());
    for z in 0..a.world().zone_count() {
        assert_eq!(a.world().members(ZoneId(z)), b.world().members(ZoneId(z)))
    }
    for s in 0..2 {
        let seat = tcg_core::SeatId::new(s).unwrap();
        let bytes = tcg_riftbound::duel::checkpoint::observation_bytes;
        assert_eq!(bytes(left, seat).unwrap(), bytes(right, seat).unwrap());
    }
}
fn native_actions(
    s: &Session,
    r: SessionRequest,
    shape: ChoiceSchema,
    n: usize,
) -> Vec<BridgeAction> {
    match shape {
        ChoiceSchema::Option => s
            .observe(r.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                !matches!(
                    (r.phase, c.kind),
                    (
                        SessionPhase::Priority(tcg_riftbound::duel::PriorityPrompt::Choice { .. }),
                        0x205
                    )
                )
            })
            .map(|(i, _)| BridgeAction::Option(i as u16))
            .collect(),
        ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
            let mut todo = vec![vec![]];
            let mut out = vec![];
            while let Some(p) = todo.pop() {
                let (mask, stop) = s.set_prefix_legality(r, &p, n);
                if stop {
                    out.push(if matches!(shape, ChoiceSchema::Ordered { .. }) {
                        BridgeAction::Ordered(p.clone())
                    } else {
                        BridgeAction::Set(p.clone())
                    })
                }
                for (i, ok) in mask.into_iter().enumerate() {
                    if ok {
                        let mut next = p.clone();
                        next.push(i as u16);
                        todo.push(next)
                    }
                }
            }
            out
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            ..
        } => {
            let ids: Vec<u16> = (0..n as u16).collect();
            let mut todo = vec![(0, vec![])];
            let mut out = vec![];
            while let Some((i, p)) = todo.pop() {
                if i == n {
                    if shape.accepts_allocation(&ids, &p) {
                        out.push(BridgeAction::Allocate(p))
                    }
                    continue;
                }
                for v in min_each..=max_each.min(budget) {
                    let mut next = p.clone();
                    if v > 0 {
                        next.push((i as u16, v))
                    }
                    todo.push((i + 1, next))
                }
            }
            out
        }
    }
}
fn coverage(r: SessionRequest, s: ChoiceSchema, kind: Option<u16>) -> String {
    use tcg_riftbound::duel::PriorityPrompt as P;
    let p = format!("{:?}", r.phase);
    let p = p.strip_prefix("Priority(").unwrap_or(&p);
    let prompt = p.split([' ', '{', '(', ')']).next().unwrap();
    let stage = match r.phase {
        SessionPhase::Combat => match kind {
            Some(0x345) => "DamagePriority",
            Some(0x346) => "Allocate",
            Some(0x347) => "OverflowTarget",
            Some(0x348) => "OverflowAmount",
            _ => "Unknown",
        },
        SessionPhase::Priority(P::SpellZoneFirst { selected_zone, .. }) => {
            if selected_zone.is_some() {
                "Target"
            } else {
                "Zone"
            }
        }
        SessionPhase::Priority(P::SplitDamage { .. }) => {
            if kind == Some(0x285) {
                "Amount"
            } else {
                "Target"
            }
        }
        SessionPhase::Priority(P::TokenProducer { paying, .. }) => {
            if paying {
                "Payment"
            } else {
                "Producer"
            }
        }
        _ if kind.is_none() => "EmptyBallot",
        _ => ["stage: ", "step: ", "paying: ", "choosing_equipment: "]
            .iter()
            .find_map(|k| {
                p.split_once(k)
                    .map(|(_, s)| s.split([',', ' ', '}']).next().unwrap())
            })
            .unwrap_or("-"),
    };
    let shape = format!("{s:?}");
    format!("{prompt}\t{stage}\t{}", shape.split(' ').next().unwrap())
}
#[test]
#[ignore = "36 full native tournament matches; requires signed card pack"]
fn tournament_replay() {
    let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().expect("set TCG_PACK_PATH");
    let mut pool = RiftboundEnvPoolCore::new(
        &pack,
        &decks,
        1,
        false,
        FoldingConfig {
            fold_forced_single: false,
            fold_equivalent_runes: false,
            expose_mulligan: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(pool.decks.len(), 36);
    let mut counts = BTreeMap::<String, usize>::new();
    let mut lengths = BTreeMap::<(usize, usize), usize>::new();
    let mut failures = vec![];
    let mut leaves = 0;
    let mut scoring_items = 0;
    let mut deferred = 0;
    for game in 0..36 {
        pool.reset_all(&[(game, (game + 1) % 36, 3000 + game as u64)])
            .unwrap();
        let mut tape = vec![];
        let recorded_winner = loop {
            let actions = pool.select_tactical_actions(0.6, 0.02);
            let result = pool.step_all(&actions).unwrap().remove(0);
            assert!(result.error.is_none(), "{result:?}");
            tape.push(actions);
            if result.done {
                break result.winner_seat.unwrap();
            }
            assert!(tape.len() < 1024);
        };
        pool.reset_all(&[(game, (game + 1) % 36, 3000 + game as u64)])
            .unwrap();
        let mut history = PublicHistory::from_opening();
        let mut expected_next = None;
        for (step, actions) in tape.iter().enumerate() {
            let slot = &pool.slots[0];
            if let Some((actor, request)) = slot.pending_mulligan {
                let opening = slot.opening.as_ref().unwrap();
                let view = opening.observe(actor).unwrap();
                let codec = encode_opening(opening, pool.pack, Decklist::UnknownToViewer).unwrap();
                assert_eq!(opening.victory_target(), 8);
                assert!(codec.world.players.iter().all(|p| p.win_target == 8));
                let cs = view.candidates().unwrap();
                let ids: Vec<_> = (0..cs.len() as u16).collect();
                let shape = view.choice_schema().unwrap();
                let mut expected = BTreeSet::new();
                for bits in 0..(1 << cs.len()) {
                    let chosen: Vec<_> = ids
                        .iter()
                        .copied()
                        .filter(|i| bits & (1usize << i) != 0)
                        .collect();
                    if !shape.accepts_selection(&ids, &chosen) {
                        continue;
                    }
                    let seq = codec.encode(&chosen).unwrap();
                    assert!(expected.insert(seq.clone()));
                    let mut native = opening.clone();
                    let mut fork = opening.clone();
                    native
                        .submit_mulligan(
                            actor,
                            request,
                            &chosen
                                .iter()
                                .map(|&i| cs[usize::from(i)].subject.unwrap())
                                .collect::<Vec<_>>(),
                        )
                        .unwrap();
                    codec.submit(&mut fork, &seq).unwrap();
                    for seat in [actor, tcg_core::SeatId::new(1 - actor.index()).unwrap()] {
                        let z = opening
                            .zones()
                            .owned(seat, tcg_riftbound::setup::SeatZone::Hand)
                            .unwrap();
                        assert_eq!(
                            native.observe(seat).unwrap().cards_in(z),
                            fork.observe(seat).unwrap().cards_in(z)
                        );
                    }
                }
                leaves += expected.len();
                let mut todo = vec![vec![]];
                while let Some(p) = todo.pop() {
                    if codec.decode(&p).is_some() {
                        assert!(expected.remove(&p));
                        continue;
                    }
                    let mask = codec.mask(&p);
                    assert!(!mask.is_empty());
                    for sym in mask {
                        let mut v = p.clone();
                        v.push(sym);
                        todo.push(v)
                    }
                }
                assert!(expected.is_empty());
                *counts.entry("Opening\tMulligan\tSet".into()).or_default() += 1;
                *lengths
                    .entry((codec.world.untrimmed_len, codec.world.tokens.len()))
                    .or_default() += 1;
            }
            if let Some(r) = slot.pending {
                let s = slot.session.as_ref().unwrap();
                if let Some(prior) = expected_next.take() {
                    equivalent(s, &prior);
                }

                let view = s.observe(r.actor).unwrap();
                let shape = view.choice_schema().unwrap();
                let codec = match encode_request(
                    s,
                    r,
                    pool.pack,
                    slot.starting_seat,
                    Decklist::KnownToViewer(
                        &pool.decks[slot.deck_indices[1 - usize::from(r.actor.index())]],
                    ),
                    history.for_viewer(r.actor),
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        failures.push(format!("game {game} step {step} {e}"));
                        break;
                    }
                };
                assert_eq!(s.duel().turn().scores().victory_target(), 8);
                assert!(codec.world.players.iter().all(|p| p.win_target == 8));
                let n = view.candidates().unwrap().len();
                deferred += view
                    .candidates()
                    .unwrap()
                    .iter()
                    .filter(|c| {
                        matches!(
                            classify(r.phase, c),
                            Ok(CandidateClass::UnsupportedDeferred)
                        )
                    })
                    .count();
                for (i, t) in codec
                    .world
                    .tokens
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.entity.is_scoring_or_win_trigger)
                {
                    let seat = if t.entity.is_own { 1 } else { 2 };
                    assert_ne!(codec.world.relations.get(i, seat) & (1 << 10), 0);
                    assert_ne!(codec.world.relations.get(seat, i) & (1 << 11), 0);
                    scoring_items += 1;
                }
                let originals = native_actions(s, r, shape, n);
                let mut expected = BTreeSet::new();
                for action in originals {
                    let seq = codec
                        .encode(&action)
                        .unwrap_or_else(|| panic!("{r:?} missing {action:?}"));
                    assert!(expected.insert(seq.clone()), "duplicate action {r:?}");
                    let mut native = s.clone();
                    let input = to_session_input(s, r, &action);
                    native
                        .submit(r.actor, r.request, &input)
                        .unwrap_or_else(|e| panic!("{r:?} {action:?} {e}"));
                    let fork = codec.replay(&seq).unwrap();
                    equivalent(&native, &fork);
                }
                leaves += expected.len();
                let mut todo = vec![vec![]];
                while let Some(p) = todo.pop() {
                    if codec.decode(&p).is_some() {
                        assert!(expected.remove(&p));
                        continue;
                    }
                    let next = codec.mask(&p);
                    assert!(!next.is_empty(), "{r:?} dead end {p:?}");
                    for sym in next {
                        let mut v = p.clone();
                        v.push(sym);
                        todo.push(v)
                    }
                }
                assert!(expected.is_empty(), "{r:?} missing leaves");
                let chosen = codec.encode(&actions[0]).expect("recorded action encodes");
                let mut replay = s.clone();
                history
                    .step(
                        &mut replay,
                        r,
                        pool.pack,
                        slot.starting_seat,
                        Decklist::KnownToViewer(
                            &pool.decks[slot.deck_indices[1 - usize::from(r.actor.index())]],
                        ),
                        &chosen,
                    )
                    .unwrap();
                expected_next = Some(replay);
                *counts
                    .entry(coverage(
                        r,
                        shape,
                        view.candidates().unwrap().first().map(|c| c.kind),
                    ))
                    .or_default() += 1;
                *lengths
                    .entry((codec.world.untrimmed_len, codec.world.tokens.len()))
                    .or_default() += 1;
            }
            let result = pool.step_all(actions).unwrap().remove(0);
            if let Some(e) = result.error {
                failures.push(format!("game {game} step {step}: {e}"));
                break;
            }
            if result.done {
                assert_eq!(step + 1, tape.len());
                let fork = expected_next.take().expect("final decoded action");
                assert_eq!(
                    fork.duel().turn().winner().unwrap().index(),
                    recorded_winner
                );
                assert_eq!(result.winner_seat, Some(recorded_winner));
                println!(
                    "MATCH\t{}\t{}\t{}\t{}\t{}",
                    pool.decks[game].deck_id,
                    pool.decks[(game + 1) % 36].deck_id,
                    3000 + game,
                    tape.len(),
                    recorded_winner
                );
                break;
            }
            assert!(step < 1023);
        }
    }
    for (key, n) in counts {
        println!("COVER\t{key}\t{n}")
    }
    for ((before, after), n) in lengths {
        println!("LENGTH\t{before}\t{after}\t{n}")
    }
    println!("DEFERRED\t{deferred}");
    println!("SCORING_ITEMS\t{scoring_items}");
    println!("LEAVES\t{leaves}");
    assert!(failures.is_empty(), "{failures:#?}");
}
