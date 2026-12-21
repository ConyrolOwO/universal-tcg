//! A two-step information-set counterexample. Only linked by cfg(test).
use super::*;
use crate::common::features::{
    EntityRole, FEAT_ABI_VERSION, OppDecklistVisibility, RelBitmaskMatrix, TokenKind, WorldToken,
    WorldTokenHeader, ZoneTopology,
};

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum Move {
    Safe,
    Continue,
    GuessA,
    GuessB,
    Hold,
}
use Move::*;

#[derive(Clone, Copy)]
enum Stage {
    Root,
    Guess,
    Paid(i32), // tenths, public only after the choice
}

#[derive(Clone, Copy)]
struct Game {
    answer: Move,
    reveal: bool,
    stage: Stage,
    // Only during exact policy evaluation: execute the previously chosen
    // continuation on entering the second step. Never fed into the model.
    committed: Option<Move>,
}

impl Position for Game {
    type Action = Move;

    fn actor(&self) -> u8 {
        0
    }

    fn project(&self, _: usize, _: bool, _: Instant) -> Result<Projection<Move>, String> {
        let (request, actions, budget) = match self.stage {
            Stage::Root => (1, vec![Safe, Continue], 0),
            Stage::Guess => (2, vec![GuessA, GuessB], 0),
            Stage::Paid(amount) => (3, vec![Hold], amount),
        };
        let revealed_faces = if self.reveal && matches!(self.stage, Stage::Guess) {
            vec![(false, self.answer as u32)]
        } else {
            vec![]
        };
        let world = UniversalWorldIr {
            abi: FEAT_ABI_VERSION,
            viewer: self.actor(),
            request,
            global: crate::common::features::GlobalStateVec {
                budget,
                ..Default::default()
            },
            players: Default::default(),
            tokens: [TokenKind::GameState, TokenKind::Player, TokenKind::Player]
                .into_iter()
                .enumerate()
                .map(|(local_position, kind)| WorldToken {
                    header: WorldTokenHeader {
                        kind,
                        role: EntityRole::Container,
                        topology: ZoneTopology::Ordered1D,
                        local_position,
                        definition: None,
                    },
                    entity: Default::default(),
                    event: None,
                })
                .collect(),
            relations: RelBitmaskMatrix::new(3),
            ordered_targets: vec![],
            decklist_visibility: OppDecklistVisibility::UnknownToViewer,
            own_pool: None,
            syn_bitmask_u16: None,
            syn_entity_scalars: None,
            opp_pool: BTreeMap::new(),
            known_deck_positions: vec![],
            revealed_faces,
            untrimmed_len: 3,
        };
        world.validate()?;
        Ok(Projection {
            world,
            count: actions.len(),
            actions,
            protected: vec![],
            exact: true,
        })
    }

    fn check_actions(&self, _: &[(Move, f32)]) -> Result<(), String> {
        Err("enumerate-only game".into())
    }

    fn advance(&self, action: &Move) -> Result<Successor<Self>, String> {
        let stage = match (self.stage, *action) {
            (Stage::Root, Safe) => Stage::Paid(6),
            (Stage::Root, Continue) => {
                let next = Self {
                    stage: Stage::Guess,
                    ..*self
                };
                if let Some(fixed) = self.committed {
                    return next.advance(&fixed);
                }
                Stage::Guess
            }
            (Stage::Guess, GuessA | GuessB) => {
                Stage::Paid(if *action == self.answer { 10 } else { 0 })
            }
            // A constant-value absorbing leaf lets Search back up 0, .6 and 1
            // directly. Successor::Winner would encode a loss as -1.
            (Stage::Paid(amount), Hold) => Stage::Paid(amount),
            _ => return Err("illegal guess".into()),
        };
        Ok(Successor::Play(Self { stage, ..*self }))
    }
}

fn run(roots: [Game; 2]) -> (Search<Game>, SearchOutput<Move>) {
    let budget = V4SearchBudget {
        max_depth: 2,
        sims_per_world: 256,
        deadline_ms: 10_000,
        ..Default::default()
    };
    let mut search = Search::from_validated(
        roots.to_vec(),
        None,
        budget,
        100,
        Instant::now(),
        Duration::ZERO,
    )
    .unwrap();
    while !search.check_stop() {
        let evals = search
            .leaves()
            .map(|leaf| Evaluation {
                id: leaf.id,
                // Identical pre-payoff values and uniform priors in both worlds.
                value: if leaf.world.request == 3 {
                    leaf.world.global.budget as f32 / 10.
                } else {
                    0.5
                },
                scores: leaf
                    .sequences
                    .iter()
                    .map(|&a| (a, -(leaf.width as f32).ln()))
                    .collect(),
            })
            .collect();
        search.apply(evals).unwrap();
    }
    let out = search.finish().unwrap();
    assert!(out.telemetry.reached_target_sims);
    assert_eq!(out.actions, [Safe, Continue]);
    (search, out)
}

fn check_continuations(reveal: bool) {
    let roots = [GuessA, GuessB].map(|answer| Game {
        answer,
        reveal,
        stage: Stage::Root,
        committed: None,
    });
    let (search, out) = run(roots);
    let nodes = [0, 1].map(|i| {
        let id = search.root_edge(i, &Continue).unwrap().2.unwrap();
        &search.trees[i].nodes[id]
    });
    let independent = nodes.map(|node| {
        *node
            .policy
            .edges
            .iter()
            .max_by_key(|(_, e)| e.visits)
            .unwrap()
            .0
    });
    assert_eq!(independent, [GuessA, GuessB]);
    assert_eq!(out.best_action, Some(Continue));
    assert!(out.per_world_q.iter().all(|row| row[1] > 0.9));

    // Re-evaluate both root actions from scratch so the original visit-tier
    // filter cannot suppress Safe after correction. No injected Q or visits.
    let replay = |policy: [Move; 2]| {
        let (_, result) = run([0, 1].map(|i| Game {
            committed: Some(policy[i]),
            ..roots[i]
        }));
        assert!(result.per_world_visits.iter().flatten().all(|&v| v > 0));
        result
    };
    let fused = replay(independent);
    assert_eq!(fused.per_world_q, [vec![0.6, 1.], vec![0.6, 1.]]);
    assert_eq!(fused.q_stds[1], 0.);
    assert_eq!(fused.best_action, Some(Continue));

    // In this game the only history before Guess is Continue. Group by
    // actual observable IR + legal actions, never by the world number.
    let obs = nodes.map(|n| n.state.project(2, false, Instant::now()).unwrap());
    assert_eq!(obs[0].world == obs[1].world, !reveal);
    let shared = [0, 1].map(|i| {
        let members =
            (0..2).filter(|&j| obs[i].world == obs[j].world && obs[i].actions == obs[j].actions);
        // Find the highest joint payoff under one common action per group.
        // Equal mass. Fixed action tie-break independent of world order.
        *obs[i]
            .actions
            .iter()
            .max_by_key(|a| {
                members
                    .clone()
                    .map(|j| {
                        let Successor::Play(g) = nodes[j].state.advance(a).unwrap() else {
                            unreachable!()
                        };
                        let Stage::Paid(amount) = g.stage else {
                            unreachable!()
                        };
                        amount
                    })
                    .sum::<i32>()
            })
            .unwrap()
    });
    let corrected = replay(shared);
    if reveal {
        assert_eq!(shared, independent);
        assert_eq!(corrected.q_means[1], 1.);
        assert_eq!(corrected.best_action, Some(Continue));
    } else {
        assert_eq!(shared[0], shared[1]);
        assert_eq!(corrected.q_means, [0.6, 0.5]);
        assert_eq!(corrected.best_action, Some(Safe));
    }
    println!(
        "reveal={reveal} raw_q={:?} raw_visits={:?} policy={independent:?} locked_q={:?} shared={shared:?} checked_q={:?} means={:?} best={:?}",
        out.per_world_q,
        out.per_world_visits,
        fused.per_world_q,
        corrected.per_world_q,
        corrected.q_means,
        corrected.best_action
    );
}

#[test]
fn hidden_guesses_share_a_continuation() {
    check_continuations(false);
}

#[test]
fn public_reveal_splits_the_information_set() {
    check_continuations(true);
}
