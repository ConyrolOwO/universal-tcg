//! Synthetic positions exercise the scheduler without a pack or a model.
use super::*;
use crate::common::features::{FEAT_ABI_VERSION, OppDecklistVisibility, RelBitmaskMatrix};

#[derive(Clone, Copy)]
struct Toy {
    step: u64, // even = active, odd = response
    revealed: bool,
    has_pass: bool,
    counter_resumes: bool,
}

impl Position for Toy {
    type Action = u8;
    fn actor(&self) -> u8 {
        (self.step % 2) as u8
    }
    fn main_turn(&self) -> Option<u32> {
        (self.actor() == 0).then_some(1)
    }
    fn response(&self) -> bool {
        self.actor() == 1
    }
    fn tactical_key(&self, a: &u8) -> Option<(u8, usize)> {
        (!self.response() && *a == 0).then_some((0, 0))
    }
    fn pass_action(&self, a: &u8) -> bool {
        self.response() && self.has_pass && *a == 0
    }
    fn information_changed(&self, _: &Self) -> bool {
        self.revealed
    }
    fn check_actions(&self, _: &[(u8, f32)]) -> Result<(), String> {
        unreachable!()
    }
    fn advance(&self, a: &u8) -> Result<Successor<Self>, String> {
        if self.counter_resumes && self.step == 1 && *a == 1 {
            return Ok(Successor::Play(Self { step: 20, ..*self }));
        }
        if *a == 1 {
            return Ok(Successor::Winner(1));
        }
        Ok(Successor::Play(Self {
            step: self.step + 1,
            ..*self
        }))
    }
    fn project(&self, _: usize, _: bool, _: Instant) -> Result<Projection<u8>, String> {
        // The scheduler only consumes request/actor, never the encoder.
        let world = UniversalWorldIr {
            abi: FEAT_ABI_VERSION,
            viewer: self.actor(),
            request: self.step,
            global: Default::default(),
            players: Default::default(),
            tokens: vec![],
            relations: RelBitmaskMatrix::new(0),
            ordered_targets: vec![],
            decklist_visibility: OppDecklistVisibility::UnknownToViewer,
            own_pool: None,
            syn_bitmask_u16: None,
            syn_entity_scalars: None,
            opp_pool: BTreeMap::new(),
            known_deck_positions: vec![],
            revealed_faces: vec![],
            untrimmed_len: 0,
        };
        Ok(Projection {
            world,
            actions: vec![0, 1],
            protected: vec![],
            count: 2,
            exact: true,
        })
    }
}

fn start(revealed: bool, has_pass: bool, sims: u32) -> Search<Toy> {
    let b = V4SearchBudget {
        fast_pass: 4,
        max_depth: 12,
        sims_per_world: sims,
        stage_quota: sims / 2,
        first_budget: 1,
        parallel_worlds: true,
        deadline_ms: 20_000,
        ..Default::default()
    };
    Search::from_validated(
        vec![
            Toy {
                step: 0,
                revealed,
                has_pass,
                counter_resumes: false
            };
            2
        ],
        None,
        b,
        3,
        Instant::now(),
        Duration::ZERO,
    )
    .unwrap()
}
fn step(s: &mut Search<Toy>) {
    let replies = s
        .leaves()
        .map(|q| {
            let p: f32 = if q.world.viewer == 1 { 0.01 } else { 0.99 };
            Evaluation {
                id: q.id,
                value: 0.,
                scores: vec![(0, p.ln()), (1, (1. - p).ln())],
            }
        })
        .collect();
    s.apply(replies).unwrap();
}

#[test]
fn conditional_does_not_delete_or_autoplay_counter() {
    let mut s = start(false, true, 24);
    // This synthetic tree has one tactical edge per level. Charge two
    // continuations before the midpoint check, then test a real deviation.
    s.budget.stage_quota = 4;
    step(&mut s);
    assert_eq!(
        s.leaves().map(|q| q.world.request).collect::<Vec<_>>(),
        [2, 2]
    );
    for t in &s.trees {
        assert!(t.nodes[1].deferred && !t.nodes[1].auto);
        assert_eq!(t.nodes[1].policy.edges.len(), 2);
    }
    while !s.check_stop() {
        step(&mut s);
    }
    assert_eq!(s.finish().unwrap().telemetry.completed_sims, 48);
    for t in &s.trees {
        let response = &t.nodes[1];
        assert!(!response.deferred);
        assert!(response.policy.edges[&1].visits > 0);
        assert!(response.policy.edges[&0].conditional > 0);
        assert_eq!(t.g0.verified, [(1, false)]);
        assert!(t.g0.used <= 4 && t.g0.goals.iter().any(|x| x.depth == 3));
    }
}

#[test]
fn stop_probe_at_reveal_missing_pass_and_depth_cap() {
    for (reveal, pass, depth) in [(true, true, 8), (false, false, 8), (false, true, 1)] {
        let mut s = start(reveal, pass, 2);
        s.budget.max_depth = depth;
        step(&mut s);
        assert_eq!(
            s.leaves().map(|q| q.world.request).collect::<Vec<_>>(),
            [1, 1]
        );
        assert!(s.trees.iter().all(|t| t.g0.passes == 0));
    }
}

#[test]
fn paired_vote_needs_complete_block_but_not_half_the_votes() {
    let mut s = start(false, true, 64);
    s.review.keys = vec![0, 1];
    let visits = [vec![63, 1], vec![63, 1]];
    s.trees[0].g0.checked = vec![(0, 0.), (1, 0.9)];
    s.trees[1].g0.checked = vec![(0, 0.)];
    assert_eq!(s.review_vote(&[0, 1], &visits), None);
    s.trees[1].g0.checked.push((1, 0.8));
    assert_eq!(s.review_vote(&[0, 1], &visits), Some(1));
    s.trees[1].g0.checked[1].1 = -0.8;
    assert_eq!(s.review_vote(&[0, 1], &visits), Some(0));
}

#[test]
fn budget_and_moving_max_are_bounded() {
    let mut b = V4SearchBudget::default();
    assert_eq!(
        (b.fast_pass, b.stage_quota, b.review_top_k, b.guard_ms),
        (0, 0, 0, 0)
    );
    b.guard_ms = b.deadline_ms;
    assert!(b.validate().is_err());
    b.guard_ms = 1;
    b.review_top_k = 3;
    b.review_rounds = 2;
    b.stage_quota = b.sims_per_world - 5;
    assert!(b.validate().is_err());
    let mut clock = Clock::default();
    clock.samples.push_back(Duration::from_millis(300));
    assert_eq!(clock.estimate(false), Duration::from_millis(300));
    for _ in 0..8 {
        clock.issued = Some(Instant::now());
        clock.complete();
    }
    assert_eq!(clock.samples.len(), 8);
    assert!(!clock.samples.contains(&Duration::from_millis(300)));
    assert!(clock.estimate(true) >= Duration::from_millis(85));
}

#[test]
fn split_credit_is_conserved_and_counter_uses_fresh_policy() {
    let mut s = start(false, true, 32);
    s.budget.stage_quota = 4;
    s.budget.split_visits = true;
    s.budget.adapt_steps = 6;
    s.budget.exploration = "first_visit".into();
    for t in &mut s.trees {
        t.nodes[0].state.counter_resumes = true;
    }
    while !s.check_stop() {
        step(&mut s);
    }
    for t in &s.trees {
        let root = &t.nodes[0];
        assert_eq!(
            root.policy
                .edges
                .values()
                .map(Edge::traversals)
                .sum::<u32>(),
            32
        );
        let e = &root.policy.edges[&0];
        assert!(e.probe.n >= 3 && e.visits > 0);
        let [(_, at, Some(counter), steps, reason, winner)] = t.g0.responses[..] else {
            panic!("{:?}", t.g0.responses)
        };
        assert_eq!(t.nodes[counter].state.step, 1);
        assert_eq!(t.nodes[at].state.step, 21);
        assert_eq!((steps, reason, winner), (2, "terminal", Some(1)));
        assert!(t.nodes[counter].policy.edges[&1].probe.n > 0);
        assert!(t.nodes[counter].policy.edges[&0].conditional > 0);
    }
}

#[test]
fn split_backup_cannot_move_normal_q_or_votes() {
    let mut s = start(false, true, 16);
    step(&mut s);
    let t = &mut s.trees[0];
    t.g0 = Frontier::new(12);
    t.path.clear();
    for (split, probe, pair, value) in [
        (true, false, false, -0.75),
        (true, true, false, 1.),
        (true, false, true, 0.5),
    ] {
        t.g0.live = true;
        t.g0.split = split;
        t.g0.trial = probe;
        t.g0.evaluating = pair.then_some(0);
        t.path.push((0, 0));
        t.backup(0, value);
    }
    let edge = &t.nodes[0].policy.edges[&0];
    assert_eq!((edge.visits, edge.q(0.), edge.traversals()), (1, -0.75, 3));
    assert_eq!(
        (edge.probe.mean(), edge.paired.mean()),
        (Some(1.), Some(0.5))
    );
}
