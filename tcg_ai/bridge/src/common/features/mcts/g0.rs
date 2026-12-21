//! Opt-in conditional roll-forward, in-tree follow-ups and paired root reviews.
//! Deferred response nodes have every legal edge, but no fabricated network score.
//! A normal traversal must evaluate the original ballot before selecting on it.
use super::*;
use std::collections::VecDeque;

#[cfg(test)]
mod tests;

#[derive(Default)]
pub(super) struct Clock {
    pub issued: Option<Instant>,
    samples: VecDeque<Duration>,
}

impl Clock {
    pub fn complete(&mut self) {
        if let Some(t) = self.issued.take() {
            if self.samples.len() == 8 {
                self.samples.pop_front();
            }
            self.samples.push_back(t.elapsed());
        }
    }
    #[cfg(any(test, feature = "python"))]
    pub fn estimate(&self, beam: bool) -> Duration {
        let recent = self.samples.iter().max().copied().unwrap_or_default();
        recent.max(Duration::from_millis(if beam { 85 } else { 12 }))
    }
}

#[derive(Default, Clone, Debug)]
pub(super) struct Returns {
    pub n: u32,
    sum: f64,
}
impl Returns {
    pub fn add(&mut self, value: f64) {
        self.n += 1;
        self.sum += value;
    }
    fn mean(&self) -> Option<f32> {
        (self.n > 0).then(|| (self.sum / f64::from(self.n)) as f32)
    }
}
pub(super) enum Account {
    Play,
    Probe,
    Pair,
}

// Never expose private observations. Both node indices are local to this tree.
type Response = (usize, usize, Option<usize>, u8, &'static str, Option<u8>);
#[derive(Default)]
struct Adaptation {
    target: usize,
    counter: Option<usize>,
    steps: u8,
    remaining: u8,
    ended: bool,
}

struct Landing<A> {
    path: Vec<(usize, A)>,
    at: usize,
    depth: usize,
    pending: bool,
    effort: usize,
    hint: f32,
}
pub(super) struct Frontier<A> {
    pub split: bool,
    pub scout: bool,
    pub proposal: bool,
    adaptation: Adaptation,
    responses: Vec<Response>,
    pub elapsed: Duration,
    pub passes: u64,
    pub used: u32,
    pub checked: Vec<(A, f32)>,
    pub paired: VecDeque<A>,
    pub evaluating: Option<A>,
    pub conditional: Vec<(usize, A)>,
    pub left: u8,
    pub changed: bool,
    pub live: bool,
    pub first: Option<A>,
    pub verifying: bool,
    attempted: bool,
    pub verified: Vec<(usize, bool)>,
    goals: Vec<Landing<A>>,
    path: VecDeque<(usize, A)>,
    salt: usize,
    trial: bool,
}
impl<A> Frontier<A> {
    pub fn discovery(&self) -> bool {
        self.scout || self.trial || self.verifying || !self.conditional.is_empty()
    }
    pub fn account(&self) -> Account {
        if !self.live || !self.split {
            Account::Play
        } else if self.evaluating.is_some() {
            Account::Pair
        } else if self.discovery() {
            Account::Probe
        } else {
            Account::Play
        }
    }
    pub fn adapting(&self) -> bool {
        self.verifying && self.adaptation.remaining > 0 && !self.adaptation.ended
    }
    pub fn adapt(&mut self, end: bool) {
        self.adaptation.steps += 1;
        self.adaptation.remaining -= 1;
        self.adaptation.ended = end;
    }
    pub fn new(seed: u64) -> Self {
        Self {
            split: false,
            scout: false,
            proposal: false,
            adaptation: Adaptation::default(),
            responses: vec![],
            elapsed: Duration::ZERO,
            passes: 0,
            used: 0,
            checked: vec![],
            paired: VecDeque::new(),
            evaluating: None,
            conditional: vec![],
            left: 0,
            changed: false,
            live: false,
            first: None,
            verifying: false,
            attempted: false,
            verified: vec![],
            goals: vec![],
            path: VecDeque::new(),
            salt: seed as usize,
            trial: false,
        }
    }
}
impl<P: Position> Tree<P> {
    pub(super) fn finish_probe(&mut self, seat: u8, value: f32) {
        let g = &mut self.g0;
        if !g.live {
            return;
        }
        for (id, key) in g.conditional.drain(..) {
            self.nodes[id]
                .policy
                .edges
                .get_mut(&key)
                .unwrap()
                .conditional += 1;
        }
        if g.verifying {
            let same = g.path.is_empty() && !g.changed;
            let a = &g.adaptation;
            let winner = self.path.last().and_then(|(id, key)| {
                match self.nodes[*id].policy.edges[key].child {
                    Some(Child::Winner(w)) => Some(w),
                    _ => None,
                }
            });
            let reason = if winner.is_some() {
                "terminal"
            } else if a.ended {
                "end_turn"
            } else if same {
                "plan"
            } else if a.counter.is_none() {
                "other_deviation"
            } else if self.nodes[self.cursor]
                .state
                .main_turn()
                .is_some_and(|t| Some(t) != self.nodes[0].state.main_turn())
            {
                "turn_changed"
            } else {
                "limit"
            };
            g.responses
                .push((a.target, self.cursor, a.counter, a.steps, reason, winner));
            g.verified.push((self.cursor, same));
            g.verifying = false;
        } else if let Some(key) = g.evaluating.take() {
            let score = if seat == self.nodes[0].state.actor() {
                value
            } else {
                -value
            };
            g.checked.push((key, score));
        } else if !g.changed
            && self.path.last().is_some_and(|(id, _)| *id != self.cursor)
            && self.nodes[self.cursor].state.actor() == self.nodes[0].state.actor()
            && (self.nodes[self.cursor].state.main_turn() == self.nodes[0].state.main_turn()
                || self.nodes[self.cursor].state.review_parameter()
                || (g.proposal && self.nodes[self.cursor].state.proposal_parameter()))
            && self.nodes[self.cursor].policy.exhausted
            && self.path.iter().all(|(id, a)| {
                let s = &self.nodes[*id].state;
                (s.main_turn().is_none() || s.tactical_key(a).is_some())
                    && (s.actor() == self.nodes[0].state.actor()
                        || self.nodes[*id].auto
                        || s.pass_action(a))
            })
            && !g.goals.iter().any(|x| x.at == self.cursor)
        {
            let depth = self
                .path
                .iter()
                .filter(|(id, _)| self.nodes[*id].state.main_turn().is_some())
                .count();
            let pending = self.nodes[self.cursor].state.main_turn().is_none();
            // A small, locally scored parameter ballot is normally consumed in
            // the same simulation. Keep its untried siblings available rather
            // than losing the whole continuation when one argument was poor.
            // They still have to win and pay for a subsequent stage slot.
            if g.split && g.trial && depth >= 2 {
                for (i, &(at, _)) in self.path.iter().enumerate().rev() {
                    let n = &self.nodes[at];
                    if n.state.main_turn().is_some() {
                        break;
                    }
                    if n.state.actor() == self.nodes[0].state.actor()
                        && n.state.local_parameter()
                        && n.policy.exhausted
                        && (2..=4).contains(&n.policy.edges.len())
                        && !g.goals.iter().any(|x| x.at == at)
                    {
                        g.goals.push(Landing {
                            path: self.path[..i].to_vec(),
                            at,
                            depth,
                            pending: true,
                            effort: 0,
                            hint: n.value - self.nodes[0].value,
                        });
                        break;
                    }
                }
            }
            if (1..4).contains(&depth) || (pending && depth == 4) {
                let gain = self.nodes[self.cursor].state.public_margin()
                    - self.nodes[0].state.public_margin();
                let hint = value - self.nodes[0].value + 0.32 * gain as f32;
                g.goals.push(Landing {
                    path: self.path.clone(),
                    at: self.cursor,
                    depth,
                    pending,
                    effort: 0,
                    hint,
                });
            }
        }
        g.path.clear();
        g.first = None;
        g.live = false;
        g.left = 0;
    }

    /// New simulations only. Reuse a prefix in this exact world; no state or
    /// action identities are transported between private determinizations.
    pub(super) fn plan_probe(&mut self, b: &V4SearchBudget) {
        let g = &mut self.g0;
        g.live = true;
        g.changed = false;
        g.trial = false;
        g.split = b.split_visits;
        g.proposal = b.synergy_dfs_proposal;
        g.scout = false;
        g.adaptation = Adaptation::default();
        if let Some(a) = g.paired.pop_front() {
            g.evaluating = Some(a.clone());
            g.first = Some(a);
            return;
        }
        let n = self.nodes[0].visits;
        let warm = (b.first_budget as u32 + if g.split { 2 } else { 0 }).min(b.sims_per_world / 2);
        if g.used >= b.stage_quota || n < warm.max(if g.split { 2 } else { 0 }) {
            return;
        }
        // Pay for a real reply from the stage allocation. Every response ballot
        // is evaluated, including the opponent's private options. A deviation
        // invalidates the script. An opt-in response runs the fresh actor policy.
        if !g.attempted
            && (g.used >= b.stage_quota / 2 || n >= b.sims_per_world / 2)
            && b.fast_pass > 0
        {
            let mut candidates: Vec<_> = g
                .goals
                .iter()
                .filter(|x| !x.pending && x.depth >= 2)
                .collect();
            if !candidates.is_empty() {
                candidates.sort_by(|a, b| b.hint.total_cmp(&a.hint));
                let t = candidates[g.salt % candidates.len().min(4)];
                g.path.extend(t.path.iter().cloned());
                g.used += 1;
                g.verifying = true;
                g.adaptation.target = t.at;
                g.attempted = true;
                return;
            }
        }
        // Interleave shallow coverage and deeper continuations. Tie-breaking
        // rotates over worlds. Prefer progress, then spread visits over sources.
        let preferred = [1, 1, 2, 1, 2, 3][g.used as usize % 6];
        let mut best = None;
        for (k, t) in g.goals.iter().enumerate() {
            let node = &self.nodes[t.at];
            if node.policy.edges.values().all(|e| e.traversals() > 0) {
                continue;
            }
            let acted = if b.synergy_continuation && !t.pending {
                Self::acted_on_path(&self.nodes, &t.path, t.at)
            } else {
                Vec::new()
            };
            let mut visited_syn_keys = Vec::new();
            if b.synergy_continuation && !t.pending {
                for (a, e) in &node.policy.edges {
                    if e.traversals() > 0
                        && let Some(dkey) = node.state.synergy_dedup_key(a)
                        && !visited_syn_keys.contains(&dkey)
                    {
                        visited_syn_keys.push(dkey);
                    }
                }
            }
            let mut reps = BTreeMap::new();
            for (i, (a, e)) in node.policy.edges.iter().enumerate() {
                if e.traversals() > 0 {
                    continue;
                }
                let dedup = if b.synergy_continuation && !t.pending {
                    node.state.synergy_dedup_key(a)
                } else {
                    None
                };
                let Some(src) = (if t.pending {
                    Some((0, i))
                } else if let Some((v, def)) = dedup {
                    Some((v, (1usize << 31) | (def as usize)))
                } else {
                    node.state.tactical_key(a)
                }) else {
                    continue;
                };
                let already_tried_card = dedup.is_some_and(|d| visited_syn_keys.contains(&d));
                let (tier, is_loop) = if b.synergy_continuation && !t.pending && !already_tried_card
                {
                    node.state.synergy_continuation_tier(&acted, a)
                } else {
                    (0, false)
                };
                let base_rank =
                    0.08 * e.log_pi.max(-12.) + if node.state.mobility(a) { 0.52 } else { 0. };
                let cand = (a, base_rank, tier, is_loop);
                let v = reps.entry(src).or_insert(cand);
                if (tier, is_loop) > (v.2, v.3)
                    || ((tier, is_loop) == (v.2, v.3) && base_rank > v.1)
                {
                    *v = cand;
                }
            }
            if reps.is_empty() {
                continue;
            }
            let mut pool: Vec<_> = reps.into_values().collect();
            pool.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| b.3.cmp(&a.3))
                    .then_with(|| b.1.total_cmp(&a.1))
            });
            let active_span = if b.synergy_continuation {
                let high = pool.iter().take_while(|x| x.2 >= 2).count();
                if high > 0 {
                    high
                } else {
                    let any_syn = pool.iter().take_while(|x| x.2 >= 1).count();
                    if any_syn > 0 { any_syn } else { pool.len() }
                }
            } else {
                pool.len()
            };
            let offset = if g.salt.is_multiple_of(3) {
                0
            } else {
                (g.salt + t.effort) % active_span
            };
            let (choice, rank, choice_tier, _) = pool[offset];
            let proposal_bonus = if b.synergy_continuation
                && b.synergy_dfs_proposal
                && choice_tier > 0
                && t.path.first().is_some_and(|(_, root_a)| {
                    self.nodes[0].state.synergy_root_proposal_depth(root_a) >= 2
                }) {
                0.12
            } else {
                0.0
            };
            // A non-Pass choice ends the probe. Re-enter the evaluated ballot
            // as a separately charged tree simulation, without declaring it forced.
            let score = if preferred == t.depth || (t.pending && t.effort == 0) {
                4.
            } else {
                0.
            } + if t.pending && t.effort == 0 { 0.35 } else { 0. }
                + t.hint.clamp(-1., 1.) * 0.55
                + rank * 0.22
                + proposal_bonus
                - t.effort as f32 * 0.55
                + 0.15 / (1. + node.visits as f32).sqrt();
            if best.as_ref().is_none_or(|&(_, _, s)| score > s) {
                best = Some((k, choice.clone(), score));
            }
        }
        if let Some((k, a, _)) = best {
            let t = &mut g.goals[k];
            t.effort += 1;
            g.path.extend(t.path.iter().cloned());
            g.path.push_back((t.at, a));
            g.used += 1;
            g.trial = true;
        }
    }
    pub(super) fn scripted(&mut self, b: &V4SearchBudget) -> Option<P::Action> {
        if let Some(a) = self.g0.first.take() {
            return Some(a);
        }
        let (id, a) = self.g0.path.pop_front()?;
        assert_eq!(id, self.cursor, "review must replay the actual tree");
        let node = &self.nodes[id];
        if self.g0.verifying
            && ((b.adapt_steps == 0 && node.state.response())
                || node.state.actor() != self.nodes[0].state.actor())
        {
            let reply = node.select(b, true);
            if reply != a {
                self.g0.changed = true;
                self.g0.path.clear();
                if node.state.actor() != self.nodes[0].state.actor()
                    && node.state.response()
                    && node.state.pass_action(&a)
                    && !node.state.pass_action(&reply)
                {
                    self.g0.adaptation.counter = Some(id);
                    self.g0.adaptation.remaining = b.adapt_steps;
                }
            }
            return Some(reply);
        }
        // Prior to a counter the player's own choices are the commitment
        // being tested. Do not call a voluntary change of plan a counter.
        if self.g0.verifying && b.adapt_steps > 0 {
            return Some(a);
        }
        if node.state.pass_action(&a) {
            self.g0.conditional.push((id, a.clone()));
        }
        Some(a)
    }

    pub(super) fn roll_pass(
        &mut self,
        b: &V4SearchBudget,
        deadline: Instant,
    ) -> Result<bool, String> {
        let g = &mut self.g0;
        if g.left == 0 || !g.path.is_empty() || g.changed || b.force_beam {
            return Ok(false);
        }
        let node = &mut self.nodes[self.cursor];
        if !node.state.response() {
            // Each new declaration starts its own horizon. Earlier Pass edges
            // are audit data for this simulation, never a stop flag for step N.
            g.left = 0;
            return Ok(false);
        }
        let now = Instant::now();
        if node.policy.edges.is_empty() {
            let p = node.state.project(b.k_enum + 1, false, deadline)?;
            if !p.exact
                || p.actions.len() != p.count
                || p.count > b.k_enum
                || !p.actions.iter().any(|x| node.state.pass_action(x))
            {
                g.left = 0;
                return Ok(false);
            }
            for a in p.actions {
                node.policy.edges.insert(a, Edge::default());
            }
            node.deferred = true;
        }
        let Some(a) = node
            .policy
            .edges
            .keys()
            .find(|a| node.state.pass_action(a))
            .cloned()
        else {
            g.left = 0;
            return Ok(false);
        };
        g.left -= 1;
        g.passes += 1;
        g.conditional.push((self.cursor, a.clone()));
        g.first = Some(a);
        g.elapsed += now.elapsed();
        Ok(true)
    }
    pub(super) fn scheduled(&self) -> bool {
        !self.g0.path.is_empty() || self.g0.first.is_some()
    }
    pub(super) fn stage_parameter(&self) -> Option<P::Action> {
        if !self.g0.trial || self.g0.salt.is_multiple_of(3) {
            return None;
        }
        let node = &self.nodes[self.cursor];
        let n = node.policy.edges.len();
        if n < 2 {
            return None;
        }
        node.policy
            .edges
            .keys()
            .nth((self.g0.salt + self.g0.used as usize) % n)
            .cloned()
    }
}

pub(super) struct Review<A> {
    keys: Vec<A>,
    locked: bool,
}
impl<A> Review<A> {
    pub fn new() -> Self {
        Self {
            keys: vec![],
            locked: false,
        }
    }
}

impl<P: Position> Search<P> {
    #[cfg(feature = "python")]
    pub(crate) fn split_visits(&self) -> bool {
        self.budget.split_visits
    }
    #[cfg(feature = "python")]
    pub(crate) fn accounts(&self, paired: bool) -> (Vec<Vec<u32>>, Vec<Vec<Option<f32>>>) {
        self.trees
            .iter()
            .map(|t| {
                t.nodes[0]
                    .policy
                    .edges
                    .values()
                    .map(|e| {
                        let a = if paired { &e.paired } else { &e.probe };
                        (a.n, a.mean())
                    })
                    .unzip()
            })
            .unzip()
    }
    #[cfg(feature = "python")]
    pub(crate) fn responses(&self) -> Vec<(usize, Response)> {
        self.trees
            .iter()
            .enumerate()
            .flat_map(|(w, t)| t.g0.responses.iter().map(move |&r| (w, r)))
            .collect()
    }
    #[cfg(feature = "python")]
    pub(crate) fn begin_wave(&mut self) -> bool {
        if self.check_stop() {
            return false;
        }
        if self.budget.guard_ms > 0 && self.clock.issued.is_none() {
            let estimate = self.clock.estimate(
                self.pending
                    .iter()
                    .any(|p| p.leaf.kind != EvaluationKind::Enumerate),
            );
            if self.deadline.saturating_duration_since(Instant::now()) <= estimate {
                self.stats.guarded = true;
                self.check_stop();
                return false;
            }
            self.clock.issued = Some(Instant::now());
        }
        true
    }
    #[cfg(feature = "python")]
    pub(crate) fn conditional_edges(&self) -> Vec<(usize, usize, usize, u32)> {
        let mut out = vec![];
        for (w, t) in self.trees.iter().enumerate() {
            for (i, n) in t.nodes.iter().enumerate() {
                for (j, e) in n.policy.edges.values().enumerate() {
                    if e.conditional > 0 {
                        out.push((w, i, j, e.conditional));
                    }
                }
            }
        }
        out
    }
    #[cfg(feature = "python")]
    pub(crate) fn verified(&self) -> Vec<(usize, usize, bool)> {
        self.trees
            .iter()
            .enumerate()
            .flat_map(|(w, t)| t.g0.verified.iter().map(move |&(id, same)| (w, id, same)))
            .collect()
    }
    pub(super) fn parallel_step(&mut self) -> Result<(), String> {
        use rayon::prelude::*;
        let end = self.deadline;
        let mut waiting = vec![false; self.trees.len()];
        // Fill free slots once more when some worlds backed up completed
        // leaves while others asked for another ballot. No virtual visits.
        for round in 0..2 {
            let begin = Instant::now();
            let b = &self.budget;
            let offsets: Vec<_> = self
                .trees
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    if waiting[i] {
                        return None;
                    }
                    let before = self.started_sims;
                    if t.nodes[0].visits < b.sims_per_world && t.cursor == 0 {
                        self.started_sims += 1;
                    }
                    Some(before)
                })
                .collect();
            let batch: Vec<_> = self
                .trees
                .par_iter_mut()
                .zip(offsets)
                .map(|(t, offset)| {
                    let Some(mut offset) = offset else {
                        return Ok((None, 0));
                    };
                    let mut stats = Telemetry::default();
                    // Don't strand a worker at an exact singleton until another
                    // world completes an unrelated GPU wave.
                    let query = loop {
                        if t.nodes[0].visits >= b.sims_per_world {
                            break None;
                        }
                        let Some(width) = t.walk(b, end, &mut stats, &mut offset)? else {
                            break None;
                        };
                        if Instant::now() >= end {
                            break None;
                        }
                        let cap = if b.force_beam {
                            width.max(2)
                        } else {
                            b.k_enum.saturating_add(1).max(width).max(2)
                        };
                        let node = &mut t.nodes[t.cursor];
                        let p = node.state.project(cap, false, end)?;
                        if b.skip_forced
                            && p.exact
                            && p.count == 1
                            && p.actions.len() == 1
                            && t.skipped < 64
                        {
                            let forced =
                                node.policy.union(&[(p.actions[0].clone(), 0.)], Some(1))?;
                            node.policy.install(&forced, 1, None);
                            node.auto = true;
                            node.deferred = false;
                            continue;
                        }
                        break Some((width, p));
                    };
                    Ok::<_, String>((query, stats.quiescence_steps))
                })
                .collect::<Result<_, _>>()?;
            self.advancing += begin.elapsed();
            for (i, (q, steps)) in batch.into_iter().enumerate() {
                self.stats.quiescence_steps += steps;
                if let Some((width, proj)) = q
                    && Instant::now() < end
                {
                    self.install_request(Some(i), width, proj)?;
                    waiting[i] = true;
                }
            }
            let n = self.trees.iter().map(|t| t.nodes[0].visits).min().unwrap();
            // Synchronize only when the next root widening is actually due.
            // A Beam root can remain non-exhausted for the entire search.
            if round == 1
                || self.pending.is_empty()
                || waiting.iter().all(|x| *x)
                || self.trees[0].nodes[0]
                    .policy
                    .next_width(&self.budget, n)
                    .is_some()
                || Instant::now() >= end
            {
                break;
            }
            self.schedule_review(n);
        }
        Ok(())
    }
    pub(super) fn schedule_review(&mut self, min_visits: u32) {
        let b = &self.budget;
        if b.review_top_k < 2
            || (b.split_visits && min_visits < 2)
            || self.review.locked
            || min_visits
                < (b.sims_per_world / 2)
                    .min(b.sims_per_world - b.review_rounds * b.review_top_k as u32)
        {
            return;
        }
        self.review.locked = true;
        let node = &self.trees[0].nodes[0];
        if node.state.main_turn().is_none() {
            return;
        }
        let mut ranks = vec![];
        for a in node.policy.edges.keys() {
            let mut sum = 0.;
            let mut n = 0u32;
            let mut covered = 0;
            for t in &self.trees {
                let root = &t.nodes[0];
                let e = &root.policy.edges[a];
                if e.visits == 0 && e.probe.n == 0 {
                    continue;
                }
                covered += 1;
                n += e.visits;
                // Probe estimates are nomination signals only. Paired votes
                // below use freshly collected values on a common world set.
                let q = e.probe.mean().unwrap_or_else(|| e.q(root.value));
                // Recent public main-phase landings supply a bounded potential
                // signal. Pairwise voting below never uses this optimistic score.
                let gain =
                    t.g0.goals
                        .iter()
                        .filter(|x| x.path[0].1 == *a)
                        .map(|x| x.hint)
                        .fold(0., f32::max);
                sum += q + 0.2 * gain.min(1.);
            }
            if covered > 0 {
                ranks.push((a.clone(), n, sum / covered as f32, covered));
            }
        }
        if ranks.len() < 2 {
            return;
        }
        ranks.sort_by_key(|x| std::cmp::Reverse(x.1));
        let base = ranks.remove(0);
        if b.split_visits && base.1 == 0 {
            return;
        }
        self.review.keys.push(base.0);
        ranks.retain(|(a, _, _, _)| node.state.tactical_key(a).is_some());
        ranks.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| b.3.cmp(&a.3)));
        self.review
            .keys
            .extend(ranks.into_iter().take(b.review_top_k - 1).map(|x| x.0));
        if self.review.keys.len() < 2 {
            return;
        }
        for t in &mut self.trees {
            for _ in 0..b.review_rounds {
                t.g0.paired.extend(self.review.keys.iter().cloned());
            }
        }
    }
    /// Only complete blocks (every candidate, every world) are comparable.
    /// Keep the baseline unless a paired, risk-adjusted improvement survives
    /// a standard-error margin. No log-prior or majority-visit gate here.
    pub(super) fn review_vote(&self, actions: &[P::Action], visits: &[Vec<u32>]) -> Option<usize> {
        let keys = &self.review.keys;
        if keys.len() < 2 {
            return None;
        }
        let rounds = self
            .trees
            .iter()
            .map(|t| t.g0.checked.len() / keys.len())
            .min()?;
        if rounds == 0 || (self.budget.split_visits && rounds < self.budget.review_rounds as usize)
        {
            return None;
        }
        let mass = self.weights.as_ref().map_or(self.trees.len() as f64, |w| {
            w.iter().map(|x| *x as f64).sum()
        });
        let mut best = None;
        for (j, key) in keys.iter().enumerate() {
            let i = actions.iter().position(|a| a == key)?;
            if !self.budget.split_visits && visits.iter().any(|row| row[i] == 0) {
                return None;
            }
            let mut mean = 0.;
            let mut moment = 0.;
            let mut squares = 0.;
            for (w, t) in self.trees.iter().enumerate() {
                let mut d = 0.;
                for k in 0..rounds {
                    let block = &t.g0.checked[k * keys.len()..];
                    if block[j].0 != *key || block[0].0 != keys[0] {
                        return None;
                    }
                    d += f64::from(block[j].1 - block[0].1) / rounds as f64;
                }
                let p = self.weights.as_ref().map_or(1., |x| x[w] as f64) / mass;
                mean += p * d;
                moment += p * d * d;
                squares += p * p;
            }
            let score = mean
                - (moment - mean * mean).max(0.).sqrt()
                    * (squares.sqrt() + f64::from(self.budget.risk_lambda));
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((i, score));
            }
        }
        best.map(|(i, _)| i)
    }
}
