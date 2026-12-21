//! Two-stage autoregressive belief for a single, explicitly supplied candidate deck.
//!
//! P0 is uniform on all compatible allocations of *physical* copies. The model
//! scores the ordered restricted slots and a canonical hand multiset. Shuffling
//! the remaining copies is independent of the learned distribution and its NLL.
//! Neither a hidden deck list nor engine identities are accessible here.

use super::OppDecklistVisibility;
use tcg_core::random::{RngSource, shuffle, uniform_below};

#[derive(Clone, Debug)]
pub struct BeliefSpec {
    ids: Vec<u32>,
    stock: Vec<u16>,
    // One bit per canonical restricted slot, indexed by card type.
    roles: Vec<u8>,
    slots: usize,
    hand_size: usize,
    visibility: OppDecklistVisibility,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BeliefStage {
    Concealed,
    Hand,
    Complete,
}

/// All columns follow BeliefSpec::card_ids. Masked probabilities are -infinity.
/// For a closed-list network, legal hand logits start at 0 before the residual.
#[derive(Clone, Debug)]
pub struct BeliefStep {
    pub stage: BeliefStage,
    pub mask: Vec<bool>,
    pub log_prior: Vec<f64>,
    pub log_prob: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeliefScore {
    pub log_p_con: f64,
    pub log_p_hand: f64,
    pub log_p_joint: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BeliefSample {
    pub concealed: Vec<u32>,
    pub hand: Vec<u32>,
    pub deck: Vec<u32>,
    pub log_p_con: f64,
    pub log_p_hand: f64,
    pub log_p_joint: f64,
}

// Keep integer multiplicities for exact zero-residual draws in ordinary decks.
// Large combinations switch to log space instead of overflowing or clipping.
#[derive(Clone, Copy)]
enum Count {
    Exact(u128),
    Log(f64),
}

impl Count {
    fn log(self) -> f64 {
        match self {
            Self::Exact(n) => (n as f64).ln(),
            Self::Log(x) => x,
        }
    }

    fn times(self, other: Self) -> Self {
        if let (Self::Exact(a), Self::Exact(b)) = (self, other)
            && let Some(n) = a.checked_mul(b)
        {
            return Self::Exact(n);
        }
        Self::Log(self.log() + other.log())
    }

    fn plus(self, other: Self) -> Self {
        if let (Self::Exact(a), Self::Exact(b)) = (self, other)
            && let Some(n) = a.checked_add(b)
        {
            return Self::Exact(n);
        }
        let (a, b) = (self.log(), other.log());
        Self::Log(a.max(b) + (-(a - b).abs()).exp().ln_1p())
    }
}

fn choose(n: usize, k: usize) -> Count {
    if k > n {
        return Count::Exact(0);
    }
    let k = k.min(n - k);
    let mut value = 1u128;
    for j in 1..=k {
        let Some(product) = value.checked_mul((n - k + j) as u128) else {
            return Count::Log(
                (value as f64).ln()
                    + (j..=k)
                        .map(|i| ((n - k + i) as f64 / i as f64).ln())
                        .sum::<f64>(),
            );
        };
        value = product / (j as u128);
    }
    Count::Exact(value)
}

/// Number of k-subsets of a pile and its suffix using at least t from the pile.
/// At t=1 Vandermonde gives C(n+suffix,k)-C(suffix,k), evaluated without
/// subtracting two nearly equal floating-point numbers.
fn tail(n: usize, suffix: usize, k: usize, t: usize) -> Count {
    (t.max(k.saturating_sub(suffix))..=n.min(k)).fold(Count::Exact(0), |z, m| {
        z.plus(choose(n, m).times(choose(suffix, k - m)))
    })
}

fn normalize(logits: &mut [f64]) -> Result<(), String> {
    let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !peak.is_finite() {
        return Err("no legal completion for belief prefix".into());
    }
    let log_z = logits.iter().map(|&x| (x - peak).exp()).sum::<f64>().ln();
    for x in logits {
        *x = (*x - peak) - log_z;
    }
    Ok(())
}

impl BeliefSpec {
    /// Inventory excludes all observations fixed by the caller, including known
    /// deck positions. Eligibility is ordered by slot. Card IDs may be sparse.
    pub fn new(
        mut inventory: Vec<(u32, u16)>,
        eligible: Vec<Vec<u32>>,
        hand_size: usize,
    ) -> Result<Self, String> {
        let slots = eligible.len();
        if slots > 4 {
            return Err("at most four restricted slots are supported".into());
        }
        inventory.sort_unstable_by_key(|p| p.0);
        if inventory.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err("duplicate belief inventory id".into());
        }
        let total = inventory
            .iter()
            .try_fold(0u32, |sum, p| sum.checked_add(u32::from(p.1)))
            .ok_or("belief inventory too large")? as usize;
        if total < slots || hand_size > total - slots {
            return Err("too few copies to fill belief slots".into());
        }
        let (ids, stock): (Vec<_>, Vec<_>) = inventory.into_iter().unzip();
        let mut roles = vec![0u8; ids.len()];
        for (s, choices) in eligible.iter().enumerate() {
            for card in choices {
                if let Ok(i) = ids.binary_search(card) {
                    roles[i] |= 1 << s;
                }
            }
        }
        let spec = Self {
            ids,
            stock,
            roles,
            slots,
            hand_size,
            visibility: OppDecklistVisibility::KnownToViewer,
        };
        if slots > 0
            && spec
                .restricted(&spec.stock, 0)
                .iter()
                .all(|n| matches!(n, Count::Exact(0)))
        {
            return Err("no feasible assignment of restricted slots".into());
        }
        Ok(spec)
    }

    /// A closed-list decoder uses the feasibility mask but no hypergeometric
    /// hand logit. A deck-conditioned P0 always requires an explicit deck D.
    pub fn with_visibility(mut self, visibility: OppDecklistVisibility) -> Self {
        self.visibility = visibility;
        self
    }

    pub fn card_ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn inventory(&self) -> Vec<(u32, u16)> {
        self.ids
            .iter()
            .copied()
            .zip(self.stock.iter().copied())
            .collect()
    }
    pub fn eligible(&self) -> Vec<Vec<u32>> {
        (0..self.slots)
            .map(|s| {
                self.ids
                    .iter()
                    .zip(&self.roles)
                    .filter_map(|(&id, &bits)| (bits & (1 << s) != 0).then_some(id))
                    .collect()
            })
            .collect()
    }
    pub fn hand_size(&self) -> usize {
        self.hand_size
    }

    fn restricted(&self, stock: &[u16], slot: usize) -> Vec<Count> {
        // At most three slots follow the current one. For each subset of
        // those slots, count copies eligible for their intersection once.
        let next = slot + 1;
        let mut intersections = [0u128; 8];
        for (&copies, &roles) in stock.iter().zip(&self.roles) {
            let eligible = roles >> next;
            let mut subset = eligible;
            while subset != 0 {
                intersections[usize::from(subset)] += u128::from(copies);
                subset = (subset - 1) & eligible;
            }
        }
        stock
            .iter()
            .zip(&self.roles)
            .map(|(&copies, &roles)| {
                if copies == 0 || roles & (1 << slot) == 0 {
                    return Count::Exact(0);
                }
                let eligible = roles >> next;
                let n = |mask: u8| {
                    intersections[usize::from(mask)] - u128::from(eligible & mask == mask)
                };
                // Inclusion-exclusion on equal physical copies. The three pairwise
                // collisions all intersect in the triple collision, hence +2.
                let z = match self.slots - next {
                    0 => 1,
                    1 => n(1),
                    2 => n(1) * n(2) - n(3),
                    3 => n(1) * n(2) * n(4) + 2 * n(7) - n(3) * n(4) - n(5) * n(2) - n(6) * n(1),
                    _ => unreachable!(),
                };
                Count::Exact(u128::from(copies) * z)
            })
            .collect()
    }

    fn hand_weights(&self, stock: &[u16], prefix: &[u32]) -> Vec<Count> {
        let remaining = self.hand_size - prefix.len();
        let prev = prefix
            .last()
            .map_or(0, |id| self.ids.binary_search(id).unwrap());
        let t = prefix
            .iter()
            .rev()
            .take_while(|&&id| id == self.ids[prev])
            .count();
        let r = usize::from(stock[prev]) + t;
        let fixed = choose(r, t);
        let mut weights = vec![Count::Exact(0); stock.len()];
        let mut suffix = 0;
        for i in (prev..stock.len()).rev() {
            let n = usize::from(stock[i]);
            if n > 0 && n + suffix >= remaining {
                // Continuation numerator D_(t+1); on a jump use C(r,t)
                // times the number of remaining subsets whose minimum is i.
                // Summing these disjoint numerators gives exactly D_t.
                weights[i] = if self.visibility == OppDecklistVisibility::UnknownToViewer {
                    Count::Exact(1)
                } else if i == prev {
                    tail(r, suffix, remaining + t, t + 1)
                } else {
                    fixed.times(tail(n, suffix, remaining, 1))
                };
            }
            suffix += n;
        }
        weights
    }

    fn conditional(
        &self,
        stock: &[u16],
        con_len: usize,
        hand: &[u32],
        residual: Option<&[f64]>,
    ) -> Result<(BeliefStep, Vec<Count>), String> {
        let (stage, weights) = if con_len < self.slots {
            (BeliefStage::Concealed, self.restricted(stock, con_len))
        } else if hand.len() < self.hand_size {
            (BeliefStage::Hand, self.hand_weights(stock, hand))
        } else {
            (BeliefStage::Complete, vec![Count::Exact(0); stock.len()])
        };
        let mut log_prior: Vec<_> = weights.iter().map(|n| n.log()).collect();
        if stage != BeliefStage::Complete
            && !(stage == BeliefStage::Hand
                && self.visibility == OppDecklistVisibility::UnknownToViewer)
        {
            normalize(&mut log_prior)?;
        }
        let mask = log_prior.iter().map(|x| x.is_finite()).collect();
        let mut log_prob = log_prior.clone();
        if let Some(delta) = residual {
            if stage == BeliefStage::Complete
                || delta.len() != stock.len()
                || !delta.iter().all(|x| x.is_finite())
            {
                return Err("invalid residual row for belief prefix".into());
            }
            for (x, d) in log_prob.iter_mut().zip(delta) {
                *x += d;
            }
        }
        if stage != BeliefStage::Complete {
            normalize(&mut log_prob)?;
        }
        Ok((
            BeliefStep {
                stage,
                mask,
                log_prior,
                log_prob,
            },
            weights,
        ))
    }

    /// Exact next-step mask, reference logits and normalized log probabilities.
    /// A completed assignment has an all-false mask. Invalid prefixes are errors.
    pub fn step(
        &self,
        concealed: &[u32],
        hand: &[u32],
        residual: Option<&[f64]>,
    ) -> Result<BeliefStep, String> {
        if concealed.len() > self.slots
            || hand.len() > self.hand_size
            || (!hand.is_empty() && concealed.len() != self.slots)
            || hand.windows(2).any(|p| p[0] > p[1])
        {
            return Err("invalid order or length of belief prefix".into());
        }
        let mut stock = self.stock.clone();
        for (slot, id) in concealed.iter().chain(hand).enumerate() {
            let i = self
                .ids
                .binary_search(id)
                .map_err(|_| "unknown belief card id")?;
            if slot < self.slots && self.roles[i] & (1 << slot) == 0 {
                return Err("ineligible restricted card".into());
            }
            stock[i] = stock[i]
                .checked_sub(1)
                .ok_or("belief copy count exceeded")?;
        }
        self.conditional(&stock, concealed.len(), hand, residual)
            .map(|p| p.0)
    }

    // Shared state transition for teacher forcing and stochastic decoding.
    // Residual rows are ordered by restricted slots, then by hand position.
    fn run(
        &self,
        residuals: Option<&[Vec<f64>]>,
        mut select: impl FnMut(usize, &BeliefStep, &[Count]) -> Result<usize, String>,
    ) -> Result<BeliefSample, String> {
        let len = self.slots + self.hand_size;
        if residuals.is_some_and(|rows| rows.len() != len) {
            return Err("one residual row required per belief step".into());
        }
        let mut stock = self.stock.clone();
        let mut concealed = Vec::with_capacity(self.slots);
        let mut hand = Vec::with_capacity(self.hand_size);
        let mut log_p_con = 0.;
        let mut log_p_hand = 0.;
        for j in 0..len {
            let (step, weights) = self.conditional(
                &stock,
                concealed.len(),
                &hand,
                residuals.map(|rows| rows[j].as_slice()),
            )?;
            let i = select(j, &step, &weights)?;
            if !step.mask[i] {
                return Err("illegal belief assignment".into());
            }
            stock[i] -= 1;
            if j < self.slots {
                concealed.push(self.ids[i]);
                log_p_con += step.log_prob[i];
            } else {
                hand.push(self.ids[i]);
                log_p_hand += step.log_prob[i];
            }
        }
        let deck = self
            .ids
            .iter()
            .zip(stock)
            .flat_map(|(&id, n)| std::iter::repeat_n(id, usize::from(n)))
            .collect();
        Ok(BeliefSample {
            concealed,
            hand,
            deck,
            log_p_con,
            log_p_hand,
            log_p_joint: log_p_con + log_p_hand,
        })
    }

    fn force(
        &self,
        concealed: &[u32],
        hand: &[u32],
        residuals: Option<&[Vec<f64>]>,
    ) -> Result<BeliefSample, String> {
        if concealed.len() != self.slots || hand.len() != self.hand_size {
            return Err("incomplete belief assignment".into());
        }
        let mut ids = concealed.iter().chain(hand);
        self.run(residuals, |_, _, _| {
            self.ids
                .binary_search(ids.next().unwrap())
                .map_err(|_| "unknown belief card id".into())
        })
    }

    /// Validate all labels and return the exact teacher-forced probabilities.
    pub fn score(
        &self,
        concealed: &[u32],
        hand: &[u32],
        residuals: Option<&[Vec<f64>]>,
    ) -> Result<BeliefScore, String> {
        let result = self.force(concealed, hand, residuals)?;
        Ok(BeliefScore {
            log_p_con: result.log_p_con,
            log_p_hand: result.log_p_hand,
            log_p_joint: result.log_p_joint,
        })
    }

    /// Preserve an external autoregressive prediction and only randomize the
    /// still unknown deck. No prediction is resampled or silently normalized.
    pub fn complete(
        &self,
        concealed: &[u32],
        hand: &[u32],
        rng: &mut impl RngSource,
        residuals: Option<&[Vec<f64>]>,
    ) -> Result<BeliefSample, String> {
        let mut result = self.force(concealed, hand, residuals)?;
        shuffle(&mut result.deck, rng).map_err(|e| e.to_string())?;
        Ok(result)
    }

    /// Draw restricted slots first, then a nondecreasing hand, then shuffle
    /// the rest. Optional residuals follow the exact same column order as step.
    pub fn sample(
        &self,
        rng: &mut impl RngSource,
        residuals: Option<&[Vec<f64>]>,
    ) -> Result<BeliefSample, String> {
        let mut result = self.run(residuals, |j, step, weights| {
            if residuals.is_none_or(|rows| rows[j].iter().all(|&x| x == 0.))
                && let Some(total) = weights.iter().try_fold(0u64, |sum, n| match n {
                    Count::Exact(k) => sum.checked_add(u64::try_from(*k).ok()?),
                    Count::Log(_) => None,
                })
            {
                let mut x = u128::from(uniform_below(rng, total).map_err(|e| e.to_string())?);
                for (i, &n) in weights.iter().enumerate() {
                    let Count::Exact(k) = n else { unreachable!() };
                    if x < k {
                        return Ok(i);
                    }
                    x -= k;
                }
            }
            let mut u =
                (rng.next_u64().map_err(|e| e.to_string())? >> 11) as f64 / ((1u64 << 53) as f64);
            let mut last = None;
            for (i, &log_p) in step.log_prob.iter().enumerate() {
                let p = log_p.exp();
                if p > 0. {
                    last = Some(i);
                    if u < p {
                        return Ok(i);
                    }
                    u -= p;
                }
            }
            last.ok_or_else(|| "empty belief distribution".to_owned())
        })?;
        shuffle(&mut result.deck, rng).map_err(|e| e.to_string())?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tcg_core::random::Xoshiro256PlusPlus;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn four_world_marginal_and_zero_dead_ends() {
        let spec = BeliefSpec::new(vec![(1, 1), (2, 1), (3, 1)], vec![vec![1, 2]], 1).unwrap();
        let mut marginal = [0.; 3];
        for (c, h) in [(1, 2), (1, 3), (2, 1), (2, 3)] {
            let score = spec.score(&[c], &[h], None).unwrap();
            close(score.log_p_con.exp(), 0.5);
            close(score.log_p_hand.exp(), 0.5);
            close(score.log_p_joint.exp(), 0.25);
            marginal[h as usize - 1] += score.log_p_joint.exp();
        }
        for (got, expect) in marginal.into_iter().zip([0.25, 0.25, 0.5]) {
            close(got, expect);
        }
        let spec = BeliefSpec::new(vec![(0, 1), (1, 1)], vec![vec![0, 1], vec![0]], 0).unwrap();
        assert_eq!(spec.step(&[], &[], None).unwrap().mask, [false, true]);
        assert!(spec.step(&[0], &[], None).is_err());
    }

    // A copy is identified by its index, even if the face is repeated.
    // Enumerate actual permutations, then forget order inside hand and deck.
    type Outcomes = BTreeMap<(Vec<u32>, Vec<u32>), usize>;
    fn enumerate(
        cards: &mut [u32],
        slot: usize,
        eligible: &[Vec<u32>],
        k: usize,
        out: &mut Outcomes,
    ) {
        if slot == cards.len() {
            let m = eligible.len();
            let mut hand = cards[m..m + k].to_vec();
            hand.sort_unstable();
            *out.entry((cards[..m].to_vec(), hand)).or_default() += 1;
            return;
        }
        for i in slot..cards.len() {
            if slot < eligible.len() && !eligible[slot].contains(&cards[i]) {
                continue;
            }
            cards.swap(slot, i);
            enumerate(cards, slot + 1, eligible, k, out);
            cards.swap(slot, i);
        }
    }

    fn verify(
        cards: &mut [u32],
        inventory: &[(u32, u16)],
        eligible: &[Vec<u32>],
        k: usize,
    ) -> usize {
        let mut outcomes = Outcomes::new();
        enumerate(cards, 0, eligible, k, &mut outcomes);
        let spec = BeliefSpec::new(inventory.to_vec(), eligible.to_vec(), k);
        if outcomes.is_empty() {
            assert!(spec.is_err());
            return 0;
        }
        let spec = spec.unwrap();
        let total = outcomes.values().sum::<usize>() as f64;
        let mut prefixes = BTreeMap::<(Vec<u32>, Vec<u32>), Vec<usize>>::new();
        for ((con, hand), count) in &outcomes {
            let score = spec.score(con, hand, None).unwrap();
            let expected = *count as f64 / total;
            close(score.log_p_joint.exp(), expected);
            close(score.log_p_joint, expected.ln());
            assert_eq!(score.log_p_joint, score.log_p_con + score.log_p_hand);
            for (j, x) in con.iter().chain(hand).enumerate() {
                let key = (
                    con[..con.len().min(j)].to_vec(),
                    hand[..j.saturating_sub(con.len())].to_vec(),
                );
                let row = prefixes
                    .entry(key)
                    .or_insert_with(|| vec![0; inventory.len()]);
                row[spec.card_ids().binary_search(x).unwrap()] += count;
            }
        }
        for ((con, hand), row) in prefixes {
            let step = spec.step(&con, &hand, None).unwrap();
            let z = row.iter().sum::<usize>() as f64;
            for (i, n) in row.into_iter().enumerate() {
                assert_eq!(step.mask[i], n != 0);
                close(step.log_prior[i].exp(), n as f64 / z);
                close(step.log_prob[i].exp(), n as f64 / z);
            }
        }
        outcomes.len()
    }

    #[test]
    fn exhaustive_physical_permutations_and_all_prefixes() {
        let mut short = (0, 0);
        let mut all = (0, 0);
        let subsets: Vec<Vec<u32>> = (1..8)
            .map(|bits| (0..3).filter(|i| bits & (1 << i) != 0).collect())
            .collect();
        for code in 0..27u16 {
            let inventory = vec![(0, code % 3), (1, code / 3 % 3), (2, code / 9)];
            let mut cards: Vec<_> = inventory
                .iter()
                .flat_map(|&(id, n)| std::iter::repeat_n(id, usize::from(n)))
                .collect();
            for m in 0..=2u32 {
                for mut scenario in 0..7usize.pow(m) {
                    let eligible: Vec<_> = (0..m)
                        .map(|_| {
                            let choices = subsets[scenario % 7].clone();
                            scenario /= 7;
                            choices
                        })
                        .collect();
                    if cards.len() < eligible.len() {
                        continue;
                    }
                    for k in 0..=cards.len() - eligible.len() {
                        let n = verify(&mut cards, &inventory, &eligible, k);
                        all.0 += usize::from(n > 0);
                        all.1 += n;
                        if k <= 2 {
                            short.0 += usize::from(n > 0);
                            short.1 += n;
                        }
                    }
                }
            }
        }
        assert_eq!(short, (2412, 7140));
        assert_eq!(all, (2788, 8424));
        println!("BELIEF\tconfigs={}\toutcomes={}", all.0, all.1);
    }

    #[test]
    fn four_slots_residuals_and_teacher_forcing_share_transitions() {
        let eligible = vec![vec![4, 7, 11], vec![4, 11], vec![7, 11], vec![4, 7, 11]];
        let inventory = vec![(7, 2), (11, 3), (4, 2)];
        verify(&mut [4, 4, 7, 7, 11, 11, 11], &inventory, &eligible, 2);
        let spec = BeliefSpec::new(inventory, eligible, 2).unwrap();
        let mut rng = Xoshiro256PlusPlus::from_seed(1);
        let rows: Vec<_> = (0..6)
            .map(|j| vec![0.2 * f64::from(j), 0.5, -0.9])
            .collect();
        for _ in 0..64 {
            let sample = spec.sample(&mut rng, Some(&rows)).unwrap();
            let score = spec
                .score(&sample.concealed, &sample.hand, Some(&rows))
                .unwrap();
            assert_eq!(score.log_p_joint, sample.log_p_joint);
            assert_eq!(score.log_p_con, sample.log_p_con);
            assert_eq!(score.log_p_hand, sample.log_p_hand);
            let mut all = sample.deck.clone();
            all.extend(&sample.hand);
            all.extend(&sample.concealed);
            all.sort_unstable();
            assert_eq!(all, [4, 4, 7, 7, 11, 11, 11]);
            let mut logp = 0.;
            for (j, id) in sample.concealed.iter().chain(&sample.hand).enumerate() {
                let step = spec
                    .step(
                        &sample.concealed[..j.min(4)],
                        &sample.hand[..j.saturating_sub(4)],
                        None,
                    )
                    .unwrap();
                let mass: Vec<_> = step
                    .log_prior
                    .iter()
                    .zip(&rows[j])
                    .map(|(a, b)| (a + b).exp())
                    .collect();
                let i = spec.card_ids().binary_search(id).unwrap();
                logp += (mass[i] / mass.iter().sum::<f64>()).ln();
            }
            close(logp, sample.log_p_joint);
        }
    }

    #[test]
    fn closed_network_hides_hand_prior_preserving_exact_mask() {
        let spec = BeliefSpec::new(vec![(7, 3), (9, 2), (11, 1)], vec![], 2).unwrap();
        let open = spec.step(&[], &[], None).unwrap();
        close(open.log_prior[0].exp(), 12. / 15.);
        let closed = spec.with_visibility(OppDecklistVisibility::UnknownToViewer);
        let step = closed.step(&[], &[], None).unwrap();
        assert_eq!(step.mask, open.mask);
        assert_eq!(step.mask, [true, true, false]);
        assert_eq!(step.log_prior, [0., 0., f64::NEG_INFINITY]);
        close(step.log_prob[0].exp(), 0.5);
        let delta = [0., 2f64.ln(), 1000.];
        close(
            closed.step(&[], &[], Some(&delta)).unwrap().log_prob[1].exp(),
            2. / 3.,
        );
    }

    #[test]
    fn complete_shuffles_only_the_unassigned_deck() {
        let spec = BeliefSpec::new(vec![(1, 3), (8, 1), (13, 2)], vec![vec![1, 8]], 2).unwrap();
        let mut rng = Xoshiro256PlusPlus::from_seed(3);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..32 {
            let mut sample = spec.complete(&[8], &[1, 13], &mut rng, None).unwrap();
            assert_eq!(sample.concealed, [8]);
            assert_eq!(sample.hand, [1, 13]);
            assert_eq!(
                sample.log_p_joint,
                spec.score(&[8], &[1, 13], None).unwrap().log_p_joint
            );
            seen.insert(sample.deck.clone());
            sample.deck.sort_unstable();
            assert_eq!(sample.deck, [1, 1, 13]);
        }
        assert_eq!(seen.len(), 3);
        assert!(spec.complete(&[8], &[13, 1], &mut rng, None).is_err());
    }

    #[test]
    fn invalid_prefixes_and_large_combinations() {
        let spec = BeliefSpec::new(vec![(1, 2), (9, 1)], vec![vec![1, 9]], 2).unwrap();
        assert!(spec.step(&[], &[1], None).is_err());
        assert!(spec.step(&[1], &[9], None).is_err());
        assert!(spec.step(&[1], &[9, 1], None).is_err());
        assert!(spec.step(&[1], &[1, 1], None).is_err());
        assert!(spec.score(&[9], &[1], None).is_err());
        assert!(spec.step(&[], &[], Some(&[1., f64::NAN])).is_err());
        assert!(spec.step(&[], &[], Some(&[])).is_err());
        assert_eq!(
            spec.step(&[1], &[1, 9], None).unwrap().stage,
            BeliefStage::Complete
        );
        assert!(BeliefSpec::new(vec![(1, 6)], vec![vec![1]; 5], 1).is_err());
        let large = BeliefSpec::new(vec![(0, 1), (1, 255)], vec![], 128).unwrap();
        let step = large.step(&[], &[], None).unwrap();
        close(step.log_prob[0].exp(), 0.5);
        close(step.log_prob[1].exp(), 0.5);
    }
}
