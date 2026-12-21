//! Integer domains as sorted disjoint closed intervals. Minkowski sums preserve holes
//! without allocating a table proportional to the largest representable amount.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Domain(Vec<(u32, u32)>);
impl Domain {
    pub fn interval(lo: u32, hi: u32) -> Self {
        Self(if lo <= hi { vec![(lo, hi)] } else { vec![] })
    }
    pub fn sparse(values: impl IntoIterator<Item = u32>) -> Self {
        Self::union(values.into_iter().map(|v| (v, v)).collect())
    }
    fn union(mut ranges: Vec<(u32, u32)>) -> Self {
        ranges.sort_unstable();
        let mut intervals: Vec<(u32, u32)> = Vec::new();
        for (lo, hi) in ranges {
            if let Some(last) = intervals.last_mut()
                && lo <= last.1.saturating_add(1)
            {
                last.1 = last.1.max(hi)
            } else {
                intervals.push((lo, hi))
            }
        }
        Self(intervals)
    }
    pub fn contains(&self, v: u32) -> bool {
        self.intersects(v.into(), v.into())
    }
    fn intersects(&self, lo: u64, hi: u64) -> bool {
        let i = self.0.partition_point(|&(_, end)| u64::from(end) < lo);
        self.0
            .get(i)
            .is_some_and(|&(start, _)| u64::from(start) <= hi)
    }
    fn format(&self) -> Option<(usize, u8)> {
        let hi = self.0.last()?.1;
        Some(if hi <= 15 {
            (1, 16)
        } else {
            ((hi.ilog10() + 1) as usize, 10)
        })
    }
    pub fn encode(&self, value: u32) -> Option<Vec<u8>> {
        if !self.contains(value) {
            return None;
        }
        let (width, base) = self.format()?;
        let mut digits = vec![0; width];
        let mut v = value;
        for d in digits.iter_mut().rev() {
            *d = (v % u32::from(base)) as u8;
            v /= u32::from(base)
        }
        Some(digits)
    }
    pub fn decode(&self, digits: &[u8]) -> Option<u32> {
        let (width, base) = self.format()?;
        if digits.len() != width || digits.iter().any(|&d| d >= base) {
            return None;
        }
        let v = digits.iter().try_fold(0u32, |v, &d| {
            v.checked_mul(base.into())?.checked_add(d.into())
        })?;
        self.contains(v).then_some(v)
    }
    pub fn mask(&self, prefix: &[u8]) -> Vec<u8> {
        let Some((width, base)) = self.format() else {
            return vec![];
        };
        if prefix.len() >= width || prefix.iter().any(|&d| d >= base) {
            return vec![];
        }
        let p = prefix
            .iter()
            .fold(0u64, |v, &d| v * u64::from(base) + u64::from(d));
        let place = u64::from(base).pow((width - prefix.len() - 1) as u32);
        (0..base)
            .filter(|&d| {
                let lo = (p * u64::from(base) + u64::from(d)) * place;
                self.intersects(lo, lo + place - 1)
            })
            .collect()
    }
}
pub struct Allocation {
    domains: Vec<Domain>,
    suffix: Vec<Domain>,
    budget: u32,
    allow_unused: bool,
}
impl Allocation {
    pub fn new(domains: Vec<Domain>, budget: u32, allow_unused: bool) -> Self {
        let mut suffix = vec![Domain::interval(0, 0)];
        for domain in domains.iter().rev() {
            let mut sums = vec![];
            for &(a, b) in &domain.0 {
                for &(c, d) in &suffix.last().unwrap().0 {
                    if let Some(lo) = a.checked_add(c)
                        && lo <= budget
                    {
                        sums.push((lo, b.saturating_add(d).min(budget)))
                    }
                }
            }
            suffix.push(Domain::union(sums));
        }
        suffix.reverse();
        Self {
            domains,
            suffix,
            budget,
            allow_unused,
        }
    }
    pub fn len(&self) -> usize {
        self.domains.len()
    }
    pub fn is_empty(&self) -> bool {
        self.domains.is_empty()
    }
    fn remaining(&self, prefix: &[u32]) -> Option<u32> {
        if prefix.len() > self.len() {
            return None;
        }
        prefix
            .iter()
            .zip(&self.domains)
            .try_fold(self.budget, |r, (&v, d)| {
                d.contains(v).then(|| r.checked_sub(v)).flatten()
            })
    }
    pub fn accepts(&self, prefix: &[u32]) -> bool {
        prefix.len() == self.len()
            && self
                .remaining(prefix)
                .is_some_and(|r| self.allow_unused || r == 0)
    }
    pub fn next(&self, prefix: &[u32]) -> Option<Domain> {
        let i = prefix.len();
        let cur = self.domains.get(i)?;
        let r = self.remaining(prefix)?;
        let mut ranges = vec![];
        for &(min, max) in &self.suffix[i + 1].0 {
            if min > r {
                break;
            }
            let lo = if self.allow_unused {
                0
            } else {
                r.saturating_sub(max)
            };
            let hi = r - min;
            for &(a, b) in &cur.0 {
                if lo.max(a) <= hi.min(b) {
                    ranges.push((lo.max(a), hi.min(b)))
                }
            }
            if self.allow_unused {
                break;
            }
        }
        Some(Domain::union(ranges))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holes_and_decimal() {
        for unused in [false, true] {
            let plan = Allocation::new(
                vec![Domain::interval(0, 2), Domain::sparse([0, 2])],
                2,
                unused,
            );
            assert_eq!(
                plan.next(&[]).unwrap().mask(&[]),
                if unused { vec![0, 1, 2] } else { vec![0, 2] }
            );
            assert!(plan.accepts(&[0, 2]));
        }
        for hi in [0, 15, 16, 99, 100, 255, i32::MAX as u32, u32::MAX] {
            let domain = Domain::sparse([0, hi / 2, hi]);
            let mut frontier = vec![vec![]];
            let mut leaves = vec![];
            while let Some(prefix) = frontier.pop() {
                if let Some(v) = domain.decode(&prefix) {
                    assert_eq!(domain.encode(v), Some(prefix));
                    leaves.push(v)
                } else {
                    let mask = domain.mask(&prefix);
                    assert!(!mask.is_empty());
                    for d in mask {
                        let mut p = prefix.clone();
                        p.push(d);
                        frontier.push(p)
                    }
                }
            }
            leaves.sort_unstable();
            let mut expected = vec![0, hi / 2, hi];
            expected.dedup();
            assert_eq!(leaves, expected);
        }
    }
}
