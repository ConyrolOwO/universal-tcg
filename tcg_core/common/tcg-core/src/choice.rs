//! Shared constraints for numeric action ballots and typed rule continuations.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChoiceSchema {
    Option,
    Set {
        min: u16,
        max: u16,
    },
    Ordered {
        min: u16,
        max: u16,
    },
    Allocate {
        budget: i32,
        min_each: i32,
        max_each: i32,
        allow_unused: bool,
    },
}

impl ChoiceSchema {
    /// The candidate and selection slices use the same identifiers, such as
    /// ballot indices or typed entity references. Ordered answers retain the
    /// supplied order when they are applied by the caller.
    pub fn accepts_selection<T: PartialEq>(self, candidates: &[T], items: &[T]) -> bool {
        let (min, max) = match self {
            Self::Option => (1, 1),
            Self::Set { min, max } | Self::Ordered { min, max } => (min, max),
            Self::Allocate { .. } => return false,
        };
        (usize::from(min)..=usize::from(max)).contains(&items.len())
            && items
                .iter()
                .enumerate()
                .all(|(index, item)| candidates.contains(item) && !items[..index].contains(item))
    }

    /// An omitted candidate receives zero. Use widened arithmetic when
    /// adding assignment amounts to check the budget before any mutation.
    pub fn accepts_allocation<T: PartialEq>(self, candidates: &[T], items: &[(T, i32)]) -> bool {
        let Self::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } = self
        else {
            return false;
        };
        if budget < 0 || min_each < 0 || max_each < min_each {
            return false;
        }
        if min_each > 0 && candidates.len() != items.len() {
            return false;
        }
        let mut total = 0_i64;
        for (index, (candidate, amount)) in items.iter().enumerate() {
            if !(min_each..=max_each).contains(amount)
                || !candidates.contains(candidate)
                || items[..index].iter().any(|(prior, _)| prior == candidate)
            {
                return false;
            }
            total += i64::from(*amount);
            if total > i64::from(budget) {
                return false;
            }
        }
        allow_unused || total == i64::from(budget)
    }
}

#[cfg(test)]
mod tests {
    use super::ChoiceSchema;

    #[test]
    fn selection_rejects_duplicates_and_unknown_indices_for_every_shape() {
        let candidates = [1, 4, 7];
        assert!(ChoiceSchema::Option.accepts_selection(&candidates, &[4]));
        assert!(!ChoiceSchema::Option.accepts_selection(&candidates, &[1, 4]));
        for schema in [
            ChoiceSchema::Set { min: 1, max: 2 },
            ChoiceSchema::Ordered { min: 1, max: 2 },
        ] {
            assert!(schema.accepts_selection(&candidates, &[7, 1]));
            assert!(!schema.accepts_selection(&candidates, &[]));
            assert!(!schema.accepts_selection(&candidates, &[7, 7]));
            assert!(!schema.accepts_selection(&candidates, &[2]));
        }
    }

    #[test]
    fn allocation_respects_minima_omissions_and_widened_budget() {
        let schema = ChoiceSchema::Allocate {
            budget: i32::MAX,
            min_each: 1,
            max_each: i32::MAX,
            allow_unused: true,
        };
        assert!(schema.accepts_allocation(&[1, 2], &[(2, 1), (1, i32::MAX - 1)]));
        assert!(!schema.accepts_allocation(&[1, 2], &[(1, 1)]));
        assert!(!schema.accepts_allocation(&[1, 2], &[(1, 1), (2, i32::MAX)]));
        assert!(!schema.accepts_allocation(&[1, 2], &[(1, 1), (1, 2)]));
        let exact = ChoiceSchema::Allocate {
            budget: 3,
            min_each: 0,
            max_each: 3,
            allow_unused: false,
        };
        assert!(exact.accepts_allocation(&[1, 2], &[(1, 3)]));
        assert!(!exact.accepts_allocation(&[1, 2], &[(1, 2)]));
    }
}
