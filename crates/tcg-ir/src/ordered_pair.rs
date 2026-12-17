//! Distinct roles selected in order and quoted as a complete pair.

use tcg_core::EntityRef;

use super::{PlaySpecError, Reader, TargetSpecRef, TextRef, invalid};
use crate::{ArchivedCellValue, vm::TargetBindings};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OrderedTargetPairRef<'a> {
    pub first: TextRef<'a>,
    pub second: TextRef<'a>,
    pub distinct_locations: bool,
    pub same_controller: bool,
    pub same_location: bool,
}

impl OrderedTargetPairRef<'_> {
    /// Include a first candidate only if a legal, affordable second choice
    /// remains. The caller supplies each role's independently legal candidates.
    pub fn first_options(
        self,
        first_candidates: &[EntityRef],
        second_candidates: &[EntityRef],
        mut accepts_pair: impl FnMut(EntityRef, EntityRef) -> bool,
    ) -> Vec<EntityRef> {
        first_candidates
            .iter()
            .copied()
            .filter(|&first| {
                second_candidates
                    .iter()
                    .copied()
                    .any(|second| first.entity != second.entity && accepts_pair(first, second))
            })
            .collect()
    }

    /// Keep the legal and affordable second choices for the fixed first object.
    pub fn second_options(
        self,
        first: EntityRef,
        second_candidates: &[EntityRef],
        mut accepts_pair: impl FnMut(EntityRef, EntityRef) -> bool,
    ) -> Vec<EntityRef> {
        second_candidates
            .iter()
            .copied()
            .filter(|&second| first.entity != second.entity && accepts_pair(first, second))
            .collect()
    }

    /// Confirm both roles are bound before one payment. Resolution rechecks each
    /// accepted target separately and may retain only one of the original roles.
    pub fn announced(self, targets: &TargetBindings) -> Option<[EntityRef; 2]> {
        let [first] = targets.get(&self.first.index)?.as_slice() else {
            return None;
        };
        let [second] = targets.get(&self.second.index)?.as_slice() else {
            return None;
        };
        (first.entity != second.entity).then_some([*first, *second])
    }
}

pub(super) fn read_ordered_pair<'a>(
    reader: Reader<'a>,
    value: &ArchivedCellValue,
    targets: &[TargetSpecRef<'a>],
) -> Result<OrderedTargetPairRef<'a>, PlaySpecError> {
    let fields = reader
        .node(value, "ordered_pair")?
        .expect_tag("ordered_pair")?
        .shape(&[
            "first",
            "second",
            "distinct_locations",
            "same_controller",
            "same_location",
        ])?;
    let pair = OrderedTargetPairRef {
        first: fields.text("first")?,
        second: fields.text("second")?,
        same_location: fields
            .optional_extension("same_location", |_| fields.boolean("same_location"))?
            .unwrap_or(false),
        same_controller: fields
            .optional_extension("same_controller", |_| fields.boolean("same_controller"))?
            .unwrap_or(false),
        distinct_locations: fields
            .optional_extension("distinct_locations", |_| {
                fields.boolean("distinct_locations")
            })?
            .unwrap_or(false),
    };
    if !matches!(targets, [first, second]
        if first.bind == pair.first && second.bind == pair.second
            && first.count == [1, 1] && matches!(second.count,[1,1]|[0,1]))
        || (pair.same_location && pair.distinct_locations)
    {
        return Err(invalid("ordered_pair.targets"));
    }
    Ok(pair)
}

#[cfg(test)]
mod tests {
    use tcg_core::{EntityId, Incarnation};

    use super::*;

    #[test]
    fn first_role_requires_a_distinct_affordable_completion() {
        let [first, second, third] = [1, 2, 3].map(|id| EntityRef {
            entity: EntityId(id),
            incarnation: Incarnation(0),
        });
        let rebinding = EntityRef {
            incarnation: Incarnation(1),
            ..first
        };
        let pair = OrderedTargetPairRef {
            distinct_locations: false,
            same_controller: false,
            same_location: false,
            first: TextRef {
                index: 1,
                value: "first",
            },
            second: TextRef {
                index: 2,
                value: "second",
            },
        };
        let accepts = |left: EntityRef, right: EntityRef| {
            left == first && (right == third || right == rebinding)
        };
        assert_eq!(
            pair.first_options(&[second, first], &[rebinding, third], accepts),
            [first]
        );
        assert_eq!(
            pair.second_options(first, &[rebinding, third], accepts),
            [third]
        );
        assert!(
            pair.announced(&TargetBindings::from([
                (1, vec![first]),
                (2, vec![rebinding])
            ]))
            .is_none()
        );
        assert_eq!(
            pair.announced(&TargetBindings::from([(1, vec![first]), (2, vec![third])])),
            Some([first, third])
        );
    }
}
