use tcg_core::{EntityRef, SeatId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionVisibility {
    Public,
    PrivateSearch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChoiceKind {
    Entities {
        candidates: Vec<EntityRef>,
        min: u16,
        max: u16,
        visibility: SelectionVisibility,
    },
    Modes {
        candidates: Vec<u32>,
    },
    Allocation {
        candidates: Vec<EntityRef>,
        budget: i32,
        min_each: i32,
        max_each: i32,
        allow_unused: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChoiceRequest {
    pub player: SeatId,
    pub kind: ChoiceKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ballot {
    pub ticket: u64,
    pub request: ChoiceRequest,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChoiceAnswer {
    Entities(Vec<EntityRef>),
    Mode(u32),
    Allocation(Vec<(EntityRef, i32)>),
}

impl ChoiceKind {
    pub(super) fn accepts(&self, answer: &ChoiceAnswer) -> bool {
        match (self, answer) {
            (
                Self::Entities {
                    candidates,
                    min,
                    max,
                    ..
                },
                ChoiceAnswer::Entities(items),
            ) => {
                (usize::from(*min)..=usize::from(*max)).contains(&items.len())
                    && items.iter().enumerate().all(|(index, entity)| {
                        candidates.contains(entity) && !items[..index].contains(entity)
                    })
            }
            (Self::Modes { candidates }, ChoiceAnswer::Mode(mode)) => candidates.contains(mode),
            (
                Self::Allocation {
                    candidates,
                    budget,
                    min_each,
                    max_each,
                    allow_unused,
                },
                ChoiceAnswer::Allocation(allocations),
            ) => {
                let amounts_valid =
                    allocations
                        .iter()
                        .enumerate()
                        .all(|(index, (entity, amount))| {
                            candidates.contains(entity)
                                && allocations[..index]
                                    .iter()
                                    .all(|(prior, _)| prior != entity)
                                && (*min_each..=*max_each).contains(amount)
                        });
                if !amounts_valid || (*min_each > 0 && candidates.len() != allocations.len()) {
                    return false;
                }
                let total: i64 = allocations
                    .iter()
                    .map(|(_, amount)| i64::from(*amount))
                    .sum();
                total == i64::from(*budget) || (*allow_unused && total < i64::from(*budget))
            }
            _ => false,
        }
    }
}
