use tcg_core::{EntityRef, SeatId, choice::ChoiceSchema};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionVisibility {
    Public,
    PrivateSearch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChoiceKind {
    Entity {
        candidates: Vec<EntityRef>,
        visibility: SelectionVisibility,
    },
    Entities {
        candidates: Vec<EntityRef>,
        min: u16,
        max: u16,
        visibility: SelectionVisibility,
    },
    Ordered {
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
    pub const fn schema(&self) -> ChoiceSchema {
        match *self {
            Self::Entities { min, max, .. } => ChoiceSchema::Set { min, max },
            Self::Ordered { min, max, .. } => ChoiceSchema::Ordered { min, max },
            Self::Entity { .. } | Self::Modes { .. } => ChoiceSchema::Option,
            Self::Allocation {
                budget,
                min_each,
                max_each,
                allow_unused,
                ..
            } => ChoiceSchema::Allocate {
                budget,
                min_each,
                max_each,
                allow_unused,
            },
        }
    }

    pub(super) fn accepts(&self, answer: &ChoiceAnswer) -> bool {
        let schema = self.schema();
        match (self, answer) {
            (
                Self::Entity { candidates, .. }
                | Self::Entities { candidates, .. }
                | Self::Ordered { candidates, .. },
                ChoiceAnswer::Entities(items),
            ) => schema.accepts_selection(candidates, items),
            (Self::Modes { candidates }, ChoiceAnswer::Mode(mode)) => {
                schema.accepts_selection(candidates, std::slice::from_ref(mode))
            }
            (Self::Allocation { candidates, .. }, ChoiceAnswer::Allocation(items)) => {
                schema.accepts_allocation(candidates, items)
            }
            _ => false,
        }
    }
}
