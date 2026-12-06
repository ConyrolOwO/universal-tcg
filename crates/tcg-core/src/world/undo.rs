use std::sync::atomic::{AtomicU64, Ordering};

use super::{EntityState, KeywordBitset, Location};
use crate::{CardDefId, EntityId, Incarnation, SeatId};

static NEXT_SAVEPOINT_ID: AtomicU64 = AtomicU64::new(0);

/// 当前世界的保存点。只有尚未关闭的最内层保存点可以提交或回滚。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Savepoint(u64);

#[derive(Debug)]
pub(super) enum UndoEntry {
    AddZone,
    AddEntity {
        entity: EntityId,
        vacant_incarnation: Option<Incarnation>,
        prior_start: Incarnation,
    },
    RetireEntity {
        entity: EntityId,
        location: Location,
        prior: EntityState,
    },
    Move {
        entity: EntityId,
        location: Location,
        incarnation: Incarnation,
    },
    Controller {
        entity: EntityId,
        prior: SeatId,
    },
    Definition {
        entity: EntityId,
        prior: CardDefId,
    },
    Keywords {
        entity: EntityId,
        prior: KeywordBitset,
    },
    Orientation {
        entity: EntityId,
        prior: u8,
    },
}

#[derive(Debug)]
struct Mark {
    savepoint: Savepoint,
    first_entry: usize,
}

#[derive(Debug, Default)]
pub(super) struct UndoTrail {
    entries: Vec<UndoEntry>,
    marks: Vec<Mark>,
}

impl UndoTrail {
    pub(super) fn is_open(&self) -> bool {
        !self.marks.is_empty()
    }

    pub(super) fn begin(&mut self) -> Option<Savepoint> {
        let id = NEXT_SAVEPOINT_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .ok()?;
        let savepoint = Savepoint(id);
        self.marks.push(Mark {
            savepoint,
            first_entry: self.entries.len(),
        });
        Some(savepoint)
    }

    pub(super) fn record(&mut self, entry: UndoEntry) {
        if !self.marks.is_empty() {
            self.entries.push(entry);
        }
    }

    pub(super) fn commit(&mut self, savepoint: Savepoint) -> bool {
        if self.pop_mark(savepoint).is_none() {
            return false;
        }
        if self.marks.is_empty() {
            self.entries.clear();
        }
        true
    }

    /// 移除当前保存点，并按最近修改优先的顺序取出需要撤销的记录。
    pub(super) fn rollback_entries(
        &mut self,
        savepoint: Savepoint,
    ) -> Option<impl Iterator<Item = UndoEntry> + '_> {
        let mark = self.pop_mark(savepoint)?;
        Some(self.entries.drain(mark.first_entry..).rev())
    }

    fn pop_mark(&mut self, savepoint: Savepoint) -> Option<Mark> {
        if self.marks.last()?.savepoint != savepoint {
            return None;
        }
        self.marks.pop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_rollback_includes_committed_inner_entries_in_reverse_order() {
        let mut trail = UndoTrail::default();
        trail.record(UndoEntry::AddZone);
        let outer = trail.begin().unwrap();
        trail.record(UndoEntry::AddZone);
        let inner = trail.begin().unwrap();
        trail.record(UndoEntry::AddEntity {
            entity: EntityId(1),
            vacant_incarnation: None,
            prior_start: Incarnation(0),
        });
        assert!(!trail.commit(outer));
        assert!(trail.rollback_entries(outer).is_none());
        assert!(trail.commit(inner));

        let mut rolled_back = trail.rollback_entries(outer).unwrap();
        assert!(matches!(
            rolled_back.next(),
            Some(UndoEntry::AddEntity {
                entity: EntityId(1),
                vacant_incarnation: None,
                prior_start: Incarnation(0),
            })
        ));
        assert!(matches!(rolled_back.next(), Some(UndoEntry::AddZone)));
        assert!(rolled_back.next().is_none());
    }

    #[test]
    fn outer_commit_discards_entries_after_a_nested_rollback() {
        let mut trail = UndoTrail::default();
        let outer = trail.begin().unwrap();
        trail.record(UndoEntry::AddZone);
        let inner = trail.begin().unwrap();
        trail.record(UndoEntry::AddEntity {
            entity: EntityId(2),
            vacant_incarnation: None,
            prior_start: Incarnation(0),
        });

        assert_eq!(trail.rollback_entries(inner).unwrap().count(), 1);
        assert_eq!(trail.entries.len(), 1);
        assert!(trail.commit(outer));
        assert!(trail.entries.is_empty());
    }

    #[test]
    fn tokens_are_never_reused_or_accepted_in_another_trail() {
        let mut first = UndoTrail::default();
        let mut second = UndoTrail::default();
        let prior = first.begin().unwrap();
        let unrelated = second.begin().unwrap();
        assert!(!second.commit(prior));
        assert!(first.rollback_entries(unrelated).is_none());
        assert!(first.commit(prior));

        let replacement = first.begin().unwrap();
        assert_ne!(prior, replacement);
        assert!(!first.commit(prior));
        assert!(first.rollback_entries(replacement).is_some());
        assert!(second.commit(unrelated));
    }
}
