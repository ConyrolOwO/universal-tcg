use super::*;

fn at(zone: ZoneId, slot: u16) -> Location {
    Location { zone, slot }
}

#[test]
fn moves_repair_order_and_inverse_locations_across_empty_zones() {
    let mut state = WorldState::new(4).unwrap();
    let a = state.add_zone(ZoneSpec::default()).unwrap();
    let b = state.add_zone(ZoneSpec::default()).unwrap();
    let c = state.add_zone(ZoneSpec::default()).unwrap();
    let d = state.add_zone(ZoneSpec::default()).unwrap();
    let first = state.add_entity(EntityState::default(), at(a, 0)).unwrap();
    let second = state.add_entity(EntityState::default(), at(a, 1)).unwrap();
    let third = state.add_entity(EntityState::default(), at(c, 0)).unwrap();
    let fourth = state.add_entity(EntityState::default(), at(d, 0)).unwrap();
    let original = state.bind_entity(first).unwrap();
    let unaffected = state.bind_entity(third).unwrap();

    state
        .move_entity(first, at(c, 0), IncarnationChange::Advance)
        .unwrap();
    assert_eq!(state.members(a), Some(&[second][..]));
    assert_eq!(state.members(b), Some([].as_slice()));
    assert_eq!(state.members(c), Some(&[first, third][..]));
    assert_eq!(state.locate(third), Some(at(c, 1)));
    assert_eq!(state.locate(fourth), Some(at(d, 0)));
    assert_eq!(state.resolve_entity(original), None);
    assert!(state.resolve_entity(unaffected).is_some());

    state
        .move_entity(first, at(c, 1), IncarnationChange::Advance)
        .unwrap();
    assert_eq!(state.members(c), Some(&[third, first][..]));
    assert_eq!(state.locate(third), Some(at(c, 0)));
    assert_eq!(
        state.bind_entity(first).unwrap().incarnation,
        Incarnation(1)
    );
    assert_eq!(
        state.move_entity(first, at(c, 2), IncarnationChange::Advance),
        Err(WorldError::PositionOutOfRange(at(c, 2)))
    );

    state
        .move_entity(first, at(a, 0), IncarnationChange::Preserve)
        .unwrap();
    assert_eq!(state.members(a), Some(&[first, second][..]));
    assert_eq!(state.locate(second), Some(at(a, 1)));
    assert_eq!(state.locate(third), Some(at(c, 0)));
    assert_eq!(
        state.bind_entity(first).unwrap().incarnation,
        Incarnation(1)
    );
}

#[test]
fn nested_commit_remains_undoable_and_wrong_order_preserves_state() {
    let mut state = WorldState::new(2).unwrap();
    let original = state.add_zone(ZoneSpec::default()).unwrap();
    let id = state
        .add_entity(EntityState::default(), at(original, 0))
        .unwrap();
    let original_reference = state.bind_entity(id).unwrap();
    let outer = state.begin().unwrap();
    let extra = state.add_zone(ZoneSpec::default()).unwrap();
    let temporary = state
        .add_entity(EntityState::default(), at(extra, 0))
        .unwrap();
    let inner = state.begin().unwrap();
    state
        .move_entity(id, at(extra, 1), IncarnationChange::Advance)
        .unwrap();
    state.set_controller(id, SeatId::new(1).unwrap()).unwrap();
    let moved_reference = state.bind_entity(id).unwrap();
    let definition = CardDefId(24);
    state.set_definition(id, definition).unwrap();
    assert_eq!(
        state.resolve_entity(moved_reference).unwrap().definition,
        definition
    );
    state
        .set_keywords(id, KeywordBitset::default().with(127, true).unwrap())
        .unwrap();

    assert_eq!(state.rollback(outer), Err(WorldError::InvalidSavepoint));
    assert_eq!(state.members(extra), Some(&[temporary, id][..]));
    state.commit(inner).unwrap();
    assert_eq!(state.resolve_entity(original_reference), None);
    state.rollback(outer).unwrap();
    assert_eq!(state.zone_count(), 1);
    assert_eq!(state.entity_count(), 1);
    assert_eq!(state.members(original), Some(&[id][..]));
    assert_eq!(
        state.resolve_entity(original_reference),
        Some(&EntityState::default())
    );
    assert_eq!(state.entity(temporary), None);
    assert_eq!(state.commit(inner), Err(WorldError::InvalidSavepoint));
}

#[test]
fn a_fork_owns_its_state_and_cannot_use_a_source_savepoint() {
    let mut source = WorldState::new(8).unwrap();
    let zone = source
        .add_zone(ZoneSpec {
            visible_to: SeatMask::from_bits(255),
            ..ZoneSpec::default()
        })
        .unwrap();
    let original = source
        .add_entity(EntityState::default(), at(zone, 0))
        .unwrap();
    let mark = source.begin().unwrap();
    let highest = SeatId::new(7).unwrap();
    source.set_controller(original, highest).unwrap();

    let mut branch = source.clone();
    assert!(Arc::ptr_eq(&source.storage, &branch.storage));
    assert_eq!(branch.entity(original).unwrap().controller, highest);
    let branch_mark = branch.begin().unwrap();
    assert_eq!(branch.rollback(mark), Err(WorldError::InvalidSavepoint));
    branch
        .set_keywords(original, KeywordBitset::default().with(65, true).unwrap())
        .unwrap();
    assert!(!Arc::ptr_eq(&source.storage, &branch.storage));
    branch.commit(branch_mark).unwrap();
    source.rollback(mark).unwrap();

    assert_eq!(source.entity(original), Some(&EntityState::default()));
    assert_eq!(branch.entity(original).unwrap().controller, highest);
    assert!(branch.entity(original).unwrap().keywords.contains(65));
}

#[test]
fn layout_is_within_budget_and_rejects_invalid_input_without_partial_changes() {
    assert!((8 * 1024..=24 * 1024).contains(&WorldState::storage_bytes()));
    eprintln!("world storage: {} bytes", WorldState::storage_bytes());
    assert!(matches!(WorldState::new(1), Err(WorldError::SeatCount(1))));
    assert!(matches!(WorldState::new(9), Err(WorldError::SeatCount(9))));
    let mut world = WorldState::new(2).unwrap();
    let invalid = SeatMask::from_bits(4);
    assert_eq!(
        world.add_zone(ZoneSpec {
            visible_to: invalid,
            ..ZoneSpec::default()
        }),
        Err(WorldError::VisibilityOutsideSession(invalid))
    );
    assert_eq!(world.zone_count(), 0);
    let a = world.add_zone(ZoneSpec::default()).unwrap();
    let b = world.add_zone(ZoneSpec::default()).unwrap();
    let id = world
        .add_entity(
            EntityState {
                incarnation: Incarnation(u32::MAX),
                ..EntityState::default()
            },
            at(a, 0),
        )
        .unwrap();
    assert_eq!(
        world.move_entity(id, at(b, 0), IncarnationChange::Advance),
        Err(WorldError::IncarnationOverflow(id))
    );
    assert_eq!(world.members(a), Some(&[id][..]));
    for position in 1..ENTITY_CAPACITY as u16 {
        world
            .add_entity(EntityState::default(), at(a, position))
            .unwrap();
    }
    assert_eq!(
        world.add_entity(EntityState::default(), at(b, 0)),
        Err(WorldError::EntityCapacity)
    );
    assert_eq!(world.members(a).unwrap().len(), ENTITY_CAPACITY);
    assert!(world.members(b).unwrap().is_empty());

    let retired = world.bind_entity(EntityId(17)).unwrap();
    world.retire_entity(retired).unwrap();
    assert_eq!(
        world.add_entity(EntityState::default(), at(b, 0)),
        Ok(retired.entity)
    );
    assert_eq!(world.entity_count(), ENTITY_CAPACITY as u16);
    assert_eq!(world.resolve_entity(retired), None);
}

#[test]
fn retired_entity_is_removed_from_membership_and_its_id_is_reused_with_a_new_incarnation() {
    let mut world = WorldState::new(2).unwrap();
    let first_zone = world.add_zone(ZoneSpec::default()).unwrap();
    let next_zone = world.add_zone(ZoneSpec::default()).unwrap();
    let first = world
        .add_entity(EntityState::default(), at(first_zone, 0))
        .unwrap();
    let second = world
        .add_entity(EntityState::default(), at(first_zone, 1))
        .unwrap();
    let third = world
        .add_entity(EntityState::default(), at(next_zone, 0))
        .unwrap();
    let original = world.bind_entity(first).unwrap();

    world.retire_entity(original).unwrap();
    assert_eq!(world.entity_count(), 2);
    assert_eq!(world.locate(first), None);
    assert_eq!(world.entity(first), None);
    assert_eq!(world.resolve_entity(original), None);
    assert_eq!(world.members(first_zone), Some([second].as_slice()));
    assert_eq!(world.locate(second), Some(at(first_zone, 0)));
    assert_eq!(world.locate(third), Some(at(next_zone, 0)));
    {
        let mut live = world.entities();
        assert_eq!(live.len(), 2);
        assert_eq!(live.next().unwrap().0, second);
        assert_eq!(live.len(), 1);
        assert_eq!(live.next().unwrap().0, third);
        assert_eq!(live.len(), 0);
        assert!(live.next().is_none());
    }

    let replacement = world
        .add_entity(EntityState::default(), at(next_zone, 1))
        .unwrap();
    assert_eq!(replacement, first);
    let current = world.bind_entity(replacement).unwrap();
    assert_eq!(current.incarnation, Incarnation(1));
    assert_eq!(
        world.retire_entity(original),
        Err(WorldError::StaleEntity(original))
    );
    assert_eq!(
        world.members(next_zone),
        Some([third, replacement].as_slice())
    );
    assert_eq!(world.entity_count(), 3);
    assert!(world.resolve_entity(current).is_some());
}

#[test]
fn nested_retirement_and_reuse_restore_the_old_object_and_vacant_generation() {
    let mut world = WorldState::new(2).unwrap();
    let a = world.add_zone(ZoneSpec::default()).unwrap();
    let b = world.add_zone(ZoneSpec::default()).unwrap();
    let initial = EntityState {
        definition: CardDefId(14),
        incarnation: Incarnation(6),
        orientation: 2,
        keywords: KeywordBitset::default().with(17, true).unwrap(),
        ..EntityState::default()
    };
    let id = world.add_entity(initial, at(a, 0)).unwrap();
    let old = world.bind_entity(id).unwrap();
    let other = world.add_entity(EntityState::default(), at(a, 1)).unwrap();
    let outer = world.begin().unwrap();
    world.retire_entity(old).unwrap();
    let inner = world.begin().unwrap();
    assert_eq!(
        world.add_entity(EntityState::default(), at(b, 0)).unwrap(),
        id
    );
    assert_eq!(world.bind_entity(id).unwrap().incarnation, Incarnation(7));
    world.rollback(inner).unwrap();
    assert_eq!(world.entity(id), None);

    let inner = world.begin().unwrap();
    assert_eq!(
        world.add_entity(EntityState::default(), at(b, 0)).unwrap(),
        id
    );
    let new = world.bind_entity(id).unwrap();
    assert_eq!(new.incarnation, Incarnation(7));
    world.set_orientation(id, 9).unwrap();
    world.commit(inner).unwrap();
    world.retire_entity(new).unwrap();
    world.rollback(outer).unwrap();
    assert_eq!(world.resolve_entity(new), None);
    assert_eq!(world.resolve_entity(old), Some(&initial));
    assert_eq!(world.members(a), Some([id, other].as_slice()));
    assert_eq!(world.locate(other), Some(at(a, 1)));
    assert_eq!(world.members(b), Some([].as_slice()));
    assert_eq!(world.entity_count(), 2);
}

#[test]
fn slot_at_maximum_incarnation_can_retire_without_wrapping() {
    let mut world = WorldState::new(2).unwrap();
    let zone = world.add_zone(ZoneSpec::default()).unwrap();
    let id = world
        .add_entity(
            EntityState {
                incarnation: Incarnation(u32::MAX),
                ..EntityState::default()
            },
            at(zone, 0),
        )
        .unwrap();
    let exhausted = world.bind_entity(id).unwrap();
    world.retire_entity(exhausted).unwrap();
    let other = world
        .add_entity(EntityState::default(), at(zone, 0))
        .unwrap();
    assert_ne!(other, id);
    assert_eq!(world.resolve_entity(exhausted), None);
    assert_eq!(world.members(zone), Some([other].as_slice()));
}

#[test]
fn object_identity_crosses_moves_and_stops_at_each_reallocation() {
    let mut world = WorldState::new(2).unwrap();
    let a = world.add_zone(ZoneSpec::default()).unwrap();
    let b = world.add_zone(ZoneSpec::default()).unwrap();
    let id = world.add_entity(EntityState::default(), at(a, 0)).unwrap();
    let original = world.bind_entity(id).unwrap();
    world
        .move_entity(id, at(b, 0), IncarnationChange::Advance)
        .unwrap();
    let moved = world.bind_entity(id).unwrap();
    assert!(world.same_object(moved, original));
    assert!(!world.same_object(original, original));
    assert!(!world.same_object(
        moved,
        EntityRef {
            incarnation: Incarnation(2),
            ..moved
        }
    ));
    world.retire_entity(moved).unwrap();
    assert!(!world.same_object(moved, original));

    let replacement = world.add_entity(EntityState::default(), at(a, 0)).unwrap();
    assert_eq!(replacement, id);
    let replacement = world.bind_entity(replacement).unwrap();
    world
        .move_entity(id, at(b, 0), IncarnationChange::Advance)
        .unwrap();
    let latest = world.bind_entity(id).unwrap();
    assert!(world.same_object(latest, replacement));
    assert!(!world.same_object(latest, moved));

    let mark = world.begin().unwrap();
    world.retire_entity(latest).unwrap();
    assert_eq!(
        world.add_entity(EntityState::default(), at(a, 0)).unwrap(),
        id
    );
    let trial = world.bind_entity(id).unwrap();
    assert!(!world.same_object(trial, latest));
    world.rollback(mark).unwrap();
    assert!(world.same_object(latest, replacement));
    assert!(!world.same_object(latest, moved));
    assert!(!world.same_object(trial, trial));
}
