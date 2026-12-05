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
    assert!(!std::ptr::eq(&*source.storage, &*branch.storage));
    assert_eq!(branch.entity(original).unwrap().controller, highest);
    let branch_mark = branch.begin().unwrap();
    assert_eq!(branch.rollback(mark), Err(WorldError::InvalidSavepoint));
    branch
        .set_keywords(original, KeywordBitset::default().with(65, true).unwrap())
        .unwrap();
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
}
