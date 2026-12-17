use tcg_core::{
    EntityState, IncarnationChange, Location, SeatId, SeatMask, WorldError, WorldState, ZoneSpec,
    derived::{
        BaseProperties, DerivedCache, LayerDuration, LayerOp, LayerOrder, LayerPredicate, LayerRule,
    },
    events::{
        EventDraft, EventKind, FullLedger, Intent, IntentKind, LkiRequest, ReplacementProgress,
        ReplacementRules, TimingFlag, TriggerCollector, commit_intent,
    },
};

#[test]
fn a_zone_change_captures_effective_properties_before_the_continuous_rule_expires() {
    let mut world = WorldState::new(2).unwrap();
    let from = world.add_zone(ZoneSpec::default()).unwrap();
    let to = world.add_zone(ZoneSpec::default()).unwrap();
    let entity = world
        .add_entity(
            EntityState::default(),
            Location {
                zone: from,
                slot: 0,
            },
        )
        .unwrap();
    let reference = world.bind_entity(entity).unwrap();
    let mut cache = DerivedCache::new(LayerOrder::new(&[5]).unwrap(), |_| {
        BaseProperties::default()
    });
    cache
        .replace_rules(vec![LayerRule {
            layer: 5,
            timestamp: 0,
            source: Some(reference),
            duration: LayerDuration::Ongoing,
            predicate: LayerPredicate::Entity(reference),
            operation: LayerOp::AddStat {
                index: 0,
                amount: 3,
            },
        }])
        .unwrap();
    let before = *cache.get(&world, entity).unwrap().unwrap();
    assert_eq!(before.stats[0], 3);

    let replacements = ReplacementRules::new(&[]).unwrap();
    let actor = SeatId::new(0).unwrap();
    let payload = Location { zone: to, slot: 0 };
    let intent = Intent {
        kind: IntentKind(0),
        actor: Some(actor),
        cause: None,
        payload,
    };
    let ReplacementProgress::Ready(prepared) = replacements.start(&world, intent).unwrap() else {
        panic!("the empty replacement table produces a prepared intent");
    };
    let request = LkiRequest {
        entity: reference,
        derived: Some(before),
    };
    let mut ledger = FullLedger::default();
    let outcome = commit_intent(
        &mut world,
        prepared,
        &[request],
        |context, intent| {
            context.move_entity(entity, intent.payload, IncarnationChange::Advance)?;
            Ok::<_, WorldError>(EventDraft {
                kind: EventKind(0),
                cause: None,
                audience: SeatMask::one(actor),
                timing: TimingFlag::Last,
                payload: intent.payload,
            })
        },
        &mut ledger,
        &TriggerCollector::new(&[]),
    )
    .unwrap();

    assert_eq!(outcome.event.lki[0].location.zone, from);
    assert_eq!(outcome.event.lki[0].derived.unwrap().stats[0], 3);
    assert_eq!(world.locate(entity), Some(payload));
    assert!(cache.entity(&world, entity).is_none());
    assert_eq!(cache.get(&world, entity).unwrap().unwrap().stats[0], 0);
    assert_eq!(ledger.visible_to(SeatId::new(1).unwrap()).count(), 0);
}
