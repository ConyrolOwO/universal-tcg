use std::{fs, num::NonZeroU16, sync::OnceLock};

use tcg_core::{
    EntityState, IncarnationChange, Location, SeatMask, ZoneSpec,
    derived::{LayerDuration, LayerOp, LayerPredicate, LayerRule},
    events::IntentKind,
};
use tcg_ir::{
    play_spec::{PaymentRef, completed_play::CompletedPlayKind},
    vm::{
        DamageTarget, HostStep, OutcomeStatus, Progress, VmHost, VmIntent, VmModifier, VmOutcome,
        VmTokenDestination,
    },
};
use tcg_pack::{
    PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices, BoardView},
    history::TurnHistory,
    pack_symbol,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const ALL: SeatMask = SeatMask::from_bits(3);
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    let view = read_pack(BYTES.get_or_init(|| {
        let path =
            std::env::var_os("TCG_RIFTBOUND_V136_PACK").expect("set V136 Constructed archive path");
        let file = fs::read(path).unwrap();
        let mut bytes = PackBytes::with_capacity(file.len());
        bytes.extend_from_slice(&file);
        bytes
    }))
    .unwrap();
    assert_eq!(
        (view.header.game_id, view.header.snapshot_id),
        ("riftbound", SNAPSHOT)
    );
    view
}

fn symbol(pack: &ArchivedGamePack, namespace: &str, name: &str) -> u32 {
    pack_symbol(pack, namespace, name).unwrap()
}

fn card(pack: &ArchivedGamePack, key: &str) -> CardDefId {
    CardDefId(
        pack.cards
            .iter()
            .position(|entry| pack.strings[entry.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    )
}

fn zone(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    key: &str,
    owner: Option<SeatId>,
) -> ZoneId {
    world
        .add_zone(ZoneSpec {
            kind: symbol(pack, "zone", key) as u8,
            owner,
            visible_to: ALL,
        })
        .unwrap()
}

fn place(
    world: &mut WorldState,
    model: &BoardModel<'_>,
    card: CardDefId,
    owner: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let slot = world.members(zone).unwrap().len() as u16;
    let entity = world
        .add_entity(
            EntityState {
                definition: card,
                owner,
                controller: owner,
                keywords: model.printed_keywords(card).unwrap(),
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    world.bind_entity(entity).unwrap()
}

fn event(
    pack: &ArchivedGamePack,
    kind: &str,
    actor: SeatId,
    subject: EntityRef,
    from: Option<ZoneId>,
    to: Option<ZoneId>,
    lki: Vec<LkiSnapshot>,
) -> Event<Committed<'static>> {
    Event {
        kind: EventKind(symbol(pack, "event", kind) as u16),
        intent_kind: IntentKind(0),
        actor: Some(actor),
        cause: None,
        audience: ALL,
        timing: TimingFlag::Last,
        payload: Committed {
            subject: Some(TriggerSubject {
                object: subject,
                controller: actor,
            }),
            from,
            to,
            ..Committed::default()
        },
        lki,
    }
}

fn snapshot(world: &WorldState, host: &BoardView<'_, '_>, source: EntityRef) -> LkiSnapshot {
    LkiSnapshot {
        entity: source,
        state: *world.resolve_entity(source).unwrap(),
        location: world.locate(source.entity).unwrap(),
        derived: host.effective(source),
    }
}

struct Intents<'a, 'p> {
    view: BoardView<'a, 'p>,
    emitted: Vec<(Origin, VmIntent)>,
}

impl ExprHost for Intents<'_, '_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view.entities()
    }
    fn is_live(&self, entity: EntityRef) -> bool {
        self.view.is_live(entity)
    }
    fn same_allocation(&self, candidate: EntityRef, earlier: EntityRef) -> bool {
        self.view.same_allocation(candidate, earlier)
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.view.entity_zone(entity)
    }
    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.view.zone_kind(zone)
    }
    fn zone(&self, kind: u32, owner: Option<SeatId>) -> Option<ZoneId> {
        self.view.zone(kind, owner)
    }
    fn has_card_type(&self, unit: EntityRef, kind: u32) -> Option<bool> {
        self.view.has_card_type(unit, kind)
    }
}

impl VmHost for Intents<'_, '_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.emitted.push((origin, intent));
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

fn resolve(
    pack: &ArchivedGamePack,
    view: BoardView<'_, '_>,
    trigger: PreparedTrigger,
) -> Vec<(Origin, VmIntent)> {
    let mut queue = TriggerPlacements::default();
    let origin = trigger.capture.origin;
    let slot = trigger.capture.slot;
    queue.push(trigger);
    let (ready, prepared) = queue.pop().unwrap();
    assert_eq!((ready.origin, ready.body_slot), (origin, slot));
    assert_eq!(ready.captures, prepared.capture.captures);
    assert!(queue.pop().is_none());
    let mut vm = prepared.start(pack, 1).unwrap();
    let mut host = Intents {
        view,
        emitted: Vec::new(),
    };
    assert!(matches!(
        vm.advance(&mut host, 30).unwrap(),
        Progress::Complete(_)
    ));
    host.emitted
}

fn accept(targets: TargetBindings) -> Announcement {
    Announcement {
        accepted: true,
        targets,
        payment: None,
    }
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_trigger_attached_bow_announces_using_the_bearers_origin() {
    let pack = archive().body;
    let model = BoardModel::from_archive(pack).unwrap();
    let triggers = Triggers::from_archive(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let field = zone(&mut world, pack, "battlefield", None);
    let remote = zone(&mut world, pack, "base", Some(B));
    let host = place(
        &mut world,
        &model,
        card(pack, "riftbound:veteran-poro"),
        A,
        field,
    );
    let enemy = place(
        &mut world,
        &model,
        card(pack, "riftbound:navori-scout"),
        B,
        field,
    );
    let out = place(
        &mut world,
        &model,
        card(pack, "riftbound:navori-scout"),
        B,
        remote,
    );
    let bow_card = card(pack, "riftbound:recurve-bow");
    let bow = place(&mut world, &model, bow_card, A, field);
    let history = TurnHistory::from_pack(pack, 2).unwrap();
    let mut facts = BoardFacts::default();
    facts.set_relation(symbol(pack, "relation", "attached"), bow, host, true);
    let services = BoardServices {
        history: &history,
        resources: None,
        facts: &facts,
    };
    let attack = event(pack, "attack", A, host, None, Some(field), Vec::new());
    let mut captured = triggers
        .capture(&world, &model.view(&world, services), &attack, A, |_, _| 0)
        .unwrap();
    let item = captured.pop().unwrap();
    assert!(captured.is_empty());
    assert_eq!(
        (item.donor, item.donor_definition, item.chooser),
        (bow, bow_card, A)
    );
    assert_eq!(
        item.origin,
        Origin {
            actor: A,
            source: host,
            chain_item: None
        }
    );
    assert!(!item.optional);
    let bind = triggers.declaration(&item).unwrap().targets[0].bind.index;
    let view = model.view(&world, services);
    assert_eq!(
        triggers
            .target_offers(&item, &view, &TargetBindings::new())
            .unwrap(),
        [TriggerTargetOffer {
            bind,
            count: [1, 1],
            candidates: vec![enemy],
            group_constraint: None,
        }]
    );
    for wrong in [host, out] {
        assert!(matches!(
            triggers.prepare(
                item.clone(),
                &view,
                accept(TargetBindings::from([(bind, vec![wrong])]))
            ),
            Err(TriggerError::InvalidTargets)
        ));
    }
    assert!(matches!(
        triggers.prepare(
            item.clone(),
            &view,
            Announcement {
                accepted: false,
                ..accept(TargetBindings::new())
            }
        ),
        Err(TriggerError::Mandatory)
    ));
    let prepared = triggers
        .prepare(
            item,
            &view,
            accept(TargetBindings::from([(bind, vec![enemy])])),
        )
        .unwrap()
        .unwrap();

    // Discarding the Equipment cannot revoke the captured attack invocation.
    world
        .move_entity(
            bow.entity,
            Location {
                zone: remote,
                slot: 1,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let view = model.view(&world, services);
    let retained = triggers
        .revalidate(
            prepared.clone(),
            &view,
            FizzlePolicy::LoseItemIfAllTargetsFail,
        )
        .unwrap()
        .unwrap();
    let emitted = resolve(pack, view, retained);
    let [
        (
            origin,
            VmIntent::DealDamage {
                target,
                amount,
                source,
                ..
            },
        ),
    ] = emitted.as_slice()
    else {
        panic!("unexpected intents: {emitted:?}");
    };
    assert_eq!(
        (origin.actor, origin.source, *target, *amount, *source),
        (A, host, DamageTarget::Entity(enemy), 2, Some(host))
    );
    world
        .move_entity(
            enemy.entity,
            Location {
                zone: remote,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    world
        .move_entity(
            enemy.entity,
            Location {
                zone: field,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    assert!(
        triggers
            .revalidate(
                prepared,
                &model.view(&world, services),
                FizzlePolicy::LoseItemIfAllTargetsFail
            )
            .unwrap()
            .is_none()
    );
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_trigger_move_retains_distinct_origin_and_destination() {
    let pack = archive().body;
    let model = BoardModel::from_archive(pack).unwrap();
    let triggers = Triggers::from_archive(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let origin = zone(&mut world, pack, "base", Some(A));
    let field = zone(&mut world, pack, "battlefield", None);
    let opponent = zone(&mut world, pack, "base", Some(B));
    let lillia = card(pack, "riftbound:lillia-fae-fawn");
    let unit = place(&mut world, &model, lillia, A, origin);
    let eye_card = card(pack, "riftbound:eye-of-the-herald");
    let eye = place(&mut world, &model, eye_card, A, origin);
    let faefolk = place(
        &mut world,
        &model,
        card(pack, "riftbound:irresistible-faefolk"),
        A,
        origin,
    );
    let rival = place(
        &mut world,
        &model,
        card(pack, "riftbound:laurent-bladekeeper"),
        B,
        opponent,
    );
    let history = TurnHistory::from_pack(pack, 2).unwrap();
    let mut facts = BoardFacts::default();
    facts.set_relation(symbol(pack, "relation", "attached"), eye, unit, true);
    let services = BoardServices {
        history: &history,
        resources: None,
        facts: &facts,
    };
    let lki = snapshot(&world, &model.view(&world, services), unit);
    world
        .move_entity(
            unit.entity,
            Location {
                zone: field,
                slot: 0,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    world
        .move_entity(
            eye.entity,
            Location {
                zone: field,
                slot: 1,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    let move_event = event(pack, "move", A, unit, Some(origin), Some(field), vec![lki]);
    let captured = triggers
        .capture(
            &world,
            &model.view(&world, services),
            &move_event,
            A,
            |_, _| 0,
        )
        .unwrap();
    assert_eq!(placement_options(&captured, A).collect::<Vec<_>>(), [0, 1]);
    let mut later = captured[0].clone();
    later.event = EventKind(u16::MAX - 1);
    let mut queued = [captured[0].clone(), later];
    assert_eq!(placement_options(&queued, A).collect::<Vec<_>>(), [0]);
    for capture in &mut queued {
        capture.placement_event = Some(PlacementEvent::Play(unit));
    }
    assert_eq!(placement_options(&queued, A).collect::<Vec<_>>(), [0, 1]);
    let [captured, attached] = captured.as_slice() else {
        panic!("unexpected captures {captured:?}");
    };
    assert_eq!(
        (captured.origin.source, captured.donor_definition),
        (unit, lillia)
    );
    assert_eq!(captured.captures, [VmValue::Zone(origin)]);
    assert_eq!((attached.donor, attached.origin.source), (eye, unit));
    assert!(attached.captures.is_empty());
    let view = model.view(&world, services);
    let prepared = triggers
        .prepare(captured.clone(), &view, accept(TargetBindings::new()))
        .unwrap()
        .unwrap();
    let emitted = resolve(pack, view, prepared);
    let [
        (
            _,
            VmIntent::PlayUnitTokens {
                destination,
                token_card,
                ..
            },
        ),
    ] = emitted.as_slice()
    else {
        panic!("unexpected intents {emitted:?}");
    };
    assert_eq!(*destination, VmTokenDestination::Fixed(origin));
    assert_eq!(*token_card, card(pack, "riftbound:sprite"));
    let prepared = triggers
        .prepare(
            attached.clone(),
            &model.view(&world, services),
            accept(TargetBindings::new()),
        )
        .unwrap()
        .unwrap();
    let emitted = resolve(pack, model.view(&world, services), prepared);
    let [
        (
            _,
            VmIntent::PlayUnitTokens {
                destination,
                token_card,
                ..
            },
        ),
    ] = emitted.as_slice()
    else {
        panic!("unexpected intents {emitted:?}");
    };
    assert_eq!(*destination, VmTokenDestination::Fixed(field));
    assert_eq!(*token_card, card(pack, "riftbound:recruit"));

    world
        .move_entity(
            faefolk.entity,
            Location {
                zone: field,
                slot: 2,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    let move_event = event(
        pack,
        "move",
        A,
        faefolk,
        Some(origin),
        Some(field),
        Vec::new(),
    );
    let view = model.view(&world, services);
    let mut captured = triggers
        .capture(&world, &view, &move_event, A, |_, _| 0)
        .unwrap();
    let trigger = captured.pop().unwrap();
    assert!(captured.is_empty());
    assert_eq!(trigger.captures, [VmValue::Zone(field)]);
    assert!(trigger.optional);
    assert!(
        triggers
            .prepare(
                trigger.clone(),
                &view,
                Announcement {
                    accepted: false,
                    ..accept(TargetBindings::new())
                }
            )
            .unwrap()
            .is_none()
    );
    let bind = triggers.declaration(&trigger).unwrap().targets[0]
        .bind
        .index;
    let prepared = triggers
        .prepare(
            trigger,
            &view,
            accept(TargetBindings::from([(bind, vec![rival])])),
        )
        .unwrap()
        .unwrap();
    let emitted = resolve(pack, view, prepared);
    let [(_, VmIntent::Move { cards, to, .. })] = emitted.as_slice() else {
        panic!("unexpected intents {emitted:?}");
    };
    assert_eq!((cards.as_slice(), *to), (&[rival][..], field));
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_trigger_deathknell_uses_predeath_effective_controller() {
    let pack = archive().body;
    let model = BoardModel::from_archive(pack).unwrap();
    let triggers = Triggers::from_archive(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let field = zone(&mut world, pack, "battlefield", None);
    let trash = zone(&mut world, pack, "trash", Some(A));
    let scout_card = card(pack, "riftbound:soaring-scout");
    let scout = place(&mut world, &model, scout_card, A, field);
    let history = TurnHistory::from_pack(pack, 2).unwrap();
    let facts = BoardFacts::default();
    let services = BoardServices {
        history: &history,
        resources: None,
        facts: &facts,
    };
    model
        .replace_rules(vec![LayerRule {
            layer: symbol(pack, "layer", "traits") as u8,
            timestamp: 1,
            source: None,
            duration: LayerDuration::Ongoing,
            predicate: LayerPredicate::Entity(scout),
            operation: LayerOp::Control(B),
        }])
        .unwrap();
    let prior = snapshot(&world, &model.view(&world, services), scout);
    world
        .move_entity(
            scout.entity,
            Location {
                zone: trash,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();

    let dead = event(
        pack,
        "unit_dies",
        B,
        scout,
        Some(field),
        Some(trash),
        vec![prior],
    );
    let captures = triggers
        .capture(
            &world,
            &model.view(&world, services),
            &dead,
            A,
            |keyword, snapshot| {
                assert_eq!(keyword, symbol(pack, "keyword", "Deathknell"));
                assert_eq!(*snapshot, prior);
                1
            },
        )
        .unwrap();
    assert_eq!(
        captures
            .iter()
            .map(|entry| (
                entry.origin.actor,
                entry.origin.source,
                entry.ordinal,
                entry.total
            ))
            .collect::<Vec<_>>(),
        [(B, scout, 1, 2), (B, scout, 2, 2)]
    );
    assert!(
        captures
            .iter()
            .all(|entry| entry.last_known.as_deref() == Some(&prior))
    );
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_deathknell_counts_peers_from_before_the_entire_wave() {
    let pack = archive().body;
    let model = BoardModel::from_archive(pack).unwrap();
    let triggers = Triggers::from_archive(pack).unwrap();
    let history = TurnHistory::from_pack(pack, 2).unwrap();
    let facts = BoardFacts::default();
    let services = BoardServices {
        history: &history,
        resources: None,
        facts: &facts,
    };
    let lonely_card = card(pack, "riftbound:lonely-poro");
    let loyal_card = card(pack, "riftbound:loyal-poro");
    for (prior_peer, kill_peer) in [
        (Some(A), true),
        (Some(A), false),
        (Some(B), true),
        (None, false),
    ] {
        let mut world = WorldState::new(2).unwrap();
        let field = zone(&mut world, pack, "battlefield", None);
        let a_trash = zone(&mut world, pack, "trash", Some(A));
        let b_trash = zone(&mut world, pack, "trash", Some(B));
        let lonely = place(&mut world, &model, lonely_card, A, field);
        let peer = prior_peer.map(|owner| place(&mut world, &model, loyal_card, owner, field));
        let mut snapshots = vec![snapshot(&world, &model.view(&world, services), lonely)];
        if let Some(peer) = peer {
            snapshots.push(snapshot(&world, &model.view(&world, services), peer));
            if kill_peer {
                let trash = if prior_peer == Some(A) {
                    a_trash
                } else {
                    b_trash
                };
                world
                    .move_entity(
                        peer.entity,
                        Location {
                            zone: trash,
                            slot: 0,
                        },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            } else {
                world.set_controller(peer.entity, B).unwrap();
            }
        }
        let slot = world.members(a_trash).unwrap().len() as u16;
        world
            .move_entity(
                lonely.entity,
                Location {
                    zone: a_trash,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        let view = model.view(&world, services);
        let death = event(
            pack,
            "unit_dies",
            A,
            lonely,
            Some(field),
            Some(a_trash),
            snapshots.clone(),
        );
        let captured = triggers
            .capture(&world, &view, &death, A, |_, _| 0)
            .unwrap();
        assert_eq!(captured.len(), usize::from(prior_peer != Some(A)));
        assert!(captured.iter().all(|entry| entry.origin.source == lonely));
        if kill_peer {
            let peer = peer.unwrap();
            let controller = prior_peer.unwrap();
            let death = event(
                pack,
                "unit_dies",
                controller,
                peer,
                Some(field),
                None,
                snapshots,
            );
            let captured = triggers
                .capture(&world, &view, &death, A, |_, _| 0)
                .unwrap();
            assert_eq!(captured.len(), usize::from(controller == A));
            assert!(captured.iter().all(|entry| entry.origin.source == peer));
        }
    }
}

#[test]
#[ignore = "requires the real V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_trigger_checks_completed_plays_and_archived_payment_requirements() {
    let pack = archive().body;
    let model = BoardModel::from_archive(pack).unwrap();
    let triggers = Triggers::from_archive(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let base = zone(&mut world, pack, "base", Some(A));
    let field = zone(&mut world, pack, "battlefield", None);
    let trash = zone(&mut world, pack, "trash", Some(A));
    let student_card = card(pack, "riftbound:ravenbloom-student");
    let student = place(&mut world, &model, student_card, A, base);
    place(&mut world, &model, student_card, B, field);
    let porter = place(
        &mut world,
        &model,
        card(pack, "riftbound:fae-porter"),
        A,
        base,
    );
    let spell = card(pack, "riftbound:feral-strength");
    let object = place(&mut world, &model, spell, A, trash);
    let history = TurnHistory::from_pack(pack, 2).unwrap();
    let facts = BoardFacts::default();
    let services = BoardServices {
        history: &history,
        resources: None,
        facts: &facts,
    };
    let payment = PaymentReceipt::default();
    let completed = Completed {
        play: CompletedPlay {
            actor: A,
            object,
            definition: spell,
            kind: CompletedPlayKind::Card {
                ordinal: NonZeroU16::new(1).unwrap(),
                payment: &payment,
            },
        },
        placement: None,
        facts: PlayFacts::default(),
        route_card_type: None,
    };
    let mut event = event(
        pack,
        "completed_play_before_observers",
        A,
        object,
        None,
        None,
        Vec::new(),
    );
    let view = model.view(&world, services);
    assert!(
        triggers
            .capture(&world, &view, &event, A, |_, _| 0)
            .unwrap()
            .is_empty()
    );
    event.payload.completed = Some(completed);
    let captures = triggers
        .capture(&world, &view, &event, A, |_, _| 0)
        .unwrap();
    let [capture] = captures.as_slice() else {
        panic!("unexpected captures {captures:?}");
    };
    assert_eq!(
        capture.origin,
        Origin {
            actor: A,
            source: student,
            chain_item: None
        }
    );
    let prepared = triggers
        .prepare(capture.clone(), &view, accept(TargetBindings::new()))
        .unwrap()
        .unwrap();
    let prepared = triggers
        .revalidate(prepared, &view, FizzlePolicy::LoseItemIfAllTargetsFail)
        .unwrap()
        .unwrap();
    let emitted = resolve(pack, view, prepared);
    let [
        (
            _,
            VmIntent::AddModifier {
                target,
                modifier: VmModifier::AddStat { stat, amount },
                ..
            },
        ),
    ] = emitted.as_slice()
    else {
        panic!("unexpected intents {emitted:?}");
    };
    assert_eq!(
        (*target, *stat, *amount),
        (student, symbol(pack, "stat", "might"), 1)
    );

    world
        .move_entity(
            porter.entity,
            Location {
                zone: field,
                slot: 1,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    let movement = self::event(pack, "move", A, porter, Some(base), Some(field), Vec::new());
    let view = model.view(&world, services);
    let captures = triggers
        .capture(&world, &view, &movement, A, |_, _| 0)
        .unwrap();
    let [capture] = captures.as_slice() else {
        panic!("unexpected captures {captures:?}");
    };
    assert!(capture.optional && capture.payment_required);
    let declaration = triggers.declaration(capture).unwrap();
    let payment = &declaration.finalization_cost.as_ref().unwrap().stages[0].payments[0];
    let PaymentRef::Resource { resource, .. } = payment else {
        panic!("unexpected Fae Porter fee {payment:?}");
    };
    assert_eq!(resource.name, "power_chaos");
    let targets = TargetBindings::from([(declaration.targets[0].bind.index, vec![student])]);
    assert!(matches!(
        triggers.prepare(capture.clone(), &view, accept(targets)),
        Err(TriggerError::PaymentReceipt)
    ));
}
