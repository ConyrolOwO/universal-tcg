use tcg_core::observation::OpaqueHandle;
use tcg_ir::schedule::ReadyTrigger;

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
);

fn archive() -> Vec<u8> {
    fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap()
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_copied_token_checks_current_seat_visibility() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let deck = zones.owned(B, SeatZone::Deck).unwrap();
    let copied = place(&mut duel, "riftbound:watchful-sentry", B, field);
    let original = place(&mut duel, "riftbound:watchful-sentry", B, field);
    let hidden_hand = place(&mut duel, "riftbound:watchful-sentry", B, hand);
    let hidden_deck = place(&mut duel, "riftbound:navori-scout", B, deck);
    duel.facts.mark_copied_token(copied);
    duel.rebuild_observers(None).unwrap();

    let copied_handle = handle(&duel, A, copied);
    let original_handle = handle(&duel, A, original);
    let missing = OpaqueHandle::new(u32::MAX).unwrap();
    let project = |duel: &Duel<'_, Xoshiro256PlusPlus>| {
        let view = duel.observe(A).unwrap();
        [copied_handle, original_handle, missing].map(|handle| view.is_copied_token(handle))
    };
    assert_eq!(project(&duel), [true, false, false]);
    let hidden_defs =
        [hidden_hand, hidden_deck].map(|entity| duel.card_definition(entity).unwrap());
    duel.entry
        .world
        .set_definition(hidden_hand.entity, hidden_defs[1])
        .unwrap();
    duel.entry
        .world
        .set_definition(hidden_deck.entity, hidden_defs[0])
        .unwrap();
    assert_eq!(project(&duel), [false, false, false]);
    duel.rebuild_observers(None).unwrap();
    assert_eq!(project(&duel), [true, false, false]);

    let slot = duel
        .world()
        .members(hand)
        .unwrap()
        .len()
        .try_into()
        .unwrap();
    duel.entry
        .world
        .move_entity(
            copied.entity,
            Location { zone: hand, slot },
            IncarnationChange::Preserve,
        )
        .unwrap();
    duel.rebuild_observers(None).unwrap();
    assert!(duel.facts.is_copied_token(copied));
    assert_eq!(project(&duel), [false, false, false]);
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_hidden_lki_does_not_name_a_donor_moved_to_trash() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let trash = zones.owned(B, SeatZone::Trash).unwrap();
    let donor = place(&mut duel, "riftbound:navori-scout", B, hand);
    let mut capture = reflexive_capture(&duel, donor, B, false);
    capture.last_known = Some(Box::new(LkiSnapshot {
        entity: donor,
        state: *duel.world().resolve_entity(donor).unwrap(),
        location: duel.world().locate(donor.entity).unwrap(),
        derived: None,
    }));
    let slot = duel
        .world()
        .members(trash)
        .unwrap()
        .len()
        .try_into()
        .unwrap();
    duel.entry
        .world
        .move_entity(
            donor.entity,
            Location { zone: trash, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    duel.rebuild_observers(None).unwrap();
    let view = duel.observe(A).unwrap();
    assert_eq!(
        view.cards_in(trash).unwrap()[0].definition,
        capture.donor_definition
    );
    assert_eq!(view.public_trigger_source(&capture), (None, None));
}

pub(in crate::duel) fn handle(
    duel: &Duel<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    object: EntityRef,
) -> OpaqueHandle {
    let observer = &duel.entry.observers[usize::from(viewer.index())];
    observer
        .observe_view()
        .cards
        .iter()
        .map(|card| card.handle)
        .find(|&handle| duel.visible_choice_entity(viewer, handle) == Some(object))
        .expect("the viewer must have a current handle for this object")
}

fn next(session: &mut RiftboundSession<'_, Xoshiro256PlusPlus>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a session choice");
    };
    request
}

fn select(
    session: &mut RiftboundSession<'_, Xoshiro256PlusPlus>,
    request: SessionRequest,
    option: usize,
) {
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(option.try_into().unwrap()),
        )
        .unwrap();
}

fn option_for(
    session: &RiftboundSession<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    target: EntityRef,
) -> usize {
    let handle = handle(session.duel(), actor, target);
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| candidate.subject == Some(handle))
        .unwrap()
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_preserves_falling_star_target_order_and_multiplicity() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for repeat in [false, true] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let source = place(
            &mut duel,
            "riftbound:falling-star",
            A,
            zones.owned(A, SeatZone::Hand).unwrap(),
        );
        let first = place(&mut duel, "riftbound:navori-scout", B, zones.fields[0]);
        let other = place(&mut duel, "riftbound:watchful-sentry", B, zones.fields[0]);
        let second = if repeat { first } else { other };
        let runes = zones.owned(A, SeatZone::Runes).unwrap();
        for rune in ["riftbound:fury-rune", "riftbound:mind-rune"] {
            for _ in 0..2 {
                place(&mut duel, rune, A, runes);
            }
        }
        let definition = duel.card_definition(source).unwrap();
        let mut session = RiftboundSession::new(duel);
        assert_eq!(session.public_prompt_context(A), None);
        let main = next(&mut session);
        let play = option_for(&session, A, source);
        select(&mut session, main, play);
        let strike_one = next(&mut session);
        assert!(matches!(
            strike_one.phase,
            SessionPhase::Priority(PriorityPrompt::OrderedStrike { .. })
        ));
        let first_option = option_for(&session, A, first);
        select(&mut session, strike_one, first_option);
        let strike_two = next(&mut session);
        let context = session.public_prompt_context(A).unwrap();
        assert_eq!(context.source_card_def, Some(definition));
        assert_eq!(
            context.source_handle,
            Some(handle(session.duel(), A, source))
        );
        assert_eq!(
            context.already_selected_handles,
            [handle(session.duel(), A, first)]
        );
        assert_eq!(session.public_prompt_context(B), None);
        let second_option = option_for(&session, A, second);
        select(&mut session, strike_two, second_option);
        next(&mut session);
        for viewer in [A, B] {
            let items = session.observe(viewer).unwrap().public_chain_items();
            let [item] = items.as_slice() else {
                panic!("both strikes must be one chain item, got {items:?}");
            };
            assert_eq!(item.kind, PublicChainItemKind::Spell);
            assert_eq!(item.declared_card_def, Some(definition));
            assert_eq!(item.physical_handle, item.source_handle);
            assert!(item.physical_handle.is_some());
            assert_eq!(
                item.target_handles,
                [
                    handle(session.duel(), viewer, first),
                    handle(session.duel(), viewer, second)
                ]
            );
        }
    }
}

fn reflexive_capture(
    duel: &Duel<'_, Xoshiro256PlusPlus>,
    donor: EntityRef,
    chooser: SeatId,
    optional: bool,
) -> CapturedTrigger {
    CapturedTrigger::from_reflexive(
        donor,
        duel.card_definition(donor).unwrap(),
        ReadyTrigger {
            origin: Origin {
                actor: chooser,
                source: donor,
                chain_item: None,
            },
            body_slot: 0,
            captures: Vec::new(),
            optional,
            optional_fee: None,
        },
    )
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_is_identical_after_hidden_hand_deck_and_facedown_swaps() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let a_deck = zones.owned(A, SeatZone::Deck).unwrap();
    let hand = place(&mut duel, "riftbound:hidden-blade", A, a_hand);
    let deck = place(&mut duel, "riftbound:navori-scout", A, a_deck);
    let field = zones.fields[0];
    place(&mut duel, "riftbound:watchful-sentry", A, field);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let to_hide = place(&mut duel, "riftbound:momentary-companion", A, a_hand);
    let mind = duel.rules.runes.power(crate::resources::RuneDomain::Mind);
    duel.resources.set(A, mind, 1).unwrap();
    let facedown = duel
        .hide(crate::hidden::HideChoice {
            actor: A,
            source: to_hide,
            site: field,
        })
        .unwrap()
        .record
        .source;
    let hidden = [hand, deck, facedown];
    let definitions = hidden.map(|object| duel.card_definition(object).unwrap());

    for donor in hidden {
        let project = |definitions: [CardDefId; 3]| {
            let mut fork = duel.clone();
            for (object, definition) in hidden.into_iter().zip(definitions) {
                fork.entry
                    .world
                    .set_definition(object.entity, definition)
                    .unwrap();
            }
            let mut capture = reflexive_capture(&fork, donor, B, true);
            capture.last_known = Some(Box::new(LkiSnapshot {
                entity: donor,
                state: *fork.world().resolve_entity(donor).unwrap(),
                location: fork.world().locate(donor.entity).unwrap(),
                derived: None,
            }));
            fork.pending_triggers.push(capture);
            let mut session = RiftboundSession::new(fork);
            let request = next(&mut session);
            assert_eq!(request.actor, B);
            assert!(matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
            ));
            let context = session.public_prompt_context(B).unwrap();
            assert!(context.is_trigger_choice);
            assert_eq!(context.source_card_def, None);
            assert_eq!(context.source_handle, None);
            assert_eq!(session.public_prompt_context(A), None);
            select(&mut session, request, 0);
            next(&mut session);
            let chain = session.observe(B).unwrap().public_chain_items();
            let [item] = chain.as_slice() else {
                panic!("the accepted hidden trigger must reach the chain");
            };
            assert_eq!(item.kind, PublicChainItemKind::Trigger);
            assert_eq!(item.source_handle, None);
            assert_eq!(item.declared_card_def, None);
            (context, chain)
        };
        assert_eq!(
            project(definitions),
            project([definitions[2], definitions[0], definitions[1]])
        );
    }
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_keeps_public_trigger_lki_and_distinguishes_scoring() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let visible = place(&mut duel, "riftbound:navori-scout", A, field);
    let departing = place(&mut duel, "riftbound:qiyana-victorious", A, field);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let score = BattlefieldScore {
        actor: A,
        site: field,
        kind: UnitScoringKind::Conquer,
    };
    let policy = session::score_policy(&duel);
    assert!(matches!(
        duel.score(score, policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    let mut captured = duel
        .pending_triggers
        .drain(..)
        .find(|capture| capture.donor == departing)
        .expect("Qiyana's printed ability triggers on her Conquer");
    assert_eq!(captured.scoring_site(), Some(field));
    captured.last_known = Some(Box::new(LkiSnapshot {
        entity: departing,
        state: *duel.world().resolve_entity(departing).unwrap(),
        location: duel.world().locate(departing.entity).unwrap(),
        derived: None,
    }));
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let slot = duel
        .world()
        .members(hand)
        .unwrap()
        .len()
        .try_into()
        .unwrap();
    duel.entry
        .world
        .move_entity(
            departing.entity,
            Location { zone: hand, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    let scoring_definition = captured.donor_definition;
    let ordinary = reflexive_capture(&duel, visible, A, false);
    let ordinary_definition = ordinary.donor_definition;
    duel.pending_triggers.extend([captured, ordinary]);
    duel.begin_trigger_placement().unwrap();
    let ids = [0, 0].map(|index| {
        duel.place_trigger(
            A,
            index,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap()
    });
    duel.finish_trigger_placement().unwrap();
    duel.rebuild_observers(None).unwrap();
    let items = duel.observe(B).unwrap().public_chain_items();
    let [scoring, ordinary] = items.as_slice() else {
        panic!("expected scoring and ordinary triggers");
    };
    assert_eq!([scoring.chain_id, ordinary.chain_id], ids);
    assert!(scoring.is_scoring_trigger);
    assert!(!scoring.is_reflexive);
    assert_eq!(scoring.target_zone, Some(field));
    assert_eq!(scoring.declared_card_def, Some(scoring_definition));
    assert_eq!(scoring.source_handle, None);
    assert!(!ordinary.is_scoring_trigger);
    assert!(ordinary.is_reflexive);
    assert_eq!(ordinary.target_zone, None);
    assert_eq!(ordinary.declared_card_def, Some(ordinary_definition));
    assert_eq!(ordinary.source_handle, Some(handle(&duel, B, visible)));
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_carries_optional_trigger_source_through_vm_resolution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let captain = place(
        &mut duel,
        "riftbound:buhru-captain",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    let definition = duel.card_definition(captain).unwrap();
    duel.resources
        .set(A, duel.rules.runes.energy(), 20)
        .unwrap();
    for domain in crate::resources::RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 4)
            .unwrap();
    }
    duel.deploy(DeploymentChoice {
        actor: A,
        source: captain,
        destination: base,
        accelerate: false,
    })
    .unwrap();
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let [capture] = duel.pending_triggers() else {
        panic!("the captain's deployment must capture its optional trigger");
    };
    // Two copies of the same capture require an explicit session ordering
    // choice before the session publishes the optional announcement.
    duel.pending_triggers.push(capture.clone());
    duel.begin_trigger_placement().unwrap();
    let mut session = RiftboundSession::new(duel);
    let order = next(&mut session);
    assert_eq!(order.phase, SessionPhase::TriggerOrder);
    let context = session.public_prompt_context(A).unwrap();
    assert!(context.is_trigger_choice);
    assert_eq!(context.source_handle, None);
    select(&mut session, order, 0);
    let optional = next(&mut session);
    assert_eq!(optional.phase, SessionPhase::TriggerOptional);
    let context = session.public_prompt_context(A).unwrap();
    let captain = session.duel().world().bind_entity(captain.entity).unwrap();
    let source = handle(session.duel(), A, captain);
    assert!(context.is_trigger_choice);
    assert_eq!(context.source_card_def, Some(definition));
    assert_eq!(context.source_handle, Some(source));
    select(&mut session, optional, 0);
    let duplicate = next(&mut session);
    assert!(matches!(
        duplicate.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
    ));
    select(&mut session, duplicate, 1);
    let mut request = next(&mut session);
    let chain = session.observe(A).unwrap().public_chain_items();
    let [item] = chain.as_slice() else {
        panic!("accepted captain mode trigger must reach the chain");
    };
    for _ in 0..2 {
        let pass = session
            .observe(request.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| action.kind == PriorityActionKind::Pass as u16)
            .unwrap();
        select(&mut session, request, pass);
        request = next(&mut session);
    }
    assert_eq!(
        session.duel().turn.priority().window(),
        Window::Resolving(item.chain_id)
    );
    assert_eq!(request.phase, SessionPhase::Effect);
    let context = session.public_prompt_context(A).unwrap();
    assert!(context.is_effect_resolution);
    assert_eq!(context.source_chain_id, Some(item.chain_id));
    assert_eq!(context.source_card_def, Some(definition));
    assert_eq!(context.source_handle, Some(source));
    assert_eq!(session.public_prompt_context(B), None);
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_keeps_the_public_face_of_a_reincarnated_donor() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let donor = place(&mut duel, "riftbound:navori-scout", A, field);
    let replacement = place(&mut duel, "riftbound:watchful-sentry", A, field);
    let capture = reflexive_capture(&duel, donor, A, false);
    assert!(capture.last_known.is_none());
    let definition = capture.donor_definition;
    let trash = zones.owned(A, SeatZone::Trash).unwrap();
    duel.rebuild_observers(None).unwrap();
    assert_eq!(
        duel.observe(B).unwrap().public_trigger_source(&capture),
        (Some(handle(&duel, B, donor)), Some(definition))
    );
    duel.entry
        .world
        .move_entity(
            donor.entity,
            Location {
                zone: trash,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let stale = duel.observe(B).unwrap();
    assert_eq!(stale.public_handle(replacement), None);
    assert_eq!(
        stale.public_trigger_source(&capture),
        (None, Some(definition))
    );

    duel.rebuild_observers(None).unwrap();
    let rebound = duel.world().bind_entity(donor.entity).unwrap();
    assert_ne!(rebound, donor);
    assert_eq!(
        duel.observe(B).unwrap().public_handle(rebound),
        Some(handle(&duel, B, rebound))
    );
    assert_eq!(
        duel.observe(B).unwrap().public_trigger_source(&capture),
        (None, Some(definition))
    );

    let replacement_definition = duel.card_definition(replacement).unwrap();
    duel.entry
        .world
        .set_definition(donor.entity, replacement_definition)
        .unwrap();
    duel.rebuild_observers(None).unwrap();
    assert_eq!(
        duel.observe(B).unwrap().public_trigger_source(&capture),
        (None, None)
    );
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_public_projection_excludes_the_opponents_battlefield_reserve() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let reserve = duel.zones().owned(A, SeatZone::BattlefieldReserve).unwrap();
    let source = place(&mut duel, "riftbound:navori-scout", A, reserve);
    let capture = reflexive_capture(&duel, source, A, false);
    let world = &duel.entry.world;
    let observer = &mut duel.entry.observers[usize::from(B.index())];
    // Exercise the observation's reserve mask even if a stale policy grants the face.
    observer
        .rebuild(world, None, |_, card, _, _| {
            (card == source).then_some(true)
        })
        .unwrap();
    assert!(observer.projected_handle(world, source).is_some());
    let view = duel.observe(B).unwrap();
    assert_eq!(view.cards_in(reserve), None);
    assert_eq!(view.public_handle(source), None);
    assert_eq!(view.public_trigger_source(&capture), (None, None));
}
