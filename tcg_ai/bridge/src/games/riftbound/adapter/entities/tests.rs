use tcg_core::{EntityRef, EntityState, Location, WorldState, random::Xoshiro256PlusPlus};
use tcg_pack::DeckSpec;
use tcg_riftbound::{
    ballots::PriorityActionKind,
    duel::{
        PriorityPrompt, RiftboundSession, SKIP_TRIGGER_FEE, SessionInput, SessionPhase,
        SessionProgress, SessionRequest,
    },
    movement::{MoveCommand, MoveCommit, MoveRoute, RouteRule},
    setup::{DuelEntry, Opening, OpeningProgress},
};

use super::*;
use crate::{
    riftbound::tests::real_pack_and_decks,
    riftbound::{
        adapter::{PublicMatchContext, encode_public},
        pack_store::{LoadedDeck, load_pack_and_decks},
    },
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
));

fn fixture() -> Option<(
    &'static LoadedPack,
    Vec<LoadedDeck>,
    DuelEntry<Xoshiro256PlusPlus>,
)> {
    let (archive, decks) = real_pack_and_decks()?;
    let (pack, decks) = load_pack_and_decks(&archive, &decks).unwrap();
    let deck = DECK.replace("riftbound:abandoned-hall", "riftbound:seat-of-power");
    let deck: serde_json::Value = serde_json::from_str(&deck).unwrap();
    let deck: DeckSpec = serde_json::from_value(deck["deck"].clone()).unwrap();
    let mut opening = Opening::new(
        &pack.view,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for seat in [A, B] {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("mulligan expected");
        };
        assert_eq!(actor, seat);
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    Some((pack, decks, opening.into_first_main().unwrap()))
}

fn place(
    entry: &mut DuelEntry<Xoshiro256PlusPlus>,
    pack: &LoadedPack,
    seat: SeatId,
    zone: ZoneId,
    name: &str,
) -> EntityRef {
    let definition = pack.id_to_def[&format!("riftbound:{name}")];
    let slot = entry.world.members(zone).unwrap().len().try_into().unwrap();
    let card = entry
        .world
        .add_entity(
            EntityState {
                definition,
                owner: seat,
                controller: seat,
                ..EntityState::default()
            },
            Location { zone, slot },
        )
        .unwrap();
    entry.world.bind_entity(card).unwrap()
}

fn resources(entry: &mut DuelEntry<Xoshiro256PlusPlus>, pack: &LoadedPack, seat: SeatId) {
    let runes = entry.zones.owned(seat, SeatZone::Runes).unwrap();
    for rune in ["fury-rune", "mind-rune", "order-rune"] {
        for _ in 0..2 {
            place(entry, pack, seat, runes, rune);
        }
    }
}

fn next(session: &mut RiftboundSession<'_, Xoshiro256PlusPlus>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a pending choice");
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

fn select_card(
    session: &mut RiftboundSession<'_, Xoshiro256PlusPlus>,
    request: SessionRequest,
    entity: EntityRef,
) {
    let option = session
        .observe(request.actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| session.duel().visible_choice_entity(request.actor, handle))
                == Some(entity)
        })
        .unwrap_or_else(|| panic!("fixture card {entity:?} must be offered at {request:?}"));
    select(session, request, option);
}

fn numbers(frame: &PublicObsFrame, slot: usize) -> &[f32] {
    &frame.entity_num_feat[slot * ENTITY_FEAT_DIM..][..ENTITY_FEAT_DIM]
}

fn edge(frame: &PublicObsFrame, from: usize, to: usize) -> u8 {
    frame.rel_edge_type[from * MAX_ENTITIES + to]
}

fn entities(
    session: &RiftboundSession<'_, Xoshiro256PlusPlus>,
    pack: &LoadedPack,
    viewer: SeatId,
) -> (PublicObsFrame, EntityEncoding) {
    let view = session.observe(viewer).unwrap();
    let mut frame = PublicObsFrame::default();
    let slots = encode_entities(
        session.duel(),
        pack,
        &view,
        viewer,
        super::EntityBoardContext {
            chain: &view.public_chain_items(),
            prompt: session.public_prompt_context(viewer).as_ref(),
            candidates: None,
        },
        &mut frame,
    );
    (frame, slots)
}

fn observation(
    session: &RiftboundSession<'_, Xoshiro256PlusPlus>,
    pack: &LoadedPack,
    decks: &[LoadedDeck],
    request: SessionRequest,
) -> PublicObsFrame {
    let mut frame = PublicObsFrame::default();
    encode_public(
        session,
        pack,
        request.actor,
        Some(request),
        PublicMatchContext {
            starting_seat: Some(A),
            decks: [&decks[0], &decks[0]],
        },
        &[],
        &mut frame,
    );
    frame
}

fn projected_handle(
    session: &RiftboundSession<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    entity: EntityRef,
) -> OpaqueHandle {
    let world = session.duel().world();
    let current = world.bind_entity(entity.entity).unwrap();
    session
        .observe(viewer)
        .unwrap()
        .cards_in(world.locate(current.entity).unwrap().zone)
        .unwrap()
        .iter()
        .find(|card| session.duel().visible_choice_entity(viewer, card.handle) == Some(current))
        .unwrap()
        .handle
}

#[test]
fn feat3_falling_star_tracks_locked_target_and_ordered_multiplicity() {
    let Some((pack, decks, entry)) = fixture() else {
        return;
    };
    for repeat in [false, true] {
        let mut entry = entry.clone();
        let hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
        let field = entry.zones.fields[0];
        let star = place(&mut entry, pack, A, hand, "falling-star");
        let first = place(&mut entry, pack, B, field, "navori-scout");
        let other = place(&mut entry, pack, B, field, "watchful-sentry");
        resources(&mut entry, pack, A);
        let mut session = RiftboundSession::new(Duel::from_opening(&pack.view, entry).unwrap());
        let request = next(&mut session);
        select_card(&mut session, request, star);
        let strike_one = next(&mut session);
        assert!(matches!(
            strike_one.phase,
            SessionPhase::Priority(PriorityPrompt::OrderedStrike { .. })
        ));
        select_card(&mut session, strike_one, first);
        let strike_two = next(&mut session);
        let (_, slots) = entities(&session, pack, A);
        let prompt = observation(&session, pack, &decks, strike_two);
        let first_slot = slots.by_handle[&projected_handle(&session, A, first)];
        assert_eq!(
            prompt.prompt_source_card_id,
            encode_card_id(pack.id_to_def["riftbound:falling-star"])
        );
        assert_eq!(prompt.choice_meta_feat[13], 1.0);
        assert_eq!(numbers(&prompt, first_slot)[79], 1.0);
        select_card(&mut session, strike_two, if repeat { first } else { other });
        next(&mut session);
        for viewer in [A, B] {
            let view = session.observe(viewer).unwrap();
            let chain = view.public_chain_items();
            let (frame, slots) = entities(&session, pack, viewer);
            let chain_slot = slots.chain_slots[&chain[0].chain_id];
            let first = slots.by_handle[&projected_handle(&session, viewer, first)];
            let other = slots.by_handle[&projected_handle(&session, viewer, other)];
            assert_eq!(
                edge(&frame, chain_slot, first),
                RelEdgeType::ChainTargets as u8
            );
            assert_eq!(
                edge(&frame, first, chain_slot),
                RelEdgeType::TargetedByChain as u8
            );
            if repeat {
                assert_eq!(edge(&frame, chain_slot, other), RelEdgeType::None as u8);
                assert_eq!(numbers(&frame, first)[77], 0.50);
                assert_eq!(numbers(&frame, other)[77], 0.0);
            } else {
                assert_eq!(
                    edge(&frame, chain_slot, other),
                    RelEdgeType::ChainTargetSecondary as u8
                );
                assert_eq!(
                    edge(&frame, other, chain_slot),
                    RelEdgeType::TargetedByChain as u8
                );
                assert_eq!(numbers(&frame, first)[77], 0.25);
                assert_eq!(numbers(&frame, other)[77], 0.25);

                // Repeating a secondary target ([A, B, B]) keeps ChainTargetSecondary on B
                // while still accumulating incoming_chain_target_count.
                let mut repeated_secondary = chain.clone();
                let secondary_handle = repeated_secondary[0].target_handles[1];
                repeated_secondary[0].target_handles.push(secondary_handle);
                let mut rep_frame = PublicObsFrame::default();
                let rep_slots = encode_entities(
                    session.duel(),
                    pack,
                    &view,
                    viewer,
                    super::EntityBoardContext {
                        chain: &repeated_secondary,
                        prompt: None,
                        candidates: None,
                    },
                    &mut rep_frame,
                );
                let rep_chain = rep_slots.chain_slots[&repeated_secondary[0].chain_id];
                let rep_first = rep_slots.by_handle[&repeated_secondary[0].target_handles[0]];
                let rep_other = rep_slots.by_handle[&secondary_handle];
                assert_eq!(
                    edge(&rep_frame, rep_chain, rep_first),
                    RelEdgeType::ChainTargets as u8
                );
                assert_eq!(
                    edge(&rep_frame, rep_chain, rep_other),
                    RelEdgeType::ChainTargetSecondary as u8
                );
                assert_eq!(
                    edge(&rep_frame, rep_other, rep_chain),
                    RelEdgeType::TargetedByChain as u8
                );
                assert_eq!(numbers(&rep_frame, rep_first)[77], 0.25);
                assert_eq!(numbers(&rep_frame, rep_other)[77], 0.50);
            }
            assert_eq!(numbers(&frame, chain_slot)[77], 0.0);
        }
    }
}

#[test]
fn feat3_counter_chain_edge_overrides_same_zone_and_keeps_reverse() {
    let Some((pack, decks, mut entry)) = fixture() else {
        return;
    };
    let a_hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
    let battlefield = entry.zones.fields[0];
    let ally = place(&mut entry, pack, A, battlefield, "navori-scout");
    let incinerate = place(&mut entry, pack, A, a_hand, "incinerate");
    let riposte = place(&mut entry, pack, A, a_hand, "riposte");
    let runes = entry.zones.owned(A, SeatZone::Runes).unwrap();
    resources(&mut entry, pack, A);
    for rune in ["body-rune", "calm-rune", "chaos-rune"] {
        place(&mut entry, pack, A, runes, rune);
    }
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
    let older = duel
        .cast(tcg_riftbound::spells::SpellChoice {
            actor: A,
            source: incinerate,
            targets: &[vec![ally]],
            chain_target: None,
        })
        .unwrap();
    let mut session = RiftboundSession::new(duel);
    let mut request = next(&mut session);
    // The fixture's legend observes the opening spell. Decline its unrelated fee.
    while matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerFee { .. })
    ) {
        let skip = session
            .observe(request.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == SKIP_TRIGGER_FEE)
            .unwrap();
        select(&mut session, request, skip);
        request = next(&mut session);
    }
    assert_eq!(request.actor, A);
    select_card(&mut session, request, riposte);
    let preceding = next(&mut session);
    select_card(&mut session, preceding, ally);
    let counter = next(&mut session);
    let frame = observation(&session, pack, &decks, counter);
    let (_, slots) = entities(&session, pack, A);
    let offered = session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| candidate.kind == tcg_riftbound::spells::SELECT_CHAIN_SPELL)
        .unwrap();
    assert_eq!(
        frame.cand_src_ptr[offered],
        slots.chain_slots[&older] as i16
    );
    let now_on_chain = session
        .duel()
        .world()
        .bind_entity(incinerate.entity)
        .unwrap();
    select_card(&mut session, counter, now_on_chain);
    next(&mut session);
    let chain = session.observe(A).unwrap().public_chain_items();
    assert_eq!(chain[1].target_chain_ids, [older]);
    let (frame, slots) = entities(&session, pack, A);
    let target = slots.chain_slots[&older];
    let source = slots.chain_slots[&chain[1].chain_id];
    assert_eq!(
        edge(&frame, source, target),
        RelEdgeType::ChainTargets as u8
    );
    assert_eq!(
        edge(&frame, target, source),
        RelEdgeType::TargetedByChain as u8
    );
    assert_eq!(numbers(&frame, target)[77], 0.25);

    // Token's producer occupies the same graph cell as a counter's chain
    // target, but is a ChainSource with no reverse TargetedByChain edge.
    let mut queue = chain;
    queue[1].kind = PublicChainItemKind::Token;
    queue[1].target_handles.clear();
    let mut token_frame = PublicObsFrame::default();
    let view = session.observe(A).unwrap();
    let slots = encode_entities(
        session.duel(),
        pack,
        &view,
        A,
        super::EntityBoardContext {
            chain: &queue,
            prompt: None,
            candidates: None,
        },
        &mut token_frame,
    );
    let source = slots.chain_slots[&queue[1].chain_id];
    let target = slots.chain_slots[&older];
    assert_eq!(
        edge(&token_frame, source, target),
        RelEdgeType::ChainSource as u8
    );
    assert_eq!(
        edge(&token_frame, target, source),
        RelEdgeType::SameZone as u8
    );
    assert_eq!(numbers(&token_frame, target)[77], 0.0);
}

fn move_from_base(duel: &mut Duel<'_, Xoshiro256PlusPlus>, unit: EntityRef, destination: ZoneId) {
    let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination,
            },
            route,
        )
        .unwrap();
    let index = movement
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == unit)
        .unwrap();
    let MoveCommit::Applied(receipt) = duel
        .commit_move(&mut movement, &[index.try_into().unwrap()], route)
        .unwrap()
    else {
        panic!("fixture unit must move");
    };
    assert!(duel.open_move_showdown(receipt, false).unwrap());
    duel.capture_moved(receipt).unwrap();
}

#[test]
fn v136_not_so_fast_candidate_points_to_synthetic_chain_slot_without_hidden_truth() {
    let Some((pack, decks, mut entry)) = fixture() else {
        return;
    };
    let a_base = entry.zones.owned(A, SeatZone::Base).unwrap();
    let a_hand = entry.zones.owned(A, SeatZone::Hand).unwrap();
    let a_deck = entry.zones.owned(A, SeatZone::Deck).unwrap();
    let b_base = entry.zones.owned(B, SeatZone::Base).unwrap();
    let b_hand = entry.zones.owned(B, SeatZone::Hand).unwrap();
    let b_runes = entry.zones.owned(B, SeatZone::Runes).unwrap();
    let field = entry.zones.fields[0];
    let faefolk = place(&mut entry, pack, A, a_base, "irresistible-faefolk");
    let target = place(&mut entry, pack, B, b_base, "veteran-poro");
    let counter = place(&mut entry, pack, B, b_hand, "not-so-fast");
    let hidden_hand = place(&mut entry, pack, A, a_hand, "watchful-sentry");
    let hidden_deck = place(&mut entry, pack, A, a_deck, "navori-scout");
    for _ in 0..3 {
        place(&mut entry, pack, B, b_runes, "calm-rune");
    }
    let evaluate = |swap| {
        let mut state = entry.clone();
        if swap {
            let hand = state.world.resolve_entity(hidden_hand).unwrap().definition;
            let deck = state.world.resolve_entity(hidden_deck).unwrap().definition;
            state
                .world
                .set_definition(hidden_hand.entity, deck)
                .unwrap();
            state
                .world
                .set_definition(hidden_deck.entity, hand)
                .unwrap();
        }
        let mut duel = Duel::from_opening(&pack.view, state).unwrap();
        move_from_base(&mut duel, faefolk, field);
        let mut session = RiftboundSession::new(duel);
        let accept = next(&mut session);
        assert_eq!(session.observe(A).unwrap().candidate_chain_target(0), None);
        select(&mut session, accept, 0);
        let choose_target = next(&mut session);
        select_card(&mut session, choose_target, target);
        let priority = next(&mut session);
        let trigger = session
            .observe(A)
            .unwrap()
            .public_chain_items()
            .last()
            .unwrap()
            .clone();
        assert_eq!(trigger.kind, PublicChainItemKind::Trigger);
        assert!(trigger.physical_handle.is_none());
        assert_eq!(priority.actor, A);
        let pass = session
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == PriorityActionKind::Pass as u16)
            .unwrap();
        select(&mut session, priority, pass);
        let response = next(&mut session);
        assert_eq!(response.actor, B);
        select_card(&mut session, response, counter);
        let choose_chain = next(&mut session);
        assert!(matches!(
            choose_chain.phase,
            SessionPhase::Priority(PriorityPrompt::ChainSpell { .. })
        ));
        let view = session.observe(B).unwrap();
        let offered = view
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == tcg_riftbound::spells::SELECT_CHAIN_SPELL)
            .unwrap();
        assert_eq!(view.candidates().unwrap()[offered].subject, None);
        assert_eq!(view.candidate_chain_target(offered), Some(trigger.chain_id));
        assert_eq!(view.candidate_chain_target(usize::MAX), None);
        assert_eq!(
            session.observe(A).unwrap().candidate_chain_target(offered),
            None
        );
        let frame = observation(&session, pack, &decks, choose_chain);
        let (_, slots) = entities(&session, pack, B);
        let trigger_slot = slots.chain_slots[&trigger.chain_id];
        assert_eq!(numbers(&frame, trigger_slot)[2 + 12], 1.0);
        assert_eq!(frame.cand_src_ptr[offered], trigger_slot as i16);
        assert_eq!(
            frame.cand_card_id[offered],
            frame.entity_card_id[trigger_slot]
        );
        assert_eq!(
            frame.cand_card_id[offered],
            encode_card_id(pack.id_to_def["riftbound:irresistible-faefolk"])
        );
        select(&mut session, choose_chain, offered);
        next(&mut session);
        assert_eq!(
            session
                .observe(B)
                .unwrap()
                .public_chain_items()
                .last()
                .unwrap()
                .target_chain_ids,
            [trigger.chain_id]
        );
        frame.to_audit_bytes()
    };
    assert_eq!(evaluate(false), evaluate(true));
}

#[test]
fn feat3_trigger_prompt_marks_visible_source_on_accept_and_target() {
    let Some((pack, decks, mut entry)) = fixture() else {
        return;
    };
    let a_base = entry.zones.owned(A, SeatZone::Base).unwrap();
    let b_base = entry.zones.owned(B, SeatZone::Base).unwrap();
    let field = entry.zones.fields[0];
    let faefolk = place(&mut entry, pack, A, a_base, "irresistible-faefolk");
    let target = place(&mut entry, pack, B, b_base, "veteran-poro");
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
    move_from_base(&mut duel, faefolk, field);
    let mut session = RiftboundSession::new(duel);
    let mut request = next(&mut session);
    let handle = projected_handle(&session, A, faefolk);
    for step in 0..2 {
        assert!(matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        ));
        // The two native ballots share the same projected donor.
        let frame = observation(&session, pack, &decks, request);
        let (_, slots) = entities(&session, pack, A);
        assert_eq!(
            frame.prompt_source_card_id,
            encode_card_id(pack.id_to_def["riftbound:irresistible-faefolk"])
        );
        assert_eq!(frame.prompt_source_ptr, slots.by_handle[&handle] as i16);
        assert_eq!(&frame.choice_meta_feat[13..16], &[1.0, 1.0, 0.0]);
        if step == 0 {
            select(&mut session, request, 0);
            request = next(&mut session);
        }
    }
    select_card(&mut session, request, target);
    next(&mut session);
    let chain = session.observe(A).unwrap().public_chain_items();
    let (frame, slots) = entities(&session, pack, A);
    let trigger = slots.chain_slots[&chain[0].chain_id];
    let source = slots.by_handle[&handle];
    assert_eq!(
        edge(&frame, trigger, source),
        RelEdgeType::ChainSource as u8
    );
    assert_eq!(numbers(&frame, trigger)[75], 0.0);
}

#[test]
fn feat3_scoring_and_hidden_trigger_chain_slots_use_only_public_projection() {
    let Some((pack, _, mut entry)) = fixture() else {
        return;
    };
    let field = entry.zones.fields[0];
    let base = entry.zones.owned(A, SeatZone::Base).unwrap();
    let qiyana = place(&mut entry, pack, A, base, "qiyana-victorious");
    let qiyana_definition = pack.id_to_def["riftbound:qiyana-victorious"];
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
    move_from_base(&mut duel, qiyana, field);
    let mut session = RiftboundSession::new(duel);
    let mut saw_scoring = false;
    for _ in 0..16 {
        let request = next(&mut session);
        let view = session.observe(A).unwrap();
        if let Some(item) = view.public_chain_items().into_iter().find(|item| {
            item.is_scoring_trigger && item.declared_card_def == Some(qiyana_definition)
        }) {
            assert_eq!(item.target_zone, Some(field));
            let mut ordinary = item.clone();
            ordinary.is_scoring_trigger = false;
            ordinary.target_zone = None;
            let mut hidden = item.clone();
            hidden.source_handle = None;
            hidden.declared_card_def = None;
            for item in [item, ordinary, hidden] {
                let mut frame = PublicObsFrame::default();
                let slots = encode_entities(
                    session.duel(),
                    pack,
                    &view,
                    A,
                    super::EntityBoardContext {
                        chain: std::slice::from_ref(&item),
                        prompt: None,
                        candidates: None,
                    },
                    &mut frame,
                );
                let synthetic = slots.chain_slots[&item.chain_id];
                let source = slots.by_handle[&projected_handle(&session, A, qiyana)];
                let battlefield = slots.battlefield_slots[&field];
                assert_eq!(numbers(&frame, synthetic)[37], 1.0);
                assert_eq!(
                    numbers(&frame, synthetic)[75],
                    f32::from(u8::from(item.is_scoring_trigger))
                );
                let face = item
                    .declared_card_def
                    .map_or(HIDDEN_BACK_CARD_ID, encode_card_id);
                assert_eq!(frame.entity_card_id[synthetic], face);
                assert_eq!(
                    edge(&frame, synthetic, source),
                    if item.source_handle.is_some() {
                        RelEdgeType::ChainSource
                    } else {
                        RelEdgeType::None
                    } as u8
                );
                assert_eq!(
                    edge(&frame, synthetic, battlefield),
                    if item.target_zone.is_some() {
                        RelEdgeType::ChainTargets
                    } else {
                        RelEdgeType::None
                    } as u8
                );
            }
            saw_scoring = true;
            break;
        }
        if request.phase == SessionPhase::TriggerOrder {
            let qiyana = session.duel().world().bind_entity(qiyana.entity).unwrap();
            select_card(&mut session, request, qiyana);
            continue;
        }
        let pass = session
            .observe(request.actor)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| candidate.kind == PriorityActionKind::Pass as u16)
            .unwrap_or_else(|| {
                panic!("an uncontested move should resolve after passes: {request:?}")
            });
        select(&mut session, request, pass);
    }
    assert!(
        saw_scoring,
        "Qiyana's Conquer must add a public scoring trigger"
    );
}

#[test]
fn feat3_entity_overflow_retains_candidate_faces_and_truncates_deterministically() {
    let Some((pack, _, mut entry)) = fixture() else {
        return;
    };
    let field = entry.zones.fields[0];
    let base = entry.zones.owned(A, SeatZone::Base).unwrap();
    let reserve = entry.zones.owned(B, SeatZone::BattlefieldReserve).unwrap();
    let pin = place(&mut entry, pack, A, base, "navori-scout");
    let invisible = place(&mut entry, pack, B, reserve, "watchful-sentry");
    let surplus: Vec<_> = (0..96)
        .map(|_| place(&mut entry, pack, B, field, "veteran-poro"))
        .collect();
    let mut duel = Duel::from_opening(&pack.view, entry).unwrap();
    let actions: Vec<_> = std::iter::once(pin)
        .chain(surplus[..63].iter().copied())
        .zip(
            surplus[63..]
                .iter()
                .copied()
                .map(Some)
                .chain(std::iter::repeat(None)),
        )
        .map(|(subject, target)| tcg_core::observation::ActionSpec {
            subject: Some(subject),
            target,
            ..Default::default()
        })
        .collect();
    duel.project(Some(tcg_core::observation::Ballot {
        active: A,
        schema: tcg_core::choice::ChoiceSchema::Option,
        actions: &actions,
    }))
    .unwrap();
    let session = RiftboundSession::new(duel);
    let view = session.observe(A).unwrap();
    assert!(
        view.cards_in(reserve).is_none(),
        "opponent reserve remains unobservable"
    );
    assert!(session.duel().world().resolve_entity(invisible).is_some());
    let (first, slots) = entities(&session, pack, A);
    assert_eq!(slots.by_handle[&projected_handle(&session, A, pin)], 0);
    assert_eq!(slots.by_handle.len(), 96);
    assert_eq!(slots.overflow_faces.len(), 1);
    let (&overflow, &face) = slots.overflow_faces.iter().next().unwrap();
    assert_eq!(
        face,
        encode_card_id(pack.id_to_def["riftbound:veteran-poro"])
    );
    assert!(!slots.by_handle.contains_key(&overflow));
    let (second, _) = entities(&session, pack, A);
    assert_eq!(first.to_audit_bytes(), second.to_audit_bytes());
}

#[test]
fn feat3_entity_stats_use_frozen_slots_and_clamps() {
    let mut numbers = [0.0; ENTITY_FEAT_DIM];
    numbers[16] = 1.0;
    write_entity_numbers(
        &mut numbers,
        CardQuickMeta {
            might: 40,
            is_unit: true,
            ..Default::default()
        },
        99,
        40,
    );
    assert_eq!(numbers[16], 1.0);
    assert_eq!(
        &numbers[21..31],
        &[3.0, 2.0, 3.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}
