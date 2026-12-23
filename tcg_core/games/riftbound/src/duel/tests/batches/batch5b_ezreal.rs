//! Public player and tag choices, independent decisions and targeting history.
use super::batch4_burrow::*;
use super::*;
use crate::{resources::RuneDomain, turn::EXHAUSTED};

pub(super) const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/shenzhen-1212-01-ezreal.json"
);

pub(super) fn fixture<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut game = setup_duel(pack, DECK);
    game.resources
        .set(A, game.rules.runes.energy(), 20)
        .unwrap();
    for domain in RuneDomain::ALL {
        game.resources
            .set(A, game.rules.runes.power(domain), 4)
            .unwrap();
    }
    game
}

pub(super) fn put(game: &mut Game<'_>, card: &str, seat: SeatId, location: SeatZone) -> EntityRef {
    let zone = game.zones().owned(seat, location).unwrap();
    place(game, &format!("riftbound:{card}"), seat, zone)
}

pub(super) fn start(session: &mut Session<'_>, card: EntityRef, kind: PriorityActionKind) {
    next(session);
    let handle = public_projection_tests::handle(session.duel(), A, card);
    let base = zone(session.duel(), SeatZone::Base);
    choose(session, |c| {
        c.kind == kind as u16
            && c.subject == Some(handle)
            && (kind != PriorityActionKind::PlayUnit || c.aux == u16::from(base.0))
    });
}

pub(super) fn submit(session: &mut Session<'_>, answer: SessionInput) {
    let request = next(session);
    session
        .submit(request.actor, request.request, &answer)
        .unwrap_or_else(|err| panic!("unexpected {request:?} {answer:?}: {err}"));
}

pub(super) fn candidates(session: &mut Session<'_>) -> Vec<EntityRef> {
    let actor = next(session).actor;
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|c| {
            session
                .duel()
                .visible_choice_entity(actor, c.subject.unwrap())
                .unwrap()
        })
        .collect()
}

fn metric(game: &Game<'_>) -> i32 {
    let id = pack_symbol(game.pack, "metric", "turn_enemy_spell_unit_targets").unwrap();
    game.turn.history().player_metric(A, id).unwrap()
}

fn power(game: &Game<'_>, unit: EntityRef) -> i32 {
    game.derived_stat(unit, pack_symbol(game.pack, "stat", "might").unwrap())
        .unwrap()
}

fn can_draw(session: &Session<'_>, legend: EntityRef) -> bool {
    let view = session.observe(A).unwrap();
    view.candidates().unwrap().iter().any(|c| {
        c.kind == PriorityActionKind::ActivateGear as u16
            && c.subject
                .and_then(|handle| session.duel().visible_choice_entity(A, handle))
                == Some(legend)
    })
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn prodigal_explorer_counts_each_enemy_strike_and_reacts_before_resolution() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (second, count) in [(A, 1), (B, 2)] {
        let mut game = fixture(&pack);
        let spell = put(&mut game, "falling-star", A, SeatZone::Hand);
        let victim = put(&mut game, "veteran-poro", B, SeatZone::Base);
        let other = put(&mut game, "veteran-poro", second, SeatZone::Base);
        let legend = game
            .world()
            .bind_entity(game.world().members(zone(&game, SeatZone::Legend)).unwrap()[0])
            .unwrap();
        let hand = zone(&game, SeatZone::Hand);
        let mut session = Session::new(game);
        next(&mut session);
        assert!(!can_draw(&session, legend));
        start(&mut session, spell, PriorityActionKind::PlaySpell);
        for card in [victim, other] {
            next(&mut session);
            let handle = public_projection_tests::handle(session.duel(), A, card);
            choose(&mut session, |c| c.subject == Some(handle));
        }
        let request = next(&mut session);
        assert_eq!(request.actor, A);
        assert_eq!(metric(session.duel()), count);
        assert_eq!(can_draw(&session, legend), count == 2);
        if count == 2 {
            let before = session.duel().world().members(hand).unwrap().len();
            start(&mut session, legend, PriorityActionKind::ActivateGear);
            next(&mut session);
            assert_eq!(session.duel().turn.priority().chain().len(), 2);
            assert!(!can_draw(&session, legend));
            settle(&mut session);
            let game = session.duel();
            assert_eq!(
                game.world().resolve_entity(legend).unwrap().orientation,
                EXHAUSTED
            );
            assert_eq!(game.world().members(hand).unwrap().len(), before + 1);
            let mut fresh = game.clone();
            fresh.turn.history_mut().start_turn();
            assert_eq!(metric(&fresh), 0);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn two_unit_triggers_choosing_opposing_equipment_unlock_the_legend() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = fixture(&pack);
    let legend = game
        .world()
        .bind_entity(game.world().members(zone(&game, SeatZone::Legend)).unwrap()[0])
        .unwrap();
    let pairs = [0, 1].map(|_| {
        (
            put(&mut game, "disarming-rake", A, SeatZone::Hand),
            put(&mut game, "cloth-armor", B, SeatZone::Base),
        )
    });
    let mut session = Session::new(game);
    for (index, (unit, gear)) in pairs.into_iter().enumerate() {
        start(&mut session, unit, PriorityActionKind::PlayUnit);
        let request = settle(&mut session);
        assert!(matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
                stage: TriggerTargetStage::Optional,
                ..
            }))
        ));
        submit(&mut session, SessionInput::Option(0));
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, gear);
        choose(&mut session, |c| c.subject == Some(handle));
        settle(&mut session);
        assert_eq!(metric(session.duel()), index as i32 + 1);
        assert_eq!(can_draw(&session, legend), index == 1);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn bewitching_spirit_declares_either_player_and_only_that_seat_chooses_privately() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (chosen, empty) in [(A, false), (B, false), (B, true)] {
        let mut game = fixture(&pack);
        let hand = game.zones().owned(chosen, SeatZone::Hand).unwrap();
        let trash = game.zones().owned(chosen, SeatZone::Trash).unwrap();
        if empty {
            let cards: Vec<_> = game
                .world()
                .members(hand)
                .unwrap()
                .iter()
                .map(|&e| game.world().bind_entity(e).unwrap())
                .collect();
            game.discard_hand_cards(chosen, &cards, trash).unwrap();
        }
        let source = put(&mut game, "bewitching-spirit", A, SeatZone::Hand);
        let mut session = Session::new(game);
        start(&mut session, source, PriorityActionKind::PlayUnit);
        assert!(matches!(
            settle(&mut session).phase,
            SessionPhase::Priority(PriorityPrompt::TriggerOpponent { .. })
        ));
        assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 2);
        choose(&mut session, |c| c.aux == u16::from(chosen.index()));
        next(&mut session);
        assert_eq!(
            session.observe(B).unwrap().declared_chain_players()[0].1,
            chosen
        );
        let request = settle(&mut session);
        if !empty {
            assert_eq!(request.actor, chosen);
            assert!(matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::HandSelection { .. })
            ));
            let other = if chosen == A { B } else { A };
            assert!(session.observe(other).unwrap().candidates().is_none());
            assert!(
                session
                    .observe(other)
                    .unwrap()
                    .cards_in(hand)
                    .unwrap()
                    .is_empty()
            );
            let picks = candidates(&mut session);
            assert_eq!(
                session.duel().world().members(hand).unwrap().len(),
                picks.len()
            );
            submit(&mut session, SessionInput::Set(vec![1]));
            settle(&mut session);
            assert_eq!(
                session.duel().world().members(trash).unwrap().last(),
                Some(&picks[1].entity)
            );
            assert!(
                session
                    .observe(other)
                    .unwrap()
                    .cards_in(hand)
                    .unwrap()
                    .is_empty()
            );
        }
        assert_eq!(session.duel().turn.priority().window(), Window::Main(A));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn card_sharp_offers_each_player_gold_then_matches_only_an_opponents_acceptance() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (own, other) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut game = fixture(&pack);
        let source = put(&mut game, "card-sharp", A, SeatZone::Hand);
        let mut session = Session::new(game);
        start(&mut session, source, PriorityActionKind::PlayUnit);
        for (actor, accept) in [(A, own), (B, other)] {
            let request = settle(&mut session);
            assert_eq!(
                (request.actor, request.phase),
                (actor, SessionPhase::Effect)
            );
            submit(&mut session, SessionInput::Option(u16::from(!accept)));
        }
        settle(&mut session);
        let game = session.duel();
        for (actor, count) in [
            (A, usize::from(own) + usize::from(other)),
            (B, usize::from(other)),
        ] {
            let base = game.zones().owned(actor, SeatZone::Base).unwrap();
            let gold: Vec<_> = game
                .world()
                .members(base)
                .unwrap()
                .iter()
                .filter(|&&e| e != source.entity)
                .map(|&e| game.world().entity(e).unwrap())
                .collect();
            assert_eq!(gold.len(), count);
            for token in gold {
                assert_eq!(token.orientation, EXHAUSTED);
                assert_eq!(token.controller, actor);
                let key = game.pack.cards[token.definition.0 as usize]
                    .card_id
                    .to_native();
                assert_eq!(game.pack.strings[key as usize].as_str(), "riftbound:gold");
            }
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn named_tag_is_public_resets_on_replay_and_gear_never_counts_as_a_unit_ability() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = fixture(&pack);
    let list = put(&mut game, "the-list", A, SeatZone::Hand);
    let poro = put(&mut game, "veteran-poro", B, SeatZone::Base);
    let recruit = put(&mut game, "recruit", A, SeatZone::Base);
    let before = power(&game, poro);
    let mut source = list;
    for (name, victim) in [("Poro", poro), ("Recruit", recruit)] {
        let mut session = Session::new(game);
        start(&mut session, source, PriorityActionKind::PlayGear);
        assert_eq!(settle(&mut session).phase, SessionPhase::Effect);
        let options = session.duel().legal_tags();
        assert!(options.contains(&"Demacia") && options.contains(&"Miss Fortune"));
        assert_eq!(
            session.observe(A).unwrap().candidates().unwrap().len(),
            options.len()
        );
        let index = options.iter().position(|&option| option == name).unwrap();
        submit(&mut session, SessionInput::Option(index as u16));
        settle(&mut session);
        let entered = session.duel().world().bind_entity(list.entity).unwrap();
        for viewer in [A, B] {
            let handle = public_projection_tests::handle(session.duel(), viewer, entered);
            assert_eq!(
                session.observe(viewer).unwrap().named_tag(handle),
                Some(name)
            );
        }
        start(&mut session, entered, PriorityActionKind::ActivateGear);
        assert_eq!(candidates(&mut session), [victim]);
        submit(&mut session, SessionInput::Option(0));
        settle(&mut session);
        assert_eq!(metric(session.duel()), 0);
        assert_eq!(power(session.duel(), poro), before - 2);
        game = session.duel().clone();
        game.return_to_owners(
            A,
            &[entered],
            pack_symbol(game.pack, "zone", "hand").unwrap(),
        )
        .unwrap();
        source = game.world().bind_entity(list.entity).unwrap();
        assert!(!game.facts.named_tags.contains_key(&entered));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_007_ezreal_can_be_played_from_the_champion_zone_or_hand() {
    use sha2::{Digest, Sha256};
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let historical = matches!(
        format!("{:x}", Sha256::digest(&bytes[..])).as_str(),
        "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
            | "e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e"
            | "588ca7dbbe3fa487b72980bb571ee3b38947127dbc535befb314b9b9e7518950"
    );
    let mut game = fixture(&pack);
    let champion = zone(&game, SeatZone::Champion);
    let chosen = game.world().members(champion).unwrap()[0];
    let hand = put(&mut game, "ezreal-prodigy", A, SeatZone::Hand);
    assert_eq!(
        game.world().entity(chosen).unwrap().definition,
        game.world().entity(hand.entity).unwrap().definition
    );
    let base = zone(&game, SeatZone::Base);
    let mut session = Session::new(game);
    let request = next(&mut session);
    let view = session.observe(A).unwrap();
    let options = view.candidates().unwrap();
    let play = |entity| {
        options.iter().position(|c| {
            c.kind == PriorityActionKind::PlayUnit as u16
                && c.aux == u16::from(base.0)
                && c.subject
                    .and_then(|h| session.duel().visible_choice_entity(A, h))
                    .is_some_and(|r| r.entity == entity)
        })
    };
    assert!(play(hand.entity).is_some());
    assert_eq!(play(chosen).is_some(), !historical);
    if let Some(index) = play(chosen) {
        session
            .submit(A, request.request, &SessionInput::Option(index as u16))
            .unwrap();
        next(&mut session);
        assert!(
            session
                .duel()
                .world()
                .members(base)
                .unwrap()
                .contains(&chosen)
        );
        assert!(session.duel().world().members(champion).unwrap().is_empty());
    }
}
