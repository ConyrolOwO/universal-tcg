//! The declared opponent discards a card chosen from a single public snapshot.

use super::*;
use crate::{
    resources::RuneDomain,
    triggers::opponent_ballot::{CHOOSE_OPPONENT, OpponentResponse},
};
use tcg_ir::vm::Audience;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/guangzhou-1212-01-vex.json"
);
const POLICY: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;
type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn session_selects_a_revealed_opposing_card_then_retains_the_remaining_faces() {
    use super::batch4_burrow::{choose, next, settle};
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&pack, DECK);
    let zones = game.zones();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let source = place(
        &mut game,
        "riftbound:mindsplitter",
        A,
        zones.owned(A, SeatZone::Hand).unwrap(),
    );
    game.resources.set(A, game.rules.runes.energy(), 7).unwrap();
    game.resources
        .set(A, game.rules.runes.power(RuneDomain::Chaos), 2)
        .unwrap();
    let mut session = RiftboundSession::new(game);
    next(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, source);
    choose(&mut session, |c| {
        c.kind == PriorityActionKind::PlayUnit as u16 && c.subject == Some(handle)
    });
    settle(&mut session);
    assert!(visible(session.duel(), A, hand).is_empty());
    choose(&mut session, |c| c.kind == CHOOSE_OPPONENT);
    assert_eq!(settle(&mut session).actor, A);
    let mut known = visible(session.duel(), A, hand);
    assert_eq!(known, visible(session.duel(), B, hand));
    let target = known.remove(0);
    let handle = public_projection_tests::handle(session.duel(), A, target);
    choose(&mut session, |c| c.subject == Some(handle));
    settle(&mut session);
    assert_eq!(visible(session.duel(), A, hand), known);
    assert_eq!(
        session.duel().world().locate(target.entity).unwrap().zone,
        zones.owned(B, SeatZone::Trash).unwrap()
    );
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn play(game: &mut Game<'_>) -> (ChainId, EntityRef) {
    let zones = game.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let source = place(game, "riftbound:mindsplitter", A, hand);
    game.resources.set(A, game.rules.runes.energy(), 7).unwrap();
    game.resources
        .set(A, game.rules.runes.power(RuneDomain::Chaos), 2)
        .unwrap();
    game.deploy(DeploymentChoice {
        actor: A,
        source,
        destination: zones.owned(A, SeatZone::Base).unwrap(),
        accelerate: false,
    })
    .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(unit),
        ..
    } = game.begin_chain_resolution(POLICY).unwrap()
    else {
        panic!("expected a deployed unit");
    };
    game.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerOpponent { request, actor: A } =
        game.open_priority(routes, &[]).unwrap()
    else {
        panic!("the controller must declare the opposing seat");
    };
    let view = game.observe(A).unwrap();
    let [other] = view.candidates().unwrap() else {
        panic!("only B may be declared");
    };
    assert_eq!(
        (other.kind, other.aux),
        (CHOOSE_OPPONENT, u16::from(B.index()))
    );
    let response = OpponentResponse { request, option: 0 };
    assert!(game.submit_opponent_trigger(B, response).is_err());
    let id = game.submit_opponent_trigger(A, response).unwrap();
    for viewer in [A, B] {
        let view = game.observe(viewer).unwrap();
        assert_eq!(view.declared_chain_players(), [(id, B)]);
        assert!(view.information_events().next().is_none());
    }
    assert!(
        game.observe(A)
            .unwrap()
            .cards_in(zones.owned(B, SeatZone::Hand).unwrap())
            .unwrap()
            .is_empty()
    );
    assert_eq!(submit_pass(game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(game, B), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(POLICY).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    (id, unit.object)
}

fn visible(game: &Game<'_>, viewer: SeatId, zone: ZoneId) -> Vec<EntityRef> {
    let view = game.observe(viewer).unwrap();
    let mut cards: Vec<_> = view
        .cards_in(zone)
        .unwrap()
        .iter()
        .map(|card| game.visible_choice_entity(viewer, card.handle).unwrap())
        .collect();
    cards.sort_unstable_by_key(|card| card.entity);
    cards
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mindsplitter_selects_one_copy_and_remembers_only_revealed_survivors() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&pack, DECK);
    let zones = game.zones();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let trash = zones.owned(B, SeatZone::Trash).unwrap();
    let selected = place(&mut game, "riftbound:discipline", B, hand);
    let kept = place(&mut game, "riftbound:discipline", B, hand);
    let (id, _) = play(&mut game);
    let mut members = visible(&game, B, hand);
    let mut definitions: Vec<_> = members
        .iter()
        .map(|&card| game.card_definition(card).unwrap())
        .collect();
    definitions.sort_unstable_by_key(|def| def.0);
    assert!(matches!(
        game.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let PriorityPrompt::RevealedHand { request, actor: A } =
        game.open_priority(routes, &[]).unwrap()
    else {
        panic!("only the controller chooses the discarded card");
    };
    for viewer in [A, B] {
        assert_eq!(visible(&game, viewer, hand), members);
        let view = game.observe(viewer).unwrap();
        assert!(matches!(view.information_events().next(),
            Some(InformationEvent::HandRevealed(event)) if event.item == id && event.player == B && event.cards == definitions));
    }
    assert!(game.observe(B).unwrap().candidates().is_none());
    assert!(visible(&game, B, zones.owned(A, SeatZone::Hand).unwrap()).is_empty());
    let view = game.observe(A).unwrap();
    let choices = view.candidates().unwrap();
    assert_eq!(choices.len(), members.len());
    let option = choices
        .iter()
        .position(|choice| {
            choice
                .subject
                .and_then(|handle| game.visible_choice_entity(A, handle))
                == Some(selected)
        })
        .unwrap() as u16;
    let response = hand_spell::RevealedHandResponse { request, option };
    assert!(game.submit_revealed_hand(B, response).is_err());
    let mut progress = game.submit_revealed_hand(A, response).unwrap();
    assert!(game.submit_revealed_hand(A, response).is_err());
    if progress == ChainProgress::Effect(Progress::Running) {
        progress = game.advance_effect(64).unwrap();
    }
    assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
    assert_eq!(game.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(game.world().members(trash).unwrap(), &[selected.entity]);
    members.retain(|&card| card != selected);
    assert!(members.contains(&kept));
    for viewer in [A, B] {
        assert_eq!(visible(&game, viewer, hand), members);
        assert!(
            matches!(game.observe(viewer).unwrap().information_events().last(),
            Some(InformationEvent::HandRevealEnded(event)) if event.item == id && event.player == B)
        );
    }

    game.take_cards(B, DeckAction::Draw, 1).unwrap();
    game.rebuild_observers(None).unwrap();
    assert_eq!(visible(&game, A, hand), members);
    assert_eq!(visible(&game, B, hand).len(), members.len() + 1);
    game.discard_hand_cards(B, &[kept], trash).unwrap();
    let departed = game.world().bind_entity(kept.entity).unwrap();
    game.return_to_owners(
        B,
        &[departed],
        pack_symbol(pack.body, "zone", "hand").unwrap(),
    )
    .unwrap();
    game.rebuild_observers(None).unwrap();
    members.retain(|&card| card != kept);
    assert_eq!(visible(&game, A, hand), members);
    assert_eq!(visible(&game, B, hand).len(), members.len() + 2);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mindsplitter_empty_hand_reveals_and_closes_without_a_selection() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&pack, DECK);
    let zones = game.zones();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let trash = zones.owned(B, SeatZone::Trash).unwrap();
    let cards = visible(&game, B, hand);
    game.discard_hand_cards(B, &cards, trash).unwrap();
    let (id, _) = play(&mut game);
    assert_eq!(
        game.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(game.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(game.world().members(trash).unwrap().len(), cards.len());
    for viewer in [A, B] {
        let view = game.observe(viewer).unwrap();
        assert!(view.revealed_hand_request().is_none());
        assert!(
            matches!(view.information_events().collect::<Vec<_>>().as_slice(),
            [InformationEvent::HandRevealed(shown), InformationEvent::HandRevealEnded(closed)]
            if shown.cards.is_empty() && shown.item == id && closed.item == id)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn opponent_discard_rejects_private_or_stale_reveals_and_later_draws() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup_duel(&pack, DECK);
    let zones = game.zones();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let trash = zones.owned(B, SeatZone::Trash).unwrap();
    let (id, source) = play(&mut game);
    let origin = Origin {
        source,
        actor: A,
        chain_item: Some(id.get()),
    };
    let chosen = visible(&game, B, hand)[0];
    assert!(game.discard_for_effect(origin, &[chosen], trash).is_err());
    let mut private = game.clone();
    private
        .apply_information(
            origin,
            &VmIntent::RevealZoneForResolution {
                zone: hand,
                audience: Audience::Players(vec![A]),
            },
        )
        .unwrap();
    assert!(
        private
            .discard_for_effect(origin, &[chosen], trash)
            .is_err()
    );
    assert!(matches!(
        game.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    assert!(
        game.discard_for_effect(
            Origin {
                chain_item: None,
                ..origin
            },
            &[chosen],
            trash
        )
        .is_err()
    );
    let later = place(&mut game, "riftbound:discipline", B, hand);
    game.rebuild_observers(None).unwrap();
    assert!(!visible(&game, A, hand).contains(&later));
    assert!(game.discard_for_effect(origin, &[later], trash).is_err());
    assert!(game.world().members(trash).unwrap().is_empty());
}
