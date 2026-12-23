//! Public reveals, ordinary payment and the unit's actual play origin.

use super::*;
use crate::{ballots::ACCELERATE, resources::RuneDomain, turn::EXHAUSTED};
use instructed_units::{
    DECLINE_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT_DESTINATION,
};

pub(super) const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-05-reksai.json"
);
pub(super) const BREACHER: &str = "riftbound:rek-sai-breacher";
const TITAN: &str = "riftbound:undertitan";
const PORO: &str = "riftbound:daring-poro";
pub(super) type Game<'p> = Duel<'p, Xoshiro256PlusPlus>;
pub(super) type Session<'p> = RiftboundSession<'p, Xoshiro256PlusPlus>;

pub(super) fn zone(duel: &Game<'_>, kind: SeatZone) -> ZoneId {
    duel.zones().owned(A, kind).unwrap()
}

pub(super) fn next(session: &mut Session<'_>) -> SessionRequest {
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("expected a live match")
    };
    request
}

pub(super) fn choose(session: &mut Session<'_>, test: impl Fn(&CandidateAction) -> bool) {
    let request = next(session);
    let view = session.observe(request.actor).unwrap();
    let options = view.candidates().unwrap();
    let i = options
        .iter()
        .position(test)
        .unwrap_or_else(|| panic!("missing option at {request:?}, candidates {options:?}"));
    session
        .submit(
            request.actor,
            request.request,
            &SessionInput::Option(i as u16),
        )
        .unwrap();
}

pub(super) fn settle(session: &mut Session<'_>) -> SessionRequest {
    for _ in 0..20 {
        let request = next(session);
        match request.phase {
            SessionPhase::TriggerOrder => choose(session, |_| true),
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
                if matches!(
                    session.duel().turn.priority().window(),
                    Window::SpellPriority(_) | Window::ShowdownFocus(_)
                ) =>
            {
                choose(session, |a| a.kind == PriorityActionKind::Pass as u16)
            }
            _ => return request,
        }
    }
    panic!("chain did not settle")
}

pub(super) fn funded<'p>(pack: &PackView<'p>, energy: u32, order: u32, fury: u32) -> Game<'p> {
    let mut duel = setup_duel(
        pack,
        &DECK.replace("riftbound:the-candlelit-sanctum", "riftbound:seat-of-power"),
    );
    let rune_deck = zone(&duel, SeatZone::RuneDeck);
    for rune in duel
        .world()
        .members(zone(&duel, SeatZone::Runes))
        .unwrap()
        .to_vec()
    {
        let slot = duel.world().members(rune_deck).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                rune,
                Location {
                    zone: rune_deck,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    for (resource, amount) in [
        (duel.rules.runes.energy(), energy),
        (duel.rules.runes.power(RuneDomain::Order), order),
        (duel.rules.runes.power(RuneDomain::Fury), fury),
    ] {
        duel.resources.set(A, resource, amount).unwrap();
    }
    duel
}

pub(super) fn cards_at(duel: &Game<'_>, kind: SeatZone) -> Vec<EntityRef> {
    duel.zone_members(zone(duel, kind)).unwrap()
}

pub(super) fn balance(duel: &Game<'_>) -> [u32; 3] {
    let runes = &duel.rules.runes;
    [
        runes.energy(),
        runes.power(RuneDomain::Order),
        runes.power(RuneDomain::Fury),
    ]
    .map(|id| duel.resources.amount(A, id).unwrap())
}

pub(super) fn reveal<'p>(
    pack: &PackView<'p>,
    cards: &[&str],
    energy: u32,
    order: u32,
    fury: u32,
    breacher: bool,
) -> Session<'p> {
    let mut duel = funded(pack, energy, order, fury);
    for card in cards_at(&duel, SeatZone::Deck) {
        duel.entry.world.retire_entity(card).unwrap();
    }
    let deck = zone(&duel, SeatZone::Deck);
    for key in cards {
        place(&mut duel, key, A, deck);
    }
    let base = zone(&duel, SeatZone::Base);
    if breacher {
        place(&mut duel, BREACHER, A, base);
    }
    let enemy = duel.zones().owned(B, SeatZone::Base).unwrap();
    place(&mut duel, PORO, B, enemy);
    let site = duel.zones().fields[0];
    place(&mut duel, PORO, A, site);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let score = BattlefieldScore {
        actor: A,
        site,
        kind: UnitScoringKind::Conquer,
    };
    let policy = session::score_policy(&duel);
    assert!(matches!(
        duel.score(score, policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    assert_eq!(duel.pending_triggers().len(), 1);
    let mut session = Session::new(duel);
    settle(&mut session);
    choose(&mut session, |a| a.kind == trigger_fee::PAY_TRIGGER_FEE);
    settle(&mut session);
    let legend = cards_at(session.duel(), SeatZone::Legend)[0];
    assert_eq!(
        session
            .duel()
            .world()
            .resolve_entity(legend)
            .unwrap()
            .orientation,
        EXHAUSTED
    );
    session
}

pub(super) fn destination(session: &mut Session<'_>, accelerated: bool) {
    settle(session);
    let base = zone(session.duel(), SeatZone::Base);
    choose(session, |a| {
        a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION
            && a.aux == u16::from(base.0)
            && (a.flags & ACCELERATE != 0) == accelerated
    });
    settle(session);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn both_reveals_add_before_quoting_and_only_other_units_gain_might() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut session = reveal(&pack, &[TITAN, TITAN, PORO], 2, 1, 0, false);
    let duel = session.duel();
    assert_eq!(balance(duel), [6, 1, 0]);
    let top = cards_at(duel, SeatZone::Deck);
    let ally = duel.zone_members(duel.zones().fields[0]).unwrap()[0];
    let enemy = duel
        .zone_members(duel.zones().owned(B, SeatZone::Base).unwrap())
        .unwrap()[0];
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let before = duel.derived_stat(ally, might).unwrap();
    assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 3);
    for &card in &top[..2] {
        public_projection_tests::handle(duel, B, card);
    }
    choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
    destination(&mut session, false);
    let duel = session.duel();
    assert_eq!(balance(duel), [0, 0, 0]);
    let deck = cards_at(duel, SeatZone::Deck);
    assert_eq!(
        deck.iter().map(|o| o.entity).collect::<Vec<_>>(),
        [top[2].entity, top[1].entity]
    );
    let titan = cards_at(duel, SeatZone::Base)[0];
    assert_eq!(titan.entity, top[0].entity);
    assert_eq!(duel.derived_stat(titan, might), Some(5));
    assert_eq!(duel.derived_stat(ally, might), Some(before + 2));
    assert_eq!(duel.derived_stat(enemy, might), Some(before));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn revealed_unit_uses_order_for_accelerate_from_banish() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (breacher, order, accelerate) in [(false, 2, false), (true, 1, false), (true, 2, true)] {
        let mut session = reveal(&pack, &[TITAN], 5, order, 1, breacher);
        assert_eq!(balance(session.duel()), [7, order, 1]);
        choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
        settle(&mut session);
        assert_eq!(
            session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| a.flags & ACCELERATE != 0),
            accelerate
        );
        destination(&mut session, accelerate);
        let duel = session.duel();
        let titan = *cards_at(duel, SeatZone::Base).last().unwrap();
        assert_eq!(
            duel.world().resolve_entity(titan).unwrap().orientation,
            if accelerate { READY } else { EXHAUSTED }
        );
        assert_eq!(
            balance(duel),
            [u32::from(!accelerate), order - 1 - u32::from(accelerate), 1]
        );
        assert!(cards_at(duel, SeatZone::Deck).is_empty());
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn no_cards_unaffordable_and_declined_reveal_recycle_every_unplayed_card() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (top, energy, decline) in [
        (&[][..], 0, false),
        (&[TITAN][..], 0, false),
        (&[TITAN, TITAN][..], 0, false),
        (&[PORO, TITAN][..], 4, true),
    ] {
        let mut session = reveal(&pack, top, energy, 1, 0, false);
        if decline {
            choose(&mut session, |a| a.kind == DECLINE_INSTRUCTED_UNIT);
            settle(&mut session);
        }
        let duel = session.duel();
        assert!(duel.turn.priority().chain().is_empty());
        assert_eq!(cards_at(duel, SeatZone::Deck).len(), top.len());
        assert!(cards_at(duel, SeatZone::Base).is_empty());
        assert!(cards_at(duel, SeatZone::Banish).is_empty());
        assert_eq!(
            balance(duel),
            [
                energy + 2 * top.iter().filter(|&&key| key == TITAN).count() as u32,
                1,
                0
            ]
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn breacher_printed_accelerate_and_assault_are_independent_of_the_grant() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for paid in [true, false] {
        let duel = funded(&pack, 4, 0, 1);
        let card = cards_at(&duel, SeatZone::Champion)[0];
        let mut session = Session::new(duel);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, card);
        choose(&mut session, |a| {
            a.subject == Some(handle)
                && a.kind == PriorityActionKind::PlayUnit as u16
                && (a.flags & ACCELERATE != 0) == paid
        });
        settle(&mut session);
        let duel = session.duel();
        let unit = cards_at(duel, SeatZone::Base)[0];
        assert_eq!(unit.entity, card.entity);
        assert_eq!(
            duel.world().resolve_entity(unit).unwrap().orientation,
            if paid { READY } else { EXHAUSTED }
        );
        assert_eq!(balance(duel), [u32::from(!paid), 0, u32::from(!paid)]);
        assert_eq!(duel.view().combat_might(unit, A), Some(4));
        assert_eq!(duel.view().combat_might(unit, B), Some(3));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn breacher_grants_only_from_its_controller_board_and_never_for_a_hand_play() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (owner, location, grants) in [
        (A, SeatZone::Base, true),
        (B, SeatZone::Base, false),
        (A, SeatZone::Trash, false),
    ] {
        let mut duel = funded(&pack, 6, 2, 1);
        let site = duel.zones().owned(owner, location).unwrap();
        place(&mut duel, BREACHER, owner, site);
        let hand = zone(&duel, SeatZone::Hand);
        let champion = zone(&duel, SeatZone::Champion);
        let normal = place(&mut duel, PORO, A, hand);
        let chosen = place(&mut duel, "riftbound:karthus-eternal", A, champion);
        let mut session = Session::new(duel);
        next(&mut session);
        for (card, expected) in [(normal, false), (chosen, grants)] {
            let handle = public_projection_tests::handle(session.duel(), A, card);
            let view = session.observe(A).unwrap();
            let options = view
                .candidates()
                .unwrap()
                .iter()
                .filter(|a| {
                    a.kind == PriorityActionKind::PlayUnit as u16 && a.subject == Some(handle)
                })
                .collect::<Vec<_>>();
            assert!(options.iter().any(|a| a.flags & ACCELERATE == 0));
            assert_eq!(options.iter().any(|a| a.flags & ACCELERATE != 0), expected);
        }
    }
}
