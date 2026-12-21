//! Domainless unit tokens pay the optional fee at their own play boundary.

use super::batch4_burrow::*;
use super::*;
use crate::{ballots::ACCELERATE, resources::RuneDomain, turn::EXHAUSTED};

const B: SeatId = SeatId::new(1).unwrap();

fn play<'p>(mut duel: Game<'p>, card: &str, kind: PriorityActionKind) -> Session<'p> {
    let hand = zone(&duel, SeatZone::Hand);
    let base = zone(&duel, SeatZone::Base);
    let source = place(&mut duel, card, A, hand);
    let mut session = Session::new(duel);
    next(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, source);
    choose(&mut session, |action| {
        action.kind == kind as u16
            && action.subject == Some(handle)
            && (kind == PriorityActionKind::PlaySpell || action.aux == u16::from(base.0))
    });
    session
}

fn place_token(
    session: &mut Session<'_>,
    zones: &[ZoneId],
    available: bool,
    destination: ZoneId,
    pay: bool,
) {
    let request = settle(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ),
        "{request:?}"
    );
    assert_eq!(request.actor, A);
    assert!(session.observe(B).unwrap().token_destination().is_none());
    let view = session.observe(A).unwrap();
    let actions = view.candidates().unwrap();
    let expected = zones.len() * if available { 2 } else { 1 };
    assert_eq!(actions.len(), expected);
    for (index, action) in actions.iter().enumerate() {
        assert_eq!(action.aux, u16::from(zones[index % zones.len()].0));
        assert_eq!(
            action.flags,
            if index < zones.len() { 0 } else { ACCELERATE }
        );
    }
    let before = session.duel().resources.clone();
    assert!(
        session
            .submit(B, request.request, &SessionInput::Option(0))
            .is_err()
    );
    assert_eq!(session.duel().resources, before);
    choose(session, |a| {
        a.aux == u16::from(destination.0) && (a.flags == ACCELERATE) == pay
    });
}

fn finish(session: &mut Session<'_>) {
    let request = settle(session);
    assert!(
        matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ),
        "{request:?}"
    );
    assert_eq!(session.duel().turn().priority().window(), Window::Main(A));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn fixed_token_uses_any_domain_and_only_a_friendly_grant() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (controller, power, pay) in [(A, 1, true), (A, 1, false), (A, 0, false), (B, 1, false)] {
        let mut duel = funded(&pack, 5, 0, 0);
        let base = zone(&duel, SeatZone::Base);
        let source = duel.zones().owned(controller, SeatZone::Base).unwrap();
        place(&mut duel, BREACHER, controller, source);
        let mind = duel.rules.runes.power(RuneDomain::Mind);
        duel.resources.set(A, mind, power).unwrap();
        let mut session = play(duel, "riftbound:royal-guard", PriorityActionKind::PlayUnit);
        if controller == A && power == 1 {
            place_token(&mut session, &[base], true, base, pay);
        }
        finish(&mut session);
        let duel = session.duel();
        let token = *cards_at(duel, SeatZone::Base).last().unwrap();
        assert_eq!(duel.is_token(token), Some(true));
        assert_eq!(
            duel.world().resolve_entity(token).unwrap().orientation,
            if pay { READY } else { EXHAUSTED }
        );
        assert_eq!(balance(duel)[0], u32::from(!pay));
        assert_eq!(duel.resources.amount(A, mind), Some(power - u32::from(pay)));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn each_recruit_rechecks_its_destinations_and_remaining_acceleration_funds() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack, 7, 0, 1);
    let base = zone(&duel, SeatZone::Base);
    let site = duel.zones().fields[0];
    place(&mut duel, BREACHER, A, site);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let mut session = play(
        duel,
        "riftbound:recruit-the-vanguard",
        PriorityActionKind::PlaySpell,
    );
    place_token(&mut session, &[base, site], true, base, false);
    place_token(&mut session, &[base, site], true, site, true);
    for _ in 0..2 {
        place_token(&mut session, &[base, site], false, base, false);
    }
    finish(&mut session);
    let duel = session.duel();
    assert_eq!(balance(duel), [0, 0, 0]);
    let at_base = cards_at(duel, SeatZone::Base);
    assert_eq!(at_base.len(), 3);
    for token in at_base {
        assert_eq!(
            duel.world().resolve_entity(token).unwrap().orientation,
            EXHAUSTED
        );
    }
    let units = duel.zone_members(site).unwrap();
    assert_eq!(units.len(), 2);
    assert_eq!(
        duel.world().resolve_entity(units[1]).unwrap().orientation,
        READY
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn breacher_never_accelerates_gear_tokens() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack, 9, 2, 1);
    let base = zone(&duel, SeatZone::Base);
    place(&mut duel, BREACHER, A, base);
    let mut session = play(duel, "riftbound:trove-golem", PriorityActionKind::PlayUnit);
    finish(&mut session);
    let duel = session.duel();
    assert_eq!(balance(duel), [1, 0, 1]);
    assert_eq!(cards_at(duel, SeatZone::Base).len(), 6);
}
