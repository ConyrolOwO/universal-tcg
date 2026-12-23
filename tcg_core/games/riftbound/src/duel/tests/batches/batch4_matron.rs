//! A free unit still has an ordinary play receipt and optional Accelerate.

use super::batch4_burrow::*;
use super::*;
use crate::{ballots::ACCELERATE, turn::EXHAUSTED};
use instructed_units::{DECLINE_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT};

const MATRON: &str = "riftbound:spectral-matron";
const KENNEN: &str = "riftbound:kennen-storm-of-shuriken";
const PORO: &str = "riftbound:daring-poro";

fn play_matron<'p>(mut duel: Game<'p>) -> Session<'p> {
    let hand = zone(&duel, SeatZone::Hand);
    let base = zone(&duel, SeatZone::Base);
    let card = place(&mut duel, MATRON, A, hand);
    let mut session = Session::new(duel);
    next(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, card);
    choose(&mut session, |a| {
        a.kind == PriorityActionKind::PlayUnit as u16
            && a.subject == Some(handle)
            && a.aux == u16::from(base.0)
    });
    settle(&mut session);
    session
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn matron_filters_printed_cost_declines_or_replays_with_entry_trigger() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for decline in [true, false] {
        let mut duel = funded(&pack, 4, 2, 0);
        let trash = zone(&duel, SeatZone::Trash);
        let enemy = duel
            .zones()
            .owned(SeatId::new(1).unwrap(), SeatZone::Trash)
            .unwrap();
        place(&mut duel, KENNEN, SeatId::new(1).unwrap(), enemy);
        let zero = place(&mut duel, PORO, A, trash);
        let limit = place(&mut duel, KENNEN, A, trash);
        for excluded in [
            "riftbound:navori-scout",
            "riftbound:kraken-hunter",
            MATRON,
            "riftbound:long-sword",
            "riftbound:cull-the-weak",
        ] {
            place(&mut duel, excluded, A, trash);
        }
        let before = cards_at(&duel, SeatZone::Deck).len();
        let mut session = play_matron(duel);
        assert_eq!(balance(session.duel()), [0, 0, 0]);
        let view = session.observe(A).unwrap();
        let options = view.candidates().unwrap();
        assert_eq!(options.len(), 3);
        let eligible: Vec<_> = options
            .iter()
            .filter(|a| a.kind == SELECT_INSTRUCTED_UNIT)
            .map(|a| {
                session
                    .duel()
                    .visible_choice_entity(A, a.subject.unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(eligible, [zero, limit]);
        if decline {
            choose(&mut session, |a| a.kind == DECLINE_INSTRUCTED_UNIT);
            settle(&mut session);
            assert_eq!(cards_at(session.duel(), SeatZone::Base).len(), 1);
            assert_eq!(cards_at(session.duel(), SeatZone::Deck).len(), before);
            assert!(session.duel().is_live(limit));
        } else {
            let wanted = public_projection_tests::handle(session.duel(), A, limit);
            choose(&mut session, |a| a.subject == Some(wanted));
            destination(&mut session, false);
            let duel = session.duel();
            assert_eq!(
                duel.world().locate(limit.entity).unwrap().zone,
                zone(duel, SeatZone::Base)
            );
            assert_eq!(cards_at(duel, SeatZone::Deck).len(), before - 2);
            assert_eq!(balance(duel), [0, 0, 0]);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn free_trash_unit_can_pay_for_printed_or_granted_accelerate() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (key, grant, paid) in [
        (PORO, true, true),
        (PORO, true, false),
        ("riftbound:legion-rearguard", false, true),
    ] {
        let mut duel = funded(&pack, 5, 3, 1);
        let trash = zone(&duel, SeatZone::Trash);
        let base = zone(&duel, SeatZone::Base);
        if grant {
            place(&mut duel, BREACHER, A, base);
        }
        let card = place(&mut duel, key, A, trash);
        let mut session = play_matron(duel);
        choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
        settle(&mut session);
        assert!(
            session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| a.flags & ACCELERATE != 0)
        );
        destination(&mut session, paid);
        let duel = session.duel();
        assert_eq!(duel.world().locate(card.entity).unwrap().zone, base);
        assert_eq!(
            duel.world().entity(card.entity).unwrap().orientation,
            if paid { READY } else { EXHAUSTED }
        );
        assert_eq!(
            balance(duel),
            [
                u32::from(!paid),
                u32::from(!paid || !grant),
                u32::from(!paid || grant)
            ]
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn instructed_swimmer_can_pay_or_decline_the_object_cost_after_accelerate() {
    use crate::{
        deployment::DEPLOYMENT_OBJECT_COST_ACTION, triggers::target_ballot::TriggerActionKind,
    };
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    const SWIMMER: &str = "riftbound:shimmering-swimmer";
    for from_deck in [true, false] {
        for sacrifice in [true, false] {
            let mut session = if from_deck {
                reveal(&pack, &[SWIMMER], 4, 0, 1, true)
            } else {
                let mut duel = funded(&pack, 5, 2, 1);
                let base = zone(&duel, SeatZone::Base);
                let trash = zone(&duel, SeatZone::Trash);
                place(&mut duel, BREACHER, A, base);
                place(&mut duel, SWIMMER, A, trash);
                play_matron(duel)
            };
            let ally = cards_at(session.duel(), SeatZone::Base)[0];
            choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
            destination(&mut session, true);
            assert!(matches!(
                next(&mut session).phase,
                SessionPhase::Priority(PriorityPrompt::DeploymentObject { .. })
            ));
            let target =
                sacrifice.then(|| public_projection_tests::handle(session.duel(), A, ally));
            choose(&mut session, |a| {
                a.kind == DEPLOYMENT_OBJECT_COST_ACTION && a.subject == target
            });
            let request = settle(&mut session);
            let swimmer = *cards_at(session.duel(), SeatZone::Base).last().unwrap();
            assert_eq!(
                session
                    .duel()
                    .world()
                    .resolve_entity(swimmer)
                    .unwrap()
                    .orientation,
                READY
            );
            assert_eq!(balance(session.duel()), [0, 0, 0]);
            if sacrifice {
                assert_eq!(
                    session.duel().world().locate(ally.entity).unwrap().zone,
                    zone(session.duel(), SeatZone::Trash)
                );
                assert!(matches!(
                    request.phase,
                    SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
                ));
                let target = public_projection_tests::handle(session.duel(), A, swimmer);
                choose(&mut session, |a| {
                    a.kind == TriggerActionKind::Target as u16 && a.subject == Some(target)
                });
                settle(&mut session);
            } else {
                assert!(matches!(
                    request.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ));
                assert!(session.duel().is_live(ally));
            }
            let duel = session.duel();
            assert_eq!(
                duel.counter(swimmer, duel.rules.combat.damage_counter()),
                Some(if sacrifice { 2 } else { 0 })
            );
        }
    }
}
