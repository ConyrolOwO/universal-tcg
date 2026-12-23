//! Deployment discounts and object payments on the signed candidate.

use super::{batch4_burrow::*, *};
use crate::{
    deployment::{InstructedLocation, InstructedPayment, UnitPlayInstruction},
    resources::RuneDomain,
};
use instructed_units::SELECT_INSTRUCTED_UNIT;

const B: SeatId = SeatId::new(1).unwrap();
const PORO: &str = "riftbound:daring-poro";
const GEAR: &str = "riftbound:mask-of-foresight";

fn try_deploy(session: &mut Session<'_>, card: EntityRef) -> bool {
    let request = next(session);
    assert_eq!(request.actor, A);
    let base = zone(session.duel(), SeatZone::Base);
    let handle = public_projection_tests::handle(session.duel(), A, card);
    let view = session.observe(A).unwrap();
    let Some(index) = view.candidates().unwrap().iter().position(|action| {
        action.kind == PriorityActionKind::PlayUnit as u16
            && action.subject == Some(handle)
            && action.aux == u16::from(base.0)
    }) else {
        return false;
    };
    session
        .submit(A, request.request, &SessionInput::Option(index as u16))
        .unwrap();
    true
}

fn check_entered(session: &mut Session<'_>, card: EntityRef) {
    settle(session);
    let game = session.duel();
    assert_eq!(
        game.world().locate(card.entity).unwrap().zone,
        zone(game, SeatZone::Base)
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn brazen_buccaneer_quotes_the_discard_before_payment_and_never_discards_itself() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (energy, has_donor, pay) in [
        (4, false, false),
        (6, false, false),
        (3, true, false),
        (4, true, true),
        (6, true, false),
        (6, true, true),
    ] {
        let mut game = funded(&pack, energy, 0, 0);
        for card in cards_at(&game, SeatZone::Hand) {
            game.entry.world.retire_entity(card).unwrap();
        }
        let hand = zone(&game, SeatZone::Hand);
        let donor = has_donor.then(|| place(&mut game, GEAR, A, hand));
        let unit = place(&mut game, "riftbound:brazen-buccaneer", A, hand);
        let mut session = Session::new(game);
        let available = energy >= 6 || has_donor && energy >= 4;
        assert_eq!(try_deploy(&mut session, unit), available);
        if !available {
            continue;
        }
        let req = next(&mut session);
        assert!(matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::DeploymentObject { .. })
        ));
        assert!(session.observe(B).unwrap().candidates().is_none());
        assert_eq!(balance(session.duel())[0], energy);
        let view = session.observe(A).unwrap();
        let options = view.candidates().unwrap();
        assert_eq!(
            options.len(),
            usize::from(energy >= 6) + usize::from(has_donor)
        );
        for action in options {
            if let Some(handle) = action.subject {
                assert_eq!(session.duel().visible_choice_entity(A, handle), donor);
                assert_eq!(action.flags, 4);
            } else {
                assert_eq!(action.flags, 6);
            }
        }
        choose(&mut session, |action| action.subject.is_some() == pay);
        assert_eq!(balance(session.duel())[0], energy - if pay { 4 } else { 6 });
        if let Some(donor) = donor {
            let game = session.duel();
            assert_eq!(
                game.world().locate(donor.entity).unwrap().zone,
                if pay {
                    zone(game, SeatZone::Trash)
                } else {
                    hand
                }
            );
        }
        check_entered(&mut session, unit);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn legion_quartermaster_requires_a_friendly_gear_and_returns_it_to_its_owner() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (owner, key) in [
        (None, GEAR),
        (Some(A), GEAR),
        (Some(B), GEAR),
        (Some(A), "riftbound:gold"),
    ] {
        let mut game = funded(&pack, 3, 0, 0);
        let hand = zone(&game, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let enemy_base = game.zones().owned(B, SeatZone::Base).unwrap();
        let unit = place(&mut game, "riftbound:legion-quartermaster", A, hand);
        place(&mut game, PORO, A, base);
        place(&mut game, GEAR, A, hand);
        place(&mut game, GEAR, B, enemy_base);
        let gear = owner.map(|owner| {
            let gear = place(&mut game, key, owner, base);
            game.entry.world.set_controller(gear.entity, A).unwrap();
            gear
        });
        let mut session = Session::new(game);
        assert_eq!(try_deploy(&mut session, unit), gear.is_some());
        let Some(gear) = gear else { continue };
        next(&mut session);
        let view = session.observe(A).unwrap();
        let [action] = view.candidates().unwrap() else {
            panic!("only the controlled gear can pay")
        };
        assert_eq!(
            session
                .duel()
                .visible_choice_entity(A, action.subject.unwrap()),
            Some(gear)
        );
        choose(&mut session, |_| true);
        let game = session.duel();
        assert_eq!(balance(game)[0], 0);
        if key == GEAR {
            assert_eq!(
                game.world().locate(gear.entity).unwrap().zone,
                game.zones().owned(owner.unwrap(), SeatZone::Hand).unwrap()
            );
        } else {
            assert!(game.world().locate(gear.entity).is_none());
        }
        check_entered(&mut session, unit);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn keeper_of_law_discounts_both_resources_once_for_exactly_two_units_on_a_controlled_site() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (owner, counts, discounted) in [
        (A, [1, 1], false),
        (A, [3, 0], false),
        (B, [2, 0], false),
        (A, [0, 2], true),
        (A, [2, 2], true),
    ] {
        let tight = counts == [0, 2];
        let mut game = if tight {
            funded(&pack, 3, 0, 0)
        } else {
            funded(&pack, 5, 1, 0)
        };
        let hand = zone(&game, SeatZone::Hand);
        let unit = place(&mut game, "riftbound:keeper-of-law", A, hand);
        for (index, count) in counts.into_iter().enumerate() {
            let site = game.zones().fields[index];
            for _ in 0..count {
                place(&mut game, PORO, owner, site);
            }
            if count > 0 {
                game.fields[index].controller = Some(owner);
                place(&mut game, GEAR, owner, site);
            }
        }
        game.sync_site_controllers();
        let mut session = Session::new(game);
        assert!(try_deploy(&mut session, unit));
        assert_eq!(
            balance(session.duel()),
            if discounted && !tight {
                [2, 1, 0]
            } else {
                [0, 0, 0]
            }
        );
        check_entered(&mut session, unit);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rhasa_counts_only_friendly_trash_and_preserves_the_power_requirement_at_zero_energy() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (count, power) in [(0, 1), (3, 1), (10, 1), (12, 1), (12, 0)] {
        let mut game = funded(&pack, 10, 0, 0);
        let chaos = game.rules.runes.power(RuneDomain::Chaos);
        game.resources.set(A, chaos, power).unwrap();
        let trash = zone(&game, SeatZone::Trash);
        for i in 0..count {
            place(&mut game, if i % 2 == 0 { PORO } else { GEAR }, A, trash);
        }
        let enemy = game.zones().owned(B, SeatZone::Trash).unwrap();
        place(&mut game, PORO, B, enemy);
        let hand = zone(&game, SeatZone::Hand);
        let unit = place(&mut game, "riftbound:rhasa-the-sunderer", A, hand);
        let mut session = Session::new(game);
        assert_eq!(try_deploy(&mut session, unit), power == 1);
        if power == 0 {
            continue;
        }
        assert_eq!(balance(session.duel())[0], count.min(10));
        assert_eq!(session.duel().resources.amount(A, chaos), Some(0));
        check_entered(&mut session, unit);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn void_drone_costs_three_from_hand_and_one_when_revealed_and_played_from_banish() {
    const DRONE: &str = "riftbound:void-drone";
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for energy in [1, 3] {
        let mut game = funded(&pack, energy, 0, 0);
        let hand = zone(&game, SeatZone::Hand);
        let unit = place(&mut game, DRONE, A, hand);
        let mut session = Session::new(game);
        assert_eq!(try_deploy(&mut session, unit), energy == 3);
        if energy == 3 {
            assert_eq!(balance(session.duel())[0], 0);
            check_entered(&mut session, unit);
        }
    }
    let mut session = reveal(&pack, &[DRONE], 1, 0, 0, false);
    choose(&mut session, |action| action.kind == SELECT_INSTRUCTED_UNIT);
    settle(&mut session);
    // The very same staged card would be unaffordable if the instruction
    // originated in hand. Its present location on the chain is not its origin.
    let mut probe = session.duel().clone();
    let staged = probe.instructed_units.staged_source().unwrap();
    let from_hand = UnitPlayInstruction {
        source: zone(&probe, SeatZone::Hand),
        location: InstructedLocation::Normal,
        payment: InstructedPayment::Printed,
    };
    assert!(
        probe
            .permanent_destinations(A, staged, from_hand, true)
            .unwrap()
            .is_empty()
    );
    destination(&mut session, false);
    assert_eq!(balance(session.duel())[0], 0);
    assert_eq!(cards_at(session.duel(), SeatZone::Base).len(), 1);
    assert!(cards_at(session.duel(), SeatZone::Banish).is_empty());
}
