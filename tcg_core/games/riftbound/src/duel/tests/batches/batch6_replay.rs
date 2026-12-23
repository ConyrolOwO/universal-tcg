//! Banish and replay test both controllers and the physical card's new identity.

use super::batch4_burrow::{A, Session, next, zone};
use super::batch6_units::{B, act, choose, fund, funded, select, settle};
use super::*;
use crate::{resources::RuneDomain, turn::EXHAUSTED};
use instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION;

const EKKO: &str = "riftbound:ekko-revolutionary";
const ZED: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/qingdao-sp-a-08-zed.json"
);

fn destination(session: &mut Session<'_>) {
    let base = zone(session.duel(), SeatZone::Base);
    choose(session, |a| {
        a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION && a.aux == u16::from(base.0)
    });
    settle(session);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ekko_replays_ready_at_ability_controllers_base_and_only_empowers_his_owner() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for owner in [A, B] {
        let mut duel = setup_duel(&pack, ZED);
        fund(&mut duel);
        let base = zone(&duel, SeatZone::Base);
        let hand = zone(&duel, SeatZone::Hand);
        let legend = duel.zone_members(zone(&duel, SeatZone::Legend)).unwrap()[0];
        let discard = place(&mut duel, "riftbound:daring-poro", A, hand);
        let site = duel.zones().fields[0];
        let ekko = place(&mut duel, EKKO, owner, if owner == A { hand } else { site });
        if owner == B {
            duel.fields[0].controller = Some(B);
            duel.sync_site_controllers();
        }
        let borrow = place(&mut duel, "riftbound:hostile-takeover", A, hand);
        let mut session = Session::new(duel);
        if owner == A {
            act(&mut session, ekko, PriorityActionKind::PlayUnit, Some(base));
        } else {
            act(&mut session, borrow, PriorityActionKind::PlaySpell, None);
            select(&mut session, ekko);
        }
        settle(&mut session);
        let mut game = session.duel().clone();
        let current = game.world().bind_entity(ekko.entity).unwrap();
        assert_eq!(game.controller(current), Some(A));
        assert_eq!(
            game.world().resolve_entity(current).unwrap().orientation,
            READY
        );
        let damage = game.rules.combat.damage_counter();
        game.facts.set_counter(current, damage, 2);
        game.entry
            .world
            .set_orientation(current.entity, EXHAUSTED)
            .unwrap();
        let energy = game.rules.runes.energy();
        let fury = game.rules.runes.power(RuneDomain::Fury);
        let before = [energy, fury].map(|r| game.resources.amount(A, r).unwrap());
        let mut session = Session::new(game);
        act(
            &mut session,
            current,
            PriorityActionKind::ActivateGear,
            None,
        );
        assert!(session.observe(B).unwrap().candidates().is_none());
        select(&mut session, discard);
        assert_eq!(
            session.duel().world().locate(discard.entity).unwrap().zone,
            zone(session.duel(), SeatZone::Trash)
        );
        settle(&mut session);
        assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 1);
        destination(&mut session);
        let game = session.duel();
        let replay = game.world().bind_entity(ekko.entity).unwrap();
        let state = game.world().resolve_entity(replay).unwrap();
        assert_ne!(replay, current);
        assert_eq!(game.entity_zone(replay), Some(base));
        assert_eq!(
            (state.owner, state.controller, state.orientation),
            (owner, A, READY)
        );
        assert_eq!(game.counter(replay, damage), Some(0));
        assert_eq!(
            game.counter(legend, game.rules.showdown_members.empowered_counter()),
            Some(i32::from(owner == A))
        );
        assert_eq!(
            [energy, fury].map(|r| game.resources.amount(A, r).unwrap()),
            before.map(|n| n - 1)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ekko_needs_a_discard_and_has_assault_when_attacking() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let hand = zone(&game, SeatZone::Hand);
    for card in game.zone_members(hand).unwrap() {
        game.entry.world.retire_entity(card).unwrap();
    }
    let site = game.zones().fields[0];
    let source = place(&mut game, EKKO, A, site);
    place(&mut game, "riftbound:recruit", B, site);
    game.open_showdown_members(
        ShowdownStart {
            attacker: A,
            previous_controller: Some(B),
            battlefield: site,
            combat: true,
        },
        false,
    )
    .unwrap();
    let mut session = Session::new(game);
    assert_eq!(next(&mut session).actor, A);
    assert_eq!(session.duel().combat_roster().unwrap()[0].might, 5);
    let handle = public_projection_tests::handle(session.duel(), A, source);
    assert!(
        !session
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|option| option.subject == Some(handle)
                && option.kind == PriorityActionKind::ActivateGear as u16)
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn dockside_links_only_its_site_and_only_friendly_hold_replays_a_real_unit() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (token, holder, destroy) in [
        (false, A, false),
        (true, A, false),
        (false, B, false),
        (false, A, true),
    ] {
        let mut duel = funded(&pack);
        let site = duel.zones().fields[0];
        let base = zone(&duel, SeatZone::Base);
        let hand = zone(&duel, SeatZone::Hand);
        let gear = place(&mut duel, "riftbound:dockside-lock-up", A, hand);
        let victim = place(
            &mut duel,
            if token {
                "riftbound:recruit"
            } else {
                "riftbound:daring-poro"
            },
            B,
            site,
        );
        let remote = place(&mut duel, "riftbound:daring-poro", A, base);
        duel.fields[0].controller = Some(B);
        duel.sync_site_controllers();
        let mut session = Session::new(duel);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, gear);
        assert!(
            !session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| a.kind == PriorityActionKind::PlayGear as u16
                    && a.subject == Some(handle)
                    && a.aux == u16::from(base.0))
        );
        act(&mut session, gear, PriorityActionKind::PlayGear, Some(site));
        settle(&mut session);
        assert_eq!(session.observe(A).unwrap().candidates().unwrap().len(), 1);
        select(&mut session, victim);
        settle(&mut session);
        let mut game = session.duel().clone();
        let source = game.world().bind_entity(gear.entity).unwrap();
        assert_eq!(game.entity_zone(source), Some(site));
        assert!(game.is_live(remote));
        let banish = game.zones().owned(B, SeatZone::Banish).unwrap();
        if token {
            assert!(game.world().bind_entity(victim.entity).is_none());
        } else {
            assert_eq!(game.world().locate(victim.entity).unwrap().zone, banish);
        }
        if destroy {
            let owner = Origin {
                actor: B,
                source: remote,
                chain_item: None,
            };
            game.resolve_board_intent(
                owner,
                &VmIntent::Destroy {
                    cards: vec![source],
                },
            )
            .unwrap();
            assert!(game.pending_triggers().is_empty());
            assert_eq!(game.world().locate(victim.entity).unwrap().zone, banish);
        }
        place(&mut game, "riftbound:daring-poro", holder, site);
        game.invalidate_priority_ballot();
        game.fields[0].controller = Some(holder);
        game.sync_site_controllers();
        let mut session = Session::new(game);
        choose(&mut session, |opt| {
            opt.kind == PriorityActionKind::EndTurn as u16
        });
        settle(&mut session);
        if holder == A {
            choose(&mut session, |opt| {
                opt.kind == PriorityActionKind::EndTurn as u16
            });
            settle(&mut session);
        }
        let trash = zone(session.duel(), SeatZone::Trash);
        assert_eq!(
            session.duel().world().locate(gear.entity).unwrap().zone,
            trash
        );
        if holder == A && !token && !destroy {
            destination(&mut session);
            let game = session.duel();
            let replay = game.world().bind_entity(victim.entity).unwrap();
            let state = game.world().resolve_entity(replay).unwrap();
            assert_eq!(
                (game.entity_zone(replay), state.controller, state.owner),
                (Some(base), A, B)
            );
            assert_eq!(game.resources.amount(A, game.rules.runes.energy()), Some(0));
        } else if !token {
            assert_eq!(
                session.duel().world().locate(victim.entity).unwrap().zone,
                banish
            );
        } else {
            // The new holder can reuse the retired token's numeric slot.
            let world = session.duel().world();
            assert!(
                !world
                    .bind_entity(victim.entity)
                    .is_some_and(|active| world.same_object(active, victim))
            );
            assert!(matches!(
                next(&mut session).phase,
                SessionPhase::Priority(_)
            ));
        }
    }
}
