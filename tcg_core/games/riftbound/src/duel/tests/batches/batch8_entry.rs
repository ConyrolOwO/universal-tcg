//! Deployment permissions and entry restrictions at the session boundary.
use super::batch4_burrow::{A, Game, Session, next, zone};
use super::batch5b_ezreal::put;
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, fund, funded, settle};
use super::*;
use crate::turn::EXHAUSTED;
use tcg_ir::vm::VmHost;

pub(super) fn pose(game: &Game<'_>, source: EntityRef) -> u8 {
    game.world().entity(source.entity).unwrap().orientation
}

pub(super) fn deploy(session: &mut Session<'_>, source: EntityRef) -> EntityRef {
    let base = zone(session.duel(), SeatZone::Base);
    act(session, source, PriorityActionKind::PlayUnit, Some(base));
    settle(session);
    let unit = session.duel().world().bind_entity(source.entity).unwrap();
    assert_eq!(session.duel().entity_zone(unit), Some(base));
    unit
}

pub(super) fn destinations(session: &mut Session<'_>, card: EntityRef) -> Vec<ZoneId> {
    let actor = next(session).actor;
    let handle = public_projection_tests::handle(session.duel(), actor, card);
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|action| {
            action.kind == PriorityActionKind::PlayUnit as u16 && action.subject == Some(handle)
        })
        .map(|action| ZoneId(action.aux as u8))
        .collect()
}

fn assert_ready(game: Game<'_>, source: EntityRef, ready: bool, slug: &str) {
    let mut session = Session::new(game);
    let unit = deploy(&mut session, source);
    assert_eq!(
        pose(session.duel(), unit),
        if ready { READY } else { EXHAUSTED },
        "{slug} {ready}"
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ready_entry_reads_live_zone_counts_names_and_victory_distance() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for slug in [
        "direwing",
        "disposal-expert",
        "shadow-assassin",
        "xin-zhao-vigilant",
        "corrupted-dragon",
        "leona-zealot",
    ] {
        for ready in [false, true] {
            let mut game = funded(&pack);
            let source = put(&mut game, slug, A, SeatZone::Hand);
            let seat = if ready { A } else { B };
            match slug {
                "direwing" => {
                    put(&mut game, "ocean-drake", seat, SeatZone::Base);
                }
                "disposal-expert" => {
                    put(
                        &mut game,
                        "veteran-poro",
                        if ready { B } else { A },
                        SeatZone::Base,
                    );
                }
                "shadow-assassin" => {
                    put(&mut game, slug, seat, SeatZone::Trash);
                }
                "xin-zhao-vigilant" => {
                    put(&mut game, "veteran-poro", A, SeatZone::Base);
                    put(&mut game, "veteran-poro", seat, SeatZone::Base);
                }
                _ => {
                    let own = slug == "corrupted-dragon";
                    let player = if own { A } else { B };
                    let count = if own == ready { 4 } else { 5 };
                    game.emit(
                        Origin {
                            source,
                            actor: A,
                            chain_item: None,
                        },
                        VmIntent::AwardPoints { player, count },
                    )
                    .unwrap();
                }
            }
            assert_ready(game, source, ready, slug);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn death_entry_distinguishes_gear_controller_and_beginning_phase() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, owner, gear, beginning, ready) in [
        ("towering-pairofant", B, false, false, true),
        ("towering-pairofant", A, true, false, false),
        ("shadow-watcher", A, false, true, true),
        ("shadow-watcher", A, false, false, false),
        ("shadow-watcher", B, false, true, false),
        ("shadow-watcher", A, true, true, false),
    ] {
        let mut game = funded(&pack);
        if beginning {
            advance_turn(&mut game, A);
            game.begin_ending(B).unwrap();
            game.finish_ending().unwrap();
            game.awaken(false).unwrap();
        }
        let source = put(&mut game, slug, A, SeatZone::Hand);
        let victim = put(
            &mut game,
            if gear { "cloth-armor" } else { "veteran-poro" },
            owner,
            SeatZone::Base,
        );
        game.emit(
            Origin {
                source,
                actor: A,
                chain_item: None,
            },
            VmIntent::Destroy {
                cards: vec![victim],
            },
        )
        .unwrap();
        assert!(!game.is_live(victim));
        if beginning {
            game.finish_beginning().unwrap();
            game.channel(game.turn.base_channel_limit(), 0).unwrap();
            game.draw_for_turn().unwrap();
            game.finish_draw().unwrap();
            fund(&mut game);
        }
        assert_ready(game, source, ready, slug);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn firebrand_readies_enemy_units_only_and_blocks_both_players_awaken() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let enemy = put(&mut game, "veteran-poro", B, SeatZone::Base);
    let gear = put(&mut game, "cloth-armor", B, SeatZone::Base);
    let ally = put(&mut game, "veteran-poro", A, SeatZone::Base);
    for card in [enemy, gear, ally] {
        game.entry
            .world
            .set_orientation(card.entity, EXHAUSTED)
            .unwrap();
    }
    let source = put(&mut game, "firebrand-raider", A, SeatZone::Hand);
    let next_unit = put(&mut game, "veteran-poro", A, SeatZone::Hand);
    let mut session = Session::new(game);
    let raider = deploy(&mut session, source);
    assert_eq!(
        [raider, enemy, gear, ally].map(|card| pose(session.duel(), card)),
        [READY, READY, EXHAUSTED, EXHAUSTED]
    );
    deploy(&mut session, next_unit);
    assert_eq!(pose(session.duel(), next_unit), READY);
    let mut game = session.duel().clone();
    game.invalidate_priority_ballot();
    game.entry
        .world
        .set_orientation(enemy.entity, EXHAUSTED)
        .unwrap();
    advance_turn(&mut game, A);
    assert_eq!(pose(&game, enemy), EXHAUSTED);
    assert_eq!(pose(&game, gear), READY);
    advance_turn(&mut game, B);
    assert_eq!(pose(&game, ally), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn confront_draws_once_and_sun_disc_consumes_only_the_next_unit_after_legion() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, played, poses) in [
        ("confront", false, [READY, READY]),
        ("sun-disc", false, [EXHAUSTED, EXHAUSTED]),
        ("sun-disc", true, [READY, EXHAUSTED]),
    ] {
        let mut game = funded(&pack);
        let spell = slug == "confront";
        let source = put(
            &mut game,
            slug,
            A,
            if spell {
                SeatZone::Hand
            } else {
                SeatZone::Base
            },
        );
        let [first, second, third] =
            [(); 3].map(|_| put(&mut game, "veteran-poro", A, SeatZone::Hand));
        let mut session = Session::new(game);
        if played {
            deploy(&mut session, first);
        }
        let hand = zone(session.duel(), SeatZone::Hand);
        let count = session.duel().world().members(hand).unwrap().len();
        act(
            &mut session,
            source,
            if spell {
                PriorityActionKind::PlaySpell
            } else {
                PriorityActionKind::ActivateGear
            },
            None,
        );
        settle(&mut session);
        assert_eq!(session.duel().world().members(hand).unwrap().len(), count);
        if !spell {
            assert_eq!(pose(session.duel(), source), EXHAUSTED);
        }
        for (unit, expected) in [second, third].into_iter().zip(poses) {
            deploy(&mut session, unit);
            assert_eq!(pose(session.duel(), unit), expected, "{slug} {played}");
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn disc_grant_stays_with_the_first_announcement_across_ambush() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let base = zone(&game, SeatZone::Base);
    let site = game.zones().fields[0];
    place(&mut game, "riftbound:veteran-poro", A, site);
    let disc = put(&mut game, "sun-disc", A, SeatZone::Base);
    let prior = put(&mut game, "veteran-poro", A, SeatZone::Hand);
    let first = put(&mut game, "veteran-poro", A, SeatZone::Hand);
    let response = put(&mut game, "diana-no-longer-human", A, SeatZone::Hand);
    let mut session = Session::new(game);
    deploy(&mut session, prior);
    act(&mut session, disc, PriorityActionKind::ActivateGear, None);
    settle(&mut session);
    act(
        &mut session,
        first,
        PriorityActionKind::PlayUnit,
        Some(base),
    );
    act(
        &mut session,
        response,
        PriorityActionKind::PlayUnit,
        Some(site),
    );
    settle(&mut session);
    assert_eq!(pose(session.duel(), first), READY);
    assert_eq!(pose(session.duel(), response), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn buccaneer_grants_open_fields_only_with_a_friendly_source() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let [occupied, open] = game.zones().fields;
    place(&mut game, "riftbound:veteran-poro", B, occupied);
    put(&mut game, "miss-fortune-buccaneer", B, SeatZone::Base);
    let source = put(&mut game, "miss-fortune-buccaneer", A, SeatZone::Hand);
    let ally = put(&mut game, "veteran-poro", A, SeatZone::Hand);
    let mut session = Session::new(game);
    assert!(!destinations(&mut session, ally).contains(&open));
    assert!(destinations(&mut session, source).contains(&open));
    deploy(&mut session, source);
    let offered = destinations(&mut session, ally);
    assert!(offered.contains(&open));
    assert!(!offered.contains(&occupied));
    act(&mut session, ally, PriorityActionKind::PlayUnit, Some(open));
    settle(&mut session);
    assert_eq!(
        session.duel().world().locate(ally.entity).unwrap().zone,
        open
    );
}
