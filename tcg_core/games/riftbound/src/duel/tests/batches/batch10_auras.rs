//! Real-session boundaries for continuous grants, scoring and deployment.
use super::batch4_burrow::{A, Game, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::batch8_entry::{deploy, destinations, pose};
use super::*;
use crate::turn::EXHAUSTED;
use tcg_ir::vm::Orientation;

fn hold(g: &mut Game<'_>) {
    g.fields[0].controller = Some(A);
    g.fields[1].controller = None;
    g.sync_site_controllers();
    super::batch6_spells::advance_turn(g, A);
    g.begin_ending(B).unwrap();
    g.finish_ending().unwrap();
}
pub(super) fn keyword(g: &Game<'_>, object: EntityRef, name: &str) -> bool {
    g.has_keyword(object, pack_symbol(g.pack, "keyword", name).unwrap())
        .unwrap()
}
pub(super) fn battle(g: &mut Game<'_>) {
    g.fields[0].controller = Some(B);
    g.sync_site_controllers();
    g.open_showdown_members(
        ShowdownStart {
            battlefield: g.zones().fields[0],
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        },
        false,
    )
    .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn lone_enemy_placement_is_shared_and_never_bypasses_a_live_warden() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for (on_board, enemy_count, locked) in [
        (false, 1, false),
        (true, 0, false),
        (true, 1, false),
        (true, 2, false),
        (true, 1, true),
    ] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let card = put(
            &mut g,
            "arachnoid-horror",
            A,
            if on_board {
                SeatZone::Base
            } else {
                SeatZone::Hand
            },
        );
        let ordinary = put(&mut g, "veteran-poro", A, SeatZone::Hand);
        for _ in 0..enemy_count {
            place(&mut g, "riftbound:daring-poro", B, site);
        }
        g.fields[0].controller = (enemy_count != 0).then_some(B);
        g.fields[1].controller = Some(if locked { B } else { A });
        g.sync_site_controllers();
        if locked {
            place(&mut g, "riftbound:mageseeker-warden", B, other);
        }
        let mut s = Session::new(g);
        assert_eq!(
            destinations(&mut s, ordinary).contains(&site),
            on_board && enemy_count == 1 && !locked
        );
        if !on_board {
            assert!(destinations(&mut s, card).contains(&site));
            act(&mut s, card, PriorityActionKind::PlayUnit, Some(site));
            settle(&mut s);
            assert_eq!(s.duel().world().locate(card.entity).unwrap().zone, site);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn warden_stops_off_base_plays_and_effect_ready_for_enemies_only() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for active in [true, false] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let base = g.zones().owned(B, SeatZone::Base).unwrap();
        place(
            &mut g,
            "riftbound:mageseeker-warden",
            B,
            if active { other } else { base },
        );
        let card = put(&mut g, "veteran-poro", A, SeatZone::Hand);
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        let gear = put(&mut g, "long-sword", A, SeatZone::Base);
        let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
        for obj in [ally, gear, enemy] {
            g.entry
                .world
                .set_orientation(obj.entity, EXHAUSTED)
                .unwrap();
        }
        g.set_orientations(A, &[ally, gear, enemy], Orientation::Ready)
            .unwrap();
        let mut s = Session::new(g);
        let offered = destinations(&mut s, card);
        assert_eq!(offered.contains(&site), !active);
        assert!(offered.contains(&zone(s.duel(), SeatZone::Base)));
        for obj in [ally, gear] {
            assert_eq!(pose(s.duel(), obj), if active { EXHAUSTED } else { READY });
        }
        assert_eq!(pose(s.duel(), enemy), READY);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mech_auras_follow_control_and_entry_checks_another_mech() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for another in [true, false] {
        let mut g = funded(&pack);
        g.entry
            .world
            .retire_entity(cards_at(&g, SeatZone::Legend)[0])
            .unwrap();
        put(&mut g, "mechanized-menace", A, SeatZone::Legend);
        let poro = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let other = put(&mut g, "mech", if another { A } else { B }, SeatZone::Base);
        let card = put(&mut g, "breakneck-mech", A, SeatZone::Hand);
        let mut s = Session::new(g);
        let unit = deploy(&mut s, card);
        assert_eq!(
            pose(s.duel(), unit),
            if another { READY } else { EXHAUSTED }
        );
        for name in ["Deflect", "Ganking", "Shield"] {
            assert!(keyword(s.duel(), unit, name), "{name}");
            assert_eq!(keyword(s.duel(), other, name), another);
            assert!(!keyword(s.duel(), poro, name));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn granted_disarm_uses_attacking_mech_as_source_even_when_provider_is_elsewhere() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    put(&mut g, "clanging-sentry", A, SeatZone::Base);
    let subject = place(&mut g, "riftbound:mech", A, site);
    let target = place(&mut g, "riftbound:mountain-drake", B, site);
    put(&mut g, "daring-poro", B, SeatZone::Base);
    assert!(keyword(&g, subject, "Disarm"));
    battle(&mut g);
    let mut s = Session::new(g);
    assert_eq!(candidates(&mut s), [target]);
    select(&mut s, target);
    settle(&mut s);
    assert_eq!(might(s.duel(), target), 9);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn copied_grants_combine_disarm_but_keep_separate_vision_choices() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for provider in ["clanging-sentry", "gemcraft-seer"] {
        let mut g = funded(&pack);
        let gear = put(&mut g, "svellsongur", A, SeatZone::Base);
        let donor = put(&mut g, provider, A, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, gear, PriorityActionKind::ActivateGear, None);
        select(&mut s, donor);
        settle(&mut s);
        assert!(s.duel().attachment_live(gear, donor));
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        if provider == "clanging-sentry" {
            let site = g.zones().fields[0];
            place(&mut g, "riftbound:mech", A, site);
            let enemy = place(&mut g, "riftbound:mountain-drake", B, site);
            battle(&mut g);
            assert_eq!(g.pending_triggers.len(), 1);
            let mut s = Session::new(g);
            select(&mut s, enemy);
            settle(&mut s);
            assert_eq!(might(s.duel(), enemy), 8);
        } else {
            let ally = put(&mut g, "daring-poro", A, SeatZone::Hand);
            let mut s = Session::new(g);
            deploy(&mut s, ally);
            for _ in 0..2 {
                assert_eq!(next(&mut s).actor, A);
                assert!(s.observe(B).unwrap().candidates().is_none());
                submit(&mut s, SessionInput::Option(0));
                settle(&mut s);
            }
            assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn stacked_disarm_declares_once_per_attacker_and_combines_all_grants() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for grants in 1..=3 {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        for _ in 0..grants {
            put(&mut g, "clanging-sentry", A, SeatZone::Base);
        }
        let a = place(&mut g, "riftbound:mech", A, site);
        let b = place(&mut g, "riftbound:seraphine-inspiring", A, site);
        let first = place(&mut g, "riftbound:mountain-drake", B, site);
        let second = place(&mut g, "riftbound:mountain-drake", B, site);
        battle(&mut g);
        assert_eq!(
            g.pending_triggers
                .iter()
                .filter(|trigger| trigger.origin.source == a)
                .count(),
            1
        );
        assert_eq!(
            g.pending_triggers
                .iter()
                .filter(|trigger| trigger.origin.source == b)
                .count(),
            1
        );
        let order = g
            .pending_triggers
            .iter()
            .map(|trigger| trigger.origin.source)
            .collect::<Vec<_>>();
        let mut s = Session::new(g);
        for unit in order {
            settle(&mut s);
            select(&mut s, if unit == a { first } else { second });
        }
        settle(&mut s);
        assert_eq!(might(s.duel(), first), 10 - grants);
        assert_eq!(might(s.duel(), second), 8);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn live_stats_observe_current_score_local_deploy_gear_and_hunt_xp() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for local in [false, true] {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        let traveler = place(&mut g, "riftbound:overloaded-traveler", A, site);
        place(
            &mut g,
            "riftbound:bomb",
            A,
            if local { site } else { remote },
        );
        let draven = put(&mut g, "draven-showboat", A, SeatZone::Base);
        let fish = put(&mut g, "wily-newtfish", A, SeatZone::Base);
        let enemy = put(&mut g, "wily-newtfish", B, SeatZone::Base);
        place(&mut g, "riftbound:arachnoid-horror", A, site);
        assert!(!keyword(&g, fish, "Ganking"));
        assert_eq!(might(&g, draven), 3);
        hold(&mut g);
        let mut s = Session::new(g);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(might(g, traveler), 2 + i32::from(local));
        assert_eq!(might(g, draven), 4);
        assert_eq!(
            g.player_metric(
                A,
                pack_symbol(g.pack, "metric", "turn_gained_experience").unwrap()
            ),
            Some(2)
        );
        assert!(keyword(g, fish, "Ganking"));
        assert!(!keyword(g, enemy, "Ganking"));
        assert_eq!(might(g, fish), 5);
        assert_eq!(might(g, enemy), 4);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn aurok_affects_only_empowered_allies_and_renekton_crosses_ten_once() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let mut g = funded(&pack);
    let general = put(&mut g, "aurok-general", A, SeatZone::Base);
    let ally = put(&mut g, "renekton-brute", A, SeatZone::Base);
    let other = put(&mut g, "daring-poro", A, SeatZone::Base);
    let enemy = put(&mut g, "renekton-brute", B, SeatZone::Base);
    g.mighty = mighty::Mighty::read(&g.rules.symbols, g.world(), &g.rules.triggers);
    g.set_board_counter(B, enemy, g.rules.showdown_members.empowered_counter(), 1)
        .unwrap();
    let mut s = Session::new(g);
    act(&mut s, general, PriorityActionKind::ActivateGear, None);
    settle(&mut s);
    assert_eq!(might(s.duel(), general), 7);
    assert_eq!(might(s.duel(), enemy), 4);
    assert_eq!(might(s.duel(), other), 2);
    for i in 1..=7 {
        act(&mut s, ally, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), 4 + i + if i >= 6 { 2 } else { 0 });
        for name in ["Deflect", "Ganking"] {
            assert_eq!(keyword(s.duel(), ally, name), i >= 6);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rumble_token_has_three_printed_might_and_only_friendly_mechs_gain_the_bonus() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for ready in [false, true] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let rumble = place(&mut g, "riftbound:rumble-scrapper", A, site);
        if ready {
            put(&mut g, "renata-glasc-industrialist", A, SeatZone::Base);
        }
        let enemy = put(&mut g, "mech", B, SeatZone::Base);
        let before = cards_at(&g, SeatZone::Base);
        hold(&mut g);
        let mut s = Session::new(g);
        settle(&mut s);
        let [mech] = cards_at(s.duel(), SeatZone::Base)
            .into_iter()
            .filter(|u| !before.contains(u))
            .collect::<Vec<_>>()[..]
        else {
            panic!("one token")
        };
        assert_eq!(might(s.duel(), mech), 4);
        assert_eq!(might(s.duel(), enemy), 3);
        assert_eq!(might(s.duel(), rumble), 5);
        assert_eq!(pose(s.duel(), mech), if ready { READY } else { EXHAUSTED });
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn seer_grants_vision_to_other_friendly_units_only() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for own in [true, false] {
        let mut g = funded(&pack);
        if !own {
            put(&mut g, "gemcraft-seer", A, SeatZone::Base);
        }
        let card = put(
            &mut g,
            if own { "gemcraft-seer" } else { "veteran-poro" },
            A,
            SeatZone::Hand,
        );
        let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let mut s = Session::new(g);
        let unit = deploy(&mut s, card);
        assert!(keyword(s.duel(), unit, "Vision"));
        assert!(!keyword(s.duel(), enemy, "Vision"));
        assert_eq!(next(&mut s).actor, A);
        assert!(s.observe(B).unwrap().candidates().is_none());
        submit(&mut s, SessionInput::Option(0));
        settle(&mut s);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rumble_recycles_another_ally_then_plays_only_a_discounted_mech_from_trash() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let source = place(&mut g, "riftbound:rumble-hotheaded", A, site);
    let donor = put(&mut g, "veteran-poro", A, SeatZone::Base);
    let mech = put(&mut g, "clanging-sentry", A, SeatZone::Trash);
    put(&mut g, "daring-poro", A, SeatZone::Trash);
    assert!(keyword(&g, source, "Assault"));
    assert!(!keyword(&g, donor, "Assault"));
    let energy = g.resources.amount(A, g.rules.runes.energy()).unwrap();
    g.fields[0].controller = Some(A);
    g.sync_site_controllers();
    g.score(
        BattlefieldScore {
            actor: A,
            site,
            kind: UnitScoringKind::Conquer,
        },
        session::score_policy(&g),
    )
    .unwrap();
    let mut s = Session::new(g);
    choose(&mut s, |a| {
        a.kind == crate::triggers::target_ballot::TriggerActionKind::Accept as u16
    });
    assert_eq!(candidates(&mut s), [mech]);
    select(&mut s, mech);
    settle(&mut s);
    select(&mut s, donor);
    select(&mut s, mech);
    choose(&mut s, |_| true);
    settle(&mut s);
    let g = s.duel();
    assert_eq!(
        g.world().locate(donor.entity).unwrap().zone,
        zone(g, SeatZone::Deck)
    );
    assert!(g.is_board_zone(g.world().locate(mech.entity).unwrap().zone));
    assert_eq!(
        g.resources.amount(A, g.rules.runes.energy()),
        Some(energy - 1)
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn free_location_tokens_observe_lone_enemy_permissions_and_warden_blocks() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for (granted, locked, enemies) in [
        (true, false, 1),
        (false, false, 1),
        (true, false, 2),
        (true, true, 1),
    ] {
        let mut g = funded(&pack);
        let [site, home] = g.zones().fields;
        g.fields[0].controller = Some(B);
        g.fields[1].controller = Some(A);
        g.sync_site_controllers();
        place(&mut g, "riftbound:daring-poro", A, home);
        for _ in 0..enemies {
            place(
                &mut g,
                if locked {
                    "riftbound:mageseeker-warden"
                } else {
                    "riftbound:daring-poro"
                },
                B,
                site,
            );
        }
        if granted {
            put(&mut g, "arachnoid-horror", A, SeatZone::Base);
        }
        let spell = put(&mut g, "recruit-the-vanguard", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        let request = settle(&mut s);
        if locked {
            assert_eq!(
                cards_at(s.duel(), SeatZone::Base)
                    .into_iter()
                    .filter(|&u| s.duel().is_token(u) == Some(true))
                    .count(),
                4
            );
            continue;
        }
        assert!(matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ));
        let offered = s
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|a| a.aux == u16::from(site.0));
        assert_eq!(offered, granted && enemies == 1);
        if offered {
            choose(&mut s, |a| a.aux == u16::from(site.0));
            settle(&mut s);
            assert!(
                s.duel()
                    .zone_members(site)
                    .unwrap()
                    .iter()
                    .any(|&u| s.duel().is_token(u) == Some(true))
            );
        }
    }
}
