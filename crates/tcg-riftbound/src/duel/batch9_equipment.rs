//! Candidate equipment tests on the real session pipeline.

use super::batch4_burrow::{A, Game, Session, cards_at, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::*;

const DRIVE: &str = "the-zero-drive";
const BLADE: &str = "blade-of-the-ruined-king";
const COPY: &str = "svellsongur";
const GLOVES: &str = "hextech-gauntlets";
const SCISSORS: &str = "sacred-shears";
const MIRROR: &str = "skyfall-of-areion";
const CUTLASS: &str = "jagged-cutlass";
const CROWN: &str = "rabadon-s-deathcrown";

fn gear_options(game: &Game<'_>, gear: EntityRef) -> Vec<GearActivationOption> {
    game.discover_gear_activations(A)
        .unwrap()
        .into_iter()
        .filter(|option| option.source == gear)
        .collect()
}

fn equip(session: &mut Session<'_>, gear: EntityRef, unit: EntityRef) {
    act(session, gear, PriorityActionKind::ActivateGear, None);
    select(session, unit);
    settle(session);
    assert!(session.duel().attachment_live(gear, unit));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn equip_fees_targets_and_active_zones_are_checked_for_each_gear() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, bonus, energy) in [
        (GLOVES, 3, 1),
        (CUTLASS, 2, 0),
        (CROWN, 3, 0),
        (SCISSORS, 1, 0),
        (MIRROR, 2, 1),
        (DRIVE, 2, 1),
        (BLADE, 4, 0),
        (COPY, 0, 1),
    ] {
        let mut game = funded(&pack);
        let gear = put(&mut game, name, A, SeatZone::Base);
        let unit = put(&mut game, "daring-poro", A, SeatZone::Base);
        let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
        let victim = (name == BLADE).then(|| put(&mut game, "daring-poro", A, SeatZone::Base));
        let offers = gear_options(&game, gear);
        assert_eq!(offers.len(), if name == DRIVE { 2 } else { 1 }, "{name}");
        assert_eq!(offers[0].energy, energy, "{name}");
        assert!(
            !game
                .activation_targets(offers[0])
                .unwrap()
                .unwrap()
                .contains(&enemy)
        );
        let before = might(&game, unit);
        let mut session = Session::new(game);
        act(&mut session, gear, PriorityActionKind::ActivateGear, None);
        select(&mut session, unit);
        if let Some(donor) = victim {
            select(&mut session, donor);
        }
        settle(&mut session);
        let game = session.duel();
        assert!(game.attachment_live(gear, unit), "{name}");
        assert_eq!(might(game, unit), before + bonus, "{name}");
        assert_eq!(
            game.resources.amount(A, game.rules.runes.energy()),
            Some(20 - energy)
        );
        assert!(gear_options(game, gear).is_empty());
        if let Some(victim) = victim {
            assert!(!game.is_live(victim));
            assert!(
                cards_at(game, SeatZone::Trash)
                    .iter()
                    .any(|card| card.entity == victim.entity)
            );
        }
    }
}

fn sacrifice(session: &mut Session<'_>, gear: EntityRef, host: EntityRef, donor: EntityRef) {
    act(session, gear, PriorityActionKind::ActivateGear, None);
    select(session, host);
    select(session, donor);
    settle(session);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn granted_deathknells_use_the_dead_host_and_its_controller() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, unit, draws) in [(SCISSORS, "daring-poro", 1), (COPY, "loyal-poro", 2)] {
        let mut game = funded(&pack);
        let gear = put(&mut game, name, A, SeatZone::Base);
        let victim = put(&mut game, unit, A, SeatZone::Base);
        let sword = put(&mut game, BLADE, A, SeatZone::Base);
        let host = put(&mut game, "daring-poro", A, SeatZone::Base);
        let hand = cards_at(&game, SeatZone::Hand).len();
        let mut session = Session::new(game);
        equip(&mut session, gear, victim);
        sacrifice(&mut session, sword, host, victim);
        let game = session.duel();
        assert!(game.attachment_live(sword, host));
        assert!(!game.attachment_live(gear, victim));
        assert_eq!(cards_at(game, SeatZone::Hand).len(), hand + draws, "{name}");
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn drive_replays_every_link_from_this_incarnation_for_free_and_no_other_banished_cards() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let gear = put(&mut game, DRIVE, A, SeatZone::Base);
    let other = put(&mut game, DRIVE, A, SeatZone::Base);
    let unrelated = put(&mut game, "daring-poro", A, SeatZone::Banish);
    let donor = put(&mut game, "daring-poro", A, SeatZone::Base);
    let base = zone(&game, SeatZone::Base);
    let mut session = Session::new(game);
    let mut dead = Vec::new();
    for owner in [gear, other, gear] {
        let mut game = session.duel().clone();
        let victim = put(&mut game, "daring-poro", A, SeatZone::Base);
        let sword = put(&mut game, BLADE, A, SeatZone::Base);
        game.invalidate_priority_ballot();
        session = Session::new(game);
        equip(&mut session, owner, victim);
        assert!(gear_options(session.duel(), owner).is_empty());
        sacrifice(&mut session, sword, donor, victim);
        let game = session.duel();
        let current = game.world().bind_entity(victim.entity).unwrap();
        assert_eq!(
            game.entity_zone(current),
            Some(zone(game, SeatZone::Banish))
        );
        let link = pack_symbol(game.pack, "relation", "bound_card").unwrap();
        assert_eq!(game.facts.relation_target(link, current), Some(owner));
        dead.push((owner, current));
    }
    let game = session.duel();
    let energy = game.resources.amount(A, game.rules.runes.energy()).unwrap();
    let slot = gear_options(game, gear)
        .into_iter()
        .find(|choice| choice.energy == 3)
        .unwrap()
        .slot;
    let handle = public_projection_tests::handle(game, A, gear);
    choose(&mut session, |action| {
        action.subject == Some(handle)
            && action.kind == PriorityActionKind::ActivateGear as u16
            && action.aux == slot
    });
    for _ in 0..2 {
        settle(&mut session);
        choose(&mut session, |action| {
            action.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                && action.aux == u16::from(base.0)
        });
    }
    settle(&mut session);
    let game = session.duel();
    assert_eq!(
        game.resources.amount(A, game.rules.runes.energy()),
        Some(energy - 3)
    );
    let banish = zone(game, SeatZone::Banish);
    assert_eq!(game.entity_zone(unrelated), Some(banish));
    assert_eq!(
        game.entity_zone(game.world().bind_entity(gear.entity).unwrap()),
        Some(banish)
    );
    for (owner, card) in dead {
        assert_eq!(
            game.entity_zone(game.world().bind_entity(card.entity).unwrap()),
            Some(if owner == gear { base } else { banish })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn scoring_adds_only_the_attached_units_other_trigger_without_another_receipt() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (unit, kind, draws) in [
        ("kai-sa-survivor", UnitScoringKind::Hold, 1),
        ("dunebreaker", UnitScoringKind::Conquer, 2),
    ] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let host = place(&mut game, &format!("riftbound:{unit}"), A, site);
        let _neighbor = place(&mut game, &format!("riftbound:{unit}"), A, site);
        let gear = put(&mut game, MIRROR, A, SeatZone::Base);
        let mut s = Session::new(game);
        equip(&mut s, gear, host);
        let mut game = s.duel().clone();
        let before = cards_at(&game, SeatZone::Hand).len();
        game.invalidate_priority_ballot();
        assert_eq!(game.entity_zone(host), Some(site), "{unit}");
        assert!(
            game.rules
                .triggers
                .mirrors_score(&game.view(), host)
                .unwrap(),
            "{unit}"
        );
        if kind == UnitScoringKind::Hold {
            game.fields[1].controller = None;
            super::batch6_spells::advance_turn(&mut game, A);
            game.begin_ending(B).unwrap();
            game.finish_ending().unwrap();
        } else {
            game.score(
                BattlefieldScore {
                    actor: A,
                    site,
                    kind,
                },
                session::score_policy(&game),
            )
            .unwrap();
        }
        let mut s = Session::new(game);
        settle(&mut s);
        let normal_draw = usize::from(kind == UnitScoringKind::Hold);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            before + draws + normal_draw,
            "{unit}"
        );
        assert_eq!(s.duel().turn.scores().points(A).unwrap(), 1);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn spells_gain_three_damage_only_from_an_attached_friendly_source() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for attached in [true, false] {
        let mut game = funded(&pack);
        let gear = put(&mut game, CROWN, A, SeatZone::Base);
        let unit = put(&mut game, "daring-poro", A, SeatZone::Base);
        let spell = put(&mut game, "incinerate", A, SeatZone::Hand);
        let site = game.zones().fields[0];
        let enemy = place(&mut game, "riftbound:tryndamere-barbarian", B, site);
        let keyword = pack_symbol(game.pack, "keyword", "Unique").unwrap();
        assert_eq!(game.has_keyword(gear, keyword), Some(true));
        let mut s = Session::new(game);
        if attached {
            equip(&mut s, gear, unit);
        }
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(
            s.duel()
                .counter(enemy, s.duel().rules.combat.damage_counter()),
            Some(if attached { 5 } else { 2 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn cutlass_prevents_only_enemy_instructed_movement_and_expires_at_detach() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let gear = put(&mut game, CUTLASS, A, SeatZone::Base);
    let unit = put(&mut game, "daring-poro", A, SeatZone::Base);
    let mut s = Session::new(game);
    equip(&mut s, gear, unit);
    for (actor, detached, moves) in [(A, false, 1), (B, false, 0), (B, true, 1)] {
        let mut game = s.duel().clone();
        if detached {
            game.detach_equipment(A, game.rules.action_observers.attached.unwrap(), gear, unit)
                .unwrap();
        }
        let destination = game.zones().fields[0];
        let route = tcg_ir::vm::VmMoveRoute {
            entity: unit,
            destination,
        };
        assert_eq!(
            game.relocate_units(actor, [route]).unwrap().actual_count,
            moves
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gauntlets_filter_unaffordable_hosts_and_gate_excess_at_three() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = super::batch4_burrow::funded(&pack, 0, 1, 0);
    let gear = put(&mut game, GLOVES, A, SeatZone::Base);
    let site = game.zones().fields[0];
    let unit = place(&mut game, "riftbound:combat-chef", A, site);
    let _weak = put(&mut game, "daring-poro", A, SeatZone::Base);
    let options = gear_options(&game, gear);
    assert_eq!(
        game.activation_targets(options[0]).unwrap().unwrap(),
        vec![unit]
    );
    let mut s = Session::new(game);
    equip(&mut s, gear, unit);
    for excess in [2, 3] {
        let mut game = s.duel().clone();
        game.invalidate_priority_ballot();
        game.facts.set_attacking_excess(excess);
        let before = cards_at(&game, SeatZone::Hand).len();
        let event = board_event(
            game.event_kind("attacking_combat_conquer").unwrap(),
            A,
            Some(unit),
        );
        game.capture_event(&event, |_, _| 0).unwrap();
        game.facts.set_attacking_excess(0);
        let mut s = Session::new(game);
        settle(&mut s);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            before + usize::from(excess >= 3)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn copied_stat_rule_is_additive_and_expires_when_the_copy_detaches() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let host = put(&mut game, "gearhead", A, SeatZone::Base);
    let sword = put(&mut game, "b-f-sword", A, SeatZone::Base);
    let gear = put(&mut game, COPY, A, SeatZone::Base);
    let mut s = Session::new(game);
    equip(&mut s, sword, host);
    assert_eq!(might(s.duel(), host), 9);
    equip(&mut s, gear, host);
    assert_eq!(might(s.duel(), host), 12);
    let mut game = s.duel().clone();
    game.detach_equipment(A, game.rules.action_observers.attached.unwrap(), gear, host)
        .unwrap();
    assert_eq!(might(&game, host), 9);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn leaving_and_returning_the_same_drive_starts_with_no_links() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let drive = put(&mut game, DRIVE, A, SeatZone::Base);
    let victim = put(&mut game, "daring-poro", A, SeatZone::Base);
    let host = put(&mut game, "daring-poro", A, SeatZone::Base);
    let sword = put(&mut game, BLADE, A, SeatZone::Base);
    let mut s = Session::new(game);
    equip(&mut s, drive, victim);
    sacrifice(&mut s, sword, host, victim);
    let mut game = s.duel().clone();
    let previous = game.world().bind_entity(victim.entity).unwrap();
    let hand = pack_symbol(game.pack, "zone", "hand").unwrap();
    game.return_to_owners(A, &[drive], hand).unwrap();
    game.invalidate_priority_ballot();
    let returned = game.world().bind_entity(drive.entity).unwrap();
    let mut s = Session::new(game);
    act(&mut s, returned, PriorityActionKind::PlayGear, None);
    settle(&mut s);
    let game = s.duel();
    let current = game.world().bind_entity(drive.entity).unwrap();
    assert_ne!(current, drive);
    let slot = gear_options(game, current)
        .into_iter()
        .find(|choice| choice.energy == 3)
        .unwrap()
        .slot;
    choose(&mut s, |action| {
        action.kind == PriorityActionKind::ActivateGear as u16 && action.aux == slot
    });
    settle(&mut s);
    assert_eq!(
        s.duel().entity_zone(previous),
        Some(zone(s.duel(), SeatZone::Banish))
    );
    assert!(!s.duel().is_live(current));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mirrored_hold_checks_only_hidden_cards_at_the_scoring_site() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for here in [true, false] {
        let mut game = funded(&pack);
        let [site, remote] = game.zones().fields;
        let unit = place(&mut game, "riftbound:evelynn-in-control", A, site);
        place(&mut game, "riftbound:daring-poro", A, remote);
        for field in &mut game.fields {
            field.controller = Some(A);
        }
        game.sync_site_controllers();
        let source = put(&mut game, "bushwhack", A, SeatZone::Hand);
        let gear = put(&mut game, MIRROR, A, SeatZone::Base);
        game.hide(crate::hidden::HideChoice {
            actor: A,
            source,
            site: if here { site } else { remote },
        })
        .unwrap();
        let mut s = Session::new(game);
        equip(&mut s, gear, unit);
        let mut game = s.duel().clone();
        game.invalidate_priority_ballot();
        game.score(
            BattlefieldScore {
                actor: A,
                site,
                kind: UnitScoringKind::Conquer,
            },
            session::score_policy(&game),
        )
        .unwrap();
        let mut s = Session::new(game);
        settle(&mut s);
        assert_eq!(
            s.duel().turn.scores().points(A).unwrap(),
            if here { 2 } else { 1 }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn attached_damage_applies_to_an_ability_only_when_it_actually_deals_damage() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for hidden in [false, true] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        let gear = put(&mut game, CROWN, A, SeatZone::Base);
        let teemo = place(&mut game, "riftbound:teemo-strategist", A, site);
        let enemy = place(&mut game, "riftbound:mountain-drake", B, site);
        for card in cards_at(&game, SeatZone::Deck) {
            game.entry.world.retire_entity(card).unwrap();
        }
        for n in 0..5 {
            put(
                &mut game,
                if n == 0 && hidden {
                    "sudden-storm"
                } else {
                    "daring-poro"
                },
                A,
                SeatZone::Deck,
            );
        }
        let mut s = Session::new(game);
        equip(&mut s, gear, teemo);
        let mut game = s.duel().clone();
        game.invalidate_priority_ballot();
        let event = board_event(game.event_kind("defend").unwrap(), A, Some(teemo));
        game.capture_event(&event, |_, _| 0).unwrap();
        let mut s = Session::new(game);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(
            s.duel()
                .counter(enemy, s.duel().rules.combat.damage_counter()),
            Some(if hidden { 4 } else { 0 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn opponent_removal_draws_for_the_host_controller_from_the_original_death_snapshot() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let gear = put(&mut game, SCISSORS, A, SeatZone::Base);
    let victim = place(&mut game, "riftbound:daring-poro", A, site);
    let mut s = Session::new(game);
    equip(&mut s, gear, victim);
    let mut game = s.duel().clone();
    game.invalidate_priority_ballot();
    let before = cards_at(&game, SeatZone::Hand).len();
    let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
    game.resolve_board_intent(
        Origin {
            actor: B,
            source: enemy,
            chain_item: None,
        },
        &VmIntent::Destroy {
            cards: vec![victim],
        },
    )
    .unwrap();
    let captured = game
        .pending_triggers
        .iter()
        .find(|entry| entry.donor == gear)
        .unwrap();
    assert_eq!(captured.origin.actor, A);
    assert_eq!(captured.origin.source, victim);
    assert_eq!(captured.last_known.as_ref().unwrap().location.zone, site);
    let mut s = Session::new(game);
    settle(&mut s);
    assert_eq!(cards_at(s.duel(), SeatZone::Hand).len(), before + 1);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn changing_control_preserves_enemy_equipment_until_host_death_then_recalls_it() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    game.fields[0].controller = Some(B);
    game.sync_site_controllers();
    let unit = place(&mut game, "riftbound:daring-poro", B, site);
    let gear = put(&mut game, SCISSORS, B, SeatZone::Base);
    let shot = put(&mut game, "angle-shot", A, SeatZone::Hand);
    let control = put(&mut game, "conscription", A, SeatZone::Hand);
    let blade = put(&mut game, BLADE, A, SeatZone::Base);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let other_home = game.zones().owned(B, SeatZone::Base).unwrap();
    let other_hand = game.zones().owned(B, SeatZone::Hand).unwrap();
    let mut s = Session::new(game);
    act(&mut s, shot, PriorityActionKind::PlaySpell, None);
    select(&mut s, unit);
    select(&mut s, gear);
    settle(&mut s);
    assert!(s.duel().attachment_live(gear, unit));

    act(&mut s, control, PriorityActionKind::PlaySpell, None);
    choose(&mut s, |action| action.aux == 0);
    select(&mut s, unit);
    settle(&mut s);
    let game = s.duel();
    assert_eq!(game.controller(unit), Some(A));
    assert_eq!(game.controller(gear), Some(B));
    assert_eq!(game.entity_zone(gear), Some(zone(game, SeatZone::Base)));
    assert!(game.attachment_live(gear, unit));
    assert_eq!(
        game.counter(unit, pack_symbol(game.pack, "counter", "equipped").unwrap()),
        Some(1)
    );
    assert_eq!(might(game, unit), 3);
    let hand = cards_at(game, SeatZone::Hand).len();
    let opponent_hand = game.zone_members(other_hand).unwrap().len();

    sacrifice(&mut s, blade, ally, unit);
    let game = s.duel();
    assert!(!game.is_live(unit));
    assert!(!game.attachment_live(gear, unit));
    assert_eq!(game.entity_zone(gear), Some(other_home));
    assert_eq!(cards_at(game, SeatZone::Hand).len(), hand + 1);
    assert_eq!(game.zone_members(other_hand).unwrap().len(), opponent_hand);
}
