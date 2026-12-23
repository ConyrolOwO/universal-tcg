//! Real-pack movement costs, control, movement observers and destination choices.
use super::batch4_burrow::{A, Game, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::batch8_entry::pose;
use super::*;
use crate::{resources::RuneDomain, triggers::target_ballot::TriggerActionKind, turn::EXHAUSTED};
use tcg_ir::vm::AttachmentEligibility;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn challenger_loses_the_announced_target_when_it_leaves_and_never_retargets() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let [site, destination] = g.zones().fields;
    let challenger = put(&mut g, "imposing-challenger", A, SeatZone::Base);
    let chosen = place(&mut g, "riftbound:daring-poro", B, site);
    let other = place(&mut g, "riftbound:daring-poro", B, site);
    let base = g.zones().owned(B, SeatZone::Base).unwrap();
    let mut s = Session::new(g);
    march(&mut s, challenger, site);
    accept(&mut s, true);
    select(&mut s, chosen);
    choose(&mut s, |_| true);
    assert_locked(&mut s, destination);
    // A response moved the declared enemy. Its incarnation survives, but it
    // is no longer here. The original destination cannot be reassigned.
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    g.entry
        .world
        .move_entity(
            chosen.entity,
            Location {
                zone: base,
                slot: 0,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    let mut s = Session::new(g);
    settle(&mut s);
    assert_eq!(s.duel().entity_zone(chosen), Some(base));
    assert_eq!(s.duel().entity_zone(other), Some(site));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn effect_move_tax_is_applied_at_resolution_in_addition_to_the_legend_fee() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for energy in [2, 3] {
        let mut g = super::batch4_burrow::funded(&pack, energy, 1, 0);
        let old = cards_at(&g, SeatZone::Legend)[0];
        g.entry.world.retire_entity(old).unwrap();
        let source = put(&mut g, "unforgiven", A, SeatZone::Legend);
        let field = g.battlefield_sources().next().unwrap();
        let base = zone(&g, SeatZone::Base);
        place(&mut g, "riftbound:gravity-field", B, field.site);
        let target = put(&mut g, "daring-poro", A, SeatZone::Base);
        let mut s = Session::new(g);
        act(&mut s, source, PriorityActionKind::ActivateGear, None);
        select(&mut s, target);
        select(&mut s, field.card);
        assert_locked(&mut s, field.site);
        assert_eq!(super::batch4_burrow::balance(s.duel()), [energy - 2, 1, 0]);
        let prompt = settle(&mut s);
        if energy == 3 {
            assert_eq!(prompt.phase, SessionPhase::Effect);
            assert_eq!(s.duel().entity_zone(target), Some(base));
            assert_eq!(super::batch4_burrow::balance(s.duel()), [1, 1, 0]);
            choose(&mut s, |c| c.aux == 0);
            settle(&mut s);
        } else {
            assert_ne!(prompt.phase, SessionPhase::Effect);
        }
        assert_eq!(
            s.duel().entity_zone(target),
            Some(if energy == 2 { base } else { field.site })
        );
        assert_eq!(
            super::batch4_burrow::balance(s.duel()),
            [0, u32::from(energy == 2), 0]
        );
    }
}

fn route(s: &mut Session<'_>, to: ZoneId) -> bool {
    let actor = next(s).actor;
    let matches =
        |c: &CandidateAction| c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(to.0);
    if !s
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(matches)
    {
        return false;
    }
    choose(s, matches);
    assert_eq!(next(s).phase, SessionPhase::Move);
    true
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn pup_may_join_only_its_controllers_defense() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (attacker, take) in [(A, false), (B, false), (B, true)] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let base = zone(&g, SeatZone::Base);
        let pup = put(&mut g, "loyal-pup", A, SeatZone::Base);
        for owner in [A, B] {
            place(&mut g, "riftbound:daring-poro", owner, site);
        }
        fight(&mut g, attacker);
        let mut s = Session::new(g);
        if attacker == B {
            accept(&mut s, take);
        }
        assert!(matches!(settle(&mut s).phase, SessionPhase::Priority(_)));
        assert_eq!(
            s.duel().entity_zone(pup),
            Some(if take { site } else { base })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn challenger_only_moves_a_weaker_enemy_here_to_another_battlefield() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for take in [true, false] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let challenger = put(&mut g, "imposing-challenger", A, SeatZone::Base);
        let enemy = place(&mut g, "riftbound:daring-poro", B, site);
        let big = place(&mut g, "riftbound:mountain-drake", B, site);
        put(&mut g, "daring-poro", B, SeatZone::Base);
        place(&mut g, "riftbound:daring-poro", A, site);
        let mut s = Session::new(g);
        march(&mut s, challenger, site);
        accept(&mut s, take);
        if take {
            assert_eq!(candidates(&mut s), [enemy]);
            select(&mut s, enemy);
            choose(&mut s, |_| true);
            assert_locked(&mut s, other);
        }
        settle(&mut s);
        assert_eq!(
            s.duel().entity_zone(enemy),
            Some(if take { other } else { site })
        );
        assert_eq!(s.duel().entity_zone(big), Some(site));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn iascylla_holds_then_may_move_one_enemy_as_main_begins() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for take in [true, false] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let base = g.zones().owned(B, SeatZone::Base).unwrap();
        place(&mut g, "riftbound:iascylla", A, site);
        let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
        put(&mut g, "daring-poro", A, SeatZone::Base);
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        advance_turn(&mut g, A);
        g.begin_ending(B).unwrap();
        g.finish_ending().unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(s.duel().turn.scores().points(A).unwrap(), 1);
        assert_eq!(s.duel().entity_zone(enemy), Some(base));
        assert_eq!(candidates(&mut s), [enemy]);
        if take {
            select(&mut s, enemy);
            assert_locked(&mut s, site);
        } else {
            submit(&mut s, SessionInput::Set(vec![]));
        }
        settle(&mut s);
        assert_eq!(
            s.duel().entity_zone(enemy),
            Some(if take { site } else { base })
        );
    }
}

fn hand_sizes(g: &Game<'_>) -> [usize; 2] {
    [A, B].map(|player| {
        g.zone_members(g.zones().owned(player, SeatZone::Hand).unwrap())
            .unwrap()
            .len()
    })
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn minah_moves_to_a_field_then_both_draw_or_independently_discard() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for mode in 0..=1 {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let minah = put(&mut g, "minah-swiftfoot", A, SeatZone::Base);
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        place(&mut g, "riftbound:daring-poro", A, site);
        let before = hand_sizes(&g);
        let mut s = Session::new(g);
        march(&mut s, minah, site);
        assert_eq!(next(&mut s).phase, SessionPhase::TriggerOrder);
        submit(&mut s, SessionInput::Option(mode));
        if mode == 0 {
            for player in [A, B] {
                assert_eq!(settle(&mut s).actor, player);
                choose(&mut s, |_| true);
            }
        }
        settle(&mut s);
        assert_eq!(
            hand_sizes(s.duel()),
            before.map(|n| if mode == 0 { n - 1 } else { n + 1 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ganking_counts_every_move_kayn_prevents_at_two_yasuo_scores_only_at_three() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for slug in ["riftbound:kayn-unleashed", "riftbound:yasuo-windrider"] {
        for count in 1..=4 {
            let mut g = funded(&pack);
            let [site, other] = g.zones().fields;
            let hero = place(&mut g, slug, A, other);
            place(&mut g, "riftbound:daring-poro", A, site);
            g.fields[0].controller = Some(A);
            g.sync_site_controllers();
            for _ in 1..count {
                g.turn.history_mut().record_unit_move(hero);
            }
            let mut s = Session::new(g);
            march(&mut s, hero, site);
            settle(&mut s);
            let d = s.duel();
            assert_eq!(
                d.counter(
                    hero,
                    pack_symbol(d.pack, "counter", "moves_this_turn").unwrap()
                ),
                Some(count)
            );
            assert_eq!(
                d.rules.damage.immune(&d.view(), hero),
                count >= 2 && slug.ends_with("unleashed")
            );
            assert_eq!(
                d.turn.scores().points(A).unwrap(),
                u32::from(count == 3 && slug.ends_with("windrider"))
            );
        }
    }
}

fn offered(g: &Game<'_>, source: EntityRef) -> bool {
    g.discover_gear_activations(A)
        .unwrap()
        .iter()
        .any(|a| a.source == source)
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn swaps_filter_partners_retain_pose_and_transfer_only_the_chosen_equipment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, take) in [
        ("azir-ascendant", false),
        ("azir-ascendant", true),
        ("zed-without-a-sound", false),
    ] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let base = zone(&g, SeatZone::Base);
        let hero = put(&mut g, name, A, SeatZone::Base);
        let azir = name.starts_with("azir");
        let partner = place(
            &mut g,
            if azir {
                "riftbound:daring-poro"
            } else {
                "riftbound:shadow-clone"
            },
            A,
            site,
        );
        let equipment = put(&mut g, "forgefire-cape", A, SeatZone::Base);
        g.apply_attachment(
            A,
            g.rules.action_observers.attached.unwrap(),
            equipment,
            partner,
            AttachmentEligibility::Eligible,
        )
        .unwrap();
        let other = g.zones().fields[1];
        place(&mut g, "riftbound:shadow-clone", B, other);
        put(&mut g, "shadow-clone", A, SeatZone::Base);
        if !azir {
            place(&mut g, "riftbound:daring-poro", A, site);
        }
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let faces = [hero, partner].map(|c| pose(&g, c));
        let mut s = Session::new(g);
        act(&mut s, hero, PriorityActionKind::ActivateGear, None);
        assert_eq!(candidates(&mut s), [partner]);
        select(&mut s, partner);
        assert_locked(&mut s, base);
        settle(&mut s);
        if azir {
            assert_eq!(candidates(&mut s), [equipment]);
            if take {
                select(&mut s, equipment);
            } else {
                submit(&mut s, SessionInput::Set(vec![]));
            }
            settle(&mut s);
        }
        let g = s.duel();
        assert_eq!(g.entity_zone(hero), Some(site));
        assert_eq!(g.entity_zone(partner), Some(base));
        assert_eq!([hero, partner].map(|c| pose(g, c)), faces);
        assert!(g.attachment_live(equipment, if take { hero } else { partner }));
        assert_eq!(offered(g, hero), !azir);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn zed_on_conquer_plays_clone_to_base_without_choosing_a_location() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    place(&mut g, "riftbound:zed-without-a-sound", A, site);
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
    settle(&mut s);
    let base = cards_at(s.duel(), SeatZone::Base);
    assert_eq!(base.len(), 1);
    assert_eq!(pose(s.duel(), base[0]), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn unforgiven_moves_from_or_to_own_base_for_two_and_exhaust() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for out in [false, true] {
        let mut g = funded(&pack);
        let old = cards_at(&g, SeatZone::Legend)[0];
        g.entry.world.retire_entity(old).unwrap();
        let source = put(&mut g, "unforgiven", A, SeatZone::Legend);
        let site = g.zones().fields[0];
        let base = zone(&g, SeatZone::Base);
        let target = place(
            &mut g,
            "riftbound:daring-poro",
            A,
            if out { base } else { site },
        );
        put(&mut g, "daring-poro", B, SeatZone::Base);
        let original = pose(&g, target);
        let field = g.battlefield_sources().next().unwrap().card;
        let mut s = Session::new(g);
        act(&mut s, source, PriorityActionKind::ActivateGear, None);
        assert_eq!(candidates(&mut s), [target]);
        select(&mut s, target);
        if out {
            select(&mut s, field);
        }
        assert_locked(&mut s, if out { site } else { base });
        settle(&mut s);
        assert_eq!(
            s.duel().entity_zone(target),
            Some(if out { site } else { base })
        );
        assert_eq!(pose(s.duel(), target), original);
        assert_eq!(pose(s.duel(), source), EXHAUSTED);
        assert_eq!(
            s.duel().resources.amount(A, s.duel().rules.runes.energy()),
            Some(18)
        );
    }
}

fn assert_locked(s: &mut Session<'_>, site: ZoneId) {
    let request = next(s);
    assert!(
        matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)),
        "{request:?}"
    );
    for seat in [A, B] {
        let chain = s.observe(seat).unwrap().public_chain_items();
        assert_eq!(chain.last().unwrap().target_zone, Some(site));
    }
}

fn march(s: &mut Session<'_>, unit: EntityRef, to: ZoneId) {
    assert!(route(s, to));
    select(s, unit);
    assert_eq!(s.duel().entity_zone(unit), Some(to));
}

fn accept(s: &mut Session<'_>, yes: bool) {
    choose(s, |a| {
        a.kind
            == if yes {
                TriggerActionKind::Accept
            } else {
                TriggerActionKind::Decline
            } as u16
    })
}

fn fight(g: &mut Game<'_>, attacker: SeatId) {
    let site = g.zones().fields[0];
    let defender = if attacker == A { B } else { A };
    g.fields[0].controller = Some(defender);
    g.sync_site_controllers();
    g.open_showdown_members(
        ShowdownStart {
            battlefield: site,
            attacker,
            previous_controller: Some(defender),
            combat: true,
        },
        false,
    )
    .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn retreat_checks_self_and_global_sources_but_not_off_board_copies() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, seat, active, other_can_return) in [
        ("riftbound:determined-sentry", A, true, true),
        ("riftbound:minotaur-reckoner", A, true, false),
        ("riftbound:minotaur-reckoner", B, true, false),
        ("riftbound:minotaur-reckoner", B, false, true),
    ] {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        let base = zone(&g, SeatZone::Base);
        let from = if seat == A {
            site
        } else if active {
            remote
        } else {
            g.zones().owned(B, SeatZone::Hand).unwrap()
        };
        let source = place(&mut g, name, seat, from);
        let unit = place(&mut g, "riftbound:daring-poro", A, site);
        let mut s = Session::new(g);
        assert_eq!(route(&mut s, base), other_can_return);
        if other_can_return {
            assert_eq!(candidates(&mut s), [unit]);
            select(&mut s, unit);
            assert_eq!(s.duel().entity_zone(unit), Some(base));
            assert_eq!(s.duel().entity_zone(source), Some(from));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gankers_cross_fields_and_only_the_siren_disarms_an_enemy_here() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for name in [
        "riftbound:laurent-bladekeeper",
        "riftbound:siren-of-the-shallows",
    ] {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        let unit = place(&mut g, name, A, remote);
        place(&mut g, "riftbound:daring-poro", A, remote);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, site);
        let before = might(&g, enemy);
        g.fields[0].controller = Some(B);
        g.sync_site_controllers();
        let mut s = Session::new(g);
        assert!(route(&mut s, site));
        assert_eq!(candidates(&mut s), [unit]);
        select(&mut s, unit);
        let disarm = name.ends_with("shallows");
        if disarm {
            assert_eq!(candidates(&mut s), [enemy]);
            select(&mut s, enemy);
        }
        settle(&mut s);
        assert_eq!(might(s.duel(), enemy), before - i32::from(disarm));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn applied_costs_are_paid_per_group_and_per_extra_mover_only_for_opponents() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (field, investigator, seat, n, power, energy) in [
        (true, false, B, 1, 1, 1),
        (true, false, B, 3, 1, 1),
        (false, true, B, 1, 0, 0),
        (false, true, B, 3, 2, 0),
        (true, true, B, 3, 3, 1),
        (true, true, A, 3, 0, 0),
    ] {
        let mut g = super::batch4_burrow::funded(&pack, 4, 4, 0);
        let site = g.zones().fields[0];
        if field {
            place(&mut g, "riftbound:gravity-field", seat, site);
        }
        if investigator {
            place(&mut g, "riftbound:mageseeker-investigator", seat, site);
        }
        let army = (0..n)
            .map(|_| put(&mut g, "daring-poro", A, SeatZone::Base))
            .collect::<Vec<_>>();
        let mut s = Session::new(g);
        assert!(route(&mut s, site));
        submit(&mut s, SessionInput::Set((0..n).collect()));
        let g = s.duel();
        for unit in army {
            assert_eq!(g.entity_zone(unit), Some(site));
            assert_eq!(pose(g, unit), EXHAUSTED);
        }
        assert_eq!(
            g.resources.amount(A, g.rules.runes.energy()),
            Some(4 - energy)
        );
        assert_eq!(
            g.resources
                .amount(A, g.rules.runes.power(RuneDomain::Order)),
            Some(4 - power)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn insufficient_funds_hide_a_route_or_bound_the_set_before_payment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for power in 0..=3 {
        let mut g = super::batch4_burrow::funded(&pack, 1, power, 0);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:gravity-field", B, site);
        place(&mut g, "riftbound:mageseeker-investigator", B, site);
        for _ in 0..3 {
            put(&mut g, "daring-poro", A, SeatZone::Base);
        }
        let mut s = Session::new(g);
        assert_eq!(route(&mut s, site), power != 0);
        if power != 0 {
            assert_eq!(
                s.observe(A).unwrap().choice_schema(),
                Some(ChoiceSchema::Set {
                    min: 1,
                    max: power as u16
                })
            );
            submit(&mut s, SessionInput::Set((0..power as u16).collect()));
            assert_eq!(
                s.duel().resources.amount(A, s.duel().rules.runes.energy()),
                Some(0)
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gravity_field_deploys_to_a_site_and_dies_when_an_opponent_holds() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let field = put(&mut g, "gravity-field", A, SeatZone::Hand);
    let mut s = Session::new(g);
    next(&mut s);
    let handle = public_projection_tests::handle(s.duel(), A, field);
    let options = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|a| a.kind == PriorityActionKind::PlayGear as u16 && a.subject == Some(handle))
        .map(|a| a.aux)
        .collect::<Vec<_>>();
    assert_eq!(options, s.duel().zones().fields.map(|f| u16::from(f.0)));
    act(&mut s, field, PriorityActionKind::PlayGear, Some(site));
    settle(&mut s);
    let mut g = s.duel().clone();
    let field = g.world().bind_entity(field.entity).unwrap();
    assert_eq!(g.entity_zone(field), Some(site));
    let before = cards_at(&g, SeatZone::Hand).len();
    g.fields[0].controller = Some(B);
    g.sync_site_controllers();
    place(&mut g, "riftbound:daring-poro", B, site);
    g.invalidate_priority_ballot();
    g.begin_ending(A).unwrap();
    g.finish_ending().unwrap();
    let mut s = Session::new(g);
    settle(&mut s);
    assert_eq!(
        s.duel().world().locate(field.entity).unwrap().zone,
        zone(s.duel(), SeatZone::Trash)
    );
    assert_eq!(cards_at(s.duel(), SeatZone::Hand).len(), before + 1);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn tusker_may_deal_its_shield_after_moving_and_cannot_hit_a_base_unit() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for take in [true, false] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let tusker = put(&mut g, "armored-tusker", A, SeatZone::Base);
        put(&mut g, "mountain-drake", B, SeatZone::Base);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, other);
        let mut s = Session::new(g);
        march(&mut s, tusker, site);
        accept(&mut s, take);
        if take {
            let options = candidates(&mut s);
            assert_eq!(options.len(), 2);
            assert!(options.contains(&enemy));
            assert!(options.contains(&tusker));
            select(&mut s, enemy);
        }
        settle(&mut s);
        assert_eq!(
            s.duel()
                .counter(enemy, pack_symbol(pack.body, "counter", "damage").unwrap()),
            Some(if take { 3 } else { 0 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn blast_cone_can_move_an_enemy_then_pay_to_stun_only_the_moved_unit() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut g = funded(&pack);
        let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
        let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let base = zone(&g, SeatZone::Base);
        let card = put(&mut g, "blast-cone", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, card, PriorityActionKind::PlayGear, Some(base));
        settle(&mut s);
        accept(&mut s, true);
        assert_eq!(candidates(&mut s), [enemy]);
        select(&mut s, enemy);
        choose(&mut s, |_| true);
        let site = s.duel().zones().fields[0];
        assert_locked(&mut s, site);
        settle(&mut s);
        choose(&mut s, |a| {
            a.kind
                == if pay {
                    trigger_fee::PAY_TRIGGER_FEE
                } else {
                    trigger_fee::SKIP_TRIGGER_FEE
                }
        });
        settle(&mut s);
        let g = s.duel();
        let gear = g.world().bind_entity(card.entity).unwrap();
        assert_eq!(pose(g, gear) == EXHAUSTED, pay);
        assert_eq!(g.can_assign_combat_damage(ally), Some(true));
        assert_ne!(g.entity_zone(enemy), g.zones().owned(B, SeatZone::Base));
        if pay {
            assert_eq!(g.can_assign_combat_damage(enemy), Some(false));
            assert_eq!(
                g.has_keyword(enemy, pack_symbol(pack.body, "keyword", "Stun").unwrap()),
                Some(true)
            );
        } else {
            assert_eq!(g.can_assign_combat_damage(enemy), Some(true));
        }
        assert_eq!(
            g.counter(enemy, pack_symbol(pack.body, "counter", "stunned").unwrap()),
            Some(i32::from(pay))
        );
    }
}
