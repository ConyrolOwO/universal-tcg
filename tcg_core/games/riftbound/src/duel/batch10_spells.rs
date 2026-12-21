//! Resolve the signed spell programs with real session requests and responses.
use super::batch4_burrow::{A, Game, Session, next};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::*;
use tcg_core::play::ResourceId;

fn cast(s: &mut Session<'_>, card: EntityRef) {
    act(s, card, PriorityActionKind::PlaySpell, None);
}
fn choose_zone(s: &mut Session<'_>, site: ZoneId) {
    choose(s, |a| a.aux == u16::from(site.0));
}
fn xp(g: &Game<'_>) -> ResourceId {
    ResourceId(pack_symbol(g.pack, "resource", "experience").unwrap() as u8)
}
fn field(g: &Game<'_>, site: ZoneId) -> EntityRef {
    let id = pack_symbol(g.pack, "relation", "site").unwrap();
    g.view()
        .zone_members(g.zones().battlefield_cards)
        .unwrap()
        .into_iter()
        .find(|&x| g.view().associated_zone(id, x) == Some(site))
        .unwrap()
}
fn damage(g: &Game<'_>, unit: EntityRef) -> i32 {
    g.counter(unit, pack_symbol(g.pack, "counter", "damage").unwrap())
        .unwrap_or_default()
}
fn assert_stunned(g: &Game<'_>, unit: EntityRef, yes: bool) {
    let key = pack_symbol(g.pack, "keyword", "Stun").unwrap();
    if yes {
        assert_eq!(g.can_assign_combat_damage(unit), Some(false));
        assert_eq!(g.has_keyword(unit, key), Some(true));
    } else {
        assert_eq!(g.can_assign_combat_damage(unit), Some(true));
        assert_eq!(g.has_keyword(unit, key), Some(false));
    }
    assert_eq!(
        g.counter(unit, pack_symbol(g.pack, "counter", "stunned").unwrap())
            .unwrap_or_default(),
        i32::from(yes)
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn heroic_charge_requires_a_local_pair_and_grants_both_stun_effects() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let [site, remote] = g.zones().fields;
    let ally = place(&mut g, "riftbound:veteran-poro", A, site);
    let enemy = place(&mut g, "riftbound:veteran-poro", B, site);
    let elsewhere = place(&mut g, "riftbound:veteran-poro", B, remote);
    put(&mut g, "veteran-poro", A, SeatZone::Base);
    let card = put(&mut g, "heroic-charge", A, SeatZone::Hand);
    let before = might(&g, ally);
    let mut s = Session::new(g);
    cast(&mut s, card);
    assert_eq!(candidates(&mut s), [ally]);
    select(&mut s, ally);
    assert_eq!(candidates(&mut s), [enemy]);
    select(&mut s, enemy);
    settle(&mut s);
    assert_stunned(s.duel(), enemy, true);
    assert_stunned(s.duel(), elsewhere, false);
    assert_eq!(might(s.duel(), ally), before + 1);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn zenith_blade_stuns_at_a_battlefield_and_moving_a_friend_is_optional() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for take in [false, true] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
        let enemy = place(&mut g, "riftbound:veteran-poro", B, site);
        put(&mut g, "daring-poro", B, SeatZone::Base);
        let card = put(&mut g, "zenith-blade", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, card);
        assert_eq!(candidates(&mut s), [enemy]);
        select(&mut s, enemy);
        if take {
            select(&mut s, ally)
        } else {
            choose(&mut s, |a| a.subject.is_none())
        }
        settle(&mut s);
        assert_stunned(s.duel(), enemy, true);
        assert_eq!(s.duel().entity_zone(ally) == Some(site), take);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn skyward_strike_moves_below_level_six_and_only_stuns_at_six() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for level in [5, 6] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let other = put(&mut g, "daring-poro", B, SeatZone::Base);
        let card = put(&mut g, "skyward-strike", A, SeatZone::Hand);
        g.resources.set(A, xp(&g), level).unwrap();
        let mut s = Session::new(g);
        cast(&mut s, card);
        select(&mut s, enemy);
        if level == 6 {
            assert!(candidates(&mut s).contains(&other));
            select(&mut s, other)
        } else {
            choose(&mut s, |a| a.subject.is_none())
        }
        choose_zone(&mut s, site);
        settle(&mut s);
        assert_stunned(s.duel(), other, level == 6);
        assert_eq!(s.duel().entity_zone(enemy), Some(site));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn stormbringer_damages_only_enemies_before_moving_the_base_unit() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let ally = put(&mut g, "veteran-poro", A, SeatZone::Base);
    let target = place(&mut g, "riftbound:corrupted-dragon", B, site);
    let remote = put(&mut g, "corrupted-dragon", B, SeatZone::Base);
    let friend = place(&mut g, "riftbound:corrupted-dragon", A, site);
    let card = put(&mut g, "stormbringer", A, SeatZone::Hand);
    let amount = might(&g, ally);
    let mut s = Session::new(g);
    cast(&mut s, card);
    choose_zone(&mut s, site);
    assert_eq!(candidates(&mut s), [ally]);
    select(&mut s, ally);
    settle(&mut s);
    assert_eq!(damage(s.duel(), target), amount);
    assert_eq!(damage(s.duel(), friend) + damage(s.duel(), remote), 0);
    assert_eq!(s.duel().entity_zone(ally), Some(site));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn stare_down_compares_strictly_only_in_chosen_zone_and_gains_experience() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let [site, other] = g.zones().fields;
    let ally = put(&mut g, "corrupted-dragon", A, SeatZone::Base);
    let small = place(&mut g, "riftbound:daring-poro", B, site);
    let equal = place(&mut g, "riftbound:corrupted-dragon", B, site);
    let remote = place(&mut g, "riftbound:daring-poro", B, other);
    let card = put(&mut g, "stare-down", A, SeatZone::Hand);
    let before = g.resources.amount(A, xp(&g)).unwrap();
    let mut s = Session::new(g);
    cast(&mut s, card);
    choose_zone(&mut s, site);
    select(&mut s, ally);
    settle(&mut s);
    let g = s.duel();
    assert_eq!(g.entity_zone(small), g.zones().owned(B, SeatZone::Base));
    assert_eq!(g.entity_zone(equal), Some(site));
    assert_eq!(g.entity_zone(remote), Some(other));
    assert_eq!(g.resources.amount(A, xp(g)), Some(before + 1));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn cataclysm_only_offers_occupied_enemy_fields_and_locks_only_the_opponent() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    g.fields[0].controller = Some(B);
    g.sync_site_controllers();
    let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
    place(&mut g, "riftbound:corrupted-dragon", B, site);
    let target = field(&g, site);
    let card = put(&mut g, "cataclysm", A, SeatZone::Hand);
    let mut s = Session::new(g);
    cast(&mut s, card);
    select(&mut s, ally);
    assert_eq!(candidates(&mut s), [target]);
    select(&mut s, target);
    settle(&mut s);
    assert_eq!(s.duel().facts.spell_locks, [false, true]);
    assert_eq!(s.duel().entity_zone(ally), Some(site));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn effect_move_can_decline_an_affordable_fee_without_losing_independent_effects() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:gravity-field", B, site);
        let ally = place(&mut g, "riftbound:veteran-poro", A, site);
        place(&mut g, "riftbound:daring-poro", A, site);
        let strength = might(&g, ally);
        let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
        let base = g.entity_zone(enemy);
        let card = put(&mut g, "shadow-dash", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, card);
        choose_zone(&mut s, site);
        select(&mut s, enemy);
        assert_eq!(settle(&mut s).phase, SessionPhase::Effect);
        let cost = |g: &Game<'_>| {
            (
                g.resources.amount(A, g.rules.runes.energy()).unwrap(),
                crate::resources::RuneDomain::ALL
                    .into_iter()
                    .map(|d| g.resources.amount(A, g.rules.runes.power(d)).unwrap())
                    .sum::<u32>(),
            )
        };
        let (energy, power) = cost(s.duel());
        choose(&mut s, |c| c.aux == u16::from(!pay));
        settle(&mut s);
        assert_eq!(
            s.duel().entity_zone(enemy),
            if pay { Some(site) } else { base }
        );
        assert_eq!(
            cost(s.duel()),
            (energy - u32::from(pay), power - u32::from(pay))
        );
        assert_eq!(might(s.duel(), ally), strength + 1);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn shadow_dash_uses_both_routes_and_counts_exactly_two_allies() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (count, origin) in [
        (1, SeatZone::Hand),
        (2, SeatZone::Hand),
        (2, SeatZone::Trash),
        (3, SeatZone::Trash),
    ] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        let allies = (0..count)
            .map(|_| place(&mut g, "riftbound:veteran-poro", A, site))
            .collect::<Vec<_>>();
        let before = might(&g, allies[0]);
        let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
        let card = put(&mut g, "shadow-dash", A, origin);
        let mut s = Session::new(g);
        cast(&mut s, card);
        assert_eq!(candidates(&mut s).len(), 1);
        choose_zone(&mut s, site);
        select(&mut s, enemy);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(g.entity_zone(enemy), Some(site));
        assert!(
            allies
                .iter()
                .all(|&u| might(g, u) == before + i32::from(count == 2))
        );
        let after = g.world().bind_entity(card.entity).unwrap();
        assert_eq!(
            g.entity_zone(after),
            g.zones().owned(
                A,
                if origin == SeatZone::Trash {
                    SeatZone::Banish
                } else {
                    SeatZone::Trash
                }
            )
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn void_assault_locks_both_destinations_and_the_first_mover_is_attacker() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for same in [false, true] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let card = put(&mut g, "void-assault", A, SeatZone::Hand);
        let mut s = Session::new(g);
        cast(&mut s, card);
        select(&mut s, ally);
        select(&mut s, enemy);
        choose_zone(&mut s, site);
        choose_zone(&mut s, if same { site } else { other });
        settle(&mut s);
        assert_eq!(s.duel().entity_zone(ally), Some(site));
        assert_eq!(
            s.duel().entity_zone(enemy),
            Some(if same { site } else { other })
        );
        if same {
            assert_eq!(s.duel().turn.priority().showdown().unwrap().attacker, A);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn tricksy_tentacles_shares_an_eight_might_budget_and_one_destination() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for to_base in [true, false] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let target = if to_base {
            g.zones().owned(B, SeatZone::Base).unwrap()
        } else {
            other
        };
        let group = (0..5)
            .map(|_| place(&mut g, "riftbound:veteran-poro", B, site))
            .collect::<Vec<_>>();
        place(&mut g, "riftbound:daring-poro", A, site);
        place(&mut g, "riftbound:daring-poro", B, target);
        let card = put(&mut g, "tricksy-tentacles", A, SeatZone::Hand);
        let n = 8 / might(&g, group[0]) as usize;
        assert!((1..group.len()).contains(&n));
        let mut s = Session::new(g);
        cast(&mut s, card);
        choose_zone(&mut s, target);
        assert_eq!(candidates(&mut s), group);
        let req = next(&mut s);
        let picks = |n: u16| SessionInput::Set((0..n).collect());
        assert_eq!(
            s.observe(A)
                .unwrap()
                .spell_target_budget()
                .unwrap()
                .max_total_stat,
            8
        );
        assert!(s.submit(A, req.request, &picks(n as u16 + 1)).is_err());
        submit(&mut s, picks(n as u16));
        settle(&mut s);
        for (i, u) in group.into_iter().enumerate() {
            assert_eq!(
                s.duel().entity_zone(u),
                Some(if i < n { target } else { site })
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn dragons_rage_needs_another_enemy_at_the_landing_site() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let mover = put(&mut g, "veteran-poro", B, SeatZone::Base);
    put(&mut g, "daring-poro", B, SeatZone::Base);
    let card = put(&mut g, "dragon-s-rage", A, SeatZone::Hand);
    let mut s = Session::new(g);
    cast(&mut s, card);
    select(&mut s, mover);
    choose_zone(&mut s, site);
    let prompt = settle(&mut s);
    assert!(matches!(
        prompt.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ));
    assert_eq!(s.duel().entity_zone(mover), Some(site));
    assert_eq!(damage(s.duel(), mover), 0);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn dragons_rage_opens_a_reflexive_exchange_only_at_the_destination() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let mover = put(&mut g, "veteran-poro", B, SeatZone::Base);
    let enemy = place(&mut g, "riftbound:corrupted-dragon", B, site);
    place(&mut g, "riftbound:daring-poro", A, site);
    put(&mut g, "daring-poro", B, SeatZone::Base);
    let card = put(&mut g, "dragon-s-rage", A, SeatZone::Hand);
    let expected = might(&g, mover);
    let mut s = Session::new(g);
    cast(&mut s, card);
    select(&mut s, mover);
    choose_zone(&mut s, site);
    settle(&mut s);
    assert_eq!(s.duel().entity_zone(mover), Some(site));
    assert_eq!(candidates(&mut s), [enemy]);
    select(&mut s, enemy);
    settle(&mut s);
    assert_eq!(damage(s.duel(), enemy), expected);
    assert!(
        !s.duel()
            .world()
            .same_object(mover, s.duel().world().bind_entity(mover.entity).unwrap())
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn bullet_time_chooses_payment_during_resolution_and_damages_only_local_enemies() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for amount in [0, 3] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let victims = [site, site, other]
            .map(|location| place(&mut g, "riftbound:corrupted-dragon", B, location));
        let friend = place(&mut g, "riftbound:corrupted-dragon", A, site);
        let card = put(&mut g, "bullet-time", A, SeatZone::Hand);
        let target = field(&g, site);
        let mut s = Session::new(g);
        cast(&mut s, card);
        select(&mut s, target);
        assert!(matches!(
            s.duel().turn.priority().window(),
            Window::SpellPriority(_)
        ));
        assert_eq!(settle(&mut s).phase, SessionPhase::Effect);
        let power = |g: &Game<'_>| {
            crate::resources::RuneDomain::ALL
                .into_iter()
                .map(|d| g.resources.amount(A, g.rules.runes.power(d)).unwrap())
                .sum::<u32>()
        };
        let before = power(s.duel());
        let req = next(&mut s);
        assert!(
            s.submit(A, req.request, &SessionInput::Option(600))
                .is_err()
        );
        choose(&mut s, |a| a.flags == 1 && a.aux == amount);
        settle(&mut s);
        assert_eq!(power(s.duel()), before - u32::from(amount));
        assert_eq!(
            victims.map(|u| damage(s.duel(), u)),
            [amount.into(), amount.into(), 0]
        );
        assert_eq!(damage(s.duel(), friend), 0);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mechanical_bandit_draws_a_tied_minimum_and_recycles_every_other_revealed_card() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (mine, theirs, win) in [
        ("daring-poro", "corrupted-dragon", true),
        ("veteran-poro", "veteran-poro", true),
        ("corrupted-dragon", "daring-poro", false),
    ] {
        let mut g = funded(&pack);
        advance_turn(&mut g, A);
        g.begin_ending(B).unwrap();
        g.finish_ending().unwrap();
        put(&mut g, "mechanical-bandit", A, SeatZone::Base);
        let [top, other] = [(A, mine), (B, theirs)].map(|(owner, name)| {
            let card = put(&mut g, name, owner, SeatZone::Trash);
            let zone = g.zones().owned(owner, SeatZone::Deck).unwrap();
            g.entry
                .world
                .move_entity(
                    card.entity,
                    Location { zone, slot: 0 },
                    IncarnationChange::Advance,
                )
                .unwrap();
            card.entity
        });
        let mut s = Session::new(g);
        settle(&mut s);
        let g = s.duel();
        for (id, owner, seat) in [
            (top, A, if win { SeatZone::Hand } else { SeatZone::Deck }),
            (other, B, SeatZone::Deck),
        ] {
            let location = g.world().locate(id).unwrap();
            assert_eq!(Some(location.zone), g.zones().owned(owner, seat));
            if seat == SeatZone::Deck {
                assert_ne!(location.slot, 0);
            }
        }
    }
}
