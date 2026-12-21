//! Completed plays, scoped permissions and choices through the actual session.
use super::batch4_burrow::{A, Game, Session, cards_at, destination, next, zone};
use super::batch5b_ezreal::{put, submit};
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::batch8_entry::{deploy, pose};
use super::*;
use crate::{ballots::GEAR_WAIVE_ENERGY, resources::RuneDomain, turn::EXHAUSTED};

fn prices(s: &mut Session<'_>, card: EntityRef) -> Vec<u16> {
    next(s);
    let handle = public_projection_tests::handle(s.duel(), A, card);
    s.observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|o| o.subject == Some(handle) && o.kind == PriorityActionKind::PlayGear as u16)
        .map(|o| o.flags)
        .collect()
}

fn power(game: &Game<'_>) -> u32 {
    RuneDomain::ALL
        .into_iter()
        .map(|d| game.resources.amount(A, game.rules.runes.power(d)).unwrap())
        .sum()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn jayce_requires_a_sacrifice_then_waives_energy_once_but_keeps_power() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let jayce = put(&mut game, "jayce-man-of-progress", A, SeatZone::Hand);
    let gear = put(&mut game, "cloth-armor", A, SeatZone::Base);
    let paid = put(&mut game, "vanguard-armory", A, SeatZone::Hand);
    let expensive = put(&mut game, "resplendent-rostrum", A, SeatZone::Hand);
    let spare = put(&mut game, "ravenborn-tome", A, SeatZone::Hand);
    let base = zone(&game, SeatZone::Base);
    for pay in [false, true] {
        let mut s = Session::new(game.clone());
        act(&mut s, jayce, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut s);
        choose(&mut s, |o| {
            o.kind
                == if pay {
                    trigger_fee::PAY_TRIGGER_FEE
                } else {
                    trigger_fee::SKIP_TRIGGER_FEE
                }
        });
        if pay {
            select(&mut s, gear);
        }
        settle(&mut s);
        assert_eq!(s.duel().is_live(gear), !pay);
        assert_eq!(prices(&mut s, expensive), [0]);
        assert_eq!(prices(&mut s, paid).contains(&GEAR_WAIVE_ENERGY), pay);
        if !pay {
            continue;
        }
        let before = power(s.duel());
        let handle = public_projection_tests::handle(s.duel(), A, paid);
        choose(&mut s, |o| {
            o.flags == GEAR_WAIVE_ENERGY && o.subject == Some(handle)
        });
        settle(&mut s);
        // The deck's legend sees printed seven even though the payment was waived.
        choose(&mut s, |o| o.kind == trigger_fee::SKIP_TRIGGER_FEE);
        settle(&mut s);
        assert_eq!(
            s.duel().resources.amount(A, game.rules.runes.energy()),
            Some(16)
        );
        assert_eq!(power(s.duel()), before - 1);
        assert_eq!(prices(&mut s, spare), [0]);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn titanic_shrine_compares_every_unit_including_enemy_ties_and_must_exhaust() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (enemy, ready, draw) in [
        ("recruit", true, true),
        ("veteran-poro", true, false),
        ("recruit", false, false),
    ] {
        let mut game = funded(&pack);
        let shrine = put(&mut game, "titanic-shrine", A, SeatZone::Base);
        if !ready {
            game.entry
                .world
                .set_orientation(shrine.entity, EXHAUSTED)
                .unwrap();
        }
        let field = game.zones().fields[1];
        place(&mut game, &format!("riftbound:{enemy}"), B, field);
        let unit = put(&mut game, "veteran-poro", A, SeatZone::Hand);
        let hand = cards_at(&game, SeatZone::Hand).len();
        let mut s = Session::new(game);
        deploy(&mut s, unit);
        settle(&mut s);
        assert_eq!(pose(s.duel(), shrine) == EXHAUSTED, draw || !ready);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            hand - 1 + usize::from(draw)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn lillia_tracks_played_tokens_and_grants_tank_only_to_her_controllers_tokens() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let lillia = put(&mut game, "lillia-protector-of-dreams", A, SeatZone::Base);
    let field = game.zones().fields[0];
    let ally = place(&mut game, "riftbound:recruit", A, field);
    let enemy = put(&mut game, "recruit", B, SeatZone::Base);
    let spell = put(&mut game, "guards", A, SeatZone::Hand);
    let base = zone(&game, SeatZone::Base);
    let mut s = Session::new(game);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    if matches!(
        settle(&mut s).phase,
        SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
    ) {
        choose(&mut s, |o| o.aux == u16::from(base.0));
        settle(&mut s);
    }
    choose(&mut s, |o| o.kind == trigger_fee::SKIP_TRIGGER_FEE);
    settle(&mut s);
    assert_eq!(might(s.duel(), lillia), 5);
    let tank = pack_symbol(pack.body, "keyword", "Tank").unwrap();
    for (object, expected) in [(ally, true), (enemy, false), (lillia, false)] {
        assert_eq!(s.duel().has_keyword(object, tank), Some(expected));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ravenborn_tome_consumes_on_the_first_spell_even_when_it_deals_no_damage() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for draw_first in [true, false] {
        let mut game = funded(&pack);
        let tome = put(&mut game, "ravenborn-tome", A, SeatZone::Base);
        let damage = put(&mut game, "incinerate", A, SeatZone::Hand);
        let draw = put(&mut game, "consult-the-past", A, SeatZone::Hand);
        let field = game.zones().fields[0];
        let enemy = place(&mut game, "riftbound:tryndamere-barbarian", B, field);
        let mut s = Session::new(game);
        act(&mut s, tome, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(pose(s.duel(), tome), EXHAUSTED);
        if draw_first {
            act(&mut s, draw, PriorityActionKind::PlaySpell, None);
            settle(&mut s);
        }
        act(&mut s, damage, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(
            s.duel()
                .counter(enemy, s.duel().rules.combat.damage_counter()),
            Some(if draw_first { 2 } else { 3 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn transpositionist_uses_the_returned_units_might_and_requires_strictly_less() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let source = put(&mut game, "transpositionist", A, SeatZone::Base);
    let ally = put(&mut game, "combat-chef", A, SeatZone::Base);
    let equal = put(&mut game, "combat-chef", A, SeatZone::Hand);
    let smaller = put(&mut game, "gearhead", A, SeatZone::Hand);
    let before = power(&game);
    let mut s = Session::new(game);
    act(&mut s, source, PriorityActionKind::ActivateGear, None);
    select(&mut s, ally);
    settle(&mut s);
    let handle = public_projection_tests::handle(s.duel(), A, equal);
    assert!(
        !s.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .any(|o| o.subject == Some(handle))
    );
    select(&mut s, smaller);
    destination(&mut s, false);
    let g = s.duel();
    assert_eq!(
        g.world().locate(ally.entity).unwrap().zone,
        zone(g, SeatZone::Hand)
    );
    assert_eq!(
        g.world().locate(smaller.entity).unwrap().zone,
        zone(g, SeatZone::Base)
    );
    assert_eq!(power(g), before - 1);
    assert_eq!(g.resources.amount(A, g.rules.runes.energy()), Some(20));
    assert_eq!(pose(g, source), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn exemplar_pays_only_for_deploy_and_moves_to_the_played_battlefield() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let legend = put(&mut game, "exemplar-of-demacia", A, SeatZone::Legend);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let field = game.zones().fields[0];
    place(&mut game, "riftbound:veteran-poro", A, field);
    game.fields[0].controller = Some(A);
    game.sync_site_controllers();
    let gear = put(&mut game, "resource-extractor", A, SeatZone::Hand);
    for pay in [false, true] {
        let mut s = Session::new(game.clone());
        act(&mut s, gear, PriorityActionKind::PlayGear, Some(field));
        settle(&mut s);
        let before = power(s.duel());
        choose(&mut s, |o| {
            o.kind
                == if pay {
                    trigger_fee::PAY_TRIGGER_FEE
                } else {
                    trigger_fee::SKIP_TRIGGER_FEE
                }
        });
        if pay {
            select(&mut s, ally);
        }
        settle(&mut s);
        assert_eq!(s.duel().entity_zone(ally) == Some(field), pay);
        assert_eq!(power(s.duel()), before - u32::from(pay));
        assert_eq!(pose(s.duel(), legend) == EXHAUSTED, pay);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn virtuoso_counts_only_paid_spells_bound_to_this_legend_and_cashout_is_exact() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    put(&mut game, "virtuoso", A, SeatZone::Legend);
    let unbound = put(&mut game, "consult-the-past", A, SeatZone::Banish);
    let spells = [0; 5].map(|_| put(&mut game, "consult-the-past", A, SeatZone::Hand));
    let runes = cards_at(&game, SeatZone::Runes).len();
    let hand = cards_at(&game, SeatZone::Hand).len();
    game.facts.grant_next_card_discount(A, 1, 0);
    let mut s = Session::new(game);
    for (index, spell) in spells.into_iter().enumerate() {
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        let request = settle(&mut s);
        assert_eq!(
            matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
            ),
            index > 0
        );
        if index > 0 {
            submit(&mut s, SessionInput::Option(0));
            settle(&mut s);
        }
        assert_eq!(cards_at(s.duel(), SeatZone::Banish).len(), 1 + index % 4);
        assert!(s.duel().is_live(unbound));
    }
    let current_runes = cards_at(s.duel(), SeatZone::Runes);
    assert_eq!(current_runes.len(), runes + 4);
    assert!(
        current_runes[runes..]
            .iter()
            .all(|&rune| pose(s.duel(), rune) == READY)
    );
    assert_eq!(cards_at(s.duel(), SeatZone::Hand).len(), hand + 6);
}
