//! Targeted play triggers and public deck inspection by movement.
use super::batch4_burrow::{A, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::*;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn solari_chief_stuns_only_an_enemy_then_destroys_it_on_a_second_play() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let base = zone(&game, SeatZone::Base);
    put(&mut game, "veteran-poro", A, SeatZone::Base);
    let [first, second] = [0, 1].map(|_| put(&mut game, "solari-chief", A, SeatZone::Hand));
    let enemy = put(&mut game, "veteran-poro", B, SeatZone::Base);
    let mut session = Session::new(game);
    for chief in [first, second] {
        act(
            &mut session,
            chief,
            PriorityActionKind::PlayUnit,
            Some(base),
        );
        settle(&mut session);
        assert_eq!(candidates(&mut session), vec![enemy]);
        select(&mut session, enemy);
        settle(&mut session);
        if chief == first {
            assert_eq!(session.duel().can_assign_combat_damage(enemy), Some(false));
        }
    }
    let game = session.duel();
    assert_eq!(
        game.world().locate(enemy.entity).unwrap().zone,
        game.zones().owned(B, SeatZone::Trash).unwrap()
    );
}

fn destinations(session: &mut Session<'_>, source: EntityRef) -> Vec<u16> {
    next(session);
    let handle = public_projection_tests::handle(session.duel(), A, source);
    session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|c| c.kind == PriorityActionKind::PlayUnit as u16 && c.subject == Some(handle))
        .map(|c| c.aux)
        .collect()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ocean_drake_can_enter_an_open_site_but_returns_only_a_non_dragon_if_chosen() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for accept in [false, true] {
        let mut game = batch5b_ezreal::fixture(&pack);
        let [open, occupied] = game.zones().fields;
        let drake = put(&mut game, "ocean-drake", A, SeatZone::Hand);
        let target = put(&mut game, "veteran-poro", B, SeatZone::Base);
        place(&mut game, "riftbound:mountain-drake", B, occupied);
        game.fields[1].controller = Some(B);
        game.sync_site_controllers();
        let mut session = Session::new(game);
        let sites = destinations(&mut session, drake);
        assert!(sites.contains(&u16::from(open.0)));
        assert!(!sites.contains(&u16::from(occupied.0)));
        act(
            &mut session,
            drake,
            PriorityActionKind::PlayUnit,
            Some(open),
        );
        settle(&mut session);
        assert_eq!(candidates(&mut session), vec![target]);
        if accept {
            select(&mut session, target);
        } else {
            submit(&mut session, SessionInput::Set(vec![]));
        }
        settle(&mut session);
        let game = session.duel();
        let expected = if accept {
            SeatZone::Hand
        } else {
            SeatZone::Base
        };
        assert_eq!(
            game.world().locate(target.entity).unwrap().zone,
            game.zones().owned(B, expected).unwrap(),
            "accept={accept} chain={:?}",
            game.turn.priority().window()
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn morgana_ambush_requires_a_local_ally_and_uses_marked_damage() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for damage in [0, 2] {
        let mut game = funded(&pack);
        let [site, other] = game.zones().fields;
        let spell = put(&mut game, "cannon-barrage", A, SeatZone::Hand);
        let morgana = put(&mut game, "morgana-vindictive", A, SeatZone::Hand);
        place(&mut game, "riftbound:veteran-poro", A, site);
        let enemy = place(&mut game, "riftbound:mountain-drake", B, other);
        let counter = game.rules.combat.damage_counter();
        game.facts.set_counter(enemy, counter, damage);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(destinations(&mut session, morgana), vec![u16::from(site.0)]);
        act(
            &mut session,
            morgana,
            PriorityActionKind::PlayUnit,
            Some(site),
        );
        settle(&mut session);
        select(&mut session, enemy);
        settle(&mut session);
        assert_eq!(session.duel().counter(enemy, counter), Some(2 * damage));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn pakaa_reveals_and_draws_a_unit_or_trashes_a_nonunit_for_might() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, unit) in [("veteran-poro", true), ("ki-burst", false)] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        place(&mut game, "riftbound:veteran-poro", A, site);
        let source = put(&mut game, "pakaa-protector", A, SeatZone::Base);
        for card in cards_at(&game, SeatZone::Deck) {
            game.entry.world.retire_entity(card).unwrap();
        }
        let top = put(&mut game, slug, A, SeatZone::Deck);
        let definition = game.card_definition(top).unwrap();
        let mut session = Session::new(game);
        choose(&mut session, |a| {
            a.kind == PriorityActionKind::Move as u16 && a.aux == u16::from(site.0)
        });
        select(&mut session, source);
        settle(&mut session);
        let game = session.duel();
        let destination = if unit {
            SeatZone::Hand
        } else {
            SeatZone::Trash
        };
        assert_eq!(
            game.world().locate(top.entity).unwrap().zone,
            zone(game, destination)
        );
        assert_eq!(might(game, source), if unit { 4 } else { 6 });
        assert!(game.information_events.iter().any(|event|matches!(event, InformationEvent::InspectedDeckCardRevealed{player:A,card,..} if *card == definition)));
    }
}
