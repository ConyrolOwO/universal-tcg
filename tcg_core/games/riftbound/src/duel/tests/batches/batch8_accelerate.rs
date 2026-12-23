//! Printed and granted Accelerate share the same paid deployment path.
use super::batch4_burrow::{A, Game, Session, next, zone};
use super::batch5b_ezreal::{candidates, put};
use super::batch6_units::{B, act, choose, fund, funded, might, select, settle};
use super::*;
use crate::{
    ballots::ACCELERATE, resources::RuneDomain, triggers::target_ballot::TriggerActionKind,
    turn::EXHAUSTED,
};

fn has_acceleration(session: &mut Session<'_>, unit: EntityRef) -> bool {
    next(session);
    let key = public_projection_tests::handle(session.duel(), A, unit);
    session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(|opt| {
            opt.subject == Some(key)
                && opt.kind == PriorityActionKind::PlayUnit as u16
                && opt.flags == ACCELERATE
        })
}

fn deploy(session: &mut Session<'_>, unit: EntityRef, accelerate: bool) -> EntityRef {
    next(session);
    let key = public_projection_tests::handle(session.duel(), A, unit);
    let base = zone(session.duel(), SeatZone::Base);
    choose(session, |opt| {
        opt.subject == Some(key)
            && opt.kind == PriorityActionKind::PlayUnit as u16
            && opt.flags == u16::from(accelerate) * ACCELERATE
            && opt.aux == u16::from(base.0)
    });
    settle(session);
    let game = session.duel();
    let entered = game.world().bind_entity(unit.entity).unwrap();
    assert_eq!(game.entity_zone(entered), Some(base));
    assert_eq!(
        game.world().resolve_entity(entered).unwrap().orientation,
        if accelerate { READY } else { EXHAUSTED }
    );
    entered
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn printed_acceleration_quotes_and_charges_once_with_independent_abilities() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, domain, energy, power) in [
        ("armed-assailant", RuneDomain::Fury, 6, 1),
        ("ekko-recurrent", RuneDomain::Mind, 5, 1),
        ("gearhead", RuneDomain::Mind, 5, 0),
        ("miss-fortune-captain", RuneDomain::Body, 5, 1),
        ("red-brambleback", RuneDomain::Fury, 4, 1),
        ("sivir-mercenary", RuneDomain::Chaos, 4, 1),
    ] {
        let mut game = funded(&pack);
        let unit = put(&mut game, slug, A, SeatZone::Hand);
        let gear = put(&mut game, "b-f-sword", A, SeatZone::Base);
        let color = game.rules.runes.power(domain);
        for accelerate in [false, true] {
            let mut s = Session::new(game.clone());
            assert!(has_acceleration(&mut s, unit), "{slug}");
            let entered = deploy(&mut s, unit, accelerate);
            if slug == "armed-assailant" {
                choose(&mut s, |o| {
                    o.kind
                        == if accelerate {
                            TriggerActionKind::Accept
                        } else {
                            TriggerActionKind::Decline
                        } as u16
                });
                if accelerate {
                    select(&mut s, gear);
                }
                settle(&mut s);
                assert_eq!(might(s.duel(), entered), if accelerate { 9 } else { 6 });
            }
            if slug == "sivir-mercenary" {
                let ganking = pack_symbol(s.duel().pack, "keyword", "Ganking").unwrap();
                assert_eq!(might(s.duel(), entered), if accelerate { 6 } else { 4 });
                assert_eq!(s.duel().has_keyword(entered, ganking), Some(accelerate));
            }
            let game = s.duel();
            assert_eq!(
                game.resources.amount(A, game.rules.runes.energy()),
                Some(20 - energy - u32::from(accelerate)),
                "{slug}"
            );
            assert_eq!(
                game.resources.amount(A, color),
                Some(4 - power - u32::from(accelerate)),
                "{slug}"
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gearhead_doubles_only_attached_printed_bonuses() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let unit = put(&mut game, "gearhead", A, SeatZone::Base);
    let other = put(&mut game, "daring-poro", A, SeatZone::Base);
    let swords = [0, 1].map(|_| put(&mut game, "b-f-sword", A, SeatZone::Base));
    let mut s = Session::new(game);
    for (gear, host, expected) in [(swords[0], unit, 9), (swords[1], other, 9)] {
        act(&mut s, gear, PriorityActionKind::ActivateGear, None);
        select(&mut s, host);
        settle(&mut s);
        assert_eq!(might(s.duel(), unit), expected);
    }
}

fn conquer(game: &mut Game<'_>, site: ZoneId) {
    game.fields[0].controller = Some(A);
    game.sync_site_controllers();
    let policy = session::score_policy(game);
    game.score(
        BattlefieldScore {
            actor: A,
            site,
            kind: UnitScoringKind::Conquer,
        },
        policy,
    )
    .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn red_brambleback_copies_only_its_controllers_conquests_here() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for local in [false, true] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        let source = game.zones().fields[usize::from(!local)];
        let red = place(&mut game, "riftbound:red-brambleback", A, source);
        let ally = place(&mut game, "riftbound:daring-poro", A, site);
        let before = might(&game, ally);
        conquer(&mut game, site);
        let mut s = Session::new(game);
        settle(&mut s);
        if local {
            select(&mut s, ally);
            settle(&mut s);
            select(&mut s, red);
            settle(&mut s);
            assert_eq!(might(s.duel(), red), 5);
        }
        assert_eq!(might(s.duel(), ally), before + i32::from(local));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn hideout_consumes_the_next_play_even_when_the_player_skips_the_price() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let deck = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
    );
    let id = setup_duel(&pack, deck).entry.battlefields[0].definition;
    let printed = pack.body.cards[id.0 as usize].card_id.to_native();
    let mut game = setup_duel(
        &pack,
        &deck.replace(
            pack.body.strings[printed as usize].as_str(),
            "riftbound:firelights-hideout",
        ),
    );
    fund(&mut game);
    let site = game.zones().fields[0];
    place(&mut game, "riftbound:veteran-poro", A, site);
    let first = put(&mut game, "veteran-poro", A, SeatZone::Hand);
    let second = put(&mut game, "daring-poro", A, SeatZone::Hand);
    assert!(!has_acceleration(&mut Session::new(game.clone()), first));
    conquer(&mut game, site);
    for pay in [true, false] {
        let mut s = Session::new(game.clone());
        settle(&mut s);
        assert!(has_acceleration(&mut s, first));
        deploy(&mut s, first, pay);
        assert!(!has_acceleration(&mut s, second));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn miss_fortune_readies_only_another_exhausted_object_on_the_first_move() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let unit = put(&mut game, "miss-fortune-captain", A, SeatZone::Base);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let foe = put(&mut game, "daring-poro", B, SeatZone::Base);
    game.entry
        .world
        .set_orientation(ally.entity, EXHAUSTED)
        .unwrap();
    let field = game.zones().fields[0];
    let mut s = Session::new(game);
    choose(&mut s, |o| {
        o.kind == PriorityActionKind::Move as u16 && o.aux == u16::from(field.0)
    });
    select(&mut s, unit);
    settle(&mut s);
    choose(&mut s, |o| o.kind == TriggerActionKind::Accept as u16);
    let offered = candidates(&mut s);
    assert!(offered.contains(&ally) && !offered.contains(&unit) && !offered.contains(&foe));
    select(&mut s, ally);
    settle(&mut s);
    assert_eq!(
        s.duel().world().resolve_entity(ally).unwrap().orientation,
        READY
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ekko_recycles_the_departing_copy_as_cost_and_readies_friendly_runes() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let unit = put(&mut game, "ekko-recurrent", A, SeatZone::Base);
    let other = put(&mut game, "ekko-recurrent", A, SeatZone::Trash);
    let kill = put(&mut game, "vengeance", A, SeatZone::Hand);
    let runes = [A, B].map(|seat| put(&mut game, "mind-rune", seat, SeatZone::Runes));
    for rune in runes {
        game.entry
            .world
            .set_orientation(rune.entity, EXHAUSTED)
            .unwrap();
    }
    let mut s = Session::new(game);
    act(&mut s, kill, PriorityActionKind::PlaySpell, None);
    settle(&mut s);
    select(&mut s, unit);
    settle(&mut s);
    let game = s.duel();
    assert_eq!(
        game.world().locate(unit.entity).unwrap().zone,
        zone(game, SeatZone::Deck)
    );
    assert_eq!(game.entity_zone(other), Some(zone(game, SeatZone::Trash)));
    for (rune, expected) in runes.into_iter().zip([READY, EXHAUSTED]) {
        assert_eq!(
            game.world().resolve_entity(rune).unwrap().orientation,
            expected
        );
    }
}
