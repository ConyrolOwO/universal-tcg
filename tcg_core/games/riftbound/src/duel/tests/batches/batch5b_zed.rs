//! Optional deployment payments, banishment and the Shadow Clone attack.
use super::{batch5a_spells::*, *};
use crate::{resources::RuneDomain, turn::EXHAUSTED};
use batch4_burrow::{cards_at, zone};
const ZED: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/qingdao-sp-a-08-zed.json"
);
const CLONE: &str = "riftbound:shadow-clone";
const PORO: &str = "riftbound:daring-poro";

fn setup<'p>(pack: &PackView<'p>) -> Game<'p> {
    let mut game = setup_duel(pack, ZED);
    game.resources.set(A, game.rules.runes.energy(), 6).unwrap();
    game.resources
        .set(A, game.rules.runes.power(RuneDomain::Fury), 1)
        .unwrap();
    game
}

fn deploy(session: &mut Session<'_>, source: EntityRef) {
    next(session);
    let base = zone(session.duel(), SeatZone::Base);
    let handle = public_projection_tests::handle(session.duel(), A, source);
    choose(session, |c| {
        c.kind == PriorityActionKind::PlayUnit as u16
            && c.subject == Some(handle)
            && c.aux == u16::from(base.0)
    });
}

fn main_ability(session: &mut Session<'_>, master: EntityRef) -> Option<u16> {
    let req = next(session);
    assert_eq!(req.actor, A);
    let handle = public_projection_tests::handle(session.duel(), A, master);
    session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|c| {
            c.kind == PriorityActionKind::ActivateGear as u16 && c.subject == Some(handle)
        })
        .map(|i| i as u16)
}

fn submit(session: &mut Session<'_>, input: SessionInput) {
    let req = next(session);
    session.submit(req.actor, req.request, &input).unwrap();
}

fn empowered(game: &Game<'_>) -> i32 {
    let legend = cards_at(game, SeatZone::Legend)[0];
    game.counter(legend, game.rules.showdown_members.empowered_counter())
        .unwrap()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn zed_cannot_discard_himself_and_only_paid_entries_create_a_clone() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (from_champion, pay, empty) in [
        (false, false, true),
        (false, false, false),
        (false, true, false),
        (true, true, false),
    ] {
        let mut game = setup(&pack);
        let hand = zone(&game, SeatZone::Hand);
        if empty {
            for card in cards_at(&game, SeatZone::Hand) {
                game.entry.world.retire_entity(card).unwrap();
            }
        }
        let donor = cards_at(&game, SeatZone::Hand).first().copied();
        let zed = if from_champion {
            cards_at(&game, SeatZone::Champion)[0]
        } else {
            place(&mut game, "riftbound:zed-from-the-shadows", A, hand)
        };
        let site = game.zones().fields[0];
        place(&mut game, PORO, A, site);
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let mut session = Session::new(game);
        deploy(&mut session, zed);
        let req = next(&mut session);
        assert!(
            matches!(
                req.phase,
                SessionPhase::Priority(PriorityPrompt::DeploymentObject { .. })
            ),
            "{req:?}"
        );
        let forbidden = public_projection_tests::handle(session.duel(), A, zed);
        assert!(
            session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .all(|c| c.subject != Some(forbidden))
        );
        assert!(session.observe(B).unwrap().candidates().is_none());
        if pay {
            select(&mut session, donor.unwrap());
        } else {
            choose(&mut session, |c| c.subject.is_none());
        }
        let req = batch4_burrow::settle(&mut session);
        if pay {
            assert!(
                matches!(
                    req.phase,
                    SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
                ),
                "{req:?}"
            );
            let dest = if from_champion {
                site
            } else {
                zone(session.duel(), SeatZone::Base)
            };
            choose(&mut session, |c| c.aux == u16::from(dest.0));
            settle(&mut session);
            let token = *session.duel().zone_members(dest).unwrap().last().unwrap();
            assert_eq!(session.duel().is_token(token), Some(true));
            assert_eq!(
                session
                    .duel()
                    .derived_stat(token, pack_symbol(pack.body, "stat", "might").unwrap()),
                Some(0)
            );
            assert_eq!(
                session
                    .duel()
                    .world()
                    .locate(donor.unwrap().entity)
                    .unwrap()
                    .zone,
                zone(session.duel(), SeatZone::Trash)
            );
        } else {
            assert_eq!(cards_at(session.duel(), SeatZone::Base).len(), 1);
            assert!(cards_at(session.duel(), SeatZone::Trash).is_empty());
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gust_monk_pays_extra_energy_and_only_own_trash_empowers_the_legend() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (owner, pay) in [(A, false), (B, true), (A, true)] {
        let mut game = setup(&pack);
        let hand = zone(&game, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let trash = game.zones().owned(owner, SeatZone::Trash).unwrap();
        let target = place(&mut game, PORO, A, base);
        let fuel = place(&mut game, "riftbound:progress-day", owner, trash);
        let monk = place(&mut game, "riftbound:gust-monk", A, hand);
        let master = cards_at(&game, SeatZone::Legend)[0];
        let mut session = Session::new(game);
        assert!(main_ability(&mut session, master).is_none());
        deploy(&mut session, monk);
        let req = next(&mut session);
        assert!(
            matches!(
                req.phase,
                SessionPhase::Priority(PriorityPrompt::DeploymentPayment { .. })
            ),
            "{req:?}"
        );
        submit(&mut session, SessionInput::Option(u16::from(!pay)));
        batch4_burrow::settle(&mut session);
        if pay {
            select(&mut session, target);
            batch4_burrow::settle(&mut session);
            select(&mut session, fuel);
            settle(&mut session);
        }
        let game = session.duel();
        assert_eq!(batch4_burrow::balance(game)[0], 4 - u32::from(pay));
        assert_eq!(empowered(game), i32::from(pay && owner == A));
        let assault = pack_symbol(pack.body, "keyword", "Assault").unwrap();
        assert_eq!(
            game.view()
                .extra_keyword_amount(target, assault)
                .unwrap_or_default(),
            2 * u32::from(pay)
        );
        assert_eq!(
            game.world().locate(fuel.entity).unwrap().zone,
            if pay {
                game.zones().owned(owner, SeatZone::Banish).unwrap()
            } else {
                trash
            }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn master_disempowers_exhausts_and_discards_before_drawing_even_with_an_empty_hand() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for empty in [false, true] {
        let mut game = setup(&pack);
        let master = cards_at(&game, SeatZone::Legend)[0];
        if empty {
            for c in cards_at(&game, SeatZone::Hand) {
                game.entry.world.retire_entity(c).unwrap();
            }
        }
        let donor = cards_at(&game, SeatZone::Hand).first().copied();
        let top = cards_at(&game, SeatZone::Deck)[0];
        let trash = zone(&game, SeatZone::Trash);
        let a = place(&mut game, PORO, A, trash);
        let b = place(&mut game, PORO, A, trash);
        let banish = pack_symbol(pack.body, "zone", "banish").unwrap();
        game.return_to_owners(A, &[a, b], banish).unwrap();
        let mut session = Session::new(game);
        settle(&mut session);
        assert_eq!(empowered(session.duel()), 1);
        let i = main_ability(&mut session, master).unwrap();
        submit(&mut session, SessionInput::Option(i));
        assert_eq!(empowered(session.duel()), 0);
        assert_eq!(
            session
                .duel()
                .world()
                .resolve_entity(master)
                .unwrap()
                .orientation,
            EXHAUSTED
        );
        batch4_burrow::settle(&mut session);
        if let Some(c) = donor {
            assert!(session.observe(B).unwrap().candidates().is_none());
            select(&mut session, c);
            settle(&mut session);
            assert_eq!(session.duel().world().locate(c.entity).unwrap().zone, trash);
        }
        assert_eq!(
            session.duel().world().locate(top.entity).unwrap().zone,
            zone(session.duel(), SeatZone::Hand)
        );
        assert!(main_ability(&mut session, master).is_none());
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn attacking_clone_may_banish_only_a_friendly_unit_to_gain_four_assault() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (available, accept) in [(true, true), (true, false), (false, false)] {
        let mut game = setup(&pack);
        let site = game.zones().fields[0];
        let base = zone(&game, SeatZone::Base);
        let trash = zone(&game, SeatZone::Trash);
        let clone = place(&mut game, CLONE, A, base);
        let fuel = available.then(|| place(&mut game, PORO, A, trash));
        place(&mut game, "riftbound:progress-day", A, trash);
        place(&mut game, "riftbound:mountain-drake", B, site);
        game.fields[0].controller = Some(B);
        game.sync_site_controllers();
        let mut session = Session::new(game);
        choose(&mut session, |c| {
            c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
        });
        select(&mut session, clone);
        for _ in 0..8 {
            let request = next(&mut session);
            if request.phase == SessionPhase::Effect
                || matches!(
                    session.duel().turn.priority().window(),
                    Window::ShowdownFocus(_)
                )
            {
                break;
            }
            if request.phase == SessionPhase::TriggerOrder {
                choose(&mut session, |_| true);
            } else {
                pass(&mut session);
            }
        }
        let req = next(&mut session);
        if !matches!(
            session.duel().turn.priority().window(),
            Window::ShowdownFocus(_)
        ) {
            if accept {
                select(&mut session, fuel.unwrap());
            } else {
                submit(&mut session, SessionInput::Set(vec![]));
            }
            settle(&mut session);
        } else {
            assert!(!available, "{req:?}");
        }
        let game = session.duel();
        assert_eq!(empowered(game), i32::from(accept));
        assert_eq!(
            game.combat_roster()
                .unwrap()
                .iter()
                .find(|m| m.unit == clone)
                .unwrap()
                .might,
            if accept { 4 } else { 0 }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn smite_death_replacement_empowers_master_only_for_its_own_controller() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for caster in [A, B] {
        let mut game = setup(&pack);
        if caster == B {
            game.begin_ending(A).unwrap();
            game.finish_ending().unwrap();
            game.awaken(false).unwrap();
            game.finish_beginning().unwrap();
            game.channel(game.turn.base_channel_limit(), 0).unwrap();
            game.draw_for_turn().unwrap();
            game.finish_draw().unwrap();
        }
        game.resources
            .set(caster, game.rules.runes.energy(), 6)
            .unwrap();
        for domain in RuneDomain::ALL {
            game.resources
                .set(caster, game.rules.runes.power(domain), 2)
                .unwrap();
        }
        let site = game.zones().fields[0];
        let victim = place(&mut game, PORO, A, site);
        let hand = game.zones().owned(caster, SeatZone::Hand).unwrap();
        let smite = place(&mut game, "riftbound:smite", caster, hand);
        let mut session = Session::new(game);
        select(&mut session, smite);
        select(&mut session, victim);
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.world().locate(victim.entity).unwrap().zone,
            game.zones().owned(A, SeatZone::Banish).unwrap()
        );
        assert_eq!(empowered(game), i32::from(caster == A));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn battlefield_exchange_empowers_master_only_when_banishing_own_battlefield() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let relation = pack_symbol(pack.body, "relation", "site").unwrap();
    for owner in [A, B] {
        let mut game = setup(&pack);
        let zones = game.zones();
        let site = zones.fields[0];
        let legend_zone = zones.owned(A, SeatZone::Legend).unwrap();
        place(&mut game, "riftbound:green-father", A, legend_zone);
        let prior = game.entry.battlefields[0].card;
        game.entry.world.retire_entity(prior).unwrap();
        let original = place(
            &mut game,
            "riftbound:amateur-recital",
            owner,
            zones.battlefield_cards,
        );
        let definition = game.card_definition(original).unwrap();
        game.entry.battlefields[0] = crate::setup::SelectedBattlefield {
            site,
            card: original,
            definition,
        };
        game.facts
            .set_associated_zone(original, relation, Some(site));
        game.sync_site_controllers();
        let base = zone(&game, SeatZone::Base);
        let unit = place(&mut game, PORO, A, base);
        let mut session = Session::new(game);
        choose(&mut session, |c| {
            c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
        });
        select(&mut session, unit);
        for _ in 0..8 {
            let req = next(&mut session);
            if matches!(
                req.phase,
                SessionPhase::Priority(PriorityPrompt::BattlefieldExchangeElection { .. })
            ) {
                choose(&mut session, |c| c.kind == ACCEPT_BATTLEFIELD_EXCHANGE);
                break;
            }
            if req.phase == SessionPhase::TriggerOrder {
                choose(&mut session, |_| true);
            } else {
                pass(&mut session);
            }
        }
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.world().locate(original.entity).unwrap().zone,
            game.zones().owned(owner, SeatZone::Banish).unwrap()
        );
        assert_eq!(empowered(game), i32::from(owner == A));
    }
}
