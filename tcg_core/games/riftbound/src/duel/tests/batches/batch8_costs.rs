//! Object and resource costs on the signed V136 candidate archive.

use super::batch4_burrow::{A, Game, Session, next, zone};
use super::batch5a_spells::offered;
use super::batch5b_ezreal::{candidates, put};
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::*;
use crate::{ballots::ACCELERATE, resources::RuneDomain, turn::EXHAUSTED};

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn drag_under_prices_origin_and_never_offers_a_base_target() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for replay in [false, true] {
        let mut game = funded(&pack);
        let spell = put(
            &mut game,
            "drag-under",
            A,
            if replay {
                SeatZone::Trash
            } else {
                SeatZone::Hand
            },
        );
        put(&mut game, "daring-poro", B, SeatZone::Base);
        if replay {
            game.facts.temporary_flow.insert((A, spell));
        }
        assert!(!offered(&mut Session::new(game.clone()), spell));
        let target = on_field(&mut game, "daring-poro", B);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(candidates(&mut session), vec![target]);
        select(&mut session, target);
        assert_eq!(energy(session.duel()), if replay { 17 } else { 15 });
        settle(&mut session);
        assert_eq!(
            card_zone(session.duel(), target),
            session.duel().zones().owned(B, SeatZone::Trash).unwrap()
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn wallop_waiver_and_guardian_ready_price_after_first_spell() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut game = funded(&pack);
        let spell = put(&mut game, "wallop", A, SeatZone::Hand);
        let guardian = put(&mut game, "crescent-guardian", A, SeatZone::Hand);
        let donor = buffed(&mut game);
        let target = put(&mut game, "daring-poro", B, SeatZone::Base);
        game.entry
            .world
            .set_orientation(target.entity, EXHAUSTED)
            .unwrap();
        let mut session = Session::new(game);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, guardian);
        assert!(
            !session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.subject == Some(handle) && c.flags & ACCELERATE != 0)
        );
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        if pay {
            select(&mut session, donor);
        } else {
            submit_set(&mut session, vec![]);
        }
        select(&mut session, target);
        settle(&mut session);
        let game = session.duel();
        assert_eq!(energy(game), if pay { 20 } else { 18 });
        assert_eq!(has_buff(game, donor), !pay);
        assert_eq!(
            game.world().resolve_entity(target).unwrap().orientation,
            READY
        );
        let handle = public_projection_tests::handle(game, A, guardian);
        choose(&mut session, |c| {
            c.subject == Some(handle)
                && c.kind == PriorityActionKind::PlayUnit as u16
                && (c.flags & ACCELERATE != 0) == pay
        });
        settle(&mut session);
        let game = session.duel();
        let live = game.world().bind_entity(guardian.entity).unwrap();
        assert_eq!(
            game.world().resolve_entity(live).unwrap().orientation == READY,
            pay
        );
        assert_eq!(
            game.resources
                .amount(A, game.rules.runes.power(RuneDomain::Chaos)),
            Some(4 - u32::from(pay))
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn wildclaw_shaman_spends_a_buff_only_after_trigger_acceptance() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut game = funded(&pack);
        let source = put(&mut game, "wildclaw-shaman", A, SeatZone::Hand);
        let donor = buffed(&mut game);
        let mut session = Session::new(game);
        play(&mut session, source);
        settle(&mut session);
        assert!(has_buff(session.duel(), donor));
        if pay {
            select(&mut session, donor);
        } else {
            choose(&mut session, |c| c.kind == trigger_fee::SKIP_TRIGGER_FEE);
        }
        settle(&mut session);
        let game = session.duel();
        let live = game.world().bind_entity(source.entity).unwrap();
        assert_eq!(has_buff(game, donor), !pay);
        assert_eq!(has_buff(game, live), pay);
        assert_eq!(
            game.world().resolve_entity(live).unwrap().orientation == READY,
            pay
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn bard_exhausts_only_own_ready_legend_and_moves_to_an_open_field() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut game = funded(&pack);
        let legend = game.zone_members(zone(&game, SeatZone::Legend)).unwrap()[0];
        let source = put(&mut game, "bard-mercurial", A, SeatZone::Hand);
        let donor = put(&mut game, "daring-poro", A, SeatZone::Base);
        on_field(&mut game, "daring-poro", B);
        let destination = game.entry.battlefields[1].card;
        let mut session = Session::new(game);
        play(&mut session, source);
        if pay {
            select(&mut session, legend);
        } else {
            choose(&mut session, |c| c.subject.is_none());
        }
        assert_eq!(
            session
                .duel()
                .world()
                .resolve_entity(legend)
                .unwrap()
                .orientation
                == EXHAUSTED,
            pay
        );
        settle(&mut session);
        if pay {
            select(&mut session, donor);
            settle(&mut session);
            assert_eq!(candidates(&mut session), vec![destination]);
            select(&mut session, destination);
            settle(&mut session);
        }
        let game = session.duel();
        assert_eq!(
            card_zone(game, donor),
            if pay {
                game.zones().fields[1]
            } else {
                zone(game, SeatZone::Base)
            }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn immediate_resource_action_exhausts_and_destroys_friendly_unit_or_gear() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for donor in ["daring-poro", "mask-of-foresight", "malzahar-fanatic"] {
        let mut game = funded(&pack);
        let power = tcg_core::play::ResourceId(
            pack_symbol(game.pack, "resource", "power_wild").unwrap() as u8,
        );
        let source = put(&mut game, "malzahar-fanatic", A, SeatZone::Base);
        let target = if donor == "malzahar-fanatic" {
            source
        } else {
            put(&mut game, donor, A, SeatZone::Base)
        };
        let enemy = put(&mut game, donor, B, SeatZone::Base);
        let mut session = Session::new(game);
        next(&mut session);
        let [source_handle, target_handle, enemy_handle] = [source, target, enemy]
            .map(|card| public_projection_tests::handle(session.duel(), A, card));
        let is_action = |c: &CandidateAction| {
            c.subject == Some(source_handle)
                && c.kind == crate::legend_resources::LEGEND_RESOURCE_ACTION
        };
        assert!(
            !session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| is_action(c) && c.target == Some(enemy_handle))
        );
        choose(&mut session, |c| {
            is_action(c) && c.target == Some(target_handle)
        });
        let game = session.duel();
        assert!(game.turn.priority().chain().is_empty());
        assert_eq!(game.resources.amount(A, power), Some(2));
        assert_eq!(card_zone(game, target), zone(game, SeatZone::Trash));
        if source != target {
            assert_eq!(
                game.world().resolve_entity(source).unwrap().orientation,
                EXHAUSTED
            );
        }
    }
}

fn submit_set(session: &mut Session<'_>, indices: Vec<u16>) {
    let prompt = next(session);
    session
        .submit(prompt.actor, prompt.request, &SessionInput::Set(indices))
        .unwrap();
}

fn on_field(game: &mut Game<'_>, name: &str, owner: SeatId) -> EntityRef {
    let site = game.zones().fields[0];
    game.fields[0].controller = Some(owner);
    game.sync_site_controllers();
    place(game, &format!("riftbound:{name}"), owner, site)
}

fn xp(game: &Game<'_>) -> tcg_core::play::ResourceId {
    tcg_core::play::ResourceId(pack_symbol(game.pack, "resource", "experience").unwrap() as u8)
}

fn buffed(game: &mut Game<'_>) -> EntityRef {
    let donor = put(game, "daring-poro", A, SeatZone::Base);
    game.facts
        .set_counter(donor, pack_symbol(game.pack, "counter", "buff").unwrap(), 1);
    donor
}

fn has_buff(game: &Game<'_>, unit: EntityRef) -> bool {
    game.counter(unit, pack_symbol(game.pack, "counter", "buff").unwrap()) == Some(1)
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn return_and_discard_costs_are_distinct_from_damage_targets() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, payment, amount) in [
        ("parallel-convergence", true, 5),
        ("ruthless-strike", true, 5),
        ("ruthless-strike", false, 3),
    ] {
        let mut game = funded(&pack);
        let source = put(&mut game, slug, A, SeatZone::Hand);
        let returned = slug == "parallel-convergence";
        let target = on_field(&mut game, "dune-devourer", B);
        if returned {
            assert!(!offered(&mut Session::new(game.clone()), source));
        }
        let donor = put(
            &mut game,
            "daring-poro",
            A,
            if returned {
                SeatZone::Base
            } else {
                SeatZone::Hand
            },
        );
        let mut session = Session::new(game);
        act(&mut session, source, PriorityActionKind::PlaySpell, None);
        if payment {
            select(&mut session, donor);
        } else {
            choose(&mut session, |c| c.subject.is_none());
        }
        assert_eq!(energy(session.duel()), 20);
        assert_eq!(candidates(&mut session), vec![target]);
        select(&mut session, target);
        let expected = if returned || !payment {
            SeatZone::Hand
        } else {
            SeatZone::Trash
        };
        assert_eq!(
            card_zone(session.duel(), donor),
            zone(session.duel(), expected)
        );
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.counter(target, game.rules.combat.damage_counter()),
            Some(amount)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn experience_exchange_cannot_overdraw_and_is_quoted_before_energy() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (experience, pay) in [(2, false), (3, false), (3, true)] {
        let mut game = funded(&pack);
        let xp = xp(&game);
        game.resources.set(A, xp, experience).unwrap();
        if pay {
            game.resources.set(A, game.rules.runes.energy(), 3).unwrap();
        }
        let source = put(&mut game, "poppy-defender-of-the-meek", A, SeatZone::Hand);
        let mut session = Session::new(game);
        play(&mut session, source);
        next(&mut session);
        let view = session.observe(A).unwrap();
        let options = view.candidates().unwrap();
        assert_eq!(options.iter().any(|c| c.subject.is_some()), experience >= 3);
        assert_eq!(options.iter().any(|c| c.subject.is_none()), !pay);
        choose(&mut session, |c| c.subject.is_some() == pay);
        settle(&mut session);
        assert_eq!(energy(session.duel()), if pay { 0 } else { 14 });
        assert_eq!(
            session.duel().resources.amount(A, xp),
            Some(if pay { 0 } else { experience })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn paid_mode_expands_targets_and_recalls_under_new_control() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (experience, pay) in [(4, false), (5, false), (5, true)] {
        let mut game = funded(&pack);
        let xp = xp(&game);
        game.resources.set(A, xp, experience).unwrap();
        let source = put(&mut game, "conscription", A, SeatZone::Hand);
        let large = on_field(&mut game, "dune-devourer", B);
        assert_eq!(
            offered(&mut Session::new(game.clone()), source),
            experience >= 5
        );
        let small = on_field(&mut game, "daring-poro", B);
        let mut session = Session::new(game);
        act(&mut session, source, PriorityActionKind::PlaySpell, None);
        next(&mut session);
        let view = session.observe(A).unwrap();
        assert_eq!(
            view.candidates().unwrap().len(),
            if experience >= 5 { 2 } else { 1 }
        );
        choose(&mut session, |c| c.aux == u16::from(pay));
        assert_eq!(candidates(&mut session).contains(&large), pay);
        let victim = if pay { large } else { small };
        select(&mut session, victim);
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.resources.amount(A, xp),
            Some(if pay { 0 } else { experience })
        );
        assert_eq!(game.controller(victim), Some(A));
        assert_eq!(card_zone(game, victim), zone(game, SeatZone::Base));
        assert_eq!(
            game.world().resolve_entity(victim).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(game.world().resolve_entity(victim).unwrap().owner, B);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn buff_count_combines_with_acceleration_and_is_spent_atomically() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (accelerate, count) in [(false, 0), (false, 1), (false, 2), (true, 1), (true, 3)] {
        let mut game = funded(&pack);
        let body = game.rules.runes.power(RuneDomain::Body);
        let available = if count == 2 { 0 } else { 4 };
        game.resources.set(A, body, available).unwrap();
        let donors = [buffed(&mut game), buffed(&mut game), buffed(&mut game)];
        let source = put(&mut game, "kraken-hunter", A, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let mut session = Session::new(game);
        next(&mut session);
        let handle = public_projection_tests::handle(session.duel(), A, source);
        choose(&mut session, |c| {
            c.kind == PriorityActionKind::PlayUnit as u16
                && c.subject == Some(handle)
                && c.aux == u16::from(base.0)
                && (c.flags & ACCELERATE != 0) == accelerate
        });
        assert_eq!(candidates(&mut session), donors);
        if available == 0 {
            assert_eq!(
                session.observe(A).unwrap().choice_schema(),
                Some(ChoiceSchema::Set { min: 2, max: 3 })
            );
            let request = next(&mut session);
            assert!(
                session
                    .submit(A, request.request, &SessionInput::Set(vec![0, 0]))
                    .is_err()
            );
            assert!(donors.iter().all(|donor| has_buff(session.duel(), *donor)));
            assert_eq!(energy(session.duel()), 20);
        }
        submit_set(&mut session, (0..count).collect());
        assert_eq!(energy(session.duel()), 17 - u32::from(accelerate));
        assert_eq!(
            session.duel().resources.amount(A, body),
            Some(available + u32::from(count) - u32::from(accelerate) - 2)
        );
        for (index, donor) in donors.into_iter().enumerate() {
            assert_eq!(has_buff(session.duel(), donor), index >= usize::from(count));
        }
        settle(&mut session);
        let game = session.duel();
        let source = game.world().bind_entity(source.entity).unwrap();
        assert_eq!(
            game.world().resolve_entity(source).unwrap().orientation == READY,
            accelerate
        );
    }
}

fn play(session: &mut Session<'_>, source: EntityRef) {
    let home = zone(session.duel(), SeatZone::Base);
    act(session, source, PriorityActionKind::PlayUnit, Some(home));
}

fn energy(game: &Game<'_>) -> u32 {
    game.resources.amount(A, game.rules.runes.energy()).unwrap()
}

fn card_zone(game: &Game<'_>, card: EntityRef) -> ZoneId {
    game.world().locate(card.entity).unwrap().zone
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn paid_deployment_moves_only_the_chosen_object_and_remembers_its_price() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, donor, pay, cost, trash) in [
        ("ekko-ingenious", "daring-poro", true, 3, false),
        ("dune-devourer", "daring-poro", true, 5, true),
        ("dune-devourer", "daring-poro", false, 7, false),
        ("spirit-of-the-forge", "mask-of-foresight", true, 6, false),
        ("spirit-of-the-forge", "mask-of-foresight", false, 6, false),
        ("zaun-punk", "mask-of-foresight", true, 3, true),
        ("zaun-punk", "mask-of-foresight", false, 3, false),
    ] {
        let mut game = funded(&pack);
        let source = put(&mut game, slug, A, SeatZone::Hand);
        let chosen = put(&mut game, donor, A, SeatZone::Base);
        let other = put(&mut game, donor, B, SeatZone::Base);
        let price = game
            .view()
            .printed_stat(chosen, pack_symbol(game.pack, "stat", "energy").unwrap())
            .unwrap();
        let mut session = Session::new(game);
        play(&mut session, source);
        next(&mut session);
        assert!(session.observe(B).unwrap().candidates().is_none());
        if pay {
            select(&mut session, chosen);
        } else {
            choose(&mut session, |action| action.subject.is_none());
        }
        assert_eq!(energy(session.duel()), 20 - cost);
        let expected = if trash {
            SeatZone::Trash
        } else if pay {
            SeatZone::Hand
        } else {
            SeatZone::Base
        };
        assert_eq!(
            card_zone(session.duel(), chosen),
            zone(session.duel(), expected)
        );
        settle(&mut session);
        if slug == "zaun-punk" && pay {
            select(&mut session, other);
            settle(&mut session);
            assert_eq!(
                card_zone(session.duel(), other),
                session.duel().zones().owned(B, SeatZone::Trash).unwrap()
            );
        }
        let game = session.duel();
        let live = game.world().bind_entity(source.entity).unwrap();
        assert_eq!(card_zone(game, source), zone(game, SeatZone::Base));
        if slug == "spirit-of-the-forge" {
            assert_eq!(might(game, live), 4 + if pay { price } else { 0 });
            assert_eq!(
                game.world().resolve_entity(live).unwrap().orientation == READY,
                pay
            );
        }
    }
}
