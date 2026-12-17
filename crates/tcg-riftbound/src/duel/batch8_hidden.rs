//! Batch 8 signed-pack checks for concealed cards, Repeat and instructed play.

use super::*;

use super::batch4_burrow::{A, Game, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, fund, funded, might, select, settle};
use crate::{hidden::HideChoice, resources::RuneDomain, spells::RepeatDecision, turn::EXHAUSTED};

fn occupy(game: &mut Game<'_>) -> (ZoneId, EntityRef) {
    let site = game.zones().fields[0];
    let unit = place(game, "riftbound:veteran-poro", A, site);
    game.fields[0].controller = Some(A);
    game.sync_site_controllers();
    (site, unit)
}

fn cast(session: &mut Session<'_>, spell: EntityRef) {
    act(session, spell, PriorityActionKind::PlaySpell, None);
}

fn orient(game: &Game<'_>, card: EntityRef) -> u8 {
    game.world().entity(card.entity).unwrap().orientation
}

fn cards(game: &Game<'_>, key: &str, zone: ZoneId) -> Vec<EntityRef> {
    game.view()
        .zone_members(zone)
        .unwrap()
        .into_iter()
        .filter(|&card| {
            let id = game.card_definition(card).unwrap();
            let definition = &game.pack.cards[id.0 as usize];
            game.pack.strings[definition.card_id.to_native() as usize].as_str() == key
        })
        .collect()
}

fn concealed(game: &mut Game<'_>, card: &str, site: ZoneId) -> EntityRef {
    let source = put(game, card, A, SeatZone::Hand);
    let hidden = game
        .hide(HideChoice {
            actor: A,
            source,
            site,
        })
        .unwrap()
        .record
        .source;
    advance_turn(game, A);
    advance_turn(game, B);
    fund(game);
    hidden
}

fn has_action(session: &mut Session<'_>, source: EntityRef, kind: PriorityActionKind) -> bool {
    let actor = next(session).actor;
    let handle = public_projection_tests::handle(session.duel(), actor, source);
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(|a| a.subject == Some(handle) && a.kind == kind as u16)
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn all_hidden_cards_use_paid_concealment_and_wait_until_a_later_turn() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for card in [
        "bushwhack",
        "demon-shade",
        "here-to-help",
        "lotus-trap",
        "stand-united",
        "sudden-storm",
        "the-waters-wage",
        "teemo-strategist",
        "keeper-of-masks",
    ] {
        let mut game = funded(&pack);
        let (site, _) = occupy(&mut game);
        let source = put(&mut game, card, A, SeatZone::Hand);
        let power = |game: &Game<'_>| {
            RuneDomain::ALL
                .into_iter()
                .map(|d| game.resources.amount(A, game.rules.runes.power(d)).unwrap())
                .sum::<u32>()
        };
        let before = power(&game);
        let mut session = Session::new(game);
        act(&mut session, source, PriorityActionKind::Hide, Some(site));
        settle(&mut session);
        assert_eq!(power(session.duel()), before - 1, "{card}");
        assert!(session.observe(B).unwrap().hidden_backs().next().is_some());
        assert!(
            !session
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|a| (a.kind == PriorityActionKind::PlaySpell as u16
                    && a.flags & crate::ballots::SPELL_CONCEALED != 0)
                    || (a.kind == PriorityActionKind::PlayUnit as u16
                        && a.flags & crate::ballots::REVEALED_UNIT != 0))
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gold_depends_on_origin_and_bushwhack_grants_ready_only_to_units() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (card, hidden, count) in [
        ("bushwhack", false, 1),
        ("the-waters-wage", false, 1),
        ("the-waters-wage", true, 3),
    ] {
        let mut game = funded(&pack);
        let (site, _) = occupy(&mut game);
        let source = if hidden {
            concealed(&mut game, card, site)
        } else {
            put(&mut game, card, A, SeatZone::Hand)
        };
        let base = zone(&game, SeatZone::Base);
        let ally = put(&mut game, "veteran-poro", A, SeatZone::Hand);
        let mut session = Session::new(game);
        cast(&mut session, source);
        settle(&mut session);
        let gold = cards(session.duel(), "riftbound:gold", base);
        assert_eq!(gold.len(), count, "{card}");
        assert!(
            gold.iter().all(|&token| orient(session.duel(), token)
                == if count == 3 { READY } else { EXHAUSTED })
        );
        act(&mut session, ally, PriorityActionKind::PlayUnit, Some(base));
        settle(&mut session);
        assert_eq!(
            orient(session.duel(), ally),
            if card == "bushwhack" {
                READY
            } else {
                EXHAUSTED
            }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn stand_united_does_not_stack_buffs_but_counts_additional_bonuses() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let ally = put(&mut game, "veteran-poro", A, SeatZone::Base);
    put(&mut game, "veteran-poro", B, SeatZone::Base);
    let before = might(&game, ally);
    let spells = [0, 1].map(|_| put(&mut game, "stand-united", A, SeatZone::Hand));
    let mut session = Session::new(game);
    for (i, spell) in spells.into_iter().enumerate() {
        cast(&mut session, spell);
        assert_eq!(candidates(&mut session), vec![ally]);
        select(&mut session, ally);
        settle(&mut session);
        assert_eq!(might(session.duel(), ally), before + 2 + i as i32);
    }
    let mut game = session.duel().clone();
    game.invalidate_priority_ballot();
    advance_turn(&mut game, A);
    assert_eq!(might(&game, ally), before + 1);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn sudden_storm_requires_a_battlefield_and_lotus_trap_multiplies_its_damage() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (attacking, doubled) in [(false, false), (false, true), (true, false)] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        let target = place(&mut game, "riftbound:mountain-drake", A, site);
        put(&mut game, "veteran-poro", B, SeatZone::Base);
        let spell = put(&mut game, "sudden-storm", A, SeatZone::Hand);
        let trap = put(&mut game, "lotus-trap", A, SeatZone::Hand);
        let counter = game.rules.combat.damage_counter();
        if attacking {
            place(&mut game, "riftbound:veteran-poro", B, site);
            showdown(&mut game);
        }
        let mut session = Session::new(game);
        settle(&mut session);
        if doubled {
            cast(&mut session, trap);
            select(&mut session, target);
            settle(&mut session);
        }
        cast(&mut session, spell);
        if !attacking {
            assert_eq!(candidates(&mut session), vec![target]);
        }
        select(&mut session, target);
        settle(&mut session);
        assert_eq!(
            session.duel().counter(target, counter),
            Some(if attacking || doubled { 4 } else { 2 })
        );
    }
}

fn showdown(game: &mut Game<'_>) {
    game.fields[0].controller = Some(B);
    game.sync_site_controllers();
    game.open_showdown_members(
        ShowdownStart {
            battlefield: game.zones().fields[0],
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
fn demon_shade_moves_to_an_open_field_or_grants_ganking() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for open in [true, false] {
        let mut game = funded(&pack);
        let (_, ally) = occupy(&mut game);
        let other = game.zones().fields[1];
        if !open {
            place(&mut game, "riftbound:veteran-poro", B, other);
            game.fields[1].controller = Some(B);
            game.sync_site_controllers();
        }
        let spell = put(&mut game, "demon-shade", A, SeatZone::Hand);
        let ganking = pack_symbol(game.pack, "keyword", "Ganking").unwrap();
        let mut session = Session::new(game);
        cast(&mut session, spell);
        select(&mut session, ally);
        settle(&mut session);
        if open {
            choose(&mut session, |_| true);
            settle(&mut session);
            assert_eq!(session.duel().entity_zone(ally), Some(other));
        } else {
            assert_eq!(session.duel().view().has_keyword(ally, ganking), Some(true));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn here_to_help_offers_only_units_and_only_controlled_sites_with_a_three_energy_discount() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (hidden, accept) in [(false, false), (false, true), (true, true)] {
        let mut game = funded(&pack);
        let (site, _) = occupy(&mut game);
        let source = if hidden {
            concealed(&mut game, "here-to-help", site)
        } else {
            put(&mut game, "here-to-help", A, SeatZone::Hand)
        };
        let ally = put(&mut game, "mountain-drake", A, SeatZone::Hand);
        let printed =
            crate::resources::printed_box(game.pack, game.card_definition(ally).unwrap()).unwrap();
        let energy = game.rules.runes.energy();
        let mut session = Session::new(game);
        cast(&mut session, source);
        let before = session.duel().resources.amount(A, energy).unwrap();
        settle(&mut session);
        if accept {
            select(&mut session, ally);
            settle(&mut session);
            let actions = session.observe(A).unwrap();
            let destinations = actions.candidates().unwrap();
            assert!(destinations.iter().all(|a| a.kind
                == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                && a.aux == u16::from(site.0)));
            choose(&mut session, |_| true);
        } else {
            choose(&mut session, |a| {
                a.kind == instructed_units::DECLINE_INSTRUCTED_UNIT
            });
        }
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.world().locate(ally.entity).unwrap().zone,
            if accept {
                site
            } else {
                zone(game, SeatZone::Hand)
            }
        );
        assert_eq!(
            game.resources.amount(A, energy),
            Some(if accept {
                before - printed.energy.saturating_sub(3)
            } else {
                before
            })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn keeper_makes_one_reflexive_pair_here_without_recursive_play() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for hidden in [false, true] {
        let mut game = funded(&pack);
        let (site, _) = occupy(&mut game);
        let destination = if hidden {
            site
        } else {
            zone(&game, SeatZone::Base)
        };
        let keeper = if hidden {
            concealed(&mut game, "keeper-of-masks", site)
        } else {
            put(&mut game, "keeper-of-masks", A, SeatZone::Hand)
        };
        let mut session = Session::new(game);
        act(
            &mut session,
            keeper,
            PriorityActionKind::PlayUnit,
            Some(destination),
        );
        settle(&mut session);
        let game = session.duel();
        let copies = cards(game, "riftbound:keeper-of-masks", destination);
        assert_eq!(copies.len(), 3);
        assert_eq!(
            copies
                .into_iter()
                .filter(|&c| game.view().is_token(c) == Some(true))
                .count(),
            2
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn teemo_defends_locally_and_recycles_only_the_five_revealed_cards() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for n in [0, 3, 6] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        let attacker = place(&mut game, "riftbound:mountain-drake", A, site);
        place(&mut game, "riftbound:teemo-strategist", B, site);
        put(&mut game, "veteran-poro", A, SeatZone::Base);
        let deck = game.zones().owned(B, SeatZone::Deck).unwrap();
        for card in game.view().zone_members(deck).unwrap() {
            game.entry.world.retire_entity(card).unwrap();
        }
        let prefix: Vec<_> = (0..n)
            .map(|i| {
                put(
                    &mut game,
                    if i % 2 == 0 {
                        "sudden-storm"
                    } else {
                        "veteran-poro"
                    },
                    B,
                    SeatZone::Deck,
                )
            })
            .collect();
        let damage = game.rules.combat.damage_counter();
        showdown(&mut game);
        let mut session = Session::new(game);
        settle(&mut session);
        assert_eq!(candidates(&mut session), vec![attacker]);
        select(&mut session, attacker);
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.counter(attacker, damage),
            Some((n.min(5) as i32 + 1) / 2)
        );
        assert_eq!(
            game.information_events
                .iter()
                .filter(|e| matches!(
                    e,
                    InformationEvent::InspectedDeckCardRevealed { player: B, .. }
                ))
                .count(),
            n.min(5)
        );
        let remaining = game.view().zone_members(deck).unwrap();
        assert_eq!(remaining.len(), n);
        if n > 5 {
            assert_eq!(remaining[0], prefix[5]);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn teemo_played_from_hidden_triggers_reveal_damage_and_recycle() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let (site, _) = occupy(&mut game);
    let hidden = concealed(&mut game, "teemo-strategist", site);
    let enemy = place(&mut game, "riftbound:mountain-drake", B, site);
    let deck = zone(&game, SeatZone::Deck);
    for card in game.view().zone_members(deck).unwrap() {
        game.entry.world.retire_entity(card).unwrap();
    }
    let prefix: Vec<_> = (0..6)
        .map(|i| {
            put(
                &mut game,
                if i % 2 == 0 {
                    "sudden-storm"
                } else {
                    "veteran-poro"
                },
                A,
                SeatZone::Deck,
            )
        })
        .collect();
    let damage = game.rules.combat.damage_counter();
    let mut session = Session::new(game);
    act(&mut session, hidden, PriorityActionKind::PlayUnit, None);
    settle(&mut session);
    assert_eq!(candidates(&mut session), vec![enemy]);
    select(&mut session, enemy);
    settle(&mut session);
    let game = session.duel();
    assert_eq!(game.counter(enemy, damage), Some(3));
    assert_eq!(
        game.information_events
            .iter()
            .filter(|e| matches!(
                e,
                InformationEvent::InspectedDeckCardRevealed { player: A, .. }
            ))
            .count(),
        5
    );
    let remaining = game.view().zone_members(deck).unwrap();
    assert_eq!(remaining.len(), 6);
    assert_eq!(remaining[0], prefix[5]);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn guerilla_reclaims_hidden_cards_and_trap_adds_one_free_hide_only_at_this_site() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for count in [0, 2] {
        let mut game = funded(&pack);
        let (site, _) = occupy(&mut game);
        let trap = put(&mut game, "bushwhack-trap", A, SeatZone::Hand);
        let spell = put(&mut game, "guerilla-warfare", A, SeatZone::Hand);
        let recovered =
            ["bushwhack", "lotus-trap"].map(|key| put(&mut game, key, A, SeatZone::Trash));
        put(&mut game, "veteran-poro", A, SeatZone::Trash);
        put(&mut game, "sudden-storm", B, SeatZone::Trash);
        let hand = ["here-to-help", "the-waters-wage", "sudden-storm"]
            .map(|key| put(&mut game, key, A, SeatZone::Hand));
        let mut session = Session::new(game);
        act(&mut session, trap, PriorityActionKind::PlayGear, Some(site));
        settle(&mut session);
        cast(&mut session, spell);
        assert_eq!(candidates(&mut session), recovered);
        submit(&mut session, SessionInput::Set((0..count).collect()));
        settle(&mut session);
        let balance = |game: &Game<'_>| {
            RuneDomain::ALL.map(|d| game.resources.amount(A, game.rules.runes.power(d)).unwrap())
        };
        let before = balance(session.duel());
        for card in recovered {
            assert_eq!(
                session.duel().world().locate(card.entity).unwrap().zone,
                zone(
                    session.duel(),
                    if count == 2 {
                        SeatZone::Hand
                    } else {
                        SeatZone::Trash
                    }
                )
            );
        }
        for card in &hand[..2] {
            act(&mut session, *card, PriorityActionKind::Hide, Some(site));
            settle(&mut session);
            assert_eq!(balance(session.duel()), before);
        }
        assert!(!has_action(&mut session, hand[2], PriorityActionKind::Hide));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn katarina_readies_on_hide_but_damages_only_on_the_later_play() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let (site, _) = occupy(&mut game);
    let source = put(&mut game, "katarina-reckless", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(source.entity, EXHAUSTED)
        .unwrap();
    let enemy = put(&mut game, "mountain-drake", B, SeatZone::Base);
    let counter = game.rules.combat.damage_counter();
    let card = put(&mut game, "the-waters-wage", A, SeatZone::Hand);
    let mut session = Session::new(game);
    act(&mut session, card, PriorityActionKind::Hide, Some(site));
    settle(&mut session);
    assert_eq!(orient(session.duel(), source), READY);
    assert_eq!(session.duel().counter(enemy, counter), Some(0));
    let mut game = session.duel().clone();
    game.invalidate_priority_ballot();
    advance_turn(&mut game, A);
    advance_turn(&mut game, B);
    let hidden = game.world().bind_entity(card.entity).unwrap();
    let mut session = Session::new(game);
    cast(&mut session, hidden);
    settle(&mut session);
    assert_eq!(candidates(&mut session), vec![enemy]);
    select(&mut session, enemy);
    settle(&mut session);
    assert_eq!(session.duel().counter(enemy, counter), Some(2));
}

fn repeat(session: &mut Session<'_>, pay: bool, energy: u32, power: u32) {
    let req = next(session);
    let (_, choices) = session.observe(req.actor).unwrap().spell_repeat().unwrap();
    let decision = if pay {
        RepeatDecision::Pay { energy, power }
    } else {
        RepeatDecision::Skip
    };
    let index = choices.iter().position(|d| *d == decision).unwrap();
    submit(session, SessionInput::Option(index as u16));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn temporal_portal_uses_one_power_then_offers_the_printed_cost_once() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut game = funded(&pack);
        let gear = put(&mut game, "temporal-portal", A, SeatZone::Base);
        let [spell, next_spell] =
            [0, 1].map(|_| put(&mut game, "consult-the-past", A, SeatZone::Hand));
        let fee =
            crate::resources::printed_box(game.pack, game.card_definition(spell).unwrap()).unwrap();
        let before = cards_at(&game, SeatZone::Deck).len();
        let mut session = Session::new(game);
        act(&mut session, gear, PriorityActionKind::ActivateGear, None);
        settle(&mut session);
        assert_eq!(orient(session.duel(), gear), EXHAUSTED);
        assert_eq!(session.duel().facts.next_spell_repeats[0], 1);
        cast(&mut session, spell);
        repeat(&mut session, pay, fee.energy, fee.power.total());
        settle(&mut session);
        assert_eq!(
            cards_at(session.duel(), SeatZone::Deck).len(),
            before - if pay { 4 } else { 2 }
        );
        assert_eq!(session.duel().facts.next_spell_repeats[0], 0);
        cast(&mut session, next_spell);
        settle(&mut session);
        assert_eq!(
            cards_at(session.duel(), SeatZone::Deck).len(),
            before - if pay { 6 } else { 4 }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn syndra_requires_her_own_showdown_and_two_energy_plus_chaos() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for present in [true, false] {
        let mut game = funded(&pack);
        let [site, remote] = game.zones().fields;
        place(
            &mut game,
            "riftbound:syndra-transcendent",
            A,
            if present { site } else { remote },
        );
        place(&mut game, "riftbound:veteran-poro", A, site);
        place(&mut game, "riftbound:veteran-poro", B, site);
        let spell = put(&mut game, "consult-the-past", A, SeatZone::Hand);
        let before = cards_at(&game, SeatZone::Deck).len();
        let chaos = game.rules.runes.power(RuneDomain::Chaos);
        showdown(&mut game);
        let mut session = Session::new(game);
        settle(&mut session);
        cast(&mut session, spell);
        if present {
            repeat(&mut session, true, 2, 1);
        }
        settle(&mut session);
        assert_eq!(
            cards_at(session.duel(), SeatZone::Deck).len(),
            before - if present { 4 } else { 2 }
        );
        assert_eq!(
            session.duel().resources.amount(A, chaos),
            Some(if present { 3 } else { 4 })
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn temptation_requires_a_second_enemy_location_and_accepts_independent_repeat_targets() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay in [false, true] {
        let mut game = funded(&pack);
        let spell = put(&mut game, "temptation", A, SeatZone::Hand);
        let [first, second] = [0, 1].map(|_| put(&mut game, "veteran-poro", B, SeatZone::Base));
        let site = game.zones().fields[0];
        assert!(!has_action(
            &mut Session::new(game.clone()),
            spell,
            PriorityActionKind::PlaySpell
        ));
        let anchor = place(&mut game, "riftbound:veteran-poro", B, site);
        game.fields[0].controller = Some(B);
        game.sync_site_controllers();
        let mut session = Session::new(game);
        cast(&mut session, spell);
        repeat(&mut session, pay, 2, 0);
        select(&mut session, first);
        if pay {
            select(&mut session, second);
        }
        settle(&mut session);
        select(&mut session, anchor);
        settle(&mut session);
        if pay {
            select(&mut session, anchor);
            settle(&mut session);
        }
        let game = session.duel();
        assert_eq!(game.entity_zone(first), Some(site));
        assert_eq!(
            game.entity_zone(second),
            if pay {
                Some(site)
            } else {
                game.zones().owned(B, SeatZone::Base)
            }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn concealed_targets_stay_at_the_placement_site() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for slug in ["lotus-trap", "sudden-storm", "stand-united", "demon-shade"] {
        let mut game = funded(&pack);
        let (site, local) = occupy(&mut game);
        let hidden = concealed(&mut game, slug, site);
        let remote = game.zones().fields[1];
        place(&mut game, "riftbound:veteran-poro", A, remote);
        put(&mut game, "veteran-poro", A, SeatZone::Base);
        let mut session = Session::new(game);
        cast(&mut session, hidden);
        assert_eq!(candidates(&mut session), vec![local], "{slug}");
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn wage_reacting_from_concealment_on_an_opponents_turn_creates_one_exhausted_gold() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let (site, _) = occupy(&mut game);
    let source = put(&mut game, "the-waters-wage", A, SeatZone::Hand);
    let hidden = game
        .hide(HideChoice {
            actor: A,
            source,
            site,
        })
        .unwrap()
        .record
        .source;
    advance_turn(&mut game, A);
    fund(&mut game);
    let spell = put(&mut game, "consult-the-past", B, SeatZone::Hand);
    let base = zone(&game, SeatZone::Base);
    let mut session = Session::new(game);
    cast(&mut session, spell);
    batch6_units::pass(&mut session);
    cast(&mut session, hidden);
    settle(&mut session);
    let gold = cards(session.duel(), "riftbound:gold", base);
    assert_eq!(gold.len(), 1);
    assert_eq!(orient(session.duel(), gold[0]), EXHAUSTED);
}
