//! Real-pack coverage for public and granted actions and play permissions.

use super::batch4_burrow::{A, Game, Session, cards_at, next};
use super::batch5b_ezreal::{candidates, put};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, fund, funded, might, select, settle};
use super::batch8_entry::{deploy, pose};
use super::*;
use crate::{
    ballots::{GEAR_ACTION, GEAR_REACTION},
    points::{PointAward, PointReason},
    resources::{RuneActionKind, RuneDomain},
    turn::EXHAUSTED,
};
use tcg_ir::vm::AttachmentEligibility;

fn legend(game: &mut Game<'_>, name: &str) -> EntityRef {
    game.entry
        .world
        .retire_entity(cards_at(game, SeatZone::Legend)[0])
        .unwrap();
    put(game, name, A, SeatZone::Legend)
}

fn site<'p>(pack: &PackView<'p>, name: &str) -> Game<'p> {
    let deck = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
    );
    let id = setup_duel(pack, deck).entry.battlefields[0].definition;
    let printed = pack.body.cards[id.0 as usize].card_id.to_native();
    let mut game = setup_duel(
        pack,
        &deck.replace(pack.body.strings[printed as usize].as_str(), name),
    );
    fund(&mut game);
    game
}

fn offers(s: &mut Session<'_>, source: EntityRef, kind: PriorityActionKind) -> Vec<(u16, u16)> {
    let actor = next(s).actor;
    let handle = public_projection_tests::handle(s.duel(), actor, source);
    s.observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|opt| opt.subject == Some(handle) && opt.kind == kind as u16)
        .map(|opt| (opt.aux, opt.flags))
        .collect()
}

fn power(g: &Game<'_>, actor: SeatId) -> u32 {
    RuneDomain::ALL
        .into_iter()
        .map(|d| g.resources.amount(actor, g.rules.runes.power(d)).unwrap())
        .sum()
}

fn energy(g: &Game<'_>) -> u32 {
    g.resources.amount(A, g.rules.runes.energy()).unwrap()
}

fn score(game: &mut Game<'_>, kind: UnitScoringKind) {
    let site = game.zones().fields[0];
    game.fields[0].controller = Some(A);
    game.sync_site_controllers();
    game.score(
        BattlefieldScore {
            actor: A,
            site,
            kind,
        },
        session::score_policy(game),
    )
    .unwrap();
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn black_market_allows_both_players_once_on_their_turn_without_control() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = site(&pack, "riftbound:black-market");
    let market = g.battlefield_sources().next().unwrap().card;
    for actor in [A, B, A] {
        g.fields[0].controller = Some(if actor == A { B } else { A });
        g.sync_site_controllers();
        fund(&mut g);
        let hand = g.zones().owned(actor, SeatZone::Hand).unwrap();
        let size = g.world().members(hand).unwrap().len();
        let before = power(&g, actor);
        let mut s = Session::new(g);
        assert_eq!(next(&mut s).actor, actor);
        assert_eq!(
            offers(&mut s, market, PriorityActionKind::ActivateGear).len(),
            1
        );
        act(&mut s, market, PriorityActionKind::ActivateGear, None);
        settle(&mut s);
        assert_eq!(s.duel().world().members(hand).unwrap().len(), size + 1);
        assert_eq!(power(s.duel(), actor), before - 2);
        assert!(offers(&mut s, market, PriorityActionKind::ActivateGear).is_empty());
        g = s.duel().clone();
        g.fields[0].controller = None;
        g.sync_site_controllers();
        advance_turn(&mut g, actor);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn gardens_authorize_only_ready_local_units_while_they_remain_there() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = site(&pack, "riftbound:gardens-of-becoming");
    let [here, there] = g.zones().fields;
    let source = place(&mut g, "riftbound:daring-poro", A, here);
    let enemy = place(&mut g, "riftbound:daring-poro", B, here);
    let away = place(&mut g, "riftbound:daring-poro", A, there);
    let mut s = Session::new(g);
    for target in [enemy, away] {
        assert!(offers(&mut s, target, PriorityActionKind::ActivateGear).is_empty());
    }
    let xp =
        tcg_core::play::ResourceId(pack_symbol(pack.body, "resource", "experience").unwrap() as u8);
    act(&mut s, source, PriorityActionKind::ActivateGear, None);
    settle(&mut s);
    assert_eq!(s.duel().resources.amount(A, xp), Some(1));
    assert_eq!(pose(s.duel(), source), EXHAUSTED);
    assert!(offers(&mut s, source, PriorityActionKind::ActivateGear).is_empty());
    let mut g = s.duel().clone();
    g.entry.world.set_orientation(source.entity, READY).unwrap();
    g.entry
        .world
        .move_entity(
            source.entity,
            Location {
                zone: there,
                slot: 1,
            },
            IncarnationChange::Preserve,
        )
        .unwrap();
    assert!(
        offers(
            &mut Session::new(g),
            source,
            PriorityActionKind::ActivateGear
        )
        .is_empty()
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn heartening_soul_readies_friendly_legend_and_grants_only_while_in_play() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let donor = put(&mut g, "heartening-soul", A, SeatZone::Hand);
    let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
    let ally = legend(&mut g, "wuju-master");
    g.entry
        .world
        .set_orientation(ally.entity, EXHAUSTED)
        .unwrap();
    let before = might(&g, enemy);
    let mut s = Session::new(g);
    let provider = deploy(&mut s, donor);
    assert_eq!(candidates(&mut s), [ally]);
    select(&mut s, ally);
    settle(&mut s);
    assert_eq!(pose(s.duel(), ally), READY);
    let mut departed = s.duel().clone();
    departed.entry.world.retire_entity(provider).unwrap();
    assert!(
        offers(
            &mut Session::new(departed),
            ally,
            PriorityActionKind::ActivateGear
        )
        .is_empty()
    );
    act(&mut s, ally, PriorityActionKind::ActivateGear, None);
    select(&mut s, enemy);
    settle(&mut s);
    assert_eq!(pose(s.duel(), ally), EXHAUSTED);
    assert_eq!(might(s.duel(), enemy), before + 3);
    let mut g = s.duel().clone();
    advance_turn(&mut g, A);
    assert_eq!(might(&g, enemy), before);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn grandmaster_keeps_both_prices_and_targets_distinct() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let master = legend(&mut g, "grandmaster-at-arms");
    let old = put(&mut g, "daring-poro", A, SeatZone::Base);
    let host = put(&mut g, "veteran-poro", A, SeatZone::Base);
    let attached = put(&mut g, "long-sword", A, SeatZone::Base);
    let fresh = put(&mut g, "long-sword", A, SeatZone::Base);
    put(&mut g, "long-sword", B, SeatZone::Base);
    put(&mut g, "pack-of-wonders", A, SeatZone::Base);
    let relation = g.rules.action_observers.attached.unwrap();
    g.apply_attachment(A, relation, attached, old, AttachmentEligibility::Eligible)
        .unwrap();
    let options = g.discover_granted_equipment(A).unwrap();
    assert_eq!(options.len(), 2);
    assert_ne!(options[0].slot, options[1].slot);
    for (amount, gear) in [(1, fresh), (0, attached)] {
        let mut s = Session::new(g.clone());
        let option = options.iter().find(|o| o.energy == amount).unwrap();
        assert_eq!(
            offers(&mut s, master, PriorityActionKind::ActivateGear).len(),
            2
        );
        choose(&mut s, |a| {
            a.kind == PriorityActionKind::ActivateGear as u16 && a.aux == option.slot
        });
        select(&mut s, host);
        assert_eq!(candidates(&mut s), [gear]);
        select(&mut s, gear);
        settle(&mut s);
        assert_eq!(s.duel().facts.relation_target(relation, gear), Some(host));
        assert_eq!(pose(s.duel(), master), EXHAUSTED);
        assert_eq!(energy(s.duel()), energy(&g) - amount);
        assert!(offers(&mut s, master, PriorityActionKind::ActivateGear).is_empty());
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn jax_grants_one_reaction_attachment_even_with_printed_or_multiple_instances() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, copies, reaction) in [
        ("b-f-sword", 0, false),
        ("b-f-sword", 1, true),
        ("b-f-sword", 2, true),
        ("cloth-armor", 1, true),
        ("pack-of-wonders", 1, false),
    ] {
        let mut g = funded(&pack);
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
        for _ in 0..copies {
            let jax = put(&mut g, "jax-unmatched", A, SeatZone::Base);
            let deflect = pack_symbol(pack.body, "keyword", "Deflect").unwrap();
            assert_eq!(g.view().has_keyword(jax, deflect), Some(true));
        }
        let gear = put(&mut g, slug, A, SeatZone::Hand);
        let quick = pack_symbol(pack.body, "keyword", "Quick-Draw").unwrap();
        for location in [SeatZone::Deck, SeatZone::Trash, SeatZone::Base] {
            let other = put(&mut g, "b-f-sword", A, location);
            assert_eq!(g.has_keyword(other, quick), Some(copies > 0));
        }
        let opposed = put(&mut g, "b-f-sword", B, SeatZone::Base);
        assert_eq!(g.has_keyword(opposed, quick), Some(false));
        let mut s = Session::new(g);
        let options = offers(&mut s, gear, PriorityActionKind::PlayGear);
        assert_eq!(options.len(), 1, "{slug}");
        assert_eq!(options[0].1 & GEAR_REACTION != 0, reaction, "{slug}");
        if !reaction {
            continue;
        }
        act(&mut s, gear, PriorityActionKind::PlayGear, None);
        settle(&mut s);
        assert!(!candidates(&mut s).contains(&enemy));
        select(&mut s, ally);
        assert!(matches!(
            settle(&mut s).phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ));
        let gear = s.duel().world().bind_entity(gear.entity).unwrap();
        assert_eq!(
            s.duel()
                .facts
                .relation_target(s.duel().rules.action_observers.attached.unwrap(), gear),
            Some(ally)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn jarvan_allows_deploy_in_showdowns_and_channels_only_for_local_friendly_deploy() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (seat, slot, expected) in [(A, 0, true), (B, 0, false), (A, 1, false)] {
        let mut g = funded(&pack);
        let fields = g.zones().fields;
        place(&mut g, "riftbound:jarvan-iv-martial-paragon", A, fields[0]);
        place(&mut g, "riftbound:resource-extractor", seat, fields[slot]);
        let count = cards_at(&g, SeatZone::Runes).len();
        score(&mut g, UnitScoringKind::Conquer);
        let mut s = Session::new(g);
        settle(&mut s);
        let runes = cards_at(s.duel(), SeatZone::Runes);
        assert_eq!(runes.len(), count + usize::from(expected));
        if expected {
            assert_eq!(pose(s.duel(), runes[count]), EXHAUSTED);
        }
    }
    for present in [false, true] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:daring-poro", A, site);
        place(&mut g, "riftbound:daring-poro", B, site);
        if present {
            put(&mut g, "jarvan-iv-martial-paragon", A, SeatZone::Base);
        }
        let gear = put(&mut g, "resource-extractor", A, SeatZone::Hand);
        let ordinary = put(&mut g, "b-f-sword", A, SeatZone::Hand);
        g.fields[0].controller = Some(B);
        g.sync_site_controllers();
        g.open_showdown_members(
            ShowdownStart {
                battlefield: site,
                attacker: A,
                previous_controller: Some(B),
                combat: true,
            },
            false,
        )
        .unwrap();
        let mut s = Session::new(g);
        let opts = offers(&mut s, gear, PriorityActionKind::PlayGear);
        assert_eq!(opts.len(), if present { 2 } else { 0 });
        assert!(opts.iter().all(|(_, flags)| *flags == GEAR_ACTION));
        assert!(offers(&mut s, ordinary, PriorityActionKind::PlayGear).is_empty());
        if present {
            act(&mut s, gear, PriorityActionKind::PlayGear, Some(site));
            settle(&mut s);
            assert_eq!(s.duel().world().locate(gear.entity).unwrap().zone, site);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn hexplosives_pays_energy_power_and_exhaust_before_placing_a_bomb() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let source = legend(&mut g, "hexplosives-expert");
    let field = g.zones().fields[1];
    let before = power(&g, A);
    let mut s = Session::new(g);
    act(&mut s, source, PriorityActionKind::ActivateGear, None);
    assert_eq!(power(s.duel(), A), before - 1);
    assert_eq!(energy(s.duel()), 19);
    assert_eq!(pose(s.duel(), source), EXHAUSTED);
    assert!(matches!(
        settle(&mut s).phase,
        SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
    ));
    choose(&mut s, |a| a.aux == u16::from(field.0));
    settle(&mut s);
    let bombs = s.duel().zone_members(field).unwrap();
    assert_eq!(bombs.len(), 1);
    assert_eq!(s.duel().is_token(bombs[0]), Some(true));
    assert_eq!(
        s.duel().has_keyword(
            bombs[0],
            pack_symbol(pack.body, "keyword", "Deploy").unwrap()
        ),
        Some(true)
    );
    assert!(offers(&mut s, source, PriorityActionKind::ActivateGear).is_empty());
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn relentless_storm_uses_completed_mighty_play_and_an_optional_exhaustion() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, pay) in [
        ("towering-pairofant", Some(true)),
        ("towering-pairofant", Some(false)),
        ("daring-poro", None),
    ] {
        let mut g = funded(&pack);
        let source = legend(&mut g, "relentless-storm");
        let unit = put(&mut g, name, A, SeatZone::Hand);
        let count = cards_at(&g, SeatZone::Runes).len();
        let mut s = Session::new(g);
        let target = deploy(&mut s, unit);
        assert_eq!(might(s.duel(), target) >= 5, pay.is_some());
        if let Some(pay) = pay {
            choose(&mut s, |opt| {
                opt.kind
                    == if pay {
                        trigger_fee::PAY_TRIGGER_FEE
                    } else {
                        trigger_fee::SKIP_TRIGGER_FEE
                    }
            });
            settle(&mut s);
        }
        let runes = cards_at(s.duel(), SeatZone::Runes);
        assert_eq!(runes.len(), count + usize::from(pay == Some(true)));
        assert_eq!(pose(s.duel(), source) == EXHAUSTED, pay == Some(true));
        if pay == Some(true) {
            assert_eq!(pose(s.duel(), runes[count]), EXHAUSTED);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_006_relentless_storm_skips_spells_before_testing_might() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let source = legend(&mut g, "relentless-storm");
    let spell = put(&mut g, "mobilize", A, SeatZone::Hand);
    let count = cards_at(&g, SeatZone::Runes).len();
    let mut s = Session::new(g);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    settle(&mut s);
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
    assert!(s.duel().pending_triggers().is_empty());
    assert_eq!(pose(s.duel(), source), READY);
    let runes = cards_at(s.duel(), SeatZone::Runes);
    assert_eq!(runes.len(), count + 1);
    assert_eq!(pose(s.duel(), runes[count]), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_008_twilight_exhausts_to_grant_tank_only_to_a_friendly_unit() {
    use sha2::{Digest, Sha256};

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let source = legend(&mut g, "eye-of-twilight");
    let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
    let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
    let tank = pack_symbol(pack.body, "keyword", "Tank").unwrap();
    let mut s = Session::new(g);
    let options = offers(&mut s, source, PriorityActionKind::ActivateGear);
    // 三份旧包都将关键词指令包在分支内，必须保留原历史票面。
    if matches!(
        format!("{:x}", Sha256::digest(&bytes[..])).as_str(),
        "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
            | "e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e"
            | "588ca7dbbe3fa487b72980bb571ee3b38947127dbc535befb314b9b9e7518950"
    ) {
        assert!(options.is_empty());
        return;
    }
    assert_eq!(options.len(), 1);
    let mut combat = s.duel().clone();
    let site = combat.zones().fields[0];
    place(&mut combat, "riftbound:daring-poro", A, site);
    place(&mut combat, "riftbound:daring-poro", B, site);
    combat.fields[0].controller = Some(B);
    combat.sync_site_controllers();
    combat
        .open_showdown_members(
            ShowdownStart {
                battlefield: site,
                attacker: A,
                previous_controller: Some(B),
                combat: true,
            },
            false,
        )
        .unwrap();
    assert_eq!(
        offers(
            &mut Session::new(combat),
            source,
            PriorityActionKind::ActivateGear
        ),
        options
    );
    assert_eq!(s.duel().has_keyword(ally, tank), Some(false));
    act(&mut s, source, PriorityActionKind::ActivateGear, None);
    assert_eq!(candidates(&mut s), [ally]);
    select(&mut s, ally);
    settle(&mut s);
    assert_eq!(pose(s.duel(), source), EXHAUSTED);
    assert_eq!(s.duel().has_keyword(ally, tank), Some(true));
    assert_eq!(s.duel().has_keyword(enemy, tank), Some(false));
    let mut g = s.duel().clone();
    advance_turn(&mut g, A);
    assert_eq!(g.has_keyword(ally, tank), Some(false));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_011_group_deflect_charges_all_targets_only_after_explicit_payment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for explicit in [false, true] {
        let mut g = funded(&pack);
        for domain in RuneDomain::ALL {
            g.resources.set(A, g.rules.runes.power(domain), 0).unwrap();
        }
        let unit = put(&mut g, "bilgewater-tracker", A, SeatZone::Hand);
        let enemy1 = put(&mut g, "navori-scout", B, SeatZone::Base);
        let enemy2 = put(&mut g, "navori-scout", B, SeatZone::Base);
        let runes = cards_at(&g, SeatZone::Runes);
        let last = runes.last().unwrap().entity;
        let first = runes[0].entity;
        assert_ne!(first, last);
        let mut s = Session::new(g);
        if explicit {
            s.enable_explicit_deflect().unwrap();
        }
        deploy(&mut s, unit);
        let request = next(&mut s);
        let selected =
            [enemy1, enemy2].map(|object| public_projection_tests::handle(s.duel(), A, object));
        let indices = s
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.subject.filter(|h| selected.contains(h)).map(|_| i as u16))
            .collect::<Vec<_>>();
        assert_eq!(indices.len(), 2);
        s.submit(A, request.request, &SessionInput::Set(indices))
            .unwrap();
        if explicit {
            let payment = next(&mut s);
            assert_eq!(cards_at(s.duel(), SeatZone::Runes), runes);
            assert!(s.duel().turn().priority().chain().is_empty());
            assert!(
                s.submit(B, payment.request, &SessionInput::Option(0))
                    .is_err()
            );
            let resolve = |handle| s.duel().visible_choice_entity(A, handle).map(|e| e.entity);
            let option = s
                .observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .position(|choice| {
                    choice.kind == 0x2d8
                        && choice.flags == 0
                        && choice.cost_ref == 2
                        && choice.subject.and_then(resolve) == Some(last)
                        && choice.target.and_then(resolve) == Some(first)
                })
                .unwrap() as u16;
            s.submit(A, payment.request, &SessionInput::Option(option))
                .unwrap();
            let deck = cards_at(s.duel(), SeatZone::RuneDeck);
            assert_eq!(deck[deck.len() - 2].entity, last);
            assert_eq!(deck[deck.len() - 1].entity, first);
        }
        assert_eq!(cards_at(s.duel(), SeatZone::Runes).len() + 2, runes.len());
        assert!(!s.duel().turn().priority().chain().is_empty());
    }
}

fn pay_for_gold(s: &mut Session<'_>, donor: EntityRef) -> EntityRef {
    settle(s);
    choose(s, |a| a.kind == trigger_fee::PAY_TRIGGER_FEE);
    settle(s);
    let gold = cards_at(s.duel(), SeatZone::Base)
        .into_iter()
        .find(|&obj| s.duel().is_token(obj) == Some(true))
        .unwrap();
    assert_eq!(pose(s.duel(), gold), EXHAUSTED);
    assert_eq!(pose(s.duel(), donor), EXHAUSTED);
    gold
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn battle_mistress_distinguishes_recycling_from_exhaustion_and_batches_enemy_deaths() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for casualties in [A, B] {
        let mut g = funded(&pack);
        let source = legend(&mut g, "battle-mistress");
        let rune = put(&mut g, "mind-rune", A, SeatZone::Runes);
        for _ in 0..2 {
            put(&mut g, "daring-poro", casualties, SeatZone::Base);
        }
        let kill = put(&mut g, "avalanche", A, SeatZone::Hand);
        let mut s = Session::new(g);
        next(&mut s);
        let h = public_projection_tests::handle(s.duel(), A, rune);
        choose(&mut s, |o| {
            o.subject == Some(h) && o.kind == RuneActionKind::Exhaust as u16
        });
        assert!(s.duel().pending_triggers().is_empty());
        choose(&mut s, |o| {
            o.subject == Some(h) && o.kind == RuneActionKind::Recycle as u16
        });
        pay_for_gold(&mut s, source);
        act(&mut s, kill, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        assert_eq!(pose(s.duel(), source) == READY, casualties == B);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn chem_baroness_hold_makes_exhausted_gold_and_adds_energy_only_within_three() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for points in [3, 4] {
        let mut g = funded(&pack);
        let source = legend(&mut g, "chem-baroness");
        let field = g.zones().fields[0];
        place(&mut g, "riftbound:daring-poro", A, field);
        g.turn
            .scores_mut()
            .gain_points(
                PointAward {
                    actor: A,
                    amount: points,
                    reason: PointReason::CardEffect,
                    site: None,
                },
                false,
                false,
            )
            .unwrap();
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let mut s = Session::new(g);
        for _ in 0..2 {
            choose(&mut s, |a| a.kind == PriorityActionKind::EndTurn as u16);
            settle(&mut s);
        }
        let gold = pay_for_gold(&mut s, source);
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        g.entry.world.set_orientation(gold.entity, READY).unwrap();
        let energy_before = energy(&g);
        let mut s = Session::new(g);
        next(&mut s);
        let h = public_projection_tests::handle(s.duel(), A, gold);
        choose(&mut s, |a| {
            a.kind == crate::legend_resources::LEGEND_RESOURCE_ACTION && a.subject == Some(h)
        });
        settle(&mut s);
        assert!(!s.duel().is_live(gold));
        assert_eq!(energy(s.duel()), energy_before + u32::from(points == 4));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn automatic_payment_captures_only_committed_rune_recycles() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = site(&pack, "riftbound:black-market");
    let donor = legend(&mut g, "battle-mistress");
    let source = g.battlefield_sources().next().unwrap().card;
    for domain in RuneDomain::ALL {
        g.resources
            .set(
                A,
                g.rules.runes.power(domain),
                u32::from(domain == RuneDomain::Mind),
            )
            .unwrap();
    }
    let count = cards_at(&g, SeatZone::Runes).len();
    let mut s = Session::new(g);
    assert_eq!(
        offers(&mut s, source, PriorityActionKind::ActivateGear).len(),
        1
    );
    assert!(s.duel().pending_triggers().is_empty());
    act(&mut s, source, PriorityActionKind::ActivateGear, None);
    assert_eq!(cards_at(s.duel(), SeatZone::Runes).len(), count - 1);
    pay_for_gold(&mut s, donor);
}
