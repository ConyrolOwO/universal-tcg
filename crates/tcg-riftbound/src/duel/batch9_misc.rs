//! Real session boundaries for activated costs, timing, private inspection and grants.
use super::batch4_burrow::{A, Game, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, fund, funded, might, pass, select, settle};
use super::batch8_entry::{deploy, pose};
use super::*;
use crate::hidden::HideChoice;
use crate::turn::EXHAUSTED;
use tcg_ir::vm::VmHost;

fn activate(s: &mut Session<'_>, source: EntityRef) {
    act(s, source, PriorityActionKind::ActivateGear, None);
}

fn can_activate(g: &Game<'_>, source: EntityRef) -> bool {
    g.discover_gear_activations(A)
        .unwrap()
        .iter()
        .any(|o| o.source == source)
}

fn hand(g: &mut Game<'_>, count: usize) {
    for object in cards_at(g, SeatZone::Hand) {
        g.entry.world.retire_entity(object).unwrap();
    }
    for _ in 0..count {
        put(g, "daring-poro", A, SeatZone::Hand);
    }
}

fn top(g: &mut Game<'_>, name: &str) -> EntityRef {
    let deck = zone(g, SeatZone::Deck);
    let card = put(g, name, A, SeatZone::Trash);
    g.entry
        .world
        .move_entity(
            card.entity,
            Location {
                zone: deck,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    g.world().bind_entity(card.entity).unwrap()
}

fn hold(g: &mut Game<'_>) {
    g.fields[0].controller = Some(A);
    g.sync_site_controllers();
    g.fields[1].controller = None;
    advance_turn(g, A);
    g.begin_ending(B).unwrap();
    g.finish_ending().unwrap();
}

fn showdown(g: &mut Game<'_>, attacker: SeatId) {
    let defender = if attacker == A { B } else { A };
    g.fields[0].controller = Some(defender);
    g.sync_site_controllers();
    g.open_showdown_members(
        ShowdownStart {
            battlefield: g.zones().fields[0],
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
fn dunebreaker_counts_remaining_hand_and_draws_two_only_on_hold() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for n in [2, 3] {
        let mut g = funded(&pack);
        hand(&mut g, n);
        let source = put(&mut g, "dunebreaker", A, SeatZone::Hand);
        let mut s = Session::new(g);
        let unit = deploy(&mut s, source);
        assert_eq!(pose(s.duel(), unit), if n == 2 { READY } else { EXHAUSTED });
    }
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    place(&mut g, "riftbound:dunebreaker", A, site);
    let before = cards_at(&g, SeatZone::Hand).len();
    hold(&mut g);
    let mut s = Session::new(g);
    settle(&mut s);
    // Hold draws two before the normal draw step.
    assert_eq!(cards_at(s.duel(), SeatZone::Hand).len(), before + 3);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn facedown_hold_only_here_and_disarm_uses_printed_amount() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for here in [true, false] {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        place(&mut g, "riftbound:evelynn-in-control", A, site);
        place(&mut g, "riftbound:daring-poro", A, remote);
        for field in &mut g.fields {
            field.controller = Some(A);
        }
        g.sync_site_controllers();
        let source = put(&mut g, "bushwhack", A, SeatZone::Hand);
        g.hide(HideChoice {
            actor: A,
            source,
            site: if here { site } else { remote },
        })
        .unwrap();
        hold(&mut g);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(
            s.duel().turn.scores().points(A).unwrap(),
            if here { 2 } else { 1 }
        );
    }
    for (name, penalty) in [("evelynn-in-control", 1), ("mysterious-chronomancer", 2)] {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        place(&mut g, &format!("riftbound:{name}"), A, site);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, site);
        place(&mut g, "riftbound:daring-poro", B, remote);
        let before = might(&g, enemy);
        showdown(&mut g, A);
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), [enemy]);
        select(&mut s, enemy);
        settle(&mut s);
        assert_eq!(might(s.duel(), enemy), before - penalty);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn private_inspection_allows_reorder_and_recycling_before_draw_and_xp() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for bloom in [true, false] {
        let mut g = funded(&pack);
        let second = top(&mut g, "long-sword");
        let first = top(&mut g, "daring-poro");
        let source = put(
            &mut g,
            if bloom {
                "scryer-s-bloom"
            } else {
                "mysterious-chronomancer"
            },
            A,
            SeatZone::Hand,
        );
        let mut s = Session::new(g);
        if bloom {
            act(&mut s, source, PriorityActionKind::PlayGear, None);
            settle(&mut s);
            let mut g = s.duel().clone();
            g.invalidate_priority_ballot();
            let gear = g.world().bind_entity(source.entity).unwrap();
            assert_eq!(pose(&g, gear), EXHAUSTED);
            assert!(!can_activate(&g, gear));
            g.entry.world.set_orientation(gear.entity, READY).unwrap();
            s = Session::new(g);
            activate(&mut s, gear);
            assert!(!s.duel().is_live(gear));
            settle(&mut s);
        } else {
            deploy(&mut s, source);
        }
        assert_eq!(next(&mut s).actor, A);
        assert_eq!(s.observe(A).unwrap().candidates().unwrap().len(), 2);
        assert!(s.observe(B).unwrap().candidates().is_none());
        submit(
            &mut s,
            SessionInput::Set(if bloom { vec![0] } else { vec![] }),
        );
        if !bloom {
            select(&mut s, second);
        }
        settle(&mut s);
        if bloom {
            assert!(
                cards_at(s.duel(), SeatZone::Hand)
                    .iter()
                    .any(|x| x.entity == second.entity)
            );
            let xp = tcg_core::play::ResourceId(
                pack_symbol(s.duel().pack, "resource", "experience").unwrap() as u8,
            );
            assert_eq!(s.duel().resources.amount(A, xp), Some(1));
            assert_eq!(
                s.duel().resources.amount(A, s.duel().rules.runes.energy()),
                Some(18)
            );
        } else {
            assert_eq!(&cards_at(s.duel(), SeatZone::Deck)[..2], &[second, first]);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn palace_wins_only_on_own_exact_four_and_four_before_turn_draw() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (cards, units, own) in [
        (4, 4, true),
        (5, 4, true),
        (3, 4, true),
        (4, 3, true),
        (4, 5, true),
        (4, 4, false),
    ] {
        let mut g = funded(&pack);
        if own {
            advance_turn(&mut g, A);
        }
        g.begin_ending(if own { B } else { A }).unwrap();
        g.finish_ending().unwrap();
        hand(&mut g, cards);
        put(&mut g, "gutter-palace", A, SeatZone::Base);
        put(&mut g, "daring-poro", A, SeatZone::Base);
        let sites = g.zones().fields;
        for i in 0..units {
            place(&mut g, "riftbound:daring-poro", A, sites[i % 2]);
        }
        place(&mut g, "riftbound:daring-poro", B, sites[0]);
        let mut s = Session::new(g);
        let win = own && cards == 4 && units == 4;
        for _ in 0..8 {
            match s.advance().unwrap() {
                SessionProgress::Finished { winner } => {
                    assert_eq!(winner, A);
                    break;
                }
                SessionProgress::Choice(req) if req.phase == SessionPhase::TriggerOrder => {
                    choose(&mut s, |_| true)
                }
                SessionProgress::Choice(_)
                    if matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)) =>
                {
                    pass(&mut s)
                }
                _ => break,
            }
        }
        assert_eq!(
            s.duel().turn.winner(),
            win.then_some(A),
            "{cards} {units} {own}"
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn palace_pays_a_card_and_exhausts_for_a_one_might_deflect_bird() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for to_field in [false, true] {
        let mut g = funded(&pack);
        hand(&mut g, 0);
        let source = put(&mut g, "gutter-palace", A, SeatZone::Base);
        assert!(!can_activate(&g, source));
        let card = put(&mut g, "daring-poro", A, SeatZone::Hand);
        let site = g.zones().fields[0];
        if to_field {
            place(&mut g, "riftbound:daring-poro", A, site);
            g.fields[0].controller = Some(A);
            g.sync_site_controllers();
        }
        let dest = if to_field {
            site
        } else {
            zone(&g, SeatZone::Base)
        };
        let mut s = Session::new(g);
        activate(&mut s, source);
        select(&mut s, card);
        for _ in 0..8 {
            match s.advance().unwrap() {
                SessionProgress::Choice(req)
                    if matches!(
                        req.phase,
                        SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
                    ) =>
                {
                    choose(&mut s, |a| a.aux == u16::from(dest.0));
                }
                SessionProgress::Choice(_)
                    if matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)) =>
                {
                    pass(&mut s);
                }
                _ => break,
            }
        }
        settle(&mut s);
        let g = s.duel();
        assert_eq!(pose(g, source), EXHAUSTED);
        assert!(
            cards_at(g, SeatZone::Trash)
                .iter()
                .any(|x| x.entity == card.entity)
        );
        let bird = g
            .zone_members(dest)
            .unwrap()
            .into_iter()
            .find(|&x| g.is_token(x) == Some(true))
            .unwrap();
        assert_eq!(might(g, bird), 1);
        assert_eq!(
            g.has_keyword(bird, pack_symbol(g.pack, "keyword", "Deflect").unwrap()),
            Some(true)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn armorer_only_recovers_a_friendly_field_gear_if_one_energy_is_paid() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (owner, field, pay) in [
        (A, true, true),
        (A, true, false),
        (B, true, false),
        (A, false, false),
    ] {
        let mut g = funded(&pack);
        let source = put(&mut g, "battlefield-armorer", A, SeatZone::Base);
        let site = if field {
            g.zones().fields[0]
        } else {
            zone(&g, SeatZone::Base)
        };
        let gear = place(&mut g, "riftbound:long-sword", owner, site);
        g.emit(
            Origin {
                actor: B,
                source,
                chain_item: None,
            },
            VmIntent::Destroy { cards: vec![gear] },
        )
        .unwrap();
        let mut s = Session::new(g);
        if field && owner == A {
            choose(&mut s, |a| {
                a.kind
                    == if pay {
                        trigger_fee::PAY_TRIGGER_FEE
                    } else {
                        trigger_fee::SKIP_TRIGGER_FEE
                    }
            });
        }
        settle(&mut s);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand)
                .iter()
                .any(|x| x.entity == gear.entity),
            pay
        );
        assert_eq!(
            s.duel().resources.amount(A, s.duel().rules.runes.energy()),
            Some(20 - u32::from(pay))
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn signpost_uses_a_distinct_ready_donor_and_its_location() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let gear = put(&mut g, "forgotten-signpost", A, SeatZone::Base);
    let moving = put(&mut g, "veteran-poro", A, SeatZone::Base);
    assert!(!can_activate(&g, gear));
    let site = g.zones().fields[0];
    let donor = place(&mut g, "riftbound:daring-poro", A, site);
    put(&mut g, "veteran-poro", B, SeatZone::Base);
    g.fields[0].controller = Some(A);
    g.sync_site_controllers();
    let mut s = Session::new(g);
    activate(&mut s, gear);
    select(&mut s, moving);
    assert_eq!(candidates(&mut s), [donor]);
    select(&mut s, donor);
    assert_eq!(pose(s.duel(), gear), EXHAUSTED);
    assert_eq!(pose(s.duel(), donor), EXHAUSTED);
    settle(&mut s);
    assert_eq!(s.duel().entity_zone(moving), Some(site));
    assert_eq!(pose(s.duel(), moving), READY);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn angler_requires_a_site_and_the_opponent_selects_their_own_mover() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let at_base = put(&mut g, "angler-wyrm", A, SeatZone::Base);
    assert!(!can_activate(&g, at_base));
    let site = g.zones().fields[0];
    let source = place(&mut g, "riftbound:angler-wyrm", A, site);
    let first = put(&mut g, "veteran-poro", B, SeatZone::Base);
    let second = put(&mut g, "daring-poro", B, SeatZone::Base);
    g.fields[0].controller = Some(A);
    g.sync_site_controllers();
    let mut s = Session::new(g);
    activate(&mut s, source);
    assert_eq!(settle(&mut s).actor, B);
    assert_eq!(candidates(&mut s), [first, second]);
    select(&mut s, second);
    settle(&mut s);
    assert_eq!(s.duel().entity_zone(second), Some(site));
    assert_ne!(s.duel().entity_zone(first), Some(site));
    assert_eq!(pose(s.duel(), source), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ezreal_deals_ability_damage_on_either_role_and_can_move_to_base() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for attacker in [A, B] {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        let source = place(&mut g, "riftbound:ezreal-dashing", A, site);
        let enemy = place(&mut g, "riftbound:mountain-drake", B, site);
        place(&mut g, "riftbound:veteran-poro", B, remote);
        showdown(&mut g, attacker);
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), [enemy]);
        select(&mut s, enemy);
        settle(&mut s);
        let g = s.duel();
        assert_eq!(g.can_assign_combat_damage(source), Some(false));
        assert_eq!(
            g.counter(enemy, pack_symbol(g.pack, "counter", "damage").unwrap()),
            Some(might(g, source))
        );
    }
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let source = place(&mut g, "riftbound:ezreal-dashing", A, site);
    let mut s = Session::new(g);
    activate(&mut s, source);
    settle(&mut s);
    assert_eq!(
        s.duel().entity_zone(source),
        Some(zone(s.duel(), SeatZone::Base))
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn shadow_enters_ready_only_at_a_battlefield_and_stuns_only_attackers_here() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for field in [false, true] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:veteran-poro", A, site);
        g.fields[0].controller = Some(A);
        g.sync_site_controllers();
        let source = put(&mut g, "shadow", A, SeatZone::Hand);
        let dest = if field {
            site
        } else {
            zone(&g, SeatZone::Base)
        };
        let mut s = Session::new(g);
        act(&mut s, source, PriorityActionKind::PlayUnit, Some(dest));
        settle(&mut s);
        assert_eq!(
            pose(s.duel(), source),
            if field { READY } else { EXHAUSTED }
        );
    }
    let mut g = funded(&pack);
    let [site, other] = g.zones().fields;
    let source = place(&mut g, "riftbound:shadow", A, site);
    let target = place(&mut g, "riftbound:veteran-poro", B, site);
    place(&mut g, "riftbound:veteran-poro", B, other);
    assert!(!can_activate(&g, source));
    showdown(&mut g, B);
    let mut s = Session::new(g);
    if next(&mut s).actor == B {
        pass(&mut s);
    }
    activate(&mut s, source);
    assert_eq!(candidates(&mut s), [target]);
    select(&mut s, target);
    settle(&mut s);
    assert_eq!(s.duel().can_assign_combat_damage(target), Some(false));
    assert_eq!(
        s.duel().has_keyword(
            target,
            pack_symbol(s.duel().pack, "keyword", "Stun").unwrap()
        ),
        Some(true)
    );
    assert_eq!(pose(s.duel(), source), EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn fae_dragon_buffs_up_to_four_and_each_spent_buff_creates_exhausted_gold() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for n in [0, 4] {
        let mut g = funded(&pack);
        let friends: Vec<_> = (0..5)
            .map(|_| put(&mut g, "veteran-poro", A, SeatZone::Base))
            .collect();
        // Isolate the dragon's targets from the fixture legend's optional 7+ trigger.
        g.entry
            .world
            .retire_entity(cards_at(&g, SeatZone::Legend)[0])
            .unwrap();
        let enemy = put(&mut g, "veteran-poro", B, SeatZone::Base);
        let dragon = put(&mut g, "fae-dragon", A, SeatZone::Hand);
        let kraken = put(&mut g, "kraken-hunter", A, SeatZone::Hand);
        let base = zone(&g, SeatZone::Base);
        let buff = pack_symbol(g.pack, "counter", "buff").unwrap();
        let mut s = Session::new(g);
        deploy(&mut s, dragon);
        if matches!(next(&mut s).phase, SessionPhase::TriggerOrder) {
            choose(&mut s, |_| true);
        }
        let options = candidates(&mut s);
        assert!(!options.contains(&enemy));
        assert_eq!(
            s.observe(A).unwrap().choice_schema(),
            Some(ChoiceSchema::Set { min: 0, max: 4 })
        );
        submit(&mut s, SessionInput::Set((0..n).collect()));
        settle(&mut s);
        for (i, &unit) in friends.iter().enumerate() {
            assert_eq!(
                s.duel().counter(unit, buff).unwrap_or_default(),
                i32::from(i < usize::from(n))
            );
        }
        if n > 0 {
            act(&mut s, kraken, PriorityActionKind::PlayUnit, Some(base));
            submit(&mut s, SessionInput::Set(vec![0, 1]));
            settle(&mut s);
            let g = s.duel();
            let gold: Vec<_> = cards_at(g, SeatZone::Base)
                .into_iter()
                .filter(|&x| g.is_token(x) == Some(true))
                .collect();
            assert_eq!(gold.len(), 2);
            for x in gold {
                assert_eq!(pose(g, x), EXHAUSTED);
            }
        }
    }
}

fn offers(s: &mut Session<'_>, card: EntityRef, kind: PriorityActionKind) -> bool {
    let actor = next(s).actor;
    let h = public_projection_tests::handle(s.duel(), actor, card);
    s.observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(|x| x.kind == kind as u16 && x.subject == Some(h))
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn anvil_tracks_each_banished_incarnation_through_next_ending_and_charges_normal_costs() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let unrelated = put(&mut g, "veteran-poro", A, SeatZone::Banish);
    let second = top(&mut g, "long-sword");
    let first = top(&mut g, "veteran-poro");
    let source = put(&mut g, "runeblade-anvil", A, SeatZone::Hand);
    let mut s = Session::new(g);
    act(&mut s, source, PriorityActionKind::PlayGear, None);
    settle(&mut s);
    let gear = s.duel().world().bind_entity(source.entity).unwrap();
    activate(&mut s, gear);
    settle(&mut s);
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    let banished = cards_at(&g, SeatZone::Banish);
    assert_eq!(banished.len(), 3);
    let [unit, equipment] = [first, second].map(|x| g.world().bind_entity(x.entity).unwrap());
    let mut s = Session::new(g.clone());
    assert!(!offers(&mut s, unrelated, PriorityActionKind::PlayUnit));
    assert!(offers(&mut s, equipment, PriorityActionKind::PlayGear));
    let energy = g.rules.runes.energy();
    let before = g.resources.amount(A, energy).unwrap();
    deploy(&mut s, unit);
    assert_eq!(s.duel().resources.amount(A, energy), Some(before - 2));
    // Cards banished on A's own turn expire once A's Ending Phase begins.
    advance_turn(&mut g, A);
    advance_turn(&mut g, B);
    fund(&mut g);
    let mut s = Session::new(g);
    assert!(!offers(&mut s, unit, PriorityActionKind::PlayUnit));
    assert!(!offers(&mut s, equipment, PriorityActionKind::PlayGear));

    // When Runeblade Anvil leaves the board on an opponent's turn, A's next
    // Ending Phase is on A's following turn, so the banished card remains
    // playable throughout that next turn and expires when its Ending Phase begins.
    let mut g = funded(&pack);
    let anvil = put(&mut g, "runeblade-anvil", A, SeatZone::Base);
    let opp_turn_card = top(&mut g, "long-sword");
    advance_turn(&mut g, A);
    g.emit(
        Origin {
            actor: B,
            source: anvil,
            chain_item: None,
        },
        VmIntent::Destroy { cards: vec![anvil] },
    )
    .unwrap();
    let mut s = Session::new(g);
    settle(&mut s);
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    let banished_card = g.world().bind_entity(opp_turn_card.entity).unwrap();
    advance_turn(&mut g, B);
    fund(&mut g);
    let mut s = Session::new(g.clone());
    assert!(offers(&mut s, banished_card, PriorityActionKind::PlayGear));
    act(&mut s, banished_card, PriorityActionKind::PlayGear, None);
    settle(&mut s);
    assert!(!s.duel().is_live(banished_card));
    advance_turn(&mut g, A);
    advance_turn(&mut g, B);
    fund(&mut g);
    let mut s = Session::new(g);
    assert!(!offers(&mut s, banished_card, PriorityActionKind::PlayGear));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn anvil_permission_includes_spells_but_cannot_ignore_an_unpayable_price() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let first = top(&mut g, "consult-the-past");
    let source = put(&mut g, "runeblade-anvil", A, SeatZone::Hand);
    let mut s = Session::new(g);
    act(&mut s, source, PriorityActionKind::PlayGear, None);
    settle(&mut s);
    let spell = s.duel().world().bind_entity(first.entity).unwrap();
    assert!(offers(&mut s, spell, PriorityActionKind::PlaySpell));
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    settle(&mut s);
    assert!(!s.duel().is_live(spell));
    for card in cards_at(&g, SeatZone::Runes) {
        g.entry.world.retire_entity(card).unwrap();
    }
    g.resources.set(A, g.rules.runes.energy(), 0).unwrap();
    assert!(!offers(
        &mut Session::new(g),
        spell,
        PriorityActionKind::PlaySpell
    ));
}
