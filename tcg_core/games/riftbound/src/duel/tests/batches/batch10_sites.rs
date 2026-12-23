//! Real-pack site triggers, dynamic scoring and paid destinations.
use super::batch4_burrow::{A, Game, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, fund, funded, might, pass, select, settle};
use super::*;
use crate::{
    points::{PointAward, PointReason},
    resources::RuneDomain,
    triggers::target_ballot::TriggerActionKind,
};

const LIST: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
);

fn site<'p>(pack: &PackView<'p>, name: &str) -> Game<'p> {
    // Some older sites are not tournament legal. Inject their real definitions
    // before duel initialization, without changing validation for legal lists.
    let mut entry = setup_duel(pack, LIST).entry;
    let site = &mut entry.battlefields[0];
    site.definition = CardDefId(
        pack.body
            .cards
            .iter()
            .position(|c| pack.body.strings[c.card_id.to_native() as usize].as_str() == name)
            .unwrap() as u32,
    );
    entry
        .world
        .set_definition(site.card.entity, site.definition)
        .unwrap();
    let mut g = Duel::from_opening(pack, entry).unwrap();
    fund(&mut g);
    g
}

fn control(g: &mut Game<'_>, actor: SeatId) {
    g.fields[0].controller = Some(actor);
    g.sync_site_controllers();
}
fn conquer(g: &mut Game<'_>) {
    control(g, A);
    g.score(
        BattlefieldScore {
            actor: A,
            site: g.zones().fields[0],
            kind: UnitScoringKind::Conquer,
        },
        session::score_policy(g),
    )
    .unwrap();
}
fn hold(g: &mut Game<'_>) {
    advance_turn(g, A);
    g.begin_ending(B).unwrap();
    g.finish_ending().unwrap();
    control(g, A);
}
fn total(g: &Game<'_>, actor: SeatId) -> u32 {
    g.turn.scores().points(actor).unwrap()
}
fn fee(s: &mut Session<'_>, pay: bool) {
    choose(s, |a| {
        a.kind
            == if pay {
                trigger_fee::PAY_TRIGGER_FEE
            } else {
                trigger_fee::SKIP_TRIGGER_FEE
            }
    });
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn victory_target_tracks_selected_battlefields_and_history_gaps() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for special in [false, true] {
        let mut g = if special {
            site(&pack, "riftbound:aspirant-s-climb")
        } else {
            funded(&pack)
        };
        let expected = if special { 9 } else { 8 };
        let score = g.turn.scores_mut();
        score
            .gain_points(
                PointAward {
                    actor: A,
                    amount: 5,
                    reason: PointReason::CardEffect,
                    site: None,
                },
                false,
                false,
            )
            .unwrap();
        let mut s = Session::new(g);
        next(&mut s);
        assert_eq!(s.duel().turn.scores().victory_target(), expected);
        let mut track = *s.duel().turn.scores();
        for points in 6..=9 {
            track
                .gain_points(
                    PointAward {
                        actor: A,
                        amount: 1,
                        reason: PointReason::CardEffect,
                        site: None,
                    },
                    false,
                    false,
                )
                .unwrap();
            assert_eq!(
                track.winner(s.duel().threshold),
                (points >= expected).then_some(A)
            );
        }
        for (actor, metric) in [(A, "victory_gap"), (B, "nearest_opponent_victory_gap")] {
            assert_eq!(
                s.duel()
                    .player_metric(actor, pack_symbol(pack.body, "metric", metric).unwrap()),
                Some(expected as i32 - 5)
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn opening_sites_fire_once_for_each_player() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, points, bonus) in [
        ("riftbound:obelisk-of-power", 0, 1),
        ("riftbound:the-arena-s-greatest", 1, 0),
    ] {
        let mut g = site(&pack, name);
        g.begin_ending(A).unwrap();
        g.finish_ending().unwrap();
        for (actor, n) in [(B, 1), (A, 0), (B, 0)] {
            let runes = g.zones().owned(actor, SeatZone::Runes).unwrap();
            let count = g.zone_members(runes).unwrap().len();
            let before = total(&g, actor);
            let limit = g.turn.base_channel_limit();
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(total(s.duel(), actor), before + n * points);
            assert_eq!(
                s.duel().zone_members(runes).unwrap().len(),
                count + usize::from(limit) + n as usize * bonus
            );
            g = s.duel().clone();
            g.begin_ending(actor).unwrap();
            g.finish_ending().unwrap();
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn grand_plaza_checks_only_local_friendly_units_on_hold() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for n in [6, 7, 8] {
        let mut g = site(&pack, "riftbound:the-grand-plaza");
        let [here, other] = g.zones().fields;
        for _ in 0..n {
            place(&mut g, "riftbound:daring-poro", A, here);
        }
        place(&mut g, "riftbound:daring-poro", A, other);
        place(&mut g, "riftbound:long-sword", A, here);
        hold(&mut g);
        let mut s = Session::new(g);
        for _ in 0..10 {
            match s.advance().unwrap() {
                SessionProgress::Choice(_)
                    if matches!(s.duel().turn.priority().window(), Window::SpellPriority(_)) =>
                {
                    pass(&mut s)
                }
                _ => break,
            }
        }
        assert_eq!(s.duel().turn.winner(), (n >= 7).then_some(A));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_009_hold_and_later_conquer_activation_each_trigger_hunt_once() {
    use sha2::{Digest, Sha256};
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = site(&pack, "riftbound:reckoner-s-arena");
    let [here, other] = g.zones().fields;
    place(&mut g, "riftbound:gemhand-hunter", A, here);
    place(&mut g, "riftbound:master-yi-tempered", A, other);
    let xp =
        tcg_core::play::ResourceId(pack_symbol(g.pack, "resource", "experience").unwrap() as u8);
    hold(&mut g);
    let mut s = Session::new(g);
    // The frozen tournament pack predates the Arena scoring trait. It can
    // only dispatch the unit's own Hold, with no Arena trigger or second Hunt.
    if format!("{:x}", Sha256::digest(&bytes[..]))
        == "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
    {
        assert!(pack_symbol(pack.body, "trait", "hold_activates_conquer").is_none());
        let before = s.duel().resources.amount(A, xp).unwrap();
        settle(&mut s);
        assert_eq!(total(s.duel(), A), 1);
        assert_eq!(s.duel().resources.amount(A, xp), Some(before + 1));
        return;
    }
    assert_eq!(next(&mut s).phase, SessionPhase::TriggerOrder);
    let pending = s.duel().pending_triggers();
    assert_eq!(pending.len(), 2);
    assert_eq!(
        pending
            .iter()
            .filter(|t| t.conquer_activation() == Some(here))
            .count(),
        1
    );
    assert_eq!(pending.iter().filter(|t| t.hunt().is_some()).count(), 1);
    let before = s.duel().resources.amount(A, xp).unwrap();
    settle(&mut s);
    assert_eq!(total(s.duel(), A), 1);
    assert_eq!(s.duel().resources.amount(A, xp), Some(before + 2));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn arena_dispatches_only_local_unit_conquer_effects_without_an_extra_point() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for local in [true, false] {
        let mut g = site(&pack, "riftbound:reckoner-s-arena");
        let [here, other] = g.zones().fields;
        place(
            &mut g,
            "riftbound:plundering-poro",
            A,
            if local { here } else { other },
        );
        place(&mut g, "riftbound:daring-poro", A, here);
        hold(&mut g);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(total(s.duel(), A), 1);
        assert_eq!(cards_at(s.duel(), SeatZone::Base).len(), usize::from(local));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn sentinel_repeats_local_holds_and_adds_power_only_when_main_starts() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for local in [true, false] {
        let mut g = funded(&pack);
        let [here, other] = g.zones().fields;
        place(
            &mut g,
            "riftbound:blue-sentinel",
            A,
            if local { here } else { other },
        );
        place(&mut g, "riftbound:dunebreaker", A, here);
        hold(&mut g);
        let count = cards_at(&g, SeatZone::Hand).len();
        let id = g.rules.runes.wild();
        let mut s = Session::new(g);
        next(&mut s);
        assert_eq!(s.duel().resources.amount(A, id), Some(0));
        settle(&mut s);
        assert_eq!(
            s.duel().resources.amount(A, id),
            Some(if local { 2 } else { 0 })
        );
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            count + if local { 5 } else { 3 }
        );
        assert_eq!(total(s.duel(), A), 1);
        assert!(s.duel().turn.priority().chain().is_empty());
    }
    // Each source adds one copy of each original hold. Copies cannot copy
    // one another, and activating the delayed Add gives no spell priority.
    let mut g = funded(&pack);
    let here = g.zones().fields[0];
    for _ in 0..2 {
        place(&mut g, "riftbound:blue-sentinel", A, here);
    }
    hold(&mut g);
    let id = g.rules.runes.wild();
    let mut s = Session::new(g);
    settle(&mut s);
    assert_eq!(s.duel().resources.amount(A, id), Some(6));
    assert_eq!(total(s.duel(), A), 1);
    assert!(s.duel().turn.priority().chain().is_empty());
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn otterpus_replaces_only_early_site_points() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for turn in 1..=3 {
        let mut g = funded(&pack);
        for _ in 1..turn {
            advance_turn(&mut g, A);
            advance_turn(&mut g, B);
        }
        put(&mut g, "otterpus", B, SeatZone::Base);
        let count = cards_at(&g, SeatZone::Hand).len();
        g.turn
            .scores_mut()
            .gain_points(
                PointAward {
                    actor: A,
                    amount: 1,
                    reason: PointReason::CardEffect,
                    site: None,
                },
                false,
                false,
            )
            .unwrap();
        conquer(&mut g);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            count + usize::from(turn <= 2)
        );
        assert_eq!(total(s.duel(), A), 1 + u32::from(turn > 2));
    }
    for second_turn in [true, false] {
        let mut g = funded(&pack);
        if !second_turn {
            advance_turn(&mut g, A);
            advance_turn(&mut g, B);
        }
        put(&mut g, "otterpus", A, SeatZone::Base);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:daring-poro", A, site);
        hold(&mut g);
        let count = cards_at(&g, SeatZone::Hand).len();
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            count + 1 + usize::from(second_turn)
        );
        assert_eq!(total(s.duel(), A), u32::from(!second_turn));
    }
    // Turn 5 is A's third turn (turns_started == [3, 2]). B conquering during
    // A's turn is not during B's first or second turn, so B must score 1 point.
    let mut g = funded(&pack);
    for _ in 0..2 {
        advance_turn(&mut g, A);
        advance_turn(&mut g, B);
    }
    assert_eq!(g.turn.active(), A);
    assert_eq!(g.turn.turns_started(), [3, 2]);
    put(&mut g, "otterpus", A, SeatZone::Base);
    let site = g.zones().fields[0];
    let b_hand = g.zones().owned(B, SeatZone::Hand).unwrap();
    let before_hand = g.zone_members(b_hand).unwrap().len();
    control(&mut g, B);
    g.score(
        BattlefieldScore {
            actor: B,
            site,
            kind: UnitScoringKind::Conquer,
        },
        session::score_policy(&g),
    )
    .unwrap();
    assert_eq!(total(&g, B), 1);
    assert_eq!(g.zone_members(b_hand).unwrap().len(), before_hand);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn dais_returns_the_paid_unit_and_places_one_local_soldier() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for accept in [true, false] {
        let mut g = site(&pack, "riftbound:emperor-s-dais");
        let [here, other] = g.zones().fields;
        let unit = place(&mut g, "riftbound:daring-poro", A, here);
        place(&mut g, "riftbound:daring-poro", A, other);
        let hand = cards_at(&g, SeatZone::Hand).len();
        conquer(&mut g);
        let mut s = Session::new(g);
        fee(&mut s, accept);
        settle(&mut s);
        if accept {
            assert_eq!(candidates(&mut s), [unit]);
            select(&mut s, unit);
            // Returning is part of the same finalization cost as the energy.
            assert_eq!(cards_at(s.duel(), SeatZone::Hand).len(), hand + 1);
            assert!(s.duel().zone_members(here).unwrap().is_empty());
            settle(&mut s);
        }
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            hand + usize::from(accept)
        );
        let locals = s.duel().zone_members(here).unwrap();
        assert_eq!(locals.len(), 1);
        assert_eq!(s.duel().is_token(locals[0]), Some(accept));
        if accept {
            assert_eq!(might(s.duel(), locals[0]), 2);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn star_spring_excludes_entrant_and_only_the_first_play_here_can_move() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = site(&pack, "riftbound:star-spring");
    let [here, other] = g.zones().fields;
    control(&mut g, A);
    let ally = place(&mut g, "riftbound:daring-poro", A, here);
    place(&mut g, "riftbound:daring-poro", A, other);
    let cards = [0, 1].map(|_| put(&mut g, "daring-poro", A, SeatZone::Hand));
    let mut s = Session::new(g);
    for (i, card) in cards.into_iter().enumerate() {
        act(&mut s, card, PriorityActionKind::PlayUnit, Some(here));
        settle(&mut s);
        if i == 0 {
            choose(&mut s, |a| a.kind == TriggerActionKind::Accept as u16);
            assert_eq!(candidates(&mut s), [ally]);
            select(&mut s, ally);
            settle(&mut s);
        }
        assert_eq!(
            s.duel().entity_zone(ally),
            Some(zone(s.duel(), SeatZone::Base))
        );
        assert!(matches!(s.duel().turn.priority().window(), Window::Main(_)));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn dragon_destination_has_separate_paid_and_ordinary_routes() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for owner in [Some(A), Some(B), None] {
        let mut g = site(&pack, "riftbound:dragon-roost");
        let here = g.zones().fields[0];
        g.fields[0].controller = owner;
        g.sync_site_controllers();
        let dragon = put(&mut g, "corrupted-dragon", A, SeatZone::Hand);
        let other = put(&mut g, "veteran-poro", A, SeatZone::Hand);
        let power = |g: &Game<'_>| {
            RuneDomain::ALL
                .iter()
                .map(|&d| g.resources.amount(A, g.rules.runes.power(d)).unwrap())
                .sum::<u32>()
        };
        let before = power(&g);
        let mut s = Session::new(g);
        next(&mut s);
        let handle = public_projection_tests::handle(s.duel(), A, other);
        assert_eq!(
            s.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .any(|c| c.subject == Some(handle)
                    && c.aux == u16::from(here.0)
                    && c.kind == PriorityActionKind::PlayUnit as u16),
            owner == Some(A)
        );
        let handle = public_projection_tests::handle(s.duel(), A, dragon);
        let route = |c: &CandidateAction| {
            c.subject == Some(handle)
                && c.aux == u16::from(here.0)
                && c.kind == PriorityActionKind::PlayUnit as u16
        };
        let paid = crate::ballots::UNIT_DESTINATION_FEE;
        let flags = s
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .filter(|c| route(c))
            .map(|c| c.flags)
            .collect::<Vec<_>>();
        assert_eq!(
            flags,
            if owner == Some(A) {
                vec![0, paid]
            } else {
                vec![paid]
            }
        );
        let mut paid_session = s.clone();
        choose(&mut paid_session, |c| route(c) && c.flags == paid);
        assert_eq!(before - power(paid_session.duel()), 4);
        act(&mut s, dragon, PriorityActionKind::PlayUnit, Some(here));
        assert_eq!(
            before - power(s.duel()),
            if owner == Some(A) { 2 } else { 4 }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn extra_legends_require_permission_distinct_names_and_matching_reserve() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    // Check Neutral against a second legend's domains as well.
    let alternate = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/shenzhen-1212-01-ezreal.json"
    )
    .replace(
        "riftbound:traveling-merchant",
        "riftbound:neeko-blending-in",
    );
    setup_duel(&pack, &alternate);
    let list = LIST.replace("riftbound:siphoning-strike", "riftbound:neeko-blending-in");
    for (names, legal) in [
        (vec![], true),
        (vec!["heart-of-the-tempest"], true),
        (vec!["heart-of-the-tempest", "chem-baroness"], true),
        (vec!["curator-of-the-sands"], false),
        (vec!["heart-of-the-tempest", "heart-of-the-tempest"], false),
        (
            vec![
                "heart-of-the-tempest",
                "chem-baroness",
                "relentless-storm",
                "grandmaster-at-arms",
            ],
            false,
        ),
        (
            vec!["heart-of-the-tempest", "chem-baroness", "relentless-storm"],
            true,
        ),
    ] {
        let mut list: serde_json::Value = serde_json::from_str(&list).unwrap();
        list["deck"]["sections"]["extra_legends"] = serde_json::json!(
            names
                .iter()
                .map(|n| serde_json::json!({"card_id":format!("riftbound:{n}"),"count":1}))
                .collect::<Vec<_>>()
        );
        if !names.is_empty() && legal {
            let without = list["deck"]
                .to_string()
                .replace("riftbound:neeko-blending-in", "riftbound:siphoning-strike");
            let deck: DeckSpec = serde_json::from_str(&without).unwrap();
            assert!(
                Opening::new(
                    &pack,
                    [&deck, &deck],
                    Some(A),
                    Xoshiro256PlusPlus::from_seed(1)
                )
                .is_err()
            );
        }
        let deck: DeckSpec = serde_json::from_value(list["deck"].clone()).unwrap();
        let trial = Opening::new(
            &pack,
            [&deck, &deck],
            Some(A),
            Xoshiro256PlusPlus::from_seed(1),
        );
        if !legal {
            assert!(trial.is_err(), "{names:?}");
            continue;
        }
        let mut opening = trial.unwrap();
        for seat in [A, B] {
            let OpeningProgress::Mulligan { request_id, .. } = opening.advance() else {
                panic!()
            };
            opening.submit_mulligan(seat, request_id, &[]).unwrap();
        }
        opening.finish_empty_beginning().unwrap();
        let mut g = Duel::from_opening(&pack, opening.into_first_main().unwrap()).unwrap();
        fund(&mut g);
        let neeko = put(&mut g, "neeko-blending-in", A, SeatZone::Hand);
        let duplicate = put(&mut g, "neeko-blending-in", A, SeatZone::Hand);
        let sword = put(&mut g, "blade-of-the-ruined-king", A, SeatZone::Base);
        let host = put(&mut g, "daring-poro", A, SeatZone::Base);
        let mut s = Session::new(g);
        let on_board = super::batch8_entry::deploy(&mut s, neeko);
        if !names.is_empty() {
            assert_eq!(candidates(&mut s).len(), names.len());
            assert!(s.observe(B).unwrap().candidates().is_none());
            choose(&mut s, |_| true);
            settle(&mut s);
        }
        assert_eq!(
            cards_at(s.duel(), SeatZone::Legend).len(),
            1 + usize::from(!names.is_empty())
        );
        let mut keep = None;
        if names.len() == 3 {
            let first_added = s.duel().added_legends[0].1;
            super::batch8_entry::deploy(&mut s, duplicate);
            assert_eq!(candidates(&mut s).len(), 2);
            choose(&mut s, |_| true);
            settle(&mut s);
            let legends = cards_at(s.duel(), SeatZone::Legend);
            assert_eq!(legends.len(), 3);
            assert!(legends.contains(&first_added));
            keep = Some(s.duel().added_legends[1].1);
        }
        act(&mut s, sword, PriorityActionKind::ActivateGear, None);
        select(&mut s, host);
        select(&mut s, on_board);
        settle(&mut s);
        let legends = cards_at(s.duel(), SeatZone::Legend);
        assert_eq!(legends.len(), 1 + usize::from(keep.is_some()));
        if let Some(other) = keep {
            assert!(legends.contains(&other));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn clockwork_replaces_one_type_and_might_grant_and_allows_normal_moves() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let source = put(&mut g, "lady-of-clockwork", A, SeatZone::Legend);
    let first = put(&mut g, "b-f-sword", A, SeatZone::Base);
    let second = put(&mut g, "the-zero-drive", A, SeatZone::Base);
    let enemy = put(&mut g, "long-sword", B, SeatZone::Base);
    let unit = pack_symbol(pack.body, "card_type", "unit").unwrap();
    let gear = pack_symbol(pack.body, "card_type", "gear").unwrap();
    let site = g.zones().fields[0];
    assert_eq!(g.has_card_type(first, unit), Some(false));
    for (chosen, other, cost) in [(first, second, 4), (second, first, 3)] {
        advance_turn(&mut g, A);
        advance_turn(&mut g, B);
        fund(&mut g);
        assert!(
            g.pending_triggers()
                .iter()
                .any(|t| t.origin.source == source)
        );
        let mut s = Session::new(g);
        fee(&mut s, true);
        assert!(!candidates(&mut s).contains(&enemy));
        select(&mut s, chosen);
        settle(&mut s);
        assert_eq!(s.duel().has_card_type(chosen, gear), Some(true));
        assert_eq!(s.duel().has_card_type(chosen, unit), Some(true));
        assert_eq!(might(s.duel(), chosen), cost);
        assert_eq!(s.duel().has_card_type(other, unit), Some(false));
        g = s.duel().clone();
        let mut contested = g.clone();
        place(&mut contested, "riftbound:master-bingwen", B, site);
        super::batch5a_spells::attack(&mut contested, 1);
        let mut fight = Session::new(contested);
        pass(&mut fight);
        pass(&mut fight);
        while settle(&mut fight).phase == SessionPhase::Combat {
            choose(&mut fight, |_| true);
        }
        let removed = fight.duel().world().bind_entity(chosen.entity).unwrap();
        assert_eq!(
            fight.duel().entity_zone(removed),
            Some(zone(fight.duel(), SeatZone::Trash))
        );
        assert_eq!(fight.duel().has_card_type(removed, unit), Some(false));
        assert_eq!(fight.duel().has_card_type(removed, gear), Some(true));
        choose(&mut s, |c| {
            c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
        });
        assert!(candidates(&mut s).contains(&chosen));
        select(&mut s, chosen);
        next(&mut s);
        assert_eq!(s.duel().world().locate(chosen.entity).unwrap().zone, site);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn clockwork_detaches_in_place_survives_cleanup_blocks_equip_and_recalls_when_switched() {
    use tcg_ir::vm::AttachmentEligibility;

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    put(&mut g, "lady-of-clockwork", A, SeatZone::Legend);
    let site = g.zones().fields[0];
    let base = zone(&g, SeatZone::Base);
    let poro = place(&mut g, "riftbound:daring-poro", A, site);
    let sword = place(&mut g, "riftbound:b-f-sword", A, site);
    let tome = put(&mut g, "ravenborn-tome", A, SeatZone::Base);
    let attached = g.rules.action_observers.attached.unwrap();
    g.apply_attachment(A, attached, sword, poro, AttachmentEligibility::Eligible)
        .unwrap();
    assert!(g.attachment_live(sword, poro));
    assert_eq!(might(&g, poro), 5);

    // Selecting an attached Equipment detaches it in place and leaves it on the
    // battlefield across cleanup because it is now a Unit Gear.
    advance_turn(&mut g, A);
    advance_turn(&mut g, B);
    fund(&mut g);
    let mut s = Session::new(g);
    fee(&mut s, true);
    select(&mut s, sword);
    settle(&mut s);
    assert!(!s.duel().attachment_live(sword, poro));
    assert_eq!(might(s.duel(), poro), 2);
    assert_eq!(might(s.duel(), sword), 4);
    assert!(s.duel().is_unit(sword));
    assert_eq!(s.duel().entity_zone(sword), Some(site));

    // Activating Equip on a Unit Gear does not attach it to another unit.
    act(&mut s, sword, PriorityActionKind::ActivateGear, None);
    select(&mut s, poro);
    settle(&mut s);
    assert!(!s.duel().attachment_live(sword, poro));
    assert_eq!(might(s.duel(), poro), 2);
    assert_eq!(s.duel().entity_zone(sword), Some(site));

    // Switching to another gear recalls the now non-unit Equipment to base.
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    advance_turn(&mut g, A);
    advance_turn(&mut g, B);
    fund(&mut g);
    let mut s = Session::new(g);
    fee(&mut s, true);
    select(&mut s, tome);
    settle(&mut s);
    assert!(!s.duel().is_unit(sword));
    assert_eq!(s.duel().entity_zone(sword), Some(base));
    assert!(s.duel().is_unit(tome));

    // Moving a non-Deploy, non-Equipment Unit Gear to a battlefield then
    // switching away also recalls it to base during cleanup.
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::Move as u16 && c.aux == u16::from(site.0)
    });
    select(&mut s, tome);
    pass(&mut s);
    pass(&mut s);
    settle(&mut s);
    assert_eq!(s.duel().entity_zone(tome), Some(site));
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    advance_turn(&mut g, A);
    advance_turn(&mut g, B);
    fund(&mut g);
    let mut s = Session::new(g);
    fee(&mut s, true);
    select(&mut s, sword);
    settle(&mut s);
    assert!(!s.duel().is_unit(tome));
    assert_eq!(s.duel().entity_zone(tome), Some(base));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn swain_requires_three_distinct_non_token_play_types_in_this_turn() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for include_gear in [false, true] {
        let mut g = funded(&pack);
        let site = g.zones().fields[0];
        place(&mut g, "riftbound:swain-visionary", A, site);
        let spell = put(&mut g, "cannon-barrage", A, SeatZone::Hand);
        let unit = put(&mut g, "daring-poro", A, SeatZone::Hand);
        let gear = put(&mut g, "b-f-sword", A, SeatZone::Hand);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut s);
        super::batch8_entry::deploy(&mut s, unit);
        if include_gear {
            act(&mut s, gear, PriorityActionKind::PlayGear, None);
            settle(&mut s);
        }
        let mut g = s.duel().clone();
        g.invalidate_priority_ballot();
        conquer(&mut g);
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(total(s.duel(), A), 1 + u32::from(include_gear));
    }
}
