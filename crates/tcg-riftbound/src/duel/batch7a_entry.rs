//! Entry orientation, disclosure and site-specific restrictions through the live session.
use super::batch4_burrow::{A, Game, Session, balance, next, reveal, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, select, settle};
use super::*;
use crate::{ballots::ACCELERATE, turn::EXHAUSTED};

fn entered(game: &Game<'_>, card: EntityRef, site: ZoneId, orientation: u8) -> EntityRef {
    assert_eq!(game.world().locate(card.entity).unwrap().zone, site);
    let unit = game.world().bind_entity(card.entity).unwrap();
    assert_eq!(
        game.world().resolve_entity(unit).unwrap().orientation,
        orientation
    );
    unit
}

fn can_move(session: &Session<'_>, card: EntityRef) -> bool {
    let mut trial = session.clone();
    next(&mut trial);
    let base = zone(trial.duel(), SeatZone::Base);
    let site = if trial.duel().entity_zone(card) == Some(base) {
        trial.duel().zones().fields[0]
    } else {
        base
    };
    let to_site = |a: &CandidateAction| {
        a.kind == PriorityActionKind::Move as u16 && a.aux == u16::from(site.0)
    };
    if !trial
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(to_site)
    {
        return false;
    }
    choose(&mut trial, to_site);
    assert_eq!(next(&mut trial).phase, SessionPhase::Move);
    super::batch5b_ezreal::candidates(&mut trial).contains(&card)
}

fn deployments(session: &mut Session<'_>, card: EntityRef) -> Vec<(u16, u16)> {
    assert_eq!(next(session).actor, A);
    let handle = public_projection_tests::handle(session.duel(), A, card);
    session
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|action| {
            action.kind == PriorityActionKind::PlayUnit as u16 && action.subject == Some(handle)
        })
        .map(|action| (action.aux, action.flags))
        .collect()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn construct_discloses_only_other_friendly_mechs_and_may_decline() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for show in [None, Some(SeatZone::Hand), Some(SeatZone::Base)] {
        let mut game = funded(&pack);
        let base = zone(&game, SeatZone::Base);
        let source = put(&mut game, "incorrigible-construct", A, SeatZone::Hand);
        let donor = put(
            &mut game,
            "incorrigible-construct",
            A,
            show.unwrap_or(SeatZone::Hand),
        );
        put(&mut game, "incorrigible-construct", B, SeatZone::Base);
        put(&mut game, "daring-poro", A, SeatZone::Hand);
        let mut session = Session::new(game);
        act(
            &mut session,
            source,
            PriorityActionKind::PlayUnit,
            Some(base),
        );
        assert!(matches!(
            next(&mut session).phase,
            SessionPhase::Priority(PriorityPrompt::ShowOff { .. })
        ));
        assert_eq!(session.duel().observe(B).unwrap().show_off_request(), None);
        let handle = public_projection_tests::handle(session.duel(), A, donor);
        let view = session.observe(A).unwrap();
        let donors: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .filter_map(|a| a.subject)
            .collect();
        assert_eq!(donors, [handle]);
        if show.is_some() {
            select(&mut session, donor);
        } else {
            choose(&mut session, |a| a.kind == show_off::SKIP_SHOW_OFF);
        }
        settle(&mut session);
        entered(
            session.duel(),
            source,
            base,
            if show.is_some() { READY } else { EXHAUSTED },
        );
        assert!(session.duel().is_live(donor));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn construct_alone_has_no_disclosure_and_enters_exhausted() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let base = zone(&game, SeatZone::Base);
    let source = put(&mut game, "incorrigible-construct", A, SeatZone::Hand);
    let mut session = Session::new(game);
    act(
        &mut session,
        source,
        PriorityActionKind::PlayUnit,
        Some(base),
    );
    settle(&mut session);
    entered(session.duel(), source, base, EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn monch_needs_an_opposing_stun_for_both_discount_and_ready_entry() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for owner in [None, Some(A), Some(B)] {
        let mut game = funded(&pack);
        let base = zone(&game, SeatZone::Base);
        let source = put(&mut game, "monch", A, SeatZone::Hand);
        let target = put(&mut game, "daring-poro", owner.unwrap_or(B), SeatZone::Base);
        let spell = put(&mut game, "rune-prison", A, SeatZone::Hand);
        let mut session = Session::new(game);
        if owner.is_some() {
            act(&mut session, spell, PriorityActionKind::PlaySpell, None);
            select(&mut session, target);
            settle(&mut session);
            assert_eq!(session.duel().can_assign_combat_damage(target), Some(false));
        }
        let before = balance(session.duel())[0];
        act(
            &mut session,
            source,
            PriorityActionKind::PlayUnit,
            Some(base),
        );
        settle(&mut session);
        let qualifies = owner == Some(B);
        assert_eq!(
            before - balance(session.duel())[0],
            if qualifies { 4 } else { 6 }
        );
        entered(
            session.duel(),
            source,
            base,
            if qualifies { READY } else { EXHAUSTED },
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn boar_locks_movement_only_for_its_own_free_ready_choice_until_turn_end() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (elect, external) in [(false, false), (true, false), (false, true)] {
        let mut game = funded(&pack);
        let base = zone(&game, SeatZone::Base);
        let site = if external {
            put(&mut game, "the-exile", A, SeatZone::Legend);
            let field = game.zones().fields[0];
            place(&mut game, "riftbound:daring-poro", A, field);
            game.fields[0].controller = Some(A);
            game.sync_site_controllers();
            field
        } else {
            base
        };
        let source = put(&mut game, "entrenched-boar", A, SeatZone::Hand);
        let before = balance(&game)[0];
        let mut session = Session::new(game);
        let opts = deployments(&mut session, source);
        assert_eq!(
            opts.iter()
                .filter(|(where_to, _)| *where_to == u16::from(site.0))
                .count(),
            2
        );
        let handle = public_projection_tests::handle(session.duel(), A, source);
        choose(&mut session, |a| {
            a.kind == PriorityActionKind::PlayUnit as u16
                && a.subject == Some(handle)
                && a.aux == u16::from(site.0)
                && (a.flags & ACCELERATE != 0) == elect
        });
        settle(&mut session);
        let unit = entered(
            session.duel(),
            source,
            site,
            if elect || external { READY } else { EXHAUSTED },
        );
        assert_eq!(before - balance(session.duel())[0], 2);
        assert_eq!(can_move(&session, unit), external);
        if elect {
            for _ in 0..2 {
                choose(&mut session, |a| {
                    a.kind == PriorityActionKind::EndTurn as u16
                });
                settle(&mut session);
            }
            assert!(can_move(&session, unit));
        }
    }
}

const GRIM: &str = "riftbound:perched-grimwyrm";

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn grimwyrm_needs_this_actors_conquest_of_the_exact_destination() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let hand = zone(&game, SeatZone::Hand);
    let source = place(&mut game, GRIM, A, hand);
    let sites = game.zones().fields;
    for (index, site) in sites.into_iter().enumerate() {
        place(&mut game, "riftbound:daring-poro", A, site);
        game.fields[index].controller = Some(A);
    }
    game.sync_site_controllers();
    assert!(deployments(&mut Session::new(game.clone()), source).is_empty());
    let site = sites[1];
    let score = BattlefieldScore {
        actor: A,
        site,
        kind: UnitScoringKind::Conquer,
    };
    let policy = session::score_policy(&game);
    assert!(matches!(
        game.score(score, policy).unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
    let mut session = Session::new(game);
    settle(&mut session);
    assert_eq!(deployments(&mut session, source), [(u16::from(site.0), 0)]);
    act(
        &mut session,
        source,
        PriorityActionKind::PlayUnit,
        Some(site),
    );
    settle(&mut session);
    entered(session.duel(), source, site, EXHAUSTED);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn grimwyrm_restriction_survives_a_play_from_the_deck() {
    use instructed_units::{SELECT_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT_DESTINATION};
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut session = reveal(&pack, &[GRIM, "riftbound:daring-poro"], 8, 0, 0, false);
    let site = session.duel().zones().fields[0];
    let unit = super::batch4_burrow::cards_at(session.duel(), SeatZone::Deck)[0];
    let handle = public_projection_tests::handle(session.duel(), A, unit);
    choose(&mut session, |a| {
        a.kind == SELECT_INSTRUCTED_UNIT && a.subject == Some(handle)
    });
    settle(&mut session);
    let view = session.observe(A).unwrap();
    assert!(
        view.candidates()
            .unwrap()
            .iter()
            .filter(|a| a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION)
            .all(|a| a.aux == u16::from(site.0))
    );
    choose(&mut session, |a| {
        a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION
    });
    settle(&mut session);
    entered(session.duel(), unit, site, EXHAUSTED);
}
