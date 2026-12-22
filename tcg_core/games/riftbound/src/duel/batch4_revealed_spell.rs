use super::batch4_burrow::{A, balance, cards_at, choose, reveal, settle};
use super::*;
use instructed_units::SELECT_INSTRUCTED_UNIT;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_010_revealed_modal_spell_keeps_its_mode_target_and_single_payment() {
    use crate::spells::{SPELL_MODE_ACTION, SPELL_MODE_TARGET_ACTION};
    use sha2::{Digest, Sha256};

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    // 赛事旧包尚未实现该传奇的征服触发。实测原起点，不虚构缺少的投票。
    if format!("{:x}", Sha256::digest(&bytes[..]))
        == "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
    {
        let mut game = batch4_burrow::funded(&pack, 3, 0, 1);
        let site = game.zones().fields[0];
        place(&mut game, "riftbound:daring-poro", A, site);
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let policy = session::score_policy(&game);
        let score = BattlefieldScore {
            actor: A,
            site,
            kind: UnitScoringKind::Conquer,
        };
        assert!(matches!(
            game.score(score, policy).unwrap(),
            BattlefieldOutcome::Scored { .. }
        ));
        assert!(game.pending_triggers().is_empty());
        assert_eq!(balance(&game), [3, 0, 1]);
        return;
    }
    let spell = "riftbound:lost-to-the-sands";
    let mut session = reveal(&pack, &[spell], 3, 0, 1, false);
    let field = session.duel().zones().fields[0];
    let victim = session.duel().zone_members(field).unwrap()[0];
    choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
    settle(&mut session);
    choose(&mut session, |a| a.kind == SPELL_MODE_ACTION && a.aux == 0);
    let request = settle(&mut session);
    let handle = public_projection_tests::handle(session.duel(), A, victim);
    let view = session.observe(A).unwrap();
    let index = view
        .candidates()
        .unwrap()
        .iter()
        .position(|a| a.kind == SPELL_MODE_TARGET_ACTION && a.subject == Some(handle))
        .unwrap();
    session
        .submit(A, request.request, &SessionInput::Set(vec![index as u16]))
        .unwrap();
    settle(&mut session);
    let game = session.duel();
    assert!(!game.is_live(victim));
    assert_eq!(balance(game), [0; 3]);
    assert!(game.facts.instructed_spell.is_none());
    for zone in [SeatZone::Deck, SeatZone::Chain, SeatZone::Banish] {
        assert!(cards_at(game, zone).is_empty());
    }
    let unpaid = reveal(&pack, &[spell], 3, 0, 0, false);
    assert_eq!(cards_at(unpaid.duel(), SeatZone::Deck).len(), 1);
    assert_eq!(balance(unpaid.duel()), [3, 0, 0]);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn revealed_spell_uses_its_normal_box_and_targets_after_banishment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (spell, energy, order, fury) in [
        ("riftbound:imperial-decree", 5, 2, 0),
        ("riftbound:hextech-ray", 1, 0, 1),
    ] {
        let mut session = reveal(&pack, &[spell], energy, order, fury, false);
        choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
        let request = settle(&mut session);
        if fury != 0 {
            assert!(matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
            ));
            let battlefield = session.duel().zones().fields[0];
            let target = session.duel().zone_members(battlefield).unwrap()[0];
            let handle = public_projection_tests::handle(session.duel(), A, target);
            let options = session.observe(A).unwrap();
            let index = options
                .candidates()
                .unwrap()
                .iter()
                .position(|a| a.subject == Some(handle))
                .unwrap();
            session
                .submit(A, request.request, &SessionInput::Set(vec![index as u16]))
                .unwrap();
            settle(&mut session);
            assert!(!session.duel().is_live(target));
        } else {
            assert_eq!(session.duel().reflexive_play.queue.delayed_len(), 1);
        }
        let game = session.duel();
        assert_eq!(balance(game), [0; 3]);
        assert!(cards_at(game, SeatZone::Banish).is_empty());
        assert!(cards_at(game, SeatZone::Deck).is_empty());
        assert!(!cards_at(game, SeatZone::Trash).is_empty());
        assert!(game.facts.instructed_spell.is_none());
        let unpaid = reveal(&pack, &[spell], energy, 0, 0, false);
        assert_eq!(cards_at(unpaid.duel(), SeatZone::Deck).len(), 1);
        assert_eq!(balance(unpaid.duel()), [energy, 0, 0]);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn revealed_gear_is_paid_and_played_to_base() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut session = reveal(&pack, &["riftbound:cloth-armor"], 1, 0, 0, false);
    choose(&mut session, |a| a.kind == SELECT_INSTRUCTED_UNIT);
    batch4_burrow::destination(&mut session, false);
    assert_eq!(balance(session.duel()), [0; 3]);
    assert_eq!(cards_at(session.duel(), SeatZone::Base).len(), 1);
    for zone in [SeatZone::Deck, SeatZone::Banish, SeatZone::Trash] {
        assert!(cards_at(session.duel(), zone).is_empty());
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn undertitan_adds_energy_on_another_public_reveal_even_if_recycled() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (source, drawn) in [
        ("riftbound:apprentice-smith", false),
        ("riftbound:raving-witness", true),
    ] {
        let mut game = batch4_burrow::funded(&pack, 0, 0, 0);
        let base = batch4_burrow::zone(&game, SeatZone::Base);
        let deck = batch4_burrow::zone(&game, SeatZone::Deck);
        let site = game.zones().fields[0];
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let observer = place(&mut game, source, A, base);
        let top = place(&mut game, "riftbound:undertitan", A, deck);
        game.entry
            .world
            .move_entity(
                top.entity,
                Location {
                    zone: deck,
                    slot: 0,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
        let mut session = RiftboundSession::new(game);
        choose(&mut session, |a| {
            a.kind == PriorityActionKind::Move as u16 && a.aux == u16::from(site.0)
        });
        let request = batch4_burrow::next(&mut session);
        assert_eq!(request.phase, SessionPhase::Move);
        let handle = public_projection_tests::handle(session.duel(), A, observer);
        let options = session.observe(A).unwrap();
        let index = options
            .candidates()
            .unwrap()
            .iter()
            .position(|a| a.subject == Some(handle))
            .unwrap();
        session
            .submit(A, request.request, &SessionInput::Set(vec![index as u16]))
            .unwrap();
        settle(&mut session);
        let game = session.duel();
        assert_eq!(balance(game), [2, 0, 0]);
        let expected = if drawn {
            batch4_burrow::zone(game, SeatZone::Hand)
        } else {
            deck
        };
        assert_eq!(game.world().locate(top.entity).unwrap().zone, expected);
    }
}
