//! Wave 5 minimal host rule regressions (RB-OURS-019..021).
use super::batch4_burrow::{A, Session, next, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, might, settle};
use super::*;
use crate::{
    movement::{MoveCommand, MoveCommit, MoveRoute, RouteRule},
    resources::RuneDomain,
    setup::READY,
    turn::EXHAUSTED,
};
use tcg_ir::vm::{Duration, VmModifier};

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_019_animated_battlefield_gear_queues_contest() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let base = zone(&game, SeatZone::Base);
    let source = put(&mut game, "daring-poro", A, SeatZone::Base);
    let gear = put(&mut game, "seal-of-discord", A, SeatZone::Base);
    crate::combat_apply::move_to(
        &mut game.entry.world,
        gear,
        site,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let base_gear = put(&mut game, "seal-of-discord", A, SeatZone::Base);
    assert_eq!(game.world().locate(gear.entity).unwrap().zone, site);
    assert_eq!(game.world().locate(base_gear.entity).unwrap().zone, base);

    let (Some(linked_types), Some(linked_might)) = (
        pack_symbol(game.pack, "layer", "linked_types"),
        pack_symbol(game.pack, "layer", "linked_might"),
    ) else {
        return;
    };
    let unit_type = pack_symbol(game.pack, "card_type", "unit").unwrap();
    let might_stat = pack_symbol(game.pack, "stat", "might").unwrap();

    // Animating a gear in Base must NOT queue a battlefield contest.
    game.add_linked_or_ordinary(
        source,
        base_gear,
        linked_types,
        VmModifier::AddType(unit_type),
        Duration::Static,
    )
    .unwrap();
    game.open_queued_move_contest().unwrap();
    assert_eq!(game.turn.priority().window(), Window::Main(A));

    // FAQ 66/91, CR 319.7, CR 466.1: animating a gear at an uncontrolled
    // battlefield establishes unit presence and opens a Showdown contest.
    game.add_linked_or_ordinary(
        source,
        gear,
        linked_types,
        VmModifier::AddType(unit_type),
        Duration::Static,
    )
    .unwrap();
    game.add_linked_or_ordinary(
        source,
        gear,
        linked_might,
        VmModifier::SetStat {
            stat: might_stat,
            amount: 3,
        },
        Duration::Static,
    )
    .unwrap();
    assert!(game.is_unit(gear));
    game.open_queued_move_contest().unwrap();
    assert!(
        game.turn
            .priority()
            .showdown()
            .is_some_and(|open| open.battlefield == site && open.attacker == A)
    );
    assert!(!game.showdown_ledger.as_ref().unwrap().is_combat());
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_020_instructed_unit_accepts_reaction_power_gear_payment() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    use super::archived_packs::*;
    if matches!(
        pack.header.content_sha256,
        TOURNAMENT | BATCH10 | WAVE_ONE | WAVE_TWO | MERGED_952 | WAVE_THREE
    ) {
        return;
    }

    for keep_runes in [true, false] {
        let mut game = funded(&pack);
        let deck = zone(&game, SeatZone::Deck);
        for entity in game.zone_members(deck).unwrap() {
            game.entry.world.retire_entity(entity).unwrap();
        }
        if !keep_runes {
            let runes_zone = zone(&game, SeatZone::Runes);
            for entity in game.zone_members(runes_zone).unwrap() {
                game.entry.world.retire_entity(entity).unwrap();
            }
        }
        let spell = put(&mut game, "stacked-deck", A, SeatZone::Hand);
        let night = put(&mut game, "nocturne-horrifying", A, SeatZone::Deck);
        for _ in 0..2 {
            put(&mut game, "daring-poro", A, SeatZone::Deck);
        }
        let seal = put(&mut game, "seal-of-discord", A, SeatZone::Base);
        game.entry
            .world
            .set_orientation(seal.entity, READY)
            .unwrap();
        for d in RuneDomain::ALL {
            game.resources.set(A, game.rules.runes.power(d), 0).unwrap();
        }

        let mut s = Session::new(game);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        for _ in 0..2 {
            let req = settle(&mut s);
            assert_eq!(req.actor, A);
            s.submit(A, req.request, &SessionInput::Set(vec![0]))
                .unwrap();
        }
        settle(&mut s);
        choose(&mut s, |_| true);
        settle(&mut s);

        let base = zone(s.duel(), SeatZone::Base);
        let before_deck = s
            .duel()
            .zone_members(zone(s.duel(), SeatZone::RuneDeck))
            .unwrap();
        let req = next(&mut s);
        assert!(s.submit(B, req.request, &SessionInput::Option(0)).is_err());

        let seal_handle = public_projection_tests::handle(s.duel(), A, seal);
        choose(&mut s, |a| {
            a.kind == instructed_units::SELECT_INSTRUCTED_UNIT_DESTINATION
                && a.aux == u16::from(base.0)
                && a.target == Some(seal_handle)
        });
        settle(&mut s);

        let g = s.duel();
        let after_deck = g.zone_members(zone(g, SeatZone::RuneDeck)).unwrap();
        assert_eq!(
            after_deck, before_deck,
            "no rune may be recycled when Seal pays"
        );
        assert_eq!(
            g.world().entity(seal.entity).unwrap().orientation,
            EXHAUSTED
        );
        assert_eq!(g.world().locate(night.entity).unwrap().zone, base);
        assert!(
            RuneDomain::ALL
                .into_iter()
                .all(|d| g.resources.amount(A, g.rules.runes.power(d)) == Some(0))
        );
    }

    // Negative check: 0 runes and an already-exhausted Seal cannot offer Nocturne play.
    let mut game = funded(&pack);
    let deck = zone(&game, SeatZone::Deck);
    for entity in game.zone_members(deck).unwrap() {
        game.entry.world.retire_entity(entity).unwrap();
    }
    let runes_zone = zone(&game, SeatZone::Runes);
    for entity in game.zone_members(runes_zone).unwrap() {
        game.entry.world.retire_entity(entity).unwrap();
    }
    let spell = put(&mut game, "stacked-deck", A, SeatZone::Hand);
    let night = put(&mut game, "nocturne-horrifying", A, SeatZone::Deck);
    for _ in 0..2 {
        put(&mut game, "daring-poro", A, SeatZone::Deck);
    }
    let seal = put(&mut game, "seal-of-discord", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(seal.entity, EXHAUSTED)
        .unwrap();
    for d in RuneDomain::ALL {
        game.resources.set(A, game.rules.runes.power(d), 0).unwrap();
    }
    let mut s = Session::new(game);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    let req = settle(&mut s);
    s.submit(A, req.request, &SessionInput::Set(vec![0]))
        .unwrap();
    let req = settle(&mut s);
    let view = s.observe(req.actor).unwrap();
    assert_eq!(view.inspection_choice(), None);
    let cands = view.candidates().unwrap().to_vec();
    assert!(
        !cands.iter().any(|c| c.flags == 2),
        "exhausted Seal without runes must not offer Nocturne instructed play"
    );
    assert_eq!(
        s.duel().world().locate(night.entity).unwrap().zone,
        zone(s.duel(), SeatZone::Banish)
    );
}

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_021_standard_move_immediately_refreshes_location_witness_layers() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    let bf_cards = game.zones().battlefield_cards;
    let old_bf = game.zone_members(bf_cards).unwrap()[0];
    let camp = put(&mut game, "trifarian-war-camp", A, SeatZone::Base);
    let camp = crate::combat_apply::move_to(
        &mut game.entry.world,
        camp,
        bf_cards,
        IncarnationChange::Preserve,
    )
    .unwrap();
    let site_rel = game.rules.site_relation;
    game.facts.set_associated_zone(old_bf, site_rel, None);
    game.facts.set_associated_zone(camp, site_rel, Some(site));
    game.entry.world.retire_entity(old_bf).unwrap();
    game.refresh_witness_layers().unwrap();

    let mover = put(&mut game, "daring-poro", A, SeatZone::Base);
    let stay = put(&mut game, "daring-poro", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(mover.entity, READY)
        .unwrap();
    game.refresh_witness_layers().unwrap();
    let base_might = might(&game, mover);
    assert_eq!(might(&game, stay), base_might);

    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut req = game
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let pick = req
        .candidates()
        .iter()
        .position(|c| c.unit == mover)
        .unwrap() as u16;
    let MoveCommit::Applied(receipt) = game.commit_move(&mut req, &[pick], routes).unwrap() else {
        panic!("expected Standard Move to apply");
    };
    assert_eq!(
        might(&game, mover),
        base_might + 1,
        "Standard Move must immediately refresh witness layers for unequipped units"
    );
    assert_eq!(might(&game, stay), base_might);
    game.capture_moved(receipt).unwrap();
    assert_eq!(might(&game, mover), base_might + 1);
}
