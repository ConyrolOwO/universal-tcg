//! CR 357.1.a, 370.1.c.1. Only an actual elected play spends power.
use super::batch4_burrow::{A, Session, next, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, settle};
use super::*;
use crate::resources::RuneDomain;

#[test]
#[ignore = "requires TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_inspection_recycles_the_selected_rune_at_finalization() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    use super::archived_packs::*;
    // Before Phase B wave 2, the card has a placeholder slot but no inspection effect.
    if matches!(
        pack.header.content_sha256,
        TOURNAMENT | BATCH10 | WAVE_ONE | WAVE_TWO | MERGED_952 | WAVE_THREE
    ) {
        assert!(
            !pack
                .body
                .strings
                .iter()
                .any(|s| s.as_str() == "rules-inspection")
        );
        return;
    }
    let mut game = funded(&pack);
    let deck = zone(&game, SeatZone::Deck);
    for entity in game.zone_members(deck).unwrap() {
        game.entry.world.retire_entity(entity).unwrap();
    }
    let spell = put(&mut game, "stacked-deck", A, SeatZone::Hand);
    let night = put(&mut game, "nocturne-horrifying", A, SeatZone::Deck);
    for _ in 0..2 {
        put(&mut game, "daring-poro", A, SeatZone::Deck);
    }
    for d in RuneDomain::ALL {
        game.resources.set(A, game.rules.runes.power(d), 0).unwrap();
    }
    let runes = game.zone_members(zone(&game, SeatZone::Runes)).unwrap();
    assert!(runes.len() >= 2);
    let mut s = Session::new(game);
    act(&mut s, spell, PriorityActionKind::PlaySpell, None);
    for _ in 0..2 {
        let req = settle(&mut s);
        assert_eq!(req.actor, A);
        assert!(s.observe(B).unwrap().candidates().is_none());
        s.submit(A, req.request, &SessionInput::Set(vec![0]))
            .unwrap();
    }
    settle(&mut s);
    choose(&mut s, |_| true);
    settle(&mut s);
    let base = zone(s.duel(), SeatZone::Base);
    let req = next(&mut s);
    let before = s
        .duel()
        .zone_members(zone(s.duel(), SeatZone::RuneDeck))
        .unwrap();
    assert!(s.submit(B, req.request, &SessionInput::Option(0)).is_err());
    assert!(
        s.submit(A, req.request, &SessionInput::Option(u16::MAX))
            .is_err()
    );
    for rune in runes.iter().take(2) {
        let mut probe = s.clone();
        let handle = public_projection_tests::handle(probe.duel(), A, *rune);
        choose(&mut probe, |a| {
            a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION
                && a.aux == u16::from(base.0)
                && a.target == Some(handle)
        });
        settle(&mut probe);
        let g = probe.duel();
        let after = g.zone_members(zone(g, SeatZone::RuneDeck)).unwrap();
        assert_eq!(after.len(), before.len() + 1);
        assert_eq!(after.last().unwrap().entity, rune.entity);
        assert_eq!(g.world().locate(night.entity).unwrap().zone, base);
        assert!(
            RuneDomain::ALL
                .into_iter()
                .all(|d| g.resources.amount(A, g.rules.runes.power(d)) == Some(0))
        );
    }
}
