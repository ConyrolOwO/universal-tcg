//! Simultaneous casualties, departing sources and current Might at resolution.
use super::batch4_burrow::{A, Session, cards_at, zone};
use super::batch5a_spells::attack;
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, might, pass, select, settle};
use super::*;

const ILLUMINATORS: &str = "demacian-illuminators";
const DRAGON: &str = "kadregrin-the-infernal";

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn a_single_combat_cleanup_losing_two_attackers_can_buff_the_surviving_observer() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let site = game.zones().fields[0];
    place(&mut game, "riftbound:master-bingwen", B, site);
    let attackers = [0, 1].map(|_| put(&mut game, "veteran-poro", A, SeatZone::Base));
    let observer = put(&mut game, ILLUMINATORS, A, SeatZone::Base);
    attack(&mut game, 2);
    let mut session = Session::new(game);
    pass(&mut session);
    pass(&mut session);
    while settle(&mut session).phase == SessionPhase::Combat {
        choose(&mut session, |_| true);
    }
    select(&mut session, observer);
    assert!(matches!(
        settle(&mut session).phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ));
    let game = session.duel();
    assert!(attackers.iter().all(|&attacker| !game.is_live(attacker)));
    assert_eq!(might(game, observer), 4);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn one_buff_per_friendly_death_wave_including_the_sources_own_death() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (self_dies, others) in [(false, 0), (false, 2), (true, 0), (true, 2)] {
        let mut game = funded(&pack);
        let site = game.zones().fields[0];
        let source = if self_dies {
            put(&mut game, ILLUMINATORS, A, SeatZone::Base)
        } else {
            place(&mut game, "riftbound:demacian-illuminators", A, site)
        };
        for _ in 0..others {
            put(&mut game, "veteran-poro", A, SeatZone::Base);
        }
        let enemy = put(&mut game, "veteran-poro", B, SeatZone::Base);
        let ally = place(&mut game, "riftbound:combat-chef", A, site);
        let spell = put(&mut game, "avalanche", A, SeatZone::Hand);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        settle(&mut session);
        let triggered = self_dies || others > 0;
        if triggered {
            select(&mut session, ally);
        }
        let req = settle(&mut session);
        assert!(matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ));
        let game = session.duel();
        assert!(game.pending_triggers().is_empty());
        assert_eq!(game.is_live(source), !self_dies);
        assert!(!game.is_live(enemy));
        assert_eq!(might(game, ally), 5 + i32::from(triggered));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn separate_waves_grant_one_buff_limit_and_kadregrin_counts_current_friendly_might() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = super::batch4_burrow::funded(&pack, 17, 4, 2);
    let base = zone(&game, SeatZone::Base);
    let site = game.zones().fields[0];
    place(&mut game, "riftbound:demacian-illuminators", A, site);
    let ally = place(&mut game, "riftbound:stargazer", A, site);
    let kills = [0, 1].map(|_| put(&mut game, "vengeance", A, SeatZone::Hand));
    let victims = [0, 1].map(|_| put(&mut game, "veteran-poro", A, SeatZone::Base));
    put(&mut game, "stargazer", A, SeatZone::Base);
    put(&mut game, "combat-chef", B, SeatZone::Base);
    put(&mut game, DRAGON, A, SeatZone::Trash);
    let unit = put(&mut game, DRAGON, A, SeatZone::Hand);
    let mut session = Session::new(game);
    for (spell, victim) in kills.into_iter().zip(victims) {
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        select(&mut session, victim);
        settle(&mut session);
        select(&mut session, ally);
        settle(&mut session);
        assert_eq!(might(session.duel(), ally), 5);
    }
    let deck_size = cards_at(session.duel(), SeatZone::Deck).len();
    act(&mut session, unit, PriorityActionKind::PlayUnit, Some(base));
    settle(&mut session);
    assert_eq!(
        cards_at(session.duel(), SeatZone::Deck).len(),
        deck_size - 2
    );
}
