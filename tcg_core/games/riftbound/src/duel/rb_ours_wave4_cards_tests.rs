//! Costs elected at declaration, before the original object may leave play.
use super::batch4_burrow::{A, Session, balance, next, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::*;

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_grayback_empower_destroys_one_friendly_unit_even_itself() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for pay_self in [false, true] {
        let mut game = funded(&pack);
        let source = put(&mut game, "escaped-grayback", A, SeatZone::Base);
        let friend = put(&mut game, "daring-poro", A, SeatZone::Base);
        let enemy = put(&mut game, "daring-poro", B, SeatZone::Base);
        let before = might(&game, source);
        let victim = if pay_self { source } else { friend };
        let mut session = Session::new(game);
        act(&mut session, source, PriorityActionKind::ActivateGear, None);
        let req = next(&mut session);
        let view = session.observe(req.actor).unwrap();
        let visible = |e| {
            let h = public_projection_tests::handle(session.duel(), A, e);
            view.candidates()
                .unwrap()
                .iter()
                .any(|a| a.subject == Some(h))
        };
        assert!(visible(source) && visible(friend) && !visible(enemy));
        select(&mut session, victim);
        let game = session.duel();
        assert_eq!(
            game.world().locate(victim.entity).unwrap().zone,
            zone(game, SeatZone::Trash)
        );
        assert!(matches!(
            game.turn.priority().window(),
            Window::SpellPriority(_)
        ));
        settle(&mut session);
        let game = session.duel();
        assert_eq!(game.turn.priority().window(), Window::Main(A));
        if pay_self {
            assert!(game.world().resolve_entity(source).is_none());
            assert!(game.world().resolve_entity(friend).is_some());
        } else {
            assert_eq!(might(game, source), before + 2);
            assert!(
                game.discover_gear_activations(A)
                    .unwrap()
                    .iter()
                    .all(|a| a.source != source)
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_sea_monkey_pays_extra_energy_only_for_the_elected_trigger() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for paid in [false, true] {
        let mut game = funded(&pack);
        let source = put(&mut game, "sea-monkey", A, SeatZone::Hand);
        let base = zone(&game, SeatZone::Base);
        let mut session = Session::new(game);
        act(
            &mut session,
            source,
            PriorityActionKind::PlayUnit,
            Some(base),
        );
        assert!(matches!(
            next(&mut session).phase,
            SessionPhase::Priority(PriorityPrompt::DeploymentPayment { .. })
        ));
        choose(&mut session, |c| c.kind == if paid { 0x349 } else { 0x34a });
        settle(&mut session);
        let game = session.duel();
        assert_eq!(balance(game)[0], 18 - u32::from(paid));
        let live = game.world().bind_entity(source.entity).unwrap();
        assert_eq!(game.unit_buff(live), Some(i32::from(paid)));
    }
}
