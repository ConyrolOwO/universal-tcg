//! Equipment choices and follow-up fees through signed play and Equip.
use super::batch4_burrow::{A, Session, balance, cards_at, funded, zone};
use super::batch5b_ezreal::put;
use super::batch6_units::{B, act, choose, might, select, settle};
use super::*;
use crate::{resources::RuneDomain, triggers::target_ballot::TriggerActionKind};
use tcg_ir::vm::AttachmentEligibility;

const JAX: &str = "jax-unrelenting";
const CAPE: &str = "forgefire-cape";

fn weaponmaster(
    session: &mut Session<'_>,
    unit: EntityRef,
    equipment: Option<EntityRef>,
) -> EntityRef {
    let base = zone(session.duel(), SeatZone::Base);
    act(session, unit, PriorityActionKind::PlayUnit, Some(base));
    settle(session);
    if let Some(gear) = equipment {
        choose(session, |a| a.kind == TriggerActionKind::Accept as u16);
        select(session, gear);
    } else {
        choose(session, |a| a.kind == TriggerActionKind::Decline as u16);
    }
    settle(session);
    session.duel().world().bind_entity(unit.entity).unwrap()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn weaponmasters_can_decline_or_move_an_attached_equipment_without_spare_power() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, printed) in [
        ("combat-chef", 5),
        ("master-bingwen", 6),
        ("sentinel-adept", 3),
        ("veteran-poro", 2),
    ] {
        let mut game = funded(&pack, printed, 0, 0);
        let old = put(&mut game, "daring-poro", A, SeatZone::Base);
        let gear = put(&mut game, CAPE, A, SeatZone::Base);
        let enemy = put(&mut game, CAPE, B, SeatZone::Base);
        let relation = game.rules.action_observers.attached.unwrap();
        game.apply_attachment(A, relation, gear, old, AttachmentEligibility::Eligible)
            .unwrap();
        let card = put(&mut game, name, A, SeatZone::Hand);
        for accept in [false, true] {
            let mut session = Session::new(game.clone());
            let entered = weaponmaster(&mut session, card, accept.then_some(gear));
            let duel = session.duel();
            assert_eq!(
                duel.facts.relation_target(relation, gear),
                Some(if accept { entered } else { old })
            );
            assert_eq!(duel.facts.relation_target(relation, enemy), None);
            assert_eq!(
                might(duel, entered),
                printed as i32 + if accept { 3 } else { 0 }
            );
            assert_eq!(balance(duel), [0; 3]);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn jax_equips_then_offers_a_separate_affordable_draw_or_a_skip() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (extra, pay) in [(0, false), (1, false), (1, true)] {
        let mut game = funded(&pack, 4 + extra, 0, 0);
        game.resources
            .set(A, game.rules.runes.power(RuneDomain::Body), 1)
            .unwrap();
        let hand = cards_at(&game, SeatZone::Hand).len();
        let gear = put(&mut game, CAPE, A, SeatZone::Base);
        let jax = put(&mut game, JAX, A, SeatZone::Hand);
        let mut session = Session::new(game);
        let entered = weaponmaster(&mut session, jax, Some(gear));
        assert_eq!(might(session.duel(), entered), 6);
        let view = session.observe(A).unwrap();
        assert_eq!(
            view.candidates()
                .unwrap()
                .iter()
                .any(|c| c.kind == trigger_fee::PAY_TRIGGER_FEE),
            extra == 1
        );
        choose(&mut session, |a| {
            a.kind
                == if pay {
                    trigger_fee::PAY_TRIGGER_FEE
                } else {
                    trigger_fee::SKIP_TRIGGER_FEE
                }
        });
        settle(&mut session);
        assert_eq!(balance(session.duel())[0], extra - u32::from(pay));
        assert_eq!(
            cards_at(session.duel(), SeatZone::Hand).len(),
            hand + usize::from(pay)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn normal_equip_triggers_only_the_receiving_jax() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack, 1, 2, 0);
    let jax = put(&mut game, JAX, A, SeatZone::Base);
    let ally = put(&mut game, "daring-poro", A, SeatZone::Base);
    let first = put(&mut game, "b-f-sword", A, SeatZone::Base);
    let second = put(&mut game, "b-f-sword", A, SeatZone::Base);
    let hand = cards_at(&game, SeatZone::Hand).len();
    let mut session = Session::new(game);
    for (gear, unit) in [(first, ally), (second, jax)] {
        act(&mut session, gear, PriorityActionKind::ActivateGear, None);
        select(&mut session, unit);
        settle(&mut session);
        assert_eq!(
            session.observe(A).unwrap().trigger_fee_request().is_some(),
            unit == jax
        );
    }
    choose(&mut session, |a| a.kind == trigger_fee::PAY_TRIGGER_FEE);
    settle(&mut session);
    assert_eq!(balance(session.duel()), [0; 3]);
    assert_eq!(cards_at(session.duel(), SeatZone::Hand).len(), hand + 1);
}
