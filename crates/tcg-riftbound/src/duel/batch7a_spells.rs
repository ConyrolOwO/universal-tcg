//! Object costs and independently taxed targets, plus live facedown counts.
use super::batch4_burrow::{A, Session};
use super::batch5a_spells::offered;
use super::batch5b_ezreal::{candidates, put};
use super::batch6_units::{B, act, choose, funded, select, settle};
use super::*;
use crate::{
    hidden::HideChoice, resources::RuneDomain, spells::ORDERED_DEFLECT_COMPONENT, turn::EXHAUSTED,
};

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ki_burst_requires_a_ready_ally_then_pays_only_the_targets_deflect() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for power in [0, 1] {
        let mut game = batch4_burrow::funded(&pack, 1, power, 0);
        let spell = put(&mut game, "ki-burst", A, SeatZone::Hand);
        let enemy = put(&mut game, "pouty-poro", B, SeatZone::Base);
        let tired = put(&mut game, "pouty-poro", A, SeatZone::Base);
        game.entry
            .world
            .set_orientation(tired.entity, EXHAUSTED)
            .unwrap();
        put(&mut game, "cloth-armor", A, SeatZone::Base);
        assert!(!offered(&mut Session::new(game.clone()), spell));
        let ally = put(&mut game, "pouty-poro", A, SeatZone::Base);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(candidates(&mut session), vec![ally]);
        select(&mut session, ally);
        let eligible = candidates(&mut session);
        assert!(eligible.contains(&ally));
        assert_eq!(eligible.contains(&enemy), power > 0);
        assert_eq!(
            session
                .duel()
                .world()
                .resolve_entity(ally)
                .unwrap()
                .orientation,
            READY
        );
        let target = if power == 0 { ally } else { enemy };
        select(&mut session, target);
        let game = session.duel();
        let Item::Spell(cast) = &game.turn.priority().chain()[0].payload else {
            panic!()
        };
        assert_eq!(cast.object_cost().unwrap().object, ally);
        assert_eq!(cast.paid.targets.len(), 1);
        assert_eq!(
            cast.paid.receipt.paid_component(ORDERED_DEFLECT_COMPONENT),
            power > 0
        );
        assert_eq!(
            cast.paid
                .receipt
                .spent_amount(A, game.rules.runes.power(RuneDomain::Order)),
            power
        );
        assert_eq!(
            game.world().resolve_entity(ally).unwrap().orientation,
            EXHAUSTED
        );
        settle(&mut session);
        assert_eq!(session.duel().can_assign_combat_damage(target), Some(false));
        assert_eq!(session.duel().can_assign_combat_damage(tired), Some(true));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn granted_repeat_pays_one_exhaust_but_chooses_each_ki_burst_target() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = batch2_battlefields::held(&pack);
    let spell = put(&mut game, "ki-burst", A, SeatZone::Hand);
    let ally = put(&mut game, "veteran-poro", A, SeatZone::Base);
    let targets = [0, 1].map(|_| put(&mut game, "pouty-poro", B, SeatZone::Base));
    let mut session = Session::new(game);
    act(&mut session, spell, PriorityActionKind::PlaySpell, None);
    choose(&mut session, |c| {
        c.kind == crate::spells::SPELL_REPEAT_PAY_ACTION
    });
    select(&mut session, ally);
    for target in targets {
        select(&mut session, target);
    }
    assert_eq!(
        session
            .duel()
            .world()
            .resolve_entity(ally)
            .unwrap()
            .orientation,
        EXHAUSTED
    );
    settle(&mut session);
    for target in targets {
        assert_eq!(session.duel().can_assign_combat_damage(target), Some(false));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn harpoon_counts_only_the_casters_facedown_cards_and_targets_only_battlefields() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for hidden in [None, Some(B), Some(A)] {
        let mut game = funded(&pack);
        let [site, other] = game.zones().fields;
        let spell = put(&mut game, "monster-harpoon", A, SeatZone::Hand);
        put(&mut game, "veteran-poro", A, SeatZone::Base);
        assert!(!offered(&mut Session::new(game.clone()), spell));
        let target = place(&mut game, "riftbound:mountain-drake", B, site);
        if let Some(actor) = hidden {
            if actor == B {
                batch6_spells::advance_turn(&mut game, A);
                batch6_units::fund(&mut game);
            }
            game.fields[1].controller = Some(actor);
            game.sync_site_controllers();
            place(&mut game, "riftbound:veteran-poro", actor, other);
            let source = put(&mut game, "facebreaker", actor, SeatZone::Hand);
            game.hide(HideChoice {
                actor,
                source,
                site: other,
            })
            .unwrap();
            if actor == B {
                batch6_spells::advance_turn(&mut game, B);
                batch6_units::fund(&mut game);
            }
        }
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        select(&mut session, target);
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.counter(target, game.rules.combat.damage_counter()),
            Some(if hidden == Some(A) { 4 } else { 2 })
        );
    }
}
