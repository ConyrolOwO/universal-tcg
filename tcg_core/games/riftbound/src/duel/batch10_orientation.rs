//! Real-session boundaries for ready and exhaust events and modal announcements.
use super::batch4_burrow::{A, Game, Session, cards_at, next};
use super::batch5b_ezreal::{candidates, put, submit};
use super::batch6_units::{B, act, choose, funded, might, select, settle};
use super::batch8_entry::{deploy, pose};
use super::batch10_auras::{battle, keyword};
use super::*;
use crate::turn::EXHAUSTED;
use tcg_ir::vm::Orientation;

fn accept(s: &mut Session<'_>) {
    choose(s, |a| {
        a.kind == crate::triggers::target_ballot::TriggerActionKind::Accept as u16
    });
}
fn exhaust(g: &mut Game<'_>, object: EntityRef) {
    g.entry
        .world
        .set_orientation(object.entity, EXHAUSTED)
        .unwrap();
}
fn available(s: &mut Session<'_>, unit: EntityRef) -> bool {
    let actor = next(s).actor;
    let handle = public_projection_tests::handle(s.duel(), actor, unit);
    s.observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(|a| a.kind == PriorityActionKind::ActivateGear as u16 && a.subject == Some(handle))
}
fn resume<'p>(s: &Session<'p>) -> Game<'p> {
    let mut g = s.duel().clone();
    g.invalidate_priority_ballot();
    g
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn wolf_requires_an_enemy_choice_and_pays_order_once() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for enemy in [false, true] {
        let mut g = funded(&pack);
        let wolf = put(&mut g, "hungry-wolf", A, SeatZone::Base);
        exhaust(&mut g, wolf);
        let spell = put(&mut g, "falling-star", A, SeatZone::Hand);
        let first = put(&mut g, "mountain-drake", A, SeatZone::Base);
        let second = put(
            &mut g,
            "mountain-drake",
            if enemy { B } else { A },
            SeatZone::Base,
        );
        let mut s = Session::new(g);
        assert!(!available(&mut s, wolf));
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        select(&mut s, first);
        select(&mut s, second);
        settle(&mut s);
        assert_eq!(available(&mut s, wolf), enemy);
        if enemy {
            let before = might(s.duel(), wolf);
            let power = s
                .duel()
                .rules
                .runes
                .power(crate::resources::RuneDomain::Order);
            let remaining = s.duel().resources.amount(A, power).unwrap();
            act(&mut s, wolf, PriorityActionKind::ActivateGear, None);
            settle(&mut s);
            assert_eq!(pose(s.duel(), wolf), READY);
            assert_eq!(might(s.duel(), wolf), before + 1);
            assert_eq!(s.duel().resources.amount(A, power), Some(remaining - 1));
            assert!(!available(&mut s, wolf));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn inventor_on_entry_and_first_non_token_gear_excludes_self_and_ready_objects() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let mut g = funded(&pack);
    let source = put(&mut g, "jayce-brilliant-inventor", A, SeatZone::Hand);
    let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
    let other = put(&mut g, "veteran-poro", B, SeatZone::Base);
    let ready = put(&mut g, "mountain-drake", A, SeatZone::Base);
    let gears = [0, 1].map(|_| put(&mut g, "ravenborn-tome", A, SeatZone::Hand));
    for object in [ally, other] {
        exhaust(&mut g, object);
    }
    let mut s = Session::new(g);
    let jayce = deploy(&mut s, source);
    for (index, target) in [ally, other].into_iter().enumerate() {
        if index == 1 {
            act(&mut s, gears[0], PriorityActionKind::PlayGear, None);
            settle(&mut s);
        }
        accept(&mut s);
        let options = candidates(&mut s);
        assert!(options.contains(&target));
        assert!(!options.contains(&jayce));
        assert!(!options.contains(&ready));
        select(&mut s, target);
        let request = settle(&mut s);
        assert_eq!(pose(s.duel(), target), READY, "trigger {index} {request:?}");
    }
    let mut g = resume(&s);
    exhaust(&mut g, ally);
    let mut s = Session::new(g);
    act(&mut s, gears[1], PriorityActionKind::PlayGear, None);
    settle(&mut s);
    assert_eq!(pose(s.duel(), ally), EXHAUSTED);
    assert!(s.duel().pending_triggers.is_empty());
    assert_eq!(s.duel().turn.priority().window(), Window::Main(A));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn hammer_announces_exactly_one_keyword_before_the_chain() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let modes = ["Assault", "Deflect", "Ganking"];
    for chosen in 0..3 {
        let mut g = funded(&pack);
        let jayce = put(&mut g, "jayce-hammer-in-hand", A, SeatZone::Base);
        exhaust(&mut g, jayce);
        g.set_orientations(A, &[jayce], Orientation::Ready).unwrap();
        let mut s = Session::new(g);
        assert_eq!(next(&mut s).phase, SessionPhase::TriggerOrder);
        assert_eq!(s.observe(A).unwrap().candidates().unwrap().len(), 3);
        submit(&mut s, SessionInput::Option(chosen));
        settle(&mut s);
        for (index, name) in modes.iter().enumerate() {
            assert_eq!(
                keyword(s.duel(), jayce, name),
                index == usize::from(chosen),
                "{name}"
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn haven_requires_the_controller_to_ready_a_friendly_unit_and_a_real_change() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for actor in [A, B] {
        let mut g = funded(&pack);
        put(&mut g, "pirate-s-haven", A, SeatZone::Base);
        let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
        let other = put(&mut g, "daring-poro", B, SeatZone::Base);
        let unchanged = put(&mut g, "daring-poro", A, SeatZone::Base);
        for u in [ally, other] {
            exhaust(&mut g, u);
        }
        g.set_orientations(actor, &[ally, other, unchanged], Orientation::Ready)
            .unwrap();
        let mut s = Session::new(g);
        settle(&mut s);
        assert_eq!(might(s.duel(), ally), 2 + i32::from(actor == A));
        assert_eq!(might(s.duel(), other), 2);
        assert_eq!(might(s.duel(), unchanged), 2);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn riven_uses_each_mode_once_and_paid_stun_has_both_effects() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let mut g = funded(&pack);
    let riven = put(&mut g, "riven-broken-blade", A, SeatZone::Base);
    let enemy = put(&mut g, "mountain-drake", B, SeatZone::Base);
    let buff = pack_symbol(g.pack, "counter", "buff").unwrap();
    let base = might(&g, riven);
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();
    let mut s = Session::new(g);
    settle(&mut s);
    assert_eq!(s.duel().counter(riven, buff), Some(1));
    assert_eq!(might(s.duel(), riven), base + 1);
    let mut g = resume(&s);
    g.set_orientations(A, &[riven], Orientation::Ready).unwrap();
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();
    let mut s = Session::new(g);
    assert_eq!(next(&mut s).phase, SessionPhase::TriggerOrder);
    let flags = s
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|c| c.flags)
        .collect::<Vec<_>>();
    assert_eq!(flags.len(), 2);
    assert_ne!(flags[0], flags[1]);
    submit(&mut s, SessionInput::Option(0));
    assert_eq!(candidates(&mut s), [enemy]);
    select(&mut s, enemy);
    let mut lost = resume(&s);
    assert_eq!(lost.turn.priority().chain().len(), 1);
    lost.spend_unit_buff(riven).unwrap();
    let mut failed = Session::new(lost);
    settle(&mut failed);
    assert!(!keyword(failed.duel(), enemy, "Stun"));
    assert_eq!(failed.duel().can_assign_combat_damage(enemy), Some(true));
    settle(&mut s);
    assert_eq!(might(s.duel(), riven), base);
    assert_eq!(pose(s.duel(), riven), EXHAUSTED);
    assert!(keyword(s.duel(), enemy, "Stun"));
    assert_eq!(s.duel().can_assign_combat_damage(enemy), Some(false));
    let mut g = resume(&s);
    g.set_orientations(A, &[riven], Orientation::Ready).unwrap();
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();
    assert!(g.pending_triggers.is_empty());
    g.facts.set_counter(riven, buff, 1);
    g.set_orientations(A, &[riven], Orientation::Ready).unwrap();
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();
    let mut s = Session::new(g);
    settle(&mut s);
    assert_eq!(pose(s.duel(), riven), READY);
    assert_eq!(might(s.duel(), riven), base);
    let mut g = resume(&s);
    g.facts.set_counter(riven, buff, 1);
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();
    assert!(g.pending_triggers.is_empty());
    super::batch6_spells::advance_turn(&mut g, A);
    assert!(!keyword(&g, enemy, "Stun"));
    assert_eq!(g.can_assign_combat_damage(enemy), Some(true));
    g.set_orientations(A, &[riven], Orientation::Ready).unwrap();
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();
    let mut next_turn = Session::new(g);
    assert_eq!(next(&mut next_turn).phase, SessionPhase::TriggerOrder);
    assert_eq!(next_turn.observe(A).unwrap().candidates().unwrap().len(), 3);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn entourage_can_exhaust_or_ready_either_legend() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for (actor, option, expected) in [(A, 0, READY), (B, 1, EXHAUSTED)] {
        let mut g = funded(&pack);
        let source = put(&mut g, "royal-entourage", A, SeatZone::Hand);
        let zone = g.zones().owned(actor, SeatZone::Legend).unwrap();
        let legend = g
            .world()
            .bind_entity(g.world().members(zone).unwrap()[0])
            .unwrap();
        if expected == READY {
            exhaust(&mut g, legend);
        }
        let mut s = Session::new(g);
        deploy(&mut s, source);
        assert_eq!(candidates(&mut s).len(), 2);
        select(&mut s, legend);
        settle(&mut s);
        submit(&mut s, SessionInput::Option(option));
        settle(&mut s);
        assert_eq!(pose(s.duel(), legend), expected);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn inspiring_counts_a_single_batch_of_friendly_exhaustions_once_per_turn() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    for (friendly, together) in [(2, true), (3, false), (3, true)] {
        let mut g = funded(&pack);
        put(&mut g, "seraphine-inspiring", A, SeatZone::Base);
        let group = [0, 1, 2].map(|i| {
            put(
                &mut g,
                "daring-poro",
                if i < friendly { A } else { B },
                SeatZone::Base,
            )
        });
        let hand = cards_at(&g, SeatZone::Hand).len();
        for batch in group.chunks(if together { 3 } else { 1 }) {
            g.set_orientations(A, batch, Orientation::Exhausted)
                .unwrap();
        }
        let mut s = Session::new(g);
        let triggers = together && friendly == 3;
        if triggers {
            accept(&mut s);
        }
        settle(&mut s);
        assert_eq!(
            cards_at(s.duel(), SeatZone::Hand).len(),
            hand + usize::from(triggers)
        );
        if triggers {
            let mut g = resume(&s);
            g.set_orientations(A, &group, Orientation::Ready).unwrap();
            g.set_orientations(A, &group, Orientation::Exhausted)
                .unwrap();
            assert!(g.pending_triggers.is_empty());
        }
    }
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    place(&mut g, "riftbound:seraphine-inspiring", A, site);
    let enemy = place(&mut g, "riftbound:mountain-drake", B, site);
    battle(&mut g);
    let mut s = Session::new(g);
    select(&mut s, enemy);
    settle(&mut s);
    assert_eq!(might(s.duel(), enemy), 8);
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn not_alone_recruits_to_base_and_counts_other_friendly_exhausted_units() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();

    let mut g = funded(&pack);
    let source = put(&mut g, "seraphine-not-alone", A, SeatZone::Hand);
    let printed = might(&g, source);
    let ally = put(&mut g, "daring-poro", A, SeatZone::Base);
    let enemy = put(&mut g, "daring-poro", B, SeatZone::Base);
    for unit in [ally, enemy] {
        exhaust(&mut g, unit);
    }
    let mut s = Session::new(g);
    let unit = deploy(&mut s, source);
    for total in 1..=2 {
        let g = s.duel();
        let recruits = cards_at(g, SeatZone::Base)
            .into_iter()
            .filter(|&object| g.is_token(object) == Some(true))
            .collect::<Vec<_>>();
        assert_eq!(recruits.len(), total);
        for token in recruits {
            assert_eq!(might(g, token), 1);
            assert_eq!(pose(g, token), EXHAUSTED);
        }
        assert_eq!(might(g, unit), printed + 1 + total as i32);
        if total == 1 {
            let mut g = resume(&s);
            g.set_orientations(A, &[unit], Orientation::Ready).unwrap();
            g.set_orientations(A, &[unit], Orientation::Exhausted)
                .unwrap();
            s = Session::new(g);
            settle(&mut s);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn guardian_angel_replacement_fires_gear_dies_at_battlefield() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let site = g.zones().fields[0];
    let base = g.zones().owned(A, SeatZone::Base).unwrap();
    let hand = g.zones().owned(A, SeatZone::Hand).unwrap();
    put(&mut g, "battlefield-armorer", A, SeatZone::Base);
    let host = place(&mut g, "riftbound:veteran-poro", A, site);
    let angel_card = put(&mut g, "guardian-angel", A, SeatZone::Hand);
    let vengeance = put(&mut g, "vengeance", A, SeatZone::Hand);
    let mut s = Session::new(g);
    act(&mut s, angel_card, PriorityActionKind::PlayGear, Some(base));
    settle(&mut s);
    let angel = s.duel().world().bind_entity(angel_card.entity).unwrap();
    act(&mut s, angel, PriorityActionKind::ActivateGear, None);
    select(&mut s, host);
    settle(&mut s);
    assert_eq!(s.duel().entity_zone(angel), Some(site));
    act(&mut s, vengeance, PriorityActionKind::PlaySpell, None);
    select(&mut s, host);
    settle(&mut s);
    // Battlefield Armorer observes gear_dies for Guardian Angel at the battlefield
    // and offers the optional 1-energy recovery back to hand.
    choose(&mut s, |a| {
        a.kind == crate::duel::trigger_fee::PAY_TRIGGER_FEE
    });
    settle(&mut s);
    let recovered = s.duel().world().bind_entity(angel.entity).unwrap();
    assert_eq!(s.duel().entity_zone(recovered), Some(hand));
    assert_eq!(s.duel().entity_zone(host), Some(base));
}
