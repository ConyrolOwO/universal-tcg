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

fn defender_slots(g: &Game<'_>, source: EntityRef) -> u16 {
    let def = g.world().entity(source.entity).unwrap().definition;
    let slots = &g.pack.cards[def.0 as usize].slots;
    assert_eq!(slots.len.to_native(), 3);
    let first = slots.start.to_native();
    for (offset, name) in ["rules-empower", "rules-ready-gear", "rules-ready-two-gear"]
        .into_iter()
        .enumerate()
    {
        let spec =
            tcg_ir::activation_spec::read_activation_spec(g.pack, def, first + offset as u32)
                .unwrap()
                .expect("executable Defender activation");
        assert_eq!(spec.id.value, name);
    }
    u16::try_from(first).unwrap()
}

// RB-OURS-002. CR 355.8, 828.1.c: neither Empower nor the two-object
// ability can stand in for the one-object activation.
#[test]
#[ignore = "requires Defender of Tomorrow in TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_002_defender_pays_energy_and_exhausts_for_one_gear() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let source = put(&mut g, "defender-of-tomorrow", A, SeatZone::Legend);
    let energy = g.rules.runes.energy();
    g.resources.set(A, energy, 1).unwrap();
    let empower = defender_slots(&g, source);
    let one = empower + 1;
    // A pool of 1 Energy plus one ready rune still pays 2 Energy.
    let empower_cost = |game: &Game<'_>| {
        game.discover_gear_activations(A)
            .unwrap()
            .iter()
            .find(|c| c.slot == empower)
            .map(|c| (c.energy, c.power))
    };
    assert_eq!(empower_cost(&g), Some((2, 2)));
    let runes = g.zones().owned(A, SeatZone::Runes).unwrap();
    for rune in g.world().members(runes).unwrap().to_vec() {
        g.entry.world.set_orientation(rune, EXHAUSTED).unwrap();
    }
    assert_eq!(empower_cost(&g), None);
    let can_ready = |game: &Game<'_>| {
        game.discover_gear_activations(A)
            .unwrap()
            .iter()
            .any(|c| c.slot == one)
    };
    assert!(!can_ready(&g));
    let gear = put(&mut g, "platewyrm-egg", A, SeatZone::Base);
    exhaust(&mut g, gear);
    let mut s = Session::new(g);
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::ActivateGear as u16 && c.aux == one
    });
    assert_eq!(candidates(&mut s), [gear]);
    select(&mut s, gear);
    assert_eq!(s.duel().resources.amount(A, energy), Some(0));
    assert_eq!(pose(s.duel(), source), EXHAUSTED);
    assert_eq!(pose(s.duel(), gear), EXHAUSTED);
    settle(&mut s);
    assert_eq!(pose(s.duel(), gear), READY);
    assert!(!can_ready(s.duel()));
}

// RB-OURS-002. CR 359.3.e.4, 359.3.e.8: losing one declaration must
// neither replace that target nor invalidate the surviving one.
#[test]
#[ignore = "requires Defender of Tomorrow in TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_002_defender_binds_distinct_gear_and_rechecks_each() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let source = put(&mut g, "defender-of-tomorrow", A, SeatZone::Legend);
    let empower = defender_slots(&g, source);
    let pair = empower + 2;
    let enabled = |g: &Game<'_>| {
        g.discover_gear_activations(A)
            .unwrap()
            .iter()
            .any(|c| c.slot == pair)
    };
    let first = put(&mut g, "platewyrm-egg", A, SeatZone::Base);
    let mut missing = g.clone();
    let counter = g.rules.showdown_members.empowered_counter();
    missing.facts.set_counter(source, counter, 1);
    assert!(!enabled(&missing));
    let second = put(&mut g, "platewyrm-egg", B, SeatZone::Base);
    assert!(!enabled(&g));
    g.facts.set_counter(source, counter, 1);
    assert!(enabled(&g));
    exhaust(&mut g, first);
    exhaust(&mut g, second);
    let mut s = Session::new(g);
    choose(&mut s, |c| {
        c.kind == PriorityActionKind::ActivateGear as u16 && c.aux == pair
    });
    let q = next(&mut s);
    assert_eq!(
        s.observe(A).unwrap().choice_schema(),
        Some(ChoiceSchema::Set { min: 2, max: 2 })
    );
    assert_eq!(candidates(&mut s), [first, second]);
    for invalid in [vec![0], vec![0, 0], vec![0, 2]] {
        assert!(s.submit(A, q.request, &SessionInput::Set(invalid)).is_err());
        assert_eq!(pose(s.duel(), source), READY);
    }
    submit(&mut s, SessionInput::Set(vec![0, 1]));
    let mut changed = resume(&s);
    settle(&mut s);
    assert_eq!(pose(s.duel(), first), READY);
    assert_eq!(pose(s.duel(), second), READY);
    let hand = changed.zones().owned(B, SeatZone::Hand).unwrap();
    crate::combat_apply::move_to(
        &mut changed.entry.world,
        second,
        hand,
        tcg_core::IncarnationChange::Advance,
    )
    .unwrap();
    let mut partial = Session::new(changed);
    settle(&mut partial);
    assert_eq!(pose(partial.duel(), first), READY);
    assert_eq!(pose(partial.duel(), second), EXHAUSTED);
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

// RB-OURS-001. CR 204.3.a, 355.3, 383.3.b and the Radiance FAQ put
// Riven's buff cost in the chosen mode's resolution instructions.
#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_001_riven_defers_buff_cost_until_resolution() {
    use sha2::{Digest, Sha256};

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut g = funded(&pack);
    let riven = put(&mut g, "riven-broken-blade", A, SeatZone::Base);
    let enemy = put(&mut g, "mountain-drake", B, SeatZone::Base);
    let buff = pack_symbol(g.pack, "counter", "buff").unwrap();
    g.set_orientations(A, &[riven], Orientation::Exhausted)
        .unwrap();

    // Replaying either frozen binary must still expose exactly its original
    // ballot. Only those two immutable files predate the corrected program.
    match format!("{:x}", Sha256::digest(&bytes[..])).as_str() {
        "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3" => {
            assert!(g.pending_triggers().is_empty());
        }
        "e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e" => {
            assert_eq!(g.pending_triggers().len(), 1);
            let mut s = Session::new(g);
            settle(&mut s);
            assert_eq!(s.duel().counter(riven, buff), Some(1));
        }
        _ => {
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
            let def = s.duel().world().entity(riven.entity).unwrap().definition;
            let start =
                u16::try_from(pack.body.cards[def.0 as usize].slots.start.to_native()).unwrap();
            assert_eq!(flags, [start + 1, start + 2, start + 3]);
            choose(&mut s, |c| c.flags == start + 2);
            select(&mut s, enemy);
            let mut gained = resume(&s);
            assert_eq!(gained.turn.priority().chain().len(), 1);
            gained.facts.set_counter(riven, buff, 1);
            let mut paid = Session::new(gained);
            settle(&mut paid);
            assert!(keyword(paid.duel(), enemy, "Stun"));
            assert_eq!(paid.duel().counter(riven, buff), Some(0));
            settle(&mut s);
            assert!(!keyword(s.duel(), enemy, "Stun"));
            assert_eq!(s.duel().can_assign_combat_damage(enemy), Some(true));
        }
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
