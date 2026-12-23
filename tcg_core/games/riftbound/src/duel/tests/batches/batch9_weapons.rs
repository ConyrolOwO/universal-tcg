//! Real-pack target pairing, combat receipts and post-declaration legality.
use super::batch4_burrow::{A, Game, Session, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put};
use super::batch6_units::{B, act, choose, funded, might, pass, select, settle};
use super::*;
use crate::triggers::target_ballot::TriggerActionKind;
use tcg_ir::vm::AttachmentEligibility;

fn attach(g: &mut Game<'_>, gear: EntityRef, unit: EntityRef) {
    let relation = g.rules.action_observers.attached.unwrap();
    g.apply_attachment(A, relation, gear, unit, AttachmentEligibility::Eligible)
        .unwrap();
}

fn damage(g: &Game<'_>, unit: EntityRef) -> i32 {
    g.counter(unit, pack_symbol(g.pack, "counter", "damage").unwrap())
        .unwrap_or_default()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn both_weaponmasters_transfer_only_friendly_equipment_and_can_decline() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for slug in ["riven-shattered", "yone-blademaster"] {
        let mut g = funded(&pack);
        let old = put(&mut g, "daring-poro", A, SeatZone::Base);
        let gear = put(&mut g, "forgefire-cape", A, SeatZone::Base);
        put(&mut g, "forgefire-cape", B, SeatZone::Base);
        attach(&mut g, gear, old);
        let card = put(&mut g, slug, A, SeatZone::Hand);
        for take in [false, true] {
            let mut s = Session::new(g.clone());
            act(
                &mut s,
                card,
                PriorityActionKind::PlayUnit,
                Some(zone(&g, SeatZone::Base)),
            );
            settle(&mut s);
            choose(&mut s, |a| {
                a.kind
                    == if take {
                        TriggerActionKind::Accept
                    } else {
                        TriggerActionKind::Decline
                    } as u16
            });
            if take {
                assert_eq!(candidates(&mut s), [gear]);
                select(&mut s, gear);
            }
            settle(&mut s);
            let entered = s.duel().world().bind_entity(card.entity).unwrap();
            assert!(
                s.duel()
                    .attachment_live(gear, if take { entered } else { old })
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn riven_counts_only_her_live_equipment_and_deals_twice_that_here() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for n in 0..=2 {
        let mut g = funded(&pack);
        let [site, remote] = g.zones().fields;
        let riven = place(&mut g, "riftbound:riven-shattered", A, site);
        let victim = place(&mut g, "riftbound:corrupted-dragon", B, site);
        place(&mut g, "riftbound:daring-poro", B, remote);
        for i in 0..3 {
            let gear = put(&mut g, "long-sword", A, SeatZone::Base);
            if i < n {
                attach(&mut g, gear, riven);
            }
        }
        g.open_showdown_members(
            ShowdownStart {
                battlefield: site,
                attacker: A,
                previous_controller: Some(B),
                combat: true,
            },
            false,
        )
        .unwrap();
        let mut s = Session::new(g);
        assert_eq!(candidates(&mut s), [victim]);
        select(&mut s, victim);
        settle(&mut s);
        assert_eq!(damage(s.duel(), victim), 2 * n);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn yone_checks_previous_control_and_only_targets_an_enemy_in_base() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for previous in [None, Some(B)] {
        let mut g = funded(&pack);
        let [site, other] = g.zones().fields;
        let yone = place(&mut g, "riftbound:yone-blademaster", A, site);
        let victim = put(&mut g, "corrupted-dragon", B, SeatZone::Base);
        put(&mut g, "daring-poro", A, SeatZone::Base);
        place(&mut g, "riftbound:daring-poro", B, other);
        g.fields[0].controller = previous;
        g.sync_site_controllers();
        g.open_showdown_members(
            ShowdownStart {
                battlefield: site,
                attacker: A,
                previous_controller: previous,
                combat: false,
            },
            false,
        )
        .unwrap();
        let mut s = Session::new(g);
        pass(&mut s);
        pass(&mut s);
        if previous.is_none() {
            assert_eq!(candidates(&mut s), [victim]);
            select(&mut s, victim);
            settle(&mut s);
        } else {
            next(&mut s);
        }
        assert_eq!(
            damage(s.duel(), victim),
            if previous.is_none() {
                might(s.duel(), yone)
            } else {
                0
            }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn angle_shot_pairs_only_same_controller_and_always_draws() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for owner in [A, B] {
        for attached in [false, true] {
            let mut g = funded(&pack);
            let host = put(&mut g, "veteran-poro", owner, SeatZone::Base);
            let gear = put(&mut g, "long-sword", owner, SeatZone::Base);
            put(
                &mut g,
                "long-sword",
                if owner == A { B } else { A },
                SeatZone::Base,
            );
            if attached {
                attach(&mut g, gear, host);
            }
            let spell = put(&mut g, "angle-shot", A, SeatZone::Hand);
            let deck = cards_at(&g, SeatZone::Deck).len();
            let mut s = Session::new(g);
            act(&mut s, spell, PriorityActionKind::PlaySpell, None);
            select(&mut s, host);
            assert_eq!(candidates(&mut s), [gear]);
            select(&mut s, gear);
            settle(&mut s);
            assert_eq!(s.duel().attachment_live(gear, host), !attached);
            assert_eq!(cards_at(s.duel(), SeatZone::Deck).len(), deck - 1);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn strike_down_rechecks_equipped_after_a_response_and_detaches_after_damage() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (respond, spare) in [(false, false), (true, false), (true, true)] {
        let mut g = funded(&pack);
        let host = put(&mut g, "veteran-poro", A, SeatZone::Base);
        put(&mut g, "veteran-poro", A, SeatZone::Base);
        let victim = put(&mut g, "corrupted-dragon", B, SeatZone::Base);
        let gear = put(&mut g, "long-sword", A, SeatZone::Base);
        let spell = put(&mut g, "strike-down", A, SeatZone::Hand);
        let response = put(&mut g, "angle-shot", B, SeatZone::Hand);
        attach(&mut g, gear, host);
        let other = spare.then(|| {
            let other = put(&mut g, "long-sword", A, SeatZone::Base);
            attach(&mut g, other, host);
            other
        });
        let expected = might(&g, host);
        let mut s = Session::new(g);
        act(&mut s, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(candidates(&mut s), [host]);
        select(&mut s, host);
        select(&mut s, victim);
        assert_eq!(candidates(&mut s).len(), if spare { 2 } else { 1 });
        select(&mut s, gear);
        if respond {
            if next(&mut s).actor == A {
                pass(&mut s);
            }
            act(&mut s, response, PriorityActionKind::PlaySpell, None);
            select(&mut s, host);
            select(&mut s, gear);
        }
        settle(&mut s);
        assert!(!s.duel().attachment_live(gear, host));
        if let Some(other) = other {
            assert!(s.duel().attachment_live(other, host));
            assert_eq!(damage(s.duel(), victim), might(s.duel(), host));
        } else {
            assert_eq!(damage(s.duel(), victim), if respond { 0 } else { expected });
        }
    }
}
