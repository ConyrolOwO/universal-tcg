//! Signed Empower costs, resource exchanges and activation observations.

use super::batch4_burrow::{A, Game, Session, balance, cards_at, next, zone};
use super::batch5b_ezreal::{candidates, put};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, choose, funded, might, pass, select, settle};
use super::batch8_entry::pose;
use super::*;
use crate::{legend_resources::LEGEND_RESOURCE_ACTION, turn::EXHAUSTED};

const EGG: &str = "platewyrm-egg";
const HENGE: &str = "ancient-henge";
const ANOMALY: &str = "hextech-anomaly";
const AMBESSA: &str = "riftbound:ambessa-respected-and-feared";
const RESEARCHERS: &str = "applied-researchers";
const BACCAI: &str = "baccai-witherclaw";

fn empowered(game: &Game<'_>, source: EntityRef) -> i32 {
    game.counter(source, game.rules.showdown_members.empowered_counter())
        .unwrap()
}

fn can_activate(game: &Game<'_>, source: EntityRef) -> bool {
    game.discover_gear_activations(A)
        .unwrap()
        .iter()
        .any(|choice| choice.source == source)
}

fn activate(session: &mut Session<'_>, source: EntityRef) {
    act(session, source, PriorityActionKind::ActivateGear, None);
}

fn adds(session: &mut Session<'_>, source: EntityRef) -> Vec<u16> {
    let actor = next(session).actor;
    let handle = public_projection_tests::handle(session.duel(), actor, source);
    session
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .filter(|choice| choice.kind == LEGEND_RESOURCE_ACTION && choice.subject == Some(handle))
        .map(|choice| choice.aux)
        .collect()
}

fn add(session: &mut Session<'_>, source: EntityRef, amount: Option<u16>) {
    let actor = next(session).actor;
    let handle = public_projection_tests::handle(session.duel(), actor, source);
    choose(session, |choice| {
        choice.kind == LEGEND_RESOURCE_ACTION
            && choice.subject == Some(handle)
            && amount.is_none_or(|n| choice.flags == 1 && choice.aux == n)
    });
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn exchanges_are_immediate_and_cannot_overspend_or_double_tap() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for name in [HENGE, ANOMALY] {
        for n in [0, 1, 4] {
            let mut game = super::batch4_burrow::funded(&pack, 4, 1, 2);
            let wild = game.rules.runes.wild();
            game.resources.set(A, wild, 1).unwrap();
            let converter = put(&mut game, name, A, SeatZone::Base);
            let enemy = put(&mut game, name, B, SeatZone::Base);
            let mut session = Session::new(game);
            assert_eq!(adds(&mut session, converter), [0, 1, 2, 3, 4], "{name}");
            assert!(adds(&mut session, enemy).is_empty());
            add(&mut session, converter, Some(n));
            let game = session.duel();
            assert_eq!(pose(game, converter), EXHAUSTED);
            assert!(game.turn.priority().chain().is_empty());
            assert_eq!(game.turn.priority().window(), Window::Main(A));
            let [energy, order, fury] = balance(game);
            let power = game.resources.amount(A, wild).unwrap() + order + fury;
            let n = u32::from(n);
            assert_eq!(
                (energy, power),
                if name == HENGE {
                    (4 - n, 4 + n)
                } else {
                    (4 + n, 4 - n)
                }
            );
            assert!(adds(&mut session, converter).is_empty());
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn high_pool_pages_reach_full_amount_without_exploding_the_ballot() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, energy, power) in [(HENGE, 100_000, 0), (ANOMALY, 0, 100_000)] {
        let mut game = super::batch4_burrow::funded(&pack, energy, power, 0);
        let source = put(&mut game, name, A, SeatZone::Base);
        let mut session = Session::new(game);
        for _ in 0..8 {
            let choices = adds(&mut session, source);
            assert!(!choices.is_empty() && choices.len() <= 65);
            add(&mut session, source, choices.last().copied());
            if pose(session.duel(), source) == EXHAUSTED {
                break;
            }
            assert_eq!(balance(session.duel()), [energy, power, 0]);
        }
        let game = session.duel();
        assert_eq!(pose(game, source), EXHAUSTED);
        assert_eq!(balance(game), [power, 0, 0]);
        assert_eq!(
            game.resources.amount(A, game.rules.runes.wild()),
            Some(energy)
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn payment_conversions_cover_the_locked_price_before_prize_goes_on_chain() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for permanent in [true, false] {
        let mut game = super::batch4_burrow::funded(&pack, 0, 4, 0);
        let source = put(&mut game, ANOMALY, A, SeatZone::Base);
        let prize = put(&mut game, "prize-of-progress", A, SeatZone::Base);
        let card = put(
            &mut game,
            if permanent {
                "veteran-poro"
            } else {
                "consult-the-past"
            },
            A,
            SeatZone::Hand,
        );
        let base = zone(&game, SeatZone::Base);
        let mut session = Session::new(game);
        if permanent {
            act(&mut session, card, PriorityActionKind::PlayUnit, Some(base));
        } else {
            act(&mut session, card, PriorityActionKind::PlaySpell, None);
        }
        let offers = adds(&mut session, source);
        assert!(!offers.contains(&0));
        assert_eq!(offers, if permanent { vec![2, 3, 4] } else { vec![4] });
        add(&mut session, source, Some(4));
        assert_eq!(balance(session.duel()), [4, 0, 0]);
        assert_eq!(might(session.duel(), prize), 3);
        choose(&mut session, |c| matches!(c.kind, 0x261 | 0x223));
        settle(&mut session);
        assert_eq!(might(session.duel(), prize), 4);
        assert_eq!(
            session.duel().world().locate(card.entity).unwrap().zone,
            if permanent {
                base
            } else {
                zone(session.duel(), SeatZone::Trash)
            }
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn egg_enters_exhausted_and_adds_one_or_two_while_prize_observes_each_use() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let source = put(&mut game, EGG, A, SeatZone::Hand);
    let mut session = Session::new(game);
    act(&mut session, source, PriorityActionKind::PlayGear, None);
    settle(&mut session);
    let egg = session.duel().world().bind_entity(source.entity).unwrap();
    assert_eq!(pose(session.duel(), egg), EXHAUSTED);
    assert!(!can_activate(session.duel(), egg));
    assert!(adds(&mut session, egg).is_empty());
    for promote in [false, true] {
        let mut game = funded(&pack);
        let egg = put(&mut game, EGG, A, SeatZone::Base);
        let gold = put(&mut game, "gold", A, SeatZone::Base);
        let prize = put(&mut game, "prize-of-progress", A, SeatZone::Base);
        let opposing = put(&mut game, "prize-of-progress", B, SeatZone::Base);
        let mut session = Session::new(game);
        if promote {
            activate(&mut session, egg);
            assert_eq!(balance(session.duel())[0], 19);
            assert_eq!(pose(session.duel(), egg), EXHAUSTED);
            settle(&mut session);
            assert_eq!(empowered(session.duel(), egg), 1);
            assert_eq!(might(session.duel(), prize), 4);
            let mut game = session.duel().clone();
            game.invalidate_priority_ballot();
            game.entry.world.set_orientation(egg.entity, READY).unwrap();
            session = Session::new(game);
            assert!(!can_activate(session.duel(), egg));
        }
        add(&mut session, egg, None);
        assert_eq!(balance(session.duel())[0], 21);
        assert!(session.duel().turn.priority().chain().is_empty());
        settle(&mut session);
        assert_eq!(might(session.duel(), prize), 4 + i32::from(promote));
        add(&mut session, gold, None);
        settle(&mut session);
        assert!(!session.duel().is_live(gold));
        assert_eq!(might(session.duel(), prize), 5 + i32::from(promote));
        assert_eq!(might(session.duel(), opposing), 3);
        let mut game = session.duel().clone();
        game.invalidate_priority_ballot();
        advance_turn(&mut game, A);
        assert_eq!(might(&game, prize), 3);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn baccai_deathknell_uses_the_empowered_incarnation_and_channels_exhausted() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for promote in [false, true] {
        let mut game = super::batch4_burrow::funded(&pack, 20, 4, 4);
        let unit = put(&mut game, BACCAI, A, SeatZone::Base);
        let kill = put(&mut game, "vengeance", A, SeatZone::Hand);
        let mut session = Session::new(game);
        if promote {
            activate(&mut session, unit);
            settle(&mut session);
            let [energy, order, fury] = balance(session.duel());
            assert_eq!((energy, order + fury), (19, 6));
            assert!(!can_activate(session.duel(), unit));
        }
        assert_eq!(might(session.duel(), unit), if promote { 6 } else { 4 });
        act(&mut session, kill, PriorityActionKind::PlaySpell, None);
        settle(&mut session);
        select(&mut session, unit);
        settle(&mut session);
        assert!(!session.duel().is_live(unit));
        let runes = cards_at(session.duel(), SeatZone::Runes);
        assert_eq!(runes.len(), if promote { 2 } else { 0 });
        assert!(runes.iter().all(|&r| pose(session.duel(), r) == EXHAUSTED));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn legends_observe_others_only_and_pay_disempower_before_targets_resolve() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, ready) in [("matriarch-of-war", true), ("soul-s-reflection", false)] {
        let mut game = super::batch4_burrow::funded(&pack, 10, 2, 2);
        let legend = put(&mut game, name, A, SeatZone::Legend);
        let enemy = put(&mut game, name, B, SeatZone::Legend);
        let unit = put(&mut game, RESEARCHERS, A, SeatZone::Base);
        let site = game.zones().fields[0];
        let target = place(&mut game, "riftbound:corrupted-dragon", B, site);
        game.entry
            .world
            .set_orientation(target.entity, EXHAUSTED)
            .unwrap();
        assert!(!can_activate(&game, legend));
        let before = might(&game, target);
        let mut session = Session::new(game);
        activate(&mut session, unit);
        settle(&mut session);
        assert_eq!(empowered(session.duel(), legend), 1);
        assert_eq!(empowered(session.duel(), enemy), 0);
        assert!(session.duel().pending_triggers().is_empty());
        activate(&mut session, legend);
        let choices = candidates(&mut session);
        assert_eq!(choices.contains(&unit), ready);
        select(&mut session, target);
        assert_eq!(empowered(session.duel(), legend), 0);
        assert_eq!(pose(session.duel(), legend), EXHAUSTED);
        assert_eq!(pose(session.duel(), target), EXHAUSTED);
        let [energy, order, fury] = balance(session.duel());
        assert_eq!((energy, order + fury), (7, 4 - u32::from(ready)));
        settle(&mut session);
        assert_eq!(
            pose(session.duel(), target),
            if ready { READY } else { EXHAUSTED }
        );
        assert_eq!(
            might(session.duel(), target),
            before - if ready { 0 } else { 2 }
        );
        let mut game = session.duel().clone();
        game.invalidate_priority_ballot();
        advance_turn(&mut game, A);
        assert_eq!(might(&game, target), before);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn researchers_discount_only_friendly_spells_once_each_and_respect_the_energy_floor() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for count in 0..=2 {
        let mut game = funded(&pack);
        let units = [(); 2].map(|_| put(&mut game, RESEARCHERS, A, SeatZone::Base));
        let own = put(&mut game, "cannon-barrage", A, SeatZone::Hand);
        let other = put(&mut game, "cannon-barrage", B, SeatZone::Hand);
        let energy = game.rules.runes.energy();
        let body = game.rules.runes.power(crate::resources::RuneDomain::Body);
        let mut session = Session::new(game);
        for unit in units.into_iter().take(count) {
            activate(&mut session, unit);
            settle(&mut session);
            assert!(!can_activate(session.duel(), unit));
        }
        act(&mut session, own, PriorityActionKind::PlaySpell, None);
        pass(&mut session);
        act(&mut session, other, PriorityActionKind::PlaySpell, None);
        let chain = session.duel().turn.priority().chain();
        for (item, player, adjust) in [(&chain[0], A, u32::from(count > 0)), (&chain[1], B, 0)] {
            let Item::Spell(spell) = &item.payload else {
                panic!()
            };
            assert_eq!(spell.paid.receipt.spent_amount(player, energy), 2 - adjust);
            assert_eq!(spell.paid.receipt.spent_amount(player, body), 1 - adjust);
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn mel_discards_only_a_spell_and_banishes_only_a_small_enemy_on_a_field() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    for card in cards_at(&game, SeatZone::Hand) {
        game.entry.world.retire_entity(card).unwrap();
    }
    let mel = put(&mut game, "mel-defiant-soul", A, SeatZone::Base);
    put(&mut game, "daring-poro", A, SeatZone::Hand);
    assert!(!can_activate(&game, mel));
    let spell = put(&mut game, "consult-the-past", A, SeatZone::Hand);
    put(&mut game, "daring-poro", B, SeatZone::Base);
    let field = game.zones().fields[0];
    let enemy = place(&mut game, "riftbound:prize-of-progress", B, field);
    place(&mut game, "riftbound:prize-of-progress", A, field);
    place(&mut game, "riftbound:baccai-witherclaw", B, field);
    let mut session = Session::new(game);
    activate(&mut session, mel);
    assert_eq!(candidates(&mut session), [spell]);
    select(&mut session, spell);
    assert!(
        cards_at(session.duel(), SeatZone::Trash)
            .iter()
            .any(|c| c.entity == spell.entity)
    );
    assert_eq!(empowered(session.duel(), mel), 0);
    settle(&mut session);
    assert_eq!(empowered(session.duel(), mel), 1);
    assert_eq!(candidates(&mut session), [enemy]);
    select(&mut session, enemy);
    settle(&mut session);
    assert_eq!(
        session.duel().world().locate(enemy.entity).unwrap().zone,
        session.duel().zones().owned(B, SeatZone::Banish).unwrap()
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ambessa_gains_assault_and_kills_only_a_weaker_local_enemy_on_attack() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for promote in [false, true] {
        let mut game = super::batch4_burrow::funded(&pack, 1, 2, 0);
        let [site, other] = game.zones().fields;
        let source = place(&mut game, AMBESSA, A, site);
        let weaker = place(&mut game, AMBESSA, B, site);
        place(&mut game, "riftbound:corrupted-dragon", B, site);
        place(&mut game, "riftbound:veteran-poro", B, other);
        if promote {
            let mut session = Session::new(game);
            activate(&mut session, source);
            settle(&mut session);
            game = session.duel().clone();
            game.invalidate_priority_ballot();
            assert_eq!(balance(&game), [0, 0, 0]);
        }
        game.open_showdown_members(
            ShowdownStart {
                battlefield: site,
                attacker: A,
                previous_controller: Some(B),
                combat: true,
            },
            false,
        )
        .unwrap();
        let combat = pack_symbol(game.pack, "stat", "combat_might").unwrap();
        assert_eq!(
            game.derived_stat(source, combat),
            Some(if promote { 7 } else { 5 })
        );
        if promote {
            let mut session = Session::new(game);
            assert_eq!(candidates(&mut session), [weaker]);
            select(&mut session, weaker);
            settle(&mut session);
            assert!(!session.duel().is_live(weaker));
        } else {
            assert!(game.pending_triggers().is_empty());
        }
    }
}
