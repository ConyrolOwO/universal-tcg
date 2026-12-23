//! Continuous costs, experience and showdown effects through the public session.
#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn attacks_disarm_one_or_relocate_any_subset_of_small_local_enemies() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (slug, choose) in [
        ("disposal-expert", 1),
        ("corrupted-dragon", 0),
        ("corrupted-dragon", 2),
    ] {
        let mut game = funded(&pack);
        let [site, other] = game.zones().fields;
        place(&mut game, &format!("riftbound:{slug}"), A, site);
        let enemies = [(); 2].map(|_| place(&mut game, "riftbound:veteran-poro", B, site));
        let away = place(&mut game, "riftbound:veteran-poro", B, other);
        let big = place(&mut game, "riftbound:corrupted-dragon", B, site);
        let before = might(&game, big);
        open_combat(&mut game, site);
        let mut session = Session::new(game);
        let request = next(&mut session);
        let offered = candidates(&mut session);
        assert!(!offered.contains(&away));
        if choose == 1 {
            assert!(offered.contains(&big));
            select(&mut session, big);
            settle(&mut session);
            assert_eq!(might(session.duel(), big), before - 2);
        } else {
            assert_eq!(offered.len(), 2);
            assert!(enemies.iter().all(|target| offered.contains(target)));
            session
                .submit(
                    request.actor,
                    request.request,
                    &SessionInput::Set((0..choose).collect()),
                )
                .unwrap();
            settle(&mut session);
            let game = session.duel();
            let base = game.zones().owned(B, SeatZone::Base).unwrap();
            for enemy in enemies {
                assert_eq!(
                    game.world().locate(enemy.entity).unwrap().zone,
                    if choose == 0 { site } else { base }
                );
            }
            assert_eq!(game.entity_zone(big), Some(site));
        }
    }
}
use super::batch4_burrow::{A, Game, Session, balance, next, zone};
use super::batch5b_ezreal::{candidates, put};
use super::batch6_spells::advance_turn;
use super::batch6_units::{B, act, fund, funded, might, select, settle};
use super::batch8_entry::{deploy, destinations, pose};
use super::*;
use crate::{
    hidden::HideChoice,
    resources::{RuneDomain, printed_box},
    turn::EXHAUSTED,
};

fn xp(game: &mut Game<'_>, actor: SeatId, amount: u32) {
    let resource = ResourceId(pack_symbol(game.pack, "resource", "experience").unwrap() as u8);
    game.resources.set(actor, resource, amount).unwrap();
}

fn power(game: &Game<'_>) -> u32 {
    RuneDomain::ALL
        .into_iter()
        .map(|d| game.resources.amount(A, game.rules.runes.power(d)).unwrap())
        .sum()
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn master_yi_and_wuju_use_the_live_level_without_stacking_discounts() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (level, energy, cost) in [
        (2, 12, 3),
        (3, 10, 2),
        (5, 10, 2),
        (6, 8, 1),
        (10, 8, 1),
        (11, 6, 0),
        (16, 6, 0),
    ] {
        let mut game = funded(&pack);
        xp(&mut game, A, level);
        let source = put(&mut game, "master-yi-unstoppable", A, SeatZone::Hand);
        let base = might(&game, source);
        put(&mut game, "wuju-master", A, SeatZone::Legend);
        let enemy = put(&mut game, "veteran-poro", B, SeatZone::Base);
        let original = might(&game, enemy);
        let before = power(&game);
        let mut session = Session::new(game);
        let unit = deploy(&mut session, source);
        let game = session.duel();
        assert_eq!(
            (20 - balance(game)[0], before - power(game)),
            (energy, cost),
            "XP {level}"
        );
        assert_eq!(
            pose(game, unit),
            if level >= 11 { READY } else { EXHAUSTED }
        );
        assert_eq!(might(game, unit), base + i32::from(level >= 6));
        assert_eq!(might(game, enemy), original);
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn level_sixteen_protects_only_against_enemy_declarations() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for level in [15, 16] {
        let mut game = funded(&pack);
        let spell = put(&mut game, "rune-prison", A, SeatZone::Hand);
        let ally = put(&mut game, "master-yi-unstoppable", A, SeatZone::Base);
        let enemy = put(&mut game, "master-yi-unstoppable", B, SeatZone::Base);
        put(&mut game, "veteran-poro", B, SeatZone::Base);
        xp(&mut game, A, 16);
        xp(&mut game, B, level);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        let available = candidates(&mut session);
        assert!(available.contains(&ally));
        assert_eq!(available.contains(&enemy), level < 16);
        if level < 16 {
            select(&mut session, enemy);
            let mut game = session.duel().clone();
            // A level gained before resolution invalidates the announced enemy.
            xp(&mut game, B, 16);
            let mut protected = Session::new(game);
            settle(&mut protected);
            assert_eq!(protected.duel().can_assign_combat_damage(enemy), Some(true));
            settle(&mut session);
            assert_eq!(session.duel().can_assign_combat_damage(enemy), Some(false));
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn reductions_count_only_friendly_sources_in_their_active_zones_and_stop_at_one() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (aura, card, spell, amount) in [
        ("eager-apprentice", "consult-the-past", true, 1),
        ("herald-of-scales", "ocean-drake", false, 2),
    ] {
        for copies in [0, 1, 4] {
            let mut game = funded(&pack);
            let site = game.zones().fields[0];
            let base = zone(&game, SeatZone::Base);
            let key = format!("riftbound:{aura}");
            place(&mut game, &key, B, site);
            if spell {
                place(&mut game, &key, A, base);
            }
            for _ in 0..copies {
                place(&mut game, &key, A, if spell { site } else { base });
            }
            let source = put(&mut game, card, A, SeatZone::Hand);
            let printed = printed_box(game.pack, game.card_definition(source).unwrap()).unwrap();
            let mut session = Session::new(game);
            let kind = if spell {
                PriorityActionKind::PlaySpell
            } else {
                PriorityActionKind::PlayUnit
            };
            act(&mut session, source, kind, (!spell).then_some(base));
            assert_eq!(
                20 - balance(session.duel())[0],
                printed.energy.saturating_sub(amount * copies).max(1),
                "{aura} {copies}"
            );
        }
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn ambush_uses_local_presence_and_each_trigger_keeps_its_own_scope() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let assault = pack_symbol(pack.body, "keyword", "Assault").unwrap();
    for slug in [
        "diana-no-longer-human",
        "evelynn-consuming",
        "lord-broadmane",
    ] {
        let mut game = funded(&pack);
        let [here, away] = game.zones().fields;
        let ally = place(&mut game, "riftbound:veteran-poro", A, here);
        place(&mut game, "riftbound:veteran-poro", B, away);
        let spell = put(&mut game, "cannon-barrage", A, SeatZone::Hand);
        let source = put(&mut game, slug, A, SeatZone::Hand);
        let initial = might(&game, source);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        assert_eq!(destinations(&mut session, source), [here], "{slug}");
        act(
            &mut session,
            source,
            PriorityActionKind::PlayUnit,
            Some(here),
        );
        settle(&mut session);
        let game = session.duel();
        let unit = game.world().bind_entity(source.entity).unwrap();
        assert_eq!(game.entity_zone(unit), Some(here));
        assert_eq!(
            might(game, unit),
            initial
                + if slug == "diana-no-longer-human" {
                    2
                } else {
                    0
                }
        );
        assert_eq!(
            game.has_keyword(ally, assault),
            Some(slug == "lord-broadmane")
        );
        assert_eq!(game.has_keyword(unit, assault), Some(false));
        assert_eq!(pose(game, unit), EXHAUSTED);
    }
}

fn conceal(game: &mut Game<'_>, card: &str) -> EntityRef {
    let site = game.zones().fields[0];
    place(game, "riftbound:veteran-poro", A, site);
    game.fields[0].controller = Some(A);
    game.sync_site_controllers();
    let source = put(game, card, A, SeatZone::Hand);
    let hidden = game
        .hide(HideChoice {
            actor: A,
            source,
            site,
        })
        .unwrap()
        .record
        .source;
    advance_turn(game, A);
    advance_turn(game, B);
    fund(game);
    hidden
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn evelynn_readies_and_gains_one_from_a_concealed_play() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = funded(&pack);
    let spell = conceal(&mut game, "consult-the-past");
    let unit = put(&mut game, "evelynn-consuming", A, SeatZone::Base);
    game.entry
        .world
        .set_orientation(unit.entity, EXHAUSTED)
        .unwrap();
    let before = might(&game, unit);
    let mut session = Session::new(game);
    act(&mut session, spell, PriorityActionKind::PlaySpell, None);
    settle(&mut session);
    assert_eq!(pose(session.duel(), unit), READY);
    assert_eq!(might(session.duel(), unit), before + 1);
}

fn open_combat(game: &mut Game<'_>, site: ZoneId) {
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
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn vortex_taxes_reactions_and_hidden_units_only_in_its_own_showdown() {
    const DECK: &str = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/major/baltimore-10k-08-nasus.json"
    );
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let definition = setup_duel(&pack, DECK).entry.battlefields[0].definition;
    let index = pack.body.cards[definition.0 as usize].card_id.to_native();
    let deck = DECK.replace(
        pack.body.strings[index as usize].as_str(),
        "riftbound:mystic-vortex",
    );
    for (slug, hidden, here, tax) in [
        ("cannon-barrage", false, false, 1),
        ("cannon-barrage", false, true, 2),
        ("confront", false, true, 0),
        ("momentary-companion", true, false, 0),
        ("momentary-companion", true, true, 1),
        ("consult-the-past", true, true, 1),
    ] {
        let mut game = setup_duel(&pack, &deck);
        fund(&mut game);
        let card = if hidden {
            conceal(&mut game, slug)
        } else {
            put(&mut game, slug, A, SeatZone::Hand)
        };
        let site = game.zones().fields[usize::from(!here)];
        place(&mut game, "riftbound:veteran-poro", A, site);
        place(&mut game, "riftbound:veteran-poro", B, site);
        open_combat(&mut game, site);
        let before = power(&game);
        let mut session = Session::new(game);
        let kind = if slug == "momentary-companion" {
            PriorityActionKind::PlayUnit
        } else {
            PriorityActionKind::PlaySpell
        };
        act(&mut session, card, kind, None);
        assert_eq!(
            before - power(session.duel()),
            tax,
            "{slug} hidden {hidden} here {here}"
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn leona_reduces_only_stunned_enemies_here_with_a_floor_of_one() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (seat, index) in [(B, 0), (B, 1), (A, 0)] {
        let mut game = funded(&pack);
        let fields = game.zones().fields;
        place(&mut game, "riftbound:leona-zealot", A, fields[0]);
        let target = place(&mut game, "riftbound:mountain-drake", seat, fields[index]);
        let initial = might(&game, target);
        let spell = put(&mut game, "rune-prison", A, SeatZone::Hand);
        let mut session = Session::new(game);
        act(&mut session, spell, PriorityActionKind::PlaySpell, None);
        select(&mut session, target);
        settle(&mut session);
        assert_eq!(
            might(session.duel(), target),
            if seat == B && index == 0 {
                (initial - 8).max(1)
            } else {
                initial
            }
        );
    }
}
