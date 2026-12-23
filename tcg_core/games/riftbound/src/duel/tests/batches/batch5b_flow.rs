//! Signed alternate routes, applied prices and the resulting banish event.
use super::{batch5a_spells::*, *};
use crate::resources::RuneDomain;

const ZED: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament-ood/city/qingdao-sp-a-08-zed.json"
);
const MARK: &str = "riftbound:death-mark";
const GAZER: &str = "riftbound:stargazer";

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn death_mark_burns_before_clone_and_only_flow_banishes_and_empowers_master() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for flow in [false, true] {
        let mut game = setup_duel(&pack, ZED);
        let zone = |kind| game.zones().owned(A, kind).unwrap();
        let [base, hand, deck, trash, banish, legend] = [
            SeatZone::Base,
            SeatZone::Hand,
            SeatZone::Deck,
            SeatZone::Trash,
            SeatZone::Banish,
            SeatZone::Legend,
        ]
        .map(zone);
        let master = game
            .world()
            .bind_entity(game.world().members(legend).unwrap()[0])
            .unwrap();
        let burned = game.world().members(deck).unwrap()[..3].to_vec();
        let source = place(&mut game, MARK, A, if flow { trash } else { hand });
        place(&mut game, GAZER, A, base);
        let site = game.zones().fields[0];
        place(&mut game, "riftbound:veteran-poro", A, site);
        game.fields[0].controller = Some(A);
        game.sync_site_controllers();
        let energy = game.rules.runes.energy();
        let power = game.rules.runes.power(if flow {
            RuneDomain::Body
        } else {
            RuneDomain::Chaos
        });
        game.resources.set(A, energy, 2).unwrap();
        game.resources.set(A, power, 2).unwrap();
        let mut session = Session::new(game);
        select(&mut session, source);
        let game = session.duel();
        let Item::Spell(spell) = &game.turn.priority().chain()[0].payload else {
            panic!()
        };
        assert_eq!(
            spell.paid.receipt.spent_amount(A, energy),
            if flow { 1 } else { 2 }
        );
        assert_eq!(
            spell.paid.receipt.spent_amount(A, power),
            if flow { 2 } else { 1 }
        );
        let req = batch4_burrow::settle(&mut session);
        assert!(
            matches!(
                req.phase,
                SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
            ),
            "{req:?}"
        );
        let trash_now = session.duel().world().members(trash).unwrap();
        assert_eq!(&trash_now[..3], burned);
        assert_eq!(trash_now.len(), 3 + usize::from(!flow));
        choose(&mut session, |c| c.aux == u16::from(base.0));
        settle(&mut session);
        let game = session.duel();
        assert_eq!(
            game.world().locate(source.entity).unwrap().zone,
            if flow { banish } else { trash }
        );
        let token = *batch4_burrow::cards_at(game, SeatZone::Base)
            .last()
            .unwrap();
        assert_eq!(game.is_token(token), Some(true));
        let card = &game.pack.cards[game.card_definition(token).unwrap().0 as usize];
        assert_eq!(
            game.pack.strings[card.card_id.to_native() as usize].as_str(),
            "riftbound:shadow-clone"
        );
        assert_eq!(
            game.derived_stat(token, pack_symbol(game.pack, "stat", "might").unwrap()),
            Some(0)
        );
        assert_eq!(
            game.counter(master, game.rules.showdown_members.empowered_counter()),
            Some(i32::from(flow))
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn stargazer_discounts_only_live_friendly_flow_and_preserves_power_and_energy_floor() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for (name, amount, casters, taxed, expected) in [
        ("riftbound:dragon-form", 0, 1, false, 1),
        ("riftbound:dragon-form", 0, 2, false, 1),
        ("riftbound:dragon-form", 0, 0, false, 3),
        ("riftbound:dragon-form", 0, 1, true, 2),
        ("riftbound:iterative-design", 1, 1, false, 1),
        ("riftbound:iterative-design", 1, 0, false, 2),
        ("riftbound:iterative-design", 1, 0, true, 3),
    ] {
        let mut game = setup_duel(&pack, ZED);
        let zones = game.zones();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let enemy = zones.owned(B, SeatZone::Base).unwrap();
        let source = place(&mut game, name, A, trash);
        let no_flow = place(&mut game, "riftbound:meditation", A, trash);
        let target = place(&mut game, "riftbound:veteran-poro", A, base);
        place(&mut game, GAZER, B, enemy);
        if taxed {
            place(&mut game, "riftbound:helm-of-suppression", B, enemy);
        }
        let departed = place(&mut game, GAZER, A, base);
        game.entry.world.retire_entity(departed).unwrap();
        for _ in 0..casters {
            place(&mut game, GAZER, A, base);
        }
        let energy = game.rules.runes.energy();
        let power = game.rules.runes.power(RuneDomain::Mind);
        game.resources.set(A, energy, 4).unwrap();
        game.resources.set(A, power, 1).unwrap();
        let mut session = Session::new(game);
        assert!(!offered(&mut session, no_flow));
        select(&mut session, source);
        if amount == 0 {
            select(&mut session, target);
        }
        let game = session.duel();
        let Item::Spell(spell) = &game.turn.priority().chain()[0].payload else {
            panic!()
        };
        assert_eq!(spell.paid.receipt.spent_amount(A, energy), expected);
        assert_eq!(spell.paid.receipt.spent_amount(A, power), amount);
    }
}
