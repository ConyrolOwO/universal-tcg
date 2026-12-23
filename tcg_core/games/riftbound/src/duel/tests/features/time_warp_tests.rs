use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::resources::RuneDomain;

#[test]
#[ignore = "requires the real signed V136 Time Warp and Wind Wall at TCG_RIFTBOUND_V136_PACK"]
fn v136_time_warp_banishes_and_inserts_exactly_one_turn_only_after_resolution() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();

    for (countered, owner) in [(false, a), (true, a), (false, b), (true, b)] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let first_turn = duel.turn().turn();
        let zones = duel.zones();
        let a_hand = zones.owned(a, SeatZone::Hand).unwrap();
        let a_chain = zones.owned(a, SeatZone::Chain).unwrap();
        let a_runes = zones.owned(a, SeatZone::Runes).unwrap();
        let a_rune_deck = zones.owned(a, SeatZone::RuneDeck).unwrap();
        let source = place(&mut duel, "riftbound:time-warp", owner, a_hand);
        duel.entry.world.set_controller(source.entity, a).unwrap();
        for _ in 0..14 {
            place(&mut duel, "riftbound:mind-rune", a, a_runes);
        }
        let initial_rune_deck = duel.world().members(a_rune_deck).unwrap().to_vec();
        let PrioritySubmission::Spell(lower) = choose_visible_spell(&mut duel, a, source) else {
            panic!("Time Warp has a legal normal-priority action without a target");
        };
        let chain = duel.turn.priority().chain();
        let Item::Spell(cast) = &chain[0].payload else {
            panic!("the paid card should be the only Chain item");
        };
        let receipt = &cast.paid.receipt;
        assert_eq!(receipt.spent_amount(a, duel.rules.runes.energy()), 10);
        assert_eq!(
            receipt.spent_amount(a, duel.rules.runes.power(RuneDomain::Mind)),
            4
        );
        assert_eq!(duel.world().members(a_chain).unwrap(), &[source.entity]);
        assert_eq!(
            duel.world().members(a_rune_deck).unwrap().len(),
            initial_rune_deck.len() + 4
        );
        assert_eq!(submit_pass(&mut duel, a), Window::SpellPriority(b));

        let resolved = if countered {
            let b_hand = zones.owned(b, SeatZone::Hand).unwrap();
            let wall = place(&mut duel, "riftbound:wind-wall", b, b_hand);
            duel.resources
                .set(b, duel.rules.runes.energy(), 10)
                .unwrap();
            duel.resources
                .set(b, duel.rules.runes.power(RuneDomain::Calm), 8)
                .unwrap();
            let upper = duel
                .cast(SpellChoice {
                    actor: b,
                    source: wall,
                    targets: &[],
                    chain_target: Some(lower),
                })
                .unwrap();
            assert_eq!(submit_pass(&mut duel, b), Window::SpellPriority(a));
            assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(upper));
            upper
        } else {
            assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(lower));
            lower
        };
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: resolved,
                entered: None
            }
        );
        assert_eq!(
            duel.finish_chain_cleanup(resolved).unwrap(),
            Window::Main(a)
        );

        let exit = if countered {
            SeatZone::Trash
        } else {
            SeatZone::Banish
        };
        assert_eq!(
            duel.world().locate(source.entity).unwrap().zone,
            zones.owned(owner, exit).unwrap()
        );
        assert!(duel.world().members(a_chain).unwrap().is_empty());
        assert!(duel.turn.priority().chain().is_empty());

        duel.begin_ending(a).unwrap();
        assert_eq!(duel.finish_ending().unwrap(), if countered { b } else { a });
        assert_eq!(duel.turn().turn(), first_turn + 1);
        if !countered {
            duel.awaken(false).unwrap();
            duel.finish_beginning().unwrap();
            duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
            duel.begin_ending(a).unwrap();
            assert_eq!(duel.finish_ending().unwrap(), b);
            assert_eq!(duel.turn().turn(), first_turn + 2);
        }
    }
}
