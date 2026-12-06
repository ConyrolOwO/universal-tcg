use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{main_deck::VisibleDeckEvent, resources::RuneDomain, spells::SpellTargetResponse};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!("../../../../decks/reference/tournament/budapest-ornn.json");

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn quote_target(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    target: EntityRef,
) -> ChainId {
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(duel, A, source) else {
        panic!("the spell must first declare one public target");
    };
    let own = duel.observe(A).unwrap();
    let [candidate] = own.candidates().unwrap() else {
        panic!("only the one legal target should be offered");
    };
    assert_eq!(
        duel.entry.observers[0].resolve_handle(duel.world(), candidate.subject.unwrap()),
        Some(target)
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let answer = || SpellTargetResponse {
        request,
        options: &[0],
    };
    assert!(duel.submit_spell_target(B, answer()).is_err());
    duel.submit_spell_target(A, answer()).unwrap()
}

#[test]
#[ignore = "requires the real signed V136 Progress Day at TCG_RIFTBOUND_V136_PACK"]
fn v136_progress_day_draws_exactly_the_top_four_for_its_caster_in_duel() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
    let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let spell = place(&mut duel, "riftbound:progress-day", A, hand);
    for _ in 0..7 {
        place(&mut duel, "riftbound:mind-rune", A, runes);
    }
    let original_deck = duel.world().members(deck).unwrap().to_vec();
    let original_hand = duel.world().members(hand).unwrap().to_vec();
    let PrioritySubmission::Spell(id) = choose_visible_spell(&mut duel, A, spell) else {
        panic!("Progress Day must be playable without targeting");
    };
    let Item::Spell(cast) = &duel.turn.priority().chain()[0].payload else {
        unreachable!();
    };
    let receipt = &cast.paid.receipt;
    assert_eq!(receipt.spent_amount(A, duel.rules.runes.energy()), 6);
    assert_eq!(
        receipt.spent_amount(A, duel.rules.runes.power(RuneDomain::Mind)),
        1
    );
    assert_eq!(duel.world().members(deck).unwrap(), original_deck);
    let draws = duel.deck_actions().len();
    resolve(&mut duel, id);
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(duel.world().members(trash).unwrap(), &[spell.entity]);
    assert_eq!(duel.world().members(deck).unwrap(), &original_deck[4..]);
    let hand_cards = duel.world().members(hand).unwrap();
    assert_eq!(
        &hand_cards[..original_hand.len() - 1],
        &original_hand[..original_hand.len() - 1]
    );
    assert_eq!(&hand_cards[original_hand.len() - 1..], &original_deck[..4]);
    let [outcome] = &duel.deck_actions()[draws..] else {
        panic!("Progress Day produces exactly one draw event");
    };
    assert_eq!(
        (outcome.player, outcome.count, outcome.winner),
        (A, 4, None)
    );
    let visible_own = outcome.visible_to(A).collect::<Vec<_>>();
    let [
        VisibleDeckEvent::Taken {
            cards: own,
            count: 4,
            ..
        },
    ] = visible_own.as_slice()
    else {
        panic!("the caster sees all four identities")
    };
    assert_eq!(own.len(), 4);
    let visible_other = outcome.visible_to(B).collect::<Vec<_>>();
    let [
        VisibleDeckEvent::Taken {
            cards: other,
            count: 4,
            ..
        },
    ] = visible_other.as_slice()
    else {
        panic!("the other seat sees only four")
    };
    assert!(other.is_empty());
}

#[test]
#[ignore = "requires the real signed V136 Brittle Steel at TCG_RIFTBOUND_V136_PACK"]
fn v136_brittle_steel_pays_the_hand_or_flow_fee_and_destroys_borrowed_gear() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (flow, energy) in [(false, 2), (true, 4)] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let banish = zones.owned(A, SeatZone::Banish).unwrap();
        let b_base = zones.owned(B, SeatZone::Base).unwrap();
        let origin = if flow {
            trash
        } else {
            zones.owned(A, SeatZone::Hand).unwrap()
        };
        let spell = place(&mut duel, "riftbound:brittle-steel", A, origin);
        let gear = place(&mut duel, "riftbound:cloth-armor", A, b_base);
        duel.entry.world.set_controller(gear.entity, B).unwrap();
        let other = place(&mut duel, "riftbound:veteran-poro", B, b_base);
        duel.resources
            .set(A, duel.rules.runes.energy(), energy)
            .unwrap();
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Fury), 1)
            .unwrap();
        let id = quote_target(&mut duel, spell, gear);
        let Item::Spell(cast) = &duel.turn.priority().chain()[0].payload else {
            unreachable!();
        };
        assert_eq!(
            cast.paid.receipt.spent_amount(A, duel.rules.runes.energy()),
            energy
        );
        assert_eq!(
            cast.paid
                .receipt
                .spent_amount(A, duel.rules.runes.power(RuneDomain::Fury)),
            1
        );
        resolve(&mut duel, id);
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        assert_eq!(
            duel.world().locate(spell.entity).unwrap().zone,
            if flow { banish } else { trash }
        );
        assert_eq!(duel.world().locate(gear.entity).unwrap().zone, trash);
        assert!(duel.world().resolve_entity(gear).is_none());
        assert_eq!(duel.world().locate(other.entity).unwrap().zone, b_base);
    }
}
