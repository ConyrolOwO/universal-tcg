use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    spells::{ORDERED_DEFLECT_COMPONENT, SpellTargetResponse},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BLADE: &str = "riftbound:hidden-blade";
const GUST: &str = "riftbound:gust";
const DECK: &str = include_str!("../../../../decks/reference/tournament/budapest-ornn.json");

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn resolve_paid(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, item: ChainId) -> Window {
    let other = if actor == A { B } else { A };
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(item));
    let finish = ChainProgress::CleaningUp {
        id: item,
        entered: None,
    };
    let progress = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    if progress != finish {
        assert_eq!(progress, ChainProgress::Effect(Progress::Running));
        assert_eq!(duel.advance_effect(32).unwrap(), finish);
    }
    duel.finish_chain_cleanup(item).unwrap()
}

fn set_printed_funds(duel: &mut Duel<'_, Xoshiro256PlusPlus>, card: &str) {
    let zones = duel.zones();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    let world = &mut duel.entry.world;
    for rune in world.members(runes).unwrap().to_vec() {
        let slot = world.members(rune_deck).unwrap().len() as u16;
        world
            .move_entity(
                rune,
                Location {
                    zone: rune_deck,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    duel.resources
        .set(
            A,
            duel.rules.runes.energy(),
            if card == GUST { 1 } else { 2 },
        )
        .unwrap();
    if card == BLADE {
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Order), 1)
            .unwrap();
    }
}

fn offered(duel: &mut Duel<'_, Xoshiro256PlusPlus>, spell: EntityRef) -> bool {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { actor: A, .. } = duel.open_priority(routes, &[]).unwrap() else {
        panic!("the caster must have Main priority");
    };
    duel.observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .any(|option| {
            option.kind == PriorityActionKind::PlaySpell as u16
                && option
                    .subject
                    .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                    == Some(spell)
        })
}

fn target_costs(duel: &Duel<'_, Xoshiro256PlusPlus>) -> Vec<(EntityRef, u16)> {
    assert!(duel.observe(B).unwrap().candidates().is_none());
    duel.observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|option| {
            let target = duel.entry.observers[0]
                .resolve_handle(duel.world(), option.subject.unwrap())
                .unwrap();
            (target, option.cost_ref)
        })
        .collect()
}

#[test]
#[ignore = "requires the real signed V136 Pouty Poro, Gust and Hidden Blade at TCG_RIFTBOUND_V136_PACK"]
fn v136_ordinary_deflect_uses_the_joint_fee_and_preserves_untaxed_fallback() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for card in [GUST, BLADE] {
        for (has_fee, has_fallback, quote_changes) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, false, true),
        ] {
            let mut duel = setup_duel(&pack, DECK);
            let zones = duel.zones();
            let hand = zones.owned(A, SeatZone::Hand).unwrap();
            let field = zones.fields[0];
            let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
            let spell = place(&mut duel, card, A, hand);
            let poro = place(&mut duel, "riftbound:pouty-poro", B, field);
            let fallback =
                has_fallback.then(|| place(&mut duel, "riftbound:veteran-poro", B, field));
            set_printed_funds(&mut duel, card);
            let fee = has_fee.then(|| {
                place(
                    &mut duel,
                    "riftbound:mind-rune",
                    A,
                    zones.owned(A, SeatZone::Runes).unwrap(),
                )
            });
            let deck_before = duel.world().members(rune_deck).unwrap().to_vec();
            if !has_fee && !has_fallback {
                assert!(!offered(&mut duel, spell));
                assert!(
                    duel.cast(SpellChoice {
                        actor: A,
                        source: spell,
                        targets: &[vec![poro]],
                        chain_target: None
                    })
                    .is_err()
                );
                assert_eq!(duel.world().locate(spell.entity).unwrap().zone, hand);
                assert!(duel.turn.priority().chain().is_empty());
                assert_eq!(duel.world().members(rune_deck).unwrap(), deck_before);
                continue;
            }

            let PrioritySubmission::SpellTarget(request) =
                choose_visible_spell(&mut duel, A, spell)
            else {
                panic!("ordinary Deflect must use the original protected target ballot");
            };
            let chosen = fallback.unwrap_or(poro);
            assert_eq!(target_costs(&duel), [(chosen, u16::from(has_fee))]);
            assert!(duel.turn.priority().chain().is_empty());
            assert_eq!(duel.world().members(rune_deck).unwrap(), deck_before);
            let answer = || SpellTargetResponse {
                request,
                options: &[0],
            };
            assert!(duel.submit_spell_target(B, answer()).is_err());
            if quote_changes {
                duel.entry.world.set_controller(poro.entity, A).unwrap();
                assert!(duel.submit_spell_target(A, answer()).is_err());
                assert!(duel.turn.priority().chain().is_empty());
                assert_eq!(duel.world().locate(spell.entity).unwrap().zone, hand);
                assert_eq!(duel.world().members(rune_deck).unwrap(), deck_before);
                continue;
            }

            let item = duel.submit_spell_target(A, answer()).unwrap();
            let Item::Spell(cast) = &duel.turn.priority().chain()[0].payload else {
                unreachable!()
            };
            let receipt = &cast.paid.receipt;
            assert_eq!(
                receipt.component_count(ORDERED_DEFLECT_COMPONENT),
                usize::from(has_fee)
            );
            assert_eq!(
                receipt.spent_amount(A, duel.rules.runes.power(RuneDomain::Mind)),
                u32::from(has_fee)
            );
            if let Some(fee) = fee {
                let mut expected = deck_before;
                expected.push(fee.entity);
                assert_eq!(duel.world().members(rune_deck).unwrap(), expected);
            }
            assert_eq!(resolve_paid(&mut duel, A, item), Window::Main(A));
            let result = if card == GUST {
                SeatZone::Hand
            } else {
                SeatZone::Trash
            };
            assert_eq!(
                duel.world().locate(chosen.entity).unwrap().zone,
                zones.owned(B, result).unwrap()
            );
            if has_fallback {
                assert_eq!(duel.world().locate(poro.entity).unwrap().zone, field);
            }
        }
    }
}

#[test]
#[ignore = "requires signed V136 Hidden Blade, Retreat and Flash at TCG_RIFTBOUND_V136_PACK"]
fn v136_ordinary_deflect_is_not_refunded_when_target_retreated_and_flash_can_choose_zero() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(&pack, DECK);
    let zones = duel.zones();
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
    let fee_zone = zones.owned(A, SeatZone::Runes).unwrap();
    let rune_deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    let b_deck = zones.owned(B, SeatZone::Deck).unwrap();
    let blade = place(&mut duel, BLADE, A, a_hand);
    let poro = place(&mut duel, "riftbound:pouty-poro", B, zones.fields[0]);
    let retreat = place(&mut duel, "riftbound:retreat", B, b_hand);
    set_printed_funds(&mut duel, BLADE);
    let fee = place(&mut duel, "riftbound:mind-rune", A, fee_zone);
    duel.resources.set(B, duel.rules.runes.energy(), 1).unwrap();

    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, blade) else {
        panic!("Hidden Blade declares against Pouty Poro");
    };
    let lower = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let upper = duel
        .cast(SpellChoice {
            actor: B,
            source: retreat,
            targets: &[vec![poro]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(resolve_paid(&mut duel, B, upper), Window::SpellPriority(A));
    let b_deck_before = duel.world().members(b_deck).unwrap().to_vec();
    assert_eq!(resolve_paid(&mut duel, A, lower), Window::Main(A));
    assert_eq!(duel.world().locate(poro.entity).unwrap().zone, b_hand);
    assert!(duel.world().resolve_entity(poro).is_none());
    assert_eq!(duel.world().members(b_deck).unwrap(), b_deck_before);
    assert_eq!(duel.world().locate(fee.entity).unwrap().zone, rune_deck);

    let flash = place(&mut duel, "riftbound:flash", A, a_hand);
    duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, flash) else {
        panic!("Flash may announce its empty optional group");
    };
    assert_eq!(
        duel.observe(A).unwrap().choice_schema(),
        Some(ChoiceSchema::Set { min: 0, max: 0 })
    );
    assert!(target_costs(&duel).is_empty());
    let item = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[],
            },
        )
        .unwrap();
    assert_eq!(resolve_paid(&mut duel, A, item), Window::Main(A));
}
