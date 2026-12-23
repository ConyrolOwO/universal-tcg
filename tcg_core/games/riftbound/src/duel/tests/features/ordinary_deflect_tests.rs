use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    spells::{ORDERED_DEFLECT_COMPONENT, SpellRepeatResponse, SpellTargetResponse},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const BLADE: &str = "riftbound:hidden-blade";
const GUST: &str = "riftbound:gust";
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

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
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_master_yi_deflect_uses_live_controller_experience() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for experience in [5, 6] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let source = place(&mut duel, BLADE, A, zones.owned(A, SeatZone::Hand).unwrap());
        let target = place(
            &mut duel,
            "riftbound:master-yi-tempered",
            B,
            zones.fields[0],
        );
        set_printed_funds(&mut duel, BLADE);
        let resource = tcg_core::play::ResourceId(
            pack_symbol(pack.body, "resource", "experience")
                .unwrap()
                .try_into()
                .unwrap(),
        );
        duel.resources.set(B, resource, experience).unwrap();
        let power = duel.rules.runes.power(RuneDomain::Mind);
        duel.resources.set(A, power, 1).unwrap();
        let charge = u16::from(experience == 6);
        let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, source)
        else {
            panic!("expected Hidden Blade's target ballot");
        };
        assert_eq!(target_costs(&duel), [(target, charge)]);
        duel.submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
        assert_eq!(duel.resources.amount(A, power), Some(1 - u32::from(charge)));
    }
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_singularity_joint_deflect_rejects_an_unaffordable_subset_atomically() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for order in [1, 2] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let source = place(
            &mut duel,
            "riftbound:singularity",
            A,
            zones.owned(A, SeatZone::Hand).unwrap(),
        );
        let poro = place(&mut duel, "riftbound:pouty-poro", B, zones.fields[0]);
        let reserve = place(
            &mut duel,
            "riftbound:pouty-poro",
            B,
            zones.owned(B, SeatZone::Base).unwrap(),
        );
        set_printed_funds(&mut duel, GUST);
        let energy = duel.rules.runes.energy();
        let mind = duel.rules.runes.power(RuneDomain::Mind);
        let spare = duel.rules.runes.power(RuneDomain::Order);
        duel.resources.set(A, energy, 6).unwrap();
        duel.resources.set(A, mind, 2).unwrap();
        duel.resources.set(A, spare, order).unwrap();
        let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, source)
        else {
            panic!("expected Singularity's target ballot");
        };
        assert_eq!(target_costs(&duel), [(reserve, 1), (poro, 1)]);
        assert_eq!(
            duel.observe(A).unwrap().spell_target_deflect_cap(),
            (order == 1).then_some(1)
        );
        let both = SpellTargetResponse {
            request,
            options: &[0, 1],
        };
        let selection = if order == 1 {
            assert!(duel.submit_spell_target(A, both).is_err());
            assert!(duel.turn.priority().chain().is_empty());
            assert_eq!(duel.resources.amount(A, spare), Some(1));
            assert_eq!(
                duel.observe(A).unwrap().spell_target_request(),
                Some(request)
            );
            SpellTargetResponse {
                request,
                options: &[1],
            }
        } else {
            both
        };
        let id = duel.submit_spell_target(A, selection).unwrap();
        assert_eq!(duel.resources.amount(A, spare), Some(0));
        assert_eq!(resolve_paid(&mut duel, A, id), Window::Main(A));
        let trash = zones.owned(B, SeatZone::Trash).unwrap();
        assert_eq!(duel.world().locate(poro.entity).unwrap().zone, trash);
        let expected = if order == 1 {
            zones.owned(B, SeatZone::Base).unwrap()
        } else {
            trash
        };
        assert_eq!(duel.world().locate(reserve.entity).unwrap().zone, expected);
    }
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_repeat_reserves_printed_power_and_taxes_each_execution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (card, cast_energy, cast_mind) in [
        ("riftbound:bellows-breath", 2, 2),
        ("riftbound:feral-strength", 4, 0),
    ] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let source = place(&mut duel, card, A, zones.owned(A, SeatZone::Hand).unwrap());
        let first = place(&mut duel, "riftbound:pouty-poro", B, zones.fields[0]);
        let second = place(&mut duel, "riftbound:pouty-poro", B, zones.fields[0]);
        set_printed_funds(&mut duel, GUST);
        let energy = duel.rules.runes.energy();
        let mind = duel.rules.runes.power(RuneDomain::Mind);
        let order = duel.rules.runes.power(RuneDomain::Order);
        duel.resources.set(A, energy, cast_energy).unwrap();
        duel.resources.set(A, mind, cast_mind).unwrap();
        duel.resources.set(A, order, 2).unwrap();
        let PrioritySubmission::SpellRepeat(request) = choose_visible_spell(&mut duel, A, source)
        else {
            panic!("expected an affordable Repeat");
        };
        let PrioritySubmission::SpellTarget(request) = duel
            .submit_spell_repeat(A, SpellRepeatResponse { request, option: 0 })
            .unwrap()
        else {
            panic!("expected first Repeat target group");
        };
        assert_eq!(target_costs(&duel), [(first, 1), (second, 1)]);
        let SpellRepeatSubmission::Target(request) = duel
            .submit_spell_repeat_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[0],
                },
            )
            .unwrap()
        else {
            panic!("expected second Repeat target group");
        };
        assert_eq!(
            duel.observe(A).unwrap().spell_target_deflect_cap(),
            (cast_mind == 2).then_some(1)
        );
        assert_eq!(duel.observe(B).unwrap().spell_target_deflect_cap(), None);
        assert!(
            duel.submit_spell_repeat_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[0, 1]
                }
            )
            .is_err()
        );
        assert!(duel.turn.priority().chain().is_empty());
        assert_eq!(duel.resources.amount(A, order), Some(2));
        let SpellRepeatSubmission::Spell(id) = duel
            .submit_spell_repeat_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[0],
                },
            )
            .unwrap()
        else {
            panic!("expected one committed Chain item");
        };
        let Item::Spell(spell) = &duel.turn.priority().chain()[0].payload else {
            panic!("expected a committed spell");
        };
        assert_eq!(spell.execution_count(), 2);
        assert_eq!(spell.paid.receipt.spent_amount(A, order), 2);
        assert_eq!(
            spell
                .paid
                .receipt
                .component_count(ORDERED_DEFLECT_COMPONENT),
            1
        );
        assert_eq!(duel.resources.amount(A, mind), Some(0));
        submit_pass(&mut duel, A);
        submit_pass(&mut duel, B);
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::Effect(Progress::Running)
        );
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    }
}

#[test]
#[ignore = "requires the signed V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_flash_splits_either_bellows_execution_into_maximal_original_groups() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for repair_first in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
        let field = zones.fields[0];
        let source = place(&mut duel, "riftbound:bellows-breath", A, hand);
        let flash = place(&mut duel, "riftbound:flash", B, b_hand);
        let stayed = place(&mut duel, "riftbound:veteran-poro", B, field);
        let moved_twice = place(&mut duel, "riftbound:veteran-poro", B, field);
        let moved_once = place(&mut duel, "riftbound:laurent-bladekeeper", B, field);
        let energy = duel.rules.runes.energy();
        let mind = duel.rules.runes.power(RuneDomain::Mind);
        let chaos = duel.rules.runes.power(RuneDomain::Chaos);
        duel.resources.set(A, energy, 2).unwrap();
        duel.resources.set(A, mind, 2).unwrap();
        duel.resources.set(B, energy, 2).unwrap();
        duel.resources.set(B, chaos, 2).unwrap();
        let PrioritySubmission::SpellRepeat(request) = choose_visible_spell(&mut duel, A, source)
        else {
            panic!("Bellows has a paid Repeat");
        };
        let PrioritySubmission::SpellTarget(first) = duel
            .submit_spell_repeat(A, SpellRepeatResponse { request, option: 0 })
            .unwrap()
        else {
            panic!("expected the original target set");
        };
        let split = &[0u16, 1, 2][..];
        let singleton = &[1u16][..];
        let (first_set, second_set) = if repair_first {
            (split, singleton)
        } else {
            (singleton, split)
        };
        let SpellRepeatSubmission::Target(second) = duel
            .submit_spell_repeat_target(
                A,
                SpellTargetResponse {
                    request: first,
                    options: first_set,
                },
            )
            .unwrap()
        else {
            panic!("expected the later target set");
        };
        let SpellRepeatSubmission::Spell(id) = duel
            .submit_spell_repeat_target(
                A,
                SpellTargetResponse {
                    request: second,
                    options: second_set,
                },
            )
            .unwrap()
        else {
            panic!("expected one Bellows chain item");
        };
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        let flash_id = duel
            .cast(SpellChoice {
                actor: B,
                source: flash,
                targets: &[vec![moved_once, moved_twice]],
                chain_target: None,
            })
            .unwrap();
        assert_eq!(
            resolve_paid(&mut duel, B, flash_id),
            Window::SpellPriority(A)
        );
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
        let mut progress = duel
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        if !repair_first {
            assert_eq!(progress, ChainProgress::Effect(Progress::Running));
            progress = duel.advance_effect(32).unwrap();
        }
        let ChainProgress::RepairTargets {
            request, actor: A, ..
        } = progress
        else {
            panic!("the split execution must ask its caster to keep a maximal same-zone set");
        };
        assert_eq!(
            duel.observe(A).unwrap().spell_same_zone_repair_request(),
            Some(request)
        );
        assert_eq!(
            duel.observe(B).unwrap().spell_same_zone_repair_request(),
            None
        );
        let candidates: Vec<_> = target_costs(&duel)
            .into_iter()
            .map(|(target, _)| target)
            .collect();
        assert_eq!(candidates, [stayed, moved_twice, moved_once]);
        assert!(
            duel.submit_spell_target_repair(
                A,
                SpellTargetResponse {
                    request,
                    options: &[1]
                }
            )
            .is_err()
        );
        assert_eq!(duel.advance_effect(32).unwrap(), progress);
        assert_eq!(
            duel.submit_spell_target_repair(
                A,
                SpellTargetResponse {
                    request,
                    options: &[1, 2]
                }
            )
            .unwrap(),
            ChainProgress::Effect(Progress::Running)
        );
        if repair_first {
            assert_eq!(
                duel.advance_effect(32).unwrap(),
                ChainProgress::Effect(Progress::Running)
            );
        }
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
        assert_eq!(duel.counter(stayed, damage), Some(0));
        assert_eq!(duel.counter(moved_once, damage), Some(1));
        assert_eq!(duel.counter(moved_twice, damage), Some(2));
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        assert_eq!(
            duel.world().locate(moved_twice.entity).unwrap().zone,
            zones.owned(B, SeatZone::Trash).unwrap()
        );
    }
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
