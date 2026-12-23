use crate::{
    resources::RuneDomain,
    spells::{ORDERED_DEFLECT_COMPONENT, SpellTargetBudget, SpellTargetResponse},
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

fn setup<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let mut duel = setup_duel(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
    let rune_deck = duel.zones().owned(A, SeatZone::RuneDeck).unwrap();
    for rune in duel.world().members(runes).unwrap().to_vec() {
        let slot = duel.world().members(rune_deck).unwrap().len() as u16;
        duel.entry
            .world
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
    let energy = duel.rules.runes.energy();
    let chaos = duel.rules.runes.power(RuneDomain::Chaos);
    duel.resources.set(A, energy, 1).unwrap();
    duel.resources.set(A, chaos, 1).unwrap();
    duel
}

fn open_decree(duel: &mut Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> NonZeroU32 {
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("expected Main priority");
    };
    let i =
        duel.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == PriorityActionKind::PlaySpell as u16
                    && action.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(source)
            })
            .expect("the signed optional group must remain executable");
    let PrioritySubmission::SpellTarget(request) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: u16::try_from(i).unwrap(),
            },
            routes,
        )
        .unwrap()
    else {
        panic!("Decree opens its signed declaration");
    };
    assert!(duel.observe(B).unwrap().candidates().is_none());
    request
}

fn grouped_choices(duel: &Duel<'_, Xoshiro256PlusPlus>) -> Vec<(EntityRef, u16, u16)> {
    duel.observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|option| {
            (
                duel.entry.observers[0]
                    .resolve_handle(duel.world(), option.subject.unwrap())
                    .unwrap(),
                option.aux,
                option.cost_ref,
            )
        })
        .collect()
}

fn resolve_ready(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
}

fn resolve_response(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    source: EntityRef,
    targets: Vec<EntityRef>,
) {
    let id = duel
        .cast(SpellChoice {
            actor: B,
            source,
            targets: &[targets],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(duel, B), Window::SpellPriority(A));
    assert_eq!(submit_pass(duel, A), Window::ReadyToResolve(id));
    resolve_ready(duel, id);
    assert_eq!(duel.turn.priority().window(), Window::SpellPriority(A));
}

fn add_might(duel: &mut Duel<'_, Xoshiro256PlusPlus>, unit: EntityRef, amount: i32) {
    let stat = pack_symbol(duel.pack, "stat", "might").unwrap();
    let layer = pack_symbol(duel.pack, "layer", "add_might").unwrap();
    duel.add_board_modifiers(
        &[unit],
        layer,
        tcg_ir::vm::VmModifier::AddStat { stat, amount },
        tcg_ir::vm::Duration::UntilEndOfTurn,
    )
    .unwrap();
}

#[test]
#[ignore = "requires the actual signed V136 at TCG_RIFTBOUND_DECREE_PACK"]
fn v136_decree_of_discord_combines_deflect_after_printed_cost_and_keeps_optional_empty_group() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_DECREE_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup(&pack);
    let hand = game.zones().owned(A, SeatZone::Hand).unwrap();
    let source = place(&mut game, "riftbound:decree-of-discord", A, hand);
    let [left, right] = game.zones().fields;
    let first = place(&mut game, "riftbound:solari-sunhawk", B, left);
    let second = place(&mut game, "riftbound:solari-sunhawk", B, right);
    let empowered = pack_symbol(pack.body, "counter", "empowered").unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    for (card, effective_might) in [(first, 3), (second, 2)] {
        game.set_board_counter(B, card, empowered, 1).unwrap();
        let printed = game.derived_stat(card, might).unwrap();
        add_might(&mut game, card, effective_might - printed);
    }

    let mut empty = game.clone();
    let request = open_decree(&mut empty, source);
    assert_eq!(
        empty.observe(A).unwrap().choice_schema(),
        Some(ChoiceSchema::Set { min: 0, max: 0 })
    );
    assert_eq!(
        empty.observe(A).unwrap().spell_target_budget(),
        Some(SpellTargetBudget {
            max_total_stat: 5,
            max_total_deflect: None,
        })
    );
    let id = empty
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut empty, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut empty, B), Window::ReadyToResolve(id));
    resolve_ready(&mut empty, id);
    assert_eq!(empty.world().locate(first.entity).unwrap().zone, left);
    assert_eq!(empty.world().locate(second.entity).unwrap().zone, right);

    let body = game.rules.runes.power(RuneDomain::Body);
    let mind = game.rules.runes.power(RuneDomain::Mind);
    let order = game.rules.runes.power(RuneDomain::Order);
    let chaos = game.rules.runes.power(RuneDomain::Chaos);
    let mut capped = game.clone();
    capped.resources.set(A, body, 2).unwrap();
    let request = open_decree(&mut capped, source);
    assert_eq!(
        capped.observe(A).unwrap().spell_target_budget(),
        Some(SpellTargetBudget {
            max_total_stat: 5,
            max_total_deflect: Some(2),
        })
    );
    assert_eq!(grouped_choices(&capped), [(first, 3, 2), (second, 2, 2)]);
    assert!(
        capped
            .submit_spell_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[0, 1]
                }
            )
            .is_err()
    );
    assert!(
        capped
            .cast(SpellChoice {
                actor: A,
                source,
                targets: &[vec![first, second]],
                chain_target: None
            })
            .is_err()
    );
    assert!(capped.turn.priority().chain().is_empty());
    assert_eq!(capped.resources.amount(A, body), Some(2));
    assert_eq!(capped.resources.amount(A, chaos), Some(1));
    capped
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(capped.resources.amount(A, body), Some(0));

    let mut physical = game.clone();
    physical.resources.set(A, body, 1).unwrap();
    let runes = physical.zones().owned(A, SeatZone::Runes).unwrap();
    let rune_deck = physical.zones().owned(A, SeatZone::RuneDeck).unwrap();
    let ready_chaos = place(&mut physical, "riftbound:chaos-rune", A, runes);
    let exhausted_mind = place(&mut physical, "riftbound:mind-rune", A, runes);
    let exhausted_order = place(&mut physical, "riftbound:order-rune", A, runes);
    let ready_calm = place(&mut physical, "riftbound:calm-rune", A, runes);
    for rune in [exhausted_mind, exhausted_order] {
        physical
            .entry
            .world
            .set_orientation(rune.entity, crate::turn::EXHAUSTED)
            .unwrap();
    }
    let request = open_decree(&mut physical, source);
    physical
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[1, 0],
            },
        )
        .unwrap();
    assert!(physical.world().members(rune_deck).unwrap().ends_with(&[
        exhausted_mind.entity,
        exhausted_order.entity,
        ready_chaos.entity,
    ]));
    assert_eq!(
        physical.world().members(runes).unwrap(),
        &[ready_calm.entity]
    );

    game.resources.set(A, body, 1).unwrap();
    game.resources.set(A, mind, 1).unwrap();
    game.resources.set(A, order, 3).unwrap();
    let request = open_decree(&mut game, source);
    assert_eq!(
        game.observe(A).unwrap().spell_target_budget(),
        Some(SpellTargetBudget {
            max_total_stat: 5,
            max_total_deflect: None,
        })
    );
    let id = game
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[1, 0],
            },
        )
        .unwrap();
    let Item::Spell(paid) = &game.turn.priority().chain()[0].payload else {
        panic!("paid spell")
    };
    assert_eq!(paid.paid.targets[0].objects, [first, second]);
    assert_eq!(
        paid.paid.receipt.component_count(ORDERED_DEFLECT_COMPONENT),
        1
    );
    assert_eq!(paid.paid.receipt.spent_amount(A, chaos), 1);
    assert_eq!(paid.paid.receipt.spent_amount(A, body), 1);
    assert_eq!(paid.paid.receipt.spent_amount(A, mind), 1);
    assert_eq!(paid.paid.receipt.spent_amount(A, order), 2);
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
    resolve_ready(&mut game, id);
    let hand = game.zones().owned(B, SeatZone::Hand).unwrap();
    assert!(
        game.world()
            .members(hand)
            .unwrap()
            .ends_with(&[first.entity, second.entity])
    );
}

#[test]
#[ignore = "requires the actual signed V136 at TCG_RIFTBOUND_DECREE_PACK"]
fn v136_decree_of_discord_repairs_only_announced_surviving_objects_at_resolution() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_DECREE_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup(&pack);
    let hand = game.zones().owned(A, SeatZone::Hand).unwrap();
    let source = place(&mut game, "riftbound:decree-of-discord", A, hand);
    let [left, right] = game.zones().fields;
    let defender = place(&mut game, "riftbound:soaring-scout", B, left);
    let borrowed = place(&mut game, "riftbound:soaring-scout", A, left);
    game.entry.world.set_controller(borrowed.entity, B).unwrap();
    let third = place(&mut game, "riftbound:soaring-scout", B, right);
    let fourth = place(&mut game, "riftbound:soaring-scout", B, right);
    let unchosen = place(&mut game, "riftbound:soaring-scout", B, right);
    let friendly = place(&mut game, "riftbound:soaring-scout", A, right);
    let request = open_decree(&mut game, source);
    assert!(
        !grouped_choices(&game)
            .iter()
            .any(|(object, _, _)| *object == friendly)
    );
    let id = game
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[3, 0, 2, 1],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));

    // Two signed responses reproduce the oracle's two distinct Might applications.
    // The separate two-target Repeat declaration is outside this Decree witness.
    let b_hand = game.zones().owned(B, SeatZone::Hand).unwrap();
    let first_response = place(&mut game, "riftbound:bonds-of-strength", B, b_hand);
    let second_response = place(&mut game, "riftbound:bonds-of-strength", B, b_hand);
    game.resources.set(B, game.rules.runes.energy(), 8).unwrap();
    resolve_response(&mut game, first_response, vec![borrowed, defender]);
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    resolve_response(&mut game, second_response, vec![borrowed, third]);
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
    let ChainProgress::RepairTargets {
        id: current,
        request,
        actor: A,
    } = game
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the signed over-budget set must pause for a maximal legal subset")
    };
    assert_eq!(current, id);
    assert_eq!(
        game.observe(A).unwrap().spell_target_repair(),
        Some((request, 5))
    );
    assert!(game.observe(B).unwrap().candidates().is_none());
    assert_eq!(
        grouped_choices(&game),
        [
            (defender, 2, 0),
            (borrowed, 3, 0),
            (third, 2, 0),
            (fourth, 1, 0)
        ]
    );
    let resources = game.resources.clone();
    for options in [&[3][..], &[0, 1, 2][..], &[1, 1][..], &[4][..], &[][..]] {
        assert!(
            game.submit_spell_target_repair(A, SpellTargetResponse { request, options })
                .is_err()
        );
    }
    assert!(
        game.submit_spell_target_repair(
            B,
            SpellTargetResponse {
                request,
                options: &[1, 2]
            }
        )
        .is_err()
    );
    assert!(
        game.submit_spell_target_repair(
            A,
            SpellTargetResponse {
                request: NonZeroU32::new(request.get().wrapping_add(1)).unwrap(),
                options: &[1, 2],
            }
        )
        .is_err()
    );

    let mut stale = game.clone();
    let enemy = stale.zones().owned(B, SeatZone::Hand).unwrap();
    let slot = stale.world().members(enemy).unwrap().len() as u16;
    stale
        .entry
        .world
        .move_entity(
            third.entity,
            Location { zone: enemy, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    assert!(
        stale
            .submit_spell_target_repair(
                A,
                SpellTargetResponse {
                    request,
                    options: &[1, 2]
                }
            )
            .is_err()
    );
    assert_eq!(game.resources, resources);
    assert_eq!(
        game.advance_effect(1).unwrap(),
        ChainProgress::RepairTargets {
            id,
            request,
            actor: A
        }
    );

    let mut branch = game.clone();
    for (duel, options, expected) in [
        (&mut game, [2, 1], [borrowed, third]),
        (&mut branch, [0, 1], [defender, borrowed]),
    ] {
        assert_eq!(
            duel.submit_spell_target_repair(
                A,
                SpellTargetResponse {
                    request,
                    options: &options
                }
            )
            .unwrap(),
            ChainProgress::Effect(Progress::Running)
        );
        assert!(
            duel.submit_spell_target_repair(
                A,
                SpellTargetResponse {
                    request,
                    options: &options
                }
            )
            .is_err()
        );
        assert_eq!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        let a_hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let b_hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
        assert_eq!(duel.world().locate(borrowed.entity).unwrap().zone, a_hand);
        let other = expected
            .into_iter()
            .find(|&target| target != borrowed)
            .unwrap();
        assert_eq!(duel.world().locate(other.entity).unwrap().zone, b_hand);
        assert_eq!(duel.world().locate(fourth.entity).unwrap().zone, right);
        assert_eq!(duel.world().locate(unchosen.entity).unwrap().zone, right);
        assert_eq!(duel.resources, resources);
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    }
    assert_eq!(game.world().locate(defender.entity).unwrap().zone, left);
    assert_eq!(branch.world().locate(third.entity).unwrap().zone, right);
}

#[test]
#[ignore = "requires the actual signed V136 at TCG_RIFTBOUND_DECREE_PACK"]
fn v136_decree_of_discord_preserves_board_moves_but_excludes_departed_targets() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_DECREE_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut game = setup(&pack);
    let a_hand = game.zones().owned(A, SeatZone::Hand).unwrap();
    let b_hand = game.zones().owned(B, SeatZone::Hand).unwrap();
    let b_base = game.zones().owned(B, SeatZone::Base).unwrap();
    let [left, right] = game.zones().fields;
    let decree = place(&mut game, "riftbound:decree-of-discord", A, a_hand);
    let moved = place(&mut game, "riftbound:soaring-scout", B, left);
    let departed = place(&mut game, "riftbound:soaring-scout", B, right);
    let unchosen = place(&mut game, "riftbound:soaring-scout", B, right);
    let flash = place(&mut game, "riftbound:flash", B, b_hand);
    let gust = place(&mut game, "riftbound:gust", B, b_hand);
    game.resources.set(B, game.rules.runes.energy(), 3).unwrap();
    let request = open_decree(&mut game, decree);
    let id = game
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0, 1],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    resolve_response(&mut game, flash, vec![moved]);
    assert_eq!(game.world().locate(moved.entity).unwrap().zone, b_base);
    assert!(game.world().resolve_entity(moved).is_some());

    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    resolve_response(&mut game, gust, vec![departed]);
    assert_eq!(game.world().locate(departed.entity).unwrap().zone, b_hand);
    assert!(game.world().resolve_entity(departed).is_none());
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
    resolve_ready(&mut game, id);
    assert_eq!(game.world().locate(moved.entity).unwrap().zone, b_hand);
    assert_eq!(game.world().locate(departed.entity).unwrap().zone, b_hand);
    assert_eq!(game.world().locate(unchosen.entity).unwrap().zone, right);
    assert!(game.observe(A).unwrap().spell_target_repair().is_none());
}
