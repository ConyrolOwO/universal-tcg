use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    spells::{SPELL_MODE_FEE_ACTION, SpellModalResponse, SpellModalStage},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_CURTAIN_CALL_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn funded<'p>(
    pack: &PackView<'p>,
    energy: u32,
    fee_power: u32,
) -> (Duel<'p, Xoshiro256PlusPlus>, EntityRef) {
    let mut duel = setup_duel(pack, DECK);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let rune_deck = duel.zones().owned(A, SeatZone::RuneDeck).unwrap();
    let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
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
    let energy_resource = duel.rules.runes.energy();

    let order = duel.rules.runes.power(RuneDomain::Order);
    duel.resources.set(A, energy_resource, energy).unwrap();

    duel.resources.set(A, order, fee_power).unwrap();
    let spell = place(&mut duel, "riftbound:curtain-call", A, hand);
    (duel, spell)
}

fn modal_for(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    stage: SpellModalStage,
) -> NonZeroU32 {
    let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::SpellModal {
        request,
        actor,
        stage: shown,
    } = duel.open_priority(route, &[]).unwrap()
    else {
        panic!("expected a protected modal declaration");
    };
    assert_eq!((actor, shown), (viewer, stage));
    let own = duel.observe(viewer).unwrap();
    assert_eq!(
        own.spell_modal().map(|(id, stage, _)| (id, stage)),
        Some((request, stage))
    );
    let other = duel
        .observe(SeatId::new(1 - viewer.index()).unwrap())
        .unwrap();
    assert!(other.spell_modal().is_none());
    assert!(other.candidates().is_none());
    request
}

fn pick_mode(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    name: &str,
) -> PrioritySubmission {
    let request = modal_for(duel, viewer, SpellModalStage::Mode);
    let view = duel.observe(viewer).unwrap();
    let (_, _, labels) = view.spell_modal().unwrap();
    let option = labels.iter().position(|label| label == name).unwrap() as u16;
    duel.submit_spell_modal(
        viewer,
        SpellModalResponse {
            request,
            options: &[option],
        },
    )
    .unwrap()
}

fn pick_target(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    viewer: SeatId,
    target: EntityRef,
) -> PrioritySubmission {
    let request = modal_for(duel, viewer, SpellModalStage::Target);
    let index = duel
        .observe(viewer)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            duel.entry.observers[usize::from(viewer.index())]
                .resolve_handle(duel.world(), action.subject.unwrap())
                == Some(target)
        })
        .unwrap() as u16;
    duel.submit_spell_modal(
        viewer,
        SpellModalResponse {
            request,
            options: &[index],
        },
    )
    .unwrap()
}

fn begin_resolution(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

#[test]
#[ignore = "requires the real frozen V136 Curtain Call at TCG_RIFTBOUND_CURTAIN_CALL_PACK"]
fn v136_curtain_call_chooses_and_pays_independent_modes_in_their_locked_order() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, spell) = funded(&pack, 6, 2);
    let enemy_base = duel.zones().owned(B, SeatZone::Base).unwrap();
    let enemy_trash = duel.zones().owned(B, SeatZone::Trash).unwrap();
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
    let field = duel.zones().fields[0];
    let base_unit = place(&mut duel, "riftbound:veteran-poro", B, enemy_base);
    let field_unit = place(&mut duel, "riftbound:harnessed-dragon", B, field);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let deck_top = duel.world().members(deck).unwrap()[0];

    let PrioritySubmission::SpellModal(initial) = choose_visible_spell(&mut duel, A, spell) else {
        panic!("normal Main casting should begin the modal declaration");
    };
    let request = modal_for(&mut duel, A, SpellModalStage::Fees);
    assert_eq!(request, initial);
    let fees = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|row| (row.kind, row.flags, row.cost_ref))
        .collect::<Vec<_>>();
    assert_eq!(
        fees,
        [
            (SPELL_MODE_FEE_ACTION, 1, 0),
            (SPELL_MODE_FEE_ACTION, 0, 1),
            (SPELL_MODE_FEE_ACTION, 1, 1)
        ]
    );
    assert!(duel.pass(A).is_err());
    assert!(duel.project(None).is_err());
    assert!(
        duel.submit_spell_modal(
            B,
            SpellModalResponse {
                request,
                options: &[0]
            }
        )
        .is_err()
    );
    assert!(
        duel.submit_spell_modal(
            A,
            SpellModalResponse {
                request,
                options: &[0, 0]
            }
        )
        .is_err()
    );
    let PrioritySubmission::SpellModal(next) = duel
        .submit_spell_modal(
            A,
            SpellModalResponse {
                request,
                options: &[2, 0, 1],
            },
        )
        .unwrap()
    else {
        panic!("three independent fees entitle the caster to four distinct modes");
    };
    assert_ne!(request, next);
    assert!(
        duel.submit_spell_modal(
            A,
            SpellModalResponse {
                request,
                options: &[0]
            }
        )
        .is_err()
    );
    assert!(duel.turn.priority().chain().is_empty());
    assert_eq!(duel.resources.amount(A, duel.rules.runes.energy()), Some(6));
    assert!(matches!(
        pick_mode(&mut duel, A, "base_damage"),
        PrioritySubmission::SpellModal(_)
    ));
    assert!(matches!(
        pick_target(&mut duel, A, base_unit),
        PrioritySubmission::SpellModal(_)
    ));
    let mut cloned = duel.clone();
    for duel in [&mut duel, &mut cloned] {
        let view = duel.observe(A).unwrap();
        assert!(
            !view
                .spell_modal()
                .unwrap()
                .2
                .iter()
                .any(|name| name == "base_damage")
        );
        assert!(matches!(
            pick_mode(duel, A, "draw"),
            PrioritySubmission::SpellModal(_)
        ));
        assert!(matches!(
            pick_mode(duel, A, "battlefield_damage"),
            PrioritySubmission::SpellModal(_)
        ));
        assert!(matches!(
            pick_target(duel, A, field_unit),
            PrioritySubmission::SpellModal(_)
        ));
        assert!(matches!(
            pick_mode(duel, A, "battlefield_weaken"),
            PrioritySubmission::SpellModal(_)
        ));
        let PrioritySubmission::Spell(id) = pick_target(duel, A, field_unit) else {
            panic!("the fourth complete mode must announce a single Chain item");
        };
        let [entry] = duel.turn.priority().chain() else {
            panic!("expected exactly one Chain item");
        };
        let Item::Spell(cast) = &entry.payload else {
            panic!("expected the physical spell");
        };
        assert_eq!(cast.paid.source.entity, spell.entity);
        assert_eq!(cast.paid.modes, [2, 0, 1, 3]);
        assert_eq!(cast.execution_count(), 4);
        let spec = tcg_ir::play_spec::read_play_spec(pack.body, cast.definition)
            .unwrap()
            .unwrap();
        for fee in spec.repeat_costs {
            assert_eq!(cast.paid.receipt.component_count(fee.id.index), 1);
        }
        assert_eq!(
            cast.paid.receipt.spent_amount(A, duel.rules.runes.energy()),
            6
        );

        begin_resolution(duel, id);
        let running = ChainProgress::Effect(Progress::Running);
        assert_eq!(duel.advance_effect(32).unwrap(), running);
        let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
        assert_eq!(duel.counter(base_unit, damage), Some(3));
        assert_eq!(
            duel.world().locate(base_unit.entity).unwrap().zone,
            enemy_base
        );
        assert!(!duel.world().members(hand).unwrap().contains(&deck_top));
        assert_eq!(duel.advance_effect(32).unwrap(), running);
        assert!(duel.world().members(hand).unwrap().contains(&deck_top));
        assert_eq!(duel.advance_effect(32).unwrap(), running);
        assert_eq!(duel.world().locate(field_unit.entity).unwrap().zone, field);
        assert_eq!(duel.counter(field_unit, damage), Some(2));
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        assert_eq!(
            duel.world().locate(base_unit.entity).unwrap().zone,
            enemy_trash
        );
        assert_eq!(
            duel.world().locate(field_unit.entity).unwrap().zone,
            enemy_trash
        );
    }
}

#[test]
#[ignore = "requires the real frozen V136 Curtain Call at TCG_RIFTBOUND_CURTAIN_CALL_PACK"]
fn v136_curtain_call_declines_repeats_and_rejects_unavailable_or_jointly_unaffordable_modes() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (energy, fee_power, invalid, field_is_empty) in [
        (4, 0, vec![0], true),
        (6, 2, vec![0], true),
        (5, 1, vec![0, 1, 2], false),
    ] {
        let (mut duel, spell) = funded(&pack, energy, fee_power);
        if !field_is_empty {
            let base = duel.zones().owned(B, SeatZone::Base).unwrap();
            let field = duel.zones().fields[0];
            place(&mut duel, "riftbound:veteran-poro", B, base);
            place(&mut duel, "riftbound:navori-scout", B, field);
        }
        assert!(matches!(
            choose_visible_spell(&mut duel, A, spell),
            PrioritySubmission::SpellModal(_)
        ));
        let request = modal_for(&mut duel, A, SpellModalStage::Fees);
        assert!(
            duel.submit_spell_modal(
                A,
                SpellModalResponse {
                    request,
                    options: &invalid
                }
            )
            .is_err()
        );
        assert_eq!(modal_for(&mut duel, A, SpellModalStage::Fees), request);
        assert!(duel.turn.priority().chain().is_empty());
        assert_eq!(
            duel.resources.amount(A, duel.rules.runes.energy()),
            Some(energy)
        );
        assert!(matches!(
            duel.submit_spell_modal(
                A,
                SpellModalResponse {
                    request,
                    options: &[]
                }
            )
            .unwrap(),
            PrioritySubmission::SpellModal(_)
        ));
        if field_is_empty {
            assert_eq!(duel.observe(A).unwrap().spell_modal().unwrap().2, ["draw"]);
        }
        let PrioritySubmission::Spell(id) = pick_mode(&mut duel, A, "draw") else {
            panic!("choosing draw must announce the paid spell");
        };
        begin_resolution(&mut duel, id);
        assert_eq!(
            duel.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    }
}

#[test]
#[ignore = "requires the real frozen V136 Curtain Call and Gust at TCG_RIFTBOUND_CURTAIN_CALL_PACK"]
fn v136_curtain_call_skips_only_the_mode_whose_target_left_in_a_response() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, spell) = funded(&pack, 5, 0);
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let b_hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
    let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
    let field = duel.zones().fields[0];
    let target = place(&mut duel, "riftbound:veteran-poro", B, field);
    let gust = place(&mut duel, "riftbound:gust", B, b_hand);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    duel.resources.set(B, duel.rules.runes.energy(), 1).unwrap();
    let top = duel.world().members(deck).unwrap()[0];

    assert!(matches!(
        choose_visible_spell(&mut duel, A, spell),
        PrioritySubmission::SpellModal(_)
    ));
    let request = modal_for(&mut duel, A, SpellModalStage::Fees);
    assert!(matches!(
        duel.submit_spell_modal(
            A,
            SpellModalResponse {
                request,
                options: &[0]
            }
        )
        .unwrap(),
        PrioritySubmission::SpellModal(_)
    ));
    assert!(matches!(
        pick_mode(&mut duel, A, "battlefield_damage"),
        PrioritySubmission::SpellModal(_)
    ));
    assert!(matches!(
        pick_target(&mut duel, A, target),
        PrioritySubmission::SpellModal(_)
    ));
    let PrioritySubmission::Spell(lower) = pick_mode(&mut duel, A, "draw") else {
        panic!("the second mode completes declaration");
    };
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, B, gust) else {
        panic!("Gust may respond with the original battlefield target");
    };
    let upper = duel
        .submit_spell_target(
            B,
            crate::spells::SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    assert_eq!(submit_pass(&mut duel, B), Window::SpellPriority(A));
    assert_eq!(submit_pass(&mut duel, A), Window::ReadyToResolve(upper));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: upper,
            entered: None
        }
    );
    assert_eq!(
        duel.finish_chain_cleanup(upper).unwrap(),
        Window::SpellPriority(A)
    );
    assert_eq!(duel.world().locate(target.entity).unwrap().zone, b_hand);
    assert!(duel.world().resolve_entity(target).is_none());

    begin_resolution(&mut duel, lower);
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: lower,
            entered: None
        }
    );
    assert_eq!(duel.finish_chain_cleanup(lower).unwrap(), Window::Main(A));
    assert!(duel.world().members(hand).unwrap().contains(&top));
    assert_eq!(duel.resources.amount(A, duel.rules.runes.energy()), Some(0));
}

#[test]
#[ignore = "requires frozen V136 Mesmerize at TCG_RIFTBOUND_CURTAIN_CALL_PACK"]
fn v136_modal_mesmerize_reacts_to_a_real_spell_and_distinguishes_control_from_ownership() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, lower_spell) = funded(&pack, 4, 0);
    let zones = duel.zones();
    let base = zones.owned(B, SeatZone::Base).unwrap();
    let hand = zones.owned(B, SeatZone::Hand).unwrap();
    let owner_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let enemy = place(&mut duel, "riftbound:navori-scout", A, zones.fields[0]);
    let borrowed = place(&mut duel, "riftbound:veteran-poro", A, base);
    duel.entry.world.set_controller(borrowed.entity, B).unwrap();
    let spell = place(&mut duel, "riftbound:mesmerize", B, hand);
    duel.resources.set(B, duel.rules.runes.energy(), 1).unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(B, duel.rules.runes.power(domain), 2)
            .unwrap();
    }
    let PrioritySubmission::SpellModal(_) = choose_visible_spell(&mut duel, A, lower_spell) else {
        panic!("the lower spell begins Curtain Call normally");
    };
    let request = modal_for(&mut duel, A, SpellModalStage::Fees);
    duel.submit_spell_modal(
        A,
        SpellModalResponse {
            request,
            options: &[],
        },
    )
    .unwrap();
    let PrioritySubmission::Spell(lower) = pick_mode(&mut duel, A, "draw") else {
        panic!("the lower spell pays and opens the Chain");
    };
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    let PrioritySubmission::SpellModal(request) = choose_visible_spell(&mut duel, B, spell) else {
        panic!("the response should announce its mode before targeting");
    };
    assert_eq!(modal_for(&mut duel, B, SpellModalStage::Mode), request);
    for (name, target) in [("return_unit", borrowed), ("weaken_unit", enemy)] {
        let mut branch = duel.clone();
        assert!(matches!(
            pick_mode(&mut branch, B, name),
            PrioritySubmission::SpellModal(_)
        ));
        let view = branch.observe(B).unwrap();
        let [action] = view.candidates().unwrap() else {
            panic!("control filter must leave one target");
        };
        assert_eq!(
            branch.entry.observers[1].resolve_handle(branch.world(), action.subject.unwrap()),
            Some(target)
        );
        assert_eq!(action.cost_ref, u16::from(target == enemy));
        let PrioritySubmission::Spell(upper) = pick_target(&mut branch, B, target) else {
            panic!("mode with a locked target must pay and enter the Chain");
        };
        assert_eq!(branch.turn.priority().chain()[0].id, lower);
        assert_eq!(submit_pass(&mut branch, B), Window::SpellPriority(A));
        assert_eq!(submit_pass(&mut branch, A), Window::ReadyToResolve(upper));
        branch
            .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            branch.advance_effect(32).unwrap(),
            ChainProgress::CleaningUp {
                id: upper,
                entered: None
            }
        );
        assert_eq!(
            branch.finish_chain_cleanup(upper).unwrap(),
            Window::SpellPriority(A)
        );
        let end_zone = if target == borrowed { owner_hand } else { base };
        assert_eq!(
            branch.world().locate(borrowed.entity).unwrap().zone,
            end_zone
        );
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        assert_eq!(
            branch.derived_stat(enemy, might),
            Some(if target == enemy { 2 } else { 4 })
        );
    }
}

#[test]
#[ignore = "requires frozen V136 Lost to the Sands at TCG_RIFTBOUND_CURTAIN_CALL_PACK"]
fn v136_modal_lost_to_the_sands_offers_unit_and_gear_modes_during_real_showdown() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, _) = funded(&pack, 3, 0);
    let zones = duel.zones();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
    let enemy_trash = zones.owned(B, SeatZone::Trash).unwrap();
    let field = zones.fields[0];
    let runner = place(&mut duel, "riftbound:veteran-poro", A, base);
    let victim = place(&mut duel, "riftbound:harnessed-dragon", B, field);
    let gear = place(&mut duel, "riftbound:b-f-sword", B, enemy_base);
    let source = place(&mut duel, "riftbound:lost-to-the-sands", A, hand);
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 2)
            .unwrap();
    }
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(route, &[]).unwrap()
    else {
        panic!("the active player should be able to contest");
    };
    let index = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|choice| {
            choice.kind == PriorityActionKind::Move as u16 && choice.aux == u16::from(field.0)
        })
        .unwrap() as u16;
    let PrioritySubmission::Move(mut movement) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: index,
            },
            route,
        )
        .unwrap()
    else {
        panic!("declare the projected move");
    };
    let index = movement
        .candidates()
        .iter()
        .position(|choice| choice.unit == runner)
        .unwrap();
    let MoveCommit::Applied(moved) = duel
        .commit_move(&mut movement, &[index as u16], route)
        .unwrap()
    else {
        panic!("the unit must enter the battlefield");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    assert!(matches!(
        choose_visible_spell(&mut duel, A, source),
        PrioritySubmission::SpellModal(_)
    ));
    for (name, target) in [("damage_unit", victim), ("kill_gear", gear)] {
        let mut branch = duel.clone();
        assert!(matches!(
            pick_mode(&mut branch, A, name),
            PrioritySubmission::SpellModal(_)
        ));
        let view = branch.observe(A).unwrap();
        let actions = view.candidates().unwrap();
        assert!(actions.iter().all(|candidate| {
            let chosen = branch.entry.observers[0]
                .resolve_handle(branch.world(), candidate.subject.unwrap());
            chosen != Some(if target == gear { victim } else { gear })
        }));
        let PrioritySubmission::Spell(id) = pick_target(&mut branch, A, target) else {
            panic!("mode with a valid object goes on the Chain");
        };
        begin_resolution(&mut branch, id);
        assert_eq!(
            branch.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(
            branch.finish_chain_cleanup(id).unwrap(),
            Window::ShowdownFocus(B)
        );
        let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
        assert_eq!(
            branch.counter(victim, damage).unwrap_or_default(),
            if target == victim { 4 } else { 0 }
        );
        assert_eq!(
            branch.world().locate(gear.entity).unwrap().zone,
            if target == gear {
                enemy_trash
            } else {
                enemy_base
            }
        );
    }
}
