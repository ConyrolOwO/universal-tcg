use super::*;
use crate::{spells::SpellTargetResponse, triggers::Announcement};
use tcg_pack::game_pack::PackBytes;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_SIDEBOARD_RULES_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn subject(duel: &Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, target: EntityRef) -> u16 {
    let view = duel.observe(actor).unwrap();
    view.candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| view.observer.resolve_handle(duel.world(), handle))
                == Some(target)
        })
        .unwrap()
        .try_into()
        .unwrap()
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) -> Window {
    begin(duel, id);
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap()
}

fn begin(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    while let Window::SpellPriority(actor) = duel.turn().priority().window() {
        duel.pass(actor).unwrap();
    }
    assert_eq!(duel.turn().priority().window(), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FIZZLE).unwrap();
}

fn captured(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) -> ChainId {
    duel.begin_trigger_placement().unwrap();
    let id = duel
        .place_trigger(
            actor,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    duel.finish_trigger_placement().unwrap();
    id
}

fn begin_next_main(duel: &mut Duel<'_, Xoshiro256PlusPlus>) {
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(0, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
}

#[test]
#[ignore = "requires signed V136 Kha'Zix Mutating Horror"]
fn v136_khazix_checks_exactly_one_opposing_unit_when_gaining_a_combat_role() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (defend, alone) in [(false, true), (false, false), (true, true), (true, false)] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let base_a = zones.owned(A, SeatZone::Base).unwrap();
        let base_b = zones.owned(B, SeatZone::Base).unwrap();
        let field = zones.fields[0];
        let kha = place(
            &mut duel,
            "riftbound:kha-zix-mutating-horror",
            A,
            if defend { field } else { base_a },
        );
        let site_controller = if defend { A } else { B };
        duel.fields[0].controller = Some(site_controller);
        duel.sync_site_controllers();
        for _ in 0..if alone { 1 } else { 2 } {
            place(
                &mut duel,
                "riftbound:veteran-poro",
                B,
                if defend { base_b } else { field },
            );
        }
        if defend {
            begin_next_main(&mut duel);
        }
        let actor = if defend { B } else { A };
        let mut movement = duel
            .prepare_move(
                MoveCommand {
                    actor,
                    destination: field,
                },
                routes,
            )
            .unwrap();
        let selection = if defend && !alone {
            &[0, 1][..]
        } else {
            &[0][..]
        };
        let MoveCommit::Applied(moved) =
            duel.commit_move(&mut movement, selection, routes).unwrap()
        else {
            panic!("expected contested move");
        };
        duel.capture_moved(moved).unwrap();
        assert!(duel.open_move_showdown(moved, false).unwrap());
        let might = pack_symbol(duel.pack, "stat", "might").unwrap();
        let xp = tcg_core::play::ResourceId(
            pack_symbol(duel.pack, "resource", "experience").unwrap() as u8,
        );
        assert_eq!(duel.derived_stat(kha, might), Some(4));
        assert_eq!(duel.resources.amount(A, xp), Some(0));
        assert_eq!(duel.pending_triggers().len(), usize::from(alone));
        if alone {
            let id = captured(&mut duel, A);
            assert!(matches!(resolve(&mut duel, id), Window::ShowdownFocus(_)));
            assert_eq!(duel.derived_stat(kha, might), Some(6));
            assert_eq!(duel.resources.amount(A, xp), Some(2));
        }
    }
}

#[test]
#[ignore = "requires signed V136 Deadly Flourish"]
fn v136_deadly_flourish_watches_a_moved_unit_without_following_reentry_or_the_next_turn() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for mode in 0..3 {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let our_hand = zones.owned(A, SeatZone::Hand).unwrap();
        let our_base = zones.owned(A, SeatZone::Base).unwrap();
        let enemy_hand = zones.owned(B, SeatZone::Hand).unwrap();
        let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
        let spell = place(&mut duel, "riftbound:deadly-flourish", A, our_hand);
        let original = place(
            &mut duel,
            "riftbound:tryndamere-barbarian",
            B,
            zones.fields[0],
        );
        duel.resources.set(A, duel.rules.runes.energy(), 4).unwrap();
        let PrioritySubmission::SpellTarget(request) = choose_visible_spell(&mut duel, A, spell)
        else {
            panic!("expected signed target");
        };
        let choice = subject(&duel, A, original);
        let id = duel
            .submit_spell_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[choice],
                },
            )
            .unwrap();
        assert_eq!(resolve(&mut duel, id), Window::Main(A));
        assert_eq!(
            duel.counter(original, duel.rules.combat.damage_counter()),
            Some(3)
        );
        assert_eq!(duel.turn_effects.death_watchers.len(), 1);
        let target = match mode {
            0 => {
                duel.relocate_units(
                    B,
                    [VmMoveRoute {
                        entity: original,
                        destination: enemy_base,
                    }],
                )
                .unwrap();
                assert_eq!(duel.world().bind_entity(original.entity), Some(original));
                original
            }
            1 => {
                duel.return_to_owners(
                    A,
                    &[original],
                    pack_symbol(duel.pack, "zone", "hand").unwrap(),
                )
                .unwrap();
                assert_eq!(
                    duel.world().locate(original.entity).unwrap().zone,
                    enemy_hand
                );
                let slot = duel
                    .world()
                    .members(enemy_base)
                    .unwrap()
                    .len()
                    .try_into()
                    .unwrap();
                duel.entry
                    .world
                    .move_entity(
                        original.entity,
                        Location {
                            zone: enemy_base,
                            slot,
                        },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
                duel.world().bind_entity(original.entity).unwrap()
            }
            _ => {
                begin_next_main(&mut duel);
                original
            }
        };
        let origin = Origin {
            actor: A,
            source: spell,
            chain_item: None,
        };
        assert!(matches!(
            tcg_ir::vm::VmHost::emit(
                &mut duel,
                origin,
                VmIntent::Destroy {
                    cards: vec![target]
                }
            )
            .unwrap(),
            HostStep::Complete(_)
        ));
        assert_eq!(duel.pending_triggers().len(), usize::from(mode == 0));
        if mode != 0 {
            continue;
        }
        let id = captured(&mut duel, A);
        let Window::ReadyToResolve(token_id) = resolve(&mut duel, id) else {
            panic!("expected Gold child after delayed trigger");
        };
        let ChainProgress::CleaningUp {
            entered: Some(token),
            ..
        } = duel.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("expected physical Gold");
        };
        assert_eq!(token.destination, our_base);
        assert_eq!(token.orientation, crate::turn::EXHAUSTED);
        assert_eq!(
            duel.finish_chain_cleanup(token_id).unwrap(),
            Window::Main(A)
        );
    }
}

#[test]
#[ignore = "requires signed V136 Unyielding Spirit and Ki Barrier"]
fn v136_unyielding_spirit_orders_with_finite_prevention_and_expires_before_next_turn() {
    use crate::resources::RuneDomain;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let hand_a = zones.owned(A, SeatZone::Hand).unwrap();
    let hand_b = zones.owned(B, SeatZone::Hand).unwrap();
    let target = place(
        &mut duel,
        "riftbound:tryndamere-barbarian",
        B,
        zones.fields[0],
    );
    let shield = place(&mut duel, "riftbound:ki-barrier", A, hand_a);
    let spirit = place(&mut duel, "riftbound:unyielding-spirit", A, hand_a);
    let energy = duel.rules.runes.energy();
    duel.resources.set(A, energy, 20).unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 4)
            .unwrap();
    }
    for (source, targets) in [(shield, vec![vec![target]]), (spirit, vec![])] {
        let id = duel
            .cast(SpellChoice {
                actor: A,
                source,
                targets: &targets,
                chain_target: None,
            })
            .unwrap();
        assert_eq!(resolve(&mut duel, id), Window::Main(A));
    }
    let remaining = duel.damage_effects.shields[0].remaining;
    let damage = duel.rules.combat.damage_counter();
    for (index, chosen) in [spirit, shield].into_iter().enumerate() {
        let source = place(&mut duel, "riftbound:incinerate", A, hand_a);
        let id = duel
            .cast(SpellChoice {
                actor: A,
                source,
                targets: &[vec![target]],
                chain_target: None,
            })
            .unwrap();
        begin(&mut duel, id);
        assert!(matches!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        let PriorityPrompt::DamagePrevention { request, actor: B } =
            duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("defender chooses between shield and Spirit");
        };
        assert!(
            duel.observe(A)
                .unwrap()
                .damage_prevention_request()
                .is_none()
        );
        let choosing = duel.world().bind_entity(chosen.entity).unwrap();
        let option = subject(&duel, B, choosing);
        assert!(
            duel.submit_damage_prevention(A, PriorityResponse { request, option })
                .is_err()
        );
        let answer = PriorityResponse { request, option };
        let mut branch = duel.clone();
        for game in [&mut duel, &mut branch] {
            let _ = game.submit_damage_prevention(B, answer).unwrap();
            assert_eq!(
                game.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            assert_eq!(game.finish_chain_cleanup(id).unwrap(), Window::Main(A));
            assert_eq!(game.counter(target, damage), Some(0));
            assert_eq!(
                game.damage_effects.shields[0].remaining,
                remaining - if index == 0 { 0 } else { 2 }
            );
        }
    }
    begin_next_main(&mut duel);
    assert!(duel.damage_effects.global.is_empty());
    let source = place(&mut duel, "riftbound:incinerate", B, hand_b);
    let target = place(
        &mut duel,
        "riftbound:tryndamere-barbarian",
        A,
        zones.fields[1],
    );
    duel.resources.set(B, energy, 20).unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(B, duel.rules.runes.power(domain), 4)
            .unwrap();
    }
    let id = duel
        .cast(SpellChoice {
            actor: B,
            source,
            targets: &[vec![target]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(resolve(&mut duel, id), Window::Main(B));
    assert_eq!(duel.counter(target, damage), Some(2));
}

#[test]
#[ignore = "requires signed V136 Akshan Mischievous, Blade of the Exile and Last Rites"]
fn v136_akshan_borrows_with_paid_body_and_weaponmaster_reuses_signed_equip_costs() {
    use crate::{
        deployment::OptionalDeploymentAnswer, resources::RuneDomain,
        triggers::target_ballot::TriggerTargetResponse,
    };
    use tcg_ir::vm::{AttachmentEligibility, Orientation};

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for mode in 0..4 {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let home = zones.owned(A, SeatZone::Base).unwrap();
        let deck = zones.owned(A, SeatZone::Deck).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
        let akshan = place(&mut duel, "riftbound:akshan-mischievous", A, hand);
        let hostile = place(&mut duel, "riftbound:brutalizer", B, enemy_base);
        let previous = place(&mut duel, "riftbound:veteran-poro", A, home);
        let gear = place(
            &mut duel,
            if mode == 3 {
                "riftbound:last-rites"
            } else {
                "riftbound:blade-of-the-exile"
            },
            A,
            home,
        );
        let relation = duel.rules.action_observers.attached.unwrap();
        duel.apply_attachment(A, relation, gear, previous, AttachmentEligibility::Eligible)
            .unwrap();
        let recycles = if mode == 3 {
            Some([
                place(&mut duel, "riftbound:veteran-poro", A, trash),
                place(&mut duel, "riftbound:incinerate", A, trash),
            ])
        } else {
            None
        };
        let body = duel.rules.runes.power(RuneDomain::Body);
        let chaos = duel.rules.runes.power(RuneDomain::Chaos);
        duel.resources.set(A, duel.rules.runes.energy(), 4).unwrap();
        duel.resources
            .set(A, body, if mode == 0 { 2 } else { 0 })
            .unwrap();
        duel.resources.set(A, chaos, u32::from(mode == 3)).unwrap();
        let PrioritySubmission::DeploymentPayment(request) = duel
            .select_deployment(
                DeploymentChoice {
                    actor: A,
                    source: akshan,
                    destination: home,
                    accelerate: false,
                },
                None,
            )
            .unwrap()
        else {
            panic!("expected signed additional Body cost");
        };
        let answer = if mode == 0 {
            OptionalDeploymentAnswer::Pay
        } else {
            OptionalDeploymentAnswer::Skip
        };
        let option = duel
            .deployment_payment()
            .unwrap()
            .1
            .options_for(A)
            .iter()
            .position(|candidate| candidate.answer == answer)
            .unwrap()
            .try_into()
            .unwrap();
        let entry = duel
            .submit_deployment_payment(A, PriorityResponse { request, option })
            .unwrap();
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("expected Akshan's paid deployment");
        };
        let source = entered.object;
        duel.begin_trigger_placement().unwrap();
        if mode == 0 {
            let skip = duel
                .pending_triggers()
                .iter()
                .position(|capture| {
                    duel.rules.triggers.declaration(capture).unwrap().id.value
                        == "rules-weaponmaster"
                })
                .unwrap();
            assert!(
                duel.place_trigger(
                    A,
                    skip,
                    Announcement {
                        accepted: false,
                        targets: TargetBindings::new(),
                        payment: None,
                    }
                )
                .unwrap()
                .is_none()
            );
        }
        assert_eq!(duel.pending_triggers().len(), 1);
        let PriorityPrompt::TriggerTarget(target) =
            duel.open_trigger_targets(A, 0).unwrap().unwrap()
        else {
            panic!("expected native Gear declaration");
        };
        let target = if mode == 0 {
            target
        } else {
            let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) = duel
                .submit_trigger_target(
                    A,
                    TriggerTargetResponse {
                        request: target.request,
                        option: 0,
                    },
                )
                .unwrap()
            else {
                panic!("expected Weaponmaster's target");
            };
            target
        };
        let option = subject(&duel, A, if mode == 0 { hostile } else { gear });
        let TriggerTargetSubmission::Finished {
            chain: Some(id), ..
        } = duel
            .submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: target.request,
                    option,
                },
            )
            .unwrap()
        else {
            panic!("expected announced Gear trigger");
        };
        if mode == 2 {
            duel.set_orientations(A, &[source], Orientation::Ready)
                .unwrap();
        }
        if mode == 0 {
            assert_eq!(duel.controller(hostile), Some(B));
            assert_eq!(resolve(&mut duel, id), Window::Main(A));
            assert_eq!(duel.resources.amount(A, body), Some(0));
            assert_eq!(duel.controller(hostile), Some(A));
            assert_eq!(duel.entity_zone(hostile), Some(home));
            assert_eq!(duel.facts.relation_target(relation, hostile), Some(source));
            let origin = Origin {
                actor: B,
                source: hostile,
                chain_item: None,
            };
            assert!(matches!(
                tcg_ir::vm::VmHost::emit(
                    &mut duel,
                    origin,
                    VmIntent::Destroy {
                        cards: vec![source]
                    }
                )
                .unwrap(),
                HostStep::Complete(_)
            ));
            assert!(!duel.is_live(source));
            assert_eq!(duel.controller(hostile), Some(B));
            assert_eq!(duel.facts.relation_target(relation, hostile), None);
        } else {
            begin(&mut duel, id);
            let result = duel.advance_effect(64).unwrap();
            assert!(matches!(
                result,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let PriorityPrompt::Weaponmaster { request, actor: A } =
                duel.open_priority(routes, &[]).unwrap()
            else {
                panic!("expected native Equipment payment");
            };
            assert!(duel.observe(B).unwrap().weaponmaster_request().is_none());
            assert_eq!(duel.facts.relation_target(relation, gear), Some(previous));
            let options = if let Some(recycles) = recycles {
                assert_eq!(
                    duel.observe(A).unwrap().choice_schema(),
                    Some(ChoiceSchema::Set { min: 2, max: 2 })
                );
                recycles
                    .into_iter()
                    .map(|card| subject(&duel, A, card))
                    .collect::<Vec<_>>()
            } else {
                let view = duel.observe(A).unwrap();
                let kind = if mode == 2 {
                    equipment::SELECT_EQUIPMENT_EXHAUST
                } else {
                    equipment::SELECT_EQUIPMENT_POWER
                };
                let index = view
                    .candidates()
                    .unwrap()
                    .iter()
                    .position(|candidate| candidate.kind == kind)
                    .unwrap();
                assert_eq!(view.candidates().unwrap()[index].cost_ref, 0);
                vec![index.try_into().unwrap()]
            };
            assert!(
                duel.submit_weaponmaster(
                    B,
                    SpellTargetResponse {
                        request,
                        options: &options
                    }
                )
                .is_err()
            );
            let _ = duel
                .submit_weaponmaster(
                    A,
                    SpellTargetResponse {
                        request,
                        options: &options,
                    },
                )
                .unwrap();
            assert_eq!(
                duel.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp { id, entered: None }
            );
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
            assert_eq!(duel.facts.relation_target(relation, gear), Some(source));
            assert_eq!(duel.resources.amount(A, chaos), Some(0));
            if let Some(recycles) = recycles {
                assert!(
                    recycles
                        .into_iter()
                        .all(|card| duel.world().locate(card.entity).unwrap().zone == deck)
                );
            }
            if mode == 2 {
                assert_eq!(duel.orientation(source), Some(Orientation::Exhausted));
            }
        }
        assert!(
            duel.turn()
                .priority()
                .chain()
                .iter()
                .all(|item| item.id != entry)
        );
    }
}
