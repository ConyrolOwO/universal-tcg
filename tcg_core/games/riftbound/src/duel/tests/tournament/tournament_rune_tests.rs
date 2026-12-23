use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::resources::{RuneActionKind, RuneDomain};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/manila-08.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn site_fixture<'p>(pack: &PackView<'p>, card: &str) -> (Duel<'p, Xoshiro256PlusPlus>, ZoneId) {
    let mut fixture: serde_json::Value = serde_json::from_str(DECK).unwrap();
    for _ in 0..3 {
        let duel = setup_duel(pack, &fixture.to_string());
        if let Some(site) = duel.entry.battlefields.iter().find(|site| {
            let definition = &pack.body.cards[site.definition.0 as usize];
            pack.body.strings[definition.card_id.to_native() as usize].as_str() == card
        }) {
            let site = site.site;
            return (duel, site);
        }
        fixture["deck"]["sections"]["battlefields"]
            .as_array_mut()
            .unwrap()
            .rotate_left(1);
    }
    panic!("the fixture must put {card} into play");
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn conquer(duel: &mut Duel<'_, Xoshiro256PlusPlus>, site: ZoneId) {
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let mover = place(duel, "riftbound:veteran-poro", A, base);
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let index = movement
        .candidates()
        .iter()
        .position(|candidate| candidate.unit == mover)
        .unwrap();
    let MoveCommit::Applied(moved) = duel
        .commit_move(&mut movement, &[u16::try_from(index).unwrap()], routes)
        .unwrap()
    else {
        panic!("expected a standard move into the unoccupied battlefield");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    assert_eq!(submit_pass(duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(duel, B), Window::FinishShowdown);
    let control = duel.update_showdown_control().unwrap();
    let score = duel
        .score(
            control.conquer.unwrap(),
            ScorePolicy {
                threshold: THRESHOLD,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            },
        )
        .unwrap();
    assert!(matches!(score, BattlefieldOutcome::Scored { .. }));
}

fn announce(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    targets: TargetBindings,
) -> ChainId {
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let id = duel
        .place_trigger(
            actor,
            0,
            Announcement {
                accepted: true,
                targets,
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(actor)
    );
    id
}

fn resolve(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId, first: SeatId) -> ChainProgress {
    let second = if first == A { B } else { A };
    assert_eq!(submit_pass(duel, first), Window::SpellPriority(second));
    assert_eq!(submit_pass(duel, second), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    duel.advance_effect(64).unwrap()
}

fn exhausted_rune(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, card: &str) -> EntityRef {
    let zone = duel.zones().owned(actor, SeatZone::Runes).unwrap();
    let rune = place(duel, card, actor, zone);
    duel.entry
        .world
        .set_orientation(rune.entity, crate::turn::EXHAUSTED)
        .unwrap();
    rune
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_sigil_recycles_a_live_controlled_rune_without_granting_power() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = site_fixture(&pack, "riftbound:sigil-of-the-storm");
    let zones = duel.zones();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let deck = zones.owned(A, SeatZone::RuneDeck).unwrap();
    let recycled_for_power = duel
        .entry
        .world
        .bind_entity(duel.world().members(runes).unwrap()[0])
        .unwrap();
    let selected = exhausted_rune(&mut duel, A, "riftbound:mind-rune");
    let other = exhausted_rune(&mut duel, B, "riftbound:mind-rune");
    conquer(&mut duel, site);
    let id = announce(&mut duel, A, TargetBindings::new());
    duel.rune(
        A,
        RuneAction {
            source: recycled_for_power,
            kind: RuneActionKind::Recycle,
        },
    )
    .unwrap();
    let progress = resolve(&mut duel, id, A);
    assert!(matches!(
        progress,
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let PriorityPrompt::RuneRecycle { request, actor: A } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the mandatory recycle choice must be projected only to the conquering player");
    };
    assert_eq!(
        duel.observe(A).unwrap().rune_recycle_request(),
        Some(request)
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let candidates = duel.observe(A).unwrap().candidates().unwrap();
    let index = candidates
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                == Some(selected)
        })
        .unwrap();
    let response = PriorityResponse {
        request,
        option: u16::try_from(index).unwrap(),
    };
    assert!(duel.submit_rune_recycle(B, response).is_err());
    assert!(duel.submit_controlled_unit(A, response).is_err());
    let mut fork = duel.clone();
    let mind = duel.rules.runes.power(RuneDomain::Mind);
    let before = duel.resources.amount(A, mind);
    for branch in [&mut duel, &mut fork] {
        branch.submit_rune_recycle(A, response).unwrap();
        assert_eq!(
            branch.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(
            branch.world().members(deck).unwrap().last(),
            Some(&selected.entity)
        );
        assert_eq!(
            branch.world().locate(other.entity).unwrap().zone,
            zones.owned(B, SeatZone::Runes).unwrap()
        );
        assert_eq!(branch.resources.amount(A, mind), before);
        assert_eq!(
            branch.finish_chain_cleanup(id).unwrap(),
            Window::FinishShowdown
        );
        branch.finish_showdown().unwrap();
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_targon_delays_its_target_ballot_until_the_ending_step() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let (mut duel, site) = site_fixture(&pack, "riftbound:targon-s-peak");
    let source = duel
        .entry
        .battlefields
        .iter()
        .find(|entry| entry.site == site)
        .unwrap()
        .card;
    let own = exhausted_rune(&mut duel, A, "riftbound:order-rune");
    let enemy = exhausted_rune(&mut duel, B, "riftbound:mind-rune");
    conquer(&mut duel, site);
    let id = announce(&mut duel, A, TargetBindings::new());
    assert_eq!(
        resolve(&mut duel, id, A),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert!(duel.pending_triggers().is_empty());
    assert_eq!(
        duel.finish_chain_cleanup(id).unwrap(),
        Window::FinishShowdown
    );
    duel.finish_showdown().unwrap();
    assert_eq!(
        duel.world().resolve_entity(own).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert_eq!(
        duel.world().resolve_entity(enemy).unwrap().orientation,
        crate::turn::EXHAUSTED
    );

    let mut fork = duel.clone();
    for branch in [&mut duel, &mut fork] {
        branch.begin_ending(A).unwrap();
        assert_eq!(branch.pending_triggers().len(), 1);
        branch.begin_trigger_placement().unwrap();
        let PriorityPrompt::TriggerTarget(prompt) = branch.open_priority(routes, &[]).unwrap()
        else {
            panic!("the delayed trigger must publish the ending rune set");
        };
        assert_eq!(prompt.actor, A);
        assert!(branch.observe(B).unwrap().candidates().is_none());
        let view = branch.observe(A).unwrap();
        assert_eq!(
            view.choice_schema(),
            Some(ChoiceSchema::Set { min: 0, max: 2 })
        );
        let options: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(index, candidate)| {
                let object =
                    branch.entry.observers[0].resolve_handle(branch.world(), candidate.subject?)?;
                [own, enemy]
                    .contains(&object)
                    .then(|| u16::try_from(index).unwrap())
            })
            .collect();
        assert_eq!(options.len(), 2);
        let rejected = TriggerTargetGroupResponse {
            request: prompt.request,
            options: &[options[0]; 2],
        };
        assert!(branch.submit_trigger_target_group(A, rejected).is_err());
        let response = TriggerTargetGroupResponse {
            request: prompt.request,
            options: &options,
        };
        let TriggerTargetSubmission::Finished {
            chain: Some(id), ..
        } = branch.submit_trigger_target_group(A, response).unwrap()
        else {
            panic!("the rune group must be declared on one chain item")
        };
        assert_eq!(
            resolve(branch, id, A),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(
            branch.world().resolve_entity(own).unwrap().orientation,
            READY
        );
        assert_eq!(
            branch.world().resolve_entity(enemy).unwrap().orientation,
            READY
        );
        assert_eq!(
            branch.finish_chain_cleanup(id).unwrap(),
            Window::BetweenTurns
        );
        let conquer = branch.event_kind("battlefield_conquer").unwrap();
        branch
            .capture_event(&board_event(conquer, A, Some(source)), |_, _| 0)
            .unwrap();
        let late = announce(branch, A, TargetBindings::new());
        assert_eq!(
            resolve(branch, late, A),
            ChainProgress::CleaningUp {
                id: late,
                entered: None
            }
        );
        branch.finish_chain_cleanup(late).unwrap();
        assert!(branch.turn_effects.ending.is_empty());
        assert_eq!(branch.finish_ending().unwrap(), B);
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_vex_restricts_only_the_player_who_played_the_stunned_unit() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for observer_at_field in [false, true] {
        let mut duel = setup_duel(&pack, DECK);
        let zones = duel.zones();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let other_base = zones.owned(B, SeatZone::Base).unwrap();
        let field = zones.fields[0];
        let observer_zone = if observer_at_field {
            zones.fields[1]
        } else {
            other_base
        };
        let vex = place(&mut duel, "riftbound:vex-apathetic", B, observer_zone);
        let deflect = pack_symbol(pack.body, "keyword", "Deflect").unwrap();
        assert_eq!(duel.view().has_keyword(vex, deflect), Some(true));
        let unit = place(&mut duel, "riftbound:ancient-warmonger", A, hand);
        duel.resources.set(A, duel.rules.runes.energy(), 8).unwrap();
        duel.resources
            .set(A, duel.rules.runes.power(RuneDomain::Chaos), 3)
            .unwrap();
        let id = duel
            .deploy(DeploymentChoice {
                actor: A,
                source: unit,
                destination: base,
                accelerate: true,
            })
            .unwrap();
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("expected the opponent's unit to enter through ordinary deployment");
        };
        let unit = entered.object;
        if observer_at_field {
            let id = announce(&mut duel, B, TargetBindings::new());
            assert_eq!(
                resolve(&mut duel, id, B),
                ChainProgress::CleaningUp { id, entered: None }
            );
            duel.finish_chain_cleanup(id).unwrap();
            assert_eq!(duel.can_assign_combat_damage(unit), Some(false));
            assert!(
                duel.prepare_move(
                    MoveCommand {
                        actor: A,
                        destination: field
                    },
                    routes
                )
                .is_err()
            );
            let route = VmMoveRoute {
                entity: unit,
                destination: field,
            };
            assert_eq!(duel.relocate_units(A, [route]).unwrap().actual_count, 0);
            assert_eq!(duel.relocate_units(B, [route]).unwrap().actual_count, 1);
        } else {
            assert!(duel.pending_triggers().is_empty());
            duel.finish_chain_cleanup(id).unwrap();
            assert_eq!(duel.can_assign_combat_damage(unit), Some(true));
        }
        duel.begin_ending(A).unwrap();
        duel.finish_ending().unwrap();
        assert_eq!(duel.can_assign_combat_damage(unit), Some(true));
        assert!(duel.turn_effects.movement_locks.is_empty());
    }
}
