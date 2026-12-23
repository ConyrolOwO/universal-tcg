use std::collections::BTreeSet;

use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    setup::READY,
    spells::{
        OrderedStrikeResponse, SELECT_ORDERED_DESTINATION, SKIP_ORDERED_TARGET, SpellTargetResponse,
    },
    triggers::{opponent_ballot::OpponentResponse, target_ballot::TriggerTargetResponse},
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);
const FIZZLE: FizzlePolicy = FizzlePolicy::KeepIndependentEffects;

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn setup<'p>(pack: &PackView<'p>) -> Duel<'p, Xoshiro256PlusPlus> {
    let mut duel = setup_duel_without_abandoned_hall(
        pack,
        &DECK.replace("riftbound:veiled-temple", "riftbound:kinkou-temple"),
    );
    for seat in [A, B] {
        duel.resources
            .set(seat, duel.rules.runes.energy(), 30)
            .unwrap();
        for domain in crate::resources::RuneDomain::ALL {
            duel.resources
                .set(seat, duel.rules.runes.power(domain), 5)
                .unwrap();
        }
    }
    duel
}

fn put(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    name: &str,
    actor: SeatId,
    zone: SeatZone,
) -> EntityRef {
    place(
        duel,
        &format!("riftbound:{name}"),
        actor,
        duel.zones().owned(actor, zone).unwrap(),
    )
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn choose(duel: &Duel<'_, Xoshiro256PlusPlus>, subject: EntityRef) -> u16 {
    let observer = &duel.entry.observers[0];
    observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| observer.resolve_handle(duel.world(), handle))
                == Some(subject)
        })
        .unwrap()
        .try_into()
        .unwrap()
}

fn select_kind(duel: &Duel<'_, Xoshiro256PlusPlus>, kind: u16) -> u16 {
    duel.observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| candidate.kind == kind)
        .unwrap()
        .try_into()
        .unwrap()
}

fn begin(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

fn complete(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    if duel.pending_triggers().is_empty() {
        duel.finish_chain_cleanup(id).unwrap();
    }
}

fn deploy(duel: &mut Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> EntityRef {
    let destination = duel.zones().owned(A, SeatZone::Base).unwrap();
    let id = duel
        .deploy(DeploymentChoice {
            actor: A,
            source,
            destination,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("permanent play entered the selected base");
    };
    if duel.pending_triggers().is_empty() {
        duel.finish_chain_cleanup(id).unwrap();
    }
    entered.object
}

fn activation(duel: &Duel<'_, Xoshiro256PlusPlus>, source: EntityRef) -> GearActivationOption {
    duel.discover_gear_activations(A)
        .unwrap()
        .into_iter()
        .find(|option| option.source == source)
        .unwrap()
}

fn corrected_chain(submission: TriggerTargetSubmission) -> ChainId {
    let TriggerTargetSubmission::Finished {
        chain: Some(id), ..
    } = submission
    else {
        panic!("trigger placed an item");
    };
    id
}

fn priority(duel: &mut Duel<'_, Xoshiro256PlusPlus>) -> PriorityPrompt {
    if !duel.pending_triggers().is_empty()
        && duel.turn.priority().window() != Window::PlacingTriggers
    {
        duel.begin_trigger_placement().unwrap();
    }
    duel.open_priority(routes, &[]).unwrap()
}

fn instructed_destination(duel: &mut Duel<'_, Xoshiro256PlusPlus>, parent: ChainId) -> EntityRef {
    let _ = duel.finish_chain_cleanup(parent).unwrap();
    let (request, _) = duel.observe(A).unwrap().instructed_unit_request().unwrap();
    let result = duel
        .submit_instructed_unit(A, PriorityResponse { request, option: 0 })
        .unwrap();
    let instructed_units::InstructedUnitSubmission::Queued(child) = result else {
        panic!("instructed unit queued");
    };
    let ChainProgress::CleaningUp {
        entered: Some(entry),
        ..
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("instructed unit reached the base");
    };
    if duel.pending_triggers().is_empty() {
        duel.finish_chain_cleanup(child).unwrap();
    }
    entry.object
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_curator_uses_base_activation_energy_and_commits_exhaust_after_the_rune_set() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for count in [None, Some(0), Some(2)] {
        let mut duel = setup(&pack);
        let curator = put(&mut duel, "curator-of-the-sands", A, SeatZone::Legend);
        let mother = put(&mut duel, "frostcoat-mother", A, SeatZone::Base);
        let row = duel.zones().owned(A, SeatZone::Runes).unwrap();
        let initial = duel.world().members(row).unwrap().len();
        let own: Vec<_> = (initial..7)
            .map(|_| put(&mut duel, "calm-rune", A, SeatZone::Runes))
            .collect();
        let enemy = put(&mut duel, "mind-rune", B, SeatZone::Runes);
        for rune in [own[0], own[1], enemy] {
            duel.entry
                .world
                .set_orientation(rune.entity, EXHAUSTED)
                .unwrap();
        }
        let energy = duel.rules.runes.energy();
        let quote = activation(&duel, mother);
        assert_eq!(quote.energy, 5);
        let id = duel.activate_gear(quote).unwrap();
        assert!(duel.pending_triggers().is_empty());
        assert_eq!(duel.resources.amount(A, energy), Some(25));
        begin(&mut duel, id);
        complete(&mut duel, id);
        let PriorityPrompt::TriggerFee { request, .. } = priority(&mut duel) else {
            panic!("Curator offers its triggered fee");
        };
        assert_eq!(
            duel.world().resolve_entity(curator).unwrap().orientation,
            READY
        );
        let result = duel
            .submit_trigger_fee(
                A,
                PriorityResponse {
                    request,
                    option: u16::from(count.is_none()),
                },
            )
            .unwrap();
        if let Some(count) = count {
            let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(trigger)) = result
            else {
                panic!("accepting offers a rune set");
            };
            assert_eq!(
                duel.world().resolve_entity(curator).unwrap().orientation,
                READY
            );
            assert!(duel.observe(B).unwrap().candidates().is_none());
            let options: Vec<_> = [own[0], enemy]
                .into_iter()
                .take(count)
                .map(|rune| choose(&duel, rune))
                .collect();
            let id = corrected_chain(
                duel.submit_trigger_target_group(
                    A,
                    trigger_group::TriggerTargetGroupResponse {
                        request: trigger.request,
                        options: &options,
                    },
                )
                .unwrap(),
            );
            assert_eq!(
                duel.world().resolve_entity(curator).unwrap().orientation,
                EXHAUSTED
            );
            assert_eq!(
                duel.world().resolve_entity(own[0]).unwrap().orientation,
                EXHAUSTED
            );
            begin(&mut duel, id);
            complete(&mut duel, id);
            assert_eq!(
                duel.world().resolve_entity(own[0]).unwrap().orientation,
                if count == 2 { READY } else { EXHAUSTED }
            );
        } else {
            assert!(matches!(
                result,
                TriggerTargetSubmission::Finished { chain: None, .. }
            ));
            assert_eq!(
                duel.world().resolve_entity(curator).unwrap().orientation,
                READY
            );
        }
        assert_eq!(
            duel.world().resolve_entity(enemy).unwrap().orientation,
            if count == Some(2) { READY } else { EXHAUSTED }
        );
        assert_eq!(
            duel.world().resolve_entity(own[1]).unwrap().orientation,
            EXHAUSTED
        );
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_matriarch_declares_its_own_bounded_trash_target_before_responses() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let matriarch = put(&mut duel, "tail-cloaked-matriarch", A, SeatZone::Base);
    let valid = put(&mut duel, "watchful-sentry", A, SeatZone::Trash);
    put(&mut duel, "elder-dragon", A, SeatZone::Trash);
    put(&mut duel, "watchful-sentry", B, SeatZone::Trash);
    let id = duel.activate_gear(activation(&duel, matriarch)).unwrap();
    begin(&mut duel, id);
    complete(&mut duel, id);
    let PriorityPrompt::TriggerTarget(offer) = priority(&mut duel) else {
        panic!("Matriarch offers its optional target");
    };
    assert_eq!(offer.stage, TriggerTargetStage::Optional);
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: offer.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("accepting opens the target ballot");
    };
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
    let id = corrected_chain(
        duel.submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: target.request,
                option: choose(&duel, valid),
            },
        )
        .unwrap(),
    );
    assert_eq!(
        duel.entity_zone(valid),
        duel.zones().owned(A, SeatZone::Trash)
    );
    let before = duel.resources.clone();
    begin(&mut duel, id);
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    let entered = instructed_destination(&mut duel, id);
    assert_eq!(entered.entity, valid.entity);
    assert_eq!(
        duel.entity_zone(entered),
        duel.zones().owned(A, SeatZone::Base)
    );
    assert_eq!(duel.resources, before);
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_restorationist_replays_the_physical_trash_source_for_one_order_power() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let recovery = put(&mut duel, "meticulous-restorationist", A, SeatZone::Trash);
    let large = put(&mut duel, "rift-herald", A, SeatZone::Hand);
    deploy(&mut duel, large);
    if duel.turn.priority().window() != Window::PlacingTriggers {
        duel.begin_trigger_placement().unwrap();
    }
    let index = duel
        .pending_triggers()
        .iter()
        .position(|capture| capture.donor == recovery)
        .unwrap();
    let PriorityPrompt::TriggerTarget(offer) =
        duel.open_trigger_targets(A, index).unwrap().unwrap()
    else {
        panic!("Restorationist must offer its own physical source");
    };
    let submission = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: offer.request,
                option: 0,
            },
        )
        .unwrap();
    let id = corrected_chain(submission);
    let power = duel.rules.runes.power(crate::resources::RuneDomain::Order);
    let energy = duel.rules.runes.energy();
    let before = (
        duel.resources.amount(A, energy).unwrap(),
        duel.resources.amount(A, power).unwrap(),
    );
    begin(&mut duel, id);
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    let entered = instructed_destination(&mut duel, id);
    assert_eq!(entered.entity, recovery.entity);
    assert_eq!(duel.resources.amount(A, energy), Some(before.0));
    assert_eq!(duel.resources.amount(A, power), Some(before.1 - 1));
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_kharox_burns_before_the_actor_can_choose_or_decline_a_borrowed_unit() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for accept in [false, true] {
        let mut duel = setup(&pack);
        let kharox = put(&mut duel, "kharox", A, SeatZone::Base);
        let borrowed = put(&mut duel, "watchful-sentry", B, SeatZone::Trash);
        let deck = duel.zones().owned(B, SeatZone::Deck).unwrap();
        let before = duel.world().members(deck).unwrap().len();
        let id = duel.activate_gear(activation(&duel, kharox)).unwrap();
        begin(&mut duel, id);
        complete(&mut duel, id);
        let PriorityPrompt::TriggerOpponent { request, .. } = priority(&mut duel) else {
            panic!("Kharox declares its opponent");
        };
        let id = duel
            .submit_opponent_trigger(A, OpponentResponse { request, option: 0 })
            .unwrap();
        if duel.turn.priority().window() == Window::PlacingTriggers {
            duel.finish_trigger_placement().unwrap();
        }
        begin(&mut duel, id);
        assert!(matches!(
            duel.advance_effect(96).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        assert_eq!(duel.world().members(deck).unwrap().len(), before - 3);
        assert!(duel.observe(B).unwrap().instructed_unit_request().is_none());
        let (request, _) = duel.observe(A).unwrap().instructed_unit_request().unwrap();
        let option = if accept {
            choose(&duel, borrowed)
        } else {
            select_kind(&duel, instructed_units::DECLINE_INSTRUCTED_UNIT)
        };
        duel.submit_instructed_unit(A, PriorityResponse { request, option })
            .unwrap();
        assert_eq!(
            duel.advance_effect(96).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        if accept {
            let entered = instructed_destination(&mut duel, id);
            assert_eq!(entered.entity, borrowed.entity);
            let state = duel.world().resolve_entity(entered).unwrap();
            assert_eq!((state.owner, state.controller), (B, A));
        } else {
            duel.finish_chain_cleanup(id).unwrap();
            assert_eq!(
                duel.entity_zone(borrowed),
                duel.zones().owned(B, SeatZone::Trash)
            );
        }
    }
}

fn conquer(duel: &mut Duel<'_, Xoshiro256PlusPlus>, mover: EntityRef, site: ZoneId) {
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
        .unwrap()
        .try_into()
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[index], routes).unwrap()
    else {
        panic!("move into an empty battlefield");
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

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_kennen_burns_and_grants_printed_flow_to_only_the_declared_spell() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let kennen = put(&mut duel, "kennen-storm-of-shuriken", A, SeatZone::Hand);
    let mover = put(&mut duel, "kennen-storm-of-shuriken", A, SeatZone::Base);
    let spells = [
        put(&mut duel, "discipline", A, SeatZone::Trash),
        put(&mut duel, "discipline", A, SeatZone::Trash),
    ];
    let deck = duel.zones().owned(A, SeatZone::Deck).unwrap();
    let before = duel.world().members(deck).unwrap().len();
    let entered = deploy(&mut duel, kennen);
    assert_eq!(duel.pending_triggers()[0].donor, entered);
    if duel.turn.priority().window() != Window::PlacingTriggers {
        duel.begin_trigger_placement().unwrap();
    }
    let burn = duel
        .place_trigger(
            A,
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
    begin(&mut duel, burn);
    complete(&mut duel, burn);
    assert_eq!(duel.world().members(deck).unwrap().len(), before - 2);
    let site = duel.zones().fields[0];
    conquer(&mut duel, mover, site);
    let PriorityPrompt::TriggerTarget(target) = priority(&mut duel) else {
        panic!("Kennen requires a Trash Spell");
    };
    let flow = corrected_chain(
        duel.submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: target.request,
                option: choose(&duel, spells[0]),
            },
        )
        .unwrap(),
    );
    begin(&mut duel, flow);
    complete(&mut duel, flow);
    duel.finish_showdown().unwrap();
    let options = duel.discover_spells(A).unwrap().options;
    assert!(!options.iter().any(|spell| spell.source == spells[1]));
    let option = options
        .iter()
        .find(|spell| spell.source == spells[0])
        .unwrap();
    let definition = duel.world().resolve_entity(spells[0]).unwrap().definition;
    let printed = crate::resources::printed_box(pack.body, definition).unwrap();
    assert_eq!(option.energy, printed.energy);
    let id = duel
        .cast(SpellChoice {
            actor: A,
            source: spells[0],
            targets: &[vec![mover]],
            chain_target: None,
        })
        .unwrap();
    begin(&mut duel, id);
    complete(&mut duel, id);
    assert_eq!(
        duel.world()
            .locate(spells[0].entity)
            .map(|position| position.zone),
        duel.zones().owned(A, SeatZone::Banish)
    );
    assert_eq!(
        duel.entity_zone(spells[1]),
        duel.zones().owned(A, SeatZone::Trash)
    );
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_shuriken_orders_damage_and_movement_in_both_printed_routes() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for flow in [false, true] {
        let mut duel = setup(&pack);
        let source = put(
            &mut duel,
            "shuriken-flip",
            A,
            if flow {
                SeatZone::Trash
            } else {
                SeatZone::Hand
            },
        );
        let mover = put(&mut duel, "watchful-sentry", A, SeatZone::Base);
        let enemy_site = duel.zones().fields[0];
        let destination = duel.zones().fields[1];
        let enemy = place(&mut duel, "riftbound:frostcoat-mother", B, enemy_site);
        let runes = &duel.rules.runes;
        if flow {
            for domain in crate::resources::RuneDomain::ALL {
                if domain != crate::resources::RuneDomain::Mind {
                    duel.resources.set(A, runes.power(domain), 0).unwrap();
                }
            }
        }
        let option = duel
            .discover_spells(A)
            .unwrap()
            .options
            .into_iter()
            .find(|option| option.source == source)
            .unwrap();
        assert_eq!((option.energy, option.power), (if flow { 3 } else { 1 }, 1));
        let PrioritySubmission::OrderedStrike(request) = duel.select_spell(option).unwrap() else {
            panic!("damage declares before movement");
        };
        let option = if flow {
            choose(&duel, enemy)
        } else {
            select_kind(&duel, SKIP_ORDERED_TARGET)
        };
        let PrioritySubmission::OrderedStrike(request) = duel
            .submit_ordered_strike(A, OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("declare mover");
        };
        let option = choose(&duel, mover);
        let PrioritySubmission::OrderedStrike(request) = duel
            .submit_ordered_strike(A, OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("declare destination");
        };
        let option = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|action| {
                action.kind == SELECT_ORDERED_DESTINATION && action.aux == u16::from(destination.0)
            })
            .unwrap()
            .try_into()
            .unwrap();
        let PrioritySubmission::Spell(id) = duel
            .submit_ordered_strike(A, OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("spell was announced");
        };
        if flow {
            let trash = pack_symbol(pack.body, "zone", "trash").unwrap();
            duel.return_to_owners(A, &[mover], trash).unwrap();
        }
        begin(&mut duel, id);
        complete(&mut duel, id);
        let damage = duel.rules.combat.damage_counter();
        assert_eq!(duel.counter(enemy, damage), Some(if flow { 2 } else { 0 }));
        assert_eq!(
            duel.world()
                .locate(source.entity)
                .map(|position| position.zone),
            duel.zones().owned(
                A,
                if flow {
                    SeatZone::Banish
                } else {
                    SeatZone::Trash
                }
            )
        );
        assert_eq!(
            duel.world().locate(mover.entity).unwrap().zone,
            if flow {
                duel.zones().owned(A, SeatZone::Trash).unwrap()
            } else {
                destination
            }
        );
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_last_rites_recycles_two_then_replays_its_conquering_hosts_unit_at_full_price() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let host = put(&mut duel, "watchful-sentry", A, SeatZone::Base);
    let rites = put(&mut duel, "last-rites", A, SeatZone::Hand);
    let gear = deploy(&mut duel, rites);
    put(&mut duel, "discipline", A, SeatZone::Trash);
    assert!(
        duel.discover_gear_activations(A)
            .unwrap()
            .iter()
            .all(|option| option.source != gear)
    );
    let donors = [
        put(&mut duel, "discipline", A, SeatZone::Trash),
        put(&mut duel, "discipline", A, SeatZone::Trash),
    ];
    let PrioritySubmission::EquipmentHost(request) = duel
        .select_gear_activation(activation(&duel, gear))
        .unwrap()
    else {
        panic!("Equip first names its host");
    };
    let PrioritySubmission::EquipmentCost(request) = duel
        .submit_equipment_host_choice(
            A,
            PriorityResponse {
                request,
                option: choose(&duel, host),
            },
        )
        .unwrap()
    else {
        panic!("Equip needs two exact Trash cards");
    };
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let options = donors.map(|card| choose(&duel, card));
    assert!(
        duel.submit_equipment_cost(
            A,
            SpellTargetResponse {
                request,
                options: &options[..1]
            }
        )
        .is_err()
    );
    let id = duel
        .submit_equipment_cost(
            A,
            SpellTargetResponse {
                request,
                options: &options,
            },
        )
        .unwrap();
    let deck = duel.zones().owned(A, SeatZone::Deck);
    for donor in donors {
        assert_eq!(
            duel.world()
                .locate(donor.entity)
                .map(|position| position.zone),
            deck
        );
    }
    begin(&mut duel, id);
    complete(&mut duel, id);
    let relation = pack_symbol(pack.body, "relation", "attached").unwrap();
    assert_eq!(duel.facts.relation_target(relation, gear), Some(host));
    let child = put(&mut duel, "fizz-trickster", A, SeatZone::Trash);
    let site = duel.zones().fields[0];
    conquer(&mut duel, host, site);
    let PriorityPrompt::TriggerTarget(offer) = priority(&mut duel) else {
        panic!("the conquering host now offers the attached trigger");
    };
    let id = corrected_chain(
        duel.submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: offer.request,
                option: 0,
            },
        )
        .unwrap(),
    );
    begin(&mut duel, id);
    assert!(matches!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let (request, _) = duel.observe(A).unwrap().instructed_unit_request().unwrap();
    duel.submit_instructed_unit(
        A,
        PriorityResponse {
            request,
            option: choose(&duel, child),
        },
    )
    .unwrap();
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    let energy = duel.rules.runes.energy();
    let before = duel.resources.amount(A, energy).unwrap();
    let entered = instructed_destination(&mut duel, id);
    assert_eq!(entered.entity, child.entity);
    let definition = duel.world().resolve_entity(entered).unwrap().definition;
    let printed = crate::resources::printed_box(pack.body, definition).unwrap();
    assert_eq!(
        duel.resources.amount(A, energy),
        Some(before - printed.energy)
    );
}

fn fund_keeper(duel: &mut Duel<'_, Xoshiro256PlusPlus>) {
    duel.resources
        .set(A, duel.rules.runes.energy(), 10)
        .unwrap();
    duel.resources
        .set(
            A,
            duel.rules.runes.power(crate::resources::RuneDomain::Order),
            5,
        )
        .unwrap();
}

fn end_turn(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) {
    duel.begin_ending(actor).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(0, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
}

fn keeper_targets(duel: &mut Duel<'_, Xoshiro256PlusPlus>) -> NonZeroU32 {
    let PriorityPrompt::TriggerFee { request, actor: A } = priority(duel) else {
        panic!("Kennen offers its 2 Energy fee");
    };
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) = duel
        .submit_trigger_fee(A, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("select the unit after electing the fee");
    };
    target.request
}

fn keeper_target(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    request: NonZeroU32,
    target: EntityRef,
    deflect: bool,
) -> ChainId {
    let option = choose(duel, target);
    let result = duel
        .submit_trigger_target(A, TriggerTargetResponse { request, option })
        .unwrap();
    if deflect {
        let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(fee)) = result else {
            panic!("Deflect must be accepted before the Energy fee");
        };
        assert_eq!(fee.stage, TriggerTargetStage::Deflect);
        corrected_chain(
            duel.submit_trigger_target(
                A,
                TriggerTargetResponse {
                    request: fee.request,
                    option: 0,
                },
            )
            .unwrap(),
        )
    } else {
        corrected_chain(result)
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_keeper_pays_for_each_stun_and_gains_might_only_with_a_local_enemy() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let source = put(&mut duel, "kennen-keeper-of-balance", A, SeatZone::Hand);
    let remote = put(&mut duel, "navori-scout", B, SeatZone::Base);
    let keeper = deploy(&mut duel, source);
    let energy = duel.rules.runes.energy();
    let paid = duel.resources.amount(A, energy).unwrap();
    let request = keeper_targets(&mut duel);
    let id = keeper_target(&mut duel, request, remote, true);
    let stunned = pack_symbol(pack.body, "counter", "stunned").unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(duel.resources.amount(A, energy), Some(paid - 2));
    assert_eq!(duel.counter(remote, stunned), Some(0));
    begin(&mut duel, id);
    complete(&mut duel, id);
    assert_eq!(duel.counter(remote, stunned), Some(1));
    assert_eq!(duel.derived_stat(keeper, might), Some(2));
    end_turn(&mut duel, A);
    end_turn(&mut duel, B);
    assert_eq!(duel.counter(remote, stunned), Some(0));
    fund_keeper(&mut duel);

    let site = duel.zones().fields[0];
    let local = place(&mut duel, "riftbound:watchful-sentry", B, site);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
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
        .position(|candidate| candidate.unit == keeper)
        .unwrap()
        .try_into()
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[index], routes).unwrap()
    else {
        panic!("Kennen attacks in the ordinary move window");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    assert_eq!(
        duel.pending_triggers()[0].event,
        duel.event_kind("attack").unwrap()
    );
    let request = keeper_targets(&mut duel);
    assert!(duel.observe(A).unwrap().candidates().unwrap().len() >= 3);
    let attack = keeper_target(&mut duel, request, local, false);
    begin(&mut duel, attack);
    complete(&mut duel, attack);
    assert_eq!(duel.resources.amount(A, energy), Some(8));
    assert_eq!(duel.derived_stat(keeper, might), Some(4));
    assert_eq!(duel.can_assign_combat_damage(local), Some(false));
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_keeper_hidden_stun_preserves_the_original_site_and_source_incarnation() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let site = duel.zones().fields[0];
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let source = put(&mut duel, "kennen-keeper-of-balance", A, SeatZone::Hand);
    let ally = place(&mut duel, "riftbound:watchful-sentry", A, site);
    let remote = put(&mut duel, "navori-scout", B, SeatZone::Base);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let hidden = duel
        .hide(crate::hidden::HideChoice {
            actor: A,
            source,
            site,
        })
        .unwrap()
        .record
        .source;
    end_turn(&mut duel, A);
    end_turn(&mut duel, B);
    fund_keeper(&mut duel);
    let target = place(&mut duel, "riftbound:watchful-sentry", B, site);
    let PriorityPrompt::Choice { request, actor: A } = priority(&mut duel) else {
        panic!("aged Hidden shows its ordinary reveal action");
    };
    let observer = &duel.entry.observers[0];
    let option = observer
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate.aux == u16::from(site.0)
                && candidate
                    .subject
                    .and_then(|handle| observer.resolve_handle(duel.world(), handle))
                    == Some(hidden)
        })
        .unwrap()
        .try_into()
        .unwrap();
    let PrioritySubmission::RevealUnit(revealed) = duel
        .submit_priority(A, PriorityResponse { request, option }, routes)
        .unwrap()
    else {
        panic!("Kennen reveals through its normal legal candidate");
    };
    let ChainProgress::CleaningUp {
        id: revealed_id,
        entered: Some(entered),
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("the Hidden unit enters its locked site");
    };
    assert_eq!(revealed_id, revealed.chain);
    let keeper = entered.object;
    let request = keeper_targets(&mut duel);
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 3);
    for selectable in [keeper, ally, target] {
        choose(&duel, selectable);
    }
    let id = keeper_target(&mut duel, request, target, false);
    let stunned = pack_symbol(pack.body, "counter", "stunned").unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    for (move_source, new_incarnation) in [(false, false), (true, false), (false, true)] {
        let mut branch = duel.clone();
        if new_incarnation {
            let banish = branch.zones().owned(A, SeatZone::Banish).unwrap();
            for destination in [banish, site] {
                let slot = branch
                    .world()
                    .members(destination)
                    .unwrap()
                    .len()
                    .try_into()
                    .unwrap();
                branch
                    .entry
                    .world
                    .move_entity(
                        keeper.entity,
                        Location {
                            zone: destination,
                            slot,
                        },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            }
        } else if move_source {
            let slot = branch
                .world()
                .members(base)
                .unwrap()
                .len()
                .try_into()
                .unwrap();
            branch
                .entry
                .world
                .move_entity(
                    keeper.entity,
                    Location { zone: base, slot },
                    IncarnationChange::Preserve,
                )
                .unwrap();
        }
        assert_eq!(submit_pass(&mut branch, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut branch, B), Window::ReadyToResolve(id));
        let progress = branch.begin_chain_resolution(FIZZLE).unwrap();
        if progress == ChainProgress::Effect(Progress::Running) {
            complete(&mut branch, id);
        } else {
            assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
            branch.finish_chain_cleanup(id).unwrap();
        }
        assert_eq!(branch.counter(remote, stunned), Some(0));
        assert_eq!(
            branch.counter(target, stunned),
            Some(i32::from(!new_incarnation))
        );
        let keeper = branch.world().bind_entity(keeper.entity).unwrap();
        assert_eq!(
            branch.derived_stat(keeper, might),
            Some(if move_source || new_incarnation { 2 } else { 4 })
        );
    }
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_sirens_song_declares_only_moved_enemies_and_revalidates() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for removed in [false, true] {
        let mut duel = setup(&pack);
        let source = put(&mut duel, "siren-s-song", A, SeatZone::Hand);
        let enemy = put(&mut duel, "veteran-poro", B, SeatZone::Base);
        let other = put(&mut duel, "veteran-poro", B, SeatZone::Base);
        let friendly = put(&mut duel, "veteran-poro", A, SeatZone::Base);
        let [origin, destination] = duel.zones().fields;
        for entity in [friendly, enemy] {
            duel.relocate_units(
                A,
                [VmMoveRoute {
                    entity,
                    destination: origin,
                }],
            )
            .unwrap();
        }
        assert_eq!(duel.moved_this_turn(other), Some(false));

        let spell = duel
            .discover_spells(A)
            .unwrap()
            .options
            .into_iter()
            .find(|option| option.source == source)
            .unwrap();
        assert_eq!((spell.energy, spell.power), (2, 0));
        let PrioritySubmission::OrderedStrike(request) = duel.select_spell(spell).unwrap() else {
            panic!("declare the enemy unit");
        };
        assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let option = choose(&duel, enemy);
        let PrioritySubmission::OrderedStrike(request) = duel
            .submit_ordered_strike(A, OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("declare the new location");
        };
        let view = duel.observe(A).unwrap();
        let legal = view.candidates().unwrap();
        let enemy_base = duel.zones().owned(B, SeatZone::Base).unwrap();
        assert_eq!(
            legal
                .iter()
                .map(|action| action.aux)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([u16::from(destination.0), u16::from(enemy_base.0)])
        );
        let option = legal
            .iter()
            .position(|action| {
                action.kind == SELECT_ORDERED_DESTINATION && action.aux == u16::from(destination.0)
            })
            .unwrap()
            .try_into()
            .unwrap();
        let PrioritySubmission::Spell(id) = duel
            .submit_ordered_strike(A, OrderedStrikeResponse { request, option })
            .unwrap()
        else {
            panic!("announce the reaction");
        };
        let trash_kind = pack_symbol(pack.body, "zone", "trash").unwrap();
        if removed {
            duel.return_to_owners(A, &[enemy], trash_kind).unwrap();
        }
        begin(&mut duel, id);
        complete(&mut duel, id);
        assert_eq!(
            duel.world()
                .locate(enemy.entity)
                .map(|location| location.zone),
            if removed {
                duel.zones().owned(B, SeatZone::Trash)
            } else {
                Some(destination)
            }
        );
        assert_eq!(duel.entity_zone(friendly), Some(origin));
    }
}

#[test]
#[ignore = "requires the Batch 1 candidate at TCG_RIFTBOUND_V136_PACK"]
fn batch1_shadows_call_draws_privately_and_kills_before_scoring() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for removed in [false, true] {
        let mut duel = setup(&pack);
        let source = put(&mut duel, "shadow-s-call", A, SeatZone::Hand);
        let friendly = put(&mut duel, "veteran-poro", A, SeatZone::Base);
        put(&mut duel, "veteran-poro", B, SeatZone::Base);
        let sprite = put(&mut duel, "sprite", A, SeatZone::Base);
        let temporary = pack_symbol(pack.body, "keyword", "Temporary").unwrap();
        assert_eq!(duel.has_keyword(sprite, temporary), Some(true));

        let spells = duel.discover_spells(A).unwrap();
        let spell = spells
            .options
            .iter()
            .find(|option| option.source == source)
            .unwrap();
        assert_eq!((spell.energy, spell.power), (2, 0));
        let PrioritySubmission::SpellTarget(request) = duel.select_spell(*spell).unwrap() else {
            panic!("declare the friendly unit without Temporary");
        };
        assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let option = choose(&duel, friendly);
        let id = duel
            .submit_spell_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[option],
                },
            )
            .unwrap();
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let hand_size = duel.world().members(hand).unwrap().len();
        let trash_kind = pack_symbol(pack.body, "zone", "trash").unwrap();
        if removed {
            duel.return_to_owners(B, &[friendly], trash_kind).unwrap();
        }
        begin(&mut duel, id);
        complete(&mut duel, id);
        assert_eq!(duel.world().members(hand).unwrap().len(), hand_size + 2);
        assert!(duel.observe(B).unwrap().cards_in(hand).unwrap().is_empty());
        if removed {
            continue;
        }

        assert_eq!(duel.has_keyword(friendly, temporary), Some(true));
        let banish = pack_symbol(pack.body, "zone", "banish").unwrap();
        duel.return_to_owners(A, &[sprite], banish).unwrap();
        end_turn(&mut duel, A);
        assert_eq!(duel.has_keyword(friendly, temporary), Some(true));
        duel.begin_ending(B).unwrap();
        duel.finish_ending().unwrap();
        duel.awaken(false).unwrap();
        assert_eq!(duel.capture_beginning().unwrap(), 1);
        assert_eq!(duel.pending_triggers()[0].origin.source, friendly);
        assert!(duel.finish_beginning().is_err());
        duel.begin_trigger_placement().unwrap();
        let expiry = duel
            .place_trigger(
                A,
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
        begin(&mut duel, expiry);
        complete(&mut duel, expiry);
        assert_eq!(
            duel.world()
                .locate(friendly.entity)
                .map(|location| location.zone),
            duel.zones().owned(A, SeatZone::Trash)
        );
        duel.finish_beginning().unwrap();
    }
}
