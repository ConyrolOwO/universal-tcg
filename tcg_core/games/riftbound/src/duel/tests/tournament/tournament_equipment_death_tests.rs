use super::*;
use crate::{resources::RuneDomain, triggers::Announcement};
use tcg_ir::vm::Orientation;
use tcg_pack::game_pack::PackBytes;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const DECK: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
);

fn choose_subject(duel: &Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, target: EntityRef) -> u16 {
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

fn resolve_activation(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(duel.pass(A).unwrap(), Window::SpellPriority(B));
    assert_eq!(duel.pass(B).unwrap(), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    duel.finish_chain_cleanup(id).unwrap();
}

fn archive() -> PackBytes {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_EQUIPMENT_DEATH_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn destroy(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, cards: Vec<EntityRef>) {
    let origin = Origin {
        actor,
        source: cards[0],
        chain_item: None,
    };
    assert!(matches!(
        tcg_ir::vm::VmHost::emit(duel, origin, VmIntent::Destroy { cards }).unwrap(),
        HostStep::Complete(_)
    ));
}

fn resolve_all_deathknells(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, count: usize) {
    duel.begin_trigger_placement().unwrap();
    for _ in 0..count {
        duel.place_trigger(
            actor,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap();
    }
    let mut window = duel.finish_trigger_placement().unwrap();
    for _ in 0..count {
        while let Window::SpellPriority(seat) = window {
            window = duel.pass(seat).unwrap();
        }
        let Window::ReadyToResolve(id) = window else {
            panic!("expected one resolution per copied trigger, got {window:?}");
        };
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap();
        assert_eq!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        window = duel.finish_chain_cleanup(id).unwrap();
    }
}

#[test]
#[ignore = "requires signed V136 Pyke Returned"]
fn v136_pyke_reserves_one_capture_per_source_in_a_simultaneous_death_wave() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let [near, far] = duel.zones().fields;
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let pykes = [near, far, base].map(|zone| place(&mut duel, "riftbound:pyke-returned", A, zone));
    let victims = [near, far].map(|zone| place(&mut duel, "riftbound:pit-rookie", B, zone));

    destroy(&mut duel, A, victims.into());

    let sources: Vec<_> = duel
        .pending_triggers()
        .iter()
        .map(|capture| capture.donor)
        .collect();
    assert_eq!(sources, pykes[..2]);
}

#[test]
#[ignore = "requires the signed V136 tournament pack"]
fn v136_attachments_follow_their_host_in_attachment_order() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let site = duel.zones().fields[0];
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let host = place(&mut duel, "riftbound:pit-crew", A, base);
    let [first_card, second_card, third_card] =
        std::array::from_fn(|_| place(&mut duel, "riftbound:sterak-s-gage", A, base));
    let attached = duel.rules.action_observers.attached.unwrap();
    for gear in [second_card, third_card, first_card] {
        duel.apply_attachment(
            A,
            attached,
            gear,
            host,
            tcg_ir::vm::AttachmentEligibility::Eligible,
        )
        .unwrap();
    }
    assert_eq!(
        duel.world().members(base).unwrap(),
        [
            host.entity,
            first_card.entity,
            second_card.entity,
            third_card.entity
        ]
    );

    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[0], routes).unwrap() else {
        panic!("expected the equipped unit to move");
    };
    duel.capture_moved(moved).unwrap();

    assert_eq!(
        duel.world().members(site).unwrap(),
        [
            host.entity,
            second_card.entity,
            third_card.entity,
            first_card.entity
        ]
    );
}

#[test]
#[ignore = "requires signed V136 Karthus Eternal"]
fn v136_karthus_repeats_friendly_deathknell_from_the_same_death_wave() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let rune_deck = duel.zones().owned(A, SeatZone::RuneDeck).unwrap();
    let karthus = place(&mut duel, "riftbound:karthus-eternal", A, base);
    let ally = place(&mut duel, "riftbound:soaring-scout", A, base);
    let remaining = duel.world().members(rune_deck).unwrap().len();
    destroy(&mut duel, B, vec![karthus, ally]);
    let copies = duel.pending_triggers();
    assert_eq!(copies.len(), 2);
    for (index, copy) in copies.iter().enumerate() {
        assert_eq!(copy.origin.source, ally);
        assert_eq!(copy.ordinal, u16::try_from(index + 1).unwrap());
        assert_eq!(copy.total, 2);
    }
    resolve_all_deathknells(&mut duel, A, 2);
    assert_eq!(
        duel.world().members(rune_deck).unwrap().len(),
        remaining - 2
    );
}

#[test]
#[ignore = "requires signed V136 LeBlanc Fragmented"]
fn v136_leblanc_draws_twice_only_during_her_owners_beginning() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (beginning, owner, drawn) in [(false, A, 1), (true, A, 1), (true, B, 2)] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let base = duel.zones().owned(owner, SeatZone::Base).unwrap();
        let hand = duel.zones().owned(owner, SeatZone::Hand).unwrap();
        let leblanc = place(&mut duel, "riftbound:leblanc-fragmented", owner, base);
        if beginning {
            duel.begin_ending(A).unwrap();
            assert_eq!(duel.finish_ending().unwrap(), B);
            duel.awaken(false).unwrap();
        }
        let previous = duel.world().members(hand).unwrap().len();
        destroy(&mut duel, A, vec![leblanc]);
        assert_eq!(duel.pending_triggers().len(), 1);
        resolve_all_deathknells(&mut duel, owner, 1);
        assert_eq!(duel.world().members(hand).unwrap().len(), previous + drawn);
    }
}

#[test]
#[ignore = "requires signed V136 Brutalizer"]
fn v136_brutalizer_rebinds_bonus_expires_and_recalls_after_its_host_dies() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let field = zones.fields[0];
    let first = place(&mut duel, "riftbound:veteran-poro", A, base);
    let second = place(&mut duel, "riftbound:veteran-poro", A, field);
    let gear = place(&mut duel, "riftbound:brutalizer", A, base);
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Calm), 2)
        .unwrap();
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let printed = duel.derived_stat(first, might).unwrap();
    for (host, location) in [(first, base), (second, field)] {
        let activation = duel
            .discover_gear_activations(A)
            .unwrap()
            .into_iter()
            .find(|option| option.source == gear)
            .unwrap();
        let PrioritySubmission::EquipmentHost(request) =
            duel.select_gear_activation(activation).unwrap()
        else {
            panic!("expected Equip host");
        };
        let option = choose_subject(&duel, A, host);
        let id = duel
            .submit_equipment_host(A, PriorityResponse { request, option })
            .unwrap();
        resolve_activation(&mut duel, id);
        assert_eq!(duel.entity_zone(gear), Some(location));
        assert_eq!(duel.derived_stat(host, might), Some(printed + 3));
    }
    assert_eq!(duel.derived_stat(first, might), Some(printed));
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    assert_eq!(duel.derived_stat(second, might), Some(printed + 1));
    destroy(&mut duel, B, vec![second]);
    duel.recall_unattached_equipment().unwrap();
    assert_eq!(duel.entity_zone(gear), Some(base));
}

#[test]
#[ignore = "requires signed V136 Blade of the Exile"]
fn v136_blade_equips_with_its_selected_power_or_ready_host_cost() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (funded, exhaust) in [(true, false), (true, true), (false, true)] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let host = place(&mut duel, "riftbound:veteran-poro", A, base);
        let gear = place(&mut duel, "riftbound:blade-of-the-exile", A, base);
        let might = pack_symbol(duel.pack, "stat", "might").unwrap();
        let ganking = pack_symbol(duel.pack, "keyword", "Ganking").unwrap();
        let printed = duel.derived_stat(host, might).unwrap();
        let power = duel.rules.runes.power(RuneDomain::Fury);
        duel.resources.set(A, power, u32::from(funded)).unwrap();
        let activation = duel
            .discover_gear_activations(A)
            .unwrap()
            .into_iter()
            .find(|option| option.source == gear)
            .unwrap();
        let PrioritySubmission::EquipmentHost(request) =
            duel.select_gear_activation(activation).unwrap()
        else {
            panic!("expected Equip host");
        };
        let option = choose_subject(&duel, A, host);
        let PrioritySubmission::EquipmentCost(request) = duel
            .submit_equipment_host_choice(A, PriorityResponse { request, option })
            .unwrap()
        else {
            panic!("expected signed Equip costs");
        };
        assert!(duel.observe(B).unwrap().equipment_cost_request().is_none());
        let choice = duel
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind
                    == if exhaust {
                        equipment::SELECT_EQUIPMENT_EXHAUST
                    } else {
                        equipment::SELECT_EQUIPMENT_POWER
                    }
            })
            .unwrap()
            .try_into()
            .unwrap();
        let id = duel
            .submit_equipment_cost(
                A,
                crate::spells::SpellTargetResponse {
                    request,
                    options: &[choice],
                },
            )
            .unwrap();
        assert_eq!(
            duel.resources.amount(A, power),
            Some(u32::from(funded && exhaust))
        );
        assert_eq!(
            duel.orientation(host),
            Some(if exhaust {
                Orientation::Exhausted
            } else {
                Orientation::Ready
            })
        );
        assert_eq!(duel.derived_stat(host, might), Some(printed));
        resolve_activation(&mut duel, id);
        assert_eq!(duel.derived_stat(host, might), Some(printed + 3));
        assert_eq!(duel.has_keyword(host, ganking), Some(true));
    }
}

fn priority(duel: &mut Duel<'_, Xoshiro256PlusPlus>) -> PriorityPrompt {
    if !duel.pending_triggers().is_empty()
        && duel.turn().priority().window() != Window::PlacingTriggers
    {
        duel.begin_trigger_placement().unwrap();
    }
    duel.open_priority(|_, _| RouteRule::default(), &[])
        .unwrap()
}

fn trigger_chain(submission: TriggerTargetSubmission) -> ChainId {
    let TriggerTargetSubmission::Finished {
        chain: Some(id), ..
    } = submission
    else {
        panic!("expected announced trigger, got {submission:?}");
    };
    id
}

fn resolve_trigger_vm(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    while let Window::SpellPriority(actor) = duel.turn().priority().window() {
        duel.pass(actor).unwrap();
    }
    assert_eq!(duel.turn().priority().window(), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

#[test]
#[ignore = "requires signed V136 Mordekaiser Dominating"]
fn v136_mordekaiser_declares_board_target_before_private_discard_payment() {
    use crate::triggers::target_ballot::TriggerTargetResponse;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let own_trash = zones.owned(A, SeatZone::Trash).unwrap();
    let enemy_trash = zones.owned(B, SeatZone::Trash).unwrap();
    let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
    let morde = place(&mut duel, "riftbound:mordekaiser-dominating", A, hand);
    let donor = place(&mut duel, "riftbound:veteran-poro", A, hand);
    let victim = place(&mut duel, "riftbound:guardian-angel", B, enemy_base);
    duel.resources
        .set(A, duel.rules.runes.energy(), 20)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 8)
            .unwrap();
    }
    let id = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: morde,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    assert!(matches!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::CleaningUp {
            entered: Some(_),
            ..
        }
    ));
    let PriorityPrompt::TriggerFee { request, actor: A } = priority(&mut duel) else {
        panic!("expected pay or decline for Mordekaiser");
    };
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(target)) = duel
        .submit_trigger_fee(A, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("expected public target");
    };
    let option = choose_subject(&duel, A, victim);
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerObjectFee { request, actor: A }) =
        duel.submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: target.request,
                option,
            },
        )
        .unwrap()
    else {
        panic!("expected private physical cost");
    };
    assert_eq!(duel.world().locate(donor.entity).unwrap().zone, hand);
    assert!(duel.observe(B).unwrap().trigger_fee_request().is_none());
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let option = choose_subject(&duel, A, donor);
    assert!(
        duel.submit_trigger_object_fee(B, PriorityResponse { request, option })
            .is_err()
    );
    let effect = trigger_chain(
        duel.submit_trigger_object_fee(A, PriorityResponse { request, option })
            .unwrap(),
    );
    assert_eq!(duel.world().locate(donor.entity).unwrap().zone, own_trash);
    assert_eq!(duel.entity_zone(victim), Some(enemy_base));
    resolve_trigger_vm(&mut duel, effect);
    assert_eq!(duel.finish_chain_cleanup(effect).unwrap(), Window::Main(A));
    assert!(
        duel.turn
            .priority()
            .chain()
            .iter()
            .all(|entry| entry.id != id)
    );
    assert_eq!(
        duel.world().locate(victim.entity).unwrap().zone,
        enemy_trash
    );
}

#[test]
#[ignore = "requires signed V136 Ziggs Explosive and Bomb"]
fn v136_ziggs_places_bomb_on_hostile_battlefield_and_cascades_local_deathknells() {
    use crate::triggers::target_ballot::TriggerTargetResponse;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let field = zones.fields[0];
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let ziggs = place(&mut duel, "riftbound:ziggs-explosive", A, base);
    let enemy = place(&mut duel, "riftbound:tryndamere-barbarian", B, field);
    let energy = duel.rules.runes.energy();
    duel.resources.set(A, energy, 1).unwrap();
    let option = duel
        .discover_gear_activations(A)
        .unwrap()
        .into_iter()
        .find(|candidate| candidate.source == ziggs)
        .unwrap();
    let PrioritySubmission::Activation(id) = duel.select_gear_activation(option).unwrap() else {
        panic!("expected paid native Bomb producer");
    };
    assert_eq!(duel.resources.amount(A, energy), Some(0));
    assert_eq!(duel.orientation(ziggs), Some(Orientation::Exhausted));
    resolve_trigger_vm(&mut duel, id);
    assert_eq!(
        duel.finish_chain_cleanup(id).unwrap(),
        Window::CleaningUp(id)
    );
    let view = duel.observe(A).unwrap();
    let (request, choices) = view.token_destination().unwrap();
    assert!(!choices.contains(&base));
    let option = choices
        .iter()
        .position(|&candidate| candidate == field)
        .unwrap()
        .try_into()
        .unwrap();
    let Window::ReadyToResolve(token_id) = duel
        .submit_token_destination(A, token_play::TokenDestinationResponse { request, option })
        .unwrap()
    else {
        panic!("expected queued Gear entry");
    };
    let ChainProgress::CleaningUp {
        entered: Some(token),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("expected resolved Bomb");
    };
    duel.finish_chain_cleanup(token_id).unwrap();
    assert_eq!(duel.entity_zone(token.object), Some(field));
    assert_eq!(duel.orientation(token.object), Some(Orientation::Ready));
    let peer = place(&mut duel, "riftbound:bomb", A, field);
    let sentinel = place(&mut duel, "riftbound:bomb", A, zones.fields[1]);
    destroy(&mut duel, A, vec![token.object]);
    assert!(!duel.is_live(token.object));
    let PriorityPrompt::TriggerTarget(ballot) = priority(&mut duel) else {
        panic!("expected local enemy for Bomb deathknell");
    };
    let option = choose_subject(&duel, A, enemy);
    let id = trigger_chain(
        duel.submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: ballot.request,
                option,
            },
        )
        .unwrap(),
    );
    resolve_trigger_vm(&mut duel, id);
    assert!(!duel.is_live(peer));
    assert_eq!(duel.entity_zone(sentinel), Some(zones.fields[1]));
    assert_eq!(
        duel.counter(enemy, duel.rules.combat.damage_counter()),
        Some(2)
    );
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].origin.source, peer);
}

#[test]
#[ignore = "requires signed V136 Ziggs Explosive"]
fn v136_ziggs_defend_kills_only_controlled_gear_as_an_untargeted_fee() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let field = zones.fields[0];
    let own_base = zones.owned(A, SeatZone::Base).unwrap();
    let own_trash = zones.owned(A, SeatZone::Trash).unwrap();
    let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
    let ziggs = place(&mut duel, "riftbound:ziggs-explosive", A, field);
    let payment = place(&mut duel, "riftbound:guardian-angel", A, own_base);
    let other = place(&mut duel, "riftbound:guardian-angel", B, enemy_base);
    let _attacker = place(&mut duel, "riftbound:veteran-poro", B, enemy_base);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(0, 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: B,
                destination: field,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[0], routes).unwrap() else {
        panic!("expected challenged battlefield");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let printed = duel.derived_stat(ziggs, might).unwrap();
    let PriorityPrompt::TriggerFee { request, actor: A } = priority(&mut duel) else {
        panic!("expected defend fee");
    };
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerObjectFee { request, actor: A }) =
        duel.submit_trigger_fee(A, PriorityResponse { request, option: 0 })
            .unwrap()
    else {
        panic!("expected one untargeted Gear payment");
    };
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
    let option = choose_subject(&duel, A, payment);
    let id = trigger_chain(
        duel.submit_trigger_object_fee(A, PriorityResponse { request, option })
            .unwrap(),
    );
    assert_eq!(duel.world().locate(payment.entity).unwrap().zone, own_trash);
    assert_eq!(duel.entity_zone(other), Some(enemy_base));
    assert_eq!(duel.derived_stat(ziggs, might), Some(printed));
    resolve_trigger_vm(&mut duel, id);
    duel.finish_chain_cleanup(id).unwrap();
    assert_eq!(duel.derived_stat(ziggs, might), Some(printed + 2));
}

#[test]
#[ignore = "requires signed V136 The Boss"]
fn v136_the_boss_spends_power_and_the_casualtys_buff_then_readies_on_conquer() {
    use crate::{
        battlefield_effects::ReplacementKind,
        combat::{AssignmentRules, CombatProgress},
        combat_apply::OrdinaryCombat,
    };

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/shanghai-04.json"
        ),
    );
    let zones = duel.zones();
    let legends = zones.owned(A, SeatZone::Legend).unwrap();
    let boss = duel.zone_members(legends).unwrap()[0];
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let field = zones.fields[0];
    let home_field = zones.fields[1];
    let unit = place(&mut duel, "riftbound:veteran-poro", A, base);
    let foe = place(&mut duel, "riftbound:tryndamere-barbarian", B, field);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let printed = duel.derived_stat(unit, might).unwrap();
    let buff = pack_symbol(duel.pack, "counter", "buff").unwrap();
    let power = duel.rules.runes.power(RuneDomain::Order);
    duel.resources.set(A, power, 1).unwrap();
    duel.add_counters(
        Origin {
            actor: A,
            source: boss,
            chain_item: None,
        },
        &[unit],
        buff,
        1,
    )
    .unwrap();
    assert_eq!(duel.derived_stat(unit, might), Some(printed + 1));
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: field,
            },
            routes,
        )
        .unwrap();
    let MoveCommit::Applied(moved) = duel.commit_move(&mut movement, &[0], routes).unwrap() else {
        panic!("expected ordinary move to enemy");
    };
    duel.capture_moved(moved).unwrap();
    assert!(duel.open_move_showdown(moved, false).unwrap());
    assert_eq!(duel.pass(A).unwrap(), Window::ShowdownFocus(B));
    assert_eq!(duel.pass(B).unwrap(), Window::FinishShowdown);
    let rules = AssignmentRules::default();
    let roster = duel.combat_roster().unwrap();
    let mut assignment = duel.prepare_combat_assignment(rules).unwrap();
    let CombatProgress::Resolved(outcome) = assignment.advance().unwrap() else {
        panic!("one Unit per side has forced assignments");
    };
    let input = CombatInput {
        showdown: ShowdownStart {
            battlefield: field,
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        },
        roster: &roster,
        outcome,
        rules,
    };
    assert!(duel.apply_combat(input, &OrdinaryCombat).is_err());
    let PriorityPrompt::CombatDeathReplacement { request, actor: A } = priority(&mut duel) else {
        panic!("expected optional recall after casualty assignment");
    };
    assert_eq!(duel.entity_zone(unit), Some(field));
    assert_eq!(duel.orientation(boss), Some(Orientation::Ready));
    assert_eq!(duel.counter(unit, buff), Some(1));
    assert_eq!(duel.resources.amount(A, power), Some(1));
    assert!(duel.observe(B).unwrap().death_replacement().is_none());
    let mut declined = duel.clone();
    for (game, acceptance) in [(&mut duel, true), (&mut declined, false)] {
        let view = game.observe(A).unwrap();
        let (_, offers) = view.death_replacement().unwrap();
        assert_eq!(offers.len(), 2);
        let option = offers
            .iter()
            .position(|offer| {
                offer.kind
                    == if acceptance {
                        ReplacementKind::LegendRecall
                    } else {
                        ReplacementKind::DeclineLegendRecall
                    }
            })
            .unwrap()
            .try_into()
            .unwrap();
        game.submit_combat_death_replacement(A, PriorityResponse { request, option })
            .unwrap();
        let receipt = game.apply_combat(input, &OrdinaryCombat).unwrap();
        game.capture_combat_deaths(&receipt).unwrap();
        assert_eq!(receipt.deaths.len(), usize::from(!acceptance));
        assert_eq!(game.entity_zone(foe), Some(field));
        assert_eq!(
            game.resources.amount(A, power),
            Some(u32::from(!acceptance))
        );
        assert_eq!(
            game.orientation(boss),
            Some(if acceptance {
                Orientation::Exhausted
            } else {
                Orientation::Ready
            })
        );
        if acceptance {
            assert_eq!(game.entity_zone(unit), Some(base));
            assert_eq!(game.orientation(unit), Some(Orientation::Exhausted));
            assert_eq!(game.counter(unit, buff), Some(0));
            assert_eq!(
                game.counter(unit, game.rules.combat.damage_counter()),
                Some(0)
            );
            assert_eq!(game.derived_stat(unit, might), Some(printed));
        } else {
            assert_eq!(
                game.world().locate(unit.entity).unwrap().zone,
                zones.owned(A, SeatZone::Trash).unwrap()
            );
        }
        game.combat_victory(&receipt).unwrap();
        game.update_showdown_control().unwrap();
        game.finish_showdown().unwrap();
    }
    duel.fields[1].controller = Some(A);
    duel.sync_site_controllers();
    duel.score(
        BattlefieldScore {
            actor: A,
            site: home_field,
            kind: UnitScoringKind::Conquer,
        },
        ScorePolicy {
            threshold: duel.threshold,
            battlefield_prevented: false,
            point_gain_prevented: false,
            replace_point_with_draw: None,
        },
    )
    .unwrap();
    resolve_all_deathknells(&mut duel, A, 1);
    assert_eq!(duel.orientation(boss), Some(Orientation::Ready));
}

#[test]
#[ignore = "requires signed V136 Call to Glory"]
fn v136_call_to_glory_elects_a_buff_before_targets_keeps_deflect_and_settles_lethal_cost() {
    use crate::spells::SpellTargetResponse;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (pay, lethal) in [(false, false), (true, false), (true, true)] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let zones = duel.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let hand = zones.owned(A, SeatZone::Hand).unwrap();
        let trash = zones.owned(A, SeatZone::Trash).unwrap();
        let enemy_base = zones.owned(B, SeatZone::Base).unwrap();
        let source = place(&mut duel, "riftbound:call-to-glory", A, hand);
        let ally = place(&mut duel, "riftbound:veteran-poro", A, base);
        let enemy = place(&mut duel, "riftbound:pouty-poro", B, enemy_base);
        let buff = pack_symbol(duel.pack, "counter", "buff").unwrap();
        let might = pack_symbol(duel.pack, "stat", "might").unwrap();
        let damage = duel.rules.combat.damage_counter();
        let hero_might = duel.derived_stat(ally, might).unwrap();
        let origin = Origin {
            actor: A,
            source,
            chain_item: None,
        };
        duel.add_counters(origin, &[ally, enemy], buff, 1).unwrap();
        if lethal {
            duel.facts.set_counter(ally, damage, hero_might);
        }
        let enemy_might = duel.derived_stat(enemy, might).unwrap();
        let energy = duel.rules.runes.energy();
        let power = duel.rules.runes.power(RuneDomain::Order);
        duel.resources
            .set(A, energy, if pay { 0 } else { 3 })
            .unwrap();
        duel.resources.set(A, power, 1).unwrap();
        let PrioritySubmission::SpellBuff(request) = choose_visible_spell(&mut duel, A, source)
        else {
            panic!("expected donor before any target");
        };
        let ours = duel.observe(A).unwrap();
        assert_eq!(ours.candidates().unwrap().len(), 1);
        assert_eq!(
            ours.choice_schema(),
            Some(ChoiceSchema::Set {
                min: u16::from(pay),
                max: 1
            })
        );
        assert!(duel.observe(B).unwrap().spell_buff_request().is_none());
        assert!(
            duel.submit_spell_buff(
                B,
                SpellTargetResponse {
                    request,
                    options: &[0]
                }
            )
            .is_err()
        );
        let selected = if pay {
            &[choose_subject(&duel, A, ally)][..]
        } else {
            &[][..]
        };
        let PrioritySubmission::SpellTarget(request) = duel
            .submit_spell_buff(
                A,
                SpellTargetResponse {
                    request,
                    options: selected,
                },
            )
            .unwrap()
        else {
            panic!("expected Deflect-aware ordinary target");
        };
        assert_eq!(duel.counter(ally, buff), Some(1));
        let option = choose_subject(&duel, A, enemy);
        let view = duel.observe(A).unwrap();
        assert_eq!(view.candidates().unwrap()[usize::from(option)].cost_ref, 1);
        let id = duel
            .submit_spell_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[option],
                },
            )
            .unwrap();
        assert_eq!(duel.resources.amount(A, power), Some(0));
        assert_eq!(duel.resources.amount(A, energy), Some(0));
        if lethal {
            assert_eq!(duel.world().locate(ally.entity).unwrap().zone, trash);
        } else {
            assert_eq!(duel.counter(ally, buff), Some(i32::from(!pay)));
        }
        assert_eq!(duel.counter(enemy, buff), Some(1));
        resolve_trigger_vm(&mut duel, id);
        duel.finish_chain_cleanup(id).unwrap();
        assert_eq!(duel.derived_stat(enemy, might), Some(enemy_might + 3));
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_005_equip_exhausts_the_selected_unit_independently_of_its_host() {
    use sha2::{Digest, Sha256};

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let other = duel.zones().owned(B, SeatZone::Base).unwrap();
    let host = place(&mut duel, "riftbound:veteran-poro", A, base);
    let payer = place(&mut duel, "riftbound:pit-rookie", A, base);
    let enemy = place(&mut duel, "riftbound:pit-rookie", B, other);
    let gear = place(&mut duel, "riftbound:blade-of-the-exile", A, base);
    let might = pack_symbol(duel.pack, "stat", "might").unwrap();
    let printed = duel.derived_stat(host, might).unwrap();
    let activation = duel
        .discover_gear_activations(A)
        .unwrap()
        .into_iter()
        .find(|a| a.source == gear)
        .unwrap();
    let payers = |host| {
        duel.equip_prices(activation, host, false)
            .unwrap()
            .unwrap()
            .into_iter()
            .filter_map(|price| match price {
                gear_activations::EquipPrice::Exhaust(unit) => Some(unit),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    // These three signed packs still contain the old filter bound to host.
    if matches!(
        format!("{:x}", Sha256::digest(&bytes[..])).as_str(),
        "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
            | "e0c68a1d63a4d1262b54bf38b156037392967efa8746250c9f7412f74014744e"
            | "588ca7dbbe3fa487b72980bb571ee3b38947127dbc535befb314b9b9e7518950"
    ) {
        assert_eq!(payers(host), [host]);
        assert_eq!(payers(payer), [payer]);
        return;
    }
    assert_eq!(payers(host), [host, payer]);
    assert_eq!(payers(payer), [host, payer]);
    let PrioritySubmission::EquipmentHost(request) =
        duel.select_gear_activation(activation).unwrap()
    else {
        panic!("missing host")
    };
    let option = choose_subject(&duel, A, host);
    let PrioritySubmission::EquipmentCost(request) = duel
        .submit_equipment_host_choice(A, PriorityResponse { request, option })
        .unwrap()
    else {
        panic!("missing cost")
    };
    let payment = choose_subject(&duel, A, payer);
    let id = duel
        .submit_equipment_cost(
            A,
            crate::spells::SpellTargetResponse {
                request,
                options: &[payment],
            },
        )
        .unwrap();
    assert_eq!(duel.orientation(payer), Some(Orientation::Exhausted));
    assert_eq!(duel.orientation(host), Some(Orientation::Ready));
    assert_eq!(duel.orientation(enemy), Some(Orientation::Ready));
    resolve_activation(&mut duel, id);
    assert_eq!(duel.derived_stat(host, might), Some(printed + 3));
    assert!(
        duel.equip_prices(activation, payer, false)
            .unwrap()
            .unwrap()
            .iter()
            .all(|p| *p != gear_activations::EquipPrice::Exhaust(payer))
    );
}
