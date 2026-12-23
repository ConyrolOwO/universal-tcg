use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::spells::{ChainSpellStage, SPELL_REPEAT_PAY_ACTION};
use crate::{
    resources::{RuneDomain, printed_box},
    spells::SpellTargetResponse,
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

fn fund(duel: &mut Duel<'_, Xoshiro256PlusPlus>) {
    duel.resources
        .set(A, duel.rules.runes.energy(), 12)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(A, duel.rules.runes.power(domain), 6)
            .unwrap();
    }
}

fn start_observer(duel: &mut Duel<'_, Xoshiro256PlusPlus>, donor: EntityRef) -> ChainId {
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].donor, donor);
    duel.begin_trigger_placement().unwrap();
    let id = duel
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
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(A)
    );
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    id
}

#[test]
#[ignore = "requires the focused V136 cost and discard cards at TCG_RIFTBOUND_V136_PACK"]
fn v136_patched_porobot_uses_the_unit_route_and_retains_both_live_types() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let site = duel
        .battlefield_sources()
        .find(|site| {
            let definition = duel.world().resolve_entity(site.card).unwrap().definition;
            let card = &pack.body.cards[definition.0 as usize];
            pack.body.strings[card.card_id.to_native() as usize].as_str()
                == "riftbound:ornn-s-forge"
        })
        .unwrap()
        .site;
    duel.fields
        .iter_mut()
        .find(|field| field.site == site)
        .unwrap()
        .controller = Some(A);
    duel.sync_site_controllers();
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let pit_crew = place(&mut duel, "riftbound:pit-crew", A, site);
    let porobot = place(&mut duel, "riftbound:patched-porobot", A, hand);
    let gear = place(&mut duel, "riftbound:mask-of-foresight", A, hand);
    fund(&mut duel);

    let source_cost = |duel: &Duel<'_, Xoshiro256PlusPlus>, source: EntityRef| {
        let definition = duel.world().resolve_entity(source).unwrap().definition;
        printed_box(pack.body, definition).unwrap().energy
    };
    let play = |duel: &mut Duel<'_, Xoshiro256PlusPlus>, source, price| {
        let energy = duel.rules.runes.energy();
        let before = duel.resources.amount(A, energy).unwrap();
        let id = duel
            .deploy(DeploymentChoice {
                actor: A,
                source,
                destination: base,
                accelerate: false,
            })
            .unwrap();
        assert_eq!(duel.resources.amount(A, energy), Some(before - price));
        if duel.turn.priority().window() == Window::SpellPriority(A) {
            assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
            assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
        }
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("the played permanent must enter");
        };
        entered
    };
    let cost = source_cost(&duel, porobot);
    let entered = play(&mut duel, porobot, cost);
    assert_eq!(entered.kind, DeploymentKind::Unit);
    for name in ["unit", "gear"] {
        let card_type = pack_symbol(pack.body, "card_type", name).unwrap();
        assert_eq!(
            duel.view().has_card_type(entered.object, card_type),
            Some(true)
        );
    }
    let trigger = start_observer(&mut duel, entered.object);
    duel.advance_effect(64).unwrap();
    duel.finish_chain_cleanup(trigger).unwrap();

    let cost = source_cost(&duel, gear);
    assert_eq!(play(&mut duel, gear, cost).kind, DeploymentKind::Gear);
    assert_eq!(duel.pending_triggers().len(), 1);
    assert_eq!(duel.pending_triggers()[0].donor, pit_crew);
}

#[test]
#[ignore = "requires the focused V136 cost and discard cards at TCG_RIFTBOUND_V136_PACK"]
fn v136_astral_heron_grants_only_one_live_location_discount() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for at_battlefield in [false, true] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let field = duel.zones().fields[0];
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let heron = place(
            &mut duel,
            "riftbound:astral-heron",
            A,
            if at_battlefield { field } else { base },
        );
        let first = place(&mut duel, "riftbound:watchful-sentry", A, hand);
        fund(&mut duel);
        let play = |duel: &mut Duel<'_, Xoshiro256PlusPlus>, source| {
            let id = duel
                .deploy(DeploymentChoice {
                    actor: A,
                    source,
                    destination: base,
                    accelerate: false,
                })
                .unwrap();
            assert!(matches!(
                duel.begin_chain_resolution(FIZZLE).unwrap(),
                ChainProgress::CleaningUp {
                    entered: Some(_),
                    ..
                }
            ));
            id
        };
        let id = play(&mut duel, first);
        if at_battlefield {
            let trigger = start_observer(&mut duel, heron);
            assert_eq!(
                duel.advance_effect(64).unwrap(),
                ChainProgress::CleaningUp {
                    id: trigger,
                    entered: None
                }
            );
            assert_eq!(duel.finish_chain_cleanup(trigger).unwrap(), Window::Main(A));
        } else {
            assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        }
        let mut accelerated = duel.clone();
        let watcher = place(
            &mut accelerated,
            "riftbound:thousand-tailed-watcher",
            A,
            hand,
        );
        let watcher_box = printed_box(
            pack.body,
            accelerated
                .world()
                .resolve_entity(watcher)
                .unwrap()
                .definition,
        )
        .unwrap();
        fund(&mut accelerated);
        accelerated
            .deploy(DeploymentChoice {
                actor: A,
                source: watcher,
                destination: base,
                accelerate: true,
            })
            .unwrap();
        let energy = accelerated.rules.runes.energy();
        let mind = accelerated.rules.runes.power(RuneDomain::Mind);
        let discount = 2 * u32::from(at_battlefield);
        assert_eq!(
            accelerated.resources.amount(A, energy),
            Some(12 - (watcher_box.energy + 1).saturating_sub(discount))
        );
        assert_eq!(
            accelerated.resources.amount(A, mind),
            Some(6 - (watcher_box.power.total() + 1).saturating_sub(discount))
        );
        for discount in [u32::from(at_battlefield) * 2, 0] {
            let source = place(&mut duel, "riftbound:apprentice-smith", A, hand);
            fund(&mut duel);
            let printed = duel.world().resolve_entity(source).unwrap().definition;
            let printed = printed_box(pack.body, printed).unwrap();
            let energy = duel.rules.runes.energy();
            let paid = play(&mut duel, source);
            assert_eq!(
                duel.resources.amount(A, energy),
                Some(12 - printed.energy.saturating_sub(discount))
            );
            assert_eq!(duel.finish_chain_cleanup(paid).unwrap(), Window::Main(A));
        }
    }
}

#[test]
#[ignore = "requires the focused V136 cost and discard cards at TCG_RIFTBOUND_V136_PACK"]
fn v136_board_activations_authenticate_their_unit_exhaust_payment() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let resolve = |duel: &mut Duel<'_, Xoshiro256PlusPlus>, id| {
        assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(id));
        assert_eq!(
            duel.begin_chain_resolution(FIZZLE).unwrap(),
            ChainProgress::Effect(Progress::Running)
        );
        assert_eq!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::CleaningUp { id, entered: None }
        );
        assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    };
    let offer = |duel: &Duel<'_, Xoshiro256PlusPlus>, source| {
        duel.discover_gear_activations(A)
            .unwrap()
            .into_iter()
            .find(|option| option.source == source)
    };
    let choose = |duel: &Duel<'_, Xoshiro256PlusPlus>, kind, source| {
        duel.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == kind
                    && candidate.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(source)
            })
            .unwrap() as u16
    };
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let bloom = place(&mut duel, "riftbound:invigorating-bloom", A, base);
    let donor = place(&mut duel, "riftbound:blitzcrank-impassive", A, base);
    let weak = place(&mut duel, "riftbound:lonely-poro", A, base);
    duel.entry
        .world
        .set_orientation(donor.entity, EXHAUSTED)
        .unwrap();
    assert!(offer(&duel, bloom).is_none());
    duel.entry
        .world
        .set_orientation(donor.entity, READY)
        .unwrap();
    let PrioritySubmission::EquipmentCost(request) = duel
        .select_gear_activation(offer(&duel, bloom).unwrap())
        .unwrap()
    else {
        panic!("Bloom requires a separate friendly Unit exhaust payment");
    };
    assert!(duel.observe(B).unwrap().candidates().is_none());
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
    let donor_option = choose(&duel, SELECT_ACTIVATION_EXHAUST_COST, donor);
    let hand_before = duel.world().members(hand).unwrap().len();
    let id = duel
        .submit_equipment_cost(
            A,
            SpellTargetResponse {
                request,
                options: &[donor_option],
            },
        )
        .unwrap();
    for exhausted in [bloom, donor] {
        assert_eq!(
            duel.world().resolve_entity(exhausted).unwrap().orientation,
            EXHAUSTED
        );
    }
    assert_eq!(
        duel.world().resolve_entity(weak).unwrap().orientation,
        READY
    );
    resolve(&mut duel, id);
    assert_eq!(duel.world().members(hand).unwrap().len(), hand_before + 1);

    let riven = place(&mut duel, "riftbound:riven-deserter", A, base);
    duel.entry
        .world
        .set_orientation(riven.entity, EXHAUSTED)
        .unwrap();
    assert!(offer(&duel, riven).is_some());
    duel.entry
        .world
        .set_orientation(riven.entity, READY)
        .unwrap();
    let PrioritySubmission::EquipmentHost(request) = duel
        .select_gear_activation(offer(&duel, riven).unwrap())
        .unwrap()
    else {
        panic!("Riven must declare its recipient before paying for the activation");
    };
    let target = choose(&duel, SELECT_ACTIVATION_TARGET, riven);
    let PrioritySubmission::EquipmentCost(request) = duel
        .submit_equipment_host_choice(
            A,
            PriorityResponse {
                request,
                option: target,
            },
        )
        .unwrap()
    else {
        panic!("Riven can pay by exhausting a friendly Unit");
    };
    let donor_option = choose(&duel, SELECT_ACTIVATION_EXHAUST_COST, riven);
    let id = duel
        .submit_equipment_cost(
            A,
            SpellTargetResponse {
                request,
                options: &[donor_option],
            },
        )
        .unwrap();
    assert_eq!(
        duel.world().resolve_entity(riven).unwrap().orientation,
        EXHAUSTED
    );
    resolve(&mut duel, id);
    assert_eq!(
        duel.world().resolve_entity(riven).unwrap().orientation,
        READY
    );
    assert!(offer(&duel, riven).is_none());
}

#[test]
#[ignore = "requires the focused V136 cost and discard cards at TCG_RIFTBOUND_V136_PACK"]
fn v136_hwei_branches_on_the_exact_private_discard() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for card in [
        "riftbound:discipline",
        "riftbound:veteran-poro",
        "riftbound:warmog-s-armor",
    ] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let field = duel.zones().fields[0];
        let runes = duel.zones().owned(A, SeatZone::Runes).unwrap();
        let hwei = place(&mut duel, "riftbound:hwei-brooding-painter", A, base);
        let discarded = place(&mut duel, card, A, hand);
        let rune = place(&mut duel, "riftbound:order-rune", A, runes);
        duel.entry
            .world
            .set_orientation(rune.entity, EXHAUSTED)
            .unwrap();
        duel.fields[0].controller = Some(A);
        duel.sync_site_controllers();
        duel.relocate_units(
            A,
            [VmMoveRoute {
                entity: hwei,
                destination: field,
            }],
        )
        .unwrap();
        let id = start_observer(&mut duel, hwei);
        let might = pack_symbol(pack.body, "stat", "might").unwrap();
        let before_might = duel.derived_stat(hwei, might).unwrap();
        let before_hand = duel.world().members(hand).unwrap().len();
        assert!(matches!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        let target_option = |duel: &Duel<'_, Xoshiro256PlusPlus>, target| {
            duel.observe(A)
                .unwrap()
                .candidates()
                .unwrap()
                .iter()
                .position(|candidate| {
                    candidate.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(target)
                })
                .unwrap() as u16
        };
        let view = duel.observe(A).unwrap();
        let request = view.hand_selection_request().unwrap();
        assert!(duel.observe(B).unwrap().candidates().is_none());
        let options = [target_option(&duel, discarded)];
        let selection = || SpellTargetResponse {
            request,
            options: &options,
        };
        assert!(duel.submit_hand_selection(B, selection()).is_err());
        let mut progress = duel.submit_hand_selection(A, selection()).unwrap();
        if progress == ChainProgress::Effect(Progress::Running) {
            progress = duel.advance_effect(64).unwrap();
        }
        if card == "riftbound:warmog-s-armor" {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let view = duel.observe(A).unwrap();
            assert_eq!(
                view.choice_schema(),
                Some(ChoiceSchema::Set { min: 0, max: 1 })
            );
            let request = view.ready_runes_request().unwrap();
            let option = target_option(&duel, rune);
            progress = duel
                .submit_ready_runes(
                    A,
                    SpellTargetResponse {
                        request,
                        options: &[option],
                    },
                )
                .unwrap();
            if progress == ChainProgress::Effect(Progress::Running) {
                progress = duel.advance_effect(64).unwrap();
            }
            assert_eq!(
                duel.world().resolve_entity(rune).unwrap().orientation,
                READY
            );
        }
        assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
        let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
        assert_eq!(duel.world().locate(discarded.entity).unwrap().zone, trash);
        assert_eq!(
            duel.world().members(hand).unwrap().len(),
            before_hand + usize::from(card == "riftbound:discipline")
        );
        assert_eq!(
            duel.derived_stat(hwei, might),
            Some(before_might + i32::from(card == "riftbound:veteran-poro") * 3)
        );
    }
}

#[test]
#[ignore = "requires the focused V136 cost and discard cards at TCG_RIFTBOUND_V136_PACK"]
fn v136_hard_bargain_pays_each_declared_spell_independently() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (double_target, add_energy) in [(false, false), (true, false), (false, true)] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let own = duel.zones().owned(A, SeatZone::Base).unwrap();
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let other_hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
        let target = place(&mut duel, "riftbound:watchful-sentry", A, own);
        let first = place(&mut duel, "riftbound:discipline", A, hand);
        let lower = place(&mut duel, "riftbound:discipline", B, other_hand);
        let upper = place(&mut duel, "riftbound:discipline", B, other_hand);
        let bargain = place(&mut duel, "riftbound:hard-bargain", A, hand);
        fund(&mut duel);
        let energy = duel.rules.runes.energy();
        duel.resources.set(B, energy, 8).unwrap();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(B, duel.rules.runes.power(domain), 4)
                .unwrap();
        }
        let cast = |duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor, source| {
            duel.cast(SpellChoice {
                actor,
                source,
                targets: &[vec![target]],
                chain_target: None,
            })
            .unwrap()
        };
        cast(&mut duel, A, first);
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        let lower_id = cast(&mut duel, B, lower);
        let upper_id = cast(&mut duel, B, upper);
        let conduit = add_energy.then(|| {
            let base = duel.zones().owned(B, SeatZone::Base).unwrap();
            place(&mut duel, "riftbound:energy-conduit", B, base)
        });
        assert_eq!(submit_pass(&mut duel, B), Window::SpellPriority(A));
        let response_for = |duel: &Duel<'_, Xoshiro256PlusPlus>,
                            actor: SeatId,
                            request,
                            kind: Option<u16>,
                            subject: Option<tcg_core::EntityId>| {
            let view = duel.observe(actor).unwrap();
            let index = view
                .candidates()
                .unwrap()
                .iter()
                .position(|candidate| {
                    kind.is_none_or(|kind| candidate.kind == kind)
                        && subject.is_none_or(|entity| {
                            candidate
                                .subject
                                .and_then(|handle| {
                                    duel.entry.observers[usize::from(actor.index())]
                                        .resolve_handle(duel.world(), handle)
                                })
                                .is_some_and(|object| object.entity == entity)
                        })
                })
                .unwrap();
            PriorityResponse {
                request,
                option: index.try_into().unwrap(),
            }
        };
        let PrioritySubmission::ChainSpell(repeat) = choose_visible_spell(&mut duel, A, bargain)
        else {
            panic!("the signed Repeat election precedes target selection");
        };
        assert_eq!(
            duel.observe(A).unwrap().chain_spell_request(),
            Some((repeat, ChainSpellStage::Repeat))
        );
        let fee = response_for(&duel, A, repeat, Some(SPELL_REPEAT_PAY_ACTION), None);
        let PrioritySubmission::ChainSpell(request) = duel.submit_chain_spell(A, fee).unwrap()
        else {
            panic!("Repeat still requires the first counter target");
        };
        let chosen = response_for(&duel, A, request, None, Some(upper.entity));
        let PrioritySubmission::ChainSpell(request) = duel.submit_chain_spell(A, chosen).unwrap()
        else {
            panic!("Repeat obtains its own independently chosen target");
        };
        let second = if double_target { upper } else { lower };
        let chosen = response_for(&duel, A, request, None, Some(second.entity));
        let PrioritySubmission::Spell(id) = duel.submit_chain_spell(A, chosen).unwrap() else {
            panic!("the two locked targets share one paid spell");
        };
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
        assert_eq!(
            duel.begin_chain_resolution(FIZZLE).unwrap(),
            ChainProgress::Effect(Progress::Running)
        );
        if add_energy {
            duel.resources.set(B, energy, 1).unwrap();
        }
        let funds = duel.resources.amount(B, energy).unwrap();
        assert!(matches!(
            duel.advance_effect(64).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        assert!(duel.observe(A).unwrap().counter_energy_request().is_none());
        let mut request = duel.observe(B).unwrap().counter_energy_request().unwrap();
        if let Some(conduit) = conduit {
            assert!(
                duel.observe(B)
                    .unwrap()
                    .candidates()
                    .unwrap()
                    .iter()
                    .all(|candidate| candidate.kind != PAY_COUNTER_ENERGY)
            );
            let add = response_for(
                &duel,
                B,
                request,
                Some(ADD_COUNTER_ENERGY),
                Some(conduit.entity),
            );
            assert!(matches!(
                duel.submit_counter_energy(B, add).unwrap(),
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            assert_eq!(
                duel.world().resolve_entity(conduit).unwrap().orientation,
                EXHAUSTED
            );
            assert_eq!(duel.resources.amount(B, energy), Some(funds + 1));
            request = duel.observe(B).unwrap().counter_energy_request().unwrap();
        }
        let kind = if double_target {
            DECLINE_COUNTER_ENERGY
        } else {
            PAY_COUNTER_ENERGY
        };
        let response = response_for(&duel, B, request, Some(kind), Some(upper.entity));
        assert!(duel.submit_counter_energy(A, response).is_err());
        assert!(matches!(
            duel.submit_counter_energy(B, response).unwrap(),
            ChainProgress::Effect(Progress::Running)
        ));
        let mut cleared = duel.advance_effect(64).unwrap();
        if cleared == ChainProgress::Effect(Progress::Running) {
            cleared = duel.advance_effect(64).unwrap();
        }
        if double_target {
            assert!(duel.observe(B).unwrap().counter_energy_request().is_none());
            assert_eq!(duel.resources.amount(B, energy), Some(funds));
        } else {
            assert!(matches!(
                cleared,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let request = duel.observe(B).unwrap().counter_energy_request().unwrap();
            let decline = response_for(
                &duel,
                B,
                request,
                Some(DECLINE_COUNTER_ENERGY),
                Some(lower.entity),
            );
            cleared = duel.submit_counter_energy(B, decline).unwrap();
            if cleared == ChainProgress::Effect(Progress::Running) {
                cleared = duel.advance_effect(64).unwrap();
            }
            assert_eq!(
                duel.resources.amount(B, energy),
                Some(funds + u32::from(add_energy) - 2)
            );
        }
        assert_eq!(cleared, ChainProgress::CleaningUp { id, entered: None });
        let remaining = if double_target { lower_id } else { upper_id };
        let removed = if double_target { upper_id } else { lower_id };
        assert!(
            duel.turn
                .priority()
                .chain()
                .iter()
                .any(|entry| entry.id == remaining)
        );
        assert!(
            !duel
                .turn
                .priority()
                .chain()
                .iter()
                .any(|entry| entry.id == removed)
        );
    }
}

#[test]
#[ignore = "requires the focused V136 cost and discard cards at TCG_RIFTBOUND_V136_PACK"]
fn v136_ezreal_discards_before_its_two_draws() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
    let base = duel.zones().owned(A, SeatZone::Base).unwrap();
    let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
    let trash = duel.zones().owned(A, SeatZone::Trash).unwrap();
    let ezreal = place(&mut duel, "riftbound:ezreal-prodigy", A, hand);
    let discard = place(&mut duel, "riftbound:incinerate", A, hand);
    fund(&mut duel);
    let played = duel
        .deploy(DeploymentChoice {
            actor: A,
            source: ezreal,
            destination: base,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        id: entry,
        entered: Some(entered),
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("Ezreal must complete a physical play first");
    };
    assert_eq!(entry, played);
    let start = duel.world().members(hand).unwrap().len();
    let id = start_observer(&mut duel, entered.object);
    assert!(matches!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    assert_eq!(duel.world().members(hand).unwrap().len(), start);
    let view = duel.observe(A).unwrap();
    assert!(duel.observe(B).unwrap().hand_selection_request().is_none());
    let request = view.hand_selection_request().unwrap();
    let option = view
        .candidates()
        .unwrap()
        .iter()
        .position(|candidate| {
            candidate
                .subject
                .and_then(|handle| duel.entry.observers[0].resolve_handle(duel.world(), handle))
                == Some(discard)
        })
        .unwrap() as u16;
    let response = SpellTargetResponse {
        request,
        options: &[option],
    };
    let mut progress = duel.submit_hand_selection(A, response).unwrap();
    if progress == ChainProgress::Effect(Progress::Running) {
        progress = duel.advance_effect(64).unwrap();
    }
    assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
    assert_eq!(duel.world().locate(discard.entity).unwrap().zone, trash);
    assert_eq!(duel.world().members(hand).unwrap().len(), start + 1);
}

#[test]
#[ignore = "requires the focused V136 Reckless Innovator at TCG_RIFTBOUND_V136_PACK"]
fn v136_reckless_chooses_before_chain_and_quotes_draw_only_on_resolution() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    for (draw, payable, pay) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        let mut duel = setup_duel_without_abandoned_hall(&pack, DECK);
        let field = duel.zones().fields[0];
        let base = duel.zones().owned(A, SeatZone::Base).unwrap();
        let hand = duel.zones().owned(A, SeatZone::Hand).unwrap();
        let innovator = place(&mut duel, "riftbound:reckless-innovator", A, field);
        let chaos = duel.rules.runes.power(RuneDomain::Chaos);
        duel.resources.set(A, chaos, u32::from(payable)).unwrap();
        duel.set_orientations(A, &[innovator], tcg_ir::vm::Orientation::Exhausted)
            .unwrap();
        assert_eq!(duel.pending_triggers().len(), 1);
        duel.begin_trigger_placement().unwrap();
        let PriorityPrompt::TokenProducer {
            request,
            actor: A,
            paying: false,
        } = duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("choose the mode during placement");
        };
        assert!(duel.observe(B).unwrap().token_producer_request().is_none());
        let TriggerTargetSubmission::Finished {
            chain: Some(id), ..
        } = duel
            .submit_token_producer_mode(
                A,
                PriorityResponse {
                    request,
                    option: u16::from(draw),
                },
            )
            .unwrap()
        else {
            panic!("the selected mode must be locked before responses");
        };
        assert_eq!(duel.resources.amount(A, chaos), Some(u32::from(payable)));
        let before = duel.world().members(hand).unwrap().len();
        let before_base = duel.world().members(base).unwrap().len();
        assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
        assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
        duel.begin_chain_resolution(FIZZLE).unwrap();
        let mut progress = duel.advance_effect(64).unwrap();
        if draw && payable {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let (request, paying) = duel.observe(A).unwrap().token_producer_request().unwrap();
            assert!(paying);
            assert_eq!(duel.world().members(hand).unwrap().len(), before);
            progress = duel
                .submit_token_producer_fee(
                    A,
                    PriorityResponse {
                        request,
                        option: u16::from(!pay),
                    },
                )
                .unwrap();
            if progress == ChainProgress::Effect(Progress::Running) {
                progress = duel.advance_effect(64).unwrap()
            }
        }
        assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
        assert_eq!(
            duel.world().members(hand).unwrap().len(),
            before + usize::from(pay)
        );
        assert_eq!(
            duel.resources.amount(A, chaos),
            Some(u32::from(payable) - u32::from(pay))
        );
        let window = duel.finish_chain_cleanup(id).unwrap();
        if draw {
            assert_eq!(window, Window::Main(A));
            assert_eq!(duel.world().members(base).unwrap().len(), before_base);
        } else {
            let Window::ReadyToResolve(token) = window else {
                panic!("Gold must be queued");
            };
            let ChainProgress::CleaningUp {
                entered: Some(entry),
                ..
            } = duel.begin_chain_resolution(FIZZLE).unwrap()
            else {
                panic!("Gold must enter at base");
            };
            assert_eq!((entry.destination, entry.orientation), (base, EXHAUSTED));
            assert_eq!(duel.finish_chain_cleanup(token).unwrap(), Window::Main(A));
        }
    }
}
