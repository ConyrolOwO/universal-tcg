use tcg_pack::game_pack::PackBytes;

use super::*;
use crate::{
    resources::RuneDomain,
    spells::{SpellObjectResponse, SpellTargetResponse},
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
    let mut duel = setup_duel_without_abandoned_hall(pack, DECK);
    for actor in [A, B] {
        duel.resources
            .set(actor, duel.rules.runes.energy(), 30)
            .unwrap();
        for domain in RuneDomain::ALL {
            duel.resources
                .set(actor, duel.rules.runes.power(domain), 3)
                .unwrap();
        }
    }
    duel
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn owned(duel: &Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, zone: SeatZone) -> ZoneId {
    duel.zones().owned(actor, zone).unwrap()
}

fn cast(duel: &mut Duel<'_, Xoshiro256PlusPlus>, card: &str, target: Option<EntityRef>) -> ChainId {
    let hand = owned(duel, A, SeatZone::Hand);
    let source = place(duel, card, A, hand);
    let selections: Vec<_> = target.into_iter().map(|card| vec![card]).collect();
    duel.cast(SpellChoice {
        actor: A,
        source,
        targets: &selections,
        chain_target: None,
    })
    .unwrap()
}

fn begin(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    let Window::SpellPriority(actor) = duel.turn.priority().window() else {
        panic!("expected spell priority");
    };
    let other = SeatId::new(actor.index() ^ 1).unwrap();
    assert_eq!(submit_pass(duel, actor), Window::SpellPriority(other));
    assert_eq!(submit_pass(duel, other), Window::ReadyToResolve(id));
    assert_eq!(
        duel.begin_chain_resolution(FIZZLE).unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
}

fn cleanup(duel: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
}

fn pick(duel: &Duel<'_, Xoshiro256PlusPlus>, actor: SeatId, card: EntityRef) -> u16 {
    duel.observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|option| {
            option.subject.and_then(|handle| {
                duel.entry.observers[usize::from(actor.index())]
                    .resolve_handle(duel.world(), handle)
            }) == Some(card)
        })
        .unwrap() as u16
}

fn announced_trigger(duel: &mut Duel<'_, Xoshiro256PlusPlus>, actor: SeatId) -> ChainId {
    duel.begin_trigger_placement().unwrap();
    let index = duel.trigger_placement_options().next().unwrap();
    let id = duel
        .place_trigger(
            actor,
            index,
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

fn choose_unit(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    parent: ChainId,
    actor: SeatId,
    source: EntityRef,
) {
    let PriorityPrompt::InstructedUnit {
        request,
        actor: chooser,
        step: InstructedUnitStep::Card,
    } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("missing drafted Unit selection");
    };
    assert_eq!(chooser, actor);
    let response = PriorityResponse {
        request,
        option: pick(duel, actor, source),
    };
    let other = SeatId::new(actor.index() ^ 1).unwrap();
    assert!(duel.observe(other).unwrap().candidates().is_none());
    assert!(duel.submit_instructed_unit(other, response).is_err());
    let InstructedUnitSubmission::Effect(progress) =
        duel.submit_instructed_unit(actor, response).unwrap()
    else {
        panic!("choosing the Unit resumes its parent");
    };
    if progress == ChainProgress::Effect(Progress::Running) {
        cleanup(duel, parent);
    } else {
        assert_eq!(
            progress,
            ChainProgress::CleaningUp {
                id: parent,
                entered: None
            }
        );
    }
    assert_eq!(
        duel.world().locate(source.entity).unwrap().zone,
        owned(duel, actor, SeatZone::Chain)
    );
    assert_eq!(
        duel.finish_chain_cleanup(parent).unwrap(),
        Window::CleaningUp(parent)
    );
}

fn destination(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    actor: SeatId,
    zone: ZoneId,
) -> (ChainId, EnteredDeployment) {
    let PriorityPrompt::InstructedUnit {
        request,
        actor: chooser,
        step: InstructedUnitStep::Destination,
    } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("missing signed destination selection");
    };
    assert_eq!(actor, chooser);
    let option = duel
        .observe(actor)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|choice| choice.aux == u16::from(zone.0))
        .unwrap() as u16;
    let InstructedUnitSubmission::Queued(id) = duel
        .submit_instructed_unit(actor, PriorityResponse { request, option })
        .unwrap()
    else {
        panic!("the child must enter through normal deployment");
    };
    let ChainProgress::CleaningUp {
        entered: Some(entered),
        ..
    } = duel.begin_chain_resolution(FIZZLE).unwrap()
    else {
        panic!("the queued child must enter");
    };
    assert_eq!(entered.destination, zone);
    (id, entered)
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_harrowing_only_quotes_payable_trash_units_and_registers_the_child_play() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for can_pay in [false, true] {
        let mut duel = setup(&pack);
        let base = owned(&duel, A, SeatZone::Base);
        let trash = owned(&duel, A, SeatZone::Trash);
        let other_trash = owned(&duel, B, SeatZone::Trash);
        let child = place(&mut duel, "riftbound:buhru-captain", A, trash);
        let foreign = place(&mut duel, "riftbound:buhru-captain", B, other_trash);
        let wrong_type = place(&mut duel, "riftbound:retreat", A, trash);
        let parent = cast(&mut duel, "riftbound:the-harrowing", None);
        if !can_pay {
            for domain in RuneDomain::ALL {
                duel.resources
                    .set(A, duel.rules.runes.power(domain), 0)
                    .unwrap();
            }
        }
        begin(&mut duel, parent);
        let progress = duel.advance_effect(96).unwrap();
        if !can_pay {
            assert_eq!(
                progress,
                ChainProgress::CleaningUp {
                    id: parent,
                    entered: None
                }
            );
            duel.finish_chain_cleanup(parent).unwrap();
            assert_eq!(duel.entity_zone(child), Some(trash));
        } else {
            assert!(matches!(
                progress,
                ChainProgress::Effect(Progress::NeedChoice(_))
            ));
            let observed = duel.observe(A).unwrap();
            assert_eq!(observed.candidates().unwrap().len(), 1);
            assert_eq!(observed.candidates().unwrap()[0].cost_ref, 1);
            choose_unit(&mut duel, parent, A, child);
            let (_, entry) = destination(&mut duel, A, base);
            assert_eq!(entry.object.entity, child.entity);
            assert!(
                duel.pending_triggers()
                    .iter()
                    .any(|capture| capture.donor == entry.object)
            );
        }
        assert_eq!(duel.entity_zone(foreign), Some(other_trash));
        assert_eq!(duel.entity_zone(wrong_type), Some(trash));
    }
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_harrowing_accelerates_the_child_with_either_live_rebate() {
    use crate::deployment::DeploymentAcceleration;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for chosen in [
        DeploymentAcceleration::RebateEnergy,
        DeploymentAcceleration::RebatePower,
    ] {
        let mut duel = setup(&pack);
        let base = owned(&duel, A, SeatZone::Base);
        let trash = owned(&duel, A, SeatZone::Trash);
        let child = place(&mut duel, "riftbound:reckless-innovator", A, trash);
        place(&mut duel, "riftbound:ezreal-prodigy", A, base);
        let parent = cast(&mut duel, "riftbound:the-harrowing", None);
        begin(&mut duel, parent);
        assert!(matches!(
            duel.advance_effect(96).unwrap(),
            ChainProgress::Effect(Progress::NeedChoice(_))
        ));
        choose_unit(&mut duel, parent, A, child);
        let Some((request, InstructedUnitStep::Destination)) =
            duel.observe(A).unwrap().instructed_unit_request()
        else {
            panic!("expected instructed unit destination");
        };
        let observation = duel.observe(A).unwrap();
        let candidates = observation.candidates().unwrap();
        let actions: Vec<_> = candidates
            .iter()
            .filter(|action| action.aux == u16::from(base.0))
            .map(|action| DeploymentAcceleration::from_flags(action.flags).unwrap())
            .collect();
        assert_eq!(
            actions,
            [
                DeploymentAcceleration::Declined,
                DeploymentAcceleration::RebateEnergy,
                DeploymentAcceleration::RebatePower
            ]
        );
        let option = u16::try_from(
            candidates
                .iter()
                .position(|action| {
                    action.aux == u16::from(base.0)
                        && DeploymentAcceleration::from_flags(action.flags) == Some(chosen)
                })
                .unwrap(),
        )
        .unwrap();
        let energy = duel.rules.runes.energy();
        let power = duel.rules.runes.power(RuneDomain::Chaos);
        let before_energy = duel.resources.amount(A, energy).unwrap();
        let before_power = duel.resources.amount(A, power).unwrap();
        let InstructedUnitSubmission::Queued(_) = duel
            .submit_instructed_unit(A, PriorityResponse { request, option })
            .unwrap()
        else {
            panic!("expected the accelerated child to queue");
        };
        let [fee_energy, fee_power] = chosen.rebated_price().unwrap();
        assert_eq!(
            duel.resources.amount(A, energy),
            Some(before_energy - fee_energy)
        );
        assert_eq!(
            duel.resources.amount(A, power),
            Some(before_power - fee_power)
        );
        let ChainProgress::CleaningUp {
            entered: Some(entered),
            ..
        } = duel.begin_chain_resolution(FIZZLE).unwrap()
        else {
            panic!("expected the accelerated child to enter");
        };
        assert_eq!(entered.object.entity, child.entity);
        assert_eq!(
            duel.world()
                .resolve_entity(entered.object)
                .unwrap()
                .orientation,
            READY
        );
    }
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_glasc_funds_only_eligible_units_and_can_replace_the_lone_battlefield_unit() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let site = duel.zones().fields[0];
    let base = owned(&duel, A, SeatZone::Base);
    let trash = owned(&duel, A, SeatZone::Trash);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let glasc = place(&mut duel, "riftbound:glasc-mixologist", A, site);
    let child = place(&mut duel, "riftbound:buhru-captain", A, trash);
    let expensive = place(&mut duel, "riftbound:elder-dragon", A, trash);
    let kill = cast(&mut duel, "riftbound:vengeance", Some(glasc));
    begin(&mut duel, kill);
    cleanup(&mut duel, kill);
    let parent = announced_trigger(&mut duel, A);
    begin(&mut duel, parent);
    assert!(matches!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let actions = duel.observe(A).unwrap().candidates().unwrap();
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].cost_ref, 0);
    choose_unit(&mut duel, parent, A, child);
    let candidates: Vec<_> = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .map(|option| option.aux)
        .collect();
    assert!(candidates.contains(&u16::from(base.0)));
    assert!(candidates.contains(&u16::from(site.0)));
    let (_, entry) = destination(&mut duel, A, site);
    assert_eq!(entry.object.entity, child.entity);
    assert_eq!(duel.entity_zone(expensive), Some(trash));
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_rift_herald_deathknell_deploys_only_to_its_owners_base() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let site = duel.zones().fields[0];
    let hand = owned(&duel, B, SeatZone::Hand);
    let base = owned(&duel, B, SeatZone::Base);
    duel.fields[0].controller = Some(B);
    duel.sync_site_controllers();
    let herald = place(&mut duel, "riftbound:rift-herald", B, site);
    let child = place(&mut duel, "riftbound:rift-herald", B, hand);
    let kill = cast(&mut duel, "riftbound:vengeance", Some(herald));
    begin(&mut duel, kill);
    cleanup(&mut duel, kill);
    let parent = announced_trigger(&mut duel, B);
    begin(&mut duel, parent);
    assert!(matches!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    choose_unit(&mut duel, parent, B, child);
    let [_] = duel.observe(B).unwrap().candidates().unwrap() else {
        panic!("Herald fixes the Base destination");
    };
    let (_, entry) = destination(&mut duel, B, base);
    assert_eq!(entry.object.entity, child.entity);
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_rift_herald_only_reveals_the_selected_unit_and_recycles_the_other_cards() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let site = duel.zones().fields[0];
    let home = owned(&duel, A, SeatZone::Base);
    let deck = owned(&duel, A, SeatZone::Deck);
    let hand = owned(&duel, A, SeatZone::Hand);
    duel.fields[0].controller = Some(A);
    duel.sync_site_controllers();
    let herald = place(&mut duel, "riftbound:rift-herald", A, home);
    let first = place(&mut duel, "riftbound:retreat", A, deck);
    let selected = place(&mut duel, "riftbound:rift-herald", A, deck);
    let third = place(&mut duel, "riftbound:retreat", A, deck);
    for (slot, card) in [first, selected, third].into_iter().enumerate() {
        duel.entry
            .world
            .move_entity(
                card.entity,
                Location {
                    zone: deck,
                    slot: slot as u16,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
    }
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: A,
                destination: site,
            },
            routes,
        )
        .unwrap();
    let option = movement
        .candidates()
        .iter()
        .position(|choice| choice.unit == herald)
        .unwrap() as u16;
    let MoveCommit::Applied(receipt) = duel.commit_move(&mut movement, &[option], routes).unwrap()
    else {
        panic!("Herald must move to the field");
    };
    duel.capture_moved(receipt).unwrap();
    let id = announced_trigger(&mut duel, A);
    begin(&mut duel, id);
    assert!(matches!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let opponent = duel.observe(B).unwrap();
    assert!(opponent.candidates().is_none());
    assert!(opponent.information_events().next().is_none());
    let request = duel.observe(A).unwrap().deck_inspection_request().unwrap();
    let option = pick(&duel, A, selected);
    duel.submit_deck_inspection(
        A,
        DeckInspectionResponse {
            request,
            options: &[option],
        },
    )
    .unwrap();
    cleanup(&mut duel, id);
    let definition = duel.world().entity(selected.entity).unwrap().definition;
    let opponent = duel.observe(B).unwrap();
    assert!(
        opponent
            .cards_in(hand)
            .unwrap()
            .iter()
            .any(|card| card.definition == definition)
    );
    let deck = duel.world().members(deck).unwrap();
    assert!(deck[deck.len() - 2..].contains(&first.entity));
    assert!(deck[deck.len() - 2..].contains(&third.entity));
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_temporal_breach_uses_the_targets_new_location_and_owners_base_rules() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for borrowed in [false, true] {
        let mut duel = setup(&pack);
        let home = owned(&duel, A, SeatZone::Base);
        let site = duel.zones().fields[0];
        let target = if borrowed {
            let target = place(&mut duel, "riftbound:buhru-captain", B, home);
            duel.entry.world.set_controller(target.entity, A).unwrap();
            target
        } else {
            place(&mut duel, "riftbound:buhru-captain", A, site)
        };
        let parent = cast(&mut duel, "riftbound:temporal-breach", Some(target));
        if !borrowed {
            let flash = cast(&mut duel, "riftbound:flash", Some(target));
            begin(&mut duel, flash);
            cleanup(&mut duel, flash);
            duel.finish_chain_cleanup(flash).unwrap();
            assert_eq!(duel.entity_zone(target), Some(home));
        }
        begin(&mut duel, parent);
        cleanup(&mut duel, parent);
        duel.finish_chain_cleanup(parent).unwrap();
        assert!(!duel.is_live(target));
        if borrowed {
            assert_eq!(
                duel.world().locate(target.entity).unwrap().zone,
                owned(&duel, B, SeatZone::Banish)
            );
        } else {
            let (_, entry) = destination(&mut duel, A, home);
            assert_eq!(entry.object.entity, target.entity);
            assert!(
                duel.pending_triggers()
                    .iter()
                    .any(|capture| capture.donor == entry.object)
            );
        }
    }
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_banished_tokens_are_retired_once_and_never_replayed() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (definition, copied) in [
        ("riftbound:sprite", false),
        ("riftbound:sprite", true),
        ("riftbound:buhru-captain", true),
    ] {
        let mut duel = setup(&pack);
        let site = duel.zones().fields[0];
        let target = place(&mut duel, definition, A, site);
        if copied {
            duel.facts.mark_copied_token(target);
            duel.rebuild_observers(None).unwrap();
        }
        let parent = cast(&mut duel, "riftbound:temporal-breach", Some(target));
        begin(&mut duel, parent);
        cleanup(&mut duel, parent);
        duel.finish_chain_cleanup(parent).unwrap();
        assert!(duel.world().bind_entity(target.entity).is_none());
        assert!(!duel.facts.is_copied_token(target));
        assert!(duel.instructed_units.staged_source().is_none());
    }
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_hall_target_survives_the_staged_temporal_breach_replay() {
    use crate::triggers::target_ballot::TriggerTargetResponse;

    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let deck = DECK.replace("riftbound:veiled-temple", "riftbound:abandoned-hall");
    let mut duel = setup_duel(&pack, &deck);
    duel.resources.set(A, duel.rules.runes.energy(), 2).unwrap();
    duel.resources
        .set(A, duel.rules.runes.power(RuneDomain::Mind), 1)
        .unwrap();
    let hall = duel
        .battlefield_sources()
        .find(|site| {
            let definition = &pack.body.cards[site.definition.0 as usize];
            pack.body.strings[definition.card_id.to_native() as usize].as_str()
                == "riftbound:abandoned-hall"
        })
        .unwrap();
    duel.fields
        .iter_mut()
        .find(|field| field.site == hall.site)
        .unwrap()
        .controller = Some(A);
    duel.sync_site_controllers();
    let target = place(&mut duel, "riftbound:plundering-poro", A, hall.site);
    let parent = cast(&mut duel, "riftbound:temporal-breach", Some(target));
    begin(&mut duel, parent);
    cleanup(&mut duel, parent);
    assert_eq!(duel.pending_triggers()[0].donor, hall.card);
    assert_eq!(
        duel.finish_chain_cleanup(parent).unwrap(),
        Window::CleaningUp(parent)
    );
    let (_, entered) = destination(&mut duel, A, hall.site);
    assert_eq!(entered.object.entity, target.entity);
    assert_eq!(duel.pending_triggers()[0].donor, hall.card);

    duel.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerTarget(offer) = duel.open_priority(routes, &[]).unwrap() else {
        panic!("Hall gets its optional declaration after the child enters");
    };
    let TriggerTargetSubmission::Choice(PriorityPrompt::TriggerTarget(choose)) = duel
        .submit_trigger_target(
            A,
            TriggerTargetResponse {
                request: offer.request,
                option: 0,
            },
        )
        .unwrap()
    else {
        panic!("Hall's target is the unit replayed at its site");
    };
    assert_eq!(pick(&duel, A, entered.object), 0);
    assert_eq!(
        duel.observe(A).unwrap().trigger_target(),
        Some((choose.request, TriggerTargetStage::Target))
    );
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_hidden_temporal_breach_locks_its_field_and_invalidates_the_old_target() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let site = duel.zones().fields[0];
    let other = duel.zones().fields[1];
    let hand = owned(&duel, A, SeatZone::Hand);
    duel.fields[0].controller = Some(A);
    duel.fields[1].controller = Some(A);
    duel.sync_site_controllers();
    let target = place(&mut duel, "riftbound:watchful-sentry", A, site);
    let remote = place(&mut duel, "riftbound:veteran-poro", A, other);
    let hidden = place(&mut duel, "riftbound:temporal-breach", A, hand);
    let record = duel
        .hide(crate::hidden::HideChoice {
            actor: A,
            source: hidden,
            site,
        })
        .unwrap();
    assert!(duel.observe(B).unwrap().hidden_backs().next().is_some());
    duel.begin_ending(A).unwrap();
    duel.finish_ending().unwrap();
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    duel.resources
        .set(B, duel.rules.runes.energy(), 20)
        .unwrap();
    for domain in RuneDomain::ALL {
        duel.resources
            .set(B, duel.rules.runes.power(domain), 3)
            .unwrap();
    }
    let opposing_hand = owned(&duel, B, SeatZone::Hand);
    let vengeance = place(&mut duel, "riftbound:vengeance", B, opposing_hand);
    let lower = duel
        .cast(SpellChoice {
            actor: B,
            source: vengeance,
            targets: &[vec![target]],
            chain_target: None,
        })
        .unwrap();
    assert_eq!(submit_pass(&mut duel, B), Window::SpellPriority(A));
    let option = duel
        .discover_spells(A)
        .unwrap()
        .options
        .into_iter()
        .find(|option| {
            option.source == record.record.source
                && matches!(option.origin, crate::spells::SpellOrigin::Concealed { .. })
        })
        .expect("Hidden can react to the opponent's announced spell");
    let PrioritySubmission::SpellTarget(request) = duel.select_spell(option).unwrap() else {
        panic!("the archived Hidden target must be declared");
    };
    let candidates = duel.observe(A).unwrap().candidates().unwrap();
    assert_eq!(candidates.len(), 1);
    assert_eq!(pick(&duel, A, target), 0);
    let parent = duel
        .submit_spell_target(
            A,
            SpellTargetResponse {
                request,
                options: &[0],
            },
        )
        .unwrap();
    begin(&mut duel, parent);
    cleanup(&mut duel, parent);
    let window = duel.finish_chain_cleanup(parent).unwrap();
    let offered = duel.observe(A).unwrap().candidates().map(<[_]>::len);
    assert_eq!(
        offered,
        Some(1),
        "window={window:?}, target={:?}, chooser={:?}",
        duel.world().locate(target.entity),
        duel.instructed_units.prompt()
    );
    let (child, entered) = destination(&mut duel, A, site);
    duel.finish_chain_cleanup(child).unwrap();
    begin(&mut duel, lower);
    cleanup(&mut duel, lower);
    duel.finish_chain_cleanup(lower).unwrap();
    assert_eq!(entered.object.entity, target.entity);
    assert!(!duel.is_live(target));
    assert_eq!(duel.entity_zone(entered.object), Some(site));
    assert_eq!(duel.entity_zone(remote), Some(other));
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_thrill_replays_to_an_uncontrolled_battlefield_and_fizz_counters_the_older_spell() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup(&pack);
    let home = owned(&duel, A, SeatZone::Base);
    let trash = owned(&duel, A, SeatZone::Trash);
    let deck = owned(&duel, A, SeatZone::Deck);
    let site = duel.zones().fields[1];
    let fizz = place(&mut duel, "riftbound:fizz-trickster", A, home);
    let abandon = place(&mut duel, "riftbound:abandon", A, trash);
    let older = cast(&mut duel, "riftbound:premonition", None);
    let parent = cast(&mut duel, "riftbound:thrill-of-the-hunt", Some(fizz));
    begin(&mut duel, parent);
    cleanup(&mut duel, parent);
    duel.finish_chain_cleanup(parent).unwrap();
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 2);
    let (_, fizz) = destination(&mut duel, A, site);
    assert!(
        duel.pending_triggers()
            .iter()
            .any(|trigger| trigger.donor == fizz.object)
    );
    let fizz = announced_trigger(&mut duel, A);
    choose_fizz_spell(&mut duel, fizz, abandon);
    let PriorityPrompt::ChainSpell {
        request, actor: A, ..
    } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("expected counter target selection");
    };
    assert_eq!(duel.observe(A).unwrap().candidates().unwrap().len(), 1);
    let PrioritySubmission::Spell(child) = duel
        .submit_chain_spell(A, PriorityResponse { request, option: 0 })
        .unwrap()
    else {
        panic!("Fizz must announce Abandon");
    };
    begin(&mut duel, child);
    let progress = duel.advance_effect(96).unwrap();
    if matches!(progress, ChainProgress::Effect(Progress::NeedChoice(_))) {
        let PriorityPrompt::Predict { request, actor: A } =
            duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("Abandon Predict should appear");
        };
        duel.submit_predict(A, PriorityResponse { request, option: 0 })
            .unwrap();
        cleanup(&mut duel, child);
    } else {
        assert_eq!(
            progress,
            ChainProgress::CleaningUp {
                id: child,
                entered: None
            }
        );
    }
    assert!(
        !duel
            .turn
            .priority()
            .chain()
            .iter()
            .any(|entry| entry.id == older)
    );
    assert_eq!(
        duel.world().members(deck).unwrap().last(),
        Some(&abandon.entity)
    );
}

fn choose_fizz_spell(duel: &mut Duel<'_, Xoshiro256PlusPlus>, fizz: ChainId, child: EntityRef) {
    begin(duel, fizz);
    assert!(matches!(
        duel.advance_effect(96).unwrap(),
        ChainProgress::Effect(Progress::NeedChoice(_))
    ));
    let PriorityPrompt::InstructedSpellPlay { request, actor: A } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("expected signed target from Trash");
    };
    assert!(
        duel.observe(B)
            .unwrap()
            .instructed_spell_play_request()
            .is_none()
    );
    let response = PriorityResponse {
        request,
        option: pick(duel, A, child),
    };
    assert!(duel.submit_instructed_spell_play(B, response).is_err());
    let progress = duel.submit_instructed_spell_play(A, response).unwrap();
    if progress == ChainProgress::Effect(Progress::Running) {
        cleanup(duel, fizz);
    } else {
        assert_eq!(
            progress,
            ChainProgress::CleaningUp {
                id: fizz,
                entered: None
            }
        );
    }
    duel.finish_chain_cleanup(fizz).unwrap();
}

#[test]
#[ignore = "requires the signed V136 instructed-play pack"]
fn v136_fizz_retains_the_childs_signed_power_deflect_and_mandatory_exhaustion() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    for (targeted, with_flow) in [(true, false), (false, false), (true, true)] {
        let mut duel = setup(&pack);
        let home = owned(&duel, A, SeatZone::Base);
        let hand = owned(&duel, A, SeatZone::Hand);
        let trash = owned(&duel, A, SeatZone::Trash);
        let deck = owned(&duel, A, SeatZone::Deck);
        let donor = place(&mut duel, "riftbound:veteran-poro", A, home);
        let site = duel.zones().fields[0];
        let target = place(&mut duel, "riftbound:pouty-poro", B, site);
        let source = place(&mut duel, "riftbound:fizz-trickster", A, hand);
        let child = place(
            &mut duel,
            if targeted {
                "riftbound:void-seeker"
            } else {
                "riftbound:life-from-stone"
            },
            A,
            trash,
        );
        if with_flow {
            duel.facts.temporary_flow.insert((A, child));
        }
        let unit = duel
            .deploy(DeploymentChoice {
                actor: A,
                source,
                destination: home,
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
        assert!(
            duel.pending_triggers()
                .iter()
                .any(|capture| capture.donor.entity == source.entity)
        );
        let fizz = announced_trigger(&mut duel, A);
        assert_ne!(unit, fizz);
        choose_fizz_spell(&mut duel, fizz, child);
        let child_id = if targeted {
            let PriorityPrompt::SpellTarget { request, actor: A } =
                duel.open_priority(routes, &[]).unwrap()
            else {
                panic!("the instructed Spell keeps its native target declaration");
            };
            let option = pick(&duel, A, target);
            duel.submit_spell_target(
                A,
                SpellTargetResponse {
                    request,
                    options: &[option],
                },
            )
            .unwrap()
        } else {
            let PriorityPrompt::SpellObject { request, actor: A } =
                duel.open_priority(routes, &[]).unwrap()
            else {
                panic!("the instructed Spell keeps its mandatory object payment");
            };
            let option = pick(&duel, A, donor);
            let PrioritySubmission::Spell(id) = duel
                .submit_spell_object(A, SpellObjectResponse { request, option })
                .unwrap()
            else {
                panic!("exhausting the chosen Unit completes payment");
            };
            assert_eq!(
                duel.world().resolve_entity(donor).unwrap().orientation,
                EXHAUSTED
            );
            id
        };
        let entry = duel.turn.priority().chain().last().unwrap();
        assert_eq!(entry.id, child_id);
        let Item::Spell(spell) = &entry.payload else {
            panic!("the child must be in the Chain");
        };
        assert_eq!(
            spell
                .paid
                .receipt
                .spent_amount(A, duel.rules.runes.energy()),
            0
        );
        if targeted {
            assert!(
                spell
                    .paid
                    .receipt
                    .spent_amount(A, duel.rules.runes.power(RuneDomain::Fury))
                    >= 1
            );
        }
        begin(&mut duel, child_id);
        cleanup(&mut duel, child_id);
        duel.finish_chain_cleanup(child_id).unwrap();
        if with_flow {
            assert_eq!(
                duel.world().locate(child.entity).unwrap().zone,
                owned(&duel, A, SeatZone::Banish)
            );
            assert!(duel.facts.temporary_flow.is_empty());
        } else {
            assert_eq!(
                duel.world().members(deck).unwrap().last(),
                Some(&child.entity)
            );
        }
    }
}
