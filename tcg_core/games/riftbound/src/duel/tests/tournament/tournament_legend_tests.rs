use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const ROGUE: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-09.json"
);
const TEMPEST: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-12.json"
);

fn opening<'p>(pack: &PackView<'p>, fixture: &str) -> (Duel<'p, Xoshiro256PlusPlus>, EntityRef) {
    let mut game = setup_duel_without_abandoned_hall(pack, fixture);
    game.resources
        .set(A, game.rules.runes.energy(), 20)
        .unwrap();
    for domain in crate::resources::RuneDomain::ALL {
        game.resources
            .set(A, game.rules.runes.power(domain), 2)
            .unwrap();
    }
    let zone = game.zones().owned(A, SeatZone::Legend).unwrap();
    let legend = game
        .world()
        .bind_entity(game.world().members(zone).unwrap()[0])
        .unwrap();
    (game, legend)
}

fn routes(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn activate(
    game: &mut Duel<'_, Xoshiro256PlusPlus>,
    legend: EntityRef,
    target: Option<EntityRef>,
) -> ChainId {
    let PriorityPrompt::Choice { request, actor: A } = game.open_priority(routes, &[]).unwrap()
    else {
        panic!("legend activation opens through priority");
    };
    let option =
        game.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|candidate| {
                candidate.kind == PriorityActionKind::ActivateGear as u16
                    && candidate.subject.and_then(|handle| {
                        game.entry.observers[0].resolve_handle(game.world(), handle)
                    }) == Some(legend)
            })
            .unwrap()
            .try_into()
            .unwrap();
    match (
        game.submit_priority(A, PriorityResponse { request, option }, routes)
            .unwrap(),
        target,
    ) {
        (PrioritySubmission::Activation(id), None) => id,
        (PrioritySubmission::EquipmentHost(request), Some(target)) => {
            assert!(game.observe(B).unwrap().candidates().is_none());
            let observer = &game.entry.observers[0];
            let option = observer
                .observe_view()
                .candidates
                .unwrap()
                .iter()
                .position(|candidate| {
                    candidate
                        .subject
                        .and_then(|handle| observer.resolve_handle(game.world(), handle))
                        == Some(target)
                })
                .unwrap()
                .try_into()
                .unwrap();
            game.submit_equipment_host(A, PriorityResponse { request, option })
                .unwrap()
        }
        _ => panic!("unexpected legend ballot"),
    }
}

fn resolve(game: &mut Duel<'_, Xoshiro256PlusPlus>, id: ChainId) {
    assert_eq!(submit_pass(game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(game, B), Window::ReadyToResolve(id));
    assert_eq!(
        game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    game.finish_chain_cleanup(id).unwrap();
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_rogue_assassin_empower_and_showdown_recall() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for empower in [false, true] {
        let (mut game, legend) = opening(&pack, ROGUE);
        let empowered = game.rules.showdown_members.empowered_counter();
        if empower {
            let energy = game.rules.runes.energy();
            let id = activate(&mut game, legend, None);
            assert_eq!(game.resources.amount(A, energy), Some(17));
            resolve(&mut game, id);
            assert_eq!(game.view().counter(legend, empowered), Some(1));
            assert!(
                game.discover_gear_activations(A)
                    .unwrap()
                    .iter()
                    .all(|option| option.source != legend)
            );
        }
        let [site, elsewhere, ..] = game.fields.map(|field| field.site);
        let unit = place(&mut game, "riftbound:veteran-poro", A, site);
        place(&mut game, "riftbound:veteran-poro", A, elsewhere);
        game.entry
            .world
            .set_orientation(unit.entity, crate::turn::EXHAUSTED)
            .unwrap();
        game.turn
            .priority_mut()
            .open_showdown(site, A, false)
            .unwrap();
        let [choice] = game
            .discover_gear_activations(A)
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(game.activation_targets(choice).unwrap(), Some(vec![unit]));
        let id = activate(&mut game, legend, Some(unit));
        resolve(&mut game, id);
        assert_eq!(
            game.entity_zone(unit),
            game.zones().owned(A, SeatZone::Base)
        );
        assert_eq!(
            game.world().resolve_entity(unit).unwrap().orientation,
            if empower {
                crate::setup::READY
            } else {
                crate::turn::EXHAUSTED
            }
        );
        assert_eq!(
            game.world().resolve_entity(legend).unwrap().orientation,
            crate::turn::EXHAUSTED
        );
    }
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_heart_of_the_tempest_uses_outside_hand_receipt_and_pays_disempower() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let (mut game, legend) = opening(&pack, TEMPEST);
    let zones = game.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let champion_zone = zones.owned(A, SeatZone::Champion).unwrap();
    let champion = game
        .world()
        .bind_entity(game.world().members(champion_zone).unwrap()[0])
        .unwrap();
    let from_hand = place(&mut game, "riftbound:daring-poro", A, hand);
    let empowered = game.rules.showdown_members.empowered_counter();
    let play = |game: &mut Duel<'_, Xoshiro256PlusPlus>, source| {
        let id = game
            .deploy(DeploymentChoice {
                actor: A,
                source,
                destination: base,
                accelerate: false,
            })
            .unwrap();
        assert!(matches!(
            game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap(),
            ChainProgress::CleaningUp {
                entered: Some(_),
                ..
            }
        ));
        id
    };
    let hand_chain = play(&mut game, from_hand);
    assert!(
        game.pending_triggers()
            .iter()
            .all(|trigger| trigger.donor != legend)
    );
    game.finish_chain_cleanup(hand_chain).unwrap();
    let id = play(&mut game, champion);
    assert!(
        game.pending_triggers()
            .iter()
            .any(|trigger| trigger.donor == legend)
    );
    assert_eq!(game.view().counter(legend, empowered), Some(0));
    assert_eq!(game.turn.priority().window(), Window::CleaningUp(id));
    game.begin_trigger_placement().unwrap();
    let mut chain = Vec::new();
    loop {
        let Some(index) = game.trigger_placement_options().next() else {
            break;
        };
        let placed = game
            .place_trigger(
                A,
                index,
                Announcement {
                    accepted: true,
                    targets: TargetBindings::new(),
                    payment: None,
                },
            )
            .unwrap()
            .unwrap();
        chain.push(placed);
    }
    game.finish_trigger_placement().unwrap();
    for id in chain.into_iter().rev() {
        resolve(&mut game, id);
    }
    assert_eq!(game.view().counter(legend, empowered), Some(1));
    let site = game.fields[0].site;
    let unit = place(&mut game, "riftbound:veteran-poro", A, site);
    let opponent = place(&mut game, "riftbound:kayle-justified", B, site);
    for _ in 0..3 {
        game.set_board_counter(B, opponent, empowered, 1).unwrap();
    }
    game.turn
        .priority_mut()
        .open_showdown(site, A, false)
        .unwrap();
    let activation = game
        .discover_gear_activations(A)
        .unwrap()
        .into_iter()
        .find(|choice| choice.source == legend)
        .unwrap();
    assert_eq!(game.activation_target_tax(activation, unit).unwrap(), 0);
    assert_eq!(game.activation_target_tax(activation, opponent).unwrap(), 3);
    let mut hostile = game.clone();
    let id = activate(&mut hostile, legend, Some(opponent));
    assert_eq!(hostile.view().counter(legend, empowered), Some(0));
    resolve(&mut hostile, id);
    let id = activate(&mut game, legend, Some(unit));
    assert_eq!(game.view().counter(legend, empowered), Some(0));
    assert_eq!(
        game.world().resolve_entity(legend).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    resolve(&mut game, id);
    let assault = pack_symbol(game.pack, "keyword", "Assault").unwrap();
    assert!(
        game.view()
            .effective(unit)
            .unwrap()
            .keywords
            .contains(u8::try_from(assault).unwrap())
    );
    assert_eq!(
        hostile.view().extra_keyword_amount(opponent, assault),
        Some(2)
    );
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_kayle_pays_for_each_activation_and_caps_empower_at_three() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let (mut game, _) = opening(&pack, ROGUE);
    let zone = game.zones().owned(A, SeatZone::Base).unwrap();
    let kayle = place(&mut game, "riftbound:kayle-justified", A, zone);
    let counter = game.rules.showdown_members.empowered_counter();
    let might = pack_symbol(game.pack, "stat", "might").unwrap();
    let deflect = pack_symbol(game.pack, "keyword", "Deflect").unwrap();
    let ganking = pack_symbol(game.pack, "keyword", "Ganking").unwrap();
    let energy = game.rules.runes.energy();
    for payment in 1..=4 {
        let previous = (payment - 1).min(3);
        let stacks = payment.min(3);
        let id = activate(&mut game, kayle, None);
        assert_eq!(
            game.resources.amount(A, energy),
            Some(u32::try_from(20 - 3 * payment).unwrap())
        );
        assert_eq!(game.view().counter(kayle, counter), Some(previous));
        resolve(&mut game, id);
        let view = game.view();
        assert_eq!(view.counter(kayle, counter), Some(stacks));
        assert_eq!(view.derived_stat(kayle, might), Some(3 + 2 * stacks));
        assert_eq!(
            view.effective_deflect(kayle, deflect),
            (stacks == 3).then_some(3)
        );
        assert_eq!(
            view.extra_keyword_amount(kayle, ganking),
            Some(u32::from(stacks == 3))
        );
    }
    assert_eq!(
        game.set_board_counter(A, kayle, counter, 0).unwrap(),
        applied(1, None)
    );
    assert_eq!(game.view().counter(kayle, counter), Some(2));
    assert_eq!(game.view().effective_deflect(kayle, deflect), None);
    let hand = pack_symbol(game.pack, "zone", "hand").unwrap();
    game.return_to_owners(A, &[kayle], hand).unwrap();
    let arrived = game.world().bind_entity(kayle.entity).unwrap();
    assert_eq!(game.view().counter(arrived, counter), Some(0));
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_mighty_crossing_opens_exact_pair_once_and_resolves_untargeted() {
    const FIORA: &str = include_str!(
        "../../../../../../../tcg_database/games/riftbound/decks/tournament/shanghai-fiora.json"
    );
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let (mut game, legend) = opening(&pack, FIORA);
    let zones = game.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let runes = zones.owned(A, SeatZone::Runes).unwrap();
    let count = game.world().members(runes).unwrap().len();
    let fiora = place(&mut game, "riftbound:fiora-worthy", A, base);
    let subject = place(&mut game, "riftbound:veteran-poro", A, base);
    let sword = place(&mut game, "riftbound:b-f-sword", A, base);
    game.entry
        .world
        .set_orientation(subject.entity, crate::turn::EXHAUSTED)
        .unwrap();
    let id = activate(&mut game, sword, Some(subject));
    assert_eq!(submit_pass(&mut game, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut game, B), Window::ReadyToResolve(id));
    game.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        game.advance_effect(96).unwrap(),
        ChainProgress::CleaningUp { id, entered: None }
    );
    assert_eq!(game.pending_triggers().len(), 2);
    assert_eq!(game.capture_mighty_crossings().unwrap(), 0);
    game.begin_trigger_placement().unwrap();
    for donor in [legend, fiora] {
        let index = game
            .pending_triggers()
            .iter()
            .position(|trigger| trigger.donor == donor)
            .unwrap();
        let Some(PriorityPrompt::TriggerFee {
            request, actor: A, ..
        }) = game.open_trigger_fee(A, index).unwrap()
        else {
            panic!("Mighty threshold fee")
        };
        assert!(game.observe(B).unwrap().candidates().is_none());
        assert_eq!(
            game.observe(A).unwrap().candidates().unwrap()[0].kind,
            trigger_fee::PAY_TRIGGER_FEE
        );
        game.submit_trigger_fee(A, PriorityResponse { request, option: 0 })
            .unwrap();
    }
    assert_eq!(game.turn.priority().window(), Window::SpellPriority(A));
    let chain = game
        .turn
        .priority()
        .chain()
        .iter()
        .map(|entry| entry.id)
        .collect::<Vec<_>>();
    assert_eq!(chain.len(), 2);
    assert_eq!(
        game.world().resolve_entity(legend).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert_eq!(
        game.world().resolve_entity(subject).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    resolve(&mut game, chain[1]);
    assert_eq!(
        game.world().resolve_entity(subject).unwrap().orientation,
        crate::setup::READY
    );
    assert_eq!(game.world().members(runes).unwrap().len(), count);
    resolve(&mut game, chain[0]);
    let channeled = game.world().members(runes).unwrap();
    assert_eq!(channeled.len(), count + 1);
    assert_eq!(
        game.world().entity(channeled[count]).unwrap().orientation,
        crate::turn::EXHAUSTED
    );
    assert!(game.pending_triggers().is_empty());
}

#[test]
#[ignore = "requires the reviewed V136 tournament candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_fae_porter_explicit_actor_payer_opens_trigger_fee_ballot() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for with_ally in [false, true] {
        let (mut game, _) = opening(&pack, ROGUE);
        let zones = game.zones();
        let base = zones.owned(A, SeatZone::Base).unwrap();
        let site = zones.active_battlefields(game.world()).next().unwrap();
        let porter = place(&mut game, "riftbound:fae-porter", A, base);
        let ally = with_ally.then(|| place(&mut game, "riftbound:veteran-poro", A, base));
        let mut movement = game
            .prepare_move(
                MoveCommand {
                    actor: A,
                    destination: site,
                },
                routes,
            )
            .unwrap();
        let pick = movement
            .candidates()
            .iter()
            .position(|candidate| candidate.unit == porter)
            .map(|index| u16::try_from(index).unwrap())
            .unwrap();
        let MoveCommit::Applied(receipt) =
            game.commit_move(&mut movement, &[pick], routes).unwrap()
        else {
            panic!("fae-porter move must apply directly");
        };
        game.capture_moved(receipt).unwrap();
        assert_eq!(game.pending_triggers().len(), 1);
        game.begin_trigger_placement().unwrap();
        let Some(PriorityPrompt::TriggerFee { request, actor: A }) =
            game.open_trigger_fee(A, 0).unwrap()
        else {
            panic!("explicit actor payer trigger must open TriggerFee ballot");
        };
        let kinds: Vec<u16> = game
            .observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .map(|c| c.kind)
            .collect();
        if with_ally {
            assert_eq!(
                kinds,
                vec![trigger_fee::PAY_TRIGGER_FEE, trigger_fee::SKIP_TRIGGER_FEE]
            );
            assert!(ally.is_some());
        } else {
            assert_eq!(kinds, vec![trigger_fee::SKIP_TRIGGER_FEE]);
            let TriggerTargetSubmission::Finished { chain: None, .. } = game
                .submit_trigger_fee(A, PriorityResponse { request, option: 0 })
                .unwrap()
            else {
                panic!("unpayable optional trigger fee must decline cleanly");
            };
            assert!(game.pending_triggers().is_empty());
        }
    }
}
