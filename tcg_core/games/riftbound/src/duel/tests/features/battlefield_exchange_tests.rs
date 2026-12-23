use crate::turn::EXHAUSTED;

use super::*;

type TestDuel<'a> = Duel<'a, Xoshiro256PlusPlus>;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const ACCEPT: u16 = 0;
const DECLINE: u16 = 1;

fn ordinary_route(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

fn score(duel: &mut TestDuel<'_>, score: BattlefieldScore) {
    assert!(matches!(
        duel.score(
            score,
            ScorePolicy {
                threshold: THRESHOLD,
                battlefield_prevented: false,
                point_gain_prevented: false,
                replace_point_with_draw: None,
            },
        )
        .unwrap(),
        BattlefieldOutcome::Scored { .. }
    ));
}

fn conquer_empty_site(duel: &mut TestDuel<'_>, site: ZoneId, units: [EntityRef; 2]) {
    let PriorityPrompt::Choice { request, actor: A } =
        duel.open_priority(ordinary_route, &[]).unwrap()
    else {
        panic!("the native Main ballot must offer movement");
    };
    let option = duel
        .observe(A)
        .unwrap()
        .candidates()
        .unwrap()
        .iter()
        .position(|action| {
            action.kind == PriorityActionKind::Move as u16 && action.aux == u16::from(site.0)
        })
        .unwrap();
    let PrioritySubmission::Move(mut movement) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: u16::try_from(option).unwrap(),
            },
            ordinary_route,
        )
        .unwrap()
    else {
        panic!("the declared route must produce a native movement group");
    };
    let group: Vec<_> = movement
        .candidates()
        .iter()
        .map(|candidate| candidate.unit)
        .collect();
    assert_eq!(group, units);
    let MoveCommit::Applied(receipt) = duel
        .commit_move(&mut movement, &[0, 1], ordinary_route)
        .unwrap()
    else {
        panic!("this is the first commit for the selected move");
    };
    duel.capture_moved(receipt).unwrap();
    assert!(duel.open_move_showdown(receipt, false).unwrap());
    assert_eq!(submit_pass(duel, A), Window::ShowdownFocus(B));
    assert_eq!(submit_pass(duel, B), Window::FinishShowdown);

    let control = duel.update_showdown_control().unwrap();
    assert_eq!(control.next.controller, Some(A));
    let conquer = control.conquer.expect("Conquer from an uncontrolled site");
    assert_eq!(conquer.kind, UnitScoringKind::Conquer);
    score(duel, conquer);
}

fn open_election(duel: &mut TestDuel<'_>, source: EntityRef) -> NonZeroU32 {
    let index = duel
        .trigger_placement_options()
        .find(|&index| duel.pending_triggers()[index].origin.source == source)
        .expect("the effect source has an eligible declaration");
    let election = duel.open_exchange_trigger(A, index).unwrap().unwrap();
    let PriorityPrompt::BattlefieldExchangeElection { request, actor: A } = election else {
        panic!("the scorer must choose before the trigger enters the Chain");
    };
    assert_eq!(duel.open_priority(ordinary_route, &[]).unwrap(), election);
    let options = duel.observe(A).unwrap();
    assert_eq!(
        options
            .candidates()
            .unwrap()
            .iter()
            .map(|candidate| candidate.kind)
            .collect::<Vec<_>>(),
        [ACCEPT_BATTLEFIELD_EXCHANGE, DECLINE_BATTLEFIELD_EXCHANGE]
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    request
}

fn submit_election(
    duel: &mut TestDuel<'_>,
    request: NonZeroU32,
    option: u16,
) -> (Option<ChainId>, Window) {
    let TriggerTargetSubmission::Finished { chain, window } = duel
        .submit_exchange_trigger(A, PriorityResponse { request, option })
        .unwrap()
    else {
        panic!("an election must finalize trigger placement");
    };
    (chain, window)
}

fn resolve_exchange(duel: &mut TestDuel<'_>, chain: ChainId, after: Window) {
    assert_eq!(submit_pass(duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(duel, B), Window::ReadyToResolve(chain));
    assert_eq!(
        duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
            .unwrap(),
        ChainProgress::Effect(Progress::Running)
    );
    assert_eq!(
        duel.advance_effect(64).unwrap(),
        ChainProgress::CleaningUp {
            id: chain,
            entered: None,
        }
    );
    assert_eq!(duel.finish_chain_cleanup(chain).unwrap(), after);
}

fn hold_on_next_a_turn(duel: &mut TestDuel<'_>, site: ZoneId) {
    duel.finish_showdown().unwrap();

    duel.begin_ending(A).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), B);
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn().base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();

    duel.begin_ending(B).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), A);
    duel.awaken(false).unwrap();
    duel.capture_beginning().unwrap();
    score(
        duel,
        BattlefieldScore {
            actor: A,
            site,
            kind: UnitScoringKind::Hold,
        },
    );
}

#[test]
#[ignore = "requires the signed V136 battlefield exchange pack at TCG_RIFTBOUND_BATTLEFIELD_EXCHANGE_PACK"]
fn v136_battlefield_exchange_pays_before_chain_then_restores_the_same_physical_source() {
    let bytes =
        fs::read(std::env::var_os("TCG_RIFTBOUND_BATTLEFIELD_EXCHANGE_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let [_, site] = zones.fields;
    let relation = pack_symbol(pack.body, "relation", "site").unwrap();
    let might = pack_symbol(pack.body, "stat", "might").unwrap();

    let legend_zone = zones.owned(A, SeatZone::Legend).unwrap();
    let former_legend = duel.world().members(legend_zone).unwrap()[0];
    let former_legend = duel.world().bind_entity(former_legend).unwrap();
    duel.entry.world.retire_entity(former_legend).unwrap();
    let legend = place(&mut duel, "riftbound:green-father", A, legend_zone);

    let prior = duel.entry.battlefields[1].card;
    duel.entry.world.retire_entity(prior).unwrap();
    let original = place(
        &mut duel,
        "riftbound:amateur-recital",
        B,
        zones.battlefield_cards,
    );
    let original_definition = duel.card_definition(original).unwrap();
    duel.entry.battlefields[1] = crate::setup::SelectedBattlefield {
        site,
        card: original,
        definition: original_definition,
    };
    duel.facts
        .set_associated_zone(original, relation, Some(site));
    duel.sync_site_controllers();
    let other_site = duel.entry.battlefields[0];

    let base = zones.owned(A, SeatZone::Base).unwrap();
    let poro = place(&mut duel, "riftbound:veteran-poro", A, base);
    let companion = place(&mut duel, "riftbound:laurent-bladekeeper", A, base);
    let units = [poro, companion];
    let starting_might = units.map(|unit| duel.derived_stat(unit, might).unwrap());
    let occupants = units.map(|unit| unit.entity);

    conquer_empty_site(&mut duel, site, units);
    assert_eq!(duel.world().members(site).unwrap(), occupants);
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let request = open_election(&mut duel, legend);

    let pay = PriorityResponse {
        request,
        option: ACCEPT,
    };
    assert!(duel.submit_exchange_trigger(B, pay).is_err());
    assert!(
        duel.submit_exchange_trigger(
            A,
            PriorityResponse {
                request,
                option: u16::MAX,
            },
        )
        .is_err()
    );
    assert_eq!(
        duel.world().resolve_entity(legend).unwrap().orientation,
        READY
    );
    assert_eq!(duel.entry.battlefields[1].card, original);
    assert!(duel.turn().priority().chain().is_empty());
    assert!(duel.battlefield_exchange_events().is_empty());

    let mut declined = duel.clone();
    assert_eq!(
        submit_election(&mut declined, request, DECLINE),
        (None, Window::FinishShowdown)
    );
    assert_eq!(
        declined.world().resolve_entity(legend).unwrap().orientation,
        READY
    );
    assert_eq!(declined.entry.battlefields[1].card, original);
    hold_on_next_a_turn(&mut declined, site);
    assert!(
        declined
            .pending_triggers()
            .iter()
            .any(|capture| capture.origin.source == original)
    );

    let (chain, window) = submit_election(&mut duel, request, ACCEPT);
    let chain = chain.expect("the accepted and paid trigger is announced");
    assert_eq!(window, Window::SpellPriority(A));
    assert_eq!(
        duel.world().resolve_entity(legend).unwrap().orientation,
        EXHAUSTED
    );
    assert_eq!(duel.entry.battlefields[1].card, original);
    assert!(duel.battlefield_exchange_events().is_empty());
    let Item::Trigger { prepared, .. } = &duel.turn().priority().chain()[0].payload else {
        panic!("the election must announce a trigger");
    };
    let receipt = prepared.payment.as_ref().unwrap();
    assert!(matches!(
        receipt.stages.as_slice(),
        [stage] if matches!(
            stage.as_slice(),
            [tcg_core::play::PaymentFact::Objects { selected, .. }] if selected == &[legend]
        )
    ));
    assert!(duel.submit_exchange_trigger(A, pay).is_err());

    resolve_exchange(&mut duel, chain, Window::FinishShowdown);
    let brush = duel.entry.battlefields[1].card;
    let brush_id = duel.card_definition(brush).unwrap();
    assert_eq!(
        duel.battlefield_exchange_events(),
        &[BattlefieldExchangeEvent {
            kind: BattlefieldExchangeKind::Replace,
            actor: A,
            site,
            previous: original_definition,
            current: duel.entry.battlefields[1],
        }]
    );
    let brush_definition = &pack.body.cards[brush_id.0 as usize];
    let brush_key = pack.body.strings[brush_definition.card_id.to_native() as usize].as_str();
    assert_eq!(brush_key, "riftbound:brush");
    assert_eq!(duel.world().resolve_entity(brush).unwrap().owner, A);
    let b_banish = zones.owned(B, SeatZone::Banish).unwrap();
    assert_eq!(duel.world().locate(original.entity).unwrap().zone, b_banish);
    assert_ne!(duel.world().bind_entity(original.entity), Some(original));
    assert_eq!(duel.associated_zone(relation, original), None);
    assert_eq!(duel.associated_zone(relation, brush), Some(site));
    assert_eq!(duel.entry.battlefields[0], other_site);
    assert_eq!(duel.battlefield_control()[1].controller, Some(A));
    assert_eq!(duel.world().members(site).unwrap(), occupants);
    let [poro_might, companion_might] = starting_might;
    assert_eq!(duel.derived_stat(poro, might), Some(poro_might + 1));
    assert_eq!(duel.derived_stat(companion, might), Some(companion_might));
    assert_eq!(duel.battlefield_exchange_events().len(), 1);

    hold_on_next_a_turn(&mut duel, site);
    let sources: Vec<_> = duel
        .pending_triggers()
        .iter()
        .map(|capture| capture.origin.source)
        .collect();
    assert_eq!(sources, [brush, legend]);
    assert!(!sources.contains(&original));
    duel.begin_trigger_placement().unwrap();
    let decline_renewed = open_election(&mut duel, legend);
    assert_eq!(
        submit_election(&mut duel, decline_renewed, DECLINE),
        (None, Window::PlacingTriggers)
    );
    assert_eq!(
        duel.world().resolve_entity(legend).unwrap().orientation,
        READY
    );

    let restore = open_election(&mut duel, brush);
    let (chain, window) = submit_election(&mut duel, restore, ACCEPT);
    assert_eq!(window, Window::SpellPriority(A));
    assert_eq!(duel.entry.battlefields[1].card, brush);
    assert_eq!(duel.battlefield_exchange_events().len(), 1);
    resolve_exchange(&mut duel, chain.unwrap(), Window::BetweenTurns);

    let restored = duel.entry.battlefields[1].card;
    assert_eq!(restored.entity, original.entity);
    assert_ne!(restored, original);
    assert_eq!(duel.card_definition(restored), Some(original_definition));
    assert_eq!(duel.world().resolve_entity(restored).unwrap().owner, B);
    assert_eq!(
        duel.world().locate(restored.entity).unwrap().zone,
        zones.battlefield_cards
    );
    assert_eq!(duel.associated_zone(relation, restored), Some(site));
    assert_eq!(duel.controller(restored), Some(A));
    assert!(duel.world().resolve_entity(brush).is_none());
    assert_eq!(duel.world().members(site).unwrap(), occupants);
    assert_eq!(duel.derived_stat(poro, might), Some(poro_might));
    assert_eq!(duel.battlefield_exchange_events().len(), 2);
    assert_eq!(
        duel.battlefield_exchange_events()[1],
        BattlefieldExchangeEvent {
            kind: BattlefieldExchangeKind::Restore,
            actor: A,
            site,
            previous: brush_id,
            current: duel.entry.battlefields[1],
        }
    );
}

#[test]
#[ignore = "requires the signed V136 battlefield exchange pack at TCG_RIFTBOUND_BATTLEFIELD_EXCHANGE_PACK"]
fn v136_battlefield_exchange_authenticates_ordered_restore_and_resumes_vm_snapshot() {
    let bytes =
        fs::read(std::env::var_os("TCG_RIFTBOUND_BATTLEFIELD_EXCHANGE_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = setup_duel(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let site = zones.fields[1];
    let relation = pack_symbol(pack.body, "relation", "site").unwrap();
    let source = duel.entry.battlefields[1].card;
    duel.entry.world.retire_entity(source).unwrap();
    let brush = place(&mut duel, "riftbound:brush", B, zones.battlefield_cards);
    duel.entry.battlefields[1] = crate::setup::SelectedBattlefield {
        site,
        card: brush,
        definition: duel.card_definition(brush).unwrap(),
    };
    duel.facts.set_associated_zone(brush, relation, Some(site));
    duel.sync_site_controllers();

    let a_banish = zones.owned(A, SeatZone::Banish).unwrap();
    let b_banish = zones.owned(B, SeatZone::Banish).unwrap();
    let first = place(&mut duel, "riftbound:aspirant-s-climb", B, b_banish);
    let wrong_banish = place(&mut duel, "riftbound:emperor-s-dais", B, a_banish);
    let second = place(&mut duel, "riftbound:emperor-s-dais", A, a_banish);
    duel.battlefield_exchange
        .seed_history(1, vec![first, wrong_banish, second]);

    let base = zones.owned(A, SeatZone::Base).unwrap();
    let poro = place(&mut duel, "riftbound:veteran-poro", A, base);
    let companion = place(&mut duel, "riftbound:laurent-bladekeeper", A, base);
    conquer_empty_site(&mut duel, site, [poro, companion]);
    duel.begin_trigger_placement().unwrap();
    let election = open_election(&mut duel, brush);
    let (chain, window) = submit_election(&mut duel, election, ACCEPT);
    let chain = chain.unwrap();
    assert_eq!(window, Window::SpellPriority(A));
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(chain));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let ChainProgress::Effect(Progress::NeedChoice(vm_ballot)) = duel.advance_effect(64).unwrap()
    else {
        panic!("the signed dialect pauses at its two live linked battlefields");
    };
    let PriorityPrompt::BattlefieldExchangeRestore { request, actor: A } =
        duel.open_priority(ordinary_route, &[]).unwrap()
    else {
        panic!("the acting seat gets the protected restore ballot");
    };
    let response = PriorityResponse { request, option: 1 };
    let candidates = duel.observe(A).unwrap().candidates().unwrap();
    assert_eq!(candidates.len(), 2);
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let bindings: Vec<_> = candidates
        .iter()
        .map(|candidate| {
            assert_eq!(candidate.kind, RESTORE_BATTLEFIELD_SOURCE);
            duel.entry.observers[0]
                .resolve_handle(duel.world(), candidate.subject.unwrap())
                .unwrap()
        })
        .collect();
    assert_eq!(bindings, [first, second]);
    assert!(duel.submit_exchange_restore(B, response).is_err());
    assert!(
        duel.submit_exchange_restore(
            A,
            PriorityResponse {
                option: 2,
                ..response
            }
        )
        .is_err()
    );
    assert!(
        duel.resume_effect(vm_ballot.ticket, A, &ChoiceAnswer::Entities(vec![second]))
            .is_err()
    );
    assert!(duel.battlefield_exchange_events().is_empty());

    let (_, vm) = duel.resolving.as_ref().unwrap();
    let snapshot = vm.snapshot(&pack).unwrap();
    let mut branch = duel.clone();
    let (_, vm) = branch.resolving.as_mut().unwrap();
    *vm = Vm::restore(&pack, &snapshot).unwrap();
    assert_eq!(vm.snapshot(&pack).unwrap(), snapshot);

    for (game, option, selected) in [(&mut duel, 1, second), (&mut branch, 0, first)] {
        let mut outcome = game
            .submit_exchange_restore(A, PriorityResponse { option, ..response })
            .unwrap();
        if matches!(outcome, ChainProgress::Effect(Progress::Running)) {
            outcome = game.advance_effect(64).unwrap();
        }
        assert_eq!(
            outcome,
            ChainProgress::CleaningUp {
                id: chain,
                entered: None
            }
        );
        assert!(!game.is_live(brush));
        let restored = game.entry.battlefields[1].card;
        assert!(game.world().same_object(restored, selected));
        assert_eq!(game.controller(restored), Some(A));
        assert_eq!(
            game.world().members(site).unwrap(),
            &[poro.entity, companion.entity]
        );
        assert_eq!(
            game.world().locate(wrong_banish.entity).unwrap().zone,
            a_banish
        );
        assert_eq!(game.battlefield_exchange_events().len(), 1);
        assert!(game.submit_exchange_restore(A, response).is_err());
    }
    assert_eq!(duel.world().locate(first.entity).unwrap().zone, b_banish);
    assert_eq!(branch.world().locate(second.entity).unwrap().zone, a_banish);
}
