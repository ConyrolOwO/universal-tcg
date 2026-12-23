use super::*;
use crate::{
    resources::{PowerRequirement, printed_box},
    triggers::opponent_ballot::{CHOOSE_OPPONENT, OpponentResponse},
    turn::EXHAUSTED,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

#[derive(Debug, Eq, PartialEq)]
struct RoostReplay {
    deployment: ChainId,
    parent: ChainId,
    token: ChainId,
    opponent: [u8; 16],
    destinations: Vec<[u8; 16]>,
    bird: EnteredDeployment,
    board: [Vec<ObservedCard>; 2],
}

#[test]
#[ignore = "requires the signed V136 Walking Roost candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_duel_replays_roost_with_an_opponent_destination_during_cleanup() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for destination in [Some(0), Some(1), None] {
        assert_eq!(
            replay_roost(&pack, destination, 32),
            replay_roost(&pack, destination, 1)
        );
    }
}

fn replay_roost(pack: &PackView<'_>, answer: Option<u16>, budget: usize) -> RoostReplay {
    let mut duel = setup_duel(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let a_base = zones.owned(A, SeatZone::Base).unwrap();
    let b_base = zones.owned(B, SeatZone::Base).unwrap();
    let b_chain = zones.owned(B, SeatZone::Chain).unwrap();
    let field = zones.fields[0];
    if answer.is_some() {
        place(&mut duel, "riftbound:watchful-sentry", B, field);
        duel.fields[0].controller = Some(B);
        duel.sync_site_controllers();
    }
    let roost = place(&mut duel, "riftbound:walking-roost", A, a_hand);
    let definition = duel.world().resolve_entity(roost).unwrap().definition;
    let price = printed_box(pack.body, definition).unwrap();
    duel.resources
        .set(A, duel.rules.runes.energy(), price.energy)
        .unwrap();
    if let PowerRequirement::OneOf { amount, domains } = price.power {
        duel.resources
            .set(A, duel.rules.runes.power(domains[0]), amount)
            .unwrap();
    }
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the opening Main must offer Walking Roost");
    };
    let option =
        duel.observe(A)
            .unwrap()
            .candidates()
            .unwrap()
            .iter()
            .position(|option| {
                option.kind == PriorityActionKind::PlayUnit as u16
                    && option.aux == u16::from(a_base.0)
                    && option.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(roost)
            })
            .unwrap();
    let PrioritySubmission::Deployment(deployment) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: u16::try_from(option).unwrap(),
            },
            routes,
        )
        .unwrap()
    else {
        panic!("Walking Roost has no optional deployment payment");
    };
    duel.rebuild_observers(None).unwrap();
    let chain = duel.observe(B).unwrap().public_chain_items();
    let projected = chain.last().unwrap();
    assert_eq!(projected.chain_id, deployment);
    assert_eq!(projected.kind, PublicChainItemKind::Deployment);
    assert_eq!(projected.target_zone, Some(a_base));
    assert!(projected.physical_handle.is_some());
    let ChainProgress::CleaningUp {
        id,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the original Roost enters the Base before placing its trigger");
    };
    assert_eq!(
        (id, entered.actor, entered.destination),
        (deployment, A, a_base)
    );
    assert!(duel.world().members(b_chain).unwrap().is_empty());
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerOpponent { request, actor: A } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("A explicitly chooses the opposing player before the ability is announced");
    };
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let chooser = duel.observe(A).unwrap();
    assert_eq!(chooser.opponent_request(), Some(request));
    let [opponent] = chooser.candidates().unwrap() else {
        panic!("exactly the other seat is visible");
    };
    assert_eq!(
        (opponent.kind, opponent.aux),
        (CHOOSE_OPPONENT, u16::from(B.index()))
    );
    let opponent = opponent.to_le_bytes();
    let response = OpponentResponse { request, option: 0 };
    assert!(duel.submit_opponent_trigger(B, response).is_err());
    let parent = duel.submit_opponent_trigger(A, response).unwrap();
    assert_eq!(duel.turn.priority().window(), Window::SpellPriority(A));
    for viewer in [A, B] {
        assert_eq!(
            duel.observe(viewer).unwrap().declared_chain_players(),
            [(parent, B)]
        );
    }
    assert_eq!(submit_pass(&mut duel, A), Window::SpellPriority(B));
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(parent));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        (0..16).find_map(|_| {
            let step = duel.advance_effect(budget).unwrap();
            (!matches!(step, ChainProgress::Effect(Progress::Running))).then_some(step)
        }),
        Some(ChainProgress::CleaningUp {
            id: parent,
            entered: None
        })
    );
    let [physical] = duel.world().members(b_chain).unwrap() else {
        panic!("the resolving Roost creates exactly one pending Bird");
    };
    let physical = *physical;
    let pending = duel.world().bind_entity(physical).unwrap();
    let bird_definition = duel.world().resolve_entity(pending).unwrap().definition;
    let bird_print = &pack.body.cards[bird_definition.0 as usize];
    assert_eq!(
        pack.body.strings[bird_print.card_id.to_native() as usize].as_str(),
        "riftbound:bird"
    );
    assert!(duel.turn.priority().chain().is_empty());
    assert!(duel.observe(B).unwrap().token_destination().is_none());
    let cleanup = duel.finish_chain_cleanup(parent).unwrap();
    let mut destinations = Vec::new();
    let (ready, destination) = if let Some(option) = answer {
        assert_eq!(cleanup, Window::CleaningUp(parent));
        assert_eq!(duel.finish_chain_cleanup(parent).unwrap(), cleanup);
        let PriorityPrompt::TokenDestination { request, actor: B } =
            duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the pending Bird's owner chooses while the parent stays in cleanup");
        };
        let observer = duel.observe(B).unwrap();
        assert_eq!(observer.priority, None);
        assert_eq!(observer.choice_schema(), Some(ChoiceSchema::Option));
        assert_eq!(
            observer.token_destination(),
            Some((request, [b_base, field].as_slice()))
        );
        assert_eq!(
            observer.cards_in(b_chain).unwrap()[0].definition,
            bird_definition
        );
        let mut session = RiftboundSession::new(duel.clone());
        let SessionProgress::Choice(prompt) = session.advance().unwrap() else {
            panic!("the session must expose the token destination choice");
        };
        assert!(matches!(
            prompt.phase,
            SessionPhase::Priority(PriorityPrompt::TokenDestination { .. })
        ));
        assert_eq!(session.public_prompt_context(A), None);
        let context = session.public_prompt_context(B).unwrap();
        assert_eq!(context.source_chain_id, Some(parent));
        assert_eq!(context.source_card_def, Some(bird_definition));
        assert!(context.is_effect_resolution);
        destinations.extend(
            observer
                .candidates()
                .unwrap()
                .iter()
                .map(|candidate| candidate.to_le_bytes()),
        );
        let a_observer = duel.observe(A).unwrap();
        assert_eq!(a_observer.token_destination(), None);
        assert!(a_observer.candidates().is_none());
        assert!(duel.project(None).is_err());
        let response = TokenDestinationResponse { request, option };
        assert!(duel.submit_token_destination(A, response).is_err());
        let stale = TokenDestinationResponse {
            request: NonZeroU32::new(request.get() - 1).unwrap(),
            option,
        };
        assert!(duel.submit_token_destination(B, stale).is_err());
        assert_eq!(
            duel.open_priority(routes, &[]).unwrap(),
            PriorityPrompt::TokenDestination { request, actor: B }
        );
        let ready = duel.submit_token_destination(B, response).unwrap();
        assert!(duel.submit_token_destination(B, response).is_err());
        (ready, [b_base, field][usize::from(option)])
    } else {
        assert!(duel.observe(B).unwrap().token_destination().is_none());
        (cleanup, b_base)
    };
    let Window::ReadyToResolve(token) = ready else {
        panic!("the scheduled Bird resolves automatically without opening priority");
    };
    assert_ne!(token, parent);
    let Item::Token(queued) = &duel.turn.priority().chain().last().unwrap().payload else {
        panic!("the pending Chain entity remains the same token");
    };
    assert_eq!(
        (queued.actor, queued.object, queued.producer()),
        (B, pending, parent)
    );
    assert_eq!(duel.world().locate(physical).unwrap().zone, b_chain);
    assert!(duel.turn.priority().showdown().is_none());
    duel.rebuild_observers(None).unwrap();
    for seat in [A, B] {
        let view = duel.observe(seat).unwrap();
        assert!(view.candidates().is_none());
        let chain = view.public_chain_items();
        let projected = chain.last().unwrap();
        assert_eq!(projected.chain_id, token);
        assert_eq!(projected.kind, PublicChainItemKind::Token);
        assert_eq!(projected.target_chain_ids, [parent]);
        assert_eq!(projected.target_zone, Some(destination));
        assert_eq!(projected.declared_card_def, Some(bird_definition));
        assert_eq!(
            projected.physical_handle,
            Some(view.cards_in(b_chain).unwrap()[0].handle)
        );
    }
    let ChainProgress::CleaningUp {
        id,
        entered: Some(bird),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("the Bird enters before its own cleanup");
    };
    assert_eq!(id, token);
    assert_eq!(
        (bird.object.entity, bird.actor, bird.destination),
        (physical, B, destination)
    );
    let board = [A, B].map(|seat| {
        let view = duel.observe(seat).unwrap();
        assert!(view.cards_in(b_chain).unwrap().is_empty());
        let cards = view.cards_in(destination).unwrap();
        let bird = cards
            .iter()
            .find(|card| card.definition == bird_definition)
            .unwrap();
        assert_eq!(
            (bird.owner, bird.controller, bird.orientation),
            (B, B, EXHAUSTED)
        );
        cards.to_vec()
    });
    assert_eq!(duel.finish_chain_cleanup(token).unwrap(), Window::Main(A));
    assert!(duel.turn.priority().showdown().is_none());
    assert_eq!(duel.turn.active(), A);
    RoostReplay {
        deployment,
        parent,
        token,
        opponent,
        destinations,
        bird,
        board,
    }
}
