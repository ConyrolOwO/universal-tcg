use crate::{
    resources::RuneDomain, spells::SpellOpponentResponse,
    triggers::opponent_ballot::CHOOSE_OPPONENT,
};

use super::*;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();

// RB-OURS-003. CR 820.3 repeats the instructions on the same chain item.
// CR 425.3.a reveals the Hand as it exists at each instruction.
#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn rb_ours_003_repeated_decree_refreshes_the_hand_without_extending_visibility() {
    use super::batch4_burrow::{Session, next};
    use super::batch5b_ezreal::{candidates, put, submit};
    use super::batch6_units::{act, funded, select, settle};

    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut duel = funded(&pack);
    let hand = duel.zones().owned(B, SeatZone::Hand).unwrap();
    let first = put(&mut duel, "card-sharp", B, SeatZone::Hand);
    let second = put(&mut duel, "premonition", B, SeatZone::Hand);
    let count = duel.world().members(hand).unwrap().len();
    let source = put(&mut duel, "decree-of-strength", A, SeatZone::Hand);
    duel.facts.next_spell_repeats[0] = 1;
    let mut s = Session::new(duel);
    act(&mut s, source, PriorityActionKind::PlaySpell, None);
    let mut paid = false;
    for _ in 0..4 {
        match next(&mut s).phase {
            SessionPhase::Priority(PriorityPrompt::SpellOpponent { .. }) => {
                submit(&mut s, SessionInput::Option(0));
            }
            SessionPhase::Priority(PriorityPrompt::SpellRepeat { .. }) => {
                let (_, options) = s.observe(A).unwrap().spell_repeat().unwrap();
                let i = options
                    .iter()
                    .position(|d| matches!(d, RepeatDecision::Pay { .. }))
                    .unwrap();
                submit(&mut s, SessionInput::Option(i as u16));
                paid = true;
            }
            _ => break,
        }
    }
    assert!(paid);
    for (target, size) in [(first, count), (second, count - 1)] {
        assert!(matches!(
            settle(&mut s).phase,
            SessionPhase::Priority(PriorityPrompt::RevealedHand { actor: A, .. })
        ));
        assert_eq!(s.observe(A).unwrap().cards_in(hand).unwrap().len(), size);
        let legal = candidates(&mut s);
        assert!(legal.contains(&target));
        assert_eq!(legal.contains(&first), target == first);
        select(&mut s, target);
    }
    settle(&mut s);
    let view = s.observe(A).unwrap();
    assert!(view.cards_in(hand).unwrap().is_empty());
    assert_eq!(s.duel().world().members(hand).unwrap().len(), count - 2);
    let events = view.information_events().collect::<Vec<_>>();
    let [
        InformationEvent::HandRevealed(a),
        InformationEvent::HandRevealed(b),
        InformationEvent::HandRevealEnded(end),
    ] = events.as_slice()
    else {
        panic!("both reveals share a single cleanup");
    };
    assert_eq!(a.item, b.item);
    assert_eq!(end.item, a.item);
    assert_eq!((a.cards.len(), b.cards.len()), (count, count - 1));
}

#[test]
#[ignore = "requires the signed V136 Sabotage and Decree of Strength candidate"]
fn v136_sabotage_and_decree_declare_then_choose_only_their_printed_filter() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    for (card, power, first) in [
        ("riftbound:sabotage", 1, "riftbound:long-sword"),
        ("riftbound:decree-of-strength", 0, "riftbound:card-sharp"),
    ] {
        for card_owner in [None, Some(B), Some(A)] {
            verify_hand_spell(&pack, card, power, first, card_owner);
        }
    }
}

fn verify_hand_spell(
    pack: &PackView<'_>,
    card: &str,
    power: u32,
    first: &str,
    card_owner: Option<SeatId>,
) {
    let mut duel = setup_duel(
        pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    );
    let zones = duel.zones();
    let a_hand = zones.owned(A, SeatZone::Hand).unwrap();
    let a_chain = zones.owned(A, SeatZone::Chain).unwrap();
    let b_hand = zones.owned(B, SeatZone::Hand).unwrap();
    let b_deck = zones.owned(B, SeatZone::Deck).unwrap();
    let b_banish = zones.owned(B, SeatZone::Banish).unwrap();
    let a_deck = zones.owned(A, SeatZone::Deck).unwrap();
    let original_decks = [a_deck, b_deck].map(|deck| duel.world().members(deck).unwrap().to_vec());
    let original_hand = duel.world().members(b_hand).unwrap().to_vec();
    for card in original_hand {
        let slot = duel.world().members(b_banish).unwrap().len() as u16;
        duel.entry
            .world
            .move_entity(
                card,
                Location {
                    zone: b_banish,
                    slot,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
    }
    place(&mut duel, "riftbound:bewitching-spirit", B, b_hand);
    let targets = card_owner.map(|owner| {
        let sabotage = first == "riftbound:long-sword";
        let mind_unit = place(
            &mut duel,
            "riftbound:card-sharp",
            if sabotage { B } else { owner },
            b_hand,
        );
        let mind_spell = place(&mut duel, "riftbound:premonition", B, b_hand);
        let gear = place(
            &mut duel,
            "riftbound:long-sword",
            if sabotage { owner } else { B },
            b_hand,
        );
        [
            if first == "riftbound:long-sword" {
                gear
            } else {
                mind_unit
            },
            mind_spell,
        ]
    });
    let source = place(&mut duel, card, A, a_hand);
    let body = duel.rules.runes.power(RuneDomain::Body);
    let energy = duel.rules.runes.energy();
    duel.resources.set(A, energy, 1).unwrap();
    duel.resources.set(A, body, power).unwrap();
    assert!(
        duel.cast(SpellChoice {
            actor: A,
            source,
            targets: &[],
            chain_target: None
        })
        .is_err()
    );
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let PriorityPrompt::Choice { request, actor: A } = duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("the signed spell appears in Main");
    };
    let view = duel.observe(A).unwrap();
    let (index, action) =
        view.candidates()
            .unwrap()
            .iter()
            .enumerate()
            .find(|(_, action)| {
                action.kind == PriorityActionKind::PlaySpell as u16
                    && action.subject.and_then(|handle| {
                        duel.entry.observers[0].resolve_handle(duel.world(), handle)
                    }) == Some(source)
            })
            .unwrap();
    assert_eq!(
        view.priority_cost(action.cost_ref),
        Some(ActionCost { energy: 1, power })
    );
    let PrioritySubmission::SpellOpponent(request) = duel
        .submit_priority(
            A,
            PriorityResponse {
                request,
                option: index as u16,
            },
            routes,
        )
        .unwrap()
    else {
        panic!("the authorized play explicitly declares the opposing player");
    };
    assert_eq!(
        duel.open_priority(routes, &[]).unwrap(),
        PriorityPrompt::SpellOpponent { request, actor: A }
    );
    assert!(duel.world().members(a_chain).unwrap().is_empty());
    assert!(duel.turn.priority().chain().is_empty());
    assert_eq!(duel.resources.amount(A, energy), Some(1));
    assert_eq!(duel.resources.amount(A, body), Some(power));
    assert_eq!(
        duel.observe(A).unwrap().spell_opponent_request(),
        Some(request)
    );
    assert_eq!(duel.observe(A).unwrap().cards_in(b_hand).unwrap(), []);
    assert!(
        duel.observe(A)
            .unwrap()
            .information_events()
            .next()
            .is_none()
    );
    assert!(duel.observe(B).unwrap().candidates().is_none());
    let view = duel.observe(A).unwrap();
    let [other] = view.candidates().unwrap() else {
        panic!("only B may be named");
    };
    assert_eq!(
        (other.kind, other.aux),
        (CHOOSE_OPPONENT, u16::from(B.index()))
    );
    let response = SpellOpponentResponse { request, option: 0 };
    assert!(duel.submit_spell_opponent(B, response).is_err());
    assert!(
        duel.submit_spell_opponent(
            A,
            SpellOpponentResponse {
                option: 1,
                ..response
            }
        )
        .is_err()
    );
    let id = duel.submit_spell_opponent(A, response).unwrap();
    assert!(duel.submit_spell_opponent(A, response).is_err());
    let Item::Spell(paid) = &duel.turn.priority().chain()[0].payload else {
        panic!("the spell enters once with its protected declaration");
    };
    assert_eq!(paid.paid.receipt.spent_amount(A, energy), 1);
    assert_eq!(paid.paid.receipt.spent_amount(A, body), power);
    for viewer in [A, B] {
        let chain = duel.observe(viewer).unwrap().public_chain_items();
        assert_eq!(chain[0].target_player, Some(B));
        assert_eq!(
            duel.observe(viewer).unwrap().declared_chain_players(),
            [(id, B)]
        );
        assert!(
            duel.observe(viewer)
                .unwrap()
                .information_events()
                .next()
                .is_none()
        );
    }
    submit_pass(&mut duel, A);
    assert_eq!(submit_pass(&mut duel, B), Window::ReadyToResolve(id));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let mut progress = duel.advance_effect(64).unwrap();
    if let Some(targets) = targets {
        let ChainProgress::Effect(Progress::NeedChoice(ballot)) = &progress else {
            panic!("the revealed Hand contains qualifying cards");
        };
        let ticket = ballot.ticket;
        let PriorityPrompt::RevealedHand { request, actor: A } =
            duel.open_priority(routes, &[]).unwrap()
        else {
            panic!("the caster alone chooses from the publicly revealed Hand");
        };
        let view = duel.observe(A).unwrap();
        assert_eq!(view.revealed_hand_request(), Some(request));
        assert_eq!(view.choice_schema(), Some(ChoiceSchema::Option));
        assert_eq!(view.cards_in(b_hand).unwrap().len(), 4);
        let ids: Vec<_> = view
            .candidates()
            .unwrap()
            .iter()
            .map(|candidate| {
                duel.entry.observers[0]
                    .resolve_handle(duel.world(), candidate.subject.unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(ids, targets);
        assert!(duel.observe(B).unwrap().candidates().is_none());
        assert_eq!(
            duel.observe(A)
                .unwrap()
                .information_events()
                .collect::<Vec<_>>(),
            duel.observe(B)
                .unwrap()
                .information_events()
                .collect::<Vec<_>>()
        );
        assert!(
            duel.resume_effect(ticket, A, &ChoiceAnswer::Entities(vec![targets[0]]))
                .is_err()
        );
        let response = RevealedHandResponse { request, option: 0 };
        assert!(duel.submit_revealed_hand(B, response).is_err());
        assert!(
            duel.submit_revealed_hand(
                A,
                RevealedHandResponse {
                    option: 2,
                    ..response
                }
            )
            .is_err()
        );
        let mut fork = duel.clone();
        for seat in [A, B] {
            let original = duel.observe(seat).unwrap();
            let copied = fork.observe(seat).unwrap();
            assert_eq!(original.candidates(), copied.candidates());
            assert_eq!(original.cards_in(b_hand), copied.cards_in(b_hand));
            assert_eq!(original.choice_schema(), copied.choice_schema());
            assert_eq!(
                original.revealed_hand_request(),
                copied.revealed_hand_request()
            );
            assert!(
                original
                    .information_events()
                    .eq(copied.information_events())
            );
        }
        assert_eq!(
            fork.open_priority(routes, &[]).unwrap(),
            duel.open_priority(routes, &[]).unwrap()
        );
        let original_rng = duel.entry.rng;
        assert_eq!(fork.entry.rng, original_rng);
        let mut expected_rng = original_rng;
        assert_eq!(
            fork.entry.rng.next_u64().unwrap(),
            expected_rng.next_u64().unwrap()
        );
        assert_eq!(duel.entry.rng, original_rng);
        assert_ne!(fork.entry.rng, original_rng);
        assert!(fork.submit_revealed_hand(B, response).is_err());

        let alternate = RevealedHandResponse {
            option: 1,
            ..response
        };
        let mut fork_result = fork.submit_revealed_hand(A, alternate).unwrap();
        if matches!(fork_result, ChainProgress::Effect(Progress::Running)) {
            fork_result = fork.advance_effect(64).unwrap();
        }
        assert_eq!(fork_result, ChainProgress::CleaningUp { id, entered: None });
        assert_eq!(fork.finish_chain_cleanup(id).unwrap(), Window::Main(A));
        assert_eq!(fork.observe(A).unwrap().cards_in(b_hand).unwrap(), []);
        assert_eq!(
            fork.world().members(b_deck).unwrap().last(),
            Some(&targets[1].entity)
        );
        assert!(fork.world().resolve_entity(targets[0]).is_some());
        assert!(fork.world().resolve_entity(targets[1]).is_none());
        assert_eq!(duel.world().members(b_deck).unwrap(), original_decks[1]);
        assert_eq!(
            duel.observe(A).unwrap().revealed_hand_request(),
            Some(request)
        );
        assert!(duel.world().resolve_entity(targets[1]).is_some());

        progress = duel.submit_revealed_hand(A, response).unwrap();
        assert!(duel.submit_revealed_hand(A, response).is_err());
        assert!(duel.observe(A).unwrap().candidates().is_none());
        if matches!(progress, ChainProgress::Effect(Progress::Running)) {
            progress = duel.advance_effect(64).unwrap();
        }
        assert!(duel.world().resolve_entity(targets[0]).is_none());
        assert!(duel.world().resolve_entity(targets[1]).is_some());
        assert!(fork.world().resolve_entity(targets[0]).is_some());
    }
    for (owner, (deck, original)) in [a_deck, b_deck].into_iter().zip(original_decks).enumerate() {
        let mut expected = original;
        if let Some([chosen, _]) = targets
            && card_owner == SeatId::new(owner as u8)
        {
            expected.push(chosen.entity);
        }
        assert_eq!(duel.world().members(deck).unwrap(), expected);
    }
    assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    assert_eq!(duel.observe(A).unwrap().cards_in(b_hand).unwrap(), []);
    for viewer in [A, B] {
        let observation = duel.observe(viewer).unwrap();
        assert!(
            matches!(observation.information_events().collect::<Vec<_>>().as_slice(), [
            InformationEvent::HandRevealed(shown), InformationEvent::HandRevealEnded(closed)
            ] if shown.item == id && shown.player == B && shown.cards.len() == if card_owner.is_some() { 4 } else { 1 }
            && closed.item == id && closed.player == B)
        );
    }
}
