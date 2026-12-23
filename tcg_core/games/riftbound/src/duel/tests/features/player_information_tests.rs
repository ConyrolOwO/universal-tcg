use crate::{
    hidden::HideChoice,
    main_deck::{DeckEvent, VisibleDeckEvent},
    points::{PointAward, PointOutcome, PointReason},
    resources::{PowerRequirement, RuneDomain, printed_box},
    triggers::opponent_ballot::{CHOOSE_OPPONENT, OpponentResponse},
};

use super::*;

#[test]
#[ignore = "requires the signed V136 543+ candidate at TCG_RIFTBOUND_V136_PACK"]
fn v136_scuttle_declares_the_opponent_and_expires_facedown_visibility() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let pack = read_pack(&bytes).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let routes = |_: &WorldState, _: MoveRoute| RouteRule::default();
    let mut duel = setup_duel_without_abandoned_hall(
        &pack,
        include_str!(
            "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
        ),
    );
    let zones = duel.zones();
    let a_base = zones.owned(a, SeatZone::Base).unwrap();
    let a_hand = zones.owned(a, SeatZone::Hand).unwrap();
    let a_deck = zones.owned(a, SeatZone::Deck).unwrap();
    let b_hand = zones.owned(b, SeatZone::Hand).unwrap();
    let source = place(&mut duel, "riftbound:scuttle-crab", a, a_hand);
    let play = duel.world().resolve_entity(source).unwrap().definition;
    fund(&mut duel, &pack, a, play);
    let top = duel.world().members(a_deck).unwrap()[0];
    let id = duel
        .deploy(DeploymentChoice {
            actor: a,
            source,
            destination: a_base,
            accelerate: false,
        })
        .unwrap();
    let ChainProgress::CleaningUp {
        entered: Some(crab),
        ..
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("Scuttle Crab enters as a physical unit");
    };
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let draw = duel
        .place_trigger(
            a,
            0,
            Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            },
        )
        .unwrap()
        .unwrap();
    assert_ne!(draw, id);
    assert_eq!(
        duel.finish_trigger_placement().unwrap(),
        Window::SpellPriority(a)
    );
    submit_pass(&mut duel, a);
    assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(draw));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: draw,
            entered: None
        }
    );
    assert_eq!(duel.finish_chain_cleanup(draw).unwrap(), Window::Main(a));
    assert_eq!(duel.world().locate(top).unwrap().zone, a_hand);

    duel.begin_ending(a).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), b);
    duel.awaken(false).unwrap();
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn.base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    for field in zones.fields {
        place(&mut duel, "riftbound:watchful-sentry", b, field);
    }
    for field in &mut duel.fields {
        field.controller = Some(b);
    }
    duel.sync_site_controllers();
    let first = place(&mut duel, "riftbound:consult-the-past", b, b_hand);
    let future = place(&mut duel, "riftbound:hidden-blade", b, b_hand);
    let kill = place(&mut duel, "riftbound:vengeance", b, b_hand);
    let kill_definition = duel.world().resolve_entity(kill).unwrap().definition;
    let hidden_power = duel.rules.runes.power(RuneDomain::Fury);
    duel.resources.set(b, hidden_power, 2).unwrap();
    duel.hide(HideChoice {
        actor: b,
        source: first,
        site: zones.fields[0],
    })
    .unwrap();
    let first_back = duel
        .observe(a)
        .unwrap()
        .hidden_cards_with_faces()
        .next()
        .unwrap();
    assert!(first_back.face.is_none());
    fund(&mut duel, &pack, b, kill_definition);
    let kill = duel
        .cast(SpellChoice {
            actor: b,
            source: kill,
            targets: &[vec![crab.object]],
            chain_target: None,
        })
        .unwrap();
    submit_pass(&mut duel, b);
    assert_eq!(submit_pass(&mut duel, a), Window::ReadyToResolve(kill));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: kill,
            entered: None
        }
    );
    assert_eq!(duel.pending_triggers().len(), 1);
    duel.begin_trigger_placement().unwrap();
    let PriorityPrompt::TriggerOpponent { request, actor } =
        duel.open_priority(routes, &[]).unwrap()
    else {
        panic!("mandatory Deathknell names the opposing player explicitly");
    };
    assert_eq!(actor, a);
    assert!(duel.turn.priority().chain().is_empty());
    assert!(duel.observe(b).unwrap().candidates().is_none());
    let chooser = duel.observe(a).unwrap();
    assert_eq!(chooser.opponent_request(), Some(request));
    let [opponent] = chooser.candidates().unwrap() else {
        panic!("there is one opposing seat");
    };
    assert_eq!(opponent.kind, CHOOSE_OPPONENT);
    assert_eq!(opponent.aux, u16::from(b.index()));
    let answer = OpponentResponse { request, option: 0 };
    assert!(duel.submit_opponent_trigger(b, answer).is_err());
    let death = duel.submit_opponent_trigger(a, answer).unwrap();
    assert!(duel.submit_opponent_trigger(a, answer).is_err());
    for viewer in [a, b] {
        assert_eq!(
            duel.observe(viewer).unwrap().declared_chain_players(),
            &[(death, b)]
        );
    }
    let mut expected: Vec<_> = duel
        .world()
        .members(b_hand)
        .unwrap()
        .iter()
        .map(|&entity| duel.world().entity(entity).unwrap().definition)
        .collect();
    expected.sort_unstable_by_key(|card| card.0);
    let experience = ResourceId(pack_symbol(pack.body, "resource", "experience").unwrap() as u8);
    let before = duel.resources.amount(a, experience).unwrap_or(0);
    submit_pass(&mut duel, a);
    assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(death));
    duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap();
    let mut progress = duel.advance_effect(1).unwrap();
    while matches!(progress, ChainProgress::Effect(Progress::Running)) {
        if let Some(InformationEvent::HandRevealed(event)) =
            duel.observe(a).unwrap().information_events().next()
        {
            assert_eq!(event.cards, expected);
            assert_eq!(event.player, b);
            assert_eq!(
                duel.observe(a).unwrap().cards_in(b_hand).unwrap().len(),
                expected.len()
            );
            break;
        }
        progress = duel.advance_effect(1).unwrap();
    }
    assert!(matches!(progress, ChainProgress::Effect(Progress::Running)));
    assert_eq!(
        duel.advance_effect(32).unwrap(),
        ChainProgress::CleaningUp {
            id: death,
            entered: None
        }
    );
    assert_eq!(duel.finish_chain_cleanup(death).unwrap(), Window::Main(b));
    assert_eq!(duel.resources.amount(a, experience), Some(before + 1));
    assert!(
        duel.observe(a)
            .unwrap()
            .cards_in(b_hand)
            .unwrap()
            .is_empty()
    );
    let actor = duel.observe(a).unwrap();
    assert!(matches!(
        actor.information_events().collect::<Vec<_>>()[..],
        [
            InformationEvent::HandRevealed(_),
            InformationEvent::FacedownViewingGranted(_),
            InformationEvent::HandRevealEnded(_),
        ]
    ));
    let opponent = duel.observe(b).unwrap();
    assert!(matches!(
        opponent.information_events().collect::<Vec<_>>()[..],
        [
            InformationEvent::HandRevealed(_),
            InformationEvent::HandRevealEnded(_),
        ]
    ));
    let known = actor.hidden_cards_with_faces().next().unwrap();
    assert_eq!(known.back, first_back.back);
    assert_eq!(
        known.face.unwrap(),
        duel.world().resolve_entity(first).unwrap().definition
    );
    duel.resources.set(b, hidden_power, 1).unwrap();
    duel.hide(HideChoice {
        actor: b,
        source: future,
        site: zones.fields[1],
    })
    .unwrap();
    let known: Vec<_> = duel.observe(a).unwrap().hidden_cards_with_faces().collect();
    assert_eq!(known.len(), 2);
    assert!(known.iter().all(|card| card.face.is_some()));
    duel.begin_ending(b).unwrap();
    assert_eq!(duel.finish_ending().unwrap(), a);
    let expired: Vec<_> = duel.observe(a).unwrap().hidden_cards_with_faces().collect();
    assert_eq!(
        expired.iter().map(|entry| entry.back).collect::<Vec<_>>(),
        known.iter().map(|entry| entry.back).collect::<Vec<_>>()
    );
    assert!(expired.iter().all(|entry| entry.face.is_none()));
    for zone in zones.concealed {
        assert!(duel.observe(a).unwrap().cards_in(zone).unwrap().is_empty());
        assert_eq!(duel.observe(b).unwrap().cards_in(zone).unwrap().len(), 1);
    }
}

fn fund(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    pack: &tcg_pack::PackView<'_>,
    actor: SeatId,
    definition: CardDefId,
) {
    let price = printed_box(pack.body, definition).unwrap();
    duel.resources
        .set(actor, duel.rules.runes.energy(), price.energy)
        .unwrap();
    if let PowerRequirement::OneOf { amount, domains } = price.power {
        duel.resources
            .set(actor, duel.rules.runes.power(domains[0]), amount)
            .unwrap();
    }
}

#[test]
#[ignore = "requires the frozen 543-slot V136 candidate"]
fn v136_suave_finished_draws_stop_on_the_terminal_seat() {
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_V136_PACK").unwrap()).unwrap();
    let mut aligned = tcg_pack::game_pack::PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    for (empty, score) in [
        (None, 0),
        (Some(a), 6),
        (Some(a), 7),
        (Some(b), 6),
        (Some(b), 7),
    ] {
        let mut duel = setup_duel(
            &pack,
            include_str!(
                "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
            ),
        );
        let zones = duel.zones();
        let deck = |player| zones.owned(player, SeatZone::Deck).unwrap();
        let hand = |player| zones.owned(player, SeatZone::Hand).unwrap();
        let top = [
            duel.world().members(deck(a)).unwrap()[0],
            duel.world().members(deck(b)).unwrap()[0],
        ];
        let other = |seat| if seat == a { b } else { a };
        if let Some(seat) = empty {
            let banish = zones.owned(seat, SeatZone::Banish).unwrap();
            let deck_cards = duel.world().members(deck(seat)).unwrap().to_vec();
            assert!(
                duel.world()
                    .members(zones.owned(seat, SeatZone::Trash).unwrap())
                    .unwrap()
                    .is_empty()
            );
            for object in deck_cards {
                let slot = duel.world().members(banish).unwrap().len() as u16;
                duel.entry
                    .world
                    .move_entity(
                        object,
                        Location { zone: banish, slot },
                        IncarnationChange::Advance,
                    )
                    .unwrap();
            }
            duel.turn
                .scores_mut()
                .gain_points(
                    PointAward {
                        actor: other(seat),
                        amount: score,
                        reason: PointReason::CardEffect,
                        site: None,
                    },
                    false,
                    false,
                )
                .unwrap();
        }
        let unit = place(&mut duel, "riftbound:suave-negotiator", a, hand(a));
        for _ in 0..3 {
            place(
                &mut duel,
                "riftbound:chaos-rune",
                a,
                zones.owned(a, SeatZone::Runes).unwrap(),
            );
        }
        let base = zones.owned(a, SeatZone::Base).unwrap();
        duel.deploy(DeploymentChoice {
            actor: a,
            source: unit,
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
        assert_eq!(duel.pending_triggers().len(), 1);
        duel.begin_trigger_placement().unwrap();
        let route = |_: &WorldState, _: MoveRoute| RouteRule::default();
        let PriorityPrompt::TriggerOpponent { request, actor } =
            duel.open_priority(route, &[]).unwrap()
        else {
            panic!("Suave Negotiator explicitly declares the opponent");
        };
        assert_eq!(actor, a);
        let id = duel
            .submit_opponent_trigger(a, OpponentResponse { request, option: 0 })
            .unwrap();
        assert_eq!(
            duel.observe(b).unwrap().declared_chain_players(),
            &[(id, b)]
        );
        assert_eq!(duel.turn().priority().window(), Window::SpellPriority(a));
        submit_pass(&mut duel, a);
        assert_eq!(submit_pass(&mut duel, b), Window::ReadyToResolve(id));
        assert_eq!(
            duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
                .unwrap(),
            ChainProgress::Effect(Progress::Running)
        );
        let before = duel.deck_actions().len();
        let progress = duel.advance_effect(80).unwrap();
        let draws = &duel.deck_actions()[before..];
        let actual = draws.iter().map(|draw| draw.player).collect::<Vec<_>>();
        assert_eq!(
            actual,
            if empty == Some(a) {
                vec![a]
            } else {
                vec![a, b]
            }
        );
        if let Some(seat) = empty {
            let winner = other(seat);
            assert_eq!(progress, ChainProgress::Finished(winner));
            assert_eq!(duel.turn().priority().window(), Window::Ended);
            assert!(duel.turn().priority().chain().is_empty());
            let terminal = draws.last().unwrap();
            assert_eq!((terminal.count, terminal.winner), (0, Some(winner)));
            let totals = terminal
                .events
                .iter()
                .filter_map(|event| match event {
                    DeckEvent::Points(PointOutcome::Gained { total, .. }) => Some(*total),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(totals, [score + 1, score + 2]);
            assert_eq!(
                terminal
                    .events
                    .iter()
                    .filter(|event| matches!(event, DeckEvent::BurnOut { recycled: 0 }))
                    .count(),
                2
            );
            let available = top[usize::from(winner.index())];
            let expected = if empty == Some(a) {
                deck(winner)
            } else {
                hand(winner)
            };
            assert_eq!(duel.entry.world.locate(available).unwrap().zone, expected);
        } else {
            assert_eq!(progress, ChainProgress::CleaningUp { id, entered: None });
            for (player, draw) in [a, b].iter().zip(draws) {
                let top_card = top[usize::from(player.index())];
                assert_eq!(
                    duel.entry.world.locate(top_card).unwrap().zone,
                    hand(*player)
                );
                assert!(
                    matches!(draw.visible_to(other(*player)).next().unwrap(), VisibleDeckEvent::Taken { count: 1, cards, .. } if cards.is_empty())
                );
                assert!(
                    matches!(draw.visible_to(*player).next().unwrap(), VisibleDeckEvent::Taken { count: 1, cards, .. } if cards.len() == 1)
                );
            }
        }
    }
}
