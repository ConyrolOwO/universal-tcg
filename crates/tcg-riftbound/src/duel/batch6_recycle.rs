//! Recycle only the unchosen cards, with owner-specific destinations.
use super::batch4_burrow::*;
use super::batch5b_ezreal::{B, candidates, fixture, put, start, submit};
use super::*;

fn select(session: &mut Session<'_>, selected: &[EntityRef]) {
    let choices = candidates(session);
    let indices = selected
        .iter()
        .map(|card| choices.iter().position(|other| other == card).unwrap() as u16)
        .collect();
    submit(session, SessionInput::Set(indices));
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn forge_recruits_then_kills_itself_before_recycling_zero_to_four_cards() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    for count in [0, 1, 4] {
        let mut game = fixture(&pack);
        let forge = put(&mut game, "forge-of-the-future", A, SeatZone::Hand);
        let animus = put(&mut game, "lingering-animus", A, SeatZone::Hand);
        let own = put(&mut game, "discipline", A, SeatZone::Trash);
        let remote = put(&mut game, "veteran-poro", B, SeatZone::Trash);
        let spell = put(&mut game, "discipline", B, SeatZone::Trash);
        let unchosen = put(&mut game, "veteran-poro", B, SeatZone::Trash);
        let base = zone(&game, SeatZone::Base);
        let trash = zone(&game, SeatZone::Trash);
        let mut session = Session::new(game);
        start(&mut session, forge, PriorityActionKind::PlayGear);
        settle(&mut session);
        let game = session.duel();
        let entered = game.world().bind_entity(forge.entity).unwrap();
        let cards = game.world().members(base).unwrap();
        assert_eq!(cards.len(), 2);
        let unit = cards.iter().find(|&&e| e != forge.entity).unwrap();
        let def = game.world().entity(*unit).unwrap().definition;
        assert_eq!(
            game.pack.strings[game.pack.cards[def.0 as usize].card_id.to_native() as usize]
                .as_str(),
            "riftbound:recruit"
        );
        start(&mut session, entered, PriorityActionKind::ActivateGear);
        assert_eq!(
            session.duel().world().locate(forge.entity).unwrap().zone,
            trash
        );
        assert_eq!(settle(&mut session).phase, SessionPhase::Effect);
        let consumed = session.duel().world().bind_entity(forge.entity).unwrap();
        let choices = candidates(&mut session);
        assert_eq!(choices.len(), 5);
        assert_eq!(
            session.observe(A).unwrap().choice_schema(),
            Some(ChoiceSchema::Set { min: 0, max: 4 })
        );
        let chosen = [consumed, remote, own, spell];
        select(&mut session, &chosen[..count]);
        settle(&mut session);
        let game = session.duel();
        for (i, card) in chosen.into_iter().chain([unchosen]).enumerate() {
            let owner = if i == 0 || i == 2 { A } else { B };
            let location = if i < count {
                SeatZone::Deck
            } else {
                SeatZone::Trash
            };
            assert_eq!(
                game.world().locate(card.entity).unwrap().zone,
                game.zones().owned(owner, location).unwrap()
            );
        }
        start(&mut session, animus, PriorityActionKind::PlayUnit);
        settle(&mut session);
        assert_eq!(
            session
                .duel()
                .world()
                .entity(animus.entity)
                .unwrap()
                .orientation,
            READY
        );
    }
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn divine_judgment_keeps_two_of_each_per_seat_and_cleans_up_tokens_attachments_and_sites() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = fixture(&pack);
    let spell = put(&mut game, "divine-judgment", A, SeatZone::Hand);
    let zones = game.zones();
    let attached = pack_symbol(game.pack, "relation", "attached").unwrap();
    let mut owners = Vec::new();
    for (index, seat) in [A, B].into_iter().enumerate() {
        let site = zones.fields[index];
        let host = place(&mut game, "riftbound:veteran-poro", seat, site);
        let gear = place(&mut game, "riftbound:cloth-armor", seat, site);
        game.facts.set_relation(attached, gear, host, true);
        game.fields[index].controller = Some(seat);
        let survivor = put(&mut game, "veteran-poro", seat, SeatZone::Base);
        let ally = put(&mut game, "veteran-poro", seat, SeatZone::Base);
        let token = put(&mut game, "recruit", seat, SeatZone::Base);
        let gold = put(&mut game, "gold", seat, SeatZone::Base);
        let spare = put(&mut game, "cloth-armor", seat, SeatZone::Base);
        let recycled = put(&mut game, "cloth-armor", seat, SeatZone::Base);
        for _ in 0..3 {
            put(&mut game, "mind-rune", seat, SeatZone::Runes);
        }
        let hand = zones.owned(seat, SeatZone::Hand).unwrap();
        let rune = zones.owned(seat, SeatZone::Runes).unwrap();
        let first_pair = |zone| {
            game.world().members(zone).unwrap()[..2]
                .iter()
                .map(|&e| game.world().bind_entity(e).unwrap())
                .collect::<Vec<_>>()
        };
        owners.push((
            seat,
            [
                vec![survivor, ally],
                vec![gear, spare],
                first_pair(rune),
                first_pair(hand),
            ],
            [host, recycled],
            [token, gold],
        ));
    }
    game.sync_site_controllers();
    let mut session = Session::new(game);
    start(&mut session, spell, PriorityActionKind::PlaySpell);
    if matches!(
        settle(&mut session).phase,
        SessionPhase::Priority(PriorityPrompt::SpellResources { .. })
    ) {
        choose(&mut session, |c| {
            c.kind == crate::spells::CONTINUE_SPELL_PAYMENT
        });
    }
    let mut returned = Vec::new();
    for (seat, pairs, _, _) in &owners {
        for (i, pair) in pairs.iter().enumerate() {
            let request = settle(&mut session);
            assert_eq!(request.actor, *seat);
            assert!(
                matches!(
                    request.phase,
                    SessionPhase::Effect
                        | SessionPhase::Priority(PriorityPrompt::HandSelection { .. })
                ),
                "category {i}, {request:?}"
            );
            let candidates = candidates(&mut session);
            assert!(candidates.len() > 2);
            if i == 3 {
                let other = if *seat == A { B } else { A };
                assert!(
                    session
                        .observe(other)
                        .unwrap()
                        .cards_in(zones.owned(*seat, SeatZone::Hand).unwrap())
                        .unwrap()
                        .is_empty()
                );
            }
            if i >= 2 {
                for card in candidates.iter().filter(|card| !pair.contains(card)) {
                    let destination = if i == 2 {
                        SeatZone::RuneDeck
                    } else {
                        SeatZone::Deck
                    };
                    returned.push((*card, zones.owned(*seat, destination).unwrap()));
                }
            }
            select(&mut session, pair);
        }
    }
    for seat in [A, B] {
        let deck = zones.owned(seat, SeatZone::RuneDeck).unwrap();
        let mut pending = returned
            .iter()
            .filter_map(|&(card, destination)| (destination == deck).then_some(card))
            .collect::<Vec<_>>();
        let mut order = Vec::new();
        while pending.len() > 1 {
            let request = settle(&mut session);
            assert_eq!(request.actor, seat);
            assert!(matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::RuneRecycle { .. })
            ));
            let card = pending.pop().unwrap();
            order.push(card.entity);
            select(&mut session, &[card]);
        }
        order.extend(pending.iter().map(|card| card.entity));
        settle(&mut session);
        assert!(
            session
                .duel()
                .world()
                .members(deck)
                .unwrap()
                .ends_with(&order)
        );
    }
    settle(&mut session);
    let game = session.duel();
    assert_eq!(game.turn.priority().window(), Window::Main(A));
    for (seat, pairs, objects, tokens) in owners {
        for pair in pairs.iter() {
            assert!(pair.iter().all(|&e| game.is_live(e)));
        }
        for object in objects {
            assert_eq!(
                game.world().locate(object.entity).unwrap().zone,
                zones.owned(seat, SeatZone::Deck).unwrap()
            );
        }
        for token in tokens {
            assert!(game.world().locate(token.entity).is_none());
        }
        assert_eq!(game.facts.relation_target(attached, pairs[1][0]), None);
        assert_eq!(
            game.entity_zone(pairs[1][0]),
            zones.owned(seat, SeatZone::Base)
        );
        for kind in [SeatZone::Runes, SeatZone::Hand] {
            assert_eq!(
                game.world()
                    .members(zones.owned(seat, kind).unwrap())
                    .unwrap()
                    .len(),
                2
            );
        }
    }
    for (card, destination) in returned {
        assert_eq!(game.world().locate(card.entity).unwrap().zone, destination);
    }
    assert!(
        game.fields
            .iter()
            .take(2)
            .all(|field| field.controller.is_none())
    );
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn judgment_skips_small_categories_including_empty_hands() {
    let bytes = candidate_archive();
    let pack = read_pack(&bytes).unwrap();
    let mut game = fixture(&pack);
    for seat in [A, B] {
        let trash = game.zones().owned(seat, SeatZone::Trash).unwrap();
        let hand = game.zones().owned(seat, SeatZone::Hand).unwrap();
        let cards = game
            .world()
            .members(hand)
            .unwrap()
            .iter()
            .map(|&e| game.world().bind_entity(e).unwrap())
            .collect::<Vec<_>>();
        game.discard_hand_cards(seat, &cards, trash).unwrap();
    }
    let unit = put(&mut game, "veteran-poro", B, SeatZone::Base);
    let gear = put(&mut game, "cloth-armor", A, SeatZone::Base);
    let spell = put(&mut game, "divine-judgment", A, SeatZone::Hand);
    let mut session = Session::new(game);
    start(&mut session, spell, PriorityActionKind::PlaySpell);
    settle(&mut session);
    assert_eq!(session.duel().turn.priority().window(), Window::Main(A));
    assert!(session.duel().is_live(unit) && session.duel().is_live(gear));
}
