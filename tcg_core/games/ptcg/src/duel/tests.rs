use std::fmt::Write;

use sha2::{Digest, Sha256};
use tcg_core::SnapshotIdentity;

use super::*;
use crate::{
    SetupProgress,
    setup::tests::{ReplayRng, archived, drive_seed_2402_opening},
};

mod scenarios;
mod seed_2402;
use seed_2402::{JOURNALS, SEARCH_AFTER, SEARCH_BEFORE, STEPS, Step, TERMINAL};

const ZONE_NAMES: [(ZoneKind, &str); 8] = [
    (ZoneKind::Deck, "deck"),
    (ZoneKind::Hand, "hand"),
    (ZoneKind::Active, "active"),
    (ZoneKind::Bench, "bench"),
    (ZoneKind::Prize, "prize"),
    (ZoneKind::Discard, "discard"),
    (ZoneKind::Attached, "attached"),
    (ZoneKind::Resolving, "resolving"),
];

fn names(zone: ZoneKind) -> &'static str {
    ZONE_NAMES[zone as usize].1
}

fn seat_name(seat: SeatId) -> &'static str {
    ["A", "B"][index(seat)]
}

fn window_name(window: DuelWindow) -> &'static str {
    match window {
        DuelWindow::Main => "main",
        DuelWindow::AttackChoice => "attack_choice",
        DuelWindow::RetreatCost => "retreat_cost",
        DuelWindow::Prizes => "prizes",
        DuelWindow::Promote => "promote",
        DuelWindow::ItemCost => "item_cost",
        DuelWindow::ItemSearch => "item_search",
    }
}

fn raw(id: EntityId) -> u16 {
    1 + id.0
}

fn token(decision: Decision) -> String {
    match decision {
        Decision::Evolve { card, target } => format!("evolve/{}/{}", raw(card), raw(target)),
        Decision::AttackChoice(card) => format!("choice/{}", raw(card)),
        Decision::Mode(id, n) => format!("mode/{id:?}/{n}"),
        Decision::Cut(card) => format!("bench-cut/{}", raw(card)),
        Decision::BlindCard(_, slot) => format!("blind/{slot}"),
        Decision::Bench(card) => format!("bench/{}", raw(card)),
        Decision::Equip { card, target } => format!("equip/{}/{}", raw(card), raw(target)),
        Decision::Attach { card, target } => format!("attach/{}/{}", raw(card), raw(target)),
        Decision::Retreat { source, target } => format!("retreat/{}/{}", raw(source), raw(target)),
        Decision::Attack { source, index } => format!("attack/{}/{}", raw(source), index),
        Decision::Ability { source, target } => format!("ability/{}/{}", raw(source), raw(target)),
        Decision::PlayStadium(card) => format!("stadium/{}", raw(card)),
        Decision::UseStadium(card) => format!("use-stadium/{}", raw(card)),
        Decision::DiscardFossil { card, replacement } => format!(
            "discard_fossil/{}/{}",
            raw(card),
            replacement.map_or(0, raw)
        ),
        Decision::PlayItem(card) => format!("play_item/{}", raw(card)),
        Decision::EndTurn => "end_turn".into(),
        Decision::Energy(card) | Decision::Promote(card) => raw(card).to_string(),
        Decision::Prize { card, position } => format!("{}/{}", raw(card), position),
        Decision::ItemPayment(card) | Decision::Search(card) => raw(card.entity).to_string(),
        Decision::TrainerAnswer(value) => value.to_string(),
    }
}

fn board_text(duel: &Duel<'_, ReplayRng>) -> String {
    let mut data = format!(
        "first={}\nactor={}\nturn={}\n",
        seat_name(duel.first),
        seat_name(duel.turn.actor),
        duel.turn.number
    );
    for seat in SEATS {
        for (kind, zone) in ZONE_NAMES {
            let members = duel
                .members(seat, kind)
                .iter()
                .copied()
                .map(raw)
                .map(|entity| entity.to_string())
                .collect::<Vec<_>>()
                .join(",");
            writeln!(&mut data, "{}.{zone}={members}", seat_name(seat)).unwrap();
        }
    }
    let damage = duel
        .world
        .entities()
        .filter_map(|(entity, _)| {
            let amount = duel.damage[entity_index(entity)];
            (amount > 0).then(|| format!("{}:{amount}", raw(entity)))
        })
        .collect::<Vec<_>>()
        .join(",");
    writeln!(&mut data, "damage={damage}").unwrap();
    let energy = duel
        .world
        .entities()
        .filter_map(|(entity, _)| {
            let relation = duel.energy[entity_index(entity)];
            relation
                .host()
                .map(|host| format!("{}:{}:{}", raw(entity), raw(host), relation.order()))
        })
        .collect::<Vec<_>>()
        .join(",");
    writeln!(&mut data, "energy={energy}").unwrap();
    data
}

fn sha(text: &str) -> String {
    format!("{:x}", Sha256::digest(text))
}

fn journal(duel: &Duel<'_, ReplayRng>, viewer: SeatId) -> Vec<String> {
    let key = |card| duel.pool.key(card).unwrap();
    let keys = |cards: &[CardDefId]| cards.iter().copied().map(key).collect::<Vec<_>>().join(",");
    let movement = |seat, from, to, count, cards: &[CardDefId]| {
        let seat = seat_name(seat);
        format!(
            "move/{seat}.{}/{seat}.{}/{count}/{}",
            names(from),
            names(to),
            keys(cards)
        )
    };
    duel.observe(viewer)
        .unwrap()
        .events
        .into_iter()
        .map(|event| match event {
            DuelEvent::Setup(SetupEvent::FirstPlayerChosen(seat)) => {
                format!("first/{}", seat_name(seat))
            }
            DuelEvent::Setup(SetupEvent::ZoneShuffled(seat)) | DuelEvent::DeckShuffled(seat) => {
                format!("shuffle/{}.deck", seat_name(seat))
            }
            DuelEvent::ZoneMoved {
                seat,
                from,
                to,
                count,
                cards,
            }
            | DuelEvent::Setup(SetupEvent::ZoneMoved {
                seat,
                from,
                to,
                count,
                cards,
            }) => movement(seat, from, to, count, &cards),
            DuelEvent::Setup(SetupEvent::SetupPlaced {
                seat,
                zone,
                count,
                cards,
            }) => format!(
                "place/{}/{}/{count}/{}",
                seat_name(seat),
                names(zone),
                keys(&cards)
            ),
            DuelEvent::Setup(SetupEvent::SetupRevealed { seat, cards }) => {
                format!("setup_reveal/{}/{}", seat_name(seat), keys(&cards))
            }
            DuelEvent::CardsRevealed { cards } => format!("reveal/{}", keys(&cards)),
            DuelEvent::Setup(SetupEvent::TurnStarted { seat, turn })
            | DuelEvent::TurnStarted { seat, turn } => format!("turn/{}/{turn}", seat_name(seat)),
            DuelEvent::EnergyAttached {
                seat,
                energy,
                target,
            } => format!("attach/{}/{}/{}", seat_name(seat), key(energy), key(target)),
            DuelEvent::PokemonRetreated { seat, card } => {
                format!("retreat/{}/{}", seat_name(seat), key(card))
            }
            DuelEvent::AttackDeclared { seat, card, attack } => {
                format!("attack/{}/{}/{attack}", seat_name(seat), key(card))
            }
            DuelEvent::DamageDealt { target, damage } => format!("damage/{}/{damage}", key(target)),
            DuelEvent::PokemonKnockedOut { seat, card } => {
                format!("ko/{}/{}", seat_name(seat), key(card))
            }
            DuelEvent::PrizesTaken { seat, count, cards } => {
                format!("prizes/{}/{count}/{}", seat_name(seat), keys(&cards))
            }
            DuelEvent::PokemonPromoted { seat, card } => {
                format!("promote/{}/{}", seat_name(seat), key(card))
            }
            DuelEvent::PokemonCheckup { after } => format!("checkup/{}", seat_name(after)),
            DuelEvent::Finished(DuelResult { winner, reason }) => {
                let reason = match reason {
                    WinReason::Prizes => "prizes",
                    WinReason::AttackEffect => "attack_effect",
                    WinReason::NoPokemon => "no_pokemon",
                    WinReason::DeckOut => "deck_out",
                };
                format!("finish/{}/{reason}", seat_name(winner))
            }
            unexpected => panic!("not part of the frozen reference duel: {unexpected:?}"),
        })
        .collect()
}

fn seed_2402() -> Duel<'static, ReplayRng> {
    let mut setup = drive_seed_2402_opening();
    assert_eq!(
        setup.advance().unwrap(),
        SetupProgress::FirstMain { seat: A }
    );
    let mut opened = setup.into_first_main().unwrap();
    opened
        .random
        .add_search_shuffle(A, SEARCH_BEFORE, SEARCH_AFTER);
    Duel::from_first_main(opened, &archived()).unwrap()
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn original_seed_2402_duel_matches_each_decision_and_terminal_journal() {
    let mut duel = seed_2402();
    for (sequence, step) in STEPS.iter().enumerate() {
        let (id, answer) = check_step(&mut duel, sequence, step);
        let (seat, window) = (step.seat, step.window);
        let observation = duel.observe(seat).unwrap();
        let choice = observation.choice.unwrap();

        match window {
            DuelWindow::Prizes => {
                assert!(
                    choice
                        .options
                        .iter()
                        .all(|option| option.subject.is_none() && option.target.is_none())
                );
                let prize = duel.zones.get(seat, ZoneKind::Prize).unwrap();
                for viewer in SEATS {
                    let view = duel.observe(viewer).unwrap();
                    assert!(view.board.cards_in(prize).unwrap().is_empty());
                    assert_eq!(
                        view.backs
                            .iter()
                            .filter(|&&(zone, _)| zone == prize)
                            .count(),
                        step.candidates.len()
                    );
                }
            }
            DuelWindow::ItemCost | DuelWindow::ItemSearch => {
                let deck = duel.zones.get(seat, ZoneKind::Deck).unwrap();
                assert!(
                    duel.observe(opponent(seat))
                        .unwrap()
                        .board
                        .cards_in(deck)
                        .unwrap()
                        .is_empty()
                );
                let own_deck = observation.board.cards_in(deck).unwrap();
                if window == DuelWindow::ItemCost {
                    assert!(own_deck.is_empty());
                    assert!(duel.members(seat, ZoneKind::Resolving).is_empty());
                } else {
                    assert_eq!(own_deck.len(), duel.members(seat, ZoneKind::Deck).len());
                    assert!(own_deck.iter().all(|card| card.anchor.slot.is_none()));
                    assert_eq!(duel.members(seat, ZoneKind::Resolving), [EntityId(9)]);
                }
            }
            _ => {}
        }
        assert!(matches!(
            duel.submit(opponent(seat), id, answer.clone().unwrap()),
            Err(DuelError::InvalidChoice)
        ));
        duel.submit(seat, id, answer.unwrap()).unwrap();
        if window == DuelWindow::ItemSearch {
            let hand = duel.zones.get(seat, ZoneKind::Hand).unwrap();
            let opponent = duel.observe(opponent(seat)).unwrap();
            let known = opponent.board.cards_in(hand).unwrap();
            assert_eq!(known.len(), 1);
            assert_eq!(duel.card_key(known[0].definition), Some("ptcg:sv1-146"));
            assert_eq!(known[0].anchor.slot, None);
        }
    }
    let ended = DuelProgress::Finished(DuelResult {
        winner: A,
        reason: WinReason::Prizes,
    });
    assert_eq!(duel.advance().unwrap(), ended);
    assert_eq!(duel.advance().unwrap(), ended);
    assert_eq!(sha(&board_text(&duel)), TERMINAL);
    for viewer in SEATS {
        assert_eq!(journal(&duel, viewer), JOURNALS[index(viewer)]);
    }
    assert!(duel.random.exhausted());
}

fn check_step(
    duel: &mut Duel<'_, ReplayRng>,
    sequence: usize,
    step: &Step,
) -> (u32, Option<DuelAnswer>) {
    let DuelProgress::AwaitingChoice { seat, id, window } = duel.advance().unwrap() else {
        panic!("duel ended before decision {sequence}");
    };
    assert_eq!((seat, window), (step.seat, step.window), "#{sequence}");
    assert_eq!(duel.observe(opponent(seat)).unwrap().choice, None);
    let choice = duel.observe(seat).unwrap().choice.unwrap();
    let (schema, min, max) = match choice.schema {
        ChoiceSchema::Option => ("option", 1, 1),
        ChoiceSchema::Set { min, max } => ("set", min, max),
        other => panic!("unexpected ballot {other:?}"),
    };
    assert_eq!((min, max), (step.min, step.max));
    let decisions = &duel.pending.as_ref().unwrap().decisions;
    assert_eq!(decisions.len(), choice.options.len());
    let tokens = decisions.iter().copied().map(token).collect::<Vec<_>>();
    let mut canonical = tokens.iter().map(String::as_str).collect::<Vec<_>>();
    canonical.sort_unstable();
    assert_eq!(canonical, step.candidates, "#{sequence}");
    let mut data = board_text(duel);
    writeln!(
        &mut data,
        "choice={}/{}/{schema}/{min}/{max}",
        seat_name(seat),
        window_name(window)
    )
    .unwrap();
    for option in &canonical {
        writeln!(&mut data, "{option}").unwrap();
    }
    assert_eq!(sha(&data), step.digest, "#{sequence}\n{data}");

    let selected = step
        .selected
        .iter()
        .map(|&option| {
            tokens
                .iter()
                .position(|candidate| candidate == option)
                .unwrap() as u16
        })
        .collect::<Vec<_>>();
    let answer = if schema == "set" {
        Some(DuelAnswer::Set(selected))
    } else {
        selected.first().copied().map(DuelAnswer::Option)
    };
    (id, answer)
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn ultra_ball_pending_world_vm_and_seat_aliases_resume_the_same_duel() {
    let mut uninterrupted = seed_2402();
    let mut restored = seed_2402();
    for (sequence, step) in STEPS.iter().enumerate() {
        let (id, answer) = check_step(&mut uninterrupted, sequence, step);
        let (other_id, other_answer) = check_step(&mut restored, sequence, step);
        assert_eq!((id, &answer), (other_id, &other_answer));
        if step.window == DuelWindow::ItemSearch {
            restore_search_components(&mut restored);
        }
        for seat in SEATS {
            assert_eq!(
                uninterrupted.observe(seat).unwrap(),
                restored.observe(seat).unwrap()
            );
        }
        let answer = answer.unwrap();
        uninterrupted.submit(step.seat, id, answer.clone()).unwrap();
        restored.submit(step.seat, id, answer).unwrap();
    }
    assert_eq!(
        uninterrupted.advance().unwrap(),
        restored.advance().unwrap()
    );
    for seat in SEATS {
        assert_eq!(
            uninterrupted.observe(seat).unwrap(),
            restored.observe(seat).unwrap()
        );
    }
    assert!(restored.random.exhausted());
}

fn restore_search_components(duel: &mut Duel<'static, ReplayRng>) {
    let view = archived();
    let identity = SnapshotIdentity {
        pack_sha256: view.header.content_sha256,
        ir_abi_version: view.header.ir_abi_version,
        dialect_abi_version: view.header.dialect_abi_version,
    };
    let world_bytes = duel.world.snapshot(identity).unwrap();
    let vm_bytes = duel.item.as_ref().unwrap().snapshot(&view).unwrap();
    let world = WorldState::restore_snapshot(&world_bytes, identity).unwrap();
    let item = Vm::restore(&view, &vm_bytes).unwrap();
    assert_eq!(world.snapshot(identity).unwrap(), world_bytes);
    assert_eq!(item.snapshot(&view).unwrap(), vm_bytes);

    let pending = duel.pending.as_ref().unwrap();
    let ballot = Some(Ballot {
        active: pending.seat,
        schema: pending.schema,
        actions: &pending.actions,
    });
    let views = std::array::from_fn(|index| {
        let aliases = duel.views[index].snapshot_aliases(&duel.world).unwrap();
        let restored = ObservationCache::restore_aliases(
            &world,
            SEATS[index],
            &aliases,
            ballot,
            |seat, _, _, zone| {
                (seat == pending.seat
                    && zone.owner == Some(seat)
                    && zone.kind == ZoneKind::Deck as u8)
                    .then_some(true)
            },
        )
        .unwrap();
        assert_eq!(restored.snapshot_aliases(&world).unwrap(), aliases);
        Box::new(restored)
    });
    duel.world = world;
    duel.item = Some(item);
    duel.views = views;
}
