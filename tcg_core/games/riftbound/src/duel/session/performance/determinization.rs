use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use tcg_core::{EntityId, EntityState, random::RngError};

use super::*;
use crate::hidden::FACE_DOWN;

type CountsByPartition = [BTreeMap<CardDefId, u16>; 3];

fn real_pack_bytes() -> Option<PackBytes> {
    const RELATIVE_PACK: &str =
        "packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak";
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .or_else(|| std::env::var_os("TCG_PACK_PATH"))
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("TCG_DATA_DIR").map(|root| PathBuf::from(root).join(RELATIVE_PACK))
        })
        .or_else(|| {
            let asset = manifest.join("../../assets").join(RELATIVE_PACK);
            asset.is_file().then_some(asset)
        })
        .unwrap_or_else(|| {
            manifest
                .join("../../../tcg_database_v2")
                .join(RELATIVE_PACK)
        });
    if !path.is_file() {
        return None;
    }
    let raw = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(raw.len());
    bytes.extend_from_slice(&raw);
    Some(bytes)
}

fn public_lists(pack: &ArchivedGamePack, pair: &Pair<'_>) -> [CountsByPartition; 2] {
    let definitions: BTreeMap<_, _> = pack
        .cards
        .iter()
        .enumerate()
        .map(|(index, card)| {
            (
                pack.strings[card.card_id.to_native() as usize].as_str(),
                CardDefId(index as u32),
            )
        })
        .collect();
    pair.decks.each_ref().map(|deck| {
        [
            &["main", "chosen_champion"][..],
            &["runes"][..],
            &["battlefields"][..],
        ]
        .map(|sections| {
            let mut counts = BTreeMap::new();
            for section in sections {
                for entry in deck.sections.get(*section).into_iter().flatten() {
                    *counts
                        .entry(definitions[entry.card_id.as_str()])
                        .or_default() += u16::from(entry.count);
                }
            }
            counts
        })
    })
}

fn deck_views(lists: &[CountsByPartition; 2]) -> [DeterminizationDeck<'_>; 2] {
    lists
        .each_ref()
        .map(|[main, runes, battlefields]| DeterminizationDeck {
            main,
            runes,
            battlefields,
        })
}

fn check_conservation(session: &NativeSession<'_>, lists: &[CountsByPartition; 2]) {
    let duel = session.duel();
    let world = duel.world();
    let mut observed: [CountsByPartition; 2] = Default::default();
    for (_, card) in world.entities() {
        let seat = usize::from(card.owner.index());
        for (partition, counts) in lists[seat].iter().enumerate() {
            if counts.contains_key(&card.definition) {
                *observed[seat][partition]
                    .entry(card.definition)
                    .or_default() += 1;
            }
        }
    }
    assert_eq!(&observed, lists);
    for (index, expected) in lists.iter().enumerate() {
        let seat = SeatId::new(index as u8).unwrap();
        for (role, partition) in [(SeatZone::Deck, 0), (SeatZone::RuneDeck, 1)] {
            let zone = duel.zones().owned(seat, role).unwrap();
            for &id in world.members(zone).unwrap() {
                let definition = world.entity(id).unwrap().definition;
                assert!(expected[partition].contains_key(&definition));
            }
        }
    }
}

fn perturb_truth(
    duel: &mut Duel<'_, Xoshiro256PlusPlus>,
    zones: &[ZoneId],
    locked: &BTreeSet<EntityId>,
) {
    let world = &mut duel.entry.world;
    let unknown: Vec<_> = zones
        .iter()
        .flat_map(|&zone| world.members(zone).unwrap().iter().copied())
        .filter(|id| !locked.contains(id))
        .collect();
    let mut definitions: Vec<_> = unknown
        .iter()
        .map(|&id| world.entity(id).unwrap().definition)
        .collect();
    definitions.rotate_left(1);
    for (&id, definition) in unknown.iter().zip(definitions) {
        world.set_definition(id, definition).unwrap();
        world
            .set_keywords(id, tcg_core::KeywordBitset::default())
            .unwrap();
    }
    for &zone in zones {
        let mut order = world.members(zone).unwrap().to_vec();
        let mut reversed = order
            .iter()
            .rev()
            .copied()
            .filter(|id| !locked.contains(id))
            .collect::<Vec<_>>()
            .into_iter();
        for id in &mut order {
            if !locked.contains(id) {
                *id = reversed.next().unwrap();
            }
        }
        for (slot, id) in order.into_iter().enumerate() {
            world
                .move_entity(
                    id,
                    Location {
                        zone,
                        slot: slot as u16,
                    },
                    IncarnationChange::Preserve,
                )
                .unwrap();
        }
    }
    duel.entry.rng = Xoshiro256PlusPlus::from_seed(921);
}

#[test]
fn v136_tournament_determinization_is_independent_of_hidden_truth() {
    let Some(bytes) = real_pack_bytes() else {
        return;
    };
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();
    let identity = checkpoint::identity(&pack);
    assert_eq!(workload.pairs.len(), 36);

    for pair in &workload.pairs {
        let mut source = workload.start(pair, pair.seed).unwrap();
        let SessionProgress::Choice(request) = source.advance().unwrap() else {
            panic!("opening decision required");
        };
        let viewer = request.actor;
        let opponent = SeatId::new(1 - viewer.index()).unwrap();
        let zones = source.duel().zones();
        let own_deck = zones.owned(viewer, SeatZone::Deck).unwrap();
        let opponent_deck = zones.owned(opponent, SeatZone::Deck).unwrap();
        let ballot = source.duel.priority_ballot().unwrap().clone();
        let known = [
            (own_deck, source.duel.world().members(own_deck).unwrap()[0]),
            (
                opponent_deck,
                *source
                    .duel
                    .world()
                    .members(opponent_deck)
                    .unwrap()
                    .last()
                    .unwrap(),
            ),
        ];
        for (zone, id) in known {
            let object = source.duel.world().bind_entity(id).unwrap();
            source
                .duel
                .predict
                .mark_private_deck_card(viewer, object, zone);
        }
        source
            .duel
            .rebuild_observers(Some(ballot.projection()))
            .unwrap();
        let source_rng = source.duel.rng().to_le_bytes();
        let original = source.duel.world().snapshot(identity).unwrap();
        let view = checkpoint::observation_bytes(&source, viewer).unwrap();
        let positions = source.observe(viewer).unwrap().known_deck_positions();
        assert_eq!(positions.len(), 2);

        let mut altered = source.clone();
        perturb_truth(
            &mut altered.duel,
            &[
                opponent_deck,
                zones.owned(opponent, SeatZone::Hand).unwrap(),
                own_deck,
            ],
            &known.into_iter().map(|(_, id)| id).collect(),
        );
        altered
            .duel
            .rebuild_observers(Some(ballot.projection()))
            .unwrap();
        let altered_snapshot = altered.duel.world().snapshot(identity).unwrap();
        assert_ne!(original, altered_snapshot);
        assert_ne!(source_rng, altered.duel.rng().to_le_bytes());
        assert_eq!(
            view,
            checkpoint::observation_bytes(&altered, viewer).unwrap()
        );

        let counts = public_lists(pack.body, pair);
        let [mut sampled, mut from_altered] = [&source, &altered].map(|game| {
            game.determinize_for_seat(viewer, deck_views(&counts), &BTreeMap::new(), 0.25, 79)
                .unwrap_or_else(|error| panic!("{:?}: {error}", pair.names))
        });
        assert_eq!(
            sampled.duel.world().snapshot(identity).unwrap(),
            from_altered.duel.world().snapshot(identity).unwrap()
        );
        assert_eq!(
            sampled.duel.rng().to_le_bytes(),
            Xoshiro256PlusPlus::from_seed(79).to_le_bytes()
        );
        assert_eq!(
            sampled.duel.rng().to_le_bytes(),
            from_altered.duel.rng().to_le_bytes()
        );
        assert_eq!(
            view,
            checkpoint::observation_bytes(&sampled, viewer).unwrap()
        );
        assert_eq!(
            view,
            checkpoint::observation_bytes(&from_altered, viewer).unwrap()
        );
        assert_eq!(original, source.duel.world().snapshot(identity).unwrap());
        assert_eq!(
            altered_snapshot,
            altered.duel.world().snapshot(identity).unwrap()
        );
        assert_eq!(source_rng, source.duel.rng().to_le_bytes());
        assert_eq!(
            positions,
            sampled.observe(viewer).unwrap().known_deck_positions()
        );
        check_conservation(&sampled, &counts);

        let mut policy = Policy::default();
        for _ in 0..32 {
            let progress = sampled.advance().unwrap();
            assert_eq!(progress, from_altered.advance().unwrap());
            let SessionProgress::Choice(request) = progress else {
                break;
            };
            let (answer, _) = policy.answer(&sampled, request).unwrap();
            for branch in [&mut sampled, &mut from_altered] {
                branch
                    .submit(request.actor, request.request, &answer)
                    .unwrap();
            }
        }
        assert_eq!(
            sampled.duel.world().snapshot(identity).unwrap(),
            from_altered.duel.world().snapshot(identity).unwrap()
        );
    }
}

#[test]
fn v136_tournament_determinization_weights_the_hand_and_keeps_hidden_placements_valid() {
    let Some(bytes) = real_pack_bytes() else {
        return;
    };
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();
    let pair = &workload.pairs[0];
    let mut session = workload.start(pair, pair.seed).unwrap();
    let SessionProgress::Choice(request) = session.advance().unwrap() else {
        panic!("opening decision required");
    };
    let viewer = request.actor;
    let opponent = SeatId::new(1 - viewer.index()).unwrap();
    let counts = public_lists(pack.body, pair);
    let zones = session.duel().zones();
    let hand = zones.owned(opponent, SeatZone::Hand).unwrap();
    let champion = zones.owned(opponent, SeatZone::Champion).unwrap();
    let world = session.duel().world();
    let champion = world
        .entity(world.members(champion).unwrap()[0])
        .unwrap()
        .definition;
    let [high, low] = counts[usize::from(opponent.index())][0]
        .iter()
        .filter_map(|(&definition, &count)| {
            (count == 3 && definition != champion).then_some(definition)
        })
        .take(2)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let belief = BTreeMap::from([(high, 1.0), (low, 0.0)]);
    let mut seen = [0, 0];
    for seed in 0..192 {
        let sample = session
            .determinize_for_seat(viewer, deck_views(&counts), &belief, 0.25, seed)
            .unwrap();
        let world = sample.duel().world();
        for &id in world.members(hand).unwrap() {
            let card = world.entity(id).unwrap().definition;
            seen[0] += u32::from(card == high);
            seen[1] += u32::from(card == low);
        }
    }
    assert!(seen[1] > 0 && seen[0] > 2 * seen[1], "{seen:?}");

    let hidden_keyword = pack_symbol(pack.body, "keyword", "Hidden").unwrap() as u8;
    for pair in &workload.pairs {
        let counts = public_lists(pack.body, pair);
        let mut game = workload.start(pair, pair.seed).unwrap();
        let mut policy = Policy::default();
        for _ in 0..256 {
            let SessionProgress::Choice(request) = game.advance().unwrap() else {
                break;
            };
            let actor = request.actor;
            let observed = game.observe(actor).unwrap();
            if let Some(back) = observed.hidden_backs().next() {
                let branch = game
                    .determinize_for_seat(actor, deck_views(&counts), &BTreeMap::new(), 0.25, 95)
                    .unwrap();
                assert_eq!(
                    checkpoint::observation_bytes(&game, actor).unwrap(),
                    checkpoint::observation_bytes(&branch, actor).unwrap()
                );
                let world = branch.duel().world();
                for &id in world.members(back.private_zone).unwrap() {
                    let card = world.entity(id).unwrap();
                    assert_eq!(card.orientation, FACE_DOWN);
                    assert!(card.keywords.contains(hidden_keyword));
                }
                return;
            }
            let (answer, _) = policy.answer(&game, request).unwrap();
            game.submit(actor, request.request, &answer).unwrap();
        }
    }
    panic!("the tournament policy never placed a facedown card");
}

#[derive(Clone)]
struct CountingRng {
    rng: Xoshiro256PlusPlus,
    words: Arc<AtomicUsize>,
}

impl RngSource for CountingRng {
    fn next_u64(&mut self) -> std::result::Result<u64, RngError> {
        self.words.fetch_add(1, Ordering::Relaxed);
        self.rng.next_u64()
    }
}

#[test]
fn v136_tournament_prefix_checks_never_randomize_the_inspected_deck() {
    let Some(bytes) = real_pack_bytes() else {
        return;
    };
    let pack = read_pack(&bytes).unwrap();
    let workload = Workload::load(&pack, &tournament_decks()).unwrap();
    let seat = SeatId::default();
    let words = Arc::new(AtomicUsize::new(0));
    let mut opening = workload.pairs[0]
        .opening
        .start(
            Some(seat),
            CountingRng {
                rng: Xoshiro256PlusPlus::from_seed(6),
                words: Arc::clone(&words),
            },
        )
        .unwrap();
    for _ in 0..2 {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected a mulligan");
        };
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let mut duel = Duel::from_prepared(
        &pack,
        opening.into_first_main().unwrap(),
        Arc::clone(&workload.rules),
    )
    .unwrap();
    let definition = |slug| {
        CardDefId(
            pack.body
                .cards
                .iter()
                .position(|card| {
                    pack.body.strings[card.card_id.to_native() as usize].as_str() == slug
                })
                .unwrap() as u32,
        )
    };
    let herald = definition("riftbound:rift-herald");
    let unit = definition("riftbound:watchful-sentry");
    let zones = duel.zones();
    let home = zones.owned(seat, SeatZone::Base).unwrap();
    let deck = zones.owned(seat, SeatZone::Deck).unwrap();
    let site = zones.fields[0];
    duel.fields[0].controller = Some(seat);
    duel.sync_site_controllers();
    let slot = duel.world().members(home).unwrap().len() as u16;
    let herald = duel
        .entry
        .world
        .add_entity(
            EntityState {
                definition: herald,
                owner: seat,
                controller: seat,
                orientation: READY,
                ..EntityState::default()
            },
            Location { zone: home, slot },
        )
        .unwrap();
    let prefix: [EntityId; 3] = duel.world().members(deck).unwrap()[..3].try_into().unwrap();
    for card in prefix {
        duel.entry.world.set_definition(card, unit).unwrap();
    }
    let mut movement = duel
        .prepare_move(
            MoveCommand {
                actor: seat,
                destination: site,
            },
            standard_route,
        )
        .unwrap();
    let option = movement
        .candidates()
        .iter()
        .position(|candidate| candidate.unit.entity == herald)
        .unwrap();
    let MoveCommit::Applied(receipt) = duel
        .commit_move(&mut movement, &[option as u16], standard_route)
        .unwrap()
    else {
        panic!("expected a legal Herald movement");
    };
    duel.capture_moved(receipt).unwrap();
    let mut session = RiftboundSession::new(duel);
    for _ in 0..20 {
        let SessionProgress::Choice(request) = session.advance().unwrap() else {
            panic!("expected to resolve the Rift Herald trigger");
        };
        let view = session.observe(request.actor).unwrap();
        if matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::DeckInspection { .. })
        ) {
            let used = words.load(Ordering::Relaxed);
            let before = checkpoint::observation_bytes(&session, seat).unwrap();
            let (mask, can_stop) = session.set_prefix_legality(request, &[], 8);
            assert_eq!(mask, [true, true, true, false, false, false, false, false]);
            assert!(can_stop);
            let (next, can_stop) = session.set_prefix_legality(request, &[1], 8);
            assert_eq!(next, [false; 8]);
            assert!(can_stop);
            assert_eq!(
                checkpoint::observation_bytes(&session, seat).unwrap(),
                before
            );
            assert_eq!(words.load(Ordering::Relaxed), used);
            session
                .submit(seat, request.request, &SessionInput::Set(vec![1]))
                .unwrap();
            assert!(words.load(Ordering::Relaxed) > used);
            return;
        }
        let candidates = view.candidates().unwrap();
        let index = candidates
            .iter()
            .position(|action| action.kind == PriorityActionKind::Pass as u16)
            .unwrap_or_else(|| panic!("no legal continuation at {:?}", request.phase));
        session
            .submit(
                request.actor,
                request.request,
                &SessionInput::Option(index as u16),
            )
            .unwrap();
    }
    panic!("Rift Herald did not reach its private deck inspection");
}
