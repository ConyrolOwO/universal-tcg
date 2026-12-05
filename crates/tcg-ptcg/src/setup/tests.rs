use std::{
    fs,
    sync::{Arc, OnceLock},
};

use sha2::{Digest, Sha256};
use tcg_core::deck_validator::DeckViolation;
use tcg_pack::{
    PackView,
    game_pack::{PackBytes, read_pack},
};

use super::*;

mod v1;
use v1::{Fact, Opening, SEED_8, SEED_1238, SEED_2402};

const PACK_DIGEST: &str = "5e8bd204dab649fb64409e42554de15985cb4cc60fb15e422e5ffdb0f34cf129";
const THROH: &str = "ptcg:swsh9-80";
const ZANGOOSE: &str = "ptcg:sv1-146";
const PIKACHU_EX: &str = "ptcg:svp-106";
const PIKACHU_REPRINT: &str = "ptcg:me2pt5-276";
const ULTRA_BALL: &str = "ptcg:sv1-196";
const FIGHTING: &str = "ptcg:sve-6";

pub(crate) fn archived() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    read_pack(BYTES.get_or_init(|| {
        let path = std::env::var_os("TCG_PTCG_SETUP_PACK").expect(
            "point TCG_PTCG_SETUP_PACK at the real Expanded candidate to run the archive goldens",
        );
        let data = fs::read(path).expect("read the Expanded candidate");
        assert_eq!(format!("{:x}", Sha256::digest(&data)), PACK_DIGEST);
        let mut aligned = PackBytes::with_capacity(data.len());
        aligned.extend_from_slice(&data);
        aligned
    }))
    .unwrap()
}

fn decks(pool: &ReproductionPool<'_>) -> [Vec<CardDefId>; 2] {
    let a = [(THROH, 4), (ZANGOOSE, 4), (ULTRA_BALL, 4), (FIGHTING, 48)];
    let b = [(PIKACHU_EX, 4), (ZANGOOSE, 4), (FIGHTING, 52)];
    let convert = |recipe: &[(&str, usize)]| {
        recipe
            .iter()
            .flat_map(|&(key, count)| std::iter::repeat_n(pool.definition(key).unwrap(), count))
            .collect()
    };
    [convert(&a), convert(&b)]
}

#[derive(Clone, Copy)]
struct Pick {
    action: RandomAction,
    upper: u16,
    value: u16,
}

#[derive(Clone)]
pub(crate) struct ReplayRng {
    tape: Arc<[Pick]>,
    cursor: usize,
}

impl ReplayRng {
    fn from_journal(opening: &Opening) -> Self {
        let mut tape = Vec::new();
        for shuffle in opening.shuffles {
            recover_shuffle(
                &mut tape,
                RandomAction::Shuffle(shuffle.seat),
                shuffle.before,
                shuffle.after,
            );
        }
        Self {
            tape: tape.into(),
            cursor: 0,
        }
    }

    pub(crate) fn add_search_shuffle(&mut self, seat: SeatId, before: &[u16], after: &[u16]) {
        let mut tape = self.tape.to_vec();
        recover_shuffle(
            &mut tape,
            RandomAction::ShuffleAfterSearch(seat),
            before,
            after,
        );
        self.tape = tape.into();
    }

    pub(crate) fn exhausted(&self) -> bool {
        self.cursor == self.tape.len()
    }
}

fn recover_shuffle(tape: &mut Vec<Pick>, action: RandomAction, before: &[u16], after: &[u16]) {
    // Each finalized tail in descending Fisher–Yates identifies the
    // accepted bounded pick independently of the rejected RNG draws.
    let mut order = before.to_vec();
    assert_eq!(order.len(), after.len());
    for tail in (1..order.len()).rev() {
        let selected = after[tail];
        let pick = order[..=tail]
            .iter()
            .position(|&id| id == selected)
            .unwrap();
        tape.push(Pick {
            action,
            upper: (tail + 1) as u16,
            value: pick as u16,
        });
        order.swap(tail, pick);
    }
    assert_eq!(order, after);
}

impl SetupRandom for ReplayRng {
    fn choose(&mut self, action: RandomAction, upper: NonZeroU16) -> Result<u16, RngError> {
        let pick = *self.tape.get(self.cursor).ok_or(RngError::TapeExhausted {
            cursor: self.cursor,
        })?;
        assert_eq!((action, upper.get()), (pick.action, pick.upper));
        self.cursor += 1;
        Ok(pick.value)
    }
}

fn game_with(opening: &Opening, pool: ReproductionPool<'static>) -> Setup<'static, ReplayRng> {
    let [a, b] = decks(&pool);
    Setup::new(pool, [&a, &b], Some(A), ReplayRng::from_journal(opening)).unwrap()
}

fn game(opening: &Opening) -> Setup<'static, ReplayRng> {
    game_with(opening, ReproductionPool::from_pack(&archived()).unwrap())
}

fn v1_id(entity: EntityId) -> u16 {
    entity.0 + 1
}

fn zone_ids(setup: &Setup<'_, ReplayRng>, seat: SeatId, zone: ZoneKind) -> Vec<u16> {
    setup
        .members(seat, zone)
        .iter()
        .copied()
        .map(v1_id)
        .collect()
}

fn choice(
    setup: &mut Setup<'_, ReplayRng>,
    seat: SeatId,
    kind: SetupChoiceKind,
    candidates: &[u16],
) -> (u32, Vec<OpaqueHandle>) {
    let SetupProgress::AwaitingChoice {
        seat: actual,
        id,
        kind: actual_kind,
    } = setup.advance().unwrap()
    else {
        panic!("setup should be awaiting {seat:?} {kind:?}");
    };
    assert_eq!((actual, actual_kind), (seat, kind));
    let pending = setup.state.pending.as_ref().unwrap();
    let known = setup.observe(seat).unwrap().choice.unwrap();
    assert_eq!((known.id, known.kind), (id, kind));
    assert_eq!(setup.observe(opponent(seat)).unwrap().choice, None);
    assert_eq!(known.options.len(), candidates.len());
    assert_eq!(
        pending
            .actions
            .iter()
            .map(|action| {
                action
                    .subject
                    .map_or(action.aux, |subject| v1_id(subject.entity))
            })
            .collect::<Vec<_>>(),
        candidates
    );
    let handles = known
        .options
        .iter()
        .filter_map(|action| action.subject)
        .collect();
    (id, handles)
}

fn active(setup: &mut Setup<'_, ReplayRng>, seat: SeatId, candidates: &[u16], chosen: usize) {
    let (id, handles) = choice(setup, seat, SetupChoiceKind::Active, candidates);
    assert!(matches!(
        setup.submit(opponent(seat), id, SetupAnswer::Active(handles[chosen])),
        Err(SetupError::InvalidChoice)
    ));
    setup
        .submit(seat, id, SetupAnswer::Active(handles[chosen]))
        .unwrap();
}

fn bench(
    setup: &mut Setup<'_, ReplayRng>,
    seat: SeatId,
    kind: SetupChoiceKind,
    candidates: &[u16],
    selected: impl FnOnce(Vec<OpaqueHandle>) -> Vec<OpaqueHandle>,
) {
    let (id, handles) = choice(setup, seat, kind, candidates);
    setup
        .submit(seat, id, SetupAnswer::Bench(selected(handles)))
        .unwrap();
}

fn distinct_ordinals(
    setup: &Setup<'_, ReplayRng>,
    viewer: SeatId,
    seat: SeatId,
    zone: ZoneKind,
    count: u16,
) {
    let observation = setup.observe(viewer).unwrap();
    let id = setup.zones().get(seat, zone).unwrap();
    assert_eq!(observation.board.cards_in(id).unwrap(), &[]);
    let actual: Vec<_> = observation
        .backs
        .iter()
        .copied()
        .filter(|&(zone, _)| zone == id)
        .collect();
    let expected: Vec<_> = (0..count).map(|slot| (id, slot)).collect();
    assert_eq!(actual, expected);
}

fn verify_opening_game(mut setup: Setup<'static, ReplayRng>, opening: &Opening) {
    assert_eq!(
        setup.advance().unwrap(),
        SetupProgress::FirstMain { seat: A }
    );
    assert_eq!(
        setup.advance().unwrap(),
        SetupProgress::FirstMain { seat: A }
    );
    for &(seat, zone, expected) in opening.zones {
        assert_eq!(zone_ids(&setup, seat, zone), expected, "{seat:?} {zone:?}");
    }
    let raw_decks = decks(&setup.pool).concat();
    let definitions = |ids: &[u16]| {
        ids.iter()
            .map(|&id| raw_decks[usize::from(id) - 1])
            .collect::<Vec<_>>()
    };
    for viewer in SEATS {
        distinct_ordinals(&setup, viewer, A, ZoneKind::Prize, 6);
        distinct_ordinals(&setup, viewer, B, ZoneKind::Prize, 6);
        let expected: Vec<_> = opening
            .facts
            .iter()
            .map(|fact| match *fact {
                Fact::FirstPlayer(seat) => SetupEvent::FirstPlayerChosen(seat),
                Fact::Shuffle(seat) => SetupEvent::ZoneShuffled(seat),
                Fact::Move(seat, from, to, ids) => SetupEvent::ZoneMoved {
                    seat,
                    from,
                    to,
                    count: ids.len() as u16,
                    cards: if seat == viewer && to == ZoneKind::Hand {
                        definitions(ids)
                    } else {
                        Vec::new()
                    },
                },
                Fact::MulliganAnnounced(seat) => SetupEvent::MulliganAnnounced(seat),
                Fact::RevealHand(seat, ids) => {
                    let mut cards = definitions(ids);
                    cards.sort_by_key(|&card| setup.pool.key(card).unwrap());
                    SetupEvent::CardsRevealed { seat, cards }
                }
                Fact::MulliganTaken(seat) => SetupEvent::MulliganTaken(seat),
                Fact::Place(seat, zone, ids) => SetupEvent::SetupPlaced {
                    seat,
                    zone,
                    count: ids.len() as u16,
                    cards: if seat == viewer {
                        definitions(ids)
                    } else {
                        Vec::new()
                    },
                },
                Fact::RevealSetup(seat, keys) => SetupEvent::SetupRevealed {
                    seat,
                    cards: keys
                        .iter()
                        .map(|key| setup.pool.definition(key).unwrap())
                        .collect(),
                },
                Fact::TurnStarted(seat) => SetupEvent::TurnStarted { seat, turn: 1 },
            })
            .collect();
        let final_view = setup.observe(viewer).unwrap();
        assert_eq!(final_view.events, expected);
        assert_eq!(final_view.first_player, Some(A));
        assert_eq!(final_view.active_player, Some(A));
        assert_eq!(final_view.turn, 1);
        assert_eq!(final_view.choice, None);
    }
    let final_a = setup.observe(A).unwrap().board.cards.to_vec();
    let final_b = setup.observe(B).unwrap().board.cards.to_vec();
    let game = setup.into_first_main().unwrap();
    assert_eq!(game.player, A);
    assert_eq!(game.random.cursor, game.random.tape.len());
    assert_eq!(game.observations[0].observe_view().cards, final_a);
    assert_eq!(game.observations[1].observe_view().cards, final_b);
    assert_eq!(game.world.entities().count(), 120);
}

pub(crate) fn drive_seed_2402_opening() -> Setup<'static, ReplayRng> {
    let mut setup = game(&SEED_2402);
    active(&mut setup, A, &[4], 0);
    distinct_ordinals(&setup, B, A, ZoneKind::Active, 1);
    assert!(zone_ids(&setup, A, ZoneKind::Prize).is_empty());
    active(&mut setup, B, &[67, 62, 64, 61], 1);
    bench(
        &mut setup,
        B,
        SetupChoiceKind::Bench,
        &[67, 64, 61],
        |mut cards| {
            cards.reverse();
            cards
        },
    );
    setup
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn original_seed_2402_opening_through_first_main() {
    verify_opening_game(drive_seed_2402_opening(), &SEED_2402);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn seed_1238_preserves_mulligan_order_and_only_bonus_card_is_eligible() {
    let mut setup = game(&SEED_1238);
    active(&mut setup, A, &[6, 3], 1);
    let old_handle = setup
        .observe(B)
        .unwrap()
        .board
        .cards_in(setup.zones().get(B, ZoneKind::Hand).unwrap())
        .unwrap()[5]
        .handle;
    assert_eq!(zone_ids(&setup, B, ZoneKind::Hand)[5], 71);
    bench(&mut setup, A, SetupChoiceKind::Bench, &[6], |_| Vec::new());
    assert_eq!(
        zone_ids(&setup, A, ZoneKind::Prize),
        [53, 58, 37, 39, 28, 10]
    );
    assert!(zone_ids(&setup, B, ZoneKind::Prize).is_empty());
    assert!(
        !setup
            .observe(A)
            .unwrap()
            .events
            .iter()
            .any(|event| matches!(event, SetupEvent::CardsRevealed { .. }))
    );
    active(&mut setup, B, &[63], 0);
    assert_eq!(
        setup.views[index(B)].resolve_handle(&setup.world, old_handle),
        None
    );

    let (id, _) = choice(&mut setup, A, SetupChoiceKind::MulliganBonus, &[0, 1]);
    setup.submit(A, id, SetupAnswer::MulliganBonus(1)).unwrap();
    let (id, handles) = choice(&mut setup, A, SetupChoiceKind::BonusBench, &[5]);
    let a_hand = setup.zones().get(A, ZoneKind::Hand).unwrap();
    let other_zangoose = setup.observe(A).unwrap().board.cards_in(a_hand).unwrap()[3].handle;
    assert_ne!(other_zangoose, handles[0]);
    assert!(matches!(
        setup.submit(A, id, SetupAnswer::Bench(vec![other_zangoose])),
        Err(SetupError::InvalidChoice)
    ));
    assert_eq!(
        choice(&mut setup, A, SetupChoiceKind::BonusBench, &[5]).0,
        id
    );
    setup.submit(A, id, SetupAnswer::Bench(handles)).unwrap();
    distinct_ordinals(&setup, B, A, ZoneKind::Bench, 1);
    verify_opening_game(setup, &SEED_1238);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn seed_8_bench_answers_remain_private_until_both_commit() {
    let pool = ReproductionPool::from_pack(&archived()).unwrap();
    let mut empty = game_with(&SEED_8, pool.clone());
    let mut placed = game_with(&SEED_8, pool);
    for setup in [&mut empty, &mut placed] {
        active(setup, A, &[1, 7], 0);
        active(setup, B, &[64, 66, 62], 0);
    }
    bench(&mut empty, A, SetupChoiceKind::Bench, &[7], |_| Vec::new());
    bench(&mut placed, A, SetupChoiceKind::Bench, &[7], |cards| cards);
    let (empty_request, empty_cards) = choice(&mut empty, B, SetupChoiceKind::Bench, &[66, 62]);
    let (placed_request, placed_cards) = choice(&mut placed, B, SetupChoiceKind::Bench, &[66, 62]);
    assert_eq!(empty.observe(B).unwrap(), placed.observe(B).unwrap());
    assert!(zone_ids(&placed, A, ZoneKind::Bench).is_empty());
    assert!(zone_ids(&placed, A, ZoneKind::Prize).is_empty());
    empty
        .submit(B, empty_request, SetupAnswer::Bench(empty_cards))
        .unwrap();
    placed
        .submit(B, placed_request, SetupAnswer::Bench(placed_cards))
        .unwrap();
    distinct_ordinals(&placed, B, A, ZoneKind::Bench, 1);
    assert_eq!(
        placed.advance().unwrap(),
        SetupProgress::FirstMain { seat: A }
    );
    let revealed = placed
        .observe(B)
        .unwrap()
        .board
        .cards_in(placed.zones().get(A, ZoneKind::Bench).unwrap())
        .unwrap()[0];
    assert_eq!(placed.pool.key(revealed.definition), Some(ZANGOOSE));
    verify_opening_game(empty, &SEED_8);
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn hidden_opponent_permutations_and_failed_rng_preserve_projection() {
    let pool = ReproductionPool::from_pack(&archived()).unwrap();
    let mut changed = game_with(&SEED_2402, pool.clone());
    let mut original = game_with(&SEED_2402, pool.clone());
    assert_eq!(changed.advance().unwrap(), original.advance().unwrap());

    for kind in [ZoneKind::Deck, ZoneKind::Hand] {
        let zone = changed.zones().get(B, kind).unwrap();
        let members = changed.world.members(zone).unwrap();
        let first = members[0];
        let back = members.len() as u16 - 1;
        changed
            .world
            .move_entity(
                first,
                Location { zone, slot: back },
                IncarnationChange::Preserve,
            )
            .unwrap();
    }
    changed.refresh_observations().unwrap();
    assert_eq!(changed.observe(A).unwrap(), original.observe(A).unwrap());

    let mut failing = game_with(&SEED_2402, pool);
    failing.random.tape = failing.random.tape[..60].into();
    let initial_world = zone_ids(&failing, A, ZoneKind::Deck);
    for _ in 0..2 {
        assert!(matches!(
            failing.advance(),
            Err(SetupError::Random(RngError::TapeExhausted { cursor: 60 }))
        ));
        assert_eq!(failing.random.cursor, 0);
        assert_eq!(zone_ids(&failing, A, ZoneKind::Deck), initial_world);
        assert!(zone_ids(&failing, A, ZoneKind::Hand).is_empty());
        assert!(failing.observe(A).unwrap().events.is_empty());
        assert_eq!(failing.observe(B).unwrap().choice, None);
    }
}

#[test]
#[ignore = "requires the SHA-pinned Expanded candidate at TCG_PTCG_SETUP_PACK"]
fn shared_archived_validator_rejects_bad_opening_decks() {
    let pool = ReproductionPool::from_pack(&archived()).unwrap();
    let [a, mut b] = decks(&pool);
    pool.validate_deck(&a).unwrap();
    pool.validate_deck(&b).unwrap();
    assert!(matches!(
        pool.validate_deck(&a[..59]),
        Err(DeckError::Size(59))
    ));
    let energy = pool.definition(FIGHTING).unwrap();
    assert!(matches!(
        pool.validate_deck(&[energy; 60]),
        Err(DeckError::Rules(rules)) if rules.iter().any(|rule| matches!(rule,
            DeckViolation::ConstraintViolation { code, .. } if code == "main_deck_minimum_basic_pokemon"
        ))
    ));
    b[8] = pool.definition(PIKACHU_REPRINT).unwrap();
    assert!(matches!(
        pool.validate_deck(&b),
        Err(DeckError::Rules(rules)) if rules.iter().any(|rule| matches!(rule,
            DeckViolation::CopyLimitExceeded { count: 5, limit: 4, .. }
        ))
    ));
}
