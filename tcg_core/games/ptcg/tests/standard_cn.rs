//! Exercise both released Standard CN decks through the public host interface.
use std::{env, fs, path::PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tcg_core::{
    SeatId, choice::ChoiceSchema, observation::ObservationView, random::Xoshiro256PlusPlus,
};
use tcg_pack::{CardDefId, PACK_FORMAT_VERSION, PackBytes, PackView, read_pack};
use tcg_ptcg::{
    Duel, DuelAction, DuelAnswer, DuelChoice, DuelProgress, DuelResult, DuelWindow, RandomSource,
    ReproductionPool, Setup, SetupAnswer, SetupChoiceKind, SetupProgress, WinReason, ZoneKind,
};

const PACK_SHA256: &str = "8155950b78e2a38e223f755e93e00c4f426a716729ab9534718f84d5435db656";
const CATALOG_SHA256: &str = "139d822d59a2318c9604aabba625ea7264b563a5a391bbe8d94c87f169c2e5d8";

fn released_pair() -> (PackBytes, Value) {
    let path = env::var_os("TCG_PTCG_STANDARD_PACK")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env::var_os("TCG_DATA_DIR").expect("set TCG_DATA_DIR"))
                .join("packs/ptcg/ptcg-cn.tcgpak")
        });
    let bytes = fs::read(&path).expect("read ptcg-cn.tcgpak");
    let catalog = fs::read(path.with_file_name("ptcg-cn-ui.json")).expect("read paired catalog");
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), PACK_SHA256);
    assert_eq!(format!("{:x}", Sha256::digest(&catalog)), CATALOG_SHA256);
    let catalog: Value = serde_json::from_slice(&catalog).unwrap();
    assert_eq!(catalog["sha256"], PACK_SHA256);
    assert!(catalog["pending"].as_array().unwrap().is_empty());
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    (aligned, catalog)
}

fn check_private_zones(board: ObservationView<'_>) {
    for zone in board.zones {
        if zone.kind == ZoneKind::Deck as u8
            || zone.kind == ZoneKind::Prize as u8
            || (zone.kind == ZoneKind::Hand as u8 && zone.owner != Some(board.viewer))
        {
            assert_eq!(zone.visible_count(), 0);
        }
    }
}

fn answer(choice: DuelChoice<'_>) -> DuelAnswer {
    match choice.schema {
        ChoiceSchema::Set { min, .. } => DuelAnswer::Set((0..min).collect()),
        ChoiceSchema::Option if choice.window == DuelWindow::Main => {
            // Only consult the acting seat's legal ballot. Prefer the first attachment
            // (active position) and the last available attack of the active Pokémon.
            for action in [
                DuelAction::Bench,
                DuelAction::Evolve,
                DuelAction::Attach,
                DuelAction::Attack,
                DuelAction::EndTurn,
            ] {
                let mut matching = choice
                    .options
                    .iter()
                    .enumerate()
                    .filter(|(_, option)| option.kind == action as u16);
                let selected = if action == DuelAction::Attack {
                    matching.next_back()
                } else {
                    matching.next()
                };
                if let Some((index, _)) = selected {
                    return DuelAnswer::Option(index as u16);
                }
            }
            panic!("no legal main action")
        }
        ChoiceSchema::Option => DuelAnswer::Option(0),
        other => panic!("unexpected ballot {other:?}"),
    }
}

fn play<'p>(
    seed: u64,
    pool: ReproductionPool<'p>,
    pack: &PackView<'p>,
    decks: [&[CardDefId]; 2],
) -> (DuelResult, u16, usize) {
    let random = RandomSource(Xoshiro256PlusPlus::from_seed(seed));
    let mut setup = Setup::new(pool, decks, None, random).unwrap();
    let other = |seat: SeatId| SeatId::new(1 - seat.index()).unwrap();
    while let SetupProgress::AwaitingChoice { seat, id, kind } = setup.advance().unwrap() {
        let viewer = setup.observe(seat).unwrap();
        let opponent = setup.observe(other(seat)).unwrap();
        assert!(opponent.choice.is_none());
        check_private_zones(viewer.board);
        check_private_zones(opponent.board);
        let choice = viewer.choice.unwrap();
        assert_eq!((choice.id, choice.kind), (id, kind));
        let answer = match kind {
            SetupChoiceKind::FirstPlayer => SetupAnswer::FirstPlayer(seat),
            SetupChoiceKind::Active => SetupAnswer::Active(choice.options[0].subject.unwrap()),
            SetupChoiceKind::Bench | SetupChoiceKind::BonusBench => {
                let ChoiceSchema::Set { max, .. } = choice.schema else {
                    panic!("expected bench set")
                };
                SetupAnswer::Bench(
                    choice
                        .options
                        .iter()
                        .take(max as usize)
                        .map(|c| c.subject.unwrap())
                        .collect(),
                )
            }
            SetupChoiceKind::MulliganBonus => SetupAnswer::MulliganBonus(0),
            SetupChoiceKind::KeepOpeningItem => SetupAnswer::KeepOpeningItem(true),
        };
        setup.submit(seat, id, answer).unwrap();
    }
    let first = setup.into_first_main().expect("opening reached first main");
    let mut duel = Duel::from_first_main(first, pack).unwrap();
    for submitted in 0..1024 {
        match duel.advance().unwrap() {
            DuelProgress::AwaitingChoice { seat, id, window } => {
                let viewer = duel.observe(seat).unwrap();
                let opponent = duel.observe(other(seat)).unwrap();
                assert!(opponent.choice.is_none());
                check_private_zones(viewer.board);
                check_private_zones(opponent.board);
                let choice = viewer.choice.unwrap();
                assert_eq!((choice.id, choice.window), (id, window));
                duel.submit(seat, id, answer(choice)).unwrap();
            }
            DuelProgress::Finished(result) => {
                let turn = duel.observe(result.winner).unwrap().turn;
                return (result, turn, submitted);
            }
            DuelProgress::TiebreakRequired => panic!("unexpected tiebreak"),
        }
    }
    panic!("did not reach a natural terminal outcome")
}

#[test]
#[ignore = "requires the paired ptcg-cn release under TCG_DATA_DIR or TCG_PTCG_STANDARD_PACK"]
fn standard_cn_fire_water_opening_to_terminal() {
    let (bytes, catalog) = released_pair();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.format_version, PACK_FORMAT_VERSION);
    assert_eq!(pack.header.snapshot_id, "ptcg-cn-standard-2026-12-21");
    let pool = ReproductionPool::standard(&pack).unwrap();
    assert_eq!(pool.definitions().count(), 2475);
    let cards = catalog["cards"].as_array().unwrap();
    assert_eq!(cards.len(), pack.body.cards.len());
    let mut definitions: Vec<_> = cards
        .iter()
        .map(|card| pool.definition(card["key"].as_str().unwrap()).unwrap())
        .collect();
    definitions.sort_unstable();
    definitions.dedup();
    assert_eq!(definitions.len(), 2475);
    let decks = catalog["decks"].as_array().unwrap();
    assert_eq!(decks.len(), 2);
    let [fire, water] = [0, 1].map(|i| {
        let deck: Vec<_> = decks[i]
            .as_array()
            .unwrap()
            .iter()
            .map(|key| pool.definition(key.as_str().unwrap()).unwrap())
            .collect();
        pool.validate_deck(&deck).unwrap();
        deck
    });
    for (seed, winner, reason, turn, count) in [
        (2026, 0, WinReason::NoPokemon, 11, 29),
        (78, 1, WinReason::Prizes, 21, 59),
    ] {
        let result = play(seed, pool.clone(), &pack, [&fire, &water]);
        println!(
            "PTCG-CN seed={seed} {:?}, turn={}, decisions={}",
            result.0, result.1, result.2
        );
        assert_eq!(
            result,
            (
                DuelResult {
                    winner: SeatId::new(winner).unwrap(),
                    reason
                },
                turn,
                count
            )
        );
        assert_eq!(play(seed, pool.clone(), &pack, [&fire, &water]), result);
    }
}
