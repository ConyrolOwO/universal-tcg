//! Verify every registered card, then exercise legal sideboard swaps in memory.
use super::*;

const RESERVES: [&str; 12] = [
    "riftbound:dockside-lock-up",
    "riftbound:turn-to-dust",
    "riftbound:facebreaker",
    "riftbound:mel-newly-awakened",
    "riftbound:ambessa-the-wolf",
    "riftbound:cannon-barrage",
    "riftbound:divine-judgment",
    "riftbound:ekko-revolutionary",
    "riftbound:forge-of-the-future",
    "riftbound:helm-of-suppression",
    "riftbound:kai-sa-rebel",
    "riftbound:wielder-of-water",
];

fn load_all(pack: &PackView<'_>) -> Result<Vec<(String, DeckSpec)>> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament-ood");
    let validator = crate::deck::constructed_validator(pack).map_err(|err| format!("{err:?}"))?;
    let mut decks = Vec::new();
    for (group, expected) in [("major", 46), ("city", 48)] {
        let start = decks.len();
        for path in fs::read_dir(directory.join(group))? {
            let path = path?.path();
            if path.extension().is_none_or(|ext| ext != "json") {
                continue;
            }
            let id = format!("{group}/{}", path.file_stem().unwrap().to_str().unwrap());
            let deck = ood::signed_deck(pack, &id, true)?;
            assert_eq!(
                deck.sections["sideboard"]
                    .iter()
                    .map(|c| usize::from(c.count))
                    .sum::<usize>(),
                10,
                "{id}"
            );
            crate::deck::validate_constructed_with(&validator, &deck)
                .map_err(|e| format!("{id}: {e:?}"))?;
            decks.push((id, deck));
        }
        assert_eq!(decks.len() - start, expected, "{group}");
    }
    decks.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(decks)
}

fn swap_in(
    pack: &PackView<'_>,
    decks: &[(String, DeckSpec)],
    wanted: &str,
) -> Result<(String, DeckSpec)> {
    let validator = crate::deck::constructed_validator(pack).map_err(|err| format!("{err:?}"))?;
    for (id, deck) in decks {
        let Some(index) = deck.sections["sideboard"]
            .iter()
            .position(|c| c.card_id == wanted)
        else {
            continue;
        };
        let entry = &deck.sections["sideboard"][index];
        for (main, card) in deck.sections["main"].iter().enumerate() {
            let mut swapped = deck.clone();
            for (section, at, incoming) in [("main", main, entry), ("sideboard", index, card)] {
                let entries = swapped.sections.get_mut(section).unwrap();
                entries[at].count -= 1;
                if entries[at].count == 0 {
                    entries.remove(at);
                }
                if let Some(existing) = entries.iter_mut().find(|c| c.card_id == incoming.card_id) {
                    existing.count += 1;
                } else {
                    let mut one = incoming.clone();
                    one.count = 1;
                    entries.push(one);
                }
            }
            if crate::deck::validate_constructed_with(&validator, &swapped).is_ok() {
                return Ok((format!("{id}+{wanted}"), swapped));
            }
        }
    }
    Err(format!("no legal exchange for {wanted}").into())
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn all_ood_registrations_and_every_new_sideboard_card() -> Result<()> {
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes)?;
    let decks = load_all(&pack)?;
    assert_eq!(decks.len(), 94);
    println!("bo1=94 bo3=94 sideboard_copies=940 missing_slots=0");
    let swapped = RESERVES
        .into_iter()
        .map(|wanted| swap_in(&pack, &decks, wanted))
        .collect::<Result<Vec<_>>>()?;
    play_round(&pack, &swapped, "sideboard", 753_000)
}

#[test]
#[ignore = "requires the V136 candidate at TCG_RIFTBOUND_V136_PACK"]
fn every_ood_main_deck_completes_a_random_legal_game() -> Result<()> {
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes)?;
    play_round(&pack, &load_all(&pack)?, "main", 754_000)
}

fn play_round(
    pack: &PackView<'_>,
    decks: &[(String, DeckSpec)],
    category: &str,
    seed: u64,
) -> Result<()> {
    let mut pairs = Vec::new();
    for (index, (id, deck)) in decks.iter().enumerate() {
        let (opponent, other) = &decks[(index + 1) % decks.len()];
        pairs.push(Pair {
            names: [id.clone(), opponent.clone()],
            seed: seed + index as u64,
            decks: [deck.clone(), other.clone()],
            opening: PreparedOpening::new(pack, [deck, other])?,
        });
    }
    let zones = pairs[0]
        .opening
        .start(None, Xoshiro256PlusPlus::from_seed(0))?
        .zones();
    let work = Workload {
        pack,
        pairs,
        rules: DuelRules::prepare(pack, zones)?,
    };
    let mut total = 0;
    let mut failures = Vec::new();
    for pair in &work.pairs {
        let (winner, decisions) = match ood::run(&work, pair) {
            Ok(result) => result,
            Err(error) => {
                failures.push(format!("{:?} seed={}: {error}", pair.names, pair.seed));
                continue;
            }
        };
        total += decisions;
        println!(
            "{category}={:?} seed={} winner={} decisions={decisions}",
            pair.names,
            pair.seed,
            winner.index()
        );
    }
    println!(
        "{category}_lists={} games={} decisions={total} failures={}",
        decks.len(),
        work.pairs.len(),
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
