//! Two reproducible matchups per newly eligible Bo1 list, independent of training.

use super::*;
use tcg_core::random::uniform_below;
use tcg_pack::ArchivedSlotStatus;

pub(super) fn signed_deck(pack: &PackView<'_>, id: &str, sideboard: bool) -> Result<DeckSpec> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament-ood");
    let path = directory.join(id).with_extension("json");
    let fixture: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let deck: DeckSpec = serde_json::from_value(fixture["deck"].clone())?;
    if fixture["deck_id"].as_str() != path.file_stem().and_then(|name| name.to_str())
        || deck.metadata.origin_kind != "tournament_ood"
    {
        return Err(format!("invalid OOD fixture {id}").into());
    }
    // The archive also contains metadata for cards without a signed program.
    for (section, cards) in &deck.sections {
        if !sideboard && section == "sideboard" {
            continue;
        }
        for entry in cards {
            let card = pack
                .body
                .cards
                .iter()
                .find(|card| {
                    pack.body.strings[card.card_id.to_native() as usize].as_str() == entry.card_id
                })
                .ok_or_else(|| format!("{id}: missing {}", entry.card_id))?;
            let start = card.slots.start.to_native() as usize;
            let slots =
                &pack.body.bytecode.slots[start..start + card.slots.len.to_native() as usize];
            if slots.is_empty()
                || slots
                    .iter()
                    .any(|s| matches!(s.status, ArchivedSlotStatus::Unimplemented))
            {
                return Err(format!("{id}: unimplemented {}", entry.card_id).into());
            }
        }
    }
    Ok(deck)
}

fn ood_workload<'p>(pack: &'p PackView<'p>, ids: &[&str], first_seed: u64) -> Result<Workload<'p>> {
    let decks = ids
        .iter()
        .map(|id| signed_deck(pack, id, false))
        .collect::<Result<Vec<_>>>()?;
    let mut pairs = Vec::new();
    for offset in [1, 5] {
        for (index, left) in decks.iter().enumerate() {
            let other = (index + offset) % decks.len();
            let right = &decks[other];
            pairs.push(Pair {
                names: [ids[index].into(), ids[other].into()],
                seed: first_seed + pairs.len() as u64,
                decks: [left.clone(), right.clone()],
                opening: PreparedOpening::new(pack, [left, right])?,
            });
        }
    }
    let zones = pairs[0]
        .opening
        .start(None, Xoshiro256PlusPlus::from_seed(0))?
        .zones();
    Ok(Workload {
        pack,
        pairs,
        rules: DuelRules::prepare(pack, zones)?,
    })
}

fn sample(
    session: &NativeSession<'_>,
    request: SessionRequest,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<SessionInput> {
    let view = session
        .observe(request.actor)
        .ok_or(BallotError::WrongSeat)?;
    let count = view.candidates().ok_or(BallotError::StaleProjection)?.len();
    match view.choice_schema().ok_or(BallotError::StaleProjection)? {
        ChoiceSchema::Option => {
            let option = uniform_below(rng, count as u64)?;
            Ok(SessionInput::Option(u16::try_from(option)?))
        }
        ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
            let mut selected = Vec::new();
            loop {
                let (mask, stop) = session.set_prefix_legality(request, &selected, count);
                let mut legal = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &ok)| ok.then_some(i));
                let choices = legal.clone().count();
                let index = uniform_below(rng, (choices + usize::from(stop)) as u64)? as usize;
                if index == choices {
                    return Ok(SessionInput::Set(selected));
                }
                selected.push(u16::try_from(
                    legal.nth(index).ok_or(BallotError::InvalidOption)?,
                )?);
            }
        }
        ChoiceSchema::Allocate { .. } => Ok(Policy::default().answer(session, request)?.0),
    }
}

pub(super) fn run<'p>(workload: &Workload<'p>, pair: &Pair<'p>) -> Result<(SeatId, usize)> {
    let mut session = workload.start_with_mulligans(pair, pair.seed, [&[], &[]])?;
    let mut rng = Xoshiro256PlusPlus::from_seed(pair.seed ^ 0x5eed_f00d);
    let mut last = None;
    for decision in 0..DECISION_LIMIT {
        let request = match session.advance().map_err(|error| {
            let game = session.duel();
            let top = game
                .turn()
                .priority()
                .chain()
                .last()
                .and_then(|item| item.payload.finalized(item.id, item.controller))
                .map(|item| {
                    game.pack.strings
                        [game.pack.cards[item.card.0 as usize].card_id.to_native() as usize]
                        .as_str()
                });
            format!("advance at {decision} after {last:?}, resolving {top:?}: {error}")
        })? {
            SessionProgress::Finished { winner } => return Ok((winner, decision)),
            SessionProgress::Choice(request) => request,
        };
        let input = sample(&session, request, &mut rng)
            .map_err(|error| format!("sample at {decision} {request:?}: {error}"))?;
        session
            .submit(request.actor, request.request, &input)
            .map_err(|error| format!("submit at {decision} {request:?} {input:?}: {error}"))?;
        last = Some((request, input));
    }
    Err(format!("no terminal after {DECISION_LIMIT} decisions").into())
}

pub(super) fn run_random_sessions(ids: &[&str], first_seed: u64) {
    assert!(
        ids.len() == 2 || ids.len() > 5,
        "expected a head-to-head pair or at least six lists for offsets 1 and 5"
    );
    let bytes = tournament_pack_bytes();
    let pack = read_pack(&bytes).unwrap();
    let workload = ood_workload(&pack, ids, first_seed).unwrap();
    let mut failures = Vec::new();
    let mut total = 0;
    for pair in &workload.pairs {
        match run(&workload, pair) {
            Ok((winner, decisions)) => {
                total += decisions;
                println!(
                    "decks={:?} seed={} winner={} decisions={decisions}",
                    pair.names,
                    pair.seed,
                    winner.index()
                );
            }
            Err(error) => failures.push(format!("{:?} seed={}: {error}", pair.names, pair.seed)),
        }
    }
    println!(
        "ood_lists={} games={} decisions={total} failures={}",
        ids.len(),
        workload.pairs.len(),
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert_eq!(workload.pairs.len(), 2 * ids.len());
    for &id in ids {
        assert_eq!(
            workload
                .pairs
                .iter()
                .filter(|pair| pair.names[0] == id)
                .count(),
            2,
            "{id}"
        );
    }
}
