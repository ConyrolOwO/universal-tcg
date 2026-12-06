use std::io::{BufWriter, Write};

use tcg_core::{EntityRef, observation::OpaqueHandle, random::RngSource};

use crate::duel::{
    Duel, DuelObservation, PriorityPrompt, RiftboundSession, SessionInput, SessionPhase,
    SessionProgress, SessionRequest,
};

use super::{first_decision, *};

mod normalize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub(super) fn object<'p, R: RngSource + Clone>(
    session: &RiftboundSession<'p, R>,
    viewer: SeatId,
    handle: OpaqueHandle,
) -> Option<(EntityRef, &'p str)> {
    let duel = session.duel();
    let entity = duel.visible_choice_entity(viewer, handle)?;
    let state = duel.world().resolve_entity(entity)?;
    Some((entity, card_id(duel.pack(), state.definition)))
}

fn active_zones<R: RngSource + Clone>(duel: &Duel<'_, R>) -> Vec<(String, ZoneId)> {
    let mut named = named_zones(duel.zones());
    if let Some(site) = duel.zones().additional_battlefield(duel.world()) {
        named.push(("battlefield.3".into(), site));
        if let Some(concealed) = duel.zones().concealed_at(duel.world(), site) {
            named.push(("hidden.battlefield.3".into(), concealed));
        }
    }
    named
}

fn position_diff(native: &Value, legacy: &Value) -> Value {
    let different = native
        .as_object()
        .into_iter()
        .flatten()
        .chain(legacy.as_object().into_iter().flatten())
        .filter_map(|(name, _)| {
            (native[name] != legacy[name]).then_some((
                name,
                json!({
                    "native": native[name],
                    "frozen": legacy[name],
                }),
            ))
        })
        .collect::<BTreeMap<_, _>>();
    json!(different)
}

fn state<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    zones: &[(String, ZoneId)],
    legacy: &Value,
) -> Result<Value> {
    let control: BTreeMap<_, _> = duel
        .battlefield_control()
        .iter()
        .filter_map(|field| {
            let (name, _) = zones.iter().find(|(_, site)| *site == field.site)?;
            Some((name, field.controller.map(|seat| seat_name(Some(seat)))))
        })
        .collect();
    let track = duel.turn().scores();
    Ok(json!({
        "world": first_decision::world_zones(duel.world(), zones, &legacy["world"]),
        "scores": {"A": track.points(SEATS[0])?, "B": track.points(SEATS[1])?},
        "battlefield_control": control,
        "turn": duel.turn().turn(),
        "active_player": seat_name(Some(duel.turn().active())),
    }))
}

fn status_difference(native: &Value, frozen: &Value) -> Value {
    let mut differences = BTreeMap::new();
    let zones = position_diff(&native["world"], &frozen["world"]);
    if zones.as_object().is_some_and(|zones| !zones.is_empty()) {
        differences.insert("world", zones);
    }
    for key in ["scores", "battlefield_control", "turn", "active_player"] {
        if native[key] != frozen[key] {
            differences.insert(key, json!({"native": native[key], "frozen": frozen[key]}));
        }
    }
    json!(differences)
}

fn candidate_set(mut choices: Vec<Value>) -> Vec<Value> {
    choices.sort_unstable_by_key(Value::to_string);
    choices
}

fn priority_choice(request: SessionRequest) -> bool {
    matches!(
        request.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    )
}

fn native_options<R: RngSource + Clone>(
    pack: &ArchivedGamePack,
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    zones: &[(String, ZoneId)],
    view: &DuelObservation<'_>,
) -> Vec<Option<Value>> {
    let duel = session.duel();
    view.candidates()
        .into_iter()
        .flatten()
        .map(|candidate| {
            if priority_choice(request) {
                Some(first_decision::normalized_native(
                    pack,
                    duel.world(),
                    view,
                    zones,
                    duel.turn().priority().window(),
                    candidate,
                ))
            } else {
                normalize::native(session, request, zones, view, candidate)
            }
        })
        .collect()
}

fn key(choice: &Value) -> Value {
    json!({
        "action": choice["action"], "source": choice["source"], "destination": choice["destination"],
        "accelerate": choice["accelerate"], "hidden": choice["other"]["hidden"],
        "flow": choice["other"]["flow"], "battlefield": choice["other"]["battlefield"],
    })
}

fn match_answer(
    expected: &[Option<Value>],
    native: &[Option<Value>],
    selected: &[u16],
    is_priority: bool,
) -> Option<Vec<u16>> {
    let unique = |value: &Value, semantic: bool| {
        let matches = native
            .iter()
            .enumerate()
            .filter(|(_, candidate)| {
                candidate.as_ref().is_some_and(|candidate| {
                    if semantic {
                        key(value) == key(candidate)
                    } else {
                        value == candidate
                    }
                })
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        match matches.as_slice() {
            [index] => u16::try_from(*index).ok(),
            _ => None,
        }
    };
    selected
        .iter()
        .map(|&index| {
            let value = expected.get(usize::from(index))?.as_ref()?;
            unique(value, false).or_else(|| is_priority.then(|| unique(value, true)).flatten())
        })
        .collect()
}

fn input(schema: ChoiceSchema, indices: Vec<u16>) -> Result<SessionInput> {
    match schema {
        ChoiceSchema::Option if indices.len() == 1 => Ok(SessionInput::Option(indices[0])),
        ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => Ok(SessionInput::Set(indices)),
        _ => Err("the frozen submission needs a typed native answer".into()),
    }
}

fn playable_pair<'a>(
    definitions: &'a BTreeMap<String, DeckSpec>,
    game: &Value,
) -> [&'a DeckSpec; 2] {
    [0, 1].map(|seat| &definitions[game["decks"][seat].as_str().unwrap()])
}

fn differential_game(
    pack: &PackView<'_>,
    definitions: &BTreeMap<String, DeckSpec>,
    game: &Value,
) -> Result<Value> {
    let random: Vec<_> = game["random_full"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|draw| draw[0].as_u64().unwrap() >= 2)
        .cloned()
        .collect();
    let random = random_tape(&json!(random));
    let label = format!(
        "{} {} seed {}",
        game["decks"][0], game["decks"][1], game["seed"]
    );
    let entry = replay(
        pack,
        playable_pair(definitions, game),
        game,
        &random,
        &label,
    );
    let duel = Duel::from_opening(pack, entry)?;
    let mut session = RiftboundSession::new(duel);
    let mut differences = 0;
    let mut prefix = 0;
    let mut replayed = 0;
    let mut first_diff = None;
    let mut stopped = None;
    let rounds = game["decisions"].as_array().unwrap();
    for expected in rounds {
        let request = match session.advance() {
            Ok(SessionProgress::Choice(request)) => request,
            other => {
                stopped = Some(
                    json!({"index": expected["index"], "window": expected["window"], "advance": format!("{other:?}")}),
                );
                break;
            }
        };
        let zones = active_zones(session.duel());
        let view = session
            .observe(request.actor)
            .expect("current actor has an observation");
        let public = view.candidates().unwrap_or(&[]);
        let native = native_options(pack.body, &session, request, &zones, &view);
        let expected_window = expected["window"].as_str().unwrap();
        let frozen = expected["options"]
            .as_array()
            .unwrap()
            .iter()
            .map(|candidate| {
                if priority_choice(request) {
                    Some(first_decision::normalized_legacy(candidate))
                } else {
                    normalize::legacy(expected_window, candidate)
                }
            })
            .collect::<Vec<_>>();
        let checked_window = if priority_choice(request) {
            Some(first_decision::window(
                session.duel().turn().priority().window(),
            ))
        } else {
            normalize::native_window(request.phase, public)
        };
        let observed_schema = view.choice_schema();
        let actual_schema = observed_schema.map(first_decision::schema);
        let board = state(session.duel(), &zones, expected)?;
        let state_diff = status_difference(&board, expected);
        let missing_symbol = native.iter().chain(&frozen).any(Option::is_none);
        let exact_candidates = !missing_symbol
            && candidate_set(native.iter().flatten().cloned().collect())
                == candidate_set(frozen.iter().flatten().cloned().collect());
        let exact = exact_candidates
            && checked_window == Some(expected_window)
            && seat_name(Some(request.actor)) == expected["actor"]
            && actual_schema.as_ref() == Some(&expected["schema"])
            && state_diff
                .as_object()
                .is_some_and(serde_json::Map::is_empty);
        if exact && differences == 0 {
            prefix += 1;
        } else if !exact {
            differences += 1;
            first_diff.get_or_insert_with(|| json!({
                "index": expected["index"],
                "native_window": checked_window,
                "native_phase": format!("{:?}", request.phase),
                "native_actor": seat_name(Some(request.actor)),
                "native_schema": actual_schema,
                "frozen_window": expected["window"],
                "frozen_actor": expected["actor"],
                "frozen_schema": expected["schema"],
                "native": native,
                "native_action_kinds": public.iter().map(|candidate| candidate.kind).collect::<Vec<_>>(),
                "frozen": frozen,
                "frozen_raw": expected["options"],
                "world": state_diff,
            }));
        }
        if checked_window != Some(expected_window)
            || seat_name(Some(request.actor)) != expected["actor"]
        {
            stopped = Some(json!({"index": expected["index"], "reason": "incompatible decision"}));
            break;
        }
        let selected: Vec<u16> = serde_json::from_value(expected["answer"].clone())?;
        let chosen = match_answer(&frozen, &native, &selected, priority_choice(request));
        let Some((schema, answer)) = observed_schema.zip(chosen) else {
            stopped = Some(
                json!({"index": expected["index"], "reason": "no uniquely matching elected action", "answer": selected}),
            );
            break;
        };
        let input = input(schema, answer)?;
        if let Err(error) = session.submit(request.actor, request.request, &input) {
            stopped = Some(json!({"index": expected["index"], "reason": error.to_string()}));
            break;
        }
        replayed += 1;
    }
    let terminal = if replayed == rounds.len() {
        match session.advance() {
            Ok(SessionProgress::Finished { winner }) => {
                let zones = active_zones(session.duel());
                let expected = &game["terminal"];
                let native_winner = seat_name(Some(winner));
                let diff = status_difference(&state(session.duel(), &zones, expected)?, expected);
                Some(
                    json!({"winner": native_winner, "winner_matches": native_winner == expected["winner"], "state": diff}),
                )
            }
            other => {
                stopped = Some(
                    json!({"reason": "terminal not reached at the frozen boundary", "actual": format!("{other:?}")}),
                );
                None
            }
        }
    } else {
        None
    };
    Ok(json!({
        "decks": game["decks"],
        "seed": game["seed"],
        "exact_prefix": prefix,
        "replayed": replayed,
        "expected": rounds.len(),
        "different_decisions": differences,
        "first_diff": first_diff,
        "stopped": stopped,
        "terminal": terminal,
        "native_random_cursor": session.duel().rng().cursor(),
    }))
}

fn run() -> Result<Vec<Value>> {
    let path = |variable: &str| {
        std::env::var_os(variable)
            .map(PathBuf::from)
            .unwrap_or_else(|| panic!("set {variable}"))
    };
    let bytes = fs::read(path("TCG_RIFTBOUND_V136_PACK"))?;
    let pack = read_pack(&bytes)?;
    let definitions = decks();
    let oracle = fs::File::open(path("TCG_RIFTBOUND_V136_TRAJECTORY"))?;
    let mut output = if let Some(report) = std::env::var_os("TCG_RIFTBOUND_V136_TRAJECTORY_REPORT")
    {
        Some(BufWriter::new(fs::File::create(report)?))
    } else {
        None
    };
    let limit = std::env::var("TCG_RIFTBOUND_V136_TRAJECTORY_LIMIT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    let mut results = Vec::new();
    for line in BufReader::new(oracle).lines().take(limit) {
        let game: Value = serde_json::from_str(&line?)?;
        assert_eq!(game["release"], RELEASE);
        let report = differential_game(&pack, &definitions, &game).unwrap_or_else(|error| json!({
            "decks": game["decks"], "seed": game["seed"], "stopped": {"error": error.to_string()},
        }));
        if let Some(output) = output.as_mut() {
            serde_json::to_writer(&mut *output, &report)?;
            writeln!(output)?;
        }
        results.push(report);
    }
    if let Some(mut output) = output {
        output.flush()?;
    }
    let played: u64 = results
        .iter()
        .filter_map(|row| row["replayed"].as_u64())
        .sum();
    let exact: u64 = results
        .iter()
        .filter_map(|row| row["exact_prefix"].as_u64())
        .sum();
    let terminals = results
        .iter()
        .filter(|row| !row["terminal"].is_null())
        .count();
    println!(
        "V136 restored openings: {} · exact prefix decisions: {exact} · replayed choices: {played} · native terminals: {terminals}",
        results.len()
    );
    Ok(results)
}

#[test]
#[ignore = "requires the signed tournament pack and frozen V136 full trajectory"]
fn v136_tournament_full_trajectory_report() {
    assert!(!run().unwrap().is_empty());
}

#[test]
#[ignore = "requires the signed tournament pack and frozen V136 full trajectory"]
fn v136_tournament_full_trajectory_exact() {
    let reports = run().unwrap();
    assert_eq!(reports.len(), 36);
    for row in reports {
        assert!(
            row["stopped"].is_null()
                && row["different_decisions"] == 0
                && row["terminal"]["winner_matches"] == true
                && row["terminal"]["state"] == json!({}),
            "{row}"
        );
    }
}
