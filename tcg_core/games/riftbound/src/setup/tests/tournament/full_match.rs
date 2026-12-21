use std::{
    collections::BTreeSet,
    io::{BufWriter, Write},
};

use sha2::{Digest, Sha256};
use tcg_core::{EntityId, EntityRef, observation::OpaqueHandle, random::RngSource};

use crate::duel::{
    Duel, DuelObservation, PriorityPrompt, RiftboundSession, SessionInput, SessionPhase,
    SessionProgress, SessionRequest, token_birth_trace,
};

use super::{first_decision, *};

mod normalize;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct TokenIdentities {
    capture: token_birth_trace::Capture,
    known: BTreeMap<EntityId, Vec<(EntityRef, CardDefId, u64)>>,
    assigned: BTreeSet<u64>,
}

impl TokenIdentities {
    fn start(world: &WorldState) -> Self {
        Self {
            capture: token_birth_trace::Capture::start(),
            known: BTreeMap::new(),
            assigned: world
                .entities()
                .map(|(id, _)| u64::from(id.0) + 1)
                .collect(),
        }
    }

    fn advance<R: RngSource + Clone>(
        &mut self,
        duel: &Duel<'_, R>,
        zones: &[(String, ZoneId)],
        frozen: &Value,
    ) -> Option<Value> {
        let born = self.capture.drain();
        let expected: Vec<_> = frozen["facts"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|fact| fact[0] == "TokenPending" || fact[0] == "BattlefieldCreated")
            .collect();
        let destination = |zone| {
            zones
                .iter()
                .find(|(_, id)| Some(*id) == zone)
                .map(|(name, _)| name)
        };
        let identities: Option<Vec<_>> = (born.len() == expected.len())
            .then(|| {
                born.iter()
                    .zip(&expected)
                    .map(|(birth, fact)| {
                        let token = &fact[1];
                        let identity = token["entity"].as_u64()?;
                        let zone = destination(birth.destination);
                        let location = if fact[0] == "TokenPending" {
                            "destination"
                        } else {
                            "battlefield"
                        };
                        (fact[0] == birth.fact
                            && token["card_id"] == card_id(duel.pack(), birth.definition)
                            && token["seat"] == seat_name(Some(birth.owner))
                            && zone.is_some() == birth.destination.is_some()
                            && token[location] == json!(zone)
                            && !self.assigned.contains(&identity))
                        .then_some((birth.object, birth.definition, identity))
                    })
                    .collect()
            })
            .flatten();
        if let Some(identities) = identities
            && identities
                .iter()
                .map(|&(_, _, id)| id)
                .collect::<BTreeSet<_>>()
                .len()
                == identities.len()
        {
            for (reference, definition, identity) in identities {
                self.assigned.insert(identity);
                self.known
                    .entry(reference.entity)
                    .or_default()
                    .push((reference, definition, identity));
            }
            None
        } else {
            let native: Vec<_> = born
                .iter()
                .map(|birth| {
                    json!({
                        "fact": birth.fact,
                        "card_id": card_id(duel.pack(), birth.definition),
                        "seat": seat_name(Some(birth.owner)),
                        "destination": destination(birth.destination),
                        "object": format!("{:?}", birth.object),
                    })
                })
                .collect();
            Some(json!({"native": native, "frozen": expected}))
        }
    }

    fn physical(&self, world: &WorldState, current: EntityRef) -> u64 {
        self.known
            .get(&current.entity)
            .and_then(|births| {
                births
                    .iter()
                    .rev()
                    .find(|&&(birth, _, _)| world.same_object(current, birth))
            })
            .map_or(u64::from(current.entity.0) + 1, |&(_, _, id)| id)
    }

    /// Pending triggers can retain a reference after a token leaves play.
    fn captured_physical(
        &self,
        world: &WorldState,
        captured: EntityRef,
        definition: CardDefId,
    ) -> u64 {
        if let Some(current) = world.bind_entity(captured.entity)
            && world.same_object(current, captured)
        {
            return self.physical(world, current);
        }
        self.known
            .get(&captured.entity)
            .and_then(|births| {
                births
                    .iter()
                    .rev()
                    .find(|&&(birth, _, _)| birth.incarnation <= captured.incarnation)
            })
            .filter(|&&(_, card, _)| card == definition)
            .map_or(u64::from(captured.entity.0) + 1, |&(_, _, id)| id)
    }
}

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
    tokens: &TokenIdentities,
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
    let mut world = first_decision::world_zones(duel.world(), zones, &legacy["world"]);
    for cards in world.as_object_mut().unwrap().values_mut() {
        for physical in cards.as_array_mut().unwrap() {
            let id = EntityId(u16::try_from(physical.as_u64().unwrap() - 1)?);
            let current = duel.world().bind_entity(id).expect("zone member is live");
            *physical = json!(tokens.physical(duel.world(), current));
        }
    }
    Ok(json!({
        "world": world,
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

fn terminal_objects<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    frozen: &Value,
    tokens: &TokenIdentities,
) -> Value {
    let pack = duel.pack();
    let counters: BTreeMap<_, _> = pack
        .schema
        .symbols
        .iter()
        .filter(|symbol| pack.strings[symbol.kind.to_native() as usize].as_str() == "counter")
        .map(|symbol| {
            (
                symbol.id.to_native(),
                pack.strings[symbol.name.to_native() as usize].as_str(),
            )
        })
        .collect();
    let mut marks = BTreeMap::<EntityRef, BTreeMap<&str, i32>>::new();
    for (entity, counter, amount) in duel.stored_counters() {
        if duel.world().resolve_entity(entity).is_some() {
            marks
                .entry(entity)
                .or_default()
                .insert(counters[&counter], amount);
        }
    }
    let orientation = |value| match value {
        READY | crate::hidden::FACE_UP => "ready",
        crate::turn::EXHAUSTED => "exhausted",
        crate::hidden::FACE_DOWN => "down",
        _ => "unknown",
    };
    let native = duel
        .world()
        .entities()
        .map(|(entity, card)| {
            let current = EntityRef {
                entity,
                incarnation: card.incarnation,
            };
            (
                tokens.physical(duel.world(), current).to_string(),
                json!([
                    card_id(pack, card.definition),
                    seat_name(Some(card.owner)),
                    seat_name(Some(card.controller)),
                    orientation(card.orientation),
                    marks.remove(&current).unwrap_or_default(),
                ]),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut expected = frozen["objects"].clone();
    for card in expected.as_object_mut().unwrap().values_mut() {
        if card[3] == "up" {
            card[3] = json!("ready");
        }
    }
    position_diff(&json!(native), &expected)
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
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    zones: &[(String, ZoneId)],
    view: &DuelObservation<'_>,
    tokens: &TokenIdentities,
) -> Vec<Option<Value>> {
    let duel = session.duel();
    view.candidates()
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(index, candidate)| {
            if priority_choice(request) {
                let mut action =
                    first_decision::normalized_native(duel, request.actor, view, zones, candidate);
                if let Some(entity) = candidate
                    .subject
                    .and_then(|handle| duel.visible_choice_entity(request.actor, handle))
                    && action["source"].is_array()
                {
                    action["source"][0] = json!(tokens.physical(duel.world(), entity));
                }
                Some(action)
            } else {
                normalize::native(session, request, zones, view, index, candidate, tokens)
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
    let mut tokens = TokenIdentities::start(session.duel().world());
    let mut differences = 0;
    let mut prefix = 0;
    let mut replayed = 0;
    let mut first_diff = None;
    let mut last_diff = None;
    let mut stopped = None;
    let mut target_set = Vec::new();
    let mut frozen_rejections = Vec::new();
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
        let births = tokens.advance(session.duel(), &zones, expected);
        let view = session
            .observe(request.actor)
            .expect("current actor has an observation");
        let public = view.candidates().unwrap_or(&[]);
        let mut native = native_options(&session, request, &zones, &view, &tokens);
        let expected_window = normalize::legacy_window(expected["window"].as_str().unwrap());
        let frozen_priority = matches!(
            expected_window,
            "main" | "spell_priority" | "showdown_focus" | "showdown_priority"
        );
        let offered = expected["options"].as_array().unwrap();
        let selected: Vec<u16> = serde_json::from_value(expected["answer"].clone())?;
        for (index, option) in offered.iter().enumerate() {
            let rejection = &option["frozen_rejection"];
            if rejection.is_null() {
                continue;
            }
            let error = rejection
                .as_str()
                .ok_or("invalid frozen rejection evidence")?;
            if game["seed"] != 1075
                || option["public"]["card_id"] != "riftbound:sacrifice"
                || option["public"]["flow"] != true
                || option["public"]["zone"]
                    != format!("{}.trash", expected["actor"].as_str().unwrap())
                || error != "Invalid choice"
                || selected.contains(&u16::try_from(index)?)
            {
                return Err("unexpected frozen rejection evidence".into());
            }
            frozen_rejections
                .push(json!({"frame": expected["index"], "option": index, "error": error}));
        }
        let frozen = offered
            .iter()
            .map(|candidate| {
                if frozen_priority {
                    Some(first_decision::normalized_legacy(candidate))
                } else {
                    normalize::legacy(expected_window, candidate, expected)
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
        let target_step = normalize::free_target_steps(
            request.phase,
            observed_schema,
            public,
            expected,
            &target_set,
        );
        if let Some(indices) = &target_step {
            native = indices
                .iter()
                .map(|&index| native[usize::from(index)].clone())
                .chain([Some(json!(["finish_targets", target_set.len(), 0]))])
                .collect();
        } else if !target_set.is_empty() {
            stopped = Some(
                json!({"index": expected["index"], "reason": "incompatible incremental target frame"}),
            );
            break;
        }
        // Both target protocols select exactly one object when their bounds are [1, 1].
        let single_target =
            |schema| schema == &json!(["option", 1, 1]) || schema == &json!(["set", 1, 1]);
        let empty_selection = match (checked_window, observed_schema) {
            (Some("deck_prefix_choice"), Some(ChoiceSchema::Set { min: 0, max: 1 })) => {
                Some(json!(["decline_prefix_draw"]))
            }
            (Some("declare_targets"), Some(ChoiceSchema::Set { min: 0, max: 1 }))
                if matches!(
                    request.phase,
                    SessionPhase::Priority(PriorityPrompt::SpellZoneFirst {
                        selected_zone: Some(_),
                        ..
                    })
                ) =>
            {
                Some(json!(["skip_optional_target"]))
            }
            (Some("declare_targets"), Some(ChoiceSchema::Set { min: 0, max: 0 }))
                if public.is_empty() && frozen == [Some(json!(["finish_targets", 0, 0]))] =>
            {
                Some(json!(["finish_targets", 0, 0]))
            }
            _ => None,
        };
        let empty_index = if let Some(empty_selection) = empty_selection {
            let index = u16::try_from(native.len())?;
            // The frozen ballot exposes an explicit action for this empty native submission.
            native.push(Some(empty_selection));
            Some(index)
        } else {
            None
        };
        let exact_schema = actual_schema.as_ref() == Some(&expected["schema"])
            || target_step.is_some()
            || (matches!(checked_window, Some("declare_targets" | "predict_order"))
                && actual_schema.as_ref().is_some_and(single_target)
                && single_target(&expected["schema"]))
            || (empty_index.is_some() && expected["schema"] == json!(["option", 1, 1]));
        let board = state(session.duel(), &zones, expected, &tokens)?;
        let mut state_diff = status_difference(&board, expected);
        if let Some(births) = births {
            state_diff["token_births"] = births;
        }
        if target_step.is_some() {
            let objects = terminal_objects(session.duel(), expected, &tokens);
            if objects
                .as_object()
                .is_some_and(|objects| !objects.is_empty())
            {
                state_diff["objects"] = objects;
            }
        }
        let missing_symbol = native.iter().chain(&frozen).any(Option::is_none);
        let exact_candidates = !missing_symbol
            && candidate_set(native.iter().flatten().cloned().collect())
                == candidate_set(
                    frozen
                        .iter()
                        .zip(offered)
                        .filter(|(_, option)| option["frozen_rejection"].is_null())
                        .filter_map(|(normalized, _)| normalized.clone())
                        .collect(),
                );
        let exact = exact_candidates
            && checked_window == Some(expected_window)
            && seat_name(Some(request.actor)) == expected["actor"]
            && exact_schema
            && state_diff
                .as_object()
                .is_some_and(serde_json::Map::is_empty);
        if exact && differences == 0 {
            prefix += 1;
        } else if !exact {
            differences += 1;
            let difference = json!({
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
            });
            first_diff.get_or_insert_with(|| difference.clone());
            last_diff = Some(difference);
        }
        if checked_window != Some(expected_window)
            || seat_name(Some(request.actor)) != expected["actor"]
            || (target_step.is_some() && !exact)
        {
            stopped = Some(json!({"index": expected["index"], "reason": "incompatible decision"}));
            break;
        }
        let chosen = match_answer(&frozen, &native, &selected, priority_choice(request));
        let Some((schema, answer)) = observed_schema.zip(chosen) else {
            stopped = Some(
                json!({"index": expected["index"], "reason": "no uniquely matching elected action", "answer": selected}),
            );
            break;
        };
        let input = if let Some(indices) = target_step {
            let [choice] = answer.as_slice() else {
                return Err("an incremental target requires exactly one choice".into());
            };
            if let Some(&selected) = indices.get(usize::from(*choice)) {
                target_set.push(selected);
                replayed += 1;
                continue;
            }
            SessionInput::Set(std::mem::take(&mut target_set))
        } else if let Some(index) = empty_index
            && answer == [index]
        {
            SessionInput::Set(Vec::new())
        } else {
            input(schema, answer)?
        };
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
                let births = tokens.advance(session.duel(), &zones, expected);
                let mut diff =
                    status_difference(&state(session.duel(), &zones, expected, &tokens)?, expected);
                let objects = terminal_objects(session.duel(), expected, &tokens);
                if objects
                    .as_object()
                    .is_some_and(|objects| !objects.is_empty())
                {
                    diff["objects"] = objects;
                }
                if session.duel().turn().phase() != crate::turn::TurnPhase::Finished
                    || expected["phase"] != "ended"
                {
                    diff["phase"] = json!({
                        "native": format!("{:?}", session.duel().turn().phase()),
                        "frozen": expected["phase"],
                    });
                }
                if let Some(births) = births {
                    diff["token_births"] = births;
                }
                Some(
                    json!({"winner": native_winner, "winner_matches": native_winner == expected["winner"], "state": diff,
                        "random_cursor_matches": session.duel().rng().cursor() == random.len()}),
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
        "frozen_rejections": frozen_rejections,
        "first_diff": first_diff,
        "last_diff": last_diff,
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
    let pack_sha256 = format!("{:x}", Sha256::digest(&bytes));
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
        assert_eq!(game["pack_file_sha256"], pack_sha256);
        assert!(game["terminal"]["winner"].is_string());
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
    let rejected = reports
        .iter()
        .filter_map(|row| row["frozen_rejections"].as_array())
        .map(Vec::len)
        .sum::<usize>();
    println!("V136 frozen-only rejected offers: {rejected}");
    assert_eq!(rejected, 5, "see the forked Sacrifice Flow submissions");
    for row in reports {
        assert!(
            row["stopped"].is_null()
                && row["different_decisions"] == 0
                && row["replayed"] == row["expected"]
                && row["terminal"]["winner_matches"] == true
                && row["terminal"]["random_cursor_matches"] == true
                && row["terminal"]["state"] == json!({}),
            "{row}"
        );
    }
}
