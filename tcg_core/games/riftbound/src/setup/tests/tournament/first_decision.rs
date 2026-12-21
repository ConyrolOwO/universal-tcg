use std::{
    error::Error,
    fmt::Write as _,
    io::{BufWriter, Write},
};

use tcg_core::observation::CandidateAction;
use tcg_ir::{
    activation_spec::read_activation_spec,
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef, TimingRef, read_play_spec},
    vm::{Bindings, TargetBindings},
};
use tcg_pack::ArchivedSlotStatus;

use crate::{
    ballots::{ACCELERATE, GEAR_REACTION, PriorityActionKind, REVEALED_UNIT, SPELL_FLOW},
    duel::{Duel, DuelObservation, PriorityPrompt},
    legend_resources::{LEGEND_RESOURCE_ACTION, SpendingScope},
    movement::RouteRule,
    priority::{ChainId, Window},
    resources::RuneActionKind,
    triggers::{Announcement, Triggers},
};

use super::*;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

pub(super) fn normalized_legacy(candidate: &Value) -> Value {
    let public = candidate["public"].as_object().unwrap();
    let value = &candidate["value"];
    let action = public.get("action").unwrap_or(&value["action"]);
    let other: BTreeMap<_, _> = public
        .iter()
        .filter(|(key, value)| {
            !matches!(
                key.as_str(),
                "action"
                    | "id"
                    | "handle"
                    | "card_id"
                    | "attributes"
                    | "controller"
                    | "counters"
                    | "orientation"
                    | "owner"
                    | "traits"
                    | "zone"
                    | "destination"
                    | "accelerate"
                    | "energy"
                    | "power"
                    | "timing"
            ) && !(key.as_str() == "hidden" && **value == false)
                && !(action == "activate_ability" && key.as_str() == "exhaust" && **value == false)
        })
        .collect();
    let encoded = value.as_object().map(|fields| {
        fields
            .iter()
            .filter(|(key, value)| {
                !matches!(
                    key.as_str(),
                    "action" | "card" | "destination" | "accelerate"
                ) && !(key.as_str() == "hidden" && **value == false)
                    && !(action == "activate_ability"
                        && public.get("ability").is_some()
                        && matches!(key.as_str(), "ability_ref" | "path"))
                    && public.get(key.as_str()) != Some(*value)
            })
            .collect::<BTreeMap<_, _>>()
    });
    let object = public
        .get("card_id")
        .map(|card| json!([value["card"], card]));
    let destination = public.get("destination").unwrap_or(&value["destination"]);
    let accelerate = public
        .get("accelerate")
        .and_then(Value::as_bool)
        .or_else(|| value["accelerate"].as_bool())
        .unwrap_or(false);
    json!({
        "action": action,
        "source": object,
        "destination": destination,
        "accelerate": accelerate,
        "energy": public.get("energy"),
        "power": public.get("power"),
        "timing": public.get("timing"),
        "other": other,
        "declaration": if action.is_null() { value.clone() } else { json!(encoded.unwrap_or_default()) },
    })
}

fn legacy_ability(card: &str, activation: &str) -> Option<&'static str> {
    Some(match (card, activation) {
        ("riftbound:steel-paws" | "riftbound:nasus-ascended", "rules-0") => "empower",
        (_, "rules-empower") => "empower_source",
        ("riftbound:rogue-assassin", "rules-showdown-recall") => "rogue_assassin_recall",
        ("riftbound:heart-of-the-tempest", "rules-grant-assault") => "grant_keywords",
        ("riftbound:bashful-bloom", "rules-0") => "make_ready_sprite",
        ("riftbound:pack-of-wonders", "rules-return-object") => "return_friendly_board_object",
        ("riftbound:poro-snax" | "riftbound:invigorating-bloom", "rules-1") => "draw",
        ("riftbound:treasure-trove", "rules-kill-source") => "kill_source",
        ("riftbound:riven-deserter", "rules-ready") => "ready",
        ("riftbound:ziggs-explosive", "rules-bomb") => "play_battlefield_gear_token",
        ("riftbound:forge-of-the-fluft", "rules-granted-attach") => "attach_equipment",
        _ => return None,
    })
}

pub(super) fn world_zones(world: &WorldState, zones: &[(String, ZoneId)], legacy: &Value) -> Value {
    let positions: BTreeMap<_, Vec<_>> = zones
        .iter()
        .filter_map(|(name, zone)| {
            let cards = world.members(*zone).unwrap();
            (legacy.get(name).is_some()
                || !name.starts_with("hidden.battlefield.")
                || !cards.is_empty())
            .then(|| (name, cards.iter().map(|physical| physical.0 + 1).collect()))
        })
        .collect();
    json!(positions)
}

pub(super) fn normalized_native<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    actor: SeatId,
    view: &DuelObservation<'_>,
    zones: &[(String, ZoneId)],
    candidate: &CandidateAction,
) -> Value {
    let pack = duel.pack();
    let window = duel.turn().priority().window();
    let kind = candidate.kind;
    let physical = candidate.subject.map(|handle| {
        let entity = duel
            .visible_choice_entity(actor, handle)
            .expect("projected subject has a live seat-local handle");
        (entity.entity, duel.world().resolve_entity(entity).unwrap())
    });
    let activation = (kind == PriorityActionKind::ActivateGear as u16).then(|| {
        let (_, source) = physical.expect("activation has a source");
        let slot = u32::from(candidate.aux);
        let owns_slot = |card: &tcg_pack::game_pack::ArchivedCardDef| {
            let start = card.slots.start.to_native();
            (start..start + card.slots.len.to_native()).contains(&slot)
        };
        let definition = if owns_slot(&pack.cards[source.definition.0 as usize]) {
            source.definition
        } else {
            CardDefId(
                pack.cards
                    .iter()
                    .position(owns_slot)
                    .expect("granted ability has a signed donor") as u32,
            )
        };
        read_activation_spec(pack, definition, slot)
            .expect("signed activation slot")
            .expect("activation declaration")
    });
    let (action, destination, timing, accelerate) = match kind {
        code if code == PriorityActionKind::PlayUnit as u16 && candidate.flags == REVEALED_UNIT => {
            ("play_unit", Some(candidate.aux), Some("reaction"), false)
        }
        code if code == PriorityActionKind::PlayUnit as u16 => (
            "play_unit",
            Some(candidate.aux),
            None,
            candidate.flags & ACCELERATE != 0,
        ),
        code if code == PriorityActionKind::PlayGear as u16
            && candidate.flags & GEAR_REACTION != 0 =>
        {
            ("play_gear", Some(candidate.aux), Some("reaction"), false)
        }
        code if code == PriorityActionKind::PlayGear as u16 => {
            // Ordinary native Gear is only quoted in its controller's Main.
            // Some Gear also has a separate activated ability. Prefer its
            // signed placement timing over interpreting its printed keywords.
            let ordinary = matches!(window, Window::Main(_))
                && physical.is_some_and(|(_, source)| {
                    let main_grant = read_play_spec(pack, source.definition)
                        .unwrap()
                        .and_then(|spec| spec.default)
                        .is_some_and(|grant| {
                            matches!(grant.timing, TimingRef::Named(timing) if timing.name == "own_main_priority")
                        });
                    main_grant || ["Action", "Reaction"].into_iter().all(|keyword| {
                        let mask = crate::pack_symbol(pack, "keyword", keyword).unwrap();
                        !source.keywords.contains(u8::try_from(mask).unwrap())
                    })
                });
            (
                "play_gear",
                Some(candidate.aux),
                ordinary.then_some("normal"),
                false,
            )
        }
        code if code == PriorityActionKind::PlaySpell as u16 => {
            let timing = match candidate.flags & !(SPELL_FLOW | crate::ballots::SPELL_CONCEALED) {
                0 => "normal",
                1 => "action",
                2 => "reaction",
                flags => panic!("unknown projected spell timing {flags}"),
            };
            ("play_spell", None, Some(timing), false)
        }
        code if code == PriorityActionKind::Move as u16 => {
            ("move", Some(candidate.aux), None, false)
        }
        code if code == PriorityActionKind::Hide as u16 => {
            ("hide_card", Some(candidate.aux), None, false)
        }
        code if code == PriorityActionKind::ActivateGear as u16 => (
            if activation
                .as_ref()
                .is_some_and(|spec| spec.id.value == "rules-equip")
            {
                "activate_equip"
            } else {
                "activate_ability"
            },
            None,
            None,
            false,
        ),
        code if code == PriorityActionKind::EndTurn as u16 => ("end_turn", None, None, false),
        code if code == PriorityActionKind::Pass as u16 => ("pass", None, None, false),
        code if code == RuneActionKind::Exhaust as u16 => ("tap_rune", None, None, false),
        code if code == RuneActionKind::Recycle as u16 => ("recycle_rune", None, None, false),
        LEGEND_RESOURCE_ACTION => ("activate_resource", None, None, false),
        _ => panic!("unexpected native first decision action {kind}"),
    };
    let zone_name = |raw| {
        let raw = u8::try_from(raw).unwrap();
        &zones
            .iter()
            .find(|(_, zone)| zone.0 == raw)
            .expect("known first decision destination")
            .0
    };
    let destination = destination.map(zone_name);
    let source =
        physical.map(|(id, observed)| json!([id.0 + 1, card_id(pack, observed.definition)]));
    let cost = view.priority_cost(candidate.cost_ref);
    assert!(candidate.target.is_none());
    let hiding = kind == PriorityActionKind::Hide as u16;
    let other = match kind {
        code if code == PriorityActionKind::ActivateGear as u16 => activation
            .zip(physical)
            .and_then(|(spec, (entity, _))| {
                let card = card_id(pack, spec.card);
                if spec.id.value == "rules-equip" {
                    let registers = Bindings::new();
                    let targets = TargetBindings::new();
                    let eval = EvalContext {
                        pack,
                        program: spec.program(),
                        host: duel,
                        actor,
                        source: duel.world().bind_entity(entity).unwrap(),
                        registers: &registers,
                        inputs: &registers,
                        targets: &targets,
                    };
                    let mut extra = serde_json::Map::new();
                    for payment in spec.cost.stages.iter().flat_map(|stage| &stage.payments) {
                        match payment {
                            PaymentRef::Resource { resource, amount, .. } if resource.name == "experience" => {
                                extra.insert("xp".into(), json!(eval.int(amount.index).unwrap()));
                            }
                            PaymentRef::Object { action: ObjectCostActionRef::Recycle { .. }, count: [min, max], .. } if min == max => {
                                extra.insert("equip_physical_cost".into(), json!("recycle_trash"));
                                extra.insert("count".into(), json!(min));
                            }
                            _ => {}
                        }
                    }
                    return Some(Value::Object(extra));
                }
                legacy_ability(card, spec.id.value).map(|ability| {
                    if card == "riftbound:poro-snax" {
                        let exhausts = spec
                            .cost
                            .stages
                            .iter()
                            .flat_map(|stage| &stage.payments)
                            .any(|payment| {
                                matches!(
                                    payment,
                                    PaymentRef::Object {
                                        action: ObjectCostActionRef::Exhaust,
                                        ..
                                    }
                                )
                            });
                        json!({"ability": ability, "exhaust": exhausts, "kill_cost": {"kind": "source"}})
                    } else {
                        json!({"ability": ability})
                    }
                })
            })
            .unwrap_or_else(|| json!({})),
        code if code == PriorityActionKind::Hide as u16 => json!({"battlefield": destination}),
        code if code == PriorityActionKind::PlayUnit as u16 && candidate.flags == REVEALED_UNIT => {
            json!({"hidden": true})
        }
        code if code == PriorityActionKind::PlayUnit as u16 && accelerate => {
            crate::deployment::DeploymentAcceleration::from_flags(candidate.flags)
                .and_then(crate::deployment::DeploymentAcceleration::rebated_price)
                .map_or_else(|| json!({}), |[energy, power]| {
                    json!({"accelerate_quote": {"energy": energy, "power": power}})
                })
        }
        code if code == PriorityActionKind::PlayGear as u16
            && candidate.flags & crate::ballots::GEAR_CONCEALED != 0 =>
        {
            json!({"hidden": true})
        }
        code if code == PriorityActionKind::PlaySpell as u16
            && candidate.flags & crate::ballots::SPELL_CONCEALED != 0 =>
        {
            json!({"hidden": true, "battlefield": zone_name(candidate.aux)})
        }
        code if code == PriorityActionKind::PlaySpell as u16
            && candidate.flags & SPELL_FLOW != 0 =>
        {
            json!({"flow": true})
        }
        LEGEND_RESOURCE_ACTION if candidate.aux == SpendingScope::Spell as u16 => {
            json!({"amount": 1, "domain": "any_domain", "resource": "power", "spend_scope": "spell"})
        }
        LEGEND_RESOURCE_ACTION if candidate.aux == SpendingScope::Gear as u16 => {
            json!({"amount": 1, "domain": "any_domain", "resource": "power", "spend_scope": "gear"})
        }
        LEGEND_RESOURCE_ACTION if candidate.aux == SpendingScope::Showdown as u16 => {
            json!({"amount": 1, "resource": "energy", "spend_scope": "showdown"})
        }
        LEGEND_RESOURCE_ACTION if candidate.aux == SpendingScope::Board as u16 => {
            let (_, source) = physical.expect("resource activation has a source");
            let card = &pack.cards[source.definition.0 as usize];
            let first = card.slots.start.to_native();
            let domain = (first..first + card.slots.len.to_native())
                .filter_map(|slot| read_activation_spec(pack, source.definition, slot).ok().flatten())
                .filter(|spec| matches!(spec.timing, TimingRef::ImmediateNamed(timing) if timing.name == "resource_ability"))
                .flat_map(|spec| spec.cost.stages.into_iter().flat_map(|stage| stage.payments))
                .find_map(|payment| match payment {
                    PaymentRef::Credit { resource, .. } => resource.name.strip_prefix("power_"),
                    _ => None,
                })
                .expect("signed board resource domain");
            if domain == "wild" {
                json!({"amount": 1, "domain": "any_domain"})
            } else {
                json!({"amount": 1, "domain": domain, "resource": "power"})
            }
        }
        LEGEND_RESOURCE_ACTION => panic!("unknown projected Legend scope {}", candidate.aux),
        _ => json!({}),
    };
    json!({
        "action": action,
        "source": source,
        "destination": destination.filter(|_| !hiding),
        "accelerate": accelerate,
        "energy": cost.filter(|_| !hiding).map(|cost| cost.energy),
        "power": cost.map(|cost| cost.power),
        "timing": timing,
        "other": other,
        "declaration": {},
    })
}

pub(super) fn schema(choice: ChoiceSchema) -> Value {
    match choice {
        ChoiceSchema::Option => json!(["option", 1, 1]),
        ChoiceSchema::Set { min, max } => json!(["set", min, max]),
        ChoiceSchema::Ordered { min, max } => json!(["ordered", min, max]),
        other => json!(format!("{other:?}")),
    }
}

pub(super) fn window(window: Window) -> &'static str {
    match window {
        Window::Main(_) => "main",
        Window::SpellPriority(_) => "spell_priority",
        Window::ShowdownFocus(_) => "showdown_focus",
        Window::ShowdownPriority(_) => "showdown_priority",
        Window::PlacingTriggers => "native_trigger_placement",
        Window::BetweenTurns => "between_turns",
        Window::Ended => "ended",
        Window::ReadyToResolve(_) => "ready_to_resolve",
        Window::Resolving(_) => "resolving",
        Window::CleaningUp(_) => "cleaning_up",
        Window::ResolveShowdownAttack => "resolve_showdown_attack",
        Window::FinishShowdown => "finish_showdown",
    }
}

fn first_native(
    pack: &PackView<'_>,
    entry: DuelEntry<ScriptedRng<'_>>,
    legacy: &Value,
) -> Result<Value> {
    let mut duel = Duel::from_opening(pack, entry)?;
    let zones = named_zones(duel.zones());
    let mut automatic = Vec::new();
    if duel.capture_beginning()? > 0 {
        // A single mandatory targetless trigger requires no player decision
        // to put it on the Chain. The priority that follows still belongs to its actors.
        duel.begin_trigger_placement()?;
        let rules = Triggers::from_archive(pack.body)?;
        while !duel.pending_triggers().is_empty() {
            let options: Vec<_> = duel.trigger_placement_options().collect();
            if let [index] = options[..] {
                let captured = &duel.pending_triggers()[index];
                let spec = rules.declaration(captured)?;
                if !captured.optional && !captured.payment_required && spec.targets.is_empty() {
                    let actor = captured.chooser;
                    let source = card_id(pack.body, captured.donor_definition);
                    let id = duel.place_trigger(
                        actor,
                        index,
                        Announcement {
                            accepted: true,
                            targets: TargetBindings::new(),
                            payment: None,
                        },
                    )?;
                    automatic.push(json!([source, id.map(ChainId::get)]));
                    continue;
                }
            }
            return Ok(json!({
                "window": "native_trigger_placement",
                "actor": options.first().map(|&index| seat_name(Some(duel.pending_triggers()[index].chooser))),
                "automatic": automatic,
                "pending": options.iter().map(|&index| {
                    let capture = &duel.pending_triggers()[index];
                    json!([capture.donor.entity.0 + 1, card_id(pack.body, capture.donor_definition)])
                }).collect::<Vec<_>>(),
                "world": world_zones(duel.world(), &zones, &legacy["world"]),
            }));
        }
        duel.finish_trigger_placement()?;
    } else {
        duel.finish_beginning()?;
        duel.channel(duel.turn().base_channel_limit(), 0)?;
        duel.draw_for_turn()?;
        duel.finish_draw()?;
    }

    let prompt = duel.open_priority(|_, _| RouteRule::default(), &[])?;
    let PriorityPrompt::Choice { request, actor } = prompt else {
        return Ok(json!({
            "window": window(duel.turn().priority().window()),
            "prompt": format!("{prompt:?}"),
            "automatic": automatic,
            "world": world_zones(duel.world(), &zones, &legacy["world"]),
        }));
    };
    let view = duel.observe(actor).unwrap();
    assert_eq!(view.priority_request(), Some(request));
    assert!(duel.observe(other(actor)).unwrap().candidates().is_none());
    let options: Vec<_> = view
        .candidates()
        .unwrap()
        .iter()
        .map(|candidate| normalized_native(&duel, actor, &view, &zones, candidate))
        .collect();
    let gap: Vec<_> = duel.priority_spell_gaps().iter().map(|gap| {
        let object = duel.world().resolve_entity(gap.source).unwrap();
        json!({"source": [gap.source.entity.0 + 1, card_id(pack.body, object.definition)], "reason": format!("{:?}", gap.reason)})
    }).collect();
    Ok(json!({
        "actor": seat_name(Some(actor)),
        "window": window(duel.turn().priority().window()),
        "schema": schema(view.choice_schema().unwrap()),
        "world": world_zones(duel.world(), &zones, &legacy["world"]),
        "options": options,
        "scanned_spell_gaps": gap,
        "automatic": automatic,
    }))
}

fn difference<'a>(before: &'a [Value], after: &[Value]) -> Vec<&'a Value> {
    let mut remaining: Vec<_> = after.iter().collect();
    before
        .iter()
        .filter(|&action| {
            let Some(index) = remaining.iter().position(|&other| other == action) else {
                return true;
            };
            remaining.remove(index);
            false
        })
        .collect()
}

fn missing_reason(pack: &ArchivedGamePack, native: &Value, action: &Value) -> &'static str {
    let name = action["source"][1].as_str();
    let definition = name.and_then(|name| {
        pack.cards
            .iter()
            .find(|card| pack.strings[card.card_id.to_native() as usize].as_str() == name)
    });
    if let Some(definition) = definition {
        let start = definition.slots.start.to_native() as usize;
        let slots = &pack.bytecode.slots[start..start + definition.slots.len.to_native() as usize];
        if slots
            .iter()
            .any(|slot| matches!(slot.status, ArchivedSlotStatus::Unimplemented))
        {
            return "archive_unimplemented";
        }
    }
    if let Some(gap) = native["scanned_spell_gaps"]
        .as_array()
        .and_then(|gaps| gaps.iter().find(|gap| gap["source"] == action["source"]))
    {
        return match gap["reason"].as_str() {
            Some("Declaration") => "spell_declaration",
            Some("PaymentChoice") => "spell_payment_choice",
            Some("TargetTax") => "spell_target_tax",
            _ => "spell_gap",
        };
    }
    if native["options"].as_array().is_some_and(|options| {
        options.iter().any(|option| {
            option["action"] == action["action"]
                && option["source"] == action["source"]
                && option["destination"] == action["destination"]
                && option["accelerate"] == action["accelerate"]
        })
    }) {
        return "candidate_fields";
    }
    "native_choice_gap"
}

fn record(
    pack: &ArchivedGamePack,
    archive: &str,
    original: &Value,
    native: Value,
    seed: u64,
    pair: &[String; 2],
) -> Value {
    let absent = Vec::new();
    let expected: Vec<_> = original["options"]
        .as_array()
        .unwrap_or(&absent)
        .iter()
        .map(normalized_legacy)
        .collect();
    let actual = native["options"].as_array().unwrap_or(&absent);
    let same_prompt = native["window"] == original["window"]
        && native["actor"] == original["actor"]
        && native["schema"] == original["schema"];
    let world_matches = original["world"] == native["world"];
    let (missing, extra) = if same_prompt {
        (difference(&expected, actual), difference(actual, &expected))
    } else {
        (Vec::new(), Vec::new())
    };
    let result = if native.get("error").is_some() {
        "native_error"
    } else if !same_prompt {
        "window_or_schema_mismatch"
    } else if !world_matches {
        "zone_membership_mismatch"
    } else if !missing.is_empty() || !extra.is_empty() {
        "candidate_mismatch"
    } else if expected != *actual {
        "candidate_order_mismatch"
    } else {
        "exact"
    };
    let legacy_only: Vec<_> = missing
        .into_iter()
        .map(|action| json!({"candidate": action, "reason": missing_reason(pack, &native, action)}))
        .collect();
    json!({
        "seed": seed,
        "decks": pair,
        "snapshot": SNAPSHOT,
        "legacy_release": RELEASE,
        "archive_content_sha256": archive,
        "result": result,
        "world_matches": world_matches,
        "legacy": {
            "window": original["window"],
            "actor": original["actor"],
            "schema": original["schema"],
            "options": expected,
            "facts": original["facts"],
            "world": original["world"],
        },
        "native": native,
        "legacy_only": legacy_only,
        "native_only": extra,
    })
}

fn matrix() -> usize {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let mut archive = String::with_capacity(64);
    for byte in pack.header.content_sha256 {
        write!(archive, "{byte:02x}").unwrap();
    }
    let decks = decks();
    assert_eq!(decks.len(), 36);
    let ordered: Vec<_> = decks.keys().collect();
    let path = std::env::var_os("TCG_RIFTBOUND_OPENING_ORACLE")
        .expect("run v136_opening_oracle.py with --first-decision");
    let rows = BufReader::new(fs::File::open(path).unwrap());
    let mut destination = std::env::var_os("TCG_RIFTBOUND_FIRST_DECISION_REPORT")
        .map(|path| BufWriter::new(fs::File::create_new(path).expect("use a fresh output file")));
    let mut seen = BTreeSet::new();
    let mut summary = BTreeMap::new();
    let mut missing = BTreeMap::new();
    let mut extra = BTreeMap::new();
    let mut divergences = 0;
    for (index, row) in rows.lines().enumerate() {
        let row: Value = serde_json::from_str(&row.unwrap()).unwrap();
        let pair: [String; 2] = serde_json::from_value(row["decks"].clone()).unwrap();
        let seed = row["seed"].as_u64().unwrap();
        assert_eq!(seed, index as u64 + 1);
        assert_eq!(
            [&pair[0], &pair[1]],
            [
                ordered[index / ordered.len()],
                ordered[index % ordered.len()]
            ],
        );
        assert_eq!(row["snapshot"], SNAPSHOT);
        assert_eq!(row["release"], RELEASE);
        assert!(seen.insert(pair.clone()), "duplicate pairing {pair:?}");
        assert!(
            row.get("legacy_rejection").is_none(),
            "rejected seed {seed}"
        );
        let expected = &row["first_decision"];
        let picks = expected["random"]
            .as_array()
            .expect("missing first decision tape");
        let opening = row["random"].as_array().unwrap();
        assert!(
            picks.starts_with(opening),
            "legacy opening tape changed at seed {seed}"
        );
        let tape = random_tape(&expected["random"]);
        let label = format!("{} against {} seed {seed}", pair[0], pair[1]);
        let entry = replay(
            &pack,
            [&decks[&pair[0]], &decks[&pair[1]]],
            &row,
            &tape,
            &label,
        );
        let native = first_native(&pack, entry, expected)
            .unwrap_or_else(|error| json!({"error": error.to_string()}));
        let result = record(pack.body, &archive, expected, native, seed, &pair);
        let kind = result["result"].as_str().unwrap();
        let window = expected["window"].as_str().unwrap();
        divergences += usize::from(kind != "exact");
        let count = summary
            .entry(format!("{window}/{kind}"))
            .or_insert((0, seed));
        count.0 += 1;
        for action in result["legacy_only"].as_array().unwrap() {
            let candidate = &action["candidate"];
            let group = format!(
                "{}/{}/{}",
                action["reason"].as_str().unwrap(),
                candidate["action"].as_str().unwrap_or("unnamed"),
                candidate["source"][1].as_str().unwrap_or("-"),
            );
            missing.entry(group).or_insert((0, seed)).0 += 1;
        }
        for candidate in result["native_only"].as_array().unwrap() {
            let group = format!(
                "{}/{}",
                candidate["action"].as_str().unwrap_or("unnamed"),
                candidate["source"][1].as_str().unwrap_or("-"),
            );
            extra.entry(group).or_insert((0, seed)).0 += 1;
        }
        if let Some(writer) = &mut destination {
            writeln!(writer, "{result}").unwrap();
        }
    }
    assert_eq!(seen.len(), decks.len().pow(2));
    if let Some(mut writer) = destination {
        writer.flush().unwrap();
    }
    println!(
        "{} first decisions using archive {archive}; rows use (count, first seed)",
        seen.len(),
    );
    println!("window results: {summary:?}");
    println!("legacy-only options: {missing:?}");
    println!("native-only options: {extra:?}");
    divergences
}

#[test]
#[ignore = "requires signed V136 input and writes the full diagnostic first-decision matrix"]
fn v136_tournament_first_decisions_report() {
    matrix();
}

#[test]
#[ignore = "strict first-decision parity gate using the signed V136 tournament matrix"]
fn v136_tournament_first_decisions_exact() {
    assert_eq!(matrix(), 0, "first-decision parity still has divergences");
}
