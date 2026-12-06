//! 将可逐项核对的注册式牌效转换为触发式和持续式声明。

#[path = "activations.rs"]
mod activations;
pub(super) use activations::lower_bloodharbor;
#[path = "battle_targets.rs"]
mod battle_targets;
#[path = "phases.rs"]
mod phases;

pub(super) use activations::verified_activation_token;
use serde_json::{Map, Value};

use super::{
    Unsupported,
    instructions::{lower_body, lower_body_with_targets},
    source::LegacySlot,
};
use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Effect, EventFilter, Modifier, StatOperation, StaticAbility, TargetSpec, TriggerCapture,
    },
    expr::{BoolExpr, Comparison, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::Instruction,
};

type Object = Map<String, Value>;

pub(super) fn lower_verified_registration(
    slot: &LegacySlot,
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<Effect>, Unsupported> {
    if let Some(effect) = battle_targets::lower(slot, metadata, registrations, &id)? {
        return Ok(Some(effect));
    }
    match metadata["compiler"].as_str() {
        Some("phase_observer") => phases::lower_verified_beginning(metadata, registrations, id),
        Some("buff") => super::counters::lower_peak_registration(metadata, registrations, id),
        _ => activations::lower_verified_activation(metadata, registrations, id),
    }
}

/// The old targeting host fell back to the card's selector when the ability
/// supplied none. Admit only a verified, unambiguous one-target ability.
pub(super) fn legacy_metadata_target(
    metadata: &Value,
    registrations: &[Value],
) -> Result<Option<TargetSpec>, Unsupported> {
    let count = metadata.get("target_count");
    let Some(target) = metadata.get("target_filter") else {
        return if count.is_some() {
            Err(Unsupported::new(
                "metadata.target_count",
                "registration count has no metadata selector",
            ))
        } else {
            Ok(None)
        };
    };
    let mechanism = "metadata.target_filter";
    let [registration] = registrations else {
        return Err(Unsupported::new(
            mechanism,
            "registration selector must have a single consumer",
        ));
    };
    let ability = &registration["args"];
    let event = object(&ability["event"], mechanism)?;
    let is_unit_trigger = registration["op"] == "RegisterAbility"
        && ability["kind"] == "triggered"
        && metadata["kind"] == "unit";
    let entering = event.get("kind").and_then(Value::as_str) == Some("play_card")
        && event.get("object").and_then(Value::as_str) == Some("source");
    let deathknell = is_direct_deathknell(metadata, event)
        && metadata["compiler"] == "catalog"
        && metadata["permanent_runtime_version"] == 1
        && *target == serde_json::json!({"target_kind": "unit", "controller": "enemy"})
        && count.is_none()
        && ability["then"].as_array().is_some_and(|body| {
            matches!(body.as_slice(), [step] if step["op"] == "CallRule"
                && step["args"]["rule"] == "riftbound.deal_damage"
                && step["args"]["target"] == "$target")
        });
    if !is_unit_trigger || !(entering || deathknell) {
        return Err(Unsupported::new(
            mechanism,
            "registration selector requires a verified source unit play or Deathknell trigger",
        ));
    }
    if entering {
        fields(event, &["kind", "object"], &[], mechanism)?;
    }
    if entering
        && count.is_none()
        && metadata["permanent_runtime_version"] == 1
        && metadata["timing"] == "normal"
        && metadata["hidden"] == false
        && metadata["keywords"] == serde_json::json!([])
        && metadata.get("accelerate").is_none()
        && let Some(card_type) = target["target_kind"].as_str()
        && matches!(
            (metadata["compiler"].as_str(), card_type),
            (Some("phase1"), "unit") | (Some("catalog"), "spell" | "gear")
        )
        && *target == serde_json::json!({"target_kind": card_type, "zone": "actor.trash"})
        && ability["then"]
            == serde_json::json!([{
                "op": "CallRule", "args": {"rule": "riftbound.recover_from_trash", "targets": "$target"}
            }])
    {
        // The mandatory target is declared when the host announces the trigger.
        // An empty candidate set unfinalizes the ability after the unit has played.
        return Ok(Some(TargetSpec {
            bind: "target".into(),
            count: [1, 1],
            item_filter: FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: card_type.into(),
                    },
                    FilterExpr::InZone {
                        zone: ZoneExpr::Owned {
                            zone: "trash".into(),
                            owner: PlayerExpr::Actor {},
                        },
                    },
                ],
            },
            group_constraint: None,
        }));
    }
    let used = ability["then"].as_array().is_some_and(|body| {
        body.iter().any(|instruction| {
            let args = &instruction["args"];
            match instruction["op"].as_str() {
                Some("ModifyStat") => args["targets"] == "$target",
                Some("CallRule") => match args["rule"].as_str() {
                    Some("riftbound.kill" | "riftbound.deal_damage") => args["target"] == "$target",
                    _ => false,
                },
                _ => false,
            }
        })
    });
    if !used {
        return Err(Unsupported::new(
            mechanism,
            "the trigger body does not consume the declared target",
        ));
    }
    fields(
        object(target, mechanism)?,
        &["target_kind"],
        &["location", "controller"],
        mechanism,
    )?;
    let target = lower_trigger_target(target, count, false, mechanism)?;
    if target.count != [1, 1] {
        return Err(Unsupported::new(
            "metadata.target_count",
            "the legacy registration selects exactly one target",
        ));
    }
    Ok(Some(target))
}

fn is_direct_deathknell(metadata: &Value, event: &Object) -> bool {
    let compiler = metadata["compiler"].as_str();
    let trusted = match compiler {
        Some("catalog" | "phase1") => metadata["permanent_runtime_version"] == 1,
        Some("shared_declaration") => {
            metadata["shared_declaration_version"] == 1
                && metadata["shared_declaration"].is_object()
        }
        _ => false,
    };
    trusted
        && event.len() == 3
        && event.get("kind").and_then(Value::as_str) == Some("unit_dies")
        && event.get("unit").and_then(Value::as_str) == Some("source")
        && event.get("keyword").and_then(Value::as_str) == Some("Deathknell")
        && metadata["keywords"].as_array().is_some_and(|keywords| {
            keywords
                .iter()
                .filter(|&keyword| keyword == "Deathknell")
                .count()
                == 1
        })
}

pub(super) fn lower_registration(
    metadata: &Value,
    gameplay_payload: &Value,
    instruction: &Value,
    metadata_target: Option<TargetSpec>,
    id: String,
    card: &mut CardBehaviorIR,
) -> Result<(), Unsupported> {
    let node = object(instruction, "registration")?;
    fields(node, &["op", "args"], &[], "registration")?;
    match text(node, "op", "registration")? {
        "RegisterAbility" => lower_ability(
            metadata,
            gameplay_payload,
            &node["args"],
            metadata_target,
            id,
            card,
        ),
        "RegisterInterceptor" => lower_interceptor(gameplay_payload, &node["args"], id, card),
        other => Err(Unsupported::new(
            "registration",
            format!("unknown registration {other:?}"),
        )),
    }
}

fn lower_ability(
    metadata: &Value,
    gameplay_payload: &Value,
    value: &Value,
    metadata_target: Option<TargetSpec>,
    id: String,
    card: &mut CardBehaviorIR,
) -> Result<(), Unsupported> {
    let args = object(value, "ability")?;
    fields(args, &["kind", "event", "then"], &[], "ability")?;
    let event = object(&args["event"], "ability event")?;
    let event_name = text(event, "kind", "ability event")?;
    let mechanism = format!("ability/{event_name}");
    if text(args, "kind", &mechanism)? != "triggered" {
        return Err(Unsupported::new(
            &mechanism,
            "activated registrations require the runtime activation and cost descriptor",
        ));
    }

    let kind = metadata
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            Unsupported::new(
                &mechanism,
                "the source card kind is absent from the V136 slot",
            )
        })?;
    if kind == "battlefield" && matches!(event_name, "hold" | "conquer") {
        if metadata_target.is_some() {
            return Err(Unsupported::new(
                &mechanism,
                "the verified battlefield scoring trigger has no declared target",
            ));
        }
        card.effects.push(super::permanents::lower_battlefield(
            metadata,
            &args["event"],
            &args["then"],
            id,
        )?);
        return Ok(());
    }
    let (anchor, zones) = match (event_name, kind) {
        ("play_card", "unit" | "gear") => ("object", board_zones()),
        ("move" | "unit_dies", "unit") => ("unit", board_zones()),
        ("attack" | "defend" | "hold" | "conquer", "unit") => ("unit", vec!["battlefield".into()]),
        _ => {
            return Err(Unsupported::new(
                &mechanism,
                format!("unsupported self trigger for card kind {kind:?}"),
            ));
        }
    };
    fields(
        event,
        &["kind", anchor],
        &[
            "optional_on_finalize",
            "effect_target",
            "target_count",
            "origin_kind",
            "destination_kind",
            "track_source_since",
            "requires_live_source",
            "keyword",
        ],
        &mechanism,
    )?;
    if text(event, anchor, &mechanism)? != "source" {
        return Err(Unsupported::new(
            &mechanism,
            "the trigger subject is not its source",
        ));
    }
    let deathknell = is_direct_deathknell(metadata, event);
    let printed_deathknell = event_name == "unit_dies"
        && (listed_keyword(gameplay_payload, "Deathknell").is_some()
            || metadata["keywords"]
                .as_array()
                .is_some_and(|keywords| keywords.iter().any(|keyword| keyword == "Deathknell")));
    if !deathknell && (event.contains_key("keyword") || printed_deathknell) {
        return Err(Unsupported::new(
            &mechanism,
            "the death keyword is not an audited direct printed Deathknell",
        ));
    }
    let optional = flag(event, "optional_on_finalize", &mechanism)?;
    let (from, to) = if event_name == "move" {
        (
            move_zone(event, "origin_kind", &mechanism)?,
            move_zone(event, "destination_kind", &mechanism)?,
        )
    } else if event.contains_key("origin_kind") || event.contains_key("destination_kind") {
        return Err(Unsupported::new(
            &mechanism,
            "zone direction requires a movement trigger",
        ));
    } else {
        (None, None)
    };

    let body = args["then"]
        .as_array()
        .ok_or_else(|| Unsupported::new(&mechanism, "the registered body is not a list"))?;
    if deathknell && !verified_deathknell_body(metadata, body, metadata_target.is_some()) {
        return Err(Unsupported::new(
            &mechanism,
            "the Deathknell body needs a supported capture, targeting or resolution policy",
        ));
    }
    let self_unit_play = kind == "unit" && event_name == "play_card";
    let self_unit_move = kind == "unit" && event_name == "move";
    let selector = event.get("effect_target");
    let exclude_source = selector.is_some_and(|target| target["exclude_source"] == true);
    let needs_live_source = flag(event, "requires_live_source", &mechanism)?;
    if event.contains_key("requires_live_source")
        && !(needs_live_source
            && self_unit_move
            && event
                .get("origin_kind")
                .is_some_and(|zone| zone == "battlefield")
            && event.get("destination_kind").is_none()
            && selector.is_none()
            && !optional
            && matches!(body.as_slice(), [instruction]
                if instruction["op"] == "ModifyStat"
                && instruction["args"]["targets"] == "source"
                && instruction["args"]["duration"] == "end_of_turn"
                && instruction["args"]["stat"] == "might"
                && instruction["args"]["delta"].as_i64().is_some_and(|delta| delta > 0)))
    {
        return Err(Unsupported::new(
            &mechanism,
            "live-source guarding is only verified for an untargeted self Might trigger moving from a battlefield",
        ));
    }
    if let Some(track) = event.get("track_source_since") {
        // These bodies use the captured source only for target exclusion.
        // An exact EntityRef excludes that incarnation even if the physical
        // card subsequently leaves and returns as a new object.
        let tracked_ready = self_unit_play
            && matches!(body.as_slice(), [instruction]
                if instruction["op"] == "CallRule"
                && instruction["args"]["rule"] == "riftbound.ready"
                && instruction["args"]["objects"] == "$target");
        let tracked_move_bonus = self_unit_move
            && event
                .get("destination_kind")
                .is_some_and(|zone| zone == "battlefield")
            && event.get("origin_kind").is_none()
            && selector.is_some_and(|target| {
                target["controller"] == "actor" && target["location"] == "board"
            })
            && matches!(body.as_slice(), [instruction]
                if instruction["op"] == "ModifyStat"
                && instruction["args"]["targets"] == "$target"
                && instruction["args"]["duration"] == "end_of_turn"
                && instruction["args"]["stat"] == "might");
        if track != true || !exclude_source || !(tracked_ready || tracked_move_bonus) {
            return Err(Unsupported::new(
                &mechanism,
                "source tracking is only verified for target exclusion on entering-unit ready triggers or friendly Might triggers moving to a battlefield",
            ));
        }
    }
    if (self_unit_play || self_unit_move)
        && exclude_source
        && event.get("track_source_since") != Some(&Value::Bool(true))
    {
        return Err(Unsupported::new(
            &mechanism,
            "source exclusion requires the original Board object captured by the trigger",
        ));
    }
    let targets = if let Some(target) = selector {
        vec![lower_trigger_target(
            target,
            event.get("target_count"),
            self_unit_play,
            &mechanism,
        )?]
    } else if event.contains_key("target_count") {
        return Err(Unsupported::new(
            &mechanism,
            "target bounds have no target selector",
        ));
    } else {
        metadata_target.into_iter().collect()
    };
    let body = if targets.is_empty() {
        lower_body(body)?
    } else {
        lower_body_with_targets(body, &targets)?
    };
    let body = if needs_live_source {
        // The VM's source is the original EntityRef captured on triggering.
        // V1 skips the body if that Board object has left before resolution.
        vec![Instruction::Branch {
            condition: Box::new(BoolExpr::Matches {
                entity: EntityExpr::SelfEntity {},
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        board_filter(),
                        FilterExpr::CardType {
                            card_type: "unit".into(),
                        },
                    ],
                }),
            }),
            then: body,
            otherwise: Vec::new(),
        }]
    } else {
        body
    };
    card.effects.push(Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id,
        active_zones: zones,
        event: Box::new(EventFilter {
            event: event_name.into(),
            player: None,
            subject: Some(self_filter()),
            from,
            to,
            condition: None,
            require_last_timing: false,
            completed_play: None,
        }),
        capture: if deathknell {
            TriggerCapture::SourceLastKnown
        } else {
            TriggerCapture::Current
        },
        keyword: deathknell.then(|| "Deathknell".into()),
        optional,
        chooser: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    });
    Ok(())
}

fn verified_deathknell_body(metadata: &Value, body: &[Value], targeted: bool) -> bool {
    let channel = |step: &Value| {
        step["op"] == "CallRule"
            && step["args"]["rule"] == "riftbound.channel_runes"
            && step["args"]["ready"] == false
    };
    let draw = |step: &Value| step["op"] == "Draw";
    match (body, targeted) {
        ([step], false) => channel(step) || draw(step),
        ([first, second], false) => {
            (channel(first) && draw(second))
                || (metadata["compiler"] == "shared_declaration"
                    && metadata["shared_declaration_version"] == 1
                    && metadata["shared_declaration"]["card_id"] == "riftbound:undercover-agent"
                    && metadata["shared_declaration"]["source_sha256"]
                        == "53f6059c6a0aeca775c9b51a8b73c5e82a68873f130c25e9d7eacfa1cf5f35b9"
                    && *first
                        == serde_json::json!({
                            "op":"CallRule", "args":{"rule":"riftbound.discard_from_hand", "player":"actor", "count":2}
                        })
                    && *second
                        == serde_json::json!({"op":"Draw", "args":{"player":"actor", "count":2}}))
        }
        ([step], true) => {
            step["op"] == "CallRule"
                && step["args"]["rule"] == "riftbound.deal_damage"
                && step["args"]["target"] == "$target"
        }
        _ => false,
    }
}

fn lower_trigger_target(
    value: &Value,
    count: Option<&Value>,
    allow_might_limit: bool,
    mechanism: &str,
) -> Result<TargetSpec, Unsupported> {
    let target = object(value, mechanism)?;
    let mut optional = vec!["controller", "location", "exclude_source", "tag"];
    if allow_might_limit {
        optional.push("max_might");
    }
    fields(target, &["target_kind"], &optional, mechanism)?;
    if text(target, "target_kind", mechanism)? != "unit" {
        return Err(Unsupported::new(
            mechanism,
            "only the ordinary unit target window is covered",
        ));
    }
    let count = if let Some(count) = count {
        serde_json::from_value::<[u16; 2]>(count.clone()).map_err(|_| {
            Unsupported::new(
                mechanism,
                "target_count is not a pair of nonnegative counts",
            )
        })?
    } else {
        [1, 1]
    };
    if count[0] > count[1] || count[1] == 0 {
        return Err(Unsupported::new(mechanism, "target count range is invalid"));
    }
    let location = optional_text(target, "location", mechanism)?.unwrap_or("board");
    let zone = match location {
        "board" => board_filter(),
        "battlefield" => zone_kind("battlefield"),
        other => {
            return Err(Unsupported::new(
                mechanism,
                format!("target location {other:?} needs the event's captured zone"),
            ));
        }
    };
    let mut filters = vec![
        zone,
        FilterExpr::CardType {
            card_type: "unit".into(),
        },
    ];
    match optional_text(target, "controller", mechanism)?.unwrap_or("any") {
        "any" => {}
        "actor" => filters.push(FilterExpr::ControlledBy {
            player: PlayerExpr::Actor {},
        }),
        "enemy" => filters.push(FilterExpr::ControlledBy {
            player: PlayerExpr::Opponent {
                player: Box::new(PlayerExpr::Actor {}),
            },
        }),
        other => {
            return Err(Unsupported::new(
                mechanism,
                format!("unsupported target controller {other:?}"),
            ));
        }
    }
    if flag(target, "exclude_source", mechanism)? {
        filters.push(exclude_self());
    }
    if let Some(tag) = optional_text(target, "tag", mechanism)? {
        filters.push(FilterExpr::Trait {
            trait_name: tag.into(),
        });
    }
    if let Some(limit) = target.get("max_might") {
        let value = integer(limit, mechanism)?;
        if value < 0 {
            return Err(Unsupported::new(
                mechanism,
                "maximum target Might must be nonnegative",
            ));
        }
        filters.push(FilterExpr::Compare {
            comparison: Comparison::LessOrEqual {},
            left: IntExpr::DerivedStat {
                entity: EntityExpr::CurrentTarget {},
                stat: "might".into(),
            },
            right: IntExpr::Constant { value },
        });
    }
    Ok(TargetSpec {
        bind: "target".into(),
        count,
        item_filter: FilterExpr::All { filters },
        group_constraint: None,
    })
}

fn lower_interceptor(
    gameplay_payload: &Value,
    value: &Value,
    id: String,
    card: &mut CardBehaviorIR,
) -> Result<(), Unsupported> {
    let args = object(value, "interceptor")?;
    let event = text(args, "event", "interceptor")?;
    let mechanism = format!("interceptor/{event}");
    if text(args, "source", &mechanism)? != "source" {
        return Err(Unsupported::new(
            &mechanism,
            "the interceptor refers to another source",
        ));
    }
    match event {
        "riftbound.keyword_query" => {
            check_base_keyword_interceptor(gameplay_payload, args, &mechanism)
        }
        "riftbound.continuous_query" => {
            let ability = lower_continuous(gameplay_payload, args, id, &mechanism)?;
            card.static_abilities.push(ability);
            Ok(())
        }
        _ => Err(Unsupported::new(
            &mechanism,
            "the interceptor has no verified generic projection",
        )),
    }
}

fn check_base_keyword_interceptor(
    gameplay_payload: &Value,
    args: &Object,
    mechanism: &str,
) -> Result<(), Unsupported> {
    fields(
        args,
        &["event", "source", "condition", "modify"],
        &[],
        mechanism,
    )?;
    let condition = object(&args["condition"], mechanism)?;
    fields(condition, &["target"], &[], mechanism)?;
    if text(condition, "target", mechanism)? != "source" {
        return Err(Unsupported::new(
            mechanism,
            "the keyword interceptor is not an unconditional self keyword",
        ));
    }
    let modify = object(&args["modify"], mechanism)?;
    fields(modify, &["add_keywords"], &[], mechanism)?;
    let keywords = modify["add_keywords"]
        .as_array()
        .ok_or_else(|| Unsupported::new(mechanism, "keyword grants are not a list"))?;
    for keyword in keywords {
        let (name, value) = keyword_value(keyword, mechanism)?;
        if !base_keyword_covers(gameplay_payload, name, value) {
            return Err(Unsupported::new(
                format!("{mechanism}/{name}"),
                "the snapshot does not establish the same printed keyword and parameter",
            ));
        }
    }
    // These printed keywords are read from the snapshot, so no duplicate modifier is emitted.
    Ok(())
}

fn base_keyword_covers(payload: &Value, name: &str, value: Option<i32>) -> bool {
    let Some(occurrences) = listed_keyword(payload, name)
        .and_then(|keyword| keyword.get("occurrences"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    let rules = occurrences.iter().filter(|entry| entry["slot"] == "rules");
    let bare_keyword = rules.clone().any(|entry| {
        entry["parameters"].is_null() && entry.get("argument").and_then(Value::as_str) == Some("")
    });
    let mut explicit = rules.filter_map(|entry| {
        (entry["parameters"]["kind"] == "amount")
            .then(|| entry["parameters"]["value"].as_i64())
            .flatten()
    });
    match (value, explicit.next()) {
        (Some(expected), Some(amount)) => {
            amount == i64::from(expected) && explicit.all(|amount| amount == i64::from(expected))
        }
        (Some(1), None) => {
            bare_keyword && matches!(name, "Assault" | "Deflect" | "Disarm" | "Hunt" | "Shield")
        }
        (None, None) => bare_keyword,
        _ => false,
    }
}

fn listed_keyword<'a>(payload: &'a Value, name: &str) -> Option<&'a Value> {
    payload.get("keywords")?.as_array()?.iter().find(|keyword| {
        keyword.get("name").and_then(Value::as_str) == Some(name)
            && keyword.get("source_listed").and_then(Value::as_bool) == Some(true)
    })
}

fn lower_continuous(
    gameplay_payload: &Value,
    args: &Object,
    id: String,
    mechanism: &str,
) -> Result<StaticAbility, Unsupported> {
    fields(
        args,
        &["event", "rule", "source", "parameters"],
        &[],
        mechanism,
    )?;
    if text(args, "rule", mechanism)? != "riftbound.continuous_query" {
        return Err(Unsupported::new(
            mechanism,
            "unexpected continuous query handler",
        ));
    }
    let parameters = object(&args["parameters"], mechanism)?;
    fields(parameters, &["spec"], &[], mechanism)?;
    let spec = object(&parameters["spec"], mechanism)?;
    fields(spec, &["source_kind", "target", "effect"], &[], mechanism)?;

    let source_kind = text(spec, "source_kind", mechanism)?;
    let mut active_zones = match source_kind {
        "unit" | "gear" => board_zones(),
        "legend" => vec!["legend".into()],
        _ => {
            return Err(Unsupported::new(
                mechanism,
                format!("source kind {source_kind:?} needs a mapped continuous-effect origin"),
            ));
        }
    };

    let target = object(&spec["target"], mechanism)?;
    fields(
        target,
        &["relation", "location"],
        &["object_kind", "keyword", "token", "champion", "tag"],
        mechanism,
    )?;
    let relation = text(target, "relation", mechanism)?;
    let object_kind = optional_text(target, "object_kind", mechanism)?.unwrap_or("unit");
    if !matches!(object_kind, "unit" | "gear") {
        return Err(Unsupported::new(
            mechanism,
            format!("unsupported continuous object kind {object_kind:?}"),
        ));
    }
    let mut filters = vec![FilterExpr::CardType {
        card_type: object_kind.into(),
    }];
    match relation {
        "self" => filters.push(self_filter()),
        "friendly" | "other_friendly" => {
            filters.push(FilterExpr::ControlledBy {
                player: PlayerExpr::Controller {
                    entity: EntityExpr::SelfEntity {},
                },
            });
            if relation == "other_friendly" {
                filters.push(exclude_self());
            }
        }
        "any" => {}
        other => {
            return Err(Unsupported::new(
                mechanism,
                format!("unknown relation {other:?}"),
            ));
        }
    }
    match text(target, "location", mechanism)? {
        "board" => filters.push(board_filter()),
        "source" => filters.push(source_zone()),
        "source_battlefield" if source_kind != "legend" => {
            active_zones = vec!["battlefield".into()];
            filters.push(source_zone());
        }
        other => {
            return Err(Unsupported::new(
                mechanism,
                format!("unsupported continuous location {other:?}"),
            ));
        }
    }
    if let Some(keyword) = optional_text(target, "keyword", mechanism)? {
        filters.push(FilterExpr::Keyword {
            keyword: keyword.into(),
        });
    }
    if let Some(tag) = optional_text(target, "tag", mechanism)? {
        filters.push(FilterExpr::Trait {
            trait_name: tag.into(),
        });
    }
    for trait_name in ["token", "champion"] {
        if flag(target, trait_name, mechanism)? {
            filters.push(FilterExpr::Trait {
                trait_name: trait_name.into(),
            });
        }
    }

    let effect = object(&spec["effect"], mechanism)?;
    let (layer, modifier) = match (effect.len(), effect.keys().next().map(String::as_str)) {
        (1, Some("might")) => (
            "add_might",
            Modifier::Stat {
                stat: "might".into(),
                operation: StatOperation::Add {},
                amount: IntExpr::Constant {
                    value: integer(&effect["might"], mechanism)?,
                },
            },
        ),
        (1, Some("keyword")) => {
            let (name, value) = keyword_value(&effect["keyword"], mechanism)?;
            if source_kind == object_kind
                && relation != "other_friendly"
                && listed_keyword(gameplay_payload, name).is_some()
            {
                return Err(Unsupported::new(
                    mechanism,
                    "self-inclusive keyword grant overlaps a printed snapshot keyword",
                ));
            }
            (
                "keywords",
                Modifier::AddKeyword {
                    keyword: name.into(),
                    argument: value.map(|value| IntExpr::Constant { value }),
                },
            )
        }
        _ => {
            return Err(Unsupported::new(
                mechanism,
                "unsupported continuous effect descriptor",
            ));
        }
    };
    Ok(StaticAbility {
        id,
        active_zones,
        filter: FilterExpr::All { filters },
        condition: None,
        layer: layer.into(),
        modifiers: vec![modifier],
    })
}

fn keyword_value<'a>(
    value: &'a Value,
    mechanism: &str,
) -> Result<(&'a str, Option<i32>), Unsupported> {
    let keyword = object(value, mechanism)?;
    fields(keyword, &["name"], &["value"], mechanism)?;
    Ok((
        text(keyword, "name", mechanism)?,
        keyword
            .get("value")
            .map(|value| integer(value, mechanism))
            .transpose()?,
    ))
}

fn move_zone(event: &Object, key: &str, mechanism: &str) -> Result<Option<ZoneExpr>, Unsupported> {
    optional_text(event, key, mechanism)?
        .map(|zone| {
            if zone == "battlefield" {
                Ok(ZoneExpr::ZoneKind { zone: zone.into() })
            } else {
                Err(Unsupported::new(
                    mechanism,
                    format!("unrecognized move zone {zone:?}"),
                ))
            }
        })
        .transpose()
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board_filter() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone_kind("base"), zone_kind("battlefield")],
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn self_filter() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn exclude_self() -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(self_filter()),
    }
}

fn source_zone() -> FilterExpr {
    FilterExpr::InZone {
        zone: ZoneExpr::EntityZone {
            entity: EntityExpr::SelfEntity {},
        },
    }
}

fn object<'a>(value: &'a Value, mechanism: &str) -> Result<&'a Object, Unsupported> {
    value
        .as_object()
        .ok_or_else(|| Unsupported::new(mechanism, "expected an object"))
}

fn fields(
    object: &Object,
    required: &[&str],
    optional: &[&str],
    mechanism: &str,
) -> Result<(), Unsupported> {
    if let Some(key) = required.iter().find(|key| !object.contains_key(**key)) {
        return Err(Unsupported::new(
            mechanism,
            format!("missing field {key:?}"),
        ));
    }
    if let Some(key) = object
        .keys()
        .find(|key| !required.contains(&key.as_str()) && !optional.contains(&key.as_str()))
    {
        return Err(Unsupported::new(
            mechanism,
            format!("unsupported field {key:?}"),
        ));
    }
    Ok(())
}

fn text<'a>(object: &'a Object, key: &str, mechanism: &str) -> Result<&'a str, Unsupported> {
    optional_text(object, key, mechanism)?
        .ok_or_else(|| Unsupported::new(mechanism, format!("missing string field {key:?}")))
}

fn optional_text<'a>(
    object: &'a Object,
    key: &str,
    mechanism: &str,
) -> Result<Option<&'a str>, Unsupported> {
    object
        .get(key)
        .map(|value| {
            value.as_str().ok_or_else(|| {
                Unsupported::new(mechanism, format!("field {key:?} is not a string"))
            })
        })
        .transpose()
}

fn flag(object: &Object, key: &str, mechanism: &str) -> Result<bool, Unsupported> {
    object
        .get(key)
        .map(|value| {
            value.as_bool().ok_or_else(|| {
                Unsupported::new(mechanism, format!("field {key:?} is not a boolean"))
            })
        })
        .transpose()
        .map(|value| value.unwrap_or(false))
}

fn integer(value: &Value, mechanism: &str) -> Result<i32, Unsupported> {
    value
        .as_i64()
        .and_then(|value| i32::try_from(value).ok())
        .ok_or_else(|| Unsupported::new(mechanism, "expected a signed 32-bit integer"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::{lower_slot, source::LegacySlot};
    use super::*;

    fn triggered(event: Value, body: Value) -> Value {
        json!({"op": "RegisterAbility", "args": {"kind": "triggered", "event": event, "then": body}})
    }

    fn entering_unit() -> Value {
        json!({"kind": "play_card", "object": "source"})
    }

    fn metadata() -> Value {
        json!({"kind": "unit", "hidden": false, "timing": "normal"})
    }

    fn lower(metadata: Value, instructions: Vec<Value>) -> Result<CardBehaviorIR, Unsupported> {
        let slot = LegacySlot {
            card_id: "riftbound:probe".into(),
            instructions,
            metadata,
            program_sha256: None,
            revision_id: String::new(),
            slot: "rules".into(),
            source_text: String::new(),
            status: "executable".into(),
        };
        let mut card = CardBehaviorIR {
            card: slot.card_id.clone(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        lower_slot(&slot, &json!({}), &Default::default(), &mut card)?;
        Ok(card)
    }

    #[test]
    fn one_target_entering_ability_consumes_legacy_selector_from_metadata() {
        let mut metadata = metadata();
        metadata["target_filter"] =
            json!({"target_kind": "unit", "location": "battlefield", "controller": "enemy"});
        let registration = triggered(
            entering_unit(),
            json!([{
                "op": "CallRule", "args": {"rule": "riftbound.deal_damage", "target": "$target", "amount": 6}
            }]),
        );
        let card = lower(metadata.clone(), vec![registration.clone()]).unwrap();
        assert!(card.play.is_none());
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
        assert_eq!(effect["targets"][0]["count"], json!([1, 1]));
        let filters = &effect["targets"][0]["item_filter"]["filters"];
        assert_eq!(filters[0]["zone"], "battlefield");
        assert_eq!(filters[2]["player"]["kind"], "opponent");
        assert_eq!(effect["body"][0]["entities"]["bind"], "target");
        assert_eq!(effect["body"][0]["body"][0]["intent"]["amount"]["value"], 6);

        let ambiguous = lower(
            metadata.clone(),
            vec![registration.clone(), registration.clone()],
        )
        .unwrap_err();
        assert_eq!(ambiguous.mechanism, "metadata.target_filter");
        let mut conflict = registration.clone();
        conflict["args"]["event"]["effect_target"] = json!({"target_kind": "unit"});
        assert_eq!(
            lower(metadata.clone(), vec![conflict])
                .unwrap_err()
                .mechanism,
            "metadata.target_filter"
        );
        let unconsumed = triggered(
            entering_unit(),
            json!([{"op": "Draw", "args": {"count": 1}}]),
        );
        assert!(
            lower(metadata.clone(), vec![unconsumed])
                .unwrap_err()
                .detail
                .contains("does not consume")
        );
        metadata["target_count"] = json!([0, 1]);
        assert_eq!(
            lower(metadata, vec![registration]).unwrap_err().mechanism,
            "metadata.target_count"
        );
    }

    #[test]
    fn entering_trash_recovery_declares_one_target_and_moves_it_to_its_owners_hand() {
        let registration = triggered(
            entering_unit(),
            json!([{
                "op":"CallRule", "args":{"rule":"riftbound.recover_from_trash", "targets":"$target"}
            }]),
        );
        for (compiler, card_type) in [
            ("phase1", "unit"),
            ("catalog", "spell"),
            ("catalog", "gear"),
        ] {
            let mut metadata = metadata();
            metadata["compiler"] = json!(compiler);
            metadata["permanent_runtime_version"] = json!(1);
            metadata["keywords"] = json!([]);
            metadata["target_filter"] = json!({"target_kind":card_type,"zone":"actor.trash"});
            let card = lower(metadata.clone(), vec![registration.clone()]).unwrap();
            assert!(card.play.is_none());
            let effect = serde_json::to_value(&card.effects[0]).unwrap();
            assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
            assert_eq!(effect["optional"], false);
            let target = &effect["targets"][0];
            assert_eq!(target["count"], json!([1, 1]));
            assert_eq!(
                target["item_filter"]["filters"],
                json!([
                    {"kind":"card_type","card_type":card_type},
                    {"kind":"in_zone","zone":{"kind":"owned","zone":"trash","owner":{"kind":"actor"}}}
                ])
            );
            let branch = &effect["body"][0];
            assert_eq!(branch["condition"]["left"]["entities"]["bind"], "target");
            assert_eq!(branch["else"], json!([]));
            let movement = &branch["then"][0]["intent"];
            assert_eq!(movement["kind"], "move_to_owner");
            assert_eq!(movement["zone"], "hand");
            assert_eq!(movement["cards"]["bind"], "target");

            let mut wrong_zone = metadata.clone();
            wrong_zone["target_filter"]["zone"] = json!("trashes");
            assert!(lower(wrong_zone, vec![registration.clone()]).is_err());
            let mut wrong_count = metadata.clone();
            wrong_count["target_count"] = json!([0, 1]);
            assert!(lower(wrong_count, vec![registration.clone()]).is_err());
            let mut wrong_selector = registration.clone();
            wrong_selector["args"]["then"][0]["args"]["targets"] = json!("source");
            assert!(lower(metadata, vec![wrong_selector]).is_err());
        }
    }

    #[test]
    fn inline_might_limit_uses_the_current_target_and_original_source_exclusion_is_scoped() {
        let mut event = entering_unit();
        event["effect_target"] = json!({"target_kind": "unit", "location": "board", "controller": "enemy", "max_might": 3});
        let kill =
            json!([{"op": "CallRule", "args": {"rule": "riftbound.kill", "target": "$target"}}]);
        let card = lower(metadata(), vec![triggered(event.clone(), kill.clone())]).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        let filters = effect["targets"][0]["item_filter"]["filters"]
            .as_array()
            .unwrap();
        let limit = filters.last().unwrap();
        assert_eq!(limit["comparison"]["kind"], "less_or_equal");
        assert_eq!(limit["left"]["entity"]["kind"], "current_target");
        assert_eq!(limit["left"]["stat"], "might");
        assert_eq!(limit["right"]["value"], 3);
        event["effect_target"]["max_might"] = json!(-1);
        assert!(lower(metadata(), vec![triggered(event, kill.clone())]).is_err());

        let mut event = entering_unit();
        event["effect_target"] = json!({"target_kind": "unit", "location": "board", "controller": "actor", "tag": "Mech", "exclude_source": true});
        let ready =
            json!([{"op": "CallRule", "args": {"rule": "riftbound.ready", "objects": "$target"}}]);
        assert!(lower(metadata(), vec![triggered(event.clone(), ready.clone())]).is_err());
        event["track_source_since"] = json!(true);
        let card = lower(metadata(), vec![triggered(event.clone(), ready)]).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        let filters = &effect["targets"][0]["item_filter"]["filters"];
        assert_eq!(filters[3]["filter"]["entity"]["kind"], "self");
        assert_eq!(filters[4]["trait_name"], "Mech");
        assert_eq!(
            effect["body"][0]["body"][0]["intent"]["orientation"],
            "ready"
        );
        assert!(
            lower(metadata(), vec![triggered(event, kill)])
                .unwrap_err()
                .detail
                .contains("source tracking")
        );
    }

    #[test]
    fn captured_move_bonus_retains_destination_kind_and_original_object_exclusion() {
        let mut event = json!({
            "kind": "move", "unit": "source", "destination_kind": "battlefield",
            "track_source_since": true,
            "effect_target": {"target_kind": "unit", "location": "board", "controller": "actor", "exclude_source": true}
        });
        let body = json!([{"op": "ModifyStat", "args": {"delta": 1, "duration": "end_of_turn", "stat": "might", "targets": "$target"}}]);
        let card = lower(metadata(), vec![triggered(event.clone(), body.clone())]).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(effect["event"]["event"], "move");
        assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
        assert!(effect["event"]["from"].is_null());
        assert_eq!(
            effect["event"]["to"],
            json!({"kind": "zone_kind", "zone": "battlefield"})
        );
        let filters = &effect["targets"][0]["item_filter"]["filters"];
        assert_eq!(filters[2]["player"]["kind"], "actor");
        assert_eq!(filters[3]["filter"]["entity"]["kind"], "self");
        assert_eq!(
            effect["body"][0]["body"][0]["intent"]["duration"]["kind"],
            "until_end_of_turn"
        );

        event["effect_target"]["controller"] = json!("enemy");
        assert!(
            lower(metadata(), vec![triggered(event, body)])
                .unwrap_err()
                .detail
                .contains("source tracking")
        );
    }

    #[test]
    fn battlefield_departure_guards_the_captured_unit_at_resolution() {
        let mut event = json!({
            "kind": "move", "unit": "source", "origin_kind": "battlefield", "requires_live_source": true
        });
        let body = json!([{"op": "ModifyStat", "args": {
            "delta": 2, "duration": "end_of_turn", "stat": "might", "targets": "source"
        }}]);
        let card = lower(metadata(), vec![triggered(event.clone(), body.clone())]).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
        assert_eq!(effect["event"]["from"]["zone"], "battlefield");
        assert!(effect["event"]["to"].is_null());
        assert!(effect["condition"].is_null());
        let branch = &effect["body"][0];
        assert_eq!(branch["op"], "branch");
        assert_eq!(branch["condition"]["kind"], "matches");
        assert_eq!(branch["condition"]["entity"]["kind"], "self");
        let filters = &branch["condition"]["filter"]["filters"];
        assert_eq!(filters[0]["filters"][0]["zone"], "base");
        assert_eq!(filters[0]["filters"][1]["zone"], "battlefield");
        assert_eq!(filters[1]["card_type"], "unit");
        assert_eq!(
            branch["then"][0]["intent"]["modifier"]["amount"]["value"],
            2
        );
        assert_eq!(branch["else"], json!([]));

        event["requires_live_source"] = json!(false);
        assert_eq!(
            lower(metadata(), vec![triggered(event.clone(), body.clone())])
                .unwrap_err()
                .mechanism,
            "ability/move"
        );
        event["requires_live_source"] = json!(true);
        event["destination_kind"] = json!("base");
        assert_eq!(
            lower(metadata(), vec![triggered(event, body)])
                .unwrap_err()
                .mechanism,
            "ability/move"
        );
    }

    #[test]
    fn direct_deathknell_preserves_the_signed_keyword_and_capture_mode() {
        let mut metadata = metadata();
        metadata["compiler"] = json!("phase1");
        metadata["permanent_runtime_version"] = json!(1);
        metadata["keywords"] = json!(["Deathknell"]);
        let mut event = json!({"kind": "unit_dies", "unit": "source", "keyword": "Deathknell"});
        let body = json!([{"op": "CallRule", "args": {"rule": "riftbound.channel_runes", "player": "actor", "count": 1, "ready": false}}]);
        let card = lower(
            metadata.clone(),
            vec![triggered(event.clone(), body.clone())],
        )
        .unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["capture"], "source_last_known");
        assert_eq!(effect["keyword"], "Deathknell");
        assert_eq!(effect["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(effect["event"]["event"], "unit_dies");
        assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
        let channel = &effect["body"][0]["intent"];
        assert_eq!(channel["kind"], "move_prefix");
        assert_eq!(channel["orientation"], "exhausted");
        assert_eq!(channel["from"]["zone"], "rune_deck");
        assert_eq!(channel["from"]["owner"]["kind"], "actor");
        assert_eq!(channel["to"]["zone"], "runes");
        assert_eq!(channel["to"]["owner"]["kind"], "actor");

        event["requires_empowered"] = json!(true);
        assert!(
            lower(
                metadata.clone(),
                vec![triggered(event.clone(), body.clone())]
            )
            .is_err()
        );
        event.as_object_mut().unwrap().remove("requires_empowered");
        metadata["permanent_runtime_version"] = json!(2);
        assert_eq!(
            lower(metadata, vec![triggered(event, body)])
                .unwrap_err()
                .mechanism,
            "ability/unit_dies"
        );

        let current = lower(
            self::metadata(),
            vec![triggered(
                entering_unit(),
                json!([{"op": "Draw", "args": {"count": 1}}]),
            )],
        )
        .unwrap();
        let current = serde_json::to_value(&current.effects[0]).unwrap();
        assert!(current.get("capture").is_none());
        assert!(current.get("keyword").is_none());
    }

    #[test]
    fn direct_deathknell_uses_only_the_audited_target_fallback() {
        let mut metadata = metadata();
        metadata["compiler"] = json!("catalog");
        metadata["permanent_runtime_version"] = json!(1);
        metadata["keywords"] = json!(["Deathknell"]);
        metadata["target_filter"] = json!({"target_kind": "unit", "controller": "enemy"});
        let event = json!({"kind": "unit_dies", "unit": "source", "keyword": "Deathknell"});
        let body = json!([{"op": "CallRule", "args": {"rule": "riftbound.deal_damage", "amount": 4, "target": "$target"}}]);
        let registration = triggered(event, body);
        let card = lower(metadata.clone(), vec![registration.clone()]).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["targets"][0]["count"], json!([1, 1]));
        assert_eq!(
            effect["targets"][0]["item_filter"]["filters"][2]["player"]["kind"],
            "opponent"
        );
        assert_eq!(
            effect["body"][0]["body"][0]["intent"]["kind"],
            "deal_damage"
        );
        assert_eq!(
            effect["body"][0]["body"][0]["intent"]["source"]["kind"],
            "self"
        );
        metadata["target_filter"]["location"] = json!("battlefield");
        assert_eq!(
            lower(metadata, vec![registration]).unwrap_err().mechanism,
            "metadata.target_filter"
        );
    }

    #[test]
    fn signed_deathknell_discards_privately_then_draws_even_for_an_empty_hand() {
        let mut metadata = metadata();
        metadata["compiler"] = json!("shared_declaration");
        metadata["shared_declaration_version"] = json!(1);
        metadata["keywords"] = json!(["Deathknell"]);
        metadata["shared_declaration"] = json!({
            "card_id":"riftbound:undercover-agent",
            "source_sha256":"53f6059c6a0aeca775c9b51a8b73c5e82a68873f130c25e9d7eacfa1cf5f35b9"
        });
        let registration = triggered(
            json!({"kind":"unit_dies", "unit":"source", "keyword":"Deathknell"}),
            json!([
                {"op":"CallRule", "args":{"rule":"riftbound.discard_from_hand", "player":"actor", "count":2}},
                {"op":"Draw", "args":{"player":"actor", "count":2}}
            ]),
        );
        let card = lower(metadata.clone(), vec![registration.clone()]).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["capture"], "source_last_known");
        assert_eq!(effect["event"]["event"], "unit_dies");
        assert_eq!(effect["body"][0]["else"][0]["else"], json!([]));
        assert_eq!(effect["body"][1]["intent"]["kind"], "draw");
        assert_eq!(effect["body"][1]["intent"]["count"]["value"], 2);

        let mut altered = registration.clone();
        altered["args"]["then"][1]["args"]["count"] = json!(1);
        assert!(lower(metadata.clone(), vec![altered]).is_err());
        metadata["shared_declaration"]["card_id"] = json!("riftbound:other");
        assert!(lower(metadata, vec![registration]).is_err());
    }
}
