use serde_json::Value;

use super::{Unsupported, source::LegacySlot};
use crate::ir::validation::SymbolListProjection;

/// 候选包会把快照中的关键词投影为自身关键词，导出前先用旧槽正文校验。
pub(super) fn check(
    payload: &Value,
    slots: &[&LegacySlot],
    has_flow_route: bool,
    has_hidden_route: bool,
    projection: Option<&SymbolListProjection>,
    attachment_keywords: &[&str],
) -> Result<(), Unsupported> {
    let keywords = match payload.get("keywords") {
        None => &[][..],
        Some(Value::Array(keywords)) => keywords.as_slice(),
        _ => {
            return Err(Unsupported::new(
                "snapshot_keyword.shape",
                "expected a list of snapshot keywords",
            ));
        }
    };
    let mut reaction = false;
    let card_id = slots.first().map_or("", |slot| slot.card_id.as_str());
    let signed_ambush = slots
        .iter()
        .any(|slot| super::reviewed_ambush::verifies_route(slot, payload));
    for keyword in keywords {
        let name = keyword["name"]
            .as_str()
            .ok_or_else(|| Unsupported::new("snapshot_keyword.shape", "expected a keyword name"))?;
        let permission = match name {
            "Ambush" if !signed_ambush => Some((
                "play_permission.ambush",
                "Ambush requires a reactive play route limited to battlefields containing your units",
            )),
            "Hidden"
                if !has_hidden_route
                    && !slots.iter().any(|slot| {
                        super::reviewed_play_phase::mentions(slot, payload).contains(&name)
                    }) =>
            {
                Some((
                    "play_permission.hidden",
                    "Hidden requires a distinct play route",
                ))
            }
            "Flow" if !has_flow_route => Some((
                "play_permission.flow",
                "Flow requires its printed alternative cost and owner-directed exit",
            )),
            _ => None,
        };
        if let Some((mechanism, detail)) = permission {
            return Err(Unsupported::new(mechanism, detail));
        }
        let printed_as_intrinsic = has_intrinsic_heading(keyword, name, slots)
            || (signed_ambush && matches!(name, "Ambush" | "Reaction"))
            || (name == "Reaction" && super::attachments::verifies_quick_draw(slots, payload))
            || super::attachments::verifies_static_composition(slots, payload, name)
            || slots.iter().any(|slot| {
                super::ready_entry::verifies_intrinsic(slot, payload, name)
                    || super::combat_keywords::verifies_intrinsic(slot, payload, name)
                    || super::resource_gear::verifies_intrinsic(slot, payload, name)
                    || super::resource_permanents::verifies_intrinsic(slot, payload, name)
                    || super::repeat::verifies_intrinsic(slot, payload, name)
                    || super::repeat_extra::verifies_intrinsic(slot, payload, name)
                    || super::experience::level::verifies_intrinsic(slot, payload, name)
                    || super::modal_spells::verifies_intrinsic(slot, payload, name)
                    || super::token_composition::verifies_intrinsic(slot, payload, name)
                    || super::hunt_batch::verifies_intrinsic(slot, payload, name)
                    || super::board_activations_extra::verifies_intrinsic(slot, payload, name)
                    || super::hidden_receipt::verifies_intrinsic(slot, payload, name)
                    || super::entry_discounts::verifies_intrinsic(slot, payload, name)
                    || super::legion::verifies_intrinsic(slot, payload, name)
                    || super::empower::verifies_intrinsic(slot, payload, name)
                    || super::reviewed_board_effects::verifies_vision(slot, payload, name)
                    || super::reviewed_score_and_entry::verifies_intrinsic(slot, payload, name)
                    || super::reviewed_control::verifies_intrinsic(slot, payload, name)
                    || super::reviewed_death_sites::verifies_intrinsic(slot, payload, name)
                    || super::reviewed_gear_receipts::verifies_intrinsic(slot, payload, name)
                    || super::reviewed_hand_visibility::verifies_intrinsic(slot, payload, name)
                    || super::reviewed_legend_resources::verifies_intrinsic(slot, payload, name)
                    || super::temporary_tokens::verifies_intrinsic(slot, payload, name)
            });
        let scoped_reference = slots.iter().any(|slot| {
            super::battlefield_static::verified_mentions(slot, payload).contains(&name)
                || super::experience::activations::verified_mentions(slot, payload).contains(&name)
                || super::board_activations::verified_mentions(slot, payload).contains(&name)
                || super::trigger_fees::verified_mentions(slot, payload).contains(&name)
                || super::token_composition::verified_mentions(slot, payload).contains(&name)
                || super::temporary_tokens::verified_mentions(slot, payload).contains(&name)
                || super::phase_predicates::verified_mentions(slot, payload).contains(&name)
                || super::accelerate_composition::verified_mentions(slot, payload).contains(&name)
                || super::hunt_batch::verified_mentions(slot, payload).contains(&name)
                || super::board_activations_extra::verified_mentions(slot, payload).contains(&name)
                || super::hidden_followups::verified_mentions(slot, payload).contains(&name)
                || super::hidden_receipt::verified_mentions(slot, payload).contains(&name)
                || super::empower::verified_mentions(slot, payload).contains(&name)
                || super::reviewed_board_effects::mentions(slot, payload).contains(&name)
                || super::reviewed_board_abilities::mentions(slot, payload).contains(&name)
                || super::reviewed_board_operations::mentions(slot, payload).contains(&name)
                || super::reviewed_bashful::mentions(slot, payload).contains(&name)
                || super::reviewed_burn::mentions(slot, payload).contains(&name)
                || super::reviewed_checked_costs::mentions(slot, payload).contains(&name)
                || super::reviewed_deploy_gear::mentions(slot, payload).contains(&name)
                || super::reviewed_play_phase::mentions(slot, payload).contains(&name)
                || super::reviewed_prefix_observations::mentions(slot, payload).contains(&name)
                || super::reviewed_score_and_entry::mentions(slot, payload).contains(&name)
                || super::reviewed_source_routes::mentions(slot, payload).contains(&name)
                || super::reviewed_gear_receipts::mentions(slot, payload).contains(&name)
                || super::reviewed_stun::mentions(slot, payload).contains(&name)
        });
        let excluded = projection
            .is_some_and(|projection| projection.excludes(card_id, payload, keyword, name));
        let attachment_grant = attachment_keywords.contains(&name);
        if (attachment_grant || scoped_reference) && !excluded {
            return Err(Unsupported::new(
                "snapshot_keyword.attachment_projection",
                "a reference to another object's keyword cannot be assigned to its source",
            ));
        }
        if excluded {
            if printed_as_intrinsic && !attachment_grant && !scoped_reference {
                return Err(Unsupported::new(
                    "snapshot_keyword.projection_excludes_intrinsic",
                    format!("keyword {name:?} is printed as an intrinsic heading"),
                ));
            }
            continue;
        }
        if !printed_as_intrinsic {
            return Err(Unsupported::new(
                "snapshot_keyword.no_intrinsic_header",
                format!("keyword {name:?} has no matching printed heading in its V136 slot"),
            ));
        }
        reaction |= name == "Reaction";
    }

    let is_unit = payload["card_types"]
        .as_array()
        .is_some_and(|types| types.iter().any(|kind| kind == "unit"));
    let reaction_timing = slots
        .iter()
        .any(|slot| slot.metadata["timing"] == "reaction");
    if is_unit && (reaction || reaction_timing) && !signed_ambush {
        return Err(Unsupported::new(
            "play_permission.reaction_unit",
            "Reaction units require an explicit reactive play route with legal unit destinations",
        ));
    }
    Ok(())
}

fn has_intrinsic_heading(keyword: &Value, name: &str, slots: &[&LegacySlot]) -> bool {
    keyword["occurrences"]
        .as_array()
        .is_some_and(|occurrences| {
            occurrences.iter().any(|occurrence| {
                let (Some(slot_name), Some(argument)) =
                    (occurrence["slot"].as_str(), occurrence["argument"].as_str())
                else {
                    return false;
                };
                slots.iter().any(|slot| {
                    if slot.slot != slot_name {
                        return false;
                    }
                    let trailing = trailing_heading(name, &slot.source_text);
                    headings(&slot.source_text).chain(trailing).any(|label| {
                        if argument.is_empty() {
                            label == name
                        } else {
                            label
                                .strip_prefix(name)
                                .and_then(|suffix| suffix.strip_prefix(char::is_whitespace))
                                .is_some_and(|suffix| suffix.trim_start() == argument)
                        }
                    })
                })
            })
        })
}

fn trailing_heading<'a>(name: &str, text: &'a str) -> Option<&'a str> {
    let last = text
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let (label, suffix) = last.strip_prefix('[')?.split_once(']')?;
    let printed_ability = match name {
        "Flow" => {
            label.starts_with("Flow ")
                && suffix.trim()
                    == "_(You may play this from your trash for its Flow cost. Then banish it.)_"
        }
        "Predict" => {
            label == "Predict"
                && suffix == ". _(Look at the top card of your Main Deck. You may recycle it.)_"
        }
        _ => false,
    };
    printed_ability.then_some(label)
}

fn headings(text: &str) -> impl Iterator<Item = &str> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take_while(|line| line.starts_with('['))
        .filter_map(|line| {
            let (label, suffix) = line.strip_prefix('[')?.split_once(']')?;
            let suffix = suffix.trim_start();
            let printed_death_trigger = label == "Deathknell"
                && (suffix.starts_with('—') || suffix.starts_with("[>]"))
                && suffix.ends_with("_(When I die, get the effect.)_");
            let printed_ability_timing =
                label == "Action" && suffix.starts_with("[>] :rb_exhaust:: ");
            (suffix.is_empty()
                || suffix.starts_with("_(")
                || printed_death_trigger
                || printed_ability_timing)
                .then_some(label)
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn slot(text: &str, timing: &str) -> LegacySlot {
        LegacySlot {
            card_id: String::new(),
            instructions: Vec::new(),
            metadata: json!({"timing": timing}),
            program_sha256: None,
            revision_id: String::new(),
            slot: "rules".into(),
            source_text: text.into(),
            status: "base_rules".into(),
        }
    }

    fn keyword(name: &str, argument: &str) -> Value {
        json!({"name": name, "occurrences": [{"slot": "rules", "argument": argument}]})
    }

    #[test]
    fn checks_heading_and_argument_in_the_pinned_slot() {
        let printed = slot(
            "[Shield 2] _(As a defender.)_\n[Tank] _(Assign damage first.)_\nOther units here have [Shield].",
            "normal",
        );
        let exact = json!({"keywords": [keyword("Shield", "2"), keyword("Tank", "")]});
        assert!(check(&exact, &[&printed], false, false, None, &[]).is_ok());

        let wrong_amount = json!({"keywords": [keyword("Shield", "")]});
        assert!(check(&wrong_amount, &[&printed], false, false, None, &[]).is_err());
        let wrong_slot = json!({"keywords": [{"name": "Tank", "occurrences": [{"slot": "effect", "argument": ""}]}]});
        assert!(check(&wrong_slot, &[&printed], false, false, None, &[]).is_err());
    }

    #[test]
    fn flow_requires_a_lowered_route_and_its_exact_printed_cost() {
        let rendered = slot(
            "Draw 1.\n[Flow :rb_energy_2:] _(You may play this from your trash for its Flow cost. Then banish it.)_",
            "normal",
        );
        let payload = json!({"keywords": [keyword("Flow", ":rb_energy_2:")]});
        assert!(check(&payload, &[&rendered], true, false, None, &[]).is_ok());
        assert_eq!(
            check(&payload, &[&rendered], false, false, None, &[])
                .unwrap_err()
                .mechanism,
            "play_permission.flow"
        );
        let other_cost = json!({"keywords": [keyword("Flow", ":rb_energy_4:")]});
        assert_eq!(
            check(&other_cost, &[&rendered], true, false, None, &[])
                .unwrap_err()
                .mechanism,
            "snapshot_keyword.no_intrinsic_header"
        );
    }

    #[test]
    fn death_trigger_headings_require_a_printed_trigger_marker_and_reminder() {
        let payload = json!({"keywords":[keyword("Deathknell", "")]});
        for clause in ["[Deathknell] — Draw 1.", "[Deathknell][>] Draw 1."] {
            let printed = slot(
                &format!("{clause} _(When I die, get the effect.)_"),
                "normal",
            );
            assert!(check(&payload, &[&printed], false, false, None, &[]).is_ok());
        }
        let mention = slot(
            "[Deathknell][>] Choose another unit's death trigger.",
            "normal",
        );
        assert!(check(&payload, &[&mention], false, false, None, &[]).is_err());
    }

    #[test]
    fn references_aura_grants_and_reminders_are_not_intrinsic() {
        for (text, name) in [
            ("Other friendly units here have [Assault].", "Assault"),
            ("Some cards use your [Level].", "Level"),
            ("[Ambush] _(Play me as a [Reaction].)_", "Reaction"),
            ("[Empowered] [>] I have +1 Might.", "Empowered"),
        ] {
            let payload = json!({"keywords": [keyword(name, "")]});
            let error =
                check(&payload, &[&slot(text, "normal")], false, false, None, &[]).unwrap_err();
            assert_eq!(error.mechanism, "snapshot_keyword.no_intrinsic_header");
        }
    }

    #[test]
    fn refuses_reaction_units_and_untranslated_play_permissions() {
        let reaction = slot("[Reaction] _(Play any time.)_", "reaction");
        let timing = keyword("Reaction", "");
        let spell = json!({"card_types": ["spell"], "keywords": [timing]});
        assert!(check(&spell, &[&reaction], false, false, None, &[]).is_ok());
        let champion =
            json!({"card_types": ["unit"], "super_types": ["champion"], "keywords": [timing]});
        let error = check(&champion, &[&reaction], false, false, None, &[]).unwrap_err();
        assert_eq!(error.mechanism, "play_permission.reaction_unit");
        for (name, mechanism) in [
            ("Ambush", "play_permission.ambush"),
            ("Hidden", "play_permission.hidden"),
            ("Flow", "play_permission.flow"),
        ] {
            let payload = json!({"keywords": [keyword(name, "")]});
            assert_eq!(
                check(&payload, &[], false, false, None, &[])
                    .unwrap_err()
                    .mechanism,
                mechanism
            );
        }
    }

    #[test]
    fn keyword_projection_cannot_remove_a_frozen_intrinsic_heading() {
        let projection = serde_json::from_value(json!({
            "payload_pointer":"/keywords", "item_pointer":"/name",
            "exclude":{"payload_pointer":"/card_types","equals":["spell"],"names":["Assault"]}
        }))
        .unwrap();
        let payload = json!({"card_types":["spell"],"keywords":[keyword("Assault", "3")]});
        let grant = slot("Give a unit [Assault 3] this turn.", "normal");
        assert!(check(&payload, &[&grant], false, false, Some(&projection), &[]).is_ok());
        let printed = slot("[Assault 3]\nGive a unit +1 this turn.", "normal");
        assert_eq!(
            check(&payload, &[&printed], false, false, Some(&projection), &[])
                .unwrap_err()
                .mechanism,
            "snapshot_keyword.projection_excludes_intrinsic"
        );
    }
}
