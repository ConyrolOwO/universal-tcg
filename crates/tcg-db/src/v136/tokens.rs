//! Verified V136 unit token deployment templates.

use serde_json::{Map, Value, json};

use crate::ir::{
    expr::{IntExpr, PlayerExpr},
    instructions::{Instruction, Intent},
};

use super::Unsupported;

pub(super) const RECRUIT: &str = "riftbound:recruit";

const TEMPLATE: &str = "metadata.unit_token_templates";
const RULE: &str = "riftbound.play_unit_tokens";

fn recruit_template() -> Value {
    json!({"card_id": RECRUIT, "deflect": 0, "might": 1, "tags": ["Recruit"]})
}

fn recruit_arguments() -> Value {
    json!({
        "rule": RULE,
        "player": "actor",
        "count": 4,
        "location": "legal_destination",
        "ready": false,
        "token": recruit_template()
    })
}

/// Verify the signed producer shape before consuming its template metadata.
/// The original declaration begins one spell without card targets or Repeat.
pub(super) fn check_recruit_producer(metadata: &Value, body: &[Value]) -> Result<(), Unsupported> {
    let signed_producer = metadata["compiler"] == "reviewed_effects"
        && metadata["kind"] == "spell"
        && metadata["spell_runtime_version"] == 24
        && metadata["reviewed_effect_introduced"] == 48
        && metadata["reviewed_effect_requirements"] == json!([])
        && metadata["timing"] == "action"
        && metadata["hidden"] == false
        && metadata["keywords"] == json!(["Action"])
        && [
            "target_filter",
            "target_count",
            "target_constraint",
            "repeat_cost",
            "repeat_costs",
            "flow_cost",
            "shared_declaration",
            "shared_declaration_version",
        ]
        .iter()
        .all(|key| metadata.get(key).is_none());
    let instructions_match = body == [json!({"op": "CallRule", "args": recruit_arguments()})];
    let templates_match =
        metadata["unit_token_templates"] == json!({"Recruit": recruit_template()});
    if !signed_producer || !instructions_match || !templates_match {
        return Err(Unsupported::new(
            TEMPLATE,
            "only the signed four-Recruit Action with individual legal deployments is covered",
        ));
    }
    Ok(())
}

/// Establish that the token's pinned definition supplies the printed data.
/// The producer identifies it by card ID and carries no base data override.
pub(super) fn check_recruit_base(payload: &Value) -> Result<(), Unsupported> {
    let matches = payload["card_types"] == json!(["unit"])
        && payload["super_types"] == json!(["token"])
        && payload["domains"] == json!(["colorless"])
        && payload["cost"] == json!({"energy": null, "power": null})
        && payload["stats"] == json!({"might": 1, "might_bonus": null})
        && payload["tags"] == json!([{"name": "Recruit", "category": null}])
        && payload
            .get("keywords")
            .is_none_or(|keywords| keywords == &json!([]))
        && payload["effect_constraints"] == json!({})
        && payload["token_card_ids"] == json!([]);
    if !matches {
        return Err(Unsupported::new(
            "token.recruit_definition",
            "the frozen Recruit must match the unmodified colorless one-Might token template",
        ));
    }
    Ok(())
}

pub(super) fn lower_recruit(args: &Map<String, Value>) -> Result<Instruction, Unsupported> {
    if Some(args) != recruit_arguments().as_object() {
        return Err(Unsupported::new(
            RULE,
            "only the signed four-Recruit legal-destination operands are covered",
        ));
    }
    // The host queues these plays for after the producer completes. It
    // evaluates placement, replacements and entry orientation per token.
    Ok(Instruction::EmitIntent {
        intent: Box::new(Intent::PlayUnitTokens {
            player: PlayerExpr::Actor {},
            token_card: RECRUIT.into(),
            count: IntExpr::Constant { value: 4 },
        }),
        bind: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn producer() -> Value {
        json!({
            "compiler":"reviewed_effects",
            "kind":"spell",
            "spell_runtime_version":24,
            "reviewed_effect_introduced":48,
            "reviewed_effect_requirements":[],
            "timing":"action",
            "hidden":false,
            "keywords":["Action"],
            "unit_token_templates":{"Recruit":recruit_template()}
        })
    }

    #[test]
    fn the_verified_spell_queues_four_plays_from_the_frozen_definition() {
        let metadata = producer();
        let args = recruit_arguments();
        let body = [json!({"op":"CallRule","args":args})];
        check_recruit_producer(&metadata, &body).unwrap();

        let intent = lower_recruit(args.as_object().unwrap()).unwrap();
        let encoded = serde_json::to_value(intent).unwrap();
        assert_eq!(
            encoded,
            json!({
                "op":"emit_intent",
                "intent":{
                    "kind":"play_unit_tokens",
                    "player":{"kind":"actor"},
                    "token_card":RECRUIT,
                    "count":{"kind":"constant","value":4}
                },
                "bind":null
            })
        );
    }

    #[test]
    fn source_layout_and_token_operands_are_checked_independently() {
        let mut metadata = producer();
        let args = recruit_arguments();
        let body = [json!({"op":"CallRule","args":args})];
        metadata["target_count"] = json!([1, 1]);
        assert!(check_recruit_producer(&metadata, &body).is_err());
        metadata = producer();
        metadata["unit_token_templates"]["Recruit"]["might"] = json!(2);
        assert!(check_recruit_producer(&metadata, &body).is_err());

        for (field, changed) in [
            ("ready", json!(true)),
            ("location", json!("actor.base")),
            ("count", json!(3)),
            (
                "token",
                json!({"card_id":"riftbound:mech","deflect":0,"might":3,"tags":["Mech"]}),
            ),
        ] {
            let mut different = recruit_arguments();
            different[field] = changed;
            assert!(lower_recruit(different.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn frozen_base_rejects_might_overrides_and_non_tokens() {
        let payload = json!({
            "card_types":["unit"],
            "super_types":["token"],
            "domains":["colorless"],
            "cost":{"energy":null,"power":null},
            "stats":{"might":1,"might_bonus":null},
            "tags":[{"name":"Recruit","category":null}],
            "effect_constraints":{},
            "token_card_ids":[]
        });
        check_recruit_base(&payload).unwrap();
        let mut wrong = payload.clone();
        wrong["super_types"] = json!([]);
        assert!(check_recruit_base(&wrong).is_err());
        let mut wrong = payload;
        wrong["stats"]["might"] = json!(2);
        assert!(check_recruit_base(&wrong).is_err());
    }
}
