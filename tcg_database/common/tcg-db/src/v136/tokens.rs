//! Verified V136 unit token deployment templates.

use serde_json::{Map, Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, TriggerCapture},
    expr::{EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, TokenDestination},
};

use super::Unsupported;

pub(super) const RECRUIT: &str = "riftbound:recruit";
pub(super) const MECH: &str = "riftbound:mech";
pub(super) const TENTACLE: &str = "riftbound:tentacle";

const TEMPLATE: &str = "metadata.unit_token_templates";
const RULE: &str = "riftbound.play_unit_tokens";

#[derive(Clone, Copy)]
struct PlainToken {
    card_id: &'static str,
    name: &'static str,
    might: i32,
    tag: &'static str,
    tag_category: Option<&'static str>,
}

const RECRUIT_TOKEN: PlainToken = PlainToken {
    card_id: RECRUIT,
    name: "Recruit",
    might: 1,
    tag: "Recruit",
    tag_category: None,
};
const MECH_TOKEN: PlainToken = PlainToken {
    card_id: MECH,
    name: "Mech",
    might: 3,
    tag: "Mech",
    tag_category: None,
};
const TENTACLE_TOKEN: PlainToken = PlainToken {
    card_id: TENTACLE,
    name: "Tentacle",
    might: 1,
    tag: "Bilgewater",
    tag_category: Some("region"),
};

impl PlainToken {
    fn template(self) -> Value {
        json!({"card_id": self.card_id, "deflect": 0, "might": self.might, "tags": [self.tag]})
    }

    fn templates(self) -> Value {
        json!({(self.name): self.template()})
    }
}

fn recruit_arguments() -> Value {
    choose_legal_arguments(RECRUIT_TOKEN, 4)
}

fn choose_legal_arguments(token: PlainToken, count: i32) -> Value {
    json!({
        "rule": RULE,
        "player": "actor",
        "count": count,
        "location": "legal_destination",
        "ready": false,
        "token": token.template()
    })
}

/// Verify the signed producer shape before consuming its template metadata.
/// The original declaration begins one spell without card targets or Repeat.
fn check_recruit_producer(metadata: &Value, body: &[Value]) -> Result<(), Unsupported> {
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
    let templates_match = metadata["unit_token_templates"] == RECRUIT_TOKEN.templates();
    if !signed_producer || !instructions_match || !templates_match {
        return Err(Unsupported::new(
            TEMPLATE,
            "only the signed four-Recruit Action with individual legal deployments is covered",
        ));
    }
    Ok(())
}

struct FlowTokenSpell {
    token: PlainToken,
    count: i32,
    domain: &'static str,
    energy: u8,
    flow_energy: u8,
    flow_power: u8,
}

const FLOW_TOKEN_SPELLS: [FlowTokenSpell; 2] = [
    FlowTokenSpell {
        token: MECH_TOKEN,
        count: 1,
        domain: "mind",
        energy: 4,
        flow_energy: 2,
        flow_power: 1,
    },
    FlowTokenSpell {
        token: TENTACLE_TOKEN,
        count: 2,
        domain: "chaos",
        energy: 3,
        flow_energy: 3,
        flow_power: 0,
    },
];

impl FlowTokenSpell {
    fn metadata(&self) -> Value {
        json!({
            "compiler":"reviewed_effects", "domains":[self.domain], "energy":self.energy,
            "flow_cost":{"energy":self.flow_energy,"power":self.flow_power}, "hidden":false,
            "keywords":["Flow"], "kind":"spell", "might":null, "power":0,
            "reviewed_effect_introduced":49, "reviewed_effect_requirements":[],
            "spell_runtime_version":24, "timing":"normal", "unit_token_templates":self.token.templates()
        })
    }
}

pub(super) fn check_token_spell(
    metadata: &Value,
    body: &[Value],
) -> Result<&'static str, Unsupported> {
    if check_recruit_producer(metadata, body).is_ok() {
        return Ok(RECRUIT);
    }
    FLOW_TOKEN_SPELLS
        .iter()
        .find(|spell| {
            metadata == &spell.metadata()
                && body
                    == [json!({"op":"CallRule",
                        "args":choose_legal_arguments(spell.token, spell.count)
                    })]
        })
        .map(|spell| spell.token.card_id)
        .ok_or_else(|| {
            Unsupported::new(
                TEMPLATE,
                "the token spell does not match a reviewed single-template deployment",
            )
        })
}

/// Establish that the token's pinned definition supplies the printed data.
/// The producer identifies it by card ID and carries no base data override.
pub(super) fn check_plain_token_base(card_id: &str, payload: &Value) -> Result<(), Unsupported> {
    let token = match card_id {
        RECRUIT => RECRUIT_TOKEN,
        MECH => MECH_TOKEN,
        TENTACLE => TENTACLE_TOKEN,
        _ => {
            return Err(Unsupported::new(
                TEMPLATE,
                "no verified base-only definition for this token",
            ));
        }
    };
    let matches = payload["card_types"] == json!(["unit"])
        && payload["super_types"] == json!(["token"])
        && payload["domains"] == json!(["colorless"])
        && payload["cost"] == json!({"energy": null, "power": null})
        && payload["stats"] == json!({"might": token.might, "might_bonus": null})
        && payload["tags"] == json!([{"name": token.tag, "category": token.tag_category}])
        && payload
            .get("keywords")
            .is_none_or(|keywords| keywords == &json!([]))
        && payload["effect_constraints"] == json!({})
        && payload["token_card_ids"] == json!([]);
    if !matches {
        return Err(Unsupported::new(
            TEMPLATE,
            format!("the frozen {card_id} does not match its unmodified token template"),
        ));
    }
    Ok(())
}

fn lower_recruit(args: &Map<String, Value>) -> Result<Instruction, Unsupported> {
    if Some(args) != recruit_arguments().as_object() {
        return Err(Unsupported::new(
            RULE,
            "only the signed four-Recruit legal-destination operands are covered",
        ));
    }
    Ok(queue_plays(
        RECRUIT_TOKEN,
        4,
        TokenDestination::ChooseLegal {},
    ))
}

pub(super) fn lower_token_spell(args: &Map<String, Value>) -> Result<Instruction, Unsupported> {
    if let Some(spell) = FLOW_TOKEN_SPELLS
        .iter()
        .find(|spell| Some(args) == choose_legal_arguments(spell.token, spell.count).as_object())
    {
        return Ok(queue_plays(
            spell.token,
            spell.count,
            TokenDestination::ChooseLegal {},
        ));
    }
    lower_recruit(args)
}

fn queue_plays(token: PlainToken, count: i32, destination: TokenDestination) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::PlayUnitTokens {
            player: PlayerExpr::Actor {},
            token_card: token.card_id.into(),
            count: IntExpr::Constant { value: count },
            destination,
            ready: false,
        }),
        bind: None,
    }
}

struct FixedDeathknell {
    token: PlainToken,
    count: i32,
    domain: &'static str,
    energy: u8,
    might: u8,
    permanent_sha256: &'static str,
}

const FIXED_DEATHKNELLS: [FixedDeathknell; 2] = [
    FixedDeathknell {
        token: RECRUIT_TOKEN,
        count: 3,
        domain: "order",
        energy: 5,
        might: 4,
        permanent_sha256: "09e0eecce762f01a0b1b379b994223f8b3cd5b8d01f26fca3e16280d923e3222",
    },
    FixedDeathknell {
        token: MECH_TOKEN,
        count: 2,
        domain: "fury",
        energy: 6,
        might: 6,
        permanent_sha256: "87da3317583cc47613867a0cc8538060796834d230faeba5376398c0a8b6e6a5",
    },
];

/// Match the redundant signed permanent definition, the registered tape,
/// and the token template. The caller also verifies the pinned base-only
/// definition identified by the returned card ID.
pub(super) fn lower_fixed_deathknell(
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<(&'static str, Effect)>, Unsupported> {
    if metadata["compiler"] != "unit_token_composition" {
        return Ok(None);
    }
    let Some(signature) = FIXED_DEATHKNELLS
        .iter()
        .find(|candidate| metadata["permanent_sha256"] == candidate.permanent_sha256)
    else {
        return Ok(None);
    };
    let token = signature.token;
    let tape = [json!({"op":"CallRule", "args": {
        "rule": RULE, "player":"actor", "count":signature.count,
        "location":"actor.base", "ready":false, "token":token.template()
    }})];
    let expected = json!({
        "accelerate":false, "compiler":"unit_token_composition", "domains":[signature.domain],
        "energy":signature.energy, "hidden":false, "keywords":["Deathknell"],
        "kind":"unit", "might":signature.might, "permanent_runtime_version":3,
        "permanent_schema_version":1, "permanent_sha256":signature.permanent_sha256,
        "power":1, "timing":"normal", "unit_token_templates":token.templates(),
        "permanent_definition":{"kind":"unit", "triggers":[{
            "event":{"anchor":"unit", "kind":"unit_dies"}, "then":tape
        }]}
    });
    let compiled = [json!({"op":"RegisterAbility", "args": {
        "event":{"kind":"unit_dies", "unit":"source"}, "kind":"triggered", "then":tape
    }})];
    if metadata != &expected || registrations != compiled {
        return Err(Unsupported::new(
            TEMPLATE,
            "fixed Deathknell registration disagrees with its signed template",
        ));
    }

    // Deathknell captures the old controller and identity as the source dies.
    // The token resolves from the pending queue even after the source departs.
    Ok(Some((
        token.card_id,
        Effect::Triggered {
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            id,
            active_zones: vec!["base".into(), "battlefield".into()],
            event: Box::new(EventFilter {
                event: "unit_dies".into(),
                player: None,
                subject: Some(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                }),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: None,
            }),
            capture: TriggerCapture::SourceLastKnown,
            keyword: Some("Deathknell".into()),
            optional: false,
            chooser: None,
            targets: Vec::new(),
            condition: None,
            usage_limit: None,
            body: vec![queue_plays(
                token,
                signature.count,
                TokenDestination::Fixed {
                    zone: ZoneExpr::Owned {
                        zone: "base".into(),
                        owner: PlayerExpr::Actor {},
                    },
                },
            )],
        },
    )))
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
            "unit_token_templates":RECRUIT_TOKEN.templates()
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
    fn flow_token_spells_reject_mixed_templates_and_cost_changes() {
        for spell in &FLOW_TOKEN_SPELLS {
            let args = choose_legal_arguments(spell.token, spell.count);
            let body = [json!({"op":"CallRule", "args":args})];
            let mut metadata = spell.metadata();
            assert_eq!(
                check_token_spell(&metadata, &body).unwrap(),
                spell.token.card_id
            );
            let intent =
                serde_json::to_value(lower_token_spell(args.as_object().unwrap()).unwrap())
                    .unwrap();
            assert_eq!(intent["intent"]["token_card"], spell.token.card_id);
            assert_eq!(intent["intent"]["count"]["value"], spell.count);
            assert!(intent["intent"].get("destination").is_none());

            metadata["flow_cost"]["power"] = json!(2);
            assert!(check_token_spell(&metadata, &body).is_err());
            let mut metadata = spell.metadata();
            metadata["unit_token_templates"]["Recruit"] = RECRUIT_TOKEN.template();
            assert!(check_token_spell(&metadata, &body).is_err());
        }
    }

    #[test]
    fn machine_evangel_queues_fixed_plays_with_the_captured_actor() {
        let tape = json!([{"op":"CallRule", "args":{
            "rule":RULE, "player":"actor", "count":3, "location":"actor.base", "ready":false,
            "token":{"card_id":"riftbound:recruit", "deflect":0, "might":1, "tags":["Recruit"]}
        }}]);
        let mut metadata = json!({
            "accelerate":false, "compiler":"unit_token_composition", "domains":["order"],
            "energy":5, "hidden":false, "keywords":["Deathknell"], "kind":"unit", "might":4,
            "permanent_runtime_version":3, "permanent_schema_version":1,
            "permanent_sha256":"09e0eecce762f01a0b1b379b994223f8b3cd5b8d01f26fca3e16280d923e3222",
            "power":1, "timing":"normal", "unit_token_templates":RECRUIT_TOKEN.templates(),
            "permanent_definition":{"kind":"unit", "triggers":[{
                "event":{"anchor":"unit", "kind":"unit_dies"}, "then":tape
            }]}
        });
        let body = [json!({"op":"RegisterAbility", "args":{
            "event":{"kind":"unit_dies", "unit":"source"}, "kind":"triggered", "then":tape
        }})];
        let (target, effect) = lower_fixed_deathknell(&metadata, &body, "rules-0".into())
            .unwrap()
            .unwrap();
        assert_eq!(target, RECRUIT);
        let encoded = serde_json::to_value(effect).unwrap();
        assert_eq!(encoded["capture"], "source_last_known");
        assert_eq!(encoded["keyword"], "Deathknell");
        let intent = &encoded["body"][0]["intent"];
        assert_eq!(intent["count"]["value"], 3);
        assert_eq!(
            intent["destination"],
            json!({"kind":"fixed", "zone":{
                "kind":"owned", "zone":"base", "owner":{"kind":"actor"}
            }})
        );
        assert!(intent.get("ready").is_none());

        metadata["permanent_definition"]["triggers"][0]["then"][0]["args"]["ready"] = json!(true);
        assert!(lower_fixed_deathknell(&metadata, &body, "rules-0".into()).is_err());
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
        check_plain_token_base(RECRUIT, &payload).unwrap();
        let mut mech = payload.clone();
        mech["stats"]["might"] = json!(3);
        mech["tags"][0]["name"] = json!("Mech");
        check_plain_token_base(MECH, &mech).unwrap();
        mech["keywords"] = json!([{"name":"Deflect"}]);
        assert!(check_plain_token_base(MECH, &mech).is_err());
        let mut tentacle = payload.clone();
        tentacle["tags"][0] = json!({"name":"Bilgewater", "category":"region"});
        check_plain_token_base(TENTACLE, &tentacle).unwrap();
        tentacle["tags"][0]["category"] = Value::Null;
        assert!(check_plain_token_base(TENTACLE, &tentacle).is_err());
        let mut wrong = payload.clone();
        wrong["super_types"] = json!([]);
        assert!(check_plain_token_base(RECRUIT, &wrong).is_err());
        let mut wrong = payload;
        wrong["stats"]["might"] = json!(2);
        assert!(check_plain_token_base(RECRUIT, &wrong).is_err());
    }
}
