//! Convert one frozen two-slot attachment whose complete V136 semantics are known.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        Cost, CostBundle, CostStage, Effect, Modifier, StaticAbility, TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{Unsupported, source::LegacySlot};

const CARD: &str = "riftbound:nazuman-ntofo";
const REVISION: &str = "9ce893f5ff3aadf597120db81337e75323ee87063cc49dccf99262132020ef94";
const RULES_SHA: &str = "069ff55acb7579649ada9ab65dba145b08f71814cd42e1b8566b0398173dbdb4";
const EFFECT_SHA: &str = "ce02c0b48480f712052f707b020ca05aafa180391d005a9e1fa1e117af708ad1";
const ATTACHMENT_SHA: &str = "96e60c67a2df2847ca7952219d396e928af7d03aaf52decc41764fe06e7a67d8";
const RULES_TEXT: &str =
    "[Equip :rb_energy_1:] _(:rb_energy_1:: Attach this to a unit you control.)_";
const EFFECT_TEXT: &str = "[Shield 2] _(+2 :rb_might: while I’m a defender.)_";
const RELATION: &str = "attached";
const BIND: &str = "host";

pub(super) fn lower_pair(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<(Effect, StaticAbility)>, Unsupported> {
    if !slots.first().is_some_and(|slot| slot.card_id == CARD) {
        return Ok(None);
    }
    const MECHANISM: &str = "attachment.signed_pair";
    let [left, right] = slots else {
        return Err(Unsupported::new(
            MECHANISM,
            "the release must contain exactly one rules slot and one effect slot",
        ));
    };
    let (rules, effect) = match (left.slot.as_str(), right.slot.as_str()) {
        ("rules", "effect") => (*left, *right),
        ("effect", "rules") => (*right, *left),
        _ => {
            return Err(Unsupported::new(
                MECHANISM,
                "the release is missing one of the two signed attachment slots",
            ));
        }
    };
    let activation =
        json!({"activation_cost": {"energy": 1}, "attach_on_entry": false, "host_kind": "unit"});
    let attachment_effect = json!({"stat_deltas": {}, "properties": {"shield": 2}});
    let mut definition = activation.clone();
    definition["stat_deltas"] = attachment_effect["stat_deltas"].clone();
    definition["properties"] = attachment_effect["properties"].clone();
    let signed = serde_json::to_vec(&json!({"schema_version": 1, "definition": definition}))
        .map_err(|error| Unsupported::new(MECHANISM, error.to_string()))?;
    let digest = format!("{:x}", Sha256::digest(signed));
    let metadata = json!({
        "attachment_definition": definition, "attachment_effect_slot": true,
        "attachment_schema_version": 1, "attachment_sha256": ATTACHMENT_SHA,
        "compiler": "attachment", "domains": ["body"], "energy": 1,
        "gear_runtime_version": 2, "hidden": false, "keywords": ["Equip", "Shield"],
        "kind": "gear", "might_bonus": 0, "power": 0, "timing": "normal"
    });
    let call = json!({"op": "CallProgram", "args": {"ref": format!("{CARD}/effect")}});
    let intercept = |event, condition, modify| {
        json!({"op": "RegisterInterceptor", "args": {
            "event": event, "source": "source", "condition": condition, "modify": modify
        }})
    };
    let rules_tape = [
        intercept(
            "attachment.activation_query",
            json!({"source_attached": false, "target": "source"}),
            activation,
        ),
        call,
    ];
    let effect_tape = [intercept(
        "attachment.host_query",
        json!({"source_attached_to_target": true, "target_kind": "unit"}),
        attachment_effect,
    )];
    if digest != ATTACHMENT_SHA
        || [rules, effect].iter().any(|slot| {
            slot.card_id != CARD
                || slot.revision_id != REVISION
                || slot.status != "executable"
                || slot.metadata != metadata
        })
        || rules.program_sha256.as_deref() != Some(RULES_SHA)
        || effect.program_sha256.as_deref() != Some(EFFECT_SHA)
        || rules.instructions != rules_tape
        || effect.instructions != effect_tape
        || rules.source_text != RULES_TEXT
        || effect.source_text != EFFECT_TEXT
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the slot metadata, text, linked program or digest differs from the audited attachment pair",
        ));
    }
    if !matches_gameplay(gameplay) {
        return Err(Unsupported::new(
            "attachment.effective_gameplay",
            "the effective snapshot does not retain the audited equipment identity and slot keywords",
        ));
    }

    let board = || FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::ZoneKind {
                zone: "base".into(),
            },
            FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            },
        ],
    };
    let kind = |card_type: &str| FilterExpr::CardType {
        card_type: card_type.into(),
    };
    let actor_control = || FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    };
    let linked_host = || FilterExpr::RelatedFrom {
        relation: RELATION.into(),
        entity: EntityExpr::SelfEntity {},
    };
    let host_filter = FilterExpr::All {
        filters: vec![board(), kind("unit"), actor_control()],
    };
    let gear_filter = FilterExpr::All {
        filters: vec![
            board(),
            kind("gear"),
            FilterExpr::Not {
                filter: Box::new(kind("unit")),
            },
        ],
    };
    let zones = || vec!["base".into(), "battlefield".into()];
    let activation = Effect::Activated {
        id: "rules-equip".into(),
        active_zones: zones(),
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Resource {
                    payer: Some(PlayerExpr::Actor {}),
                    resource: "energy".into(),
                    amount: IntExpr::Constant { value: 1 },
                }],
            }],
        },
        targets: vec![TargetSpec {
            bind: BIND.into(),
            count: [1, 1],
            item_filter: host_filter.clone(),
            group_constraint: None,
        }],
        condition: Some(BoolExpr::All {
            conditions: vec![
                BoolExpr::Matches {
                    entity: EntityExpr::SelfEntity {},
                    filter: Box::new(FilterExpr::All {
                        filters: vec![board(), kind("gear"), actor_control()],
                    }),
                },
                BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: IntExpr::Count {
                        entities: EntitySetExpr::Matching {
                            filter: Box::new(linked_host()),
                        },
                    },
                    right: IntExpr::Constant { value: 0 },
                },
            ],
        }),
        usage_limit: None,
        body: vec![Instruction::EmitIntent {
            intent: Box::new(Intent::Attach {
                relation: RELATION.into(),
                attachment: EntityExpr::SelfEntity {},
                host: EntityExpr::Target { bind: BIND.into() },
                attachment_filter: Box::new(gear_filter),
                host_filter: Box::new(host_filter),
            }),
            bind: None,
        }],
    };
    let shield = StaticAbility {
        id: "effect-shield".into(),
        active_zones: zones(),
        filter: FilterExpr::All {
            filters: vec![
                kind("unit"),
                linked_host(),
                FilterExpr::InZone {
                    zone: ZoneExpr::EntityZone {
                        entity: EntityExpr::SelfEntity {},
                    },
                },
            ],
        },
        condition: None,
        layer: "keywords".into(),
        modifiers: vec![Modifier::AddKeyword {
            keyword: "Shield".into(),
            argument: Some(IntExpr::Constant { value: 2 }),
        }],
    };
    Ok(Some((activation, shield)))
}

fn matches_gameplay(payload: &Value) -> bool {
    payload["card_types"] == json!(["gear"])
        && payload["domains"] == json!(["body"])
        && payload["cost"] == json!({"energy": 1, "power": null})
        && payload["stats"] == json!({"might": null, "might_bonus": 0})
        && payload["effect_constraints"] == json!({})
        && payload["tags"]
            .as_array()
            .is_some_and(|tags| tags.iter().any(|tag| tag["name"] == "Equipment"))
        && payload["keywords"]
            == json!([
                {"name": "Equip", "source_listed": true, "is_cost_keyword": true, "is_card_modifier": false,
                 "occurrences": [{"slot": "rules", "argument": ":rb_energy_1:",
                     "parameters": {"kind": "cost", "energy": 1, "power_symbols": []}}]},
                {"name": "Shield", "source_listed": true, "is_cost_keyword": false, "is_card_modifier": true,
                 "occurrences": [{"slot": "effect", "argument": "2", "parameters": {"kind": "amount", "value": 2}}]}
            ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (LegacySlot, LegacySlot, Value) {
        let metadata = json!({
            "attachment_definition": {"activation_cost": {"energy": 1}, "attach_on_entry": false,
                "host_kind": "unit", "properties": {"shield": 2}, "stat_deltas": {}},
            "attachment_effect_slot": true, "attachment_schema_version": 1, "attachment_sha256": ATTACHMENT_SHA,
            "compiler": "attachment", "domains": ["body"], "energy": 1, "gear_runtime_version": 2,
            "hidden": false, "keywords": ["Equip", "Shield"], "kind": "gear", "might_bonus": 0,
            "power": 0, "timing": "normal"
        });
        let slot = |slot: &str, text: &str, digest: &str, instructions| LegacySlot {
            card_id: CARD.into(),
            revision_id: REVISION.into(),
            slot: slot.into(),
            status: "executable".into(),
            source_text: text.into(),
            instructions,
            metadata: metadata.clone(),
            program_sha256: Some(digest.into()),
        };
        let rules = slot(
            "rules",
            RULES_TEXT,
            RULES_SHA,
            vec![
                json!({"op":"RegisterInterceptor", "args":{"event":"attachment.activation_query", "source":"source",
                "condition":{"source_attached":false,"target":"source"},
                "modify":{"activation_cost":{"energy":1},"attach_on_entry":false,"host_kind":"unit"}}}),
                json!({"op":"CallProgram", "args":{"ref":"riftbound:nazuman-ntofo/effect"}}),
            ],
        );
        let effect = slot(
            "effect",
            EFFECT_TEXT,
            EFFECT_SHA,
            vec![json!({"op":"RegisterInterceptor", "args":{
            "condition":{"source_attached_to_target":true,"target_kind":"unit"}, "event":"attachment.host_query",
            "modify":{"properties":{"shield":2},"stat_deltas":{}}, "source":"source"}})],
        );
        let payload = json!({"cost":{"energy":1,"power":null},"stats":{"might":null,"might_bonus":0},
            "card_types":["gear"],"domains":["body"],"tags":[{"name":"Equipment","category":null}],
            "keywords":[{"name":"Equip","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
            "occurrences":[{"slot":"rules","argument":":rb_energy_1:","parameters":{"kind":"cost","energy":1,"power_symbols":[]}}]},
            {"name":"Shield","source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
            "occurrences":[{"slot":"effect","argument":"2","parameters":{"kind":"amount","value":2}}]}],
            "effect_constraints":{}});
        (rules, effect, payload)
    }

    #[test]
    fn equipment_pair_separates_paid_activation_from_linked_continuous_effect() {
        let (rules, effect, payload) = fixture();
        let (activate, shield) = lower_pair(&[&effect, &rules], &payload).unwrap().unwrap();
        let activate = serde_json::to_value(activate).unwrap();
        assert_eq!(activate["timing"]["timing"], "own_main_priority");
        assert_eq!(activate["targets"][0]["count"], json!([1, 1]));
        let payment = &activate["cost"]["stages"][0]["payments"][0];
        assert_eq!(payment["resource"], "energy");
        assert_eq!(payment["amount"]["value"], 1);
        let attach = &activate["body"][0]["intent"];
        assert_eq!(attach["kind"], "attach");
        assert_eq!(attach["host_filter"], activate["targets"][0]["item_filter"]);
        assert_eq!(
            attach["attachment_filter"]["filters"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(shield.modifiers.len(), 1);
        assert!(
            matches!(&shield.modifiers[0], Modifier::AddKeyword { keyword, argument: Some(IntExpr::Constant { value: 2 }) } if keyword == "Shield")
        );
        let shield = serde_json::to_value(shield).unwrap();
        assert_eq!(shield["filter"]["filters"][1]["kind"], "related_from");
        assert_eq!(
            shield["filter"]["filters"][2]["zone"]["entity"]["kind"],
            "self"
        );
    }

    #[test]
    fn rejects_a_forged_cross_program_link_revision_and_effect_slot_keyword() {
        let (mut rules, effect, payload) = fixture();
        rules.instructions[1]["args"]["ref"] = json!("riftbound:unrelated/effect");
        assert_eq!(
            lower_pair(&[&rules, &effect], &payload)
                .unwrap_err()
                .mechanism,
            "attachment.signed_pair"
        );
        let (rules, mut effect, mut payload) = fixture();
        effect.revision_id = "unlinked-revision".into();
        assert_eq!(
            lower_pair(&[&effect, &rules], &payload)
                .unwrap_err()
                .mechanism,
            "attachment.signed_pair"
        );
        let (rules, effect, _) = fixture();
        payload["keywords"][1]["occurrences"][0]["slot"] = json!("rules");
        assert_eq!(
            lower_pair(&[&effect, &rules], &payload)
                .unwrap_err()
                .mechanism,
            "attachment.effective_gameplay"
        );
    }
}
