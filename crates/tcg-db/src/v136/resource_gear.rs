//! Immediate resource abilities verified against their frozen source programs.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Cost, CostBundle, CostStage, Effect, ObjectCostAction, TimingOverride},
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::Orientation,
};

use super::{Unsupported, source::LegacySlot};

pub(super) const GOLD: &str = "riftbound:gold";

const REVISION: &str = "ffe21049070d4b60c949c91084f04e2cc66c0186c06d10344078ea3a8c8d8e57";
const PROGRAM: &str = "9640653d2afd69fec0b16b0de0934f853b8264ba385ecab77082d5a4b1c00afb";
const TEXT: &str = "Kill this, :rb_exhaust:: [Reaction] — [Add] :rb_rune_rainbow:. _(Abilities that add resources can’t be reacted to.)_";

pub(super) fn lower_gold(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Effect>, Unsupported> {
    if slot.card_id != GOLD {
        return Ok(None);
    }
    if !verified(slot, gameplay) {
        return Err(Unsupported::new(
            "ability.resource_gear_token",
            "Gold must match the frozen source, immediate resource query, and printed token definition",
        ));
    }

    let source = || FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    };
    let ready = || FilterExpr::Orientation {
        orientation: Orientation::Ready,
    };
    let payment = |action, candidates| Cost::Object {
        action,
        candidates,
        count: [1, 1],
        bind: None,
    };

    Ok(Some(Effect::Activated {
        objects_before_targets: false,
        id: "rules-0".into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        timing: TimingOverride::ImmediateNamed {
            timing: "resource_ability".into(),
        },
        // The verified runtime exhausts before killing. Killing a token pays
        // through the host's Gear death and token cessation rules. The credit
        // completes in the same immediate transaction, without a response item.
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![
                    payment(
                        ObjectCostAction::Exhaust {},
                        FilterExpr::All {
                            filters: vec![source(), ready()],
                        },
                    ),
                    payment(ObjectCostAction::Destroy {}, source()),
                    Cost::Credit {
                        player: PlayerExpr::Actor {},
                        resource: "power_wild".into(),
                        amount: IntExpr::Constant { value: 1 },
                    },
                ],
            }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: "gear".into(),
                    },
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                    ready(),
                    FilterExpr::AnyOf {
                        filters: vec![
                            FilterExpr::InZone {
                                zone: ZoneExpr::Owned {
                                    zone: "base".into(),
                                    owner: PlayerExpr::Actor {},
                                },
                            },
                            FilterExpr::ZoneKind {
                                zone: "battlefield".into(),
                            },
                        ],
                    },
                ],
            }),
        }),
        usage_limit: None,
        allow_consumed_source: true,
        body: Vec::new(),
    }))
}

/// These are headings inside a verified resource ability, rather than a
/// standalone keyword line at the top of the card.
pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    matches!(name, "Add" | "Reaction") && verified(slot, gameplay)
}

fn verified(slot: &LegacySlot, gameplay: &Value) -> bool {
    slot.card_id == GOLD
        && slot.slot == "rules"
        && slot.status == "executable"
        && slot.revision_id == REVISION
        && slot.program_sha256.as_deref() == Some(PROGRAM)
        && slot.source_text == TEXT
        && slot.metadata == metadata()
        && slot.instructions == [registration()]
        && *gameplay == printed_payload()
}

fn metadata() -> Value {
    json!({
        "compiler":"resource_gear_token", "domains":["colorless"], "energy":0, "hidden":false,
        "keywords":["Add", "Reaction"], "kind":"gear", "power":0,
        "resource_gear_profile":{"card_id":GOLD, "power":1},
        "resource_gear_token_runtime_version":1, "timing":"reaction"
    })
}

fn registration() -> Value {
    json!({"op":"RegisterInterceptor", "args":{
        "condition":{"orientation":"ready", "target":"source"},
        "event":"riftbound.resource_gear_query", "modify":{"add_any_power":1, "exhaust":true, "kill":true},
        "source":"source"
    }})
}

fn printed_payload() -> Value {
    let keyword = |name| {
        json!({"name":name, "source_listed":true, "is_cost_keyword":false, "is_card_modifier":false,
            "occurrences":[{"slot":"rules", "argument":"", "parameters":null}]})
    };
    json!({
        "cost":{"energy":null, "power":null}, "stats":{"might":null, "might_bonus":null},
        "card_types":["gear"], "super_types":["token"], "domains":["colorless"],
        "keywords":[keyword("Reaction"), keyword("Add")],
        "deckbuilding":{"extra_legend_count_source":null, "extra_legends":null, "max_copies_override":null},
        "effect_constraints":{}, "token_card_ids":[]
    })
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    fn gold() -> LegacySlot {
        let instructions = vec![registration()];
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, PROGRAM);
        LegacySlot {
            card_id: GOLD.into(),
            instructions,
            metadata: metadata(),
            program_sha256: Some(digest),
            revision_id: REVISION.into(),
            slot: "rules".into(),
            source_text: TEXT.into(),
            status: "executable".into(),
        }
    }

    #[test]
    fn gold_is_a_ready_source_consumed_before_its_immediate_credit() {
        let slot = gold();
        let payload = printed_payload();
        assert!(verifies_intrinsic(&slot, &payload, "Reaction"));
        assert!(verifies_intrinsic(&slot, &payload, "Add"));
        assert!(!verifies_intrinsic(&slot, &payload, "Hidden"));
        let effect = lower_gold(&slot, &payload).unwrap().unwrap();
        let typed = serde_json::to_value(effect).unwrap();
        assert_eq!(
            typed["timing"],
            json!({"kind":"immediate_named", "timing":"resource_ability"})
        );
        assert_eq!(typed["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(typed["allow_consumed_source"], true);
        assert_eq!(typed["targets"], json!([]));
        let payments = typed["cost"]["stages"][0]["payments"].as_array().unwrap();
        assert_eq!(payments.len(), 3);
        assert_eq!(payments[0]["action"]["kind"], "exhaust");
        assert_eq!(
            payments[0]["candidates"]["filters"][0]["entity"]["kind"],
            "self"
        );
        assert_eq!(
            payments[0]["candidates"]["filters"][1]["orientation"],
            "ready"
        );
        assert_eq!(payments[1]["action"]["kind"], "destroy");
        assert_eq!(payments[1]["candidates"]["entity"]["kind"], "self");
        assert_eq!(
            payments[2],
            json!({"kind":"credit", "player":{"kind":"actor"},
            "resource":"power_wild", "amount":{"kind":"constant", "value":1}})
        );
        assert_eq!(typed["body"], json!([]));
    }

    #[test]
    fn changed_source_cost_amount_or_printed_token_definition_fail_verification() {
        let mut slot = gold();
        let mut payload = printed_payload();
        payload["super_types"] = json!([]);
        assert!(lower_gold(&slot, &payload).is_err());
        slot.instructions[0]["args"]["modify"]["add_any_power"] = json!(2);
        assert!(lower_gold(&slot, &printed_payload()).is_err());
        slot = gold();
        slot.instructions[0]["args"]["condition"]["orientation"] = json!("exhausted");
        assert!(lower_gold(&slot, &printed_payload()).is_err());
        slot = gold();
        slot.source_text.push(' ');
        assert!(lower_gold(&slot, &printed_payload()).is_err());
        slot.card_id = "other:resource".into();
        assert!(lower_gold(&slot, &printed_payload()).unwrap().is_none());
    }
}
