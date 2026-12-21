//! Two signed target registrations with distinct source-incarnation policies.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, TargetSpec, TriggerCapture},
    expr::{Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
};

use super::{
    LegacySlot, Unsupported, board_filter, exclude_self, lower_body_with_targets, self_filter,
    zone_kind,
};

const CRACKSHOT: &str = "riftbound:crackshot-corsair";
const BOUNCER: &str = "riftbound:zaunite-bouncer";

struct Registration {
    revision: &'static str,
    program: &'static str,
    text: &'static str,
    kind: &'static str,
    metadata: Value,
    event: Value,
    body: Vec<Value>,
}

fn crackshot() -> Registration {
    Registration {
        revision: "a41f9430d9a1d545e3d38ca8a5553ff8b2de8e762ce00a41f68f4772642f586d",
        program: "4709c26213bda27a75a58ba0fc05b2715f893f6ae641545da8899b6833550cfc",
        text: "When I attack, deal 1 to an enemy unit here.",
        kind: "attack",
        metadata: json!({"accelerate": false, "compiler": "combat_triggers", "domains": ["body"],
            "energy": 3, "hidden": false, "keywords": [], "kind": "unit", "might": 3,
            "permanent_runtime_version": 12, "power": 0, "timing": "normal"}),
        event: json!({"kind":"attack", "unit":"source", "track_source_since":true,
            "combat_target":{"controller":"enemy","location":"source"}}),
        body: vec![
            json!({"op":"CallRule","args":{"rule":"riftbound.deal_damage","target":"$target","amount":1}}),
        ],
    }
}

fn bouncer() -> Registration {
    Registration {
        revision: "74adf963ac14cc872791e1a8e49b27cee96bfaa00d59b10ed52b0837c1e828f7",
        program: "f96676ce6c9ae6ed55f573d86fdc28c84db8705de3c64af7a720894853ef07a6",
        text: "When you play me, return another unit at a battlefield to its owner’s hand.",
        kind: "play_card",
        metadata: json!({"compiler": "reviewed_effects", "domains": ["chaos"], "energy": 4,
            "hidden": false, "keywords": [], "kind": "unit", "might": 2, "permanent_runtime_version": 26,
            "power": 2, "reviewed_effect_introduced": 47, "reviewed_effect_requirements": [], "timing": "normal"}),
        event: json!({"kind":"play_card", "object":"source", "track_source_since":true,
            "effect_target":{"target_kind":"unit","location":"battlefield","exclude_source":true}}),
        body: vec![
            json!({"op":"CallRule","args":{"rule":"riftbound.return_units_to_owner_hand","targets":"$target"}}),
        ],
    }
}

impl Registration {
    fn instruction(&self) -> Value {
        json!({"op":"RegisterAbility","args":{"kind":"triggered","event":self.event,"then":self.body}})
    }
}

pub(in crate::v136) fn lower(
    slot: &LegacySlot,
    metadata: &Value,
    registrations: &[Value],
    id: &str,
) -> Result<Option<Effect>, Unsupported> {
    let expected = match slot.card_id.as_str() {
        CRACKSHOT => crackshot(),
        BOUNCER => bouncer(),
        _ => return Ok(None),
    };
    let tape = [expected.instruction()];
    if id != "rules-0"
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != expected.revision
        || slot.program_sha256.as_deref() != Some(expected.program)
        || slot.source_text != expected.text
        || slot.metadata != expected.metadata
        || *metadata != expected.metadata
        || slot.instructions != tape
        || registrations != tape
    {
        return Err(Unsupported::new(
            "ability.signed_battle_target",
            "the source identity, registration or target contract differs from the verified rules slot",
        ));
    }

    let unit = FilterExpr::CardType {
        card_type: "unit".into(),
    };
    let (active_zones, filters) = if expected.kind == "attack" {
        // Require the original source in the candidate's current Board zone.
        // An absent or new incarnation then produces no target without a stale zone lookup.
        let here = FilterExpr::Compare {
            comparison: Comparison::Greater {},
            left: IntExpr::Count {
                entities: EntitySetExpr::ZoneMembers {
                    zone: ZoneExpr::EntityZone {
                        entity: EntityExpr::CurrentTarget {},
                    },
                    filter: Box::new(self_filter()),
                },
            },
            right: IntExpr::Constant { value: 0 },
        };
        let enemy = FilterExpr::Not {
            filter: Box::new(FilterExpr::ControlledBy {
                player: PlayerExpr::Actor {},
            }),
        };
        (
            vec!["battlefield".into()],
            vec![unit, board_filter(), enemy, here],
        )
    } else {
        // The exclusion compares the captured object, so a later incarnation
        // can be chosen while any other legal target survives the source's exit.
        (
            vec!["base".into(), "battlefield".into()],
            vec![unit, zone_kind("battlefield"), exclude_self()],
        )
    };
    let targets = vec![TargetSpec {
        bind: "target".into(),
        count: [1, 1],
        item_filter: FilterExpr::All { filters },
        group_constraint: None,
    }];
    let body = lower_body_with_targets(&expected.body, &targets)?;
    Ok(Some(Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id: id.into(),
        active_zones,
        event: Box::new(EventFilter {
            event: expected.kind.into(),
            player: None,
            subject: Some(self_filter()),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sha2::{Digest, Sha256};

    use crate::{
        ir::{
            CardBehaviorIR,
            validation::{parse_schema_dict, validate_card_ir},
        },
        v136::{SlotState, lower_slot},
    };

    use super::*;

    fn frozen(card: &str, expected: Registration) -> LegacySlot {
        let instructions = vec![expected.instruction()];
        let program_sha256 = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(program_sha256, expected.program);
        LegacySlot {
            card_id: card.into(),
            revision_id: expected.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: expected.text.into(),
            instructions,
            metadata: expected.metadata,
            program_sha256: Some(program_sha256),
        }
    }

    fn lower_source(slot: &LegacySlot) -> Result<CardBehaviorIR, Unsupported> {
        let mut card = CardBehaviorIR {
            card: slot.card_id.clone(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        let state = lower_slot(
            slot,
            &json!({"card_types":["unit"]}),
            &BTreeMap::new(),
            &mut card,
        )?;
        assert!(matches!(state, SlotState::GenericIr));
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.insert(card.card.clone());
        validate_card_ir(&dict, &card).unwrap();
        Ok(card)
    }

    #[test]
    fn attack_checks_for_the_original_source_in_the_target_current_board_zone() {
        let card = lower_source(&frozen(CRACKSHOT, crackshot())).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["active_zones"], json!(["battlefield"]));
        assert_eq!(effect["event"]["event"], "attack");
        assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
        assert_eq!(effect["targets"][0]["count"], json!([1, 1]));
        let filters = effect["targets"][0]["item_filter"]["filters"]
            .as_array()
            .unwrap();
        assert_eq!(filters[0]["card_type"], "unit");
        assert_eq!(filters[1]["filters"][0]["zone"], "base");
        assert_eq!(filters[1]["filters"][1]["zone"], "battlefield");
        assert_eq!(filters[2]["filter"]["kind"], "controlled_by");
        assert_eq!(filters[2]["filter"]["player"]["kind"], "actor");
        assert_eq!(filters[3]["comparison"]["kind"], "greater");
        let members = &filters[3]["left"]["entities"];
        assert_eq!(members["kind"], "zone_members");
        assert_eq!(members["zone"]["kind"], "entity_zone");
        assert_eq!(members["zone"]["entity"]["kind"], "current_target");
        assert_eq!(members["filter"]["entity"]["kind"], "self");
        assert_eq!(effect["body"][0]["entities"]["bind"], "target");
        let intent = &effect["body"][0]["body"][0]["intent"];
        assert_eq!(intent["kind"], "deal_damage");
        assert_eq!(intent["source"]["kind"], "self");
        assert_eq!(intent["amount"]["value"], 1);
    }

    #[test]
    fn entering_excludes_only_the_original_source_and_returns_to_owner() {
        let card = lower_source(&frozen(BOUNCER, bouncer())).unwrap();
        let effect = serde_json::to_value(&card.effects[0]).unwrap();
        assert_eq!(effect["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(effect["event"]["event"], "play_card");
        assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
        assert!(effect["condition"].is_null());
        assert_eq!(effect["targets"][0]["count"], json!([1, 1]));
        let filters = effect["targets"][0]["item_filter"]["filters"]
            .as_array()
            .unwrap();
        assert_eq!(filters.len(), 3);
        assert_eq!(filters[0]["card_type"], "unit");
        assert_eq!(filters[1]["zone"], "battlefield");
        assert_eq!(filters[2]["kind"], "not");
        assert_eq!(filters[2]["filter"]["entity"]["kind"], "self");
        let branch = &effect["body"][0];
        assert_eq!(branch["condition"]["left"]["entities"]["bind"], "target");
        assert_eq!(branch["then"][0]["intent"]["kind"], "return_to_owner");
        assert_eq!(branch["then"][0]["intent"]["zone"], "hand");
        assert_eq!(branch["else"], json!([]));
    }

    #[test]
    fn a_similar_registration_must_keep_the_verified_identity_and_complete_tape() {
        for changed in [
            "revision",
            "metadata",
            "text",
            "body",
            "second_registration",
            "other_card",
        ] {
            let mut slot = frozen(CRACKSHOT, crackshot());
            match changed {
                "revision" => slot.revision_id.clear(),
                "metadata" => slot.metadata["target_filter"] = json!({"target_kind":"unit"}),
                "text" => slot.source_text.push('!'),
                "body" => slot.instructions[0]["args"]["then"][0]["args"]["amount"] = json!(2),
                "second_registration" => slot.instructions.push(slot.instructions[0].clone()),
                "other_card" => slot.card_id = "riftbound:unreviewed".into(),
                _ => unreachable!(),
            }
            let failure = lower_source(&slot).unwrap_err();
            let expected = if changed == "other_card" {
                "ability/attack"
            } else {
                "ability.signed_battle_target"
            };
            assert_eq!(failure.mechanism, expected, "{changed}");
        }
    }
}
