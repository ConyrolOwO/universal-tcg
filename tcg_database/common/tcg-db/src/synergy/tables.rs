//! 声明式 `intent-events.yaml` 与 `dialect-op-signatures.yaml` 解析与完整性校验。

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::model::{EventClass, ModPolarity, PortVia, SeatRel, Timing};
use crate::ir::validation::SchemaDict;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IntentEventsTable {
    pub game_id: String,
    pub schema_version: u16,
    pub events: BTreeMap<String, DialectEventSpec>,
    pub intents: BTreeMap<String, IntentEmissionSpec>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DialectEventSpec {
    pub event_class: EventClass,
    #[serde(default)]
    pub required_card_types: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IntentEmissionSpec {
    #[serde(default)]
    pub events: Vec<String>,
    #[serde(default)]
    pub derived_events: Vec<String>,
}

impl IntentEmissionSpec {
    pub fn all_events(&self) -> impl Iterator<Item = &str> {
        self.events
            .iter()
            .chain(&self.derived_events)
            .map(String::as_str)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DialectOpSignaturesTable {
    pub game_id: String,
    pub schema_version: u16,
    #[serde(default)]
    pub dialect_ops: BTreeMap<String, DialectOpPortSpec>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DialectOpPortSpec {
    pub summary: String,
    #[serde(default)]
    pub calls_subroutine_arg_index: Option<usize>,
    #[serde(default)]
    pub produces: Vec<DeclProducePort>,
    #[serde(default)]
    pub consumes: Vec<DeclConsumePort>,
    #[serde(default)]
    pub modifies: Vec<DeclModifyPort>,
    #[serde(default)]
    pub answers: Vec<DeclAnswerPort>,
    #[serde(default)]
    pub fetches: Vec<DeclFetchPort>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeclProducePort {
    pub events: Vec<String>,
    #[serde(default)]
    pub target_arg_index: Option<usize>,
    #[serde(default)]
    pub card_arg_index: Option<usize>,
    #[serde(default)]
    pub zone_arg_index: Option<usize>,
    #[serde(default)]
    pub max_energy_arg_index: Option<usize>,
    #[serde(default)]
    pub use_first_play_target: bool,
    #[serde(default)]
    pub self_subject: bool,
    #[serde(default)]
    pub card_types: Vec<String>,
    #[serde(default)]
    pub controller: SeatRel,
    #[serde(default)]
    pub zone_from: Vec<String>,
    #[serde(default)]
    pub zone_to: Vec<String>,
    #[serde(default)]
    pub timing: Timing,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeclConsumePort {
    #[serde(default)]
    pub event: Option<String>,
    pub event_class: EventClass,
    pub via: PortVia,
    #[serde(default)]
    pub target_arg_index: Option<usize>,
    #[serde(default)]
    pub zone_arg_index: Option<usize>,
    #[serde(default)]
    pub max_energy_arg_index: Option<usize>,
    #[serde(default)]
    pub self_subject: bool,
    #[serde(default)]
    pub card_types: Vec<String>,
    #[serde(default)]
    pub controller: SeatRel,
    #[serde(default)]
    pub zone_from: Vec<String>,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub counter: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeclModifyPort {
    pub polarity: ModPolarity,
    #[serde(default)]
    pub target_arg_index: Option<usize>,
    #[serde(default)]
    pub use_first_play_target: bool,
    #[serde(default)]
    pub self_target: bool,
    #[serde(default)]
    pub card_types: Vec<String>,
    #[serde(default)]
    pub controller: SeatRel,
    #[serde(default)]
    pub zones: Vec<String>,
    #[serde(default)]
    pub boosts_might: bool,
    #[serde(default)]
    pub suppressed_rule: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeclAnswerPort {
    #[serde(default)]
    pub target_arg_index: Option<usize>,
    #[serde(default)]
    pub use_first_play_target: bool,
    #[serde(default)]
    pub chain_target: bool,
    #[serde(default)]
    pub card_types: Vec<String>,
    #[serde(default)]
    pub zones: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeclFetchPort {
    #[serde(default)]
    pub card_types: Vec<String>,
    #[serde(default)]
    pub zone_arg_index: Option<usize>,
    #[serde(default)]
    pub max_energy_arg_index: Option<usize>,
    #[serde(default)]
    pub zone_from: Vec<String>,
    #[serde(default)]
    pub zone_to: Vec<String>,
}

impl IntentEventsTable {
    pub fn parse_and_validate(yaml: &str, dict: &SchemaDict) -> Result<Self, String> {
        let table: Self = serde_saphyr::from_str(yaml)
            .map_err(|e| format!("intent-events.yaml parse error: {e}"))?;
        if table.game_id != dict.game_id {
            return Err(format!(
                "intent-events.yaml game_id '{}' != schema-dict game_id '{}'",
                table.game_id, dict.game_id
            ));
        }
        for event in &dict.events {
            if !table.events.contains_key(event) {
                return Err(format!(
                    "schema-dict event '{event}' is missing from intent-events.yaml"
                ));
            }
        }
        for (event, spec) in &table.events {
            if !dict.events.contains(event) {
                return Err(format!(
                    "intent-events.yaml declares unknown event '{event}' not in schema-dict"
                ));
            }
            for ct in &spec.required_card_types {
                if !dict.card_types.contains(ct) {
                    return Err(format!(
                        "intent-events.yaml event '{event}' references unknown card_type '{ct}'"
                    ));
                }
            }
        }
        for (intent, emission) in &table.intents {
            for ev in emission.all_events() {
                if !table.events.contains_key(ev) {
                    return Err(format!(
                        "intent-events.yaml intent '{intent}' maps to undeclared event '{ev}'"
                    ));
                }
            }
        }
        Ok(table)
    }

    /// 供尚未编写独立 `intent-events.yaml` 的跨游戏最小候选包（如 PTCG / MTG 单测冒烟）构造默认表。
    pub fn minimal_for_smoke_test(dict: &SchemaDict) -> Self {
        let mut events = BTreeMap::new();
        for ev in &dict.events {
            let class = if ev.contains("enter") {
                EventClass::Enter
            } else if ev.contains("die") || ev.contains("leave") {
                EventClass::Leave
            } else if ev.contains("attack") {
                EventClass::Attack
            } else if ev.contains("draw") {
                EventClass::Draw
            } else {
                EventClass::Play
            };
            events.insert(
                ev.clone(),
                DialectEventSpec {
                    event_class: class,
                    required_card_types: Vec::new(),
                },
            );
        }
        let all_known_intents = [
            "add_counters",
            "add_group_modifier",
            "add_modifier",
            "add_resource",
            "attach",
            "award_points",
            "change_keyword",
            "counter_chain_item",
            "deal_allocated_damage",
            "deal_damage",
            "deal_damage_batch",
            "deal_group_damage",
            "destroy",
            "destroy_by",
            "detach",
            "discard_deck_top",
            "draw",
            "gain_life",
            "grant_controlled_zone_visibility_until_turn_end",
            "grant_keywords",
            "grant_next_play_repeat_until_turn_end",
            "grant_play_modifier_until_turn_end",
            "inspect_prefix",
            "inspect_reorder",
            "inspect_top",
            "move",
            "move_along_routes",
            "move_prefix",
            "move_to_owner",
            "pay_cost",
            "play_unit_tokens",
            "queue_extra_turn",
            "queue_token_plays",
            "queue_token_plays_in_kind",
            "register_turn_replacement",
            "restrict_play_until_turn_end",
            "return_to_owner",
            "reveal",
            "reveal_zone_for_resolution",
            "set_counter",
            "set_group_orientation",
            "set_orientation",
            "shuffle",
            "win_game",
        ];
        let mut intents = BTreeMap::new();
        for name in all_known_intents {
            intents.insert(name.to_owned(), IntentEmissionSpec::default());
        }
        Self {
            game_id: dict.game_id.clone(),
            schema_version: 1,
            events,
            intents,
        }
    }
}

impl DialectOpSignaturesTable {
    pub fn parse_and_validate(
        yaml: &str,
        dict: &SchemaDict,
        intent_events: &IntentEventsTable,
    ) -> Result<Self, String> {
        let table: Self = serde_saphyr::from_str(yaml)
            .map_err(|e| format!("dialect-op-signatures.yaml parse error: {e}"))?;
        if table.game_id != dict.game_id {
            return Err(format!(
                "dialect-op-signatures.yaml game_id '{}' != schema-dict game_id '{}'",
                table.game_id, dict.game_id
            ));
        }
        let mut missing = BTreeSet::new();
        for op_name in dict.dialect_ops.keys() {
            if !table.dialect_ops.contains_key(op_name) {
                missing.insert(op_name.clone());
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "schema-dict dialect_ops missing from dialect-op-signatures.yaml: {:?}",
                missing
            ));
        }
        for (op_name, spec) in &table.dialect_ops {
            if !dict.dialect_ops.contains_key(op_name) {
                return Err(format!(
                    "dialect-op-signatures.yaml declares unknown dialect_op '{op_name}' not in schema-dict"
                ));
            }
            for prod in &spec.produces {
                for ev in &prod.events {
                    if !intent_events.events.contains_key(ev) {
                        return Err(format!(
                            "dialect_op '{op_name}' references unknown event '{ev}'"
                        ));
                    }
                }
                for ct in &prod.card_types {
                    if !dict.card_types.contains(ct) {
                        return Err(format!(
                            "dialect_op '{op_name}' produces unknown card_type '{ct}'"
                        ));
                    }
                }
            }
            for cons in &spec.consumes {
                if let Some(ev) = &cons.event
                    && !intent_events.events.contains_key(ev)
                {
                    return Err(format!(
                        "dialect_op '{op_name}' consumes unknown event '{ev}'"
                    ));
                }
                for ct in &cons.card_types {
                    if !dict.card_types.contains(ct) {
                        return Err(format!(
                            "dialect_op '{op_name}' consumes unknown card_type '{ct}'"
                        ));
                    }
                }
            }
            for m in &spec.modifies {
                for ct in &m.card_types {
                    if !dict.card_types.contains(ct) {
                        return Err(format!(
                            "dialect_op '{op_name}' modifies unknown card_type '{ct}'"
                        ));
                    }
                }
            }
            for a in &spec.answers {
                for ct in &a.card_types {
                    if !dict.card_types.contains(ct) {
                        return Err(format!(
                            "dialect_op '{op_name}' answers unknown card_type '{ct}'"
                        ));
                    }
                }
            }
            for f in &spec.fetches {
                for ct in &f.card_types {
                    if !dict.card_types.contains(ct) {
                        return Err(format!(
                            "dialect_op '{op_name}' fetches unknown card_type '{ct}'"
                        ));
                    }
                }
            }
        }
        Ok(table)
    }

    pub fn empty_for_smoke_test(dict: &SchemaDict) -> Self {
        Self {
            game_id: dict.game_id.clone(),
            schema_version: 1,
            dialect_ops: BTreeMap::new(),
        }
    }
}
