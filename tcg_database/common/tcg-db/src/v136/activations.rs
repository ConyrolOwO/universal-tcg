//! Lower reviewed active abilities whose timing, payment and resolution agree.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Cost, CostBundle, CostStage, Effect, ObjectCostAction, TimingOverride},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, MoveReason, TokenDestination},
};

use super::super::{
    Unsupported,
    linked_exits::{gold_template, printed_keyword, queue_gold},
    resource_gear::GOLD,
    source::LegacySlot,
    spells,
    tokens::RECRUIT,
};
use super::{
    board_zones, fields, lower_body_with_targets, lower_trigger_target, object, self_filter,
    zone_kind,
};

const ACTIVATED: &str = "ability/riftbound.activated";

pub(in crate::v136) fn lower_verified_activation(
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<Effect>, Unsupported> {
    if let Some(profile) = reviewed_profile(metadata, registrations) {
        let body = registrations[0]["args"]["then"]
            .as_array()
            .ok_or_else(|| Unsupported::new(ACTIVATED, "reviewed ability has no body"))?;
        return profile.lower(id, body).map(Some);
    }
    lower_verified_might_activation(metadata, registrations, id)
}

/// Require the shared frozen card definition before exporting a producer.
pub(in crate::v136) fn verified_activation_token(
    metadata: &Value,
    registrations: &[Value],
) -> Option<&'static str> {
    metadata.get("unit_token_templates")?;
    match reviewed_profile(metadata, registrations)?.resolution {
        Resolution::Recruit(_) => Some(RECRUIT),
        _ => None,
    }
}

/// Verify the printed Legend activation whose Gold remains independent of its return target.
pub(in crate::v136) fn lower_bloodharbor(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Effect>, Unsupported> {
    if slot.card_id != "riftbound:bloodharbor-ripper" || slot.slot != "rules" {
        return Ok(None);
    }
    const TEXT: &str = ":rb_energy_1:, :rb_exhaust:: Return a friendly unit at a battlefield to its owner’s hand. Play a Gold gear token exhausted. _(It has “[Reaction][>] Kill this, :rb_exhaust:: [Add] :rb_rune_rainbow:.”)_";
    let profile = Profile {
        source: Source::Legend,
        energy: 1,
        fury_power: false,
        action_timing: false,
        keywords: &[],
        target: Some(Target::FriendlyUnitAtBattlefield),
        resolution: Resolution::ReturnAndGold,
    };
    let domains = json!(["fury", "chaos"]);
    let metadata = json!({
        "activation_entry":null, "compiler":"reviewed_effects", "domains":domains, "energy":0,
        "gear_token_templates":{"Gold":gold_template()}, "hidden":false, "keywords":["Add", "Reaction"],
        "kind":"legend", "legend_ability_keywords":[], "legend_ability_timing":"normal",
        "legend_runtime_version":1, "might":null, "power":0, "reviewed_effect_introduced":61,
        "reviewed_effect_requirements":["composed_activation"], "timing":"reaction"
    });
    let registration = profile.registration();
    if slot.status != "executable"
        || slot.source_text != TEXT
        || slot.metadata != metadata
        || slot.instructions.as_slice() != std::slice::from_ref(&registration)
        || gameplay["card_types"] != json!(["legend"])
        || gameplay["domains"] != domains
        || gameplay["cost"] != json!({"energy":null, "power":null})
        || gameplay["token_card_ids"] != json!([GOLD])
        || gameplay["keywords"]
            != json!([
                printed_keyword("Reaction", false),
                printed_keyword("Add", false)
            ])
    {
        return Err(Unsupported::new(
            ACTIVATED,
            "the signed Legend activation, target or effective Gold reference changed",
        ));
    }
    let body = registration["args"]["then"]
        .as_array()
        .expect("reviewed activation tape");
    profile.lower("rules-0".into(), body).map(Some)
}

#[derive(Clone, Copy)]
enum Source {
    Gear,
    BattlefieldUnit,
    Legend,
}

impl Source {
    fn legacy(self) -> (&'static str, &'static str, i32, i32) {
        match self {
            Self::Gear => ("gear", "gear_runtime_version", 7, 54),
            Self::BattlefieldUnit => ("unit", "permanent_runtime_version", 26, 54),
            Self::Legend => ("legend", "legend_runtime_version", 1, 61),
        }
    }

    fn site(self) -> (Vec<String>, FilterExpr) {
        match self {
            Self::Gear => (
                board_zones(),
                FilterExpr::AnyOf {
                    filters: vec![owned_zone("base"), zone_kind("battlefield")],
                },
            ),
            Self::BattlefieldUnit => (vec!["battlefield".into()], zone_kind("battlefield")),
            Self::Legend => (vec!["legend".into()], owned_zone("legend")),
        }
    }
}

#[derive(Clone, Copy)]
enum Target {
    BoardUnit,
    FriendlyUnit,
    FriendlyUnitAtBattlefield,
}

impl Target {
    fn legacy(self) -> Value {
        match self {
            Self::BoardUnit => json!({"target_kind":"unit"}),
            Self::FriendlyUnit => json!({"target_kind":"unit", "controller":"actor"}),
            Self::FriendlyUnitAtBattlefield => {
                json!({"target_kind":"unit", "controller":"actor", "location":"battlefield"})
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Resolution {
    Recruit(i32),
    Damage(i32),
    Buff,
    Grant(&'static str),
    Relocate,
    ReturnAndGold,
}

impl Resolution {
    fn legacy(self) -> (&'static str, Value) {
        match self {
            Self::Recruit(count) => (
                "play_unit_tokens",
                json!({"rule":"riftbound.play_unit_tokens", "count":count, "location":"legal_destination",
                    "player":"actor", "ready":false, "token":recruit_template()}),
            ),
            Self::Damage(amount) => (
                "damage",
                json!({"rule":"riftbound.deal_damage", "amount":amount, "target":"$target"}),
            ),
            Self::Buff => (
                "buff",
                json!({"rule":"riftbound.buff", "targets":"$target"}),
            ),
            Self::Grant(name) => (
                "grant_keywords",
                json!({"rule":"riftbound.grant_keywords", "keywords":[{"name":name}],
                    "duration":"end_of_turn", "targets":"$target"}),
            ),
            Self::Relocate => (
                "move_unit",
                json!({"rule":"riftbound.move_declared_unit", "destination":"controller_base", "target":"$target"}),
            ),
            Self::ReturnAndGold => (
                "return",
                json!({"rule":"riftbound.return_units_to_owner_hand", "targets":"$target"}),
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct Profile {
    source: Source,
    energy: i32,
    fury_power: bool,
    action_timing: bool,
    keywords: &'static [&'static str],
    target: Option<Target>,
    resolution: Resolution,
}

const PROFILES: [Profile; 7] = [
    Profile {
        source: Source::Gear,
        energy: 0,
        fury_power: false,
        action_timing: false,
        keywords: &[],
        target: None,
        resolution: Resolution::Recruit(3),
    },
    Profile {
        source: Source::Legend,
        energy: 1,
        fury_power: false,
        action_timing: false,
        keywords: &[],
        target: None,
        resolution: Resolution::Recruit(1),
    },
    Profile {
        source: Source::BattlefieldUnit,
        energy: 0,
        fury_power: true,
        action_timing: false,
        keywords: &[],
        target: Some(Target::BoardUnit),
        resolution: Resolution::Damage(3),
    },
    Profile {
        source: Source::Legend,
        energy: 1,
        fury_power: false,
        action_timing: false,
        keywords: &[],
        target: Some(Target::FriendlyUnit),
        resolution: Resolution::Buff,
    },
    Profile {
        source: Source::Gear,
        energy: 1,
        fury_power: false,
        action_timing: false,
        keywords: &[],
        target: Some(Target::FriendlyUnitAtBattlefield),
        resolution: Resolution::Relocate,
    },
    Profile {
        source: Source::Legend,
        energy: 0,
        fury_power: false,
        action_timing: false,
        keywords: &["Ganking"],
        target: Some(Target::BoardUnit),
        resolution: Resolution::Grant("Ganking"),
    },
    Profile {
        source: Source::Legend,
        energy: 0,
        fury_power: false,
        action_timing: true,
        keywords: &["Action", "Tank"],
        target: Some(Target::FriendlyUnit),
        resolution: Resolution::Grant("Tank"),
    },
];

fn reviewed_profile(metadata: &Value, registrations: &[Value]) -> Option<Profile> {
    if metadata["compiler"] != "reviewed_effects"
        || metadata.get("activation_entry") != Some(&Value::Null)
        || registrations.len() != 1
    {
        return None;
    }
    let registration = &registrations[0];
    PROFILES.into_iter().find(|profile| {
        profile.matches_metadata(metadata) && *registration == profile.registration()
    })
}

impl Profile {
    fn legacy_timing(self) -> &'static str {
        if self.action_timing {
            "action"
        } else {
            "normal"
        }
    }

    fn matches_metadata(self, metadata: &Value) -> bool {
        let (kind, runtime, version, introduced) = self.source.legacy();
        let mut required = vec![
            "activation_entry",
            "compiler",
            "domains",
            "energy",
            "hidden",
            "keywords",
            "kind",
            "might",
            "power",
            "reviewed_effect_introduced",
            "reviewed_effect_requirements",
            "timing",
            runtime,
        ];
        if matches!(self.source, Source::Legend) {
            required.extend(["legend_ability_keywords", "legend_ability_timing"]);
            if metadata["legend_ability_keywords"] != json!(self.keywords)
                || metadata["legend_ability_timing"] != self.legacy_timing()
            {
                return false;
            }
        }
        if matches!(self.resolution, Resolution::Recruit(_)) {
            required.push("unit_token_templates");
            if metadata["unit_token_templates"] != json!({"Recruit":recruit_template()}) {
                return false;
            }
        }
        metadata["kind"] == kind
            && metadata[runtime] == version
            && metadata["reviewed_effect_introduced"] == introduced
            && metadata["reviewed_effect_requirements"] == json!(["composed_activation"])
            && metadata["timing"] == self.legacy_timing()
            && metadata["hidden"] == false
            && metadata["keywords"] == json!(self.keywords)
            && object(metadata, ACTIVATED)
                .and_then(|metadata| fields(metadata, &required, &[], ACTIVATED))
                .is_ok()
    }

    fn registration(self) -> Value {
        let (action, args) = self.resolution.legacy();
        let power = if self.fury_power {
            json!({"fury":1})
        } else {
            json!({})
        };
        let mut event = json!({"kind":"riftbound.activated", "action":action,
            "timing":self.legacy_timing(), "cost":{"energy":self.energy, "exhaust":true, "power":power}});
        if let Some(target) = self.target {
            event["effect_target"] = target.legacy();
        }
        if matches!(self.source, Source::BattlefieldUnit) {
            event["source_condition"] = json!("battlefield");
        }
        let mut then = vec![json!({"op":"CallRule", "args":args})];
        if matches!(self.resolution, Resolution::ReturnAndGold) {
            then.push(json!({"op":"CallRule", "args":{
                "rule":"riftbound.play_gear_tokens", "count":1, "location":"actor.base",
                "player":"actor", "ready":false, "token":gold_template()
            }}));
        }
        json!({"op":"RegisterAbility", "args":{"kind":"activated", "event":event, "then":then}})
    }

    fn lower(self, id: String, legacy_body: &[Value]) -> Result<Effect, Unsupported> {
        let targets = self
            .target
            .into_iter()
            .map(|target| lower_trigger_target(&target.legacy(), None, false, ACTIVATED))
            .collect::<Result<Vec<_>, _>>()?;
        let recipients = EntitySetExpr::Target {
            bind: "target".into(),
        };
        let body = match self.resolution {
            Resolution::Recruit(count) => vec![emit(Intent::PlayUnitTokens {
                player: PlayerExpr::Actor {},
                token_card: RECRUIT.into(),
                count: IntExpr::Constant { value: count },
                destination: TokenDestination::ChooseLegal {},
                ready: false,
            })],
            Resolution::Buff => vec![when_target_survives(Intent::AddCounters {
                targets: recipients,
                counter: "buff".into(),
                amount: IntExpr::Constant { value: 1 },
            })],
            Resolution::Relocate => vec![when_target_survives(Intent::Move {
                cards: recipients,
                to: actor_zone("base"),
                position: None,
                reason: Some(MoveReason::Relocate),
                preserve_orientation: true,
            })],
            Resolution::ReturnAndGold => vec![
                when_target_survives(Intent::ReturnToOwner {
                    cards: recipients,
                    zone: "hand".into(),
                }),
                queue_gold(PlayerExpr::Actor {}, 1),
            ],
            Resolution::Damage(_) | Resolution::Grant(_) => {
                lower_body_with_targets(legacy_body, &targets)?
            }
        };

        // The host declares targets and quotes Deflect with the printed price
        // before this atomic payment. Sources stay in place on announcement.
        // Retain the nominal prices for domain funding, Gear discounts, and
        // completion observers even when the committed price is lower.
        let mut payments = Vec::new();
        if self.energy > 0 {
            payments.push(resource("energy", self.energy));
        }
        if self.fury_power {
            payments.push(resource("power_fury", 1));
        }
        payments.push(Cost::Object {
            action: ObjectCostAction::Exhaust {},
            candidates: self_filter(),
            count: [1, 1],
            bind: None,
        });
        let (active_zones, site) = self.source.site();
        Ok(Effect::Activated {
            allow_consumed_source: false,
            objects_before_targets: false,
            id,
            active_zones,
            timing: TimingOverride::Named {
                timing: if self.action_timing {
                    "action"
                } else {
                    "own_main_priority"
                }
                .into(),
            },
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
            targets,
            condition: Some(BoolExpr::Matches {
                entity: EntityExpr::SelfEntity {},
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        site,
                        FilterExpr::ControlledBy {
                            player: PlayerExpr::Actor {},
                        },
                    ],
                }),
            }),
            usage_limit: None,
            body,
        })
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn owned_zone(zone: &str) -> FilterExpr {
    FilterExpr::InZone {
        zone: actor_zone(zone),
    }
}

fn recruit_template() -> Value {
    json!({"card_id":RECRUIT, "deflect":0, "might":1, "tags":["Recruit"]})
}

fn resource(name: &str, amount: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: name.into(),
        amount: IntExpr::Constant { value: amount },
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn when_target_survives(intent: Intent) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Compare {
            comparison: Comparison::Greater {},
            left: IntExpr::Count {
                entities: EntitySetExpr::Target {
                    bind: "target".into(),
                },
            },
            right: IntExpr::Constant { value: 0 },
        }),
        then: vec![emit(intent)],
        otherwise: Vec::new(),
    }
}

/// Keep the earlier verified ready-entry Might activation's archived shape.
fn lower_verified_might_activation(
    metadata: &Value,
    registrations: &[Value],
    id: String,
) -> Result<Option<Effect>, Unsupported> {
    let [registration] = registrations else {
        return Ok(None);
    };
    if metadata["kind"] != "gear"
        || metadata["compiler"] != "reviewed_effects"
        || metadata["reviewed_effect_introduced"] != 54
        || metadata["reviewed_effect_requirements"] != json!(["composed_activation"])
        || metadata["gear_runtime_version"] != 7
        || metadata["timing"] != "normal"
        || metadata.get("activation_entry") != Some(&Value::Null)
        || metadata["keywords"] != json!([])
        || registration["op"] != "RegisterAbility"
    {
        return Ok(None);
    }
    let ability = &registration["args"];
    let event = &ability["event"];
    if ability["kind"] != "activated"
        || event["kind"] != "riftbound.activated"
        || event["action"] != "modify_might"
        || event["timing"] != "normal"
        || event["cost"] != json!({"energy": 0, "exhaust": true, "power": {}})
        || event["effect_target"] != json!({"target_kind": "unit"})
    {
        return Ok(None);
    }
    let Some(body) = ability["then"].as_array() else {
        return Ok(None);
    };
    let [instruction] = body.as_slice() else {
        return Ok(None);
    };
    let args = &instruction["args"];
    if instruction["op"] != "ModifyStat"
        || args["targets"] != "$target"
        || args["stat"] != "might"
        || args["duration"] != "end_of_turn"
        || !args["delta"].as_i64().is_some_and(|delta| delta > 0)
    {
        return Ok(None);
    }

    let mechanism = "ability/riftbound.activated";
    fields(
        object(registration, mechanism)?,
        &["op", "args"],
        &[],
        mechanism,
    )?;
    fields(
        object(ability, mechanism)?,
        &["kind", "event", "then"],
        &[],
        mechanism,
    )?;
    fields(
        object(event, mechanism)?,
        &["kind", "action", "timing", "cost", "effect_target"],
        &[],
        mechanism,
    )?;
    let mut base_metadata = object(metadata, mechanism)?.clone();
    for field in [
        "activation_entry",
        "gear_runtime_version",
        "reviewed_effect_requirements",
    ] {
        base_metadata.remove(field);
    }
    spells::check_metadata(&Value::Object(base_metadata), false)?;

    let targets = vec![lower_trigger_target(
        &event["effect_target"],
        None,
        false,
        mechanism,
    )?];
    let body = lower_body_with_targets(body, &targets)?;
    Ok(Some(Effect::Activated {
        allow_consumed_source: false,
        objects_before_targets: false,
        id,
        active_zones: board_zones(),
        timing: TimingOverride::Inherit {},
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Object {
                    action: ObjectCostAction::Exhaust {},
                    candidates: self_filter(),
                    count: [1, 1],
                    bind: None,
                }],
            }],
        },
        targets,
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::AnyOf {
                filters: vec![
                    FilterExpr::InZone {
                        zone: ZoneExpr::Owned {
                            zone: "base".into(),
                            owner: PlayerExpr::Actor {},
                        },
                    },
                    zone_kind("battlefield"),
                ],
            }),
        }),
        usage_limit: None,
        body,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reviewed() -> (Value, Value) {
        (
            json!({
                "kind": "gear", "compiler": "reviewed_effects", "reviewed_effect_introduced": 54,
                "reviewed_effect_requirements": ["composed_activation"], "gear_runtime_version": 7,
                "timing": "normal", "activation_entry": null, "hidden": false, "keywords": []
            }),
            json!({
                "op": "RegisterAbility", "args": {
                    "kind": "activated", "event": {
                        "kind": "riftbound.activated", "action": "modify_might", "timing": "normal",
                        "cost": {"energy": 0, "exhaust": true, "power": {}},
                        "effect_target": {"target_kind": "unit"}
                    }, "then": [{"op": "ModifyStat", "args": {
                        "delta": 3, "stat": "might", "duration": "end_of_turn", "targets": "$target"
                    }}]
                }
            }),
        )
    }

    #[test]
    fn verified_gear_declares_target_before_a_cost_paid_by_the_source() {
        let (metadata, registration) = reviewed();
        let effect = lower_verified_activation(&metadata, &[registration], "rules-0".into())
            .unwrap()
            .unwrap();
        let typed = serde_json::to_value(effect).unwrap();
        assert_eq!(typed["kind"], "activated");
        assert_eq!(typed["active_zones"], json!(["base", "battlefield"]));
        assert_eq!(typed["timing"]["kind"], "inherit");
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["action"]["kind"],
            "exhaust"
        );
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["candidates"]["entity"]["kind"],
            "self"
        );
        assert_eq!(typed["targets"][0]["count"], json!([1, 1]));
        assert_eq!(
            typed["condition"]["filter"]["filters"][0]["zone"]["owner"]["kind"],
            "actor"
        );
        assert_eq!(
            typed["body"][0]["body"][0]["intent"]["modifier"]["amount"]["value"],
            3
        );
        assert!(typed["usage_limit"].is_null());
    }

    #[test]
    fn entry_payment_usage_and_extra_effect_variants_remain_unhandled() {
        let (metadata, registration) = reviewed();
        let mut exhausted = metadata.clone();
        exhausted["activation_entry"] = json!("exhausted");
        assert!(
            lower_verified_activation(&exhausted, std::slice::from_ref(&registration), "x".into())
                .unwrap()
                .is_none()
        );

        let mut cost = registration.clone();
        cost["args"]["event"]["cost"]["energy"] = json!(1);
        assert!(
            lower_verified_activation(&metadata, &[cost], "x".into())
                .unwrap()
                .is_none()
        );
        let mut limit = registration.clone();
        limit["args"]["event"]["once_per_turn"] = json!(true);
        assert!(lower_verified_activation(&metadata, &[limit], "x".into()).is_err());
        assert!(
            lower_verified_activation(&metadata, &[registration.clone(), registration], "x".into())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn reviewed_legend_charges_energy_and_exhaust_then_queues_one_token() {
        let metadata = json!({
            "activation_entry":null, "compiler":"reviewed_effects", "domains":["mind", "order"],
            "energy":0, "hidden":false, "keywords":[], "kind":"legend", "legend_ability_keywords":[],
            "legend_ability_timing":"normal", "legend_runtime_version":1, "might":null, "power":0,
            "reviewed_effect_introduced":61, "reviewed_effect_requirements":["composed_activation"],
            "timing":"normal", "unit_token_templates":{"Recruit": {
                "card_id":"riftbound:recruit", "deflect":0, "might":1, "tags":["Recruit"]
            }},
        });
        let registration = json!({"op":"RegisterAbility", "args": {"kind":"activated", "event": {
            "kind":"riftbound.activated", "action":"play_unit_tokens", "timing":"normal",
            "cost":{"energy":1, "exhaust":true, "power":{}}
        }, "then":[{"op":"CallRule", "args":{"rule":"riftbound.play_unit_tokens", "count":1,
            "location":"legal_destination", "player":"actor", "ready":false,
            "token":{"card_id":"riftbound:recruit", "deflect":0, "might":1, "tags":["Recruit"]}
        }}]}});
        let registrations = std::slice::from_ref(&registration);
        assert_eq!(
            verified_activation_token(&metadata, registrations),
            Some(RECRUIT)
        );
        let effect = lower_verified_activation(&metadata, registrations, "rules-0".into())
            .unwrap()
            .unwrap();
        let Effect::Activated { body, .. } = &effect else {
            panic!("expected an active ability");
        };
        assert!(
            matches!(body.as_slice(), [Instruction::EmitIntent { intent, .. }]
            if matches!(intent.as_ref(), Intent::PlayUnitTokens {
                destination: TokenDestination::ChooseLegal {}, ready: false, ..
            }))
        );
        let typed = serde_json::to_value(effect).unwrap();
        assert_eq!(typed["active_zones"], json!(["legend"]));
        assert_eq!(typed["timing"]["timing"], "own_main_priority");
        assert_eq!(typed["targets"], json!([]));
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["resource"],
            "energy"
        );
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][1]["action"]["kind"],
            "exhaust"
        );
        assert_eq!(typed["body"][0]["intent"]["kind"], "play_unit_tokens");
        let mut substituted = metadata.clone();
        substituted["unit_token_templates"]["Recruit"]["deflect"] = json!(1);
        assert!(verified_activation_token(&substituted, registrations).is_none());
        let mut instant = registration;
        instant["args"]["then"][0]["args"]["location"] = json!("actor.base");
        assert!(
            lower_verified_activation(&metadata, &[instant], "rules-0".into())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn bloodharbor_keeps_gold_outside_the_return_target_guard() {
        let mut slot = LegacySlot {
            card_id: "riftbound:bloodharbor-ripper".into(),
            revision_id: "208d82596077ead0219591f12e4b1b234eb30e41fd39d80dcdc7b9e00e5b58bd".into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: ":rb_energy_1:, :rb_exhaust:: Return a friendly unit at a battlefield to its owner’s hand. Play a Gold gear token exhausted. _(It has “[Reaction][>] Kill this, :rb_exhaust:: [Add] :rb_rune_rainbow:.”)_".into(),
            instructions: vec![json!({"op":"RegisterAbility", "args":{
                "event":{"action":"return", "cost":{"energy":1, "exhaust":true, "power":{}},
                    "effect_target":{"controller":"actor", "location":"battlefield", "target_kind":"unit"},
                    "kind":"riftbound.activated", "timing":"normal"},
                "kind":"activated", "then":[
                    {"op":"CallRule", "args":{"rule":"riftbound.return_units_to_owner_hand", "targets":"$target"}},
                    {"op":"CallRule", "args":{"count":1, "location":"actor.base", "player":"actor", "ready":false,
                        "rule":"riftbound.play_gear_tokens", "token":{"card_id":"riftbound:gold", "power":1}}}
                ]
            }})],
            metadata: json!({
                "activation_entry":null, "compiler":"reviewed_effects", "domains":["fury", "chaos"], "energy":0,
                "gear_token_templates":{"Gold":{"card_id":"riftbound:gold", "power":1}},
                "hidden":false, "keywords":["Add", "Reaction"], "kind":"legend", "legend_ability_keywords":[],
                "legend_ability_timing":"normal", "legend_runtime_version":1, "might":null, "power":0,
                "reviewed_effect_introduced":61, "reviewed_effect_requirements":["composed_activation"], "timing":"reaction"
            }),
            program_sha256: None,
        };
        let gameplay = json!({
            "card_types":["legend"], "domains":["fury", "chaos"], "cost":{"energy":null, "power":null},
            "token_card_ids":["riftbound:gold"], "keywords":[printed_keyword("Reaction", false), printed_keyword("Add", false)]
        });
        let effect = lower_bloodharbor(&slot, &gameplay).unwrap().unwrap();
        let typed = serde_json::to_value(effect).unwrap();
        assert_eq!(typed["active_zones"], json!(["legend"]));
        assert_eq!(typed["timing"]["timing"], "own_main_priority");
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["resource"],
            "energy"
        );
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][1]["action"]["kind"],
            "exhaust"
        );
        assert_eq!(
            typed["body"][0]["then"][0]["intent"]["kind"],
            "return_to_owner"
        );
        assert_eq!(typed["body"][1]["intent"]["kind"], "queue_token_plays");
        assert_eq!(typed["body"].as_array().unwrap().len(), 2);
        slot.metadata["legend_ability_timing"] = json!("reaction");
        assert!(lower_bloodharbor(&slot, &gameplay).is_err());
    }

    #[test]
    fn reviewed_battlefield_source_pays_printed_power_and_targets_any_board_unit() {
        let metadata = json!({
            "activation_entry":null, "compiler":"reviewed_effects", "domains":["fury"],
            "energy":5, "hidden":false, "keywords":[], "kind":"unit", "might":5,
            "permanent_runtime_version":26, "power":0, "reviewed_effect_introduced":54,
            "reviewed_effect_requirements":["composed_activation"], "timing":"normal",
        });
        let registration = json!({"op":"RegisterAbility", "args": {"kind":"activated", "event": {
            "kind":"riftbound.activated", "action":"damage", "timing":"normal",
            "cost":{"energy":0, "exhaust":true, "power":{"fury":1}}, "source_condition":"battlefield",
            "effect_target":{"target_kind":"unit"},
        }, "then":[{"op":"CallRule", "args":{"rule":"riftbound.deal_damage", "target":"$target", "amount":3}}]}});
        let effect = lower_verified_activation(
            &metadata,
            std::slice::from_ref(&registration),
            "rules-0".into(),
        )
        .unwrap()
        .unwrap();
        let typed = serde_json::to_value(effect).unwrap();
        assert_eq!(typed["active_zones"], json!(["battlefield"]));
        assert_eq!(
            typed["cost"]["stages"][0]["payments"][0]["resource"],
            "power_fury"
        );
        assert_eq!(typed["targets"][0]["count"], json!([1, 1]));
        assert!(
            typed["targets"][0]["item_filter"]
                .to_string()
                .contains("base")
        );
        assert_eq!(typed["body"][0]["op"], "for_each");

        let mut source_on_board = registration;
        source_on_board["args"]["event"]
            .as_object_mut()
            .unwrap()
            .remove("source_condition");
        assert!(
            lower_verified_activation(&metadata, &[source_on_board], "rules-0".into())
                .unwrap()
                .is_none()
        );
    }
}
