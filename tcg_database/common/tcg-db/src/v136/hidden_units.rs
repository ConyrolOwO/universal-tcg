//! Verified printed Hidden unit routes and their post-deployment triggers.

use serde_json::{Map, Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, Effect, EventFilter, GrantDuration, PlayGrant, PlaySpec, TargetSpec,
        TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::Instruction,
};

use super::{LegacySlot, Unsupported, hidden, instructions::lower_body_with_targets};

const HEADING: &str =
    "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_";
const SOURCE_ZONES: [&str; 2] = ["hand", "champion"];

#[derive(Clone, Copy)]
enum PostPlay {
    None,
    SelfMight,
    LocalDamage,
}

struct UnitPin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    domain: &'static str,
    energy: u32,
    might: u32,
    post_play: PostPlay,
}

const PINS: &[UnitPin] = &[
    UnitPin {
        card: "riftbound:pakaa-cub",
        revision: "85e4c2ddb3f217c9bb9de60da81ca1662f115a0ff09d4e30884fc0fc5ebdbfd2",
        program: "b8a165f44d609cc1e26e1bb42b9a8e35c4f014c5bfe670bdd7b0d421116411c3",
        domain: "body",
        energy: 3,
        might: 3,
        post_play: PostPlay::None,
    },
    UnitPin {
        card: "riftbound:teemo-scout",
        revision: "1ce69ca14a43ae51f5d5c6ebf693fedfb93a5fcb1aa9a52de51af5a1f2460c09",
        program: "59b262001e9a0796e6aa163fd29e7f6ec22ddf181f4aef01151bca8d11071661",
        domain: "chaos",
        energy: 2,
        might: 1,
        post_play: PostPlay::SelfMight,
    },
    UnitPin {
        card: "riftbound:mischievous-marai",
        revision: "282cf0d015a7d20075cf02d6d80ff31c84abb202aab451af02fa7af78fd0faf8",
        program: "e640cbfce5e7e8f35945b5ef501b9eb194a857e48f9d1b071c880dfa340a29ef",
        domain: "fury",
        energy: 2,
        might: 2,
        post_play: PostPlay::LocalDamage,
    },
];

impl UnitPin {
    fn source_text(&self) -> String {
        let text = match self.post_play {
            PostPlay::None => "",
            PostPlay::SelfMight => "\nWhen you play me, give me +3 :rb_might: this turn.",
            PostPlay::LocalDamage => {
                "\nWhen you play me to a battlefield, deal 2 to an enemy unit here."
            }
        };
        format!("{HEADING}{text}")
    }

    fn source_data(&self) -> (Value, Vec<Value>) {
        let mut metadata = json!({
            "compiler":"catalog","domains":[self.domain],"energy":self.energy,"hidden":true,
            "keywords":["Hidden"],"kind":"unit","might":self.might,"permanent_runtime_version":1,
            "power":0,"timing":"normal"
        });
        let hidden_interceptor = json!({"op":"RegisterInterceptor","args":{
            "condition":{"target":"source"},"event":"riftbound.keyword_query",
            "modify":{"add_keywords":[{"name":"Hidden"}]},"source":"source"
        }});
        let mut instructions = Vec::new();
        if matches!(self.post_play, PostPlay::LocalDamage) {
            metadata["compiler"] = json!("reviewed_effects");
            metadata["permanent_runtime_version"] = json!(26);
            metadata["reviewed_effect_introduced"] = json!(60);
            metadata["reviewed_effect_requirements"] = json!(["battlefield_context"]);
        } else {
            instructions.push(hidden_interceptor);
        }
        if let Some((event, body)) = self.post_play.registration() {
            instructions.push(json!({"op":"RegisterAbility","args":{
                "kind":"triggered","event":event,"then":body
            }}));
        }
        (metadata, instructions)
    }

    fn effective_gameplay(&self) -> Map<String, Value> {
        [
            ("card_types", json!(["unit"])),
            ("domains", json!([self.domain])),
            ("cost", json!({"energy":self.energy,"power":null})),
            ("stats", json!({"might":self.might,"might_bonus":null})),
            ("effect_constraints", json!({})),
            (
                "keywords",
                json!([{"name":"Hidden","source_listed":true,"is_cost_keyword":false,
                    "is_card_modifier":true,"occurrences":[{"slot":"rules","argument":"","parameters":null}]}]),
            ),
        ]
        .into_iter()
        .map(|(key, value)| (key.into(), value))
        .collect()
    }
}

impl PostPlay {
    fn registration(self) -> Option<(Value, Vec<Value>)> {
        match self {
            Self::None => None,
            Self::SelfMight => Some((
                json!({"kind":"play_card","object":"source"}),
                vec![json!({"op":"ModifyStat","args":{
                    "delta":3,"duration":"end_of_turn","stat":"might","targets":"source"
                }})],
            )),
            Self::LocalDamage => Some((
                json!({"kind":"play_card","object":"source","played_to_battlefield":true,
                    "track_source_since":true,
                    "effect_target":{"controller":"enemy","location":"source","target_kind":"unit"}
                }),
                vec![json!({"op":"CallRule","args":{
                    "amount":2,"rule":"riftbound.deal_damage","target":"$target"
                }})],
            )),
        }
    }

    fn lower(self, instructions: &[Value]) -> Result<Option<Effect>, Unsupported> {
        let (id, active_zones, targets) = match self {
            Self::None => return Ok(None),
            Self::SelfMight => (
                "rules-1",
                vec!["base".into(), "battlefield".into()],
                Vec::new(),
            ),
            Self::LocalDamage => ("rules-0", vec!["battlefield".into()], vec![local_enemy()]),
        };
        let tape = instructions
            .last()
            .and_then(|instruction| instruction.pointer("/args/then"))
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Unsupported::new(
                    "hidden_unit.registration",
                    "the post-play registration body is missing",
                )
            })?;
        let body = lower_body_with_targets(tape, &targets)?;
        let body = if matches!(self, Self::SelfMight) {
            // V136's self-only modifier trigger stays on the chain after the unit
            // leaves play, but its body applies only to the original Board object.
            vec![Instruction::Branch {
                condition: Box::new(BoolExpr::Compare {
                    comparison: Comparison::Greater {},
                    left: IntExpr::Count {
                        entities: EntitySetExpr::Matching {
                            filter: Box::new(FilterExpr::All {
                                filters: vec![self_filter(), board_filter()],
                            }),
                        },
                    },
                    right: IntExpr::Constant { value: 0 },
                }),
                then: body,
                otherwise: Vec::new(),
            }]
        } else {
            body
        };
        Ok(Some(Effect::Triggered {
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            id: id.into(),
            active_zones,
            event: Box::new(EventFilter {
                event: "play_card".into(),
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
}

fn self_filter() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn board_filter() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: ["base", "battlefield"]
            .into_iter()
            .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
            .collect(),
    }
}

fn local_enemy() -> TargetSpec {
    // The trigger can follow its original source to a different Board zone.
    // A source that left play or returned with a new incarnation is absent from this set.
    let same_zone = FilterExpr::Compare {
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
    TargetSpec {
        bind: "target".into(),
        count: [1, 1],
        item_filter: FilterExpr::All {
            filters: vec![
                FilterExpr::CardType {
                    card_type: "unit".into(),
                },
                board_filter(),
                FilterExpr::Not {
                    filter: Box::new(FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    }),
                },
                same_zone,
            ],
        },
        group_constraint: None,
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(false);
    };
    let (metadata, instructions) = pin.source_data();
    if card.card != pin.card
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.source_text()
        || slot.metadata != metadata
        || slot.instructions != instructions
    {
        return Err(Unsupported::new(
            "hidden_unit.signed_slot",
            "the source identity, Hidden declaration or post-deployment registration differs from the verified slot",
        ));
    }
    let gameplay_pin = pin.effective_gameplay();
    if gameplay_pin
        .iter()
        .any(|(key, expected)| gameplay.get(key) != Some(expected))
    {
        return Err(Unsupported::new(
            "hidden_unit.effective_gameplay",
            "the effective unit profile or printed Hidden occurrence differs from the verified slot",
        ));
    }
    if card.play.is_some() {
        return Err(Unsupported::new(
            "hidden_unit.play_conflict",
            "a prior slot already defines this unit's play routes",
        ));
    }

    let effect = pin.post_play.lower(&slot.instructions)?;
    let conditions = SOURCE_ZONES
        .into_iter()
        .map(|zone| BoolExpr::ZoneEquals {
            left: ZoneExpr::EntityZone {
                entity: EntityExpr::SelfEntity {},
            },
            right: ZoneExpr::Owned {
                zone: zone.into(),
                owner: PlayerExpr::Actor {},
            },
        })
        .collect();
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: SOURCE_ZONES.into_iter().map(str::to_owned).collect(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::Any { conditions }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    });
    card.effects.extend(effect);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use crate::ir::validation::{parse_schema_dict, validate_card_ir};

    use super::*;

    fn frozen(pin: &UnitPin) -> (LegacySlot, Value, CardBehaviorIR) {
        let (metadata, instructions) = pin.source_data();
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, pin.program);
        let slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: pin.source_text(),
            metadata,
            instructions,
            program_sha256: Some(digest),
        };
        (
            slot,
            Value::Object(pin.effective_gameplay()),
            CardBehaviorIR {
                card: pin.card.into(),
                play: None,
                static_abilities: Vec::new(),
                replacements: Vec::new(),
                effects: Vec::new(),
                subroutines: Vec::new(),
            },
        )
    }

    #[test]
    fn three_frozen_units_keep_ordinary_play_and_separate_reveal_from_triggers() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.extend(PINS.iter().map(|pin| pin.card.into()));
        for pin in PINS {
            let (slot, gameplay, mut card) = frozen(pin);
            assert!(lower(&slot, &gameplay, &mut card).unwrap());
            validate_card_ir(&dict, &card).unwrap();
            let ir = serde_json::to_value(&card).unwrap();
            let play = &ir["play"];
            assert_eq!(play["default"]["cost_override"]["kind"], "base");
            assert_eq!(play["default"]["timing"]["kind"], "inherit");
            assert_eq!(play["default"]["origin_zones"], json!(SOURCE_ZONES));
            assert_eq!(
                play["default"]["condition"]["conditions"]
                    .as_array()
                    .unwrap()
                    .len(),
                SOURCE_ZONES.len()
            );
            assert_eq!(
                play["concealed"]["cover_timing"]["timing"],
                "own_main_priority"
            );
            assert_eq!(play["concealed"]["reveal_timing"]["timing"], "reaction");
            assert_eq!(play["concealed"]["target_scope"], "declared");
            assert_eq!(play["targets"], json!([]));
            assert!(card.static_abilities.is_empty());
            let effect = &ir["effects"][0];
            if !matches!(pin.post_play, PostPlay::None) {
                assert_eq!(card.effects.len(), 1);
                assert_eq!(effect["event"]["event"], "play_card");
                assert_eq!(effect["event"]["subject"]["entity"]["kind"], "self");
                assert_eq!(effect["optional"], false);
            }
            match pin.post_play {
                PostPlay::None => assert!(card.effects.is_empty()),
                PostPlay::SelfMight => {
                    assert_eq!(effect["id"], "rules-1");
                    assert_eq!(effect["active_zones"], json!(["base", "battlefield"]));
                    assert_eq!(effect["targets"], json!([]));
                    let branch = &effect["body"][0];
                    assert_eq!(branch["op"], "branch");
                    assert_eq!(branch["else"], json!([]));
                    let live = &branch["condition"]["left"]["entities"]["filter"]["filters"];
                    assert_eq!(live[0]["entity"]["kind"], "self");
                    assert_eq!(live[1]["filters"][0]["zone"], "base");
                    assert_eq!(live[1]["filters"][1]["zone"], "battlefield");
                    let intent = &branch["then"][0]["intent"];
                    assert_eq!(intent["modifier"]["amount"]["value"], 3);
                    assert_eq!(intent["target"]["kind"], "self");
                    assert_eq!(intent["duration"]["kind"], "until_end_of_turn");
                }
                PostPlay::LocalDamage => {
                    assert_eq!(effect["id"], "rules-0");
                    assert_eq!(effect["active_zones"], json!(["battlefield"]));
                    assert_eq!(effect["targets"][0]["count"], json!([1, 1]));
                    let filters = &effect["targets"][0]["item_filter"]["filters"];
                    assert_eq!(filters[0]["card_type"], "unit");
                    assert_eq!(filters[2]["filter"]["player"]["kind"], "actor");
                    let members = &filters[3]["left"]["entities"];
                    assert_eq!(members["zone"]["entity"]["kind"], "current_target");
                    assert_eq!(members["filter"]["entity"]["kind"], "self");
                    let intent = &effect["body"][0]["body"][0]["intent"];
                    assert_eq!(intent["kind"], "deal_damage");
                    assert_eq!(intent["amount"]["value"], 2);
                    assert_eq!(intent["source"]["kind"], "self");
                }
            }
        }
    }

    #[test]
    fn tampered_registration_and_missing_hidden_projection_fail_closed() {
        let (mut slot, gameplay, mut card) = frozen(&PINS[2]);
        slot.instructions[0]["args"]["event"]["played_to_battlefield"] = json!(false);
        assert_eq!(
            lower(&slot, &gameplay, &mut card).unwrap_err().mechanism,
            "hidden_unit.signed_slot"
        );
        assert!(card.play.is_none() && card.effects.is_empty());

        let (mut slot, mut gameplay, mut card) = frozen(&PINS[1]);
        gameplay["keywords"] = json!([]);
        assert_eq!(
            lower(&slot, &gameplay, &mut card).unwrap_err().mechanism,
            "hidden_unit.effective_gameplay"
        );
        assert!(card.play.is_none() && card.effects.is_empty());

        slot.card_id = "riftbound:windsinger".into();
        assert!(!lower(&slot, &gameplay, &mut card).unwrap());
    }
}
