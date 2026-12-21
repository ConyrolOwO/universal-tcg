//! Verified V136 replacements for an attempted destruction.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, GrantDuration, IntentFilter, PlayGrant, PlaySpec, Replacement, TargetSpec,
        TimingOverride,
    },
    expr::{BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{DamageTarget, Instruction, Intent, MoveReason, Orientation},
};

use super::{LegacySlot, Unsupported, hidden, spells::install_hand_resolution};

const HOURGLASS: &str = "riftbound:zhonya-s-hourglass";
const REVISION: &str = "5503064c1f211acddf6d77878a45b9be6f284dcfde2bc2c7a8ed64766b30e369";
const PROGRAM: &str = "225260a28848892e4713b709973a924c18c2e4021366a6854e53c5856280b938";
const TEXT: &str = "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_\nIf a friendly unit would die, kill this instead. Heal that unit, exhaust it, and recall it. _(Send it to base. This isn’t a move.)_";
const SUBJECT: &str = "protected_unit";
const SMITE: &str = "riftbound:smite";
const SMITE_TARGET: &str = "target";
const SMITE_RULE: &str = "redirect-destruction";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id == SMITE {
        return lower_smite(slot, gameplay, card);
    }
    if slot.card_id != HOURGLASS {
        return Ok(false);
    }
    if card.card != HOURGLASS
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || slot.source_text != TEXT
        || slot.metadata != source_metadata()
        || slot.instructions != source_instructions()
    {
        return Err(Unsupported::new(
            "death_replacement.hourglass_source",
            "the frozen Hidden Gear declaration or interceptor signature changed",
        ));
    }
    if gameplay_profile()
        .as_object()
        .expect("pinned gameplay profile is an object")
        .iter()
        .any(|(key, expected)| gameplay.get(key) != Some(expected))
    {
        return Err(Unsupported::new(
            "death_replacement.hourglass_gameplay",
            "the effective Gear cost or Hidden profile changed",
        ));
    }
    if card.play.is_some() {
        return Err(Unsupported::new(
            "death_replacement.play_conflict",
            "this Gear already has a route declaration",
        ));
    }

    let mut concealment = hidden::concealment(false);
    concealment.origin_zones = vec!["hand".into()];
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                right: ZoneExpr::Owned {
                    zone: "hand".into(),
                    owner: PlayerExpr::Actor {},
                },
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(concealment),
        ..PlaySpec::default()
    });
    card.replacements.push(hourglass_replacement());
    Ok(true)
}

fn lower_smite(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let metadata = json!({"compiler":"catalog","domains":["fury"],"energy":2,
        "hidden":false,"keywords":["Action"],"kind":"spell","power":1,"spell_runtime_version":8,
        "target_count":[1,1],"target_filter":{"location":"battlefield","target_kind":"unit"},
        "timing":"action"});
    let instructions = [json!({"op":"CallRule","args":{
        "rule":"riftbound.smite","amount":3,"target":"$target"
    }})];
    let text = "[Action] _(Play on your turn or in showdowns.)_\nDeal 3 to a unit at a battlefield. If it would die this turn, banish it instead.";
    if card.card != SMITE
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != "3aaeb165223dbd0a2ef0798e990203ca7796e474ea39af6009f637237db040e8"
        || slot.program_sha256.as_deref()
            != Some("ce5abb56bc4350c08822e7174da61d25ee35e8792bdc62ffcefdb3eefd2fa10b")
        || slot.source_text != text
        || slot.metadata != metadata
        || slot.instructions != instructions
    {
        return Err(Unsupported::new(
            "death_replacement.smite_source",
            "the frozen damage amount, target, timing, or replacement scope changed",
        ));
    }
    let profile = json!({
        "card_types":["spell"], "domains":["fury"], "cost":{"energy":2,"power":1},
        "stats":{"might":null,"might_bonus":null}, "effect_constraints":{}, "token_card_ids":[],
        "keywords":[{"name":"Action","source_listed":true,"is_cost_keyword":false,
            "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":"","parameters":null}]}]
    });
    if profile
        .as_object()
        .expect("pinned gameplay profile is an object")
        .iter()
        .any(|(key, expected)| gameplay.get(key) != Some(expected))
    {
        return Err(Unsupported::new(
            "death_replacement.smite_gameplay",
            "the effective printed spell profile changed",
        ));
    }
    let battlefield_unit = FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            },
        ],
    };
    let played_target = EntityExpr::Register {
        name: "unit".into(),
    };
    let body = vec![Instruction::ForEach {
        entities: EntitySetExpr::Target {
            bind: SMITE_TARGET.into(),
        },
        bind: "unit".into(),
        body: vec![
            emit(Intent::DealDamage {
                target: DamageTarget::Entity {
                    entity: played_target.clone(),
                },
                amount: IntExpr::Constant { value: 3 },
                source: Some(EntityExpr::SelfEntity {}),
            }),
            Instruction::Branch {
                condition: Box::new(BoolExpr::Matches {
                    entity: played_target.clone(),
                    filter: Box::new(board_unit()),
                }),
                then: vec![emit(Intent::RegisterTurnReplacement {
                    rule_ref: SMITE_RULE.into(),
                    subject: played_target,
                })],
                otherwise: vec![],
            },
        ],
    }];
    install_hand_resolution(
        card,
        "rules",
        TimingOverride::Named {
            timing: "action".into(),
        },
        PlaySpec {
            targets: vec![TargetSpec {
                bind: SMITE_TARGET.into(),
                count: [1, 1],
                item_filter: battlefield_unit,
                group_constraint: None,
            }],
            ..PlaySpec::default()
        },
        body,
    )?;
    card.replacements.push(Replacement {
        id: SMITE_RULE.into(),
        active_zones: Vec::new(),
        filter: IntentFilter {
            intent: "destroy".into(),
            actor: None,
            subject: Some(board_unit()),
            source: None,
            from: None,
            to: None,
            condition: None,
        },
        requires_registration: true,
        bind_subject: Some(SUBJECT.into()),
        optional: false,
        chooser: Some(PlayerExpr::Controller {
            entity: EntityExpr::CurrentTarget {},
        }),
        body: vec![
            Instruction::ReplaceOriginal {},
            emit(Intent::MoveToOwner {
                cards: EntitySetExpr::Target {
                    bind: SUBJECT.into(),
                },
                zone: "banish".into(),
            }),
        ],
    });
    Ok(true)
}

fn board_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            board_zones(),
        ],
    }
}

fn board_zones() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::ZoneKind {
                zone: "base".into(),
            },
            FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            },
        ],
    }
}

fn hourglass_replacement() -> Replacement {
    let subject = EntityExpr::Target {
        bind: SUBJECT.into(),
    };
    let base = ZoneExpr::Owned {
        zone: "base".into(),
        owner: PlayerExpr::Controller {
            entity: subject.clone(),
        },
    };
    Replacement {
        id: "rules".into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        filter: IntentFilter {
            intent: "destroy".into(),
            actor: None,
            subject: Some(FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: "unit".into(),
                    },
                    board_zones(),
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Controller {
                            entity: EntityExpr::SelfEntity {},
                        },
                    },
                ],
            }),
            source: None,
            from: None,
            to: None,
            condition: None,
        },
        requires_registration: false,
        bind_subject: Some(SUBJECT.into()),
        optional: false,
        chooser: Some(PlayerExpr::Controller {
            entity: EntityExpr::CurrentTarget {},
        }),
        body: vec![
            Instruction::ReplaceOriginal {},
            emit(Intent::Destroy {
                cards: EntitySetExpr::Entities {
                    entities: vec![EntityExpr::SelfEntity {}],
                },
            }),
            emit(Intent::SetCounter {
                target: subject.clone(),
                counter: "damage".into(),
                amount: IntExpr::Constant { value: 0 },
            }),
            emit(Intent::SetOrientation {
                target: subject.clone(),
                orientation: Orientation::Exhausted,
            }),
            Instruction::Branch {
                condition: Box::new(BoolExpr::Not {
                    value: Box::new(BoolExpr::ZoneEquals {
                        left: ZoneExpr::EntityZone {
                            entity: subject.clone(),
                        },
                        right: base.clone(),
                    }),
                }),
                then: vec![emit(Intent::Move {
                    cards: EntitySetExpr::Entities {
                        entities: vec![subject],
                    },
                    to: base,
                    position: None,
                    reason: Some(MoveReason::Recall),
                    preserve_orientation: true,
                })],
                otherwise: vec![],
            },
        ],
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn source_metadata() -> Value {
    json!({"compiler":"catalog","domains":["calm"],"energy":2,"gear_runtime_version":1,
        "hidden":true,"keywords":["Hidden"],"kind":"gear","power":0,"timing":"normal"})
}

fn source_instructions() -> [Value; 1] {
    [json!({"op":"RegisterInterceptor","args":{
        "condition":{"controller":"source","target_kind":"unit"},
        "event":"riftbound.unit_death",
        "modify":{"replacement":"kill_source_heal_exhaust_recall"},
        "source":"source"
    }})]
}

fn gameplay_profile() -> Value {
    json!({"card_types":["gear"],"domains":["calm"],"cost":{"energy":2,"power":null},
        "stats":{"might":null,"might_bonus":null},"effect_constraints":{},"token_card_ids":[],
        "keywords":[{"name":"Hidden","source_listed":true,"is_cost_keyword":false,
            "is_card_modifier":true,"occurrences":[{"slot":"rules","argument":"","parameters":null}]}]})
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::ir::validation::{parse_schema_dict, validate_card_with_dictionary};

    fn frozen() -> (LegacySlot, CardBehaviorIR) {
        let instructions = source_instructions().to_vec();
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, PROGRAM);
        (
            LegacySlot {
                card_id: HOURGLASS.into(),
                instructions,
                metadata: source_metadata(),
                program_sha256: Some(digest),
                revision_id: REVISION.into(),
                slot: "rules".into(),
                source_text: TEXT.into(),
                status: "executable".into(),
            },
            CardBehaviorIR {
                card: HOURGLASS.into(),
                play: None,
                effects: Vec::new(),
                static_abilities: Vec::new(),
                replacements: Vec::new(),
                subroutines: Vec::new(),
            },
        )
    }

    #[test]
    fn hourglass_requires_its_exact_rule_and_binds_the_protected_object() {
        let (mut slot, mut card) = frozen();
        assert!(lower(&slot, &gameplay_profile(), &mut card).unwrap());
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.insert(HOURGLASS.into());
        assert!(validate_card_with_dictionary(&dict, &card).is_ok());

        card.replacements[0].bind_subject = None;
        assert!(validate_card_with_dictionary(&dict, &card).is_err());
        slot.instructions[0]["args"]["condition"]["controller"] = json!("opponent");
        assert_eq!(
            lower(&slot, &gameplay_profile(), &mut card)
                .unwrap_err()
                .mechanism,
            "death_replacement.hourglass_source"
        );
    }
}
