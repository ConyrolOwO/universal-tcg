//! Verified V136 spells that set up a follow-up using their actual exit.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, GrantDuration, PlayGrant, PlaySpec, Subroutine,
        TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Operand, ReflexiveSourceExit},
};

use super::{LegacySlot, Unsupported, hidden::POWER_RESOURCES, spells::install_hand_resolution};

const CARD: &str = "riftbound:death-from-below";
const REVISION: &str = "a7474060a28c08a29ae22f7f3be63cd4aabdfa57bf2a5647e6a46f5af76b9628";
const PROGRAM: &str = "f1f592cbaf8fd17162f33590c593666a2cc96de1ea6961f28058f851e0af8a36";
const TEXT: &str = "Kill a unit at a battlefield. Then, if it had 3 :rb_might: or less, do this: You may play this from your trash for :rb_rune_rainbow:.";
const REPLAY: &str = "replay-source";

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != CARD {
        return Ok(false);
    }
    let cost = json!({"energy":0,"power":{"any":1}});
    let cap = 3;
    let followup = json!({"cost":cost,"kind":"replay_source_from_trash","max_might":cap});
    let target = json!({"location":"battlefield","target_kind":"unit"});
    let tape = [json!({"op":"CallRule","args":{
        "rule":"riftbound.linked_kill","target":"$target","followup":followup
    }})];
    let metadata = json!({"compiler":"shared_declaration","domains":["fury","chaos"],"energy":4,
        "hidden":false,"keywords":[],"kind":"spell","might":null,"power":1,
        "shared_declaration":{
            "card_id":CARD,"clauses":[{"abilities":[{"actions":[{"followup":followup,
                "operation":"linked_kill","target":"$target"}],"target":target}],
                "end":133,"start":0}],
            "introduced":81,"revision_id":REVISION,"slot":"rules",
            "source_sha256":"8fa6bfd6b2fd5f31602eab5ec57948dd99f087fbc93a09ea9295e1716035c7fc"
        },
        "shared_declaration_version":13,"target_count":[1,1],"target_filter":target,"timing":"normal"
    });
    let profile = json!({"cost":{"energy":4,"power":1},"stats":{"might":null,"might_bonus":null},
        "card_types":["spell"],"super_types":["signature"],"domains":["fury","chaos"],
        "tags":[{"name":"Pyke","category":"legend"}],
        "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
        "effect_constraints":{},"token_card_ids":[]});
    if card.card != CARD
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != REVISION
        || slot.program_sha256.as_deref() != Some(PROGRAM)
        || slot.source_text != TEXT
        || slot.metadata != metadata
        || slot.instructions != tape
        || gameplay != &profile
    {
        return Err(Unsupported::new(
            "trash_replay.signed_slot",
            "the frozen target, follow-up, printed cost or declared at-exit replay differs",
        ));
    }
    let target = TargetSpec {
        bind: "target".into(),
        count: [1, 1],
        item_filter: FilterExpr::All {
            filters: vec![
                FilterExpr::CardType {
                    card_type: "unit".into(),
                },
                FilterExpr::ZoneKind {
                    zone: "battlefield".into(),
                },
            ],
        },
        group_constraint: None,
    };
    install_hand_resolution(
        card,
        "rules",
        TimingOverride::Inherit {},
        PlaySpec {
            targets: vec![target],
            ..PlaySpec::default()
        },
        vec![kill_and_capture(cap)],
    )?;
    card.subroutines.push(replay_source());
    Ok(true)
}

fn kill_and_capture(cap: i32) -> Instruction {
    let subject = EntityExpr::Register {
        name: "victim".into(),
    };
    let might = "before_kill_might";
    Instruction::ForEach {
        entities: EntitySetExpr::Target {
            bind: "target".into(),
        },
        bind: "victim".into(),
        body: vec![
            Instruction::Bind {
                bind: might.into(),
                value: Operand::Int {
                    value: IntExpr::DerivedStat {
                        entity: subject.clone(),
                        stat: "might".into(),
                    },
                },
            },
            Instruction::EmitIntent {
                intent: Box::new(Intent::Destroy {
                    cards: EntitySetExpr::Entities {
                        entities: vec![subject],
                    },
                }),
                bind: None,
            },
            Instruction::Branch {
                condition: Box::new(BoolExpr::Compare {
                    comparison: Comparison::LessOrEqual {},
                    left: IntExpr::Register { name: might.into() },
                    right: IntExpr::Constant { value: cap },
                }),
                then: vec![Instruction::EmitReflexiveTrigger {
                    body_ref: REPLAY.into(),
                    capture_regs: Vec::new(),
                    after_source_exit: Some(ReflexiveSourceExit {
                        zone: "trash".into(),
                        optional: true,
                        optional_fee: None,
                    }),
                }],
                otherwise: Vec::new(),
            },
        ],
    }
}

fn replay_source() -> Subroutine {
    let source = EntityExpr::SelfEntity {};
    let trash = ZoneExpr::Owned {
        zone: "trash".into(),
        owner: PlayerExpr::Actor {},
    };
    Subroutine {
        id: REPLAY.into(),
        parameters: Vec::new(),
        return_type: None,
        body: vec![Instruction::Branch {
            condition: Box::new(BoolExpr::Matches {
                entity: source.clone(),
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        FilterExpr::InZone {
                            zone: trash.clone(),
                        },
                        FilterExpr::OwnedBy {
                            player: PlayerExpr::Actor {},
                        },
                    ],
                }),
            }),
            then: vec![Instruction::OfferPlay {
                player: PlayerExpr::Actor {},
                grant: Box::new(PlayGrant {
                    id: None,
                    origin_zones: vec!["trash".into()],
                    target_filter: Some(FilterExpr::Entity { entity: source }),
                    timing: TimingOverride::Immediate {},
                    cost_override: CostOverride::Alternative {
                        cost: CostBundle {
                            stages: vec![CostStage {
                                payments: vec![Cost::AnyResource {
                                    payer: None,
                                    resources: POWER_RESOURCES
                                        .into_iter()
                                        .map(str::to_owned)
                                        .collect(),
                                    amount: IntExpr::Constant { value: 1 },
                                }],
                            }],
                        },
                    },
                    condition: None,
                    exit_replacement: Some(trash),
                    duration: GrantDuration::Static {},
                }),
                optional: false,
                bind: None,
            }],
            otherwise: Vec::new(),
        }],
    }
}
