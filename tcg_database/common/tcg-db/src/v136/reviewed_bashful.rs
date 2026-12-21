//! Frozen V136 effects for three physical units in the Bashful constructed decks.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter,
        GrantDuration, Modifier, PlayGrant, PlaySpec, RepeatCost, StatOperation, StaticAbility,
        TimingOverride, TriggerCapture,
    },
    expr::{BoolExpr, Comparison, EntityExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported, predict::lower_predict};

const OPTIONAL_CALM: &str = "optional_calm";
const MECHANISM: &str = "ability.reviewed_bashful";

struct Pin {
    card: &'static str,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:clockwork-keeper",
        revision: "804861a6c30f807d39be68e9172d9a2decedf78d0d22e27abaa5f7df04faf842",
        source: "b660d76e64d7076a78b3c12a7e019d35e27b6fd19ac1de531465beb4b220dd39",
        program: "ad39d7dd027729db3e25d2a7a1e75da6360e4be285cdb570275054c19fa7f6a7",
        metadata: "f77c89a472791ee821f48bb2c72ae6291d81063b53c7957558cbed1cd53856e6",
        gameplay: "022d9f0d978ba86a08ae296fc44c341d01a49bc483483275c16707fd13c6ff60",
    },
    Pin {
        card: "riftbound:forecaster",
        revision: "8f0bcc022f81b97f449279fc3220ca9b84c5d80cf9aa560e189af9cfad778ce5",
        source: "edf3544c6a860854b144458edd0145c01a0091392ad4ede758a9d43da5018d49",
        program: "0275606052a0449d2fc922a6d237a503265291ce904c7150fbec477e81eaa58b",
        metadata: "7a7eb166d39306919181a97c6b5285aabf96b5442e2c057260603297d7e34539",
        gameplay: "a0b0f35a0cd78ca0ebcf42cf8d57888c743b75336a8674f36b16c30a816704ef",
    },
    Pin {
        card: "riftbound:mournful-witness",
        revision: "d52407d947401f8e92ad2700d82541c83085464711606c9d3e197c8e8d1ac15f",
        source: "3476f0333d54aea791919734174159bb714f298fcaaa50e68d4745eb63f5d1fa",
        program: "4daea721e6245febae5b4fa3c2843f33f6d1810749b5739e0c70451562a23143",
        metadata: "46cdd147f7adf5cc3a0252202d344fb753176e5b1f70b046bed1b67cdc4e7587",
        gameplay: "3a4aa9bb22031be0fb07e56f6a09f8448817eb2b88f2deea0d4ccfb207fad05c",
    },
];

fn digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| digest(&bytes, expected))
}

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(false);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !digest(slot.source_text.as_bytes(), pin.source)
        || !json_digest(&slot.instructions, pin.program)
        || !json_digest(&slot.metadata, pin.metadata)
        || !json_digest(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the complete signed unit effect or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if !matches!(verified(slot, gameplay), Ok(true)) {
        return &[];
    }
    match slot.card_id.as_str() {
        "riftbound:forecaster" => &["Vision"],
        "riftbound:mournful-witness" => &["Empowered"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if !verified(slot, gameplay)? {
        return Ok(false);
    }
    match slot.card_id.as_str() {
        "riftbound:clockwork-keeper" => {
            card.play = Some(PlaySpec {
                default: Some(PlayGrant {
                    id: None,
                    origin_zones: vec!["hand".into(), "champion".into()],
                    target_filter: None,
                    timing: TimingOverride::Inherit {},
                    cost_override: CostOverride::Base {},
                    condition: None,
                    exit_replacement: None,
                    duration: GrantDuration::Static {},
                }),
                repeat_costs: vec![RepeatCost {
                    id: OPTIONAL_CALM.into(),
                    cost: CostBundle {
                        stages: vec![CostStage {
                            payments: vec![Cost::Resource {
                                payer: None,
                                resource: "power_calm".into(),
                                amount: integer(1),
                            }],
                        }],
                    },
                    max_repetitions: 1,
                    condition: None,
                    extra_mode_selections: 0,
                    extra_resolutions: 0,
                }],
                ..PlaySpec::default()
            });
            let mut event = event("completed_play_before_observers", source());
            event.completed_play = Some(CompletedPlayFilter {
                card_type: Some("unit".into()),
                card_only: true,
                paid_components: vec![OPTIONAL_CALM.into()],
                ..CompletedPlayFilter::default()
            });
            card.effects.push(trigger(
                event,
                TriggerCapture::Current,
                emit(Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: integer(1),
                }),
            ));
        }
        "riftbound:forecaster" => {
            card.static_abilities.push(StaticAbility {
                id: "rules-vision-aura".into(),
                active_zones: zones(),
                filter: mech(PlayerExpr::Actor {}),
                condition: None,
                layer: "keywords".into(),
                modifiers: vec![Modifier::AddKeyword {
                    keyword: "Vision".into(),
                    argument: None,
                }],
            });
            // Each donor captures one independent Vision ability for the played unit.
            let mut event = event(
                "completed_play_after_observers",
                mech(PlayerExpr::Controller {
                    entity: EntityExpr::SelfEntity {},
                }),
            );
            event.completed_play = Some(CompletedPlayFilter {
                card_type: Some("unit".into()),
                ..CompletedPlayFilter::default()
            });
            let args = serde_json::json!({"rule":"riftbound.predict","player":"actor"});
            card.effects.push(trigger(
                event,
                TriggerCapture::SubjectAsSource,
                lower_predict(args.as_object().expect("fixed Predict arguments"))?,
            ));
        }
        "riftbound:mournful-witness" => {
            card.static_abilities.push(StaticAbility {
                id: "rules-empowered-might".into(),
                active_zones: zones(),
                filter: source(),
                condition: Some(empowered(Comparison::Greater {})),
                layer: "add_might".into(),
                modifiers: vec![Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: integer(2),
                }],
            });
            card.effects.push(trigger(
                event("combat_member_end", source()),
                TriggerCapture::Current,
                Instruction::Branch {
                    condition: Box::new(BoolExpr::All {
                        conditions: vec![
                            BoolExpr::Matches {
                                entity: EntityExpr::SelfEntity {},
                                filter: Box::new(board()),
                            },
                            empowered(Comparison::Equal {}),
                        ],
                    }),
                    then: vec![emit(Intent::SetCounter {
                        target: EntityExpr::SelfEntity {},
                        counter: "empowered".into(),
                        amount: integer(1),
                    })],
                    otherwise: vec![],
                },
            ));
        }
        _ => unreachable!("verified Bashful slot"),
    }
    Ok(true)
}

fn mech(controller: PlayerExpr) -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            board(),
            FilterExpr::ControlledBy { player: controller },
            FilterExpr::AnyOf {
                filters: vec![
                    FilterExpr::Trait {
                        trait_name: "Mech".into(),
                    },
                    FilterExpr::PrintedListContains {
                        field: "tags".into(),
                        item_field: Some("name".into()),
                        value: "Mech".into(),
                    },
                ],
            },
        ],
    }
}

fn event(name: &str, subject: FilterExpr) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: Some(PlayerExpr::Actor {}),
        subject: Some(subject),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn trigger(event: EventFilter, capture: TriggerCapture, body: Instruction) -> Effect {
    Effect::Triggered {
        id: format!("rules-{}", event.event),
        active_zones: zones(),
        event: Box::new(event),
        capture,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: vec![],
        condition: None,
        usage_limit: None,
        body: vec![body],
    }
}

fn empowered(comparison: Comparison) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left: IntExpr::Counter {
            entity: EntityExpr::SelfEntity {},
            counter: "empowered".into(),
        },
        right: integer(0),
    }
}

fn zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: zones()
            .into_iter()
            .map(|zone| FilterExpr::ZoneKind { zone })
            .collect(),
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
