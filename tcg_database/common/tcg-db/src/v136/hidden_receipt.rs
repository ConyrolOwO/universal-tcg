//! V136 Hidden sources whose post-entry trigger reads the completed play receipt.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter,
        GrantDuration, Modifier, PlayGrant, PlaySpec, PlayTurnRelation, RepeatCost, StatOperation,
        TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{
    LegacySlot, Unsupported,
    attachments::{attached_might, equip_activation},
    hidden, temporary_tokens,
};

const EDGE: &str = "riftbound:edge-of-night";
const MOMENTARY: &str = "riftbound:momentary-companion";
const TEMPORARY: &str = "Temporary";
const COST: &str = "optional-fury";
const HOST: &str = "host";
const DESTINATION: &str = "event_destination";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Momentary,
    Dockside,
    Edge,
}

struct Pin {
    card: &'static str,
    profile: Profile,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: MOMENTARY,
        profile: Profile::Momentary,
        revision: "2630717b174d851c9576607f423c37e93386d95a09bd136a3c46ba0a05bcbd9b",
        source: "720ea1057f4c3a58270282a97fb326b99875df233c349acfeeae440a4fd9f49e",
        program: "261e4b458b841f7dd08d49282e153bee610f0adcebd65b04c55385ce230e0338",
        metadata: "33dfff444fd373687276efb270b8e16826875025c2982ee3b5ecf07a56576b86",
        gameplay: "ea8aa0920d51a81503590fd8120913e9fd1a82e91a0fe4252d65680fdaad286b",
    },
    Pin {
        card: "riftbound:pyke-dockside-butcher",
        profile: Profile::Dockside,
        revision: "543d3a71ce0917599be1a26fb256936f1a0eecb28d2cd66a8647fe0bf54f2222",
        source: "4f378b1126407e285dc50f62cc9b8639a512acd88eb0ba5d8f0bdd6393083b22",
        program: "a2af6cc024420a5881f228e375a4d226e2c833f0ad429ed7ffe36db5ebc5516a",
        metadata: "57ba140034a0b627d039f3a7f6c5f539db3b4b993e939a4184878c01006aee00",
        gameplay: "707124136939e6b547bc8dafce0f9a015fdb712728fbbf0f89543731005da33a",
    },
    Pin {
        card: EDGE,
        profile: Profile::Edge,
        revision: "7b11cf11eea94896cd739c2c69d6e838638719807dc8e392ea92100396fd9af1",
        source: "5af40c29b78826a4e5fe5e958fa03b1284174cd153d75d3c3e7f90919d6e04b6",
        program: "912e41b444997cc24285eedea0acb37c917fe71040a44cd01d8f89d1660c5782",
        metadata: "7c8e2eabffa3c41089de1824538c51a9ff8e689c0706676e0e632f4844ed1bcd",
        gameplay: "f0cd05a9d94f515cc522b94ee2b222e5df45812bd746020559c25015fd7d9d8e",
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(false);
    };
    if card.card != pin.card || card.play.is_some() || !pin.matches(slot, gameplay) {
        return Err(Unsupported::new(
            "hidden_receipt.signed_slot",
            "the frozen play receipt, printed text, instruction tape, or gameplay changed",
        ));
    }
    let mut play = ordinary_play(pin.profile);
    match pin.profile {
        Profile::Momentary => card.effects.extend([
            grant_temporary(),
            temporary_tokens::expiration("rules-temporary-expiry"),
        ]),
        Profile::Dockside => {
            play.repeat_costs.push(optional_fury());
            card.effects.push(ready_if_paid());
        }
        Profile::Edge => {
            card.effects.push(equip_activation("power_chaos".into()));
            card.effects.push(attach_from_concealed());
            card.static_abilities
                .push(attached_might("rules-host-might", 2));
        }
    }
    card.play = Some(play);
    Ok(true)
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Equip" && verifies(slot, gameplay, EDGE)
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if verifies(slot, gameplay, MOMENTARY) {
        &[TEMPORARY]
    } else {
        &[]
    }
}

fn verifies(slot: &LegacySlot, gameplay: &Value, card: &str) -> bool {
    slot.card_id == card
        && PINS
            .iter()
            .any(|pin| pin.card == card && pin.matches(slot, gameplay))
}

impl Pin {
    fn matches(&self, slot: &LegacySlot, gameplay: &Value) -> bool {
        slot.slot == "rules"
            && slot.status == "executable"
            && slot.revision_id == self.revision
            && slot.program_sha256.as_deref() == Some(self.program)
            && matches_digest(slot.source_text.as_bytes(), self.source)
            && matches_json_digest(&slot.instructions, self.program)
            && matches_json_digest(&slot.metadata, self.metadata)
            && matches_json_digest(gameplay, self.gameplay)
    }
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn ordinary_play(profile: Profile) -> PlaySpec {
    let mut origins = vec!["hand".into()];
    if profile != Profile::Edge {
        origins.push("champion".into());
    }
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: origins,
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: None,
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    }
}

fn optional_fury() -> RepeatCost {
    RepeatCost {
        id: COST.into(),
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Resource {
                    payer: None,
                    resource: "power_fury".into(),
                    amount: constant(1),
                }],
            }],
        },
        max_repetitions: 1,
        condition: None,
        extra_mode_selections: 0,
        extra_resolutions: 0,
    }
}

fn grant_temporary() -> Effect {
    trigger(
        "rules-0",
        self_play(CompletedPlayFilter {
            turn_player: Some(PlayTurnRelation::Other),
            ..CompletedPlayFilter::default()
        }),
        TriggerCapture::Current,
        Vec::new(),
        vec![on_board(emit(Intent::ChangeKeyword {
            target: EntityExpr::SelfEntity {},
            keyword: TEMPORARY.into(),
            present: true,
            // The recipient is the original incarnation. Board exits expire
            // its grant, while ordinary Board movement preserves it.
            duration: Box::new(GrantDuration::Static {}),
        }))],
    )
}

fn ready_if_paid() -> Effect {
    trigger(
        "rules-1",
        self_play(CompletedPlayFilter {
            paid_components: vec![COST.into()],
            ..CompletedPlayFilter::default()
        }),
        TriggerCapture::Current,
        Vec::new(),
        vec![Instruction::Branch {
            condition: Box::new(source_on_board()),
            then: vec![
                emit(Intent::SetOrientation {
                    target: EntityExpr::SelfEntity {},
                    orientation: Orientation::Ready,
                }),
                emit(Intent::AddModifier {
                    target: EntityExpr::SelfEntity {},
                    layer: "add_might".into(),
                    modifier: Box::new(Modifier::Stat {
                        stat: "might".into(),
                        operation: StatOperation::Add {},
                        amount: constant(2),
                    }),
                    duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                }),
            ],
            otherwise: Vec::new(),
        }],
    )
}

fn attach_from_concealed() -> Effect {
    let host = FilterExpr::All {
        filters: vec![
            kind("unit"),
            friendly(),
            zone("battlefield"),
            FilterExpr::InZone {
                zone: ZoneExpr::Input {
                    name: DESTINATION.into(),
                },
            },
        ],
    };
    trigger(
        "rules-2",
        self_play(CompletedPlayFilter {
            origin_zone: Some("concealed".into()),
            ..CompletedPlayFilter::default()
        }),
        TriggerCapture::EventDestination,
        vec![TargetSpec {
            bind: HOST.into(),
            count: [1, 1],
            item_filter: host.clone(),
            group_constraint: None,
        }],
        vec![Instruction::Branch {
            condition: Box::new(BoolExpr::Compare {
                comparison: Comparison::Equal {},
                left: IntExpr::Count {
                    entities: EntitySetExpr::Target { bind: HOST.into() },
                },
                right: constant(1),
            }),
            then: vec![emit(Intent::Attach {
                relation: "attached".into(),
                attachment: EntityExpr::SelfEntity {},
                host: EntityExpr::Target { bind: HOST.into() },
                attachment_filter: Box::new(FilterExpr::All {
                    filters: vec![
                        board(),
                        kind("gear"),
                        FilterExpr::Not {
                            filter: Box::new(kind("unit")),
                        },
                    ],
                }),
                host_filter: Box::new(host),
            })],
            otherwise: Vec::new(),
        }],
    )
}

fn self_play(receipt: CompletedPlayFilter) -> EventFilter {
    EventFilter {
        player: Some(PlayerExpr::Actor {}),
        subject: Some(FilterExpr::Entity {
            entity: EntityExpr::SelfEntity {},
        }),
        completed_play: Some(CompletedPlayFilter {
            card_only: true,
            ..receipt
        }),
        event: "completed_play_before_observers".into(),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
    }
}

fn trigger(
    id: &str,
    event: EventFilter,
    capture: TriggerCapture,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(event),
        capture,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn source_on_board() -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(board()),
    }
}

fn on_board(instruction: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(source_on_board()),
        then: vec![instruction],
        otherwise: Vec::new(),
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone("base"), zone("battlefield")],
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::ir::validation::{parse_schema_dict, validate_card_ir};

    use super::*;

    fn validate(profile: Profile, effects: Vec<Effect>) -> Value {
        let id = PINS.iter().find(|pin| pin.profile == profile).unwrap().card;
        let mut play = ordinary_play(profile);
        if profile == Profile::Dockside {
            play.repeat_costs.push(optional_fury());
        }
        let card = CardBehaviorIR {
            card: id.into(),
            play: Some(play),
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects,
            subroutines: Vec::new(),
        };
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.insert(id.into());
        validate_card_ir(&dict, &card).unwrap();
        serde_json::to_value(card).unwrap()
    }

    #[test]
    fn momentary_reads_completed_turn_and_expiry_reuses_board_incarnation_guard() {
        let card = validate(
            Profile::Momentary,
            vec![
                grant_temporary(),
                temporary_tokens::expiration("rules-temporary-expiry"),
            ],
        );
        let grant = &card["effects"][0];
        assert_eq!(grant["event"]["event"], "completed_play_before_observers");
        assert_eq!(grant["event"]["completed_play"]["turn_player"], "other");
        assert_eq!(grant["event"]["subject"]["entity"]["kind"], "self");
        let intent = &grant["body"][0]["then"][0]["intent"];
        assert_eq!(intent["kind"], "change_keyword");
        assert_eq!(intent["keyword"], TEMPORARY);
        assert_eq!(intent["duration"]["kind"], "static");
        let expiry = &card["effects"][1];
        assert_eq!(expiry["event"]["event"], "beginning_phase_start");
        assert_eq!(expiry["event"]["player"]["kind"], "actor");
        assert_eq!(expiry["keyword"], TEMPORARY);
        assert_eq!(expiry["body"][0]["then"][0]["intent"]["kind"], "destroy");
    }

    #[test]
    fn dockside_retains_optional_colored_cost_and_reactive_readiness() {
        let card = validate(Profile::Dockside, vec![ready_if_paid()]);
        let play = &card["play"];
        assert!(play.get("entry_after_cost").is_none());
        let fee = &play["repeat_costs"][0];
        assert_eq!(fee["id"], COST);
        assert_eq!(fee["max_repetitions"], 1);
        assert_eq!(fee["extra_mode_selections"], 0);
        assert!(fee.get("extra_resolutions").is_none());
        let payment = &fee["cost"]["stages"][0]["payments"][0];
        assert_eq!(payment["resource"], "power_fury");
        assert_eq!(payment["amount"]["value"], 1);
        let effect = &card["effects"][0];
        assert_eq!(
            effect["event"]["completed_play"]["paid_components"],
            json!([COST])
        );
        let body = &effect["body"][0]["then"];
        assert_eq!(body[0]["intent"]["orientation"], "ready");
        assert_eq!(body[1]["intent"]["modifier"]["amount"]["value"], 2);
    }

    #[test]
    fn edge_uses_recorded_site_during_declaration_and_reattachment() {
        let card = validate(
            Profile::Edge,
            vec![
                equip_activation("power_chaos".into()),
                attach_from_concealed(),
            ],
        );
        let equip = &card["effects"][0];
        assert_eq!(
            equip["cost"]["stages"][0]["payments"][0]["resource"],
            "power_chaos"
        );
        let trigger = &card["effects"][1];
        assert_eq!(trigger["capture"], "event_destination");
        assert_eq!(
            trigger["event"]["completed_play"]["origin_zone"],
            "concealed"
        );
        let selector = &trigger["targets"][0]["item_filter"];
        assert_eq!(
            selector["filters"][3]["zone"],
            json!({"kind":"input", "name":DESTINATION})
        );
        assert_eq!(
            trigger["body"][0]["then"][0]["intent"]["host_filter"],
            *selector
        );
    }
}
