//! Verified Equipment profiles with an on-play effect and static attachments.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        CompletedPlayFilter, Cost, Effect, EventFilter, Modifier, StaticAbility, TriggerCapture,
    },
    expr::{Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, Orientation},
};

use super::{
    LegacySlot, LoweredAttachment, Unsupported, actor_control, attached_effect, attached_might,
    equip_activation, kind, linked_host, zones,
};
use crate::v136::hidden::POWER_RESOURCES;

const SHURELYA: &str = "riftbound:shurelya-s-requiem";
const HEIRLOOM: &str = "riftbound:shepherd-s-heirloom";

struct CardPin {
    card: &'static str,
    revision: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    slots: &'static [SlotPin],
}

struct SlotPin {
    name: &'static str,
    source: &'static str,
    program: &'static str,
}

const PINS: &[CardPin] = &[
    CardPin {
        card: HEIRLOOM,
        revision: "6dccdc4de5c3bc4da659e8aee280e7f18cb357c92c40fee89752b6172a4a65e4",
        metadata: "fc4d251a6d44af0152bf63ce8e3ec82a5bb590dad95eb21d24fa372268238fef",
        gameplay: "c1045c2bc5f39ce5c89a11ee0404a132e35c215806f7e57c32874dec86eb6614",
        slots: &[SlotPin {
            name: "rules",
            source: "494ff5eafc9deac55af11eec7340605162b71a4b199471bcf61b8a3797152510",
            program: "9327b63b322682bd42ae3927b81ffe2822b5799cb2d7131e6c4ef206413191e6",
        }],
    },
    CardPin {
        card: SHURELYA,
        revision: "19a30d5ae7f1d663e7a24ce121cafda8ccd89d29dfe380f7f01ebcc74b35094b",
        metadata: "d855702661cdd52a7413d82ffdf40df00da45bdbf1cb9cdcc2b2c3e95f9ba6c8",
        gameplay: "3afb8107342de8d75bf31400b2a988d973720db0505290449572916f9b1baa27",
        slots: &[
            SlotPin {
                name: "rules",
                source: "0aa54d78ef065e53e372d407b2a16a0694446aab1a45ad165ed33a4de801c8e7",
                program: "6cc6423289f4dbc1f735f91e7b63903d5a004d51756fc67c07860a9560a362ba",
            },
            SlotPin {
                name: "effect",
                source: "a658ad61d0deaf9d82a0c37c8ee6f721731a5e4bb8367be1aa6e23395dd4ad8b",
                program: "90923a472e29f13c391d9074991c679b97b937612cbce7606c7d6f67eac3d7a9",
            },
        ],
    },
];

fn verified(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<&'static CardPin>, Unsupported> {
    let Some(first) = slots.first() else {
        return Ok(None);
    };
    let Some(pin) = PINS.iter().find(|pin| pin.card == first.card_id) else {
        return Ok(None);
    };
    if slots.len() != pin.slots.len()
        || !matches_json_digest(gameplay, pin.gameplay)
        || !pin.slots.iter().all(|expected| {
            slots.iter().any(|slot| {
                slot.card_id == pin.card
                    && slot.revision_id == pin.revision
                    && slot.slot == expected.name
                    && slot.status == "executable"
                    && slot.program_sha256.as_deref() == Some(expected.program)
                    && matches_digest(slot.source_text.as_bytes(), expected.source)
                    && matches_json_digest(&slot.instructions, expected.program)
                    && matches_json_digest(&slot.metadata, pin.metadata)
            })
        })
    {
        return Err(Unsupported::new(
            "attachment.static_composition",
            "the complete rules or attached effect slots or selected gameplay changed",
        ));
    }
    Ok(Some(pin))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn verifies_intrinsic(slots: &[&LegacySlot], gameplay: &Value, name: &str) -> bool {
    name == "Equip" && matches!(verified(slots, gameplay), Ok(Some(pin)) if pin.card == HEIRLOOM)
}

pub(super) fn lower(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    let Some(pin) = verified(slots, gameplay)? else {
        return Ok(None);
    };
    Ok(Some(match pin.card {
        HEIRLOOM => heirloom(),
        SHURELYA => shurelya(),
        _ => unreachable!("verified Equipment profile"),
    }))
}

fn heirloom() -> LoweredAttachment {
    LoweredAttachment {
        play: None,
        activation: equip_activation("experience".into()),
        on_play: Some(on_play(Intent::AddResource {
            player: PlayerExpr::Actor {},
            resource: "experience".into(),
            count: IntExpr::Constant { value: 1 },
        })),
        static_abilities: vec![attached_might("rules-might", 2)],
        granted_effects: Vec::new(),
        static_source_slot: "rules",
    }
}

fn shurelya() -> LoweredAttachment {
    let mut activation = equip_activation("power_wild".into());
    let Effect::Activated { cost, .. } = &mut activation else {
        unreachable!("the shared Equip declaration is an activation")
    };
    cost.stages[0].payments[0] = Cost::AnyResource {
        payer: Some(PlayerExpr::Actor {}),
        resources: POWER_RESOURCES
            .into_iter()
            .chain(["power_wild"])
            .map(str::to_owned)
            .collect(),
        amount: IntExpr::Constant { value: 1 },
    };
    LoweredAttachment {
        play: None,
        activation,
        on_play: Some(on_play(ready_friendly_units())),
        static_abilities: vec![attached_might("effect-might", 2), local_ganking()],
        granted_effects: Vec::new(),
        static_source_slot: "effect",
    }
}

fn ready_friendly_units() -> Intent {
    Intent::SetGroupOrientation {
        targets: EntitySetExpr::Matching {
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    kind("unit"),
                    actor_control(),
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
        },
        orientation: Orientation::Ready,
    }
}

fn local_ganking() -> StaticAbility {
    // Only the physical host's player shares the keyword, even if the Gear has
    // a different controller after a control change.
    let mut aura = attached_effect(
        "effect-local-ganking".into(),
        "keywords",
        Modifier::AddKeyword {
            keyword: "Ganking".into(),
            argument: None,
        },
    );
    let local = FilterExpr::InZone {
        zone: ZoneExpr::EntityZone {
            entity: EntityExpr::SelfEntity {},
        },
    };
    let host_here = EntitySetExpr::Matching {
        filter: Box::new(FilterExpr::All {
            filters: vec![
                kind("unit"),
                linked_host(),
                local.clone(),
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Controller {
                        entity: EntityExpr::RootCandidate {},
                    },
                },
            ],
        }),
    };
    aura.filter = FilterExpr::All {
        filters: vec![
            kind("unit"),
            local,
            FilterExpr::Compare {
                comparison: Comparison::Greater {},
                left: IntExpr::Count {
                    entities: host_here,
                },
                right: IntExpr::Constant { value: 0 },
            },
        ],
    };
    aura
}

fn on_play(intent: Intent) -> Effect {
    Effect::Triggered {
        id: "rules-on-play".into(),
        active_zones: zones(),
        event: Box::new(EventFilter {
            event: "completed_play_before_observers".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(FilterExpr::Entity {
                entity: EntityExpr::SelfEntity {},
            }),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: Some(CompletedPlayFilter {
                card_type: Some("gear".into()),
                ..CompletedPlayFilter::default()
            }),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        finalization_cost: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: None,
        body: vec![Instruction::EmitIntent {
            intent: Box::new(intent),
            bind: None,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shepherd_uses_one_experience_for_both_native_receipts() {
        let lowered = heirloom();
        let activation = serde_json::to_value(lowered.activation).unwrap();
        assert_eq!(
            activation["cost"]["stages"][0]["payments"][0]["resource"],
            "experience"
        );
        assert_eq!(
            activation["cost"]["stages"][0]["payments"][0]["amount"]["value"],
            1
        );
        let play = serde_json::to_value(lowered.on_play).unwrap();
        assert_eq!(play["event"]["event"], "completed_play_before_observers");
        assert_eq!(play["body"][0]["intent"]["resource"], "experience");
        assert_eq!(play["body"][0]["intent"]["count"]["value"], 1);
    }

    #[test]
    fn shurelya_readies_as_one_batch_and_grants_ganking_through_the_local_host() {
        let lowered = shurelya();
        let activation = serde_json::to_value(lowered.activation).unwrap();
        let fee = &activation["cost"]["stages"][0]["payments"][0];
        assert_eq!(fee["kind"], "any_resource");
        assert_eq!(fee["resources"].as_array().unwrap().len(), 7);
        let play = serde_json::to_value(lowered.on_play).unwrap();
        assert_eq!(play["body"][0]["intent"]["kind"], "set_group_orientation");
        assert_eq!(play["body"][0]["intent"]["orientation"], "ready");
        let aura = serde_json::to_value(&lowered.static_abilities[1]).unwrap();
        assert_eq!(aura["modifiers"][0]["keyword"], "Ganking");
        let hosts = &aura["filter"]["filters"][2]["left"]["entities"]["filter"]["filters"];
        assert_eq!(hosts[1]["relation"], "attached");
        assert_eq!(hosts[3]["player"]["entity"]["kind"], "root_candidate");
    }
}
