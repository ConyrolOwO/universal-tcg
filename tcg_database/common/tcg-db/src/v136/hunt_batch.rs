//! Complete signed Hunt and Level sources with an intrinsic Hold and Conquer keyword.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostStage, Effect, EventFilter, Modifier, StatOperation, StaticAbility,
        TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{
    LegacySlot, Unsupported,
    attachments::{LoweredAttachment, attached_might, equip_activation},
};

const HUNT: &str = "Hunt";
const LEVEL: &str = "Level";
const XP: &str = "experience";
const BOARD: [&str; 2] = ["base", "battlefield"];
const MACHETE: &str = "riftbound:hunter-s-machete";
const MECHANISM: &str = "hunt.signed_slot";

#[derive(Clone, Copy)]
enum Profile {
    PrintedOnly,
    BuffForExperience,
    EntryExperience,
    EntryLevelDraw,
    Level {
        threshold: i32,
        might: i32,
        keywords: &'static [(&'static str, Option<i32>)],
    },
}

pub(super) enum LoweredHunt {
    Intrinsic,
    Generic,
}

struct Pin {
    card: &'static str,
    hunt: u16,
    profile: Profile,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:crowd-favorite",
        hunt: 1,
        profile: Profile::BuffForExperience,
        revision: "860b4bb7f97b0fcb6d28fd26b4f979f678b9507ef41ddf438e03a7ddabdefeb7",
        source: "c955c274d5fb650549b68e8ee404dc76abd50bf78111fa8964564d8eeaa1b4f4",
        program: "828c5268d4a7e7d46bc75bfbce8a22afe9a8d19ce335fd26d6399136d0e946a9",
        metadata: "bd89dcdf6101d8d96b0a3b2178fcaf9976bcbeda49242f9c1725463340971a75",
        gameplay: "52aa76a0b9db03b4f04c0c97e8c8ad0c3b298eefcb85de4c361be02ceb996532",
    },
    Pin {
        card: "riftbound:enthralling-protector",
        hunt: 1,
        profile: Profile::BuffForExperience,
        revision: "b96b83bd7c2ab0b7f3e0924a4b88a2301155b1adf9d7329f3472bb6507f2b455",
        source: "c955c274d5fb650549b68e8ee404dc76abd50bf78111fa8964564d8eeaa1b4f4",
        program: "828c5268d4a7e7d46bc75bfbce8a22afe9a8d19ce335fd26d6399136d0e946a9",
        metadata: "0bc1b255c6239165f4dae2779e8c8c32fd359c5b8464c5dee4fc240e41792755",
        gameplay: "e757f16fe652bb286b226bf425956467778e8882587d9660202fdcd63a7576bc",
    },
    Pin {
        card: "riftbound:gemhand-hunter",
        hunt: 1,
        profile: Profile::Level {
            threshold: 6,
            might: 1,
            keywords: &[],
        },
        revision: "9de090098e17d15274bb92b143bda1988991b67bdddc4c907db31923dd97333f",
        source: "4d24686910049a15d46b11a237c3e14bc586dbb78e08f991112d5355e175385e",
        program: "d68eed8c014a51cd74af941a4e89ae8ef1022f7aba259bae8a1388e083157606",
        metadata: "ee9da631af7352df95f367fc42a6fef3ed577b96c1441baed2070b1482e33bf1",
        gameplay: "2d72f4e7742729bc5192b800aae64151595dfd39983fbac22c017df0e5a70ebf",
    },
    Pin {
        card: "riftbound:gustwalker",
        hunt: 2,
        profile: Profile::Level {
            threshold: 3,
            might: 1,
            keywords: &[("Ganking", None)],
        },
        revision: "0d5dc9225dca770c240a8556cdb86b936c0641a0a6c5c9b695f7c45be8a5b35e",
        source: "b6fe006832edbbead0d200df80d6ea65b1348a1bfe64dd8753e4758a7c4cb05b",
        program: "cc4ee93f71156e725c8b7fae755d765136adb77b086819ef834bf9f3adbd0993",
        metadata: "a314ade6263ce4a22fc8a32980aa8ac463cfb71842c1c9c073fdfb23087eb2c2",
        gameplay: "6d65273665f400862788966c58fc6a98aefce5666e5089b240794a2ffa7a9bda",
    },
    Pin {
        card: "riftbound:herald-of-spring",
        hunt: 1,
        profile: Profile::EntryExperience,
        revision: "31dabdd9e5e807773dafe87e3813a3019892e8f1eb5b5379cf799a9dd7d73ff7",
        source: "c06e1be6ab5895faaece99ce18f4808d78ae4e8e5a6d9094ea0daa06796306f3",
        program: "20bd40d24ca5a406a07fdffeb5d3a93198b0b5f8446b5e77857f0ed53777897e",
        metadata: "5364c9ce407b552443a38fef41d8fa56ca3417bc0da0269f6fa577604c10b193",
        gameplay: "7098f7c4937cbb68fb5c488856e6fd130ae16090d9bda8f026fcc7007b899760",
    },
    Pin {
        card: "riftbound:master-yi-tempered",
        hunt: 2,
        profile: Profile::Level {
            threshold: 6,
            might: 0,
            keywords: &[("Deflect", Some(1)), ("Ganking", None)],
        },
        revision: "8fbc3f8d85ea27d758b9a3889a5bc4fdf4858f3212a3002a95d06eb09102efd1",
        source: "627ee292cd576ea2abc1674968b634dcf6289db3c979664d42be74c6bbf16320",
        program: "90e6aa41b8ccdaf5d4c26a3c8aac4c0f8bdac9a28ec5c213eaae5d053d00711c",
        metadata: "8e5de327053e7df3670b1fff84ac0e87b7e0943d6f923b9b0f114caaea843772",
        gameplay: "1b764265c2902e3b4122546b94e2780ac3a4e737d9e728dd9977e7b1dedf8b81",
    },
    Pin {
        card: "riftbound:mosstomper",
        hunt: 2,
        profile: Profile::Level {
            threshold: 3,
            might: 1,
            keywords: &[("Deflect", Some(1))],
        },
        revision: "658b86e76d59725a4b448dd909c188bb2e00eff47ac43e27dbb6f05b9beb4b4f",
        source: "a80fa2d774b1ab75fb3a834dae0aaa0460d6a908a5311560476b6602a653b696",
        program: "89e7d3581ae32986309057a795b8d316d365f0ae47e4ec28609921e5881be76b",
        metadata: "8a3cb0e592a694ce8c78450cc346e58837a8f48f953da11068b914c7275e01c8",
        gameplay: "4b3c19b7e1b57f3d54c92eb3c19a05980dfe2d85738e58bb2e3f5c976ede3ff7",
    },
    Pin {
        card: "riftbound:voracious-gromp",
        hunt: 3,
        profile: Profile::PrintedOnly,
        revision: "6f3d27bb92c128714797a082ebed1a409befaba23aa782df2b42a21b2d670c76",
        source: "20af56f3d0817e99e2ffe1134f1eeaa42d5064701cbb51a6ae184da897b7efc1",
        program: "102cdbfdce678564c983214700c7deeb0b078607893c727c778ea5a0f62999b4",
        metadata: "2fa3974630cba9de1830c7702d2c9bb838381ffe7190272d33b9a7dab5b9e96c",
        gameplay: "001ed4a53d3ed72dc15468a9eca29cd523a07a3c086c815c791e3e543ff8f403",
    },
    Pin {
        card: "riftbound:wuju-apprentice",
        hunt: 1,
        profile: Profile::EntryLevelDraw,
        revision: "f155f053c129ac341646e7f5cd059e6d3600683eaae23018c5749f7b3ee5a0e5",
        source: "3dfecb35569e452720cc19b02dc2f19d48ed212dc32ed748a8f2a1760724cd4d",
        program: "ffb5773282956167033b3d362304596f2489aba25bc154823d66b31a5ae3d453",
        metadata: "18f4ca92fa61b60ae37da043e0d62b5260633096c1536c1c4170e1165ec9f726",
        gameplay: "a37063460e6f41475667931b45471ef1d1cdeaf36579d5067a58faaf146b83e8",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || !signed_slot(slot, pin.revision, pin.source, pin.program, pin.metadata)
        || !matches_json_digest(gameplay, pin.gameplay)
    {
        return Err(changed());
    }
    Ok(Some(pin))
}

fn signed_slot(
    slot: &LegacySlot,
    revision: &str,
    source: &str,
    program: &str,
    metadata: &str,
) -> bool {
    slot.status == "executable"
        && slot.revision_id == revision
        && slot.program_sha256.as_deref() == Some(program)
        && matches_digest(slot.source_text.as_bytes(), source)
        && matches_json_digest(&slot.instructions, program)
        && matches_json_digest(&slot.metadata, metadata)
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn changed() -> Unsupported {
    Unsupported::new(
        MECHANISM,
        "the complete frozen Hunt declaration or effective gameplay changed",
    )
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, keyword: &str) -> bool {
    verified(slot, gameplay)
        .ok()
        .flatten()
        .is_some_and(|pin| match keyword {
            HUNT => pin.hunt > 0,
            LEVEL => matches!(pin.profile, Profile::Level { .. } | Profile::EntryLevelDraw),
            _ => false,
        })
}

/// These occurrences label a paid effect or a conditional grant, so only the
/// native Hunt and Level headings are intrinsic on these signed sources.
pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> Vec<&'static str> {
    match verified(slot, gameplay)
        .ok()
        .flatten()
        .map(|pin| pin.profile)
    {
        Some(Profile::BuffForExperience) => vec!["Buff"],
        Some(Profile::Level { keywords, .. }) => keywords.iter().map(|(name, _)| *name).collect(),
        _ => Vec::new(),
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<Option<LoweredHunt>, Unsupported> {
    let Some(pin) = verified(slot, gameplay)? else {
        return Ok(None);
    };
    // The scoring dispatcher uses the printed Hunt contribution, combines it
    // with active grants, and captures a single amount and controller.
    match pin.profile {
        Profile::PrintedOnly => return Ok(Some(LoweredHunt::Intrinsic)),
        Profile::BuffForExperience => card.effects.push(buff_activation()),
        Profile::EntryExperience => card.effects.push(entry_trigger(
            None,
            Intent::AddResource {
                player: PlayerExpr::Actor {},
                resource: XP.into(),
                count: constant(2),
            },
        )),
        Profile::EntryLevelDraw => card.effects.push(entry_trigger(
            Some(level(PlayerExpr::Actor {}, 6)),
            Intent::Draw {
                player: PlayerExpr::Actor {},
                count: constant(1),
            },
        )),
        Profile::Level {
            threshold,
            might,
            keywords,
        } => {
            let condition = level(
                PlayerExpr::Controller {
                    entity: EntityExpr::SelfEntity {},
                },
                threshold,
            );
            if might > 0 {
                card.static_abilities.push(level_modifier(
                    "rules-might",
                    "add_might",
                    condition.clone(),
                    vec![Modifier::Stat {
                        stat: "might".into(),
                        operation: StatOperation::Add {},
                        amount: constant(might),
                    }],
                ));
            }
            if !keywords.is_empty() {
                card.static_abilities.push(level_modifier(
                    "rules-keywords",
                    "keywords",
                    condition,
                    keywords
                        .iter()
                        .map(|(name, amount)| Modifier::AddKeyword {
                            keyword: (*name).into(),
                            argument: amount.map(constant),
                        })
                        .collect(),
                ));
            }
        }
    }
    Ok(Some(LoweredHunt::Generic))
}

/// The rule slot owns paid normal Equip; the effect slot owns both attached
/// layers. The Hunt contribution is read on the recipient, once per scoring
/// event together with any other active Hunt contributions.
pub(super) fn lower_machete(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    if !slots.first().is_some_and(|slot| slot.card_id == MACHETE) {
        return Ok(None);
    }
    let (rules, effect) = match slots {
        [rules, effect] if rules.slot == "rules" && effect.slot == "effect" => (rules, effect),
        [effect, rules] if rules.slot == "rules" && effect.slot == "effect" => (rules, effect),
        _ => return Err(changed()),
    };
    const REVISION: &str = "5ea5544485f6feb46b0c64f27da6b88bfff7e32c78ddc9355fcbcc66f691e560";
    const METADATA: &str = "b2ce4d45b742e626159c7f52b8d91a2e26c266b5cb8d68686e3ddc27364dbb10";
    if rules.card_id != MACHETE
        || effect.card_id != MACHETE
        || !signed_slot(
            rules,
            REVISION,
            "1ef433b0ae1942fd75a244cbbb98a62256ee7e332e8ba185fa5e9b7e132e7e8c",
            "07f82e5e8672866c419bf41c0bdd0aa4ecdaa753649b8454ad7e378f1f2db4c4",
            METADATA,
        )
        || !signed_slot(
            effect,
            REVISION,
            "01ce77214fb4ac7af3628d9a0ec37e83c5df8e1526f690419158311f70d4b201",
            "ed74b0e0ae8c1ffa35dcf3ea8611b0b1e0bef6fcb96abe5af4d0be2203a646f8",
            METADATA,
        )
        || !matches_json_digest(
            gameplay,
            "3ba875a1863a166c2b32e6b80875c988c468e18b1035d2f363e7146dcfc9bc5b",
        )
    {
        return Err(changed());
    }
    let might = attached_might("effect-might", 2);
    let hunt = StaticAbility {
        id: "effect-hunt".into(),
        layer: "keywords".into(),
        modifiers: vec![Modifier::AddKeyword {
            keyword: HUNT.into(),
            argument: Some(constant(1)),
        }],
        ..might.clone()
    };
    Ok(Some(LoweredAttachment {
        play: None,
        activation: equip_activation("power_body".into()),
        on_play: None,
        granted_effects: Vec::new(),
        static_abilities: vec![might, hunt],
        static_source_slot: "effect",
    }))
}

fn level_modifier(
    id: &str,
    layer: &str,
    condition: BoolExpr,
    modifiers: Vec<Modifier>,
) -> StaticAbility {
    StaticAbility {
        id: id.into(),
        active_zones: BOARD.map(String::from).to_vec(),
        filter: source(),
        condition: Some(condition),
        layer: layer.into(),
        modifiers,
    }
}

fn level(player: PlayerExpr, threshold: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: IntExpr::PlayerResource {
            player,
            resource: XP.into(),
        },
        right: constant(threshold),
    }
}

fn entry_trigger(at_capture: Option<BoolExpr>, intent: Intent) -> Effect {
    Effect::Triggered {
        id: "rules-1".into(),
        active_zones: BOARD.map(String::from).to_vec(),
        event: Box::new(EventFilter {
            event: "play_card".into(),
            player: None,
            subject: Some(source()),
            from: None,
            to: None,
            condition: at_capture,
            require_last_timing: false,
            completed_play: None,
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets: Vec::new(),
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        condition: None,
        usage_limit: None,
        body: vec![emit(intent)],
    }
}

fn buff_activation() -> Effect {
    let unit = FilterExpr::CardType {
        card_type: "unit".into(),
    };
    let battlefield = FilterExpr::ZoneKind {
        zone: "battlefield".into(),
    };
    let site = FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::InZone {
                zone: ZoneExpr::Owned {
                    zone: "base".into(),
                    owner: PlayerExpr::Actor {},
                },
            },
            battlefield.clone(),
        ],
    };
    let board = FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::ZoneKind {
                zone: "base".into(),
            },
            battlefield,
        ],
    };
    Effect::Activated {
        id: "rules-1".into(),
        active_zones: BOARD.map(String::from).to_vec(),
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        // Spending XP can lower continuous Might and cause deaths before the
        // paid activation gets priority. The paid item stays on the chain.
        allow_consumed_source: true,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Resource {
                    payer: None,
                    resource: XP.into(),
                    amount: constant(2),
                }],
            }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    site,
                    unit.clone(),
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                ],
            }),
        }),
        usage_limit: None,
        body: vec![Instruction::Branch {
            condition: Box::new(BoolExpr::Matches {
                entity: EntityExpr::SelfEntity {},
                filter: Box::new(FilterExpr::All {
                    filters: vec![board, unit],
                }),
            }),
            then: vec![emit(Intent::AddCounters {
                targets: EntitySetExpr::Entities {
                    entities: vec![EntityExpr::SelfEntity {}],
                },
                counter: "buff".into(),
                amount: constant(1),
            })],
            otherwise: Vec::new(),
        }],
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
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

    use super::*;

    #[test]
    fn experience_qualification_belongs_to_the_entry_event() {
        let Effect::Triggered {
            event,
            condition,
            body,
            ..
        } = entry_trigger(
            Some(level(PlayerExpr::Actor {}, 6)),
            Intent::Draw {
                player: PlayerExpr::Actor {},
                count: constant(1),
            },
        )
        else {
            panic!("expected an entry trigger");
        };
        assert_eq!(event.event, "play_card");
        assert_eq!(event.subject, Some(source()));
        assert_eq!(event.condition, Some(level(PlayerExpr::Actor {}, 6)));
        assert!(condition.is_none());
        assert!(
            matches!(body.as_slice(), [Instruction::EmitIntent { intent, .. }]
            if matches!(&**intent, Intent::Draw { count: IntExpr::Constant { value: 1 }, .. }))
        );
    }

    #[test]
    fn machete_fails_closed_if_its_effect_program_changes() {
        let metadata = json!({
            "attachment_definition":{"activation_cost":{"body":1},"attach_on_entry":false,"host_kind":"unit",
                "properties":{"hunt":1},"stat_deltas":{"might":2}},
            "attachment_effect_slot":true,"attachment_schema_version":1,
            "attachment_sha256":"d88b30ea7504adf8344d1db7e26e0c8cbc3263975cebf3330eef49ba8ce3d125",
            "compiler":"attachment","domains":["body"],"energy":3,"gear_runtime_version":5,"hidden":false,
            "keywords":["Equip","Hunt"],"kind":"gear","might_bonus":2,"power":0,"timing":"normal"
        });
        let slot = |kind: &str, source: &str, program: &str, instructions| LegacySlot {
            card_id: MACHETE.into(),
            revision_id: "5ea5544485f6feb46b0c64f27da6b88bfff7e32c78ddc9355fcbcc66f691e560".into(),
            source_text: source.into(),
            program_sha256: Some(program.into()),
            instructions,
            metadata: metadata.clone(),
            slot: kind.into(),
            status: "executable".into(),
        };
        let rules = slot(
            "rules",
            "[Equip :rb_rune_body:] _(:rb_rune_body:: Attach this to a unit you control.)_",
            "07f82e5e8672866c419bf41c0bdd0aa4ecdaa753649b8454ad7e378f1f2db4c4",
            vec![
                json!({"op":"RegisterInterceptor","args":{"condition":{"source_attached":false,"target":"source"},
                    "event":"attachment.activation_query","modify":{"activation_cost":{"body":1},"attach_on_entry":false,"host_kind":"unit"},"source":"source"}}),
                json!({"op":"CallProgram","args":{"ref":"riftbound:hunter-s-machete/effect"}}),
            ],
        );
        let mut effect = slot(
            "effect",
            "[Hunt] _(When I conquer or hold, gain 1 XP.)_",
            "ed74b0e0ae8c1ffa35dcf3ea8611b0b1e0bef6fcb96abe5af4d0be2203a646f8",
            vec![json!({"op":"RegisterInterceptor","args":{
                "condition":{"source_attached_to_target":true,"target_kind":"unit"},"event":"attachment.host_query",
                "modify":{"properties":{"hunt":1},"stat_deltas":{"might":2}},"source":"source"
            }})],
        );
        let payload = json!({
            "cost":{"energy":3,"power":null},"stats":{"might":null,"might_bonus":2},"card_types":["gear"],
            "domains":["body"],"tags":[{"name":"Equipment","category":null}],"keywords":[
                {"name":"Equip","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
                 "occurrences":[{"slot":"rules","argument":":rb_rune_body:","parameters":{"kind":"cost","energy":0,"power_symbols":["body"]}}]},
                {"name":"Hunt","source_listed":true,"is_cost_keyword":false,"is_card_modifier":false,
                 "occurrences":[{"slot":"effect","argument":"","parameters":null}]}],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":["riftbound:xp-tracker"]
        });
        let mace = lower_machete(&[&effect, &rules], &payload)
            .unwrap()
            .unwrap();
        assert_eq!(mace.static_source_slot, "effect");
        assert_eq!(mace.static_abilities.len(), 2);
        assert!(
            matches!(&mace.static_abilities[1].modifiers[0], Modifier::AddKeyword {
            keyword, argument: Some(IntExpr::Constant { value: 1 }),
        } if keyword == HUNT)
        );
        effect.instructions[0]["args"]["modify"]["properties"]["hunt"] = json!(2);
        assert!(lower_machete(&[&rules, &effect], &payload).is_err());
    }
}
