//! Exact Quick-Draw equipment with an independent post-deployment attach trigger.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        CompletedPlayFilter, CostOverride, Effect, EventFilter, GrantDuration, Modifier, PlayGrant,
        PlaySpec, TimingOverride, TriggerCapture,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
};

use super::{
    EquipCost, KeywordArgument, LegacySlot, LoweredAttachment, Unsupported, attach_body,
    attached_effect, attached_might, equip_activation, equip_targets,
};

const HEADING: &str =
    "[Quick-Draw] _(This has [Reaction]. When you play it, attach it to a unit you control.)_";
const MECHANISM: &str = "attachment.signed_quick_draw";

struct HostKeyword {
    effect_text: &'static str,
    effect_sha256: &'static str,
    name: &'static str,
    argument: KeywordArgument,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    rules_sha256: &'static str,
    attachment_sha256: &'static str,
    domain: &'static str,
    energy: u32,
    power: u32,
    might: i32,
    equip_cost: EquipCost,
    effect: Option<HostKeyword>,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:cloth-armor",
        revision: "da79140adb430f6154bc65a781c942b0de98be51e9f497460890b1ae81d189c4",
        rules_sha256: "7b1f56d9225a2452b52f32dd18769dbbc6cf75fd79cad22e8580b41bc3c2d1d5",
        attachment_sha256: "372ee3dd8e6f7f3de41dd7a8bda0316853615bdc39757aeafae79cf393b0f1f2",
        domain: "mind",
        energy: 1,
        power: 0,
        might: 0,
        equip_cost: EquipCost::DomainPower,
        effect: Some(HostKeyword {
            effect_text: "[Shield 2] _(+2 :rb_might: while I’m a defender.)_",
            effect_sha256: "ce02c0b48480f712052f707b020ca05aafa180391d005a9e1fa1e117af708ad1",
            name: "Shield",
            argument: KeywordArgument::Explicit(2),
        }),
    },
    Pin {
        card: "riftbound:long-sword",
        revision: "87606d2aa04553816ea45df7150ed62f6075c2f94bfaf966e197c1957df5fea9",
        rules_sha256: "7003d7b98207189c31c17e94a1892d1772b4cfc60f012b83e9c6e89983c067e8",
        attachment_sha256: "380504bb4e0fb68370b62482de0a4a65fcd0bbbc85b782759cc66c5d781a8a3a",
        domain: "fury",
        energy: 2,
        power: 1,
        might: 2,
        equip_cost: EquipCost::DomainPower,
        effect: None,
    },
    Pin {
        card: "riftbound:protector-s-shield",
        revision: "db15f839cde8fd895bc6f583aa2874a7a41df29c17e03407f93e42a19f6fe2f3",
        rules_sha256: "9badc9a62393de741c64d398633c3a635de0561d91ce82ccb7ad8e289607bca8",
        attachment_sha256: "372c0fdd14692baaa05648d0d297c6a9540463b00d63430a03dda7575706c8b1",
        domain: "order",
        energy: 2,
        power: 1,
        might: 1,
        equip_cost: EquipCost::Energy,
        effect: Some(HostKeyword {
            effect_text: "[Tank] _(I must be assigned combat damage first.)_",
            effect_sha256: "6172d1e16c91d6d5dbe4426bb42df2b692d7f9a62f0d46e1826a8d18a18287e5",
            name: "Tank",
            argument: KeywordArgument::Flag,
        }),
    },
    Pin {
        card: "riftbound:sterak-s-gage",
        revision: "e9611e2790f84978166b519209cdefa963d2758ae4e641ef67ce41c2c6b5e796",
        rules_sha256: "286c24a39d6423dd7485aac4f96d8b726beef92f744e4c115a8900e748071f4a",
        attachment_sha256: "e4808f298817e40e4e08713defad234c6ac993c077f490020717d900f0a24a64",
        domain: "calm",
        energy: 3,
        power: 2,
        might: 3,
        equip_cost: EquipCost::DomainPower,
        effect: None,
    },
];

struct ExpectedSlots {
    metadata: Value,
    definition: Value,
    rules: Vec<Value>,
    host: Value,
}

impl Pin {
    fn equip_key(&self) -> &str {
        match self.equip_cost {
            EquipCost::Energy => "energy",
            EquipCost::DomainPower => self.domain,
        }
    }

    fn equip_symbol(&self) -> String {
        match self.equip_cost {
            EquipCost::Energy => ":rb_energy_1:".into(),
            EquipCost::DomainPower => format!(":rb_rune_{}:", self.domain),
        }
    }

    fn source_text(&self) -> String {
        let symbol = self.equip_symbol();
        format!("{HEADING}\n[Equip {symbol}] _({symbol}: Attach this to a unit you control.)_")
    }

    fn expected_slots(&self) -> ExpectedSlots {
        let activation = json!({"activation_cost":{(self.equip_key()):1},"attach_on_entry":true,"host_kind":"unit"});
        let properties = self.effect.as_ref().map_or_else(
            || json!({}),
            |effect| {
                let value = effect
                    .argument
                    .amount()
                    .map_or(Value::Bool(true), |amount| json!(amount));
                json!({(effect.name.to_ascii_lowercase()):value})
            },
        );
        let stat_deltas = if self.might == 0 {
            json!({})
        } else {
            json!({"might":self.might})
        };
        let mut definition = activation.clone();
        definition["properties"] = properties.clone();
        definition["stat_deltas"] = stat_deltas.clone();
        let host = json!({"op":"RegisterInterceptor","args":{
            "condition":{"source_attached_to_target":true,"target_kind":"unit"},
            "event":"attachment.host_query","modify":{"properties":properties,"stat_deltas":stat_deltas},
            "source":"source"
        }});
        let mut keywords = vec!["Equip", "Quick-Draw", "Reaction"];
        keywords.extend(self.effect.as_ref().map(|effect| effect.name));
        let metadata = json!({
            "attachment_definition":definition,"attachment_effect_slot":self.effect.is_some(),
            "attachment_schema_version":1,"attachment_sha256":self.attachment_sha256,"compiler":"attachment",
            "domains":[self.domain],"energy":self.energy,"gear_runtime_version":2,"hidden":false,
            "keywords":keywords,"kind":"gear","might_bonus":self.might,"power":self.power,"timing":"reaction"
        });
        let rules = vec![
            json!({"op":"RegisterInterceptor","args":{"condition":{"source_attached":false,"target":"source"},
                "event":"attachment.activation_query","modify":activation,"source":"source"}}),
            if self.effect.is_some() {
                json!({"op":"CallProgram","args":{"ref":format!("{}/effect",self.card)}})
            } else {
                host.clone()
            },
        ];
        ExpectedSlots {
            metadata,
            definition,
            rules,
            host,
        }
    }

    fn effective_gameplay(&self) -> Value {
        let (energy, domains) = match self.equip_cost {
            EquipCost::Energy => (1, &[][..]),
            EquipCost::DomainPower => (0, std::slice::from_ref(&self.domain)),
        };
        let intrinsic = |name| {
            json!({"name":name,"source_listed":true,"is_cost_keyword":false,
            "is_card_modifier":false,"occurrences":[{"slot":"rules","argument":"","parameters":null}]})
        };
        let mut keywords = vec![
            intrinsic("Quick-Draw"),
            intrinsic("Reaction"),
            json!({"name":"Equip","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
                "occurrences":[{"slot":"rules","argument":self.equip_symbol(),
                    "parameters":{"kind":"cost","energy":energy,"power_symbols":domains}}]}),
        ];
        if let Some(effect) = &self.effect {
            keywords.push(
                json!({"name":effect.name,"source_listed":true,"is_cost_keyword":false,
                "is_card_modifier":true,"occurrences":[effect.argument.occurrence()]}),
            );
        }
        json!({
            "cost":{"energy":self.energy,"power":(self.power != 0).then_some(self.power)},
            "stats":{"might":null,"might_bonus":self.might},"card_types":["gear"],"domains":[self.domain],
            "tags":[{"name":"Equipment","category":null}],"keywords":keywords,
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]
        })
    }
}

fn verified_pin(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<&'static Pin>, Unsupported> {
    let Some(pin) = slots
        .first()
        .and_then(|slot| PINS.iter().find(|pin| pin.card == slot.card_id))
    else {
        return Ok(None);
    };
    let invalid_slot = || {
        Unsupported::new(
            MECHANISM,
            "the complete Quick-Draw header, signed Equip policy or linked host effect differs from the frozen source",
        )
    };
    let (rules, effect) = match (slots, &pin.effect) {
        ([rules], None) if rules.slot == "rules" => (*rules, None),
        ([rules, effect], Some(printed)) if rules.slot == "rules" && effect.slot == "effect" => {
            (*rules, Some((*effect, printed)))
        }
        ([effect, rules], Some(printed)) if rules.slot == "rules" && effect.slot == "effect" => {
            (*rules, Some((*effect, printed)))
        }
        _ => return Err(invalid_slot()),
    };
    let expected = pin.expected_slots();
    let digest = format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(&json!({"schema_version":1,"definition":expected.definition}))
                .map_err(|error| Unsupported::new(MECHANISM, error.to_string()))?
        )
    );
    let signed_slot = |slot: &LegacySlot, sha: &str| {
        slot.card_id == pin.card
            && slot.revision_id == pin.revision
            && slot.status == "executable"
            && slot.program_sha256.as_deref() == Some(sha)
            && slot.metadata == expected.metadata
    };
    if digest != pin.attachment_sha256
        || !signed_slot(rules, pin.rules_sha256)
        || rules.source_text != pin.source_text()
        || rules.instructions != expected.rules
        || effect.is_some_and(|(slot, printed)| {
            !signed_slot(slot, printed.effect_sha256)
                || slot.source_text != printed.effect_text
                || slot.instructions != [expected.host]
        })
    {
        return Err(invalid_slot());
    }
    if pin.effective_gameplay() != *gameplay {
        return Err(Unsupported::new(
            "attachment.effective_quick_draw",
            "the effective Gear, base play fees or printed and granted keywords differ from the frozen Quick-Draw profile",
        ));
    }
    Ok(Some(pin))
}

pub(super) fn verifies(slots: &[&LegacySlot], gameplay: &Value) -> bool {
    matches!(verified_pin(slots, gameplay), Ok(Some(_)))
}

pub(super) fn lower(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    let Some(pin) = verified_pin(slots, gameplay)? else {
        return Ok(None);
    };
    let play = PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Named {
                timing: "reaction".into(),
            },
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
        ..PlaySpec::default()
    };
    let on_play = Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id: "rules-quick-draw".into(),
        active_zones: vec!["base".into()],
        event: Box::new(EventFilter {
            event: "completed_play".into(),
            player: None,
            subject: Some(FilterExpr::Entity {
                entity: EntityExpr::SelfEntity {},
            }),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: Some(CompletedPlayFilter {
                card_type: Some("gear".into()),
                card_only: true,
                ..CompletedPlayFilter::default()
            }),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets: equip_targets(),
        condition: None,
        usage_limit: None,
        body: attach_body(),
    };
    let resource = match pin.equip_cost {
        EquipCost::Energy => "energy".into(),
        EquipCost::DomainPower => format!("power_{}", pin.domain),
    };
    let static_source_slot = if pin.effect.is_some() {
        "effect"
    } else {
        "rules"
    };
    let mut static_abilities = Vec::new();
    if pin.might > 0 {
        let id = format!("{static_source_slot}-might");
        static_abilities.push(attached_might(&id, pin.might));
    }
    if let Some(grant) = &pin.effect {
        static_abilities.push(attached_effect(
            format!("effect-{}", grant.name.to_ascii_lowercase()),
            "keywords",
            Modifier::AddKeyword {
                keyword: grant.name.into(),
                argument: grant
                    .argument
                    .amount()
                    .map(|value| IntExpr::Constant { value }),
            },
        ));
    }
    Ok(Some(LoweredAttachment {
        play: Some(play),
        activation: equip_activation(resource),
        on_play: Some(on_play),
        granted_effects: Vec::new(),
        static_abilities,
        static_source_slot,
    }))
}

#[cfg(test)]
mod tests {
    use crate::ir::{
        CardBehaviorIR,
        validation::{parse_schema_dict, validate_card_ir},
    };

    use super::*;

    fn frozen(pin: &Pin) -> (Vec<LegacySlot>, Value) {
        let expected = pin.expected_slots();
        let make_slot = |name: &str, text: String, instructions: Vec<Value>, sha: &str| {
            let digest = format!(
                "{:x}",
                Sha256::digest(serde_json::to_vec(&instructions).unwrap())
            );
            assert_eq!(digest, sha);
            LegacySlot {
                card_id: pin.card.into(),
                revision_id: pin.revision.into(),
                slot: name.into(),
                status: "executable".into(),
                source_text: text,
                metadata: expected.metadata.clone(),
                instructions,
                program_sha256: Some(digest),
            }
        };
        let mut slots = vec![make_slot(
            "rules",
            pin.source_text(),
            expected.rules,
            pin.rules_sha256,
        )];
        if let Some(effect) = &pin.effect {
            slots.push(make_slot(
                "effect",
                effect.effect_text.into(),
                vec![expected.host],
                effect.effect_sha256,
            ));
        }
        (slots, pin.effective_gameplay())
    }

    #[test]
    fn four_frozen_quick_draw_cards_pay_for_play_and_declare_the_host_only_on_the_completion_trigger()
     {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.extend(PINS.iter().map(|pin| pin.card.into()));
        let keyword_projection = dict
            .pack_projection
            .as_ref()
            .unwrap()
            .keyword_mask
            .as_ref()
            .unwrap();
        for pin in PINS {
            let (slots, gameplay) = frozen(pin);
            let slots = slots.iter().rev().collect::<Vec<_>>();
            let result = super::super::lower(&slots, &gameplay).unwrap().unwrap();
            assert!(super::super::verifies_quick_draw(&slots, &gameplay));
            assert_eq!(
                result.static_source_slot,
                if pin.effect.is_some() {
                    "effect"
                } else {
                    "rules"
                }
            );
            let card = CardBehaviorIR {
                card: pin.card.into(),
                play: result.play,
                static_abilities: result.static_abilities,
                replacements: Vec::new(),
                effects: vec![result.activation, result.on_play.unwrap()],
                subroutines: Vec::new(),
            };
            validate_card_ir(&dict, &card).unwrap();
            let ir = serde_json::to_value(&card).unwrap();
            let play = &ir["play"];
            assert_eq!(play["default"]["origin_zones"], json!(["hand"]));
            assert_eq!(
                play["default"]["condition"]["right"]["owner"]["kind"],
                "actor"
            );
            assert_eq!(play["default"]["cost_override"]["kind"], "base");
            assert_eq!(play["default"]["timing"]["timing"], "reaction");
            assert_eq!(play["targets"], json!([]));

            let paid = &ir["effects"][0];
            assert_eq!(paid["timing"]["timing"], "own_main_priority");
            let payment = &paid["cost"]["stages"][0]["payments"][0];
            let expected_resource = match pin.equip_cost {
                EquipCost::Energy => "energy".into(),
                EquipCost::DomainPower => format!("power_{}", pin.domain),
            };
            assert_eq!(payment["resource"], expected_resource);
            assert_eq!(payment["amount"]["value"], 1);

            let free = &ir["effects"][1];
            assert_eq!(free["active_zones"], json!(["base"]));
            assert_eq!(free["event"]["event"], "completed_play");
            assert_eq!(free["event"]["subject"]["entity"]["kind"], "self");
            assert_eq!(free["event"]["completed_play"]["card_type"], "gear");
            assert_eq!(free["event"]["completed_play"]["card_only"], true);
            assert_eq!(free["optional"], false);
            assert_eq!(free["targets"], paid["targets"]);
            assert_eq!(free["body"], paid["body"]);
            let attach = &free["body"][0]["intent"];
            assert_eq!(attach["attachment"]["kind"], "self");
            assert_eq!(attach["host"]["bind"], "host");
            assert_eq!(attach["host_filter"], free["targets"][0]["item_filter"]);
            assert_eq!(
                attach["attachment_filter"]["filters"][1]["card_type"],
                "gear"
            );

            let keywords = gameplay["keywords"].as_array().unwrap();
            assert!(!keyword_projection.excludes(pin.card, &gameplay, &keywords[0], "Quick-Draw"));
            assert!(!keyword_projection.excludes(pin.card, &gameplay, &keywords[1], "Reaction"));
            if let Some(effect) = &pin.effect {
                assert!(keyword_projection.excludes(
                    pin.card,
                    &gameplay,
                    &keywords[3],
                    effect.name
                ));
            }
        }
    }

    #[test]
    fn altered_reaction_profile_or_unlinked_attachment_cannot_authorize_the_keyword() {
        let (mut slots, mut gameplay) = frozen(&PINS[2]);
        slots[0].instructions[0]["args"]["modify"]["attach_on_entry"] = json!(false);
        let altered = [&slots[0], &slots[1]];
        assert_eq!(
            lower(&altered, &gameplay).err().unwrap().mechanism,
            MECHANISM
        );
        assert!(!verifies(&altered, &gameplay));

        let (slots, _) = frozen(&PINS[2]);
        assert_eq!(
            lower(&[&slots[0]], &gameplay).err().unwrap().mechanism,
            MECHANISM
        );
        gameplay["cost"]["power"] = json!(null);
        let changed_cost = [&slots[1], &slots[0]];
        assert_eq!(
            lower(&changed_cost, &gameplay).err().unwrap().mechanism,
            "attachment.effective_quick_draw"
        );
        assert!(!verifies(&changed_cost, &gameplay));
    }
}
