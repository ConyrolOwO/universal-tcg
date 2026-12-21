//! Convert signed V136 equipment activations and their full attached effects.

mod basic;
mod granted;
mod quick_draw;
mod static_composition;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        Cost, CostBundle, CostStage, Effect, Modifier, PlaySpec, StatOperation, StaticAbility,
        TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{Unsupported, source::LegacySlot};

const RELATION: &str = "attached";
const BIND: &str = "host";

pub(super) struct LoweredAttachment {
    pub(super) play: Option<PlaySpec>,
    pub(super) activation: Effect,
    pub(super) on_play: Option<Effect>,
    pub(super) granted_effects: Vec<Effect>,
    pub(super) static_abilities: Vec<StaticAbility>,
    pub(super) static_source_slot: &'static str,
}

pub(super) fn lower(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<LoweredAttachment>, Unsupported> {
    if let Some(equipment) = static_composition::lower(slots, gameplay)? {
        return Ok(Some(equipment));
    }
    if let Some(equipment) = granted::lower(slots, gameplay)? {
        return Ok(Some(equipment));
    }
    if let Some(equipment) = super::experience::level::lower_attachment(slots, gameplay)? {
        return Ok(Some(equipment));
    }
    if let Some((activation, static_abilities)) = lower_pair(slots, gameplay)? {
        return Ok(Some(LoweredAttachment {
            play: None,
            activation,
            on_play: None,
            granted_effects: Vec::new(),
            static_abilities,
            static_source_slot: "effect",
        }));
    }
    if let Some(equipment) = basic::lower(slots, gameplay)? {
        return Ok(Some(equipment));
    }
    quick_draw::lower(slots, gameplay)
}

pub(super) fn dependencies(card: &str) -> &'static [&'static str] {
    granted::dependencies(card)
}

pub(super) fn verifies_quick_draw(slots: &[&LegacySlot], gameplay: &Value) -> bool {
    quick_draw::verifies(slots, gameplay)
}

pub(super) fn verifies_static_composition(
    slots: &[&LegacySlot],
    gameplay: &Value,
    name: &str,
) -> bool {
    static_composition::verifies_intrinsic(slots, gameplay, name)
}

enum EquipCost {
    Energy,
    DomainPower,
}

#[derive(Clone, Copy)]
enum KeywordArgument {
    Flag,
    Implicit(i32),
    Explicit(i32),
}

impl KeywordArgument {
    fn amount(self) -> Option<i32> {
        match self {
            Self::Flag => None,
            Self::Implicit(amount) | Self::Explicit(amount) => Some(amount),
        }
    }

    fn occurrence(self) -> Value {
        match self {
            Self::Explicit(amount) => json!({"slot": "effect", "argument": amount.to_string(),
                "parameters": {"kind": "amount", "value": amount}}),
            Self::Flag | Self::Implicit(_) => {
                json!({"slot": "effect", "argument": "", "parameters": null})
            }
        }
    }
}

struct AttachmentPin {
    card_id: &'static str,
    revision: &'static str,
    rules_sha: &'static str,
    effect_sha: &'static str,
    attachment_sha: &'static str,
    effect_text: &'static str,
    domain: &'static str,
    play_energy: u32,
    equip_cost: EquipCost,
    might: i32,
    keyword: &'static str,
    keyword_argument: KeywordArgument,
}

const PINS: &[AttachmentPin] = &[
    AttachmentPin {
        card_id: "riftbound:nazuman-ntofo",
        revision: "9ce893f5ff3aadf597120db81337e75323ee87063cc49dccf99262132020ef94",
        rules_sha: "069ff55acb7579649ada9ab65dba145b08f71814cd42e1b8566b0398173dbdb4",
        effect_sha: "ce02c0b48480f712052f707b020ca05aafa180391d005a9e1fa1e117af708ad1",
        attachment_sha: "96e60c67a2df2847ca7952219d396e928af7d03aaf52decc41764fe06e7a67d8",
        effect_text: "[Shield 2] _(+2 :rb_might: while I’m a defender.)_",
        domain: "body",
        play_energy: 1,
        equip_cost: EquipCost::Energy,
        might: 0,
        keyword: "Shield",
        keyword_argument: KeywordArgument::Explicit(2),
    },
    AttachmentPin {
        card_id: "riftbound:boots-of-swiftness",
        revision: "1e2c7f8a8d51d56bbfb4578ba1c98973407adc4251d0de1a9709a79dc12843df",
        rules_sha: "4b6a8ba932cc81b9157628d86b5bb13410f9b20d0ade144553d4973aaffb85a7",
        effect_sha: "6aff294616e49e3579cb34e0095f251d33b1ce44e68c20b0e5d78236cb3edd14",
        attachment_sha: "7fb1dc99a1d443c2e03e68c78ef701104a44f1d6cecc75a339368f9f7ab67730",
        effect_text: "[Ganking] _(I can move from battlefield to battlefield.)_",
        domain: "chaos",
        play_energy: 3,
        equip_cost: EquipCost::DomainPower,
        might: 2,
        keyword: "Ganking",
        keyword_argument: KeywordArgument::Flag,
    },
    AttachmentPin {
        card_id: "riftbound:doran-s-shield",
        revision: "b33894f98a92b83200c1b611144e8e8a4bb59afe308faf335ff6f60a4b326f96",
        rules_sha: "797d6d3b5fbb24bd97526471eb550e172a2cfbc2e60876fc9693726c1cdb2345",
        effect_sha: "6172d1e16c91d6d5dbe4426bb42df2b692d7f9a62f0d46e1826a8d18a18287e5",
        attachment_sha: "cb8e170f55323f03974bbd0246a78892775c4138ca7d2c415f0b274c933aee7f",
        effect_text: "[Tank] _(I must be assigned combat damage first.)_",
        domain: "calm",
        play_energy: 1,
        equip_cost: EquipCost::DomainPower,
        might: 1,
        keyword: "Tank",
        keyword_argument: KeywordArgument::Flag,
    },
    AttachmentPin {
        card_id: "riftbound:hexdrinker",
        revision: "01e5b68f4e8acad5990f98e972f2f098c64649fa3f86296873b5834b2f61407a",
        rules_sha: "9d43f0da878bf54f1928aecd57b0cafae85124ed0b3c23929ee9de1f9b490d33",
        effect_sha: "4138ab09bef64595400daff95f19a1c7eedec8c45ab8eab767aeec5a1d84eeb7",
        attachment_sha: "e8dccde9db786a892866ac95f32eec9e74a1c9b462137935543ca8fda821b568",
        effect_text: "[Deflect] _(Opponents must pay :rb_rune_rainbow: to choose me with a spell or ability.)_",
        domain: "body",
        play_energy: 2,
        equip_cost: EquipCost::DomainPower,
        might: 1,
        keyword: "Deflect",
        keyword_argument: KeywordArgument::Implicit(1),
    },
    AttachmentPin {
        card_id: "riftbound:serrated-dirk",
        revision: "40ad6a0adff7404e6ca7b0234e35f93c2c6eadc70cbf3f8be372a8b4f9e9fb8f",
        rules_sha: "541d0c5494a51c05b80fa7ce6fa893d4ce586d2e8bbf77333f22022bdc8e7c32",
        effect_sha: "a162690735073021aebf65d8dc39cd64c30f1d757db1b76ce5d6e30ced683b65",
        attachment_sha: "a2ab71539d869a5897912e2d9b009120bb56e336e21f7945e91b3f6b5b39e447",
        effect_text: "[Assault 2] _(+2 :rb_might: while I’m an attacker.)_",
        domain: "fury",
        play_energy: 1,
        equip_cost: EquipCost::DomainPower,
        might: 0,
        keyword: "Assault",
        keyword_argument: KeywordArgument::Explicit(2),
    },
];

fn lower_pair(
    slots: &[&LegacySlot],
    gameplay: &Value,
) -> Result<Option<(Effect, Vec<StaticAbility>)>, Unsupported> {
    let Some(pin) = slots
        .first()
        .and_then(|slot| PINS.iter().find(|pin| pin.card_id == slot.card_id))
    else {
        return Ok(None);
    };
    const MECHANISM: &str = "attachment.signed_pair";
    let [left, right] = slots else {
        return Err(Unsupported::new(
            MECHANISM,
            "the release must contain exactly one rules slot and one effect slot",
        ));
    };
    let (rules, effect) = match (left.slot.as_str(), right.slot.as_str()) {
        ("rules", "effect") => (*left, *right),
        ("effect", "rules") => (*right, *left),
        _ => {
            return Err(Unsupported::new(
                MECHANISM,
                "the release is missing one of the two signed attachment slots",
            ));
        }
    };
    let (legacy_resource, resource, symbol) = match pin.equip_cost {
        EquipCost::Energy => ("energy", "energy".into(), ":rb_energy_1:".into()),
        EquipCost::DomainPower => (
            pin.domain,
            format!("power_{}", pin.domain),
            format!(":rb_rune_{}:", pin.domain),
        ),
    };
    let activation = json!({"activation_cost": {(legacy_resource): 1}, "attach_on_entry": false, "host_kind": "unit"});
    let stat_deltas = if pin.might == 0 {
        json!({})
    } else {
        json!({"might": pin.might})
    };
    let property = pin
        .keyword_argument
        .amount()
        .map_or(Value::Bool(true), |amount| json!(amount));
    let attachment_effect = json!({"stat_deltas": stat_deltas, "properties": {(pin.keyword.to_ascii_lowercase()): property}});
    let mut definition = activation.clone();
    definition["stat_deltas"] = attachment_effect["stat_deltas"].clone();
    definition["properties"] = attachment_effect["properties"].clone();
    let signed = serde_json::to_vec(&json!({"schema_version": 1, "definition": definition}))
        .map_err(|error| Unsupported::new(MECHANISM, error.to_string()))?;
    let digest = format!("{:x}", Sha256::digest(signed));
    let mut keywords = ["Equip", pin.keyword];
    keywords.sort_unstable();
    let metadata = json!({
        "attachment_definition": definition, "attachment_effect_slot": true,
        "attachment_schema_version": 1, "attachment_sha256": pin.attachment_sha,
        "compiler": "attachment", "domains": [pin.domain], "energy": pin.play_energy,
        "gear_runtime_version": 2, "hidden": false, "keywords": keywords,
        "kind": "gear", "might_bonus": pin.might, "power": 0, "timing": "normal"
    });
    let rules_text = format!("[Equip {symbol}] _({symbol}: Attach this to a unit you control.)_");
    let call = json!({"op": "CallProgram", "args": {"ref": format!("{}/effect", pin.card_id)}});
    let intercept = |event, condition, modify| {
        json!({"op": "RegisterInterceptor", "args": {
            "event": event, "source": "source", "condition": condition, "modify": modify
        }})
    };
    let rules_tape = [
        intercept(
            "attachment.activation_query",
            json!({"source_attached": false, "target": "source"}),
            activation,
        ),
        call,
    ];
    let effect_tape = [intercept(
        "attachment.host_query",
        json!({"source_attached_to_target": true, "target_kind": "unit"}),
        attachment_effect,
    )];
    if digest != pin.attachment_sha
        || [rules, effect].iter().any(|slot| {
            slot.card_id != pin.card_id
                || slot.revision_id != pin.revision
                || slot.status != "executable"
                || slot.metadata != metadata
        })
        || rules.program_sha256.as_deref() != Some(pin.rules_sha)
        || effect.program_sha256.as_deref() != Some(pin.effect_sha)
        || rules.instructions != rules_tape
        || effect.instructions != effect_tape
        || rules.source_text != rules_text
        || effect.source_text != pin.effect_text
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the slot metadata, text, linked program or digest differs from the audited attachment pair",
        ));
    }
    if !matches_gameplay(pin, &symbol, gameplay) {
        return Err(Unsupported::new(
            "attachment.effective_gameplay",
            "the effective snapshot does not retain the audited equipment identity and slot keywords",
        ));
    }

    let activation = equip_activation(resource);
    let mut attached = Vec::new();
    if pin.might > 0 {
        attached.push(attached_might("effect-might", pin.might));
    }
    attached.push(attached_effect(
        format!("effect-{}", pin.keyword.to_ascii_lowercase()),
        "keywords",
        Modifier::AddKeyword {
            keyword: pin.keyword.into(),
            argument: pin
                .keyword_argument
                .amount()
                .map(|value| IntExpr::Constant { value }),
        },
    ));
    Ok(Some((activation, attached)))
}

fn board() -> FilterExpr {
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

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn actor_control() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn linked_host() -> FilterExpr {
    FilterExpr::RelatedFrom {
        relation: RELATION.into(),
        entity: EntityExpr::SelfEntity {},
    }
}

fn zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

pub(super) fn equip_activation(resource: String) -> Effect {
    equip_with_payments(vec![equip_resource(resource)])
}

fn equip_resource(resource: String) -> Cost {
    Cost::Resource {
        payer: Some(PlayerExpr::Actor {}),
        resource,
        amount: IntExpr::Constant { value: 1 },
    }
}

fn equip_with_any_power() -> Effect {
    equip_with_payments(vec![Cost::AnyResource {
        payer: Some(PlayerExpr::Actor {}),
        resources: super::hidden::POWER_RESOURCES
            .into_iter()
            .chain(["power_wild"])
            .map(str::to_owned)
            .collect(),
        amount: IntExpr::Constant { value: 1 },
    }])
}

fn equip_with_payments(payments: Vec<Cost>) -> Effect {
    Effect::Activated {
        allow_consumed_source: false,
        objects_before_targets: false,
        id: "rules-equip".into(),
        active_zones: zones(),
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        cost: CostBundle {
            stages: vec![CostStage { payments }],
        },
        targets: equip_targets(),
        condition: Some(BoolExpr::All {
            conditions: vec![
                BoolExpr::Matches {
                    entity: EntityExpr::SelfEntity {},
                    filter: Box::new(FilterExpr::All {
                        filters: vec![board(), kind("gear"), actor_control()],
                    }),
                },
                BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: IntExpr::Count {
                        entities: EntitySetExpr::Matching {
                            filter: Box::new(linked_host()),
                        },
                    },
                    right: IntExpr::Constant { value: 0 },
                },
            ],
        }),
        usage_limit: None,
        body: attach_body(),
    }
}

fn host_filter() -> FilterExpr {
    FilterExpr::All {
        filters: vec![board(), kind("unit"), actor_control()],
    }
}

fn equip_targets() -> Vec<TargetSpec> {
    vec![TargetSpec {
        bind: BIND.into(),
        count: [1, 1],
        item_filter: host_filter(),
        group_constraint: None,
    }]
}

fn attach_body() -> Vec<Instruction> {
    vec![Instruction::EmitIntent {
        intent: Box::new(Intent::Attach {
            relation: RELATION.into(),
            attachment: EntityExpr::SelfEntity {},
            host: EntityExpr::Target { bind: BIND.into() },
            attachment_filter: Box::new(FilterExpr::All {
                filters: vec![
                    board(),
                    kind("gear"),
                    FilterExpr::Not {
                        filter: Box::new(kind("unit")),
                    },
                ],
            }),
            host_filter: Box::new(host_filter()),
        }),
        bind: None,
    }]
}

fn attached_effect(id: String, layer: &str, modifier: Modifier) -> StaticAbility {
    StaticAbility {
        id,
        active_zones: zones(),
        filter: FilterExpr::All {
            filters: vec![
                kind("unit"),
                linked_host(),
                FilterExpr::InZone {
                    zone: ZoneExpr::EntityZone {
                        entity: EntityExpr::SelfEntity {},
                    },
                },
            ],
        },
        condition: None,
        layer: layer.into(),
        modifiers: vec![modifier],
    }
}

pub(super) fn attached_might(id: &str, amount: i32) -> StaticAbility {
    attached_effect(
        id.into(),
        "add_might",
        Modifier::Stat {
            stat: "might".into(),
            operation: StatOperation::Add {},
            amount: IntExpr::Constant { value: amount },
        },
    )
}

fn matches_gameplay(pin: &AttachmentPin, symbol: &str, payload: &Value) -> bool {
    let (equip_energy, power_symbols) = match pin.equip_cost {
        EquipCost::Energy => (1, &[][..]),
        EquipCost::DomainPower => (0, std::slice::from_ref(&pin.domain)),
    };
    payload["card_types"] == json!(["gear"])
        && payload["domains"] == json!([pin.domain])
        && payload["cost"] == json!({"energy": pin.play_energy, "power": null})
        && payload["stats"] == json!({"might": null, "might_bonus": pin.might})
        && payload["effect_constraints"] == json!({})
        && payload["tags"]
            .as_array()
            .is_some_and(|tags| tags.iter().any(|tag| tag["name"] == "Equipment"))
        && payload["keywords"]
            == json!([
                {"name": "Equip", "source_listed": true, "is_cost_keyword": true, "is_card_modifier": false,
                 "occurrences": [{"slot": "rules", "argument": symbol,
                     "parameters": {"kind": "cost", "energy": equip_energy, "power_symbols": power_symbols}}]},
                {"name": pin.keyword, "source_listed": true, "is_cost_keyword": false, "is_card_modifier": true,
                 "occurrences": [pin.keyword_argument.occurrence()]}
            ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        CardBehaviorIR,
        validation::{parse_schema_dict, validate_card_ir},
    };

    fn fixture(pin: &AttachmentPin) -> (LegacySlot, LegacySlot, Value) {
        let (activation_cost, symbol, equip_energy, power_symbols) = match pin.equip_cost {
            EquipCost::Energy => (
                json!({"energy":1}),
                ":rb_energy_1:".to_owned(),
                1,
                json!([]),
            ),
            EquipCost::DomainPower => (
                json!({(pin.domain):1}),
                format!(":rb_rune_{}:", pin.domain),
                0,
                json!([pin.domain]),
            ),
        };
        let argument = pin
            .keyword_argument
            .amount()
            .map_or(json!(true), |value| json!(value));
        let properties = json!({(pin.keyword.to_ascii_lowercase()): argument});
        let stat_deltas = if pin.might == 0 {
            json!({})
        } else {
            json!({"might": pin.might})
        };
        let mut keywords = ["Equip", pin.keyword];
        keywords.sort_unstable();
        let metadata = json!({
            "attachment_definition": {"activation_cost": activation_cost, "attach_on_entry": false,
                "host_kind": "unit", "properties": properties, "stat_deltas": stat_deltas},
            "attachment_effect_slot": true, "attachment_schema_version": 1, "attachment_sha256": pin.attachment_sha,
            "compiler": "attachment", "domains": [pin.domain], "energy": pin.play_energy, "gear_runtime_version": 2,
            "hidden": false, "keywords": keywords, "kind": "gear", "might_bonus": pin.might,
            "power": 0, "timing": "normal"
        });
        let slot = |slot: &str, text: &str, instructions: Vec<Value>| {
            let tape = serde_json::to_vec(&instructions).unwrap();
            LegacySlot {
                card_id: pin.card_id.into(),
                revision_id: pin.revision.into(),
                slot: slot.into(),
                status: "executable".into(),
                source_text: text.into(),
                instructions,
                metadata: metadata.clone(),
                program_sha256: Some(format!("{:x}", Sha256::digest(tape))),
            }
        };
        let rules = slot(
            "rules",
            &format!("[Equip {symbol}] _({symbol}: Attach this to a unit you control.)_"),
            vec![
                json!({"op":"RegisterInterceptor", "args":{"event":"attachment.activation_query", "source":"source",
                "condition":{"source_attached":false,"target":"source"},
                "modify":{"activation_cost":activation_cost,"attach_on_entry":false,"host_kind":"unit"}}}),
                json!({"op":"CallProgram", "args":{"ref":format!("{}/effect",pin.card_id)}}),
            ],
        );
        let effect = slot(
            "effect",
            pin.effect_text,
            vec![json!({"op":"RegisterInterceptor", "args":{
            "condition":{"source_attached_to_target":true,"target_kind":"unit"}, "event":"attachment.host_query",
            "modify":{"properties":properties,"stat_deltas":stat_deltas}, "source":"source"}})],
        );
        let payload = json!({"cost":{"energy":pin.play_energy,"power":null},"stats":{"might":null,"might_bonus":pin.might},
            "card_types":["gear"],"domains":[pin.domain],"tags":[{"name":"Equipment","category":null}],
            "keywords":[{"name":"Equip","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
            "occurrences":[{"slot":"rules","argument":symbol,"parameters":{"kind":"cost","energy":equip_energy,"power_symbols":power_symbols}}]},
            {"name":pin.keyword,"source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
            "occurrences":[pin.keyword_argument.occurrence()]}],
            "effect_constraints":{}});
        (rules, effect, payload)
    }

    #[test]
    fn equipment_pair_separates_paid_activation_from_linked_continuous_effect() {
        let (rules, effect, payload) = fixture(&PINS[0]);
        let (activate, attached) = lower_pair(&[&effect, &rules], &payload).unwrap().unwrap();
        let [shield] = attached.as_slice() else {
            panic!("expected one static Shield grant")
        };
        let activate = serde_json::to_value(activate).unwrap();
        assert_eq!(activate["timing"]["timing"], "own_main_priority");
        assert_eq!(activate["targets"][0]["count"], json!([1, 1]));
        let payment = &activate["cost"]["stages"][0]["payments"][0];
        assert_eq!(payment["resource"], "energy");
        assert_eq!(payment["amount"]["value"], 1);
        let attach = &activate["body"][0]["intent"];
        assert_eq!(attach["kind"], "attach");
        assert_eq!(attach["host_filter"], activate["targets"][0]["item_filter"]);
        assert_eq!(
            attach["attachment_filter"]["filters"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(shield.modifiers.len(), 1);
        assert!(
            matches!(&shield.modifiers[0], Modifier::AddKeyword { keyword, argument: Some(IntExpr::Constant { value: 2 }) } if keyword == "Shield")
        );
        let shield = serde_json::to_value(shield).unwrap();
        assert_eq!(shield["filter"]["filters"][1]["kind"], "related_from");
        assert_eq!(
            shield["filter"]["filters"][2]["zone"]["entity"]["kind"],
            "self"
        );
    }

    #[test]
    fn rejects_a_forged_cross_program_link_revision_and_effect_slot_keyword() {
        let (mut rules, effect, payload) = fixture(&PINS[0]);
        rules.instructions[1]["args"]["ref"] = json!("riftbound:unrelated/effect");
        assert_eq!(
            lower_pair(&[&rules, &effect], &payload)
                .unwrap_err()
                .mechanism,
            "attachment.signed_pair"
        );
        let (rules, mut effect, mut payload) = fixture(&PINS[0]);
        effect.revision_id = "unlinked-revision".into();
        assert_eq!(
            lower_pair(&[&effect, &rules], &payload)
                .unwrap_err()
                .mechanism,
            "attachment.signed_pair"
        );
        let (rules, effect, _) = fixture(&PINS[0]);
        payload["keywords"][1]["occurrences"][0]["slot"] = json!("rules");
        assert_eq!(
            lower_pair(&[&effect, &rules], &payload)
                .unwrap_err()
                .mechanism,
            "attachment.effective_gameplay"
        );
    }

    #[test]
    fn domain_power_and_attached_effects_keep_values_and_layers() {
        let cases = [
            ("power_chaos", 2, "Ganking", None),
            ("power_calm", 1, "Tank", None),
            ("power_body", 1, "Deflect", Some(1)),
            ("power_fury", 0, "Assault", Some(2)),
        ];
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards
            .extend(PINS.iter().map(|pin| pin.card_id.to_owned()));
        let projection = dict
            .pack_projection
            .as_ref()
            .unwrap()
            .keyword_mask
            .as_ref()
            .unwrap();
        for (pin, (resource, might, keyword, amount)) in PINS[1..].iter().zip(cases) {
            let (rules, effect, mut payload) = fixture(pin);
            let (effect, attached) = lower_pair(&[&rules, &effect], &payload).unwrap().unwrap();
            let activate = serde_json::to_value(&effect).unwrap();
            assert_eq!(
                activate["cost"]["stages"][0]["payments"][0]["resource"],
                resource
            );
            assert_eq!(
                activate["cost"]["stages"][0]["payments"][0]["amount"]["value"],
                1
            );
            let (keyword_ability, stats) = attached.split_last().unwrap();
            assert_eq!(keyword_ability.layer, "keywords");
            assert!(
                matches!(keyword_ability.modifiers.as_slice(), [Modifier::AddKeyword { keyword: actual, argument }] if actual == keyword
                && argument.as_ref().map(|value| match value { IntExpr::Constant { value } => *value, _ => panic!("nonconstant attachment argument") }) == amount)
            );
            match stats {
                [] => assert_eq!(might, 0),
                [ability] => {
                    assert_eq!(ability.layer, "add_might");
                    assert_eq!(ability.filter, keyword_ability.filter);
                    assert!(
                        matches!(ability.modifiers.as_slice(), [Modifier::Stat {stat, operation: StatOperation::Add {}, amount: IntExpr::Constant {value}}] if stat == "might" && *value == might)
                    );
                }
                _ => panic!("extra attached effects"),
            }
            assert!(projection.excludes(
                "riftbound:fixture",
                &payload,
                &payload["keywords"][1],
                keyword
            ));
            assert!(!projection.excludes(
                "riftbound:fixture",
                &payload,
                &payload["keywords"][0],
                "Equip"
            ));
            payload["keywords"][1]["occurrences"][0]["slot"] = json!("rules");
            assert!(!projection.excludes(
                "riftbound:fixture",
                &payload,
                &payload["keywords"][1],
                keyword
            ));
            validate_card_ir(
                &dict,
                &CardBehaviorIR {
                    card: rules.card_id,
                    play: None,
                    static_abilities: attached,
                    replacements: Vec::new(),
                    effects: vec![effect],
                    subroutines: Vec::new(),
                },
            )
            .unwrap();
        }
    }

    #[test]
    fn nazuman_still_matches_the_existing_candidate_bytes() {
        let (rules, effect, payload) = fixture(&PINS[0]);
        let (activation, static_abilities) =
            lower_pair(&[&rules, &effect], &payload).unwrap().unwrap();
        let card = CardBehaviorIR {
            card: rules.card_id,
            play: None,
            static_abilities,
            replacements: Vec::new(),
            effects: vec![activation],
            subroutines: Vec::new(),
        };
        let existing = include_str!(
            "../../../../games/riftbound/rulesets/v136-candidate/cards/nazuman-ntofo.yaml"
        );
        assert_eq!(
            serde_saphyr::to_string(&card).unwrap(),
            existing.replace("\r\n", "\n")
        );
    }
}
