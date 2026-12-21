//! Fold verified legacy role interceptors into their printed intrinsic keywords.

use serde_json::{Value, json};

use super::{Unsupported, source::LegacySlot};

const MECHANISM: &str = "interceptor/riftbound.might_query";
const ASSAULT_TWO: &str = "[Assault 2] _(+2 :rb_might: while I’m an attacker.)_";
const SHIELD_ONE: &str = "[Shield] _(+1 :rb_might: while I’m a defender.)_";
const BOTH_TWO: &str =
    "[Assault 2], [Shield 2] _(+2 :rb_might: while I’m an attacker or defender.)_";

#[derive(Clone, Copy)]
enum PrintedKeyword {
    AssaultTwo,
    ShieldOne,
    ShieldTwo,
    Tank,
}

impl PrintedKeyword {
    fn name(self) -> &'static str {
        match self {
            Self::AssaultTwo => "Assault",
            Self::ShieldOne | Self::ShieldTwo => "Shield",
            Self::Tank => "Tank",
        }
    }

    fn occurrence(self) -> Value {
        let (argument, parameters) = match self {
            Self::AssaultTwo | Self::ShieldTwo => ("2", json!({"kind":"amount","value":2})),
            Self::ShieldOne | Self::Tank => ("", Value::Null),
        };
        json!({"name":self.name(),"source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
            "occurrences":[{"slot":"rules","argument":argument,"parameters":parameters}]})
    }

    fn registration(self) -> Value {
        let (role, amount) = match self {
            Self::AssaultTwo => ("attacker", 2),
            Self::ShieldOne => ("defender", 1),
            Self::ShieldTwo => ("defender", 2),
            Self::Tank => {
                return json!({"op":"RegisterInterceptor","args":{
                    "event":"riftbound.keyword_query","source":"source","condition":{"target":"source"},
                    "modify":{"add_keywords":[{"name":"Tank"}]}
                }});
            }
        };
        json!({"op":"RegisterInterceptor","args":{
            "event":"riftbound.might_query","source":"source","condition":{"target":"source","combat_role":role},
            "keyword":self.name(),"modify":{"add_might":amount}
        }})
    }
}

struct CombatPin {
    card: &'static str,
    revision: &'static str,
    digest: &'static str,
    source: &'static str,
    compiler: &'static str,
    domain: &'static str,
    energy: u32,
    power: u32,
    might: u32,
    keywords: &'static [PrintedKeyword],
    discard: bool,
}

const PINS: &[CombatPin] = &[
    CombatPin {
        card: "riftbound:chemtech-enforcer",
        revision: "938798376be351ec4ef9fc94ca6f84d3b213782c468b06959d9da2494b6f18d7",
        digest: "77f6d49e313e6b615ce6d59b88b6cb6b1843241c7040008ee3f2f024ea6ff2cb",
        source: "[Assault 2] _(+2 :rb_might: while I’m an attacker.)_\nWhen you play me, discard 1.",
        compiler: "shared_declaration",
        domain: "fury",
        energy: 2,
        power: 0,
        might: 2,
        keywords: &[PrintedKeyword::AssaultTwo],
        discard: true,
    },
    CombatPin {
        card: "riftbound:garen-rugged",
        revision: "48f6518c8177a69527d8041709c609a7e2ef906ef4ed14311ad74fbce6a723e6",
        digest: "642099550b3fd2ed177fd554e46cbcdcd6dc35b8f5465126a4dddfb881e88813",
        source: BOTH_TWO,
        compiler: "catalog",
        domain: "body",
        energy: 6,
        power: 1,
        might: 5,
        keywords: &[PrintedKeyword::AssaultTwo, PrintedKeyword::ShieldTwo],
        discard: false,
    },
    CombatPin {
        card: "riftbound:laurent-duelist",
        revision: "2c764c7473667c6951919dde52a9f19c3206e46810c85e3856d0591186fd37ef",
        digest: "3345ef6ceff3321f9bbb40ca1a3f4260b232c475911498e8c41a45a9af3a12d9",
        source: ASSAULT_TWO,
        compiler: "phase1",
        domain: "order",
        energy: 4,
        power: 0,
        might: 3,
        keywords: &[PrintedKeyword::AssaultTwo],
        discard: false,
    },
    CombatPin {
        card: "riftbound:stalwart-poro",
        revision: "998432f9760bb48283a88786daecb450d63470cf77e16b15359228b5e93da56b",
        digest: "6f20813ce6382ab5aacbb2a0e80774e02b8937d6f162287f72158f1d06d3f419",
        source: SHIELD_ONE,
        compiler: "phase1",
        domain: "calm",
        energy: 2,
        power: 0,
        might: 2,
        keywords: &[PrintedKeyword::ShieldOne],
        discard: false,
    },
    CombatPin {
        card: "riftbound:staunch-survivor",
        revision: "e5053d91a74842568a94ccdd9b80d0d973643d354fa6a4f713fcb2944c9cff78",
        digest: "642099550b3fd2ed177fd554e46cbcdcd6dc35b8f5465126a4dddfb881e88813",
        source: BOTH_TWO,
        compiler: "catalog",
        domain: "body",
        energy: 2,
        power: 1,
        might: 2,
        keywords: &[PrintedKeyword::AssaultTwo, PrintedKeyword::ShieldTwo],
        discard: false,
    },
    CombatPin {
        card: "riftbound:sunlit-guardian",
        revision: "1e675cc66aab58e2252fbfdeae810d4dd625494f1194180fd14657a39c53e8fa",
        digest: "5ac51ae0116a02922b6d46d6f9c611a070b02aab9d63c6601f9ad2bda9a259cd",
        source: "[Shield] _(+1 :rb_might: while I’m a defender.)_\n[Tank] _(I must be assigned combat damage first.)_",
        compiler: "catalog",
        domain: "calm",
        energy: 3,
        power: 0,
        might: 3,
        keywords: &[PrintedKeyword::ShieldOne, PrintedKeyword::Tank],
        discard: false,
    },
    CombatPin {
        card: "riftbound:zephyr-sage",
        revision: "f3d675c8c58031b0a18c54cf970577457c315f45b809e6a1d0ae1bbcf7d2eb67",
        digest: "6f20813ce6382ab5aacbb2a0e80774e02b8937d6f162287f72158f1d06d3f419",
        source: SHIELD_ONE,
        compiler: "phase1",
        domain: "calm",
        energy: 6,
        power: 1,
        might: 6,
        keywords: &[PrintedKeyword::ShieldOne],
        discard: false,
    },
];

impl CombatPin {
    fn expected_metadata(&self) -> Value {
        let keywords = self
            .keywords
            .iter()
            .map(|keyword| keyword.name())
            .collect::<Vec<_>>();
        let mut metadata = json!({"compiler":self.compiler,"domains":[self.domain],"energy":self.energy,
            "hidden":false,"keywords":keywords,"kind":"unit","might":self.might,"power":self.power,"timing":"normal"});
        if self.discard {
            metadata["shared_declaration_version"] = json!(1);
            metadata["shared_declaration"] = json!({
                "card_id":self.card,"revision_id":self.revision,"slot":"rules",
                "source_sha256":"d31fb7cf3c68767b5bcdbba2eaf0ccf8f87113bf363b3a03610296f4dad33f34",
                "clauses":[
                    {"abilities":[{"amount":2,"keyword":"Assault"}],"start":0,"end":52},
                    {"abilities":[{"actions":[{"count":1,"operation":"discard"}],
                        "event":{"kind":"play_card","scope":"source"}}],"start":53,"end":81}
                ]
            });
        } else {
            metadata["permanent_runtime_version"] = json!(1);
        }
        metadata
    }

    fn remaining(&self) -> Vec<Value> {
        if self.discard {
            vec![json!({"op":"RegisterAbility","args":{
                "kind":"triggered","event":{"kind":"play_card","object":"source"},
                "then":[{"op":"CallRule","args":{"rule":"riftbound.discard_from_hand","count":1,"player":"actor"}}]
            }})]
        } else {
            Vec::new()
        }
    }

    fn matches_gameplay(&self, payload: &Value) -> bool {
        payload["card_types"] == json!(["unit"])
            && payload["domains"] == json!([self.domain])
            && payload["cost"]
                == json!({"energy":self.energy,"power":(self.power != 0).then_some(self.power)})
            && payload["stats"] == json!({"might":self.might,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["keywords"]
                == Value::Array(
                    self.keywords
                        .iter()
                        .map(|keyword| keyword.occurrence())
                        .collect(),
                )
    }
}

fn verified_pin(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<&'static CombatPin>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    let instructions = pin
        .keywords
        .iter()
        .map(|keyword| keyword.registration())
        .chain(pin.remaining())
        .collect::<Vec<_>>();
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.digest)
        || slot.source_text != pin.source
        || slot.metadata != pin.expected_metadata()
        || slot.instructions != instructions
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the complete frozen source, role modifiers or independent registrations differ from the verified printed keywords",
        ));
    }
    if !pin.matches_gameplay(gameplay) {
        return Err(Unsupported::new(
            "combat_keyword.effective_gameplay",
            "the frozen source and effective printed keyword amounts, scope or base identity disagree",
        ));
    }
    Ok(Some(pin))
}

pub(super) fn lower_combat_keywords(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Vec<Value>>, Unsupported> {
    Ok(verified_pin(slot, gameplay)?.map(CombatPin::remaining))
}

/// Only the fully signed source slot can authorize a paired printed heading.
pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    verified_pin(slot, gameplay).is_ok_and(|pin| {
        pin.is_some_and(|pin| pin.keywords.iter().any(|keyword| keyword.name() == name))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sha2::{Digest, Sha256};

    use crate::{
        ir::{
            CardBehaviorIR,
            validation::{parse_schema_dict, validate_card_ir},
        },
        v136::{intrinsics, lower_slot},
    };

    use super::*;

    fn frozen(pin: &CombatPin) -> (LegacySlot, Value) {
        let instructions = pin
            .keywords
            .iter()
            .map(|keyword| keyword.registration())
            .chain(pin.remaining())
            .collect::<Vec<_>>();
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, pin.digest);
        let slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: pin.source.into(),
            metadata: pin.expected_metadata(),
            instructions,
            program_sha256: Some(digest),
        };
        let payload = json!({"card_types":["unit"],"domains":[pin.domain],
            "cost":{"energy":pin.energy,"power":(pin.power != 0).then_some(pin.power)},
            "stats":{"might":pin.might,"might_bonus":null},"effect_constraints":{},
            "keywords":pin.keywords.iter().map(|keyword| keyword.occurrence()).collect::<Vec<_>>()});
        (slot, payload)
    }

    #[test]
    fn verified_roles_are_intrinsic_and_only_the_independent_discard_is_lowered() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards
            .extend(PINS.iter().map(|pin| pin.card.to_owned()));
        let projection = dict.pack_projection.as_ref().unwrap().keyword_mask.as_ref();
        for pin in PINS {
            let (slot, payload) = frozen(pin);
            let rest = lower_combat_keywords(&slot, &payload).unwrap().unwrap();
            assert_eq!(rest.len(), usize::from(pin.discard));
            let mut card = CardBehaviorIR {
                card: pin.card.into(),
                play: None,
                static_abilities: Vec::new(),
                replacements: Vec::new(),
                effects: Vec::new(),
                subroutines: Vec::new(),
            };
            lower_slot(&slot, &payload, &BTreeMap::new(), &mut card).unwrap();
            assert!(card.play.is_none());
            assert!(card.static_abilities.is_empty());
            assert_eq!(card.effects.len(), usize::from(pin.discard));
            if let [effect] = card.effects.as_slice() {
                let effect = serde_json::to_value(effect).unwrap();
                assert_eq!(effect["event"]["event"], "play_card");
                assert_eq!(effect["body"][0]["then"][0]["count"], json!([1, 1]));
                assert_eq!(effect["body"][0]["then"][1]["intent"]["reason"], "discard");
            }
            intrinsics::check(&payload, &[&slot], false, false, projection, &[]).unwrap();
            validate_card_ir(&dict, &card).unwrap();
        }
    }

    #[test]
    fn paired_headings_require_exact_printed_amount_roles_and_full_slot() {
        let (mut slot, mut payload) = frozen(&PINS[1]);
        assert!(verifies_intrinsic(&slot, &payload, "Shield"));
        assert!(verifies_intrinsic(&slot, &payload, "Assault"));
        payload["keywords"][1]["occurrences"][0]["parameters"]["value"] = json!(1);
        assert!(!verifies_intrinsic(&slot, &payload, "Shield"));
        assert_eq!(
            lower_combat_keywords(&slot, &payload)
                .unwrap_err()
                .mechanism,
            "combat_keyword.effective_gameplay"
        );

        let (_, payload) = frozen(&PINS[1]);
        slot.instructions[1]["args"]["condition"]["combat_role"] = json!("attacker");
        assert_eq!(
            lower_combat_keywords(&slot, &payload)
                .unwrap_err()
                .mechanism,
            MECHANISM
        );

        let (mut slot, payload) = frozen(&PINS[0]);
        slot.instructions.pop();
        assert!(!verifies_intrinsic(&slot, &payload, "Assault"));
        assert_eq!(
            lower_combat_keywords(&slot, &payload)
                .unwrap_err()
                .mechanism,
            MECHANISM
        );

        let (mut slot, payload) = frozen(&PINS[2]);
        slot.metadata["accelerate"] = json!(true);
        assert!(!verifies_intrinsic(&slot, &payload, "Assault"));
        slot.card_id = "riftbound:inferna".into();
        assert!(lower_combat_keywords(&slot, &payload).unwrap().is_none());
    }
}
