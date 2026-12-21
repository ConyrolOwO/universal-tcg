//! Verified printed entry orientation from the complete frozen V136 rules slot.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{CostOverride, GrantDuration, PlayGrant, PlaySpec, TimingOverride},
    expr::{BoolExpr, EntityExpr, PlayerExpr, ZoneExpr},
    instructions::Orientation,
};

use super::{Unsupported, source::LegacySlot};

const MECHANISM: &str = "interceptor/riftbound.unit_entering_board";
const SOURCE_ZONES: [&str; 2] = ["hand", "champion"];

#[derive(Clone, Copy)]
enum Keyword {
    Ganking,
    ShieldThree,
}

impl Keyword {
    fn name(self) -> &'static str {
        match self {
            Self::Ganking => "Ganking",
            Self::ShieldThree => "Shield",
        }
    }

    fn payload(self) -> Value {
        let (argument, parameters) = match self {
            Self::Ganking => ("", Value::Null),
            Self::ShieldThree => ("3", json!({"kind":"amount","value":3})),
        };
        json!([{
            "name":self.name(),"source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
            "occurrences":[{"slot":"rules","argument":argument,"parameters":parameters}]
        }])
    }
}

struct ReadyPin {
    card: &'static str,
    revision: &'static str,
    digest: &'static str,
    source: &'static str,
    domain: &'static str,
    energy: u32,
    power: u32,
    might: u32,
    keyword: Option<Keyword>,
}

const PINS: &[ReadyPin] = &[
    ReadyPin {
        card: "riftbound:eager-drakehound",
        revision: "a5f24cb1b66367329121e8ebb1986c304b79269ef42fd0de9c0db06f14f21f35",
        digest: "143836969a4080e69f4c95d8020982c303081d270aad6a4fbc906b22933b6db7",
        source: "I enter ready.",
        domain: "fury",
        energy: 3,
        power: 1,
        might: 3,
        keyword: None,
    },
    ReadyPin {
        card: "riftbound:vanguard-attendant",
        revision: "177bdd547e9832952575f0b0ff1ccf6add408a0ed6b27fe15c932e8e66bba962",
        digest: "143836969a4080e69f4c95d8020982c303081d270aad6a4fbc906b22933b6db7",
        source: "I enter ready.",
        domain: "order",
        energy: 6,
        power: 1,
        might: 5,
        keyword: None,
    },
    ReadyPin {
        card: "riftbound:wrath-of-the-freljord",
        revision: "6418e91c27d57377128565a35349e264754c39c371a6b3bd7db783fd9812d370",
        digest: "dbec73c5034e7e9b6f66a439bfb86033d1f257bb19ada3db674af327f107cafb",
        source: "I enter ready.\n[Shield 3] _(+3 :rb_might: while I’m a defender.)_",
        domain: "body",
        energy: 9,
        power: 0,
        might: 7,
        keyword: Some(Keyword::ShieldThree),
    },
    ReadyPin {
        card: "riftbound:master-yi-honed",
        revision: "9b1f2cee4f62222a1207845cfb98118799ec7d3f5795c4b4e4c697e4d8f3723b",
        digest: "e8992ebeb425925098050e6a770aaf50c06f2bda8e6bb1e7ed1f9603e73c913e",
        source: "[Ganking] _(I can move from battlefield to battlefield.)_\nI enter ready.",
        domain: "body",
        energy: 7,
        power: 1,
        might: 6,
        keyword: Some(Keyword::Ganking),
    },
];

impl ReadyPin {
    fn source_data(&self) -> (Value, Vec<Value>) {
        let ready = json!({"op":"RegisterInterceptor","args":{
            "event":"riftbound.unit_entering_board","source":"source",
            "condition":{"object":"source","same_play":true},"modify":{"enter_ready":true}
        }});
        let (keywords, instructions) = match self.keyword {
            None => (json!([]), vec![ready]),
            // The corresponding intrinsic keyword and amount are checked in the snapshot.
            Some(Keyword::ShieldThree) => (
                json!(["Shield"]),
                vec![
                    ready,
                    json!({"op":"RegisterInterceptor","args":{
                        "event":"riftbound.keyword_query","source":"source","condition":{"target":"source"},
                        "modify":{"add_keywords":[{"name":"Shield","value":3}]}
                    }}),
                ],
            ),
            Some(Keyword::Ganking) => (
                json!(["Ganking"]),
                vec![
                    json!({"op":"RegisterInterceptor","args":{
                        "event":"riftbound.standard_move_destinations","keyword":"Ganking","source":"source",
                        "condition":{"object":"source","origin_kind":"battlefield"},
                        "modify":{"allow_destination_kind":"battlefield"}
                    }}),
                    ready,
                ],
            ),
        };
        let metadata = json!({
            "compiler":"catalog","domains":[self.domain],"energy":self.energy,"hidden":false,
            "keywords":keywords,"kind":"unit","might":self.might,"permanent_runtime_version":1,
            "power":self.power,"timing":"normal"
        });
        (metadata, instructions)
    }

    fn matches_gameplay(&self, gameplay: &Value) -> bool {
        let power = (self.power != 0).then_some(self.power);
        let expected = self.keyword.map(Keyword::payload);
        gameplay["card_types"] == json!(["unit"])
            && gameplay["domains"] == json!([self.domain])
            && gameplay["cost"] == json!({"energy":self.energy,"power":power})
            && gameplay["stats"] == json!({"might":self.might,"might_bonus":null})
            && gameplay["effect_constraints"] == json!({})
            && gameplay.get("keywords") == expected.as_ref()
    }
}

fn verified_pin(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<&'static ReadyPin>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    let (metadata, instructions) = pin.source_data();
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.digest)
        || slot.source_text != pin.source
        || slot.metadata != metadata
        || slot.instructions != instructions
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the frozen source identity or complete sequence differs from the verified entry and keyword declarations",
        ));
    }
    if !pin.matches_gameplay(gameplay) {
        return Err(Unsupported::new(
            "entry.effective_gameplay",
            "the snapshot changes the verified base unit or intrinsic keyword and amount",
        ));
    }
    Ok(Some(pin))
}

/// A complete verified entry slot can also identify a printed keyword below its entry line.
pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    verified_pin(slot, gameplay)
        .ok()
        .flatten()
        .and_then(|pin| pin.keyword)
        .is_some_and(|keyword| keyword.name() == name)
}

pub(super) fn lower_ready_entry(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<PlaySpec>, Unsupported> {
    if verified_pin(slot, gameplay)?.is_none() {
        return Ok(None);
    }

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
    Ok(Some(PlaySpec {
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
        // Entry orientation is part of the committed play, including one authorized by another card.
        entry_orientation: Some(Orientation::Ready),
        ..PlaySpec::default()
    }))
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use crate::{
        ir::{
            CardBehaviorIR,
            validation::{parse_schema_dict, validate_card_ir},
        },
        v136::intrinsics,
    };

    use super::*;

    fn frozen(pin: &ReadyPin) -> (LegacySlot, Value) {
        let (metadata, instructions) = pin.source_data();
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
            metadata,
            instructions,
            program_sha256: Some(digest),
        };
        let mut payload = json!({"card_types":["unit"],"domains":[pin.domain],
            "cost":{"energy":pin.energy,"power":(pin.power != 0).then_some(pin.power)},
            "stats":{"might":pin.might,"might_bonus":null},"effect_constraints":{}});
        if let Some(keyword) = pin.keyword {
            payload["keywords"] = keyword.payload();
        }
        (slot, payload)
    }

    #[test]
    fn four_frozen_units_keep_their_base_play_and_ready_entry() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards
            .extend(PINS.iter().map(|pin| pin.card.to_owned()));
        let projection = dict.pack_projection.as_ref().unwrap().keyword_mask.as_ref();
        for pin in PINS {
            let (slot, payload) = frozen(pin);
            let play = lower_ready_entry(&slot, &payload).unwrap().unwrap();
            let shape = serde_json::to_value(&play).unwrap();
            assert_eq!(shape["entry_orientation"], "ready");
            assert!(shape.get("entry_after_cost").is_none());
            assert_eq!(
                shape["default"]["origin_zones"],
                json!(["hand", "champion"])
            );
            assert_eq!(shape["default"]["timing"]["kind"], "inherit");
            assert_eq!(shape["default"]["cost_override"]["kind"], "base");
            assert!(shape["alt_routes"].as_array().unwrap().is_empty());
            assert!(shape["repeat_costs"].as_array().unwrap().is_empty());
            let card = CardBehaviorIR {
                card: pin.card.into(),
                play: Some(play),
                static_abilities: Vec::new(),
                replacements: Vec::new(),
                effects: Vec::new(),
                subroutines: Vec::new(),
            };
            validate_card_ir(&dict, &card).unwrap();
            intrinsics::check(&payload, &[&slot], false, false, projection, &[]).unwrap();
        }
    }

    #[test]
    fn changes_to_the_signed_scope_and_printed_keyword_are_rejected() {
        let (mut slot, mut payload) = frozen(&PINS[2]);
        assert!(verifies_intrinsic(&slot, &payload, "Shield"));
        assert!(!verifies_intrinsic(&slot, &payload, "Ganking"));
        payload["keywords"][0]["occurrences"][0]["parameters"]["value"] = json!(2);
        assert!(!verifies_intrinsic(&slot, &payload, "Shield"));
        assert_eq!(
            lower_ready_entry(&slot, &payload).unwrap_err().mechanism,
            "entry.effective_gameplay"
        );
        let (_, payload) = frozen(&PINS[2]);
        slot.instructions[0]["args"]["condition"]["same_play"] = json!(false);
        assert_eq!(
            lower_ready_entry(&slot, &payload).unwrap_err().mechanism,
            MECHANISM
        );

        let (mut slot, payload) = frozen(&PINS[3]);
        slot.instructions.swap(0, 1);
        assert_eq!(
            lower_ready_entry(&slot, &payload).unwrap_err().mechanism,
            MECHANISM
        );
        slot.card_id = "riftbound:magma-wurm".into();
        assert!(lower_ready_entry(&slot, &payload).unwrap().is_none());
    }
}
