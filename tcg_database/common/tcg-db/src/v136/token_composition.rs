//! Verified token templates and Board producers from the frozen release.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter, GrantDuration,
        ObjectCostAction, PlayGrant, PlaySpec, TimingOverride, TriggerCapture,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{LegacySlot, Unsupported, repeat::SAND_SOLDIER, require_token_template, tokens::MECH};

pub(super) const BIRD: &str = "riftbound:bird";
const DEATHKNELL: &str = "Deathknell";
const MECHANISM: &str = "unit_token_composition.signed_slot";

#[derive(Clone, Copy)]
enum Profile {
    BirdTemplate,
    PlayHere { token: &'static str, ready: bool },
    DeathknellBird,
    ActivateBirds,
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

// Match the whole slot and effective snapshot, including both copies of the
// producer template and the Bird definition's exact executable interceptor.
const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:antagonistic-apparatus",
        profile: Profile::PlayHere {
            token: MECH,
            ready: true,
        },
        revision: "fc21e9fece7e23783e3608f0ef0188f315427a6f1b7bf92a665b2cde531cbd1d",
        source: "e2eb066d3e9465ece5b76f0f1d6919bd8df07e82d6747cdbac96ab50afeabbae",
        program: "5e0aa81239dac8a84204835d5d07184dfd005a324b6e33952ec9e5c4b2e9e968",
        metadata: "d01c84209326c96a1e5b44a20815ca16cd4db6e553f5e0fa27a97c498d412f8b",
        gameplay: "d4f12c36be510829238ff00ea2d22b0b72645a77779f7ce979dc312d6f483a66",
    },
    Pin {
        card: BIRD,
        profile: Profile::BirdTemplate,
        revision: "154b89e9b8bac7693dfdd7dac4543a45bb2fa6a4fb8252f028ead4fced292dc8",
        source: "ab7b3d5c97531fb0aad5f4761b05b8e63d61c44b828423ab69870d60673fa1a6",
        program: "68f7d31fa95a151858180c436983bf868298737fbfaf6fb026ae12a8b1eae314",
        metadata: "9c735fc84b3c432694958115d1fb6aab7142a6aeb461e92bb74ac83259232c5b",
        gameplay: "ea000de95d911955b80cf0356e89fa7d1f48af8166890c88f2f19eca11a912e1",
    },
    Pin {
        card: "riftbound:carrion-dredger",
        profile: Profile::DeathknellBird,
        revision: "aa49c644191d8716f0df67cef51b5b269ac51334b5ae59276e38b6003a1179d6",
        source: "8ab875924e7191a7552f4eea61d4db6dc522a7982875e956c32ad18bec0bf115",
        program: "0bd1535a5c1c9c8ba40874e555d421aaa1992c92ea3d6c2d15e31e07f75ed6d9",
        metadata: "da3b2fad0b10fb83df9f19c0ce48700583bc926aca9b33b21def42fbc7f5077f",
        gameplay: "c84bcd48e2abb95f199b2152a329dd1907a5c5eb907ca7c7a5076246aae49e08",
    },
    Pin {
        card: "riftbound:frisky-hunter",
        profile: Profile::PlayHere {
            token: BIRD,
            ready: false,
        },
        revision: "953a65ee163704d956a9874a222fdef34e1bdc9586c6d390fe8dfe4ee5e4960f",
        source: "c2c38e136ea26157c00dc1add4cc8f5579d29d6d6438db1b1605fb5fceadadd7",
        program: "e6bd4724525b07a70a87e8ebf562cdecdbb44d3fceb52754f1d8d5414a8cc00c",
        metadata: "14f99a147ed0b5a781a9313f27a0ce0a0c8fd4eaa5facc354a2679d08ae2a675",
        gameplay: "f51e17716f5a127b30d9f0a26b192583dec10b898535e71418e7f6200a01d7d0",
    },
    Pin {
        card: "riftbound:hunting-dog",
        profile: Profile::DeathknellBird,
        revision: "bc4f7d2a19bfc463f5ee7b2555d8776a06b9a0a124412e141c579b0d7b561f28",
        source: "8ab875924e7191a7552f4eea61d4db6dc522a7982875e956c32ad18bec0bf115",
        program: "0bd1535a5c1c9c8ba40874e555d421aaa1992c92ea3d6c2d15e31e07f75ed6d9",
        metadata: "f0c854825c83ec13f5e4837d37145012f6fb4d9bee8dcc61304882b102efa255",
        gameplay: "b29e81612875a091746e5100ae894959e602cc76c571e489a48ad7bf84455d96",
    },
    Pin {
        card: "riftbound:industrious-mechsmith",
        profile: Profile::PlayHere {
            token: MECH,
            ready: false,
        },
        revision: "edbc4d0ee107801a0e36ca7cb8450e5f774317f7cacd884ba9e125e44661fa66",
        source: "6fe63990cf23d15eb05580f642d5209fa242b777be60727268fac8644922ecd7",
        program: "af2b09c843014b3e51adfff3169a624fee5ea1ac37ab0960c31586e133e8d0aa",
        metadata: "48b8cd45533596cf0be92aec280d5a83f17358d9b541491ecdaaca71b5f99ebf",
        gameplay: "b48ab276c4c240dc61647a261f795b6f4c598138e2de6af0733e988182cd85b7",
    },
    Pin {
        card: "riftbound:royal-guard",
        profile: Profile::PlayHere {
            token: SAND_SOLDIER,
            ready: false,
        },
        revision: "4b36ad59ea26e3c2954de2334a72b26c1f502cfd7c1c439aae500382e18b3226",
        source: "04f37411d341a75872b62fe2348eab50648e14d0a9f7694a48e82bb8b120c2e9",
        program: "d31c907b7f8e8a88f7c616181ee139ce9b6ce96454210b786ca3656a6b4f2b3d",
        metadata: "a9702c1539e1fab836147014c3e3e625a2bca258e927e55afbcc0d3842c8b97a",
        gameplay: "fb8e1fd07ff86dedc98922463b4a6439a64d116d5cdc3acd61df2aa9e879c4a9",
    },
    Pin {
        card: "riftbound:ultrasoft-poro",
        profile: Profile::ActivateBirds,
        revision: "9a33a99eb32589057b2fb64c74fff9e01c8ddd8b06cec2576e4d174b1c939902",
        source: "e47e6c8aa7de3a067a83803f26e10026bf1fa1fab95778edd7f8f3a49a2281ff",
        program: "f6c431247d15956e16c022d82de0241a3948ae2d9c2137e3169819c288a3b1ed",
        metadata: "ccc70d919af38a1fb8068bc24d7d9404b3ac352714436a044bbd8f9578e133c7",
        gameplay: "801ba995bbe7c7053738fd2993a126f66c52c8e1cbd69f865b61663e0b4bc908",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Profile>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json_digest(&slot.instructions, pin.program)
        || !matches_json_digest(&slot.metadata, pin.metadata)
        || !matches_json_digest(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the token declaration, printed properties or effective card changed",
        ));
    }
    Ok(Some(pin.profile))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

/// The executable Bird template implements its sole printed Deflect 1. The
/// card definition supplies the keyword once to the token on entry.
pub(super) fn verify_bird_template(slot: &LegacySlot, gameplay: &Value) -> Result<(), Unsupported> {
    if matches!(verified(slot, gameplay)?, Some(Profile::BirdTemplate)) {
        Ok(())
    } else {
        Err(Unsupported::new(
            MECHANISM,
            "expected the verified Bird token definition",
        ))
    }
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified(slot, gameplay) {
        Ok(Some(
            Profile::PlayHere { token: BIRD, .. }
            | Profile::DeathknellBird
            | Profile::ActivateBirds,
        )) => &["Deflect"],
        _ => &[],
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, keyword: &str) -> bool {
    keyword == DEATHKNELL && matches!(verified(slot, gameplay), Ok(Some(Profile::DeathknellBird)))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let effect = match verified(slot, gameplay)? {
        Some(Profile::PlayHere { token, ready }) => {
            require_token_template(templates, token)?;
            if ready {
                if card.play.is_some() {
                    return Err(Unsupported::new(
                        MECHANISM,
                        "another source slot already defines the play route",
                    ));
                }
                card.play = Some(ready_entry());
            }
            play_here(token, ready)
        }
        Some(Profile::DeathknellBird) => {
            require_token_template(templates, BIRD)?;
            deathknell_bird()
        }
        Some(Profile::ActivateBirds) => {
            require_token_template(templates, BIRD)?;
            activate_birds()
        }
        _ => return Ok(false),
    };
    card.effects.push(effect);
    Ok(true)
}

fn ready_entry() -> PlaySpec {
    let origin_zones = ["hand", "champion"];
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: origin_zones.into_iter().map(str::to_owned).collect(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::Any {
                conditions: origin_zones
                    .into_iter()
                    .map(|zone| BoolExpr::ZoneEquals {
                        left: source_zone(),
                        right: actor_zone(zone),
                    })
                    .collect(),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        entry_orientation: Some(Orientation::Ready),
        ..PlaySpec::default()
    }
}

fn play_here(token: &str, ready: bool) -> Effect {
    let original_unit = BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(FilterExpr::All {
            filters: vec![
                FilterExpr::CardType {
                    card_type: "unit".into(),
                },
                FilterExpr::AnyOf {
                    filters: vec![
                        FilterExpr::InZone {
                            zone: actor_zone("base"),
                        },
                        battlefield(),
                    ],
                },
            ],
        }),
    };
    trigger(
        if ready { "rules-1" } else { "rules-0" },
        "play_card",
        TriggerCapture::Current,
        None,
        Instruction::Branch {
            // Board movement preserves the captured incarnation and changes
            // its destination. An exit and re-entry invalidates that source.
            condition: Box::new(original_unit),
            then: vec![play_tokens(
                token,
                1,
                TokenDestination::Fixed {
                    zone: source_zone(),
                },
                ready,
            )],
            otherwise: Vec::new(),
        },
    )
}

fn deathknell_bird() -> Effect {
    trigger(
        "rules-0",
        "unit_dies",
        TriggerCapture::SourceLastKnown,
        Some(DEATHKNELL.into()),
        play_tokens(
            BIRD,
            1,
            TokenDestination::Fixed {
                zone: actor_zone("base"),
            },
            false,
        ),
    )
}

fn trigger(
    id: &str,
    event: &str,
    capture: TriggerCapture,
    keyword: Option<String>,
    body: Instruction,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(EventFilter {
            event: event.into(),
            player: None,
            subject: Some(source()),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: None,
        }),
        capture,
        keyword,
        optional: false,
        chooser: None,
        targets: Vec::new(),
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        condition: None,
        usage_limit: None,
        body: vec![body],
    }
}

fn activate_birds() -> Effect {
    let ready = FilterExpr::Orientation {
        orientation: Orientation::Ready,
    };
    Effect::Activated {
        id: "rules-0".into(),
        active_zones: vec!["battlefield".into()],
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Object {
                    action: ObjectCostAction::Exhaust {},
                    candidates: FilterExpr::All {
                        filters: vec![source(), ready.clone()],
                    },
                    count: [1, 1],
                    bind: None,
                }],
            }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    battlefield(),
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                    ready,
                ],
            }),
        }),
        usage_limit: None,
        body: vec![play_tokens(
            BIRD,
            2,
            TokenDestination::ChooseLegal {},
            false,
        )],
    }
}

fn play_tokens(token: &str, count: i32, destination: TokenDestination, ready: bool) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::PlayUnitTokens {
            player: PlayerExpr::Actor {},
            token_card: token.into(),
            count: IntExpr::Constant { value: count },
            destination,
            ready,
        }),
        bind: None,
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn source_zone() -> ZoneExpr {
    ZoneExpr::EntityZone {
        entity: EntityExpr::SelfEntity {},
    }
}

fn battlefield() -> FilterExpr {
    FilterExpr::ZoneKind {
        zone: "battlefield".into(),
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn bird() -> (LegacySlot, Value) {
        let pin = PINS.iter().find(|pin| pin.card == BIRD).unwrap();
        let slot = LegacySlot {
            card_id: BIRD.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: "[Deflect] _(Opponents must pay :rb_rune_rainbow: to choose me with a spell or ability.)_".into(),
            program_sha256: Some(pin.program.into()),
            instructions: vec![json!({"op":"RegisterInterceptor", "args":{
                "condition":{"target":"source"},"event":"riftbound.keyword_query","source":"source",
                "modify":{"add_keywords":[{"name":"Deflect","value":1}]}
            }})],
            metadata: json!({
                "compiler":"unit_token_template","domains":["colorless"],"energy":0,"hidden":false,
                "keywords":["Deflect"],"kind":"unit","power":0,"timing":"normal",
                "unit_token_profile":{"card_id":BIRD,"deflect":1,"might":1,"tags":["Bird"]},
                "unit_token_template_runtime_version":1
            }),
        };
        let effective = json!({
            "cost":{"energy":null,"power":null},"stats":{"might":1,"might_bonus":null},
            "card_types":["unit"],"super_types":["token"],"domains":["colorless"],
            "tags":[{"name":"Bird","category":"species"}],
            "keywords":[{"name":"Deflect","source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
                "occurrences":[{"slot":"rules","argument":"","parameters":null}]}],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]
        });
        (slot, effective)
    }

    #[test]
    fn bird_requires_exactly_the_printed_intrinsic_deflect() {
        let (mut slot, effective) = bird();
        verify_bird_template(&slot, &effective).unwrap();
        assert!(verified_mentions(&slot, &effective).is_empty());
        slot.instructions[0]["args"]["modify"]["add_keywords"][0]["value"] = json!(2);
        assert!(verify_bird_template(&slot, &effective).is_err());
        let (slot, mut effective) = bird();
        effective["keywords"][0]["occurrences"][0]["argument"] = json!("2");
        assert!(verify_bird_template(&slot, &effective).is_err());
    }
}
