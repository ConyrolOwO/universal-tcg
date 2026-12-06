//! Verified Sprite lifecycle and token producers from the frozen release.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostStage, Effect, EventFilter, ObjectCostAction,
        PlaySpec, TimingOverride, TriggerCapture,
    },
    expr::{BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{
    LegacySlot, Unsupported, hidden, require_token_template, spells::install_hand_resolution,
};

pub(super) const SPRITE: &str = "riftbound:sprite";
const TEMPORARY: &str = "Temporary";
const BEGINNING: &str = "beginning_phase_start";
const MECHANISM: &str = "temporary_tokens.signed_slot";

#[derive(Clone, Copy)]
enum Profile {
    Sprite,
    Fountain,
    Mother,
    Queen,
    Trevor,
    Call,
    Burst,
    Bloom,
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
        profile: Profile::Fountain,
        card: "riftbound:sprite-fountain",
        revision: "2b4c5a04f7b587f8d016c6625c9d4459d6cfcc4b7759b2261b3058100a160c2f",
        source: "025640930577b6aa9c1c9a010f605d01200949ed4d6ff6fa9a9013bf66e56e79",
        program: "a1e3fafe3fe1db9b9fe3c1b32e913597ee9eea18c76bde9b171d69704b735111",
        metadata: "33cc65a41dbe7bf50031b24e2bf7943dcecbe871783e05b9a81f890c5f59eb18",
        gameplay: "38d9261ee312b640b55e6b2cae2704dc8ae8d4a317b32bf2aed905ca4e243314",
    },
    Pin {
        card: SPRITE,
        profile: Profile::Sprite,
        revision: "a0dc7fc0b50840b58958ded8a3585c91e567e776b1da3bd63658c49626583c29",
        source: "fa4e8db1c70114345d540877ff1462b5c509cb2b81377efe6535038a5c2f78dc",
        program: "906cf4de42f24de8e986209ba1537024ff370043417761d2d782891a30bc5b22",
        metadata: "d46a8e9c4b19824692b44bf15a76e1f6c9f6b88c8418862d685502a26a431f23",
        gameplay: "3770321daf23e2e375b80ec2b63504b9d11732701493fa6757901fb105049591",
    },
    Pin {
        card: "riftbound:sprite-mother",
        profile: Profile::Mother,
        revision: "b0f78b4841152348e6ccb9d19bc6252324e183140260cb66d45479ccbb78fc42",
        source: "2d6d9b90d261c7d36549c52c62facaa94b519a5ea76206e69a64e0f64a24f8b6",
        program: "063b03d2ac2bf6bcfb7c729e302a21c0bd751f1be89a2686d066f086090436f1",
        metadata: "b84add3453e192a5068434a7cb3c597c06b59278fd7b83388e6b97a9ea702ad6",
        gameplay: "151ac5eb72be60e124ac4bd1689f6798dea462632ada24e628e538b1d45fe9b9",
    },
    Pin {
        card: "riftbound:sprite-queen",
        profile: Profile::Queen,
        revision: "2d568fd3ae01c26d1099d91927da2ef34ac99e6c65f1749dfbee77a30864041d",
        source: "517917fcf1eb5004a2deb29a0225cfeb0bf1f47b53403b6bde58835b7f8b4574",
        program: "d56a3249a124b81b34ce31be3dddc0f67648c10c7d648d5207253ad329ee208c",
        metadata: "716703664cde41acf8fb241fc4c130987fc3b58537f38c9479fa3768e6927082",
        gameplay: "53e85d1bbeb31fc6017b3ce15277428526d72f99d9803d17c176563f0d0b3909",
    },
    Pin {
        card: "riftbound:trevor-snoozebottom",
        profile: Profile::Trevor,
        revision: "890b7d4edb11ffeabea42c0526bdde41b15fd68d6c6a8495d507ea46029053c3",
        source: "e172d147f2a2efb1423f35b80b609c88b78320d39f3d1f5424f4ec1cda3ef3dc",
        program: "a2c2a1d9050c606d7a6700796b054b10c33ebc8f44eaa421f1c785ac7582a9b5",
        metadata: "9312187fc94a1721ee44d1ad88ae76d0eb7c63fbad0ce276ba3529c4550fcf8f",
        gameplay: "5cffc575d61c6d2c9afe70515f6f228862c6f8b7d7bc4655ae978fb6e92af89a",
    },
    Pin {
        card: "riftbound:sprite-call",
        profile: Profile::Call,
        revision: "c5e59d7c84ca6015c6d91893f1f92330881f3bfa322aa885a37cb517ee5fdfde",
        source: "7140356448bccb73fb85175a4b14cbca4e336a7b004c62d4b658970b29bd152c",
        program: "9abfcf1fcd38625370e314c0e22e6df9899570cfa49062806a943c5af4d7e2e3",
        metadata: "6cecd136ed2630bdaa5411c281bfee3f727a15a4018fe86cb6f426f40a0249cd",
        gameplay: "f2ecf37166f0261e55505c27853f0e54ba0a0f666f266414b3ad5c047928855f",
    },
    Pin {
        card: "riftbound:sprite-burst",
        profile: Profile::Burst,
        revision: "dafee2e4c64c877764aef8c0d7a9cc3b67236ebdd05e0e2aeb1f3b306191067c",
        source: "8c2d2e66174795380c2b66a68a00b13db9993b8be2629387b5a1110952e9473b",
        program: "c708e6e42a6a067998a0d344948755095b5382e5d175dbd415d43c6877be9ac8",
        metadata: "3d6ea275b589909bb0f8479f26d94a8d44ef7e6cb86c216560f355e58b2767ff",
        gameplay: "36c74c22fe5223b63dded4aec2f4d27996b6c45485139ddc8aac4819b67f2325",
    },
    Pin {
        card: "riftbound:bashful-bloom",
        profile: Profile::Bloom,
        revision: "396b4855334169643164d5abf434aaf89c9a9db372bbe8afacff8d9e80219487",
        source: "f003a268c1a1126bb4fcd7de826342ae43738a02f345991efd5910b46f6384fa",
        program: "27cbb8c662208d052623cd86d9c3c0d2051e2e0cd22c3b9bac4c40d42b8197dd",
        metadata: "d88eb62f9e68d7b9c5cd0c05df59818b618b8daa3fad21a4f94778b3172b5009",
        gameplay: "c6c9142babe814a52c39488cf3a9a561318c72af234881215e2b98a2dec32fdc",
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
            "the signed Sprite lifecycle, producer or effective gameplay changed",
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

pub(super) fn verify_sprite_template(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<(), Unsupported> {
    if matches!(verified(slot, gameplay)?, Some(Profile::Sprite)) {
        Ok(())
    } else {
        Err(Unsupported::new(
            MECHANISM,
            "expected the verified Sprite definition",
        ))
    }
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified(slot, gameplay) {
        Ok(Some(Profile::Sprite | Profile::Fountain)) | Ok(None) | Err(_) => &[],
        Ok(Some(_)) => &[TEMPORARY],
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Deathknell" && matches!(verified(slot, gameplay), Ok(Some(Profile::Fountain)))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    require_token_template(templates, SPRITE)?;
    match profile {
        Profile::Sprite => card.effects.push(expiration("rules-0")),
        Profile::Fountain => {
            card.effects.push(permanent_expiration(
                "rules-temporary-expiry",
                FilterExpr::CardType {
                    card_type: "gear".into(),
                },
            ));
            let play = EventFilter {
                completed_play: Some(CompletedPlayFilter {
                    card_type: Some("gear".into()),
                    ..CompletedPlayFilter::default()
                }),
                ..source_event("completed_play_before_observers")
            };
            let to_base = TokenDestination::Fixed {
                zone: actor_zone("base"),
            };
            card.effects.push(trigger(
                "rules-play-sprite",
                play,
                board_zones(),
                None,
                play_sprites(1, to_base.clone()),
            ));
            let mut deathknell = trigger(
                "rules-death-sprite",
                source_event("gear_dies"),
                board_zones(),
                Some("Deathknell"),
                play_sprites(1, to_base),
            );
            let Effect::Triggered { capture, .. } = &mut deathknell else {
                unreachable!("Gear Deathknell")
            };
            *capture = TriggerCapture::SourceLastKnown;
            card.effects.push(deathknell);
        }
        Profile::Mother => card.effects.push(trigger(
            "rules-0",
            source_event("play_card"),
            board_zones(),
            None,
            play_here(),
        )),
        Profile::Queen => {
            let to_base = TokenDestination::Fixed {
                zone: actor_zone("base"),
            };
            card.effects.extend([
                trigger(
                    "rules-0",
                    source_event("play_card"),
                    board_zones(),
                    None,
                    play_sprites(1, to_base.clone()),
                ),
                trigger(
                    "rules-1",
                    own_beginning(FilterExpr::All {
                        filters: vec![board(), unit(), friendly()],
                    }),
                    board_zones(),
                    None,
                    play_sprites(1, to_base),
                ),
            ]);
        }
        Profile::Trevor => card.effects.push(trigger(
            "rules-1",
            source_event("hold"),
            vec!["battlefield".into()],
            None,
            play_here(),
        )),
        Profile::Burst => install_hand_resolution(
            card,
            &slot.slot,
            TimingOverride::Inherit {},
            PlaySpec::default(),
            vec![play_sprites(2, TokenDestination::ChooseLegal {})],
        )?,
        Profile::Call => install_hand_resolution(
            card,
            &slot.slot,
            TimingOverride::Named {
                timing: "action".into(),
            },
            PlaySpec {
                concealed: Some(hidden::concealment(false)),
                ..PlaySpec::default()
            },
            vec![play_sprites(
                1,
                TokenDestination::LockedZoneOrChooseLegal {},
            )],
        )?,
        Profile::Bloom => card.effects.push(bloom_activation()),
    }
    Ok(true)
}

pub(super) fn expiration(id: &str) -> Effect {
    permanent_expiration(id, unit())
}

pub(super) fn gear_expiration(id: &str) -> Effect {
    permanent_expiration(
        id,
        FilterExpr::CardType {
            card_type: "gear".into(),
        },
    )
}

fn permanent_expiration(id: &str, kind: FilterExpr) -> Effect {
    let capture = FilterExpr::All {
        filters: vec![board(), kind, friendly(), temporary()],
    };
    let destroy = emit(Intent::Destroy {
        cards: EntitySetExpr::Entities {
            entities: vec![EntityExpr::SelfEntity {}],
        },
    });
    trigger(
        id,
        own_beginning(capture),
        board_zones(),
        Some(TEMPORARY),
        // After ordering and responses, only the captured Board incarnation
        // must still exist. Let the normal destruction pipeline apply any
        // replacement, deaths and exit effects before scoring can continue.
        while_source_matches(board(), destroy),
    )
}

fn play_here() -> Instruction {
    let permitted_site = FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::InZone {
                zone: actor_zone("base"),
            },
            zone("battlefield"),
        ],
    };
    while_source_matches(
        FilterExpr::All {
            filters: vec![unit(), permitted_site],
        },
        play_sprites(
            1,
            TokenDestination::Fixed {
                zone: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
            },
        ),
    )
}

fn bloom_activation() -> Effect {
    let matching = FilterExpr::All {
        filters: vec![board(), unit(), friendly(), temporary()],
    };
    let energy = IntExpr::Max {
        left: Box::new(IntExpr::Constant { value: 0 }),
        right: Box::new(IntExpr::Subtract {
            left: Box::new(IntExpr::Constant { value: 4 }),
            right: Box::new(IntExpr::Count {
                entities: EntitySetExpr::Matching {
                    filter: Box::new(matching),
                },
            }),
        }),
    };
    let ready = FilterExpr::Orientation {
        orientation: Orientation::Ready,
    };
    Effect::Activated {
        id: "rules-0".into(),
        active_zones: vec!["legend".into()],
        timing: TimingOverride::Named {
            timing: "own_main_priority".into(),
        },
        allow_consumed_source: false,
        objects_before_targets: false,
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![
                    Cost::Resource {
                        payer: None,
                        resource: "energy".into(),
                        amount: energy,
                    },
                    Cost::Object {
                        action: ObjectCostAction::Exhaust {},
                        candidates: FilterExpr::All {
                            filters: vec![source(), ready.clone()],
                        },
                        count: [1, 1],
                        bind: None,
                    },
                ],
            }],
        },
        targets: Vec::new(),
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    FilterExpr::InZone {
                        zone: actor_zone("legend"),
                    },
                    friendly(),
                    ready,
                ],
            }),
        }),
        usage_limit: None,
        body: vec![play_sprites(1, TokenDestination::ChooseLegal {})],
    }
}

fn trigger(
    id: &str,
    event: EventFilter,
    active_zones: Vec<String>,
    keyword: Option<&str>,
    body: Instruction,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones,
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: keyword.map(str::to_owned),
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

fn source_event(event: &str) -> EventFilter {
    EventFilter {
        event: event.into(),
        player: None,
        subject: Some(source()),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn own_beginning(filter: FilterExpr) -> EventFilter {
    EventFilter {
        player: Some(PlayerExpr::Actor {}),
        subject: None,
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(filter),
        }),
        ..source_event(BEGINNING)
    }
}

fn while_source_matches(filter: FilterExpr, instruction: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(filter),
        }),
        then: vec![instruction],
        otherwise: Vec::new(),
    }
}

fn play_sprites(count: i32, destination: TokenDestination) -> Instruction {
    emit(Intent::PlayUnitTokens {
        player: PlayerExpr::Actor {},
        token_card: SPRITE.into(),
        count: IntExpr::Constant { value: count },
        destination,
        ready: true,
    })
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone("base"), zone("battlefield")],
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn temporary() -> FilterExpr {
    FilterExpr::Keyword {
        keyword: TEMPORARY.into(),
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn sprite_requires_the_exact_keyword_and_token_template() {
        let pin = PINS.iter().find(|pin| pin.card == SPRITE).unwrap();
        let mut slot = LegacySlot {
            card_id: SPRITE.into(),
            revision_id: pin.revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text:
                "[Temporary] _(Kill me at the start of your Beginning Phase, before scoring.)_"
                    .into(),
            program_sha256: Some(pin.program.into()),
            instructions: vec![json!({"op":"RegisterInterceptor", "args":{
                "condition":{"target":"source"},"event":"riftbound.keyword_query","source":"source",
                "modify":{"add_keywords":[{"name":"Temporary"}]}
            }})],
            metadata: json!({
                "compiler":"unit_token_template","domains":["colorless"],"energy":0,"hidden":false,
                "keywords":["Temporary"],"kind":"unit","power":0,"timing":"normal",
                "unit_token_profile":{"card_id":SPRITE,"deflect":0,"might":3,"tags":["Fae"],"temporary":true},
                "unit_token_template_runtime_version":1
            }),
        };
        let effective = json!({
            "cost":{"energy":null,"power":null},"stats":{"might":3,"might_bonus":null},
            "card_types":["unit"],"super_types":["token"],"domains":["colorless"],
            "tags":[{"name":"Fae","category":null}],
            "keywords":[{"name":"Temporary","source_listed":true,"is_cost_keyword":false,"is_card_modifier":true,
                "occurrences":[{"slot":"rules","argument":"","parameters":null}]}],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]
        });
        verify_sprite_template(&slot, &effective).unwrap();
        assert!(verified_mentions(&slot, &effective).is_empty());
        slot.metadata["unit_token_profile"]["temporary"] = json!(false);
        assert!(verify_sprite_template(&slot, &effective).is_err());
    }

    #[test]
    fn sprite_samples_controller_and_keyword_only_at_capture() {
        let Effect::Triggered {
            event,
            optional,
            keyword,
            capture,
            body,
            condition,
            ..
        } = expiration("rules-0")
        else {
            panic!("a mandatory Beginning trigger is required");
        };
        assert!(!optional);
        assert!(matches!(capture, TriggerCapture::Current));
        assert_eq!(keyword.as_deref(), Some(TEMPORARY));
        assert_eq!(event.event, BEGINNING);
        assert_eq!(event.player, Some(PlayerExpr::Actor {}));
        assert!(condition.is_none());
        assert!(
            matches!(&event.condition, Some(BoolExpr::Matches { filter, .. }) if matches!(
            &**filter, FilterExpr::All { filters } if filters.contains(&friendly()) && filters.contains(&temporary())))
        );
        assert!(
            matches!(body.as_slice(), [Instruction::Branch { condition, then, otherwise }] if
            matches!(&**condition, BoolExpr::Matches { entity: EntityExpr::SelfEntity {}, filter } if **filter == board())
            && matches!(then.as_slice(), [Instruction::EmitIntent { intent, .. }] if matches!(&**intent, Intent::Destroy { .. }))
            && otherwise.is_empty())
        );
    }
}
