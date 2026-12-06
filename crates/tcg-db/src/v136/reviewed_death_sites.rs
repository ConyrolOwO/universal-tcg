//! Frozen V136 death effects using the actual casualty and its original site.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{Effect, EventFilter, TargetSpec, TriggerCapture, UsageLimit, UsageReset},
    expr::{BoolExpr, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{LegacySlot, Unsupported, require_token_template, tokens::RECRUIT};

const KOG: &str = "riftbound:kog-maw-caustic";
const MOURNFUL: &str = "riftbound:mournful-spirit";
const NASUS: &str = "riftbound:nasus-guardian-of-knowledge";
const VIKTOR: &str = "riftbound:viktor-leader";
const SITE: &str = "source_last_known_origin";
const TARGET: &str = "target";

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
        card: "riftbound:kog-maw-caustic",
        revision: "ad19956505be09a4ee44363ee003eb0b806d063ee6aece2e481e778a09773df1",
        source: "5d5af044d59ed5c8c58a77285022d73fcc3ebddfd945eb79d7df7cc5652e62de",
        program: "ac4ff134036596c02750ae53acf9fd5c93123c83fd932aa4af2f303816d4c2b5",
        metadata: "db79578056781edfbc51edac24bb4e5bdedbf1b4eef374e41ca98563ea757fe0",
        gameplay: "e42d8596b12d20e96dca916f8a843077821d806f16e0a1951d2af5d6e854fe0e",
    },
    Pin {
        card: "riftbound:mournful-spirit",
        revision: "d15797b7b14ffc1bdeca2031c2a0228e1786336ee5ff03b64c2809b4d3d85923",
        source: "f899540b6851ff4cc59504b04bdeef7a3b2d4e7b3f858a9f3034e082aa25f1a4",
        program: "5b5596c996a95b15a344811024b7f28f7194ed9f9def921fa2a1e4c8283fd1bb",
        metadata: "0403351cb30b721e9511d93e6ba779228d4e922d0deef9da356da45f3767a503",
        gameplay: "38e6c47afbbf223fdcee21c53ecde1abc1f876e135f2817731284f6de45ebb00",
    },
    Pin {
        card: "riftbound:nasus-guardian-of-knowledge",
        revision: "fbcdf81f4879f9dc334b752fb6c06bf169ca45245fbe7e8f118771dc7f3f59e9",
        source: "a3eb33add8d5bd783a88ffe7ac41afa5c7564eefddae51beba3890408e394fc6",
        program: "a0c2abcfceecada48d16c35e519c19876585de03a63675173930d9bb9fe5324a",
        metadata: "32a8217afc8445d5b6b36c2ecec628f9e6bc427e0b904510253ef13caa014531",
        gameplay: "a5515c75482d653cf920b53bb85fce177f36ece65d70a67df1f5ec124f557668",
    },
    Pin {
        card: "riftbound:viktor-leader",
        revision: "f8d635984c17873cbfe428d55ae9e790da097a9346adc1b4d89a92bb589c73d5",
        source: "772d30a09bae2b304efe25cc2179b5251cb3cfd35115ef5066b780409e4c6a02",
        program: "3ecbca7ab3da3ac1ac2044b7492dd70224ef591ca2b93f8b1dfaff55bcfb6a85",
        metadata: "2118553bb2a0709aac317622df38fb0d857d6c452c5afb198e4680adba98c704",
        gameplay: "d53e2d9fc47e3dd1702ea77120f7e8b90445c1ed651941ea1d37bc0e61f11385",
    },
];

fn matches_source(slot: &LegacySlot, gameplay: &Value, pin: &Pin) -> bool {
    slot.status == "executable"
        && slot.revision_id == pin.revision
        && slot.program_sha256.as_deref() == Some(pin.program)
        && digest(slot.source_text.as_bytes()) == pin.source
        && json_digest(&slot.instructions, pin.program)
        && json_digest(&slot.metadata, pin.metadata)
        && json_digest(gameplay, pin.gameplay)
}

fn json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|data| digest(&data) == expected)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    slot.slot == "rules"
        && name == "Deathknell"
        && PINS.iter().any(|pin| {
            matches!(pin.card, KOG | MOURNFUL)
                && pin.card == slot.card_id
                && matches_source(slot, gameplay, pin)
        })
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| slot.slot == "rules" && slot.card_id == pin.card)
    else {
        return Ok(false);
    };
    if !matches_source(slot, gameplay, pin) {
        return Err(Unsupported::new(
            "ability.reviewed_death_sites",
            "the signed Deathknell, actual casualty observer or gameplay changed",
        ));
    }
    let effect = match pin.card {
        KOG => kog(),
        MOURNFUL => mournful(),
        NASUS => nasus(),
        VIKTOR => {
            require_token_template(templates, RECRUIT)?;
            viktor()
        }
        _ => unreachable!("verified death profile"),
    };
    card.effects.push(effect);
    Ok(true)
}

fn kog() -> Effect {
    deathknell(
        "rules-last-site-damage",
        false,
        Vec::new(),
        vec![Instruction::Branch {
            condition: Box::new(BoolExpr::ZoneHasKind {
                zone: last_site(),
                zone_kind: "battlefield".into(),
            }),
            then: vec![emit(Intent::DealGroupDamage {
                targets: EntitySetExpr::ZoneMembers {
                    zone: last_site(),
                    filter: Box::new(card_type("unit")),
                },
                amount: integer(4),
                source: Some(EntityExpr::SelfEntity {}),
            })],
            otherwise: Vec::new(),
        }],
    )
}

fn mournful() -> Effect {
    deathknell(
        "rules-last-site-kill",
        true,
        vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: FilterExpr::All {
                filters: vec![
                    FilterExpr::AnyOf {
                        filters: vec![card_type("unit"), card_type("gear")],
                    },
                    FilterExpr::InZone { zone: last_site() },
                ],
            },
            group_constraint: None,
        }],
        vec![emit(Intent::Destroy {
            cards: EntitySetExpr::Target {
                bind: TARGET.into(),
            },
        })],
    )
}

fn nasus() -> Effect {
    trigger(
        "rules-enemy-death-here",
        death_event(FilterExpr::All {
            filters: vec![
                other(),
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Opponent {
                        player: Box::new(PlayerExpr::Actor {}),
                    },
                },
                FilterExpr::InZone {
                    zone: ZoneExpr::EntityZone {
                        entity: EntityExpr::SelfEntity {},
                    },
                },
            ],
        }),
        TriggerPolicy {
            capture: TriggerCapture::Current,
            keyword: None,
            optional: false,
            usage_limit: Some(UsageLimit::PerIncarnationOnCapture {
                count: 1,
                reset: UsageReset::PerTurn {},
            }),
        },
        Vec::new(),
        vec![emit(Intent::MovePrefix {
            player: PlayerExpr::Actor {},
            from: actor_zone("rune_deck"),
            to: actor_zone("runes"),
            count: integer(1),
            orientation: Orientation::Exhausted,
        })],
    )
}

fn viktor() -> Effect {
    trigger(
        "rules-other-non-recruit-died",
        death_event(FilterExpr::All {
            filters: vec![
                other(),
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Actor {},
                },
                FilterExpr::Not {
                    filter: Box::new(FilterExpr::Trait {
                        trait_name: "Recruit".into(),
                    }),
                },
            ],
        }),
        TriggerPolicy {
            capture: TriggerCapture::Current,
            keyword: None,
            optional: false,
            usage_limit: None,
        },
        Vec::new(),
        vec![emit(Intent::PlayUnitTokens {
            player: PlayerExpr::Actor {},
            token_card: RECRUIT.into(),
            count: integer(1),
            destination: TokenDestination::Fixed {
                zone: actor_zone("base"),
            },
            ready: false,
        })],
    )
}

fn deathknell(
    id: &str,
    optional: bool,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    trigger(
        id,
        death_event(source()),
        TriggerPolicy {
            capture: TriggerCapture::SourceLastKnownOrigin,
            keyword: Some("Deathknell"),
            optional,
            usage_limit: None,
        },
        targets,
        body,
    )
}

fn death_event(subject: FilterExpr) -> EventFilter {
    EventFilter {
        event: "unit_dies".into(),
        player: None,
        subject: Some(subject),
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

struct TriggerPolicy {
    capture: TriggerCapture,
    keyword: Option<&'static str>,
    optional: bool,
    usage_limit: Option<UsageLimit>,
}

fn trigger(
    id: &str,
    event: EventFilter,
    policy: TriggerPolicy,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(event),
        capture: policy.capture,
        keyword: policy.keyword.map(str::to_owned),
        optional: policy.optional,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: policy.usage_limit,
        body,
    }
}

fn other() -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(source()),
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn card_type(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn last_site() -> ZoneExpr {
    ZoneExpr::Input { name: SITE.into() }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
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
