//! Signed V136 Deploy Gear with local Hold and Conquer receipts.

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostStage, Effect, EventFilter, Modifier,
        StaticAbility, TargetSpec, TriggerCapture,
    },
    expr::{Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, Orientation},
};

use super::{LegacySlot, Unsupported, resource_gear::GOLD, tokens::RECRUIT};

const UNIT: &str = "unit";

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
        card: "riftbound:banner-of-conquest",
        revision: "e5b8e16649d5b697fa74ba277e02e5390145bf95656f8acb8914235429095e0a",
        source: "ce33002cbcbee0ce363497e584bf6a8acbc38ca266dc2b7a89140273ed399809",
        program: "c7b4f067d4e7fcb5d984cd758953d7a97a683e094a6c4c8c45b11a11a2373e33",
        metadata: "5f273fb40b944b66123aa610ffb7a207b0b1f26d16b204d242d0c14da7784652",
        gameplay: "0f96751100e98f0a9e770b9e1ae9a7315ce3420f7234f2d03024895a5a535a3f",
    },
    Pin {
        card: "riftbound:blossoming-dreamroot",
        revision: "dc0f104c9839a2275ad9ee0cd7c6c9c1ac0b4ae45ad90e02dc01a3a80559464e",
        source: "a8ad809672c133540288738e0eaf48c673871d2f865a216a6e0e1606f933bb1f",
        program: "3474eb4687c92b285b18ccf359d11346939374ac79eabb4445f8453b9b5d6a3f",
        metadata: "7d9da14c54b862afacf12da2d42d2837a05ea4e81622eec7bcdcb45054efab5f",
        gameplay: "0c68fb1431a3c1d8cfe14e4f42424cf7e6fac01f76c8084998f63859920ebe70",
    },
    Pin {
        card: "riftbound:concert-poster",
        revision: "e87a415710538eb192637a4dadc4b4939299e0bbeba567acf01c0894119e3827",
        source: "60d733c4c865fa17ca4359416cf54eb4e31150186b48b44907624466eb5c3e7e",
        program: "009f8a7c43fd1215c9075c8d160d37a1c16e59d75f9d987439a3b1d55e588e5b",
        metadata: "2195f4165d44c634a022ab1e9ee9b2d9c01901eff4e4e667def78c701c4378ec",
        gameplay: "45876d5c1f5f3f2aedf15e481a72b890fddf347743da2d6fcadb9b71d1514db4",
    },
    Pin {
        card: "riftbound:pillaged-armory",
        revision: "0329230517d5e3ac8a650d15b121e8052e40050d732dc1737e143b0079337076",
        source: "77cf959825ff0c67798981646cf55355b4339179e9e3bd55771b97d74263aedb",
        program: "e85cd08f65f87209a8a2d30cb154cdb7cb6d789d7c274f0a5e1a49872730fd12",
        metadata: "c4564b48ca2c535486e577087b7ac860bd44b424fc51bc8e50264614390192aa",
        gameplay: "32f850c73620d14df988f8f3e7b8ee177b2c58b809a5ab35b103c4a48f5b2d67",
    },
    Pin {
        card: "riftbound:portable-portal",
        revision: "3bfd26d71db48c16039535471a1ebc4a070c00d888b0fee2c3cc607c97a99bd6",
        source: "8803573e717d5320e936c6b716bf1b08a46c4a33ae361ad307e3c01249b1c3ec",
        program: "28133712979cd5bc5671e73a34e4b5e2fe7c9bd65d2038264c22b87a97253fec",
        metadata: "e21d1d42bccea01efb85805991d09476782c8e97495d35345d6a9a00044d8740",
        gameplay: "58f405c68434e46c9afea35d5a3b03807a01f68de5a41ad9fb42d7c43da7f97e",
    },
    Pin {
        card: "riftbound:resource-extractor",
        revision: "4446629bff68b02b0c3394f673687df3eed41bba9d3042c9e4b7beed9cf30c7b",
        source: "cda886b323ae894705a27f53ba734ed7efaa033c023eb594802a1d919b0675df",
        program: "217cb6f0711ee8ad83856d9360581dbffcba61c34ba23fb2dbb51fa49eb8b74e",
        metadata: "aec1e088bdb982d3cab1ae71ad7542d3a5e35f8ba376a8111b71e21990a69cc1",
        gameplay: "e451423f230fb0d8ead04fa6cd0915fca59c8514d261d8882a2d202113e992f1",
    },
    Pin {
        card: "riftbound:the-good-stuff",
        revision: "fec771b5eb862c8abfef72e758933265a88b5c8b3822972548ccaee2b4a659f4",
        source: "b38609e0fda3d2b74560c001682777e09395187dc937dfa34a6c0a67680834ec",
        program: "d75573416143f75dc563309a0a31d0c2bd251bd2d91b9cfc2e00c14c46c0389a",
        metadata: "f6ec4bfa878edfcffedc7cc661ee11394717dc4448307ea60c5798230b084e76",
        gameplay: "10078ea800b8972f63cc2aeab130ef1043853ebb5caa73759547df72501d7391",
    },
];

fn verify(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(None);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json_digest(&slot.instructions, pin.program)
        || !matches_json_digest(&slot.metadata, pin.metadata)
        || !matches_json_digest(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            "riftbound.deploy_gear",
            "the full source, Deploy lifecycle, or destination gameplay changed",
        ));
    }
    Ok(Some(pin))
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    let Ok(Some(pin)) = verify(slot, gameplay) else {
        return &[];
    };
    match pin.card {
        "riftbound:banner-of-conquest" => &["Assault"],
        "riftbound:pillaged-armory" => &["Buff"],
        "riftbound:portable-portal" => &["Ganking"],
        "riftbound:resource-extractor" => &["Reaction", "Add"],
        _ => &[],
    }
}

pub(super) fn required_token(slot: &LegacySlot) -> Option<&'static str> {
    match slot.card_id.as_str() {
        "riftbound:concert-poster" => Some(RECRUIT),
        "riftbound:resource-extractor" => Some(GOLD),
        _ => None,
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verify(slot, gameplay)? else {
        return Ok(false);
    };

    card.effects.push(deploy_opponent_hold());

    let additions = match pin.card {
        "riftbound:banner-of-conquest" => {
            card.static_abilities
                .push(local_keyword("Assault", Some(1)));
            Vec::new()
        }
        "riftbound:blossoming-dreamroot" => vec![trigger(
            "rules-win",
            local("local_battlefield_combat_win"),
            Vec::new(),
            None,
            vec![draw(1)],
        )],
        "riftbound:the-good-stuff" => {
            let args = json!({"rule":"riftbound.discard_from_hand","player":"actor","count":1});
            let discard = super::hand::lower_discard_from_hand(
                args.as_object().expect("fixed discard operands"),
            )?;
            vec![
                trigger(
                    "rules-entry",
                    entry(),
                    Vec::new(),
                    None,
                    vec![discard, draw(3)],
                ),
                trigger(
                    "rules-own-hold",
                    local("local_battlefield_hold"),
                    Vec::new(),
                    None,
                    vec![emit(Intent::ReturnToOwner {
                        cards: board_source_gear(),
                        zone: "hand".into(),
                    })],
                ),
            ]
        }
        "riftbound:pillaged-armory" => {
            let targets = vec![target(all(vec![board_unit(), friendly()]))];
            let body = vec![emit(Intent::AddCounters {
                targets: EntitySetExpr::Filtered {
                    entities: Box::new(selected()),
                    filter: Box::new(FilterExpr::Compare {
                        comparison: Comparison::Equal {},
                        left: IntExpr::Counter {
                            entity: EntityExpr::CurrentTarget {},
                            counter: "buff".into(),
                        },
                        right: integer(0),
                    }),
                },
                counter: "buff".into(),
                amount: integer(1),
            })];
            vec![
                trigger("rules-entry", entry(), targets.clone(), None, body.clone()),
                trigger(
                    "rules-conquer",
                    local("local_battlefield_conquer"),
                    targets,
                    None,
                    body,
                ),
            ]
        }
        "riftbound:concert-poster" => {
            let body = vec![play_exhausted(RECRUIT)];
            vec![
                trigger(
                    "rules-entry",
                    entry(),
                    Vec::new(),
                    Some("energy"),
                    body.clone(),
                ),
                trigger(
                    "rules-conquer",
                    local("local_battlefield_conquer"),
                    Vec::new(),
                    Some("energy"),
                    body,
                ),
            ]
        }
        "riftbound:portable-portal" => {
            card.static_abilities.push(local_keyword("Ganking", None));
            vec![trigger(
                "rules-entry",
                entry(),
                vec![target(all(vec![
                    card_type("unit"),
                    zone("battlefield"),
                    same_site_as_gear(),
                ]))],
                Some("power_body"),
                vec![emit(Intent::SetGroupOrientation {
                    targets: selected(),
                    orientation: Orientation::Ready,
                })],
            )]
        }
        "riftbound:resource-extractor" => vec![trigger(
            "rules-ending",
            local("local_battlefield_ending_step"),
            Vec::new(),
            None,
            vec![play_exhausted(GOLD)],
        )],
        _ => unreachable!("verified V136 Deploy cohort"),
    };
    card.effects.extend(additions);
    Ok(true)
}

fn event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: Some(PlayerExpr::Actor {}),
        subject: None,
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn entry() -> EventFilter {
    EventFilter {
        subject: Some(FilterExpr::Entity { entity: source() }),
        completed_play: Some(CompletedPlayFilter {
            card_type: Some("gear".into()),
            ..CompletedPlayFilter::default()
        }),
        ..event("completed_play_before_observers")
    }
}

fn local(name: &str) -> EventFilter {
    EventFilter {
        to: Some(ZoneExpr::EntityZone { entity: source() }),
        ..event(name)
    }
}

fn trigger(
    id: &str,
    event: EventFilter,
    targets: Vec<TargetSpec>,
    resource: Option<&str>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: vec!["battlefield".into()],
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: resource.is_some(),
        chooser: resource.map(|_| PlayerExpr::Actor {}),
        player_target: None,
        zone_target: None,
        finalization_cost: resource.map(|name| CostBundle {
            stages: vec![CostStage {
                payments: vec![Cost::Resource {
                    payer: None,
                    resource: name.into(),
                    amount: integer(1),
                }],
            }],
        }),
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

pub(super) fn deploy_opponent_hold() -> Effect {
    let mut event = local("local_battlefield_hold");
    event.player = Some(PlayerExpr::Opponent {
        player: Box::new(PlayerExpr::Actor {}),
    });
    trigger(
        "rules-opponent-hold",
        event,
        Vec::new(),
        None,
        vec![emit(Intent::Destroy {
            cards: board_source_gear(),
        })],
    )
}

fn board_source_gear() -> EntitySetExpr {
    EntitySetExpr::Filtered {
        entities: Box::new(EntitySetExpr::Entities {
            entities: vec![source()],
        }),
        filter: Box::new(all(vec![card_type("gear"), board()])),
    }
}

pub(super) fn local_keyword(keyword: &str, amount: Option<i32>) -> StaticAbility {
    StaticAbility {
        id: "rules-aura".into(),
        active_zones: vec!["battlefield".into()],
        filter: all(vec![
            card_type("unit"),
            friendly(),
            FilterExpr::InZone {
                zone: ZoneExpr::EntityZone { entity: source() },
            },
        ]),
        condition: None,
        layer: "keywords".into(),
        modifiers: vec![Modifier::AddKeyword {
            keyword: keyword.into(),
            argument: amount.map(integer),
        }],
    }
}

fn same_site_as_gear() -> FilterExpr {
    FilterExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count {
            entities: EntitySetExpr::ZoneMembers {
                zone: ZoneExpr::EntityZone {
                    entity: EntityExpr::RootCandidate {},
                },
                filter: Box::new(FilterExpr::Entity { entity: source() }),
            },
        },
        right: integer(0),
    }
}

fn target(item_filter: FilterExpr) -> TargetSpec {
    TargetSpec {
        bind: UNIT.into(),
        count: [1, 1],
        item_filter,
        group_constraint: None,
    }
}

fn draw(count: i32) -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(count),
    })
}

fn play_exhausted(card_id: &str) -> Instruction {
    emit(Intent::QueueTokenPlays {
        player: PlayerExpr::Actor {},
        token_card: card_id.into(),
        count: integer(1),
        destination: ZoneExpr::Owned {
            zone: "base".into(),
            owner: PlayerExpr::Actor {},
        },
        ready: false,
    })
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn friendly() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn board_unit() -> FilterExpr {
    all(vec![card_type("unit"), board()])
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone("base"), zone("battlefield")],
    }
}

fn card_type(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn zone(name: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: name.into() }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn selected() -> EntitySetExpr {
    EntitySetExpr::Target { bind: UNIT.into() }
}

fn source() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
