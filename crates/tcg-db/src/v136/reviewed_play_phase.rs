//! Frozen completed-play, orientation and Beginning Step observers.

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostStage, Effect, EventFilter, GrantDuration,
        Modifier, ObjectCostAction, PlayTurnRelation, StatOperation, TargetSpec, TriggerCapture,
        UsageLimit, UsageReset,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{LegacySlot, Unsupported, hand::lower_discard_from_hand, predict::lower_predict};

const TARGET: &str = "target";
const MECHANISM: &str = "ability.reviewed_play_and_phase";
const IN_SHOWDOWN: &str = "during_showdown";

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
        card: "riftbound:agony-s-embrace",
        revision: "2cc667e0687cbe087e3daab790a0aba146fa86eaf63fb31d2c139b890a0be7ac",
        source: "14b2c6479232d8eaee6f235b558042c97aac26a8f82d8c9cf4923fc34dcdc000",
        program: "d5b9775edb46e1a35b0098ddd94c5dfddc633315ae524389f654fc26a06882ca",
        metadata: "87d0a63a841367584b9fdcad98f5b27524be96912d3b11a783845a4e955848a1",
        gameplay: "4715bf5c094df58a77b4dca76085d2a40aed4655a3d82a3c3a0cfa35d10d4b41",
    },
    Pin {
        card: "riftbound:chemtech-cask",
        revision: "6d7be7db85e50e06e906b1ba2ad3a02317c78a0c9ce6279887e0c84c40f3e8e1",
        source: "b48e8e8039e63d97cd4a4256228f0c71b33549bc0da7b796e918b88a4406e24b",
        program: "ec3a320abea5091ebc02a24862b0747b4d7ae63c7173df8557fece09aadda91c",
        metadata: "aa7eb0b8ccf242b0e82de79d1a70a23bd9a3a5bfc5dbf473a3d7d82c051e58ac",
        gameplay: "370ba66bbeb223d970a9dc34c9c2b1689642064828e0a4098ee9a84ae1187c84",
    },
    Pin {
        card: "riftbound:fresh-beans",
        revision: "987e846f051b44c9e8254046f5e4576b15cea7eb96f1b3c719050a90a0d5e728",
        source: "801790ae22de68893d1bd4bc8a5e192dfe3d84cfba4529e6edad253ca35633a8",
        program: "2db309b64ae382da17081bd803c621b58c3c1c1b5e78994897ebf75c51061660",
        metadata: "0646e56b550b8f6e5943cf706ce6b142505dae5c66c4df4ed1a946562690c5e8",
        gameplay: "34345a689e675f8d1bacc4a5df36198a50cea6e8ef3f425cc3c06776ffd1a1fb",
    },
    Pin {
        card: "riftbound:gentle-gemdragon",
        revision: "f75483521599f4805ba72a0d822dbefca50d4294c0636f78171721f6652beea9",
        source: "caa6ae9d2dd374b762ec593eb2c87ff33a787f5ac976c37bf32cb5bdeb7c430e",
        program: "ed5118f6008560d1c2b9724a3a5489899e6e03abf09bc8fe03bcb6e3065d1947",
        metadata: "6a36b9ec34c8908146231800dc9e2b8be0f8a6432eb3ba97db3c23ab7120be6c",
        gameplay: "5fc4bb29375d4512f8b654c73d833fc242e39e6beb095f4aab3b05e9ae86011f",
    },
    Pin {
        card: "riftbound:poro-herder",
        revision: "1a9739883941ee485d86de2ca71091e1d02592afd0547a6aa1313f59e43b1ca3",
        source: "f05a844adbbd55693781130a1cad712d114fc6a24ab63706613bf1988cfcd52d",
        program: "680578c05860f1e0f744c5cdf92f6e577d374979fd97eb703c8dbf808463af1d",
        metadata: "37ccee483f969d240497d769f2f218f80eee9c44ced2078afe2cb8196e0bd709",
        gameplay: "159b69b20a28ccf7d0c3913f2c690c3a7e8cb889ea8449c545c5e1a5b266ab97",
    },
    Pin {
        card: "riftbound:black-market-broker",
        revision: "ad043d05753114f0230c126c512054ee94f9b175e1f2c166d5728e88dc6d077c",
        source: "ff1fd569666c270d498c5923751c104e7178f571f55a43210e12e5f7fbababd0",
        program: "a0b4d6adb05c6a2d5fc8a5dcdea27de60f8af6a4665f1e3d04dce34ebcd576a9",
        metadata: "5db98bca1b74aacb17368dee250c3f9843c58604684ffb07753d5903233171f9",
        gameplay: "f92d0b3b1b475515ec7047c1b704f53e4eb8f852be7590ff663da844c7219ff2",
    },
    Pin {
        card: "riftbound:ember-monk",
        revision: "b2d0d06384cc53014048cab6d1ebfe81c2b6f083259bb5d3c3e8cb582271551a",
        source: "37d1bf07aa3924a6eb535d53bb8ab73611e47c5c332e584cefcff04c531644ca",
        program: "0dece97689c78fa3c6efc2271173ad3e7d97321d90aeb295e029050e222d0ad7",
        metadata: "4a4b72432dcc3bc218987678dd354de5cfb2cebcb002569b7b55b6e6003f150b",
        gameplay: "5e72aa7ce47d002cf17ddad8ffe7dd7c1e98908098e27fc232511c0629c9e941",
    },
    Pin {
        card: "riftbound:fretful-feline",
        revision: "c2855ac15a5f05bec729dfc6f3e1a1d609e6cac0c36e7b1c88e9ed4ca90bbc39",
        source: "52a55b816aed98cf9f42962816539e047a1cfb569481717e842463a0d979540b",
        program: "be292e8d750e2c6f8065bbc338589709f49aba72303c3ed6bf07aed40db4c603",
        metadata: "7c9812f07975f8b2c4963c040939d500db8d01e6187c4a864856e8dbc18f187e",
        gameplay: "ae968f780172be4b0bcd09b0dcf4466609511084e6f6d46aba1e6b5cebcfd613",
    },
    Pin {
        card: "riftbound:strigian-oracle",
        revision: "c3945638febc669efe38da45410c7e9da5d7a70d79b68ee18a58e6d182f87b30",
        source: "7fc065ca013e93ccf448bc4b7eb32e30ce0d85ac45e3a9ec77240dc19d4cd316",
        program: "751d4b1d8ad8036848f9f3af46e924868c3aec0a17bf1f7b7acc89faed563622",
        metadata: "635501756d75061b29c9bb91e6fa9f9c99ac996e1e5f488195732d622354cd53",
        gameplay: "ad043a48a86871dbe13b424ddd9a09063e3dd44ddf10b79800672c909702a4fa",
    },
    Pin {
        card: "riftbound:frozen-fortress",
        revision: "84755435f52d188b7389635ec51fffdfa8a30bfeebccf1d5c1b617af42d11b6b",
        source: "2bd9d4a4d2791b2ad2c81da6d7bfac27b6628196600b3187bd2dcb58f032e923",
        program: "2428d4c2de275ad0f32c4f44f5dd7acd887cce63aa725cbccac0dfcf8f9143e8",
        metadata: "1916f89feb3223e82cfeb307df49f4bdb432c816faaa3a1536002b096334fc42",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
];

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<bool, Unsupported> {
    let Some(pin) = PINS
        .iter()
        .find(|pin| pin.card == slot.card_id && slot.slot == "rules")
    else {
        return Ok(false);
    };
    if slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || !matches_digest(slot.source_text.as_bytes(), pin.source)
        || !matches_json(&slot.instructions, pin.program)
        || !matches_json(&slot.metadata, pin.metadata)
        || !matches_json(gameplay, pin.gameplay)
    {
        return Err(Unsupported::new(
            MECHANISM,
            "the complete signed observer or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if matches!(verified(slot, gameplay), Ok(true)) {
        match slot.card_id.as_str() {
            "riftbound:ember-monk" => &["Hidden"],
            "riftbound:strigian-oracle" => &["Predict"],
            _ => &[],
        }
    } else {
        &[]
    }
}

pub(super) fn requires_gold(slot: &LegacySlot) -> bool {
    matches!(
        slot.card_id.as_str(),
        "riftbound:black-market-broker" | "riftbound:chemtech-cask"
    )
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
) -> Result<Option<Vec<Effect>>, Unsupported> {
    if !verified(slot, gameplay)? {
        return Ok(None);
    }
    let effects = match slot.card_id.as_str() {
        "riftbound:black-market-broker" => {
            vec![receipt("rules-hidden-gold", "unit", hidden_play(), vec![gold()]).lower()]
        }
        "riftbound:ember-monk" => vec![
            receipt(
                "rules-hidden-might",
                "unit",
                hidden_play(),
                vec![if_source_live("unit", boost(2))],
            )
            .lower(),
        ],
        "riftbound:chemtech-cask" => {
            let mut trigger = receipt(
                "rules-opposing-turn",
                "gear",
                CompletedPlayFilter {
                    turn_player: Some(PlayTurnRelation::Other),
                    card_type: Some("spell".into()),
                    ..CompletedPlayFilter::default()
                },
                vec![gold()],
            );
            trigger.finalization_cost = Some(exhaust_source());
            vec![trigger.lower()]
        }
        "riftbound:fresh-beans" => {
            let mut trigger = receipt(
                "rules-showdown",
                "gear",
                CompletedPlayFilter {
                    card_type: Some("unit".into()),
                    required_facts: vec![IN_SHOWDOWN.into()],
                    ..CompletedPlayFilter::default()
                },
                vec![draw()],
            );
            trigger.finalization_cost = Some(exhaust_source());
            vec![trigger.lower()]
        }
        "riftbound:gentle-gemdragon" => {
            let mut trigger = receipt(
                "rules-dragon",
                "unit",
                CompletedPlayFilter::default(),
                vec![emit(Intent::SetGroupOrientation {
                    targets: EntitySetExpr::Filtered {
                        entities: Box::new(EntitySetExpr::Target {
                            bind: TARGET.into(),
                        }),
                        filter: Box::new(orientation(Orientation::Exhausted)),
                    },
                    orientation: Orientation::Ready,
                })],
            );
            trigger.event.subject = Some(any(vec![source(), tag("Dragon")]));
            trigger.targets.push(TargetSpec {
                bind: TARGET.into(),
                count: [0, 2],
                item_filter: all(vec![kind("rune"), zone("runes")]),
                group_constraint: None,
            });
            vec![trigger.lower()]
        }
        "riftbound:poro-herder" => {
            let mut trigger = receipt(
                "rules-poro",
                "unit",
                CompletedPlayFilter {
                    card_type: Some("unit".into()),
                    ..CompletedPlayFilter::default()
                },
                vec![
                    if_source_live(
                        "unit",
                        emit(Intent::AddCounters {
                            targets: self_set(),
                            counter: "buff".into(),
                            amount: integer(1),
                        }),
                    ),
                    draw(),
                ],
            );
            trigger.event.subject = Some(source());
            let poros = EntitySetExpr::Matching {
                filter: Box::new(all(vec![kind("unit"), board(), controlled(), tag("Poro")])),
            };
            trigger.event.condition = Some(BoolExpr::Compare {
                comparison: Comparison::Greater {},
                left: IntExpr::Count { entities: poros },
                right: integer(0),
            });
            vec![trigger.lower()]
        }
        "riftbound:agony-s-embrace" => {
            let mut effects = Vec::new();
            for (id, relation, discard) in [
                ("rules-hidden-own-turn", PlayTurnRelation::Own, false),
                ("rules-hidden-opposing-turn", PlayTurnRelation::Other, true),
            ] {
                let mut body = vec![draw()];
                if discard {
                    let operands =
                        json!({"count":1,"player":"actor","rule":"riftbound.discard_from_hand"});
                    body.push(lower_discard_from_hand(
                        operands.as_object().expect("fixed discard"),
                    )?);
                }
                let mut trigger = receipt(
                    id,
                    "legend",
                    CompletedPlayFilter {
                        turn_player: Some(relation),
                        ..hidden_play()
                    },
                    body,
                );
                // Turn relation is fixed over the same global turn, so these
                // two mutually exclusive declarations share the V1 limit.
                trigger.usage_limit = Some(UsageLimit::PerEntity {
                    count: 1,
                    reset: UsageReset::PerTurn {},
                });
                effects.push(trigger.lower());
            }
            effects
        }
        "riftbound:fretful-feline" => vec![oriented(
            "rules-become-ready",
            Orientation::Ready,
            vec![if_source_live("unit", boost(2))],
        )],
        "riftbound:strigian-oracle" => vec![oriented(
            "rules-become-exhausted",
            Orientation::Exhausted,
            vec![lower_predict(
                json!({"rule":"riftbound.predict","player":"actor"})
                    .as_object()
                    .expect("fixed Predict"),
            )?],
        )],
        "riftbound:frozen-fortress" => {
            let mut event = event("beginning_phase_start");
            event.player = Some(PlayerExpr::Actor {});
            let targets = EntitySetExpr::ZoneMembers {
                zone: ZoneExpr::Associated {
                    entity: EntityExpr::SelfEntity {},
                    relation: "site".into(),
                },
                filter: Box::new(kind("unit")),
            };
            vec![
                Observer {
                    id: "rules-beginning",
                    active_zones: vec!["battlefields".into()],
                    event,
                    finalization_cost: None,
                    targets: vec![],
                    usage_limit: None,
                    body: vec![emit(Intent::DealGroupDamage {
                        targets,
                        amount: integer(1),
                        source: Some(EntityExpr::SelfEntity {}),
                    })],
                }
                .lower(),
            ]
        }
        _ => unreachable!("verified observer"),
    };
    Ok(Some(effects))
}

struct Observer {
    id: &'static str,
    active_zones: Vec<String>,
    event: EventFilter,
    finalization_cost: Option<CostBundle>,
    targets: Vec<TargetSpec>,
    usage_limit: Option<UsageLimit>,
    body: Vec<Instruction>,
}

impl Observer {
    fn lower(self) -> Effect {
        let optional = self.finalization_cost.is_some();
        Effect::Triggered {
            id: self.id.into(),
            active_zones: self.active_zones,
            event: Box::new(self.event),
            capture: TriggerCapture::Current,
            keyword: None,
            optional,
            chooser: optional.then_some(PlayerExpr::Actor {}),
            player_target: None,
            zone_target: None,
            finalization_cost: self.finalization_cost,
            targets: self.targets,
            condition: None,
            usage_limit: self.usage_limit,
            body: self.body,
        }
    }
}

fn receipt(
    id: &'static str,
    source_kind: &str,
    filter: CompletedPlayFilter,
    body: Vec<Instruction>,
) -> Observer {
    let is_legend = source_kind == "legend";
    let mut event = event("completed_play");
    event.player = Some(PlayerExpr::Actor {});
    event.completed_play = Some(filter);
    if source_kind == "gear" {
        event.condition = Some(unattached());
    }
    Observer {
        id,
        active_zones: if is_legend {
            vec!["legend".into()]
        } else {
            board_zones()
        },
        event,
        finalization_cost: None,
        targets: vec![],
        usage_limit: None,
        body,
    }
}

fn oriented(id: &'static str, orientation_kind: Orientation, body: Vec<Instruction>) -> Effect {
    let mut event = event("orientation_changed");
    event.subject = Some(all(vec![
        source(),
        kind("unit"),
        orientation(orientation_kind),
    ]));
    Observer {
        id,
        active_zones: board_zones(),
        event,
        finalization_cost: None,
        targets: vec![],
        usage_limit: None,
        body,
    }
    .lower()
}

fn hidden_play() -> CompletedPlayFilter {
    CompletedPlayFilter {
        origin_zone: Some("concealed".into()),
        card_only: true,
        ..CompletedPlayFilter::default()
    }
}

fn event(name: &str) -> EventFilter {
    EventFilter {
        event: name.into(),
        player: None,
        subject: None,
        from: None,
        to: None,
        condition: None,
        require_last_timing: false,
        completed_play: None,
    }
}

fn boost(amount: i32) -> Instruction {
    emit(Intent::AddModifier {
        target: EntityExpr::SelfEntity {},
        layer: "add_might".into(),
        modifier: Box::new(Modifier::Stat {
            stat: "might".into(),
            operation: StatOperation::Add {},
            amount: integer(amount),
        }),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn if_source_live(card_type: &str, instruction: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(all(vec![kind(card_type), board()])),
        }),
        then: vec![instruction],
        otherwise: vec![],
    }
}

fn exhaust_source() -> CostBundle {
    CostBundle {
        stages: vec![CostStage {
            payments: vec![Cost::Object {
                action: ObjectCostAction::Exhaust {},
                candidates: all(vec![
                    source(),
                    kind("gear"),
                    controlled(),
                    board(),
                    orientation(Orientation::Ready),
                    FilterExpr::Compare {
                        comparison: Comparison::Equal {},
                        left: linked_objects(),
                        right: integer(0),
                    },
                ]),
                count: [1, 1],
                bind: None,
            }],
        }],
    }
}

fn unattached() -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Equal {},
        left: linked_objects(),
        right: integer(0),
    }
}

fn linked_objects() -> IntExpr {
    IntExpr::Count {
        entities: EntitySetExpr::Matching {
            filter: Box::new(FilterExpr::RelatedFrom {
                relation: "attached".into(),
                entity: EntityExpr::SelfEntity {},
            }),
        },
    }
}

fn draw() -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn gold() -> Instruction {
    emit(Intent::QueueTokenPlays {
        player: PlayerExpr::Actor {},
        token_card: super::resource_gear::GOLD.into(),
        count: integer(1),
        destination: ZoneExpr::Owned {
            zone: "base".into(),
            owner: PlayerExpr::Actor {},
        },
        ready: false,
    })
}

fn tag(tag: &str) -> FilterExpr {
    any(vec![
        FilterExpr::PrintedListContains {
            field: "tags".into(),
            item_field: Some("name".into()),
            value: tag.into(),
        },
        FilterExpr::Trait {
            trait_name: tag.into(),
        },
    ])
}

fn self_set() -> EntitySetExpr {
    EntitySetExpr::Entities {
        entities: vec![EntityExpr::SelfEntity {}],
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn controlled() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn orientation(orientation: Orientation) -> FilterExpr {
    FilterExpr::Orientation { orientation }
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

fn any(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::AnyOf { filters }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn kind(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn board() -> FilterExpr {
    any(vec![zone("base"), zone("battlefield")])
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn zone(name: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: name.into() }
}
