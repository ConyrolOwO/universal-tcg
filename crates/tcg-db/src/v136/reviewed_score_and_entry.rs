//! Complete scoring, board-entry and last-known death effects from frozen V136.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostStage, Effect, EventFilter, GrantDuration,
        Modifier, ObjectCostAction, StatOperation, TargetSpec, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported, hidden::POWER_RESOURCES};

const TARGET: &str = "target";
const MECHANISM: &str = "ability.reviewed_score_and_entry";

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
        card: "riftbound:cosmic-vista",
        revision: "84eee34ea8ab62fc6d8946cbe58edcb4994a78c8df3482419dec4c6fa9f39a46",
        source: "08f63863b4898ead7906ddcfa31d0c779cb047c56274812d3583e75d146297b9",
        program: "d7533a881ab73fb41f7260e87316a7faeafc143db37443ef24756414df926b71",
        metadata: "46fd85f92b3fd4dd3afcc58446a4e002e5ca1c92c4c24c4429f903d3e73c01a6",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
    Pin {
        card: "riftbound:enthusiastic-promoter",
        revision: "d57e259bc2115f3a2ba3f1741f0446940e245379922c3f9ea00a282602823833",
        source: "509503697b6cca63d0856f8abe530b66e41494d75f15b47ecc99e4fbb2008aae",
        program: "796c4b3e25e49081cc94ef822f4fc269986f64b99811f684200762ff697c16b1",
        metadata: "5aad70d7d8c57dfdb3fbc584394f2d1b61cf10edea5f762b7c652560eb09b857",
        gameplay: "2f181165c1ca886305b711ac43c998fd7f4e6f7c7a8e534a869468b5d813c8d2",
    },
    Pin {
        card: "riftbound:herald-of-the-emperor",
        revision: "2ae406d2a3697a1e3279eb56309af3afedc21db9eabd71b1b5c0b871fa270d05",
        source: "2ffddf2dd708bb3daf88b2c1be74a563aee8a5e54bab3d9ed515154716ab8cc1",
        program: "e34faf7516f78d8eed56036eca788d5bdb7545dbfe2d904a2ddf8958fe8d7dc2",
        metadata: "17d329d9ea1faf29e86e91f45eb9411df9aa4341c4ddf0df62f50dedf425147e",
        gameplay: "652e05323609f216077198d037ede0d44c7164663e93d099864c12c27bb10d17",
    },
    Pin {
        card: "riftbound:kinkou-initiate",
        revision: "74f323fb69a9d5ceb03c2cf99cfdf16c7becc696d67917e735f4c5208ea41ba6",
        source: "d192f544e8cc1295ef1afc95549a8928c8daf24b8dc10d1a6c0ca23d34a6af6f",
        program: "ce12372164904b91e44eafdfd46df7d35e1bc5544750f1074a46c06a8f17563f",
        metadata: "86998cf77cca0d57644b2070ab8e6bf995901f4b86ad3253e7fb83317f32922b",
        gameplay: "fa251aa9fe5a3333b9b848b6a2b7a3b77d6a07a83eeb2f85489ebdbe48f33624",
    },
    Pin {
        card: "riftbound:monastery-of-hirana",
        revision: "ff716d1f30576d97379aec1c8909de11f0346ca10f248c9b91664f5c32592ef0",
        source: "c73b64aff94d8fd288d92dc9bad764704612fe26779e575952de2ee47c8c91e2",
        program: "723f376cad40be953733c749e2985f9c5e4f0680df5ad7a476acb53f8afbe0f8",
        metadata: "ea361b8ed9fc8825b2b9ede75b903262320397b682ea78cc62d03c93fa98da1b",
        gameplay: "11cd0e58a745a02f2bcd1b80e168ef20c5de3eda81abda2399da749bfc197691",
    },
    Pin {
        card: "riftbound:power-nexus",
        revision: "109490e4530bd27c37cc1bcf2cf9e04ef9299318f45454c26898fe4c55f75776",
        source: "36cc63266938f5fafb30838b1b17235331b5c513a458fac8e5b238b37b766b10",
        program: "07f2622d61d9d3d55ac88126730f0f16cce260989989a1c421a4588e2e870924",
        metadata: "03f4387f718b0baee51a74c2268c384066f0c74d8f037f58fa4b740ed44dceff",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
    Pin {
        card: "riftbound:seat-of-power",
        revision: "e07de68c2a8cdb69840abea44797466db77e97e1a30af14a136d32df6aac939b",
        source: "4ba06d4b5e2038da87906570ca3c9c0cb3831db239ccaec8d2ce2431370adb76",
        program: "bc123ffd278f8213e148c908e499ca3cb5573d91647efe858e1ad920dc9e58cb",
        metadata: "7a2fb98010ea8e6a7f2146fd987d28c9cd27b0fa924e7edf34a285f8684b1e7f",
        gameplay: "05de164db005cc1ca8d69ad97a30a64a3f19952f880cf44619695eeb6c0598cb",
    },
    Pin {
        card: "riftbound:shen-leader-of-the-kinkou-order",
        revision: "94e91a5cdb81732750d9efa0ddc1d72710323994a4bc50e1cf16cb4ce56ab05f",
        source: "0a212f5d3dd18b180ff74e0f6be0e2e15db4f9175b83fbcdf5b55df1db72ccd0",
        program: "97dac2b81f364be72cc597ced19cd422db12d6dc754d3443fecb38ff817248d4",
        metadata: "db5441209b611aacabfa4d080ebfd19e5f9e9189bb3f059e07ec351c7fdeb3e4",
        gameplay: "75241fe3b035b55fa85fe9b6bfc546e06e97aff8c1f2631d535b9252f04a4772",
    },
    Pin {
        card: "riftbound:unsung-hero",
        revision: "47779aed51db90bf1e8e02bb234643e4101682358a2e71912f27bb52512ff853",
        source: "9f46768425ca0a77396f5f335414bfb5e8f91d0f196ac1b039b4013e9ee5f8a7",
        program: "f21a3da1ddb1fdeb8ccd46107db5d29514ee74a38d6c56d3748b9bdaccdfb409",
        metadata: "314f1d1194dd84f2e10ed868c4b0ae88e966646d187fc863b504878e0bf6d8d3",
        gameplay: "3ea651250b681ccb20e9b9518025414c6f3ec52934331b8030d2769243755e44",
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
            "the complete signed trigger or gameplay changed",
        ));
    }
    Ok(true)
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if !matches!(verified(slot, gameplay), Ok(true)) {
        return &[];
    }
    match slot.card_id.as_str() {
        "riftbound:unsung-hero" => &["Mighty"],
        "riftbound:enthusiastic-promoter" => &["Buff"],
        _ => &[],
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, keyword: &str) -> bool {
    keyword == "Deathknell"
        && slot.card_id == "riftbound:unsung-hero"
        && matches!(verified(slot, gameplay), Ok(true))
}

pub(super) fn lower(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Effect>, Unsupported> {
    if !verified(slot, gameplay)? {
        return Ok(None);
    }
    let effect = match slot.card_id.as_str() {
        "riftbound:cosmic-vista" => {
            let runes = EntitySetExpr::ZoneMembers {
                zone: ZoneExpr::Owned {
                    zone: "rune_deck".into(),
                    owner: PlayerExpr::Actor {},
                },
                filter: Box::new(FilterExpr::Any {}),
            };
            let mut trigger = Trigger::site("battlefield_hold", vec![score()]);
            trigger.event.condition = Some(compare(Comparison::Equal {}, count(runes), 0));
            trigger
        }
        "riftbound:power-nexus" => {
            let mut trigger = Trigger::site("battlefield_hold", vec![score()]);
            trigger.cost = Some(cost(Cost::AnyResource {
                payer: None,
                resources: POWER_RESOURCES.into_iter().map(str::to_owned).collect(),
                amount: integer(4),
            }));
            trigger
        }
        "riftbound:seat-of-power" => {
            let sites = EntitySetExpr::Matching {
                filter: Box::new(all(vec![zone_kind("battlefields"), controlled(), other()])),
            };
            Trigger::site(
                "battlefield_conquer",
                vec![branch(
                    compare(Comparison::Greater {}, count(sites.clone()), 0),
                    draw(count(sites)),
                )],
            )
        }
        "riftbound:monastery-of-hirana" => {
            let mut trigger = Trigger::site("battlefield_conquer", vec![draw(integer(1))]);
            trigger.cost = Some(cost(Cost::Object {
                action: ObjectCostAction::RemoveCounter {
                    counter: "buff".into(),
                    amount: integer(1),
                },
                candidates: all(vec![
                    kind("unit"),
                    board(),
                    controlled(),
                    buff_count(Comparison::Greater {}),
                ]),
                count: [1, 1],
                bind: None,
            }));
            trigger
        }
        "riftbound:enthusiastic-promoter" => {
            let members = EntitySetExpr::ZoneMembers {
                zone: source_zone(),
                filter: Box::new(all(vec![kind("unit"), buff_count(Comparison::Equal {})])),
            };
            Trigger::unit(
                "hold",
                vec![branch(
                    live_source(),
                    emit(Intent::AddCounters {
                        targets: members,
                        counter: "buff".into(),
                        amount: integer(1),
                    }),
                )],
            )
        }
        "riftbound:shen-leader-of-the-kinkou-order" => {
            let allies = EntitySetExpr::ZoneMembers {
                zone: source_zone(),
                filter: Box::new(all(vec![kind("unit"), controlled(), other()])),
            };
            let mut trigger = Trigger::unit("hold", vec![score()]);
            trigger.event.condition = Some(compare(Comparison::Equal {}, count(allies), 1));
            trigger
        }
        "riftbound:unsung-hero" => {
            let mut trigger = Trigger::unit("unit_dies", vec![draw(integer(2))]);
            trigger.capture = TriggerCapture::SourceLastKnown;
            trigger.keyword = Some("Deathknell");
            trigger.event.condition = Some(compare(
                Comparison::GreaterOrEqual {},
                IntExpr::DerivedStat {
                    entity: EntityExpr::SelfEntity {},
                    stat: "might".into(),
                },
                5,
            ));
            trigger
        }
        "riftbound:kinkou-initiate" => {
            let allies = EntitySetExpr::Matching {
                filter: Box::new(all(vec![kind("unit"), board(), controlled(), other()])),
            };
            Trigger::entry(
                "completed_play_before_observers",
                vec![branch(
                    compare(
                        Comparison::GreaterOrEqual {},
                        IntExpr::SumStat {
                            entities: Box::new(allies),
                            stat: "might".into(),
                        },
                        5,
                    ),
                    draw(integer(1)),
                )],
            )
        }
        "riftbound:herald-of-the-emperor" => {
            let mut trigger = Trigger::entry(
                "completed_play",
                vec![Instruction::ForEach {
                    entities: EntitySetExpr::Target {
                        bind: TARGET.into(),
                    },
                    bind: "unit".into(),
                    body: vec![emit(Intent::AddModifier {
                        target: EntityExpr::Register {
                            name: "unit".into(),
                        },
                        layer: "set_might".into(),
                        modifier: Box::new(Modifier::Stat {
                            stat: "might".into(),
                            operation: StatOperation::Set {},
                            amount: integer(5),
                        }),
                        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                    })],
                }],
            );
            trigger.targets = vec![TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter: all(vec![kind("unit"), board(), controlled()]),
                group_constraint: None,
            }];
            trigger
        }
        _ => unreachable!("verified score or entry slot"),
    };
    Ok(Some(effect.lower()))
}

struct Trigger {
    active_zones: Vec<String>,
    event: EventFilter,
    capture: TriggerCapture,
    keyword: Option<&'static str>,
    cost: Option<CostBundle>,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
}

impl Trigger {
    fn site(event: &str, body: Vec<Instruction>) -> Self {
        let mut trigger = Self::new(event, vec!["battlefields".into()], body);
        trigger.event.player = Some(PlayerExpr::Actor {});
        trigger
    }

    fn unit(event: &str, body: Vec<Instruction>) -> Self {
        Self::new(event, vec!["base".into(), "battlefield".into()], body)
    }

    fn entry(event: &str, body: Vec<Instruction>) -> Self {
        let mut trigger = Self::unit(event, body);
        trigger.event.player = Some(PlayerExpr::Actor {});
        trigger.event.completed_play = Some(CompletedPlayFilter {
            card_type: Some("unit".into()),
            card_only: true,
            ..CompletedPlayFilter::default()
        });
        trigger
    }

    fn new(event: &str, active_zones: Vec<String>, body: Vec<Instruction>) -> Self {
        Self {
            active_zones,
            event: EventFilter {
                event: event.into(),
                player: None,
                subject: Some(source()),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: None,
            },
            capture: TriggerCapture::Current,
            keyword: None,
            cost: None,
            targets: vec![],
            body,
        }
    }

    fn lower(self) -> Effect {
        let optional = self.cost.is_some();
        Effect::Triggered {
            id: format!("rules-{}", self.event.event),
            active_zones: self.active_zones,
            event: Box::new(self.event),
            capture: self.capture,
            keyword: self.keyword.map(str::to_owned),
            optional,
            chooser: optional.then_some(PlayerExpr::Actor {}),
            player_target: None,
            zone_target: None,
            finalization_cost: self.cost,
            targets: self.targets,
            condition: None,
            usage_limit: None,
            body: self.body,
        }
    }
}

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn other() -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(source()),
    }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn controlled() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone_kind("base"), zone_kind("battlefield")],
    }
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn source_zone() -> ZoneExpr {
    ZoneExpr::EntityZone {
        entity: EntityExpr::SelfEntity {},
    }
}

fn live_source() -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(all(vec![kind("unit"), board()])),
    }
}

fn buff_count(comparison: Comparison) -> FilterExpr {
    FilterExpr::Compare {
        comparison,
        left: IntExpr::Counter {
            entity: EntityExpr::CurrentTarget {},
            counter: "buff".into(),
        },
        right: integer(0),
    }
}

fn cost(payment: Cost) -> CostBundle {
    CostBundle {
        stages: vec![CostStage {
            payments: vec![payment],
        }],
    }
}

fn count(entities: EntitySetExpr) -> IntExpr {
    IntExpr::Count { entities }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn compare(comparison: Comparison, left: IntExpr, right: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right: integer(right),
    }
}

fn score() -> Instruction {
    emit(Intent::AwardPoints {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn draw(count: IntExpr) -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count,
    })
}

fn branch(condition: BoolExpr, then: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then: vec![then],
        otherwise: vec![],
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
