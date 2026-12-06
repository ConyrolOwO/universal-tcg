//! Frozen V136 paid entries, object payments, and orientation abilities.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter,
        GrantDuration, Modifier, ObjectCostAction, PlayGrant, PlaySpec, RepeatCost, Restriction,
        StatOperation, TargetSpec, TimingOverride, TriggerCapture, UsageLimit, UsageReset,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{
    LegacySlot, Unsupported,
    hidden::POWER_RESOURCES,
    instructions::{lower_body, lower_body_with_targets},
    spells::install_hand_resolution,
};

const MECHANISM: &str = "ability.reviewed_checked_costs";
const TARGET: &str = "target";
const ENTRY_COST: &str = "printed-entry-cost";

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
        card: "riftbound:blast-corps-cadet",
        revision: "9468bf5e2facb3c8b3fbbaa32f20f1451e6ce81713e008ed630915ceb5f3e86b",
        source: "6f9aa83b755739d47f5fee8a19826c331f0b06157aa7a4e5396093dde49d36f0",
        program: "738df104a4ea1875be8986acdeeff5b64ddb21c348b80ce3df829b5c44c66671",
        metadata: "d4203dd0fab9894521318441d034d09e30c8859a607084092efc6aa608eaf08d",
        gameplay: "a41a67992974e9fb95d1601e082b4870a6a3dbe1d43ec0396692fdd7c5bfba6b",
    },
    Pin {
        card: "riftbound:cruel-patron",
        revision: "a928a2f999f4546a4af592691bfc8b84c482711b92b81c4dd3b1fb808c4f6969",
        source: "37b757f036016c67f3af48bedf4361506318269e2b2e0f5ac96f78715ebe0a92",
        program: "d0fffe79650c8321546170510915941ff42cd1da97e2e1d10a594e37e5a8f28e",
        metadata: "f89166593942800bd38b235e139ddc0b3c0c9e0c81f5426848f266c12af31b11",
        gameplay: "074cafd17e225e523c1bbbe80436a08129d5e30041ab8d0917594878b06928eb",
    },
    Pin {
        card: "riftbound:defender-of-tomorrow",
        revision: "cc19d41a578e7a975043054dca576304e89af9bc7499f6498267da486a16f809",
        source: "9029576f2f57e2ab22df5c02534c2cc5b57807e0419d60e6c28714609f857ad9",
        program: "36a8fb5b7349d5594a1a919a82cfc41bd7c48b60e77549df58421b9764b2326b",
        metadata: "61e3f67e1ea5ddc98dca22ebcb8e6c5a5c788688c8fdc95bdffa0dc14e908757",
        gameplay: "db556a177e13ca04ca01ed883138e8650e2e256cb4b7bc0832bd9db67e550859",
    },
    Pin {
        card: "riftbound:frostcoat-cub",
        revision: "e24f719002fd2b2bc92751bb6296dbeef10ea8827d20cdfe935f47e9a28540d8",
        source: "cf822c33d88d9cb02d934337a3d828aba0dae1010dc61ab600574dfd3d120fba",
        program: "e47f3182da32573964495d96975708ad60fabbf43b1d6feb82f7be4dda9a095b",
        metadata: "b5cdd2b2142a8297e5245afebd16a5c53b5bdc18c12856edfd627e8753ddabd8",
        gameplay: "66422c739b812df01b51932e5a3919cc20c070b63c05aa1d8d1aa89263ab4c5d",
    },
    Pin {
        card: "riftbound:life-from-stone",
        revision: "8e89155676e006aa14a62498ee269fdb393474439192a62c35aea18daa550bd0",
        source: "972814c3fc15a59131bf9ebb48d5b531b7a5ea77ca91f1d0a35ce8d2f732540a",
        program: "b517e1fdca633a612577b7d95bec4a273eb50d0865247a958e2e0848792cbb76",
        metadata: "4251b1d6392f20b8cedac5ec012ddbff3e0695f01074707a0b10d708c069290b",
        gameplay: "b9bd4d0507fb280fb645df0675d247da09cb5b1966a47e70f13a014204d2821c",
    },
    Pin {
        card: "riftbound:masa-crashing-thunder",
        revision: "2bbc239eba4ee6fbe643fb6ad9efe7dc0388613549cf2c44f21cbc0d71423a0d",
        source: "c7003d8aa19df57e9473e0f775068937123e45fcf1cc02d688638bfab3186ea6",
        program: "20930a93bea4b73f49b19baae690e563d6b9e19e88368601ea991f723abc6c46",
        metadata: "bdf03d6117a893e64074783f41e3a1d7afbe1183e57a5528f5fea6e322c38086",
        gameplay: "571d790b8021dd76d6feee1ad8dbffd7eb9226191b3269d68be2874864a12c39",
    },
    Pin {
        card: "riftbound:pitiless-stalker",
        revision: "fafead0953612e94acbb3b3338b56b1025de072a6271fcb151fe8425093cd146",
        source: "a04a7e67c0b092171039210a79c7d82e4a9a5327e4b1306d4479b9af09afb5cf",
        program: "0ae5a3faadb405008a5540ec5309f1ea3c58b8afc7d43fdeae6cbe05e73b43b8",
        metadata: "d6120bc6e54fe96130aa802ec0d011d9c8c0c8a5a3706ef235278883a6fac662",
        gameplay: "e8b2bdaa698c1f5bb12afa586118d0e44d970f071068828509c3f1b097f5750e",
    },
    Pin {
        card: "riftbound:resplendent-rostrum",
        revision: "6175fd5277f43fae69e030f1c0cd763222025592348c6509a0c1affccf8d8225",
        source: "9b9651507fc084ecd1cdc17bf769071ebd3493d93ae3e166632b9a8822c45343",
        program: "740e0ef3da8fd7ca572cdf6475535b9c9108d053e29f5ceef95167659b2e0307",
        metadata: "f6563395056bd673aeeb122e9b26c46185ef37c851214ae2950fcd82c2309a01",
        gameplay: "c9353fe40ce3a15b3cf4316443ef79dbbed1b1dc9cc76ebfd5e8f721761562c0",
    },
    Pin {
        card: "riftbound:riven-deserter",
        revision: "f2a478dea44f99ce1bd81c3c7d50d0b34a3c0d31fba219236ec96e1857557015",
        source: "4cd9eb0b5e44a7777ee81b8bcb30288299750a857e9f042712f747af4d9511ec",
        program: "32124c707c8945b334573077a6adaed8a3f0363013bc012a85d067012597d8fd",
        metadata: "bd3185f3a09e1562a43456cfc899d36597eee071b6b96fed33c2bc654aff69c1",
        gameplay: "8d17b5ad442f0c33151f55c0492b4cd379dab900a6762d7683c02b5fd29e6597",
    },
    Pin {
        card: "riftbound:sacrifice",
        revision: "364108ba14685b3a8ffdcee52f92e37d03fe3433c9cc951bbe309be73102ce3a",
        source: "e4e91897addbd85e69833624f388feaf89f532117736794eb9355c0e184308de",
        program: "b4faf19a3e227df7d2a140a26cfc06fd1a06e0ba3d7a4feedf3ac8251c4c3d68",
        metadata: "c3ec592f4de60d2c5c80ad466edaee525f5249bda616b0c22412dd210d8ce271",
        gameplay: "cc135b0ad953ea94b6533a9b8ecaed8474bfb9ab037f7084157944c58eeb9322",
    },
    Pin {
        card: "riftbound:sea-monkey",
        revision: "effacde82fec3e80eecc8d3e758c664c4ceae3a399ab92b38d450abeddc3bfe5",
        source: "5620a88cff65400837d5fa38ecf47826a5f4ca311ea9c3aa22ad92964bb1ad09",
        program: "11bac55e954991c9397f1dd00d8e182d04a530a8c44c46443ecbc4357d2469e4",
        metadata: "fd58fe5a1b234f4c532e13b6940501f37ba8f1451f52631b00711655cceb23c3",
        gameplay: "5e1d26c511556c5360e8209f740577e30bfc9ab06b42edee0a71e8b0a0d69509",
    },
];

fn verify(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static str>, Unsupported> {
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
            MECHANISM,
            "the frozen source, paid components, or effective gameplay changed",
        ));
    }
    Ok(Some(pin.card))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verify(slot, gameplay) {
        Ok(Some("riftbound:defender-of-tomorrow")) => &["Empowered"],
        Ok(Some("riftbound:masa-crashing-thunder" | "riftbound:pitiless-stalker")) => &["Stun"],
        Ok(Some("riftbound:sacrifice")) => &["Mighty"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verify(slot, gameplay)? else {
        return Ok(false);
    };
    match profile {
        "riftbound:blast-corps-cadet"
        | "riftbound:frostcoat-cub"
        | "riftbound:masa-crashing-thunder"
        | "riftbound:sea-monkey" => {
            let (price, targets, body) = match profile {
                "riftbound:blast-corps-cadet" => (
                    vec![resource("energy", 1), resource("power_fury", 1)],
                    vec![target(all(vec![kind("unit"), zone("battlefield")]), 1)],
                    vec![emit(Intent::DealGroupDamage {
                        targets: selected(),
                        amount: integer(2),
                        source: Some(source()),
                    })],
                ),
                "riftbound:frostcoat-cub" => {
                    let targets = vec![target(board_object("unit"), 1)];
                    let body = lower_body_with_targets(tape(slot, 0)?, &targets)?;
                    (vec![resource("power_mind", 1)], targets, body)
                }
                "riftbound:masa-crashing-thunder" => (
                    vec![resource("power_order", 1)],
                    vec![target(
                        all(vec![kind("unit"), zone("battlefield"), enemy()]),
                        1,
                    )],
                    vec![stun()],
                ),
                "riftbound:sea-monkey" => (
                    vec![resource("energy", 1)],
                    Vec::new(),
                    vec![emit(Intent::AddCounters {
                        targets: matching(all(vec![self_filter(), board_object("unit")])),
                        counter: "buff".into(),
                        amount: integer(1),
                    })],
                ),
                _ => unreachable!("verified entry price"),
            };
            install_play(
                card,
                PlaySpec {
                    repeat_costs: vec![RepeatCost {
                        id: ENTRY_COST.into(),
                        cost: cost(price),
                        max_repetitions: 1,
                        condition: None,
                        extra_mode_selections: 0,
                        extra_resolutions: 0,
                    }],
                    ..ordinary_unit()
                },
            )?;
            card.effects.push(paid_entry(targets, body));
        }
        "riftbound:cruel-patron" => {
            install_play(
                card,
                PlaySpec {
                    additional_cost: Some(cost(vec![object_cost(
                        ObjectCostAction::Destroy {},
                        all(vec![board_object("unit"), controlled()]),
                    )])),
                    ..ordinary_unit()
                },
            )?;
        }
        "riftbound:life-from-stone" | "riftbound:sacrifice" => {
            let mut candidates = vec![board_object("unit"), controlled()];
            let operation = if profile == "riftbound:sacrifice" {
                candidates.push(FilterExpr::Compare {
                    comparison: Comparison::GreaterOrEqual {},
                    left: IntExpr::DerivedStat {
                        entity: EntityExpr::CurrentTarget {},
                        stat: "might".into(),
                    },
                    right: integer(5),
                });
                ObjectCostAction::Destroy {}
            } else {
                candidates.push(orientation(Orientation::Ready));
                ObjectCostAction::Exhaust {}
            };
            install_hand_resolution(
                card,
                &slot.slot,
                TimingOverride::Inherit {},
                PlaySpec {
                    additional_cost: Some(cost(vec![object_cost(operation, all(candidates))])),
                    ..PlaySpec::default()
                },
                lower_body(&slot.instructions)?,
            )?;
        }
        "riftbound:defender-of-tomorrow" => card.effects.extend(defender()),
        "riftbound:pitiless-stalker" => card.effects.push(
            Activation::new("rules-stun", "unit", vec![exhaust_source()]).effect(
                vec![target(all(vec![board_object("unit"), enemy()]), 1)],
                vec![stun()],
            ),
        ),
        "riftbound:resplendent-rostrum" => {
            card.effects.push(
                Activation::new("rules-draw-channel", "gear", vec![exhaust_source()])
                    .effect(Vec::new(), lower_body(tape(slot, 0)?)?),
            );
            let targets = vec![target(all(vec![board_object("unit"), controlled()]), 1)];
            let body = lower_body_with_targets(tape(slot, 1)?, &targets)?;
            card.effects.push(exhaustion_observer(
                "rules-self-exhausted",
                all(vec![self_filter(), board_object("gear")]),
                targets,
                body,
            ));
        }
        "riftbound:riven-deserter" => {
            card.effects.push(exhaustion_observer(
                "rules-ally-exhausted",
                all(vec![board_object("unit"), controlled(), not(self_filter())]),
                Vec::new(),
                vec![Instruction::Branch {
                    condition: Box::new(BoolExpr::Matches {
                        entity: source(),
                        filter: Box::new(board_object("unit")),
                    }),
                    then: vec![emit(Intent::AddModifier {
                        target: source(),
                        layer: "add_might".into(),
                        modifier: Box::new(Modifier::Stat {
                            stat: "might".into(),
                            operation: StatOperation::Add {},
                            amount: integer(1),
                        }),
                        duration: turn_end(),
                    })],
                    otherwise: Vec::new(),
                }],
            ));
            let payment = object_cost(
                ObjectCostAction::Exhaust {},
                all(vec![
                    board_object("unit"),
                    controlled(),
                    orientation(Orientation::Ready),
                ]),
            );
            let targets = vec![target(board_object("unit"), 1)];
            let body = lower_body_with_targets(tape(slot, 1)?, &targets)?;
            card.effects.push(
                Activation {
                    usage_limit: Some(UsageLimit::PerIncarnation {
                        count: 1,
                        reset: UsageReset::PerTurn {},
                    }),
                    ..Activation::new("rules-ready", "unit", vec![payment])
                }
                .effect(targets, body),
            );
        }
        _ => unreachable!("verified cost cohort"),
    }
    Ok(true)
}

fn install_play(card: &mut CardBehaviorIR, play: PlaySpec) -> Result<(), Unsupported> {
    if card.play.is_some() {
        return Err(Unsupported::new(
            MECHANISM,
            "a preceding slot already declared play",
        ));
    }
    card.play = Some(play);
    Ok(())
}

fn ordinary_unit() -> PlaySpec {
    PlaySpec {
        default: Some(play_grant("hand")),
        ..PlaySpec::default()
    }
}

fn play_grant(zone: &str) -> PlayGrant {
    PlayGrant {
        id: None,
        origin_zones: vec![zone.into()],
        target_filter: None,
        timing: TimingOverride::Inherit {},
        cost_override: CostOverride::Base {},
        condition: Some(BoolExpr::ZoneEquals {
            left: ZoneExpr::EntityZone { entity: source() },
            right: actor_zone(zone),
        }),
        exit_replacement: None,
        duration: GrantDuration::Static {},
    }
}

fn paid_entry(targets: Vec<TargetSpec>, body: Vec<Instruction>) -> Effect {
    observer(
        "rules-paid-entry",
        EventFilter {
            player: Some(PlayerExpr::Actor {}),
            subject: Some(self_filter()),
            completed_play: Some(CompletedPlayFilter {
                card_type: Some("unit".into()),
                card_only: true,
                paid_components: vec![ENTRY_COST.into()],
                ..CompletedPlayFilter::default()
            }),
            ..event("completed_play_before_observers")
        },
        targets,
        body,
    )
}

fn exhaustion_observer(
    id: &str,
    subject: FilterExpr,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    observer(
        id,
        EventFilter {
            subject: Some(all(vec![subject, orientation(Orientation::Exhausted)])),
            ..event("orientation_changed")
        },
        targets,
        body,
    )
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

fn observer(
    id: &str,
    event: EventFilter,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: board_zones(),
        event: Box::new(event),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn defender() -> [Effect; 3] {
    let ready = |count| {
        let requirements = if count == 2 {
            Some(empowered(true))
        } else {
            None
        };
        let id = if count == 2 {
            "rules-ready-two-gear"
        } else {
            "rules-ready-gear"
        };
        Activation {
            condition: requirements,
            ..Activation::new(id, "legend", vec![resource("energy", 1), exhaust_source()])
        }
        .effect(
            vec![target(board_object("gear"), count)],
            vec![emit(Intent::SetGroupOrientation {
                targets: selected(),
                orientation: Orientation::Ready,
            })],
        )
    };
    [
        Activation {
            condition: Some(empowered(false)),
            ..Activation::new(
                "rules-empower",
                "legend",
                vec![
                    resource("energy", 2),
                    Cost::AnyResource {
                        payer: None,
                        resources: POWER_RESOURCES.into_iter().map(str::to_owned).collect(),
                        amount: integer(2),
                    },
                ],
            )
        }
        .effect(
            Vec::new(),
            vec![emit(Intent::AddCounters {
                targets: matching(all(vec![self_filter(), kind("legend"), zone("legend")])),
                counter: "empowered".into(),
                amount: integer(1),
            })],
        ),
        ready(1),
        ready(2),
    ]
}

struct Activation {
    id: &'static str,
    kind: &'static str,
    payments: Vec<Cost>,
    condition: Option<BoolExpr>,
    usage_limit: Option<UsageLimit>,
}

impl Activation {
    fn new(id: &'static str, kind: &'static str, payments: Vec<Cost>) -> Self {
        Self {
            id,
            kind,
            payments,
            condition: None,
            usage_limit: None,
        }
    }

    fn effect(self, targets: Vec<TargetSpec>, body: Vec<Instruction>) -> Effect {
        let (active_zones, location) = if self.kind == "legend" {
            (vec!["legend".into()], zone("legend"))
        } else {
            (
                board_zones(),
                FilterExpr::AnyOf {
                    filters: vec![
                        FilterExpr::InZone {
                            zone: actor_zone("base"),
                        },
                        zone("battlefield"),
                    ],
                },
            )
        };
        let source_eligible = BoolExpr::Matches {
            entity: source(),
            filter: Box::new(all(vec![kind(self.kind), location, controlled()])),
        };
        Effect::Activated {
            id: self.id.into(),
            active_zones,
            timing: TimingOverride::Named {
                timing: "own_main_priority".into(),
            },
            allow_consumed_source: false,
            objects_before_targets: false,
            cost: cost(self.payments),
            targets,
            condition: Some(BoolExpr::All {
                conditions: std::iter::once(source_eligible)
                    .chain(self.condition)
                    .collect(),
            }),
            usage_limit: self.usage_limit,
            body,
        }
    }
}

fn stun() -> Instruction {
    emit(Intent::AddGroupModifier {
        targets: selected(),
        layer: "restrictions".into(),
        modifier: Box::new(Modifier::Restrict {
            restriction: Restriction::Action {
                action: "assign_combat_damage".into(),
                by: None,
                condition: None,
            },
        }),
        duration: turn_end(),
    })
}

fn empowered(present: bool) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::Equal {},
        left: IntExpr::Counter {
            entity: source(),
            counter: "empowered".into(),
        },
        right: integer(i32::from(present)),
    }
}

fn tape(slot: &LegacySlot, index: usize) -> Result<&[Value], Unsupported> {
    slot.instructions[index]["args"]["then"]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| Unsupported::new(MECHANISM, "the verified ability body is missing"))
}

fn cost(payments: Vec<Cost>) -> CostBundle {
    CostBundle {
        stages: vec![CostStage { payments }],
    }
}

fn resource(resource: &str, value: i32) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: integer(value),
    }
}

fn exhaust_source() -> Cost {
    object_cost(
        ObjectCostAction::Exhaust {},
        all(vec![self_filter(), orientation(Orientation::Ready)]),
    )
}

fn object_cost(action: ObjectCostAction, candidates: FilterExpr) -> Cost {
    Cost::Object {
        action,
        candidates,
        count: [1, 1],
        bind: None,
    }
}

fn target(item_filter: FilterExpr, count: u16) -> TargetSpec {
    TargetSpec {
        bind: TARGET.into(),
        count: [count, count],
        item_filter,
        group_constraint: None,
    }
}

fn selected() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn matching(filter: FilterExpr) -> EntitySetExpr {
    EntitySetExpr::Matching {
        filter: Box::new(filter),
    }
}

fn source() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn self_filter() -> FilterExpr {
    FilterExpr::Entity { entity: source() }
}

fn controlled() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn enemy() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Opponent {
            player: Box::new(PlayerExpr::Actor {}),
        },
    }
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn not(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(filter),
    }
}

fn kind(card_type: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: card_type.into(),
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

fn orientation(orientation: Orientation) -> FilterExpr {
    FilterExpr::Orientation { orientation }
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board_object(card_type: &str) -> FilterExpr {
    all(vec![
        kind(card_type),
        FilterExpr::AnyOf {
            filters: vec![zone("base"), zone("battlefield")],
        },
    ])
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

fn turn_end() -> Box<GrantDuration> {
    Box::new(GrantDuration::UntilEndOfTurn {})
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}
