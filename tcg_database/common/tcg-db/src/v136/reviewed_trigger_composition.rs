//! Signed V136 movement and paid triggers, plus two compound spell bodies.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostStage, Effect, EventFilter, ObjectCostAction, PlaySpec, Subroutine,
        SubroutineParameter, TargetSpec, TimingOverride, TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, MoveReason, Operand, RegisterType, TriggerDuration},
};

use super::{
    LegacySlot, Unsupported, instructions::lower_body_with_targets, spells::install_hand_resolution,
};

const MECHANISM: &str = "ability.reviewed_trigger_composition";
const TARGET: &str = "target";
const MEMBER: &str = "move_subject";
const WATCHED: &str = "watched_unit";
const WIN_BODY: &str = "gain-xp-on-original-win";
const DESTINATION: &str = "event_destination";
const BOARD: [&str; 2] = ["base", "battlefield"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Profile {
    Blitz,
    Faefolk,
    Jarvan,
    Marauder,
    Poro,
    Ferryman,
    Archer,
    Grim,
    Rocket,
    Porter,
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
        card: "riftbound:blitzcrank-impassive",
        profile: Profile::Blitz,
        revision: "c7c782dd19997c1e594b0bf1d91993bdf51718e2926a7c536b704571f2e1cc6c",
        source: "72883886cf6f598f20168b676f98bf6fc0d63f543ae04c82894ce2adf8a50973",
        program: "050714389fd31d2d1575001392b56d2dec207bcdaf235aa176ae1aea9a785458",
        metadata: "43c813429470e228d06a0fcb4e900b9f6efee65b1694ed4898428044647aa476",
        gameplay: "895da17efe080952428255aceccac2a077c369c8db5107735271c5c310300d39",
    },
    Pin {
        card: "riftbound:irresistible-faefolk",
        profile: Profile::Faefolk,
        revision: "9aa40ba2f02b6aa8e61d47dc43a3a8f5317174bb6d53d60b85cb26f186bcd9db",
        source: "2f7d6c8de869c9c2e6f7acde98c2db5e6fde973cf92ff7f4ec267433b2d91eb7",
        program: "9d493c84f744beb5a815b0711d628757b83642c2c3e40adc9f2b7c23e3e8b083",
        metadata: "7a508527a806b81327b610a2472d65be327c355089b5df8fe6fbe706ea9b9002",
        gameplay: "d814eca72a6d226f17efdbc4f86a328796f30972a07b33148abc152b01af9bad",
    },
    Pin {
        card: "riftbound:jarvan-iv-royal-heir",
        profile: Profile::Jarvan,
        revision: "85966d61980294224f820a11e60e12c65339d947a430f7d496d738cd9246e94a",
        source: "8275920042a1962f6e9702c01349f1ce08be64543233b2d0ad1498a6706c0b8c",
        program: "f72c20587ea1c65d772af2d574f6a1abff086c8abb6a88e3068dac4ce76c6f11",
        metadata: "991ad24cc8d717b2260008b4520363ecb6a7cace39db69e84ff269ed30d44654",
        gameplay: "e28d578f7435f206d20ec8fbe8e069e8165bd2ce546162659054656891b79510",
    },
    Pin {
        card: "riftbound:maddened-marauder",
        profile: Profile::Marauder,
        revision: "3f95d65ce3d170f05126244efb41c5f851cde5a2cab893eabce2ab534839635a",
        source: "471f5a41230f465e022cb915aa2cd0efdd9c1ac51853f4023af906f309f46338",
        program: "acf9955da98950eea0755a73479727f5aa9e785b39efaa3d2fc88a3576e1dd08",
        metadata: "8cb23f6d7399f3543b92faba689a617486e8e7f695cf35281b879b46519d9639",
        gameplay: "4b98ba2a9054ed65abf1a8615a95c0f4333918d1226107930a7219eb0e0e2906",
    },
    Pin {
        card: "riftbound:sinister-poro",
        profile: Profile::Poro,
        revision: "4ba1b0c7a417fb5d411fad1718c3bee361c2667cdfef1791c1f0900c0f1971d3",
        source: "9bc2223d1f13d6a9d20aa7a7af640cbd17b876baaf42edfd9f9c7a61a5edf6e5",
        program: "56a8082daae50ae21c89b36e92123800fae4cc1e19531d8be6affbbebe2451db",
        metadata: "03d471b8f972560bfb9e25abe0bfadf9a268ba8101562a41a5dd5c7bcb019292",
        gameplay: "2d26bda45e560d4161d0018756ca17a59da28450f45ca72e9cb559eb75a100d2",
    },
    Pin {
        card: "riftbound:stoic-ferryman",
        profile: Profile::Ferryman,
        revision: "d78974496c75ef26009f0f35041e4e33886e4cefc4c67d27c31d230a186f7b9c",
        source: "bc9d738f481a6a13bd1340acfe215e67b3191c1a0b6118878e3ae380bd114cfe",
        program: "b5817fda89012eb6b1cc62da9c26ca55304376b64854dfd63962523d8326fb9c",
        metadata: "48cb37c4008754c35878b6ffad72c4d84106863109da1578a03a45734f687ab4",
        gameplay: "5befa8e9b7b2fd930fb307edefedb9d8b4a3ed86440227b4f390452992d3b0be",
    },
    Pin {
        card: "riftbound:icevale-archer",
        profile: Profile::Archer,
        revision: "c8856140da923825b180f3f34c0a16ea747c7d6b9ee2377c9f747b8ea743e064",
        source: "f76c27f3456577ac22cc7baf0b59073f5f7e977d3c906bd1c212bd789ef1d25e",
        program: "8efec3adba39c5422e54c89bd04257e48918aff7b5d63dd8ebb5839ae1deb43b",
        metadata: "20065cf2ccedd0fce32ad7ece44f6875c914bc18e841341e04094caff408d0f1",
        gameplay: "13bfd2ccd568e0bdfef849960edfcbb13c7d3b1e240761fcc9627f2d2245c7ee",
    },
    Pin {
        card: "riftbound:grim-resolve",
        profile: Profile::Grim,
        revision: "2ed341893d449ca8881893a64c0802533b0aa1a070fa6e4ef1ab8002f2660f48",
        source: "76ac56f536a8db1d19d07bb7a90fcf833fb860a2f48f7161cf35d49b14ff2536",
        program: "eed06bdd40f882b6ab9d2f6bec45e65d38b000c455749de568a5adb253d8596d",
        metadata: "f6c4a9512420fb0989bb7211b1acf2f28c350d33d4da8cf59c0e8c8ed71bc6a0",
        gameplay: "4abb8d81d17ebc0b244cb0c39a99b093b57100ffbe7c0648131cb18850caf409",
    },
    Pin {
        card: "riftbound:super-mega-death-rocket",
        profile: Profile::Rocket,
        revision: "8822eaef458ea6db2bd8b5f015f8dd7af88c9a44d822199f6f9681cc23e8d9be",
        source: "e5f8e6830a102309cb3a3a8003dc5c58f385fa1c2fa986647ed59d6930bb09e8",
        program: "931a1e8f3f0d3bc51579080be3dc32840cc2fb4b6625962df0ef4c2ec93cca88",
        metadata: "93a30e37de27c81f679758fd3551b3cbe5f084a43aad604e5312a77dc019c969",
        gameplay: "a1edc6e7540d16f0942216238bbfda9856816d1b9bb2cb0c6f685247432fedb6",
    },
    Pin {
        card: "riftbound:fae-porter",
        profile: Profile::Porter,
        revision: "800101a70b175574bda6b761db97117fc0f532055c3ace5e5b237465dc1e445f",
        source: "073aaf27df20dafd16e34f3c0601db596bee87dbc902bed17f167def6c79c150",
        program: "7163401dd63d11f356805dc2722717fac962798b0bfda09a18bcd61150ce87c1",
        metadata: "dd7527e47d0646da21758c8fa1b4931cc497b6381d14d5c4943484cd064b9800",
        gameplay: "3cd0934b537bb591d1f50a78a587b1554a7656eea8295962d55d3c1467815a4f",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Profile>, Unsupported> {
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
            "the frozen source, complete trigger registration, or effective gameplay changed",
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

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    match profile {
        Profile::Grim => lower_grim(slot, card)?,
        Profile::Rocket => lower_rocket(slot, card)?,
        Profile::Archer => {
            let targets = single_target(same_location_as_source());
            let effect = &slot.instructions[0]["args"]["then"];
            let tape = effect
                .as_array()
                .ok_or_else(|| Unsupported::new(MECHANISM, "the paid attack body is missing"))?;
            let body = lower_body_with_targets(tape, &targets)?;
            card.effects.push(trigger(
                "rules-attack",
                &BOARD,
                self_event("attack"),
                TriggerCapture::Current,
                true,
                Some(pay_resource("energy")),
                targets,
                body,
            ));
        }
        _ => {
            card.effects.push(lower_movement(profile));
            if profile == Profile::Blitz {
                card.effects.push(trigger(
                    "rules-hold",
                    &BOARD,
                    self_event("hold"),
                    TriggerCapture::Current,
                    false,
                    None,
                    Vec::new(),
                    vec![branch(
                        self_is_on_board(),
                        vec![emit(Intent::ReturnToOwner {
                            cards: entities(EntityExpr::SelfEntity {}),
                            zone: "hand".into(),
                        })],
                    )],
                ));
            }
        }
    }
    Ok(true)
}

fn lower_movement(profile: Profile) -> Effect {
    let actor = PlayerExpr::Actor {};
    let source = EntityExpr::SelfEntity {};
    let route = match profile {
        Profile::Blitz => Destination::SourceLocation,
        Profile::Jarvan => Destination::SourceBattlefield,
        Profile::Faefolk | Profile::Porter => Destination::CapturedBattlefield,
        Profile::Ferryman | Profile::Poro | Profile::Marauder => Destination::ControllerBase,
        _ => unreachable!("only movement profiles use these routes"),
    };
    let event_name = match profile {
        Profile::Blitz | Profile::Ferryman | Profile::Marauder => "play_card",
        Profile::Jarvan | Profile::Poro => "attack",
        Profile::Faefolk | Profile::Porter => "move",
        _ => unreachable!("only movement profiles use these routes"),
    };
    let zones: &[_] = match profile {
        // V136 checks the completed placement when capturing the Play trigger.
        Profile::Blitz | Profile::Ferryman | Profile::Faefolk | Profile::Porter => &["battlefield"],
        _ => &BOARD,
    };
    let mut event = self_event(event_name);
    let capture = if matches!(route, Destination::CapturedBattlefield) {
        // The source is still at the committed move destination when this
        // trigger is collected. Store that battlefield across later responses.
        event.subject = Some(all(vec![source_subject(), zone_kind("battlefield")]));
        TriggerCapture::EventDestination
    } else {
        TriggerCapture::Current
    };
    let base_filter = match profile {
        Profile::Ferryman => all(vec![
            same_location_as_source(),
            not(FilterExpr::Entity { entity: source }),
            controlled_by(actor),
        ]),
        Profile::Poro => all(vec![same_location_as_source(), not(controlled_by(actor))]),
        Profile::Blitz | Profile::Faefolk => all(vec![board_unit(), not(controlled_by(actor))]),
        Profile::Jarvan | Profile::Porter => all(vec![board_unit(), controlled_by(actor)]),
        Profile::Marauder => all(vec![kind("unit"), zone_kind("battlefield")]),
        _ => unreachable!("only movement profiles have these target filters"),
    };
    let target = EntityExpr::CurrentTarget {};
    let target_filter = if profile == Profile::Marauder {
        // V136 uses the ordinary instructed-move selector for this on-play
        // effect. Its battlefield target cannot already occupy a Base.
        base_filter
    } else {
        all(vec![
            base_filter,
            FilterExpr::AtDeclaration {
                filter: Box::new(route.declaration_filter(target)),
            },
        ])
    };
    let cost = match profile {
        Profile::Poro => Some(pay_resource("energy")),
        Profile::Porter => Some(pay_resource("power_chaos")),
        _ => None,
    };
    let body = vec![Instruction::ForEach {
        entities: declared_targets(),
        bind: MEMBER.into(),
        body: vec![move_if_legal(
            route,
            EntityExpr::Register {
                name: MEMBER.into(),
            },
        )],
    }];
    let id = match event_name {
        "play_card" => "rules-play",
        "attack" => "rules-attack",
        _ => "rules-move",
    };
    trigger(
        id,
        zones,
        event,
        capture,
        profile != Profile::Marauder,
        cost,
        single_target(target_filter),
        body,
    )
}

#[derive(Clone, Copy)]
enum Destination {
    SourceLocation,
    SourceBattlefield,
    CapturedBattlefield,
    ControllerBase,
}

impl Destination {
    fn zone(self, target: EntityExpr) -> ZoneExpr {
        match self {
            Self::SourceLocation | Self::SourceBattlefield => {
                entity_zone(EntityExpr::SelfEntity {})
            }
            Self::CapturedBattlefield => ZoneExpr::Input {
                name: DESTINATION.into(),
            },
            Self::ControllerBase => controller_base(target),
        }
    }

    fn declaration_filter(self, target: EntityExpr) -> FilterExpr {
        let different_zone = not(in_zone(self.zone(target)));
        let source_filter = match self {
            Self::SourceLocation => Some(FilterExpr::AnyOf {
                filters: vec![
                    zone_kind("battlefield"),
                    in_zone(controller_base(EntityExpr::RootCandidate {})),
                ],
            }),
            Self::SourceBattlefield => Some(zone_kind("battlefield")),
            Self::CapturedBattlefield | Self::ControllerBase => None,
        };
        match source_filter {
            Some(filter) => all(vec![
                where_source(all(vec![kind("unit"), filter])),
                different_zone,
            ]),
            None => different_zone,
        }
    }

    fn source_guard(self) -> Option<BoolExpr> {
        match self {
            Self::SourceLocation | Self::SourceBattlefield => Some(self_is_on_board()),
            Self::CapturedBattlefield | Self::ControllerBase => None,
        }
    }

    fn zone_guard(self, target: EntityExpr) -> Option<BoolExpr> {
        let zone = self.zone(target.clone());
        let battlefield = BoolExpr::ZoneHasKind {
            zone: zone.clone(),
            zone_kind: "battlefield".into(),
        };
        match self {
            Self::SourceLocation => Some(BoolExpr::Any {
                conditions: vec![
                    battlefield,
                    BoolExpr::ZoneEquals {
                        left: zone,
                        right: controller_base(target),
                    },
                ],
            }),
            Self::SourceBattlefield | Self::CapturedBattlefield => Some(battlefield),
            Self::ControllerBase => None,
        }
    }
}

fn move_if_legal(route: Destination, member: EntityExpr) -> Instruction {
    let zone = route.zone(member.clone());
    let condition = BoolExpr::All {
        conditions: route
            .source_guard()
            .into_iter()
            .chain(route.zone_guard(member.clone()))
            .chain([BoolExpr::Not {
                value: Box::new(BoolExpr::ZoneEquals {
                    left: entity_zone(member.clone()),
                    right: zone.clone(),
                }),
            }])
            .collect(),
    };
    branch(
        condition,
        vec![emit(Intent::Move {
            cards: entities(member),
            to: zone,
            position: None,
            reason: Some(MoveReason::Relocate),
            preserve_orientation: true,
        })],
    )
}

fn lower_grim(slot: &LegacySlot, card: &mut CardBehaviorIR) -> Result<(), Unsupported> {
    let targets = single_target(all(vec![board_unit(), controlled_by(PlayerExpr::Actor {})]));
    let mut body = lower_body_with_targets(&slot.instructions[1..2], &targets)?;
    let watched = EntityExpr::Register {
        name: WATCHED.into(),
    };
    body.push(Instruction::ForEach {
        entities: declared_targets(),
        bind: WATCHED.into(),
        body: vec![Instruction::RegisterDelayedTrigger {
            event: Box::new(EventFilter {
                subject: Some(FilterExpr::Entity {
                    entity: watched.clone(),
                }),
                ..event("combat_member_win")
            }),
            duration: TriggerDuration::UntilEvent {
                event: Box::new(event("turn_ended")),
            },
            body_ref: WIN_BODY.into(),
            capture_regs: vec![Operand::Entity { value: watched }],
            capture_event_subject: false,
        }],
    });
    install_hand_resolution(
        card,
        "rules",
        TimingOverride::Named {
            timing: "action".into(),
        },
        PlaySpec {
            targets,
            ..PlaySpec::default()
        },
        body,
    )?;
    // Capture every qualifying win this turn for the originally watched live
    // unit. The resolving XP uses the original caster even if control changes.
    card.subroutines.push(Subroutine {
        id: WIN_BODY.into(),
        parameters: vec![SubroutineParameter {
            name: WATCHED.into(),
            register_type: RegisterType::Entity,
        }],
        return_type: None,
        body: vec![emit(Intent::AddResource {
            player: PlayerExpr::Actor {},
            resource: "experience".into(),
            count: IntExpr::Constant { value: 2 },
        })],
    });
    Ok(())
}

fn lower_rocket(slot: &LegacySlot, card: &mut CardBehaviorIR) -> Result<(), Unsupported> {
    let targets = single_target(board_unit());
    let body = lower_body_with_targets(&slot.instructions[1..2], &targets)?;
    install_hand_resolution(
        card,
        "rules",
        TimingOverride::Inherit {},
        PlaySpec {
            targets,
            ..PlaySpec::default()
        },
        body,
    )?;
    let source = EntityExpr::SelfEntity {};
    let still_in_trash = BoolExpr::Matches {
        entity: source.clone(),
        filter: Box::new(all(vec![
            in_zone(actor_zone("trash")),
            FilterExpr::OwnedBy {
                player: PlayerExpr::Actor {},
            },
        ])),
    };
    // A battlefield's actual Conquer emits this event once, even when
    // several units share that capture. Watch only the actor's own Trash.
    card.effects.push(Effect::Triggered {
        id: "rules-trash-conquer".into(),
        active_zones: vec!["trash".into()],
        event: Box::new(EventFilter {
            player: Some(PlayerExpr::Owner {
                entity: source.clone(),
            }),
            condition: Some(still_in_trash.clone()),
            ..event("battlefield_conquer")
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: true,
        chooser: Some(PlayerExpr::Actor {}),
        player_target: None,
        zone_target: None,
        finalization_cost: Some(one_payment(Cost::Object {
            action: ObjectCostAction::Discard {},
            candidates: in_zone(actor_zone("hand")),
            count: [1, 1],
            bind: None,
        })),
        targets: Vec::new(),
        condition: Some(still_in_trash.clone()),
        usage_limit: None,
        body: vec![branch(
            still_in_trash,
            vec![emit(Intent::Move {
                cards: entities(source),
                to: actor_zone("hand"),
                position: None,
                reason: None,
                preserve_orientation: true,
            })],
        )],
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn trigger(
    id: &str,
    zones: &[&str],
    event: EventFilter,
    capture: TriggerCapture,
    optional: bool,
    cost: Option<CostBundle>,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    Effect::Triggered {
        id: id.into(),
        active_zones: zones.iter().map(|zone| (*zone).into()).collect(),
        event: Box::new(event),
        capture,
        keyword: None,
        optional,
        chooser: optional.then_some(PlayerExpr::Actor {}),
        player_target: None,
        zone_target: None,
        finalization_cost: cost,
        targets,
        condition: None,
        usage_limit: None,
        body,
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

fn self_event(name: &str) -> EventFilter {
    EventFilter {
        subject: Some(source_subject()),
        ..event(name)
    }
}

fn source_subject() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn self_is_on_board() -> BoolExpr {
    BoolExpr::Matches {
        entity: EntityExpr::SelfEntity {},
        filter: Box::new(board_unit()),
    }
}

fn same_location_as_source() -> FilterExpr {
    all(vec![
        board_unit(),
        where_source(board_unit()),
        in_zone(entity_zone(EntityExpr::SelfEntity {})),
    ])
}

/// Test the original source without consulting its location after it leaves play.
fn where_source(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Compare {
        comparison: Comparison::Greater {},
        left: IntExpr::Count {
            entities: EntitySetExpr::Filtered {
                entities: Box::new(entities(EntityExpr::SelfEntity {})),
                filter: Box::new(filter),
            },
        },
        right: IntExpr::Constant { value: 0 },
    }
}

fn board_unit() -> FilterExpr {
    all(vec![
        kind("unit"),
        FilterExpr::AnyOf {
            filters: BOARD.into_iter().map(zone_kind).collect(),
        },
    ])
}

fn all(filters: Vec<FilterExpr>) -> FilterExpr {
    FilterExpr::All { filters }
}

fn not(filter: FilterExpr) -> FilterExpr {
    FilterExpr::Not {
        filter: Box::new(filter),
    }
}

fn kind(name: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: name.into(),
    }
}

fn zone_kind(name: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: name.into() }
}

fn in_zone(zone: ZoneExpr) -> FilterExpr {
    FilterExpr::InZone { zone }
}

fn entity_zone(entity: EntityExpr) -> ZoneExpr {
    ZoneExpr::EntityZone { entity }
}

fn controller_base(entity: EntityExpr) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: "base".into(),
        owner: PlayerExpr::Controller { entity },
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn controlled_by(player: PlayerExpr) -> FilterExpr {
    FilterExpr::ControlledBy { player }
}

fn entities(entity: EntityExpr) -> EntitySetExpr {
    EntitySetExpr::Entities {
        entities: vec![entity],
    }
}

fn declared_targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn single_target(item_filter: FilterExpr) -> Vec<TargetSpec> {
    vec![TargetSpec {
        bind: TARGET.into(),
        count: [1, 1],
        item_filter,
        group_constraint: None,
    }]
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn branch(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise: Vec::new(),
    }
}

fn one_payment(payment: Cost) -> CostBundle {
    CostBundle {
        stages: vec![CostStage {
            payments: vec![payment],
        }],
    }
}

fn pay_resource(resource: &str) -> CostBundle {
    one_payment(Cost::Resource {
        payer: Some(PlayerExpr::Actor {}),
        resource: resource.into(),
        amount: IntExpr::Constant { value: 1 },
    })
}
