//! Verified battlefield triggers for scoring and the defending side of combat.

use serde_json::{Value, json};

use crate::ir::{
    declarations::{Effect, EventFilter, TargetSpec, TriggerCapture},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{
        Instruction, Intent, MoveReason, PrefixRemainder, PrefixSelection, PrintedCardFilter,
        TokenDestination,
    },
};

use super::{Unsupported, hand::lower_discard_from_hand, source::LegacySlot, tokens::RECRUIT};

const ALTAR: &str = "riftbound:altar-to-unity";
const TARGET: &str = "target";

#[derive(Clone, Copy)]
enum Profile {
    Altar,
    Grove,
    Navori,
    Warrens,
    Recital,
    Reaver,
    Ravenbloom,
}

struct Pin {
    card: &'static str,
    revision: &'static str,
    program: &'static str,
    text: &'static str,
    profile: Profile,
}

const PINS: &[Pin] = &[
    Pin {
        card: ALTAR,
        revision: "61366079dcd0dd10845c8038d8bd4f682116d468ac1a92f362245ad2b95a1f54",
        program: "c7dcea7a4675799863dbcb3453401d3c5a62c043fb2b164e4adc9abae90d69d9",
        text: "When you hold here, play a 1 :rb_might: Recruit unit token in your base.",
        profile: Profile::Altar,
    },
    Pin {
        card: "riftbound:grove-of-the-god-willow",
        revision: "ef338e05045d85024545609f3be68dcee0dd2cf5cb009e651e498ae6fd999619",
        program: "465f0f0734bdf852faa024b4fe1f1f177cc8f0d7fedea718e4ed952c6147f486",
        text: "When you hold here, draw 1.",
        profile: Profile::Grove,
    },
    Pin {
        card: "riftbound:navori-fighting-pit",
        revision: "36705a4308c40252cc584b0910dc818e3e809fcdfbb9308257d8602715cde3e0",
        program: "edb7cafe9d47acb32dabd5f119a19d85439a2ee939128fac29d6d3e621001df5",
        text: "When you hold here, buff a unit here. _(If it doesn’t have a buff, it gets a +1 :rb_might: buff.)_",
        profile: Profile::Navori,
    },
    Pin {
        card: "riftbound:zaun-warrens",
        revision: "d5607df65d71a276a12317bdff27f5553aff294bdcc845d1057d709f993d04e7",
        program: "59610038df174b79cb258b62b4df3d869a57db58f5fcec1e53f032380bc65b66",
        text: "When you conquer here, discard 1, then draw 1.",
        profile: Profile::Warrens,
    },
    Pin {
        card: "riftbound:amateur-recital",
        revision: "2db4690453df0257a588bf1adeef625a4c4f9388de91b2b1ee86cd339e1fd588",
        program: "f1e866cbeec31f15ea7a78890d7024d58358a4dff2f9bc17028e1407dceee617",
        text: "When you hold here, you may move a unit at a battlefield to its base.",
        profile: Profile::Recital,
    },
    Pin {
        card: "riftbound:reaver-s-row",
        revision: "a9322ebfc663553a4014c723a7ef6b5b6571604ed46c76c80f412bc872e4f02b",
        program: "bc4f49d9198b954b84db2c4080f1d7df5492545715bbc7442b3eb5e69ed5f589",
        text: "When you defend here, you may move a friendly unit here to base.",
        profile: Profile::Reaver,
    },
    Pin {
        card: "riftbound:ravenbloom-conservatory",
        revision: "7325733ba2c561393d61d51d143f442c813af1ca579fa51af297bdb50cbcd49b",
        program: "f76d59ef06c77e569e1baa240a33c4c81db6ab5f8533306703505570f458a431",
        text: "When you defend here, reveal the top card of your Main Deck. If it’s a spell, put it in your hand. Otherwise, recycle it.",
        profile: Profile::Ravenbloom,
    },
];

pub(super) fn lower(slot: &LegacySlot, gameplay: &Value) -> Result<Option<Effect>, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(None);
    };
    if slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.text
        || slot.metadata != pin.metadata()
        || slot.instructions != [pin.profile.registration()]
        || !pin.profile.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "ability.battlefield_observer",
            "the signed battlefield trigger or effective gameplay differs from the audited profile",
        ));
    }
    pin.profile.lower().map(Some)
}

pub(super) fn requires_recruit(slot: &LegacySlot) -> bool {
    slot.card_id == ALTAR
}

impl Pin {
    fn metadata(&self) -> Value {
        let mut metadata = json!({"domains":["colorless"],"energy":0,"hidden":false,"keywords":[],
            "kind":"battlefield","power":0,"timing":"normal"});
        match self.profile {
            Profile::Altar => {
                metadata["compiler"] = json!("phase1");
                metadata["permanent_runtime_version"] = json!(1);
            }
            Profile::Grove | Profile::Navori | Profile::Warrens => {
                let (end, sha, abilities) = match self.profile {
                    Profile::Grove => (
                        27,
                        "846939d5a05a416c5dcd90aadd8ac1710f0bbd72761914a80b50a9387c250b2a",
                        json!([{"actions":[{"count":1,"operation":"draw"}],"event":{"kind":"hold","scope":"battlefield"}}]),
                    ),
                    Profile::Navori => (
                        98,
                        "4432422c64ea77b516d5ccbfe5827e49cbbe27111fa60d4aa20b0aba37979fb7",
                        json!([{"actions":[{"operation":"buff"}],"event":{"kind":"hold","scope":"battlefield"},
                            "target":{"controller":"any","location":"event.battlefield","target_kind":"unit"}}]),
                    ),
                    Profile::Warrens => (
                        46,
                        "d373f6f323fb3c87824e37e1a24a4b29704022fd44b5ddc6de99b5c688d6158c",
                        json!([{"actions":[{"count":1,"operation":"discard"},{"count":1,"operation":"draw"}],
                            "event":{"kind":"conquer","scope":"battlefield"}}]),
                    ),
                    _ => unreachable!("only shared declarations enter this branch"),
                };
                metadata["compiler"] = json!("shared_declaration");
                metadata["might"] = Value::Null;
                metadata["shared_declaration"] = json!({"card_id":self.card,
                    "clauses":[{"abilities":abilities,"end":end,"start":0}],"revision_id":self.revision,
                    "slot":"rules","source_sha256":sha});
                metadata["shared_declaration_version"] = json!(1);
            }
            Profile::Recital | Profile::Reaver | Profile::Ravenbloom => {
                let (generation, requirements) = match self.profile {
                    Profile::Recital => (52, &["move_controller_base"][..]),
                    Profile::Reaver => (
                        110,
                        &[
                            "battlefield_context",
                            "context_defender",
                            "move_controller_base",
                        ][..],
                    ),
                    Profile::Ravenbloom => (
                        60,
                        &["battlefield_context", "context_defender", "deck_prefix"][..],
                    ),
                    _ => unreachable!("only reviewed definitions enter this branch"),
                };
                metadata["compiler"] = json!("reviewed_effects");
                metadata["might"] = Value::Null;
                metadata["permanent_runtime_version"] = json!(26);
                metadata["reviewed_effect_introduced"] = json!(generation);
                metadata["reviewed_effect_requirements"] = json!(requirements);
            }
        }
        metadata
    }
}

impl Profile {
    fn registration(self) -> Value {
        let (event, body) = match self {
            Self::Altar => (
                json!({"battlefield":"source","kind":"hold"}),
                vec![
                    json!({"op":"CallRule","args":{"count":1,"location":"actor.base","might":1,
                    "player":"actor","rule":"riftbound.play_token","token":"Recruit"}}),
                ],
            ),
            Self::Grove => (
                json!({"battlefield":"source","kind":"hold"}),
                vec![legacy_draw()],
            ),
            Self::Navori => (
                json!({"battlefield":"source","effect_target":{
                "controller":"any","location":"event.battlefield"},"kind":"hold"}),
                vec![json!({"op":"CallRule","args":{"rule":"riftbound.buff","targets":"$target"}})],
            ),
            Self::Warrens => (
                json!({"battlefield":"source","kind":"conquer"}),
                vec![
                    json!({"op":"CallRule","args":discard_operands()}),
                    legacy_draw(),
                ],
            ),
            Self::Recital | Self::Reaver => {
                let (event, target) = match self {
                    Self::Recital => (
                        "hold",
                        json!({"location":"battlefield","target_kind":"unit"}),
                    ),
                    _ => (
                        "defend",
                        json!({"controller":"actor","location":"battlefield","target_kind":"unit"}),
                    ),
                };
                (
                    json!({"battlefield":"source","effect_target":target,"kind":event,
                    "move_destination":"controller_base","optional_on_finalize":true}),
                    vec![
                        json!({"op":"CallRule","args":{"destination":"controller_base","rule":"riftbound.move_declared_unit","target":"$target"}}),
                    ],
                )
            }
            Self::Ravenbloom => (
                json!({"battlefield":"source","kind":"defend"}),
                vec![
                    json!({"op":"CallRule","args":{"player":"actor","rule":"riftbound.reveal_spell_or_recycle"}}),
                ],
            ),
        };
        json!({"op":"RegisterAbility","args":{"event":event,"kind":"triggered","then":body}})
    }

    fn matches_gameplay(self, payload: &Value) -> bool {
        let tokens = match self {
            Self::Altar => &[RECRUIT][..],
            Self::Navori => &["riftbound:buff"][..],
            _ => &[][..],
        };
        payload["card_types"] == json!(["battlefield"])
            && payload["domains"] == json!(["colorless"])
            && payload["cost"] == json!({"energy":null,"power":null})
            && payload["stats"] == json!({"might":null,"might_bonus":null})
            && payload["effect_constraints"] == json!({})
            && payload["token_card_ids"] == json!(tokens)
            && payload
                .get("keywords")
                .is_none_or(|value| value == &json!([]))
    }

    fn lower(self) -> Result<Effect, Unsupported> {
        let event = match self {
            Self::Warrens => "battlefield_conquer",
            Self::Reaver | Self::Ravenbloom => "battlefield_defend",
            _ => "battlefield_hold",
        };
        let optional = matches!(self, Self::Recital | Self::Reaver);
        let targets = self.target().into_iter().collect();
        let body = match self {
            Self::Altar => vec![emit(Intent::PlayUnitTokens {
                player: PlayerExpr::Actor {},
                token_card: RECRUIT.into(),
                count: integer(1),
                destination: TokenDestination::Fixed {
                    zone: actor_zone("base"),
                },
                ready: false,
            })],
            Self::Grove => vec![draw()],
            Self::Navori => vec![when_target_survives(Intent::AddCounters {
                targets: recipients(),
                counter: "buff".into(),
                amount: integer(1),
            })],
            Self::Warrens => {
                let args = discard_operands();
                vec![
                    lower_discard_from_hand(args.as_object().expect("fixed discard operands"))?,
                    draw(),
                ]
            }
            Self::Recital | Self::Reaver => vec![when_target_survives(Intent::Move {
                cards: recipients(),
                to: ZoneExpr::Owned {
                    zone: "base".into(),
                    owner: PlayerExpr::Controller {
                        entity: EntityExpr::Target {
                            bind: TARGET.into(),
                        },
                    },
                },
                position: None,
                reason: Some(MoveReason::Relocate),
                preserve_orientation: true,
            })],
            Self::Ravenbloom => vec![emit(Intent::InspectPrefix {
                player: PlayerExpr::Actor {},
                zone: actor_zone("deck"),
                max_count: 1,
                selection: PrefixSelection::RevealThenAutomatic {},
                filter: PrintedCardFilter {
                    card_types: vec!["spell".into()],
                    exclude_tokens: true,
                    stat_bounds: Vec::new(),
                },
                selected_to: actor_zone("hand"),
                remainder: PrefixRemainder::RandomizedBottom {},
            })],
        };
        // The scoring/defending seat owns the trigger. The battlefield card
        // can be owned or controlled by a different player.
        Ok(Effect::Triggered {
            id: "rules-battlefield".into(),
            active_zones: vec!["battlefields".into()],
            event: Box::new(EventFilter {
                event: event.into(),
                player: Some(PlayerExpr::Actor {}),
                subject: Some(FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                }),
                from: None,
                to: None,
                condition: None,
                require_last_timing: false,
                completed_play: None,
            }),
            capture: TriggerCapture::Current,
            keyword: None,
            optional,
            chooser: optional.then_some(PlayerExpr::Actor {}),
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            targets,
            condition: None,
            usage_limit: None,
            body,
        })
    }

    fn target(self) -> Option<TargetSpec> {
        let unit = FilterExpr::CardType {
            card_type: "unit".into(),
        };
        let filters = match self {
            Self::Navori => vec![unit, at_captured_site()],
            Self::Recital => vec![
                unit,
                FilterExpr::ZoneKind {
                    zone: "battlefield".into(),
                },
            ],
            Self::Reaver => vec![
                unit,
                at_captured_site(),
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Actor {},
                },
            ],
            _ => return None,
        };
        Some(TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: FilterExpr::All { filters },
            group_constraint: None,
        })
    }
}

fn at_captured_site() -> FilterExpr {
    // Resolve the original trigger source's site throughout declaration and
    // revalidation, including while a different battlefield card is active.
    FilterExpr::InZone {
        zone: ZoneExpr::Associated {
            entity: EntityExpr::SelfEntity {},
            relation: "site".into(),
        },
    }
}

fn legacy_draw() -> Value {
    json!({"op":"Draw","args":{"count":1,"player":"actor"}})
}

fn discard_operands() -> Value {
    json!({"rule":"riftbound.discard_from_hand","count":1,"player":"actor"})
}

fn draw() -> Instruction {
    emit(Intent::Draw {
        player: PlayerExpr::Actor {},
        count: integer(1),
    })
}

fn recipients() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn when_target_survives(intent: Intent) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Compare {
            comparison: Comparison::Greater {},
            left: IntExpr::Count {
                entities: recipients(),
            },
            right: integer(0),
        }),
        then: vec![emit(intent)],
        otherwise: Vec::new(),
    }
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
