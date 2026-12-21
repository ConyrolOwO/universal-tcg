//! Verified board activations and the entry or play abilities on the same source slot.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter, GrantDuration, Modifier,
        ObjectCostAction, PlayGrant, PlaySpec, StatOperation, TargetSpec, TimingOverride,
        TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation},
};

use super::{
    LegacySlot, Unsupported,
    instructions::{lower_body, lower_body_with_targets},
};

const MECHANISM: &str = "activation.signed_board_slot";
const TARGET: &str = "target";
const BUFF: &str = "buff";
const MAIN: &str = "own_main_priority";

#[derive(Clone, Copy)]
enum Profile {
    ArenaBar,
    ArenaKingpin,
    DiviningShells,
    InvigoratingBloom,
    IronBallista,
    PoroSnax,
    SettBrawler,
    SkyCruiser,
}

enum PaymentSequence {
    Standard,
    SourceMayBeConsumed,
    SelectObjectsFirst,
}

// The release reader verifies the tape digest and catalog manifest. These
// independent pins also cover the complete metadata and effective snapshot,
// including source-only keyword occurrences and any additional clauses.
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
        card: "riftbound:arena-bar",
        profile: Profile::ArenaBar,
        revision: "7aa056603d7e743d04f4f21767189b62b85b2a893334df8cfc1015aed659bc5d",
        source: "2c1b698309e291cd83bc1d5dc31b5bbcd7ecd30653a1fde5d452bc81fc516864",
        program: "27f82873dfb2550bdcff53d4dd571e70f549c929bb978306d9465488c4563be2",
        metadata: "036c99ab0d42b839769fe78d7fbb799cb9249ae434f9bea3be65cd99b3685ed7",
        gameplay: "9ca7c3ada5f8984cba3a59b49c63461355afe40bc5972a46299d12a87bdf3c57",
    },
    Pin {
        card: "riftbound:arena-kingpin",
        profile: Profile::ArenaKingpin,
        revision: "65fc534fee25e8754dfc43901b5b919fc9f62af55451e00b8041c4e3b41807f2",
        source: "10a9b2d3e773289283bedcc010cf697d96c1ad81393cdea087cf77f989ec31fc",
        program: "bf3ebf6c28aa62eb9717d7914101ceca2d8855d2c668d902d57b9c285e59ac10",
        metadata: "3f40842553ba001d64560d0f7e34f38d75d06be410631e40c95ae5e688a5e012",
        gameplay: "16b044afdcea5b8a1ad8c8d9727c56d23b6ab94c147a69d3c84a5ae8c6b191c0",
    },
    Pin {
        card: "riftbound:divining-shells",
        profile: Profile::DiviningShells,
        revision: "1425ee53401e83020c4559eaf2d5635becce7bcd5bbbeda69987588bf0e96efa",
        source: "8791d6efe09f58887bb2feabe5debe171008ed8a1d2aff2b48c74e94cee1ea54",
        program: "8aecfb0397d60a58755820faa6763f3c89ec4851456654d60c4e92c2cc3be1ca",
        metadata: "be46444f96b8e8a60bae61809d8fafff36d8c9245c92d30c221477ccef0bfe53",
        gameplay: "7f815d39a2a67b80df687e7baa7cedb67fbab1fd660b21c46d9edd7de5470305",
    },
    Pin {
        card: "riftbound:invigorating-bloom",
        profile: Profile::InvigoratingBloom,
        revision: "d12ea75f5cb766fb3bfeb768be2dd1ff51f542a3ae1b0760d082918df89d006f",
        source: "25e7a7d51339f18fa0c8b65018708483ab86add976a5ac2908a2cb4500deaea9",
        program: "f7d0b4ceda9224aceba622bc72ba81e594a0aa8aaac24d8b964ad7b6baef4b50",
        metadata: "452375b9e654bd841845bf068c65663cb0b7ebc10ab0c1a8c29051be2e7562e6",
        gameplay: "aa00b3628d9c8fc8e9d4f13fb865eae7afaa274faa4e98627546b33ec508abf8",
    },
    Pin {
        card: "riftbound:iron-ballista",
        profile: Profile::IronBallista,
        revision: "83ad3be384243dd0617626986399f1888c52831897b9531e1f101a39828f5e95",
        source: "1c578120ff7c4d7f56683fcf19d369940c4b1ff3cbc83647437ceb9ba08904d8",
        program: "a861a7e3d0acd42f7eb4179033c963a47bf905b518c660b1ebc5d5a8a18fce5d",
        metadata: "50d7bbe6bda450d9ddc940c81e4a32790e8e9402112b486883636c254678c96e",
        gameplay: "311cd586bc425750c5e2c80f3a54b3286498768c8d5694d5c6fa9c04bc48c14f",
    },
    Pin {
        card: "riftbound:poro-snax",
        profile: Profile::PoroSnax,
        revision: "fb4cb5b9c153688a4ff285f43851722fd2e9447bddd24448883673928ff91d5a",
        source: "6b99dd29ff18ca65c32d920f336a44860507ff476b1d4134072505f1cbe909e0",
        program: "c445b298408147bd2f70c6b8da44ba81e2aa29bd6ba52c444b431b3d02a39c76",
        metadata: "b504a3b69ce93b1f6a949c725d28dc1325b0436d686ed2d16bbbb3a04d4a226a",
        gameplay: "9bfbc2daf2cd734d6018544572d6b8d58dc0c0fa3b06a667fffb11db16391ec6",
    },
    Pin {
        card: "riftbound:sett-brawler",
        profile: Profile::SettBrawler,
        revision: "cb8d4c5c8ea788e6ce1c1c94012dfa7c7248e63547c7b9d10618ecbe40d55385",
        source: "561d44d732eb45b57ac7afa9609ce6a5a981dd1ff16eee5bf74b7879f54a640d",
        program: "4d0e64d5610b5488377cf69c87cd3b330ff000e71ad81579f6cbee30744675c1",
        metadata: "a302cd47b5c9fbaa56d13487e57971699f6559e9e47a4bb1073cce5dc63242db",
        gameplay: "e3ddb991796c074308a2e0fbf5c09c9755f601317fa29a3aa0195d08c7ad5c69",
    },
    Pin {
        card: "riftbound:sky-cruiser",
        profile: Profile::SkyCruiser,
        revision: "a1e643bcdcdb4e832e505fe76b089a44e4d0eae00009e9f42ccc70af36e8bfc3",
        source: "36344ea7d39c900d3dc6cbf7545e1e152bb7d65792abb4e75c70a1b81ec32408",
        program: "142bbe6acddd550827e371583daae9f10820309a1c1e559f472c6779643ed556",
        metadata: "db950471ac65ae35e06f118f383670571dbffd78300ecf71322f01a2722e0b84",
        gameplay: "cddcc24208cbec4e984f067ea5c1a21d4cde61bf525eda394e2a06d6a5b32dd4",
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
            "the printed source, complete registration, or effective gameplay changed",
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

/// These exact occurrences belong to an explicit trigger, an activation timing,
/// or a payment condition in the IR.
pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified(slot, gameplay) {
        Ok(Some(Profile::DiviningShells)) => &["Vision", "Action"],
        Ok(Some(Profile::InvigoratingBloom)) => &["Mighty"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    let mut effects = Vec::new();
    let activation = match profile {
        Profile::ArenaBar => {
            let target = unit_target(false, true, Some(Orientation::Exhausted));
            let body = guarded_target(&target, vec![buff(declared_targets())]);
            activated(
                0,
                MAIN,
                PaymentSequence::Standard,
                vec![exhaust_self()],
                vec![target],
                body,
            )
        }
        Profile::ArenaKingpin | Profile::IronBallista => {
            let kingpin = matches!(profile, Profile::ArenaKingpin);
            let index = usize::from(kingpin);
            let target = unit_target(!kingpin, false, None);
            let body = targeted_registration(slot, index, &target)?;
            activated(
                index,
                MAIN,
                PaymentSequence::Standard,
                vec![exhaust_self()],
                vec![target],
                body,
            )
        }
        Profile::PoroSnax => {
            effects.push(trigger(
                0,
                "play_card",
                Vec::new(),
                lower_body(tape(slot, 0)?)?,
            ));
            activated(
                1,
                MAIN,
                PaymentSequence::SourceMayBeConsumed,
                vec![
                    resource("energy"),
                    resource("power_calm"),
                    exhaust_self(),
                    destroy_self(),
                ],
                Vec::new(),
                lower_body(tape(slot, 1)?)?,
            )
        }
        Profile::DiviningShells => {
            effects.push(trigger(
                0,
                "play_card",
                Vec::new(),
                lower_body(tape(slot, 0)?)?,
            ));
            let target = unit_target(false, false, None);
            let body = targeted_registration(slot, 1, &target)?;
            activated(
                1,
                "action",
                PaymentSequence::SourceMayBeConsumed,
                vec![exhaust_self(), destroy_self()],
                vec![target],
                body,
            )
        }
        Profile::InvigoratingBloom => {
            let target = unit_target(false, true, None);
            let body = targeted_registration(slot, 0, &target)?;
            effects.push(trigger(0, "play_card", vec![target], body));
            let donor = FilterExpr::All {
                filters: vec![
                    board(),
                    unit(),
                    friendly(),
                    orientation(Orientation::Ready),
                    FilterExpr::Compare {
                        comparison: Comparison::GreaterOrEqual {},
                        left: IntExpr::DerivedStat {
                            entity: EntityExpr::CurrentTarget {},
                            stat: "might".into(),
                        },
                        right: IntExpr::Constant { value: 5 },
                    },
                ],
            };
            activated(
                1,
                MAIN,
                PaymentSequence::Standard,
                vec![
                    object_cost(ObjectCostAction::Exhaust {}, donor),
                    exhaust_self(),
                ],
                Vec::new(),
                lower_body(tape(slot, 1)?)?,
            )
        }
        Profile::SettBrawler => {
            for (index, event) in ["play_card", "conquer"].into_iter().enumerate() {
                let body = vec![while_source_is_a_board_unit(buff(
                    EntitySetExpr::Entities {
                        entities: vec![EntityExpr::SelfEntity {}],
                    },
                ))];
                effects.push(trigger(index, event, Vec::new(), body));
            }
            let payment = object_cost(
                ObjectCostAction::RemoveCounter {
                    counter: BUFF.into(),
                    amount: IntExpr::Constant { value: 1 },
                },
                source(),
            );
            let boost = emit(Intent::AddModifier {
                target: EntityExpr::SelfEntity {},
                layer: "add_might".into(),
                modifier: Box::new(Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: IntExpr::Constant { value: 4 },
                }),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            });
            // Losing the paid Buff may kill the original Unit before priority
            // resumes. Keep the paid activation and guard its recipient.
            activated(
                2,
                MAIN,
                PaymentSequence::SourceMayBeConsumed,
                vec![payment],
                Vec::new(),
                vec![while_source_is_a_board_unit(boost)],
            )
        }
        Profile::SkyCruiser => {
            let target = unit_target(true, false, None);
            let body = targeted_registration(slot, 0, &target)?;
            let gear = FilterExpr::All {
                filters: vec![
                    FilterExpr::InZone {
                        zone: actor_zone("hand"),
                    },
                    FilterExpr::CardType {
                        card_type: "gear".into(),
                    },
                ],
            };
            activated(
                0,
                MAIN,
                PaymentSequence::SelectObjectsFirst,
                // The target and any Deflect fee are sealed before commit.
                // Discard the reserved Gear before exhausting Sky Cruiser.
                vec![
                    resource("energy"),
                    object_cost(ObjectCostAction::Discard {}, gear),
                    exhaust_self(),
                ],
                vec![target],
                body,
            )
        }
    };
    effects.push(activation);
    if let Some(play) = profile.play() {
        if card.play.is_some() {
            return Err(Unsupported::new(
                MECHANISM,
                "another source slot already defines this card's play route",
            ));
        }
        card.play = Some(play);
    }
    card.effects.extend(effects);
    Ok(true)
}

impl Profile {
    fn play(self) -> Option<PlaySpec> {
        let (origins, timing, entry_orientation) = match self {
            Self::ArenaKingpin => (
                &["hand", "champion"][..],
                TimingOverride::Inherit {},
                Some(Orientation::Ready),
            ),
            Self::IronBallista => (
                &["hand"][..],
                TimingOverride::Inherit {},
                Some(Orientation::Exhausted),
            ),
            // The printed Action qualifies the activation only. Gear still
            // uses ordinary paid own-Main play and deployment to its base.
            Self::DiviningShells => (
                &["hand"][..],
                TimingOverride::Named {
                    timing: MAIN.into(),
                },
                None,
            ),
            _ => return None,
        };
        let conditions = origins
            .iter()
            .map(|&zone| BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                right: actor_zone(zone),
            })
            .collect();
        Some(PlaySpec {
            default: Some(PlayGrant {
                id: None,
                origin_zones: origins.iter().map(|&zone| zone.into()).collect(),
                target_filter: None,
                timing,
                cost_override: CostOverride::Base {},
                condition: Some(BoolExpr::Any { conditions }),
                exit_replacement: None,
                duration: GrantDuration::Static {},
            }),
            entry_orientation,
            ..PlaySpec::default()
        })
    }
}

fn tape(slot: &LegacySlot, index: usize) -> Result<&[Value], Unsupported> {
    slot.instructions
        .get(index)
        .and_then(|instruction| instruction.pointer("/args/then"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| Unsupported::new(MECHANISM, "missing reviewed resolution tape"))
}

fn targeted_registration(
    slot: &LegacySlot,
    index: usize,
    target: &TargetSpec,
) -> Result<Vec<Instruction>, Unsupported> {
    let body = lower_body_with_targets(tape(slot, index)?, std::slice::from_ref(target))?;
    Ok(guarded_target(target, body))
}

fn guarded_target(target: &TargetSpec, body: Vec<Instruction>) -> Vec<Instruction> {
    // The captured target can be gone, moved, readied, or controlled by a
    // different player by the time this structured resolution starts.
    vec![Instruction::Branch {
        condition: Box::new(BoolExpr::All {
            conditions: vec![
                BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: IntExpr::Count {
                        entities: declared_targets(),
                    },
                    right: IntExpr::Constant { value: 1 },
                },
                BoolExpr::Matches {
                    entity: EntityExpr::Target {
                        bind: TARGET.into(),
                    },
                    filter: Box::new(target.item_filter.clone()),
                },
            ],
        }),
        then: body,
        otherwise: Vec::new(),
    }]
}

fn while_source_is_a_board_unit(instruction: Instruction) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![board(), unit()],
            }),
        }),
        then: vec![instruction],
        otherwise: Vec::new(),
    }
}

fn activated(
    index: usize,
    timing: &str,
    payment_sequence: PaymentSequence,
    payments: Vec<Cost>,
    targets: Vec<TargetSpec>,
    body: Vec<Instruction>,
) -> Effect {
    let site = FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::InZone {
                zone: actor_zone("base"),
            },
            zone("battlefield"),
        ],
    };
    Effect::Activated {
        id: format!("rules-{index}"),
        active_zones: board_zones(),
        timing: TimingOverride::Named {
            timing: timing.into(),
        },
        allow_consumed_source: matches!(payment_sequence, PaymentSequence::SourceMayBeConsumed),
        objects_before_targets: matches!(payment_sequence, PaymentSequence::SelectObjectsFirst),
        cost: CostBundle {
            stages: vec![CostStage { payments }],
        },
        targets,
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![site, friendly()],
            }),
        }),
        usage_limit: None,
        body,
    }
}

fn trigger(index: usize, event: &str, targets: Vec<TargetSpec>, body: Vec<Instruction>) -> Effect {
    Effect::Triggered {
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        id: format!("rules-{index}"),
        active_zones: board_zones(),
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
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    }
}

fn unit_target(
    at_battlefield: bool,
    controlled_by_actor: bool,
    must_be: Option<Orientation>,
) -> TargetSpec {
    let site = if at_battlefield {
        zone("battlefield")
    } else {
        board()
    };
    let mut filters = vec![site, unit()];
    if controlled_by_actor {
        filters.push(friendly());
    }
    filters.extend(must_be.map(orientation));
    TargetSpec {
        bind: TARGET.into(),
        count: [1, 1],
        item_filter: FilterExpr::All { filters },
        group_constraint: None,
    }
}

fn exhaust_self() -> Cost {
    object_cost(
        ObjectCostAction::Exhaust {},
        FilterExpr::All {
            filters: vec![source(), orientation(Orientation::Ready)],
        },
    )
}

fn destroy_self() -> Cost {
    object_cost(ObjectCostAction::Destroy {}, source())
}

fn object_cost(action: ObjectCostAction, candidates: FilterExpr) -> Cost {
    Cost::Object {
        action,
        candidates,
        count: [1, 1],
        bind: None,
    }
}

fn resource(resource: &str) -> Cost {
    Cost::Resource {
        payer: None,
        resource: resource.into(),
        amount: IntExpr::Constant { value: 1 },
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

fn source() -> FilterExpr {
    FilterExpr::Entity {
        entity: EntityExpr::SelfEntity {},
    }
}

fn orientation(orientation: Orientation) -> FilterExpr {
    FilterExpr::Orientation { orientation }
}

fn declared_targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn buff(targets: EntitySetExpr) -> Instruction {
    emit(Intent::AddCounters {
        targets,
        counter: BUFF.into(),
        amount: IntExpr::Constant { value: 1 },
    })
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::ir::validation::{parse_schema_dict, validate_card_ir};

    use super::*;

    fn arena_bar() -> (LegacySlot, Value, CardBehaviorIR) {
        let pin = &PINS[0];
        let slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            status: "executable".into(),
            slot: "rules".into(),
            source_text: ":rb_exhaust:: Buff an exhausted friendly unit. _(If it doesn’t have a buff, it gets a +1 :rb_might: buff.)_".into(),
            metadata: json!({
                "activation_entry":null,"compiler":"reviewed_effects","domains":["body"],"energy":3,
                "gear_runtime_version":7,"hidden":false,"keywords":[],"kind":"gear","might":null,
                "power":0,"reviewed_effect_introduced":54,"reviewed_effect_requirements":["composed_activation"],
                "timing":"normal"
            }),
            instructions: vec![json!({"op":"RegisterAbility","args":{
                "kind":"activated","event":{"action":"buff","cost":{"energy":0,"exhaust":true,"power":{}},
                    "effect_target":{"controller":"actor","orientation":"exhausted","target_kind":"unit"},
                    "kind":"riftbound.activated","timing":"normal"},
                "then":[{"op":"CallRule","args":{"rule":"riftbound.buff","targets":"$target"}}]
            }})],
            program_sha256: Some(pin.program.into()),
        };
        let payload = json!({
            "cost":{"energy":3,"power":null},"stats":{"might":null,"might_bonus":null},
            "card_types":["gear"],"domains":["body"],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":["riftbound:buff"]
        });
        let card = CardBehaviorIR {
            card: pin.card.into(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        (slot, payload, card)
    }

    #[test]
    fn arena_bar_checks_orientation_in_announcement_and_resolution() {
        let (slot, payload, mut card) = arena_bar();
        assert!(lower(&slot, &payload, &mut card).unwrap());
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.insert(card.card.clone());
        validate_card_ir(&dict, &card).unwrap();
        let [
            Effect::Activated {
                cost,
                targets,
                body,
                ..
            },
        ] = card.effects.as_slice()
        else {
            panic!("expected a single paid activation");
        };
        let [
            Cost::Object {
                action: ObjectCostAction::Exhaust {},
                candidates,
                ..
            },
        ] = cost.stages[0].payments.as_slice()
        else {
            panic!("expected source exhaustion");
        };
        assert!(
            matches!(candidates, FilterExpr::All { filters } if filters.contains(&orientation(Orientation::Ready)))
        );
        assert!(
            matches!(&targets[0].item_filter, FilterExpr::All { filters } if filters.contains(&orientation(Orientation::Exhausted)))
        );
        let [
            Instruction::Branch {
                condition, then, ..
            },
        ] = body.as_slice()
        else {
            panic!("expected an explicit target recheck");
        };
        let BoolExpr::All { conditions } = &**condition else {
            panic!("expected guards for target count and eligibility");
        };
        assert!(
            matches!(&conditions[1], BoolExpr::Matches { filter, .. } if **filter == targets[0].item_filter)
        );
        assert!(
            matches!(&then[0], Instruction::EmitIntent { intent, .. } if matches!(&**intent,
            Intent::AddCounters { counter, amount: IntExpr::Constant { value: 1 }, .. } if counter == BUFF))
        );
    }

    #[test]
    fn any_change_to_signed_metadata_tape_or_gameplay_fails_closed() {
        let (mut slot, payload, mut card) = arena_bar();
        slot.metadata["activation_entry"] = json!("ready");
        assert!(lower(&slot, &payload, &mut card).is_err());
        let (mut slot, payload, mut card) = arena_bar();
        slot.instructions[0]["args"]["event"]["effect_target"]["orientation"] = json!("ready");
        assert!(lower(&slot, &payload, &mut card).is_err());
        let (slot, mut payload, mut card) = arena_bar();
        payload["cost"]["energy"] = json!(4);
        assert!(lower(&slot, &payload, &mut card).is_err());
        assert!(card.effects.is_empty());
    }
}
