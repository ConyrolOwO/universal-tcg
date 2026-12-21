//! Further V136 Hidden plays with verified target and resolution contracts.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, Effect, EventFilter, GrantDuration, Modifier, PlayGrant, PlaySpec,
        StatOperation, Subroutine, SubroutineParameter, TargetSpec, TimingOverride, TriggerCapture,
        UsageLimit, UsageReset,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, GroupExpr, IntExpr,
        PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Operand, RegisterType},
};

use super::{
    LegacySlot, Unsupported, hidden, resource_gear::GOLD, spells::install_hand_resolution,
};

const TARGET: &str = "target";
const SWAP: &str = "swap_captured_might";
const PAIR: &str = "pair";
const PYKE: &str = "riftbound:pyke-returned";

#[derive(Clone, Copy)]
enum Profile {
    Windsinger,
    Switcheroo,
    PykeReturned,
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
        card: "riftbound:windsinger",
        profile: Profile::Windsinger,
        revision: "301e265d58a62b9a5de99ca00db31a3198f1cebe6510a1820e169e95caece4b7",
        source: "fb5839ca2595df7ed818e483c806560bf335573469f91d0500549f0747f360cf",
        program: "193b28d58ae57b7c73207c95191744a5595995738dbefa24eca232edba1795a1",
        metadata: "4a0ea0a2e93c93046fab37f8cfbf71374d42e1ed6b67ce79e20d34639fe17b47",
        gameplay: "1575f61618f0f3eb71d44a9be1d86c9eaa8162dab97a6eb74a2943b9bac00cdf",
    },
    Pin {
        card: "riftbound:switcheroo",
        profile: Profile::Switcheroo,
        revision: "f3acf9bf1004b006d77ade7b5369382ba55d6fe64037bf8e03b8dc4b532f03b6",
        source: "62dbf79601713906430bdd6a053dc91bb82597f96140a93edf8be931d9bca3e4",
        program: "b1bab0c7e95c9d704c690b35b344240ef2abadac3734187d8c27e2050ee890e6",
        metadata: "1a08e683a2006e8940fbfd611b567b4e931855aa623bc15c229271ddc77e4ecf",
        gameplay: "b773f6ec834963cf75a26005ac7c4d68e1a33e83c83913dca5d7fbe19ffb711d",
    },
    Pin {
        card: PYKE,
        profile: Profile::PykeReturned,
        revision: "d6af27e41c903c5779155cc10da967d3154893348f1759694a973c8436be977a",
        source: "56e7928fb0ffc6754130a4f6d7a6d3dde21a22045c0a6412307f8212ecf74ffb",
        program: "ba9b5bdf1672a05498e7258fefdb8ce13f6ea8fed9a0238e9603d66c239b2b6a",
        metadata: "d59cf5067c1eceb7358521874b2df4cb1ee5302183a49709d9f43910262a2876",
        gameplay: "73e2bac08c286cd19a024a44381e318da3ef820154e78dad1d41d8934c6423c2",
    },
];

pub(super) fn requires_gold(slot: &LegacySlot) -> bool {
    slot.card_id == PYKE && slot.slot == "rules"
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if requires_gold(slot)
        && PINS
            .iter()
            .any(|pin| pin.card == PYKE && pin.matches(slot, gameplay))
    {
        &["Reaction", "Add"]
    } else {
        &[]
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(false);
    };
    if card.card != pin.card || card.play.is_some() || !pin.matches(slot, gameplay) {
        return Err(Unsupported::new(
            "hidden_followups.signed_slot",
            "the frozen gameplay, printed text, complete tape, or play entry changed",
        ));
    }
    match pin.profile {
        Profile::Windsinger => {
            card.play = Some(unit_play());
            card.effects.push(windsinger());
        }
        Profile::Switcheroo => switcheroo(card, &slot.slot)?,
        Profile::PykeReturned => {
            card.play = Some(unit_play());
            card.effects.push(pyke_returned());
        }
    }
    Ok(true)
}

impl Pin {
    fn matches(&self, slot: &LegacySlot, gameplay: &Value) -> bool {
        slot.slot == "rules"
            && slot.status == "executable"
            && slot.revision_id == self.revision
            && slot.program_sha256.as_deref() == Some(self.program)
            && matches_digest(slot.source_text.as_bytes(), self.source)
            && matches_json_digest(&slot.instructions, self.program)
            && matches_json_digest(&slot.metadata, self.metadata)
            && matches_json_digest(gameplay, self.gameplay)
    }
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn unit_play() -> PlaySpec {
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into(), "champion".into()],
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: None,
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        concealed: Some(hidden::concealment(false)),
        ..PlaySpec::default()
    }
}

fn windsinger() -> Effect {
    let target = EntityExpr::Target {
        bind: TARGET.into(),
    };
    let filter = FilterExpr::All {
        filters: vec![
            battlefield_unit(),
            FilterExpr::Not {
                filter: Box::new(FilterExpr::SameAllocation {
                    entity: EntityExpr::SelfEntity {},
                }),
            },
            FilterExpr::Compare {
                comparison: Comparison::LessOrEqual {},
                left: might(EntityExpr::CurrentTarget {}),
                right: constant(3),
            },
        ],
    };
    Effect::Triggered {
        id: "rules-0".into(),
        active_zones: vec!["base".into(), "battlefield".into()],
        event: Box::new(EventFilter {
            event: "play_card".into(),
            player: None,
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
        optional: true,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: filter.clone(),
            group_constraint: None,
        }],
        condition: None,
        usage_limit: None,
        body: vec![branch(
            BoolExpr::All {
                conditions: vec![
                    count_is(target_set(), 1),
                    BoolExpr::Matches {
                        entity: target,
                        filter: Box::new(filter),
                    },
                ],
            },
            vec![emit(Intent::ReturnToOwner {
                cards: target_set(),
                zone: "hand".into(),
            })],
        )],
    }
}

fn pyke_returned() -> Effect {
    Effect::Triggered {
        id: "rules-1".into(),
        active_zones: vec!["battlefield".into()],
        event: Box::new(EventFilter {
            event: "unit_dies".into(),
            // V136 is a Duel. The committed death event uses the victim's
            // controller in the pre-exit snapshot, distinct from kill credit.
            player: Some(PlayerExpr::Opponent {
                player: Box::new(PlayerExpr::Actor {}),
            }),
            subject: None,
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
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets: Vec::new(),
        condition: None,
        usage_limit: Some(UsageLimit::PerEntity {
            count: 1,
            reset: UsageReset::PerTurn {},
        }),
        // A captured observer still plays the token if Pyke leaves in response.
        body: vec![emit(Intent::QueueTokenPlays {
            player: PlayerExpr::Actor {},
            token_card: GOLD.into(),
            count: constant(1),
            destination: ZoneExpr::Owned {
                zone: "base".into(),
                owner: PlayerExpr::Actor {},
            },
            ready: false,
        })],
    }
}

fn switcheroo(card: &mut CardBehaviorIR, slot: &str) -> Result<(), Unsupported> {
    let pair = target_set();
    install_hand_resolution(
        card,
        slot,
        TimingOverride::Named {
            timing: "action".into(),
        },
        PlaySpec {
            concealed: Some(hidden::concealment(true)),
            targets: vec![TargetSpec {
                bind: TARGET.into(),
                count: [2, 2],
                item_filter: battlefield_unit(),
                group_constraint: Some(GroupExpr::SameZone {}),
            }],
            ..PlaySpec::default()
        },
        vec![branch(
            count_is(pair.clone(), 2),
            vec![Instruction::CallSubroutine {
                name: SWAP.into(),
                args: vec![Operand::EntitySet { value: pair }],
                bind: None,
            }],
        )],
    )?;
    card.subroutines.push(swap_might());
    Ok(())
}

fn swap_might() -> Subroutine {
    let pair = EntitySetExpr::Input { name: PAIR.into() };
    let first = EntityExpr::Register {
        name: "first".into(),
    };
    let second = EntityExpr::Register {
        name: "second".into(),
    };
    let delta = IntExpr::Register {
        name: "difference".into(),
    };
    let same_battlefield = BoolExpr::All {
        conditions: vec![
            BoolExpr::Matches {
                entity: first.clone(),
                filter: Box::new(battlefield_unit()),
            },
            BoolExpr::Matches {
                entity: second.clone(),
                filter: Box::new(FilterExpr::All {
                    filters: vec![
                        battlefield_unit(),
                        FilterExpr::Not {
                            filter: Box::new(FilterExpr::Entity {
                                entity: first.clone(),
                            }),
                        },
                    ],
                }),
            },
            BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: first.clone(),
                },
                right: ZoneExpr::EntityZone {
                    entity: second.clone(),
                },
            },
        ],
    };
    let swap = branch(
        same_battlefield,
        vec![
            // Lock the difference before either temporary adjustment is committed.
            Instruction::Bind {
                bind: "difference".into(),
                value: Operand::Int {
                    value: IntExpr::Subtract {
                        left: Box::new(might(second.clone())),
                        right: Box::new(might(first.clone())),
                    },
                },
            },
            branch(
                compare(Comparison::NotEqual {}, delta.clone(), constant(0)),
                vec![
                    adjust_might(first, delta.clone()),
                    adjust_might(
                        second,
                        IntExpr::Negate {
                            value: Box::new(delta),
                        },
                    ),
                ],
            ),
            Instruction::Return { value: None },
        ],
    );
    Subroutine {
        id: SWAP.into(),
        parameters: vec![SubroutineParameter {
            name: PAIR.into(),
            register_type: RegisterType::EntitySet,
        }],
        return_type: None,
        body: vec![Instruction::ForEach {
            entities: pair.clone(),
            bind: "first".into(),
            body: vec![Instruction::ForEach {
                entities: pair,
                bind: "second".into(),
                body: vec![swap],
            }],
        }],
    }
}

fn target_set() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn battlefield_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            },
        ],
    }
}

fn might(entity: EntityExpr) -> IntExpr {
    IntExpr::DerivedStat {
        entity,
        stat: "might".into(),
    }
}

fn count_is(entities: EntitySetExpr, count: i32) -> BoolExpr {
    compare(
        Comparison::Equal {},
        IntExpr::Count { entities },
        constant(count),
    )
}

fn compare(comparison: Comparison, left: IntExpr, right: IntExpr) -> BoolExpr {
    BoolExpr::Compare {
        comparison,
        left,
        right,
    }
}

fn branch(condition: BoolExpr, then: Vec<Instruction>) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then,
        otherwise: Vec::new(),
    }
}

fn adjust_might(target: EntityExpr, amount: IntExpr) -> Instruction {
    emit(Intent::AddModifier {
        target,
        layer: "add_might".into(),
        modifier: Box::new(Modifier::Stat {
            stat: "might".into(),
            operation: StatOperation::Add {},
            amount,
        }),
        duration: Box::new(GrantDuration::UntilEndOfTurn {}),
    })
}

fn constant(value: i32) -> IntExpr {
    IntExpr::Constant { value }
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

    fn empty(id: &str) -> CardBehaviorIR {
        CardBehaviorIR {
            card: id.into(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        }
    }

    #[test]
    fn windsinger_checks_the_pinned_plain_header_and_optional_board_target() {
        let pin = &PINS[0];
        let mut slot = LegacySlot {
            card_id: pin.card.into(),
            revision_id: pin.revision.into(),
            program_sha256: Some(pin.program.into()),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: concat!(
                "Hidden _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_\n",
                "When you play me, you may return another unit at a battlefield with 3 :rb_might: or less to its owner’s hand."
            ).into(),
            metadata: json!({
                "compiler":"reviewed_effects", "domains":["chaos"], "energy":2, "hidden":true,
                "keywords":["Hidden"], "kind":"unit", "might":1, "permanent_runtime_version":26,
                "power":0, "reviewed_effect_introduced":47, "reviewed_effect_requirements":[], "timing":"normal"
            }),
            instructions: vec![json!({"op":"RegisterAbility", "args":{
                "kind":"triggered", "event":{"kind":"play_card", "object":"source",
                "optional_on_finalize":true, "track_source_since":true, "effect_target":{
                    "exclude_source":true, "location":"battlefield", "max_might":3, "target_kind":"unit"
                }},
                "then":[{"op":"CallRule","args":{"rule":"riftbound.return_units_to_owner_hand","targets":"$target"}}]
            }})],
        };
        let gameplay = json!({
            "cost":{"energy":2,"power":null}, "stats":{"might":1,"might_bonus":null},
            "card_types":["unit"], "domains":["chaos"], "tags":[{"name":"Ionia","category":"region"}],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{}, "token_card_ids":[]
        });
        let mut card = empty(pin.card);
        assert!(lower(&slot, &gameplay, &mut card).unwrap());
        let ir = serde_json::to_value(card).unwrap();
        assert_eq!(ir["play"]["concealed"]["target_scope"], "declared");
        let trigger = &ir["effects"][0];
        assert_eq!(trigger["optional"], true);
        assert_eq!(trigger["targets"][0]["count"], json!([1, 1]));
        assert_eq!(
            trigger["targets"][0]["item_filter"]["filters"][2]["right"]["value"],
            3
        );
        assert_eq!(
            trigger["body"][0]["then"][0]["intent"]["kind"],
            "return_to_owner"
        );
        slot.instructions[0]["args"]["event"]["effect_target"]["max_might"] = json!(4);
        assert!(lower(&slot, &gameplay, &mut empty(pin.card)).is_err());
    }

    #[test]
    fn declared_swap_and_physical_death_watch_use_supported_archived_shapes() {
        let mut dict = parse_schema_dict(include_str!(
            "../../../../games/riftbound/rulesets/schema-dict.yaml"
        ))
        .unwrap();
        dict.cards.extend(PINS.iter().map(|pin| pin.card.into()));
        dict.cards.insert(GOLD.into());
        let mut swap = empty(PINS[1].card);
        switcheroo(&mut swap, "rules").unwrap();
        validate_card_ir(&dict, &swap).unwrap();
        let swap = serde_json::to_value(swap).unwrap();
        assert_eq!(swap["play"]["targets"][0]["count"], json!([2, 2]));
        assert_eq!(
            swap["play"]["targets"][0]["group_constraint"]["kind"],
            "same_zone"
        );
        assert_eq!(swap["play"]["concealed"]["target_scope"], "locked_zone");

        let mut pyke = empty(PYKE);
        pyke.play = Some(unit_play());
        pyke.effects.push(pyke_returned());
        validate_card_ir(&dict, &pyke).unwrap();
        let pyke = serde_json::to_value(pyke).unwrap();
        let ability = &pyke["effects"][0];
        assert_eq!(ability["event"]["event"], "unit_dies");
        assert_eq!(ability["event"]["player"]["kind"], "opponent");
        assert_eq!(ability["active_zones"], json!(["battlefield"]));
        assert_eq!(
            ability["usage_limit"],
            json!({
                "kind":"per_entity", "count":1, "reset":{"kind":"per_turn"}
            })
        );
        assert_eq!(ability["body"][0]["intent"]["token_card"], GOLD);
    }
}
