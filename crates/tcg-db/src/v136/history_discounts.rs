//! Frozen V136 play prices that read the current turn's committed history.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CostOverride, GrantDuration, Modifier, PlayGrant, PlaySpec, ResourceDiscount,
        StatOperation, TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const TARGET: &str = "target";
const NOOP: &str = "d0fffe79650c8321546170510915941ff42cd1da97e2e1d10a594e37e5a8f28e";

#[derive(Clone, Copy)]
enum Profile {
    BatteringRam,
    BloodscentSwarm,
    HoldEm,
    SpoilsOfWar,
}

struct Pin {
    card: &'static str,
    profile: Profile,
    revision: &'static str,
    program: &'static str,
    text: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:battering-ram",
        profile: Profile::BatteringRam,
        revision: "db8e3b16baa979e205da7ef7bf26135c91bd735077ded3256f4ae04f04370d00",
        program: NOOP,
        text: "I cost :rb_energy_1: less for each card you’ve played this turn, to a minimum of :rb_energy_1:.",
    },
    Pin {
        card: "riftbound:bloodscent-swarm",
        profile: Profile::BloodscentSwarm,
        revision: "e390033678924154c44032831c2c07082534c89196871db89cb82003f3abd125",
        program: NOOP,
        text: "I cost :rb_energy_2: less for each battlefield you’ve conquered this turn.",
    },
    Pin {
        card: "riftbound:hold-em",
        profile: Profile::HoldEm,
        revision: "84e3be08aee38157a343f9f19594f7e060f4c08a5ea9605b5027f2e6d0ebf9eb",
        program: "b8386e9823190a2cb9f9124df33d1eb7660085241ecaf79388a0222fcafbf138",
        text: "[Action] _(Play on your turn or in showdowns.)_\nThis costs :rb_energy_2: less if you’ve played a unit or gear to a battlefield this turn.\nGive a unit +3 :rb_might: this turn.",
    },
    Pin {
        card: "riftbound:spoils-of-war",
        profile: Profile::SpoilsOfWar,
        revision: "57bb8f1b81f3976371255e3798fde591739e504b340180f2b65e19154db8cc56",
        program: "bdf1606dc28f52de5f733629cd0a65ee0834b6645a6b263cd9dffddbb2a0f541",
        text: "[Reaction] _(Play any time, even before spells and abilities resolve.)_\nIf an enemy unit has died this turn, this costs :rb_energy_2: less.\nDraw 2.",
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(false);
    };
    if card.card != pin.card
        || slot.slot != "rules"
        || slot.status != "executable"
        || slot.revision_id != pin.revision
        || slot.program_sha256.as_deref() != Some(pin.program)
        || slot.source_text != pin.text
        || slot.metadata != pin.profile.metadata()
        || slot.instructions != [pin.profile.legacy_body()]
        || gameplay != &pin.profile.gameplay()
    {
        return Err(Unsupported::new(
            "play.history_discount",
            "the signed discount or effective gameplay differs from the audited profile",
        ));
    }
    let price = CostOverride::Discount {
        adjustments: vec![pin.profile.adjustment()],
    };
    match pin.profile {
        Profile::BatteringRam | Profile::BloodscentSwarm => {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    "play.history_discount",
                    "a preceding source slot already declared play",
                ));
            }
            card.play = Some(unit_play(price));
        }
        Profile::HoldEm | Profile::SpoilsOfWar => {
            let (targets, body) = pin.profile.spell_body();
            install_hand_resolution(
                card,
                "rules",
                TimingOverride::Named {
                    timing: pin.profile.timing().into(),
                },
                PlaySpec {
                    targets,
                    ..PlaySpec::default()
                },
                vec![body],
            )?;
            card.play
                .as_mut()
                .and_then(|play| play.default.as_mut())
                .expect("installed ordinary hand grant")
                .cost_override = price;
        }
    }
    Ok(true)
}

impl Profile {
    fn identity(self) -> (&'static str, &'static str, u8, u8, Option<u8>) {
        match self {
            Self::BatteringRam => ("unit", "fury", 5, 0, Some(5)),
            Self::BloodscentSwarm => ("unit", "body", 8, 2, Some(8)),
            Self::HoldEm => ("spell", "body", 3, 0, None),
            Self::SpoilsOfWar => ("spell", "body", 4, 1, None),
        }
    }

    fn keyword(self) -> Option<&'static str> {
        match self {
            Self::BatteringRam | Self::BloodscentSwarm => None,
            Self::HoldEm => Some("Action"),
            Self::SpoilsOfWar => Some("Reaction"),
        }
    }

    fn timing(self) -> &'static str {
        match self {
            Self::BatteringRam | Self::BloodscentSwarm => "normal",
            Self::HoldEm => "action",
            Self::SpoilsOfWar => "reaction",
        }
    }

    fn metrics(self) -> (&'static str, &'static str) {
        match self {
            Self::BatteringRam => ("finalized_cards_this_turn", "turn_played_card_type_entries"),
            Self::BloodscentSwarm => (
                "conquered_battlefields_this_turn",
                "turn_conquered_battlefields",
            ),
            Self::HoldEm => (
                "battlefield_unit_or_gear_plays_this_turn",
                "turn_played_to_battlefield",
            ),
            Self::SpoilsOfWar => (
                "enemy_unit_deaths_this_turn",
                "turn_opposing_units_to_trash",
            ),
        }
    }

    fn metadata(self) -> Value {
        let (kind, domain, energy, power, might) = self.identity();
        let (metric, _) = self.metrics();
        let discount = match self {
            Self::BatteringRam => json!({"metric":metric,"per":1,"minimum":1}),
            Self::BloodscentSwarm => json!({"metric":metric,"per":2}),
            Self::HoldEm | Self::SpoilsOfWar => {
                json!({"metric":metric,"tiers":[{"at_least":1,"reduction":2}]})
            }
        };
        let keywords: Vec<_> = self.keyword().into_iter().collect();
        let mut metadata = json!({"compiler":"play_energy_discount","kind":kind,"domains":[domain],
            "energy":energy,"power":power,"hidden":false,"keywords":keywords,
            "timing":self.timing(),"play_energy_discount":discount});
        match self {
            Self::BatteringRam | Self::BloodscentSwarm => {
                metadata["permanent_runtime_version"] = json!(23);
                metadata["might"] = json!(might);
            }
            Self::HoldEm => {
                metadata["compiler"] = json!("contextual_energy_declaration");
                metadata["spell_runtime_version"] = json!(23);
                metadata["contextual_energy_declaration"] = json!({"discount_metric":metric,"actions":[{"operation":"modify_target_might","delta":3}]});
                metadata["target_count"] = json!([1, 1]);
                metadata["target_filter"] = json!({"target_kind":"unit"});
            }
            Self::SpoilsOfWar => metadata["spell_runtime_version"] = json!(21),
        }
        metadata
    }

    fn gameplay(self) -> Value {
        let (kind, domain, energy, power, might) = self.identity();
        let mut payload = json!({"card_types":[kind],"domains":[domain],
            "cost":{"energy":energy,"power":(power > 0).then_some(power)},
            "stats":{"might":might,"might_bonus":null},
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]});
        if let Some(keyword) = self.keyword() {
            payload["keywords"] = json!([{"name":keyword,"source_listed":true,
                "is_cost_keyword":false,"is_card_modifier":false,
                "occurrences":[{"slot":"rules","argument":"","parameters":null}]}]);
        }
        match self {
            Self::BatteringRam => {
                payload["tags"] = json!([{"name":"Noxus","category":"region"},
                    {"name":"Trifarian","category":null}]);
            }
            Self::BloodscentSwarm => {
                payload["tags"] = json!([{"name":"Shurima","category":"region"}]);
            }
            Self::HoldEm | Self::SpoilsOfWar => {}
        }
        payload
    }

    fn legacy_body(self) -> Value {
        match self {
            Self::BatteringRam | Self::BloodscentSwarm => json!({"op":"NoOp","args":{}}),
            Self::HoldEm => json!({"op":"ModifyStat","args":{"delta":3,
                "duration":"end_of_turn","stat":"might","targets":"$target"}}),
            Self::SpoilsOfWar => json!({"op":"Draw","args":{"player":"actor","count":2}}),
        }
    }

    fn adjustment(self) -> ResourceDiscount {
        let (_, metric) = self.metrics();
        let value = IntExpr::PlayerMetric {
            player: PlayerExpr::Actor {},
            metric: metric.into(),
        };
        let amount = match self {
            Self::BatteringRam => value,
            Self::BloodscentSwarm => IntExpr::Multiply {
                left: Box::new(value),
                right: Box::new(integer(2)),
            },
            Self::HoldEm | Self::SpoilsOfWar => IntExpr::If {
                condition: Box::new(BoolExpr::Compare {
                    comparison: Comparison::GreaterOrEqual {},
                    left: value,
                    right: integer(1),
                }),
                then: Box::new(integer(2)),
                otherwise: Box::new(integer(0)),
            },
        };
        ResourceDiscount {
            resource: "energy".into(),
            amount,
            floor: matches!(self, Self::BatteringRam).then_some(1),
        }
    }

    fn spell_body(self) -> (Vec<TargetSpec>, Instruction) {
        if matches!(self, Self::SpoilsOfWar) {
            return (
                Vec::new(),
                emit(Intent::Draw {
                    player: PlayerExpr::Actor {},
                    count: integer(2),
                }),
            );
        }
        let target = EntityExpr::Target {
            bind: TARGET.into(),
        };
        let filter = FilterExpr::All {
            filters: vec![
                FilterExpr::CardType {
                    card_type: "unit".into(),
                },
                FilterExpr::AnyOf {
                    filters: ["base", "battlefield"]
                        .into_iter()
                        .map(|zone| FilterExpr::ZoneKind { zone: zone.into() })
                        .collect(),
                },
            ],
        };
        (
            vec![TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter: filter.clone(),
                group_constraint: None,
            }],
            Instruction::Branch {
                condition: Box::new(BoolExpr::All {
                    conditions: vec![
                        BoolExpr::Compare {
                            comparison: Comparison::Equal {},
                            left: IntExpr::Count {
                                entities: EntitySetExpr::Target {
                                    bind: TARGET.into(),
                                },
                            },
                            right: integer(1),
                        },
                        BoolExpr::Matches {
                            entity: target.clone(),
                            filter: Box::new(filter),
                        },
                    ],
                }),
                then: vec![emit(Intent::AddModifier {
                    target,
                    layer: "add_might".into(),
                    modifier: Box::new(Modifier::Stat {
                        stat: "might".into(),
                        operation: StatOperation::Add {},
                        amount: integer(3),
                    }),
                    duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                })],
                otherwise: Vec::new(),
            },
        )
    }
}

fn unit_play(price: CostOverride) -> PlaySpec {
    let origins = ["hand", "champion"];
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: origins.map(String::from).to_vec(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: price,
            condition: Some(BoolExpr::Any {
                conditions: origins
                    .into_iter()
                    .map(|zone| BoolExpr::ZoneEquals {
                        left: ZoneExpr::EntityZone {
                            entity: EntityExpr::SelfEntity {},
                        },
                        right: ZoneExpr::Owned {
                            zone: zone.into(),
                            owner: PlayerExpr::Actor {},
                        },
                    })
                    .collect(),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        ..PlaySpec::default()
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(pin: &Pin) -> (LegacySlot, CardBehaviorIR) {
        (
            LegacySlot {
                card_id: pin.card.into(),
                instructions: vec![pin.profile.legacy_body()],
                metadata: pin.profile.metadata(),
                program_sha256: Some(pin.program.into()),
                revision_id: pin.revision.into(),
                slot: "rules".into(),
                source_text: pin.text.into(),
                status: "executable".into(),
            },
            serde_json::from_value(json!({"card":pin.card})).unwrap(),
        )
    }

    #[test]
    fn discounts_read_only_the_audited_history_and_preserve_the_single_native_floor() {
        for pin in PINS {
            let (slot, mut card) = fixture(pin);
            assert!(lower(&slot, &pin.profile.gameplay(), &mut card).unwrap());
            let card = serde_json::to_value(card).unwrap();
            let adjustment = &card["play"]["default"]["cost_override"]["adjustments"][0];
            assert_eq!(adjustment["resource"], "energy");
            let metric = json!({"kind":"player_metric","player":{"kind":"actor"},
                "metric":pin.profile.metrics().1});
            let amount = &adjustment["amount"];
            match pin.profile {
                Profile::BatteringRam => {
                    assert_eq!(adjustment["floor"], 1);
                    assert_eq!(amount, &metric);
                }
                Profile::BloodscentSwarm => {
                    assert!(adjustment.get("floor").is_none());
                    assert_eq!(amount["kind"], "multiply");
                    assert_eq!(amount["left"], metric);
                    assert_eq!(amount["right"]["value"], 2);
                }
                Profile::HoldEm | Profile::SpoilsOfWar => {
                    assert!(adjustment.get("floor").is_none());
                    assert_eq!(amount["kind"], "if");
                    assert_eq!(amount["condition"]["left"], metric);
                    assert_eq!(amount["condition"]["right"]["value"], 1);
                    assert_eq!(amount["then"]["value"], 2);
                    assert_eq!(amount["else"]["value"], 0);
                }
            }
        }
    }

    #[test]
    fn spell_resolution_is_preserved_and_altered_rules_fail_closed() {
        let (mut hold, mut hold_card) = fixture(&PINS[2]);
        hold.metadata["target_filter"]["controller"] = json!("actor");
        assert!(lower(&hold, &Profile::HoldEm.gameplay(), &mut hold_card).is_err());
        hold.metadata = Profile::HoldEm.metadata();
        assert!(lower(&hold, &Profile::HoldEm.gameplay(), &mut hold_card).unwrap());
        let hold_card = serde_json::to_value(hold_card).unwrap();
        assert_eq!(hold_card["play"]["targets"][0]["count"], json!([1, 1]));
        assert_eq!(
            hold_card["effects"][0]["body"][0]["then"][0]["intent"]["modifier"]["amount"]["value"],
            3
        );

        let (mut spoils, mut spoils_card) = fixture(&PINS[3]);
        spoils.instructions[0]["args"]["count"] = json!(1);
        assert!(lower(&spoils, &Profile::SpoilsOfWar.gameplay(), &mut spoils_card).is_err());
        spoils.instructions = vec![Profile::SpoilsOfWar.legacy_body()];
        assert!(lower(&spoils, &Profile::SpoilsOfWar.gameplay(), &mut spoils_card).unwrap());
        let spoils_card = serde_json::to_value(spoils_card).unwrap();
        assert_eq!(
            spoils_card["effects"][0]["body"][0]["intent"]["count"]["value"],
            2
        );
    }
}
