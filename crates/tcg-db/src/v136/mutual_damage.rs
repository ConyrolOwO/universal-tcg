//! Frozen paired spells with simultaneous damage attributed to their units.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostStage, GrantDuration, Modifier, OrderedTargetPair, PlaySpec,
        RepeatCost, StatOperation, TargetSpec, TimingOverride,
    },
    expr::{BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::{DirectedDamage, Instruction, Intent, Operand},
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

const FIRST: &str = "first";
const SECOND: &str = "second";
const FIRST_VALID: &str = "first_valid";
const SECOND_VALID: &str = "second_valid";
const EXCHANGE: &str = "3f871557d7ec62210c0330dafda5b260690b9254530a0361991a2876b003c2d8";

#[derive(Clone, Copy)]
enum Profile {
    Challenge,
    Clash,
    Duel,
    Realm,
    March,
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
        card: "riftbound:challenge",
        profile: Profile::Challenge,
        revision: "218a8e3d1dd244352732a572f51e6d234eb75191da444290fa57f4cc28e67a03",
        program: EXCHANGE,
        text: "[Action] _(Play on your turn or in showdowns.)_\nChoose a friendly unit and an enemy unit. They deal damage equal to their Mights to each other.",
    },
    Pin {
        card: "riftbound:clash-of-giants",
        profile: Profile::Clash,
        revision: "6e178542467712d690b478eb66ab9006f7c1589a20c7c32e81e650923aa8b8d0",
        program: EXCHANGE,
        text: "Choose two units. They deal damage equal to their Mights to each other.",
    },
    Pin {
        card: "riftbound:gentlemen-s-duel",
        profile: Profile::Duel,
        revision: "69326b2bd108a7de9ec3c5dd9695c439b5e4d8bb27f1313cdb54336b392317df",
        program: "967456b674bd4a59fe7131df4ffa6f276f07f850a9fe7685144c22adef55072b",
        text: "[Action] _(Play on your turn or in showdowns.)_\nGive a friendly unit +3 :rb_might: this turn. Then choose an enemy unit. They deal damage equal to their Mights to each other.",
    },
    Pin {
        card: "riftbound:realm-of-death",
        profile: Profile::Realm,
        revision: "56cf1e2553b541020855f1e85fde8deda4823764023f080d21248c0c4cdf9ded",
        program: "7e214b91568a85bb7136061d663ae2cf33830952df1432dc83cbde2c29ee179d",
        text: "Give an enemy unit −2 :rb_might: this turn and a friendly unit +2 :rb_might: this turn. They deal damage equal to their Mights to each other.",
    },
    Pin {
        card: "riftbound:marching-orders",
        profile: Profile::March,
        revision: "116518b84cc7b56e64e3023f839759b1e6f84abcd6efdb117f8919e745b05bcb",
        program: EXCHANGE,
        text: "[Action] _(Play on your turn or in showdowns.)_\n[Repeat :rb_energy_3:] _(You may pay the additional cost to repeat this spell’s effect.)_\nChoose a friendly unit anywhere and an enemy unit at a battlefield. They deal damage equal to their Mights to each other.",
    },
];

#[derive(Clone, Copy)]
enum Controller {
    Either,
    Friendly,
    Enemy,
}

#[derive(Clone, Copy)]
struct Role {
    controller: Controller,
    battlefield_only: bool,
}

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
        || slot.instructions != pin.profile.tape()
        || gameplay != &pin.profile.gameplay()
    {
        return Err(Unsupported::new(
            "spell.mutual_damage",
            "the signed targets, damage tape, or effective gameplay differs from the audited profile",
        ));
    }

    let role_filters = pin.profile.roles().map(Role::filter);
    let targets = [FIRST, SECOND]
        .into_iter()
        .zip(role_filters.iter())
        .map(|(bind, filter)| TargetSpec {
            bind: bind.into(),
            count: [1, 1],
            item_filter: filter.clone(),
            group_constraint: None,
        })
        .collect();
    let play = PlaySpec {
        targets,
        ordered_pair: Some(OrderedTargetPair {
            first: FIRST.into(),
            second: SECOND.into(),
            distinct_locations: false,
            same_controller: false,
            same_location: false,
        }),
        repeat_costs: pin.profile.repeat().into_iter().collect(),
        ..PlaySpec::default()
    };
    let timing = if pin.profile.action() {
        TimingOverride::Named {
            timing: "action".into(),
        }
    } else {
        TimingOverride::Inherit {}
    };
    install_hand_resolution(card, "rules", timing, play, pin.profile.body(role_filters))?;
    Ok(true)
}

impl Profile {
    fn identity(self) -> (&'static [&'static str], u8, u8) {
        match self {
            Self::Challenge => (&["body"], 2, 1),
            Self::Clash => (&["body"], 6, 2),
            Self::Duel => (&["body"], 6, 1),
            Self::Realm => (&["fury", "order"], 2, 1),
            Self::March => (&["body"], 3, 0),
        }
    }

    fn action(self) -> bool {
        matches!(self, Self::Challenge | Self::Duel | Self::March)
    }

    fn roles(self) -> [Role; 2] {
        use Controller::{Either, Enemy, Friendly};
        let board = |controller| Role {
            controller,
            battlefield_only: false,
        };
        match self {
            Self::Clash => [board(Either), board(Either)],
            Self::Realm => [board(Enemy), board(Friendly)],
            Self::March => [
                board(Friendly),
                Role {
                    controller: Enemy,
                    battlefield_only: true,
                },
            ],
            Self::Challenge | Self::Duel => [board(Friendly), board(Enemy)],
        }
    }

    fn modifiers(self) -> &'static [(&'static str, i32)] {
        match self {
            Self::Duel => &[(FIRST, 3)],
            Self::Realm => &[(FIRST, -2), (SECOND, 2)],
            Self::Challenge | Self::Clash | Self::March => &[],
        }
    }

    fn repeat(self) -> Option<RepeatCost> {
        matches!(self, Self::March).then(|| RepeatCost {
            id: "repeat".into(),
            cost: CostBundle {
                stages: vec![CostStage {
                    payments: vec![Cost::Resource {
                        payer: None,
                        resource: "energy".into(),
                        amount: integer(3),
                    }],
                }],
            },
            max_repetitions: 1,
            condition: None,
            extra_mode_selections: 0,
            extra_resolutions: 1,
        })
    }

    fn metadata(self) -> Value {
        let (domains, energy, power) = self.identity();
        let keywords: &[&str] = match self {
            Self::March => &["Action", "Repeat"],
            Self::Challenge | Self::Duel => &["Action"],
            Self::Clash | Self::Realm => &[],
        };
        let [first, second] = self.roles().map(Role::legacy_filter);
        let mut metadata = json!({"compiler":"paired_targets","domains":domains,"energy":energy,
            "hidden":false,"keywords":keywords,"kind":"spell","power":power,"spell_runtime_version":15,
            "pair_targets":{"first":first,"second":second},
            "timing":if self.action() {"action"} else {"normal"}});
        if matches!(self, Self::March) {
            metadata["repeat_cost"] = json!({"energy":3,"power":0});
        }
        metadata
    }

    fn gameplay(self) -> Value {
        let (domains, energy, power) = self.identity();
        let mut payload = json!({"card_types":["spell"],"domains":domains,
            "cost":{"energy":energy,"power":(power > 0).then_some(power)},
            "stats":{"might":null,"might_bonus":null},
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]});
        if self.action() {
            let mut keywords = vec![json!({"name":"Action","source_listed":true,
                "is_cost_keyword":false,"is_card_modifier":false,
                "occurrences":[{"slot":"rules","argument":"","parameters":null}]})];
            if matches!(self, Self::March) {
                keywords.push(json!({"name":"Repeat","source_listed":true,
                    "is_cost_keyword":true,"is_card_modifier":false,
                    "occurrences":[{"slot":"rules","argument":":rb_energy_3:","parameters":{
                        "kind":"cost","energy":3,"power_symbols":[]}}]}));
            }
            payload["keywords"] = json!(keywords);
        }
        if matches!(self, Self::Realm) {
            payload["super_types"] = json!(["signature"]);
            payload["tags"] = json!([{"name":"Mordekaiser","category":null}]);
        }
        payload
    }

    fn tape(self) -> Vec<Value> {
        let mut body: Vec<_> = self
            .modifiers()
            .iter()
            .map(|&(role, delta)| {
                json!({"op":"ModifyStat","args":{"targets":format!("${role}"),"delta":delta,
                    "duration":"end_of_turn","stat":"might"}})
            })
            .collect();
        body.push(
            json!({"op":"CallRule","args":{"action":"exchange_might_damage",
            "rule":"riftbound.paired_units"}}),
        );
        body
    }

    fn body(self, [first, second]: [FilterExpr; 2]) -> Vec<Instruction> {
        let first = valid(FIRST, first);
        let second = valid(SECOND, second);
        if self.modifiers().is_empty() {
            return vec![when(vec![first, second], exchange())];
        }
        // Lock each role's validity before any prefix. A surviving role
        // receives its modifier even if the other role is invalid.
        let mut body = vec![
            bind_valid(FIRST_VALID, first),
            bind_valid(SECOND_VALID, second),
        ];
        for &(role, delta) in self.modifiers() {
            let guard = if role == FIRST {
                FIRST_VALID
            } else {
                SECOND_VALID
            };
            body.push(when(
                vec![registered(guard)],
                Intent::AddModifier {
                    target: target(role),
                    layer: "add_might".into(),
                    modifier: Box::new(Modifier::Stat {
                        stat: "might".into(),
                        operation: StatOperation::Add {},
                        amount: integer(delta),
                    }),
                    duration: Box::new(GrantDuration::UntilEndOfTurn {}),
                },
            ));
        }
        // The exchange only needs those same roles to remain board units.
        // The VM reads both effective values before making one host call.
        body.push(when(
            vec![
                registered(FIRST_VALID),
                registered(SECOND_VALID),
                valid(FIRST, board_unit(false)),
                valid(SECOND, board_unit(false)),
            ],
            exchange(),
        ));
        body
    }
}

impl Role {
    fn legacy_filter(self) -> Value {
        let mut filter = json!({"target_kind":"unit"});
        match self.controller {
            Controller::Either => {}
            Controller::Friendly => filter["controller"] = json!("actor"),
            Controller::Enemy => filter["controller"] = json!("enemy"),
        }
        if self.battlefield_only {
            filter["location"] = json!("battlefield");
        }
        filter
    }

    fn filter(self) -> FilterExpr {
        let board = board_unit(self.battlefield_only);
        let friendly = FilterExpr::ControlledBy {
            player: PlayerExpr::Actor {},
        };
        let controller = match self.controller {
            Controller::Either => return board,
            Controller::Friendly => friendly,
            Controller::Enemy => FilterExpr::Not {
                filter: Box::new(friendly),
            },
        };
        FilterExpr::All {
            filters: vec![board, controller],
        }
    }
}

fn board_unit(battlefield_only: bool) -> FilterExpr {
    let field = FilterExpr::ZoneKind {
        zone: "battlefield".into(),
    };
    let location = if battlefield_only {
        field
    } else {
        FilterExpr::AnyOf {
            filters: vec![
                FilterExpr::ZoneKind {
                    zone: "base".into(),
                },
                field,
            ],
        }
    };
    FilterExpr::All {
        filters: vec![
            FilterExpr::CardType {
                card_type: "unit".into(),
            },
            location,
        ],
    }
}

fn valid(role: &str, filter: FilterExpr) -> BoolExpr {
    BoolExpr::All {
        conditions: vec![
            BoolExpr::Compare {
                comparison: Comparison::Equal {},
                left: IntExpr::Count {
                    entities: EntitySetExpr::Target { bind: role.into() },
                },
                right: integer(1),
            },
            BoolExpr::Matches {
                entity: target(role),
                filter: Box::new(filter),
            },
        ],
    }
}

fn when(conditions: Vec<BoolExpr>, intent: Intent) -> Instruction {
    Instruction::Branch {
        condition: Box::new(BoolExpr::All { conditions }),
        then: vec![Instruction::EmitIntent {
            intent: Box::new(intent),
            bind: None,
        }],
        otherwise: Vec::new(),
    }
}

fn bind_valid(bind: &str, value: BoolExpr) -> Instruction {
    Instruction::Bind {
        bind: bind.into(),
        value: Operand::Bool { value },
    }
}

fn registered(name: &str) -> BoolExpr {
    BoolExpr::Register { name: name.into() }
}

fn exchange() -> Intent {
    Intent::DealDamageBatch {
        hits: [(FIRST, SECOND), (SECOND, FIRST)]
            .into_iter()
            .map(|(source, destination)| DirectedDamage {
                source: target(source),
                target: target(destination),
                amount: IntExpr::Max {
                    left: Box::new(integer(0)),
                    right: Box::new(IntExpr::DerivedStat {
                        entity: target(source),
                        stat: "might".into(),
                    }),
                },
            })
            .collect(),
    }
}

fn target(bind: &str) -> EntityExpr {
    EntityExpr::Target { bind: bind.into() }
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
                instructions: pin.profile.tape(),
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
    fn reciprocal_attempts_share_one_command_and_use_effective_might_of_each_named_source() {
        for pin in PINS {
            let (slot, mut card) = fixture(pin);
            assert!(lower(&slot, &pin.profile.gameplay(), &mut card).unwrap());
            let encoded = serde_json::to_value(card).unwrap();
            assert_eq!(
                encoded["play"]["ordered_pair"],
                json!({"first":FIRST,"second":SECOND})
            );
            let body = encoded["effects"][0]["body"].as_array().unwrap();
            let intent = &body.last().unwrap()["then"][0]["intent"];
            assert_eq!(intent["kind"], "deal_damage_batch");
            assert_eq!(intent["hits"].as_array().unwrap().len(), 2);
            for (index, (source, destination)) in
                [(FIRST, SECOND), (SECOND, FIRST)].into_iter().enumerate()
            {
                let hit = &intent["hits"][index];
                assert_eq!(hit["source"], json!({"kind":"target","bind":source}));
                assert_eq!(hit["target"], json!({"kind":"target","bind":destination}));
                assert_eq!(
                    hit["amount"],
                    json!({"kind":"max","left":{"kind":"constant","value":0},
                    "right":{"kind":"derived_stat","stat":"might","entity":{"kind":"target","bind":source}}})
                );
            }
        }
    }

    #[test]
    fn realm_keeps_independent_prefixes_and_march_adds_one_paid_execution() {
        let (slot, mut realm) = fixture(&PINS[3]);
        assert!(lower(&slot, &Profile::Realm.gameplay(), &mut realm).unwrap());
        let realm = serde_json::to_value(realm).unwrap();
        let body = &realm["effects"][0]["body"];
        assert_eq!(body[0]["bind"], FIRST_VALID);
        assert_eq!(body[1]["bind"], SECOND_VALID);
        assert_eq!(
            body[2]["condition"]["conditions"],
            json!([{"kind":"register","name":FIRST_VALID}])
        );
        assert_eq!(
            body[2]["then"][0]["intent"]["modifier"]["amount"]["value"],
            -2
        );
        assert_eq!(
            body[3]["condition"]["conditions"],
            json!([{"kind":"register","name":SECOND_VALID}])
        );
        assert_eq!(
            body[3]["then"][0]["intent"]["modifier"]["amount"]["value"],
            2
        );

        let (slot, mut march) = fixture(&PINS[4]);
        assert!(lower(&slot, &Profile::March.gameplay(), &mut march).unwrap());
        let march = serde_json::to_value(march).unwrap();
        let repeat = &march["play"]["repeat_costs"][0];
        assert_eq!(repeat["max_repetitions"], 1);
        assert_eq!(repeat["extra_resolutions"], 1);
        assert_eq!(
            repeat["cost"]["stages"][0]["payments"][0]["amount"]["value"],
            3
        );
        assert_eq!(
            march["play"]["targets"][1]["item_filter"]["filters"][0]["filters"][1]["zone"],
            "battlefield"
        );
    }

    #[test]
    fn a_different_profile_or_partial_tape_cannot_activate_the_lowering() {
        let (mut slot, mut card) = fixture(&PINS[3]);
        slot.instructions.remove(1);
        assert!(lower(&slot, &Profile::Realm.gameplay(), &mut card).is_err());
        slot.instructions = Profile::Realm.tape();
        slot.metadata["pair_targets"]["first"]["controller"] = json!("actor");
        assert!(lower(&slot, &Profile::Realm.gameplay(), &mut card).is_err());
        assert!(card.play.is_none());
    }
}
