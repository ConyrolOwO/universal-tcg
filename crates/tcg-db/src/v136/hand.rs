//! 旧 V136 单张手牌弃置的精确转译。

use serde_json::{Map, Value};

use crate::ir::{
    expr::{BoolExpr, Comparison, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent, MoveReason, Placement, SelectionVisibility},
};

use super::Unsupported;

const RULE: &str = "riftbound.discard_from_hand";
const SELECTED: &str = "discarded_card";

pub(super) fn lower_discard_from_hand(
    args: &Map<String, Value>,
) -> Result<Instruction, Unsupported> {
    if args.len() != 3 || args.get("rule").and_then(Value::as_str) != Some(RULE) {
        return Err(Unsupported::new(
            RULE,
            "expected only rule, player and count",
        ));
    }
    if args.get("player").and_then(Value::as_str) != Some("actor")
        || args.get("count").and_then(Value::as_u64) != Some(1)
    {
        return Err(Unsupported::new(
            RULE,
            "expected a mandatory discard of one card by the actor",
        ));
    }

    let hand = FilterExpr::InZone {
        zone: ZoneExpr::Owned {
            zone: "hand".into(),
            owner: PlayerExpr::Actor {},
        },
    };
    Ok(Instruction::Branch {
        // V136 opens its mandatory ballot only when at least one hand card exists.
        condition: Box::new(BoolExpr::Compare {
            comparison: Comparison::GreaterOrEqual {},
            left: IntExpr::Count {
                entities: EntitySetExpr::Matching {
                    filter: Box::new(hand.clone()),
                },
            },
            right: IntExpr::Constant { value: 1 },
        }),
        then: vec![
            Instruction::SelectCards {
                player: PlayerExpr::Actor {},
                filter: Box::new(hand),
                count: [1, 1],
                group_constraint: None,
                visibility: SelectionVisibility::PrivateSearch,
                ordered: false,
                bind: SELECTED.into(),
            },
            Instruction::EmitIntent {
                intent: Box::new(Intent::Move {
                    cards: EntitySetExpr::Register {
                        name: SELECTED.into(),
                    },
                    to: ZoneExpr::Owned {
                        zone: "trash".into(),
                        owner: PlayerExpr::Actor {},
                    },
                    position: Some(Placement::Bottom),
                    reason: Some(MoveReason::Discard),
                    preserve_orientation: true,
                }),
                bind: None,
            },
        ],
        otherwise: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn lowers_an_optional_window_for_a_mandatory_private_single_discard() {
        let args = json!({"rule": RULE, "player": "actor", "count": 1});
        let Instruction::Branch {
            condition,
            then,
            otherwise,
        } = lower_discard_from_hand(args.as_object().unwrap()).unwrap()
        else {
            panic!("discard requires an empty-hand branch");
        };
        assert!(otherwise.is_empty());
        let hand = FilterExpr::InZone {
            zone: ZoneExpr::Owned {
                zone: "hand".into(),
                owner: PlayerExpr::Actor {},
            },
        };
        let BoolExpr::Compare {
            comparison: Comparison::GreaterOrEqual {},
            left:
                IntExpr::Count {
                    entities: EntitySetExpr::Matching { filter },
                },
            right: IntExpr::Constant { value: 1 },
        } = condition.as_ref()
        else {
            panic!("expected the full actor hand guard");
        };
        assert_eq!(filter.as_ref(), &hand);

        let [
            Instruction::SelectCards {
                player: PlayerExpr::Actor {},
                filter,
                count: [1, 1],
                group_constraint: None,
                visibility: SelectionVisibility::PrivateSearch,
                ordered: false,
                bind,
            },
            Instruction::EmitIntent { intent, bind: None },
        ] = then.as_slice()
        else {
            panic!("expected one private set choice followed by its move");
        };
        assert_eq!(filter.as_ref(), &hand);
        let Intent::Move {
            cards: EntitySetExpr::Register { name },
            to:
                ZoneExpr::Owned {
                    zone,
                    owner: PlayerExpr::Actor {},
                },
            position: Some(Placement::Bottom),
            reason: Some(MoveReason::Discard),
            preserve_orientation: true,
        } = intent.as_ref()
        else {
            panic!("expected a discard into the actor's trash");
        };
        assert_eq!(name, bind);
        assert_eq!(zone, "trash");
    }

    #[test]
    fn rejects_invalid_counts_players_and_additional_selection_parameters() {
        for args in [
            json!({"rule": RULE, "player": "actor"}),
            json!({"rule": RULE, "player": "opponent", "count": 1}),
            json!({"rule": RULE, "player": "actor", "count": 0}),
            json!({"rule": RULE, "player": "actor", "count": 2}),
            json!({"rule": RULE, "player": "actor", "count": -1}),
            json!({"rule": RULE, "player": "actor", "count": 1.0}),
            json!({"rule": RULE, "player": "actor", "count": "1"}),
            json!({"rule": RULE, "player": "actor", "count": 1, "filter": {"kind": "unit"}}),
            json!({"rule": "discard_another_way", "player": "actor", "count": 1}),
        ] {
            assert!(
                lower_discard_from_hand(args.as_object().unwrap()).is_err(),
                "accepted {args}"
            );
        }
    }
}
