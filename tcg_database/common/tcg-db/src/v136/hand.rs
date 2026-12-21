//! 旧 V136 少量手牌弃置的精确转译。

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
    let count = args.get("count").and_then(Value::as_u64);
    if args.get("player").and_then(Value::as_str) != Some("actor") || !matches!(count, Some(1 | 2))
    {
        return Err(Unsupported::new(
            RULE,
            "expected a mandatory discard of one or two cards by the actor",
        ));
    }

    let hand_zone = ZoneExpr::Owned {
        zone: "hand".into(),
        owner: PlayerExpr::Actor {},
    };
    let hand = FilterExpr::InZone {
        zone: hand_zone.clone(),
    };
    let selected = EntitySetExpr::Register {
        name: SELECTED.into(),
    };
    let select_one = Instruction::Branch {
        condition: Box::new(hand_count_at_least(&hand, 1)),
        then: discard(&hand, 1, selected.clone()),
        otherwise: Vec::new(),
    };
    if count == Some(1) {
        return Ok(select_one);
    }

    // The ballot is an unordered set. The move submits one batch in current
    // hand order regardless of the order in which the player sent its members.
    let in_hand_order = EntitySetExpr::ZoneMembers {
        zone: hand_zone,
        filter: Box::new(FilterExpr::InSet { entities: selected }),
    };
    Ok(Instruction::Branch {
        condition: Box::new(hand_count_at_least(&hand, 2)),
        then: discard(&hand, 2, in_hand_order),
        otherwise: vec![select_one],
    })
}

fn hand_count_at_least(filter: &FilterExpr, minimum: i32) -> BoolExpr {
    BoolExpr::Compare {
        comparison: Comparison::GreaterOrEqual {},
        left: IntExpr::Count {
            entities: EntitySetExpr::Matching {
                filter: Box::new(filter.clone()),
            },
        },
        right: IntExpr::Constant { value: minimum },
    }
}

fn discard(hand: &FilterExpr, count: u16, cards: EntitySetExpr) -> Vec<Instruction> {
    vec![
        Instruction::SelectCards {
            player: PlayerExpr::Actor {},
            filter: Box::new(hand.clone()),
            count: [count, count],
            group_constraint: None,
            visibility: SelectionVisibility::PrivateSearch,
            ordered: false,
            bind: SELECTED.into(),
        },
        Instruction::EmitIntent {
            intent: Box::new(Intent::Move {
                cards,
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
    ]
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
    fn two_card_discard_caps_its_required_set_and_submits_it_in_hand_order() {
        let args = json!({"rule": RULE, "player": "actor", "count": 2});
        let branch = lower_discard_from_hand(args.as_object().unwrap()).unwrap();
        let encoded = serde_json::to_value(branch).unwrap();
        let hand = json!({"kind":"owned", "zone":"hand", "owner":{"kind":"actor"}});
        let both = &encoded["then"];
        let fallback = &encoded["else"][0];
        assert_eq!(encoded["condition"]["right"]["value"], 2);
        assert_eq!(fallback["condition"]["right"]["value"], 1);
        assert_eq!(fallback["else"], json!([]));

        for (body, count) in [(both, json!([2, 2])), (&fallback["then"], json!([1, 1]))] {
            assert_eq!(body.as_array().unwrap().len(), 2);
            assert_eq!(body[0]["op"], "select_cards");
            assert_eq!(body[0]["count"], count);
            assert_eq!(body[0]["visibility"], "private_search");
            assert!(body[0].get("ordered").is_none());
            assert_eq!(body[0]["filter"]["zone"], hand);
            assert_eq!(body[1]["intent"]["kind"], "move");
            assert_eq!(body[1]["intent"]["reason"], "discard");
            assert_eq!(body[1]["intent"]["position"], "bottom");
        }
        assert_eq!(
            both[1]["intent"]["cards"],
            json!({
                "kind":"zone_members", "zone":hand, "filter":{
                    "kind":"in_set", "entities":{"kind":"register", "name":SELECTED}
                }
            })
        );
    }

    #[test]
    fn rejects_invalid_counts_players_and_additional_selection_parameters() {
        for args in [
            json!({"rule": RULE, "player": "actor"}),
            json!({"rule": RULE, "player": "opponent", "count": 1}),
            json!({"rule": RULE, "player": "actor", "count": 0}),
            json!({"rule": RULE, "player": "actor", "count": 3}),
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
