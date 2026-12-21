//! V136 单张私密顶牌查看和留顶或置底选择。

use serde_json::{Map, Value};

use crate::ir::{
    expr::{PlayerExpr, ZoneExpr},
    instructions::{Instruction, Intent},
};

use super::Unsupported;

const RULE: &str = "riftbound.predict";

pub(super) fn lower_predict(args: &Map<String, Value>) -> Result<Instruction, Unsupported> {
    if args.len() != 2
        || args.get("rule").and_then(Value::as_str) != Some(RULE)
        || args.get("player").and_then(Value::as_str) != Some("actor")
    {
        return Err(Unsupported::new(
            RULE,
            "expected one private top-card inspection by the resolving actor",
        ));
    }
    Ok(Instruction::EmitIntent {
        intent: Box::new(Intent::InspectTop {
            player: PlayerExpr::Actor {},
            zone: ZoneExpr::Owned {
                zone: "deck".into(),
                owner: PlayerExpr::Actor {},
            },
        }),
        bind: None,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn lowers_only_the_exact_private_single_card_rule() {
        let exact = json!({"rule": RULE, "player": "actor"});
        let Instruction::EmitIntent { intent, bind: None } =
            lower_predict(exact.as_object().unwrap()).unwrap()
        else {
            panic!("expected a private, unbound inspection intent");
        };
        assert!(matches!(
            intent.as_ref(),
            Intent::InspectTop {
                player: PlayerExpr::Actor {},
                zone: ZoneExpr::Owned {
                    zone,
                    owner: PlayerExpr::Actor {},
                },
            } if zone == "deck"
        ));
        for args in [
            json!({"rule": RULE}),
            json!({"rule": RULE, "player": "opponent"}),
            json!({"rule": RULE, "player": "actor", "count": 1}),
            json!({"rule": RULE, "player": "actor", "visibility": "public"}),
            json!({"rule": "riftbound.predict_many", "player": "actor"}),
        ] {
            assert_eq!(
                lower_predict(args.as_object().unwrap())
                    .unwrap_err()
                    .mechanism,
                RULE
            );
        }
    }
}
