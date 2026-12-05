//! 冻结 V136 公开顶牌与私密前缀选择的精确转译。

use serde_json::{Map, Value, json};

use crate::ir::{
    expr::{PlayerExpr, ZoneExpr},
    instructions::{
        Instruction, Intent, PrefixRemainder, PrefixSelection, PrintedCardFilter, PrintedStatBounds,
    },
};

use super::{Unsupported, source::LegacySlot};

const RULE: &str = "riftbound.deck_prefix";

#[derive(Clone, Copy)]
enum PrefixRule {
    PublicGear,
    PrivateExpensiveSpell,
    PrivateGear,
    PrivateSmallPermanent,
}

impl PrefixRule {
    fn from_args(args: &Map<String, Value>) -> Result<Self, Unsupported> {
        if args.len() != 7
            || args.get("rule").and_then(Value::as_str) != Some(RULE)
            || args.get("player").and_then(Value::as_str) != Some("actor")
            || args.get("remainder").and_then(Value::as_str) != Some("recycle")
        {
            return Err(unsupported(
                "expected only the reviewed actor prefix and Recycle policy",
            ));
        }
        let count = args.get("count").and_then(Value::as_u64);
        let visibility = args.get("visibility").and_then(Value::as_str);
        let selection = args.get("selection").and_then(Value::as_str);
        let filter = args.get("filter");
        match (count, visibility, selection) {
            (Some(1), Some("public"), Some("automatic"))
                if filter == Some(&json!({"kinds":["gear"]})) =>
            {
                Ok(Self::PublicGear)
            }
            (Some(4), Some("private"), Some("optional")) => {
                if filter == Some(&json!({"kinds":["spell"], "min_energy":4})) {
                    Ok(Self::PrivateExpensiveSpell)
                } else if filter == Some(&json!({"kinds":["gear"]})) {
                    Ok(Self::PrivateGear)
                } else if filter
                    == Some(&json!({"kinds":["unit","gear"], "max_energy":3, "max_power":1}))
                {
                    Ok(Self::PrivateSmallPermanent)
                } else {
                    Err(unsupported(
                        "unverified printed predicate for private prefix selection",
                    ))
                }
            }
            _ => Err(unsupported(
                "unverified count, visibility or selection for the prefix",
            )),
        }
    }

    fn source_text(self) -> &'static str {
        match self {
            Self::PublicGear => {
                "When I move, reveal the top card of your Main Deck. If it’s a gear, draw it. Otherwise, recycle it."
            }
            Self::PrivateExpensiveSpell => {
                "When you play me, look at the top 4 cards of your Main Deck. You may reveal a spell with Energy cost :rb_energy_4: or more from among them and draw it. Recycle the rest."
            }
            Self::PrivateGear => {
                "When you play me or when I hold, look at the top 4 cards of your Main Deck. You may reveal a gear from among them and draw it. Then recycle the rest."
            }
            Self::PrivateSmallPermanent => {
                "When you play me, look at the top 4 cards of your Main Deck. You may reveal from among them a unit or gear with Energy cost no more than :rb_energy_3: and with Power cost no more than :rb_rune_rainbow: and draw it. Recycle the rest."
            }
        }
    }

    fn events(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::PublicGear => &[("move", "unit")],
            Self::PrivateGear => &[("play_card", "object"), ("hold", "unit")],
            Self::PrivateExpensiveSpell | Self::PrivateSmallPermanent => &[("play_card", "object")],
        }
    }

    fn filter(self) -> PrintedCardFilter {
        let (card_types, stat_bounds): (&[&str], Vec<_>) = match self {
            Self::PublicGear | Self::PrivateGear => (&["gear"], Vec::new()),
            Self::PrivateExpensiveSpell => (&["spell"], vec![bound("energy", Some(4), None)]),
            Self::PrivateSmallPermanent => (
                &["unit", "gear"],
                vec![
                    bound("energy", None, Some(3)),
                    bound("power", None, Some(1)),
                ],
            ),
        };
        PrintedCardFilter {
            card_types: card_types.iter().map(|&kind| kind.into()).collect(),
            exclude_tokens: true,
            stat_bounds,
        }
    }
}

fn bound(stat: &str, min: Option<i32>, max: Option<i32>) -> PrintedStatBounds {
    PrintedStatBounds {
        stat: stat.into(),
        min,
        max,
        missing: Some(0),
    }
}

pub(super) fn lower_prefix(args: &Map<String, Value>) -> Result<Instruction, Unsupported> {
    let rule = PrefixRule::from_args(args)?;
    let (max_count, selection) = match rule {
        PrefixRule::PublicGear => (1, PrefixSelection::RevealThenAutomatic {}),
        _ => (4, PrefixSelection::LookThenOptionalRevealOne {}),
    };
    Ok(Instruction::EmitIntent {
        intent: Box::new(Intent::InspectPrefix {
            player: PlayerExpr::Actor {},
            zone: owned_zone("deck"),
            max_count,
            selection,
            filter: rule.filter(),
            selected_to: owned_zone("hand"),
            remainder: PrefixRemainder::RandomizedBottom {},
        }),
        bind: None,
    })
}

fn owned_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

/// Accept the reviewed metadata feature only when the complete printed and
/// compiled trigger program agree with a supported prefix policy.
pub(super) fn check_prefix_slot(slot: &LegacySlot) -> Result<bool, Unsupported> {
    let metadata = &slot.metadata;
    if metadata.get("reviewed_effect_requirements") != Some(&json!(["deck_prefix"])) {
        return Ok(false);
    }
    if slot.slot != "rules"
        || slot.status != "executable"
        || metadata["compiler"] != "reviewed_effects"
        || metadata["reviewed_effect_introduced"] != 58
        || metadata["permanent_runtime_version"] != 26
        || metadata["kind"] != "unit"
        || metadata["hidden"] != false
        || metadata["timing"] != "normal"
        || metadata["keywords"] != json!([])
    {
        return Err(unsupported(
            "expected the V136 reviewed normal unit trigger",
        ));
    }
    let instruction_args = slot
        .instructions
        .first()
        .and_then(|first| first.pointer("/args/then/0/args"))
        .and_then(Value::as_object)
        .ok_or_else(|| unsupported("expected the exact reviewed prefix trigger body"))?;
    let rule = PrefixRule::from_args(instruction_args)?;
    if slot.source_text != rule.source_text() {
        return Err(unsupported(
            "the printed text does not match the reviewed prefix arguments",
        ));
    }
    if slot.instructions.len() != rule.events().len()
        || !slot
            .instructions
            .iter()
            .zip(rule.events())
            .all(|(instruction, &(event, anchor))| {
                *instruction == registration(event, anchor, instruction_args)
            })
    {
        return Err(unsupported(
            "the reviewed prefix trigger list differs from the printed triggers",
        ));
    }
    Ok(true)
}

fn registration(event: &str, anchor: &str, args: &Map<String, Value>) -> Value {
    json!({
        "op": "RegisterAbility",
        "args": {
            "event": {"kind": event, (anchor): "source"},
            "kind": "triggered",
            "then": [{"op": "CallRule", "args": args}],
        },
    })
}

fn unsupported(detail: &'static str) -> Unsupported {
    Unsupported::new(RULE, detail)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(rule: PrefixRule, filter: Value) -> LegacySlot {
        let (count, visibility, selection) = if matches!(rule, PrefixRule::PublicGear) {
            (1, "public", "automatic")
        } else {
            (4, "private", "optional")
        };
        let args = json!({
            "rule": RULE, "player": "actor", "remainder": "recycle", "count": count,
            "visibility": visibility, "selection": selection, "filter": filter,
        });
        LegacySlot {
            card_id: "riftbound:fixture".into(),
            instructions: rule
                .events()
                .iter()
                .map(|&(event, anchor)| registration(event, anchor, args.as_object().unwrap()))
                .collect(),
            metadata: json!({
                "compiler": "reviewed_effects", "reviewed_effect_introduced": 58,
                "permanent_runtime_version": 26, "reviewed_effect_requirements": ["deck_prefix"],
                "kind": "unit", "hidden": false, "timing": "normal", "keywords": [],
            }),
            program_sha256: None,
            revision_id: String::new(),
            slot: "rules".into(),
            source_text: rule.source_text().into(),
            status: "executable".into(),
        }
    }

    #[test]
    fn accepts_only_the_four_verified_printed_and_compiled_programs() {
        for (rule, filter, expected) in [
            (PrefixRule::PublicGear, json!({"kinds":["gear"]}), 1),
            (
                PrefixRule::PrivateExpensiveSpell,
                json!({"kinds":["spell"],"min_energy":4}),
                1,
            ),
            (PrefixRule::PrivateGear, json!({"kinds":["gear"]}), 2),
            (
                PrefixRule::PrivateSmallPermanent,
                json!({"kinds":["unit","gear"],"max_energy":3,"max_power":1}),
                1,
            ),
        ] {
            let slot = fixture(rule, filter);
            assert!(check_prefix_slot(&slot).unwrap());
            assert_eq!(slot.instructions.len(), expected);
            let first = &slot.instructions[0]["args"]["then"][0]["args"];
            let Instruction::EmitIntent { intent, bind: None } =
                lower_prefix(first.as_object().unwrap()).unwrap()
            else {
                panic!("expected one unbound inspection intent");
            };
            let Intent::InspectPrefix {
                selection,
                max_count,
                filter,
                selected_to,
                ..
            } = intent.as_ref()
            else {
                panic!("expected ordered prefix inspection");
            };
            assert_eq!(*selected_to, owned_zone("hand"));
            assert!(filter.exclude_tokens);
            if matches!(rule, PrefixRule::PublicGear) {
                assert!(matches!(selection, PrefixSelection::RevealThenAutomatic {}));
                assert_eq!(*max_count, 1);
            } else {
                assert!(matches!(
                    selection,
                    PrefixSelection::LookThenOptionalRevealOne {}
                ));
                assert_eq!(*max_count, 4);
            }
            if matches!(rule, PrefixRule::PrivateSmallPermanent) {
                assert_eq!(filter.card_types, ["unit", "gear"]);
                assert_eq!(
                    filter.stat_bounds,
                    [
                        bound("energy", None, Some(3)),
                        bound("power", None, Some(1))
                    ]
                );
            }
        }
    }

    #[test]
    fn rejects_changed_text_triggers_and_choices() {
        let mut slot = fixture(PrefixRule::PrivateGear, json!({"kinds":["gear"]}));
        slot.instructions.pop();
        assert_eq!(check_prefix_slot(&slot).unwrap_err().mechanism, RULE);
        let mut slot = fixture(PrefixRule::PublicGear, json!({"kinds":["gear"]}));
        slot.source_text.push_str(" Draw again.");
        assert_eq!(check_prefix_slot(&slot).unwrap_err().mechanism, RULE);
        let mut slot = fixture(
            PrefixRule::PrivateExpensiveSpell,
            json!({"kinds":["spell"],"min_energy":3}),
        );
        assert_eq!(check_prefix_slot(&slot).unwrap_err().mechanism, RULE);
        slot.metadata["reviewed_effect_requirements"] = json!(["deck_prefix", "deck_prefix_trash"]);
        assert!(!check_prefix_slot(&slot).unwrap());

        let mut slot = fixture(PrefixRule::PublicGear, json!({"kinds":["gear"]}));
        let args = slot.instructions[0]
            .pointer_mut("/args/then/0/args")
            .unwrap()
            .as_object_mut()
            .unwrap();
        args.insert("deferred".into(), json!(true));
        assert!(lower_prefix(args).is_err());
        args.remove("deferred");
        args.remove("visibility");
        assert!(lower_prefix(args).is_err());
    }
}
