//! Board activations whose complete V136 registration and snapshot were verified.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, GrantDuration, Modifier,
        ObjectCostAction, PlayGrant, PlaySpec, StatOperation, TargetSpec, TimingOverride,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{
    LegacySlot, Unsupported,
    resource_gear::GOLD,
    tokens::{MECH, RECRUIT},
};

const WHIRLING: &str = "riftbound:whirling-twirligig";
const HONEYFRUIT: &str = "riftbound:honeyfruit";
const AVIAN: &str = "riftbound:iridescent-avian";
const BUFF: &str = "buff";
const TARGET: &str = "target";
const MAIN: &str = "own_main_priority";
const MECHANISM: &str = "activation.signed_board_slot";

struct Pin {
    card: &'static str,
    revision: &'static str,
    source: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: WHIRLING,
        revision: "c218433aab388fc62550b6f7a1e1929d1fc2038b20c17877703990df71b705c2",
        source: "c735896915094c2e8dfd9918fb91163ddee064e5b4bdd48a32527221bfd06ec1",
        program: "109a86ee379dd84d492bc29a3aa4f6b284499cdddc94f3d2cc9823f3784b1500",
        metadata: "d00071fb67a655b036d9fe8ae765acf2b8a062954e95470f87436b7109ab5557",
        gameplay: "ea89c7b070c093d62a9b0d9f4141fa0e562156d5d74ee4758bdbcc92a8fd745b",
    },
    Pin {
        card: HONEYFRUIT,
        revision: "3d86baab17157a75d695981bf1b95f5d2e62ead13f4e8dc440faa375602744f3",
        source: "d9b8602e1a0c5600866d9865c8a6c517447245cc0cd8d8b409bd988dc3e421ee",
        program: "e9051a39a41893b10cc8450d02b899c3408b9d01a7f10f6b6eae58daf1bfdcec",
        metadata: "f57f3699a5f1ae44c1b17ce30d3fa090d649d8efffb828f64591333e3da3c3eb",
        gameplay: "1a15afbb3e1fdeff6cda1b1b77c5e123f02e1ddb165bfd23e1419210b760559e",
    },
    Pin {
        card: AVIAN,
        revision: "7e36536b44a619793bb6ea4eede8fece84fcdd00c8615569956e7a13f3491fd3",
        source: "39935f05d2c6d85edb2f95721c0d2cf4040bbcf12b3e9df81bbedb3cedb3070c",
        program: "9a2e3a56dbed891986a03fdd43c62b0cd066bbfd72640bac8f357824afa1cc60",
        metadata: "63c3b3f5f8e2ffc1ab46615c1c4f6d1be61440f93d14102689b4ba8f51b5d3d8",
        gameplay: "2eeb02e5d1735bf1ef774e75e3c140258075272ca1b2b0285023d493287937a1",
    },
];

fn verified(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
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
    Ok(Some(pin))
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

/// Called after successful lowering to verify the token definitions in the same release.
pub(super) fn dependencies(slot: &LegacySlot) -> &'static [&'static str] {
    if slot.card_id == WHIRLING {
        &[GOLD, RECRUIT, MECH]
    } else {
        &[]
    }
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    matches!(name, "Add" | "Level" | "Reaction")
        && matches!(verified(slot, gameplay), Ok(Some(pin)) if pin.card == HONEYFRUIT)
}

pub(super) fn verified_mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    match verified(slot, gameplay) {
        Ok(Some(pin)) if pin.card == WHIRLING => &["Add", "Reaction"],
        Ok(Some(pin)) if pin.card == AVIAN => &["Buff"],
        _ => &[],
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    match pin.card {
        WHIRLING => card.effects.extend(whirling()),
        HONEYFRUIT => {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    MECHANISM,
                    "a preceding source slot already declared play",
                ));
            }
            card.play = Some(honeyfruit_play());
            card.effects.extend([honeyfruit(false), honeyfruit(true)]);
        }
        AVIAN => card.effects.push(iridescent_avian()),
        _ => unreachable!("verified activation profile"),
    }
    Ok(true)
}

fn whirling() -> [Effect; 3] {
    let actual_kill = |kind| {
        object_cost(
            ObjectCostAction::Destroy {},
            FilterExpr::All {
                filters: vec![board(), controlled(), card_type(kind)],
            },
        )
    };
    let unit_token = |token: &str| {
        emit(Intent::PlayUnitTokens {
            player: PlayerExpr::Actor {},
            token_card: token.into(),
            count: constant(1),
            destination: TokenDestination::ChooseLegal {},
            ready: false,
        })
    };
    [
        Activation::new(0, "gear", vec![exhaust_self()]).resolve(vec![emit(
            Intent::QueueTokenPlays {
                player: PlayerExpr::Actor {},
                token_card: GOLD.into(),
                count: constant(1),
                destination: actor_zone("base"),
                ready: false,
            },
        )]),
        // The candidate can be the source itself. The printed exhaust is paid
        // before the Kill, then this ability resolves from its captured origin.
        Activation {
            allow_consumed_source: true,
            ..Activation::new(1, "gear", vec![exhaust_self(), actual_kill("gear")])
        }
        .resolve(vec![unit_token(RECRUIT)]),
        Activation::new(2, "gear", vec![exhaust_self(), actual_kill("unit")])
            .resolve(vec![unit_token(MECH)]),
    ]
}

fn honeyfruit_play() -> PlaySpec {
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Named {
                timing: MAIN.into(),
            },
            cost_override: CostOverride::Base {},
            condition: Some(BoolExpr::ZoneEquals {
                left: ZoneExpr::EntityZone {
                    entity: EntityExpr::SelfEntity {},
                },
                right: actor_zone("hand"),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        entry_orientation: Some(Orientation::Exhausted),
        ..PlaySpec::default()
    }
}

fn honeyfruit(level: bool) -> Effect {
    let credit = |resource: &str| Cost::Credit {
        player: PlayerExpr::Actor {},
        resource: resource.into(),
        amount: constant(1),
    };
    let mut payments = vec![exhaust_self(), credit("power_wild")];
    let condition = level.then(|| {
        payments.push(credit("energy"));
        BoolExpr::Compare {
            comparison: Comparison::GreaterOrEqual {},
            left: IntExpr::PlayerResource {
                player: PlayerExpr::Actor {},
                resource: "experience".into(),
            },
            right: constant(6),
        }
    });
    Activation {
        timing: TimingOverride::ImmediateNamed {
            timing: "resource_ability".into(),
        },
        condition,
        ..Activation::new(usize::from(level), "gear", payments)
    }
    .resolve(Vec::new())
}

fn iridescent_avian() -> Effect {
    let item_filter = FilterExpr::All {
        filters: vec![board(), card_type("unit")],
    };
    let targets = || EntitySetExpr::Target {
        bind: TARGET.into(),
    };
    let target = || EntityExpr::Target {
        bind: TARGET.into(),
    };
    let body = vec![Instruction::Branch {
        condition: Box::new(BoolExpr::All {
            conditions: vec![
                BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: IntExpr::Count {
                        entities: targets(),
                    },
                    right: constant(1),
                },
                BoolExpr::Matches {
                    entity: target(),
                    filter: Box::new(item_filter.clone()),
                },
            ],
        }),
        then: vec![Instruction::Branch {
            // This check belongs at resolution, after any intervening effects.
            condition: Box::new(BoolExpr::Compare {
                comparison: Comparison::GreaterOrEqual {},
                left: IntExpr::Counter {
                    entity: target(),
                    counter: BUFF.into(),
                },
                right: constant(1),
            }),
            then: vec![emit(Intent::AddModifier {
                target: target(),
                layer: "add_might".into(),
                modifier: Box::new(Modifier::Stat {
                    stat: "might".into(),
                    operation: StatOperation::Add {},
                    amount: constant(2),
                }),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            })],
            otherwise: vec![emit(Intent::AddCounters {
                targets: targets(),
                counter: BUFF.into(),
                amount: constant(1),
            })],
        }],
        otherwise: Vec::new(),
    }];
    Activation {
        targets: vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter,
            group_constraint: None,
        }],
        ..Activation::new(0, "unit", vec![exhaust_self()])
    }
    .resolve(body)
}

struct Activation {
    index: usize,
    kind: &'static str,
    timing: TimingOverride,
    payments: Vec<Cost>,
    targets: Vec<TargetSpec>,
    condition: Option<BoolExpr>,
    allow_consumed_source: bool,
}

impl Activation {
    fn new(index: usize, kind: &'static str, payments: Vec<Cost>) -> Self {
        Self {
            index,
            kind,
            payments,
            timing: TimingOverride::Named {
                timing: MAIN.into(),
            },
            targets: Vec::new(),
            condition: None,
            allow_consumed_source: false,
        }
    }

    fn resolve(self, body: Vec<Instruction>) -> Effect {
        let mut conditions = vec![BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![board(), controlled(), card_type(self.kind)],
            }),
        }];
        conditions.extend(self.condition);
        Effect::Activated {
            id: format!("rules-{}", self.index),
            active_zones: vec!["base".into(), "battlefield".into()],
            timing: self.timing,
            allow_consumed_source: self.allow_consumed_source,
            objects_before_targets: false,
            cost: CostBundle {
                stages: vec![CostStage {
                    payments: self.payments,
                }],
            },
            targets: self.targets,
            condition: Some(BoolExpr::All { conditions }),
            usage_limit: None,
            body,
        }
    }
}

fn object_cost(action: ObjectCostAction, candidates: FilterExpr) -> Cost {
    Cost::Object {
        action,
        candidates,
        count: [1, 1],
        bind: None,
    }
}

fn exhaust_self() -> Cost {
    object_cost(
        ObjectCostAction::Exhaust {},
        FilterExpr::All {
            filters: vec![
                FilterExpr::Entity {
                    entity: EntityExpr::SelfEntity {},
                },
                FilterExpr::Orientation {
                    orientation: Orientation::Ready,
                },
            ],
        },
    )
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::ZoneKind {
                zone: "base".into(),
            },
            FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            },
        ],
    }
}

fn controlled() -> FilterExpr {
    FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    }
}

fn card_type(kind: &str) -> FilterExpr {
    FilterExpr::CardType {
        card_type: kind.into(),
    }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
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

    use super::*;

    #[test]
    fn whirling_exhausts_before_unrestricted_kill_and_defers_token_placement() {
        let [gold, recruit, mech] = whirling().map(|effect| serde_json::to_value(effect).unwrap());
        assert_eq!(gold["body"][0]["intent"]["kind"], "queue_token_plays");
        assert_eq!(gold["body"][0]["intent"]["destination"]["zone"], "base");
        assert_eq!(gold["body"][0]["intent"]["token_card"], GOLD);
        assert_eq!(recruit["allow_consumed_source"], true);
        for (effect, donor, token) in [(&recruit, "gear", RECRUIT), (&mech, "unit", MECH)] {
            let payments = &effect["cost"]["stages"][0]["payments"];
            assert_eq!(payments[0]["action"]["kind"], "exhaust");
            assert_eq!(payments[1]["action"]["kind"], "destroy");
            assert_eq!(payments[1]["candidates"]["filters"][2]["card_type"], donor);
            assert_eq!(effect["targets"], json!([]));
            assert_eq!(effect["body"][0]["intent"]["token_card"], token);
            assert!(effect["body"][0]["intent"].get("destination").is_none());
        }
    }

    #[test]
    fn honeyfruit_level_add_is_a_separate_immediate_mode() {
        let base = serde_json::to_value(honeyfruit(false)).unwrap();
        let level = serde_json::to_value(honeyfruit(true)).unwrap();
        assert_eq!(
            base["timing"],
            json!({"kind":"immediate_named","timing":"resource_ability"})
        );
        let credit = |resource: &str| {
            json!({
                "kind":"credit", "player":{"kind":"actor"}, "resource":resource,
                "amount":{"kind":"constant","value":1}
            })
        };
        let base_cost = base["cost"]["stages"][0]["payments"].as_array().unwrap();
        let level_cost = level["cost"]["stages"][0]["payments"].as_array().unwrap();
        assert_eq!(base_cost.len(), 2);
        assert_eq!(level_cost[..2], base_cost[..]);
        assert_eq!(base_cost[1], credit("power_wild"));
        assert_eq!(level_cost[2], credit("energy"));
        assert_eq!(
            level["condition"]["conditions"][1]["left"]["resource"],
            "experience"
        );
        assert_eq!(level["condition"]["conditions"][1]["right"]["value"], 6);
        assert_eq!(
            serde_json::to_value(honeyfruit_play()).unwrap()["entry_orientation"],
            "exhausted"
        );
    }

    #[test]
    fn avian_reads_current_buff_only_after_rechecking_target() {
        let effect = serde_json::to_value(iridescent_avian()).unwrap();
        let recheck = &effect["body"][0];
        assert_eq!(
            recheck["condition"]["conditions"][1]["filter"],
            effect["targets"][0]["item_filter"]
        );
        let branch = &recheck["then"][0];
        assert_eq!(branch["condition"]["left"]["kind"], "counter");
        assert_eq!(branch["condition"]["left"]["counter"], BUFF);
        assert_eq!(
            branch["then"][0]["intent"]["modifier"]["amount"]["value"],
            2
        );
        assert_eq!(branch["else"][0]["intent"]["kind"], "add_counters");
    }
}
