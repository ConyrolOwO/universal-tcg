//! Frozen V136 prices and entry triggers backed by exact play history.

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        CompletedPlayFilter, CostOverride, Effect, EventFilter, GrantDuration, Modifier, PlayGrant,
        PlaySpec, ResourceDiscount, StatOperation, StaticAbility, TargetSpec, TimingOverride,
        TriggerCapture,
    },
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, Orientation, TokenDestination},
};

use super::{LegacySlot, Unsupported, hand::lower_discard_from_hand, tokens::RECRUIT};

const HISTORY: &str = "turn_finalized_physical_plays";
const FACT: &str = "another_card_played_this_turn";
const HOLD_POINTS: &str = "turn_hold_points";
const VANGUARD: &str = "riftbound:vanguard-captain";
const TARGET: &str = "target";

#[derive(Clone, Copy)]
enum Profile {
    Duo,
    Darius,
    Hopeful,
    Scrapyard,
    Trifarian,
    Vanguard,
    Yordle,
}

struct Pin {
    card: &'static str,
    profile: Profile,
    revision: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    source: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:dangerous-duo",
        profile: Profile::Duo,
        revision: "3916b123dfe084128cc23b0f02664a611fcb9dd7dec11fdcc45197ba3cd59a99",
        program: "d84c60abbb3fc1e183848fcfa13e4a500f6e4b671f7a556a5c4604ca3baa844f",
        metadata: "c93e31c311fe9eb975f3144a48e1db935f2fe46215099b3a5ca80b9ff41179a9",
        gameplay: "b3d2ec299109f69763467cd8eb0432522b3bd754e7fcb9b3f1deac392d476908",
        source: "03b3a7d67524e9567bd27d682d0a42eeac00ccf42bfae07928fda8d421ebed95",
    },
    Pin {
        card: "riftbound:darius-executioner",
        profile: Profile::Darius,
        revision: "f3fdf2432511666787c797e56eba50067c46903a3d239533ac5aed4e699bd664",
        program: "383fa0faffd52cdd4c5dffeb0cb1adfe5552e88026ae2b33ced795683ffe2874",
        metadata: "7193860d9a9618531657779d1b06241dfda4d1538a0ee29bcd2ef71e8e40d3d5",
        gameplay: "c01d75c3b9e1080018c7de7d46110de0eaefdfb9e479759e5a89321f63adf827",
        source: "6d29ccbb04ec317faf7e7631b96680b2bd8a4d03edce2ae4a8bd8d292bfe5747",
    },
    Pin {
        card: "riftbound:noxus-hopeful",
        profile: Profile::Hopeful,
        revision: "23d0fb3e5704d5a69848e087874f2fccfee28d739b8357ca970a9f3adc3716a5",
        program: "d0fffe79650c8321546170510915941ff42cd1da97e2e1d10a594e37e5a8f28e",
        metadata: "be40997b2c04526f9933d4dd728b5e59d1955193e59193d16c24010e3e5db7d6",
        gameplay: "35a51710f13b78f40dca8bda968ccd1293fd077df23808d3f106270735621ca3",
        source: "b9c60cd1ef5e3279ae47ead05a2ce19193ec7d64d4ea51ac80c84e5ec2426bb8",
    },
    Pin {
        card: "riftbound:scrapyard-champion",
        profile: Profile::Scrapyard,
        revision: "e4488ae5ece91caf2740919e36c2bc96c6f7f6568b7cd60b091f2f779e5d95d1",
        program: "a56a9948288f7de905cc052be6f547c2b9a83ce325bf5d2d6555c9cabb9db896",
        metadata: "f69cff4e7f8ce2cfef9994baef57035365858a2611433c8878653b85db37cbfb",
        gameplay: "7694db08e0eb6f3d450118160ae0b1186bf68421a119b9e9d18ac7c1eadd1488",
        source: "b65b1d05454cf69d3c4427c20acb286231f0a8450f1a7645026a8fd7356bc8ea",
    },
    Pin {
        card: "riftbound:trifarian-gloryseeker",
        profile: Profile::Trifarian,
        revision: "4ef14c37bba3219c2edf73f4bc6d2d30966a96820508cdb98349f455c40d21a2",
        program: "d767dec7d0ea6e2671c361475ec57bea9afb6e52558c8ab447ee1a691a12c5af",
        metadata: "fe715107abd9248b688055210408ac6506b0b9500e28b37aef7a5432bae02ac6",
        gameplay: "84f20506dc860cd53cd4bca4e3bca0dd41fe4bc7150d0ee2a51c774385631c06",
        source: "f7538d08f9849b57d7865940b3371665c688dfaa3e11ca0649008925cc0ce993",
    },
    Pin {
        card: VANGUARD,
        profile: Profile::Vanguard,
        revision: "3631a193ff8ba8e4f58f4b2343fcdf165bee9c6a2b76091ecaa73e69902a4d6a",
        program: "2c1189b354d8bd53625f2ee1ddfff524d1ff602e236538328eda4c41da1c5ce9",
        metadata: "2a60bef406fc3fe3878f6e3c3c336e0f4a4debaa269f351fe48037b3480fe862",
        gameplay: "aa3db7b280c7a559a738e3fb7c067ced7f3904d507b771b5af3248b8c97223f2",
        source: "cfbfd5b96bef08d7bc47d8cd0f2ef737503e5c0a636b26302f973ad2b96cc157",
    },
    Pin {
        card: "riftbound:needlessly-large-yordle",
        profile: Profile::Yordle,
        revision: "d105f59835bd88ca07c17afe268ac0a0e1d9221d9d8c56aa6803d198d21911a2",
        program: "612a83a3d439a696dbeefb9ee4e03c2a3127d3d3636e66e4fcb3cb2a2d1783ba",
        metadata: "f609379998c2a8e0dedcf1cb33875fd74b2b693bd6f2959ad63f728956338f0f",
        gameplay: "f61983ffc7866acb98bae8b5fee3272dc50e4870007ee5455f74fceabc7b73fb",
        source: "9b53cf9777eebda16b8678c343ad68976b5bc309a205774344158007e2c3fff5",
    },
];

pub(super) fn requires_recruit(slot: &LegacySlot) -> bool {
    slot.card_id == VANGUARD
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Legion"
        && PINS
            .iter()
            .any(|pin| !matches!(pin.profile, Profile::Yordle) && pin.matches(slot, gameplay))
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = PINS.iter().find(|pin| pin.card == slot.card_id) else {
        return Ok(false);
    };
    if card.card != pin.card || !pin.matches(slot, gameplay) {
        return Err(Unsupported::new(
            "ability.play_history",
            "the signed entry, received play facts, or effective gameplay differs from the audited profile",
        ));
    }
    match pin.profile {
        Profile::Hopeful | Profile::Yordle => {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    "ability.play_history",
                    "a preceding source slot already declared play",
                ));
            }
            card.play = Some(discounted_play(pin.profile));
        }
        _ => {
            card.effects.push(entry_effect(pin.profile)?);
            if matches!(pin.profile, Profile::Darius) {
                card.static_abilities.push(darius_aura());
            }
        }
    }
    Ok(true)
}

impl Pin {
    fn matches(&self, slot: &LegacySlot, gameplay: &Value) -> bool {
        slot.card_id == self.card
            && slot.slot == "rules"
            && slot.status == "executable"
            && slot.revision_id == self.revision
            && slot.program_sha256.as_deref() == Some(self.program)
            && matches_digest(slot.source_text.as_bytes(), self.source)
            && matches_json_digest(&slot.metadata, self.metadata)
            && matches_json_digest(&slot.instructions, self.program)
            && matches_json_digest(gameplay, self.gameplay)
    }
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn discounted_play(profile: Profile) -> PlaySpec {
    let amount = match profile {
        Profile::Hopeful => IntExpr::If {
            condition: Box::new(BoolExpr::HasPlayerHistory {
                player: PlayerExpr::Actor {},
                history: HISTORY.into(),
                excluding: source(),
            }),
            then: Box::new(integer(2)),
            otherwise: Box::new(integer(0)),
        },
        Profile::Yordle => IntExpr::Multiply {
            left: Box::new(hold_points()),
            right: Box::new(integer(2)),
        },
        _ => unreachable!("only verified price profiles declare a play override"),
    };
    let mut adjustments = vec![discount("energy", amount)];
    if matches!(profile, Profile::Yordle) {
        adjustments.push(discount("power_calm", hold_points()));
    }
    let origins = ["hand", "champion"];
    PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: origins.map(str::to_owned).to_vec(),
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Discount { adjustments },
            condition: Some(BoolExpr::Any {
                conditions: origins
                    .into_iter()
                    .map(|zone| BoolExpr::ZoneEquals {
                        left: source_zone(),
                        right: actor_zone(zone),
                    })
                    .collect(),
            }),
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        ..PlaySpec::default()
    }
}

fn entry_effect(profile: Profile) -> Result<Effect, Unsupported> {
    let (targets, body) =
        match profile {
            Profile::Duo => duo_effect(),
            Profile::Darius => (
                Vec::new(),
                vec![when(
                    live_source(board_unit()),
                    Intent::SetOrientation {
                        target: source(),
                        orientation: Orientation::Ready,
                    },
                )],
            ),
            Profile::Scrapyard => {
                (
                    Vec::new(),
                    vec![
                lower_discard_from_hand(
                    json!({"rule":"riftbound.discard_from_hand","player":"actor","count":2})
                        .as_object().expect("fixed private discard"),
                )?,
                emit(Intent::Draw { player: PlayerExpr::Actor {}, count: integer(2) }),
            ],
                )
            }
            Profile::Trifarian => (
                Vec::new(),
                vec![when(
                    live_source(board_unit()),
                    Intent::AddCounters {
                        targets: EntitySetExpr::Entities {
                            entities: vec![source()],
                        },
                        counter: "buff".into(),
                        amount: integer(1),
                    },
                )],
            ),
            Profile::Vanguard => (Vec::new(), vec![vanguard_effect()]),
            _ => unreachable!("only verified entry profiles declare a trigger"),
        };
    Ok(Effect::Triggered {
        id: "rules-legion".into(),
        active_zones: board_zones(),
        event: Box::new(EventFilter {
            event: "play_card".into(),
            player: Some(PlayerExpr::Actor {}),
            subject: Some(FilterExpr::Entity { entity: source() }),
            from: None,
            to: None,
            condition: None,
            require_last_timing: false,
            completed_play: Some(CompletedPlayFilter {
                card_type: Some("unit".into()),
                card_only: true,
                required_facts: vec![FACT.into()],
                ..CompletedPlayFilter::default()
            }),
        }),
        capture: TriggerCapture::Current,
        keyword: None,
        optional: false,
        chooser: None,
        player_target: None,
        zone_target: None,
        finalization_cost: None,
        targets,
        condition: None,
        usage_limit: None,
        body,
    })
}

fn duo_effect() -> (Vec<TargetSpec>, Vec<Instruction>) {
    let target = EntityExpr::Target {
        bind: TARGET.into(),
    };
    let filter = board_unit();
    let valid = BoolExpr::All {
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
                filter: Box::new(filter.clone()),
            },
        ],
    };
    (
        vec![TargetSpec {
            bind: TARGET.into(),
            count: [1, 1],
            item_filter: filter,
            group_constraint: None,
        }],
        vec![when(
            valid,
            Intent::AddModifier {
                target,
                layer: "add_might".into(),
                modifier: Box::new(might(2)),
                duration: Box::new(GrantDuration::UntilEndOfTurn {}),
            },
        )],
    )
}

fn darius_aura() -> StaticAbility {
    StaticAbility {
        id: "rules-local-might".into(),
        active_zones: board_zones(),
        filter: FilterExpr::All {
            filters: vec![
                board_unit(),
                FilterExpr::InZone {
                    zone: source_zone(),
                },
                FilterExpr::ControlledBy {
                    player: PlayerExpr::Actor {},
                },
                FilterExpr::Not {
                    filter: Box::new(FilterExpr::Entity { entity: source() }),
                },
            ],
        },
        condition: Some(live_source(board_unit())),
        layer: "add_might".into(),
        modifiers: vec![might(1)],
    }
}

fn vanguard_effect() -> Instruction {
    let valid_location = FilterExpr::AnyOf {
        filters: vec![
            FilterExpr::ZoneKind {
                zone: "battlefield".into(),
            },
            FilterExpr::InZone {
                zone: actor_zone("base"),
            },
        ],
    };
    when(
        live_source(FilterExpr::All {
            filters: vec![unit(), valid_location],
        }),
        Intent::PlayUnitTokens {
            player: PlayerExpr::Actor {},
            token_card: RECRUIT.into(),
            count: integer(2),
            destination: TokenDestination::Fixed {
                zone: source_zone(),
            },
            ready: false,
        },
    )
}

fn board_zones() -> Vec<String> {
    vec!["base".into(), "battlefield".into()]
}

fn board_unit() -> FilterExpr {
    FilterExpr::All {
        filters: vec![
            unit(),
            FilterExpr::AnyOf {
                filters: board_zones()
                    .into_iter()
                    .map(|zone| FilterExpr::ZoneKind { zone })
                    .collect(),
            },
        ],
    }
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn live_source(filter: FilterExpr) -> BoolExpr {
    BoolExpr::Matches {
        entity: source(),
        filter: Box::new(filter),
    }
}

fn source() -> EntityExpr {
    EntityExpr::SelfEntity {}
}

fn source_zone() -> ZoneExpr {
    ZoneExpr::EntityZone { entity: source() }
}

fn actor_zone(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn hold_points() -> IntExpr {
    IntExpr::PlayerMetric {
        player: PlayerExpr::Actor {},
        metric: HOLD_POINTS.into(),
    }
}

fn integer(value: i32) -> IntExpr {
    IntExpr::Constant { value }
}

fn might(amount: i32) -> Modifier {
    Modifier::Stat {
        stat: "might".into(),
        operation: StatOperation::Add {},
        amount: integer(amount),
    }
}

fn discount(resource: &str, amount: IntExpr) -> ResourceDiscount {
    ResourceDiscount {
        resource: resource.into(),
        amount,
        floor: None,
    }
}

fn when(condition: BoolExpr, intent: Intent) -> Instruction {
    Instruction::Branch {
        condition: Box::new(condition),
        then: vec![emit(intent)],
        otherwise: Vec::new(),
    }
}

fn emit(intent: Intent) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(intent),
        bind: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_entry_abilities_use_the_captured_play_fact_and_the_played_source() {
        for profile in [
            Profile::Duo,
            Profile::Darius,
            Profile::Scrapyard,
            Profile::Trifarian,
            Profile::Vanguard,
        ] {
            let effect = serde_json::to_value(entry_effect(profile).unwrap()).unwrap();
            assert_eq!(effect["event"]["event"], "play_card");
            assert_eq!(
                effect["event"]["subject"],
                json!({"kind":"entity","entity":{"kind":"self"}})
            );
            assert_eq!(
                effect["event"]["completed_play"]["required_facts"],
                json!([FACT])
            );
            assert_eq!(effect["event"]["completed_play"]["card_only"], true);
            assert!(effect["event"]["condition"].is_null());
            assert!(effect["condition"].is_null());
        }
    }

    #[test]
    fn hopeful_excludes_itself_and_yordle_prices_both_resources_from_hold_points() {
        let hopeful = serde_json::to_value(discounted_play(Profile::Hopeful)).unwrap();
        let condition =
            &hopeful["default"]["cost_override"]["adjustments"][0]["amount"]["condition"];
        assert_eq!(
            condition,
            &json!({"kind":"has_player_history","player":{"kind":"actor"},
            "history":HISTORY,"excluding":{"kind":"self"}})
        );
        let yordle = serde_json::to_value(discounted_play(Profile::Yordle)).unwrap();
        let discounts = &yordle["default"]["cost_override"]["adjustments"];
        assert_eq!(discounts[0]["resource"], "energy");
        assert_eq!(discounts[0]["amount"]["left"]["metric"], HOLD_POINTS);
        assert_eq!(discounts[0]["amount"]["right"]["value"], 2);
        assert_eq!(discounts[1]["resource"], "power_calm");
        assert_eq!(discounts[1]["amount"]["metric"], HOLD_POINTS);
    }
}
