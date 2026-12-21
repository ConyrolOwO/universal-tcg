//! Signed V136 spells that choose a Unit before declaring its Move destination.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{DeclaredZoneSelection, PlaySpec, TargetSpec, TimingOverride},
    expr::{
        BoolExpr, Comparison, EntityExpr, EntitySetExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr,
    },
    instructions::{Instruction, Intent, MoveReason, Orientation},
};

use super::{LegacySlot, Unsupported, flow::lower_flow_route, spells::install_hand_resolution};

const MECHANISM: &str = "spell.declared_move";
const TARGET: &str = "target";
const DESTINATION: &str = "destination";

#[derive(Clone, Copy)]
enum Profile {
    Charm,
    Ride,
    Showstopper,
    TwilightStep,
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
        card: "riftbound:charm",
        profile: Profile::Charm,
        revision: "b747800e17bb4c665e012998798d9733c6c0dcd66a3c4d4e433c8f6d853f839c",
        source: "a9e62e4e50c10df782cdf9808460d989e23de65854d91741e282d0b26bb866e3",
        program: "34e6cd3b0f5db7dbc4d36cc76f8ecae1713eee0d1b43a74827ff42ebcbd07e50",
        metadata: "3303a5b4e90fcf6a653259c5806121f7d0fa0d9b14e474f44bf46c46e6f37f0c",
        gameplay: "12ba8377e4a76469179311d179bf41e1918185ddd185b43f49667137eac048ff",
    },
    Pin {
        card: "riftbound:ride-the-wind",
        profile: Profile::Ride,
        revision: "15928ef50862c3f9fc505cdacd98fe23bbaae95d0f4481bae81c8bf01876824e",
        source: "380f04385edf539c5c74ec0652a0e3ad4b4eb4f0c91ab044b2d1e9b920bfa8b0",
        program: "37ea6d3f0c1fa487c20fc6fabc5b7180cc2481691a4170a0cab721f814a983a2",
        metadata: "600bc76df889246ea594060909693320afd704f05a15e5667a0763f4d286566c",
        gameplay: "a122d76c09308c8459f20431affba7ae744e47f2dce0d9be12370107cd3a390d",
    },
    Pin {
        card: "riftbound:showstopper",
        profile: Profile::Showstopper,
        revision: "307896a9e49bb79a8fb9359de572215883a4094d69c76e772816e5dcdd4fd33c",
        source: "f138ad75c1dbe5230de6405f5585ddac096ca0139d8396e6929ffda960a2110e",
        program: "af77e2648c0b219aa1d60fa747b345972513928ee007370890d99acdbc40278f",
        metadata: "8b61fe1b5e25d1183916ddbc77b7063925fab20d5dcbfb1ed3263c3b66150bd2",
        gameplay: "ff42736649155c83ba6b8698594a901a87917eb44c44ee356b42fdff61ff0cc0",
    },
    Pin {
        card: "riftbound:twilight-step",
        profile: Profile::TwilightStep,
        revision: "17bbab7a9f25178f389311a79e999f8c706250cc1974a6aff1c83ee711e6343f",
        source: "be78eb3b36e5d5b33b912e29694b81352361b823d7d6b813a525993b35682edf",
        program: "34e6cd3b0f5db7dbc4d36cc76f8ecae1713eee0d1b43a74827ff42ebcbd07e50",
        metadata: "8bedf8e25819d28fc3c229d4985c272a66881b4e6de8c12619cdfc17e2ed572d",
        gameplay: "dc4e7df5db7f1dac05a456cfdc68b065a4493cb99bd6d5f449c5cadd47d21590",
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

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(profile) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    let (mut play, body, timing) = declaration(profile);
    if matches!(profile, Profile::TwilightStep) {
        let flow = lower_flow_route(&slot.metadata)?.ok_or_else(|| {
            Unsupported::new(MECHANISM, "Twilight Step requires its signed Flow route")
        })?;
        play.alt_routes.push(flow);
    }
    install_hand_resolution(card, &slot.slot, timing, play, body)?;
    Ok(true)
}

fn declaration(profile: Profile) -> (PlaySpec, Vec<Instruction>, TimingOverride) {
    let destination = DeclaredZoneSelection {
        target: TARGET.into(),
        bind: DESTINATION.into(),
        public_zones: vec!["battlefield".into()],
        target_controller_zones: if matches!(profile, Profile::Showstopper) {
            Vec::new()
        } else {
            vec!["base".into()]
        },
        exclude_current: true,
        following_target: None,
        following_bind: None,
        required_if_available: None,
    };
    let filter = target_filter(profile);
    let timing = if matches!(profile, Profile::Ride) {
        TimingOverride::Named {
            timing: "action".into(),
        }
    } else {
        TimingOverride::Inherit {}
    };
    (
        PlaySpec {
            targets: vec![TargetSpec {
                bind: TARGET.into(),
                count: [1, 1],
                item_filter: filter.clone(),
                group_constraint: None,
            }],
            declared_zone: Some(destination),
            ..PlaySpec::default()
        },
        resolution(profile, filter),
        timing,
    )
}

fn target_filter(profile: Profile) -> FilterExpr {
    let mut filters = vec![unit()];
    filters.push(if matches!(profile, Profile::Showstopper) {
        // The frozen selector checks the friendly controller and Base location.
        zone("base")
    } else {
        board()
    });
    let controlled = FilterExpr::ControlledBy {
        player: PlayerExpr::Actor {},
    };
    filters.push(match profile {
        Profile::Charm => FilterExpr::Not {
            filter: Box::new(controlled),
        },
        Profile::Ride | Profile::Showstopper => controlled,
        Profile::TwilightStep => FilterExpr::Compare {
            comparison: Comparison::LessOrEqual {},
            left: IntExpr::DerivedStat {
                entity: EntityExpr::CurrentTarget {},
                stat: "might".into(),
            },
            right: IntExpr::Constant { value: 3 },
        },
    });
    FilterExpr::All { filters }
}

fn resolution(profile: Profile, filter: FilterExpr) -> Vec<Instruction> {
    let mut then = Vec::new();
    if matches!(profile, Profile::Showstopper) {
        then.push(emit(Intent::AddCounters {
            targets: targets(),
            counter: "buff".into(),
            amount: IntExpr::Constant { value: 1 },
        }));
    }
    then.push(emit(Intent::Move {
        cards: targets(),
        to: ZoneExpr::Input {
            name: DESTINATION.into(),
        },
        position: None,
        reason: Some(MoveReason::Relocate),
        preserve_orientation: true,
    }));
    if matches!(profile, Profile::Ride) {
        // V136 readies the surviving target even if the Move was blocked or
        // if another resolution moved it to the declared destination already.
        then.push(Instruction::Branch {
            condition: Box::new(BoolExpr::Matches {
                entity: target(),
                filter: Box::new(FilterExpr::All {
                    filters: vec![unit(), board()],
                }),
            }),
            then: vec![emit(Intent::SetOrientation {
                target: target(),
                orientation: Orientation::Ready,
            })],
            otherwise: Vec::new(),
        });
    }
    vec![Instruction::Branch {
        condition: Box::new(BoolExpr::All {
            conditions: vec![
                BoolExpr::Compare {
                    comparison: Comparison::Equal {},
                    left: IntExpr::Count {
                        entities: targets(),
                    },
                    right: IntExpr::Constant { value: 1 },
                },
                BoolExpr::Matches {
                    entity: target(),
                    filter: Box::new(filter),
                },
            ],
        }),
        then,
        otherwise: Vec::new(),
    }]
}

fn target() -> EntityExpr {
    EntityExpr::Target {
        bind: TARGET.into(),
    }
}

fn targets() -> EntitySetExpr {
    EntitySetExpr::Target {
        bind: TARGET.into(),
    }
}

fn unit() -> FilterExpr {
    FilterExpr::CardType {
        card_type: "unit".into(),
    }
}

fn board() -> FilterExpr {
    FilterExpr::AnyOf {
        filters: vec![zone("base"), zone("battlefield")],
    }
}

fn zone(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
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
    fn declaration_ties_each_zone_choice_to_the_single_unit() {
        for (profile, base) in [
            (Profile::Charm, json!(["base"])),
            (Profile::Ride, json!(["base"])),
            (Profile::Showstopper, json!([])),
            (Profile::TwilightStep, json!(["base"])),
        ] {
            let (play, _, _) = declaration(profile);
            let play = serde_json::to_value(play).unwrap();
            let selection = &play["declared_zone"];
            assert_eq!(selection["target"], play["targets"][0]["bind"]);
            assert_eq!(selection["bind"], DESTINATION);
            assert_eq!(selection["public_zones"], json!(["battlefield"]));
            // Default elision may omit the deliberately empty Base scope.
            assert_eq!(
                selection
                    .get("target_controller_zones")
                    .unwrap_or(&json!([])),
                &base
            );
            assert_eq!(selection["exclude_current"], true);
            assert_eq!(play["targets"][0]["count"], json!([1, 1]));
        }
    }

    #[test]
    fn ride_readies_independently_and_showstopper_buffs_before_the_move() {
        let (play, ride, timing) = declaration(Profile::Ride);
        assert!(matches!(timing, TimingOverride::Named { timing } if timing == "action"));
        let ride = serde_json::to_value(&ride[0]).unwrap();
        let first = &ride["then"][0]["intent"];
        assert_eq!(first["kind"], "move");
        assert_eq!(first["reason"], "relocate");
        assert_eq!(first["preserve_orientation"], true);
        assert_eq!(first["to"], json!({"kind":"input", "name":DESTINATION}));
        assert_eq!(
            ride["then"][1]["then"][0]["intent"]["kind"],
            "set_orientation"
        );
        assert_eq!(
            ride["condition"]["conditions"][1]["filter"],
            serde_json::to_value(&play.targets[0].item_filter).unwrap()
        );
        let (_, showstopper, _) = declaration(Profile::Showstopper);
        let showstopper = serde_json::to_value(&showstopper[0]).unwrap();
        assert_eq!(showstopper["then"][0]["intent"]["counter"], "buff");
        assert_eq!(showstopper["then"][1]["intent"]["kind"], "move");
    }

    #[test]
    fn twilight_step_rechecks_current_might_threshold() {
        let (_, body, _) = declaration(Profile::TwilightStep);
        let body = serde_json::to_value(&body[0]).unwrap();
        let threshold = &body["condition"]["conditions"][1]["filter"]["filters"][2];
        assert_eq!(threshold["left"]["stat"], "might");
        assert_eq!(threshold["comparison"]["kind"], "less_or_equal");
        assert_eq!(threshold["right"]["value"], 3);
    }
}
