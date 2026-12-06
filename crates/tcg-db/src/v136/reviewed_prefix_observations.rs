//! V136 prefix inspection with signed private or public disposition.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, Effect, EventFilter, GrantDuration, PlayGrant,
        PlaySpec, TimingOverride, TriggerCapture,
    },
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr, ZoneExpr},
    instructions::{
        Instruction, Intent, PrefixRemainder, PrefixSelection, PrintedCardFilter, PrintedStatBounds,
    },
};

use super::{LegacySlot, Unsupported, spells::install_hand_resolution};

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
        card: "riftbound:lightning-rush",
        revision: "af0315dbf68b505932d351ef32ecf05085f6e8c10f3cbbeb6f191c1b935bee64",
        source: "a70ee86d76003cc96dcf9e3b35ef548f93a4457bfac3daf27d6853f110783040",
        program: "30d26042ee41641cdb353cdfe2619fccb4ca5835ec3c344a16253c0a2c83170d",
        metadata: "2e267558cb57fba5b6456ebc8807f8050eb81d91485656644421fceed433ad5f",
        gameplay: "17537753b19ff0aa0e22ae3377534a13dc4e3822da9eb2413efe9504e086cfc0",
    },
    Pin {
        card: "riftbound:raving-witness",
        revision: "55b9dd0379c8aa3f24a6bc30d897108deba0e16b14a42d023ae28f0004e9f78a",
        source: "3e87f018e885552e67ac74ad9e4c74b16cf5558eb0f23bbc6793605b7a08e530",
        program: "549000f5d9595eff0b50d853071d7b26fd2462828f1f0815d57ff4280ce0ca75",
        metadata: "4bc9fc583735aa33d95a10d9b54d07db7c5d7c5fb7c8b47865d57a4c9f9a03d5",
        gameplay: "697eae2570d3544baa143201aa03e8d46f5b69fcaaa9388550ced03c0977d4f0",
    },
];

fn verify(slot: &LegacySlot, gameplay: &Value) -> Result<Option<&'static Pin>, Unsupported> {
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
            "riftbound.reviewed_deck_observation",
            "the signed inspection source, complete choice tape, or destination gameplay changed",
        ));
    }
    Ok(Some(pin))
}

pub(super) fn mentions(slot: &LegacySlot, gameplay: &Value) -> &'static [&'static str] {
    if verify(slot, gameplay)
        .is_ok_and(|pin| pin.is_some_and(|pin| pin.card == "riftbound:raving-witness"))
    {
        &["Mighty"]
    } else {
        &[]
    }
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verify(slot, gameplay)? else {
        return Ok(false);
    };
    match pin.card {
        "riftbound:lightning-rush" => install_hand_resolution(
            card,
            &slot.slot,
            TimingOverride::Inherit {},
            PlaySpec {
                alt_routes: vec![lightning_flow()],
                ..PlaySpec::default()
            },
            vec![inspect(
                3,
                PrefixSelection::LookThenOptionalDrawOne {},
                PrefixRemainder::ToZone {
                    zone: owned("trash"),
                },
                &["unit", "gear", "spell"],
                Vec::new(),
            )],
        )?,
        "riftbound:raving-witness" => card.effects.push(Effect::Triggered {
            id: "rules-reveal".into(),
            active_zones: vec!["base".into(), "battlefield".into()],
            event: Box::new(EventFilter {
                event: "move".into(),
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
            optional: false,
            chooser: None,
            player_target: None,
            zone_target: None,
            finalization_cost: None,
            targets: Vec::new(),
            condition: None,
            usage_limit: None,
            body: vec![inspect(
                1,
                PrefixSelection::RevealThenAutomatic {},
                PrefixRemainder::RandomizedBottom {},
                &["unit"],
                vec![PrintedStatBounds {
                    stat: "might".into(),
                    min: Some(5),
                    max: None,
                    missing: None,
                }],
            )],
        }),
        _ => unreachable!("verified V136 prefix observation"),
    }
    Ok(true)
}

fn lightning_flow() -> PlayGrant {
    let payments = [("energy", 2), ("power_wild", 1)]
        .into_iter()
        .map(|(resource, value)| Cost::Resource {
            payer: None,
            resource: resource.into(),
            amount: IntExpr::Constant { value },
        })
        .collect();
    PlayGrant {
        id: Some(super::flow::FLOW_ROUTE_ID.into()),
        origin_zones: vec!["trash".into()],
        target_filter: None,
        timing: TimingOverride::Inherit {},
        cost_override: CostOverride::Alternative {
            cost: CostBundle {
                stages: vec![CostStage { payments }],
            },
        },
        condition: Some(BoolExpr::ZoneEquals {
            left: ZoneExpr::EntityZone {
                entity: EntityExpr::SelfEntity {},
            },
            right: owned("trash"),
        }),
        exit_replacement: Some(ZoneExpr::Owned {
            zone: "banish".into(),
            owner: PlayerExpr::Owner {
                entity: EntityExpr::SelfEntity {},
            },
        }),
        duration: GrantDuration::Static {},
    }
}

fn inspect(
    max_count: u16,
    selection: PrefixSelection,
    remainder: PrefixRemainder,
    kinds: &[&str],
    stat_bounds: Vec<PrintedStatBounds>,
) -> Instruction {
    Instruction::EmitIntent {
        intent: Box::new(Intent::InspectPrefix {
            player: PlayerExpr::Actor {},
            zone: owned("deck"),
            max_count,
            selection,
            filter: PrintedCardFilter {
                card_types: kinds.iter().map(|kind| (*kind).into()).collect(),
                exclude_tokens: false,
                stat_bounds,
            },
            selected_to: owned("hand"),
            remainder,
        }),
        bind: None,
    }
}

fn owned(zone: &str) -> ZoneExpr {
    ZoneExpr::Owned {
        zone: zone.into(),
        owner: PlayerExpr::Actor {},
    }
}

fn matches_json_digest(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}
