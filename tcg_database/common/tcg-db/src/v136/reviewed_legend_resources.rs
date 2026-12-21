//! Audited immediate Add activations with a restricted spending purpose.

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::ir::{
    CardBehaviorIR,
    declarations::{Cost, CostBundle, CostStage, Effect, ObjectCostAction, TimingOverride},
    expr::{BoolExpr, EntityExpr, FilterExpr, IntExpr, PlayerExpr},
    instructions::Orientation,
};

use super::{LegacySlot, Unsupported};

struct Pin {
    card: &'static str,
    revision: &'static str,
    text: &'static str,
    program: &'static str,
    metadata: &'static str,
    gameplay: &'static str,
    resource: &'static str,
}

const PINS: &[Pin] = &[
    Pin {
        card: "riftbound:daughter-of-the-void",
        revision: "ebbeac9c96ece882f3aa3aab7c2cdebd632ee2d360cc4749f30bb7da4bd786d0",
        text: "56fa8ed81eb0637bd091b5ef3160734432748d0adf259ef335e82d0d1fa3944f",
        program: "4d635f244ecc3fdab7ec10a35bf289d4cd41056f9b163ea7443916fe43d8fa02",
        metadata: "0dae7276332d8473b93e985bff393a562d5953cf8dd1f6c9f51fac5982b7e6e6",
        gameplay: "27ac386e240c3d1da694f45717af9bdb716a87024c99a5a6a710276e1d5bea64",
        resource: "power_spell",
    },
    Pin {
        card: "riftbound:fire-below-the-mountain",
        revision: "510fa149053c3e5e6e62b063d979daaaa606f1cb1a77d7cc23d51e386e924e15",
        text: "4eeeac87030872a9f29074465d6a9b6581cee3e3f5580b054bd181a9a40b72b8",
        program: "16b2c528e08c78b00ac54be560f181dfee1c714d3865ebfcad972fa538a52e41",
        metadata: "443f3f7c7e86512c8175cb95fd9f43b28d0c26269ae1b681c07d7be1ec75dfbb",
        gameplay: "7907ab77e88a6de957b4e36a7a8a2c1c4470a1714ea382e0f5e5b00498761576",
        resource: "power_gear",
    },
    Pin {
        card: "riftbound:scorn-of-the-moon",
        revision: "a44484d5e86fd7710c12ed47ebacc32569c316f8104e3c26ea223d702ebb0719",
        text: "9323539e732d1604e36010fbb828dc3a650e179d205d396066c166f106a30dd8",
        program: "3b079c0d6c4d25619a2055889d7a4983af10123484939806b3fe9aed835994b8",
        metadata: "25a52e93754003a99b509fbd631eda072c1d4ef1cd2ecfd9150e8634e4346803",
        gameplay: "befe43e01b765fa4c5d55b13b48c7ec30a473ab662aec41fea50c96371c84896",
        resource: "energy_showdown",
    },
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let Some(pin) = verified(slot, gameplay)? else {
        return Ok(false);
    };
    if card.card != pin.card {
        return Err(unsupported());
    }
    let ready = || FilterExpr::Orientation {
        orientation: Orientation::Ready,
    };
    card.effects.push(Effect::Activated {
        id: "rules-0".into(),
        active_zones: vec!["legend".into()],
        timing: TimingOverride::ImmediateNamed {
            timing: "resource_ability".into(),
        },
        condition: Some(BoolExpr::Matches {
            entity: EntityExpr::SelfEntity {},
            filter: Box::new(FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: "legend".into(),
                    },
                    FilterExpr::ControlledBy {
                        player: PlayerExpr::Actor {},
                    },
                    ready(),
                ],
            }),
        }),
        cost: CostBundle {
            stages: vec![CostStage {
                payments: vec![
                    Cost::Object {
                        action: ObjectCostAction::Exhaust {},
                        candidates: FilterExpr::All {
                            filters: vec![
                                FilterExpr::Entity {
                                    entity: EntityExpr::SelfEntity {},
                                },
                                ready(),
                            ],
                        },
                        count: [1, 1],
                        bind: None,
                    },
                    Cost::Credit {
                        player: PlayerExpr::Actor {},
                        resource: pin.resource.into(),
                        amount: IntExpr::Constant { value: 1 },
                    },
                ],
            }],
        },
        targets: Vec::new(),
        objects_before_targets: false,
        usage_limit: None,
        allow_consumed_source: false,
        body: Vec::new(),
    });
    Ok(true)
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    matches!(name, "Add" | "Reaction") && verified(slot, gameplay).is_ok_and(|pin| pin.is_some())
}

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
        || !matches_digest(slot.source_text.as_bytes(), pin.text)
        || !matches_json(&slot.instructions, pin.program)
        || !matches_json(&slot.metadata, pin.metadata)
        || !matches_json(gameplay, pin.gameplay)
    {
        return Err(unsupported());
    }
    Ok(Some(pin))
}

fn matches_json(value: &impl Serialize, expected: &str) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| matches_digest(&bytes, expected))
}

fn matches_digest(bytes: &[u8], expected: &str) -> bool {
    format!("{:x}", Sha256::digest(bytes)) == expected
}

fn unsupported() -> Unsupported {
    Unsupported::new(
        "resource_ability.scoped_legend",
        "the signed Legend source, scoped credit registration, or printed gameplay changed",
    )
}
