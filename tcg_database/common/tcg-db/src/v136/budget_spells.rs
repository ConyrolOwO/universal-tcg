//! Verified V136 spell declarations with a total derived-stat cap.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{PlaySpec, TargetSpec, TimingOverride},
    expr::{Comparison, EntityExpr, FilterExpr, GroupExpr, IntExpr, PlayerExpr},
};

use super::{LegacySlot, Unsupported, hidden, instructions::lower_body_with_targets, spells};

const TARGET: &str = "target";
const DECREE: &str = "riftbound:decree-of-discord";
const FOX_FIRE: &str = "riftbound:fox-fire";

#[derive(Clone, Copy)]
enum Spell {
    Decree,
    FoxFire,
}

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    let spell = match (slot.card_id.as_str(), slot.slot.as_str()) {
        (DECREE, "rules") => Spell::Decree,
        (FOX_FIRE, "rules") => Spell::FoxFire,
        _ => return Ok(false),
    };
    let (revision, program) = spell.identity();
    if card.card != slot.card_id
        || slot.status != "executable"
        || slot.revision_id != revision
        || slot.program_sha256.as_deref() != Some(program)
        || slot.source_text != spell.source_text()
        || slot.metadata != spell.metadata()
        || slot.instructions != [spell.instruction()]
        || !spell.matches_gameplay(gameplay)
    {
        return Err(Unsupported::new(
            "budget_spell.signed_slot",
            "the frozen spell, target budget, complete tape or effective profile changed",
        ));
    }

    let mut play = PlaySpec {
        targets: vec![spell.targets()],
        ..PlaySpec::default()
    };
    let timing = match spell {
        Spell::Decree => TimingOverride::Inherit {},
        Spell::FoxFire => {
            let mut concealed = hidden::concealment(true);
            concealed.reveal_requires_target_candidate = true;
            play.concealed = Some(concealed);
            TimingOverride::Named {
                timing: "action".into(),
            }
        }
    };
    let body = lower_body_with_targets(&slot.instructions, &play.targets)?;
    spells::install_hand_resolution(card, &slot.slot, timing, play, body)?;
    Ok(true)
}

impl Spell {
    fn identity(self) -> (&'static str, &'static str) {
        match self {
            Self::Decree => (
                "2804e2154113d422c2af46fe68722aa56eb12b0ba889b870d2c7f76f2b76cbe8",
                "646e700e0c5a6b5e54f46e537ae133b01af974e44df821eeb1369afcb1d58860",
            ),
            Self::FoxFire => (
                "632482ebb7406cbf40687c98eba8c7ed192492c2e2bb91939908fd6b6e581194",
                "94e879ea6da9c268bef54437190c8a1ce917e415d4b8ace7c9ff3b37a34950c7",
            ),
        }
    }

    fn source_text(self) -> &'static str {
        match self {
            Self::Decree => {
                "Return any number of enemy Order _(:rb_rune_order:)_ units with total Might 5 or less to their owners’ hands."
            }
            Self::FoxFire => concat!(
                "[Hidden] _(Hide now for :rb_rune_rainbow: to react with later for :rb_energy_0:.)_\n",
                "[Action] _(Play on your turn or in showdowns.)_\n",
                "Kill any number of units at a battlefield with total Might 4 or less."
            ),
        }
    }

    fn metadata(self) -> Value {
        match self {
            Self::Decree => json!({
                "compiler":"catalog","domains":["chaos"],"energy":1,"hidden":false,"keywords":[],
                "kind":"spell","power":1,"spell_runtime_version":5,"timing":"normal",
                "target_count":[0,null],"target_constraint":{"max_total_might":5},
                "target_filter":{"controller":"enemy","domain":"order","target_kind":"unit"},
            }),
            Self::FoxFire => json!({
                "compiler":"catalog","domains":["calm","mind"],"energy":3,"hidden":true,
                "keywords":["Action","Hidden"],"kind":"spell","power":0,"spell_runtime_version":6,
                "timing":"action","target_count":[0,null],"target_constraint":{"max_total_might":4,"same_location":true},
                "target_filter":{"location":"battlefield","target_kind":"unit"},
            }),
        }
    }

    fn instruction(self) -> Value {
        let args = match self {
            Self::Decree => {
                json!({"rule":"riftbound.return_units_to_owner_hand","targets":"$target"})
            }
            Self::FoxFire => json!({"rule":"riftbound.kill","target":"$target"}),
        };
        json!({"op":"CallRule","args":args})
    }

    fn matches_gameplay(self, gameplay: &Value) -> bool {
        let (domains, cost) = match self {
            Self::Decree => (json!(["chaos"]), json!({"energy":1,"power":1})),
            Self::FoxFire => (json!(["calm", "mind"]), json!({"energy":3,"power":null})),
        };
        let keywords = match self {
            Self::Decree => gameplay
                .get("keywords")
                .is_none_or(|keywords| keywords == &json!([])),
            Self::FoxFire => gameplay["keywords"] == fox_keywords(),
        };
        keywords
            && gameplay["card_types"] == json!(["spell"])
            && gameplay["domains"] == domains
            && gameplay["cost"] == cost
            && gameplay["stats"] == json!({"might":null,"might_bonus":null})
            && gameplay["token_card_ids"] == json!([])
            && gameplay
                .get("effect_constraints")
                .is_none_or(|constraints| constraints == &json!({}))
    }

    fn targets(self) -> TargetSpec {
        let max = match self {
            Self::Decree => 5,
            Self::FoxFire => 4,
        };
        let cap = GroupExpr::SumNonnegativeStat {
            stat: "might".into(),
            comparison: Comparison::LessOrEqual {},
            right: IntExpr::Constant { value: max },
        };
        let mut filters = vec![FilterExpr::CardType {
            card_type: "unit".into(),
        }];
        let group_constraint = match self {
            Self::Decree => {
                filters.extend([
                    FilterExpr::AnyOf {
                        filters: vec![zone_kind("base"), zone_kind("battlefield")],
                    },
                    FilterExpr::Not {
                        filter: Box::new(FilterExpr::ControlledBy {
                            player: PlayerExpr::Actor {},
                        }),
                    },
                    FilterExpr::PrintedListContains {
                        field: "domains".into(),
                        item_field: None,
                        value: "order".into(),
                    },
                ]);
                cap
            }
            Self::FoxFire => {
                filters.push(zone_kind("battlefield"));
                GroupExpr::All {
                    constraints: vec![GroupExpr::SameZone {}, cap],
                }
            }
        };
        filters.push(FilterExpr::Compare {
            comparison: Comparison::LessOrEqual {},
            left: IntExpr::DerivedStat {
                entity: EntityExpr::CurrentTarget {},
                stat: "might".into(),
            },
            right: IntExpr::Constant { value: max },
        });
        TargetSpec {
            bind: TARGET.into(),
            // The frozen null maximum is the number of physical eligible candidates.
            count: [0, u16::MAX],
            item_filter: FilterExpr::All { filters },
            group_constraint: Some(group_constraint),
        }
    }
}

fn fox_keywords() -> Value {
    json!(
        [("Hidden", true), ("Action", false)].map(|(name, modifier)| json!({
            "name":name,"source_listed":true,"is_cost_keyword":false,"is_card_modifier":modifier,
            "occurrences":[{"slot":"rules","argument":"","parameters":null}]
        }))
    )
}

fn zone_kind(zone: &str) -> FilterExpr {
    FilterExpr::ZoneKind { zone: zone.into() }
}

#[cfg(test)]
mod tests {
    use sha2::{Digest, Sha256};

    use super::*;

    fn fixture(spell: Spell) -> (LegacySlot, Value, CardBehaviorIR) {
        let (id, domains, cost, keywords) = match spell {
            Spell::Decree => (
                DECREE,
                json!(["chaos"]),
                json!({"energy":1,"power":1}),
                json!([]),
            ),
            Spell::FoxFire => (
                FOX_FIRE,
                json!(["calm", "mind"]),
                json!({"energy":3,"power":null}),
                fox_keywords(),
            ),
        };
        let (revision, program) = spell.identity();
        let instructions = vec![spell.instruction()];
        let digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&instructions).unwrap())
        );
        assert_eq!(digest, program);
        let slot = LegacySlot {
            card_id: id.into(),
            revision_id: revision.into(),
            slot: "rules".into(),
            status: "executable".into(),
            source_text: spell.source_text().into(),
            instructions,
            metadata: spell.metadata(),
            program_sha256: Some(digest),
        };
        let gameplay = json!({
            "card_types":["spell"],"domains":domains,"cost":cost,"keywords":keywords,
            "stats":{"might":null,"might_bonus":null},"token_card_ids":[],
        });
        let card = serde_json::from_value(json!({"card":id})).unwrap();
        (slot, gameplay, card)
    }

    #[test]
    fn budget_spells_share_item_eligibility_and_total_caps_across_paths() {
        let (slot, gameplay, mut card) = fixture(Spell::Decree);
        assert!(lower(&slot, &gameplay, &mut card).unwrap());
        let spec = serde_json::to_value(card).unwrap();
        let target = &spec["play"]["targets"][0];
        assert_eq!(target["count"], json!([0, u16::MAX]));
        assert_eq!(
            target["item_filter"]["filters"][3],
            json!({"kind":"printed_list_contains","field":"domains","value":"order"})
        );
        assert_eq!(target["item_filter"]["filters"][4]["right"]["value"], 5);
        assert_eq!(target["group_constraint"]["kind"], "sum_nonnegative_stat");
        assert_eq!(target["group_constraint"]["right"]["value"], 5);
        assert_eq!(
            spec["effects"][0]["body"][0]["then"][0]["intent"]["kind"],
            "return_to_owner"
        );

        let (slot, gameplay, mut card) = fixture(Spell::FoxFire);
        assert!(lower(&slot, &gameplay, &mut card).unwrap());
        let spec = serde_json::to_value(card).unwrap();
        let target = &spec["play"]["targets"][0];
        assert_eq!(target["count"], json!([0, u16::MAX]));
        assert_eq!(target["item_filter"]["filters"][2]["right"]["value"], 4);
        assert_eq!(
            target["group_constraint"]["constraints"][0]["kind"],
            "same_zone"
        );
        assert_eq!(
            target["group_constraint"]["constraints"][1]["kind"],
            "sum_nonnegative_stat"
        );
        assert_eq!(
            target["group_constraint"]["constraints"][1]["right"]["value"],
            4
        );
        assert_eq!(spec["play"]["concealed"]["target_scope"], "locked_zone");
        assert_eq!(
            spec["play"]["concealed"]["reveal_requires_target_candidate"],
            true
        );
        assert_eq!(
            spec["effects"][0]["body"][0]["then"][0]["intent"]["kind"],
            "destroy"
        );
    }

    #[test]
    fn budget_spells_reject_changed_domain_or_concealment() {
        let (mut slot, gameplay, mut card) = fixture(Spell::Decree);
        slot.metadata["target_filter"]["domain"] = json!("chaos");
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none());

        let (slot, mut gameplay, mut card) = fixture(Spell::FoxFire);
        gameplay["keywords"] = json!([]);
        assert!(lower(&slot, &gameplay, &mut card).is_err());
        assert!(card.play.is_none());
    }
}
