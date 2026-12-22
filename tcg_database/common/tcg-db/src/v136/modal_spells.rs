//! Verified V136 choices made before the spell's single chain placement.

use serde_json::{Value, json};

use crate::ir::{
    CardBehaviorIR,
    declarations::{
        Cost, CostBundle, CostOverride, CostStage, GrantDuration, ModeSelection, PlayGrant,
        PlayMode, PlaySpec, RepeatCost, TargetSpec, TimingOverride,
    },
    expr::{FilterExpr, IntExpr},
};

use super::{
    LegacySlot, Unsupported, hidden::POWER_RESOURCES, instructions::lower_body_with_targets,
};

const CARD: &str = "riftbound:curtain-call";
const TEXT: &str = concat!(
    "[Repeat] — :rb_energy_1: / :rb_rune_rainbow: / :rb_energy_1: :rb_rune_rainbow: ",
    "_(You may pay each additional cost to repeat this spell’s effect.)_\n",
    "Choose one you haven’t already chosen —\n• Draw 1.\n",
    "• Deal 2 to a unit at a battlefield.\n• Deal 3 to a unit at a base.\n",
    "• Give a unit at a battlefield −4 :rb_might: this turn."
);
const FEES: [(&str, i32, i32); 3] = [
    ("energy", 1, 0),
    ("power", 0, 1),
    ("energy-and-power", 1, 1),
];
const MODES: [(&str, &str, &str, i32); 4] = [
    ("draw", "", "draw", 1),
    ("battlefield_damage", "battlefield", "damage", 2),
    ("base_damage", "base", "damage", 3),
    ("battlefield_weaken", "battlefield", "modify_might", -4),
];

pub(super) fn lower(
    slot: &LegacySlot,
    gameplay: &Value,
    card: &mut CardBehaviorIR,
) -> Result<bool, Unsupported> {
    if slot.card_id != CARD {
        return Ok(false);
    }
    if card.card != CARD || !matches_curtain_call(slot, gameplay) || card.play.is_some() {
        return Err(Unsupported::new(
            "modal_spell.curtain_call",
            "the verified fees, choices, printed data or play entry do not match",
        ));
    }
    card.play = Some(PlaySpec {
        default: Some(PlayGrant {
            id: None,
            origin_zones: vec!["hand".into()],
            target_filter: None,
            timing: TimingOverride::Inherit {},
            cost_override: CostOverride::Base {},
            condition: None,
            exit_replacement: None,
            duration: GrantDuration::Static {},
        }),
        repeat_costs: FEES
            .into_iter()
            .map(|(id, energy, power)| repeat_fee(id, energy, power))
            .collect(),
        modes: Some(ModeSelection {
            count: [1, 1],
            distinct: true,
            options: MODES
                .into_iter()
                .map(|(id, zone, operation, amount)| lower_mode(id, zone, operation, amount))
                .collect::<Result<_, _>>()?,
        }),
        ..PlaySpec::default()
    });
    Ok(true)
}

pub(super) fn verifies_intrinsic(slot: &LegacySlot, gameplay: &Value, name: &str) -> bool {
    name == "Repeat" && slot.card_id == CARD && matches_curtain_call(slot, gameplay)
}

fn matches_curtain_call(slot: &LegacySlot, gameplay: &Value) -> bool {
    slot.slot == "rules"
        && slot.status == "executable"
        && slot.revision_id == "8b9c1ccbff39d06d8775ea4ecbad85dbbe205d5ccd2b955678d8ce8935911452"
        && slot.program_sha256.as_deref()
            == Some("434214e4bb1db4bbee177a51416c7301d761df7b04b5a9a93a690962d2606aa0")
        && slot.source_text == TEXT
        && slot.metadata
            == json!({"compiler":"catalog","domains":["fury","mind"],"energy":4,
            "hidden":false,"keywords":["Repeat"],"kind":"spell","power":0,
            "repeat_costs": FEES.map(|(_, energy, power)| json!({"energy":energy,"power":power})),
            "spell_runtime_version":6,"timing":"normal"})
        && slot.instructions == signed_program()
        && gameplay
            == &json!({"cost":{"energy":4,"power":null},"stats":{"might":null,"might_bonus":null},
            "card_types":["spell"],"super_types":["signature"],"domains":["fury","mind"],
            "tags":[{"name":"Jhin","category":"legend"}],
            "keywords":[{"name":"Repeat","source_listed":true,"is_cost_keyword":true,"is_card_modifier":false,
                "occurrences":[{"slot":"rules","argument":"","parameters":null}]}],
            "deckbuilding":{"extra_legend_count_source":null,"extra_legends":null,"max_copies_override":null},
            "effect_constraints":{},"token_card_ids":[]})
}

fn signed_program() -> [Value; 1] {
    let choices = MODES.map(|(id, zone, operation, amount)| match operation {
        "draw" => json!({"id":id,"effect":{"kind":"draw","count":amount}}),
        "damage" => json!({"id":id,"effect":{"kind":"damage","amount":amount},
            "target_filter":{"location":zone,"target_kind":"unit"}}),
        _ => json!({"id":id,"effect":{"kind":"modify_might","delta":amount},
            "target_filter":{"location":zone,"target_kind":"unit"}}),
    });
    [json!({"op":"CallRule","args":{"rule":"riftbound.resolve_selected_mode","modes":choices}})]
}

fn repeat_fee(id: &str, energy: i32, power: i32) -> RepeatCost {
    let mut payments = Vec::new();
    if energy != 0 {
        payments.push(Cost::Resource {
            payer: None,
            resource: "energy".into(),
            amount: IntExpr::Constant { value: energy },
        });
    }
    if power != 0 {
        payments.push(Cost::AnyResource {
            payer: None,
            resources: POWER_RESOURCES.into_iter().map(str::to_owned).collect(),
            amount: IntExpr::Constant { value: power },
        });
    }
    RepeatCost {
        id: id.into(),
        cost: CostBundle {
            stages: vec![CostStage { payments }],
        },
        max_repetitions: 1,
        condition: None,
        extra_mode_selections: 1,
        extra_resolutions: 0,
    }
}

fn lower_mode(id: &str, zone: &str, operation: &str, amount: i32) -> Result<PlayMode, Unsupported> {
    let targets = (!zone.is_empty())
        .then(|| TargetSpec {
            bind: "target".into(),
            count: [1, 1],
            item_filter: FilterExpr::All {
                filters: vec![
                    FilterExpr::CardType {
                        card_type: "unit".into(),
                    },
                    FilterExpr::ZoneKind { zone: zone.into() },
                ],
            },
            group_constraint: None,
        })
        .into_iter()
        .collect::<Vec<_>>();
    let tape = match operation {
        "draw" => json!({"op":"Draw","args":{"count":amount}}),
        "damage" => json!({"op":"CallRule","args":{
            "rule":"riftbound.deal_damage","amount":amount,"target":"$target"
        }}),
        _ => json!({"op":"ModifyStat","args":{
            "stat":"might","delta":amount,"duration":"end_of_turn","targets":"$target"
        }}),
    };
    Ok(PlayMode {
        chain_target: None,
        declared_zone: None,
        id: id.into(),
        condition: None,
        additional_cost: None,
        body: lower_body_with_targets(&[tape], &targets)?,
        targets,
    })
}
