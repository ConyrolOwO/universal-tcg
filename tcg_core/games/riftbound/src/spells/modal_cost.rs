use std::collections::VecDeque;

use tcg_core::play::{Payment, ResourceId};
use tcg_ir::play_spec::{RepeatCostRef, SymbolRef};

use super::{
    CostBundle, EvalContext, ExprHost, PaymentRef, ResourcePools, SeatId, SpellError,
    SpellGapReason, Spells, SpendingScope, VmError,
    ordered_strikes::{ORDERED_DEFLECT_COMPONENT, OrderedCost},
};
use crate::resources::RuneDomain;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ModalFee {
    pub(super) id: u32,
    pub(super) energy: u32,
    pub(super) power: u32,
}

impl ModalFee {
    pub(super) fn read(
        spells: &Spells<'_>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        cost: &RepeatCostRef<'_>,
    ) -> Result<Self, SpellError> {
        let unsupported = || SpellError::NeedsRule(SpellGapReason::Declaration);
        if cost.max_repetitions != 1
            || cost.extra_mode_selections != 1
            || cost.extra_resolutions != 0
            || cost.condition.is_some()
        {
            return Err(unsupported());
        }
        let [stage] = cost.cost.stages.as_slice() else {
            return Err(unsupported());
        };
        let mut energy = None;
        let mut power = None;
        for payment in &stage.payments {
            let (value, amount) = match payment {
                PaymentRef::Resource {
                    payer: None,
                    resource,
                    amount,
                } if resource.id == spells.energy && energy.is_none() => (&mut energy, amount),
                PaymentRef::AnyResource {
                    payer: None,
                    resources,
                    amount,
                } if all_power_domains(resources) && power.is_none() => (&mut power, amount),
                _ => return Err(unsupported()),
            };
            *value = Some(
                u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                    .map_err(|_| unsupported())?,
            );
        }
        if energy.is_none() && power.is_none() {
            return Err(unsupported());
        }
        Ok(Self {
            id: cost.id.index,
            energy: energy.unwrap_or_default(),
            power: power.unwrap_or_default(),
        })
    }
}

fn all_power_domains(resources: &[SymbolRef<'_>]) -> bool {
    resources.len() == RuneDomain::ALL.len()
        && RuneDomain::ALL.into_iter().all(|domain| {
            resources
                .iter()
                .any(|symbol| symbol.name.strip_prefix("power_") == Some(domain.name()))
        })
}

/// Quote all modal fees and Deflect against the same provisional resource plan.
pub(super) fn quote_modal_cost(
    funding: &OrderedCost<'_, '_>,
    pools: &ResourcePools,
    fees: &[ModalFee],
    target_tax: u32,
) -> Result<CostBundle, SpellError> {
    if fees.is_empty() {
        return funding
            .plan(pools, target_tax)
            .ok_or(SpellError::Unaffordable);
    }
    let mut box_cost = funding.base.clone();
    let target_tax = target_tax.saturating_sub(box_cost.power.deflect_credit());
    let mut flex_power = target_tax;
    for (index, fee) in fees.iter().enumerate() {
        if fee.id == ORDERED_DEFLECT_COMPONENT
            || fees[..index].iter().any(|earlier| earlier.id == fee.id)
        {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        box_cost.energy = box_cost
            .energy
            .checked_add(fee.energy)
            .ok_or(SpellError::Unaffordable)?;
        flex_power = flex_power
            .checked_add(fee.power)
            .ok_or(SpellError::Unaffordable)?;
    }

    let legends = &funding.spells.legends;
    let mut quote = legends
        .quote_box(
            funding.runes,
            funding.world,
            pools,
            funding.actor,
            &box_cost,
            funding.spending,
        )
        .ok_or(SpellError::Unaffordable)?;
    // Reserve the quoted physical runes and printed Power before allocating
    // flexible Power. Keep this reservation flat until all funding is chosen.
    let flexible = if flex_power == 0 {
        Vec::new()
    } else {
        funding
            .deflect(pools, &quote, flex_power)
            .ok_or(SpellError::Unaffordable)?
    };
    let [stage] = quote.stages.as_mut_slice() else {
        return Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice));
    };
    let actor = funding.actor;
    let mut printed_energy = funding.base.energy;
    let mut energy = VecDeque::new();
    let showdown_energy = legends.resource_id(SpendingScope::Showdown);
    for payment in std::mem::take(stage) {
        match payment {
            Payment::Spend {
                payer,
                resource,
                amount,
            } if resource == funding.runes.energy() || Some(resource) == showdown_energy => {
                let printed = printed_energy.min(amount);
                printed_energy -= printed;
                if printed != 0 {
                    stage.push(Payment::Spend {
                        payer,
                        resource,
                        amount: printed,
                    });
                }
                if amount > printed {
                    energy.push_back((resource, amount - printed));
                }
            }
            other => stage.push(other),
        }
    }
    let mut power = VecDeque::new();
    for payment in flexible {
        match payment {
            Payment::Spend {
                resource, amount, ..
            } => power.push_back((resource, amount)),
            production => stage.push(production),
        }
    }
    // Production precedes every spending component which may use its credit.
    for fee in fees {
        let mut payments = Vec::new();
        allocate(&mut energy, actor, fee.energy, &mut payments)?;
        allocate(&mut power, actor, fee.power, &mut payments)?;
        stage.push(component(fee.id, payments));
    }
    if target_tax != 0 {
        let mut payments = Vec::new();
        allocate(&mut power, actor, target_tax, &mut payments)?;
        stage.push(component(ORDERED_DEFLECT_COMPONENT, payments));
    }
    debug_assert!(printed_energy == 0 && energy.is_empty() && power.is_empty());
    Ok(quote)
}

fn allocate(
    spends: &mut VecDeque<(ResourceId, u32)>,
    payer: SeatId,
    mut amount: u32,
    payments: &mut Vec<Payment>,
) -> Result<(), SpellError> {
    while amount != 0 {
        let (resource, available) = spends.pop_front().ok_or(SpellError::Unaffordable)?;
        let taken = amount.min(available);
        if available > taken {
            spends.push_front((resource, available - taken));
        }
        payments.push(Payment::Spend {
            payer,
            resource,
            amount: taken,
        });
        amount -= taken;
    }
    Ok(())
}

fn component(id: u32, payments: Vec<Payment>) -> Payment {
    Payment::Component {
        id,
        bundle: CostBundle {
            stages: vec![payments],
        },
    }
}

#[cfg(test)]
mod tests {
    use std::{env, fs};

    use tcg_core::{
        CardDefId, EntityRef, EntityState, Location, play::PaymentFact, random::Xoshiro256PlusPlus,
    };
    use tcg_ir::{
        play_spec::read_play_spec,
        vm::{Bindings, TargetBindings},
    };
    use tcg_pack::{
        DeckSpec,
        game_pack::{PackBytes, read_pack},
    };

    use super::*;
    use crate::{
        legend_resources::{SpendContext, SpendPurpose},
        resources::{BoxCost, PowerRequirement, RuneActionKind, RuneRules},
        setup::{Opening, OpeningProgress, READY, SeatZone},
    };

    struct Constants;

    impl ExprHost for Constants {
        fn entities(&self) -> Vec<EntityRef> {
            Vec::new()
        }
    }

    #[test]
    #[ignore = "requires the signed V136 Curtain Call archive at TCG_RIFTBOUND_CURTAIN_CALL_PACK"]
    fn v136_modal_reserves_printed_power_then_pays_repeat_and_deflect() {
        let bytes = fs::read(env::var_os("TCG_RIFTBOUND_CURTAIN_CALL_PACK").unwrap()).unwrap();
        let mut aligned = PackBytes::with_capacity(bytes.len());
        aligned.extend_from_slice(&bytes);
        let pack = read_pack(&aligned).unwrap();
        let actor = SeatId::new(0).unwrap();
        let deck: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ))
        .unwrap();
        let deck: DeckSpec = serde_json::from_value(deck["deck"].clone()).unwrap();
        let mut opening = Opening::new(
            &pack,
            [&deck, &deck],
            Some(actor),
            Xoshiro256PlusPlus::from_seed(2402),
        )
        .unwrap();
        for _ in 0..2 {
            let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
                panic!("expected mulligan")
            };
            opening.submit_mulligan(actor, request_id, &[]).unwrap();
        }
        let entry = opening.into_beginning().unwrap();
        let mut world = entry.world;
        let zones = entry.zones;
        let definition = |slug: &str| {
            CardDefId(
                pack.body
                    .cards
                    .iter()
                    .position(|card| {
                        pack.body.strings[card.card_id.to_native() as usize].as_str() == slug
                    })
                    .unwrap() as u32,
            )
        };
        let mut place = |slug, role| {
            let zone = zones.owned(actor, role).unwrap();
            let slot = world.members(zone).unwrap().len() as u16;
            let entity = world
                .add_entity(
                    EntityState {
                        definition: definition(slug),
                        owner: actor,
                        controller: actor,
                        orientation: READY,
                        ..EntityState::default()
                    },
                    Location { zone, slot },
                )
                .unwrap();
            world.bind_entity(entity).unwrap()
        };
        let source = place("riftbound:curtain-call", SeatZone::Hand);
        let body = place("riftbound:body-rune", SeatZone::Runes);
        let spells = Spells::from_pack(pack.body, zones).unwrap();
        let runes = RuneRules::read(&pack, zones).unwrap();
        let spec = read_play_spec(pack.body, definition("riftbound:curtain-call"))
            .unwrap()
            .unwrap();
        let eval = EvalContext {
            program: spec.program(),
            pack: pack.body,
            host: &Constants,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
            actor,
            source,
        };
        let fees: Vec<_> = spec
            .repeat_costs
            .iter()
            .map(|fee| ModalFee::read(&spells, &eval, fee).unwrap())
            .collect();
        assert_eq!(
            fees.iter()
                .map(|fee| (fee.energy, fee.power))
                .collect::<Vec<_>>(),
            [(1, 0), (0, 1), (1, 1)]
        );
        let fee = fees[2];
        let base = BoxCost {
            energy: 2,
            power: PowerRequirement::OneOf {
                amount: 1,
                domains: vec![RuneDomain::Mind],
            },
        };
        let funding = OrderedCost {
            spells: &spells,
            world: &world,
            runes: &runes,
            actor,
            base: &base,
            spending: SpendContext {
                purpose: SpendPurpose::Spell,
                during_showdown: false,
            },
        };
        let mut pools = ResourcePools::default();
        pools.set(actor, runes.energy(), 2).unwrap();
        pools.set(actor, runes.power(RuneDomain::Body), 1).unwrap();
        assert!(matches!(
            quote_modal_cost(&funding, &pools, &[fee], 1),
            Err(SpellError::Unaffordable)
        ));
        pools.set(actor, runes.power(RuneDomain::Mind), 1).unwrap();
        assert!(matches!(
            quote_modal_cost(&funding, &pools, &[fee], 2),
            Err(SpellError::Unaffordable)
        ));
        assert!(matches!(
            quote_modal_cost(&funding, &pools, &[fee, fee], 1),
            Err(SpellError::NeedsRule(SpellGapReason::Declaration))
        ));
        assert!(matches!(
            quote_modal_cost(
                &funding,
                &pools,
                &[ModalFee {
                    energy: u32::MAX,
                    ..fee
                }],
                1
            ),
            Err(SpellError::Unaffordable)
        ));
        let quote = quote_modal_cost(&funding, &pools, &[fee], 1).unwrap();
        let receipt = runes
            .pay_trigger_cost(&mut world, &mut pools, actor, source, &quote)
            .unwrap();
        let spend = |resource| PaymentFact::Spent {
            payer: actor,
            resource,
            amount: 1,
        };
        let component = |id| {
            receipt
                .stages
                .iter()
                .flatten()
                .find_map(|fact| match fact {
                    PaymentFact::Component {
                        id: actual,
                        receipt,
                    } if *actual == id => Some(receipt),
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(
            component(fee.id).stages,
            [vec![
                spend(runes.energy()),
                spend(runes.power(RuneDomain::Body))
            ]]
        );
        assert_eq!(
            component(ORDERED_DEFLECT_COMPONENT).stages,
            [vec![spend(runes.power(RuneDomain::Body))]]
        );
        for kind in [RuneActionKind::Exhaust, RuneActionKind::Recycle] {
            assert_eq!(
                receipt
                    .stages
                    .iter()
                    .flatten()
                    .filter(|fact| **fact
                        == PaymentFact::Activated {
                            ability: kind as u16,
                            source: body
                        })
                    .count(),
                1
            );
        }
        for resource in [
            runes.energy(),
            runes.power(RuneDomain::Mind),
            runes.power(RuneDomain::Body),
        ] {
            assert_eq!(pools.amount(actor, resource), Some(0));
        }
    }
}
