//! Read continuous deployment and unit effects from live, public sources.

use super::*;
use crate::pack_symbol;

impl BoardView<'_, '_> {
    pub(super) fn public_permanents(&self) -> impl Iterator<Item = EntityRef> {
        let catalog = &self.model.catalog;
        (0..self.world.zone_count())
            .map(ZoneId)
            .filter(move |&zone| {
                self.zone_kind(zone).is_some_and(|kind| {
                    [
                        catalog.legend_kind,
                        catalog.base_kind,
                        catalog.battlefield_kind,
                    ]
                    .contains(&Some(kind))
                })
            })
            .flat_map(|zone| self.world.members(zone).unwrap_or_default())
            .filter_map(|&id| self.world.bind_entity(id))
    }

    fn has_entry_rule(&self, actor: SeatId, predicate: impl Fn(VmModifier) -> bool) -> bool {
        let table = &self.model.catalog.entry_rules;
        !table.is_empty()
            && self.public_permanents().any(|source| {
                self.card_definition(source)
                    .and_then(|card| table.get(&card))
                    .into_iter()
                    .flatten()
                    .any(|spec| {
                        spec.modifiers_for_actor(self, source, source, actor)
                            .is_ok_and(|changes| changes.into_iter().any(&predicate))
                    })
            })
    }

    pub(crate) fn restricts_entry_rule(&self, actor: SeatId, action: &str) -> bool {
        self.has_entry_rule(actor, |change| {
            let VmModifier::Restriction(reference) = change else {
                return false;
            };
            tcg_ir::static_spec::unconditional_action_restriction(
                self.model.catalog.pack,
                reference,
            )
            .is_ok_and(|restriction| restriction.is_some_and(|value| value.name == action))
        })
    }

    pub(crate) fn grants_open_play(&self, actor: SeatId) -> bool {
        let open = pack_symbol(self.model.catalog.pack, "trait", "play_to_open");
        self.has_entry_rule(
            actor,
            |change| matches!(change, VmModifier::AddTrait(id) if Some(id) == open),
        )
    }

    pub(crate) fn grants_lone_enemy_play(&self, actor: SeatId, card: EntityRef) -> bool {
        let Some(tag) = pack_symbol(self.model.catalog.pack, "trait", "play_to_lone_enemy") else {
            return false;
        };
        let permits = |change| matches!(change, VmModifier::AddTrait(id) if id == tag);
        self.card_definition(card)
            .and_then(|id| self.model.catalog.entry_rules.get(&id))
            .into_iter()
            .flatten()
            .any(|rule| {
                rule.modifiers_for_actor(self, card, card, actor)
                    .is_ok_and(|mods| mods.into_iter().any(permits))
            })
            || self.has_entry_rule(actor, permits)
    }

    pub(crate) fn prevents_effect_ready(&self, target: EntityRef) -> bool {
        self.public_permanents().any(|source| {
            self.controller(source).is_some_and(|controller| {
                self.restricts_action_on(controller, source, target, "ready_by_effect")
            })
        })
    }

    pub(super) fn apply_unit_stats(
        &self,
        target: EntityRef,
        entry: &mut DerivedEntity,
    ) -> Option<()> {
        let catalog = &self.model.catalog;
        if catalog.unit_stats.is_empty()
            || !self
                .entity_zone(target)
                .and_then(|z| self.zone_kind(z))
                .is_some_and(|kind| {
                    [catalog.base_kind, catalog.battlefield_kind].contains(&Some(kind))
                })
        {
            return Some(());
        }
        let might = catalog.combat.might_index()?;
        for source in self.public_permanents() {
            for rule in self
                .text_definitions(source, self.card_definition(source)?)
                .filter_map(|id| catalog.unit_stats.get(&id))
                .flatten()
            {
                // Each floor is evaluated against the already accumulated stat.
                let lower = Self {
                    partial_might: Some((target, might, entry.stats[might])),
                    ..*self
                };
                for modifier in rule.modifiers_for(&lower, source, target).ok()? {
                    let VmModifier::AddStat { stat, amount } = modifier else {
                        return None;
                    };
                    let value = entry.stats.get_mut(stat as usize)?;
                    *value = value.checked_add(amount)?;
                }
            }
        }
        Some(())
    }

    pub(crate) fn showdown_cost_increase(
        &self,
        actor: SeatId,
        card: EntityRef,
    ) -> Result<u32, VmError> {
        let catalog = &self.model.catalog;
        let Some((field, rules)) = self
            .services
            .facts
            .showdown_site
            .and_then(|site| self.site_card(site))
            .and_then(|field| {
                Some((
                    field,
                    catalog
                        .showdown_cost_rules
                        .get(&self.card_definition(field)?)?,
                ))
            })
        else {
            return Ok(0);
        };
        let granted = catalog
            .reaction_keyword
            .is_some_and(|keyword| self.grants_play_keyword(actor, card, keyword));
        let host = Self {
            play_reaction: granted.then_some(card),
            ..*self
        };
        let rainbow = pack_symbol(catalog.pack, "resource", "power_wild");
        let mut increase = 0u32;
        for rule in rules {
            for change in rule.modifiers_for_actor(&host, field, card, actor)? {
                match change {
                    VmModifier::PlayCostIncrease { resource, amount }
                        if Some(resource) == rainbow =>
                    {
                        increase = increase.saturating_add(amount);
                    }
                    _ => return Err(VmError::Malformed("invalid showdown cost")),
                }
            }
        }
        Ok(increase)
    }

    pub(crate) fn adjust_permanent_cost(
        &self,
        actor: SeatId,
        card: EntityRef,
        unit: bool,
        cost: &mut BoxCost,
    ) -> Result<(), VmError> {
        let catalog = &self.model.catalog;
        let increase = self.showdown_cost_increase(actor, card)?;
        if increase != 0 {
            cost.power.adjust_rainbow(increase, 0);
        }
        if !unit || catalog.unit_cost_rules.is_empty() {
            return Ok(());
        }
        let energy = pack_symbol(catalog.pack, "resource", "energy");
        let mut discounts = Vec::new();
        for source in self.public_permanents() {
            let Some(rules) = self
                .card_definition(source)
                .and_then(|id| catalog.unit_cost_rules.get(&id))
            else {
                continue;
            };
            for rule in rules {
                for change in rule.modifiers_for_actor(self, source, card, actor)? {
                    match change {
                        VmModifier::PlayCostDiscount {
                            resource,
                            discount,
                            destination: None,
                            active_turn_only: false,
                            first_matching_play_each_turn: false,
                        } if Some(resource) == energy => discounts.push(discount),
                        _ => return Err(VmError::Malformed("invalid unit cost")),
                    }
                }
            }
        }
        cost.energy = crate::history::apply_play_discounts(cost.energy, &mut discounts);
        Ok(())
    }
}
