//! Read continuous deployment and unit effects from live, public sources.

use super::*;

impl BoardView<'_, '_> {
    pub(super) fn public_permanents(&self) -> impl Iterator<Item = EntityRef> + '_ {
        let (public_zones, len) = self.model.presence_public_zones(self.world);
        (0..len)
            .map(move |i| public_zones[i])
            .flat_map(|zone| self.world.members(zone).unwrap_or_default())
            .filter_map(|&id| self.world.bind_entity(id))
    }

    pub(crate) fn tag_choices(&self, card: EntityRef) -> Vec<u32> {
        self.card_definition(card)
            .and_then(|id| self.model.catalog.entry_choices.get(id))
            .into_iter()
            .flatten()
            .filter_map(|rule| rule.modifiers_for(self, card, card).ok())
            .flatten()
            .filter_map(|modifier| match modifier {
                VmModifier::AddTrait(id) => Some(id),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn permits_energy_hide(&self, actor: SeatId) -> bool {
        let catalog = &self.model.catalog;
        let Some(id) = catalog.symbols.trait_hide_for_energy else {
            return false;
        };
        if self.board_rule_flags() & RULE_RESOURCE_RULES == 0 {
            return false;
        }
        self.public_permanents()
            .filter(|&source| self.controller(source) == Some(actor))
            .any(|source| {
                self.card_definition(source)
                    .and_then(|card| catalog.resource_rules.get(card))
                    .into_iter()
                    .flatten()
                    .any(|rule| {
                        rule.modifiers_for_actor(self, source, source, actor)
                            .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(id)))
                    })
            })
    }

    fn has_entry_rule(&self, actor: SeatId, predicate: impl Fn(VmModifier) -> bool) -> bool {
        let table = &self.model.catalog.entry_rules;
        (self.board_rule_flags() & RULE_ENTRY_RULES) != 0
            && self.public_permanents().any(|source| {
                self.card_definition(source)
                    .and_then(|card| table.get(card))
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

    /// The replacement card is the unit template linked from the grantor's
    /// signed gameplay payload, independent of either card's printed name.
    pub(crate) fn unit_token_replacement(&self, actor: SeatId) -> Option<CardDefId> {
        let catalog = &self.model.catalog;
        let id = catalog.symbols.trait_replace_unit_token?;
        if catalog.entry_rules.is_empty() {
            return None;
        }
        self.public_permanents().find_map(|source| {
            let card = self.card_definition(source)?;
            let rules = catalog.entry_rules.get(card)?;
            if !rules.iter().any(|rule| {
                rule.modifiers_for_actor(self, source, source, actor)
                    .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(id)))
            }) {
                return None;
            }
            let linked = printed_list(
                catalog.pack,
                &catalog.pack.cards[card.0 as usize],
                "token_card_ids",
            )?;
            let [template] = linked.as_slice() else {
                return None;
            };
            catalog
                .pack
                .cards
                .iter()
                .position(|card| {
                    catalog.pack.strings[card.card_id.to_native() as usize].as_str() == *template
                })
                .map(|index| CardDefId(index as u32))
        })
    }

    pub(crate) fn grants_open_play(&self, actor: SeatId) -> bool {
        let Some(open) = self.model.catalog.symbols.trait_play_to_open else {
            return false;
        };
        self.has_entry_rule(
            actor,
            |change| matches!(change, VmModifier::AddTrait(id) if id == open),
        )
    }

    pub(crate) fn grants_lone_enemy_play(&self, actor: SeatId, card: EntityRef) -> bool {
        let Some(tag) = self.model.catalog.symbols.trait_play_to_lone_enemy else {
            return false;
        };
        if self.model.catalog.entry_rules.is_empty() {
            return false;
        }
        let permits = |change| matches!(change, VmModifier::AddTrait(id) if id == tag);
        self.card_definition(card)
            .and_then(|id| self.model.catalog.entry_rules.get(id))
            .into_iter()
            .flatten()
            .any(|rule| {
                rule.modifiers_for_actor(self, card, card, actor)
                    .is_ok_and(|mods| mods.into_iter().any(permits))
            })
            || self.has_entry_rule(actor, permits)
    }

    pub(crate) fn prevents_effect_ready(&self, target: EntityRef) -> bool {
        (self.board_rule_flags() & RULE_BOARD_TARGET_RESTRICTIONS) != 0
            && self.public_permanents().any(|source| {
                self.controller(source).is_some_and(|controller| {
                    self.restricts_action_on(controller, source, target, "ready_by_effect")
                })
            })
    }

    pub(crate) fn prevents_unit_awaken(&self, target: EntityRef) -> bool {
        (self.board_rule_flags() & RULE_BOARD_TARGET_RESTRICTIONS) != 0
            && self.public_permanents().any(|source| {
                self.controller(source).is_some_and(|controller| {
                    self.restricts_action_on(controller, source, target, "awaken_unit")
                })
            })
    }

    pub(crate) fn unused_unit_token_duplicators(&self, actor: SeatId) -> Vec<EntityRef> {
        let catalog = &self.model.catalog;
        let Some(id) = catalog.symbols.trait_duplicate_unit_token_once else {
            return Vec::new();
        };
        if self.board_rule_flags() & RULE_ENTRY_RULES == 0 {
            return Vec::new();
        }
        self.public_permanents()
            .filter(|&source| {
                self.controller(source) == Some(actor)
                    && !self.services.facts.used_token_duplicators.contains(&source)
                    && self
                        .entity_zone(source)
                        .and_then(|zone| self.zone_kind(zone))
                        == catalog.battlefield_kind
                    && self
                        .card_definition(source)
                        .and_then(|card| catalog.entry_rules.get(card))
                        .is_some_and(|rules| {
                            rules.iter().any(|rule| {
                                rule.modifiers_for_actor(self, source, source, actor)
                                    .is_ok_and(|changes| {
                                        changes.contains(&VmModifier::AddTrait(id))
                                    })
                            })
                        })
            })
            .collect()
    }

    pub(super) fn apply_unit_stats(
        &self,
        target: EntityRef,
        entry: &mut DerivedEntity,
        mut reduction: impl FnMut(EntityRef, i32),
    ) -> Option<()> {
        let catalog = &self.model.catalog;
        if (self.board_rule_flags() & RULE_UNIT_STATS) == 0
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
                .filter_map(|id| catalog.unit_stats.get(id))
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
                    if stat as usize == might && amount < 0 {
                        reduction(source, amount);
                    }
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
        if (self.board_rule_flags() & RULE_SHOWDOWN_COST_RULES) == 0 {
            return Ok(0);
        }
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
                        .get(self.card_definition(field)?)?,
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
        let rainbow = catalog.symbols.res_power_wild;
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

    /// An optional group payment consists of the ready source and N other
    /// ready friendly units. Both the group size and rebate are signed data.
    pub(crate) fn spell_exhaust_offer(
        &self,
        actor: SeatId,
        spell: EntityRef,
    ) -> Option<(EntityRef, Vec<EntityRef>, u16, u32)> {
        let catalog = &self.model.catalog;
        if (self.board_rule_flags() & RULE_OPTIONAL_PLAY_COSTS) == 0 {
            return None;
        }
        for donor in (0..self.world.zone_count())
            .map(ZoneId)
            .filter(|&zone| self.zone_kind(zone) == catalog.legend_kind)
            .flat_map(|zone| self.world.members(zone).unwrap_or_default())
            .filter_map(|&entity| self.world.bind_entity(entity))
        {
            let Some(rules) = self
                .card_definition(donor)
                .and_then(|id| catalog.optional_play_costs.get(id))
            else {
                continue;
            };
            for rule in rules {
                let changes = rule.modifiers_for_actor(self, donor, spell, actor).ok()?;
                let [
                    VmModifier::SetStat { stat, amount },
                    VmModifier::PlayCostDiscount {
                        resource,
                        discount,
                        destination: None,
                        active_turn_only: false,
                        first_matching_play_each_turn: false,
                    },
                ] = changes.as_slice()
                else {
                    continue;
                };
                if Some(*stat) != catalog.symbols.stat_unit_exhaust_cost
                    || Some(*resource) != catalog.symbols.res_energy
                    || discount.floor != 0
                {
                    continue;
                }
                let required = u16::try_from(*amount).ok()?;
                let unit = catalog.symbols.card_type_unit?;
                let units = self
                    .public_permanents()
                    .filter(|&card| {
                        card != donor
                            && self.controller(card) == Some(actor)
                            && self.has_card_type(card, unit) == Some(true)
                            && self.orientation(card) == Some(Orientation::Ready)
                    })
                    .collect::<Vec<_>>();
                if units.len() >= usize::from(required) {
                    return Some((donor, units, required, discount.amount));
                }
            }
        }
        None
    }

    pub(crate) fn gear_discount_sources(&self, actor: SeatId) -> Vec<EntityRef> {
        let catalog = &self.model.catalog;
        if (self.board_rule_flags() & RULE_OPTIONAL_PLAY_COSTS) == 0 {
            return Vec::new();
        }
        let Some(bf_kind) = catalog.battlefield_kind else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for zone in (0..self.world.zone_count()).map(ZoneId) {
            if self.world.zone(zone).map(|z| u32::from(z.kind)) != Some(bf_kind) {
                continue;
            }
            for &id in self.world.members(zone).unwrap_or_default() {
                let Some(source) = self.world.bind_entity(id) else {
                    continue;
                };
                if self
                    .card_definition(source)
                    .is_some_and(|card| catalog.optional_play_costs.contains_key(card))
                    && self.controller(source) == Some(actor)
                    && !self.services.facts.used_gear_discounts.contains(&source)
                {
                    out.push(source);
                }
            }
        }
        out
    }

    pub(crate) fn discount_gear(
        &self,
        actor: SeatId,
        card: EntityRef,
        price: &mut BoxCost,
    ) -> Result<(), VmError> {
        let catalog = &self.model.catalog;
        for source in &self.services.facts.selected_gear_discounts {
            let rules = self
                .card_definition(*source)
                .and_then(|id| catalog.optional_play_costs.get(id))
                .ok_or(VmError::InvalidChoice)?;
            if self.services.facts.used_gear_discounts.contains(source) {
                return Err(VmError::InvalidChoice);
            }
            for rule in rules {
                let changes = rule.modifiers_for_actor(self, *source, card, actor)?;
                if changes.is_empty() {
                    return Err(VmError::InvalidChoice);
                }
                for modifier in changes {
                    let VmModifier::PlayCostDiscount {
                        resource,
                        discount,
                        destination: None,
                        active_turn_only: false,
                        first_matching_play_each_turn: true,
                    } = modifier
                    else {
                        return Err(VmError::Malformed("invalid optional play cost"));
                    };
                    if Some(resource) == catalog.symbols.res_energy {
                        price.energy = discount.apply(price.energy);
                    } else if Some(resource) == catalog.symbols.res_power_wild
                        && discount.floor == 0
                    {
                        price.power.reduce(discount.amount);
                    } else {
                        return Err(VmError::Malformed("unknown optional discount resource"));
                    }
                }
            }
        }
        Ok(())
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
        if !unit {
            return self.discount_gear(actor, card, cost);
        }
        // Increases apply before discounts. Generated tokens bypass paid deployment.
        if self.is_token(card) == Some(false) {
            cost.energy = cost
                .energy
                .checked_add(self.services.facts.unit_cost_increase[usize::from(actor.index())])
                .ok_or(VmError::Malformed("unit cost overflow"))?;
        }
        if (self.board_rule_flags() & RULE_UNIT_COST_RULES) == 0 {
            return Ok(());
        }
        let energy = catalog.symbols.res_energy;
        let mut discounts = Vec::new();
        for source in self.public_permanents() {
            let Some(rules) = self
                .card_definition(source)
                .and_then(|id| catalog.unit_cost_rules.get(id))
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
