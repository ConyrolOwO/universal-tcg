//! Combat-scoped characteristics read from static declarations and the live board.

use super::*;
use crate::combat::CombatCatalog;

pub(super) struct CombatLayers<'p> {
    printed: Option<CombatCatalog<'p>>,
    might: Option<u32>,
    pub(super) combat_might: Option<u32>,
    pub(super) in_combat: Option<u32>,
    pub(super) defending_alone: Option<u32>,
    pub(super) attacking: Option<u32>,
    pub(super) attacking_excess: Option<u32>,
    unit: Option<u32>,
    assign_damage: Option<u32>,
    assault: Option<u32>,
    shield: Option<u32>,
    bonus_stat: Option<u32>,
    spell_bonus: Option<u32>,
    pub(super) local_damage_bonus: Option<u32>,
    damage_buf: Vec<Vec<StaticSpecRef<'p>>>,
    stats_buf: Vec<Vec<StaticSpecRef<'p>>>,
    restrictions_buf: Vec<Vec<StaticSpecRef<'p>>>,
    damage: CardRuleTable<StaticSpecRef<'p>>,
    stats: CardRuleTable<StaticSpecRef<'p>>,
    restrictions: CardRuleTable<StaticSpecRef<'p>>,
}

impl<'p> CombatLayers<'p> {
    pub(super) fn printed_amount(&self, definition: CardDefId, keyword: u32) -> Option<u32> {
        let printed = self
            .printed
            .as_ref()?
            .read_characteristics(definition)
            .ok()?;
        Some(if self.assault == Some(keyword) {
            printed.assault
        } else if self.shield == Some(keyword) {
            printed.shield
        } else {
            0
        })
    }

    pub(super) fn might_index(&self) -> Option<usize> {
        usize::try_from(self.might?).ok()
    }

    pub(super) fn new(pack: &'p ArchivedGamePack, card_count: usize) -> Self {
        let symbol = |kind, name| crate::pack_symbol(pack, kind, name);
        Self {
            printed: CombatCatalog::from_archive(pack).ok(),
            might: symbol("stat", "might"),
            combat_might: symbol("stat", "combat_might"),
            in_combat: symbol("counter", "in_combat"),
            defending_alone: symbol("counter", "defending_alone"),
            attacking: symbol("counter", "attacking"),
            attacking_excess: symbol("counter", "attacking_excess"),
            unit: symbol("card_type", "unit"),
            assign_damage: symbol("action", "assign_combat_damage"),
            assault: symbol("keyword", "Assault"),
            shield: symbol("keyword", "Shield"),
            bonus_stat: symbol("stat", "bonus_damage"),
            spell_bonus: symbol("trait", "spell_damage_bonus"),
            local_damage_bonus: symbol("counter", "local_damage_bonus"),
            damage_buf: vec![Vec::new(); card_count],
            stats_buf: vec![Vec::new(); card_count],
            restrictions_buf: vec![Vec::new(); card_count],
            damage: CardRuleTable::default(),
            stats: CardRuleTable::default(),
            restrictions: CardRuleTable::default(),
        }
    }

    pub(super) fn register(&mut self, spec: StaticSpecRef<'p>) {
        let table = match spec.layer.name {
            "damage_policy" => &mut self.damage_buf,
            "combat_stats" => &mut self.stats_buf,
            "combat_restrictions" => &mut self.restrictions_buf,
            _ => return,
        };
        if let Some(bucket) = table.get_mut(spec.card.0 as usize) {
            bucket.push(spec);
        }
    }

    pub(super) fn finish(&mut self, card_count: usize) {
        let build = |buf: &mut Vec<Vec<StaticSpecRef<'p>>>| {
            CardRuleTable::from_grouped(card_count, std::mem::take(buf), |spec| {
                zone_kind_mask(&spec.active_zones)
            })
        };
        self.damage = build(&mut self.damage_buf);
        self.stats = build(&mut self.stats_buf);
        self.restrictions = build(&mut self.restrictions_buf);
    }

    pub(super) fn record_flags(
        &self,
        card_rule_flags: &mut [u64],
        non_public_table_flags: &mut u64,
        public_zone_mask: u128,
    ) {
        let mut record = |table: &CardRuleTable<StaticSpecRef<'p>>, bit: u64| {
            if table.is_empty() {
                return;
            }
            if (table.active_zone_mask() & !public_zone_mask) != 0 {
                *non_public_table_flags |= bit;
            }
            for (idx, slot) in card_rule_flags.iter_mut().enumerate() {
                if table.contains_key(CardDefId(idx as u32)) {
                    *slot |= bit;
                }
            }
        };
        record(&self.damage, RULE_COMBAT_DAMAGE);
        record(&self.stats, RULE_COMBAT_STATS);
        record(&self.restrictions, RULE_COMBAT_RESTRICTIONS);
    }
}

impl<'p> BoardView<'_, 'p> {
    pub(crate) fn attached_damage_bonus(&self, actor: SeatId) -> Option<u32> {
        let Some(stat_id) = self.model.catalog.combat.bonus_stat else {
            return Some(0);
        };
        if (self.board_rule_flags() & RULE_COMBAT_DAMAGE) == 0 {
            return Some(0);
        }
        let mut bonus = 0u32;
        // Global bonuses affect each damage action, including a split budget
        // exactly once. Attachment-only filters do not match their own source.
        for source in self
            .public_permanents()
            .filter(|&source| self.controller(source) == Some(actor))
        {
            for rule in self
                .text_definitions(source, self.card_definition(source)?)
                .filter_map(|card| self.model.catalog.combat.damage.get(card))
                .flatten()
            {
                for modifier in rule.modifiers_for(self, source, source).ok()? {
                    if let VmModifier::AddStat { stat, amount } = modifier
                        && stat == stat_id
                    {
                        bonus = bonus.checked_add(u32::try_from(amount).ok()?)?;
                    }
                }
            }
        }
        for (gear, host) in self.attachments() {
            if self.controller(host) != Some(actor) {
                continue;
            }
            let Some(rules) = self
                .card_definition(gear)
                .and_then(|definition| self.model.catalog.combat.damage.get(definition))
            else {
                continue;
            };
            for rule in rules {
                for modifier in rule.modifiers_for(self, gear, host).ok()? {
                    if let VmModifier::AddStat { stat, amount } = modifier
                        && stat == stat_id
                    {
                        bonus = bonus.checked_add(u32::try_from(amount).ok()?)?;
                    }
                }
            }
        }
        Some(bonus)
    }

    pub(crate) fn field_damage_bonus(
        &self,
        field: EntityRef,
        target: EntityRef,
        actor: SeatId,
    ) -> Option<u32> {
        let rules = &self.model.catalog.combat;
        let mut bonus = 0;
        if let Some(declarations) = rules.damage.get(self.card_definition(field)?) {
            for rule in declarations {
                for modifier in rule.modifiers_for_actor(self, field, target, actor).ok()? {
                    if matches!(modifier, VmModifier::AddTrait(id) if rules.spell_bonus == Some(id))
                    {
                        bonus += 1;
                    }
                }
            }
        }
        Some(bonus)
    }

    /// CR 715.3. For a split restricted to enemies here, all recipients
    /// share the same battlefield bonus. Count it once, before assignment.
    pub(super) fn local_damage_bonus(&self, source: EntityRef) -> Option<i32> {
        let actor = self.controller(source)?;
        let mut attached = self.attached_damage_bonus(actor)?;
        let symbols = &self.model.catalog.symbols;
        if symbols
            .card_type_spell
            .is_some_and(|ty| self.has_card_type(source, ty) == Some(true))
        {
            let bonus = if self
                .entity_zone(source)
                .and_then(|zone| self.zone_kind(zone))
                == symbols.zone_chain
            {
                self.spell_damage_bonus(source)
            } else {
                self.services.facts.next_spell_damage[usize::from(actor.index())]
            };
            attached = attached.checked_add(bonus)?;
        }
        let field = match self.site_card(self.entity_zone(source)?) {
            Some(card) => self.field_damage_bonus(card, source, actor)?,
            None => 0,
        };
        i32::try_from(attached.checked_add(field)?).ok()
    }

    /// Only public, live units at the currently contested site can supply
    /// combat cost modifiers. Reuse the same archived rules as the price path.
    pub(crate) fn combat_cost_rules(&self, source: EntityRef) -> &[StaticSpecRef<'p>] {
        if self.model.catalog.combat_spell_cost_rules.is_empty()
            || !self
                .services
                .facts
                .combat_site
                .is_some_and(|(site, _)| self.entity_zone(source) == Some(site))
        {
            return &[];
        }
        self.card_definition(source)
            .and_then(|card| self.model.catalog.combat_spell_cost_rules.get(card))
            .unwrap_or(&[])
    }

    pub(super) fn apply_combat_spell_cost(
        &self,
        actor: SeatId,
        spell: EntityRef,
        cost: &mut BoxCost,
    ) -> Result<(), VmError> {
        let catalog = &self.model.catalog;
        let site = self.services.facts.combat_site.map(|(site, _)| site);
        let showdown_tax = self.showdown_cost_increase(actor, spell)?;
        let flags = self.board_rule_flags();
        if (flags & RULE_SPELL_COST_RULES) == 0
            && showdown_tax == 0
            && (site.is_none() || (flags & RULE_COMBAT_SPELL_COST_RULES) == 0)
        {
            return Ok(());
        }
        let energy = catalog.symbols.res_energy;
        let rainbow = catalog.symbols.res_power_wild;
        let mut energy_increase = 0u32;
        let mut rainbow_increase = showdown_tax;
        let mut rainbow_discount = 0u32;
        let mut energy_discounts = Vec::new();
        // Collect price changes from both bases and the battlefields before
        // applying any discounts with floors. Only combat rules require the site.
        let zones = (0..self.world.zone_count()).map(ZoneId).filter(|&zone| {
            self.zone_kind(zone).is_some_and(|kind| {
                Some(kind) == catalog.base_kind || Some(kind) == catalog.battlefield_kind
            })
        });
        for source in zones
            .flat_map(|zone| self.world.members(zone).unwrap_or_default())
            .filter_map(|&id| self.world.bind_entity(id))
        {
            let global = self
                .card_definition(source)
                .and_then(|card| catalog.spell_cost_rules.get(card))
                .into_iter()
                .flatten();
            for spec in global.chain(self.combat_cost_rules(source)) {
                for change in spec.modifiers_for_actor(self, source, spell, actor)? {
                    match change {
                        VmModifier::PlayCostIncrease { resource, amount }
                            if Some(resource) == energy =>
                        {
                            energy_increase = energy_increase.saturating_add(amount);
                        }
                        VmModifier::PlayCostIncrease { resource, amount }
                            if Some(resource) == rainbow =>
                        {
                            rainbow_increase = rainbow_increase.saturating_add(amount);
                        }
                        VmModifier::PlayCostDiscount {
                            resource,
                            discount,
                            destination: None,
                            active_turn_only: false,
                            first_matching_play_each_turn: false,
                        } if Some(resource) == energy => energy_discounts.push(discount),
                        VmModifier::PlayCostDiscount {
                            resource,
                            discount,
                            destination: None,
                            active_turn_only: false,
                            first_matching_play_each_turn: false,
                        } if Some(resource) == rainbow && discount.floor == 0 => {
                            rainbow_discount = rainbow_discount.saturating_add(discount.amount);
                        }
                        _ => return Err(VmError::Malformed("invalid spell price modifier")),
                    }
                }
            }
        }
        cost.energy = crate::history::apply_play_discounts(
            cost.energy.saturating_add(energy_increase),
            &mut energy_discounts,
        );
        if rainbow_increase != 0 || rainbow_discount != 0 {
            cost.power
                .adjust_rainbow(rainbow_increase, rainbow_discount);
        }
        Ok(())
    }

    pub(super) fn enemy_fury_threat(&self, target: EntityRef) -> Option<bool> {
        let controller = self.controller(target)?;
        if self
            .services
            .facts
            .fury_spell_targets
            .values()
            .any(|(actor, targets)| *actor != controller && targets.contains(&target))
        {
            return Some(true);
        }
        let Some((site, _)) = self.services.facts.combat_site else {
            return Some(false);
        };
        if self.entity_zone(target) != Some(site) {
            return Some(false);
        }
        let unit = self.model.catalog.combat.unit?;
        Some(self.world.members(site)?.iter().any(|&id| {
            self.world.bind_entity(id).is_some_and(|enemy| {
                self.controller(enemy)
                    .is_some_and(|actor| actor != controller)
                    && self.has_card_type(enemy, unit) == Some(true)
                    && self
                        .printed_domains(enemy)
                        .is_some_and(|domains| domains.contains(&"fury"))
            })
        }))
    }

    pub(crate) fn combat_or_derived_might(&self, unit: EntityRef, stat: u32) -> Option<u32> {
        if let Some((site, attacker)) = self.services.facts.combat_site
            && self.entity_zone(unit) == Some(site)
            && self.model.catalog.combat.might == Some(stat)
        {
            return self.combat_might(unit, attacker);
        }
        self.derived_stat(unit, stat)
            .map(|amount| amount.max(0) as u32)
    }

    pub(super) fn add_combat_stats(
        &self,
        target: EntityRef,
        result: &mut DerivedEntity,
    ) -> Option<()> {
        let layers = &self.model.catalog.combat;
        if (self.board_rule_flags() & RULE_COMBAT_STATS) == 0 {
            return Some(());
        }
        let Some((site, attacker)) = self.services.facts.combat_site else {
            return Some(());
        };
        if self.entity_zone(target) != Some(site) {
            return Some(());
        }
        for source in self.entities_in_zone_mask(layers.stats.active_zone_mask()) {
            let Some(def) = self.world.entity(source.entity).map(|s| s.definition) else {
                continue;
            };
            let actor = self.controller(source).unwrap_or(attacker);
            for declaration in self
                .text_definitions(source, def)
                .filter_map(|id| layers.stats.get(id))
                .flatten()
            {
                for modifier in declaration
                    .modifiers_for_actor(self, source, target, actor)
                    .ok()?
                {
                    let VmModifier::AddStat { stat, amount } = modifier else {
                        return None;
                    };
                    let value = result.stats.get_mut(stat as usize)?;
                    *value = value.checked_add(amount)?;
                }
            }
        }
        Some(())
    }

    pub(crate) fn combat_might(&self, unit: EntityRef, attacker: SeatId) -> Option<u32> {
        let rules = &self.model.catalog.combat;
        if !self.has_card_type(unit, rules.unit?)? {
            return None;
        }
        let printed = rules
            .printed
            .as_ref()?
            .read_characteristics(self.card_definition(unit)?)
            .ok()?;
        let (keyword, printed_bonus) = if self.controller(unit)? == attacker {
            (rules.assault?, printed.assault)
        } else {
            (rules.shield?, printed.shield)
        };
        let effective_printed = if self.has_keyword(unit, keyword)? {
            printed_bonus
        } else {
            0
        };
        let bonus = effective_printed.checked_add(self.extra_keyword_amount(unit, keyword)?)?;
        let base = self.derived_stat(unit, rules.might?)?;
        u32::try_from((i64::from(base) + i64::from(bonus)).max(0)).ok()
    }

    pub(crate) fn combat_contribution_allowed(&self, unit: EntityRef) -> Option<bool> {
        let rules = &self.model.catalog.combat;
        if (self.board_rule_flags() & RULE_COMBAT_RESTRICTIONS) == 0 {
            return Some(true);
        }
        let Some((site, _)) = self.services.facts.combat_site else {
            return Some(true);
        };
        if self.entity_zone(unit) != Some(site) {
            return Some(true);
        }
        let action = rules.assign_damage?;
        for &id in self.world.members(site)? {
            let provider = self.world.bind_entity(id)?;
            let Some(declarations) = rules.restrictions.get(self.card_definition(provider)?)
            else {
                continue;
            };
            for declaration in declarations {
                for modifier in declaration.modifiers_for(self, provider, unit).ok()? {
                    let VmModifier::Restriction(reference) = modifier else {
                        return None;
                    };
                    if tcg_ir::static_spec::unconditional_action_restriction(
                        self.model.catalog.pack,
                        reference,
                    )
                    .ok()?
                    .is_some_and(|restricted| restricted.id == action)
                    {
                        return Some(false);
                    }
                }
            }
        }
        Some(true)
    }

    pub(super) fn defends_alone(&self, unit: EntityRef) -> Option<i32> {
        let Some((site, attacker)) = self.services.facts.combat_site else {
            return Some(0);
        };
        let controller = self.controller(unit)?;
        let unit_type = self.model.catalog.combat.unit?;
        if controller == attacker
            || self.entity_zone(unit) != Some(site)
            || !self.has_card_type(unit, unit_type)?
        {
            return Some(0);
        }
        let has_peer = self
            .world
            .members(site)?
            .iter()
            .copied()
            .filter_map(|id| self.world.bind_entity(id))
            .any(|peer| {
                peer != unit
                    && self.controller(peer) == Some(controller)
                    && self.has_card_type(peer, unit_type) == Some(true)
            });
        Some(i32::from(!has_peer))
    }
}
