use tcg_core::derived::{LayerDuration, LayerOp, LayerPredicate};
use tcg_ir::vm::{Duration, VmIntent, VmModifier};

use crate::{
    board_view::{ActiveKeywordGrant, KeywordExpiry},
    combat::CombatUnit,
};

use super::*;

#[derive(Default)]
pub(super) struct MoveLimits {
    base: Option<ZoneId>,
    origin_locks: [Option<ZoneId>; 3],
    anchored: Vec<EntityRef>,
    closed: Vec<ZoneId>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct MoveCharge {
    energy: u32,
    power: u32,
}

impl MoveCharge {
    pub(super) fn accumulate(&mut self, [flat, extra]: [(u32, u32); 2], count: usize) {
        let copies = u32::try_from(count.saturating_sub(1)).unwrap_or(u32::MAX);
        self.energy = self
            .energy
            .saturating_add(flat.0)
            .saturating_add(extra.0.saturating_mul(copies));
        self.power = self
            .power
            .saturating_add(flat.1)
            .saturating_add(extra.1.saturating_mul(copies));
    }

    pub(super) fn free(self) -> bool {
        self.energy == 0 && self.power == 0
    }
}

pub(super) fn move_rules<'a>(
    model: &'a BoardModel<'_>,
    restriction: u128,
    open_site: Option<ZoneId>,
    movement_locks: &'a [(SeatId, EntityRef)],
    extra_gankers: &'a [EntityRef],
    base_routes: MoveLimits,
    route_rules: impl Fn(&WorldState, MoveRoute) -> RouteRule + 'a,
) -> impl Fn(&WorldState, MoveRoute) -> RouteRule + 'a {
    move |world, route| {
        let mut decision = route_rules(world, route);
        decision.allow_between_fields |= open_site == Some(route.command.destination)
            || extra_gankers.contains(&route.candidate.unit);
        decision.forbidden |= movement_locks.contains(&(route.command.actor, route.candidate.unit));
        decision.forbidden |= base_routes.closed.contains(&route.command.destination)
            || (base_routes.base == Some(route.command.destination)
                && (base_routes
                    .origin_locks
                    .contains(&Some(route.candidate.origin))
                    || base_routes.anchored.contains(&route.candidate.unit)));
        decision.forbidden |= restriction != 0
            && model
                .derived(world, route.candidate.unit)
                .is_some_and(|card| card.restrictions & restriction != 0);
        decision
    }
}

fn layer_operation(pack: &ArchivedGamePack, modifier: VmModifier) -> Result<LayerOp> {
    Ok(match modifier {
        VmModifier::AddType(kind) => LayerOp::ChangeTypes {
            add: 1u128
                .checked_shl(kind)
                .ok_or(VmError::Malformed("invalid added type"))?,
            remove: 0,
        },
        VmModifier::SetStat { stat, amount } => LayerOp::SetStat {
            index: u8::try_from(stat)?,
            value: amount,
        },
        VmModifier::AddStat { stat, amount } => LayerOp::AddStat {
            index: u8::try_from(stat)?,
            amount,
        },
        VmModifier::MultiplyStat { stat, amount } => LayerOp::MultiplyStat {
            index: u8::try_from(stat)?,
            factor: amount,
        },
        VmModifier::SwapStats { left, right } => LayerOp::SwapStats {
            left: u8::try_from(left)?,
            right: u8::try_from(right)?,
        },
        VmModifier::AddKeyword {
            keyword,
            argument: None,
        } => LayerOp::Keyword {
            keyword: u8::try_from(keyword)?,
            present: true,
        },
        VmModifier::RemoveKeyword(keyword) => LayerOp::Keyword {
            keyword: u8::try_from(keyword)?,
            present: false,
        },
        VmModifier::Restriction(reference) => {
            let action = tcg_ir::static_spec::unconditional_action_restriction(pack, reference)?
                .filter(|action| matches!(action.name, "move" | "assign_combat_damage"))
                .and_then(|action| 1u128.checked_shl(action.id))
                .ok_or_else(|| {
                    VmError::HostFailure("unsupported active action restriction".into())
                })?;
            LayerOp::Restrictions {
                add: action,
                remove: 0,
            }
        }
        other => {
            return Err(
                VmError::HostFailure(format!("unhandled Riftbound modifier {other:?}")).into(),
            );
        }
    })
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn quote_move_charge(
        &self,
        actor: SeatId,
        charge: MoveCharge,
    ) -> Option<tcg_core::play::CostBundle> {
        use crate::{
            legend_resources::{SpendContext, SpendPurpose},
            resources::{BoxCost, PowerRequirement, RuneDomain},
        };
        self.rules.deployment.legend_resources().quote_box(
            &self.rules.runes,
            self.world(),
            &self.resources,
            actor,
            &BoxCost {
                energy: charge.energy,
                power: if charge.power == 0 {
                    PowerRequirement::None
                } else {
                    PowerRequirement::OneOf {
                        amount: charge.power,
                        domains: RuneDomain::ALL.to_vec(),
                    }
                },
            },
            SpendContext::from_priority(SpendPurpose::Other, self.turn.priority()),
        )
    }

    pub(super) fn base_move_routes(&self, actor: SeatId) -> Result<MoveLimits> {
        let view = self.view();
        let fields = self.battlefield_control();
        let blocked = std::array::from_fn(|index| {
            let site = fields.get(index)?.site;
            view.restricts_site_action(actor, site, "move_to_base")
                .then_some(site)
        });
        let mut limits = MoveLimits {
            base: self.zones().owned(actor, SeatZone::Base),
            origin_locks: blocked,
            ..MoveLimits::default()
        };
        for field in fields {
            let mut charge = MoveCharge::default();
            charge.accumulate(view.charges_for_move(actor, field.site)?, 1);
            if !charge.free() && self.quote_move_charge(actor, charge).is_none() {
                limits.closed.push(field.site);
            }
            for &id in self.world().members(field.site).unwrap_or_default() {
                if let Some(unit) = self.world().bind_entity(id)
                    && view.controller(unit) == Some(actor)
                    && view.blocks_retreat(actor, unit)
                {
                    limits.anchored.push(unit);
                }
            }
        }
        Ok(limits)
    }

    pub(super) fn extra_gankers(&self) -> Vec<EntityRef> {
        let mut result = Vec::new();
        let Some(keyword) = pack_symbol(self.pack, "keyword", "Ganking") else {
            return result;
        };
        let view = self.view();
        use super::archived_packs::{BATCH10, MERGED_952, TOURNAMENT, WAVE_ONE, WAVE_TWO};
        let include_static = !matches!(
            self.rules.pack_sha256,
            TOURNAMENT | BATCH10 | WAVE_ONE | WAVE_TWO | MERGED_952
        );
        for site in self.battlefield_control() {
            for &id in self.world().members(site.site).into_iter().flatten() {
                if let Some(unit) = self.world().bind_entity(id)
                    // CR 137.3.a、810.1.c，条目 42089。贴附加值属于持续层，
                    // 不必出现在额外关键词的计数中。仍保留复制文字的独立来源。
                    && ((include_static && view.has_keyword(unit, keyword) == Some(true))
                    || view
                        .extra_keyword_amount(unit, keyword)
                        .is_some_and(|amount| amount > 0))
                {
                    result.push(unit);
                }
            }
        }
        result
    }

    /// Read the live assignment restriction while constructing the combat roster.
    pub fn can_assign_combat_damage(&self, unit: EntityRef) -> Option<bool> {
        self.rules.combat.can_assign_damage(&self.view(), unit)
    }

    /// Read the active Showdown's effective Unit stats in physical field order.
    pub fn combat_roster(&self) -> Result<Vec<CombatUnit>> {
        let priority = self.turn.priority();
        let open = priority
            .showdown()
            .ok_or(MatchError::Window(priority.window()))?;
        let symbol =
            |kind, name| pack_symbol(self.pack, kind, name).ok_or(MatchError::MissingSymbol(name));
        let unit_type = symbol("card_type", "unit")?;
        let tank = symbol("keyword", "Tank")?;
        let backline = symbol("keyword", "Backline")?;
        let damage = self.rules.combat.damage_counter();
        let view = self.view();
        let missing = || VmError::HostFailure("invalid combatant characteristics".into());
        let mut roster = Vec::new();
        let members = self
            .world()
            .members(open.battlefield)
            .ok_or(WorldError::NoZone(open.battlefield))?;
        for &id in members {
            let unit = self
                .world()
                .bind_entity(id)
                .ok_or(WorldError::NoEntity(id))?;
            if view.has_card_type(unit, unit_type) != Some(true) {
                continue;
            }
            let fighter = CombatUnit {
                unit,
                controller: view.controller(unit).ok_or_else(missing)?,
                marked: u32::try_from(view.counter(unit, damage).ok_or_else(missing)?)?,
                might: view.combat_might(unit, open.attacker).ok_or_else(missing)?,
                tank: view.has_keyword(unit, tank) == Some(true),
                backline: view.has_keyword(unit, backline) == Some(true),
                contributes: self.can_assign_combat_damage(unit).ok_or_else(missing)?,
            };
            roster.push(fighter);
        }
        Ok(roster)
    }

    pub(super) fn grant_board_keywords(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
    ) -> Result<VmOutcome> {
        let VmIntent::GrantKeywords {
            targets,
            grants,
            active_zones,
            card_type,
            duration,
        } = intent
        else {
            return Err(VmError::Malformed("expected keyword grant").into());
        };
        let expires = match duration {
            Duration::Static => KeywordExpiry::Never,
            Duration::UntilEndOfTurn => KeywordExpiry::Turn(u64::from(self.turn.turn()) + 1),
            Duration::UntilEvent(declaration) => {
                let filter = tcg_ir::play_spec::read_event_filter(self.pack, *declaration)
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
                // Only an unqualified combat boundary can use the active combat's lifetime.
                if filter.event.name != "combat_end"
                    || filter.player.is_some()
                    || filter.subject.is_some()
                    || filter.from.is_some()
                    || filter.to.is_some()
                    || filter.condition.is_some()
                    || filter.require_last_timing
                    || filter.completed_play.is_some()
                {
                    return Err(VmError::Malformed("unsupported keyword grant event").into());
                }
                if !self
                    .showdown_ledger
                    .as_ref()
                    .is_some_and(ShowdownMembers::is_combat)
                {
                    return Ok(applied(0, None));
                }
                KeywordExpiry::CombatEnd
            }
            _ => return Err(VmError::Malformed("unsupported keyword grant duration").into()),
        };
        let view = self.view();
        let mut additions = Vec::new();
        let mut modified_targets = Vec::new();
        let mut count = 0;
        for &target in targets {
            if view.has_card_type(target, *card_type) != Some(true)
                || !view
                    .entity_zone(target)
                    .and_then(|zone| view.zone_kind(zone))
                    .is_some_and(|kind| active_zones.contains(&kind))
            {
                continue;
            }
            for grant in grants {
                additions.push(ActiveKeywordGrant {
                    target,
                    keyword: grant.keyword,
                    amount: u32::try_from(grant.argument.unwrap_or(1))?,
                    expires,
                    zone_kinds: active_zones.clone(),
                    card_type: *card_type,
                });
            }
            if !grants.is_empty() && !modified_targets.contains(&target) {
                modified_targets.push(target);
            }
            count += 1;
        }
        if let Some(temporary) = pack_symbol(self.pack, "keyword", "Temporary") {
            let mut targets = additions
                .iter()
                .filter(|grant| grant.keyword == temporary)
                .map(|grant| grant.target)
                .peekable();
            if targets.peek().is_some() {
                let definition = self
                    .card_definition(origin.source)
                    .ok_or(VmError::Malformed("Temporary grant source is absent"))?;
                self.register_granted_temporary(definition, targets)?;
            }
        }
        self.facts.grant_keywords(additions);
        self.observe_causal_modify_targets(&modified_targets);
        Ok(applied(count, None))
    }

    pub(super) fn friendly_permanents(
        &self,
        actor: SeatId,
    ) -> impl Iterator<Item = EntityRef> + '_ {
        let zones = self.zones();
        zones
            .owned(actor, SeatZone::Base)
            .into_iter()
            .chain(zones.active_battlefields(self.world()))
            .flat_map(|zone| self.world().members(zone).unwrap_or_default())
            .filter_map(|&id| self.world().bind_entity(id))
            .filter(move |&object| self.controller(object) == Some(actor))
    }

    fn chosen_modifier(&self, target: EntityRef, op: LayerOp) -> LayerOp {
        let LayerOp::AddStat { index, amount } = op else {
            return op;
        };
        if amount >= 0 || Some(u32::from(index)) != pack_symbol(self.pack, "stat", "might") {
            return op;
        }
        let Some(item) = self.turn.priority().chain().last() else {
            return op;
        };
        if self.turn.priority().window() != Window::Resolving(item.id)
            || !item
                .payload
                .finalized(item.id, item.controller)
                .is_some_and(|entry| entry.declared_objects.contains(&target))
            || !pack_symbol(self.pack, "card_type", "unit")
                .is_some_and(|unit| self.has_card_type(target, unit) == Some(true))
        {
            return op;
        }
        let board = self.view();
        let amount = self
            .friendly_permanents(item.controller)
            .filter(|&source| self.rules.damage.increases_chosen_penalty(&board, source))
            .fold(amount, |value, _| value.saturating_sub(1));
        LayerOp::AddStat { index, amount }
    }

    pub(super) fn add_linked_or_ordinary(
        &mut self,
        source: EntityRef,
        target: EntityRef,
        layer: u32,
        modifier: VmModifier,
        duration: Duration,
    ) -> Result<VmOutcome> {
        let linked = pack_symbol(self.pack, "layer", "linked_types") == Some(layer)
            || pack_symbol(self.pack, "layer", "linked_might") == Some(layer);
        if !linked {
            return self.add_board_modifiers(&[target], layer, modifier, duration);
        }
        if !self.is_live(source) || !self.is_live(target) {
            return Ok(applied(0, None));
        }
        // Both parts of a transformation share their source. Reselection
        // removes the pair, leaving other sources intact.
        let mut rules = self.runtime_layers.clone();
        if matches!(modifier, VmModifier::AddType(_)) {
            rules.retain(|rule| rule.source != Some(source));
        }
        let sequence = self
            .layer_sequence
            .checked_add(1)
            .ok_or(VmError::Malformed("timestamp exhausted"))?;
        let becomes_unit = matches!(
            modifier,
            VmModifier::AddType(kind) if pack_symbol(self.pack, "card_type", "unit") == Some(kind)
        );
        let is_set_stat = matches!(modifier, VmModifier::SetStat { .. });
        let operation = layer_operation(self.pack, modifier)?;
        let is_positive = causal::is_positive_layer_op(&operation);
        rules.push(LayerRule {
            layer: if is_set_stat {
                u8::try_from(
                    pack_symbol(self.pack, "layer", "set_might")
                        .ok_or(MatchError::MissingSymbol("set_might"))?,
                )?
            } else {
                0
            },
            timestamp: sequence,
            source: Some(source),
            duration: LayerDuration::Ongoing,
            predicate: LayerPredicate::Entity(target),
            operation,
        });
        self.install_board_layers(rules.iter().cloned())?;
        self.runtime_layers = rules;
        self.layer_sequence = sequence;
        if is_positive {
            let actor = self
                .controller(source)
                .unwrap_or_else(|| self.turn.active());
            self.observe_causal_modify_explicit(false, actor, source, None, target);
            self.record_stat_change_cause();
        } else {
            self.record_sweep_cause();
        }
        if becomes_unit
            && let Some(relation) = self.rules.action_observers.attached
            && let Some(host) = self.facts.relation_target(relation, target)
        {
            self.facts.set_relation(relation, target, host, false);
            self.equipment_copies.forget_gear(target);
            self.facts.attached_this_turn.remove(&target);
            self.refresh_witness_layers()?;
        }
        self.board_resolution.affects_lethality(self.turn.active());
        Ok(applied(1, None))
    }

    pub(super) fn add_board_modifiers(
        &mut self,
        targets: &[EntityRef],
        layer: u32,
        modifier: VmModifier,
        duration: Duration,
    ) -> Result<VmOutcome> {
        let layer = u8::try_from(layer)?;
        if let VmModifier::SetController(player) = modifier
            && duration == Duration::Static
            && pack_symbol(self.pack, "layer", "control") == Some(u32::from(layer))
        {
            let mut count = 0;
            for &object in targets {
                let Some(prev_controller) = self.controller(object) else {
                    continue;
                };
                if !self.is_live(object) || prev_controller == player {
                    continue;
                }
                let def = self.entity_card_def(object);
                let world = &mut self.entry.world;
                let mark = world.begin()?;
                if let Err(error) = world.set_controller(object.entity, player) {
                    world.rollback(mark)?;
                    return Err(error.into());
                }
                world.commit(mark)?;
                if let Some(def) = def {
                    self.observe_causal_answer(
                        "set_controller",
                        None,
                        object,
                        def,
                        prev_controller,
                    );
                }
                count += 1;
            }
            self.refresh_witness_layers()?;
            self.board_resolution.affects_lethality(player);
            self.record_sweep_cause();
            return Ok(applied(count, None));
        }
        if let VmModifier::AddTrait(id) = modifier
            && pack_symbol(self.pack, "trait", "assault_equals_shield") == Some(id)
            && duration == Duration::UntilEndOfTurn
        {
            let mut granted = Vec::new();
            for &target in targets {
                if self.is_live(target) && !granted.contains(&target) {
                    let count = self.facts.assault_from_shield.entry(target).or_default();
                    *count = count
                        .checked_add(1)
                        .ok_or(VmError::Malformed("grant overflow"))?;
                    granted.push(target);
                }
            }
            self.observe_causal_modify_targets(&granted);
            return Ok(applied(i32::try_from(granted.len())?, None));
        }
        if modifier == VmModifier::RestrictOpponentTargeting {
            if duration != Duration::UntilEndOfTurn {
                return Err(VmError::Malformed("unsupported target restriction duration").into());
            }
            let mut count = 0;
            let mut protected = Vec::new();
            for (index, &target) in targets.iter().enumerate() {
                if self.is_live(target) && !targets[..index].contains(&target) {
                    self.facts.protect_from_opponent_targeting(target);
                    protected.push(target);
                    count += 1;
                }
            }
            self.observe_causal_modify_targets(&protected);
            return Ok(applied(count, None));
        }
        let operation = layer_operation(self.pack, modifier)?;
        let duration = match duration {
            Duration::Static => LayerDuration::Ongoing,
            Duration::UntilEndOfTurn => LayerDuration::Until(u64::from(self.turn.turn()) + 1),
            other => {
                return Err(VmError::HostFailure(format!(
                    "unhandled Riftbound modifier duration {other:?}"
                ))
                .into());
            }
        };
        let sequence = self
            .layer_sequence
            .checked_add(1)
            .ok_or(VmError::HostFailure(
                "continuous effect sequence exhausted".into(),
            ))?;
        let rules: Vec<_> = targets
            .iter()
            .enumerate()
            .filter_map(|(index, &target)| {
                (self.is_live(target) && !targets[..index].contains(&target)).then_some(LayerRule {
                    layer,
                    timestamp: sequence,
                    source: None,
                    duration,
                    predicate: LayerPredicate::Entity(target),
                    operation: self.chosen_modifier(target, operation),
                })
            })
            .collect();
        let count = i32::try_from(rules.len())?;
        if count > 0 {
            let positive_targets: Vec<EntityRef> = rules
                .iter()
                .filter_map(|rule| {
                    match (
                        &rule.predicate,
                        causal::is_positive_layer_op(&rule.operation),
                    ) {
                        (&LayerPredicate::Entity(target), true) => Some(target),
                        _ => None,
                    }
                })
                .collect();
            let has_negative = rules
                .iter()
                .any(|rule| !causal::is_positive_layer_op(&rule.operation));
            self.install_board_layers(self.runtime_layers.iter().chain(&rules).cloned())?;
            // Ahri/Leona ruling: a new negative modifier counts even if another
            // continuous effect keeps the resulting Might unchanged.
            let reductions = if let LayerOp::AddStat { index, amount } = operation
                && amount < 0
                && Some(u32::from(index)) == pack_symbol(self.pack, "stat", "might")
                && let Some(kind) = self.event_kind("might_reduced")
                && let Some(cause) = self.current_event_cause()
            {
                rules
                    .iter()
                    .filter_map(|rule| {
                        let LayerPredicate::Entity(target) = rule.predicate else {
                            return None;
                        };
                        let mut event = self.caused_board_event(
                            kind,
                            cause.actor,
                            Some(target),
                            Some(cause.source),
                        );
                        event.payload.subject.as_mut()?.controller = self.controller(target)?;
                        Some(event)
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            self.runtime_layers.extend(rules);
            self.layer_sequence = sequence;
            self.board_resolution.affects_lethality(self.turn.active());
            for event in reductions {
                self.capture_event(&event, |_, _| 0)?;
            }
            if !positive_targets.is_empty() {
                self.record_stat_change_cause();
            }
            if has_negative {
                self.record_sweep_cause();
            }
            self.observe_causal_modify_targets(&positive_targets);
        }
        Ok(applied(count, None))
    }

    pub(super) fn expire_board_layers(&mut self) -> Result<()> {
        let next_turn = u64::from(self.turn.turn());
        self.facts.expire_keywords(next_turn);
        self.facts.expire_target_protection();
        let world = &self.entry.world;
        self.runtime_layers.retain(|rule| {
            !matches!(rule.duration, LayerDuration::Until(end) if next_turn >= end)
                && !matches!(rule.predicate, LayerPredicate::Entity(target) if world.resolve_entity(target).is_none())
        });
        self.refresh_witness_layers()
    }

    pub(super) fn refresh_witness_layers(&self) -> Result<()> {
        self.install_board_layers(self.runtime_layers.iter().cloned())
    }

    fn install_board_layers(&self, runtime: impl Iterator<Item = LayerRule>) -> Result<()> {
        let mut rules = self.attachment_copy_layers()?;
        if self.equipment_copies.has_copies() {
            self.board.replace_rules(rules.clone())?;
        }
        rules.extend(
            self.rules
                .showdown_members
                .witness_might_layers(&self.view())?,
        );
        rules.extend(self.rules.gear_activations.aura_layers(&self.view())?);
        rules.extend(self.exchange_might_layers()?);
        rules.extend(self.rules.dynamic_battlefield.might_layers(&self.view())?);
        if self.facts.buff_bonus != [0; 2] {
            let view = self.view();
            let layer = u8::try_from(
                pack_symbol(self.pack, "layer", "add_might")
                    .ok_or(MatchError::MissingSymbol("add_might"))?,
            )?;
            let index = u8::try_from(
                pack_symbol(self.pack, "stat", "might")
                    .ok_or(MatchError::MissingSymbol("might"))?,
            )?;
            for (&target, &timestamp) in &self.facts.buff_layers {
                let Some(controller) = view.controller(target) else {
                    continue;
                };
                let amount = i32::try_from(self.facts.buff_bonus[usize::from(controller.index())])?;
                if amount != 0 {
                    rules.push(LayerRule {
                        layer,
                        timestamp,
                        source: None,
                        duration: LayerDuration::Ongoing,
                        predicate: LayerPredicate::Entity(target),
                        operation: LayerOp::AddStat { index, amount },
                    });
                }
            }
        }
        rules.extend(runtime);
        Ok(self.board.replace_rules(rules)?)
    }
}
