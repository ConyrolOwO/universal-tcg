use std::{cell::RefCell, collections::BTreeMap};

use tcg_ir::{
    static_spec::{StaticSpecRef, read_static_spec},
    vm::{Immediate, VmModifier},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use crate::{
    battlefield_effects::{BattlefieldPolicy, DamageDraft},
    board_view::BoardView,
    combat::{AssignmentRules, Combat},
    combat_apply::{CombatHit, DefeatCandidate, UnitBeforeCombatEvent},
    setup::SelectedBattlefield,
};

use super::*;

pub(super) struct DamageRules<'p> {
    by_card: BTreeMap<CardDefId, Vec<StaticSpecRef<'p>>>,
    prevent_damage: Option<u32>,
    prevent_enemy_effect_damage: Option<u32>,
    pub(super) gear_ability_bonus: Option<u32>,
    chosen_penalty: Option<u32>,
    opposing_damage_lethal: Option<u32>,
    register_prevention: Option<u16>,
    register_global_prevention: Option<u16>,
}

impl<'p> DamageRules<'p> {
    pub(super) fn immune(&self, board: &BoardView<'_, '_>, source: EntityRef) -> bool {
        self.self_trait(board, source, self.prevent_damage)
    }
    pub(super) fn read(pack: &'p ArchivedGamePack) -> Result<Self> {
        let layer = pack_symbol(pack, "layer", "damage_policy");
        let mut by_card = BTreeMap::new();
        if let Some(layer) = layer {
            for (index, card) in pack.cards.iter().enumerate() {
                let card_id = CardDefId(u32::try_from(index)?);
                let first = card.slots.start.to_native();
                let end = first + card.slots.len.to_native();
                for index in first..end {
                    let slot = &pack.bytecode.slots[index as usize];
                    if matches!(slot.kind, ArchivedSlotKind::StaticAbility)
                        && matches!(slot.status, ArchivedSlotStatus::Executable)
                    {
                        let declaration = read_static_spec(pack, card_id, index)?;
                        if declaration.layer.id == layer {
                            by_card
                                .entry(card_id)
                                .or_insert_with(Vec::new)
                                .push(declaration);
                        }
                    }
                }
            }
        }
        Ok(Self {
            by_card,
            prevent_damage: pack_symbol(pack, "trait", "prevent_damage"),
            prevent_enemy_effect_damage: pack_symbol(pack, "trait", "prevent_enemy_effect_damage"),
            gear_ability_bonus: pack_symbol(pack, "trait", "gear_ability_bonus"),
            chosen_penalty: pack_symbol(pack, "trait", "chosen_might_penalty"),
            opposing_damage_lethal: pack_symbol(pack, "trait", "lethal_opposing_damage"),
            register_prevention: pack_symbol(pack, "dialect_op", "register_damage_prevention")
                .map(u16::try_from)
                .transpose()?,
            register_global_prevention: pack_symbol(
                pack,
                "dialect_op",
                "prevent_effect_damage_for_turn",
            )
            .map(u16::try_from)
            .transpose()?,
        })
    }

    pub(super) fn self_trait(
        &self,
        board: &BoardView<'_, '_>,
        source: EntityRef,
        trait_id: Option<u32>,
    ) -> bool {
        let Some(id) = trait_id else { return false };
        let Some(rules) = board
            .card_definition(source)
            .and_then(|card| self.by_card.get(&card))
        else {
            return false;
        };
        rules.iter().any(|rule| {
            rule.modifiers_for(board, source, source)
                .is_ok_and(|modifiers| {
                    modifiers.into_iter().any(
                        |modifier| matches!(modifier, VmModifier::AddTrait(value) if value == id),
                    )
                })
        })
    }

    pub(super) fn increases_chosen_penalty(
        &self,
        board: &BoardView<'_, '_>,
        source: EntityRef,
    ) -> bool {
        self.self_trait(board, source, self.chosen_penalty)
    }

    pub(super) fn lethal_controllers(&self, board: &BoardView<'_, '_>, zones: Zones) -> u8 {
        let Some(trait_id) = self.opposing_damage_lethal else {
            return 0;
        };
        let bases = (0..board.world().seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| zones.owned(seat, SeatZone::Base));
        let fields = zones.active_battlefields(board.world());
        let mut mask = 0;
        for zone in bases.chain(fields) {
            for &entity in board.world().members(zone).unwrap_or_default() {
                let Some(state) = board.world().entity(entity) else {
                    continue;
                };
                let Some(rules) = self.by_card.get(&state.definition) else {
                    continue;
                };
                let Some(source) = board.world().bind_entity(entity) else {
                    continue;
                };
                let Some(controller) = board.controller(source) else {
                    continue;
                };
                if rules.iter().any(|rule| {
                    rule.modifiers_for_actor(board, source, source, controller)
                        .is_ok_and(|modifiers| {
                            modifiers.into_iter().any(|modifier| {
                            matches!(modifier, VmModifier::AddTrait(id) if id == trait_id)
                        })
                        })
                }) {
                    mask |= seat_bit(controller);
                }
            }
        }
        mask
    }

    pub(super) fn has_rule(&self, card: CardDefId) -> bool {
        self.by_card.contains_key(&card)
    }
}

#[derive(Clone, Default)]
pub(super) struct DamageEffects {
    pub(super) shields: Vec<DamageShield>,
    pub(super) credits: DamageCredits,
    pub(super) global: Vec<PreventionSource>,
    pub(super) pending: Option<Box<super::damage_choice::PendingDamage>>,
}

#[derive(Clone, Default)]
pub(super) struct DamageCredits(Vec<(EntityRef, u8)>);

impl DamageCredits {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    pub(super) fn forget(&mut self, target: EntityRef) {
        self.0.retain(|&(entity, _)| entity != target);
    }

    pub(super) fn record(&mut self, target: EntityRef, actor: SeatId) {
        let bit = seat_bit(actor);
        if let Some((_, mask)) = self.0.iter_mut().find(|(entity, _)| *entity == target) {
            *mask |= bit;
        } else {
            self.0.push((target, bit));
        }
    }

    fn opposing_lethal(&self, before: &UnitBeforeCombatEvent, controllers: u8) -> bool {
        let opposing = controllers & !seat_bit(before.controller());
        before.marked != 0
            && opposing != 0
            && self
                .0
                .iter()
                .any(|&(unit, mask)| unit == before.lki.entity && mask & opposing != 0)
    }
}

fn seat_bit(seat: SeatId) -> u8 {
    1 << seat.index()
}

pub(super) struct LethalDamagePolicy<'a> {
    pub(super) credits: &'a DamageCredits,
    pub(super) controllers: u8,
}

impl BattlefieldPolicy for LethalDamagePolicy<'_> {
    fn is_lethal(&self, _: &BoardView<'_, '_>, before: &UnitBeforeCombatEvent, might: i32) -> bool {
        before.marked != 0
            && (i64::from(before.marked) >= i64::from(might)
                || self.credits.opposing_lethal(before, self.controllers))
    }
}

#[derive(Clone, Copy)]
pub(super) struct DamageShield {
    target: EntityRef,
    pub(super) remaining: u32,
    one_shot_full: bool,
    source: PreventionSource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PreventionSource {
    pub(super) object: EntityRef,
    pub(super) definition: CardDefId,
}

#[derive(Clone, Debug)]
pub(super) struct PreventionElection {
    pub(super) chooser: SeatId,
    pub(super) target: EntityRef,
    pub(super) choices: Vec<PreventionSource>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PreventionAnswer {
    pub(super) target: EntityRef,
    pub(super) source: PreventionSource,
}

impl DamageShield {
    pub(super) fn has_remaining(&self) -> bool {
        self.remaining != 0
    }
}

fn prevent(shields: &mut [DamageShield], target: EntityRef, mut amount: u32) -> u32 {
    if amount == 0 {
        return 0;
    }
    for shield in shields
        .iter_mut()
        .filter(|shield| shield.target == target && shield.has_remaining())
    {
        if shield.one_shot_full {
            shield.remaining = 0;
            return 0;
        }
        let prevented = shield.remaining.min(amount);
        shield.remaining -= prevented;
        amount -= prevented;
        if amount == 0 {
            break;
        }
    }
    amount
}

fn has_one_shot_full_shield(shields: &[DamageShield], target: EntityRef) -> bool {
    shields
        .iter()
        .any(|shield| shield.target == target && shield.one_shot_full && shield.has_remaining())
}

fn prevention(shields: &[DamageShield], target: EntityRef) -> u32 {
    shields
        .iter()
        .filter(|shield| shield.target == target && !shield.one_shot_full)
        .fold(0u32, |total, shield| total.saturating_add(shield.remaining))
}

pub(super) struct SpellDamagePolicy<'a, 'p> {
    pub(super) rules: &'a DamageRules<'p>,
    pub(super) fields: [Option<SelectedBattlefield>; 3],
    pub(super) effect_source: Option<EntityRef>,
    pub(super) bonus_already_allocated: bool,
    pub(super) gear_ability_bonus: u32,
    pub(super) shields: RefCell<Vec<DamageShield>>,
    pub(super) global: &'a [PreventionSource],
    pub(super) answers: &'a [PreventionAnswer],
    pub(super) awaiting: RefCell<Option<PreventionElection>>,
}

impl BattlefieldPolicy for SpellDamagePolicy<'_, '_> {
    fn damage(&self, board: &BoardView<'_, '_>, batch: &[DamageDraft]) -> Option<Vec<u32>> {
        let mut shields = self.shields.borrow_mut();
        let mut answers = self.answers.iter();
        batch
            .iter()
            .map(|hit| {
                let effect_damage = self
                    .effect_source
                    .is_some_and(|source| hit.source.is_none_or(|actual| actual == source));
                if self.rules.immune(board, hit.target.lki.entity)
                    || (effect_damage
                        && hit.actor != hit.target.controller()
                        && self.rules.self_trait(
                            board,
                            hit.target.lki.entity,
                            self.rules.prevent_enemy_effect_damage,
                        ))
                {
                    return Some(0);
                }
                let mut amount = hit.amount;
                if amount > 0
                    && !self.bonus_already_allocated
                    && let Some(source) = self.effect_source
                    && hit.source.is_none_or(|actual| actual == source)
                {
                    amount = amount.checked_add(board.attached_damage_bonus(hit.actor)?)?;
                    amount = amount.checked_add(board.spell_damage_bonus(source))?;
                    amount = amount.checked_add(self.gear_ability_bonus)?;
                }
                if !self.bonus_already_allocated
                    && self
                        .effect_source
                        .is_some_and(|source| hit.source.is_none_or(|actual| actual == source))
                    && let Some(field) = self
                        .fields
                        .iter()
                        .flatten()
                        .find(|field| field.site == hit.target.lki.location.zone)
                {
                    amount = amount.checked_add(board.field_damage_bonus(
                        field.card,
                        hit.target.lki.entity,
                        hit.actor,
                    )?)?;
                }
                amount = amount.checked_mul(board.damage_multiplier(hit.target.lki.entity)?)?;
                if self.global.is_empty()
                    || self
                        .effect_source
                        .is_none_or(|source| hit.source.is_some_and(|actual| actual != source))
                {
                    return Some(prevent(&mut shields, hit.target.lki.entity, amount));
                }
                let target = hit.target.lki.entity;
                while amount != 0 {
                    let mut choices = shields
                        .iter()
                        .filter(|shield| shield.target == target && shield.has_remaining())
                        .map(|shield| shield.source)
                        .chain(self.global.iter().copied())
                        .collect::<Vec<_>>();
                    choices.dedup();
                    let chosen = if let [only] = choices.as_slice() {
                        *only
                    } else if let Some(answer) = answers.next() {
                        if answer.target != target || !choices.contains(&answer.source) {
                            return None;
                        }
                        answer.source
                    } else {
                        *self.awaiting.borrow_mut() = Some(PreventionElection {
                            chooser: hit.target.controller(),
                            target,
                            choices,
                        });
                        return None;
                    };
                    if let Some(shield) = shields.iter_mut().find(|shield| {
                        shield.target == target && shield.source == chosen && shield.has_remaining()
                    }) {
                        if shield.one_shot_full {
                            shield.remaining = 0;
                            amount = 0;
                        } else {
                            let prevented = shield.remaining.min(amount);
                            shield.remaining -= prevented;
                            amount -= prevented;
                        }
                    } else {
                        amount = 0;
                    }
                }
                Some(amount)
            })
            .collect()
    }
}

pub(super) struct CombatDamagePolicy<'a, 'p, P> {
    pub(super) damage_rules: &'a DamageRules<'p>,
    pub(super) delegate: &'a P,
    pub(super) original_shields: &'a [DamageShield],
    pub(super) shields: RefCell<Vec<DamageShield>>,
    pub(super) credits: RefCell<DamageCredits>,
    pub(super) controllers: u8,
}

impl<P: CombatPolicy> CombatPolicy for CombatDamagePolicy<'_, '_, P> {
    fn placed_damage(&self, board: &BoardView<'_, '_>, hit: &CombatHit) -> Option<u32> {
        if self.damage_rules.immune(board, hit.before.lki.entity) {
            return Some(0);
        }
        let amount = self
            .delegate
            .placed_damage(board, hit)?
            .checked_mul(board.damage_multiplier(hit.before.lki.entity)?)?;
        let placed = prevent(
            &mut self.shields.borrow_mut(),
            hit.before.lki.entity,
            amount,
        );
        if placed != 0 && self.controllers != 0 {
            self.credits
                .borrow_mut()
                .record(hit.before.lki.entity, hit.assigner);
        }
        Some(placed)
    }

    fn is_defeated(&self, board: &BoardView<'_, '_>, candidate: &DefeatCandidate) -> Option<bool> {
        let mut candidate = *candidate;
        candidate.lethal |= self
            .credits
            .borrow()
            .opposing_lethal(&candidate.before, self.controllers);
        self.delegate.is_defeated(board, &candidate)
    }

    fn minimum_assigned_for_lethal(
        &self,
        board: &BoardView<'_, '_>,
        hit: &CombatHit,
        might: u32,
    ) -> Option<u32> {
        if self.damage_rules.immune(board, hit.before.lki.entity)
            || has_one_shot_full_shield(self.original_shields, hit.before.lki.entity)
        {
            return None;
        }
        let minimum = if self.controllers & seat_bit(hit.assigner) != 0 {
            1
        } else {
            self.delegate
                .minimum_assigned_for_lethal(board, hit, might)?
        };
        Some(
            minimum
                .checked_add(prevention(self.original_shields, hit.before.lki.entity))?
                .div_ceil(board.damage_multiplier(hit.before.lki.entity)?),
        )
    }

    fn ceases_in_trash(
        &self,
        unit: &crate::combat_apply::UnitBeforeCombatEvent,
        printed_token: bool,
    ) -> bool {
        self.delegate.ceases_in_trash(unit, printed_token)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn damage_operation(&self, op: u16) -> bool {
        self.rules.damage.register_prevention == Some(op)
            || self.rules.damage.register_global_prevention == Some(op)
    }

    pub(super) fn register_damage_prevention(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::HostFailure(
                "damage prevention requires a resolving spell".into(),
            ));
        };
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::HostFailure(
                "damage prevention lost its source".into(),
            ));
        };
        if spell.paid.source != origin.source || spell.paid.actor != origin.actor {
            return Err(VmError::HostFailure(
                "damage prevention source changed".into(),
            ));
        }
        let source = PreventionSource {
            object: origin.source,
            definition: spell.definition,
        };
        if self.rules.damage.register_global_prevention == Some(op) {
            if !arguments.is_empty() || !spell.paid.targets.is_empty() {
                return Err(VmError::Malformed("global damage prevention is untargeted"));
            }
            self.damage_effects.global.push(source);
            return Ok(HostStep::Complete(()));
        }
        let [Immediate::Int(remaining)] = arguments else {
            return Err(VmError::Malformed("expected a damage prevention amount"));
        };
        let (remaining, one_shot_full) = if *remaining == -1 {
            (u32::MAX, true)
        } else {
            (
                u32::try_from(*remaining)
                    .map_err(|_| VmError::Malformed("invalid damage prevention amount"))?,
                false,
            )
        };
        if let [selection] = spell.paid.targets.as_slice()
            && let [target] = selection.objects.as_slice()
            && self
                .entity_zone(*target)
                .is_some_and(|zone| self.is_board_zone(zone))
            && remaining != 0
        {
            self.damage_effects.shields.push(DamageShield {
                target: *target,
                remaining,
                one_shot_full,
                source,
            });
            self.observe_causal_modify_targets(&[*target]);
        }
        Ok(HostStep::Complete(()))
    }

    pub fn combat_assignment_rules(&self) -> AssignmentRules {
        let Some(showdown) = self.turn.priority().showdown() else {
            return AssignmentRules::default();
        };
        let view = self.view();
        let mut rules = AssignmentRules::default();
        for unit in view.zone_members(showdown.battlefield).unwrap_or_default() {
            if view.has_self_trait(unit, "ignore_tank") {
                if view.controller(unit) == Some(showdown.attacker) {
                    rules.ignore_attacker_targets_tank = true;
                } else if view
                    .controller(unit)
                    .is_some_and(|c| c != showdown.attacker)
                {
                    rules.ignore_defender_targets_tank = true;
                }
            }
        }
        for object in self.friendly_permanents(showdown.attacker) {
            if view.has_self_trait(object, "recall_all_on_attacking_tie") {
                rules.recall_defenders_on_tie = true;
                break;
            }
        }
        rules
    }

    pub fn prepare_combat_assignment(&self, mut rules: AssignmentRules) -> Result<Combat> {
        let board_rules = self.combat_assignment_rules();
        rules.ignore_attacker_targets_tank |= board_rules.ignore_attacker_targets_tank;
        rules.ignore_defender_targets_tank |= board_rules.ignore_defender_targets_tank;
        rules.recall_defenders_on_tie |= board_rules.recall_defenders_on_tie;
        let priority = self.turn.priority();
        let showdown = priority
            .showdown()
            .ok_or(MatchError::Window(priority.window()))?;
        let ledger = self
            .showdown_ledger
            .as_ref()
            .ok_or(MatchError::Window(priority.window()))?;
        let controller = self
            .battlefield_control()
            .iter()
            .find(|field| field.site == showdown.battlefield)
            .and_then(|field| field.controller);
        let roster = self.combat_roster()?;
        let lethal = self
            .rules
            .damage
            .lethal_controllers(&self.view(), self.zones());
        Ok(Combat::new_with_lethal(
            showdown.attacker,
            controller,
            ledger.is_combat(),
            roster,
            rules,
            |unit| {
                if self.rules.damage.immune(&self.view(), unit.unit) {
                    return None;
                }
                if has_one_shot_full_shield(&self.damage_effects.shields, unit.unit) {
                    return Some(u32::MAX);
                }
                let enemy =
                    SeatId::new(unit.controller.index() ^ 1).expect("Riftbound is two-seat");
                let minimum = if lethal & seat_bit(enemy) != 0 {
                    1
                } else {
                    unit.might.saturating_sub(unit.marked).max(1)
                };
                Some(minimum.saturating_add(prevention(&self.damage_effects.shields, unit.unit)))
            },
        )?)
    }

    pub(super) fn damage_fields(&self) -> [Option<SelectedBattlefield>; 3] {
        let mut fields = [None; 3];
        for (slot, field) in fields.iter_mut().zip(self.battlefield_sources()) {
            *slot = Some(field);
        }
        fields
    }
}
