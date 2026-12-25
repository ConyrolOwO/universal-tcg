//! Banish a declared unit for immediate or linked replay.

use super::*;
use crate::spells::SpellOrigin;
use tcg_ir::{
    eval::EvalContext,
    play_spec::read_play_spec,
    vm::{Bindings, TargetBindings},
};

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn banish_replay_target(
        &mut self,
        origin: Origin,
        parent: ChainId,
        arguments: &[Immediate],
    ) -> Result<()> {
        let [Immediate::Text(bind), Immediate::Text(location)] = arguments else {
            return Err(VmError::Malformed("banish and replay arguments").into());
        };
        let Some(item) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == parent && entry.controller == origin.actor)
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice.into());
        };
        let spell = match item {
            Item::Activation(ability)
                if ability.paid.source == origin.source
                    && self.instruction_word(*bind)? == "self"
                    && self.instruction_word(*location)? == "base" =>
            {
                return self.banish_unit_for_play(
                    origin,
                    parent,
                    origin.source,
                    Some((origin.actor, InstructedLocation::Base)),
                );
            }
            Item::Trigger { prepared, .. }
                if prepared.capture.origin.source == origin.source
                    && self.instruction_word(*location)? == "linked" =>
            {
                let Some([target]) = prepared.targets.get(bind).map(Vec::as_slice) else {
                    return Ok(());
                };
                if self.entity_zone(*target) != self.entity_zone(origin.source) {
                    return Ok(());
                }
                return self.banish_unit_for_play(origin, parent, *target, None);
            }
            Item::Spell(spell) => spell,
            _ => return Err(VmError::InvalidChoice.into()),
        };
        if spell.paid.source != origin.source {
            return Err(VmError::InvalidChoice.into());
        }
        let spec = read_play_spec(self.pack, spell.definition)?.ok_or(VmError::InvalidChoice)?;
        let (index, target_spec) = spec
            .targets
            .iter()
            .enumerate()
            .find(|(_, spec)| spec.bind.index == *bind)
            .ok_or(VmError::InvalidChoice)?;
        let execution_index = self
            .repeat_execution
            .filter(|exec| exec.id == parent)
            .map_or(0, |exec| exec.next.saturating_sub(1));
        let exec_targets = spec
            .resolution_targets_with_extra(
                &spell.paid.receipt,
                &spell.paid.targets,
                spell.base_repeats(),
            )?
            .nth(usize::from(execution_index))
            .ok_or(VmError::InvalidChoice)?;
        if self.instruction_word(*location)? == "original_or_base" {
            let targets = exec_targets.get(index).ok_or(VmError::InvalidChoice)?;
            let view = self.view();
            let eval = EvalContext {
                program: spec.program(),
                pack: self.pack,
                host: &view,
                actor: origin.actor,
                source: origin.source,
                registers: &Bindings::new(),
                inputs: &Bindings::new(),
                targets: &TargetBindings::new(),
            };
            let mut group = Vec::new();
            for &unit in &targets.objects {
                if let Some(site) = view.entity_zone(unit)
                    && self.is_board_zone(site)
                    && eval.filter(target_spec.item_filter.index, unit)?
                {
                    group.push((unit, site));
                }
            }
            return self.banish_for_owner_replay(origin, parent, group);
        }
        let Some([target]) = exec_targets
            .get(index)
            .map(|selection| selection.objects.as_slice())
        else {
            return Err(VmError::InvalidChoice.into());
        };
        let (target, origin_route) = (*target, spell.origin());
        let view = self.view();
        let Some(site) = view.entity_zone(target) else {
            return Ok(());
        };
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            actor: origin.actor,
            source: origin.source,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
        };
        if !self.is_board_zone(site)
            || matches!(origin_route, SpellOrigin::Concealed { site: locked, .. } if locked != site)
            || !eval.filter(target_spec.item_filter.index, target)?
        {
            return Ok(());
        }
        let location = match self.instruction_word(*location)? {
            "normal" => InstructedLocation::Normal,
            "base" => InstructedLocation::Base,
            "same_location" => InstructedLocation::Fixed(site),
            "any_battlefield" => InstructedLocation::Battlefields,
            _ => return Err(VmError::Malformed("banished unit destination").into()),
        };
        let owner = self
            .world()
            .resolve_entity(target)
            .ok_or(VmError::InvalidChoice)?
            .owner;
        self.banish_unit_for_play(origin, parent, target, Some((owner, location)))
    }

    // Banish belongs to the physical owner. A replay uses the player authorized
    // by the instruction, including when the source has changed controllers.
    fn banish_unit_for_play(
        &mut self,
        origin: Origin,
        parent: ChainId,
        target: EntityRef,
        replay: Option<(SeatId, InstructedLocation)>,
    ) -> Result<()> {
        let Some(site) = self
            .entity_zone(target)
            .filter(|zone| self.is_board_zone(*zone))
        else {
            return Ok(());
        };
        let state = *self
            .world()
            .resolve_entity(target)
            .ok_or(VmError::InvalidChoice)?;
        let banish = self
            .zones()
            .owned(state.owner, SeatZone::Banish)
            .ok_or(VmError::InvalidChoice)?;
        // return_to_owners retires copied tokens on board exit and clears the
        // copy marker. Only real cards and printed tokens arrive in banish.
        let copied_token = self.facts.is_copied_token(target);
        self.return_to_owners(
            origin.actor,
            &[target],
            self.rules.instructed_units.banish_zone,
        )?;
        self.observe_showdown_move(site, banish)?;
        if copied_token {
            return Ok(());
        }
        let source = self
            .world()
            .bind_entity(target.entity)
            .ok_or(VmError::InvalidChoice)?;
        if self.rules.combat.is_printed_token(state.definition)? {
            self.entry.world.retire_entity(source)?;
            self.facts.retain_live(&self.entry.world);
            return Ok(());
        }
        let Some((player, location)) = replay else {
            self.linked_banish.link_unit(origin.source, source);
            return Ok(());
        };
        self.stage_instructed_unit(
            DirectedUnit {
                parent,
                player,
                instruction: UnitPlayInstruction {
                    source: banish,
                    location,
                    payment: InstructedPayment::Free,
                },
            },
            source,
        )
    }
}
