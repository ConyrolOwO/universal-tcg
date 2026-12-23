use super::*;
use tcg_ir::vm::VmPlayModifier;

impl BoardFacts {
    pub(super) fn permits_permanent(&self, player: SeatId, kind: DeploymentKind) -> bool {
        let index = usize::from(player.index());
        match kind {
            DeploymentKind::Unit => !self.unit_locks[index],
            DeploymentKind::Gear => !self.gear_locks[index],
        }
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn restrict_card_type(
        &mut self,
        player: SeatId,
        card_type: u32,
    ) -> std::result::Result<(), VmError> {
        let locks = if self.rules.symbols.card_type_spell == Some(card_type) {
            &mut self.facts.spell_locks
        } else if self.rules.symbols.card_type_unit == Some(card_type) {
            &mut self.facts.unit_locks
        } else if self.rules.symbols.card_type_gear == Some(card_type) {
            &mut self.facts.gear_locks
        } else {
            return Err(VmError::Malformed("unsupported play restriction"));
        };
        locks[usize::from(player.index())] = true;
        Ok(())
    }

    pub(super) fn grant_play_modifier(
        &mut self,
        player: SeatId,
        card_type: Option<u32>,
        next_only: bool,
        modifier: VmPlayModifier,
    ) -> Result<VmOutcome> {
        let applies = |target: Option<u32>| card_type.is_some() && card_type == target;
        let is_unit = applies(self.rules.symbols.card_type_unit);
        let is_spell = applies(self.rules.symbols.card_type_spell);
        let is_gear = applies(self.rules.symbols.card_type_gear);
        let seat = usize::from(player.index());
        match modifier {
            VmPlayModifier::EntryOrientation { orientation } if is_unit => {
                return self.grant_entry_orientation(player, orientation, next_only);
            }
            VmPlayModifier::CounterBonus {
                counter,
                stat,
                amount,
            } if is_unit && !next_only => {
                return self.grant_counter_bonus(player, counter, stat, amount);
            }
            VmPlayModifier::ExtraDestination { zone_kind }
                if is_unit
                    && next_only
                    && self.rules.symbols.zone_battlefield == Some(zone_kind) =>
            {
                self.facts.next_unit_any_site[seat] = true;
            }
            VmPlayModifier::WaivePlacementCost { zone_kind }
                if card_type.is_none() && !next_only =>
            {
                return self.waive_placement_cost(player, zone_kind);
            }
            VmPlayModifier::GrantKeyword { keyword }
                if is_unit
                    && next_only
                    && self.rules.symbols.kw_accelerate == Some(keyword) =>
            {
                self.facts.next_unit_accelerate[seat] = true;
            }
            VmPlayModifier::BonusDamage { amount } if is_spell && next_only => {
                let bonus = &mut self.facts.next_spell_damage[seat];
                *bonus = bonus
                    .checked_add(amount)
                    .ok_or(MatchError::OrdinalOverflow)?;
            }
            VmPlayModifier::WaiveResource { resource, maximum }
                if is_gear
                    && next_only
                    && self.rules.symbols.res_energy == Some(resource) =>
            {
                self.facts.gear_waivers[seat].push(maximum);
            }
            VmPlayModifier::WaiveResource { resource, maximum }
                if is_spell
                    && next_only
                    && self.rules.symbols.res_energy == Some(resource) =>
            {
                self.facts.spell_waivers[seat].push(maximum);
            }
            _ => return Err(MatchError::MissingSymbol("play modifier").into()),
        }
        Ok(applied(1, None))
    }
}
