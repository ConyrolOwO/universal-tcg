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
        let is = |name| pack_symbol(self.pack, "card_type", name) == Some(card_type);
        let locks = if is("spell") {
            &mut self.facts.spell_locks
        } else if is("unit") {
            &mut self.facts.unit_locks
        } else if is("gear") {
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
        let applies =
            |name| card_type.is_some() && card_type == pack_symbol(self.pack, "card_type", name);
        let seat = usize::from(player.index());
        match modifier {
            VmPlayModifier::EntryOrientation { orientation } if applies("unit") => {
                return self.grant_entry_orientation(player, orientation, next_only);
            }
            VmPlayModifier::CounterBonus {
                counter,
                stat,
                amount,
            } if applies("unit") && !next_only => {
                return self.grant_counter_bonus(player, counter, stat, amount);
            }
            VmPlayModifier::ExtraDestination { zone_kind }
                if applies("unit")
                    && next_only
                    && pack_symbol(self.pack, "zone", "battlefield") == Some(zone_kind) =>
            {
                self.facts.next_unit_any_site[seat] = true;
            }
            VmPlayModifier::WaivePlacementCost { zone_kind }
                if card_type.is_none() && !next_only =>
            {
                return self.waive_placement_cost(player, zone_kind);
            }
            VmPlayModifier::GrantKeyword { keyword }
                if applies("unit")
                    && next_only
                    && pack_symbol(self.pack, "keyword", "Accelerate") == Some(keyword) =>
            {
                self.facts.next_unit_accelerate[seat] = true;
            }
            VmPlayModifier::BonusDamage { amount } if applies("spell") && next_only => {
                let bonus = &mut self.facts.next_spell_damage[seat];
                *bonus = bonus
                    .checked_add(amount)
                    .ok_or(MatchError::OrdinalOverflow)?;
            }
            VmPlayModifier::WaiveResource { resource, maximum }
                if applies("gear")
                    && next_only
                    && pack_symbol(self.pack, "resource", "energy") == Some(resource) =>
            {
                self.facts.gear_waivers[seat].push(maximum);
            }
            VmPlayModifier::WaiveResource { resource, maximum }
                if applies("spell")
                    && next_only
                    && pack_symbol(self.pack, "resource", "energy") == Some(resource) =>
            {
                self.facts.spell_waivers[seat].push(maximum);
            }
            _ => return Err(MatchError::MissingSymbol("play modifier").into()),
        }
        Ok(applied(1, None))
    }
}
