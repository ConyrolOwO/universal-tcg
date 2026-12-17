use super::*;
use tcg_ir::vm::VmPlayModifier;

impl<R: RngSource + Clone> Duel<'_, R> {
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
            _ => return Err(MatchError::MissingSymbol("play modifier").into()),
        }
        Ok(applied(1, None))
    }
}
