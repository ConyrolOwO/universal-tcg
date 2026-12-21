//! Compute costs from the current board for both the offered actions and payment.
use super::{Ability::*, *};

impl<R: SetupRandom> Duel<'_, R> {
    pub(in crate::duel) fn early_evolution(&self, target: EntityId) -> Result<bool, DuelError> {
        let seat = self.turn.actor;
        Ok(match self.pokemon(target)?.ability {
            Evolve(0) => true,
            Evolve(1) => self.active(seat)? == target,
            Evolve(2) => self.turn.number == 2,
            Evolve(3) => self.has_in_play(seat, "小嘴蜗"),
            Evolve(4) => self.has_in_play(seat, "盖盖虫"),
            _ => false,
        })
    }
    pub(in crate::duel) fn retreat_cost(
        &self,
        seat: SeatId,
        active: EntityId,
    ) -> Result<u8, DuelError> {
        let p = self.pokemon(active)?;
        let evolved = p.evolves_from.is_some();
        match p.ability {
            RetreatEmpty if self.attached(seat, active).is_empty() => return Ok(0),
            RetreatEnergy(code) if self.has_attached(seat, active, code) => return Ok(0),
            _ => {}
        }
        let mut cost = p.retreat.saturating_add(self.gravity_increase()?);
        if self.combat.conditions[entity_index(active)].retreat_plus == self.turn.number {
            cost = cost.saturating_add(1);
        }
        if let Some((end, n)) = self.combat.conditions[entity_index(active)].burden
            && end == self.turn.number
        {
            cost = cost.saturating_add(n as u8);
        }
        use super::super::stadium::Stadium;
        match self.affecting_stadium(active) {
            Some(Stadium::Castle) if self.printed_name(active)?.starts_with("N的") => {
                return Ok(0);
            }
            Some(Stadium::Wasteland) if !evolved && p.element != Element::Fighting => {
                cost = cost.saturating_add(1)
            }
            _ => {}
        }
        for holder in self.field_cards(opponent(seat)) {
            if let RetreatIncrease(amount, mode) = self.pokemon(holder)?.ability
                && (mode == 0 || evolved)
            {
                cost = cost.saturating_add(amount as u8);
            }
        }
        for holder in self.field_cards(seat) {
            match self.pokemon(holder)?.ability {
                RetreatAura(n) if holder != active => cost = cost.saturating_sub(n as u8),
                RetreatFree(_, 0) => return Ok(0),
                RetreatFree(_, 1) if !evolved => return Ok(0),
                RetreatFree(code, 2) if self.has_attached(seat, active, code) => return Ok(0),
                _ => {}
            }
        }
        match self.affecting_stadium(active) {
            Some(Stadium::Beach) if !evolved => cost = cost.saturating_sub(1),
            Some(Stadium::Resort) if self.printed_name(active)? == "可达鸭" => {
                cost = cost.saturating_sub(1)
            }
            _ => {}
        }
        self.tool_retreat(active, cost)
    }
    pub(in crate::duel) fn attack_allowed(
        &self,
        seat: SeatId,
        id: EntityId,
    ) -> Result<bool, DuelError> {
        if self.combat.history.rest_all[index(seat)] == self.turn.number
            || (self.combat.history.freeze == self.turn.number && self.energy_total(seat, id)? <= 2)
            || self.turn.trainer.no_attack == self.turn.number
        {
            return Ok(false);
        }
        let p = self.pokemon(id)?;
        let remaining = self
            .max_hp(id)?
            .saturating_sub(self.damage[entity_index(id)]);
        let mut has_ex = false;
        for holder in self.field_cards(opponent(seat)) {
            let foe = self.pokemon(holder)?;
            if let AttackLock(limit) = foe.ability
                && remaining <= limit
            {
                return Ok(false);
            }
            has_ex |= foe.prizes > 1;
        }
        Ok(match p.ability {
            AttackRestrictEx => has_ex,
            AttackRequireTeam(n) => {
                self.field_cards(seat)
                    .filter(|&card| {
                        self.printed_name(card)
                            .is_ok_and(|name| name.starts_with("火箭队的"))
                    })
                    .count()
                    >= usize::from(n)
            }
            _ => true,
        })
    }
    pub(in crate::duel) fn attack_payable(
        &self,
        seat: SeatId,
        id: EntityId,
        mut attack: Attack<'_>,
        energy: &[Element],
    ) -> Result<bool, DuelError> {
        use crate::combat::{Effect::*, Technique::Printed};
        if self.turn.number == 1
            && self.pokemon(id)?.ability != AttackFirst
            && !matches!(attack.technique, Printed(EarlyCall | EarlyEvolution, _))
        {
            return Ok(false);
        }
        let i = entity_index(id);
        if let Some((end, n)) = self.combat.conditions[i].attack_plus
            && end == self.turn.number
        {
            attack.total = attack.total.saturating_add(n as u8);
        }
        match attack.technique {
            Printed(EarlyShuffle | NoSupport, _) if self.turn.number != 2 => return Ok(false),
            Printed(NeedNeedle, _) if !self.used_last(seat, id, "麻痹针刺") => {
                return Ok(false);
            }
            Printed(NeedRoll, _) if !self.used_last(seat, id, "滚动") => return Ok(false),
            Printed(Angelite, _)
                if self.combat.history.angelite[index(seat)] == self.turn.number =>
            {
                return Ok(false);
            }
            Printed(FutureCost, _) if self.has_future_tool(id) => {
                attack.total = 3;
                attack.cost = [0; 8];
            }
            Printed(LateBench, _) if self.turn.number == 2 => return Ok(false),
            Printed(SickDiscount, _) if self.combat.conditions[i].flags != 0 => return Ok(true),
            Printed(EmptyDiscount, _) if self.members(seat, ZoneKind::Hand).is_empty() => {
                attack.cost = [0; 8];
                attack.cost[5] = 1;
                attack.total = 1;
            }
            Printed(HurtDiscount, _) if self.damage[i] > 0 => {
                attack.cost = [0; 8];
                attack.cost[0] = 1;
                attack.total = 1;
            }
            _ => {}
        }
        let other = opponent(seat);
        if self.pokemon(id)?.ability == AntiPlasma
            && attack.name == "三重冰霜"
            && self.members(other, ZoneKind::Discard).iter().any(|&card| {
                self.printed_name(card)
                    .is_ok_and(|name| name.contains("阿克罗玛"))
            })
        {
            attack.cost = [0; 8];
            attack.total = 1;
        }
        if let Some((end, n)) = self.combat.conditions[entity_index(id)].burden
            && end == self.turn.number
        {
            attack.total = attack.total.saturating_add(n as u8);
        }
        if self.affecting_stadium(id) == Some(super::super::stadium::Stadium::League)
            && self.pokemon(id)?.evolves_from.is_none()
        {
            attack.total = attack.total.saturating_add(1);
        }
        let extra = match self.pokemon(self.active(other)?)?.ability {
            AttackCost(n) => n as u8,
            BasicAttackCost if self.pokemon(id)?.stage == 0 => 1,
            _ => 0,
        };
        attack.total = attack.total.saturating_add(extra);
        // Only reduce the total when the text specifies Colorless. The typed
        // energy requirements in Attack::can_pay still have to be met.
        let discount = match self.pokemon(id)?.ability {
            CostBench => self.members(other, ZoneKind::Bench).len(),
            CostPrizes if attack.name == "血月" => {
                6usize.saturating_sub(self.members(other, ZoneKind::Prize).len())
            }
            CostDiscard => self
                .members(seat, ZoneKind::Discard)
                .iter()
                .filter(|&&card| self.printed_name(card).ok() == Some("海岱"))
                .count(),
            CostThree
                if ["花椰猿", "爆香猿", "冷水猿"]
                    .iter()
                    .all(|name| self.has_in_play(seat, name)) =>
            {
                usize::from(attack.total)
            }
            CostPartner if self.has_in_play(seat, "尼多后") => return Ok(true),
            CostEqual
                if attack.name == "恐慌嗥鸣"
                    && self.members(seat, ZoneKind::Hand).len()
                        == self.members(other, ZoneKind::Hand).len() =>
            {
                return Ok(true);
            }
            CostTera
                if attack.name == "舍身冲撞"
                    && self
                        .field_cards(seat)
                        .any(|card| self.pokemon(card).is_ok_and(|p| p.tera)) =>
            {
                return Ok(energy.iter().any(|e| e.provides(Element::Psychic)));
            }
            _ => 0,
        };
        attack.total = attack
            .total
            .saturating_sub(discount as u8)
            .saturating_sub(self.tool_discount(seat, id)?);
        Ok(attack.can_pay(energy.iter().copied()))
    }
}
