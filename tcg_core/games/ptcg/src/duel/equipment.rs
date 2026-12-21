//! Tools are independent from attached Energy and evolution layers.

use super::*;
use crate::{combat::POISON, printed::Element};
use tcg_core::observation::OpaqueHandle;
mod effects;
pub(super) use effects::EquipmentChoice;
use effects::Machine;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FieldStats {
    pub host: OpaqueHandle,
    pub tool: Option<OpaqueHandle>,
    pub extra_tools: [Option<OpaqueHandle>; 3],
    pub max_hp: u16,
    pub retreat: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Tool {
    Balloon,
    Bravery,
    Cynthia,
    Hop,
    Stone,
    Defiance,
    Charm,
    Rigid,
    Vitality,
    Rocky,
    Leftovers,
    Jumbo,
    Punch,
    Vest,
    Future,
    Board,
    Lucky,
    Mochi,
    Catcher,
    Pearl,
    Goggles,
    Luxury,
    Ancient,
    Hero,
    Belt,
    Crystal,
    Bomb,
    Gravity,
    Hypnosis,
    Survival,
    Berry(Element),
    Patrol,
    Duster,
    Choice,
    Machine(Machine),
    Hourglass,
    Hope,
    Baton,
    Share,
    Fan,
}

impl Tool {
    pub(crate) fn parse(key: &str) -> Option<Self> {
        Some(match key {
            "balloon" => Self::Balloon,
            "bravery_band" => Self::Bravery,
            "cynthia" => Self::Cynthia,
            "hop" => Self::Hop,
            "stone" => Self::Stone,
            "defiance" => Self::Defiance,
            "charm" => Self::Charm,
            "rigid" => Self::Rigid,
            "vitality" => Self::Vitality,
            "rocky" => Self::Rocky,
            "leftovers" => Self::Leftovers,
            "jumbo" => Self::Jumbo,
            "punch" => Self::Punch,
            "vest" => Self::Vest,
            "future" => Self::Future,
            "board" => Self::Board,
            "lucky" => Self::Lucky,
            "mochi" => Self::Mochi,
            "catcher" => Self::Catcher,
            "pearl" => Self::Pearl,
            "goggles" => Self::Goggles,
            "luxury" => Self::Luxury,
            "ancient" => Self::Ancient,
            "hero" => Self::Hero,
            "belt" => Self::Belt,
            "crystal" => Self::Crystal,
            "bomb" => Self::Bomb,
            "gravity" => Self::Gravity,
            "hypnosis" => Self::Hypnosis,
            "survival" => Self::Survival,
            "berry_water" => Self::Berry(Element::Water),
            "berry_fire" => Self::Berry(Element::Fire),
            "berry_psychic" => Self::Berry(Element::Psychic),
            "berry_dragon" => Self::Berry(Element::Dragon),
            "berry_darkness" => Self::Berry(Element::Darkness),
            "berry_metal" => Self::Berry(Element::Metal),
            "patrol" => Self::Patrol,
            "duster" => Self::Duster,
            "choice" => Self::Choice,
            "energy_turbo" => Self::Machine(Machine::Turbo),
            "ambush" => Self::Machine(Machine::Ambush),
            "evolution" => Self::Machine(Machine::Evolution),
            "devolution" => Self::Machine(Machine::Devolution),
            "crisis" => Self::Machine(Machine::Crisis),
            "fluorite" => Self::Machine(Machine::Fluorite),
            "hourglass" => Self::Hourglass,
            "hope" => Self::Hope,
            "baton" => Self::Baton,
            "share" => Self::Share,
            "fan" => Self::Fan,
            _ => return None,
        })
    }
}

impl<R: SetupRandom> Duel<'_, R> {
    pub(super) fn equip(
        &mut self,
        seat: SeatId,
        card: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        if !self.has_tool_slot(target)
            || !self.field_cards(seat).any(|id| id == target)
            || !matches!(self.card_rule(card)?, CardRules::Tool(_))
        {
            return Err(DuelError::InvalidChoice);
        }
        self.move_cards(seat, ZoneKind::Hand, ZoneKind::Attached, &[card])?;
        let i = entity_index(target);
        if self.tools[i].is_none() {
            self.tools[i] = Some(card);
        } else {
            *self.extra_tools[i]
                .iter_mut()
                .find(|c| c.is_none())
                .ok_or(DuelError::InvalidChoice)? = Some(card);
        }
        if self.tool_protects_status(target)? {
            self.combat.conditions[entity_index(target)].flags = 0;
        }
        Ok(())
    }

    pub(super) fn equipped(&self, host: EntityId) -> impl Iterator<Item = EntityId> + '_ {
        let i = entity_index(host);
        self.tools[i]
            .into_iter()
            .chain(self.extra_tools[i].iter().copied().flatten())
    }
    pub(super) fn tool_limit(&self, host: EntityId) -> usize {
        if self
            .pokemon(host)
            .is_ok_and(|p| p.ability == abilities::Ability::MultiTool)
        {
            4
        } else {
            1
        }
    }
    pub(super) fn has_tool_slot(&self, host: EntityId) -> bool {
        self.equipped(host).count() < self.tool_limit(host)
    }
    pub(super) fn discard_single_tool(
        &mut self,
        seat: SeatId,
        host: EntityId,
        tool: EntityId,
    ) -> Result<(), DuelError> {
        if !self.equipped(host).any(|id| id == tool) {
            return Err(DuelError::InvalidChoice);
        }
        let remaining = self
            .equipped(host)
            .filter(|&id| id != tool)
            .collect::<Vec<_>>();
        let i = entity_index(host);
        self.tools[i] = remaining.first().copied();
        self.extra_tools[i] = std::array::from_fn(|i| remaining.get(i + 1).copied());
        self.move_cards(seat, ZoneKind::Attached, ZoneKind::Discard, &[tool])
    }
    pub(super) fn discard_tool(&mut self, seat: SeatId, host: EntityId) -> Result<(), DuelError> {
        let i = entity_index(host);
        let tools = self.equipped(host).collect::<Vec<_>>();
        self.tools[i] = None;
        self.extra_tools[i] = [None; 3];
        self.move_cards(seat, ZoneKind::Attached, ZoneKind::Discard, &tools)
    }
    fn working_tools(&self, host: EntityId) -> Result<Vec<(EntityId, Tool)>, DuelError> {
        if self.tools[entity_index(host)].is_none()
            || self.affecting_stadium(host) == Some(stadium::Stadium::Tower)
        {
            return Ok(vec![]);
        }
        self.equipped(host)
            .map(|id| match self.card_rule(id)? {
                CardRules::Tool(tool) => Ok((id, *tool)),
                _ => Err(DuelError::InvalidWorld),
            })
            .collect()
    }
    fn has_tool(&self, host: EntityId, kind: Tool) -> Result<bool, DuelError> {
        Ok(self.working_tools(host)?.iter().any(|&(_, t)| t == kind))
    }
    pub(super) fn field_stats(
        &self,
        visible: &[(EntityRef, OpaqueHandle)],
    ) -> Result<Vec<FieldStats>, DuelError> {
        let handle = |id| {
            visible
                .iter()
                .find(|(r, _)| r.entity == id)
                .map(|(_, h)| *h)
        };
        let mut result = Vec::new();
        for seat in SEATS {
            for id in self.field_cards(seat) {
                let Some(host) = handle(id) else { continue };
                result.push(FieldStats {
                    host,
                    tool: self.tools[entity_index(id)].and_then(handle),
                    extra_tools: self.extra_tools[entity_index(id)]
                        .map(|tool| tool.and_then(handle)),
                    max_hp: self.max_hp(id)?,
                    retreat: self.retreat_cost(seat, id)?,
                });
            }
        }
        Ok(result)
    }

    fn tool_behind(&self, seat: SeatId) -> bool {
        self.members(seat, ZoneKind::Prize).len()
            > self.members(opponent(seat), ZoneKind::Prize).len()
    }
    pub(super) fn blocks_enemy_mill(&self, seat: SeatId) -> Result<bool, DuelError> {
        if let Some(&id) = self.members(seat, ZoneKind::Active).first() {
            return self.has_tool(id, Tool::Patrol);
        }
        Ok(false)
    }

    fn trainer_owned(&self, id: EntityId, name: &str) -> Result<bool, DuelError> {
        Ok(self
            .pool
            .name(self.definition(id)?)
            .is_some_and(|s| s.starts_with(name)))
    }

    pub(super) fn tool_hp_bonus(&self, id: EntityId) -> Result<u16, DuelError> {
        let mut sum = 0;
        for (_, tool) in self.working_tools(id)? {
            sum += match tool {
                Tool::Hero => 100,
                Tool::Luxury if self.pokemon(id)?.prizes == 1 => 100,
                Tool::Ancient if self.is_ancient(id)? => 60,
                Tool::Charm if self.pokemon(id)?.stage == 0 => 50,
                Tool::Cynthia if self.trainer_owned(id, "竹兰的")? => 70,
                _ => 0,
            };
        }
        Ok(sum)
    }

    fn is_ancient(&self, id: EntityId) -> Result<bool, DuelError> {
        let card = self
            .pack
            .cards
            .get(self.definition(id)?.0 as usize)
            .ok_or(DuelError::InvalidWorld)?;
        Ok(crate::pool::has_subtype(self.pack, card, "ancient"))
    }

    pub(super) fn gravity_increase(&self) -> Result<u8, DuelError> {
        let mut n = 0;
        for seat in SEATS {
            for &id in self.members(seat, ZoneKind::Active) {
                n += self
                    .working_tools(id)?
                    .iter()
                    .filter(|(_, t)| *t == Tool::Gravity)
                    .count() as u8;
            }
        }
        Ok(n)
    }

    pub(super) fn tool_protects_status(&self, id: EntityId) -> Result<bool, DuelError> {
        Ok(self.has_tool(id, Tool::Ancient)? && self.is_ancient(id)?)
    }

    pub(super) fn tool_blocks_weakness(&self, id: EntityId) -> Result<bool, DuelError> {
        Ok(self.has_tool(id, Tool::Goggles)? && self.pokemon(id)?.stage == 0)
    }

    pub(super) fn tool_prizes(&self, id: EntityId, n: u8) -> Result<u8, DuelError> {
        let mut n = n;
        for (_, tool) in self.working_tools(id)? {
            n = match tool {
                Tool::Pearl if self.trainer_owned(id, "莉莉艾的")? => n.saturating_sub(1),
                Tool::Luxury if self.pokemon(id)?.prizes == 1 => n.saturating_add(1),
                _ => n,
            };
        }
        Ok(n)
    }

    pub(super) fn consume_defensive_tool(
        &mut self,
        source: EntityId,
        target: EntityId,
        damage: u16,
    ) -> Result<u16, DuelError> {
        if damage == 0 {
            return Ok(0);
        }
        let mut damage = damage;
        // Apply all damage reductions before testing a would-be Knock Out.
        // Tool attachment order must not consume a Survival Brace prematurely.
        let mut tools = self.working_tools(target)?;
        tools.sort_by_key(|(_, tool)| *tool == Tool::Survival);
        for (card, tool) in tools {
            let reduced = match tool {
                Tool::Berry(element) if self.matches_element(source, element)? => {
                    damage.saturating_sub(60)
                }
                Tool::Survival
                    if self.damage[entity_index(target)] == 0
                        && damage >= self.max_hp(target)? =>
                {
                    self.max_hp(target)?.saturating_sub(10)
                }
                _ => continue,
            };
            let owner = SEATS
                .into_iter()
                .find(|&s| self.field_cards(s).any(|x| x == target))
                .ok_or(DuelError::InvalidWorld)?;
            self.discard_single_tool(owner, target, card)?;
            damage = reduced;
        }
        Ok(damage)
    }

    pub(super) fn crystal_discount(&self, id: EntityId) -> Result<bool, DuelError> {
        Ok(self.has_tool(id, Tool::Crystal)? && self.pokemon(id)?.tera)
    }

    pub(super) fn tool_bonus(
        &self,
        actor: SeatId,
        source: EntityId,
        target: EntityId,
    ) -> Result<u16, DuelError> {
        let mut sum = 0;
        for (_, tool) in self.working_tools(source)? {
            sum += match tool {
                Tool::Choice
                    if self.pool.name(self.definition(target)?).is_some_and(|s| {
                        s.ends_with('V')
                            || s.ends_with("VMAX")
                            || s.ends_with("VSTAR")
                            || s.ends_with("V-UNION")
                    }) =>
                {
                    30
                }
                Tool::Belt if self.pokemon(target)?.prizes >= 2 => 50,
                Tool::Vitality => 10,
                Tool::Bravery
                    if self.pokemon(source)?.prizes == 1 && self.pokemon(target)?.prizes >= 2 =>
                {
                    30
                }
                Tool::Defiance if self.tool_behind(actor) => 30,
                Tool::Future if self.pokemon(source)?.future => 20,
                Tool::Hop if self.trainer_owned(source, "赫普的")? => 30,
                Tool::Mochi if self.combat.conditions[entity_index(source)].flags & POISON != 0 => {
                    40
                }
                _ => 0,
            };
        }
        Ok(sum)
    }

    pub(super) fn tool_reduction(&self, owner: SeatId, target: EntityId) -> Result<u16, DuelError> {
        let mut sum = 0;
        for (_, tool) in self.working_tools(target)? {
            sum += match tool {
                Tool::Rigid if self.pokemon(target)?.stage == 1 => 30,
                Tool::Stone if self.matches_element(target, Element::Fighting)? => 30,
                Tool::Vest if self.tool_behind(owner) => 40,
                _ => 0,
            };
        }
        Ok(sum)
    }

    pub(super) fn tool_retreat(&self, id: EntityId, cost: u8) -> Result<u8, DuelError> {
        let mut cost = cost;
        for (_, tool) in self.working_tools(id)? {
            cost = match tool {
                Tool::Balloon => cost.saturating_sub(2),
                Tool::Jumbo if self.pokemon(id)?.stage == 2 => 0,
                Tool::Future if self.pokemon(id)?.future => 0,
                Tool::Board
                    if self
                        .max_hp(id)?
                        .saturating_sub(self.damage[entity_index(id)])
                        <= 30 =>
                {
                    0
                }
                Tool::Board => cost.saturating_sub(1),
                _ => cost,
            };
        }
        Ok(cost)
    }

    pub(super) fn tool_discount(&self, actor: SeatId, source: EntityId) -> Result<u8, DuelError> {
        let mut sum = 0;
        for (_, tool) in self.working_tools(source)? {
            sum += match tool {
                Tool::Catcher if self.tool_behind(actor) => 1,
                Tool::Hop if self.trainer_owned(source, "赫普的")? => 1,
                _ => 0,
            };
        }
        Ok(sum)
    }

    pub(super) fn tool_retaliation(
        &mut self,
        actor: SeatId,
        source: EntityId,
        target: EntityId,
    ) -> Result<(), DuelError> {
        let defender = opponent(actor);
        for (card, tool) in self.working_tools(target)? {
            match Some(tool) {
                Some(Tool::Fan) if self.active(defender)? == target => {
                    self.combat.fan_source = Some(source);
                    self.combat.tool_used[entity_index(card)] = true;
                }
                Some(Tool::Bomb) if self.active(defender)? == target => {
                    self.hit(source, 120)?;
                    self.discard_single_tool(defender, target, card)?;
                }
                Some(Tool::Hypnosis)
                    if self.active(defender)? == target
                        && self.trainer_owned(target, "火箭队的")? =>
                {
                    self.inflict_status(source, crate::combat::SLEEP)?;
                }
                Some(Tool::Rocky) if self.active(defender)? == target => self.hit(source, 20)?,
                Some(Tool::Punch)
                    if self.damage[entity_index(target)] >= self.max_hp(target)? =>
                {
                    self.hit(source, 40)?
                }
                Some(Tool::Lucky) if self.active(defender)? == target => {
                    self.take_top(defender, 2, ZoneKind::Hand)?
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn tool_end_turn(&mut self, seat: SeatId) -> Result<(), DuelError> {
        self.discard_ignition(seat)?;
        for host in self.field_cards(seat).collect::<Vec<_>>() {
            for (card, tool) in self.working_tools(host)? {
                if matches!(tool, Tool::Machine(_)) {
                    self.discard_single_tool(seat, host, card)?;
                }
            }
        }
        let active = self.active(seat)?;
        for (_, tool) in self.working_tools(active)? {
            if tool == Tool::Leftovers {
                self.restore_hp(active, 20)?;
            }
        }
        Ok(())
    }
}
