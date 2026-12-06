use crate::hidden::{
    HiddenSite, HiddenUnitChoice, HiddenUnitOption, HiddenUnitWindow, HideChoice, HideContext,
    HideOption, HideWindow, RevealedUnit,
};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn discover_hide_placements(&mut self, actor: SeatId) -> Vec<HideOption> {
        let sites = self.fields.map(HiddenSite::from);
        self.hidden.options(
            &HideContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
            },
            &HideWindow {
                priority: self.turn.priority(),
                turn: self.turn.turn(),
                sites: &sites,
            },
            actor,
        )
    }

    pub(super) fn hide(&mut self, choice: HideChoice) -> Result<HideReceipt> {
        let sites = self.fields.map(HiddenSite::from);
        let opponent = self
            .entry
            .observers
            .get(usize::from(choice.actor.index() ^ 1));
        let receipt = self.hidden.commit(
            &mut HideContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
            },
            &HideWindow {
                priority: self.turn.priority(),
                turn: self.turn.turn(),
                sites: &sites,
            },
            choice,
            opponent,
        )?;
        self.rebuild_observers(None)?;
        Ok(receipt)
    }

    pub(super) fn discover_revealed_units(&self, actor: SeatId) -> Vec<HiddenUnitOption> {
        let sites = self.fields.map(HiddenSite::from);
        self.hidden.unit_options(
            &self.entry.world,
            self.turn.priority(),
            &unit_window(self.turn.turn(), &sites),
            actor,
        )
    }

    pub(super) fn reveal_unit(&mut self, choice: HiddenUnitChoice) -> Result<RevealedUnit> {
        self.require_no_pending_triggers()?;
        let sites = self.fields.map(HiddenSite::from);
        let ordinal = self.next_ordinal(choice.actor)?;
        let window = unit_window(self.turn.turn(), &sites);
        let unit = self.hidden.announce_unit(
            &mut self.entry.world,
            &mut self.resources,
            self.turn.priority_mut(),
            &window,
            choice,
        )?;
        self.record_announced(choice.actor, unit.chain, ordinal)?;
        self.rebuild_observers(None)?;
        Ok(unit)
    }
}

fn unit_window(turn: u32, sites: &[HiddenSite; 2]) -> HiddenUnitWindow<'_> {
    HiddenUnitWindow {
        turn,
        sites,
        allows_unit: &|world, choice| {
            world
                .members(choice.destination)
                .is_some_and(|members| members.len() < usize::from(u16::MAX))
        },
    }
}
