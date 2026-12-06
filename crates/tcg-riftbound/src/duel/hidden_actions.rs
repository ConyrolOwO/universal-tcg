use crate::hidden::{HiddenSite, HideChoice, HideContext, HideOption, HideWindow};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn discover_hide_placements(&mut self, actor: SeatId) -> Vec<HideOption> {
        let sites = self.fields.map(HiddenSite::from);
        self.hidden.options(
            &HideContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.runes,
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
                runes: &self.runes,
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
}
