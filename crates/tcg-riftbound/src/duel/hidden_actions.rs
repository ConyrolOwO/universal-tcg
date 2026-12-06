use tcg_core::concealed::ConcealedRecord;

use crate::{
    deployment::DeploymentKind,
    hidden::{
        HiddenPermanentChoice, HiddenPermanentOption, HiddenSite, HiddenUnitChoice,
        HiddenUnitOption, HiddenUnitWindow, HideChoice, HideContext, HideOption, HideWindow,
        RevealedPermanent, RevealedUnit,
    },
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

    pub(super) fn concealed_records(&self, actor: SeatId) -> Vec<ConcealedRecord> {
        let sites = self.fields.map(HiddenSite::from);
        self.hidden
            .ready_to_reveal(
                &self.entry.world,
                &HideWindow {
                    priority: self.turn.priority(),
                    turn: self.turn.turn(),
                    sites: &sites,
                },
                actor,
            )
            .collect()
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

    pub(super) fn discover_revealed_gear(&self, actor: SeatId) -> Vec<HiddenPermanentOption> {
        let sites = self.fields.map(HiddenSite::from);
        self.hidden.permanent_options(
            &self.entry.world,
            self.turn.priority(),
            &unit_window(self.turn.turn(), &sites),
            actor,
            DeploymentKind::Gear,
        )
    }

    pub(super) fn reveal_unit(&mut self, choice: HiddenUnitChoice) -> Result<RevealedUnit> {
        self.reveal_permanent(choice, DeploymentKind::Unit)
    }

    pub(super) fn reveal_gear(
        &mut self,
        choice: HiddenPermanentChoice,
    ) -> Result<RevealedPermanent> {
        self.reveal_permanent(choice, DeploymentKind::Gear)
    }

    fn reveal_permanent(
        &mut self,
        choice: HiddenPermanentChoice,
        kind: DeploymentKind,
    ) -> Result<RevealedPermanent> {
        self.require_no_pending_triggers()?;
        let sites = self.fields.map(HiddenSite::from);
        let ordinal = self.next_ordinal(choice.actor)?;
        let window = unit_window(self.turn.turn(), &sites);
        let revealed = self.hidden.announce_permanent(
            &mut self.entry.world,
            &mut self.resources,
            self.turn.priority_mut(),
            &window,
            choice,
            kind,
        )?;
        self.record_announced(choice.actor, revealed.chain, ordinal)?;
        self.rebuild_observers(None)?;
        Ok(revealed)
    }

    pub(super) fn recall_entered_hidden_gear(
        &mut self,
        announced: &AnnouncedDeployment,
        entered: EnteredDeployment,
    ) -> Result<()> {
        let zones = self.zones();
        if entered.kind != DeploymentKind::Gear
            || !zones.concealed.contains(&announced.placement.origin)
        {
            return Ok(());
        }
        let base = zones
            .owned(entered.actor, SeatZone::Base)
            .ok_or(DeploymentError::InvalidDestination)?;
        let slot = self
            .entry
            .world
            .members(base)
            .ok_or(WorldError::NoZone(base))?
            .len() as u16;
        self.entry.world.move_entity(
            entered.object.entity,
            Location { zone: base, slot },
            IncarnationChange::Preserve,
        )?;
        self.observe_showdown_move(entered.destination, base)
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
