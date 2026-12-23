use tcg_core::concealed::ConcealedRecord;
use tcg_ir::vm::Immediate;

use crate::{
    deployment::{DeploymentAcceleration, DeploymentKind},
    hidden::{
        HiddenPermanentChoice, HiddenPermanentOption, HiddenSite, HiddenUnitChoice,
        HiddenUnitOption, HiddenUnitWindow, HideChoice, HideContext, HideOption, HideWindow,
        RevealedPermanent, RevealedUnit, placement_window,
    },
    legend_resources::{LegendResourceAction, SpendingScope},
};

use super::*;

pub(super) const DRAW_FROM_ORIGIN: &str = "draw_if_cast_from";
pub(super) const HIDDEN_CAPACITY_BONUS: &str = "hidden_capacity_bonus";
const HIDE_AT_BATTLEFIELD: &str = "hide_at_battlefield";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn waive_placement_cost(
        &mut self,
        player: SeatId,
        zone_kind: u32,
    ) -> Result<VmOutcome> {
        if self.rules.symbols.zone_concealed != Some(zone_kind) {
            return Err(VmError::HostFailure("unsupported placement zone".into()).into());
        }
        self.facts.free_hiding[usize::from(player.index())] = true;
        Ok(applied(1, None))
    }

    fn hidden_sites(&self) -> [HiddenSite; 3] {
        let mut sites = self.fields.map(HiddenSite::from);
        for site in &mut sites {
            site.waive_cost = site
                .control
                .controller
                .is_some_and(|player| self.facts.free_hiding[usize::from(player.index())]);
        }
        let Some(stat) = self.rules.hidden_capacity_bonus else {
            return sites;
        };
        let board = self.view();
        for (site, origin) in sites.iter_mut().zip(self.battlefield_sources()) {
            let mut bonus = board.derived_stat(origin.card, stat).unwrap_or_default();
            if let Some(controller) = site.control.controller {
                for gear in board.zone_members(site.control.site).unwrap_or_default() {
                    if board.controller(gear) == Some(controller) {
                        bonus = bonus
                            .saturating_add(board.derived_stat(gear, stat).unwrap_or_default());
                    }
                }
            }
            site.capacity =
                u16::try_from((i32::from(site.capacity) + bonus).max(0)).unwrap_or(u16::MAX);
        }
        sites
    }

    fn hidden_reveal_sites(&self, actor: SeatId) -> [HiddenSite; 3] {
        let mut sites = self.fields.map(HiddenSite::from);
        let view = self.view();
        for site in sites.iter_mut().take(self.field_count()) {
            site.can_reveal =
                !view.restricts_local_unit_site_action(actor, site.control.site, "reveal_hidden");
        }
        sites
    }

    pub(super) fn hide_resource_activations(
        &self,
        actor: SeatId,
        energy: bool,
    ) -> Result<Vec<LegendResourceAction>> {
        if !matches!(self.turn.priority().window(), Window::Main(seat) if seat == actor) {
            return Ok(Vec::new());
        }
        let board = DeploymentBoard {
            board: &self.board,
            fields: self.battlefield_control(),
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let legends = self.rules.deployment.legend_resources();
        let actions = legends.options(self.world(), self.turn.priority(), actor, &board, None)?;
        let mut actions =
            legends.expand_amounts(self.world(), &self.resources, actor, false, actions, false);
        actions.retain(|&action| {
            action.scope == SpendingScope::Board
                && legends.useful(self.world(), action, energy, !energy)
        });
        Ok(actions)
    }

    pub(super) fn discover_hide_placements(
        &mut self,
        actor: SeatId,
        energy: bool,
    ) -> Result<Vec<HideOption>> {
        if energy
            && (self.facts.free_hiding[usize::from(actor.index())]
                || (self.board.rule_flags(self.world(), &self.facts)
                    & crate::board_view::RULE_RESOURCE_RULES)
                    == 0)
        {
            return Ok(Vec::new());
        }
        if !placement_window(self.turn.priority(), actor)
            || !self
                .battlefield_control()
                .iter()
                .any(|field| field.controller == Some(actor))
            || !self.hidden.has_hideable_card(self.world(), actor)
            || (energy && !self.view().permits_energy_hide(actor))
        {
            return Ok(Vec::new());
        }
        let sites = self.hidden_sites();
        let sites = &sites[..self.field_count()];
        let needs_legend_funding = sites.iter().any(|site| {
            site.control.controller == Some(actor)
                && !site.waive_cost
                && !self.rules.runes.can_afford_box(
                    self.world(),
                    &self.resources,
                    actor,
                    &crate::resources::BoxCost {
                        energy: u32::from(energy),
                        power: if energy {
                            crate::resources::PowerRequirement::None
                        } else {
                            crate::resources::PowerRequirement::OneOf {
                                amount: 1,
                                domains: crate::resources::DomainList::ALL,
                            }
                        },
                    },
                )
        });
        let mut preview = if needs_legend_funding {
            let legends = self.rules.deployment.legend_resources();
            let actions = self.hide_resource_activations(actor, energy)?;
            let mut preview =
                legends.preview_credits(self.world(), &self.resources, actor, &actions)?;
            if let Some(pools) = &mut preview
                && actions.iter().any(|a| {
                    matches!(
                        a.value(),
                        crate::legend_resources::ActivationCredit::Exchange(1)
                    )
                })
            {
                // The placement requires one flexible resource. A quoted one-unit
                // conversion witnesses affordability, but still needs election.
                let wild = if energy {
                    self.rules.runes.energy()
                } else {
                    self.rules.runes.wild()
                };
                if pools.amount(actor, wild) == Some(0) {
                    pools.set(actor, wild, 1)?;
                }
            }
            preview
        } else {
            None
        };
        Ok(self.hidden.priced_options(
            &HideContext {
                world: &mut self.entry.world,
                pools: preview.as_mut().unwrap_or(&mut self.resources),
                runes: &self.rules.runes,
            },
            &HideWindow {
                priority: self.turn.priority(),
                turn: self.turn.turn(),
                sites,
            },
            actor,
            energy,
        ))
    }

    pub(super) fn can_hide(&mut self, choice: HideChoice, energy: bool) -> bool {
        let sites = self.hidden_sites();
        let sites = &sites[..self.field_count()];
        (!energy || self.view().permits_energy_hide(choice.actor))
            && self.hidden.can_pay_price(
                &HideContext {
                    world: &mut self.entry.world,
                    pools: &mut self.resources,
                    runes: &self.rules.runes,
                },
                &HideWindow {
                    priority: self.turn.priority(),
                    turn: self.turn.turn(),
                    sites,
                },
                choice,
                energy,
            )
    }

    #[cfg(test)]
    pub(super) fn hide(&mut self, choice: HideChoice) -> Result<HideReceipt> {
        self.hide_priced(choice, false)
    }

    pub(super) fn hide_priced(&mut self, choice: HideChoice, energy: bool) -> Result<HideReceipt> {
        if energy && !self.view().permits_energy_hide(choice.actor) {
            return Err(BallotError::InvalidOption.into());
        }
        let sites = self.hidden_sites();
        let sites = &sites[..self.field_count()];
        let opponent = self
            .entry
            .observers
            .get(usize::from(choice.actor.index() ^ 1));
        let receipt = self.hidden.commit_priced(
            &mut HideContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
            },
            &HideWindow {
                priority: self.turn.priority(),
                turn: self.turn.turn(),
                sites,
            },
            choice,
            opponent,
            energy,
        )?;
        self.rebuild_observers(None)?;
        if let Some(kind) = self.event_kind(HIDE_AT_BATTLEFIELD)
            && let Some(site) = self
                .battlefield_sources()
                .find(|site| site.site == choice.site)
        {
            // The printed battlefield is the public subject. The covered card
            // stays in its owner's private view.
            self.capture_event(
                &self.caused_board_event(kind, choice.actor, Some(site.card), Some(choice.source)),
                |_, _| 0,
            )?;
        }
        Ok(receipt)
    }

    pub(super) fn draw_if_cast_from(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid cast origin draw".into());
        let [Immediate::Zone(expected), Immediate::Int(count)] = arguments else {
            return Err(invalid());
        };
        let count = u32::try_from(*count).map_err(|_| invalid())?;
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(invalid());
        };
        if spell.paid.source != origin.source || spell.paid.actor != origin.actor {
            return Err(invalid());
        }
        let zone = match spell.origin() {
            crate::spells::SpellOrigin::Hand | crate::spells::SpellOrigin::InstructedHand => {
                self.zones().owned(origin.actor, SeatZone::Hand)
            }
            crate::spells::SpellOrigin::InstructedBanish | crate::spells::SpellOrigin::Banish => {
                self.zones().owned(origin.actor, SeatZone::Banish)
            }
            crate::spells::SpellOrigin::Trash | crate::spells::SpellOrigin::InstructedTrash => {
                self.zones().owned(origin.actor, SeatZone::Trash)
            }
            crate::spells::SpellOrigin::Concealed { private_zone, .. } => Some(private_zone),
        };
        if zone.and_then(|zone| self.view().zone_kind(zone)) == Some(*expected) {
            self.take_cards(origin.actor, DeckAction::Draw, count)
                .map_err(|error| VmError::HostFailure(error.to_string()))?;
        }
        Ok(HostStep::Complete(()))
    }

    pub(super) fn concealed_records(&self, actor: SeatId) -> Vec<ConcealedRecord> {
        if !self.hidden.has_placements(actor) {
            return Vec::new();
        }
        let sites = self.hidden_reveal_sites(actor);
        self.hidden
            .ready_to_reveal(
                &self.entry.world,
                &HideWindow {
                    priority: self.turn.priority(),
                    turn: self.turn.turn(),
                    sites: &sites[..self.field_count()],
                },
                actor,
            )
            .collect()
    }

    fn reveal_price(
        &self,
        choice: HiddenPermanentChoice,
        kind: DeploymentKind,
    ) -> Option<(u32, u32, tcg_core::play::CostBundle)> {
        use crate::legend_resources::{SpendContext, SpendPurpose};
        use crate::resources::{BoxCost, PowerRequirement};
        if !self.facts.permits_permanent(choice.actor, kind) {
            return None;
        }
        let tax = self
            .view()
            .showdown_cost_increase(choice.actor, choice.source)
            .ok()?;
        // CR 811.1.b waives the base cost only. A non-token unit still
        // incurs price increases, including those granted by a prior Hold.
        let unit_tax = kind == DeploymentKind::Unit
            && self.facts.unit_cost_increase[usize::from(choice.actor.index())] != 0;
        if !unit_tax
            && tax == 0
            && (kind == DeploymentKind::Unit || self.facts.selected_gear_discounts.is_empty())
        {
            return Some((0, 0, Default::default()));
        }
        let purpose = match kind {
            DeploymentKind::Unit => SpendPurpose::UnitPlay,
            DeploymentKind::Gear => SpendPurpose::GearPlay,
        };
        let mut price = BoxCost {
            energy: 0,
            power: PowerRequirement::None,
        };
        self.view()
            .adjust_permanent_cost(
                choice.actor,
                choice.source,
                kind == DeploymentKind::Unit,
                &mut price,
            )
            .ok()?;
        if kind == DeploymentKind::Unit {
            self.facts.discount_unit(choice.actor, &mut price);
        }
        let bundle = self.rules.deployment.legend_resources().quote_box_for(
            &self.rules.runes,
            self.world(),
            &self.resources,
            choice.actor,
            &price,
            SpendContext::from_priority(purpose, self.turn.priority()),
            Some(choice.source),
        )?;
        Some((price.energy, price.power.total(), bundle))
    }

    fn price_reveals(&self, options: &mut Vec<HiddenPermanentOption>, kind: DeploymentKind) {
        options.retain_mut(|option| {
            let Some((energy, power, _)) = self.reveal_price(option.choice, kind) else {
                return false;
            };
            option.energy = energy;
            option.power = power;
            true
        });
    }

    pub(super) fn discover_revealed_units(&self, actor: SeatId) -> Vec<HiddenUnitOption> {
        if !self.hidden.has_placements(actor) {
            return Vec::new();
        }
        let sites = self.hidden_reveal_sites(actor);
        let allowed = |world: &WorldState, choice: HiddenUnitChoice| {
            has_capacity(world, choice)
                && !self
                    .view()
                    .restricts_site_action(actor, choice.destination, "play_unit")
        };
        let mut options = self.hidden.permanent_options(
            &self.entry.world,
            self.turn.priority(),
            &unit_window(self.turn.turn(), &sites[..self.field_count()], &allowed),
            actor,
            DeploymentKind::Unit,
            self.facts.next_unit_any_site[usize::from(actor.index())],
        );
        self.price_reveals(&mut options, DeploymentKind::Unit);
        for index in 0..options.len() {
            let choice = options[index].choice;
            for (acceleration, price, _) in self.grant_acceleration_costs(actor, choice.source) {
                options.push(HiddenUnitOption {
                    choice,
                    acceleration,
                    energy: price.energy,
                    power: price.power.total(),
                });
            }
        }
        options
    }

    pub(super) fn discover_revealed_gear(&self, actor: SeatId) -> Vec<HiddenPermanentOption> {
        if !self.hidden.has_placements(actor) {
            return Vec::new();
        }
        let sites = self.hidden_reveal_sites(actor);
        let mut options = self.hidden.permanent_options(
            &self.entry.world,
            self.turn.priority(),
            &unit_window(
                self.turn.turn(),
                &sites[..self.field_count()],
                &has_capacity,
            ),
            actor,
            DeploymentKind::Gear,
            false,
        );
        self.price_reveals(&mut options, DeploymentKind::Gear);
        options
    }

    pub(super) fn reveal_unit(&mut self, option: HiddenUnitOption) -> Result<RevealedUnit> {
        self.reveal_permanent(option.choice, DeploymentKind::Unit, option.acceleration)
    }

    pub(super) fn reveal_gear(
        &mut self,
        choice: HiddenPermanentChoice,
    ) -> Result<RevealedPermanent> {
        self.reveal_permanent(
            choice,
            DeploymentKind::Gear,
            DeploymentAcceleration::Declined,
        )
    }

    fn reveal_permanent(
        &mut self,
        choice: HiddenPermanentChoice,
        kind: DeploymentKind,
        acceleration: DeploymentAcceleration,
    ) -> Result<RevealedPermanent> {
        use crate::hidden::RevealRoute;
        self.require_no_pending_triggers()?;
        let sites = self.hidden_reveal_sites(choice.actor);
        let ordinal = self.next_ordinal(choice.actor)?;
        let restricted = kind == DeploymentKind::Unit
            && self
                .view()
                .restricts_site_action(choice.actor, choice.destination, "play_unit");
        let allowed = |world: &WorldState, choice| !restricted && has_capacity(world, choice);
        let window = unit_window(self.turn.turn(), &sites[..self.field_count()], &allowed);
        let route = if acceleration.elected() {
            let (_, _, bundle) = self
                .grant_acceleration_costs(choice.actor, choice.source)
                .into_iter()
                .find(|(option, _, _)| *option == acceleration)
                .ok_or(DeploymentError::UnavailableAccelerate)?;
            RevealRoute::Paid {
                kind,
                runes: &self.rules.runes,
                costs: bundle,
                accelerated: true,
            }
        } else {
            let (energy, power, costs) = self
                .reveal_price(choice, kind)
                .ok_or(DeploymentError::InvalidSource)?;
            if energy == 0 && power == 0 {
                RevealRoute::Ordinary(kind)
            } else {
                RevealRoute::Paid {
                    kind,
                    runes: &self.rules.runes,
                    costs,
                    accelerated: false,
                }
            }
        };
        let revealed = self.hidden.announce_permanent(
            &mut self.entry.world,
            &mut self.resources,
            self.turn.priority_mut(),
            &window,
            choice,
            (
                route,
                self.facts.next_unit_any_site[usize::from(choice.actor.index())],
            ),
        )?;
        self.record_announced(choice.actor, revealed.chain, ordinal)?;
        self.invalidate_priority_ballot();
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
            || !zones.is_concealed(self.world(), announced.placement.origin)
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

    pub(super) fn trash_displaced_hidden(
        &mut self,
        site: ZoneId,
        controller: Option<SeatId>,
    ) -> Result<()> {
        let Some(zone) = self.zones().concealed_at(self.world(), site) else {
            return Ok(());
        };
        let displaced: Vec<_> = self
            .world()
            .members(zone)
            .into_iter()
            .flatten()
            .filter_map(|&id| self.world().bind_entity(id))
            .filter(|&card| self.controller(card) != controller)
            .collect();
        if displaced.is_empty() {
            return Ok(());
        }
        let trash = self
            .rules
            .symbols
            .zone_trash
            .ok_or(MatchError::MissingSymbol("trash"))?;
        self.return_to_owners(self.turn.active(), &displaced, trash)?;
        for card in displaced {
            self.entry.world.set_orientation(card.entity, READY)?;
        }
        self.hidden.prune_moved(&self.entry.world);
        Ok(())
    }
}

fn unit_window<'a>(
    turn: u32,
    sites: &'a [HiddenSite],
    allows_unit: &'a dyn Fn(&WorldState, HiddenUnitChoice) -> bool,
) -> HiddenUnitWindow<'a> {
    HiddenUnitWindow {
        turn,
        sites,
        allows_unit,
    }
}

fn has_capacity(world: &WorldState, choice: HiddenUnitChoice) -> bool {
    world
        .members(choice.destination)
        .is_some_and(|members| members.len() < usize::from(u16::MAX))
}
