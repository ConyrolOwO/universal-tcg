use tcg_ir::vm::Immediate;

use super::*;

pub(super) const OPERATION: &str = "grant_next_card_discount";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn grant_next_card_discount(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [Immediate::Int(energy), Immediate::Int(power)] = arguments else {
            return Err(VmError::Malformed("next card discount arguments"));
        };
        let pricing = || VmError::Malformed("invalid next card discount");
        let energy = u32::try_from(*energy).map_err(|_| pricing())?;
        let power = u32::try_from(*power).map_err(|_| pricing())?;
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        let captured = prepared.capture.origin;
        if (captured.actor, captured.source) != (origin.actor, origin.source) {
            return Err(VmError::InvalidChoice);
        }
        self.facts
            .grant_next_card_discount(origin.actor, energy, power);
        Ok(HostStep::Complete(()))
    }

    pub(super) fn consume_next_card_discount(&mut self, actor: SeatId) {
        self.facts.consume_next_card_discount(actor);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u8)]
pub enum PublicCostRoute {
    Unit = 0,
    Gear = 1,
    TargetedSpell = 2,
    CombatSpell = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PublicCostModifier {
    pub source: tcg_core::observation::OpaqueHandle,
    pub destination: ZoneId,
    pub route: PublicCostRoute,
    pub resource: u32,
    pub amount: u32,
    pub floor: u32,
    pub once_per_turn: bool,
    pub consumed: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PublicPlayDiscounts {
    pub next_energy: u32,
    pub next_power: u32,
    pub modifiers: Vec<PublicCostModifier>,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Seat-visible reductions before applying the remaining price and floors.
    /// The V136 predicates for these layers depend on route, public sources,
    /// actor, site and turn history. Bind the route to the player's public legend
    /// so hidden cards and their existence never participate in this query.
    pub fn public_play_discounts(
        &self,
        viewer: SeatId,
        actor: SeatId,
    ) -> Result<PublicPlayDiscounts> {
        let view = self.observe(viewer).ok_or(BallotError::WrongSeat)?;
        let legend = self
            .zones()
            .owned(actor, SeatZone::Legend)
            .ok_or(BallotError::WrongSeat)?;
        let (next_energy, next_power) = self.facts.next_card_discount(actor);
        let mut out = PublicPlayDiscounts {
            next_energy,
            next_power,
            modifiers: Vec::new(),
        };
        let Some(probe) = view
            .cards_in(legend)
            .and_then(|cards| cards.first())
            .and_then(|c| self.visible_choice_entity(viewer, c.handle))
        else {
            return Ok(out);
        };
        let spell_type = self
            .rules
            .symbols
            .card_type_spell
            .ok_or(MatchError::MissingSymbol("spell"))?;
        let active = self.turn.active();
        let base = self
            .zones()
            .owned(actor, SeatZone::Base)
            .ok_or(BallotError::WrongSeat)?;
        let deployments = &self.rules.deployment;
        for (route, kind) in [
            (
                PublicCostRoute::Unit,
                deployments.play_card_type(DeploymentKind::Unit),
            ),
            (
                PublicCostRoute::Gear,
                deployments.play_card_type(DeploymentKind::Gear),
            ),
            (PublicCostRoute::TargetedSpell, spell_type),
        ] {
            let board = self.view().with_play_card_type(probe, kind);
            for destination in self
                .battlefield_control()
                .iter()
                .map(|f| f.site)
                .chain([base])
            {
                if destination == base && route == PublicCostRoute::TargetedSpell {
                    continue;
                }
                deployments.local_play_costs().visit(
                    &board,
                    PlayCostDestination {
                        actor,
                        active,
                        object: probe,
                        destination,
                    },
                    |source, resource, discount, once_per_turn| {
                        if let Some(handle) = view.public_handle(source) {
                            out.modifiers.push(PublicCostModifier {
                                source: handle,
                                destination,
                                route,
                                resource,
                                amount: discount.amount,
                                floor: discount.floor,
                                once_per_turn,
                                consumed: once_per_turn
                                    && self.turn.history().has_played_permanent_at(actor, source),
                            });
                        }
                    },
                )?;
            }
        }
        if let Some(contest) = self.turn.priority().showdown() {
            let board = self.view().with_play_card_type(probe, spell_type);
            for card in view.cards_in(contest.battlefield).into_iter().flatten() {
                let Some(source) = self.visible_choice_entity(viewer, card.handle) else {
                    continue;
                };
                for spec in board.combat_cost_rules(source) {
                    for modifier in spec.modifiers_for_actor(&board, source, probe, actor)? {
                        if let tcg_ir::vm::VmModifier::PlayCostDiscount {
                            resource, discount, ..
                        } = modifier
                        {
                            out.modifiers.push(PublicCostModifier {
                                source: card.handle,
                                destination: contest.battlefield,
                                route: PublicCostRoute::CombatSpell,
                                resource,
                                amount: discount.amount,
                                floor: discount.floor,
                                once_per_turn: false,
                                consumed: false,
                            });
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn gear_discount_masks(&self, actor: SeatId) -> Result<std::ops::Range<u16>> {
        // The low four Gear flags encode timing and the independent energy waiver.
        let count = self.view().gear_discount_sources(actor).len();
        if count > 12 {
            return Err(BallotError::TooManyChoices.into());
        }
        Ok(1..(1 << count))
    }

    pub(super) fn select_gear_discounts(&mut self, actor: SeatId, mask: u16) -> Result<()> {
        let available = self.view().gear_discount_sources(actor);
        if available.len() > 12 || mask == 0 || usize::from(mask) >= 1 << available.len() {
            return Err(BallotError::StaleRequest.into());
        }
        self.facts.selected_gear_discounts = available
            .into_iter()
            .enumerate()
            .filter_map(|(i, source)| (mask & (1 << i) != 0).then_some(source))
            .collect();
        Ok(())
    }

    // Keep each source optional. Only successful finalization consumes selected sources.
    pub(super) fn append_discounted_gear(
        &mut self,
        actor: SeatId,
        ballot: &mut PriorityBallot,
    ) -> Result<()> {
        if (self.board.rule_flags(self.world(), &self.facts)
            & crate::board_view::RULE_OPTIONAL_PLAY_COSTS)
            == 0
        {
            return Ok(());
        }
        for mask in self.gear_discount_masks(actor)? {
            self.select_gear_discounts(actor, mask)?;
            let board = DeploymentBoard {
                board: &self.board,
                fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
                services: BoardServices {
                    history: self.turn.history(),
                    resources: None,
                    facts: &self.facts,
                },
            };
            let gear = self.rules.deployment.options(
                &DeploymentContext {
                    world: &mut self.entry.world,
                    pools: &mut self.resources,
                    runes: &self.rules.runes,
                    board: &board,
                },
                self.turn.priority(),
                actor,
            );
            let reveals = self.discover_revealed_gear(actor);
            self.facts.selected_gear_discounts.clear();
            for option in gear {
                if option.kind == DeploymentKind::Gear {
                    ballot.push(PriorityAction::DiscountedGear(option, mask))?;
                }
            }
            for option in reveals {
                ballot.push(PriorityAction::DiscountedReveal(option, mask))?;
            }
        }
        Ok(())
    }
}
