//! Match-owned costs for permanent plays.

use crate::{
    battlefield_effects::DeathReceipt,
    deployment::{
        DeploymentAcceleration, DeploymentObjectBallot, DeploymentObjectResponse,
        PendingDeploymentDestroy, PreparedDeploymentObject,
    },
};

use super::{board_resolution::PaidCardDestroy, *};

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Hidden reveals and tokens bypass the printed cost of a normal unit play.
    pub(super) fn grant_acceleration_costs(
        &self,
        actor: SeatId,
        source: EntityRef,
    ) -> Vec<(
        DeploymentAcceleration,
        crate::resources::BoxCost,
        tcg_core::play::CostBundle,
    )> {
        use crate::legend_resources::{SpendContext, SpendPurpose};
        let Some(definition) = self.card_definition(source) else {
            return Vec::new();
        };
        let view = self.view();
        if !pack_symbol(self.pack, "keyword", "Accelerate")
            .is_some_and(|id| view.grants_play_keyword(actor, source, id))
        {
            return Vec::new();
        }
        let scope = SpendContext::from_priority(SpendPurpose::UnitPlay, self.turn.priority());
        let Ok(tax) = view.showdown_cost_increase(actor, source) else {
            return Vec::new();
        };
        self.rules.deployment.granted_acceleration_costs(
            definition,
            view.optional_cost_rebates(actor),
            |price| {
                if tax != 0 {
                    price.power.adjust_rainbow(tax, 0);
                }
                self.facts.discount_unit(actor, price);
                self.rules.deployment.legend_resources().quote_box_for(
                    &self.rules.runes,
                    self.world(),
                    &self.resources,
                    actor,
                    price,
                    scope,
                    Some(source),
                )
            },
        )
    }

    pub(super) fn deployment_object(&self) -> Option<&DeploymentObjectBallot> {
        match &self.projected_choice {
            ProjectedChoice::DeploymentObject(ballot)
                if ballot.window() == self.turn.priority().window()
                    && (self.pending_triggers.is_empty()
                        || matches!(ballot.window(), Window::CleaningUp(_))) =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn offer_deployment_object(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<Option<NonZeroU32>> {
        let request = self.next_priority_request()?;
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let Some(ballot) = self.rules.deployment.selected_object_payment(
            &DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            choice,
            request,
            acceleration,
        )?
        else {
            return Ok(None);
        };
        self.rebuild_observers(Some(ballot.projection()))?;
        self.projected_choice = ProjectedChoice::DeploymentObject(ballot);
        self.priority_sequence = request.get();
        Ok(Some(request))
    }

    pub fn submit_deployment_object(
        &mut self,
        actor: SeatId,
        answer: DeploymentObjectResponse,
    ) -> Result<PrioritySubmission> {
        self.submit_deployment_objects(actor, answer.request, &[answer.option])
    }

    pub(super) fn submit_deployment_objects(
        &mut self,
        actor: SeatId,
        request: NonZeroU32,
        options: &[u16],
    ) -> Result<PrioritySubmission> {
        if !matches!(self.turn.priority().window(), Window::CleaningUp(_)) {
            self.require_no_pending_triggers()?;
        }
        let ProjectedChoice::DeploymentObject(ballot) = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        self.next_priority_request()?;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let mut context = DeploymentContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            runes: &self.rules.runes,
            board: &board,
        };
        let Some(prepared) = self
            .rules
            .deployment
            .select_payment_group(&context, priority, ballot, cache, request, options)?
        else {
            let previous = priority.window();
            let id = self.rules.deployment.announce_skipped_deployment_object(
                &mut context,
                priority,
                ballot,
            )?;
            self.continue_after_deployment(previous, id);
            self.record_announced(actor, id, ordinal)?;
            self.invalidate_priority_ballot();
            return Ok(PrioritySubmission::Deployment(id));
        };
        if !prepared.destroys() {
            let mut next = self.clone();
            let id = next.pay_deployment_cost(prepared, ordinal)?;
            *self = next;
            return Ok(PrioritySubmission::Deployment(id));
        }
        let pools_before = context.pools.clone();
        let paid =
            self.rules
                .deployment
                .commit_deployment_object(&mut context, priority, prepared)?;
        self.begin_card_cost_death(PaidCardDestroy::Deployment(Box::new(paid)), pools_before)
    }

    fn pay_deployment_cost(
        &mut self,
        prepared: PreparedDeploymentObject,
        ordinal: NonZeroU16,
    ) -> Result<ChainId> {
        let choice = prepared.choice();
        let target = prepared.target();
        let destination = prepared.move_destination();
        let exhaust = prepared.exhausts();
        let donors = prepared.donors();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let paid = self.rules.deployment.commit_deployment_object(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            prepared,
        )?;
        let returned = match destination {
            None => {
                if exhaust {
                    self.set_orientations(
                        choice.actor,
                        &[target],
                        tcg_ir::vm::Orientation::Exhausted,
                    )?;
                }
                if let Some(donors) = donors {
                    for donor in donors {
                        self.spend_unit_buff(donor)?;
                    }
                }
                None
            }
            Some(destination)
                if self.zones().owned(choice.actor, SeatZone::Trash) == Some(destination) =>
            {
                self.discard_hand_cards(choice.actor, &[target], destination)?;
                None
            }
            Some(_) => {
                let zone_kind = pack_symbol(self.pack, "zone", "hand")
                    .ok_or(MatchError::MissingSymbol("hand"))?;
                Some(self.apply_board_intent(
                    Origin {
                        source: choice.source,
                        actor: choice.actor,
                        chain_item: None,
                    },
                    &VmIntent::ReturnToOwner {
                        cards: vec![target],
                        zone_kind,
                    },
                )?)
            }
        };
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let previous = priority.window();
        let id = self.rules.deployment.complete_deployment_move(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            &paid,
            returned,
        )?;
        self.continue_after_deployment(previous, id);
        self.record_announced(choice.actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        self.rebuild_observers(None)?;
        Ok(id)
    }

    pub(super) fn announce_paid_deployment_destroy(
        &mut self,
        paid: &PendingDeploymentDestroy,
        receipt: &DeathReceipt,
    ) -> Result<ChainId> {
        let actor = paid.choice().actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let previous = priority.window();
        let id = self.rules.deployment.complete_deployment_destroy(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            paid,
            receipt,
        )?;
        self.continue_after_deployment(previous, id);
        self.record_announced(actor, id, ordinal)?;
        Ok(id)
    }
}
