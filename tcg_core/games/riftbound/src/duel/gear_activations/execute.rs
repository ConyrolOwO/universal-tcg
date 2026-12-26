//! Gear activation payment execution, weaponmaster offers, and PlayPolicy host.

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn activate_gear(
        &mut self,
        choice: GearActivationOption,
    ) -> Result<ChainId> {
        self.activate_gear_with_target(choice, None)
    }

    pub(in crate::duel) fn activate_gear_with_target(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
    ) -> Result<ChainId> {
        self.activate_with_election(choice, target, None)
    }

    pub(in crate::duel) fn activate_with_election(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
    ) -> Result<ChainId> {
        self.activate_with_object_cost(choice, target, elected, &[])
    }

    pub(in crate::duel) fn activate_with_object_cost(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
    ) -> Result<ChainId> {
        match self.activate_equipment_payment(choice, target, elected, selected, None)? {
            PrioritySubmission::Activation(id) => Ok(id),
            _ => Err(BallotError::InvalidOption.into()),
        }
    }

    pub(in crate::duel) fn activate_equipment_payment(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
        equipment: Option<EquipPrice>,
    ) -> Result<PrioritySubmission> {
        if self
            .rules
            .gear_activations
            .profile_by_slot(choice.slot)
            .is_some_and(|profile| {
                profile.caps.consumes_source != SourceConsumption::None
                    || profile.spec.cost.stages[0].payments.iter().any(|payment| {
                        matches!(
                            payment,
                            PaymentRef::Object {
                                action: ObjectCostActionRef::Destroy,
                                ..
                            }
                        )
                    })
            })
        {
            let mut trial = self.clone();
            let id =
                trial.commit_equipment_payment(choice, target, elected, selected, equipment)?;
            *self = trial;
            return Ok(id);
        }
        self.commit_equipment_payment(choice, target, elected, selected, equipment)
    }

    fn commit_equipment_payment(
        &mut self,
        choice: GearActivationOption,
        target: Option<EntityRef>,
        elected: Option<ActivationPrice>,
        selected: &[EntityRef],
        equipment: Option<EquipPrice>,
    ) -> Result<PrioritySubmission> {
        let profile = self
            .rules
            .gear_activations
            .profile_by_slot(choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let timing = profile.timing();
        self.turn
            .priority()
            .check_announcement(choice.actor, timing)?;
        let ActivationPlan {
            option: fresh,
            mut request,
            card_cost,
            exhaust,
            ..
        } = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection {
                    discounted: elected,
                    host: target,
                    equipment,
                    weaponmaster: false,
                },
            )?
            .ok_or(BallotError::StaleRequest)?;
        if fresh.source != choice.source
            || fresh.slot != choice.slot
            || fresh.actor != choice.actor
            || (fresh != choice
                && !matches!(equipment, Some(EquipPrice::Exhaust(_)))
                && !target_priced(profile))
            || (offers_exhaust_price(&profile.spec) != equipment.is_some())
        {
            return Err(BallotError::StaleRequest.into());
        }
        let mut targets = TargetBindings::new();
        let pair = profile
            .spec
            .targets
            .first()
            .is_some_and(|rule| rule.count == [2, 2]);
        let declared = if pair { selected } else { target.as_slice() };
        match (profile.spec.targets.as_slice(), target) {
            ([], None) => {}
            ([rule], Some(host)) if !pair && !profile.caps.is_orient_group => {
                let board = self.view();
                let in_mask = self
                    .entity_zone(host)
                    .and_then(|z| board.zone_kind(z))
                    .is_some_and(|kind| {
                        profile.target_zone_mask == u128::MAX
                            || (kind < 128 && (profile.target_zone_mask & (1u128 << kind)) != 0)
                    });
                if !in_mask
                    || !self.activation_target_in_scope(&board, profile.caps, choice.source, host)
                {
                    return Err(BallotError::InvalidOption.into());
                }
                let eval = EvalContext {
                    pack: self.pack,
                    program: profile.spec.program(),
                    host: &board,
                    actor: choice.actor,
                    source: choice.source,
                    registers: &EMPTY_BINDINGS,
                    inputs: &EMPTY_BINDINGS,
                    targets: &EMPTY_TARGETS,
                };
                if !rule
                    .matches_announcement(&eval, host)
                    .map_err(VmError::from)?
                {
                    return Err(BallotError::InvalidOption.into());
                }
                if profile.caps.move_route == ActivationMoveRoute::DistinctDonor
                    && !exhaust
                        .as_ref()
                        .is_some_and(|e| e.candidates.iter().any(|&d| d != host))
                {
                    return Err(BallotError::InvalidOption.into());
                }
                request.targets.push(TargetSelection {
                    spec: rule.into(),
                    objects: vec![host],
                });
                targets.insert(rule.bind.index, vec![host]);
                let (_, cost) = self
                    .activation_group_tax(choice.actor, &[host])?
                    .ok_or(BallotError::InvalidOption)?;
                request.costs.stages[0].splice(0..0, cost.stages.into_iter().flatten());
            }
            ([rule], _)
                if (!pair || target.is_none())
                    && declared.len() == usize::from(rule.count[0])
                    && (!pair || declared[0] != declared[1])
                    && self.activation_targets(choice)?.is_some_and(|candidates| {
                        declared.iter().all(|t| candidates.contains(t))
                    }) =>
            {
                request.targets.push(TargetSelection {
                    spec: rule.into(),
                    objects: declared.to_vec(),
                });
                targets.insert(rule.bind.index, declared.to_vec());
                let (_, cost) = self
                    .activation_group_tax(choice.actor, declared)?
                    .ok_or(BallotError::InvalidOption)?;
                request.costs.stages[0].splice(0..0, cost.stages.into_iter().flatten());
            }
            _ => return Err(BallotError::InvalidOption.into()),
        }
        let (move_destination, source_destination) = match (profile.caps.move_route, target) {
            (ActivationMoveRoute::ExchangePositions, Some(other)) => {
                (self.entity_zone(choice.source), self.entity_zone(other))
            }
            (ActivationMoveRoute::RelocateFromLegend, Some(other))
                if self.chooses_battlefield_from_base(choice, other) =>
            {
                let [anchor] = selected else {
                    return Err(BallotError::InvalidOption.into());
                };
                let field = self
                    .battlefield_sources()
                    .find(|field| field.card == *anchor)
                    .ok_or(BallotError::StaleRequest)?;
                (Some(field.site), None)
            }
            (ActivationMoveRoute::RelocateFromLegend, Some(_)) => {
                (self.zones().owned(choice.actor, SeatZone::Base), None)
            }
            _ => (None, None),
        };
        let mut donor = None;
        if let Some(exhaust) = exhaust {
            let [selected] = selected else {
                return Err(BallotError::InvalidOption.into());
            };
            if !exhaust.candidates.contains(selected)
                || (profile.caps.move_route == ActivationMoveRoute::DistinctDonor
                    && target == Some(*selected))
            {
                return Err(BallotError::InvalidOption.into());
            }
            donor = Some((exhaust.filter, *selected));
            let stages = &mut request.costs.stages[0];
            let first_source_cost = stages.iter().position(|payment| {
                matches!(
                    payment,
                    Payment::Objects {
                        action: SELF_EXHAUST,
                        ..
                    }
                )
            });
            stages.insert(
                first_source_cost.unwrap_or(stages.len()),
                Payment::Objects {
                    action: EXHAUST_DONOR,
                    selection: TargetSelection {
                        spec: TargetSpec {
                            count: [1, 1],
                            filter: exhaust.filter,
                            group_constraint: None,
                        },
                        objects: vec![*selected],
                    },
                },
            );
        } else if let Some(card_cost) = &card_cost {
            request.costs.stages[0].push(card_cost.payment(selected)?);
        } else if !selected.is_empty()
            && profile.caps.move_route != ActivationMoveRoute::RelocateFromLegend
            && !pair
        {
            return Err(BallotError::InvalidOption.into());
        }
        let policy = ActivationPayment {
            actor: choice.actor,
            source: choice.source,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target,
            equip_payer: equipment.and_then(EquipPrice::payer),
            granted_targets: if pair { declared } else { &[] },
            card_cost: card_cost.as_ref(),
            donor,
            empowerment: request.costs.stages[0]
                .iter()
                .any(|payment| {
                    matches!(
                        payment,
                        Payment::Objects {
                            action: SELF_DISEMPOWER,
                            ..
                        }
                    )
                })
                .then(|| EmpowerRules::from_pack(self.pack).map(|rules| (rules, self.pack)))
                .transpose()
                .map_err(|error| VmError::HostFailure(error.to_string()))?,
        };
        let was_ready = self
            .entry
            .world
            .resolve_entity(choice.source)
            .is_some_and(|source| source.orientation == READY);
        let usage = if let Some(limit) = profile.spec.usage_limit {
            let mut usage = self.usage.clone();
            usage.record(
                self.world(),
                limit,
                self.available_activation_attempt(
                    &self.view(),
                    choice.source,
                    choice.actor,
                    profile,
                )?
                .ok_or(BallotError::StaleRequest)?,
            )?;
            Some(usage)
        } else {
            None
        };
        let destroy_pools = card_cost
            .as_ref()
            .filter(|cost| cost.action == DESTROY_UNIT)
            .map(|_| self.resources.clone());
        let mut paid = play::play_with_rng(
            &mut self.entry.world,
            &mut self.resources,
            &policy,
            &request,
            &mut self.entry.rng,
        )
        .map_err(DeploymentError::from)?;
        let destroy = profile.caps.consumes_source == SourceConsumption::Destroy;
        let consume = profile.caps.consumes_source == SourceConsumption::Banish;
        let definition = profile.spec.card;
        let base_energy = super::activation_receipts::printed_activation_energy(
            &profile.spec,
            u32::from(self.rules.runes.energy().0),
        );
        let allows_concealed_targets = profile.caps.allows_concealed_targets;
        if consume {
            self.banish_activation_source(choice.actor, choice.source)?;
            paid.receipt.stages[0].push(tcg_core::play::PaymentFact::Objects {
                action: BANISH_SOURCE,
                selected: vec![choice.source],
            });
        }
        if destroy {
            if was_ready
                && self
                    .world()
                    .resolve_entity(choice.source)
                    .is_some_and(|source| source.orientation == EXHAUSTED)
            {
                self.capture_orientation_change(choice.actor, choice.source)?;
            }
            let outcome = self.resolve_board_intent(
                Origin {
                    actor: choice.actor,
                    source: choice.source,
                    chain_item: None,
                },
                &VmIntent::Destroy {
                    cards: vec![choice.source],
                },
            )?;
            if !matches!(outcome, HostStep::Complete(outcome) if outcome.actual_count == 1) {
                return Err(BallotError::InvalidOption.into());
            }
            paid.receipt.stages[0].push(tcg_core::play::PaymentFact::Objects {
                action: SELF_DESTROY,
                selected: vec![choice.source],
            });
        }
        let disempowered = request.costs.stages[0].iter().any(|payment| {
            matches!(
                payment,
                Payment::Objects {
                    action: SELF_DISEMPOWER,
                    ..
                }
            )
        });
        if disempowered {
            self.facts.set_counter(
                choice.source,
                self.rules.showdown_members.empowered_counter(),
                0,
            );
        }
        let spent_self_buff = request.costs.stages[0].iter().any(|payment| {
            matches!(
                payment,
                Payment::Objects {
                    action: SELF_REMOVE_BUFF,
                    ..
                }
            )
        });
        if spent_self_buff {
            self.spend_unit_buff(choice.source)?;
        }
        let item = ActivatedGear {
            paid,
            definition,
            base_energy,
            slot: choice.slot,
            targets,
            declared: declared.to_vec(),
            move_destination,
            source_destination,
            allows_concealed_targets,
        };
        if card_cost
            .as_ref()
            .is_some_and(|cost| cost.action == DISCARD_HAND)
        {
            self.capture_discards(choice.actor, selected)?;
        } else if !selected.is_empty()
            && card_cost
                .as_ref()
                .is_some_and(|cost| cost.action == RECYCLE_TRASH)
        {
            self.capture_card_recycle(choice.actor)?;
        }
        if let Some(before) = destroy_pools {
            let [victim] = selected else {
                return Err(BallotError::InvalidOption.into());
            };
            return self.begin_card_cost_death(
                super::board_resolution::PaidCardDestroy::Equipment(
                    Box::new(item),
                    timing,
                    *victim,
                ),
                before,
            );
        }
        let id = self
            .turn
            .priority_mut()
            .announce(choice.actor, timing, Item::Activation(item))?;
        self.causal.record_chain_card(id.get(), definition);
        if let Some(usage) = usage {
            self.usage = usage;
        }
        if disempowered {
            self.refresh_witness_layers()?;
        }
        if spent_self_buff {
            self.settle_buff_payment(id, choice.actor)?;
        }
        let act_cause = self.make_entity_cause(choice.actor, choice.source, Some(id.get()));
        self.with_active_cause(Some(act_cause), |this| -> Result<()> {
            if let Some((_, donor)) = donor
                && donor != choice.source
            {
                this.capture_orientation_change(choice.actor, donor)?;
            }
            if !destroy
                && was_ready
                && this
                    .entry
                    .world
                    .resolve_entity(choice.source)
                    .is_some_and(|source| source.orientation == EXHAUSTED)
            {
                this.capture_orientation_change(choice.actor, choice.source)?;
            }
            if let Some(EquipPrice::Exhaust(unit)) = equipment {
                this.capture_orientation_change(choice.actor, unit)?;
            }
            this.capture_gear_activation(choice.actor, choice.source)?;
            Ok(())
        })?;
        Ok(PrioritySubmission::Activation(id))
    }

    fn destroy_for_activation(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        selected: &[EntityRef],
    ) -> Result<()> {
        let outcome = self.resolve_board_intent(
            Origin {
                actor,
                source,
                chain_item: None,
            },
            &VmIntent::Destroy {
                cards: selected.to_vec(),
            },
        )?;
        if !matches!(outcome, HostStep::Complete(outcome) if outcome.actual_count == 1) {
            return Err(BallotError::InvalidOption.into());
        }
        Ok(())
    }

    pub(in crate::duel) fn pay_granted_legend_exhaust(
        &mut self,
        request: &PlayRequest,
        targets: &[EntityRef],
    ) -> Result<play::PaidPlay> {
        let policy = ActivationPayment {
            actor: request.actor,
            source: request.source,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target: None,
            equip_payer: None,
            granted_targets: targets,
            card_cost: None,
            donor: None,
            empowerment: None,
        };
        Ok(
            play::play(&mut self.entry.world, &mut self.resources, &policy, request)
                .map_err(DeploymentError::from)?,
        )
    }

    fn weaponmaster_profile(
        &self,
        gear: EntityRef,
        actor: SeatId,
        host: EntityRef,
    ) -> Result<Option<&Profile<'_>>> {
        let Some(definition) = self.card_definition(gear) else {
            return Ok(None);
        };
        let Some(profile) = self
            .rules
            .gear_activations
            .profiles_for(definition)
            .iter()
            .find(|profile| profile.caps.is_equip)
        else {
            return Ok(None);
        };
        let [target] = profile.spec.targets.as_slice() else {
            return Ok(None);
        };
        let board = self.view();
        let eval = EvalContext {
            program: profile.spec.program(),
            pack: self.pack,
            host: &board,
            actor,
            source: gear,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
        };
        Ok(target
            .matches_announcement(&eval, host)
            .map_err(VmError::from)?
            .then_some(profile))
    }

    pub(in crate::duel) fn weaponmaster_offers(
        &self,
        actor: SeatId,
        gear: EntityRef,
        host: EntityRef,
    ) -> Result<Option<WeaponmasterOffers>> {
        let Some(profile) = self.weaponmaster_profile(gear, actor, host)? else {
            return Ok(None);
        };
        if offers_exhaust_price(&profile.spec) {
            let choice = GearActivationOption {
                actor,
                source: gear,
                slot: profile.slot,
                energy: 0,
                power: 0,
            };
            return Ok(self
                .equip_prices(choice, host, true)?
                .filter(|prices| !prices.is_empty())
                .map(WeaponmasterOffers::Alternatives));
        }
        let election = ActivationElection {
            host: Some(host),
            weaponmaster: true,
            ..ActivationElection::default()
        };
        Ok(self
            .gear_activation_plan(&self.view(), actor, gear, profile, election)?
            .map(|plan| {
                plan.card_cost
                    .map_or(WeaponmasterOffers::Immediate, WeaponmasterOffers::Recycle)
            }))
    }

    pub(in crate::duel) fn pay_weaponmaster(
        &mut self,
        actor: SeatId,
        gear: EntityRef,
        host: EntityRef,
        alternative: Option<EquipPrice>,
        selected: &[EntityRef],
    ) -> Result<bool> {
        let Some(profile) = self.weaponmaster_profile(gear, actor, host)? else {
            return Ok(false);
        };
        if offers_exhaust_price(&profile.spec) != alternative.is_some() {
            return Err(BallotError::InvalidOption.into());
        }
        let election = ActivationElection {
            host: Some(host),
            equipment: alternative,
            weaponmaster: true,
            ..ActivationElection::default()
        };
        let Some(ActivationPlan {
            mut request,
            card_cost,
            ..
        }) = self.gear_activation_plan(&self.view(), actor, gear, profile, election)?
        else {
            return Ok(false);
        };
        if let Some(card_cost) = &card_cost {
            request.costs.stages[0].push(card_cost.payment(selected)?);
        } else if !selected.is_empty() {
            return Err(BallotError::InvalidOption.into());
        }
        let policy = ActivationPayment {
            actor,
            source: gear,
            timing: request.grant.timing,
            runes: &self.rules.runes,
            target: Some(host),
            equip_payer: alternative.and_then(EquipPrice::payer),
            granted_targets: &[],
            card_cost: card_cost.as_ref(),
            donor: None,
            empowerment: None,
        };
        play::play_with_rng(
            &mut self.entry.world,
            &mut self.resources,
            &policy,
            &request,
            &mut self.entry.rng,
        )
        .map_err(DeploymentError::from)?;
        if card_cost
            .as_ref()
            .is_some_and(|cost| cost.action == DISCARD_HAND)
        {
            self.capture_discards(actor, selected)?;
        } else if !selected.is_empty()
            && card_cost
                .as_ref()
                .is_some_and(|cost| cost.action == RECYCLE_TRASH)
        {
            self.capture_card_recycle(actor)?;
        }
        if let Some(EquipPrice::Exhaust(unit)) = alternative {
            self.capture_orientation_change(actor, unit)?;
        }
        if card_cost
            .as_ref()
            .is_some_and(|cost| cost.action == DESTROY_UNIT)
        {
            self.destroy_for_activation(actor, gear, selected)?;
        }
        Ok(true)
    }
}

struct ActivationPayment<'a> {
    actor: SeatId,
    source: EntityRef,
    timing: u16,
    runes: &'a RuneRules,
    target: Option<EntityRef>,
    equip_payer: Option<EntityRef>,
    granted_targets: &'a [EntityRef],
    card_cost: Option<&'a ActivationCardCost>,
    donor: Option<(u32, EntityRef)>,
    empowerment: Option<(EmpowerRules, &'a ArchivedGamePack)>,
}

impl PlayPolicy for ActivationPayment<'_> {
    fn timing_allows(&self, _: &WorldState, actor: SeatId, source: EntityRef, timing: u16) -> bool {
        (actor, source, timing) == (self.actor, self.source, self.timing)
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        actor == self.actor
            && source == self.source
            && world.resolve_entity(target).is_some_and(|state| {
                self.target == Some(target)
                    || self.equip_payer == Some(target)
                    || self.granted_targets.contains(&target)
                    || self.donor == Some((filter, target))
                    || target == source
                        && (state.orientation == READY
                            || self.empowerment.is_some()
                            || self.target != Some(source))
                    || self.card_cost.is_some_and(|card_cost| {
                        card_cost.filter == filter
                            && card_cost.candidates.contains(&target)
                            && card_cost.route.is_none_or(|(origin, _)| {
                                state.owner == actor
                                    && world
                                        .locate(target.entity)
                                        .is_some_and(|location| location.zone == origin)
                            })
                    })
            })
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> std::result::Result<(), PlayError> {
        if actor == self.actor {
            match action {
                SELF_DISEMPOWER
                    if let Some((rules, pack)) = self.empowerment
                        && choices == [self.source] =>
                {
                    return rules
                        .pay_disempower(pack, context, actor, self.source)
                        .ok()
                        .flatten()
                        .map(|_| ())
                        .ok_or(PlayError::IllegalTarget(self.source));
                }
                SELF_REMOVE_BUFF if choices == [self.source] => {
                    return Ok(());
                }
                SELF_EXHAUST if choices == [self.source] => {
                    return context.set_orientation(self.source, EXHAUSTED);
                }
                EXHAUST_DONOR
                    if let Some((_, donor)) = self.donor
                        && choices == [donor]
                        && context
                            .world()
                            .resolve_entity(donor)
                            .is_some_and(|state| state.orientation == READY) =>
                {
                    return context.set_orientation(donor, EXHAUSTED);
                }
                EXHAUST_UNIT
                    if let Some(unit) = self.equip_payer
                        && choices == [unit]
                        && context
                            .world()
                            .resolve_entity(unit)
                            .is_some_and(|state| state.orientation == READY) =>
                {
                    return context.set_orientation(unit, EXHAUSTED);
                }
                // The host commits the checked destroy through the board intent
                // pipeline, including death replacements and LKI observers.
                DESTROY_UNIT
                    if self.card_cost.is_some_and(|cost| {
                        cost.action == action
                            && choices.len() == 1
                            && cost.candidates.contains(&choices[0])
                    }) =>
                {
                    return Ok(());
                }
                DISCARD_HAND
                    if let Some((_, destination)) = self.card_cost.and_then(|cost| cost.route)
                        && !choices.is_empty() =>
                {
                    for &card in choices {
                        context.move_to_end(card, destination)?;
                    }
                    return Ok(());
                }
                RECYCLE_TRASH
                    if let Some((_, destination)) = self.card_cost.and_then(|cost| cost.route) =>
                {
                    context.append_shuffled(choices, destination)?;
                    return Ok(());
                }
                _ => {}
            }
        }
        Err(PlayError::UnsupportedPayment(action))
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> std::result::Result<(), PlayError> {
        self.runes
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
}
