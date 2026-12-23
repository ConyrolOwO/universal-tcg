//! Gear activation discovery, legality planning, target filtering, and pricing.

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn discover_gear_activations(
        &self,
        actor: SeatId,
    ) -> Result<Vec<GearActivationOption>> {
        if !self.turn.priority().allows(actor, Timing::Reaction)
            || self.rules.gear_activations.profiles.is_empty()
        {
            return Ok(Vec::new());
        }
        let board = self.view();
        let mut options = Vec::new();
        let legend = self.zones().owned(actor, SeatZone::Legend);
        let world = self.world();
        for (entity, state) in world.entities() {
            if !world.locate(entity).is_some_and(|location| {
                legend == Some(location.zone)
                    || self.is_board_zone(location.zone)
                    || location.zone == self.zones().battlefield_cards
            }) {
                continue;
            }
            let source = EntityRef {
                entity,
                incarnation: state.incarnation,
            };
            let Some(definition) = board.card_definition(source) else {
                continue;
            };
            let catalog = &self.rules.gear_activations;
            let own = catalog
                .profiles_for(definition)
                .iter()
                .filter(|profile| profile.providers.is_empty());
            let grants = catalog.grants.iter().map(|&index| &catalog.profiles[index]);
            let temporary = self
                .facts
                .granted_activations
                .iter()
                .filter(|(target, _)| *target == source)
                .filter_map(|(_, slot)| catalog.profiles.iter().find(|p| p.slot == *slot));
            let inherited_profiles = if board.has_self_trait(source, "inherit_exhaust_abilities") {
                catalog.profiles.as_slice()
            } else {
                &[]
            };
            let inherited = inherited_profiles.iter().filter(|profile| {
                profile.providers.is_empty()
                    && profile.spec.card != definition
                    && profile.exhausts_source()
            });
            for profile in own.chain(grants).chain(temporary).chain(inherited) {
                if self.rules.compat.hides(profile.caps.compat_hide)
                    || (profile.caps.hide_pre_wave_three
                        && crate::compat::packs::is_pre_wave_three(self.rules.pack_sha256))
                {
                    continue;
                }
                if let Some(plan) = self.gear_activation_plan(
                    &board,
                    actor,
                    source,
                    profile,
                    ActivationElection::default(),
                )? {
                    options.push(plan.option);
                }
            }
        }
        Ok(options)
    }

    pub(super) fn available_activation_attempt(
        &self,
        source: EntityRef,
        actor: SeatId,
        profile: &Profile<'_>,
    ) -> Result<Option<UsageAttempt>> {
        let Some(limit) = profile.spec.usage_limit else {
            return Ok(None);
        };
        let slot = u32::from(profile.slot);
        let view = self.view();
        let original = self.attachment_copy_ability(source, slot);
        let copies = view
            .text_copies(source)
            .filter(|copy| copy.definition == profile.spec.card)
            .map(|copy| (u32::from(copy.instance) << 16) | slot);
        for ability in std::iter::once(original).chain(copies) {
            let attempt = UsageAttempt {
                ability,
                ..profile.usage_attempt(actor, source, self.turn.turn())
            };
            if self.usage.remaining(self.world(), limit, attempt)? != 0 {
                return Ok(Some(attempt));
            }
        }
        Ok(None)
    }

    // Inherited text is read from the current board both on discovery and on
    // announcement. An exhausted provider still has its printed abilities.
    pub(super) fn inherited_provider(
        &self,
        board: &impl ExprHost,
        source: EntityRef,
        actor: SeatId,
        profile: &Profile<'_>,
    ) -> Result<Option<EntityRef>> {
        if board.controller(source) != Some(actor)
            || !board
                .entity_zone(source)
                .is_some_and(|zone| self.is_board_zone(zone))
            || !profile.exhausts_source()
            || !self
                .view()
                .has_self_trait(source, "inherit_exhaust_abilities")
        {
            return Ok(None);
        }
        let legend = self
            .zones()
            .owned(actor, SeatZone::Legend)
            .and_then(|zone| self.world().members(zone))
            .into_iter()
            .flatten()
            .filter_map(|&id| self.world().bind_entity(id));
        for provider in self.friendly_permanents(actor).chain(legend) {
            if source == provider
                || board.controller(provider) != Some(actor)
                || !board
                    .entity_zone(provider)
                    .and_then(|zone| board.zone_kind(zone))
                    .is_some_and(|kind| {
                        profile.spec.active_zones.iter().any(|zone| zone.id == kind)
                    })
            {
                continue;
            }
            if profile.providers.is_empty() {
                if board.card_definition(provider) == Some(profile.spec.card) {
                    return Ok(Some(provider));
                }
            } else {
                for donor in self
                    .friendly_permanents(actor)
                    .filter(|&object| board.card_definition(object) == Some(profile.spec.card))
                {
                    for rule in &profile.providers {
                        if rule.applies_to_actor(board, donor, provider, actor)? {
                            return Ok(Some(provider));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    pub(super) fn gear_activation_plan(
        &self,
        board: &impl ExprHost,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
        election: ActivationElection,
    ) -> Result<Option<ActivationPlan>> {
        let spec = &profile.spec;
        let inherited = if (board.card_definition(source) != Some(spec.card)
            || !profile.providers.is_empty())
            && !self
                .facts
                .granted_activations
                .contains(&(source, profile.slot))
        {
            self.inherited_provider(board, source, actor, profile)?
        } else {
            None
        };
        if (!election.weaponmaster && !self.turn.priority().allows(actor, profile.timing()))
            || (profile.caps.showdown_recall && self.turn.active() != actor)
            || inherited.is_none()
                && !board
                    .entity_zone(source)
                    .and_then(|zone| board.zone_kind(zone))
                    .is_some_and(|kind| spec.active_zones.iter().any(|zone| zone.id == kind))
        {
            return Ok(None);
        }
        if profile.providers.is_empty() {
            if (inherited.is_none()
                && board.card_definition(source) != Some(spec.card)
                && !self
                    .facts
                    .granted_activations
                    .contains(&(source, profile.slot)))
                || board.controller(source) != Some(actor)
            {
                return Ok(None);
            }
        } else if inherited.is_none() {
            // Re-read the live providers on announcement too. A granted ability
            // uses the recipient as its source even after its provider leaves.
            let mut authorized = false;
            for (entity, state) in self
                .world()
                .entities()
                .filter(|(_, state)| state.definition == spec.card)
            {
                let donor = EntityRef {
                    entity,
                    incarnation: state.incarnation,
                };
                for rule in &profile.providers {
                    authorized |= rule.applies_to_actor(board, donor, source, actor)?;
                }
            }
            if !authorized {
                return Ok(None);
            }
        }
        let targets = spec
            .targets
            .first()
            .zip(election.host)
            .map_or_else(TargetBindings::new, |(target, host)| {
                [(target.bind.index, vec![host])].into()
            });
        let mut registers = Bindings::new();
        let eval = EvalContext {
            pack: self.pack,
            program: spec.program(),
            host: board,
            actor,
            source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &targets,
        };
        if !election.weaponmaster
            && let Some(condition) = spec.condition
            && !match inherited {
                Some(provider) => eval.inherited_condition(
                    condition.index,
                    provider,
                    spec.active_zones.iter().any(|zone| zone.name == "legend"),
                ),
                None => eval.bool(condition.index),
            }
            .map_err(VmError::from)?
        {
            return Ok(None);
        }
        if spec.usage_limit.is_some()
            && self
                .available_activation_attempt(source, actor, profile)?
                .is_none()
        {
            return Ok(None);
        }
        // A variable fee can be quoted only after binding its declared target.
        // Discovery advertises the least payable price, never a fictitious zero.
        if election.host.is_none() && target_priced(profile) {
            let mut best: Option<ActivationPlan> = None;
            for host in board.entities() {
                if self.activation_target_in_scope(board, profile.caps, source, host)
                    && spec.targets[0]
                        .matches_announcement(&eval, host)
                        .map_err(VmError::from)?
                    && let Some(plan) = self.gear_activation_plan(
                        board,
                        actor,
                        source,
                        profile,
                        ActivationElection {
                            host: Some(host),
                            ..election
                        },
                    )?
                    && best
                        .as_ref()
                        .is_none_or(|old| old.option.energy > plan.option.energy)
                {
                    best = Some(plan);
                }
            }
            return Ok(best);
        }
        if profile.caps.is_orient_group {
            // RB-OURS-002 / CR 355.8. The two-object version requires two
            // distinct legal targets and enough Power for the entire group.
            if self
                .orientation_candidates(actor, source, profile)?
                .is_empty()
            {
                return Ok(None);
            }
        } else if let [target] = spec.targets.as_slice()
            && !board.entities().into_iter().any(|entity| {
                self.activation_target_in_scope(board, profile.caps, source, entity)
                    && target.matches_announcement(&eval, entity).unwrap_or(false)
                    && self
                        .keyword_activation_tax(actor, entity)
                        .is_ok_and(|tax| tax.is_some())
            })
        {
            return Ok(None);
        }
        let mut energy = None;
        let mut power = None;
        let mut exhaust = None;
        let mut disempower = None;
        let mut remove_buff = None;
        let mut exhaust_unit = None;
        let mut card_cost = None;
        let mut experience = None;
        for payment in &spec.cost.stages[0].payments {
            match payment {
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    ..
                } if profile.donor_filter == Some(candidates.index) => {}
                PaymentRef::Resource {
                    payer,
                    resource,
                    amount,
                } if exhaust.is_none() => {
                    if let Some(payer) = payer
                        && eval.player(payer.index).map_err(VmError::from)? != actor
                    {
                        return Ok(None);
                    }
                    let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)?;
                    if resource.id == u32::from(self.rules.runes.energy().0)
                        && energy.is_none()
                        && power.is_none()
                    {
                        energy = Some(amount);
                    } else if resource.name == "experience" && experience.is_none() {
                        let resource = tcg_core::play::ResourceId(u8::try_from(resource.id)?);
                        if self
                            .resources
                            .amount(actor, resource)
                            .is_none_or(|balance| balance < amount)
                        {
                            return Ok(None);
                        }
                        experience = Some(Payment::Spend {
                            payer: actor,
                            resource,
                            amount,
                        });
                    } else if power.is_none() {
                        let Some(domain) = RuneDomain::ALL.into_iter().find(|domain| {
                            resource.id == u32::from(self.rules.runes.power(*domain).0)
                        }) else {
                            return Ok(None);
                        };
                        power = Some((amount, vec![domain]));
                    } else {
                        return Ok(None);
                    }
                }
                PaymentRef::AnyResource {
                    payer,
                    resources,
                    amount,
                } if power.is_none() => {
                    if let Some(payer) = payer
                        && eval.player(payer.index).map_err(VmError::from)? != actor
                    {
                        return Ok(None);
                    }
                    let domains = resources
                        .iter()
                        // The rune payment planner already considers stored Wild
                        // for every domain. Some signed prices list it explicitly.
                        .filter(|resource| resource.id != u32::from(self.rules.runes.wild().0))
                        .map(|resource| {
                            RuneDomain::ALL.into_iter().find(|domain| {
                                resource.id == u32::from(self.rules.runes.power(*domain).0)
                            })
                        })
                        .collect::<Option<Vec<_>>>();
                    let Some(domains) = domains else {
                        return Ok(None);
                    };
                    let payment_eval = EvalContext {
                        registers: &registers,
                        ..eval
                    };
                    let amount =
                        u32::try_from(payment_eval.int(amount.index).map_err(VmError::from)?)?;
                    power = Some((amount, domains));
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::RemoveCounter { counter, amount },
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if disempower.is_none() && remove_buff.is_none() => {
                    if board.counter(source, counter.id).unwrap_or_default() <= 0
                        || eval.int(amount.index).map_err(VmError::from)? != 1
                        || !eval
                            .filter(candidates.index, source)
                            .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                    if counter.name == "buff" {
                        remove_buff = Some(candidates.index);
                    } else {
                        disempower = Some(candidates.index);
                    }
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [0, 1],
                    bind: Some(bind),
                } if exhaust_unit.is_none() => {
                    let selected = if let Some(EquipPrice::Exhaust(unit)) = election.equipment {
                        // RB-OURS-005. The printed cost selects its own object. Signed
                        // historical filters still require the previously bound host.
                        if election.host.is_none()
                            || !eval.filter(candidates.index, unit).map_err(VmError::from)?
                        {
                            return Ok(None);
                        }
                        exhaust_unit = Some((candidates.index, unit));
                        vec![unit]
                    } else {
                        Vec::new()
                    };
                    registers.insert(bind.index, tcg_ir::vm::VmValue::EntitySet(selected));
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    ..
                } if exhaust.is_none() => {
                    if self
                        .entry
                        .world
                        .resolve_entity(source)
                        .is_none_or(|state| state.orientation != READY)
                        || !eval
                            .filter(candidates.index, source)
                            .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                    exhaust = Some(candidates.index);
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Destroy,
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if profile.caps.consumes_source == SourceConsumption::Destroy => {
                    if !eval
                        .filter(candidates.index, source)
                        .map_err(VmError::from)?
                    {
                        return Ok(None);
                    }
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Move { destination },
                    candidates,
                    ..
                } if profile.caps.consumes_source == SourceConsumption::Banish => {
                    if !eval
                        .filter(candidates.index, source)
                        .map_err(VmError::from)?
                        || Some(eval.zone(destination.index).map_err(VmError::from)?)
                            != self.zones().owned(actor, SeatZone::Banish)
                    {
                        return Ok(None);
                    }
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Destroy,
                    candidates,
                    ..
                } if profile.caps.consumes_source != SourceConsumption::Destroy
                    && card_cost.is_none() =>
                {
                    let filter = candidates.index;
                    let mut candidates = Vec::new();
                    for object in board.entities() {
                        if board.controller(object) == Some(actor)
                            && eval.filter(filter, object).map_err(VmError::from)?
                        {
                            candidates.push(object);
                        }
                    }
                    if candidates.is_empty() {
                        return Ok(None);
                    }
                    card_cost = Some(ActivationCardCost {
                        count: 1,
                        candidates,
                        filter,
                        route: None,
                        action: DESTROY_UNIT,
                    });
                }
                PaymentRef::Object {
                    action,
                    candidates,
                    count: [count, _],
                    ..
                } if card_cost.is_none() => {
                    let zones = self.zones();
                    let (from, destination, action) = match action {
                        ObjectCostActionRef::Discard => (
                            SeatZone::Hand,
                            zones
                                .owned(actor, SeatZone::Trash)
                                .ok_or(BallotError::StaleRequest)?,
                            DISCARD_HAND,
                        ),
                        ObjectCostActionRef::Recycle { destination } => {
                            let destination =
                                eval.zone(destination.index).map_err(VmError::from)?;
                            if zones.owned(actor, SeatZone::Deck) != Some(destination) {
                                return Ok(None);
                            }
                            (SeatZone::Trash, destination, RECYCLE_TRASH)
                        }
                        _ => return Ok(None),
                    };
                    let Some(origin) = zones.owned(actor, from) else {
                        return Ok(None);
                    };
                    let filter = candidates.index;
                    let mut candidates = Vec::new();
                    for object in board.zone_members(origin).unwrap_or_default() {
                        if board.owner(object) == Some(actor)
                            && eval.filter(filter, object).map_err(VmError::from)?
                        {
                            candidates.push(object);
                        }
                    }
                    if candidates.len() < usize::from(*count) {
                        return Ok(None);
                    }
                    card_cost = Some(ActivationCardCost {
                        count: *count,
                        candidates,
                        filter,
                        route: Some((origin, destination)),
                        action,
                    });
                }
                _ => return Ok(None),
            }
        }
        let exhaust_donor = if let Some(filter) = profile.donor_filter {
            let mut candidates = Vec::new();
            for donor in board.entities() {
                if (exhaust.is_none() || donor != source)
                    && board.controller(donor) == Some(actor)
                    && board
                        .entity_zone(donor)
                        .is_some_and(|zone| self.is_board_zone(zone))
                    && self
                        .world()
                        .resolve_entity(donor)
                        .is_some_and(|state| state.orientation == READY)
                    && eval.filter(filter, donor).map_err(VmError::from)?
                {
                    candidates.push(donor);
                }
            }
            if candidates.is_empty()
                || (profile.caps.move_route == ActivationMoveRoute::DistinctDonor
                    && !board.entities().into_iter().any(|unit| {
                        candidates.iter().any(|&donor| donor != unit)
                            && spec.targets[0]
                                .matches_announcement(&eval, unit)
                                .unwrap_or(false)
                    }))
            {
                return Ok(None);
            }
            Some(ActivationExhaust { filter, candidates })
        } else {
            None
        };
        let energy = energy.unwrap_or(0);
        let energy = if energy > 0 && !election.weaponmaster {
            energy.saturating_sub(self.view().first_activation_rebate(actor, source)?)
        } else {
            energy
        };
        let power_amount = power.as_ref().map_or(0, |(amount, _)| *amount);
        let weaponmaster_discount = u32::from(
            election.weaponmaster
                && power
                    .as_ref()
                    .is_some_and(|(_, domains)| domains.len() == RuneDomain::ALL.len()),
        );
        let reducers = if profile.caps.is_empower_self {
            self.view().empower_cost_rebates(actor, source)
        } else {
            0
        };
        let purpose = if self.has_card_type(
            source,
            pack_symbol(self.pack, "card_type", "gear").unwrap_or(u32::MAX),
        ) == Some(true)
        {
            SpendPurpose::GearAbility
        } else if self.has_card_type(
            source,
            pack_symbol(self.pack, "card_type", "unit").unwrap_or(u32::MAX),
        ) == Some(true)
        {
            SpendPurpose::UnitAbility
        } else {
            SpendPurpose::Other
        };
        let mut prices = Vec::<(ActivationPrice, _)>::new();
        for energy_rebate in (0..=reducers).rev() {
            let price = ActivationPrice {
                energy: energy.saturating_sub(energy_rebate),
                power: power_amount
                    .saturating_sub(reducers - energy_rebate + weaponmaster_discount),
            };
            if prices.iter().any(|(existing, _)| *existing == price) {
                continue;
            }
            let cost = BoxCost {
                energy: price.energy,
                power: power.as_ref().filter(|_| price.power != 0).map_or(
                    PowerRequirement::None,
                    |(_, domains)| PowerRequirement::OneOf {
                        amount: price.power,
                        domains: domains.clone(),
                    },
                ),
            };
            if let Some(costs) = self.rules.deployment.legend_resources().quote_box(
                &self.rules.runes,
                &self.entry.world,
                &self.resources,
                actor,
                &cost,
                SpendContext::from_priority(purpose, self.turn.priority()),
            ) {
                prices.push((price, costs));
            }
        }
        let choices = (reducers != 0).then(|| prices.iter().map(|&(price, _)| price).collect());
        let quoted = prices
            .into_iter()
            .find(|(price, _)| election.discounted.is_none_or(|elected| elected == *price));
        let mut costs = if let Some((_, costs)) = quoted {
            costs
        } else if election.host.is_none() && offers_exhaust_price(spec) {
            let Some(hosts) = spec.targets.first() else {
                return Ok(None);
            };
            let mut legal_exhaust = false;
            'hosts: for host in board.entities() {
                if !hosts
                    .matches_announcement(&eval, host)
                    .map_err(VmError::from)?
                {
                    continue;
                }
                for payer in self.ready_equip_payers(actor) {
                    if self
                        .gear_activation_plan(
                            board,
                            actor,
                            source,
                            profile,
                            ActivationElection {
                                host: Some(host),
                                equipment: Some(EquipPrice::Exhaust(payer)),
                                ..election
                            },
                        )?
                        .is_some()
                    {
                        legal_exhaust = true;
                        break 'hosts;
                    }
                }
            }
            if !legal_exhaust {
                return Ok(None);
            }
            play::CostBundle::default()
        } else {
            return Ok(None);
        };
        for (action, filter) in [
            (SELF_DISEMPOWER, disempower),
            (SELF_REMOVE_BUFF, remove_buff),
            (SELF_EXHAUST, exhaust),
        ] {
            let Some(filter) = filter else {
                continue;
            };
            costs.stages[0].push(Payment::Objects {
                action,
                selection: TargetSelection {
                    spec: TargetSpec {
                        count: [1, 1],
                        filter,
                        group_constraint: None,
                    },
                    objects: vec![source],
                },
            });
        }
        if let Some((filter, host)) = exhaust_unit {
            costs.stages[0].push(Payment::Objects {
                action: EXHAUST_UNIT,
                selection: TargetSelection {
                    spec: TargetSpec {
                        count: [1, 1],
                        filter,
                        group_constraint: None,
                    },
                    objects: vec![host],
                },
            });
        }
        if let Some(experience) = experience {
            costs.stages[0].insert(0, experience);
        }
        let mut grant = spec.payment_grant(0)?;
        if inherited.is_some() {
            let kind = board
                .entity_zone(source)
                .and_then(|zone| board.zone_kind(zone))
                .ok_or(BallotError::InvalidOption)?;
            grant.origin_kinds = vec![u8::try_from(kind)?];
        }
        Ok(Some(ActivationPlan {
            option: GearActivationOption {
                actor,
                source,
                slot: profile.slot,
                energy,
                power: power_amount,
            },
            request: PlayRequest {
                actor,
                source,
                grant,
                modes: Vec::new(),
                targets: Vec::new(),
                costs,
            },
            choices,
            card_cost,
            exhaust: exhaust_donor,
        }))
    }

    pub(in crate::duel) fn requires_distinct_donor(&self, choice: GearActivationOption) -> bool {
        self.rules.gear_activations.profiles.iter().any(|p| {
            p.slot == choice.slot && p.caps.move_route == ActivationMoveRoute::DistinctDonor
        })
    }

    pub(in crate::duel) fn activation_exhaust_donors(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<EntityRef>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if profile.donor_filter.is_none() {
            return Ok(None);
        }
        let plan = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection::default(),
            )?
            .filter(|plan| plan.option == choice)
            .ok_or(BallotError::StaleRequest)?;
        Ok(plan.exhaust.map(|payment| payment.candidates))
    }

    pub(in crate::duel) fn activation_card_cost(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<ActivationCardCost>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !profile.caps.has_card_cost {
            return Ok(None);
        }
        let plan = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection::default(),
            )?
            .filter(|plan| plan.option == choice)
            .ok_or(BallotError::StaleRequest)?;
        Ok(plan.card_cost)
    }

    pub(in crate::duel) fn activation_prices(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<ActivationPrice>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let plan = self
            .gear_activation_plan(
                &self.view(),
                choice.actor,
                choice.source,
                profile,
                ActivationElection::default(),
            )?
            .filter(|plan| plan.option == choice)
            .ok_or(BallotError::StaleRequest)?;
        Ok(plan.choices)
    }

    pub(in crate::duel) fn valid_declared_mover(&self, activation: &ActivatedGear) -> Result<bool> {
        let Some(destination) = activation.move_destination else {
            return Ok(true);
        };
        let [mover] = activation.declared.as_slice() else {
            return Ok(false);
        };
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|p| p.slot == activation.slot)
            .ok_or(BallotError::StaleRequest)?;
        let [target] = profile.spec.targets.as_slice() else {
            return Ok(false);
        };
        let board = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: profile.spec.program(),
            host: &board,
            actor: activation.paid.actor,
            source: activation.paid.source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &activation.targets,
        };
        let base = self.zones().owned(activation.paid.actor, SeatZone::Base);
        if profile.caps.move_route == ActivationMoveRoute::RelocateFromLegend
            && Some(destination) != base
            && self.entity_zone(*mover) != base
        {
            return Ok(false);
        }
        Ok(target
            .matches_resolution(&eval, *mover)
            .map_err(VmError::from)?)
    }

    pub(in crate::duel) fn chooses_battlefield_from_base(
        &self,
        choice: GearActivationOption,
        target: EntityRef,
    ) -> bool {
        self.rules.gear_activations.profiles.iter().any(|profile| {
            profile.slot == choice.slot
                && profile.caps.move_route == ActivationMoveRoute::RelocateFromLegend
        }) && self.entity_zone(target) == self.zones().owned(choice.actor, SeatZone::Base)
    }

    pub(in crate::duel) fn activation_uses_pair(&self, choice: GearActivationOption) -> bool {
        self.rules.gear_activations.profiles.iter().any(|profile| {
            profile.slot == choice.slot
                && profile
                    .spec
                    .targets
                    .first()
                    .is_some_and(|target| target.count == [2, 2])
        })
    }

    pub(super) fn orientation_candidates(
        &self,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
    ) -> Result<Vec<EntityRef>> {
        let rule = &profile.spec.targets[0];
        let view = self.view();
        let eval = EvalContext {
            pack: self.pack,
            program: profile.spec.program(),
            host: &view,
            actor,
            source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets: &EMPTY_TARGETS,
        };
        let mut candidates = Vec::new();
        for object in view.entities() {
            if rule
                .matches_announcement(&eval, object)
                .map_err(VmError::from)?
                && self.keyword_activation_tax(actor, object)?.is_some()
            {
                candidates.push(object);
            }
        }
        if rule.count == [1, 1] {
            return Ok(candidates);
        }
        let mut paired = Vec::new();
        for &first in &candidates {
            for &second in &candidates {
                if first != second
                    && self
                        .activation_group_tax(actor, &[first, second])?
                        .is_some()
                {
                    paired.push(first);
                    break;
                }
            }
        }
        Ok(paired)
    }

    // CR 359.3.e.7-8. Revalidate source presence and surviving targets before chain resolution.
    pub(in crate::duel) fn validate_activation_before_resolution(
        &self,
        activation: &mut ActivatedGear,
    ) -> Result<bool> {
        let Some(profile) = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == activation.slot)
        else {
            return Ok(true);
        };
        match profile.caps.target_resolution {
            TargetResolutionPolicy::None => Ok(true),
            TargetResolutionPolicy::RetainNonEmpty | TargetResolutionPolicy::RetainIndependent => {
                let rule = &profile.spec.targets[0];
                let view = self.view();
                let eval = EvalContext {
                    pack: self.pack,
                    program: profile.spec.program(),
                    host: &view,
                    actor: activation.paid.actor,
                    source: activation.paid.source,
                    registers: &EMPTY_BINDINGS,
                    inputs: &EMPTY_BINDINGS,
                    targets: &activation.targets,
                };
                let mut valid = Vec::new();
                for &object in &activation.declared {
                    if self.entity_zone(object).is_some_and(|zone| {
                        self.is_board_zone(zone)
                            || self.battlefield_sources().any(|field| field.card == object)
                    }) && rule
                        .matches_resolution(&eval, object)
                        .map_err(VmError::from)?
                    {
                        valid.push(object);
                    }
                }
                activation.targets.insert(rule.bind.index, valid.clone());
                activation.declared = valid;
                Ok(
                    profile.caps.target_resolution == TargetResolutionPolicy::RetainIndependent
                        || !activation.declared.is_empty(),
                )
            }
            TargetResolutionPolicy::BoardPresence => {
                if activation.declared.is_empty() {
                    return Ok(true);
                }
                let source_ok = self
                    .entity_zone(activation.paid.source)
                    .is_some_and(|zone| {
                        self.is_board_zone(zone)
                            || self.zones().owned(activation.paid.actor, SeatZone::Legend)
                                == Some(zone)
                    });
                let targets_ok = activation.declared.iter().all(|&target| {
                    self.entity_zone(target).is_some_and(|zone| {
                        self.is_board_zone(zone)
                            || self.battlefield_sources().any(|field| field.card == target)
                            || (activation.allows_concealed_targets
                                && (self.zones().is_concealed(self.world(), zone)
                                    || self
                                        .zones()
                                        .owned(activation.paid.actor, SeatZone::Champion)
                                        == Some(zone)))
                    })
                });
                Ok(source_ok && targets_ok && self.valid_declared_mover(activation)?)
            }
        }
    }

    pub(in crate::duel) fn activation_targets(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<EntityRef>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        let [target] = profile.spec.targets.as_slice() else {
            return Ok(None);
        };
        if profile.caps.is_orient_group {
            return self
                .orientation_candidates(choice.actor, choice.source, profile)
                .map(Some);
        }
        let board = self.view();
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
        let mut candidates = board
            .entities()
            .into_iter()
            .filter(|&entity| {
                self.activation_target_in_scope(&board, profile.caps, choice.source, entity)
            })
            .filter_map(|entity| match target.matches_announcement(&eval, entity) {
                Ok(true) => Some(Ok(entity)),
                Ok(false) => None,
                Err(error) => Some(Err(VmError::from(error))),
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if profile.caps.move_route == ActivationMoveRoute::DistinctDonor {
            let donors = self.activation_exhaust_donors(choice)?.unwrap_or_default();
            candidates.retain(|unit| donors.iter().any(|donor| donor != unit));
        }
        let mut deflect_payable = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            if self
                .keyword_activation_tax(choice.actor, candidate)?
                .is_some()
            {
                deflect_payable.push(candidate);
            }
        }
        if target_priced(profile) {
            let mut payable = Vec::new();
            for host in deflect_payable {
                if self
                    .gear_activation_plan(
                        &board,
                        choice.actor,
                        choice.source,
                        profile,
                        ActivationElection {
                            host: Some(host),
                            ..Default::default()
                        },
                    )?
                    .is_some()
                {
                    payable.push(host);
                }
            }
            return Ok(Some(payable));
        }
        if !offers_exhaust_price(&profile.spec) {
            return Ok(Some(deflect_payable));
        }
        let mut payable = Vec::new();
        for host in deflect_payable {
            if self
                .equip_prices(choice, host, false)?
                .is_some_and(|prices| !prices.is_empty())
            {
                payable.push(host);
            }
        }
        Ok(Some(payable))
    }

    pub(super) fn activation_target_in_scope(
        &self,
        board: &impl ExprHost,
        caps: ActivationCaps,
        source: EntityRef,
        target: EntityRef,
    ) -> bool {
        if caps.is_named_tag {
            return self.has_named_tag(source, target);
        }
        !caps.showdown_recall
            || self
                .turn
                .priority()
                .showdown()
                .is_some_and(|showdown| board.entity_zone(target) == Some(showdown.battlefield))
    }

    pub(super) fn keyword_activation_tax(
        &self,
        actor: SeatId,
        target: EntityRef,
    ) -> Result<Option<(u16, play::CostBundle)>> {
        self.activation_group_tax(actor, &[target])
    }

    pub(super) fn activation_group_tax(
        &self,
        actor: SeatId,
        targets: &[EntityRef],
    ) -> Result<Option<(u16, play::CostBundle)>> {
        let board = self.view();
        let deflect = pack_symbol(self.pack, "keyword", "Deflect");
        let funds = DeflectFunds {
            runes: &self.rules.runes,
            pools: &self.resources,
            effective_amount: &|_, target| board.effective_deflect(target, deflect?),
        };
        let mut amount = 0_u16;
        for &target in targets {
            if board.controller(target).is_none() {
                continue;
            }
            amount = amount
                .checked_add(funds.amount(&self.rules.triggers, &board, actor, target)?)
                .ok_or(BallotError::InvalidOption)?;
        }
        if amount == 0 {
            return Ok(Some((0, play::CostBundle::default())));
        }
        Ok(funds
            .quote(self.world(), actor, amount)
            .map(|cost| (amount, cost)))
    }

    pub(in crate::duel) fn activation_target_tax(
        &self,
        choice: GearActivationOption,
        target: EntityRef,
    ) -> Result<u16> {
        if let Some(profile) = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot && target_priced(profile))
        {
            let quote = self
                .gear_activation_plan(
                    &self.view(),
                    choice.actor,
                    choice.source,
                    profile,
                    ActivationElection {
                        host: Some(target),
                        ..Default::default()
                    },
                )?
                .ok_or(BallotError::InvalidOption)?;
            return Ok(u16::try_from(quote.option.energy)?);
        }
        if self
            .rules
            .gear_activations
            .profiles
            .iter()
            .any(|profile| profile.slot == choice.slot && !profile.spec.targets.is_empty())
        {
            return self
                .keyword_activation_tax(choice.actor, target)?
                .map(|(amount, _)| amount)
                .ok_or(BallotError::InvalidOption.into());
        }
        Ok(0)
    }

    pub(super) fn ready_equip_payers(&self, actor: SeatId) -> impl Iterator<Item = EntityRef> + '_ {
        self.world().entities().filter_map(move |(entity, state)| {
            let unit = EntityRef {
                entity,
                incarnation: state.incarnation,
            };
            (state.orientation == READY
                && self.controller(unit) == Some(actor)
                && self
                    .entity_zone(unit)
                    .is_some_and(|zone| self.is_board_zone(zone)))
            .then_some(unit)
        })
    }

    pub(in crate::duel) fn equip_prices(
        &self,
        choice: GearActivationOption,
        host: EntityRef,
        weaponmaster: bool,
    ) -> Result<Option<Vec<EquipPrice>>> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !offers_exhaust_price(&profile.spec) {
            return Ok(None);
        }
        let board = self.view();
        let mut choices = Vec::new();
        for equipment in std::iter::once(EquipPrice::Power).chain(
            self.ready_equip_payers(choice.actor)
                .map(EquipPrice::Exhaust),
        ) {
            if self
                .gear_activation_plan(
                    &board,
                    choice.actor,
                    choice.source,
                    profile,
                    ActivationElection {
                        host: Some(host),
                        equipment: Some(equipment),
                        weaponmaster,
                        ..ActivationElection::default()
                    },
                )?
                .is_some()
            {
                choices.push(equipment);
            }
        }
        Ok(Some(choices))
    }

    pub(in crate::duel) fn has_equip_price_election(
        &self,
        choice: GearActivationOption,
    ) -> Result<bool> {
        let profile = self
            .rules
            .gear_activations
            .profiles
            .iter()
            .find(|profile| profile.slot == choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        Ok(offers_exhaust_price(&profile.spec))
    }
}
