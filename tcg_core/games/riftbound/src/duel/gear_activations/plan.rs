//! Gear activation discovery, legality planning, target filtering, and pricing.

use super::*;

pub(in crate::duel) type ActivationSelectionDetails = (
    Option<Vec<ActivationPrice>>,
    Option<Vec<EntityRef>>,
    Option<ActivationCardCost>,
);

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
        let catalog = &self.rules.gear_activations;
        let board_flags = board.board_rule_flags();
        let mut present_grant_defs = [CardDefId(u32::MAX); 8];
        let mut present_grant_count = 0usize;
        let mut grant_overflow = false;
        if (board_flags & crate::board_view::RULE_GRANT_DONOR) != 0
            && !catalog.grant_donor_defs.is_empty()
        {
            for entity in board.entities_in_zone_mask(catalog.grant_donor_zone_mask) {
                if let Some(state) = world.entity(entity.entity)
                    && catalog.is_grant_donor(state.definition)
                    && !present_grant_defs[..present_grant_count].contains(&state.definition)
                {
                    if present_grant_count < present_grant_defs.len() {
                        present_grant_defs[present_grant_count] = state.definition;
                        present_grant_count += 1;
                    } else {
                        grant_overflow = true;
                        break;
                    }
                }
            }
        }
        let has_grant_donor = present_grant_count > 0 || grant_overflow;
        let inherit_trait = self.rules.symbols.trait_inherit_exhaust_abilities;
        let has_temp_grants = !self.facts.granted_activations.is_empty();
        let has_inherit_trait_on_board = inherit_trait.is_some()
            && (board_flags & crate::board_view::RULE_INHERIT_EXHAUST_TRAIT) != 0;
        let only_own_profiles = !has_grant_donor && !has_temp_grants && !has_inherit_trait_on_board;
        let priority = self.turn.priority();
        let allows_mask: u8 = u8::from(priority.allows(actor, Timing::Main))
            | (u8::from(priority.allows(actor, Timing::Action)) << 1)
            | (u8::from(priority.allows(actor, Timing::Reaction)) << 2);
        let req_act_bits = (if (allows_mask & 1) != 0 {
            crate::board_view::RULE_GEAR_ACT_MAIN
        } else {
            0
        }) | (if (allows_mask & 2) != 0 {
            crate::board_view::RULE_GEAR_ACT_ACTION
        } else {
            0
        }) | (if (allows_mask & 4) != 0 {
            crate::board_view::RULE_GEAR_ACT_REACTION
        } else {
            0
        });
        if only_own_profiles && (board_flags & req_act_bits) == 0 {
            return Ok(Vec::new());
        }
        let has_control_layer = board.has_control_layer();
        let has_copy_layer = board.has_copy_layer();
        // Collect entities from active zones (legend, bases, battlefields, bf_cards)
        // and sort by EntityId.0 to preserve exact world.entities() discovery order.
        let mut zone_buf = [ZoneId(0); 8];
        let mut zone_count = 0usize;
        let mut push_zone = |z: ZoneId| {
            if !zone_buf[..zone_count].contains(&z) {
                zone_buf[zone_count] = z;
                zone_count += 1;
            }
        };
        if let Some(z) = legend {
            push_zone(z);
        }
        if only_own_profiles && !has_control_layer {
            if let Some(z) = self.zones().owned(actor, SeatZone::Base) {
                push_zone(z);
            }
        } else {
            for seat_idx in 0..world.seat_count() {
                if let Some(seat) = SeatId::new(seat_idx)
                    && let Some(z) = self.zones().owned(seat, SeatZone::Base)
                {
                    push_zone(z);
                }
            }
        }
        for field in self.battlefield_control() {
            push_zone(field.site);
        }
        push_zone(self.zones().battlefield_cards);

        let mut stack_entities = [(
            EntityRef {
                entity: tcg_core::EntityId(0),
                incarnation: tcg_core::Incarnation(0),
            },
            CardDefId(0),
            0u8,
        ); 32];
        let mut stack_len = 0usize;
        let mut heap_entities: Option<Vec<(EntityRef, CardDefId, u8)>> = None;
        for &zone in &zone_buf[..zone_count] {
            for &id in world.members(zone).unwrap_or_default() {
                let Some(state) = world.entity(id) else {
                    continue;
                };
                if only_own_profiles && !has_control_layer && state.controller != actor {
                    continue;
                }
                if only_own_profiles
                    && !has_copy_layer
                    && (catalog.own_timing_mask(state.definition) & allows_mask) == 0
                {
                    continue;
                }
                let Some(source) = world.bind_entity(id) else {
                    continue;
                };
                let definition = if has_copy_layer {
                    let Some(def) = board.card_definition(source) else {
                        continue;
                    };
                    if only_own_profiles && (catalog.own_timing_mask(def) & allows_mask) == 0 {
                        continue;
                    }
                    def
                } else {
                    state.definition
                };
                if let Some(vec) = &mut heap_entities {
                    vec.push((source, definition, state.orientation));
                } else if stack_len < stack_entities.len() {
                    stack_entities[stack_len] = (source, definition, state.orientation);
                    stack_len += 1;
                } else {
                    let mut vec = Vec::with_capacity(64);
                    vec.extend_from_slice(&stack_entities);
                    vec.push((source, definition, state.orientation));
                    heap_entities = Some(vec);
                }
            }
        }
        let active_entities: &mut [(EntityRef, CardDefId, u8)] = match &mut heap_entities {
            Some(vec) => vec.as_mut_slice(),
            None => &mut stack_entities[..stack_len],
        };
        if active_entities.len() > 1 {
            active_entities.sort_unstable_by_key(|(source, _, _)| source.entity.0);
        }
        let pre_wave_three = crate::compat::packs::is_pre_wave_three(self.rules.pack_sha256);
        let has_restricted_credit = self
            .rules
            .deployment
            .legend_resources()
            .has_any_restricted_credit(&self.resources, actor);
        let rune_summary = std::cell::OnceCell::new();
        for &(source, definition, orientation) in active_entities.iter() {
            let own = catalog
                .profiles_for(definition)
                .iter()
                .filter(|profile| profile.providers.is_empty());
            let grants = has_grant_donor
                .then(|| {
                    catalog.grants.iter().filter_map(|&index| {
                        let profile = &catalog.profiles[index];
                        (grant_overflow
                            || present_grant_defs[..present_grant_count]
                                .contains(&profile.spec.card))
                        .then_some(profile)
                    })
                })
                .into_iter()
                .flatten();
            let temporary = has_temp_grants.then(|| {
                self.facts
                    .granted_activations
                    .iter()
                    .filter(move |(target, _)| *target == source)
                    .filter_map(|(_, slot)| catalog.profile_by_slot(*slot))
            });
            let inherited_profiles = if has_inherit_trait_on_board
                && inherit_trait.is_some_and(|id| board.has_self_trait_id(source, id))
            {
                catalog.profiles.as_slice()
            } else {
                &[]
            };
            let inherited = inherited_profiles.iter().filter(|profile| {
                profile.providers.is_empty()
                    && profile.spec.card != definition
                    && profile.exhausts_source()
            });
            for profile in own
                .chain(grants)
                .chain(temporary.into_iter().flatten())
                .chain(inherited)
            {
                if !priority.allows(actor, profile.timing)
                    || (profile.exhausts_source
                        && !profile.offers_exhaust_price
                        && profile.donor_filter.is_none()
                        && orientation != READY)
                    || self.rules.compat.hides(profile.caps.compat_hide)
                    || (profile.caps.hide_pre_wave_three && pre_wave_three)
                {
                    continue;
                }
                if let Some(plan) = self.gear_activation_plan_inner(
                    &board,
                    actor,
                    source,
                    profile,
                    ActivationElection::default(),
                    true,
                    Some((&rune_summary, has_restricted_credit)),
                )? {
                    options.push(plan.option);
                }
            }
        }
        Ok(options)
    }

    pub(super) fn available_activation_attempt(
        &self,
        board: &BoardView<'_, '_>,
        source: EntityRef,
        actor: SeatId,
        profile: &Profile<'_>,
    ) -> Result<Option<UsageAttempt>> {
        let Some(limit) = profile.spec.usage_limit else {
            return Ok(None);
        };
        let slot = u32::from(profile.slot);
        let original = self.attachment_copy_ability(source, slot);
        let copies = board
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
        board: &BoardView<'_, '_>,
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
                .rules
                .symbols
                .trait_inherit_exhaust_abilities
                .is_some_and(|id| board.has_self_trait_id(source, id))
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
        board: &BoardView<'_, '_>,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
        election: ActivationElection,
    ) -> Result<Option<ActivationPlan>> {
        self.gear_activation_plan_inner(board, actor, source, profile, election, false, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gear_activation_plan_inner(
        &self,
        board: &BoardView<'_, '_>,
        actor: SeatId,
        source: EntityRef,
        profile: &Profile<'_>,
        election: ActivationElection,
        discover_only: bool,
        rune_cache: Option<(&std::cell::OnceCell<crate::resources::RuneSummary>, bool)>,
    ) -> Result<Option<ActivationPlan>> {
        let spec = &profile.spec;
        if (!election.weaponmaster && !self.turn.priority().allows(actor, profile.timing))
            || (profile.caps.showdown_recall && self.turn.active() != actor)
        {
            return Ok(None);
        }
        if profile.providers.is_empty() && board.controller(source) != Some(actor) {
            return Ok(None);
        }
        if profile.exhausts_source
            && !profile.offers_exhaust_price
            && profile.donor_filter.is_none()
            && self
                .entry
                .world
                .resolve_entity(source)
                .is_none_or(|state| state.orientation != READY)
        {
            return Ok(None);
        }
        let source_def = board.card_definition(source);
        let is_temp_granted = !self.facts.granted_activations.is_empty()
            && self
                .facts
                .granted_activations
                .contains(&(source, profile.slot));
        let inherited = if (source_def != Some(spec.card) || !profile.providers.is_empty())
            && !is_temp_granted
        {
            self.inherited_provider(board, source, actor, profile)?
        } else {
            None
        };
        if inherited.is_none()
            && !board
                .entity_zone(source)
                .and_then(|zone| board.zone_kind(zone))
                .is_some_and(|kind| {
                    if kind < 128 {
                        (profile.active_zone_mask & (1u128 << kind)) != 0
                    } else {
                        spec.active_zones.iter().any(|zone| zone.id == kind)
                    }
                })
        {
            return Ok(None);
        }
        if profile.providers.is_empty() {
            if inherited.is_none() && source_def != Some(spec.card) && !is_temp_granted {
                return Ok(None);
            }
        } else if inherited.is_none() {
            // Re-read the live providers on announcement too. A granted ability
            // uses the recipient as its source even after its provider leaves.
            let mut authorized = false;
            for donor in
                board.entities_in_zone_mask(self.rules.gear_activations.grant_donor_zone_mask)
            {
                if self
                    .world()
                    .entity(donor.entity)
                    .is_some_and(|state| state.definition == spec.card)
                {
                    for rule in &profile.providers {
                        if rule.applies_to_actor(board, donor, source, actor)? {
                            authorized = true;
                            break;
                        }
                    }
                    if authorized {
                        break;
                    }
                }
            }
            if !authorized {
                return Ok(None);
            }
        }
        let owned_targets;
        let targets: &TargetBindings =
            if let Some((target, host)) = spec.targets.first().zip(election.host) {
                owned_targets = TargetBindings::from([(target.bind.index, vec![host])]);
                &owned_targets
            } else {
                &EMPTY_TARGETS
            };
        let mut registers = Bindings::new();
        let eval = EvalContext {
            pack: self.pack,
            program: spec.program(),
            host: board,
            actor,
            source,
            registers: &EMPTY_BINDINGS,
            inputs: &EMPTY_BINDINGS,
            targets,
        };
        if spec.usage_limit.is_some()
            && self
                .available_activation_attempt(board, source, actor, profile)?
                .is_none()
        {
            return Ok(None);
        }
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
        // A variable fee can be quoted only after binding its declared target.
        // Discovery advertises the least payable price, never a fictitious zero.
        if election.host.is_none() && profile.target_priced {
            let mut best: Option<ActivationPlan> = None;
            let mut err: Option<Box<dyn Error + Send + Sync>> = None;
            board.visit_entities(profile.target_zone_mask, true, &mut |host| {
                if !self.activation_target_in_scope(board, profile.caps, source, host) {
                    return true;
                }
                match spec.targets[0]
                    .matches_announcement(&eval, host)
                    .map_err(VmError::from)
                {
                    Ok(true) => {}
                    Ok(false) => return true,
                    Err(e) => {
                        err = Some(e.into());
                        return false;
                    }
                }
                match self.gear_activation_plan_inner(
                    board,
                    actor,
                    source,
                    profile,
                    ActivationElection {
                        host: Some(host),
                        ..election
                    },
                    discover_only,
                    rune_cache,
                ) {
                    Ok(Some(plan))
                        if best
                            .as_ref()
                            .is_none_or(|old| old.option.energy > plan.option.energy) =>
                    {
                        best = Some(plan);
                    }
                    Ok(_) => {}
                    Err(e) => {
                        err = Some(e);
                        return false;
                    }
                }
                true
            });
            if let Some(e) = err {
                return Err(e);
            }
            return Ok(best);
        }
        let defer_single_target = discover_only
            && !profile.caps.is_orient_group
            && !profile.offers_exhaust_price
            && !profile.caps.is_empower_self
            && election.discounted.is_none()
            && spec.targets.len() == 1;
        if profile.caps.is_orient_group {
            // RB-OURS-002 / CR 355.8. The two-object version requires two
            // distinct legal targets and enough Power for the entire group.
            if self
                .orientation_candidates(actor, source, profile)?
                .is_empty()
            {
                return Ok(None);
            }
        } else if !defer_single_target && let [target] = spec.targets.as_slice() {
            let mut found = false;
            board.visit_entities(profile.target_zone_mask, false, &mut |entity| {
                if self.activation_target_in_scope(board, profile.caps, source, entity)
                    && target.matches_announcement(&eval, entity).unwrap_or(false)
                    && (board.controller(entity) == Some(actor)
                        || self
                            .keyword_activation_tax(actor, entity)
                            .is_ok_and(|tax| tax.is_some()))
                {
                    found = true;
                    return false;
                }
                true
            });
            if !found {
                return Ok(None);
            }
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
                        power = Some((amount, crate::resources::DomainList::single(domain)));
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
                        .collect::<Option<crate::resources::DomainList>>();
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
                    let filter_mask = profile.destroy_cost_zone_mask;
                    let mut candidates = Vec::new();
                    let mut err: Option<VmError> = None;
                    board.visit_entities(filter_mask, !discover_only, &mut |object| {
                        if board.controller(object) == Some(actor) {
                            match eval.filter(filter, object) {
                                Ok(true) => {
                                    candidates.push(object);
                                    if discover_only {
                                        return false;
                                    }
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    err = Some(e.into());
                                    return false;
                                }
                            }
                        }
                        true
                    });
                    if let Some(e) = err {
                        return Err(e.into());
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
            let board_mask = self
                .rules
                .symbols
                .zone_base
                .filter(|&k| k < 128)
                .map_or(0u128, |k| 1u128 << k)
                | self
                    .rules
                    .symbols
                    .zone_battlefield
                    .filter(|&k| k < 128)
                    .map_or(0u128, |k| 1u128 << k);
            let donor_mask = if board_mask != 0 {
                board_mask
            } else {
                u128::MAX
            };
            let mut candidates = Vec::new();
            let mut err: Option<VmError> = None;
            board.visit_entities(donor_mask, !discover_only, &mut |donor| {
                if (exhaust.is_none() || donor != source)
                    && board.controller(donor) == Some(actor)
                    && board
                        .entity_zone(donor)
                        .is_some_and(|zone| self.is_board_zone(zone))
                    && self
                        .world()
                        .resolve_entity(donor)
                        .is_some_and(|state| state.orientation == READY)
                {
                    match eval.filter(filter, donor) {
                        Ok(true) => {
                            candidates.push(donor);
                            if discover_only
                                && profile.caps.move_route != ActivationMoveRoute::DistinctDonor
                            {
                                return false;
                            }
                        }
                        Ok(false) => {}
                        Err(e) => {
                            err = Some(e.into());
                            return false;
                        }
                    }
                }
                true
            });
            if let Some(e) = err {
                return Err(e.into());
            }
            if candidates.is_empty() {
                return Ok(None);
            }
            if profile.caps.move_route == ActivationMoveRoute::DistinctDonor {
                let mut found_distinct = false;
                board.visit_entities(profile.target_zone_mask, false, &mut |unit| {
                    if candidates.iter().any(|&donor| donor != unit)
                        && spec.targets[0]
                            .matches_announcement(&eval, unit)
                            .unwrap_or(false)
                    {
                        found_distinct = true;
                        return false;
                    }
                    true
                });
                if !found_distinct {
                    return Ok(None);
                }
            }
            Some(ActivationExhaust { filter, candidates })
        } else {
            None
        };
        let energy = energy.unwrap_or(0);
        let energy = if energy > 0 && !election.weaponmaster {
            energy.saturating_sub(board.first_activation_rebate(actor, source)?)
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
            board.empower_cost_rebates(actor, source)
        } else {
            0
        };
        let purpose = if board.has_card_type(
            source,
            self.rules.symbols.card_type_gear.unwrap_or(u32::MAX),
        ) == Some(true)
        {
            SpendPurpose::GearAbility
        } else if board.has_card_type(
            source,
            self.rules.symbols.card_type_unit.unwrap_or(u32::MAX),
        ) == Some(true)
        {
            SpendPurpose::UnitAbility
        } else {
            SpendPurpose::Other
        };
        let spend_ctx = SpendContext::from_priority(purpose, self.turn.priority());
        if discover_only && reducers == 0 && election.discounted.is_none() {
            let price_power = power_amount.saturating_sub(weaponmaster_discount);
            let cost = BoxCost {
                energy,
                power: power.as_ref().filter(|_| price_power != 0).map_or(
                    PowerRequirement::None,
                    |&(_, domains)| PowerRequirement::OneOf {
                        amount: price_power,
                        domains,
                    },
                ),
            };
            let affordable = if let Some((cell, false)) = rune_cache {
                cell.get_or_init(|| {
                    crate::resources::RuneSummary::read(
                        &self.rules.runes,
                        &self.entry.world,
                        &self.resources,
                        actor,
                    )
                })
                .can_afford(&cost, 0)
            } else {
                self.rules.deployment.legend_resources().can_afford_box_for(
                    &self.rules.runes,
                    &self.entry.world,
                    &self.resources,
                    actor,
                    &cost,
                    spend_ctx,
                )
            };
            let ok = if affordable {
                true
            } else if election.host.is_none() && profile.offers_exhaust_price {
                let Some(hosts) = spec.targets.first() else {
                    return Ok(None);
                };
                let mut legal_exhaust = false;
                let mut err: Option<Box<dyn Error + Send + Sync>> = None;
                board.visit_entities(profile.target_zone_mask, false, &mut |host| {
                    match hosts
                        .matches_announcement(&eval, host)
                        .map_err(VmError::from)
                    {
                        Ok(true) => {}
                        Ok(false) => return true,
                        Err(e) => {
                            err = Some(e.into());
                            return false;
                        }
                    }
                    for payer in self.ready_equip_payers(actor) {
                        match self.gear_activation_plan_inner(
                            board,
                            actor,
                            source,
                            profile,
                            ActivationElection {
                                host: Some(host),
                                equipment: Some(EquipPrice::Exhaust(payer)),
                                ..election
                            },
                            true,
                            rune_cache,
                        ) {
                            Ok(Some(_)) => {
                                legal_exhaust = true;
                                return false;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                err = Some(e);
                                return false;
                            }
                        }
                    }
                    true
                });
                if let Some(e) = err {
                    return Err(e);
                }
                legal_exhaust
            } else {
                false
            };
            if !ok {
                return Ok(None);
            }
            if defer_single_target && let [target] = spec.targets.as_slice() {
                let mut found = false;
                board.visit_entities(profile.target_zone_mask, false, &mut |entity| {
                    if self.activation_target_in_scope(board, profile.caps, source, entity)
                        && target.matches_announcement(&eval, entity).unwrap_or(false)
                        && (board.controller(entity) == Some(actor)
                            || self
                                .keyword_activation_tax(actor, entity)
                                .is_ok_and(|tax| tax.is_some()))
                    {
                        found = true;
                        return false;
                    }
                    true
                });
                if !found {
                    return Ok(None);
                }
            }
            return Ok(Some(ActivationPlan {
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
                    grant: tcg_core::play::PlayGrant {
                        origin_kinds: Vec::new(),
                        timing: 0,
                        delivery: tcg_core::play::Delivery::DeferredInPlace,
                    },
                    modes: Vec::new(),
                    targets: Vec::new(),
                    costs: play::CostBundle::default(),
                },
                choices: None,
                card_cost: None,
                exhaust: None,
            }));
        }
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
                    |&(_, domains)| PowerRequirement::OneOf {
                        amount: price.power,
                        domains,
                    },
                ),
            };
            if let Some(costs) = self.rules.deployment.legend_resources().quote_box(
                &self.rules.runes,
                &self.entry.world,
                &self.resources,
                actor,
                &cost,
                spend_ctx,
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
        self.rules
            .gear_activations
            .profile_by_slot(choice.slot)
            .is_some_and(|p| p.caps.move_route == ActivationMoveRoute::DistinctDonor)
    }

    pub(in crate::duel) fn activation_exhaust_donors(
        &self,
        choice: GearActivationOption,
    ) -> Result<Option<Vec<EntityRef>>> {
        let profile = self
            .rules
            .gear_activations
            .profile_by_slot(choice.slot)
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
            .profile_by_slot(choice.slot)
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

    pub(in crate::duel) fn activation_selection_details(
        &self,
        choice: GearActivationOption,
    ) -> Result<ActivationSelectionDetails> {
        let profile = self
            .rules
            .gear_activations
            .profile_by_slot(choice.slot)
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
        Ok((
            plan.choices,
            plan.exhaust.map(|payment| payment.candidates),
            plan.card_cost,
        ))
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
            .profile_by_slot(activation.slot)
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
        self.rules
            .gear_activations
            .profile_by_slot(choice.slot)
            .is_some_and(|profile| {
                profile.caps.move_route == ActivationMoveRoute::RelocateFromLegend
            })
            && self.entity_zone(target) == self.zones().owned(choice.actor, SeatZone::Base)
    }

    pub(in crate::duel) fn activation_uses_pair(&self, choice: GearActivationOption) -> bool {
        self.rules
            .gear_activations
            .profile_by_slot(choice.slot)
            .is_some_and(|profile| {
                profile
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
        let Some(profile) = self.rules.gear_activations.profile_by_slot(activation.slot) else {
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
            .profile_by_slot(choice.slot)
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
        let mut candidates = Vec::new();
        let mut target_err: Option<VmError> = None;
        board.visit_entities(profile.target_zone_mask, true, &mut |entity| {
            if !self.activation_target_in_scope(&board, profile.caps, choice.source, entity) {
                return true;
            }
            match target.matches_announcement(&eval, entity) {
                Ok(true) => candidates.push(entity),
                Ok(false) => {}
                Err(error) => {
                    target_err = Some(VmError::from(error));
                    return false;
                }
            }
            true
        });
        if let Some(error) = target_err {
            return Err(error.into());
        }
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
        let deflect = self.rules.symbols.kw_deflect;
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
        if let Some(profile) = self.rules.gear_activations.profile_by_slot(choice.slot) {
            if target_priced(profile) {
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
            if !profile.spec.targets.is_empty() {
                return self
                    .keyword_activation_tax(choice.actor, target)?
                    .map(|(amount, _)| amount)
                    .ok_or(BallotError::InvalidOption.into());
            }
        }
        Ok(0)
    }

    pub(super) fn ready_equip_payers(&self, actor: SeatId) -> impl Iterator<Item = EntityRef> + '_ {
        let base = self.zones().owned(actor, SeatZone::Base);
        let fields = self.battlefield_control();
        let mut zones = [ZoneId(0); 4];
        let mut count = 0usize;
        if let Some(z) = base {
            zones[count] = z;
            count += 1;
        }
        for field in fields {
            zones[count] = field.site;
            count += 1;
        }
        let mut units = Vec::new();
        for &zone in &zones[..count] {
            for &id in self.world().members(zone).unwrap_or_default() {
                if let Some(state) = self.world().entity(id)
                    && state.orientation == READY
                {
                    let unit = EntityRef {
                        entity: id,
                        incarnation: state.incarnation,
                    };
                    if self.controller(unit) == Some(actor) {
                        units.push(unit);
                    }
                }
            }
        }
        units.sort_unstable_by_key(|u| u.entity.0);
        units.into_iter()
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
            .profile_by_slot(choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        if !profile.offers_exhaust_price {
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
            .profile_by_slot(choice.slot)
            .ok_or(BallotError::StaleRequest)?;
        Ok(profile.offers_exhaust_price)
    }
}
