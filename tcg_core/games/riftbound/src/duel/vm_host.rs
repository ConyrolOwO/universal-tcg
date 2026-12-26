//! IR 虚拟机宿主实现（ExprHost / VmHost）与方言算子分派。

use super::*;

macro_rules! delegate_view {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {
        $(fn $name(&self, $($arg: $ty),*) -> $ret { self.view().$name($($arg),*) })*
    };
}

impl<R: RngSource + Clone> ExprHost for Duel<'_, R> {
    fn associated_zone(&self, relation: u32, entity: EntityRef) -> Option<ZoneId> {
        if self.rules.symbols.rel_declared_move_destination == Some(relation) {
            let entry = self.turn.priority().chain().last()?;
            if self.turn.priority().window() != Window::Resolving(entry.id) {
                return None;
            }
            return match &entry.payload {
                Item::Activation(ability) if ability.paid.source == entity => {
                    ability.source_destination
                }
                Item::Activation(ability) if ability.declared.contains(&entity) => {
                    ability.move_destination
                }
                Item::Trigger { prepared, declared } if declared.contains(&entity) => {
                    prepared.move_destination
                }
                _ => None,
            };
        }
        self.view().associated_zone(relation, entity)
    }

    fn active_player(&self) -> Option<SeatId> {
        Some(self.turn.active())
    }

    fn counter_at_snapshot(&self, snapshot: &LkiSnapshot, counter: u32) -> Option<i32> {
        if self.rules.symbols.ctr_in_combat == Some(counter) {
            return Some(i32::from(self.was_combat_member(snapshot)));
        }
        self.view().counter_at_snapshot(snapshot, counter)
    }

    fn visit_entities(
        &self,
        zone_kind_mask: u128,
        ordered: bool,
        visit: &mut dyn FnMut(EntityRef) -> bool,
    ) {
        self.view().visit_entities(zone_kind_mask, ordered, visit);
    }

    fn visit_zone_members(
        &self,
        zone: ZoneId,
        visit: &mut dyn FnMut(EntityRef) -> bool,
    ) -> Option<()> {
        self.view().visit_zone_members(zone, visit)
    }

    delegate_view! {
        fn entities() -> Vec<EntityRef>;
        fn is_live(entity: EntityRef) -> bool;
        fn same_allocation(candidate: EntityRef, earlier: EntityRef) -> bool;
        fn card_definition(entity: EntityRef) -> Option<CardDefId>;
        fn entity_zone(entity: EntityRef) -> Option<ZoneId>;
        fn zone(kind: u32, owner: Option<SeatId>) -> Option<ZoneId>;
        fn zone_kind(zone: ZoneId) -> Option<u32>;
        fn orientation(entity: EntityRef) -> Option<tcg_ir::vm::Orientation>;
        fn zone_members(zone: ZoneId) -> Option<Vec<EntityRef>>;
        fn owner(entity: EntityRef) -> Option<SeatId>;
        fn controller(entity: EntityRef) -> Option<SeatId>;
        fn allows_target(actor: SeatId, source: EntityRef, target: EntityRef) -> bool;
        fn controlled_by(entity: EntityRef, player: SeatId) -> Option<bool>;
        fn opponent(player: SeatId) -> Option<SeatId>;
        fn derived_stat(entity: EntityRef, stat: u32) -> Option<i32>;
        fn counter(entity: EntityRef, counter: u32) -> Option<i32>;
        fn resource_amount(player: SeatId, resource: u32) -> Option<u32>;
        fn player_metric(player: SeatId, metric: u32) -> Option<i32>;
        fn entity_event_this_turn(entity: EntityRef, event: u32) -> Option<bool>;
        fn has_player_history(player: SeatId, history: u32, excluding: EntityRef) -> Option<bool>;
        fn moved_this_turn(entity: EntityRef) -> Option<bool>;
        fn is_token(entity: EntityRef) -> Option<bool>;
        fn has_card_type(entity: EntityRef, kind: u32) -> Option<bool>;
        fn has_trait(entity: EntityRef, kind: u32) -> Option<bool>;
        fn has_keyword(entity: EntityRef, kind: u32) -> Option<bool>;
        fn related(relation: u32, from: EntityRef, to: EntityRef) -> Option<bool>;
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    /// Take actual physical Main Deck cards using the same Burn Out path as turn draw.
    pub(super) fn take_cards(
        &mut self,
        player: SeatId,
        action: DeckAction,
        count: u32,
    ) -> Result<VmOutcome> {
        let opponent = self
            .view()
            .opponent(player)
            .ok_or(MatchError::Window(self.turn.priority().window()))?;
        let prevent_burn_out_points = self.prevents_point_gain(opponent);
        let outcome = main_deck::take(
            &mut self.entry.world,
            self.turn.scores_mut(),
            &mut self.entry.rng,
            self.entry.zones,
            DeckRequest {
                player,
                action,
                count,
                check_victory_after: false,
                victory_threshold: self.threshold,
                prevent_burn_out_points,
            },
        )?;
        let zone = self.entry.zones.owned(
            player,
            match action {
                DeckAction::Draw => SeatZone::Hand,
                DeckAction::Burn => SeatZone::Trash,
            },
        );
        let result = applied(outcome.count as i32, zone);
        self.terminal_after_effect = outcome.winner.or(self.terminal_after_effect);
        self.record_deck_outcome(outcome)?;
        Ok(result)
    }

    pub(super) fn gain_resources(
        &mut self,
        player: SeatId,
        resource: u32,
        count: i32,
    ) -> Result<VmOutcome> {
        if player.index() >= self.entry.world.seat_count() {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        }
        let id =
            ResourceId(u8::try_from(resource).map_err(|_| MatchError::MissingSymbol("resource"))?);
        let amount = self
            .resources
            .amount(player, id)
            .ok_or(MatchError::MissingSymbol("resource"))?;
        let next = amount
            .checked_add_signed(count)
            .ok_or(MatchError::MissingSymbol("resource balance"))?;
        self.resources.set(player, id, next)?;
        if count > 0 && Some(resource) == self.rules.symbols.res_experience {
            self.turn.history_mut().record_experience(player, count)?;
        }
        Ok(applied(count, None))
    }

    pub(super) fn native_orientation(orientation: tcg_ir::vm::Orientation) -> Result<u8> {
        use tcg_ir::vm::Orientation;
        match orientation {
            Orientation::Ready => Ok(crate::setup::READY),
            Orientation::Exhausted => Ok(crate::turn::EXHAUSTED),
            _ => Err(MatchError::MissingSymbol("orientation").into()),
        }
    }

    pub(super) fn set_orientations(
        &mut self,
        actor: SeatId,
        targets: &[EntityRef],
        orientation: tcg_ir::vm::Orientation,
    ) -> Result<VmOutcome> {
        let next = Self::native_orientation(orientation)?;
        let changes = targets
            .iter()
            .filter_map(|&target| {
                if next == READY && self.view().prevents_effect_ready(target) {
                    return None;
                }
                self.entry
                    .world
                    .resolve_entity(target)
                    .filter(|state| state.orientation != next)
                    .map(|_| target)
            })
            .collect::<Vec<_>>();
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        for &target in &changes {
            if let Err(error) = world.set_orientation(target.entity, next) {
                world.rollback(mark)?;
                return Err(error.into());
            }
        }
        world.commit(mark)?;
        if next == crate::turn::EXHAUSTED {
            self.capture_exhaust_batch(actor, changes.iter().copied())?;
        }
        for &target in &changes {
            self.capture_orientation_change(actor, target)?;
        }
        Ok(applied(changes.len() as i32, None))
    }

    pub(super) fn return_to_owners(
        &mut self,
        actor: SeatId,
        targets: &[EntityRef],
        zone_kind: u32,
    ) -> Result<VmOutcome> {
        self.place_with_owners(actor, targets, zone_kind, None)
    }

    pub(super) fn place_with_owners(
        &mut self,
        actor: SeatId,
        targets: &[EntityRef],
        zone_kind: u32,
        placement: Option<tcg_ir::vm::Placement>,
    ) -> Result<VmOutcome> {
        let world = &self.entry.world;
        let view = self.view();
        let recycle = self.rules.symbols.zone_deck == Some(zone_kind);
        // CR 186.1。回手作为费用时仍算一次完整移区，衍生物到手后立即消失。
        // 保留历史包原有的手牌投影及移动轨迹。
        let return_to_hand = self.rules.symbols.zone_hand == Some(zone_kind)
            && !crate::compat::packs::is_pre_wave_three(self.rules.pack_sha256);
        let mut moves = targets
            .iter()
            .filter_map(|&card| {
                world.resolve_entity(card).map(|entity| {
                    let destination = (0..world.zone_count())
                        .map(ZoneId)
                        .find(|&zone| {
                            world.zone(zone).is_some_and(|spec| {
                                spec.owner == Some(entity.owner)
                                    && u32::from(spec.kind) == zone_kind
                            })
                        })
                        .ok_or(MatchError::MissingSymbol("owner exit zone"))?;
                    let location = world
                        .locate(card.entity)
                        .ok_or(WorldError::NoEntity(card.entity))?;
                    let before =
                        if self.is_board_zone(location.zone) && !self.is_board_zone(destination) {
                            Some(LkiSnapshot {
                                entity: card,
                                state: *entity,
                                location,
                                derived: view.effective(card),
                            })
                        } else {
                            None
                        };
                    // Banish/replay effects perform their own printed-token cleanup.
                    let retire = before.is_some()
                        && (self.facts.is_copied_token(card)
                            || ((recycle || return_to_hand) && view.is_token(card) == Some(true)));
                    Ok((card, entity.owner, destination, before, retire))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Each owner recycles their simultaneous Main Deck cards in random
        // order (417.5). Tokens never reach a deck. Rune order is chosen.
        let mut rng = self.entry.rng.clone();
        if moves.len() > 1 && recycle {
            moves.sort_by_key(|entry| (entry.4, entry.1));
            for group in moves.chunk_by_mut(|a, b| a.1 == b.1 && a.4 == b.4) {
                if !group[0].4 {
                    tcg_core::random::shuffle(group, &mut rng)?;
                }
            }
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let result = (|| {
            for &(card, owner, zone, before, retire) in &moves {
                if retire && !return_to_hand {
                    world.retire_entity(card)?;
                    continue;
                }
                let same_zone = world
                    .locate(card.entity)
                    .is_some_and(|location| location.zone == zone);
                let len = world.members(zone).ok_or(WorldError::NoZone(zone))?.len() as u16;
                let slot = if placement == Some(tcg_ir::vm::Placement::Top) {
                    0
                } else if same_zone {
                    len.saturating_sub(1)
                } else {
                    len
                };
                world.move_entity(
                    card.entity,
                    Location { zone, slot },
                    IncarnationChange::Advance,
                )?;
                if retire {
                    let arrived = world
                        .bind_entity(card.entity)
                        .ok_or(WorldError::NoEntity(card.entity))?;
                    world.retire_entity(arrived)?;
                    continue;
                }
                world.set_controller(card.entity, owner)?;
                if before.is_some() {
                    world.set_orientation(card.entity, READY)?;
                }
            }
            Ok::<_, WorldError>(())
        })();
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        self.entry.rng = rng;
        self.facts.retain_live(world);
        for &(card, _, destination, before, _) in &moves {
            if let Some(before) = before {
                let target_controller = before
                    .derived
                    .map_or(before.state.controller, |state| state.controller);
                let answer_kind = self
                    .causal
                    .active
                    .and_then(|active| active.intent_name)
                    .unwrap_or("move_to_owner");
                self.observe_causal_answer(
                    answer_kind,
                    None,
                    before.entity,
                    before.card_definition(),
                    target_controller,
                );
                if recycle {
                    self.observe_board_departure(before.location.zone, destination, None)?;
                }
                self.capture_board_exit(actor, before, destination)?;
            } else {
                self.capture_owned_banish(actor, card, destination)?;
            }
        }
        // Explicit positioning on top/bottom is not a recycle. A simultaneous
        // group can include cards belonging to both players and retiring tokens.
        if recycle && placement.is_none() {
            for owner in (0..self.entry.world.seat_count()).filter_map(SeatId::new) {
                if moves.iter().any(|entry| entry.1 == owner && !entry.4) {
                    self.capture_card_recycle(owner)?;
                }
            }
        }
        let destination = moves
            .first()
            .map(|entry| entry.2)
            .filter(|&zone| moves.iter().all(|entry| entry.2 == zone));
        Ok(applied(moves.len() as i32, destination))
    }

    pub(super) fn channel_from_effect(
        &mut self,
        player: SeatId,
        from: ZoneId,
        to: ZoneId,
        count: u32,
        orientation: tcg_ir::vm::Orientation,
    ) -> Result<VmOutcome> {
        if self.entry.zones.owned(player, SeatZone::RuneDeck) != Some(from)
            || self.entry.zones.owned(player, SeatZone::Runes) != Some(to)
        {
            return Err(MatchError::MissingSymbol("rune channel zones").into());
        }
        let orientation = Self::native_orientation(orientation)?;
        let bonus = if count > 0 {
            usize::from(self.view().extra_exhausted_runes(player))
        } else {
            0
        };
        let world = &mut self.entry.world;
        let available = world.members(from).ok_or(WorldError::NoZone(from))?;
        // Only the requested runes count for follow-up conditions. All
        // replacements share the same transaction and consume the next runes.
        let original = available.len().min(count as usize);
        let objects = available[..available.len().min(original + bonus)].to_vec();
        let bottom = world.members(to).ok_or(WorldError::NoZone(to))?.len();
        let mark = world.begin()?;
        let result = (|| {
            for (index, &entity) in objects.iter().enumerate() {
                world.set_orientation(
                    entity,
                    if index < original {
                        orientation
                    } else {
                        crate::turn::EXHAUSTED
                    },
                )?;
                world.move_entity(
                    entity,
                    Location {
                        zone: to,
                        slot: (bottom + index) as u16,
                    },
                    IncarnationChange::Advance,
                )?;
            }
            Ok::<_, WorldError>(())
        })();
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        Ok(applied(original as i32, Some(to)))
    }
}

impl<R: RngSource + Clone> tcg_ir::vm::VmHost for Duel<'_, R> {
    fn start_dialect(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[tcg_ir::vm::Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let active = self.make_active_cause(origin, None);
        let step = self.with_active_cause(Some(active), |this| {
            this.start_dialect_inner(origin, op, arguments)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_dialect = Some(active);
        }
        Ok(step)
    }

    fn resume_dialect(
        &mut self,
        origin: Origin,
        op: u16,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let active = self
            .causal
            .pending_dialect
            .take()
            .filter(|p| p.cause.source == origin.source && p.cause.chain_item == origin.chain_item)
            .unwrap_or_else(|| self.make_active_cause(origin, None));
        let step = self.with_active_cause(Some(active), |this| {
            this.resume_dialect_inner(origin, op, payload, answer)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_dialect = Some(active);
        }
        Ok(step)
    }

    fn register_trigger(
        &mut self,
        request: tcg_ir::vm::TriggerRequest,
    ) -> std::result::Result<(), VmError> {
        let schedule = request.schedule;
        if matches!(
            schedule,
            tcg_ir::vm::TriggerSchedule::Delayed { .. }
                | tcg_ir::vm::TriggerSchedule::DelayedWithSubject { .. }
        ) {
            self.register_delayed(request)
        } else {
            self.register_reflexive(request)
        }
    }

    fn offer_play(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        self.offer_scoped_spell(request)
            .map_err(|error| VmError::HostFailure(error.to_string()))
    }

    fn offer_play_with_bindings(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
        registers: &tcg_ir::vm::Bindings,
        inputs: &tcg_ir::vm::Bindings,
        targets: &tcg_ir::vm::TargetBindings,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let grant = tcg_ir::play_spec::read_inline_play_grant(self.pack, request.grant)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        if matches!(
            grant.duration,
            tcg_ir::play_spec::GrantDurationRef::UntilEndOfNextTurn
        ) {
            use tcg_ir::play_spec::{CostOverrideRef, TimingRef};
            let actor = request.player;
            if request.origin.actor != actor
                || !request.optional
                || !matches!(grant.origin_zones.as_slice(), [zone] if zone.name=="banish")
                || !matches!(grant.timing, TimingRef::Inherit)
                || !matches!(grant.cost_override, CostOverrideRef::Base)
                || grant.condition.is_some()
                || grant.exit_replacement.is_some()
            {
                return Err(VmError::InvalidChoice);
            }
            let zone = self
                .zones()
                .owned(actor, SeatZone::Banish)
                .ok_or(VmError::InvalidChoice)?;
            let filter = grant.target_filter.ok_or(VmError::InvalidChoice)?;
            let view = self.view();
            let eval = tcg_ir::eval::EvalContext {
                actor,
                source: request.origin.source,
                host: &view,
                pack: self.pack,
                program: tcg_ir::RuleProgram::new(self.pack, request.grant.slot)?,
                registers,
                inputs,
                targets,
            };
            let mut allowed = Vec::new();
            for card in self.zone_members(zone).unwrap_or_default() {
                if eval.filter(filter.index, card)? {
                    allowed.push(card);
                }
            }
            let result = applied(allowed.len() as i32, Some(zone));
            for card in allowed {
                self.facts.play_permissions.insert((actor, card));
            }
            return Ok(HostStep::Complete(result));
        }
        if matches!(grant.origin_zones.as_slice(), [zone] if matches!(zone.name, "banish" | "trash"))
            && matches!(
                grant.duration,
                tcg_ir::play_spec::GrantDurationRef::OneShotImmediate
            )
        {
            return self
                .queue_zone_play(request, grant, registers, inputs, targets)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        // A discounted trash spell carries its own exit replacement. Preserve
        // that grant for the spell pipeline, including target and payment checks.
        if matches!(grant.origin_zones.as_slice(), [zone] if zone.name == "hand"
            || zone.name == "deck"
            || (matches!(zone.name, "trash" | "banish")
                && grant.exit_replacement.is_none()
                && matches!(grant.cost_override, tcg_ir::play_spec::CostOverrideRef::Discount(_) | tcg_ir::play_spec::CostOverrideRef::Free)))
            && !(matches!(grant.origin_zones.as_slice(), [zone] if zone.name == "banish")
                && matches!(
                    grant.cost_override,
                    tcg_ir::play_spec::CostOverrideRef::Free
                ))
        {
            self.offer_filtered_unit(request, grant, registers, inputs, targets)
                .map_err(|error| VmError::HostFailure(error.to_string()))
        } else if matches!(grant.origin_zones.as_slice(), [zone] if zone.name == "banish")
            && matches!(
                grant.cost_override,
                tcg_ir::play_spec::CostOverrideRef::Free
            )
        {
            self.offer_bound_units(request, grant, registers, inputs, targets)
                .map_err(|error| VmError::HostFailure(error.to_string()))
        } else {
            self.offer_play(request)
        }
    }

    fn resume_play(
        &mut self,
        request: tcg_ir::vm::OfferPlayRequest,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if payload == instructed_units::SELECT_UNIT {
            let count =
                i32::from(matches!(answer, ChoiceAnswer::Entities(cards) if !cards.is_empty()));
            return match self.resume_instructed_unit(request.origin, payload, answer)? {
                HostStep::Complete(()) => Ok(HostStep::Complete(applied(count, None))),
                HostStep::NeedChoice { request, payload } => {
                    Ok(HostStep::NeedChoice { request, payload })
                }
            };
        }
        self.resume_scoped_spell(request.origin, payload, answer)
            .map_err(|error| VmError::HostFailure(error.to_string()))?
            .ok_or(VmError::InvalidChoice)
    }

    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        self.dispatch_inspection(origin, intent, None)
    }

    fn replaces_revealed_prefixes(&self) -> bool {
        true
    }

    fn emit_prefix(
        &mut self,
        origin: Origin,
        intent: VmIntent,
        prefix: tcg_ir::vm::RevealPrefix,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        self.dispatch_inspection(origin, intent, Some(prefix))
    }

    fn take_reveal_result(&mut self) -> Option<(u32, Vec<EntityRef>)> {
        self.reveal_result.take()
    }

    fn resume_intent(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let active = self
            .causal
            .pending_vm_intent
            .take()
            .filter(|p| p.cause.source == origin.source && p.cause.chain_item == origin.chain_item)
            .unwrap_or_else(|| self.make_active_cause(origin, None));
        let step = self.with_active_cause(Some(active), |this| {
            this.resume_intent_inner(origin, payload, answer)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_vm_intent = Some(active);
        }
        Ok(step)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn dispatch_inspection(
        &mut self,
        origin: Origin,
        intent: VmIntent,
        prefix: Option<tcg_ir::vm::RevealPrefix>,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let active = self.make_active_cause(origin, Some(intent.kind_name()));
        let step = self.with_active_cause(Some(active), |this| {
            this.emit_inspection(origin, intent, prefix)
        })?;
        if matches!(step, HostStep::NeedChoice { .. }) {
            self.causal.pending_vm_intent = Some(active);
        }
        Ok(step)
    }

    pub(super) fn resume_dialect_inner(
        &mut self,
        origin: Origin,
        op: u16,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        if self.rules.symbols.op_restrict_named_play == Some(op) {
            return self.accept_name(origin, payload, answer);
        }
        if payload == inspection_replacements::INSPECTION {
            return self
                .resume_inspection(origin, answer)
                .map(inspection_replacements::discard)
                .map_err(inspection_replacements::failure);
        }
        if self.equipment_copies.waiting_for(payload) {
            return self
                .resume_attachment_copy(origin, answer)
                .map(equipment_copy::discard_outcome);
        }
        if self.rules.weaponmaster_op == Some(op) {
            return self.resume_weaponmaster(origin, payload, answer);
        }
        if self.rules.counter_energy_op == Some(op) {
            return self.resume_counter_energy(origin, payload, answer);
        }
        if self.rules.token_producer_op == Some(op) {
            return self.resume_token_producer(origin, payload, answer);
        }
        if [
            self.rules.disclosed_predict_op,
            self.rules.signed_prefix_predict_op,
        ]
        .contains(&Some(op))
        {
            return self.resume_shown_prediction(origin, payload, answer);
        }
        if self.rules.optional_zone_move_op == Some(op) {
            return self.resolve_optional_zone_move(origin, payload, answer);
        }
        if self.rules.action_observers.detach == Some(op) {
            return self.resume_equipment_detach(origin, payload, answer);
        }
        if self.rules.split_damage_op == Some(op) {
            return self.resume_split_damage(origin, payload, answer);
        }
        if self.rules.instructed_units.handles(op) {
            return self.resume_instructed_unit(origin, payload, answer);
        }
        self.resume_battlefield_exchange(origin, op, payload, answer)
    }

    pub(super) fn start_dialect_inner(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[tcg_ir::vm::Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if self.rules.symbols.op_restrict_named_play == Some(op) {
            return self.name_for_play(origin, arguments);
        }
        if self.rules.temporary_control_op == Some(op) {
            return self.borrow_declared_unit(origin, arguments);
        }
        if self.rules.linked_banish.handles(op) {
            return self.start_linked_banish(origin, op, arguments);
        }
        if self.rules.turn_operations.handles(op) {
            return self.apply_turn_operation(origin, op, arguments);
        }
        if self.damage_operation(op) {
            return self.register_damage_prevention(origin, op, arguments);
        }
        if self.rules.action_observers.reveal_top == Some(op) {
            return self.reveal_top_and_draw_spell(origin, arguments);
        }
        if self.rules.action_observers.detach == Some(op) {
            return self.start_equipment_detach(origin, arguments);
        }
        if self.rules.draw_from_origin_op == Some(op) {
            return self.draw_if_cast_from(origin, arguments);
        }
        if self.rules.disclosed_secondary_op == Some(op) {
            return self.ready_disclosed_selection(origin, arguments);
        }
        if self.rules.disclosed_predict_op == Some(op) {
            return self.start_shown_prediction(origin, arguments);
        }
        if self.rules.signed_prefix_predict_op == Some(op) {
            return self.start_signed_prefix_prediction(origin, arguments);
        }
        if self.rules.optional_zone_move_op == Some(op) {
            return self.offer_optional_zone_move(origin, arguments);
        }
        if self.rules.play_unit_copy_op == Some(op) {
            return self.play_unit_copy_token(origin, arguments);
        }
        if self.rules.apply_unit_copy_op == Some(op) {
            return self.apply_unit_copy_token(origin, arguments);
        }
        if self.rules.split_damage_op == Some(op) {
            return self.start_split_damage(origin, arguments);
        }
        if self.rules.apply_paid_stat_op == Some(op) {
            return self.apply_paid_stat(origin, arguments);
        }
        if self.rules.instructed_units.handles(op) {
            return self.start_instructed_unit(origin, op, arguments);
        }
        if self.rules.next_card_discount_op == Some(op) {
            return self.grant_next_card_discount(origin, arguments);
        }
        if self.rules.counter_energy_op == Some(op) {
            return self.start_counter_energy(origin, arguments);
        }
        if self.rules.temporary_flow_op == Some(op) {
            return self.grant_temporary_flow(origin, arguments);
        }
        if self.rules.token_producer_op == Some(op) {
            return self.start_token_producer(origin, arguments);
        }
        if self.rules.showdown_recall_op == Some(op) {
            return self
                .resolve_showdown_recall(origin, arguments)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if self.rules.combat_might_bonus_op == Some(op) {
            self.record_stat_change_cause();
            return self
                .add_combat_might_bonus(origin, arguments)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if self.rules.spell_turn_lock_op == Some(op) {
            return self
                .counter_and_lock_spell_player(origin, arguments)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if self.rules.battlefield_gear_token_op == Some(op) {
            return self.choose_battlefield_gear_token(origin, arguments);
        }
        if self.rules.watch_declared_death_op == Some(op) {
            return self.watch_declared_death(origin, arguments);
        }
        if self.rules.weaponmaster_op == Some(op) {
            return self.start_weaponmaster(origin, arguments);
        }
        if self.rules.borrow_gear_op == Some(op) {
            return self.borrow_declared_gear(origin, arguments);
        }
        self.start_battlefield_exchange(origin, op, arguments)
    }

    pub(super) fn emit_inner(
        &mut self,
        origin: Origin,
        mut intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if self.replace_chosen_intent(origin, &mut intent)? {
            return Ok(HostStep::Complete(VmOutcome {
                status: OutcomeStatus::Replaced,
                ..applied(0, None)
            }));
        }
        if let VmIntent::Attach {
            relation,
            attachment,
            host,
            eligibility,
        } = intent
        {
            return self
                .attach_with_followup(origin, relation, attachment, host, eligibility)
                .map_err(equipment_copy::vm_failure);
        }
        if let VmIntent::CounterChainItem {
            item,
            owner_zone,
            control_instead: Some(resource),
        } = intent
        {
            return self.offer_chain_control(origin, item, owner_zone, resource);
        }
        if let VmIntent::PayCost { resources } = &intent {
            return self.begin_resolution_payment(origin, resources);
        }
        if let VmIntent::RestrictPlayUntilTurnEnd { player, card_type } = intent {
            self.restrict_card_type(player, card_type)?;
            return Ok(HostStep::Complete(applied(1, None)));
        }
        if let VmIntent::WinGame { player } = intent {
            self.terminal_after_effect = Some(player);
            return Ok(HostStep::Complete(applied(1, None)));
        }
        if let VmIntent::InspectReorder {
            player,
            zone,
            max_count,
        } = intent
        {
            if player != origin.actor || self.zones().owned(player, SeatZone::Deck) != Some(zone) {
                return Err(VmError::InvalidChoice);
            }
            return self
                .start_private_prediction(origin, u32::from(max_count))
                .map(inspection_step);
        }
        if let VmIntent::InspectTop { player, zone } = intent {
            return self
                .predict
                .begin(&self.entry.world, origin, player, zone)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if let VmIntent::InspectPrefix {
            player,
            zone,
            max_count,
            selection,
            filter,
            selected_to,
            remainder,
        } = &intent
            && let Some(route) = match (selection, remainder) {
                (PrefixSelection::LookThenOptionalDrawOne, PrefixRemainder::ToZone(trash)) => {
                    Some(deck_inspection::InspectionRoute::DrawAndTrash(*trash))
                }
                (PrefixSelection::LookThenTakeOne, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::TakeOneAndRecycle)
                }
                (PrefixSelection::LookThenChooseOne, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::DrawOneAndRecycle)
                }
                (PrefixSelection::LookThenOptionalRevealOne, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::RevealAndRecycle)
                }
                (PrefixSelection::RevealThenAutomatic, PrefixRemainder::RandomizedBottom) => {
                    Some(deck_inspection::InspectionRoute::RevealAutomaticAndRecycle)
                }
                (PrefixSelection::RevealThenAutomatic, PrefixRemainder::ToZone(trash)) => Some(
                    deck_inspection::InspectionRoute::RevealAutomaticAndTrash(*trash),
                ),
                _ => None,
            }
        {
            return self
                .begin_deck_inspection(
                    origin,
                    *player,
                    *max_count,
                    filter,
                    [*zone, *selected_to],
                    route,
                )
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        if let VmIntent::MoveToOwner { cards, zone_kind } = &intent
            && self.rules.symbols.zone_rune_deck == Some(*zone_kind)
            && cards.len() > 1
            && let Some(owner) = self.owner(cards[0])
            && cards.iter().all(|&card| {
                self.owner(card) == Some(owner)
                    && self.entity_zone(card) == self.zones().owned(owner, SeatZone::Runes)
            })
        {
            return self.order_recycled_runes(owner, cards.clone());
        }
        if let VmIntent::ReturnToOwner { cards, zone_kind } = &intent
            && let [card] = cards.as_slice()
            && self.entity_zone(*card).is_some_and(|zone| {
                self.zones().is_concealed(self.world(), zone)
                    || self.zones().owned(origin.actor, SeatZone::Champion) == Some(zone)
            })
            && self.rules.symbols.zone_hand == Some(*zone_kind)
        {
            if let Some(target_card) = self.entity_card_def(*card)
                && let Some(owner) = self.owner(*card)
            {
                self.observe_causal_answer("return_to_owner", None, *card, target_card, owner);
            }
            let result = self
                .return_to_owners(origin.actor, cards, *zone_kind)
                .map_err(|error| VmError::HostFailure(error.to_string()))?;
            self.hidden.prune_moved(&self.entry.world);
            return Ok(HostStep::Complete(result));
        }
        if BattlefieldEffects::handles(&intent)
            || matches!(intent, VmIntent::RegisterTurnReplacement(_))
        {
            return self.resolve_board_intent(origin, &intent);
        }
        let intent = match intent {
            VmIntent::Move {
                cards,
                to,
                position: None,
                reason: Some(MoveReason::Relocate),
                preserve_orientation: true,
            } => {
                return self.offer_relocation(
                    origin,
                    cards.into_iter().map(|entity| VmMoveRoute {
                        entity,
                        destination: to,
                    }),
                );
            }
            VmIntent::MoveAlongRoutes {
                routes,
                reason: MoveReason::Relocate,
                preserve_orientation: true,
            } => return self.offer_relocation(origin, routes),
            other => other,
        };
        let outcome = (|| match intent {
            VmIntent::Move {
                cards,
                to,
                reason: Some(MoveReason::Effect),
                ..
            } if self.zones().owned(origin.actor, SeatZone::Legend) == Some(to) => {
                self.add_selected_legend(origin, &cards, to)
            }
            VmIntent::PlayUnitTokens { .. }
            | VmIntent::QueueTokenPlays { .. }
            | VmIntent::QueueTokenPlaysInKind { .. } => {
                self.emit_signed_token_play(origin, &intent)
            }
            VmIntent::Draw { player, count } => {
                self.take_cards(player, DeckAction::Draw, u32::try_from(count)?)
            }
            VmIntent::DiscardDeckTop { player, count } => {
                let outcome = self.take_cards(player, DeckAction::Burn, count.get())?;
                self.capture_burn_receipt(origin, player)?;
                Ok(outcome)
            }
            VmIntent::AddCounters {
                targets,
                counter,
                amount,
            } => self.add_counters(origin, &targets, counter, amount),
            VmIntent::Reveal {
                cards,
                audience: tcg_ir::vm::Audience::All,
            } => self.reveal_deck_prefix(origin, &cards),
            VmIntent::Reveal {
                cards,
                audience: tcg_ir::vm::Audience::Players(viewers),
            } => self.look_at_deck_prefix(&viewers, &cards),
            VmIntent::RevealZoneForResolution { .. }
            | VmIntent::GrantControlledZoneVisibilityUntilTurnEnd { .. } => {
                self.apply_information(origin, &intent)
            }
            VmIntent::MoveToOwner { cards, zone_kind }
                if self.rules.symbols.zone_deck == Some(zone_kind)
                    && cards.iter().all(|&card| {
                        let owner = cards
                            .first()
                            .and_then(|&top| self.owner(top))
                            .unwrap_or(origin.actor);
                        self.entity_zone(card) == self.zones().owned(owner, SeatZone::Deck)
                    }) =>
            {
                let count = i32::try_from(cards.len())?;
                let origin = Origin {
                    actor: cards
                        .first()
                        .and_then(|&top| self.owner(top))
                        .unwrap_or(origin.actor),
                    ..origin
                };
                self.recycle_revealed(origin, cards)?;
                Ok(applied(
                    count,
                    self.zones().owned(origin.actor, SeatZone::Deck),
                ))
            }
            VmIntent::MoveToOwner { cards, zone_kind } => {
                self.return_to_owners(origin.actor, &cards, zone_kind)
            }
            VmIntent::Detach {
                relation,
                attachment,
                host,
            } => self.detach_equipment(origin.actor, relation, attachment, host),
            VmIntent::Move {
                cards,
                to,
                position: Some(position),
                reason: Some(MoveReason::Effect),
                preserve_orientation: true,
            } if cards.len() == 1
                && self
                    .entity_zone(cards[0])
                    .is_some_and(|z| self.is_board_zone(z))
                && self
                    .owner(cards[0])
                    .and_then(|seat| self.zones().owned(seat, SeatZone::Deck))
                    == Some(to) =>
            {
                let owner = self.owner(cards[0]).ok_or(VmError::InvalidChoice)?;
                let deck = self.rules.symbols.zone_deck.ok_or(VmError::InvalidChoice)?;
                self.place_with_owners(owner, &cards, deck, Some(position))
            }
            VmIntent::Move {
                cards,
                to,
                position: Some(position),
                reason: Some(MoveReason::Effect),
                preserve_orientation: true,
            } if self.zones().owned(origin.actor, SeatZone::Deck) == Some(to) => {
                self.place_hand_card(origin, &cards, to, position)
            }
            VmIntent::Move {
                cards,
                to,
                position: Some(tcg_ir::vm::Placement::Bottom),
                reason: Some(MoveReason::Discard),
                preserve_orientation: true,
            } => self.discard_for_effect(origin, &cards, to),
            VmIntent::Move {
                cards,
                to,
                position: None,
                reason: Some(MoveReason::Recall),
                preserve_orientation: true,
            } => self.recall_controlled_units(origin.actor, &cards, to),

            VmIntent::MovePrefix {
                player,
                from,
                to,
                count,
                orientation,
            } => self.channel_from_effect(player, from, to, u32::try_from(count)?, orientation),
            VmIntent::CounterChainItem { .. } => {
                let countered = self.counter_chain_intent(&intent)?.expect("counter intent");
                Ok(match countered {
                    CounterResult::Removed { moved, .. } => {
                        applied(1, moved.and_then(|card| self.entity_zone(card)))
                    }
                    CounterResult::Unavailable => applied(0, None),
                    CounterResult::Prevented => VmOutcome {
                        status: OutcomeStatus::Replaced,
                        ..applied(0, None)
                    },
                })
            }
            VmIntent::GrantPlayModifierUntilTurnEnd {
                player,
                card_type,
                next_only,
                modifier,
            } => self.grant_play_modifier(player, card_type, next_only, modifier),
            VmIntent::GrantNextPlayRepeatUntilTurnEnd { player, card_type }
                if self.rules.symbols.card_type_spell == Some(card_type) =>
            {
                let repeats = self
                    .facts
                    .next_spell_repeats
                    .get_mut(usize::from(player.index()))
                    .ok_or(BallotError::WrongSeat)?;
                *repeats = repeats.checked_add(1).ok_or(MatchError::OrdinalOverflow)?;
                Ok(applied(1, None))
            }
            VmIntent::AwardPoints { player, .. } => {
                if player.index() >= self.entry.world.seat_count() {
                    return Err(MatchError::Window(self.turn.priority().window()).into());
                }
                let prevented = self.prevents_point_gain(player);
                let point = self
                    .turn
                    .scores_mut()
                    .resolve_points_intent(&intent, prevented)?;
                Ok(match point {
                    Some(PointOutcome::Gained { gain, .. }) => applied(gain.amount as i32, None),
                    Some(PointOutcome::Prevented(_)) => VmOutcome {
                        status: OutcomeStatus::Replaced,
                        ..applied(0, None)
                    },
                    None => applied(0, None),
                })
            }
            VmIntent::QueueExtraTurn { player } => {
                self.turn.queue_extra_turn(player)?;
                Ok(applied(1, None))
            }
            VmIntent::AddResource {
                player,
                resource,
                count,
            } => self.gain_resources(player, resource, count),
            VmIntent::SetCounter {
                target,
                counter,
                amount,
            } => self.set_board_counter(origin.actor, target, counter, amount),
            intent @ VmIntent::GrantKeywords { .. } => self.grant_board_keywords(origin, &intent),
            VmIntent::ChangeKeyword {
                target,
                keyword,
                present,
                duration,
            } => {
                let layer = self
                    .rules
                    .symbols
                    .layer_keywords
                    .ok_or(MatchError::MissingSymbol("keyword layer"))?;
                let modifier = if present {
                    tcg_ir::vm::VmModifier::AddKeyword {
                        keyword,
                        argument: None,
                    }
                } else {
                    tcg_ir::vm::VmModifier::RemoveKeyword(keyword)
                };
                self.add_board_modifiers(&[target], layer, modifier, duration)
            }
            VmIntent::AddModifier {
                target,
                layer,
                modifier: tcg_ir::vm::VmModifier::PlayCostIncrease { resource, amount },
                duration: tcg_ir::vm::Duration::UntilEndOfTurn,
            } if origin.source == target
                && self.rules.symbols.layer_unit_cost == Some(layer)
                && self.rules.symbols.res_energy == Some(resource) =>
            {
                let tax = &mut self.facts.unit_cost_increase[usize::from(origin.actor.index())];
                *tax = tax
                    .checked_add(amount)
                    .ok_or(VmError::Malformed("unit cost overflow"))?;
                Ok(applied(1, None))
            }
            VmIntent::AddModifier {
                target,
                layer,
                modifier,
                duration,
            } => self.add_linked_or_ordinary(origin.source, target, layer, modifier, duration),
            VmIntent::AddGroupModifier {
                targets,
                layer,
                mut modifier,
                duration,
            } => {
                if let tcg_ir::vm::VmModifier::AddStat { amount, .. } = &mut modifier
                    && let Some(entry) = self.turn.priority().chain().last()
                    && origin.chain_item == Some(entry.id.get())
                    && let Item::Trigger { prepared, .. } = &entry.payload
                    && prepared.capture.extra_disarm != 0
                {
                    *amount = amount
                        .checked_add(prepared.capture.extra_disarm)
                        .ok_or(VmError::Malformed("Disarm total overflow"))?;
                }
                self.add_board_modifiers(&targets, layer, modifier, duration)
            }
            VmIntent::SetOrientation {
                target,
                orientation,
            } => self.set_orientations(origin.actor, &[target], orientation),
            VmIntent::SetGroupOrientation {
                targets,
                orientation,
            } => self.set_orientations(origin.actor, &targets, orientation),
            other => {
                Err(VmError::HostFailure(format!("unsupported Riftbound effect {other:?}")).into())
            }
        })();
        outcome
            .map(HostStep::Complete)
            .map_err(|error: Box<dyn Error + Send + Sync>| VmError::HostFailure(error.to_string()))
    }

    pub(super) fn resume_intent_inner(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if payload == inspection_replacements::INSPECTION {
            return self
                .resume_inspection(origin, answer)
                .map_err(inspection_replacements::failure);
        }
        if self.damage_effects.pending.is_some() {
            return self.resume_damage_prevention(origin, payload, answer);
        }
        if payload == rune_recycle::ORDER_RUNES {
            return self.finish_recycling_runes(origin.actor, answer);
        }
        if payload == chain_control::CONTROL {
            return self.resume_chain_control(origin, answer);
        }
        if payload == resolution_payment::MOVE_FEE {
            return self.resolve_move_fee(origin, answer);
        }
        if resolution_payment::is_amount(payload) {
            return self.resume_resolution_payment(origin, payload, answer);
        }
        if self.equipment_copies.waiting_for(payload) {
            return self.resume_attachment_copy(origin, answer);
        }
        if self.shown_prediction_zone().is_some() {
            return self
                .resume_shown_prediction(origin, payload, answer)
                .map(inspection_step);
        }
        if let Some(inspection) = TopInspection::from_payload(payload) {
            let step = self
                .predict
                .resume(&mut self.entry.world, origin, payload, answer)
                .map_err(|error| VmError::HostFailure(error.to_string()))?;
            if matches!(&step, HostStep::Complete(outcome) if outcome.destination.is_some())
                && self.zones().owned(inspection.player(), SeatZone::Deck)
                    == Some(inspection.zone())
            {
                self.capture_card_recycle(inspection.player())
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
            }
            return Ok(step);
        }
        if self.deck_inspection.is_some() {
            return self
                .resume_optional_draw_inspection(origin, payload, answer)
                .map_err(|error| VmError::HostFailure(error.to_string()));
        }
        self.resume_board_intent(payload, answer)
    }
}

pub(super) fn inspection_step(step: HostStep<()>) -> HostStep<VmOutcome> {
    match step {
        HostStep::Complete(()) => HostStep::Complete(applied(1, None)),
        HostStep::NeedChoice { request, payload } => HostStep::NeedChoice { request, payload },
    }
}

pub(super) fn applied(count: i32, destination: Option<ZoneId>) -> VmOutcome {
    VmOutcome {
        status: if count == 0 {
            OutcomeStatus::Fizzled
        } else {
            OutcomeStatus::Applied
        },
        actual_count: count,
        excess: 0,
        destination,
        lki: None,
    }
}

pub(super) fn board_event(
    kind: EventKind,
    actor: SeatId,
    subject: Option<EntityRef>,
) -> Event<Committed<'static>> {
    board_event_caused(kind, actor, subject, None)
}

pub(super) fn board_event_caused(
    kind: EventKind,
    actor: SeatId,
    subject: Option<EntityRef>,
    cause: Option<EventCause>,
) -> Event<Committed<'static>> {
    Event {
        kind,
        intent_kind: IntentKind(kind.0),
        actor: Some(actor),
        cause,
        audience: tcg_core::SeatMask::from_bits(3),
        timing: TimingFlag::Last,
        payload: Committed {
            subject: subject.map(|object| TriggerSubject {
                object,
                controller: actor,
            }),
            ..Committed::default()
        },
        lki: Vec::new(),
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    #[inline]
    pub(super) fn caused_board_event(
        &self,
        kind: EventKind,
        actor: SeatId,
        subject: Option<EntityRef>,
        fallback_source: Option<EntityRef>,
    ) -> Event<Committed<'static>> {
        let cause = self.current_event_cause().or_else(|| {
            fallback_source.map(|source| EventCause {
                actor,
                source,
                chain_item: None,
            })
        });
        board_event_caused(kind, actor, subject, cause)
    }
}
