//! Signed ordinary hidden spell selection and preparation.

use super::*;

impl<'p> Spells<'p> {
    pub(crate) fn discover_concealed(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        records: impl Iterator<Item = ConcealedRecord>,
        discovery: &mut SpellDiscovery,
    ) -> Result<(), SpellError> {
        for record in records {
            let entity = context
                .world
                .resolve_entity(record.source)
                .ok_or(SpellError::InvalidSource)?;
            let card = self
                .pack
                .cards
                .get(entity.definition.0 as usize)
                .ok_or(SpellError::InvalidSource)?;
            if !has_type(card, self.spell_type) {
                continue;
            }
            match self.preview_concealed(context, priority, record) {
                Ok(preview) if preview.payment.can_continue() => {
                    discovery.options.push(preview.option)
                }
                Ok(_) | Err(SpellError::WrongTargetShape | SpellError::Unaffordable) => {}
                Err(SpellError::Unsupported(_)) => discovery.gaps.push(SpellGap {
                    source: record.source,
                    reason: SpellGapReason::Declaration,
                }),
                Err(SpellError::NeedsRule(reason)) => discovery.gaps.push(SpellGap {
                    source: record.source,
                    reason,
                }),
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    pub(crate) fn begin_concealed(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        request: NonZeroU32,
        record: ConcealedRecord,
    ) -> Result<SpellDeclaration, SpellError> {
        let preview = self.preview_concealed(context, priority, record)?;
        let declaration = Self::open_preview(preview, option, request, priority.window())?;
        Ok(match declaration {
            SpellDeclaration::Ordered(ballot) => {
                SpellDeclaration::Ordered(ballot.with_concealed(Some(record)))
            }
            declaration => declaration,
        })
    }

    pub(crate) fn declare_concealed_target(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellTargetBallot,
        cache: &ObservationCache,
        response: SpellTargetResponse<'_>,
        record: ConcealedRecord,
    ) -> Result<PreparedSpell, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let indices = response.options;
        let targets = ballot.bind(context.world, cache, record.actor, response)?;
        let preview = self.preview_concealed(context, priority, record)?;
        self.prepare_declared_target(
            context,
            priority,
            ballot.option,
            preview,
            (ballot, indices, targets),
        )
    }

    pub(crate) fn cast_concealed(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
        record: ConcealedRecord,
    ) -> Result<ChainId, SpellError> {
        if choice.actor != record.actor || choice.source != record.source {
            return Err(SpellError::StaleDeclaration);
        }
        let selected = self.select_concealed(context, priority, record)?;
        let plan = self.prepare_selected(
            context,
            priority,
            choice,
            object_cost::AdditionalChoice::Ordinary,
            selected,
        )?;
        self.commit_cast(context, priority, &plan, 1)
    }

    fn preview_concealed(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        record: ConcealedRecord,
    ) -> Result<SpellPreview, SpellError> {
        let selected = self.select_concealed(context, priority, record)?;
        let preview =
            self.preview_selected(context, priority, record.actor, record.source, &selected)?;
        if preview.payment.relevant {
            return Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice));
        }
        Ok(preview)
    }

    pub(super) fn select_concealed(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        record: ConcealedRecord,
    ) -> Result<SelectedSpell<'p>, SpellError> {
        let world = &context.world;
        if !crate::hidden::current(world, record)
            || !context.board.allows_hidden_reveal(
                world,
                record.actor,
                record.placement.locked_zone,
            )
        {
            return Err(SpellError::InvalidSource);
        }
        priority.check_announcement(record.actor, Timing::Reaction)?;
        let card = world
            .resolve_entity(record.source)
            .ok_or(SpellError::InvalidSource)?
            .definition;
        let definition = self
            .pack
            .cards
            .get(card.0 as usize)
            .ok_or(SpellError::InvalidSource)?;
        let unsupported = || SpellError::Unsupported(card);
        if !has_type(definition, self.spell_type) {
            return Err(unsupported());
        }
        let spec = read_play_spec(self.pack, card)?.ok_or_else(unsupported)?;
        let reveal = spec.concealed.as_ref().ok_or_else(unsupported)?;
        let supported_targets = match spec.targets.as_slice() {
            [] => !reveal.reveal_requires_target_candidate,
            [target] => target.count == [1, 1] && target.stat_budget.is_none(),
            [_, _] => {
                spec.ordered_pair.is_some() && reveal.target_scope == RevealTargetScope::Declared
            }
            _ => false,
        };
        if !matches!(reveal.reveal_timing, TimingRef::Named(timing) if timing.name == "reaction")
            || !matches!(reveal.reveal_base_cost, CostOverrideRef::Free)
            || !supported_targets
            || spec.additional_cost.is_some()
            || !spec.repeat_costs.is_empty()
            || spec.declared_zone.is_some()
            || spec.chain_target.is_some()
            || spec.modes.is_some()
        {
            return Err(unsupported());
        }
        let chain = self
            .zones
            .owned(record.actor, SeatZone::Chain)
            .ok_or(SpellError::InvalidSource)?;
        let timing_id = self.timing_id[2];
        let grant =
            reveal.reveal_grant(world, &record, timing_id, Delivery::Queued { zone: chain })?;
        let [origin_kind] = grant.origin_kinds.as_slice() else {
            return Err(unsupported());
        };
        let start = definition.slots.start.to_native();
        let end = start
            .checked_add(definition.slots.len.to_native())
            .ok_or_else(unsupported)?;
        let resolve_slot = self.effect_slot(card, start..end)?;
        let resolve = RuleProgram::new(self.pack, resolve_slot).map_err(VmError::from)?;
        if tcg_ir::trigger_spec::read_player_target(self.pack, resolve)?.is_some() {
            return Err(unsupported());
        }
        Ok(SelectedSpell {
            spec,
            timing: Timing::Reaction,
            timing_id,
            resolve_slot,
            opponent: false,
            chain,
            origin: SpellOrigin::Concealed {
                site: record.placement.locked_zone,
                private_zone: record.private_zone,
            },
            origin_kind: *origin_kind,
            alt_index: None,
            reveal: Some(record),
            exit_replacement: None,
        })
    }
}
