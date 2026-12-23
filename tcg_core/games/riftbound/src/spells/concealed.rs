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
            if priority.window().seat() != Some(record.actor)
                || !context.board.may_play_spell(record.actor)
                || !context
                    .board
                    .permits_name(context.world, record.actor, record.source)
                || !context.board.allows_hidden_reveal(
                    context.world,
                    record.actor,
                    record.placement.locked_zone,
                )
            {
                continue;
            }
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
                Ok(preview) => {
                    let play = super::resource_choice::SpellResourcePlay::new(
                        preview.option,
                        Some(record),
                    );
                    if self.can_finish_payment(context, priority, play, &preview.payment)? {
                        discovery.options.push(preview.option);
                    }
                }
                Err(
                    SpellError::WrongTargetShape
                    | SpellError::Unaffordable
                    | SpellError::Priority(PriorityError::IllegalTiming(_)),
                ) => {}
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
        let declaration =
            self.open_preview(context, priority, preview, (option, Some(record)), request)?;
        Ok(concealed_declaration(declaration, Some(record)))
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

    pub(super) fn preview_concealed(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        record: ConcealedRecord,
    ) -> Result<SpellPreview, SpellError> {
        let selected = self.select_concealed(context, priority, record)?;
        self.preview_selected(context, priority, record.actor, record.source, &selected)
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
        let spec = self.cached_play(card)?.ok_or_else(unsupported)?;
        let reveal = spec.concealed.as_ref().ok_or_else(unsupported)?;
        let supported_targets = match spec.targets.as_slice() {
            [] => !reveal.reveal_requires_target_candidate,
            [target] => {
                (target.count == [1, 1] || target_payment::is_constrained_pair(target))
                    && target.stat_budget.is_none()
            }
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
        let (resolve_slot, opponent, _) = self.spell_effect(card, definition, false)?;
        if opponent {
            return Err(unsupported());
        }
        Ok(SelectedSpell {
            spec: Arc::clone(spec),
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

pub(super) fn concealed_declaration(
    declaration: SpellDeclaration,
    record: Option<ConcealedRecord>,
) -> SpellDeclaration {
    match declaration {
        SpellDeclaration::Ordered(ballot) => {
            SpellDeclaration::Ordered(ballot.with_concealed(record))
        }
        declaration => declaration,
    }
}
