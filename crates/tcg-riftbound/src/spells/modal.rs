//! Ordered, distinct spell modes declared before paying and opening the Chain.

use super::{
    modal_cost::{ModalFee, quote_modal_cost},
    ordered_strikes::OrderedCost,
    *,
};

pub const SPELL_MODE_FEE_ACTION: u16 = 0x27b;
pub const SPELL_MODE_ACTION: u16 = 0x27c;
pub const SPELL_MODE_TARGET_ACTION: u16 = 0x27d;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpellModalStage {
    Fees,
    Mode,
    Target,
}

pub struct SpellModalResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

#[derive(Clone)]
pub struct SpellModalBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    stage: SpellModalStage,
    fee_indices: Vec<u16>,
    selected: Vec<ModePick>,
    target_mode: Option<u16>,
    names: Vec<String>,
    actions: Vec<ActionSpec>,
}

impl SpellModalBallot {
    pub(crate) const fn option(&self) -> SpellOption {
        self.option
    }

    pub(crate) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.selected.iter().filter_map(|pick| pick.target)
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn actor(&self) -> SeatId {
        self.option.actor
    }

    pub(super) fn with_request(mut self, request: NonZeroU32) -> Self {
        self.request = request;
        self
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub const fn stage(&self) -> SpellModalStage {
        self.stage
    }

    /// Labels in offered mode order. Fee candidates carry Energy in flags and Power in cost_ref.
    pub fn mode_names(&self) -> &[String] {
        &self.names
    }

    fn schema(&self) -> ChoiceSchema {
        match self.stage {
            SpellModalStage::Fees => ChoiceSchema::Set {
                min: 0,
                max: self.actions.len() as u16,
            },
            SpellModalStage::Mode => ChoiceSchema::Option,
            SpellModalStage::Target => ChoiceSchema::Set { min: 1, max: 1 },
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.actor(),
            schema: self.schema(),
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: SpellModalResponse<'_>,
    ) -> Result<Vec<ActionSpec>, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.actor() {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        let visible = view
            .candidates
            .filter(|choices| {
                choices.len() == self.actions.len() && view.choice_schema == Some(self.schema())
            })
            .ok_or(SpellError::StaleDeclaration)?;
        let indices: Vec<_> = (0..self.actions.len()).map(|index| index as u16).collect();
        if !self.schema().accepts_selection(&indices, response.options) {
            return Err(SpellError::WrongTargetShape);
        }
        response
            .options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                let action = self.actions[index];
                let choice = visible[index];
                if [choice.kind, choice.aux, choice.flags, choice.cost_ref]
                    != [action.kind, action.aux, action.flags, action.cost_ref]
                    || choice.target.is_some()
                    || match (choice.subject, action.subject) {
                        (None, None) => false,
                        (Some(handle), Some(expected)) => {
                            cache.resolve_handle(world, handle) != Some(expected)
                        }
                        _ => true,
                    }
                {
                    return Err(SpellError::StaleDeclaration);
                }
                Ok(action)
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct ModePick {
    index: u16,
    target: Option<EntityRef>,
}

pub enum SpellModalProgress {
    Choice(SpellModalBallot),
    Ready(PreparedModalSpell),
}

pub struct PreparedModalSpell {
    ballot: SpellModalBallot,
}

impl PreparedModalSpell {
    pub const fn actor(&self) -> SeatId {
        self.ballot.actor()
    }
}

pub(super) struct ModalOptions {
    fees: Vec<ModalFee>,
    modes: Vec<ModeOptions>,
}

struct ModeOptions {
    name: String,
    targeted: bool,
    targets: Vec<(EntityRef, u16)>,
}

impl ModeOptions {
    fn minimum_tax(&self) -> Option<u16> {
        if self.targeted {
            self.targets.iter().map(|&(_, tax)| tax).min()
        } else {
            Some(0)
        }
    }

    fn tax(&self, target: Option<EntityRef>) -> Option<u16> {
        match target {
            None if !self.targeted => Some(0),
            Some(target) => self
                .targets
                .iter()
                .find_map(|&(object, tax)| (object == target).then_some(tax)),
            None => None,
        }
    }
}

impl ModalOptions {
    fn fees(&self, selected: &[u16]) -> Result<Vec<ModalFee>, SpellError> {
        selected
            .iter()
            .map(|&index| {
                self.fees
                    .get(usize::from(index))
                    .copied()
                    .ok_or(SpellError::StaleDeclaration)
            })
            .collect()
    }

    fn minimum_remaining_tax(
        &self,
        selected: &[ModePick],
        prospective: Option<u16>,
        remaining: usize,
    ) -> Option<u32> {
        let mut taxes: Vec<_> = self
            .modes
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                !selected.iter().any(|pick| usize::from(pick.index) == *i)
                    && prospective.map(usize::from) != Some(*i)
            })
            .filter_map(|(_, mode)| mode.minimum_tax())
            .collect();
        if taxes.len() < remaining {
            return None;
        }
        taxes.sort_unstable();
        Some(taxes.into_iter().take(remaining).map(u32::from).sum())
    }

    fn blank_ballot(
        &self,
        option: SpellOption,
        window: Window,
        offered_fees: Vec<ActionSpec>,
    ) -> SpellModalBallot {
        let stage = if self.fees.is_empty() {
            SpellModalStage::Mode
        } else {
            SpellModalStage::Fees
        };
        SpellModalBallot {
            request: NonZeroU32::MIN,
            option,
            window,
            stage,
            fee_indices: Vec::new(),
            selected: Vec::new(),
            target_mode: None,
            names: Vec::new(),
            actions: offered_fees,
        }
    }

    fn publish_choices(
        &self,
        ballot: &mut SpellModalBallot,
        affordable: impl Fn(u32) -> bool,
    ) -> Result<(), SpellError> {
        ballot.actions.clear();
        ballot.names.clear();
        let committed = ballot
            .selected
            .iter()
            .try_fold(0u32, |total, pick| {
                self.modes[usize::from(pick.index)]
                    .tax(pick.target)
                    .map(|tax| total + u32::from(tax))
            })
            .ok_or(SpellError::StaleDeclaration)?;
        let remaining = ballot.fee_indices.len() + 1 - ballot.selected.len();
        if remaining == 0 {
            return if affordable(committed) {
                Ok(())
            } else {
                Err(SpellError::Unaffordable)
            };
        }
        let can_select = |index, tax| {
            self.minimum_remaining_tax(&ballot.selected, Some(index), remaining - 1)
                .is_some_and(|rest| affordable(committed + u32::from(tax) + rest))
        };
        if let Some(index) = ballot.target_mode {
            ballot.stage = SpellModalStage::Target;
            for &(object, tax) in &self.modes[usize::from(index)].targets {
                if can_select(index, tax) {
                    ballot.actions.push(ActionSpec {
                        kind: SPELL_MODE_TARGET_ACTION,
                        subject: Some(object),
                        aux: index,
                        cost_ref: tax,
                        ..ActionSpec::default()
                    });
                }
            }
        } else {
            ballot.stage = SpellModalStage::Mode;
            for (index, mode) in self.modes.iter().enumerate() {
                let index = index as u16;
                if !ballot.selected.iter().any(|pick| pick.index == index)
                    && mode.minimum_tax().is_some_and(|tax| can_select(index, tax))
                {
                    ballot.actions.push(ActionSpec {
                        kind: SPELL_MODE_ACTION,
                        aux: index,
                        ..ActionSpec::default()
                    });
                    ballot.names.push(mode.name.clone());
                }
            }
        }
        if ballot.actions.is_empty() {
            return Err(SpellError::WrongTargetShape);
        }
        Ok(())
    }
}

impl<'p> Spells<'p> {
    fn modal_options(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
    ) -> Result<ModalOptions, SpellError> {
        let modes = spec
            .modes
            .as_ref()
            .ok_or(SpellError::Unsupported(spec.card))?;
        if modes.count != [1, 1]
            || !modes.distinct
            || modes.options.is_empty()
            || modes.options.len() > usize::from(u16::MAX)
            || spec.repeat_costs.len() >= modes.options.len()
        {
            return Err(SpellError::Unsupported(spec.card));
        }
        let fees = spec
            .repeat_costs
            .iter()
            .map(|fee| ModalFee::read(self, eval, fee))
            .collect::<Result<_, _>>()?;
        let modes = modes
            .options
            .iter()
            .map(|mode| {
                if mode.additional_cost.is_some() || mode.condition.is_some() {
                    return Err(SpellError::Unsupported(spec.card));
                }
                let mut targets = Vec::new();
                let targeted = match mode.targets.as_slice() {
                    [] => false,
                    [rule]
                        if rule.count == [1, 1]
                            && rule.stat_budget.is_none()
                            && rule.group_constraint.is_none() =>
                    {
                        let world = &*context.world;
                        for object in self.matching_targets(world, eval, rule, None)? {
                            let (tax, _) = self.target_deflect(context, eval, object)?;
                            targets.push((object, tax));
                        }
                        if targets.len() > usize::from(u16::MAX) {
                            return Err(SpellError::WrongTargetShape);
                        }
                        true
                    }
                    _ => return Err(SpellError::Unsupported(spec.card)),
                };
                Ok(ModeOptions {
                    name: mode.id.value.to_owned(),
                    targeted,
                    targets,
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(ModalOptions { fees, modes })
    }

    pub(super) fn preview_modal(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        option: SpellOption,
        cost: &BoxCost,
    ) -> Result<SpellPreview, SpellError> {
        let options = self.modal_options(context, spec, eval)?;
        let min = options
            .minimum_remaining_tax(&[], None, 1)
            .ok_or(SpellError::WrongTargetShape)?;
        let funding = self.modal_funding(context, priority, option.actor, cost);
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                quote_modal_cost(&funding, pools, &[], min).is_ok()
            })?;
        let mut fees = Vec::new();
        for (index, fee) in options.fees.iter().enumerate() {
            if quote_modal_cost(&funding, context.pools, std::slice::from_ref(fee), 0).is_ok() {
                fees.push(ActionSpec {
                    kind: SPELL_MODE_FEE_ACTION,
                    aux: index as u16,
                    flags: u16::try_from(fee.energy)
                        .map_err(|_| SpellError::Unsupported(spec.card))?,
                    cost_ref: u16::try_from(fee.power)
                        .map_err(|_| SpellError::Unsupported(spec.card))?,
                    ..ActionSpec::default()
                });
            }
        }
        let mut first = options.blank_ballot(option, priority.window(), fees);
        if first.stage == SpellModalStage::Mode && payment.can_continue() {
            options.publish_choices(&mut first, |tax| {
                quote_modal_cost(&funding, context.pools, &[], tax).is_ok()
            })?;
        }
        Ok(SpellPreview {
            option,
            step: PreviewStep::Modal(first),
            payment,
        })
    }

    pub fn declare_modal(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        prior: &SpellModalBallot,
        cache: &ObservationCache,
        response: SpellModalResponse<'_>,
        next_request: NonZeroU32,
    ) -> Result<SpellModalProgress, SpellError> {
        let actions = prior.bind(context.world, cache, response)?;
        let mut next = prior.clone();
        next.request = next_request;
        self.with_modal(context, priority, prior, |options, funding, _| {
            match prior.stage {
                SpellModalStage::Fees => {
                    next.fee_indices = actions.iter().map(|action| action.aux).collect();
                    next.fee_indices.sort_unstable();
                }
                SpellModalStage::Mode => {
                    let index = actions[0].aux;
                    if options.modes[usize::from(index)].targeted {
                        next.target_mode = Some(index);
                    } else {
                        next.selected.push(ModePick {
                            index,
                            target: None,
                        });
                    }
                }
                SpellModalStage::Target => {
                    let index = next
                        .target_mode
                        .take()
                        .ok_or(SpellError::StaleDeclaration)?;
                    let target = actions[0].subject;
                    if options.modes[usize::from(index)].tax(target) != Some(actions[0].cost_ref) {
                        return Err(SpellError::StaleDeclaration);
                    }
                    next.selected.push(ModePick { index, target });
                }
            }
            let fees = options.fees(&next.fee_indices)?;
            options.publish_choices(&mut next, |tax| {
                quote_modal_cost(funding, context.pools, &fees, tax).is_ok()
            })?;
            if next.actions.is_empty() {
                Ok(SpellModalProgress::Ready(PreparedModalSpell {
                    ballot: next,
                }))
            } else {
                Ok(SpellModalProgress::Choice(next))
            }
        })
    }

    fn modal_funding<'a>(
        &'a self,
        context: &'a SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        cost: &'a BoxCost,
    ) -> OrderedCost<'a, 'p> {
        OrderedCost {
            spells: self,
            world: context.world,
            runes: context.rune_rules,
            actor,
            base: cost,
            spending: SpendContext::from_priority(SpendPurpose::Spell, priority),
        }
    }

    fn with_modal<T>(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellModalBallot,
        run: impl FnOnce(ModalOptions, &OrderedCost<'_, 'p>, SelectedSpell<'p>) -> Result<T, SpellError>,
    ) -> Result<T, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let option = ballot.option;
        let selected = self.select_spell(context, priority, option.actor, option.source)?;
        let view = context.board.expressions(context.world);
        let eval = EvalContext {
            program: selected.spec.program(),
            pack: self.pack,
            host: &view,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
            actor: option.actor,
            source: option.source,
        };
        let cost = self.box_cost(
            context,
            &eval,
            selected.spec.card,
            &selected.grant().cost_override,
        )?;
        if option.energy != cost.energy
            || option.power != power_amount(&cost.power)
            || option.origin != selected.origin
            || option.timing != selected.timing
        {
            return Err(SpellError::StaleDeclaration);
        }
        let options = self.modal_options(context, &selected.spec, &eval)?;
        let funding = self.modal_funding(context, priority, option.actor, &cost);
        run(options, &funding, selected)
    }

    pub fn cast_modal(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        prepared: &PreparedModalSpell,
    ) -> Result<ChainId, SpellError> {
        let ballot = &prepared.ballot;
        let plan = self.with_modal(context, priority, ballot, |options, funding, selected| {
            let fees = options.fees(&ballot.fee_indices)?;
            let mut targets = Vec::new();
            let mut tax = 0;
            let mut announced = TargetBindings::new();
            let spec = selected.spec;
            let modes = spec
                .modes
                .as_ref()
                .ok_or(SpellError::Unsupported(spec.card))?;
            for pick in &ballot.selected {
                let index = usize::from(pick.index);
                tax += u32::from(
                    options.modes[index]
                        .tax(pick.target)
                        .ok_or(SpellError::StaleDeclaration)?,
                );
                if let (Some(target), [rule]) =
                    (pick.target, modes.options[index].targets.as_slice())
                {
                    targets.push(TargetSelection {
                        spec: rule.into(),
                        objects: vec![target],
                    });
                    announced.insert(rule.bind.index, vec![target]);
                }
            }
            let costs = quote_modal_cost(funding, context.pools, &fees, tax)?;
            Ok(SpellPlan {
                timing: selected.timing,
                timing_id: selected.timing_id,
                resolve_slot: selected.resolve_slot,
                declared_player: None,
                zone_first: None,
                declared_zone: None,
                extra_chain_targets: Vec::new(),
                origin: selected.origin,
                reveal: None,
                exit_replacement: selected.exit_replacement,
                object_cost: None,
                prepaid_resources: None,
                request: PlayRequest {
                    actor: ballot.actor(),
                    source: ballot.option.source,
                    grant: PlayGrant {
                        origin_kinds: vec![selected.origin_kind],
                        timing: selected.timing_id,
                        delivery: Delivery::Queued {
                            zone: selected.chain,
                        },
                    },
                    modes: ballot.selected.iter().map(|pick| pick.index).collect(),
                    targets,
                    costs,
                },
                chain_target: None,
                announced,
                spec,
            })
        })?;
        self.commit_cast(context, priority, &plan, ballot.selected.len() as u16)
    }

    pub(super) fn prepare_modal_execution(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        item: &CastSpell,
        spec: &PlaySpecRef<'p>,
        index: u16,
    ) -> Result<SpellExecutionStart, SpellError> {
        let modes = &spec
            .modes
            .as_ref()
            .ok_or(SpellError::Unsupported(item.definition))?
            .options;
        let mode_ids = item
            .paid
            .modes
            .iter()
            .map(|&index| {
                modes
                    .get(usize::from(index))
                    .map(|mode| mode.id.index)
                    .ok_or(SpellError::ExecutionIndex(index))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let selected = spec.resolution_modes(&item.paid.receipt, &mode_ids)?;
        let mode = selected[usize::from(index)];
        let mut targets = TargetBindings::new();
        if let [rule] = mode.targets.as_slice() {
            let offset = selected[..usize::from(index)]
                .iter()
                .map(|mode| mode.targets.len())
                .sum::<usize>();
            let announced = item
                .paid
                .targets
                .get(offset)
                .ok_or(SpellError::WrongTargetShape)?;
            let policy = SpellPolicy {
                rules: self,
                board: context.board,
                rune_rules: context.rune_rules,
                spec,
                announced: TargetBindings::from([(rule.bind.index, announced.objects.clone())]),
                timing: u16::MAX,
                locked_target: None,
                reveal: None,
            };
            let CheckedTargets::Resolve(groups) = play::revalidate_selected_targets(
                context.world,
                &policy,
                &item.paid,
                std::slice::from_ref(announced),
                FizzlePolicy::LoseItemIfAllTargetsFail,
                GroupInvalidPolicy::LoseGroup,
            ) else {
                return Ok(SpellExecutionStart::Fizzled);
            };
            let [CheckedGroup::Targets(valid)] = groups.as_slice() else {
                return Err(SpellError::WrongTargetShape);
            };
            targets.insert(rule.bind.index, valid.clone());
        }
        Ok(SpellExecutionStart::Ready(PreparedSpellExecution {
            mode: Some(mode.id.index),
            targets,
            chain_index: index,
        }))
    }
}
