//! Ordered, distinct spell modes declared before paying and opening the Chain.

use super::{
    modal_cost::{ModalFee, quote_modal_cost},
    ordered_strikes::OrderedCost,
    *,
};
use tcg_ir::play_spec::declared_zone::DeclaredZoneChoice;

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
    target_count: [u16; 2],
    names: Vec<String>,
    actions: Vec<ActionSpec>,
}

impl SpellModalBallot {
    pub(crate) const fn option(&self) -> SpellOption {
        self.option
    }

    pub(crate) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.selected
            .iter()
            .flat_map(|pick| pick.targets.iter().copied())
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
            SpellModalStage::Target => ChoiceSchema::Set {
                min: self.target_count[0],
                max: self.target_count[1].min(self.actions.len() as u16),
            },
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

#[derive(Clone)]
struct ModePick {
    index: u16,
    targets: Vec<EntityRef>,
    lock: Option<ModeLock>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModeLock {
    Zone(DeclaredZoneChoice),
    Chain(ChainTargetChoice, EntityRef),
}

impl ModeLock {
    fn object(self) -> EntityRef {
        match self {
            Self::Zone(choice) => choice.target(),
            Self::Chain(_, physical) => physical,
        }
    }

    fn flags(self) -> u16 {
        match self {
            Self::Zone(choice) => u16::from(choice.destination().0),
            Self::Chain(..) => 0,
        }
    }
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
    required: usize,
    waivers: Vec<EntityRef>,
    base_repeats: usize,
}

struct ModeOptions {
    name: String,
    fee: Option<play::Payment>,
    count: [u16; 2],
    targets: Vec<(EntityRef, u16)>,
    locks: Vec<ModeLock>,
}

impl ModeOptions {
    fn minimum_tax(&self) -> Option<u16> {
        if self.count[0] > 0 {
            self.targets.iter().map(|&(_, tax)| tax).min()
        } else {
            Some(0)
        }
    }

    fn tax(&self, selected: &[EntityRef]) -> Option<u32> {
        if !(self.count[0]..=self.count[1]).contains(&u16::try_from(selected.len()).ok()?) {
            return None;
        }
        selected.iter().try_fold(0_u32, |total, target| {
            let (_, tax) = self.targets.iter().find(|(object, _)| object == target)?;
            total.checked_add(u32::from(*tax))
        })
    }
}

impl ModalOptions {
    fn waived(&self, selected: &[ModePick]) -> bool {
        selected
            .iter()
            .flat_map(|pick| pick.targets.iter().copied())
            .any(|target| self.waivers.contains(&target))
    }

    fn has_waiver(&self, mode: &ModeOptions) -> bool {
        mode.targets
            .iter()
            .any(|(target, _)| self.waivers.contains(target))
    }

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
            target_count: [0, 0],
            names: Vec::new(),
            actions: offered_fees,
        }
    }

    fn publish_choices(
        &self,
        ballot: &mut SpellModalBallot,
        affordable: impl Fn(u32, &[EntityRef]) -> bool,
    ) -> Result<(), SpellError> {
        ballot.actions.clear();
        ballot.names.clear();
        let committed = ballot
            .selected
            .iter()
            .try_fold(0u32, |total, pick| {
                self.modes[usize::from(pick.index)]
                    .tax(&pick.targets)
                    .map(|tax| total + tax)
            })
            .ok_or(SpellError::StaleDeclaration)?;
        let waived = self.waived(&ballot.selected);
        let locked = ballot.selected_targets().collect::<Vec<_>>();
        let original = ballot.fee_indices.len() + self.required;
        let remaining = original + self.base_repeats - ballot.selected.len();
        if remaining == 0 {
            return if affordable(if waived { 0 } else { committed }, &locked) {
                Ok(())
            } else {
                Err(SpellError::Unaffordable)
            };
        }
        // Each additional execution can repeat a previously chosen mode.
        let distinct = original.saturating_sub(ballot.selected.len() + 1);
        let extra = remaining - 1 - distinct;
        let cheapest = self
            .modes
            .iter()
            .filter_map(ModeOptions::minimum_tax)
            .min()
            .unwrap_or_default();
        let can_select = |index, tax, waives: bool, candidate: Option<EntityRef>| {
            let later_waiver = remaining > 1
                && !self.waivers.is_empty()
                && (extra > 0
                    || self.modes.iter().enumerate().any(|(i, mode)| {
                        i != usize::from(index)
                            && !ballot
                                .selected
                                .iter()
                                .any(|pick| usize::from(pick.index) == i)
                            && self.has_waiver(mode)
                    }));
            self.minimum_remaining_tax(&ballot.selected, Some(index), distinct)
                .is_some_and(|rest| {
                    let mut objects = locked.clone();
                    objects.extend(candidate);
                    // An optional second selection can pay for the current
                    // declaration. Recheck again with exactly the submitted set.
                    if remaining > 1 || self.modes[usize::from(index)].count[1] > 1 {
                        for (i, mode) in self.modes.iter().enumerate() {
                            if (remaining > 1
                                && (extra > 0
                                    || (i != usize::from(index)
                                        && !ballot
                                            .selected
                                            .iter()
                                            .any(|p| usize::from(p.index) == i))))
                                || (i == usize::from(index) && mode.count[1] > 1)
                            {
                                objects.extend(mode.targets.iter().map(|p| p.0));
                            }
                        }
                    }
                    affordable(
                        if waived || waives || later_waiver {
                            0
                        } else {
                            committed + u32::from(tax) + rest + extra as u32 * u32::from(cheapest)
                        },
                        &objects,
                    )
                })
        };
        if let Some(index) = ballot.target_mode {
            ballot.stage = SpellModalStage::Target;
            let mode = &self.modes[usize::from(index)];
            let mut seen_objects = Vec::new();
            for &(object, tax) in &mode.targets {
                if !mode.locks.is_empty() && seen_objects.contains(&object) {
                    continue;
                }
                if can_select(index, tax, self.waivers.contains(&object), Some(object)) {
                    let action = ActionSpec {
                        kind: SPELL_MODE_TARGET_ACTION,
                        subject: Some(object),
                        aux: index,
                        cost_ref: tax,
                        ..ActionSpec::default()
                    };
                    if mode.locks.is_empty() {
                        ballot.actions.push(action);
                    } else {
                        seen_objects.push(object);
                        ballot.actions.extend(
                            mode.locks
                                .iter()
                                .filter(|lock| lock.object() == object)
                                .map(|lock| ActionSpec {
                                    flags: lock.flags(),
                                    ..action
                                }),
                        );
                    }
                }
            }
        } else {
            ballot.stage = SpellModalStage::Mode;
            for (index, mode) in self.modes.iter().enumerate() {
                let index = index as u16;
                if (ballot.selected.len() >= original
                    || !ballot.selected.iter().any(|pick| pick.index == index))
                    && ((mode.count[0] == 0 && can_select(index, 0, false, None))
                        || mode.targets.iter().any(|&(object, tax)| {
                            can_select(index, tax, self.waivers.contains(&object), Some(object))
                        }))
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
            // A zero-target mode remains legal when every possible target is taxed
            // beyond the remaining budget. Do not issue an empty choice ballot.
            if ballot.target_count[0] == 0
                && let Some(index) = ballot.target_mode.take()
            {
                ballot.selected.push(ModePick {
                    index,
                    targets: Vec::new(),
                    lock: None,
                });
                return self.publish_choices(ballot, affordable);
            }
            return Err(SpellError::WrongTargetShape);
        }
        Ok(())
    }
}

impl<'p> Spells<'p> {
    fn modal_options(
        &self,
        priority: &Priority<impl SpellChainItem>,
        context: &SpellContext<'_, impl SpellState>,
        spec: &PlaySpecRef<'p>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
    ) -> Result<ModalOptions, SpellError> {
        let modes = spec
            .modes
            .as_ref()
            .ok_or(SpellError::Unsupported(spec.card))?;
        if modes.count[0] == 0
            || modes.count[0] != modes.count[1]
            || !modes.distinct
            || modes.options.is_empty()
            || modes.options.len() > usize::from(u16::MAX)
            || spec.repeat_costs.len() + usize::from(modes.count[0]) > modes.options.len()
        {
            return Err(SpellError::Unsupported(spec.card));
        }
        let required = usize::from(modes.count[0]);
        let fees = spec
            .repeat_costs
            .iter()
            .map(|fee| ModalFee::read(self, eval, fee))
            .collect::<Result<_, _>>()?;
        let mut waivers = Vec::new();
        let modes = modes
            .options
            .iter()
            .map(|mode| {
                if mode.condition.is_some() {
                    return Err(SpellError::Unsupported(spec.card));
                }
                // Additional mode payments are separate from the price of
                // selecting extra modes and from each declared target's tax.
                let mut available = true;
                let mut fee = None;
                if let Some(cost) = &mode.additional_cost {
                    let [stage] = cost.stages.as_slice() else {
                        return Err(SpellError::Unsupported(spec.card));
                    };
                    let [
                        PaymentRef::Resource {
                            payer: None,
                            resource,
                            amount,
                        },
                    ] = stage.payments.as_slice()
                    else {
                        return Err(SpellError::Unsupported(spec.card));
                    };
                    if resource.name != "experience" || mode.targets.len() != 1 {
                        return Err(SpellError::Unsupported(spec.card));
                    }
                    let resource = play::ResourceId(
                        u8::try_from(resource.id)
                            .map_err(|_| SpellError::Unsupported(spec.card))?,
                    );
                    let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
                        .map_err(|_| SpellError::Unsupported(spec.card))?;
                    available = context
                        .pools
                        .amount(eval.actor, resource)
                        .is_some_and(|n| n >= amount);
                    fee = Some(play::Payment::Component {
                        id: mode.id.index,
                        bundle: CostBundle {
                            stages: vec![vec![play::Payment::Spend {
                                payer: eval.actor,
                                resource,
                                amount,
                            }]],
                        },
                    });
                }
                let mut targets = Vec::new();
                let mut locks = Vec::new();
                let count = match mode.targets.as_slice() {
                    [] if mode.chain_target.is_some() => {
                        let chain = mode
                            .chain_target
                            .as_ref()
                            .ok_or(SpellError::WrongTargetShape)?;
                        let items = finalized_items(priority, None);
                        for id in chain.options(eval, &items).map_err(VmError::from)? {
                            let Some(physical) = priority
                                .chain()
                                .iter()
                                .find(|entry| entry.id.get() == id)
                                .and_then(|entry| entry.payload.physical_card())
                            else {
                                continue;
                            };
                            let choice = chain
                                .choose(eval, &items, id)
                                .map_err(VmError::from)?
                                .ok_or(SpellError::StaleDeclaration)?;
                            locks.push(ModeLock::Chain(choice, physical));
                            targets.push((physical, 0));
                        }
                        [1, 1]
                    }
                    [] => [0, 0],
                    [rule]
                        if matches!(rule.count, [1, 1] | [0, 1..=u16::MAX])
                            && rule.stat_budget.is_none()
                            && rule.group_constraint.is_none() =>
                    {
                        let world = &*context.world;
                        let trash = self.fixed_trash(eval, rule);
                        for object in self
                            .matching_targets(world, eval, rule, trash)?
                            .into_iter()
                            .filter(|_| available)
                        {
                            if let Some(zone) = &mode.declared_zone {
                                let host = context.board.expressions(world);
                                let bindings =
                                    TargetBindings::from([(rule.bind.index, vec![object])]);
                                let before = locks.len();
                                for to in zone.options(world, &host, &bindings) {
                                    if self.zones.is_battlefield(world, to)
                                        && let Some(choice) =
                                            zone.choose(world, &host, &bindings, to)
                                    {
                                        locks.push(ModeLock::Zone(choice));
                                    }
                                }
                                if locks.len() == before {
                                    continue;
                                }
                            }
                            let (tax, waives) = if trash.is_some() {
                                (0, false)
                            } else {
                                self.target_deflect(context, eval, object)?
                            };
                            if waives {
                                waivers.push(object);
                            }
                            targets.push((object, tax));
                        }
                        if targets.len() > usize::from(u16::MAX) {
                            return Err(SpellError::WrongTargetShape);
                        }
                        rule.count
                    }
                    _ => return Err(SpellError::Unsupported(spec.card)),
                };
                if locks.len() > usize::from(u16::MAX) {
                    return Err(SpellError::WrongTargetShape);
                }
                Ok(ModeOptions {
                    locks,
                    name: mode.id.value.to_owned(),
                    fee,
                    count,
                    targets,
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(ModalOptions {
            required,
            fees,
            modes,
            waivers,
            base_repeats: usize::from(context.board.paid_base_repeats(eval.source)),
        })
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
        let options = self.modal_options(priority, context, spec, eval)?;
        let min = options
            .minimum_remaining_tax(&[], None, options.required)
            .ok_or(SpellError::WrongTargetShape)?;
        let funding = self.modal_funding(context, priority, option.actor, cost);
        let reductions = self.targeted_costs(
            context,
            eval.host,
            (option.actor, priority.active(), option.source),
            cost,
        )?;
        let payable =
            |pools: &ResourcePools, fees: &[ModalFee], tax: u32, objects: &[EntityRef]| {
                let mask = self.rebate_mask(
                    eval.host,
                    option.actor,
                    &reductions,
                    objects.iter().copied(),
                );
                reductions
                    .payment(mask, 0, tax, option.source, None, |base| {
                        quote_modal_cost(&OrderedCost { base, ..funding }, pools, fees, tax).ok()
                    })
                    .is_ok()
            };
        let potential = options
            .modes
            .iter()
            .flat_map(|mode| mode.targets.iter().map(|t| t.0))
            .collect::<Vec<_>>();
        let payment =
            self.preview_payment(context, priority, option.actor, cost, true, |pools| {
                if reductions.is_active() {
                    let mut preview = options.blank_ballot(option, priority.window(), Vec::new());
                    options
                        .publish_choices(&mut preview, |tax, objects| {
                            payable(pools, &[], tax, objects)
                        })
                        .is_ok()
                } else {
                    quote_modal_cost(
                        &funding,
                        pools,
                        &[],
                        min * (1 + options.base_repeats as u32),
                    )
                    .is_ok()
                }
            })?;
        let mut fees = Vec::new();
        for (index, fee) in options.fees.iter().enumerate() {
            if payable(context.pools, std::slice::from_ref(fee), 0, &potential) {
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
            options.publish_choices(&mut first, |tax, objects| {
                payable(context.pools, &[], tax, objects)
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
                    let mode = &options.modes[usize::from(index)];
                    if mode.count[1] > 0 && !mode.targets.is_empty() {
                        next.target_mode = Some(index);
                        next.target_count = mode.count;
                    } else {
                        next.selected.push(ModePick {
                            index,
                            targets: Vec::new(),
                            lock: None,
                        });
                    }
                }
                SpellModalStage::Target => {
                    let index = next
                        .target_mode
                        .take()
                        .ok_or(SpellError::StaleDeclaration)?;
                    let targets: Vec<_> =
                        actions.iter().filter_map(|action| action.subject).collect();
                    if options.modes[usize::from(index)].tax(&targets)
                        != Some(actions.iter().map(|a| u32::from(a.cost_ref)).sum())
                    {
                        return Err(SpellError::StaleDeclaration);
                    }
                    let locks = &options.modes[usize::from(index)].locks;
                    let lock = if locks.is_empty() {
                        None
                    } else {
                        Some(
                            *locks
                                .iter()
                                .find(|entry| {
                                    targets.as_slice() == [entry.object()]
                                        && actions[0].flags == entry.flags()
                                })
                                .ok_or(SpellError::StaleDeclaration)?,
                        )
                    };
                    next.selected.push(ModePick {
                        index,
                        targets,
                        lock,
                    });
                }
            }
            let fees = options.fees(&next.fee_indices)?;
            let view = context.board.expressions(context.world);
            let source = next.option.source;
            let actor = next.actor();
            let reductions = self.targeted_costs(
                context,
                &view,
                (actor, priority.active(), source),
                funding.base,
            )?;
            options.publish_choices(&mut next, |tax, objects| {
                let mask = self.rebate_mask(&view, actor, &reductions, objects.iter().copied());
                reductions
                    .payment(mask, 0, tax, source, None, |base| {
                        quote_modal_cost(
                            &OrderedCost { base, ..*funding },
                            context.pools,
                            &fees,
                            tax,
                        )
                        .ok()
                    })
                    .is_ok()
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
        let options = self.modal_options(priority, context, &selected.spec, &eval)?;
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
                if let Some(lock) = pick.lock
                    && !options.modes[index].locks.contains(&lock)
                {
                    return Err(SpellError::StaleDeclaration);
                }
                tax += options.modes[index]
                    .tax(&pick.targets)
                    .ok_or(SpellError::StaleDeclaration)?;
                if let [rule] = modes.options[index].targets.as_slice() {
                    targets.push(TargetSelection {
                        spec: rule.into(),
                        objects: pick.targets.clone(),
                    });
                    announced.insert(rule.bind.index, pick.targets.clone());
                }
            }
            if options.waived(&ballot.selected) {
                tax = 0;
            }
            let view = context.board.expressions(context.world);
            let reductions = self.targeted_costs(
                context,
                &view,
                (ballot.actor(), priority.active(), ballot.option.source),
                funding.base,
            )?;
            let mask = self.rebate_mask(
                &view,
                ballot.actor(),
                &reductions,
                announced.values().flatten().copied(),
            );
            let mut costs = reductions.payment(
                mask,
                0,
                tax,
                ballot.option.source,
                Some(context.board.target_discount(ballot.option.source)),
                |base| {
                    let adjusted = OrderedCost { base, ..*funding };
                    quote_modal_cost(&adjusted, context.pools, &fees, tax).ok()
                },
            )?;
            for (index, mode) in options.modes.iter().enumerate() {
                if let Some(fee) = &mode.fee
                    && ballot
                        .selected
                        .iter()
                        .any(|pick| usize::from(pick.index) == index)
                {
                    costs.stages.push(vec![fee.clone()]);
                }
            }
            let mut zones = ballot.selected.iter().filter_map(|pick| match pick.lock {
                Some(ModeLock::Zone(choice)) => Some(choice),
                _ => None,
            });
            let mut chain = ballot.selected.iter().filter_map(|pick| match pick.lock {
                Some(ModeLock::Chain(choice, _)) => Some(choice),
                _ => None,
            });
            let chain_target = chain.next();
            Ok(SpellPlan {
                timing: selected.timing,
                timing_id: selected.timing_id,
                resolve_slot: selected.resolve_slot,
                declared_player: None,
                zone_first: None,
                declared_zone: zones.next(),
                extra_zones: zones.map(ExecutionZone::Declared).collect(),
                extra_chain_targets: chain.collect(),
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
                        // 受指示打出的牌已暂存在链区。复用当前实体，避免再移动一次。
                        delivery: if selected.origin.instructed() {
                            Delivery::DeferredInPlace
                        } else {
                            Delivery::Queued {
                                zone: selected.chain,
                            }
                        },
                    },
                    modes: ballot.selected.iter().map(|pick| pick.index).collect(),
                    targets,
                    costs,
                },
                chain_target,
                announced,
                spec,
            })
        })?;
        self.commit_cast(
            context,
            priority,
            &plan,
            ballot.fee_indices.len() as u16
                + plan
                    .spec
                    .modes
                    .as_ref()
                    .ok_or(SpellError::StaleDeclaration)?
                    .count[0],
        )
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
        let original = mode_ids
            .len()
            .checked_sub(usize::from(item.base_repeats))
            .ok_or(SpellError::WrongTargetShape)?;
        let mut selected = spec.resolution_modes(&item.paid.receipt, &mode_ids[..original])?;
        selected.extend(
            item.paid.modes[original..]
                .iter()
                .map(|&index| &modes[usize::from(index)]),
        );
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
            if announced.objects.is_empty() && rule.count[0] == 0 {
                targets.insert(rule.bind.index, Vec::new());
                return Ok(SpellExecutionStart::Ready(PreparedSpellExecution {
                    mode: Some(mode.id.index),
                    targets,
                    chain_index: index,
                }));
            }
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
