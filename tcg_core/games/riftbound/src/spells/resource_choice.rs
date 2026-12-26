//! Seat-private scoped resource options before declaring a spell.

use crate::{
    deployment::DeploymentState,
    legend_resources::{AddedLegendResource, LegendResourceAction},
};

use super::*;

pub const CONTINUE_SPELL_PAYMENT: u16 = 0x223;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpellResourceOption {
    Activate(LegendResourceAction),
    Continue,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellResourceResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

pub enum SpellResourceSelection {
    Activate(LegendResourceAction),
    Continue(Box<SpellDeclaration>),
}

pub(super) struct SpellPaymentPreview {
    pub relevant: bool,
    payable: bool,
    activations: Vec<LegendResourceAction>,
}

impl SpellPaymentPreview {
    pub(super) const fn payable_fast() -> Self {
        Self {
            relevant: false,
            payable: true,
            activations: Vec::new(),
        }
    }

    pub const fn can_continue(&self) -> bool {
        self.payable
    }

    fn options(self) -> Vec<SpellResourceOption> {
        self.activations
            .into_iter()
            .map(SpellResourceOption::Activate)
            .chain(self.payable.then_some(SpellResourceOption::Continue))
            .collect()
    }
}

#[derive(Clone)]
pub struct SpellResourceBallot {
    request: NonZeroU32,
    play: SpellResourcePlay,
    window: Window,
    options: Vec<SpellResourceOption>,
    actions: Vec<ActionSpec>,
}

#[derive(Clone, Copy)]
pub(super) struct SpellResourcePlay {
    option: SpellOption,
    pub(super) concealed: Option<ConcealedRecord>,
    pub(super) stage: SpellResourceStage,
}

#[derive(Clone, Copy)]
pub(super) enum SpellResourceStage {
    Ordinary,
    Object(Option<PaidSpellObject>),
    Ordered(Option<OrderedFee>),
}

impl SpellResourcePlay {
    pub(super) fn new(option: SpellOption, concealed: Option<ConcealedRecord>) -> Self {
        Self {
            option,
            concealed,
            stage: SpellResourceStage::Ordinary,
        }
    }
}

impl SpellResourceBallot {
    fn new(
        request: NonZeroU32,
        play: SpellResourcePlay,
        window: Window,
        preview: SpellPaymentPreview,
    ) -> Self {
        let options = preview.options();
        let actions = options
            .iter()
            .map(|choice| match choice {
                SpellResourceOption::Activate(action) => action.projection(),
                SpellResourceOption::Continue => ActionSpec {
                    kind: CONTINUE_SPELL_PAYMENT,
                    ..ActionSpec::default()
                },
            })
            .collect();
        Self {
            request,
            play,
            window,
            options,
            actions,
        }
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.play.option
    }

    pub fn options_for(&self, seat: SeatId) -> &[SpellResourceOption] {
        if seat == self.option().actor {
            &self.options
        } else {
            &[]
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.option().actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn check_window(&self, window: Window) -> Result<(), SpellError> {
        if self.window != window {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(())
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: SpellResourceResponse,
    ) -> Result<SpellResourceOption, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.option().actor {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request
            || view
                .cards
                .first()
                .is_some_and(|card| cache.resolve_handle(world, card.handle).is_none())
        {
            return Err(SpellError::StaleDeclaration);
        }
        let index = usize::from(response.option);
        let expected = self
            .actions
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        let valid = view
            .candidates
            .filter(|options| {
                options.len() == self.actions.len()
                    && view.choice_schema == Some(ChoiceSchema::Option)
            })
            .and_then(|options| options.get(index))
            .is_some_and(|selected| {
                let subject_ok = match (selected.subject, expected.subject) {
                    (None, None) => true,
                    (Some(handle), Some(reference)) => {
                        cache.projected_handle(world, reference) == Some(handle)
                    }
                    _ => false,
                };
                let target_ok = match (selected.target, expected.target) {
                    (None, None) => true,
                    (Some(handle), Some(reference)) => {
                        cache.projected_handle(world, reference) == Some(handle)
                    }
                    _ => false,
                };
                selected.kind == expected.kind
                    && selected.aux == expected.aux
                    && subject_ok
                    && target_ok
                    && selected.cost_ref == expected.cost_ref
                    && selected.flags == expected.flags
            });
        if !valid {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(self.options[index])
    }
}

pub(super) struct ScopedSpellBoardRef<'a, B>(pub(super) &'a B);

impl<B: SpellState> DeploymentState for ScopedSpellBoardRef<'_, B> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.0.expressions(world)
    }

    fn has_legend_resources(&self, world: &WorldState) -> bool {
        self.0.has_legend_resources(world)
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

struct ScopedSpellBoard<'a, B>(&'a B);

impl<B: SpellState> DeploymentState for ScopedSpellBoard<'_, B> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.0.expressions(world)
    }

    fn has_legend_resources(&self, world: &WorldState) -> bool {
        self.0.has_legend_resources(world)
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

impl Spells<'_> {
    pub(super) fn resource_ballot(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        play: SpellResourcePlay,
        request: NonZeroU32,
        mut payment: SpellPaymentPreview,
    ) -> Result<SpellResourceBallot, SpellError> {
        for action in std::mem::take(&mut payment.activations) {
            if self.resource_leaves_play_available(context, priority, play, action)? {
                payment.activations.push(action);
            }
        }
        if !payment.can_continue() && payment.activations.is_empty() {
            return Err(SpellError::Unaffordable);
        }
        Ok(SpellResourceBallot::new(
            request,
            play,
            priority.window(),
            payment,
        ))
    }

    pub(super) fn can_finish_payment(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        play: SpellResourcePlay,
        payment: &SpellPaymentPreview,
    ) -> Result<bool, SpellError> {
        if payment.can_continue() {
            return Ok(true);
        }
        for &action in &payment.activations {
            if self.resource_leaves_play_available(context, priority, play, action)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn resource_leaves_play_available(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        play: SpellResourcePlay,
        action: LegendResourceAction,
    ) -> Result<bool, SpellError> {
        let mut world = context.world.clone();
        let mut pools = context.pools.clone();
        // A signed Add can exhaust or consume a prospective target or object payment.
        match self.legends.commit_activation(
            &mut world,
            &mut pools,
            play.option.actor,
            action,
            &ScopedSpellBoard(context.board),
            priority.showdown().is_some(),
        ) {
            Ok(_) => (),
            Err(LegendResourceError::Payment(PlayError::ResourceOverflow { .. })) => {
                return Ok(false);
            }
            Err(error) => return Err(error.into()),
        }
        let projected = SpellContext {
            world: &mut world,
            pools: &mut pools,
            rune_rules: context.rune_rules,
            board: context.board,
        };
        match self.resource_payment(&projected, priority, play, NonZeroU32::MIN) {
            Ok(payment) => self.can_finish_payment(&projected, priority, play, &payment),
            Err(
                SpellError::WrongTargetShape
                | SpellError::Unaffordable
                | SpellError::InvalidSource
                | SpellError::StaleDeclaration,
            ) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Authenticate a choice before either adding scoped resources or advancing
    /// to the next stage of the already quoted spell.
    pub fn submit_spell_resource_choice(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellResourceBallot,
        cache: &ObservationCache,
        response: SpellResourceResponse,
        next_request: NonZeroU32,
    ) -> Result<SpellResourceSelection, SpellError> {
        ballot.check_window(priority.window())?;
        if let SpellResourceOption::Activate(source) =
            ballot.bind(context.world, cache, response)?
        {
            return Ok(SpellResourceSelection::Activate(source));
        }
        let play = ballot.play;
        let declaration = match play.stage {
            SpellResourceStage::Ordered(fee) => {
                let (_, targets) = self.ordered_election_payment(
                    context,
                    priority,
                    (play.option, play.concealed),
                    fee,
                    next_request,
                )?;
                SpellDeclaration::Ordered(targets.ok_or(SpellError::Unaffordable)?)
            }
            SpellResourceStage::Object(object) => {
                self.resource_preview(context, priority, play)?
                    .finish_object(priority.window(), object, next_request)?
            }
            SpellResourceStage::Ordinary => self
                .resource_preview(context, priority, play)?
                .into_declaration(next_request, priority.window())?,
        };
        Ok(SpellResourceSelection::Continue(Box::new(
            concealed::concealed_declaration(declaration, play.concealed),
        )))
    }

    /// Republish the payment stage after the host commits a selected Add.
    pub fn refresh_spell_resources(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        prior: &SpellResourceBallot,
        request: NonZeroU32,
    ) -> Result<SpellResourceBallot, SpellError> {
        prior.check_window(priority.window())?;
        let payment = self.resource_payment(context, priority, prior.play, request)?;
        self.resource_ballot(context, priority, prior.play, request, payment)
    }

    /// Commit a previously authenticated scoped Add for this payment.
    /// The enclosing match dispatches the committed orientation event.
    pub fn commit_spell_resource(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        previous: &SpellResourceBallot,
        action: LegendResourceAction,
    ) -> Result<AddedLegendResource, SpellError> {
        previous.check_window(priority.window())?;
        if !previous
            .options
            .contains(&SpellResourceOption::Activate(action))
        {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(self.legends.commit(
            context.world,
            context.pools,
            priority,
            previous.option().actor,
            action,
            &ScopedSpellBoard(context.board),
        )?)
    }

    fn resource_payment(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        play: SpellResourcePlay,
        request: NonZeroU32,
    ) -> Result<SpellPaymentPreview, SpellError> {
        if let SpellResourceStage::Ordered(fee) = play.stage {
            return self
                .ordered_election_payment(
                    context,
                    priority,
                    (play.option, play.concealed),
                    fee,
                    request,
                )
                .map(|(payment, _)| payment);
        }
        Ok(self.resource_preview(context, priority, play)?.payment)
    }

    fn resource_preview(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        play: SpellResourcePlay,
    ) -> Result<SpellPreview, SpellError> {
        let option = play.option;
        let preview = match play.concealed {
            Some(record) => self.preview_concealed(context, priority, record)?,
            None => self.preview_spell(context, priority, option.actor, option.source)?,
        };
        if preview.option != option {
            return Err(SpellError::StaleDeclaration);
        }
        if let SpellResourceStage::Object(object) = play.stage {
            preview.check_chosen_object(option, object)?;
        }
        Ok(preview)
    }

    pub(super) fn preview_payment(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        cost: &BoxCost,
        power_decision: bool,
        can_quote: impl Fn(&ResourcePools) -> bool,
    ) -> Result<SpellPaymentPreview, SpellError> {
        self.preview_payment_with(
            context,
            priority,
            actor,
            cost,
            power_decision,
            None,
            can_quote,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn preview_payment_with(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        cost: &BoxCost,
        power_decision: bool,
        discover_funding: Option<&std::cell::OnceCell<Vec<LegendResourceAction>>>,
        can_quote: impl Fn(&ResourcePools) -> bool,
    ) -> Result<SpellPaymentPreview, SpellError> {
        let spending = SpendContext::from_priority(SpendPurpose::Spell, priority);
        if let Some(cache) = discover_funding {
            if can_quote(context.pools) {
                return Ok(SpellPaymentPreview::payable_fast());
            }
            let activations = if let Some(cached) = cache.get() {
                cached.as_slice()
            } else {
                let computed = self.legends.funded_options(
                    context.world,
                    context.pools,
                    priority,
                    actor,
                    &ScopedSpellBoard(context.board),
                    Some(spending),
                )?;
                let _ = cache.set(computed);
                cache.get().map_or(&[][..], Vec::as_slice)
            };
            if activations.is_empty() {
                return Err(SpellError::Unaffordable);
            }
            let relevant = activations.iter().any(|&action| {
                self.legends
                    .useful(context.world, action, cost.energy > 0, power_decision)
            });
            if !relevant {
                return Err(SpellError::Unaffordable);
            }
            let preview = self
                .legends
                .preview_credits(context.world, context.pools, actor, activations)?
                .ok_or(SpellError::Unaffordable)?;
            if !can_quote(&preview)
                && self
                    .legends
                    .preview_exchange(
                        context.world,
                        &preview,
                        actor,
                        &ScopedSpellBoard(context.board),
                        spending.during_showdown,
                        activations,
                        |_, pools| can_quote(pools).then_some(()),
                    )?
                    .is_none()
            {
                return Err(SpellError::Unaffordable);
            }
            return Ok(SpellPaymentPreview {
                relevant,
                payable: false,
                activations: activations.to_vec(),
            });
        }
        let activations = self.legends.funded_options(
            context.world,
            context.pools,
            priority,
            actor,
            &ScopedSpellBoard(context.board),
            Some(spending),
        )?;
        let relevant = activations.iter().any(|&action| {
            self.legends
                .useful(context.world, action, cost.energy > 0, power_decision)
        });
        let payable = can_quote(context.pools);
        if !payable {
            if !relevant {
                return Err(SpellError::Unaffordable);
            }
            let preview = self
                .legends
                .preview_credits(context.world, context.pools, actor, &activations)?
                .ok_or(SpellError::Unaffordable)?;
            if !can_quote(&preview)
                && self
                    .legends
                    .preview_exchange(
                        context.world,
                        &preview,
                        actor,
                        &ScopedSpellBoard(context.board),
                        spending.during_showdown,
                        &activations,
                        |_, pools| can_quote(pools).then_some(()),
                    )?
                    .is_none()
            {
                return Err(SpellError::Unaffordable);
            }
        }
        Ok(SpellPaymentPreview {
            relevant,
            payable,
            activations,
        })
    }
}
