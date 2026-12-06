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
    option: SpellOption,
    window: Window,
    options: Vec<SpellResourceOption>,
    actions: Vec<ActionSpec>,
    object: Option<PaidSpellObject>,
}

impl SpellResourceBallot {
    pub(super) fn new(
        request: NonZeroU32,
        option: SpellOption,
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
            option,
            window,
            options,
            actions,
            object: None,
        }
    }

    pub(super) fn with_object(
        request: NonZeroU32,
        option: SpellOption,
        window: Window,
        preview: SpellPaymentPreview,
        object: PaidSpellObject,
    ) -> Self {
        let mut ballot = Self::new(request, option, window, preview);
        ballot.object = Some(object);
        ballot
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub fn options_for(&self, seat: SeatId) -> &[SpellResourceOption] {
        if seat == self.option.actor {
            &self.options
        } else {
            &[]
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.option.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: SpellResourceResponse,
    ) -> Result<SpellResourceOption, SpellError> {
        let view = cache.observe_view();
        if view.viewer != self.option.actor {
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
                let source = selected
                    .subject
                    .and_then(|handle| cache.resolve_handle(world, handle));
                selected.kind == expected.kind
                    && selected.aux == expected.aux
                    && source == expected.subject
                    && selected.subject.is_some() == expected.subject.is_some()
                    && selected.target.is_none()
                    && selected.cost_ref == 0
                    && selected.flags == 0
            });
        if !valid {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(self.options[index])
    }
}

struct ScopedSpellBoard<'a, B>(&'a B);

impl<B: SpellState> DeploymentState for ScopedSpellBoard<'_, B> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.0.expressions(world)
    }

    fn battlefield_controller(&self, _: &WorldState, _: ZoneId) -> Option<SeatId> {
        None
    }
}

impl Spells<'_> {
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
        let action = ballot.bind(context.world, cache, response)?;
        let refreshed = self.resource_preview(context, priority, ballot)?;
        match action {
            SpellResourceOption::Activate(source)
                if refreshed.payment.activations.contains(&source) =>
            {
                Ok(SpellResourceSelection::Activate(source))
            }
            SpellResourceOption::Activate(_) => Err(SpellError::StaleDeclaration),
            SpellResourceOption::Continue => {
                let declaration = match ballot.object {
                    Some(object) => refreshed.finish_object(priority.window(), object)?,
                    None => refreshed.into_declaration(next_request, priority.window())?,
                };
                Ok(SpellResourceSelection::Continue(Box::new(declaration)))
            }
        }
    }

    /// Republish the payment stage after the host commits a selected Add.
    pub fn refresh_spell_resources(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        prior: &SpellResourceBallot,
        request: NonZeroU32,
    ) -> Result<SpellResourceBallot, SpellError> {
        let preview = self.resource_preview(context, priority, prior)?;
        let mut ballot =
            SpellResourceBallot::new(request, preview.option, priority.window(), preview.payment);
        ballot.object = prior.object;
        Ok(ballot)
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
        let preview = self.resource_preview(context, priority, previous)?;
        if !preview.payment.activations.contains(&action) {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(self.legends.commit(
            context.world,
            context.pools,
            priority,
            preview.option.actor,
            action,
            &ScopedSpellBoard(context.board),
        )?)
    }

    fn resource_preview(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        prior: &SpellResourceBallot,
    ) -> Result<SpellPreview, SpellError> {
        if prior.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let option = prior.option;
        let preview = self.preview_spell(context, priority, option.actor, option.source)?;
        if preview.option != option {
            return Err(SpellError::StaleDeclaration);
        }
        if let Some(object) = prior.object {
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
        let spending = SpendContext::from_priority(SpendPurpose::Spell, priority);
        let activations = self.legends.options(
            context.world,
            priority,
            actor,
            &ScopedSpellBoard(context.board),
            Some(spending),
        )?;
        let relevant = activations.iter().any(|activation| match activation.scope {
            SpendingScope::Spell => power_decision,
            SpendingScope::Showdown => cost.energy > 0,
            SpendingScope::Gear => false,
        });
        let payable = can_quote(context.pools);
        if !payable {
            if !relevant {
                return Err(SpellError::Unaffordable);
            }
            let mut preview = context.pools.clone();
            for activation in &activations {
                let resource = self
                    .legends
                    .resource_id(activation.scope)
                    .ok_or(SpellError::MissingSymbol(activation.scope.resource()))?;
                let amount = preview
                    .amount(actor, resource)
                    .ok_or(SpellError::Unaffordable)?;
                preview.set(
                    actor,
                    resource,
                    amount.checked_add(1).ok_or(SpellError::Unaffordable)?,
                )?;
            }
            if !can_quote(&preview) {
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
