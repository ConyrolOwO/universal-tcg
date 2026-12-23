//! Authoritative priority choices and their seat-local observation projection.

#[cfg(test)]
mod tests;
#[cfg(test)]
use crate::resources::RuneActionKind;

use std::{fmt, num::NonZeroU32};

use tcg_core::{
    EntityRef, SeatId, WorldState, ZoneId,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, CandidateAction, ObservationCache, OpaqueHandle},
};

use crate::{
    deployment::{
        DeploymentContext, DeploymentKind, DeploymentOption, DeploymentState, Deployments,
    },
    hidden::{HiddenPermanentOption, HiddenUnitOption, HideOption},
    legend_resources::LegendResourceAction,
    movement::{BattlefieldControl, MoveCommand, MoveError, MoveRoute, Movement, RouteRule},
    priority::{Timing, Window},
    resources::RuneAction,
    spells::{SpellOption, SpellOrigin},
    turn::{TurnFlow, TurnPhase},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum PriorityActionKind {
    PlayUnit = 0x200,
    PlayGear,
    Move,
    EndTurn,
    Pass,
    Deferred,
    PlaySpell,
    Hide,
    ActivateGear,
}

pub const ACCELERATE: u16 = 1;
pub const REVEALED_UNIT: u16 = 2;
pub const UNIT_DESTINATION_FEE: u16 = 1 << 6;
pub const GEAR_REACTION: u16 = 1;
pub const GEAR_CONCEALED: u16 = 1 << 1;
pub const GEAR_WAIVE_ENERGY: u16 = 1 << 2;
pub const GEAR_ACTION: u16 = 1 << 3;
pub const SPELL_FLOW: u16 = 1 << 2;
pub const SPELL_CONCEALED: u16 = 1 << 3;
pub const NO_ZONE: u16 = u16::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum DeferredRule {
    Spell = 1,
    Activation,
    AlternateDeployment,
    ExtendedMovement,
}

/// A host-verified legal declaration from a rule whose continuation is handled
/// elsewhere. Unknown playability belongs to discovery, outside the ballot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeferredAction {
    pub rule: DeferredRule,
    pub source: Option<EntityRef>,
    pub target: Option<EntityRef>,
    pub destination: Option<ZoneId>,
    /// Host-owned selector, retained only by the authoritative ballot.
    pub ticket: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PriorityAction {
    Deploy(DeploymentOption),
    DiscountedGear(DeploymentOption, u16),
    DiscountedReveal(HiddenPermanentOption, u16),
    Spell(SpellOption),
    Move(MoveCommand),
    Rune(RuneAction),
    LegendResource(LegendResourceAction),
    Hide(HideOption),
    HideForEnergy(HideOption),
    RevealUnit(HiddenUnitOption),
    RevealGear(HiddenPermanentOption),
    ActivateGear(GearActivationOption),
    EndTurn,
    Pass,
    Unsupported(DeferredAction),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GearActivationOption {
    pub actor: SeatId,
    pub source: EntityRef,
    pub slot: u16,
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ActionCost {
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PriorityResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

pub enum PriorityBallotState {
    Wait(Window),
    Choice(PriorityBallot),
}

#[derive(Clone)]
pub struct PriorityBallot {
    request: NonZeroU32,
    actor: SeatId,
    window: Window,
    buffers: PriorityBallotBuffers,
}

#[derive(Clone, Default)]
pub(crate) struct PriorityBallotBuffers {
    actions: Vec<PriorityAction>,
    projected: Vec<ActionSpec>,
    costs: Vec<ActionCost>,
}

impl PriorityBallot {
    pub(crate) fn new(
        request: NonZeroU32,
        actor: SeatId,
        window: Window,
        buffers: PriorityBallotBuffers,
    ) -> Self {
        Self {
            request,
            actor,
            window,
            buffers,
        }
    }

    pub(crate) fn into_empty_buffers(mut self) -> PriorityBallotBuffers {
        self.buffers.actions.clear();
        self.buffers.projected.clear();
        self.buffers.costs.clear();
        self.buffers
    }

    #[inline]
    pub(crate) fn set_request(&mut self, request: NonZeroU32) {
        self.request = request;
    }

    pub(crate) fn remove_exhaust_rune(&mut self, source: EntityRef) -> bool {
        let target = PriorityAction::Rune(RuneAction {
            source,
            kind: crate::resources::RuneActionKind::Exhaust,
        });
        let Some(pos) = self.buffers.actions.iter().position(|&a| a == target) else {
            return false;
        };
        self.buffers.actions.remove(pos);
        self.buffers.projected.remove(pos);
        true
    }

    pub(crate) fn amount_page(&self) -> bool {
        use crate::legend_resources::{ActivationCredit, DIRECT_AMOUNTS};
        matches!(self.buffers.actions.first(), Some(PriorityAction::LegendResource(action))
            if matches!(action.value(), ActivationCredit::Exchange(n) if n >= DIRECT_AMOUNTS)
            || matches!(action.value(), ActivationCredit::AmountRange { .. }))
    }

    #[inline]
    fn push_unpriced(
        &mut self,
        action: PriorityAction,
        projected: ActionSpec,
    ) -> Result<(), BallotError> {
        let buffers = &mut self.buffers;
        u16::try_from(buffers.actions.len()).map_err(|_| BallotError::TooManyChoices)?;
        buffers.actions.push(action);
        buffers.projected.push(projected);
        Ok(())
    }

    pub(crate) fn push(&mut self, action: PriorityAction) -> Result<(), BallotError> {
        let buffers = &mut self.buffers;
        u16::try_from(buffers.actions.len()).map_err(|_| BallotError::TooManyChoices)?;
        let mut projected = action.spec();
        let priced = match action {
            PriorityAction::Deploy(deployment) | PriorityAction::DiscountedGear(deployment, _) => {
                Some((deployment.energy, deployment.power))
            }
            PriorityAction::Spell(spell) => Some((spell.energy, spell.power)),
            PriorityAction::Hide(hide) => Some((0, hide.power)),
            PriorityAction::HideForEnergy(_) => Some((1, 0)),
            PriorityAction::RevealUnit(option)
            | PriorityAction::RevealGear(option)
            | PriorityAction::DiscountedReveal(option, _) => Some((option.energy, option.power)),
            PriorityAction::ActivateGear(activation) => Some((activation.energy, activation.power)),
            _ => None,
        };
        if let Some((energy, power)) = priced {
            projected.cost_ref =
                u16::try_from(buffers.costs.len() + 1).map_err(|_| BallotError::TooManyChoices)?;
            buffers.costs.push(ActionCost { energy, power });
        }
        buffers.actions.push(action);
        buffers.projected.push(projected);
        Ok(())
    }

    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn actor(&self) -> SeatId {
        self.actor
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.actor,
            schema: ChoiceSchema::Option,
            actions: &self.buffers.projected,
        }
    }

    /// A projected cost ID is local to this ballot.
    pub fn cost(&self, cost: u16) -> Option<ActionCost> {
        self.buffers
            .costs
            .get(usize::from(cost.checked_sub(1)?))
            .copied()
    }

    /// Bind an authenticated seat's indexed answer to its trusted action. The
    /// caller installs a new request ID for each new decision, even when the
    /// priority window did not change.
    pub fn bind(
        &self,
        world: &WorldState,
        current_window: Window,
        cache: &ObservationCache,
        seat: SeatId,
        response: PriorityResponse,
    ) -> Result<PriorityAction, BallotError> {
        if response.request != self.request || current_window != self.window {
            return Err(BallotError::StaleRequest);
        }
        let view = cache.observe_view();
        if seat != self.actor || view.viewer != seat {
            return Err(BallotError::WrongSeat);
        }
        let index = usize::from(response.option);
        let spec = self
            .buffers
            .projected
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        if !view.cards.is_empty() && !cache.is_current(world) {
            return Err(BallotError::StaleProjection);
        }
        let candidate = view
            .candidates
            .filter(|options| {
                options.len() == self.buffers.actions.len()
                    && view.choice_schema == Some(ChoiceSchema::Option)
            })
            .and_then(|options| options.get(index))
            .ok_or(BallotError::StaleProjection)?;
        if !matches_projection(world, cache, candidate, spec) {
            return Err(BallotError::StaleProjection);
        }
        Ok(self.buffers.actions[index])
    }

    /// Logical actions for deterministic transcripts and authoritative hosts.
    pub fn trusted_actions(&self) -> &[PriorityAction] {
        &self.buffers.actions
    }
}

impl PriorityAction {
    pub const fn rule_gap(self) -> Option<DeferredRule> {
        match self {
            Self::Unsupported(known) => Some(known.rule),
            _ => None,
        }
    }

    fn spec(self) -> ActionSpec {
        match self {
            Self::DiscountedGear(option, mask) => {
                let mut result = Self::Deploy(option).spec();
                result.flags |= mask << 4;
                result
            }
            Self::DiscountedReveal(option, mask) => {
                let mut result = Self::RevealGear(option).spec();
                result.flags |= mask << 4;
                result
            }
            Self::Deploy(option) => ActionSpec {
                kind: match option.kind {
                    DeploymentKind::Unit => PriorityActionKind::PlayUnit,
                    DeploymentKind::Gear => PriorityActionKind::PlayGear,
                } as u16,
                subject: Some(option.choice.source),
                aux: u16::from(option.choice.destination.0),
                flags: match option.kind {
                    DeploymentKind::Unit => option.acceleration as u16,
                    DeploymentKind::Gear => {
                        (u16::from(option.timing == Timing::Reaction) * GEAR_REACTION)
                            | (u16::from(option.timing == Timing::Action) * GEAR_ACTION)
                            | (u16::from(option.choice.accelerate) * GEAR_WAIVE_ENERGY)
                    }
                },
                ..ActionSpec::default()
            },
            Self::Spell(option) => ActionSpec {
                kind: PriorityActionKind::PlaySpell as u16,
                subject: Some(option.source),
                flags: (match option.timing {
                    Timing::Main => 0,
                    Timing::Action => 1,
                    Timing::Reaction => 2,
                    Timing::Resource => 3,
                }) | match option.origin {
                    SpellOrigin::Hand | SpellOrigin::Banish => 0,
                    SpellOrigin::Trash => SPELL_FLOW,
                    SpellOrigin::InstructedHand
                    | SpellOrigin::InstructedTrash
                    | SpellOrigin::InstructedBanish => 0,
                    SpellOrigin::Concealed { .. } => SPELL_CONCEALED,
                },
                aux: match option.origin {
                    SpellOrigin::Concealed { site, .. } => u16::from(site.0),
                    _ => 0,
                },
                ..ActionSpec::default()
            },
            Self::Move(command) => ActionSpec {
                kind: PriorityActionKind::Move as u16,
                aux: u16::from(command.destination.0),
                ..ActionSpec::default()
            },
            Self::Rune(rune) => ActionSpec {
                kind: rune.kind as u16,
                subject: Some(rune.source),
                ..ActionSpec::default()
            },
            Self::LegendResource(action) => action.projection(),
            Self::Hide(option) | Self::HideForEnergy(option) => ActionSpec {
                kind: PriorityActionKind::Hide as u16,
                flags: u16::from(matches!(self, Self::HideForEnergy(_))),
                subject: Some(option.choice.source),
                aux: u16::from(option.choice.site.0),
                ..ActionSpec::default()
            },
            Self::RevealUnit(option) => ActionSpec {
                kind: PriorityActionKind::PlayUnit as u16,
                subject: Some(option.choice.source),
                aux: u16::from(option.choice.destination.0),
                flags: REVEALED_UNIT | option.acceleration as u16,
                ..ActionSpec::default()
            },
            Self::RevealGear(option) => ActionSpec {
                kind: PriorityActionKind::PlayGear as u16,
                subject: Some(option.choice.source),
                aux: u16::from(option.choice.destination.0),
                flags: GEAR_REACTION | GEAR_CONCEALED,
                ..ActionSpec::default()
            },
            Self::ActivateGear(option) => ActionSpec {
                kind: PriorityActionKind::ActivateGear as u16,
                subject: Some(option.source),
                aux: option.slot,
                ..ActionSpec::default()
            },
            Self::EndTurn => ActionSpec {
                kind: PriorityActionKind::EndTurn as u16,
                ..ActionSpec::default()
            },
            Self::Pass => ActionSpec {
                kind: PriorityActionKind::Pass as u16,
                ..ActionSpec::default()
            },
            Self::Unsupported(action) => ActionSpec {
                kind: PriorityActionKind::Deferred as u16,
                subject: action.source,
                target: action.target,
                aux: action.destination.map_or(NO_ZONE, |zone| u16::from(zone.0)),
                flags: action.rule as u16,
                cost_ref: 0,
            },
        }
    }
}

fn matches_projection(
    world: &WorldState,
    cache: &ObservationCache,
    candidate: &CandidateAction,
    spec: &ActionSpec,
) -> bool {
    let matches =
        |handle: Option<OpaqueHandle>, reference: Option<EntityRef>| match (handle, reference) {
            (None, None) => true,
            (Some(handle), Some(reference)) => {
                cache.projected_handle(world, reference) == Some(handle)
            }
            _ => false,
        };
    candidate.kind == spec.kind
        && candidate.aux == spec.aux
        && candidate.flags == spec.flags
        && candidate.cost_ref == spec.cost_ref
        && matches(candidate.subject, spec.subject)
        && matches(candidate.target, spec.target)
}

#[derive(Debug, Eq, PartialEq)]
pub enum BallotError {
    WrongWindow(Window),
    WrongSeat,
    StaleRequest,
    StaleProjection,
    InvalidOption,
    InvalidRune,
    Resource(String),
    TooManyChoices,
    Move(MoveError),
}

impl fmt::Display for BallotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongWindow(window) => write!(f, "priority ballot unavailable in {window:?}"),
            Self::WrongSeat => f.write_str("priority ballot belongs to another seat"),
            Self::StaleRequest => f.write_str("priority ballot is no longer active"),
            Self::StaleProjection => f.write_str("priority ballot projection is stale"),
            Self::InvalidOption => f.write_str("the option is outside the offered ballot"),
            Self::InvalidRune => f.write_str("invalid native rune action"),
            Self::Resource(error) => f.write_str(error),
            Self::TooManyChoices => f.write_str("priority ballot capacity exceeded"),
            Self::Move(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for BallotError {}

pub struct PriorityChoices<'a, 'p> {
    pub deployments: &'a Deployments<'p>,
    pub movement: &'a Movement<'p>,
    pub fields: &'a [BattlefieldControl],
}

#[derive(Clone, Copy, Default)]
pub struct PriorityPrivateOptions<'a> {
    pub spells: &'a [SpellOption],
    pub gear_activations: &'a [GearActivationOption],
    pub hides: &'a [HideOption],
    pub revealed_units: &'a [HiddenUnitOption],
    pub revealed_gear: &'a [HiddenPermanentOption],
}

impl PriorityChoices<'_, '_> {
    pub fn build<T>(
        &self,
        deployment: &DeploymentContext<'_, impl DeploymentState>,
        flow: &TurnFlow<T>,
        request: NonZeroU32,
        route_rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        deferred: &[DeferredAction],
    ) -> Result<PriorityBallotState, BallotError> {
        self.build_with_spells(deployment, flow, request, route_rules, &[], deferred)
    }

    pub fn build_with_spells<T>(
        &self,
        deployment: &DeploymentContext<'_, impl DeploymentState>,
        flow: &TurnFlow<T>,
        request: NonZeroU32,
        route_rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        spells: &[SpellOption],
        deferred: &[DeferredAction],
    ) -> Result<PriorityBallotState, BallotError> {
        let options = PriorityPrivateOptions {
            spells,
            ..PriorityPrivateOptions::default()
        };
        self.build_with_private_options(deployment, flow, request, route_rules, options, deferred)
    }

    pub fn build_with_private_options<T>(
        &self,
        deployment: &DeploymentContext<'_, impl DeploymentState>,
        flow: &TurnFlow<T>,
        request: NonZeroU32,
        route_rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        private: PriorityPrivateOptions<'_>,
        deferred: &[DeferredAction],
    ) -> Result<PriorityBallotState, BallotError> {
        let window = flow.priority().window();
        let Some(actor) = window.seat() else {
            return Ok(PriorityBallotState::Wait(window));
        };
        self.populate_ballot(
            deployment,
            flow,
            PriorityBallot::new(request, actor, window, PriorityBallotBuffers::default()),
            route_rules,
            private,
            deferred,
        )
        .map(PriorityBallotState::Choice)
    }

    pub(crate) fn populate_ballot<T>(
        &self,
        deployment: &DeploymentContext<'_, impl DeploymentState>,
        flow: &TurnFlow<T>,
        mut ballot: PriorityBallot,
        route_rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        private: PriorityPrivateOptions<'_>,
        deferred: &[DeferredAction],
    ) -> Result<PriorityBallot, BallotError> {
        let priority = flow.priority();
        let window = ballot.window();
        let actor = ballot.actor();
        let main = matches!(window, Window::Main(_));
        let deployments = self.deployments.options(deployment, priority, actor);
        let gear = || {
            deployments
                .iter()
                .copied()
                .filter(|option| option.kind == DeploymentKind::Gear)
        };
        if main {
            if flow.phase() != TurnPhase::Main || flow.active() != actor {
                return Err(BallotError::WrongWindow(window));
            }
            for choice in deployments
                .iter()
                .copied()
                .filter(|option| option.kind == DeploymentKind::Unit)
            {
                ballot.push(PriorityAction::Deploy(choice))?;
            }
            let destinations = self
                .movement
                .destinations(deployment.world, flow, self.fields, actor, route_rules)
                .map_err(BallotError::Move)?;
            for destination in destinations {
                ballot.push_unpriced(
                    PriorityAction::Move(MoveCommand { actor, destination }),
                    ActionSpec {
                        kind: PriorityActionKind::Move as u16,
                        aux: u16::from(destination.0),
                        ..ActionSpec::default()
                    },
                )?;
            }
        }
        if !main {
            push_spells(&mut ballot, private.spells)?;
            for choice in deployments
                .iter()
                .copied()
                .filter(|option| option.kind == DeploymentKind::Unit)
            {
                ballot.push(PriorityAction::Deploy(choice))?;
            }
            push_revealed_units(&mut ballot, private.revealed_units)?;
            for choice in gear() {
                ballot.push(PriorityAction::Deploy(choice))?;
            }
            for &option in private.revealed_gear {
                if option.choice.actor != actor {
                    return Err(BallotError::WrongSeat);
                }
                ballot.push(PriorityAction::RevealGear(option))?;
            }
            for &action in deferred {
                ballot.push(PriorityAction::Unsupported(action))?;
            }
        }
        for rune in deployment
            .runes
            .priority_actions(deployment.world, priority, actor)
        {
            ballot.push_unpriced(
                PriorityAction::Rune(rune),
                ActionSpec {
                    kind: rune.kind as u16,
                    subject: Some(rune.source),
                    ..ActionSpec::default()
                },
            )?;
        }
        if main {
            push_revealed_units(&mut ballot, private.revealed_units)?;
            for &option in private.hides {
                if option.choice.actor != actor {
                    return Err(BallotError::WrongSeat);
                }
                ballot.push(PriorityAction::Hide(option))?;
            }
            for choice in gear() {
                ballot.push(PriorityAction::Deploy(choice))?;
            }
            for &option in private.revealed_gear {
                if option.choice.actor != actor {
                    return Err(BallotError::WrongSeat);
                }
                ballot.push(PriorityAction::RevealGear(option))?;
            }
            for &action in deferred {
                ballot.push(PriorityAction::Unsupported(action))?;
            }
        }
        let legend_actions = if deployment.board.has_legend_resources(deployment.world) {
            self.deployments
                .legend_resources()
                .funded_options(
                    deployment.world,
                    deployment.pools,
                    priority,
                    actor,
                    deployment.board,
                    None,
                )
                .map_err(|error| BallotError::Resource(error.to_string()))?
        } else {
            Vec::new()
        };
        for action in legend_actions {
            ballot.push(PriorityAction::LegendResource(action))?;
        }
        if main {
            push_spells(&mut ballot, private.spells)?;
        }
        for &option in private.gear_activations {
            if option.actor != actor {
                return Err(BallotError::WrongSeat);
            }
            ballot.push(PriorityAction::ActivateGear(option))?;
        }
        if main {
            ballot.push_unpriced(
                PriorityAction::EndTurn,
                ActionSpec {
                    kind: PriorityActionKind::EndTurn as u16,
                    ..ActionSpec::default()
                },
            )?;
        } else {
            ballot.push_unpriced(
                PriorityAction::Pass,
                ActionSpec {
                    kind: PriorityActionKind::Pass as u16,
                    ..ActionSpec::default()
                },
            )?;
        }
        Ok(ballot)
    }
}

fn push_spells(ballot: &mut PriorityBallot, spells: &[SpellOption]) -> Result<(), BallotError> {
    for &spell in spells {
        if spell.actor != ballot.actor() {
            return Err(BallotError::WrongSeat);
        }
        ballot.push(PriorityAction::Spell(spell))?;
    }
    Ok(())
}

fn push_revealed_units(
    ballot: &mut PriorityBallot,
    units: &[HiddenUnitOption],
) -> Result<(), BallotError> {
    for &unit in units {
        if unit.choice.actor != ballot.actor() {
            return Err(BallotError::WrongSeat);
        }
        ballot.push(PriorityAction::RevealUnit(unit))?;
    }
    Ok(())
}
