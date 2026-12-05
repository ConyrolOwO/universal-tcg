//! Archived default-route spells and their Chain entry receipts.

#[cfg(test)]
mod tests;

use std::{collections::BTreeMap, fmt, num::NonZeroU32, ops::Range};

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState, ZoneId,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
    play::{
        self, CheckedGroup, CheckedTargets, Delivery, FizzlePolicy, GroupInvalidPolicy, PaidPlay,
        PaymentContext, PaymentReceipt, PlayError, PlayGrant, PlayPolicy, PlayRequest,
        ResourcePools, TargetSelection,
    },
};
use tcg_ir::{
    RuleProgram,
    activation_spec::{ActivationSpecError, ActivationSpecRef, read_activation_spec},
    eval::{EvalContext, ExprHost},
    play_spec::{
        CostOverrideRef, GrantDurationRef, PaymentRef, PlaySpecError, PlaySpecRef, TimingRef,
        chain_target::{ChainEntryKind, ChainResolution, ChainTargetChoice, FinalizedChainItem},
        read_play_spec,
    },
    vm::{Bindings, Origin, TargetBindings, Vm, VmError, VmIntent},
};
use tcg_pack::{ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use crate::{
    has_type, pack_symbol,
    priority::{ChainEntry, ChainId, Priority, PriorityError, Timing, Window},
    resources::{BoxCost, PowerRequirement, ResourceError, RuneRules, printed_box},
    setup::{SeatZone, Zones},
};

/// Views used for live target predicates, continuous timing and cost effects.
pub trait SpellState {
    fn expressions<'s>(&'s self, world: &'s WorldState) -> impl ExprHost + 's;

    fn effective_timing(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        timing: Timing,
    ) -> Timing {
        timing
    }

    fn adjust_printed_box(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        _cost: &mut BoxCost,
    ) {
    }

    /// Report a separately adjudicated resource choice before target declaration.
    fn needs_payment_choice(
        &self,
        _world: &WorldState,
        _actor: SeatId,
        _source: EntityRef,
        _cost: &BoxCost,
        _has_target: bool,
    ) -> bool {
        false
    }
}

pub struct SpellChoice<'a> {
    pub actor: SeatId,
    pub source: EntityRef,
    /// Chosen objects in the order of the archive's target declarations.
    pub targets: &'a [Vec<EntityRef>],
    pub chain_target: Option<ChainId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellOption {
    pub actor: SeatId,
    pub source: EntityRef,
    pub timing: Timing,
    pub energy: u32,
    pub power: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpellGapReason {
    Declaration,
    PaymentChoice,
    TargetTax,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpellGap {
    pub source: EntityRef,
    pub reason: SpellGapReason,
}

/// Gaps describe discovered source cards, with legality left to their rule host.
#[derive(Debug, Default)]
pub struct SpellDiscovery {
    pub options: Vec<SpellOption>,
    pub gaps: Vec<SpellGap>,
}

pub enum SpellDeclaration {
    Ready(PreparedSpell),
    Target(SpellTargetBallot),
}

/// A finalized ordinary declaration ready for the native commit and Chain.
pub struct PreparedSpell {
    option: SpellOption,
    targets: Vec<Vec<EntityRef>>,
}

impl PreparedSpell {
    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub fn choice(&self) -> SpellChoice<'_> {
        SpellChoice {
            actor: self.option.actor,
            source: self.option.source,
            targets: &self.targets,
            chain_target: None,
        }
    }
}

pub const SPELL_TARGET_ACTION: u16 = 0x220;
const SINGLE_TARGET_SCHEMA: ChoiceSchema = ChoiceSchema::Set { min: 1, max: 1 };

pub struct SpellTargetResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

/// A single-target declaration, kept off the Chain until its actor answers.
pub struct SpellTargetBallot {
    request: NonZeroU32,
    option: SpellOption,
    window: Window,
    actions: Vec<ActionSpec>,
}

impl SpellTargetBallot {
    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn option(&self) -> SpellOption {
        self.option
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.option.actor,
            schema: SINGLE_TARGET_SCHEMA,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        seat: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<EntityRef, SpellError> {
        let view = cache.observe_view();
        if seat != self.option.actor || view.viewer != seat {
            return Err(SpellError::WrongTargetSeat);
        }
        if response.request != self.request {
            return Err(SpellError::StaleDeclaration);
        }
        let [index] = response.options else {
            return Err(SpellError::WrongTargetShape);
        };
        let index = usize::from(*index);
        let requested = self
            .actions
            .get(index)
            .ok_or(SpellError::WrongTargetShape)?;
        let visible = view
            .candidates
            .filter(|choices| {
                choices.len() == self.actions.len()
                    && view.choice_schema == Some(SINGLE_TARGET_SCHEMA)
            })
            .and_then(|choices| choices.get(index))
            .filter(|choice| choice.kind == requested.kind)
            .and_then(|choice| choice.subject)
            .and_then(|handle| cache.resolve_handle(world, handle))
            .filter(|&target| requested.subject == Some(target))
            .ok_or(SpellError::StaleDeclaration)?;
        Ok(visible)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastSpell {
    pub definition: CardDefId,
    pub paid: PaidPlay,
    resolve_slot: u32,
    chain_target: Option<ChainTargetChoice>,
    declared_objects: Vec<EntityRef>,
}

impl CastSpell {
    /// Save a subsequent public target declaration for other spells that inspect this Chain item.
    pub fn record_target_declarations(&mut self, objects: &[EntityRef]) {
        self.declared_objects.extend_from_slice(objects);
    }
}

/// A match can use its own payload for units, abilities and triggers alongside spells.
pub trait SpellChainItem: From<CastSpell> {
    fn finalized(&self, id: ChainId, controller: SeatId) -> Option<FinalizedChainItem<'_>>;

    /// The physical object of a Card entry. Activated and triggered entries have no exit.
    fn physical_card(&self) -> Option<EntityRef>;
}

impl SpellChainItem for CastSpell {
    fn finalized(&self, id: ChainId, controller: SeatId) -> Option<FinalizedChainItem<'_>> {
        Some(FinalizedChainItem {
            id: id.get(),
            controller,
            card: self.definition,
            kind: ChainEntryKind::Card,
            declared_objects: &self.declared_objects,
        })
    }

    fn physical_card(&self) -> Option<EntityRef> {
        Some(self.paid.source)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CounterResult<C> {
    Unavailable,
    Prevented,
    Removed {
        entry: ChainEntry<C>,
        moved: Option<EntityRef>,
    },
}

#[derive(Debug)]
pub enum SpellError {
    Unsupported(CardDefId),
    MissingSymbol(&'static str),
    InvalidSource,
    WrongTargetShape,
    WrongTargetSeat,
    StaleDeclaration,
    NeedsRule(SpellGapReason),
    Unaffordable,
    Spec(PlaySpecError),
    Activation(ActivationSpecError),
    Payment(PlayError),
    Priority(PriorityError),
    Resource(ResourceError),
    Vm(VmError),
}

impl fmt::Display for SpellError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(card) => write!(
                f,
                "spell {} needs another archived declaration path",
                card.0
            ),
            Self::MissingSymbol(name) => write!(f, "missing Riftbound archive symbol {name}"),
            Self::InvalidSource => f.write_str("spell source is outside its eligible zone"),
            Self::WrongTargetShape => f.write_str("spell targets do not match the declaration"),
            Self::WrongTargetSeat => f.write_str("spell target request belongs to another seat"),
            Self::StaleDeclaration => f.write_str("spell declaration is no longer current"),
            Self::NeedsRule(reason) => write!(f, "spell declaration needs {reason:?} handling"),
            Self::Unaffordable => f.write_str("insufficient resources for this spell"),
            Self::Spec(error) => error.fmt(f),
            Self::Activation(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
            Self::Priority(error) => error.fmt(f),
            Self::Resource(error) => error.fmt(f),
            Self::Vm(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SpellError {}

impl From<PlaySpecError> for SpellError {
    fn from(error: PlaySpecError) -> Self {
        Self::Spec(error)
    }
}
impl From<ActivationSpecError> for SpellError {
    fn from(error: ActivationSpecError) -> Self {
        Self::Activation(error)
    }
}
impl From<PlayError> for SpellError {
    fn from(error: PlayError) -> Self {
        Self::Payment(error)
    }
}
impl From<PriorityError> for SpellError {
    fn from(error: PriorityError) -> Self {
        Self::Priority(error)
    }
}
impl From<ResourceError> for SpellError {
    fn from(error: ResourceError) -> Self {
        Self::Resource(error)
    }
}
impl From<VmError> for SpellError {
    fn from(error: VmError) -> Self {
        Self::Vm(error)
    }
}
impl From<WorldError> for SpellError {
    fn from(error: WorldError) -> Self {
        Self::Payment(error.into())
    }
}

pub struct Spells<'p> {
    pack: &'p ArchivedGamePack,
    zones: Zones,
    spell_type: u32,
    hand_kind: u8,
    timing_id: [u16; 3],
    action_keyword: u8,
    reaction_keyword: u8,
    deflect_keyword: u8,
    energy: u32,
    payment_sources: BTreeMap<CardDefId, Vec<ActivationSpecRef<'p>>>,
}

impl<'p> Spells<'p> {
    pub fn from_pack(pack: &'p ArchivedGamePack, zones: Zones) -> Result<Self, SpellError> {
        let symbol =
            |kind, name| pack_symbol(pack, kind, name).ok_or(SpellError::MissingSymbol(name));
        let narrow = |kind, name| {
            u8::try_from(symbol(kind, name)?).map_err(|_| SpellError::MissingSymbol(name))
        };
        let timing_ids = ["own_main_priority", "action", "reaction"].map(|name| {
            u16::try_from(symbol("timing", name)?).map_err(|_| SpellError::MissingSymbol(name))
        });
        let [main, action, reaction] = timing_ids;
        Ok(Self {
            pack,
            zones,
            spell_type: symbol("card_type", "spell")?,
            hand_kind: narrow("zone", "hand")?,
            timing_id: [main?, action?, reaction?],
            action_keyword: narrow("keyword", "Action")?,
            reaction_keyword: narrow("keyword", "Reaction")?,
            deflect_keyword: narrow("keyword", "Deflect")?,
            energy: symbol("resource", "energy")?,
            payment_sources: signed_payment_sources(pack)?,
        })
    }

    /// Quote eligible ordinary spells in the acting hand's physical order.
    pub fn discover(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
    ) -> Result<SpellDiscovery, SpellError> {
        let mut discovery = SpellDiscovery::default();
        if priority.window().seat() != Some(actor) {
            return Ok(discovery);
        }
        let hand = self
            .zones
            .owned(actor, SeatZone::Hand)
            .ok_or(SpellError::InvalidSource)?;
        let world = &*context.world;
        let members = world.members(hand).ok_or(WorldError::NoZone(hand))?;
        for &id in members {
            let entity = world.entity(id).ok_or(WorldError::NoEntity(id))?;
            let definition = self
                .pack
                .cards
                .get(entity.definition.0 as usize)
                .ok_or(SpellError::InvalidSource)?;
            if entity.controller != actor || !has_type(definition, self.spell_type) {
                continue;
            }
            let source = world.bind_entity(id).ok_or(SpellError::InvalidSource)?;
            match self.preview_ordinary(context, priority, actor, source) {
                Ok(preview) => discovery.options.push(preview.option),
                Err(
                    SpellError::WrongTargetShape
                    | SpellError::Unaffordable
                    | SpellError::Priority(PriorityError::IllegalTiming(_)),
                ) => (),
                Err(SpellError::Unsupported(_)) => discovery.gaps.push(SpellGap {
                    source,
                    reason: SpellGapReason::Declaration,
                }),
                Err(SpellError::NeedsRule(reason)) => {
                    discovery.gaps.push(SpellGap { source, reason })
                }
                Err(error) => return Err(error),
            }
        }
        Ok(discovery)
    }

    /// Recheck the posted fee and open the next ordinary spell declaration.
    pub fn begin_declaration(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        option: SpellOption,
        request: NonZeroU32,
    ) -> Result<SpellDeclaration, SpellError> {
        let preview = self.preview_ordinary(context, priority, option.actor, option.source)?;
        if preview.option != option {
            return Err(SpellError::StaleDeclaration);
        }
        if preview.targets.is_empty() {
            return Ok(SpellDeclaration::Ready(PreparedSpell {
                option,
                targets: Vec::new(),
            }));
        }
        Ok(SpellDeclaration::Target(SpellTargetBallot {
            request,
            option,
            window: priority.window(),
            actions: preview
                .targets
                .into_iter()
                .map(|target| ActionSpec {
                    kind: SPELL_TARGET_ACTION,
                    subject: Some(target),
                    ..ActionSpec::default()
                })
                .collect(),
        }))
    }

    /// Bind exactly one projected target and re-quote against the live board.
    pub fn declare_target(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        ballot: &SpellTargetBallot,
        cache: &ObservationCache,
        seat: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<PreparedSpell, SpellError> {
        if ballot.window != priority.window() {
            return Err(SpellError::StaleDeclaration);
        }
        let target = ballot.bind(context.world, cache, seat, response)?;
        let option = ballot.option;
        let preview = self.preview_ordinary(context, priority, option.actor, option.source)?;
        if preview.option != option || !preview.targets.contains(&target) {
            return Err(SpellError::StaleDeclaration);
        }
        Ok(PreparedSpell {
            option,
            targets: vec![vec![target]],
        })
    }

    fn preview_ordinary(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<OrdinarySpell, SpellError> {
        let DefaultSpell { spec, timing, .. } =
            self.default_spell(context, priority, actor, source)?;
        let route = spec.default.as_ref().expect("validated default route");
        let target = match (&spec.targets[..], &route.cost_override) {
            ([], _) => None,
            ([target], CostOverrideRef::Base) if target.count == [1, 1] => Some(target),
            _ => return Err(SpellError::NeedsRule(SpellGapReason::Declaration)),
        };
        if spec.chain_target.is_some() || !spec.repeat_costs.is_empty() {
            return Err(SpellError::NeedsRule(SpellGapReason::Declaration));
        }
        let world = &*context.world;
        let view = context.board.expressions(world);
        let empty = Bindings::new();
        let unbound = TargetBindings::new();
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &empty,
            inputs: &empty,
            targets: &unbound,
            actor,
            source,
        };
        let cost = self.box_cost(context, &eval, spec.card, &route.cost_override)?;
        if self.available_payment_source(world, &eval, &cost, target.is_some())?
            || context
                .board
                .needs_payment_choice(world, actor, source, &cost, target.is_some())
        {
            return Err(SpellError::NeedsRule(SpellGapReason::PaymentChoice));
        }
        if context
            .rune_rules
            .quote_box(world, context.pools, actor, &cost)
            .is_none()
        {
            return Err(SpellError::Unaffordable);
        }
        let mut targets = Vec::new();
        if let Some(rule) = target {
            targets = self.ordinary_targets(world, &eval, rule)?;
            if targets.is_empty() {
                return Err(SpellError::WrongTargetShape);
            }
        }
        let power = match cost.power {
            PowerRequirement::None => 0,
            PowerRequirement::OneOf { amount, .. } => amount,
        };
        Ok(OrdinarySpell {
            option: SpellOption {
                actor,
                source,
                timing,
                energy: cost.energy,
                power,
            },
            targets,
        })
    }

    fn available_payment_source(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        cost: &BoxCost,
        has_target: bool,
    ) -> Result<bool, SpellError> {
        let uses_power = has_target || !matches!(cost.power, PowerRequirement::None);
        if cost.energy == 0 && !uses_power {
            return Ok(false);
        }
        let actor_zones = [SeatZone::Base, SeatZone::Legend]
            .into_iter()
            .filter_map(|role| self.zones.owned(eval.actor, role));
        for zone in actor_zones.chain(self.zones.fields) {
            let kind = u32::from(world.zone(zone).ok_or(WorldError::NoZone(zone))?.kind);
            for &id in world.members(zone).ok_or(WorldError::NoZone(zone))? {
                let (Some(source), Some(state)) = (world.bind_entity(id), world.entity(id)) else {
                    continue;
                };
                let Some(activations) = self.payment_sources.get(&state.definition) else {
                    continue;
                };
                let controller = eval.host.controller(source).unwrap_or(state.controller);
                if controller != eval.actor || state.orientation != crate::setup::READY {
                    continue;
                }
                if activations.iter().any(|activation| {
                    activation
                        .active_zones
                        .iter()
                        .any(|active| active.id == kind)
                        && self.relevant_credit(
                            activation,
                            source,
                            eval,
                            cost.energy > 0,
                            uses_power,
                        )
                }) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn relevant_credit(
        &self,
        activation: &ActivationSpecRef<'_>,
        source: EntityRef,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        uses_energy: bool,
        uses_power: bool,
    ) -> bool {
        let candidate = EvalContext {
            program: activation.program(),
            source,
            ..*eval
        };
        if let Some(condition) = activation.condition
            && matches!(candidate.bool(condition.index), Ok(false))
        {
            return false;
        }
        activation
            .cost
            .stages
            .iter()
            .flat_map(|stage| &stage.payments)
            .any(|payment| {
                let PaymentRef::Credit {
                    resource, amount, ..
                } = payment
                else {
                    return false;
                };
                let contributes = if resource.id == self.energy {
                    uses_energy
                } else {
                    uses_power && resource.name.starts_with("power_")
                };
                contributes && !candidate.int(amount.index).is_ok_and(|amount| amount <= 0)
            })
    }

    fn ordinary_targets(
        &self,
        world: &WorldState,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        rule: &tcg_ir::play_spec::TargetSpecRef<'_>,
    ) -> Result<Vec<EntityRef>, SpellError> {
        // V136 orders the two Bases ahead of the Battlefields, then keeps the
        // committed order within each location.
        let bases = (0..world.seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Base));
        let mut targets = Vec::new();
        for zone in bases.chain(self.zones.fields) {
            let members = world.members(zone).ok_or(WorldError::NoZone(zone))?;
            for &id in members {
                let object = world.bind_entity(id).ok_or(WorldError::NoEntity(id))?;
                if !entity_visible_to(world, eval.actor, object, |_, _, _, _| None) {
                    continue;
                }
                let selected = [object];
                let bound = TargetBindings::from([(rule.bind.index, selected.to_vec())]);
                let candidate = EvalContext {
                    targets: &bound,
                    ..*eval
                };
                if !rule
                    .matches_announcement(&candidate, object)
                    .map_err(VmError::from)?
                {
                    continue;
                }
                if let Some(group) = rule.group_constraint
                    && !candidate
                        .group(group.index, &selected)
                        .map_err(VmError::from)?
                {
                    continue;
                }
                let state = world
                    .resolve_entity(object)
                    .ok_or(SpellError::InvalidSource)?;
                let controller = eval.host.controller(object).unwrap_or(state.controller);
                let taxes = eval
                    .host
                    .has_keyword(object, u32::from(self.deflect_keyword))
                    .unwrap_or_else(|| state.keywords.contains(self.deflect_keyword));
                if controller != eval.actor && taxes {
                    return Err(SpellError::NeedsRule(SpellGapReason::TargetTax));
                }
                targets.push(object);
            }
        }
        Ok(targets)
    }

    pub fn quote(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
    ) -> Result<PaymentReceipt, SpellError> {
        let plan = self.prepare(context, priority, choice)?;
        let policy = self.policy(context, &plan);
        Ok(play::quote_play(
            context.world,
            context.pools,
            &policy,
            &plan.request,
        )?)
    }

    pub fn cast(
        &self,
        context: &mut SpellContext<'_, impl SpellState>,
        priority: &mut Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
    ) -> Result<ChainId, SpellError> {
        let plan = self.prepare(context, priority, choice)?;
        let policy = self.policy(context, &plan);
        let paid = play::play(context.world, context.pools, &policy, &plan.request)?;
        let item = CastSpell {
            definition: plan.spec.card,
            declared_objects: paid
                .targets
                .iter()
                .flat_map(|target| target.objects.iter().copied())
                .collect(),
            paid,
            resolve_slot: plan.resolve_slot,
            chain_target: plan.chain_target,
        };
        // The insertion was checked during preparation with this exclusive borrow.
        Ok(priority.announce(plan.request.actor, plan.timing, item.into())?)
    }

    /// Revalidate the exact announced objects and start the archived body.
    /// The caller selects the effect's fizzle policy and runs the VM to completion.
    pub fn start_resolution(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        id: ChainId,
        item: &CastSpell,
        fizzle: FizzlePolicy,
    ) -> Result<Option<Vm<'p>>, SpellError> {
        let spec = read_play_spec(self.pack, item.definition)?
            .ok_or(SpellError::Unsupported(item.definition))?;
        let policy = SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec: &spec,
            announced: announced_bindings(&spec, &item.paid.targets),
            timing: u16::MAX,
        };
        let CheckedTargets::Resolve(groups) = play::revalidate_targets(
            context.world,
            &policy,
            &item.paid,
            if item.chain_target.is_some() {
                FizzlePolicy::KeepIndependentEffects
            } else {
                fizzle
            },
            GroupInvalidPolicy::LoseGroup,
        ) else {
            return Ok(None);
        };
        let mut targets = TargetBindings::new();
        for (spec, group) in spec.targets.iter().zip(groups) {
            let CheckedGroup::Targets(group) = group else {
                unreachable!("LoseGroup does not offer reselection")
            };
            targets.insert(spec.bind.index, group);
        }
        let origin = Origin {
            actor: item.paid.actor,
            source: item.paid.source,
            chain_item: Some(id.get()),
        };
        let vm = if let Some(choice) = item.chain_target {
            let items = finalized_items(priority, Some(id));
            let host = context.board.expressions(context.world);
            Vm::new_with_declared_chain(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                ChainResolution {
                    choice,
                    items: &items,
                    host: &host,
                },
            )?
        } else {
            Vm::new(
                self.pack,
                item.definition,
                item.resolve_slot,
                origin,
                targets,
                Vec::new(),
            )?
        };
        Ok(Some(vm))
    }

    /// Move a still-present spell from the Chain to its owner's Trash.
    pub fn discard_resolved(
        &self,
        world: &mut WorldState,
        item: &CastSpell,
    ) -> Result<Option<EntityRef>, SpellError> {
        let source = item.paid.source;
        let Some(entity) = world.resolve_entity(source) else {
            return Ok(None);
        };
        let chain = self
            .zones
            .owned(item.paid.actor, SeatZone::Chain)
            .ok_or(SpellError::InvalidSource)?;
        if world
            .locate(source.entity)
            .is_none_or(|location| location.zone != chain)
        {
            return Ok(None);
        }
        let trash = self
            .zones
            .owned(entity.owner, SeatZone::Trash)
            .ok_or(SpellError::InvalidSource)?;
        let slot = world.members(trash).ok_or(WorldError::NoZone(trash))?.len() as u16;
        world.move_entity(
            source.entity,
            Location { zone: trash, slot },
            IncarnationChange::Advance,
        )?;
        Ok(world.bind_entity(source.entity))
    }

    /// Apply a resolving counter after the host's prevention query. Moving a
    /// physical card and removing the same lower item have one commit boundary.
    pub fn counter<C: SpellChainItem>(
        &self,
        world: &mut WorldState,
        priority: &mut Priority<C>,
        intent: &VmIntent,
        prevented: impl FnOnce(&WorldState, &ChainEntry<C>) -> bool,
    ) -> Result<Option<CounterResult<C>>, SpellError> {
        let VmIntent::CounterChainItem { item, owner_zone } = *intent else {
            return Ok(None);
        };
        let Window::Resolving(resolving) = priority.window() else {
            return Err(PriorityError::WrongWindow(priority.window()).into());
        };
        let Some(entry) = priority
            .chain()
            .iter()
            .find(|entry| entry.id < resolving && entry.id.get() == item)
        else {
            return Ok(Some(CounterResult::Unavailable));
        };
        if prevented(world, entry) {
            return Ok(Some(CounterResult::Prevented));
        }
        let id = entry.id;
        let moved = if let Some(physical) = entry.payload.physical_card() {
            let owner = world
                .resolve_entity(physical)
                .ok_or(SpellError::InvalidSource)?
                .owner;
            let chain = self
                .zones
                .owned(entry.controller, SeatZone::Chain)
                .ok_or(SpellError::InvalidSource)?;
            if world
                .locate(physical.entity)
                .is_none_or(|location| location.zone != chain)
            {
                return Err(SpellError::InvalidSource);
            }
            let destination = (0..world.zone_count())
                .map(ZoneId)
                .find(|&id| {
                    world.zone(id).is_some_and(|spec| {
                        spec.owner == Some(owner) && u32::from(spec.kind) == owner_zone
                    })
                })
                .ok_or(SpellError::InvalidSource)?;
            let slot = world
                .members(destination)
                .ok_or(WorldError::NoZone(destination))?
                .len() as u16;
            let mark = world.begin()?;
            if let Err(error) = world
                .move_entity(
                    physical.entity,
                    Location {
                        zone: destination,
                        slot,
                    },
                    IncarnationChange::Advance,
                )
                .and_then(|()| world.set_controller(physical.entity, owner))
            {
                world.rollback(mark)?;
                return Err(error.into());
            }
            world.commit(mark)?;
            world.bind_entity(physical.entity)
        } else {
            None
        };
        let entry = priority.remove_lower(id)?;
        Ok(Some(CounterResult::Removed { entry, moved }))
    }

    fn prepare(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        choice: SpellChoice<'_>,
    ) -> Result<SpellPlan<'p>, SpellError> {
        let DefaultSpell {
            spec,
            timing,
            timing_id,
            resolve_slot,
            chain,
        } = self.default_spell(context, priority, choice.actor, choice.source)?;
        let world = &context.world;
        let actor = choice.actor;
        let source = choice.source;
        let route = spec.default.as_ref().expect("validated default route");
        if choice.targets.len() != spec.targets.len() {
            return Err(SpellError::WrongTargetShape);
        }
        let targets = spec
            .targets
            .iter()
            .zip(choice.targets)
            .map(|(target, objects)| TargetSelection {
                spec: target.into(),
                objects: objects.clone(),
            })
            .collect::<Vec<_>>();
        let announced = announced_bindings(&spec, &targets);
        let view = context.board.expressions(world);
        let empty = Bindings::new();
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &view,
            registers: &empty,
            inputs: &empty,
            targets: &announced,
            actor,
            source,
        };
        let chain_target = match (&spec.chain_target, choice.chain_target) {
            (None, None) => None,
            (Some(target), Some(id)) => Some(
                target
                    .choose(&eval, &finalized_items(priority, None), id.get())
                    .map_err(VmError::from)?
                    .ok_or(SpellError::WrongTargetShape)?,
            ),
            _ => return Err(SpellError::WrongTargetShape),
        };
        let cost = self.box_cost(context, &eval, spec.card, &route.cost_override)?;
        let costs = context
            .rune_rules
            .quote_box(world, context.pools, actor, &cost)
            .ok_or(SpellError::Unaffordable)?;
        let request = PlayRequest {
            actor,
            source,
            grant: PlayGrant {
                origin_kinds: vec![self.hand_kind],
                timing: timing_id,
                delivery: Delivery::Queued { zone: chain },
            },
            modes: Vec::new(),
            targets,
            costs,
        };
        Ok(SpellPlan {
            spec,
            timing,
            timing_id,
            resolve_slot,
            request,
            announced,
            chain_target,
        })
    }

    fn default_spell(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        priority: &Priority<impl SpellChainItem>,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<DefaultSpell<'p>, SpellError> {
        let world = &context.world;
        let entity = world
            .resolve_entity(source)
            .ok_or(SpellError::InvalidSource)?;
        if entity.controller != actor
            || self.zones.owned(actor, SeatZone::Hand)
                != world.locate(source.entity).map(|location| location.zone)
        {
            return Err(SpellError::InvalidSource);
        }
        let card = entity.definition;
        let definition = self
            .pack
            .cards
            .get(card.0 as usize)
            .ok_or(SpellError::InvalidSource)?;
        if !has_type(definition, self.spell_type) {
            return Err(SpellError::Unsupported(card));
        }
        let spec = read_play_spec(self.pack, card)?.ok_or(SpellError::Unsupported(card))?;
        let route = spec.default.as_ref().ok_or(SpellError::Unsupported(card))?;
        if spec.additional_cost.is_some()
            || spec.declared_zone.is_some()
            || spec.modes.is_some()
            || spec.ordered_pair.is_some()
            || route.target_filter.is_some()
            || route.condition.is_some()
            || route.exit_replacement.is_some()
            || !matches!(route.duration, GrantDurationRef::Static)
            || !route
                .origin_zones
                .iter()
                .any(|zone| zone.id == u32::from(self.hand_kind))
            || spec
                .targets
                .iter()
                .any(|target| target.stat_budget.is_some())
        {
            return Err(SpellError::Unsupported(card));
        }
        let printed = if entity.keywords.contains(self.reaction_keyword) {
            Timing::Reaction
        } else if entity.keywords.contains(self.action_keyword) {
            Timing::Action
        } else {
            Timing::Main
        };
        let declared = match route.timing {
            TimingRef::Inherit => printed,
            TimingRef::Named(name) => match name.name {
                "own_main_priority" => Timing::Main,
                "action" => Timing::Action,
                "reaction" => Timing::Reaction,
                _ => return Err(SpellError::Unsupported(card)),
            },
            _ => return Err(SpellError::Unsupported(card)),
        };
        let timing = context
            .board
            .effective_timing(world, actor, source, declared);
        priority.check_announcement(actor, timing)?;
        let timing_id = match timing {
            Timing::Main => self.timing_id[0],
            Timing::Action => self.timing_id[1],
            Timing::Reaction => self.timing_id[2],
            Timing::Resource => return Err(SpellError::Unsupported(card)),
        };
        let chain = self
            .zones
            .owned(actor, SeatZone::Chain)
            .ok_or(SpellError::InvalidSource)?;
        let resolve_slot = self.effect_slot(
            card,
            definition.slots.start.to_native()
                ..definition
                    .slots
                    .start
                    .to_native()
                    .checked_add(definition.slots.len.to_native())
                    .ok_or(SpellError::Unsupported(card))?,
        )?;
        Ok(DefaultSpell {
            spec,
            timing,
            timing_id,
            resolve_slot,
            chain,
        })
    }

    fn box_cost(
        &self,
        context: &SpellContext<'_, impl SpellState>,
        eval: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
        card: CardDefId,
        cost_override: &CostOverrideRef<'_>,
    ) -> Result<BoxCost, SpellError> {
        let mut cost = printed_box(self.pack, card)?;
        context
            .board
            .adjust_printed_box(context.world, eval.actor, eval.source, &mut cost);
        match cost_override {
            CostOverrideRef::Base => (),
            CostOverrideRef::Discount(discounts)
                if discounts
                    .iter()
                    .all(|discount| discount.resource.id == self.energy) =>
            {
                cost.energy = cost_override
                    .discounted_base_amount(eval, self.energy, cost.energy)
                    .map_err(VmError::from)?
                    .ok_or(SpellError::Unsupported(card))?;
            }
            _ => return Err(SpellError::Unsupported(card)),
        }
        Ok(cost)
    }

    fn effect_slot(&self, card: CardDefId, slots: Range<u32>) -> Result<u32, SpellError> {
        let mut matching = None;
        for slot in slots {
            let program = RuleProgram::new(self.pack, slot).map_err(VmError::from)?;
            if matches!(program.slot().status, ArchivedSlotStatus::Unimplemented) {
                return Err(SpellError::Unsupported(card));
            }
            if program
                .root()
                .is_some_and(|root| root.tag.to_native() == symbol_tag("resolve"))
                && matching.replace(slot).is_some()
            {
                return Err(SpellError::Unsupported(card));
            }
        }
        matching.ok_or(SpellError::Unsupported(card))
    }

    fn policy<'a, B: SpellState>(
        &'a self,
        context: &SpellContext<'a, B>,
        plan: &'a SpellPlan<'p>,
    ) -> SpellPolicy<'a, 'p, B> {
        SpellPolicy {
            rules: self,
            board: context.board,
            rune_rules: context.rune_rules,
            spec: &plan.spec,
            announced: plan.announced.clone(),
            timing: plan.timing_id,
        }
    }
}

pub struct SpellContext<'a, B> {
    pub world: &'a mut WorldState,
    pub pools: &'a mut ResourcePools,
    pub rune_rules: &'a RuneRules,
    pub board: &'a B,
}

struct DefaultSpell<'p> {
    spec: PlaySpecRef<'p>,
    timing: Timing,
    timing_id: u16,
    resolve_slot: u32,
    chain: ZoneId,
}

struct OrdinarySpell {
    option: SpellOption,
    targets: Vec<EntityRef>,
}

fn signed_payment_sources(
    pack: &ArchivedGamePack,
) -> Result<BTreeMap<CardDefId, Vec<ActivationSpecRef<'_>>>, SpellError> {
    let mut sources: BTreeMap<CardDefId, Vec<_>> = BTreeMap::new();
    for (index, card) in pack.cards.iter().enumerate() {
        let definition = CardDefId(index as u32);
        let start = card.slots.start.to_native();
        for id in start..start + card.slots.len.to_native() {
            let program = RuleProgram::new(pack, id).map_err(VmError::from)?;
            if !matches!(program.slot().kind, ArchivedSlotKind::Effect)
                || !matches!(program.slot().status, ArchivedSlotStatus::Executable)
                || !program
                    .root()
                    .is_some_and(|root| root.tag.to_native() == symbol_tag("activated"))
            {
                continue;
            }
            let Some(spec) = read_activation_spec(pack, definition, id)? else {
                continue;
            };
            if matches!(spec.timing, TimingRef::ImmediateNamed(timing) if timing.name == "resource_ability")
            {
                sources.entry(definition).or_default().push(spec);
            }
        }
    }
    Ok(sources)
}

struct SpellPlan<'p> {
    spec: PlaySpecRef<'p>,
    timing: Timing,
    timing_id: u16,
    resolve_slot: u32,
    request: PlayRequest,
    announced: TargetBindings,
    chain_target: Option<ChainTargetChoice>,
}

struct SpellPolicy<'a, 'p, B> {
    rules: &'a Spells<'p>,
    board: &'a B,
    rune_rules: &'a RuneRules,
    spec: &'a PlaySpecRef<'p>,
    announced: TargetBindings,
    timing: u16,
}

impl<B: SpellState> SpellPolicy<'_, '_, B> {
    fn evaluate(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        query: impl FnOnce(
            &EvalContext<'_, '_, dyn ExprHost + '_>,
        ) -> Result<bool, tcg_ir::eval::EvalError>,
    ) -> bool {
        let host = self.board.expressions(world);
        let empty = Bindings::new();
        let context = EvalContext {
            program: self.spec.program(),
            pack: self.rules.pack,
            host: &host as &dyn ExprHost,
            registers: &empty,
            inputs: &empty,
            targets: &self.announced,
            actor,
            source,
        };
        query(&context).unwrap_or(false)
    }
}

impl<B: SpellState> PlayPolicy for SpellPolicy<'_, '_, B> {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, timing: u16) -> bool {
        timing == self.timing
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, modes: &[u16]) -> bool {
        modes.is_empty()
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        self.evaluate(world, actor, source, |context| {
            context.filter(filter, target)
        })
    }

    fn matches_resolution_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        self.evaluate(world, actor, source, |context| {
            context.filter_at_resolution(filter, target)
        })
    }

    fn matches_group(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        constraint: u32,
        targets: &[EntityRef],
    ) -> bool {
        self.evaluate(world, actor, source, |context| {
            context.group(constraint, targets)
        })
    }

    fn produce(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        ability: u16,
        source: EntityRef,
    ) -> Result<(), PlayError> {
        self.rune_rules
            .produce(context, actor, ability, source)
            .unwrap_or(Err(PlayError::UnsupportedPayment(ability)))
    }
}

fn announced_bindings(spec: &PlaySpecRef<'_>, choices: &[TargetSelection]) -> TargetBindings {
    spec.targets
        .iter()
        .zip(choices)
        .map(|(spec, choice)| (spec.bind.index, choice.objects.clone()))
        .collect()
}

fn finalized_items<C: SpellChainItem>(
    priority: &Priority<C>,
    before: Option<ChainId>,
) -> Vec<FinalizedChainItem<'_>> {
    priority
        .chain()
        .iter()
        .filter(|entry| before.is_none_or(|current| entry.id < current))
        .filter_map(|entry| entry.payload.finalized(entry.id, entry.controller))
        .collect()
}
