//! Checked views of archived play declarations and their shared operands.

#[path = "activation_spec.rs"]
pub mod activation_spec;
#[path = "chain_target.rs"]
pub mod chain_target;
#[path = "completed_play.rs"]
pub mod completed_play;
#[path = "declared_zone.rs"]
pub mod declared_zone;
#[path = "ordered_pair.rs"]
pub mod ordered_pair;
#[path = "replacement_spec.rs"]
pub mod replacement_spec;
#[path = "static_spec.rs"]
pub mod static_spec;
#[path = "trigger_spec.rs"]
pub mod trigger_spec;

use std::{collections::BTreeSet, fmt};

use tcg_core::{
    EntityRef, WorldState, ZoneId,
    concealed::ConcealedRecord,
    play::{
        CheckedGroup, Delivery, PaidPlay, PaymentReceipt, PlayGrant, PlayPolicy,
        StatBudgetReselection, TargetSelection, TargetSpec,
    },
};
use tcg_pack::{ArchivedCardDef, ArchivedSlotKind, ArchivedSlotStatus, CardDefId, symbol_tag};

use crate::{
    ArchivedCellValue, ArchivedExprNode, ArchivedGamePack, ArchivedOperandCell, ProgramError,
    RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    vm::{DeclarationRef, Orientation, decode_orientation},
};
use completed_play::CompletedPlayFilterRef;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlaySpecError {
    Program(ProgramError),
    UnknownCard(CardDefId),
    InvalidSlot(u32),
    InvalidTag { field: &'static str, tag: u32 },
    UnknownField { tag: u32, key: u32 },
    DuplicateField { tag: u32, key: u32 },
    MissingField(&'static str),
    InvalidField(&'static str),
    UnsupportedSimplePlay(&'static str),
}

impl From<ProgramError> for PlaySpecError {
    fn from(error: ProgramError) -> Self {
        Self::Program(error)
    }
}

impl fmt::Display for PlaySpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Program(error) => error.fmt(f),
            Self::UnknownCard(card) => write!(f, "unknown card definition {}", card.0),
            Self::InvalidSlot(slot) => write!(f, "invalid play slot {slot}"),
            Self::InvalidTag { field, tag } => write!(f, "unexpected node tag {tag:#x} in {field}"),
            Self::UnknownField { tag, key } => write!(f, "unknown field {key:#x} in node {tag:#x}"),
            Self::DuplicateField { tag, key } => {
                write!(f, "duplicate field {key:#x} in node {tag:#x}")
            }
            Self::MissingField(field) => write!(f, "missing archived play field {field}"),
            Self::InvalidField(field) => write!(f, "invalid archived play field {field}"),
            Self::UnsupportedSimplePlay(field) => write!(f, "play requires handling {field}"),
        }
    }
}

impl std::error::Error for PlaySpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Program(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextRef<'a> {
    pub index: u32,
    pub value: &'a str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SymbolRef<'a> {
    pub index: u32,
    pub id: u32,
    pub name: &'a str,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExprKind {
    Entity,
    Filter,
    Group,
    Boolean,
    Integer,
    Player,
    Zone,
}

/// The index belongs to the play slot's local pool. The matching VM evaluator
/// interprets the referenced expression and its children when it is used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExprRef {
    pub index: u32,
    pub kind: ExprKind,
}

pub struct PlaySpecRef<'a> {
    pub card: CardDefId,
    pub slot_index: u32,
    pub default: Option<PlayGrantRef<'a>>,
    pub alt_routes: Vec<PlayGrantRef<'a>>,
    pub additional_cost: Option<CostBundleRef<'a>>,
    pub repeat_costs: Vec<RepeatCostRef<'a>>,
    pub entry_after_cost: Option<EntryAfterCostRef<'a>>,
    pub entry_orientation: Option<Orientation>,
    pub concealed: Option<ConcealedPlaySpecRef<'a>>,
    pub extra_destination: Option<ExtraPlayDestinationRef<'a>>,
    pub required_destination: Option<RequiredPlayDestinationRef<'a>>,
    pub timed_destination: Option<TimedPlayDestinationRef<'a>>,
    pub targets: Vec<TargetSpecRef<'a>>,
    pub declared_zone: Option<declared_zone::DeclaredZoneRef<'a>>,
    pub zone_first: Option<declared_zone::ZoneFirstRef<'a>>,
    pub chain_target: Option<chain_target::ChainTargetRef<'a>>,
    pub ordered_pair: Option<ordered_pair::OrderedTargetPairRef<'a>>,
    pub object_disclosure: Option<ObjectDisclosureRef<'a>>,
    pub modes: Option<ModeSelectionRef<'a>>,
    definition: &'a ArchivedCardDef,
    program: RuleProgram<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequiredPlayDestinationRef<'a> {
    pub zone_kind: SymbolRef<'a>,
    pub event: SymbolRef<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjectDisclosureRef<'a> {
    pub filter: Option<ExprRef>,
    pub trait_id: Option<SymbolRef<'a>>,
    pub entry_orientation: Option<Orientation>,
    pub card_type: Option<SymbolRef<'a>>,
    pub keyword: Option<SymbolRef<'a>>,
    pub non_token: bool,
    pub allow_face_down: bool,
    pub secondary: Option<DisclosureSecondaryRef<'a>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisclosureSecondaryRef<'a> {
    pub zone: SymbolRef<'a>,
    pub card_type: SymbolRef<'a>,
    pub maximum: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimedPlayDestinationRef<'a> {
    pub timing: SymbolRef<'a>,
    pub zone_kind: SymbolRef<'a>,
    pub card_type: SymbolRef<'a>,
    pub any_controller: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExtraDestinationRule<'a> {
    ActorAttacking,
    UncontrolledWithout(SymbolRef<'a>),
    OpponentWith(SymbolRef<'a>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExtraPlayDestinationRef<'a> {
    pub rule: ExtraDestinationRule<'a>,
    pub zone_kind: SymbolRef<'a>,
}

impl fmt::Debug for PlaySpecRef<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlaySpecRef")
            .field("card", &self.card)
            .field("slot_index", &self.slot_index)
            .finish_non_exhaustive()
    }
}

impl<'a> PlaySpecRef<'a> {
    pub fn program(&self) -> RuleProgram<'a> {
        self.program
    }

    /// The snapshot's effective card definition remains the source of the base cost.
    pub fn card_definition(&self) -> &'a ArchivedCardDef {
        self.definition
    }

    /// For this card's paid play, use this orientation before emitting entry.
    pub fn entry_orientation(&self, world: &WorldState, play: &PaidPlay) -> Option<Orientation> {
        let source = world.resolve_entity(play.source)?;
        if source.definition != self.card {
            return None;
        }
        self.entry_after_cost
            .filter(|entry| play.receipt.paid_component(entry.cost.index))
            .map(|entry| entry.orientation)
            .or(self.entry_orientation)
    }

    /// Group announced fixed targets in resolution order. Use the quoted
    /// receipt to check the announcement before committing the play, then use
    /// the committed receipt when resolving the single queued item.
    pub fn resolution_targets<'p>(
        &self,
        receipt: &PaymentReceipt,
        announced: &'p [TargetSelection],
    ) -> Result<impl ExactSizeIterator<Item = &'p [TargetSelection]> + use<'p>, PlaySpecError> {
        self.resolution_targets_with_extra(receipt, announced, 0)
    }

    /// Include separately paid executions granted by the host without changing
    /// the archived card's own limits or the target shape checks.
    pub fn resolution_targets_with_extra<'p>(
        &self,
        receipt: &PaymentReceipt,
        announced: &'p [TargetSelection],
        extra: u16,
    ) -> Result<impl ExactSizeIterator<Item = &'p [TargetSelection]> + use<'p>, PlaySpecError> {
        let initial = add_resolutions(1, extra, 1)?;
        let count = self.repeat_costs.iter().try_fold(initial, |count, cost| {
            let paid = receipt.component_count(cost.id.index);
            if paid > usize::from(cost.max_repetitions) {
                return Err(invalid("repeat_costs.paid_count"));
            }
            add_resolutions(count, paid as u16, cost.extra_resolutions)
        })?;
        let stride = self.targets.len();
        let size = stride
            .checked_mul(usize::from(count))
            .ok_or_else(|| invalid("targets.resolutions"))?;
        if announced.len() != size
            || announced
                .iter()
                .zip(self.targets.iter().cycle())
                .any(|(selection, expected)| selection.spec != TargetSpec::from(expected))
        {
            return Err(invalid("targets.resolutions"));
        }
        if self.ordered_pair.is_some()
            && announced.as_chunks::<2>().0.iter().any(|pair| {
                match (pair[0].objects.as_slice(), pair[1].objects.as_slice()) {
                    ([first], [second]) => first.entity == second.entity,
                    ([_], []) => self.targets[1].count[0] != 0,
                    _ => true,
                }
            })
        {
            return Err(invalid("ordered_pair.targets"));
        }
        Ok((0..count).map(move |index| {
            let start = usize::from(index) * stride;
            &announced[start..start + stride]
        }))
    }

    /// Check a paid (or quoted) set of mode fees against the options currently
    /// eligible for announcement. The host supplies mode and target legality.
    pub fn mode_count(
        &self,
        receipt: &PaymentReceipt,
        mut eligible: impl FnMut(&PlayModeRef<'a>) -> bool,
    ) -> Result<[u16; 2], PlaySpecError> {
        let modes = self
            .modes
            .as_ref()
            .ok_or(PlaySpecError::MissingField("modes"))?;
        let extra = self.repeat_costs.iter().try_fold(0_u16, |count, cost| {
            let paid = receipt.component_count(cost.id.index);
            if paid > usize::from(cost.max_repetitions) {
                return Err(invalid("repeat_costs.paid_count"));
            }
            (paid as u16)
                .checked_mul(cost.extra_mode_selections)
                .and_then(|extra| count.checked_add(extra))
                .ok_or_else(|| invalid("modes.count"))
        })?;
        let [min, max] = modes.count;
        let min = min
            .checked_add(extra)
            .ok_or_else(|| invalid("modes.count"))?;
        let max = max
            .checked_add(extra)
            .ok_or_else(|| invalid("modes.count"))?;
        let available = modes.options.iter().filter(|mode| eligible(mode)).count();
        if available == 0 {
            return if min == 0 {
                Ok([0, 0])
            } else {
                Err(invalid("modes.available"))
            };
        }
        if modes.distinct && available < usize::from(min) {
            return Err(invalid("modes.available"));
        }
        let max = if modes.distinct {
            usize::from(max).min(available) as u16
        } else {
            max
        };
        Ok([min, max])
    }

    /// Return announced modes in their locked order after checking count,
    /// identity and uniqueness. The host validates each mode's target group.
    pub fn resolution_modes(
        &self,
        receipt: &PaymentReceipt,
        selected: &[u32],
    ) -> Result<Vec<&PlayModeRef<'a>>, PlaySpecError> {
        let [min, max] = self.mode_count(receipt, |_| true)?;
        if !(usize::from(min)..=usize::from(max)).contains(&selected.len()) {
            return Err(invalid("modes.count"));
        }
        let modes = self
            .modes
            .as_ref()
            .ok_or(PlaySpecError::MissingField("modes"))?;
        let mut seen = BTreeSet::new();
        selected
            .iter()
            .map(|id| {
                if modes.distinct && !seen.insert(*id) {
                    return Err(invalid("modes.duplicate"));
                }
                modes
                    .options
                    .iter()
                    .find(|mode| mode.id.index == *id)
                    .ok_or_else(|| invalid("modes.id"))
            })
            .collect()
    }

    /// Bridge a static default route with no additional decisions into the core
    /// play pipeline. The caller supplies its delivery, inherited timing and base
    /// payment from the selected card definition.
    pub fn simple_default_grant(
        &self,
        inherited_timing: u16,
        delivery: Delivery,
    ) -> Result<PlayGrant, PlaySpecError> {
        let grant = self
            .default
            .as_ref()
            .ok_or(PlaySpecError::MissingField("default"))?;
        for (present, field) in [
            (!self.alt_routes.is_empty(), "alt_routes"),
            (self.additional_cost.is_some(), "additional_cost"),
            (!self.repeat_costs.is_empty(), "repeat_costs"),
            (self.entry_orientation.is_some(), "entry_orientation"),
            (self.concealed.is_some(), "concealed"),
            (!self.targets.is_empty(), "targets"),
            (self.declared_zone.is_some(), "declared_zone"),
            (self.chain_target.is_some(), "chain_target"),
            (self.modes.is_some(), "modes"),
            (grant.target_filter.is_some(), "target_filter"),
            (grant.condition.is_some(), "condition"),
            (grant.exit_replacement.is_some(), "exit_replacement"),
            (
                !matches!(grant.duration, GrantDurationRef::Static),
                "duration",
            ),
            (
                !matches!(grant.cost_override, CostOverrideRef::Base),
                "cost_override",
            ),
        ] {
            if present {
                return Err(PlaySpecError::UnsupportedSimplePlay(field));
            }
        }
        let timing = match grant.timing {
            TimingRef::Inherit => inherited_timing,
            TimingRef::Named(symbol) => u16::try_from(symbol.id).map_err(|_| invalid("timing"))?,
            TimingRef::Immediate | TimingRef::ImmediateNamed(_) => {
                return Err(PlaySpecError::UnsupportedSimplePlay("timing"));
            }
        };
        let origin_kinds = grant
            .origin_zones
            .iter()
            .map(|zone| u8::try_from(zone.id).map_err(|_| invalid("origin_zones")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PlayGrant {
            origin_kinds,
            timing,
            delivery,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EntryAfterCostRef<'a> {
    pub cost: TextRef<'a>,
    pub orientation: Orientation,
}

#[derive(Debug)]
pub struct ConcealedPlaySpecRef<'a> {
    pub origin_zones: Vec<SymbolRef<'a>>,
    pub locked_zone: SymbolRef<'a>,
    pub private_zone: SymbolRef<'a>,
    pub cover_timing: TimingRef<'a>,
    pub cover_cost: CostBundleRef<'a>,
    pub reveal_timing: TimingRef<'a>,
    pub reveal_base_cost: CostOverrideRef<'a>,
    pub target_scope: RevealTargetScope,
    pub reveal_requires_target_candidate: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RevealTargetScope {
    Declared,
    LockedZone,
}

impl RevealTargetScope {
    /// Apply this alongside the regular target predicate on announcement and revalidation.
    pub fn allows(self, locked: ZoneId, current: Option<ZoneId>) -> bool {
        self == Self::Declared || current == Some(locked)
    }
}

impl ConcealedPlaySpecRef<'_> {
    pub fn cover_grant(
        &self,
        world: &WorldState,
        private: ZoneId,
        locked: ZoneId,
        inherited_timing: u16,
    ) -> Result<PlayGrant, PlaySpecError> {
        self.check_placement(world, private, locked)?;
        Self::grant(
            &self.origin_zones,
            self.cover_timing,
            inherited_timing,
            Delivery::Immediate {
                zone: Some(private),
            },
        )
    }

    pub fn reveal_grant(
        &self,
        world: &WorldState,
        record: &ConcealedRecord,
        inherited_timing: u16,
        delivery: Delivery,
    ) -> Result<PlayGrant, PlaySpecError> {
        self.check_placement(world, record.private_zone, record.placement.locked_zone)?;
        Self::grant(
            std::slice::from_ref(&self.private_zone),
            self.reveal_timing,
            inherited_timing,
            delivery,
        )
    }

    pub fn allows_revealed_target(
        &self,
        world: &WorldState,
        record: &ConcealedRecord,
        target: EntityRef,
    ) -> bool {
        let current = world
            .resolve_entity(target)
            .and_then(|_| world.locate(target.entity))
            .map(|location| location.zone);
        self.target_scope
            .allows(record.placement.locked_zone, current)
    }

    /// Check availability separately from the permitted size of the submitted group.
    pub fn reveal_target_candidates_allow(&self, has_legal_candidate: bool) -> bool {
        !self.reveal_requires_target_candidate || has_legal_candidate
    }

    fn check_placement(
        &self,
        world: &WorldState,
        private: ZoneId,
        locked: ZoneId,
    ) -> Result<(), PlaySpecError> {
        for (zone, expected) in [(private, self.private_zone), (locked, self.locked_zone)] {
            if !world
                .zone(zone)
                .is_some_and(|zone| u32::from(zone.kind) == expected.id)
            {
                return Err(invalid("concealed.zones"));
            }
        }
        Ok(())
    }

    fn grant(
        origins: &[SymbolRef<'_>],
        timing: TimingRef<'_>,
        inherited_timing: u16,
        delivery: Delivery,
    ) -> Result<PlayGrant, PlaySpecError> {
        let origin_kinds = origins
            .iter()
            .map(|zone| u8::try_from(zone.id).map_err(|_| invalid("origin_zones")))
            .collect::<Result<_, _>>()?;
        let timing = match timing {
            TimingRef::Named(symbol) => u16::try_from(symbol.id).map_err(|_| invalid("timing"))?,
            TimingRef::Inherit => inherited_timing,
            TimingRef::Immediate | TimingRef::ImmediateNamed(_) => {
                return Err(PlaySpecError::UnsupportedSimplePlay("timing"));
            }
        };
        Ok(PlayGrant {
            origin_kinds,
            timing,
            delivery,
        })
    }
}

#[derive(Debug)]
pub struct PlayGrantRef<'a> {
    pub id: Option<TextRef<'a>>,
    pub origin_zones: Vec<SymbolRef<'a>>,
    pub target_filter: Option<ExprRef>,
    pub timing: TimingRef<'a>,
    pub cost_override: CostOverrideRef<'a>,
    pub condition: Option<ExprRef>,
    pub exit_replacement: Option<ExprRef>,
    pub duration: GrantDurationRef<'a>,
}

/// Decode the same grant shape from an executable instruction's inline operand.
pub fn read_inline_play_grant(
    pack: &ArchivedGamePack,
    reference: DeclarationRef,
) -> Result<PlayGrantRef<'_>, PlaySpecError> {
    let program = RuleProgram::new(pack, reference.slot)?;
    if !matches!(program.slot().status, ArchivedSlotStatus::Executable) {
        return Err(PlaySpecError::InvalidSlot(reference.slot));
    }
    let reader = Reader { pack, program };
    reader.grant(&ArchivedCellValue::Node(reference.node.into()), "grant")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TimingRef<'a> {
    Inherit,
    Named(SymbolRef<'a>),
    Immediate,
    ImmediateNamed(SymbolRef<'a>),
}

#[derive(Debug)]
pub enum CostOverrideRef<'a> {
    Base,
    Alternative(CostBundleRef<'a>),
    Free,
    WaiveBase(SymbolRef<'a>),
    Discount(Vec<ResourceDiscountRef<'a>>),
}

impl CostOverrideRef<'_> {
    /// Apply this route's adjustment to one printed base requirement before
    /// adding any separately selected costs. Other routes use their own prices.
    pub fn discounted_base_amount(
        &self,
        context: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
        resource: u32,
        printed: u32,
    ) -> Result<Option<u32>, EvalError> {
        let discounts = match self {
            Self::Base => return Ok(Some(printed)),
            Self::Discount(discounts) => discounts,
            Self::WaiveBase(waived) => {
                return Ok(Some(if waived.id == resource { 0 } else { printed }));
            }
            Self::Alternative(_) | Self::Free => return Ok(None),
        };
        let Some(discount) = discounts
            .iter()
            .find(|discount| discount.resource.id == resource)
        else {
            return Ok(Some(printed));
        };
        Ok(Some(discount.evaluate(context)?.apply(printed)))
    }
}

#[derive(Debug)]
pub struct ResourceDiscountRef<'a> {
    pub resource: SymbolRef<'a>,
    pub amount: ExprRef,
    pub floor: Option<u32>,
}

impl ResourceDiscountRef<'_> {
    pub fn evaluate(
        &self,
        context: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
    ) -> Result<EvaluatedDiscount, EvalError> {
        Ok(EvaluatedDiscount {
            amount: context.int(self.amount.index)?.max(0) as u32,
            floor: self.floor.unwrap_or(0),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EvaluatedDiscount {
    pub amount: u32,
    pub floor: u32,
}

impl EvaluatedDiscount {
    /// Limit this reduction to the amount that remains above its floor.
    pub fn apply(self, price: u32) -> u32 {
        price - self.amount.min(price.saturating_sub(self.floor))
    }
}

#[derive(Debug)]
pub enum GrantDurationRef<'a> {
    UntilEndOfNextTurn,
    Static,
    UntilEndOfTurn,
    UntilEvent(Box<EventFilterRef<'a>>),
    OneShotImmediate,
}

#[derive(Debug, Clone)]
pub struct EventFilterRef<'a> {
    pub event: SymbolRef<'a>,
    pub player: Option<ExprRef>,
    pub subject: Option<ExprRef>,
    pub from: Option<ExprRef>,
    pub to: Option<ExprRef>,
    pub condition: Option<ExprRef>,
    pub require_last_timing: bool,
    pub completed_play: Option<CompletedPlayFilterRef<'a>>,
}

/// Decode the checked event filter referenced by a delayed registration.
pub fn read_event_filter(
    pack: &ArchivedGamePack,
    reference: DeclarationRef,
) -> Result<EventFilterRef<'_>, PlaySpecError> {
    let program = RuleProgram::new(pack, reference.slot)?;
    if !matches!(program.slot().status, ArchivedSlotStatus::Executable) {
        return Err(PlaySpecError::InvalidSlot(reference.slot));
    }
    Reader { pack, program }.event(&ArchivedCellValue::Node(reference.node.into()))
}

#[derive(Debug, Clone)]
pub struct CostBundleRef<'a> {
    pub stages: Vec<CostStageRef<'a>>,
}

#[derive(Debug, Clone)]
pub struct CostStageRef<'a> {
    pub payments: Vec<PaymentRef<'a>>,
}

#[derive(Debug, Clone)]
pub enum PaymentRef<'a> {
    Resource {
        payer: Option<ExprRef>,
        resource: SymbolRef<'a>,
        amount: ExprRef,
    },
    AnyResource {
        payer: Option<ExprRef>,
        resources: Vec<SymbolRef<'a>>,
        amount: ExprRef,
    },
    VariableResource {
        resources: Vec<SymbolRef<'a>>,
        bind: TextRef<'a>,
    },
    Credit {
        player: ExprRef,
        resource: SymbolRef<'a>,
        amount: ExprRef,
    },
    Object {
        action: ObjectCostActionRef<'a>,
        candidates: ExprRef,
        count: [u16; 2],
        bind: Option<TextRef<'a>>,
    },
}

#[derive(Debug, Clone)]
pub enum ObjectCostActionRef<'a> {
    Discard,
    Sacrifice,
    Destroy,
    Exhaust,
    Reveal,
    Move {
        destination: ExprRef,
    },
    Recycle {
        destination: ExprRef,
    },
    RemoveCounter {
        counter: SymbolRef<'a>,
        amount: ExprRef,
    },
}

#[derive(Debug)]
pub struct RepeatCostRef<'a> {
    pub id: TextRef<'a>,
    pub cost: CostBundleRef<'a>,
    pub max_repetitions: u16,
    pub condition: Option<ExprRef>,
    pub extra_mode_selections: u16,
    pub extra_resolutions: u16,
}

#[derive(Debug)]
pub struct ModeSelectionRef<'a> {
    pub count: [u16; 2],
    pub distinct: bool,
    pub options: Vec<PlayModeRef<'a>>,
}

#[derive(Debug)]
pub struct PlayModeRef<'a> {
    pub chain_target: Option<chain_target::ChainTargetRef<'a>>,
    pub declared_zone: Option<declared_zone::DeclaredZoneRef<'a>>,
    pub id: TextRef<'a>,
    pub condition: Option<ExprRef>,
    pub additional_cost: Option<CostBundleRef<'a>>,
    pub targets: Vec<TargetSpecRef<'a>>,
    /// Slot-local instruction references in the declared execution order.
    pub body: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct TargetSpecRef<'a> {
    pub bind: TextRef<'a>,
    pub count: [u16; 2],
    pub item_filter: ExprRef,
    pub group_constraint: Option<ExprRef>,
    pub stat_budget: Option<StatBudgetRef<'a>>,
    pub distinct_zones: Option<DistinctZones>,
    pub count_at_most_stat: Option<CountAtMostStatRef<'a>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DistinctZones {
    pub lock_at_announcement: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CountAtMostStatRef<'a> {
    pub stat: SymbolRef<'a>,
    pub source_target: TextRef<'a>,
}

impl TargetSpecRef<'_> {
    pub fn matches_announcement(
        &self,
        context: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
        target: EntityRef,
    ) -> Result<bool, EvalError> {
        context.target_filter(self.item_filter.index, target)
    }

    pub fn matches_resolution(
        &self,
        context: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
        target: EntityRef,
    ) -> Result<bool, EvalError> {
        context.filter_at_resolution(self.item_filter.index, target)
    }
}

impl From<&TargetSpecRef<'_>> for TargetSpec {
    fn from(target: &TargetSpecRef<'_>) -> Self {
        Self {
            count: target.count,
            filter: target.item_filter.index,
            group_constraint: target.group_constraint.map(|group| group.index),
        }
    }
}

/// An unbounded target group constrained only by a constant nonnegative stat sum
/// and, when required, by membership in a common zone.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StatBudgetRef<'a> {
    pub stat: SymbolRef<'a>,
    pub limit: u32,
    pub require_same_zone: bool,
}

impl StatBudgetRef<'_> {
    pub fn weight(self, host: &(impl ExprHost + ?Sized), target: EntityRef) -> Option<i32> {
        host.derived_stat(target, self.stat.id)
    }

    pub fn reselection(
        self,
        world: &WorldState,
        policy: &impl PlayPolicy,
        paid: &PaidPlay,
        group: &CheckedGroup,
        host: &(impl ExprHost + ?Sized),
    ) -> Option<StatBudgetReselection> {
        StatBudgetReselection::new(
            world,
            policy,
            paid,
            group,
            self.limit,
            self.require_same_zone,
            |target| self.weight(host, target),
        )
    }
}

/// Read a card's explicit play declaration. The optional result is absent only
/// when the card has no play-slot link. All references are checked within that slot.
pub fn read_play_spec(
    pack: &ArchivedGamePack,
    card: CardDefId,
) -> Result<Option<PlaySpecRef<'_>>, PlaySpecError> {
    let definition = pack
        .cards
        .get(card.0 as usize)
        .ok_or(PlaySpecError::UnknownCard(card))?;
    let Some(slot_index) = definition.play_slot.as_ref().map(|index| index.to_native()) else {
        return Ok(None);
    };
    let start = definition.slots.start.to_native();
    let end = start
        .checked_add(definition.slots.len.to_native())
        .ok_or(PlaySpecError::InvalidSlot(slot_index))?;
    if !(start..end).contains(&slot_index) || end as usize > pack.bytecode.slots.len() {
        return Err(PlaySpecError::InvalidSlot(slot_index));
    }
    let program = RuleProgram::new(pack, slot_index)?;
    let slot = program.slot();
    if !matches!(slot.kind, ArchivedSlotKind::Play)
        || !matches!(slot.status, ArchivedSlotStatus::Executable)
        || slot.binding.is_some()
    {
        return Err(PlaySpecError::InvalidSlot(slot_index));
    }
    let root = program
        .root()
        .ok_or(PlaySpecError::InvalidSlot(slot_index))?;
    let reader = Reader { pack, program };
    let fields = reader.fields(root)?.expect_tag("play_spec")?.shape(&[
        "default",
        "alt_routes",
        "additional_cost",
        "repeat_costs",
        "entry_after_cost",
        "entry_orientation",
        "concealed",
        "extra_destination",
        "required_destination",
        "timed_destination",
        "targets",
        "declared_zone",
        "zone_first",
        "chain_target",
        "ordered_pair",
        "object_disclosure",
        "modes",
    ])?;
    let default = fields.optional("default", |value| reader.grant(value, "default"))?;
    if default.as_ref().is_some_and(|grant| {
        !matches!(
            grant.cost_override,
            CostOverrideRef::Base | CostOverrideRef::Discount(_)
        )
    }) {
        return Err(invalid("default.cost_override"));
    }
    let alt_routes = fields.list("alt_routes", |value| reader.grant(value, "alt_routes"))?;
    unique(
        default
            .iter()
            .chain(&alt_routes)
            .filter_map(|grant| grant.id),
        "route.id",
    )?;
    let repeat_costs = fields.list("repeat_costs", |value| reader.repeat_cost(value))?;
    unique(
        repeat_costs.iter().map(|repeat| repeat.id),
        "repeat_costs.id",
    )?;
    let max_resolutions = repeat_costs.iter().try_fold(1_u16, |count, cost| {
        add_resolutions(count, cost.max_repetitions, cost.extra_resolutions)
    })?;
    let entry_after_cost =
        fields.optional_extension("entry_after_cost", |value| reader.entry_after_cost(value))?;
    let entry_orientation = fields.optional_extension("entry_orientation", |value| {
        orientation(value, "entry_orientation")
    })?;
    let concealed = fields.optional_extension("concealed", |value| reader.concealed(value))?;
    let extra_destination =
        fields.optional_extension("extra_destination", |value| reader.extra_destination(value))?;
    if extra_destination.is_some() && default.is_none() {
        return Err(invalid("extra_destination"));
    }
    let required_destination = fields.optional_extension("required_destination", |value| {
        let fields = reader
            .node(value, "required_destination")?
            .expect_tag("required_destination")?
            .shape(&["zone_kind", "event"])?;
        Ok(RequiredPlayDestinationRef {
            zone_kind: fields.symbol("zone_kind", "zone")?,
            event: fields.symbol("event", "event")?,
        })
    })?;
    if required_destination.is_some() && default.is_none() {
        return Err(invalid("required_destination"));
    }
    let timed_destination =
        fields.optional_extension("timed_destination", |value| reader.timed_destination(value))?;
    if timed_destination.is_some() && default.is_none() {
        return Err(invalid("timed_destination"));
    }
    if let Some(entry) = entry_after_cost
        && !repeat_costs.iter().any(|repeat| repeat.id == entry.cost)
    {
        return Err(invalid("entry_after_cost.cost"));
    }
    let modes = fields.optional("modes", |value| reader.modes(value, slot_index))?;
    if modes.is_none()
        && repeat_costs
            .iter()
            .any(|repeat| repeat.extra_mode_selections != 0)
    {
        return Err(invalid("repeat_costs.extra_mode_selections"));
    }
    let targets = fields.targets()?;
    let ordered_pair = fields.optional_extension("ordered_pair", |value| {
        ordered_pair::read_ordered_pair(reader, value, &targets)
    })?;
    let object_disclosure = fields.optional_extension("object_disclosure", |value| {
        let fields = reader
            .node(value, "object_disclosure")?
            .expect_tag("object_disclosure")?
            .shape(&[
                "trait_id",
                "entry_orientation",
                "card_type",
                "keyword",
                "non_token",
                "allow_face_down",
                "secondary",
                "filter",
            ])?;
        let filter = fields.optional_extension("filter", |value| {
            reader.expr(value, "filter", ExprKind::Filter)
        })?;
        let card_type =
            fields.optional_extension("card_type", |value| reader.symbol(value, "card_type"))?;
        let keyword =
            fields.optional_extension("keyword", |value| reader.symbol(value, "keyword"))?;
        let trait_id =
            fields.optional_extension("trait_id", |value| reader.symbol(value, "trait"))?;
        let entry_orientation = fields.optional_extension("entry_orientation", |value| {
            orientation(value, "entry_orientation")
        })?;
        let non_token = fields
            .optional_extension("non_token", |_| fields.boolean("non_token"))?
            .unwrap_or(false);
        let allow_face_down = fields
            .optional_extension("allow_face_down", |_| fields.boolean("allow_face_down"))?
            .unwrap_or(false);
        let secondary = fields.optional_extension("secondary", |value| {
            let fields = reader
                .node(value, "secondary")?
                .expect_tag("secondary")?
                .shape(&["zone_kind", "card_type", "maximum"])?;
            Ok(DisclosureSecondaryRef {
                zone: fields.symbol("zone_kind", "zone")?,
                card_type: fields.symbol("card_type", "card_type")?,
                maximum: fields.number("maximum")?,
            })
        })?;
        if allow_face_down
            && (filter.is_some() || card_type.is_some() || keyword.is_some() || trait_id.is_some())
            || secondary.is_some_and(|secondary| {
                secondary.maximum == 0
                    || !matches!(targets.as_slice(), [target] if target.count == [1, 1])
            })
        {
            return Err(invalid("object_disclosure"));
        }
        Ok(ObjectDisclosureRef {
            filter,
            trait_id,
            entry_orientation,
            card_type,
            keyword,
            non_token,
            allow_face_down,
            secondary,
        })
    })?;
    if ordered_pair.is_some() && modes.is_some() {
        return Err(invalid("ordered_pair.targets"));
    }
    let declared_zone = fields.optional_extension("declared_zone", |value| {
        declared_zone::read_declared_zone(reader, value, slot_index)
    })?;
    let zone_first = fields.optional_extension("zone_first", |value| {
        declared_zone::read_zone_first(reader, value, slot_index)
    })?;
    if let Some(zone) = zone_first
        && (!matches!(targets.as_slice(), [target] if target.bind == zone.target
            && (matches!(target.count, [0, 1] | [1, 1]) || (target.count==[0,u16::MAX] && target.stat_budget.is_some())) && target.bind != zone.bind)
            || modes.is_some()
            || ordered_pair.is_some()
            || declared_zone.is_some()
            || fields
                .value("additional_cost")
                .is_ok_and(|value| !matches!(value, ArchivedCellValue::Null))
            || !repeat_costs.is_empty()
            || zone.use_locked_zone && concealed.is_none())
    {
        return Err(invalid("zone_first"));
    }
    if let Some(zone) = &declared_zone
        && (modes.is_some()
            || max_resolutions != 1
            || targets.iter().any(|target| target.bind == zone.bind)
            || zone
                .required_if_available
                .is_some_and(|name| !targets.iter().any(|t| t.bind == name && t.count == [0, 1]))
            || zone.following.is_some_and(|(role, bind)| {
                targets.iter().any(|t| t.bind == bind)
                    || !targets.iter().any(|t| t.bind == role && t.count == [1, 1])
            })
            || !targets
                .iter()
                .any(|target| target.bind == zone.target && target.count == [1, 1]))
    {
        return Err(invalid("declared_zone.target"));
    }
    let chain_target = fields.optional_extension("chain_target", |value| {
        chain_target::read_chain_target(reader, value, slot_index, &targets)
    })?;
    if let Some(chain_target) = &chain_target
        && (modes.is_some()
            || declared_zone.is_some()
            || ordered_pair.is_some()
            || zone_first.is_some()
            || (max_resolutions != 1
                && (!targets.is_empty() || chain_target.after_target.is_some())))
    {
        return Err(invalid("chain_target"));
    }
    Ok(Some(PlaySpecRef {
        card,
        slot_index,
        default,
        alt_routes,
        additional_cost: fields.optional("additional_cost", |value| {
            reader.cost(value, "additional_cost")
        })?,
        repeat_costs,
        entry_after_cost,
        entry_orientation,
        concealed,
        extra_destination,
        required_destination,
        timed_destination,
        targets,
        declared_zone,
        zone_first,
        chain_target,
        ordered_pair,
        object_disclosure,
        modes,
        definition,
        program,
    }))
}

#[derive(Clone, Copy)]
struct Reader<'a> {
    pack: &'a ArchivedGamePack,
    program: RuleProgram<'a>,
}

impl<'a> Reader<'a> {
    fn timed_destination(
        self,
        value: &ArchivedCellValue,
    ) -> Result<TimedPlayDestinationRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "timed_destination")?
            .expect_tag("timed_destination")?
            .shape(&["timing", "zone_kind", "card_type", "any_controller"])?;
        Ok(TimedPlayDestinationRef {
            timing: fields.symbol("timing", "timing")?,
            zone_kind: fields.symbol("zone_kind", "zone")?,
            card_type: fields.symbol("card_type", "card_type")?,
            any_controller: fields
                .optional_extension("any_controller", |_| fields.boolean("any_controller"))?
                .unwrap_or(false),
        })
    }

    fn extra_destination(
        self,
        value: &ArchivedCellValue,
    ) -> Result<ExtraPlayDestinationRef<'a>, PlaySpecError> {
        let fields = self.node(value, "extra_destination")?;
        let card_type = || {
            fields
                .shape(&["zone_kind", "card_type"])?
                .symbol("card_type", "card_type")
        };
        let rule = match fields.tag {
            tag if tag == symbol_tag("actor_attacking") => {
                fields.shape(&["zone_kind"])?;
                ExtraDestinationRule::ActorAttacking
            }
            tag if tag == symbol_tag("uncontrolled_without") => {
                ExtraDestinationRule::UncontrolledWithout(card_type()?)
            }
            tag if tag == symbol_tag("opponent_with") => {
                ExtraDestinationRule::OpponentWith(card_type()?)
            }
            _ => return Err(invalid("extra_destination")),
        };
        Ok(ExtraPlayDestinationRef {
            rule,
            zone_kind: fields.symbol("zone_kind", "zone")?,
        })
    }

    fn concealed(
        self,
        value: &ArchivedCellValue,
    ) -> Result<ConcealedPlaySpecRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "concealed")?
            .expect_tag("concealed")?
            .shape(&[
                "origin_zones",
                "locked_zone",
                "private_zone",
                "cover_timing",
                "cover_cost",
                "reveal_timing",
                "reveal_base_cost",
                "target_scope",
                "reveal_requires_target_candidate",
            ])?;
        let origin_zones = fields.list("origin_zones", |value| self.symbol(value, "zone"))?;
        let locked_zone = fields.symbol("locked_zone", "zone")?;
        let private_zone = fields.symbol("private_zone", "zone")?;
        if origin_zones.is_empty() || locked_zone.id == private_zone.id {
            return Err(invalid("concealed.zones"));
        }
        let ArchivedCellValue::Unsigned(scope) = fields.value("target_scope")? else {
            return Err(invalid("target_scope"));
        };
        let target_scope = match scope.to_native() {
            tag if tag == u64::from(symbol_tag("declared")) => RevealTargetScope::Declared,
            tag if tag == u64::from(symbol_tag("locked_zone")) => RevealTargetScope::LockedZone,
            _ => return Err(invalid("target_scope")),
        };
        let reveal_requires_target_candidate =
            match fields.boolean("reveal_requires_target_candidate") {
                Ok(value) => value,
                Err(PlaySpecError::MissingField("reveal_requires_target_candidate")) => false,
                Err(error) => return Err(error),
            };
        Ok(ConcealedPlaySpecRef {
            origin_zones,
            locked_zone,
            private_zone,
            cover_timing: self.timing(fields.value("cover_timing")?)?,
            cover_cost: self.cost(fields.value("cover_cost")?, "cover_cost")?,
            reveal_timing: self.timing(fields.value("reveal_timing")?)?,
            reveal_base_cost: self.cost_override(fields.value("reveal_base_cost")?)?,
            target_scope,
            reveal_requires_target_candidate,
        })
    }

    fn fields(self, node: &'a ArchivedExprNode) -> Result<Fields<'a>, PlaySpecError> {
        Ok(Fields {
            reader: self,
            tag: node.tag.to_native(),
            cells: self.program.operands_in(&node.fields)?,
        })
    }

    fn node(
        self,
        value: &ArchivedCellValue,
        field: &'static str,
    ) -> Result<Fields<'a>, PlaySpecError> {
        let ArchivedCellValue::Node(index) = value else {
            return Err(invalid(field));
        };
        self.fields(self.program.node(index.to_native())?)
    }

    fn text(
        self,
        value: &ArchivedCellValue,
        field: &'static str,
    ) -> Result<TextRef<'a>, PlaySpecError> {
        let ArchivedCellValue::String(index) = value else {
            return Err(invalid(field));
        };
        let index = index.to_native();
        Ok(TextRef {
            index,
            value: self.string(index, field)?,
        })
    }

    fn string(self, index: u32, field: &'static str) -> Result<&'a str, PlaySpecError> {
        self.pack
            .strings
            .get(index as usize)
            .map(|text| text.as_str())
            .filter(|text| !text.is_empty())
            .ok_or_else(|| invalid(field))
    }

    fn symbol(
        self,
        value: &ArchivedCellValue,
        namespace: &'static str,
    ) -> Result<SymbolRef<'a>, PlaySpecError> {
        let ArchivedCellValue::Symbol(index) = value else {
            return Err(invalid(namespace));
        };
        let index = index.to_native();
        let symbol = self
            .pack
            .schema
            .symbols
            .get(index as usize)
            .ok_or_else(|| invalid(namespace))?;
        if self.string(symbol.kind.to_native(), namespace)? != namespace {
            return Err(invalid(namespace));
        }
        Ok(SymbolRef {
            index,
            id: symbol.id.to_native(),
            name: self.string(symbol.name.to_native(), namespace)?,
        })
    }

    fn expr(
        self,
        value: &ArchivedCellValue,
        field: &'static str,
        kind: ExprKind,
    ) -> Result<ExprRef, PlaySpecError> {
        let ArchivedCellValue::Node(index) = value else {
            return Err(invalid(field));
        };
        let fields = self.fields(self.program.node(index.to_native())?)?;
        if !kind
            .tags()
            .iter()
            .any(|name| fields.tag == symbol_tag(name))
        {
            return Err(PlaySpecError::InvalidTag {
                field,
                tag: fields.tag,
            });
        }
        if fields.tag == symbol_tag("constant") {
            let value = fields.shape(&["value"])?.value("value")?;
            if !matches!(
                (kind, value),
                (ExprKind::Boolean, ArchivedCellValue::Bool(_))
                    | (ExprKind::Integer, ArchivedCellValue::Int(_))
            ) {
                return Err(invalid(field));
            }
        }
        Ok(ExprRef {
            index: index.to_native(),
            kind,
        })
    }

    fn stat_budget(self, group: ExprRef) -> Result<Option<StatBudgetRef<'a>>, PlaySpecError> {
        let fields = self.fields(self.program.node(group.index)?)?;
        let (cap, require_same_zone) = if fields.tag == symbol_tag("all") {
            let members = fields.list("constraints", |value| self.node(value, "constraints"))?;
            let [first, second] = members.as_slice() else {
                return Ok(None);
            };
            let (zone, cap) = if first.tag == symbol_tag("same_zone") {
                (first, second)
            } else {
                (second, first)
            };
            if zone.tag != symbol_tag("same_zone") || cap.tag != symbol_tag("sum_nonnegative_stat")
            {
                return Ok(None);
            }
            fields.shape(&["constraints"])?;
            zone.shape(&[])?;
            (*cap, true)
        } else if fields.tag == symbol_tag("sum_nonnegative_stat") {
            (fields, false)
        } else {
            return Ok(None);
        };
        cap.shape(&["stat", "comparison", "right"])?;
        let comparison = self.node(cap.value("comparison")?, "comparison")?;
        let right = self.node(cap.value("right")?, "right")?;
        if comparison.tag != symbol_tag("less_or_equal") || right.tag != symbol_tag("constant") {
            return Ok(None);
        }
        comparison.shape(&[])?;
        let ArchivedCellValue::Int(value) = right.shape(&["value"])?.value("value")? else {
            return Err(invalid("group_constraint"));
        };
        let Ok(limit) = u32::try_from(value.to_native()) else {
            return Ok(None);
        };
        Ok(Some(StatBudgetRef {
            stat: cap.symbol("stat", "stat")?,
            limit,
            require_same_zone,
        }))
    }

    fn grant(
        self,
        value: &ArchivedCellValue,
        field: &'static str,
    ) -> Result<PlayGrantRef<'a>, PlaySpecError> {
        let fields = self.node(value, field)?.expect_tag(field)?.shape(&[
            "id",
            "origin_zones",
            "target_filter",
            "timing",
            "cost_override",
            "condition",
            "exit_replacement",
            "duration",
        ])?;
        let origin_zones = fields.list("origin_zones", |value| self.symbol(value, "zone"))?;
        if origin_zones.is_empty() {
            return Err(invalid("origin_zones"));
        }
        Ok(PlayGrantRef {
            id: fields.optional_text("id")?,
            origin_zones,
            target_filter: fields.optional_expr("target_filter", ExprKind::Filter)?,
            timing: self.timing(fields.value("timing")?)?,
            cost_override: self.cost_override(fields.value("cost_override")?)?,
            condition: fields.optional_expr("condition", ExprKind::Boolean)?,
            exit_replacement: fields.optional_expr("exit_replacement", ExprKind::Zone)?,
            duration: self.duration(fields.value("duration")?)?,
        })
    }

    fn timing(self, value: &ArchivedCellValue) -> Result<TimingRef<'a>, PlaySpecError> {
        let fields = self.node(value, "timing")?;
        match fields.variant(
            "timing",
            &["inherit", "named", "immediate", "immediate_named"],
        )? {
            "inherit" => fields.empty(TimingRef::Inherit),
            "named" => Ok(TimingRef::Named(
                fields.shape(&["timing"])?.symbol("timing", "timing")?,
            )),
            "immediate_named" => Ok(TimingRef::ImmediateNamed(
                fields.shape(&["timing"])?.symbol("timing", "timing")?,
            )),
            _ => fields.empty(TimingRef::Immediate),
        }
    }

    fn cost_override(
        self,
        value: &ArchivedCellValue,
    ) -> Result<CostOverrideRef<'a>, PlaySpecError> {
        let fields = self.node(value, "cost_override")?;
        match fields.variant(
            "cost_override",
            &["base", "alternative", "free", "discount", "waive_base"],
        )? {
            "base" => fields.empty(CostOverrideRef::Base),
            "free" => fields.empty(CostOverrideRef::Free),
            "waive_base" => Ok(CostOverrideRef::WaiveBase(
                fields
                    .shape(&["resource"])?
                    .symbol("resource", "resource")?,
            )),
            "alternative" => Ok(CostOverrideRef::Alternative(
                self.cost(fields.shape(&["cost"])?.value("cost")?, "cost")?,
            )),
            _ => Ok(CostOverrideRef::Discount(
                fields
                    .shape(&["adjustments"])?
                    .list("adjustments", |value| {
                        let fields = self
                            .node(value, "adjustments")?
                            .expect_tag("adjustments")?
                            .shape(&["resource", "amount", "floor"])?;
                        Ok(ResourceDiscountRef {
                            resource: fields.symbol("resource", "resource")?,
                            amount: fields.expr("amount", ExprKind::Integer)?,
                            floor: fields.optional_extension("floor", |value| {
                                let ArchivedCellValue::Unsigned(value) = value else {
                                    return Err(invalid("floor"));
                                };
                                u32::try_from(value.to_native()).map_err(|_| invalid("floor"))
                            })?,
                        })
                    })?,
            )),
        }
    }

    fn duration(self, value: &ArchivedCellValue) -> Result<GrantDurationRef<'a>, PlaySpecError> {
        let fields = self.node(value, "duration")?;
        match fields.variant(
            "duration",
            &[
                "static",
                "until_end_of_turn",
                "until_event",
                "one_shot_immediate",
                "until_end_of_next_turn",
            ],
        )? {
            "static" => fields.empty(GrantDurationRef::Static),
            "until_end_of_turn" => fields.empty(GrantDurationRef::UntilEndOfTurn),
            "until_end_of_next_turn" => fields.empty(GrantDurationRef::UntilEndOfNextTurn),
            "until_event" => Ok(GrantDurationRef::UntilEvent(Box::new(
                self.event(fields.shape(&["event"])?.value("event")?)?,
            ))),
            _ => fields.empty(GrantDurationRef::OneShotImmediate),
        }
    }

    fn event(self, value: &ArchivedCellValue) -> Result<EventFilterRef<'a>, PlaySpecError> {
        let fields = self.node(value, "event")?.expect_tag("event")?.shape(&[
            "event",
            "player",
            "subject",
            "from",
            "to",
            "condition",
            "require_last_timing",
            "completed_play",
        ])?;
        let event = fields.symbol("event", "event")?;
        let completed_play =
            fields.optional_extension("completed_play", |value| self.completed_play(value))?;
        if completed_play.is_some()
            && !matches!(
                event.name,
                "play_card"
                    | "completed_play"
                    | "immediate_completed_play"
                    | "completed_play_before_observers"
                    | "completed_play_after_observers"
            )
        {
            return Err(invalid("event.completed_play"));
        }
        Ok(EventFilterRef {
            event,
            player: fields.optional_expr("player", ExprKind::Player)?,
            subject: fields.optional_expr("subject", ExprKind::Filter)?,
            from: fields.optional_expr("from", ExprKind::Zone)?,
            to: fields.optional_expr("to", ExprKind::Zone)?,
            condition: fields.optional_expr("condition", ExprKind::Boolean)?,
            require_last_timing: fields.boolean("require_last_timing")?,
            completed_play,
        })
    }

    fn cost(
        self,
        value: &ArchivedCellValue,
        field: &'static str,
    ) -> Result<CostBundleRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, field)?
            .expect_tag(field)?
            .shape(&["stages"])?;
        let stages = fields.list("stages", |value| {
            let fields = self
                .node(value, "stages")?
                .expect_tag("stages")?
                .shape(&["payments"])?;
            Ok(CostStageRef {
                payments: fields.list("payments", |value| self.payment(value))?,
            })
        })?;
        Ok(CostBundleRef { stages })
    }

    fn payment(self, value: &ArchivedCellValue) -> Result<PaymentRef<'a>, PlaySpecError> {
        let fields = self.node(value, "payments")?;
        match fields.variant(
            "payments",
            &[
                "resource",
                "any_resource",
                "variable_resource",
                "credit",
                "object",
            ],
        )? {
            "resource" => {
                let fields = fields.shape(&["payer", "resource", "amount"])?;
                Ok(PaymentRef::Resource {
                    payer: fields.optional_expr("payer", ExprKind::Player)?,
                    resource: fields.symbol("resource", "resource")?,
                    amount: fields.expr("amount", ExprKind::Integer)?,
                })
            }
            kind @ ("any_resource" | "variable_resource") => {
                let fields = if kind == "variable_resource" {
                    fields.shape(&["resources", "bind"])?
                } else {
                    fields.shape(&["payer", "resources", "amount"])?
                };
                let resources = fields.list("resources", |value| self.symbol(value, "resource"))?;
                let distinct: BTreeSet<_> = resources.iter().map(|resource| resource.id).collect();
                if resources.is_empty() || resources.len() != distinct.len() {
                    return Err(invalid("resources"));
                }
                if kind == "variable_resource" {
                    return Ok(PaymentRef::VariableResource {
                        resources,
                        bind: fields.text("bind")?,
                    });
                }
                Ok(PaymentRef::AnyResource {
                    payer: fields.optional_expr("payer", ExprKind::Player)?,
                    resources,
                    amount: fields.expr("amount", ExprKind::Integer)?,
                })
            }
            "credit" => {
                let fields = fields.shape(&["player", "resource", "amount"])?;
                Ok(PaymentRef::Credit {
                    player: fields.expr("player", ExprKind::Player)?,
                    resource: fields.symbol("resource", "resource")?,
                    amount: fields.expr("amount", ExprKind::Integer)?,
                })
            }
            _ => {
                let fields = fields.shape(&["action", "candidates", "count", "bind"])?;
                Ok(PaymentRef::Object {
                    action: self.action(fields.value("action")?)?,
                    candidates: fields.expr("candidates", ExprKind::Filter)?,
                    count: fields.count()?,
                    bind: fields.optional_text("bind")?,
                })
            }
        }
    }

    fn action(self, value: &ArchivedCellValue) -> Result<ObjectCostActionRef<'a>, PlaySpecError> {
        let fields = self.node(value, "action")?;
        match fields.variant(
            "action",
            &[
                "discard",
                "sacrifice",
                "destroy",
                "exhaust",
                "reveal",
                "move",
                "recycle",
                "remove_counter",
            ],
        )? {
            "discard" => fields.empty(ObjectCostActionRef::Discard),
            "sacrifice" => fields.empty(ObjectCostActionRef::Sacrifice),
            "destroy" => fields.empty(ObjectCostActionRef::Destroy),
            "exhaust" => fields.empty(ObjectCostActionRef::Exhaust),
            "reveal" => fields.empty(ObjectCostActionRef::Reveal),
            "move" => Ok(ObjectCostActionRef::Move {
                destination: fields
                    .shape(&["destination"])?
                    .expr("destination", ExprKind::Zone)?,
            }),
            "recycle" => Ok(ObjectCostActionRef::Recycle {
                destination: fields
                    .shape(&["destination"])?
                    .expr("destination", ExprKind::Zone)?,
            }),
            _ => {
                let fields = fields.shape(&["counter", "amount"])?;
                Ok(ObjectCostActionRef::RemoveCounter {
                    counter: fields.symbol("counter", "counter")?,
                    amount: fields.expr("amount", ExprKind::Integer)?,
                })
            }
        }
    }

    fn repeat_cost(self, value: &ArchivedCellValue) -> Result<RepeatCostRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "repeat_costs")?
            .expect_tag("repeat_costs")?
            .shape(&[
                "id",
                "cost",
                "max_repetitions",
                "condition",
                "extra_mode_selections",
                "extra_resolutions",
            ])?;
        let max_repetitions = fields.number("max_repetitions")?;
        if max_repetitions == 0 {
            return Err(invalid("max_repetitions"));
        }
        let extra_resolutions = fields
            .optional_extension("extra_resolutions", |value| {
                unsigned(value, "extra_resolutions")
            })?
            .unwrap_or_default();
        Ok(RepeatCostRef {
            id: fields.text("id")?,
            cost: self.cost(fields.value("cost")?, "cost")?,
            max_repetitions,
            condition: fields.optional_expr("condition", ExprKind::Boolean)?,
            extra_mode_selections: fields.number("extra_mode_selections")?,
            extra_resolutions,
        })
    }

    fn entry_after_cost(
        self,
        value: &ArchivedCellValue,
    ) -> Result<EntryAfterCostRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "entry_after_cost")?
            .expect_tag("entry_after_cost")?
            .shape(&["cost", "orientation"])?;
        Ok(EntryAfterCostRef {
            cost: fields.text("cost")?,
            orientation: orientation(fields.value("orientation")?, "entry_after_cost.orientation")?,
        })
    }

    fn modes(
        self,
        value: &ArchivedCellValue,
        slot_index: u32,
    ) -> Result<ModeSelectionRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "modes")?
            .expect_tag("modes")?
            .shape(&["count", "distinct", "options"])?;
        let count = fields.count()?;
        let distinct = fields.boolean("distinct")?;
        let options = fields.list("options", |value| self.mode(value, slot_index))?;
        if count[0] > 0
            && (options.is_empty() || (distinct && usize::from(count[0]) > options.len()))
        {
            return Err(invalid("modes.count"));
        }
        unique(options.iter().map(|mode| mode.id), "modes.options.id")?;
        Ok(ModeSelectionRef {
            count,
            distinct,
            options,
        })
    }

    fn mode(
        self,
        value: &ArchivedCellValue,
        slot_index: u32,
    ) -> Result<PlayModeRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "options")?
            .expect_tag("options")?
            .shape(&[
                "id",
                "condition",
                "additional_cost",
                "targets",
                "body",
                "declared_zone",
                "chain_target",
            ])?;
        let targets = fields.targets()?;
        let declared_zone = fields.optional_extension("declared_zone", |value| {
            declared_zone::read_declared_zone(self, value, slot_index)
        })?;
        let chain_target = fields.optional_extension("chain_target", |value| {
            chain_target::read_chain_target(self, value, slot_index, &targets)
        })?;
        if let Some(zone) = &declared_zone
            && (!matches!(targets.as_slice(), [t] if t.bind == zone.target && t.count == [1, 1])
                || zone.following.is_some())
        {
            return Err(invalid("mode.declared_zone"));
        }
        if chain_target.is_some() && !targets.is_empty() {
            return Err(invalid("mode.chain_target"));
        }
        Ok(PlayModeRef {
            declared_zone,
            chain_target,
            id: fields.text("id")?,
            condition: fields.optional_expr("condition", ExprKind::Boolean)?,
            additional_cost: fields.optional("additional_cost", |value| {
                self.cost(value, "additional_cost")
            })?,
            targets,
            body: fields.body()?,
        })
    }
}

#[derive(Clone, Copy)]
struct Fields<'a> {
    reader: Reader<'a>,
    tag: u32,
    cells: &'a [ArchivedOperandCell],
}

impl<'a> Fields<'a> {
    fn body(self) -> Result<Vec<u32>, PlaySpecError> {
        self.list("body", |value| {
            let ArchivedCellValue::Instruction(index) = value else {
                return Err(invalid("body"));
            };
            let index = index.to_native();
            self.reader.program.opcode(index)?;
            self.reader.program.instruction_fields(index)?;
            Ok(index)
        })
    }

    fn expect_tag(self, expected: &'static str) -> Result<Self, PlaySpecError> {
        self.variant(expected, &[expected])?;
        Ok(self)
    }

    fn variant(
        self,
        field: &'static str,
        names: &[&'static str],
    ) -> Result<&'static str, PlaySpecError> {
        names
            .iter()
            .copied()
            .find(|name| self.tag == symbol_tag(name))
            .ok_or(PlaySpecError::InvalidTag {
                field,
                tag: self.tag,
            })
    }

    fn shape(self, fields: &[&str]) -> Result<Self, PlaySpecError> {
        for (index, cell) in self.cells.iter().enumerate() {
            let key = cell.key.to_native();
            if !fields.iter().any(|field| key == symbol_tag(field)) {
                return Err(PlaySpecError::UnknownField { tag: self.tag, key });
            }
            if self.cells[..index]
                .iter()
                .any(|prior| prior.key.to_native() == key)
            {
                return Err(PlaySpecError::DuplicateField { tag: self.tag, key });
            }
        }
        Ok(self)
    }

    fn empty<T>(self, result: T) -> Result<T, PlaySpecError> {
        self.shape(&[])?;
        Ok(result)
    }

    fn value(self, field: &'static str) -> Result<&'a ArchivedCellValue, PlaySpecError> {
        self.cells
            .iter()
            .find(|cell| cell.key.to_native() == symbol_tag(field))
            .map(|cell| &cell.value)
            .ok_or(PlaySpecError::MissingField(field))
    }

    fn optional<T>(
        self,
        field: &'static str,
        map: impl FnOnce(&'a ArchivedCellValue) -> Result<T, PlaySpecError>,
    ) -> Result<Option<T>, PlaySpecError> {
        match self.value(field)? {
            ArchivedCellValue::Null => Ok(None),
            value => map(value).map(Some),
        }
    }

    /// An optional field introduced after the original archive layout.
    fn optional_extension<T>(
        self,
        field: &'static str,
        map: impl FnOnce(&'a ArchivedCellValue) -> Result<T, PlaySpecError>,
    ) -> Result<Option<T>, PlaySpecError> {
        match self.value(field) {
            Err(PlaySpecError::MissingField(_)) | Ok(ArchivedCellValue::Null) => Ok(None),
            Ok(value) => map(value).map(Some),
            Err(error) => Err(error),
        }
    }

    fn list<T>(
        self,
        field: &'static str,
        mut map: impl FnMut(&'a ArchivedCellValue) -> Result<T, PlaySpecError>,
    ) -> Result<Vec<T>, PlaySpecError> {
        let ArchivedCellValue::List(span) = self.value(field)? else {
            return Err(invalid(field));
        };
        self.reader
            .program
            .operands_in(span)?
            .iter()
            .map(|cell| {
                if cell.key.to_native() != 0 {
                    return Err(invalid(field));
                }
                map(&cell.value)
            })
            .collect()
    }

    fn count(self) -> Result<[u16; 2], PlaySpecError> {
        let ArchivedCellValue::List(span) = self.value("count")? else {
            return Err(invalid("count"));
        };
        let [min, max] = self.reader.program.operands_in(span)? else {
            return Err(invalid("count"));
        };
        if min.key.to_native() != 0 || max.key.to_native() != 0 {
            return Err(invalid("count"));
        }
        let min = unsigned(&min.value, "count")?;
        let max = unsigned(&max.value, "count")?;
        if min > max {
            return Err(invalid("count"));
        }
        Ok([min, max])
    }

    fn number(self, field: &'static str) -> Result<u16, PlaySpecError> {
        unsigned(self.value(field)?, field)
    }

    fn boolean(self, field: &'static str) -> Result<bool, PlaySpecError> {
        let ArchivedCellValue::Bool(value) = self.value(field)? else {
            return Err(invalid(field));
        };
        Ok(*value)
    }

    fn text(self, field: &'static str) -> Result<TextRef<'a>, PlaySpecError> {
        self.reader.text(self.value(field)?, field)
    }

    fn symbol(
        self,
        field: &'static str,
        namespace: &'static str,
    ) -> Result<SymbolRef<'a>, PlaySpecError> {
        self.reader.symbol(self.value(field)?, namespace)
    }

    fn optional_text(self, field: &'static str) -> Result<Option<TextRef<'a>>, PlaySpecError> {
        self.optional(field, |value| self.reader.text(value, field))
    }

    fn expr(self, field: &'static str, kind: ExprKind) -> Result<ExprRef, PlaySpecError> {
        self.reader.expr(self.value(field)?, field, kind)
    }

    fn optional_expr(
        self,
        field: &'static str,
        kind: ExprKind,
    ) -> Result<Option<ExprRef>, PlaySpecError> {
        self.optional(field, |value| self.reader.expr(value, field, kind))
    }

    fn targets(self) -> Result<Vec<TargetSpecRef<'a>>, PlaySpecError> {
        let targets = self.list("targets", |value| {
            let fields = self
                .reader
                .node(value, "targets")?
                .expect_tag("targets")?
                .shape(&["bind", "count", "item_filter", "group_constraint"])?;
            let count = fields.count()?;
            let group_constraint = fields.optional_expr("group_constraint", ExprKind::Group)?;
            let stat_budget = match group_constraint {
                Some(group) if count == [0, u16::MAX] => self.reader.stat_budget(group)?,
                _ => None,
            };
            let distinct_zones = match group_constraint {
                Some(group) => {
                    let expression = self.reader.fields(self.reader.program.node(group.index)?)?;
                    if expression.tag == symbol_tag("distinct_zones") {
                        Some(DistinctZones {
                            lock_at_announcement: expression
                                .optional("lock_at_announcement", |value| {
                                    let ArchivedCellValue::Bool(value) = value else {
                                        return Err(invalid("lock_at_announcement"));
                                    };
                                    Ok(*value)
                                })?
                                .unwrap_or(false),
                        })
                    } else {
                        None
                    }
                }
                None => None,
            };
            let count_at_most_stat = if let Some(group) = group_constraint {
                let expression = self.reader.fields(self.reader.program.node(group.index)?)?;
                if expression.tag == symbol_tag("count_at_most_stat") {
                    let source = self.reader.node(expression.value("source")?, "source")?;
                    if source.tag == symbol_tag("target") {
                        Some(CountAtMostStatRef {
                            stat: expression.symbol("stat", "stat")?,
                            source_target: source.text("bind")?,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            Ok(TargetSpecRef {
                bind: fields.text("bind")?,
                count,
                item_filter: fields.expr("item_filter", ExprKind::Filter)?,
                group_constraint,
                stat_budget,
                distinct_zones,
                count_at_most_stat,
            })
        })?;
        unique(targets.iter().map(|target| target.bind), "targets.bind")?;
        Ok(targets)
    }
}

impl ExprKind {
    fn tags(self) -> &'static [&'static str] {
        match self {
            Self::Entity => &[
                "self",
                "current_target",
                "root_candidate",
                "register",
                "target",
                "input",
            ],
            Self::Filter => &[
                "any",
                "is_token",
                "entity",
                "same_allocation",
                "same_definition",
                "same_printed_name",
                "printed_list_contains",
                "in_set",
                "in_zone",
                "zone_kind",
                "card_type",
                "trait",
                "keyword",
                "orientation",
                "controlled_by",
                "owned_by",
                "related_to",
                "related_from",
                "compare",
                "all",
                "any_of",
                "not",
                "at_declaration",
            ],
            Self::Group => &[
                "same_zone",
                "distinct_zones",
                "count_at_most_stat",
                "sum_stat",
                "sum_nonnegative_stat",
                "all",
                "any",
                "not",
            ],
            Self::Boolean => &[
                "constant",
                "register",
                "input",
                "not",
                "all",
                "any",
                "compare",
                "zone_equals",
                "zone_has_kind",
                "matches",
                "has_player_history",
                "outcome_status",
                "has_outcome_destination",
                "has_outcome_lki",
            ],
            Self::Integer => &[
                "constant",
                "register",
                "input",
                "count",
                "max_stat",
                "sum_printed_stat",
                "if",
                "derived_stat",
                "counter",
                "player_resource",
                "player_metric",
                "outcome_actual_count",
                "outcome_excess",
                "outcome_lki_stat",
                "add",
                "subtract",
                "multiply",
                "divide",
                "remainder",
                "min",
                "max",
                "negate",
            ],
            Self::Player => &[
                "actor",
                "opponent",
                "controller",
                "owner",
                "register",
                "input",
                "outcome_lki_controller",
                "outcome_lki_owner",
            ],
            Self::Zone => &[
                "zone_kind",
                "owned",
                "entity_zone",
                "associated",
                "register",
                "input",
                "outcome_destination",
                "outcome_lki_zone",
            ],
        }
    }
}

fn unique<'a>(
    ids: impl Iterator<Item = TextRef<'a>>,
    field: &'static str,
) -> Result<(), PlaySpecError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id.value) {
            return Err(invalid(field));
        }
    }
    Ok(())
}

fn unsigned(value: &ArchivedCellValue, field: &'static str) -> Result<u16, PlaySpecError> {
    let ArchivedCellValue::Unsigned(value) = value else {
        return Err(invalid(field));
    };
    u16::try_from(value.to_native()).map_err(|_| invalid(field))
}

fn orientation(
    value: &ArchivedCellValue,
    field: &'static str,
) -> Result<Orientation, PlaySpecError> {
    let ArchivedCellValue::Unsigned(tag) = value else {
        return Err(invalid(field));
    };
    decode_orientation(tag.to_native()).map_err(|_| invalid(field))
}

fn invalid(field: &'static str) -> PlaySpecError {
    PlaySpecError::InvalidField(field)
}

fn add_resolutions(count: u16, repetitions: u16, extra: u16) -> Result<u16, PlaySpecError> {
    repetitions
        .checked_mul(extra)
        .and_then(|added| count.checked_add(added))
        .ok_or_else(|| invalid("repeat_costs.resolutions"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::{
        EntityState, Location, SeatId, ZoneSpec,
        play::{PaymentFact, PaymentReceipt},
    };
    use tcg_pack::{
        BytecodePool, CardDef, CellValue, ExprNode, ExprNodePool, GamePack, InstructionWord,
        Opcode, OperandCell, PackBytes, PackIdentity, PackSchemaDict, SchemaSymbol, SlotDef,
        SlotKind, SlotStatus, Span, encode_pack, read_pack,
    };

    #[derive(Default)]
    struct Fixture {
        pool: ExprNodePool,
    }

    impl Fixture {
        fn node(&mut self, tag: &str, fields: &[(&str, CellValue)]) -> CellValue {
            let index = self.pool.nodes.len() as u32;
            let start = self.pool.operands.len() as u32;
            self.pool
                .operands
                .extend(fields.iter().map(|&(key, value)| OperandCell {
                    key: symbol_tag(key),
                    value,
                }));
            self.pool.nodes.push(ExprNode {
                tag: symbol_tag(tag),
                fields: Span {
                    start,
                    len: fields.len() as u32,
                },
            });
            CellValue::Node(index)
        }

        fn list(&mut self, values: &[CellValue]) -> CellValue {
            let start = self.pool.operands.len() as u32;
            self.pool
                .operands
                .extend(values.iter().map(|&value| OperandCell { key: 0, value }));
            CellValue::List(Span {
                start,
                len: values.len() as u32,
            })
        }

        fn cost(&mut self, tag: &str, payments: &[CellValue]) -> CellValue {
            let payments = self.list(payments);
            let stage = self.node("stages", &[("payments", payments)]);
            let stages = self.list(&[stage]);
            self.node(tag, &[("stages", stages)])
        }

        fn pack(mut self, root: CellValue) -> GamePack {
            let CellValue::Node(root) = root else {
                panic!("missing fixture declaration");
            };
            let string = [
                "play",
                "fixture:card",
                "fixture card",
                "zone",
                "hand",
                "timing",
                "window",
                "resource",
                "charge",
                "mode",
                "repeat",
                "target",
                "route",
                "event",
                "finish",
                "counter",
                "mark",
            ];
            let symbol = |kind, name, id| SchemaSymbol {
                kind,
                name,
                id,
                arg_kinds: Vec::new(),
            };
            let span = Span { start: 1, len: 1 };
            let default = Span::default();
            let play = SlotDef {
                name: 0,
                kind: SlotKind::Play,
                binding: None,
                status: SlotStatus::Executable,
                root: Some(root),
                instructions: span,
                nodes: Span {
                    start: 1,
                    len: self.pool.nodes.len() as u32,
                },
                operands: Span {
                    start: 1,
                    len: self.pool.operands.len() as u32,
                },
            };
            self.pool.nodes.insert(
                0,
                ExprNode {
                    tag: symbol_tag("other"),
                    fields: default,
                },
            );
            self.pool.operands.insert(
                0,
                OperandCell {
                    key: 0,
                    value: CellValue::Null,
                },
            );
            GamePack {
                schema: PackSchemaDict {
                    symbols: vec![
                        symbol(3, 4, 7),
                        symbol(5, 6, 11),
                        symbol(7, 8, 13),
                        symbol(13, 14, 17),
                        symbol(15, 16, 19),
                    ],
                },
                cards: vec![CardDef {
                    card_id: 1,
                    name: 2,
                    name_key: 2,
                    layout: 0,
                    gameplay_sha256: [0; 32],
                    payload_schema: 0,
                    payload_root: 0,
                    payload: ExprNodePool::default(),
                    base_stats: Vec::new(),
                    keyword_mask: Vec::new(),
                    card_type_mask: Vec::new(),
                    play_slot: Some(1),
                    slots: span,
                }],
                bytecode: BytecodePool {
                    slots: vec![
                        SlotDef {
                            name: 0,
                            kind: SlotKind::Base,
                            binding: None,
                            status: SlotStatus::BaseRules,
                            root: None,
                            instructions: default,
                            nodes: default,
                            operands: default,
                        },
                        play,
                    ],
                    instructions: vec![
                        InstructionWord {
                            opcode: u16::MAX,
                            fields: default,
                        },
                        InstructionWord {
                            opcode: Opcode::Return as u16,
                            fields: default,
                        },
                    ],
                },
                expressions: self.pool,
                strings: string.into_iter().map(str::to_owned).collect(),
                ..GamePack::default()
            }
        }
    }

    fn fixture(rich: bool) -> GamePack {
        use CellValue::{Bool, Int, Null, String, Symbol, Unsigned};

        let mut fixture = Fixture::default();
        let origins = fixture.list(&[Symbol(0)]);
        let inherited = fixture.node("inherit", &[]);
        let base = fixture.node("base", &[]);
        let duration = fixture.node("static", &[]);
        let default = fixture.node(
            "default",
            &[
                ("id", Null),
                ("origin_zones", origins),
                ("target_filter", Null),
                ("timing", inherited),
                ("cost_override", base),
                ("condition", Null),
                ("exit_replacement", Null),
                ("duration", duration),
            ],
        );
        let empty = fixture.list(&[]);
        let mut fields = vec![
            ("default", default),
            ("alt_routes", empty),
            ("additional_cost", Null),
            ("repeat_costs", empty),
            ("targets", empty),
            ("modes", Null),
        ];
        if rich {
            let condition = fixture.node("constant", &[("value", Bool(true))]);
            let amount = fixture.node("constant", &[("value", Int(2))]);
            let payer = fixture.node("actor", &[]);
            let item_filter = fixture.node("any", &[]);
            let group = fixture.node("same_zone", &[]);
            let zone = fixture.node("zone_kind", &[("zone", Symbol(0))]);
            let event = fixture.node(
                "event",
                &[
                    ("event", Symbol(3)),
                    ("player", payer),
                    ("subject", item_filter),
                    ("from", Null),
                    ("to", zone),
                    ("condition", condition),
                    ("require_last_timing", Bool(true)),
                ],
            );
            let duration = fixture.node("until_event", &[("event", event)]);
            let timing = fixture.node("named", &[("timing", Symbol(1))]);
            let payment = fixture.node(
                "resource",
                &[
                    ("payer", payer),
                    ("resource", Symbol(2)),
                    ("amount", amount),
                ],
            );
            let cost = fixture.cost("cost", &[payment]);
            let alternative = fixture.node("alternative", &[("cost", cost)]);
            let route = fixture.node(
                "alt_routes",
                &[
                    ("id", String(12)),
                    ("origin_zones", origins),
                    ("target_filter", item_filter),
                    ("timing", timing),
                    ("cost_override", alternative),
                    ("condition", condition),
                    ("exit_replacement", zone),
                    ("duration", duration),
                ],
            );
            fields[1].1 = fixture.list(&[route]);

            let action = fixture.node(
                "remove_counter",
                &[("counter", Symbol(4)), ("amount", amount)],
            );
            let count = fixture.list(&[Unsigned(1), Unsigned(1)]);
            let object = fixture.node(
                "object",
                &[
                    ("action", action),
                    ("candidates", item_filter),
                    ("count", count),
                    ("bind", String(11)),
                ],
            );
            let additional = fixture.cost("additional_cost", &[object, payment]);
            fields[2].1 = additional;
            let repeat = fixture.node(
                "repeat_costs",
                &[
                    ("id", String(10)),
                    ("cost", cost),
                    ("max_repetitions", Unsigned(2)),
                    ("condition", condition),
                    ("extra_mode_selections", Unsigned(1)),
                    ("extra_resolutions", Unsigned(1)),
                ],
            );
            fields[3].1 = fixture.list(&[repeat]);
            let target = fixture.node(
                "targets",
                &[
                    ("bind", String(11)),
                    ("count", count),
                    ("item_filter", item_filter),
                    ("group_constraint", group),
                ],
            );
            let targets = fixture.list(&[target]);
            fields[4].1 = targets;
            let body = fixture.list(&[CellValue::Instruction(0)]);
            let mode = fixture.node(
                "options",
                &[
                    ("id", String(9)),
                    ("condition", condition),
                    ("additional_cost", additional),
                    ("targets", empty),
                    ("body", body),
                ],
            );
            let options = fixture.list(&[mode]);
            fields[5].1 = fixture.node(
                "modes",
                &[
                    ("count", count),
                    ("distinct", Bool(true)),
                    ("options", options),
                ],
            );
            let entry = fixture.node(
                "entry_after_cost",
                &[
                    ("cost", String(10)),
                    ("orientation", Unsigned(u64::from(symbol_tag("ready")))),
                ],
            );
            fields.push(("entry_after_cost", entry));
            fields.push((
                "entry_orientation",
                Unsigned(u64::from(symbol_tag("exhausted"))),
            ));
        }
        let root = fixture.node("play_spec", &fields);
        fixture.pack(root)
    }

    fn archive(pack: &GamePack) -> PackBytes {
        encode_pack(
            &PackIdentity {
                game_id: "fixture".into(),
                snapshot_id: "fixture-snapshot".into(),
                ir_abi_version: 1,
                dialect_abi_version: 1,
            },
            pack,
        )
        .unwrap()
    }

    #[test]
    fn simple_default_uses_a_local_slot_and_inherits_timing_and_base_cost() {
        let bytes = archive(&fixture(false));
        let view = read_pack(&bytes).unwrap();
        let spec = read_play_spec(view.body, CardDefId(0)).unwrap().unwrap();
        assert_eq!(spec.slot_index, 1);
        assert!(spec.entry_after_cost.is_none());
        assert_eq!(
            spec.card_definition()
                .play_slot
                .as_ref()
                .unwrap()
                .to_native(),
            1
        );
        let route = spec.default.as_ref().unwrap();
        assert_eq!(
            route.origin_zones[0],
            SymbolRef {
                index: 0,
                id: 7,
                name: "hand"
            }
        );
        assert!(matches!(route.cost_override, CostOverrideRef::Base));
        assert!(matches!(route.duration, GrantDurationRef::Static));
        let delivery = Delivery::Immediate { zone: None };
        assert_eq!(
            spec.simple_default_grant(21, delivery).unwrap(),
            PlayGrant {
                origin_kinds: vec![7],
                timing: 21,
                delivery
            }
        );
    }

    #[test]
    fn reads_all_declaration_context_and_keeps_mode_body_local() {
        let bytes = archive(&fixture(true));
        let view = read_pack(&bytes).unwrap();
        let spec = read_play_spec(view.body, CardDefId(0)).unwrap().unwrap();
        let route = &spec.alt_routes[0];
        assert_eq!(route.id.unwrap().value, "route");
        assert!(matches!(
            route.timing,
            TimingRef::Named(SymbolRef { id: 11, .. })
        ));
        assert_eq!(route.target_filter.unwrap().kind, ExprKind::Filter);
        assert_eq!(route.condition.unwrap().kind, ExprKind::Boolean);
        assert_eq!(route.exit_replacement.unwrap().kind, ExprKind::Zone);
        let GrantDurationRef::UntilEvent(event) = &route.duration else {
            panic!("expected an event duration");
        };
        assert_eq!(event.event.id, 17);
        assert!(event.require_last_timing && event.to.is_some() && event.subject.is_some());
        let CostOverrideRef::Alternative(cost) = &route.cost_override else {
            panic!("expected alternative cost");
        };
        assert!(matches!(
            &cost.stages[0].payments[0],
            PaymentRef::Resource {
                payer: Some(_),
                resource: SymbolRef { id: 13, .. },
                amount: ExprRef {
                    kind: ExprKind::Integer,
                    ..
                }
            }
        ));
        let payments = &spec.additional_cost.as_ref().unwrap().stages[0].payments;
        assert!(matches!(
            &payments[0],
            PaymentRef::Object {
                action: ObjectCostActionRef::RemoveCounter {
                    counter: SymbolRef { id: 19, .. },
                    ..
                },
                count: [1, 1],
                bind: Some(_),
                ..
            }
        ));
        assert!(matches!(&payments[1], PaymentRef::Resource { .. }));
        let repeat = &spec.repeat_costs[0];
        assert_eq!(
            (repeat.max_repetitions, repeat.extra_mode_selections),
            (2, 1)
        );
        assert!(repeat.condition.is_some());
        assert_eq!(
            spec.entry_after_cost,
            Some(EntryAfterCostRef {
                cost: repeat.id,
                orientation: Orientation::Ready
            })
        );
        let target = &spec.targets[0];
        assert_eq!(target.bind.value, "target");
        assert_eq!(
            TargetSpec::from(target).group_constraint,
            Some(target.group_constraint.unwrap().index)
        );
        let modes = spec.modes.as_ref().unwrap();
        assert!(modes.distinct);
        assert_eq!(modes.count, [1, 1]);
        let mode = &modes.options[0];
        assert!(mode.additional_cost.is_some() && mode.condition.is_some());
        assert_eq!(mode.body, [0]);
        assert_eq!(spec.program().opcode(mode.body[0]), Ok(Opcode::Return));
        assert_eq!(
            spec.simple_default_grant(0, Delivery::Immediate { zone: None }),
            Err(PlaySpecError::UnsupportedSimplePlay("alt_routes"))
        );
    }

    #[test]
    fn entry_orientation_requires_the_live_card_and_the_named_committed_cost() {
        let bytes = archive(&fixture(true));
        let view = read_pack(&bytes).unwrap();
        let spec = read_play_spec(view.body, CardDefId(0)).unwrap().unwrap();
        let mut world = WorldState::new(2).unwrap();
        let zone = world.add_zone(ZoneSpec::default()).unwrap();
        let card = world
            .add_entity(EntityState::default(), Location { zone, slot: 0 })
            .unwrap();
        let other = world
            .add_entity(
                EntityState {
                    definition: CardDefId(1),
                    ..EntityState::default()
                },
                Location { zone, slot: 1 },
            )
            .unwrap();
        let component = spec.repeat_costs[0].id.index;
        let mut paid = PaidPlay {
            actor: SeatId::new(0).unwrap(),
            source: world.bind_entity(card).unwrap(),
            modes: Vec::new(),
            targets: Vec::new(),
            delivery: Delivery::Immediate { zone: None },
            receipt: PaymentReceipt::default(),
        };
        assert_eq!(
            spec.entry_orientation(&world, &paid),
            Some(Orientation::Exhausted)
        );
        paid.receipt.stages = vec![vec![PaymentFact::Component {
            id: component,
            receipt: PaymentReceipt::default(),
        }]];
        assert_eq!(
            spec.entry_orientation(&world, &paid),
            Some(Orientation::Ready)
        );
        paid.source = world.bind_entity(other).unwrap();
        assert_eq!(spec.entry_orientation(&world, &paid), None);
    }

    #[test]
    fn rejects_an_entry_override_that_references_an_undeclared_cost() {
        let mut pack = fixture(true);
        let node = pack
            .expressions
            .nodes
            .iter()
            .find(|node| node.tag == symbol_tag("entry_after_cost"))
            .unwrap();
        let field = node.fields.start as usize + 1;
        pack.expressions.operands[field].value = CellValue::String(12);
        let bytes = archive(&pack);
        assert!(matches!(
            read_play_spec(read_pack(&bytes).unwrap().body, CardDefId(0)),
            Err(PlaySpecError::InvalidField("entry_after_cost.cost"))
        ));
    }

    #[test]
    fn repeated_resolutions_use_separate_fixed_target_groups_from_one_receipt() {
        let bytes = archive(&fixture(true));
        let view = read_pack(&bytes).unwrap();
        let spec = read_play_spec(view.body, CardDefId(0)).unwrap().unwrap();
        let target = TargetSpec::from(&spec.targets[0]);
        let selection = TargetSelection {
            spec: target,
            objects: Vec::new(),
        };
        let proposed = [selection.clone(), selection.clone()];
        let mut receipt = PaymentReceipt::default();
        assert_eq!(
            spec.resolution_targets(&receipt, &proposed[..1])
                .unwrap()
                .len(),
            1
        );
        assert!(matches!(
            spec.resolution_targets(&receipt, &proposed),
            Err(PlaySpecError::InvalidField("targets.resolutions"))
        ));

        let component = PaymentFact::Component {
            id: spec.repeat_costs[0].id.index,
            receipt: PaymentReceipt::default(),
        };
        receipt.stages = vec![vec![component.clone()]];
        let mut executions = spec.resolution_targets(&receipt, &proposed).unwrap();
        assert_eq!(executions.len(), 2);
        assert_eq!(executions.next(), Some(&proposed[..1]));
        assert_eq!(executions.next(), Some(&proposed[1..]));
        assert_eq!(executions.next(), None);
        assert!(matches!(
            spec.resolution_targets(&receipt, &proposed[..1]),
            Err(PlaySpecError::InvalidField("targets.resolutions"))
        ));
        receipt.stages[0].extend([component.clone(), component]);
        assert!(matches!(
            spec.resolution_targets(&receipt, &proposed),
            Err(PlaySpecError::InvalidField("repeat_costs.paid_count"))
        ));
    }

    #[test]
    fn untargeted_play_still_supplies_one_resolution() {
        let bytes = archive(&fixture(false));
        let view = read_pack(&bytes).unwrap();
        let spec = read_play_spec(view.body, CardDefId(0)).unwrap().unwrap();
        let resolutions = spec
            .resolution_targets(&PaymentReceipt::default(), &[])
            .unwrap();
        assert_eq!(resolutions.collect::<Vec<_>>(), [&[]]);
    }

    #[test]
    fn completed_play_checks_frozen_and_spent_values_and_physical_identity() {
        use std::num::NonZeroU16;
        use tcg_core::{IncarnationChange, play::ResourceId};
        use tcg_pack::game_pack::{BaseStat, BaseStatValue};

        use super::completed_play::{
            CompletedPlay, CompletedPlayFilterRef, CompletedPlayKind, PaidResourceThresholdRef,
            PlayFacts, PlayTurnRelation, PrintedThresholdRef, ReceiptPlacement,
        };

        let mut pack = fixture(false);
        pack.cards[0].card_type_mask = vec![1 << 7];
        pack.cards[0].base_stats = vec![BaseStat {
            stat_id: 10,
            value: BaseStatValue::Int(5),
        }];
        let bytes = archive(&pack);
        let pack = read_pack(&bytes).unwrap().body;
        let actor = SeatId::new(0).unwrap();
        let receipt = PaymentReceipt {
            stages: vec![vec![PaymentFact::Spent {
                payer: actor,
                resource: ResourceId(13),
                amount: 3,
            }]],
        };
        let mut world = WorldState::new(2).unwrap();
        let home = world.add_zone(ZoneSpec::default()).unwrap();
        let away = world.add_zone(ZoneSpec::default()).unwrap();
        let origin = world
            .add_zone(ZoneSpec {
                kind: 8,
                owner: Some(actor),
                ..ZoneSpec::default()
            })
            .unwrap();
        let source = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: home,
                    slot: 0,
                },
            )
            .unwrap();
        let other = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: home,
                    slot: 1,
                },
            )
            .unwrap();
        let old_self = world.bind_entity(source).unwrap();
        let other = world.bind_entity(other).unwrap();
        world
            .move_entity(
                source,
                Location {
                    zone: away,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        let current_self = world.bind_entity(source).unwrap();
        let mut played = CompletedPlay {
            actor,
            object: other,
            definition: CardDefId(0),
            kind: CompletedPlayKind::Card {
                ordinal: NonZeroU16::new(2).unwrap(),
                payment: &receipt,
            },
        };
        let mut filter = CompletedPlayFilterRef {
            card_type: Some(SymbolRef {
                index: 0,
                id: 7,
                name: "piece",
            }),
            card_only: false,
            exclude_source: true,
            minimum_printed: vec![PrintedThresholdRef {
                stat: SymbolRef {
                    index: 0,
                    id: 10,
                    name: "rank",
                },
                minimum: 5,
            }],
            minimum_paid: vec![PaidResourceThresholdRef {
                resource: SymbolRef {
                    index: 0,
                    id: 13,
                    name: "charge",
                },
                minimum: 3,
            }],
            ordinal: NonZeroU16::new(2),
            origin_zone: None,
            excluded_origin_zone: None,
            turn_player: None,
            paid_components: Vec::new(),
            required_facts: Vec::new(),
        };
        assert_eq!(
            filter.matches(pack, &world, current_self, &played),
            Ok(true)
        );
        filter.minimum_paid[0].minimum = 4;
        assert_eq!(
            filter.matches(pack, &world, current_self, &played),
            Ok(false)
        );
        filter.minimum_paid[0].minimum = 3;
        played.object = old_self;
        assert_eq!(
            filter.matches(pack, &world, current_self, &played),
            Ok(false)
        );
        world.retire_entity(current_self).unwrap();
        let replacement = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: away,
                    slot: 0,
                },
            )
            .unwrap();
        assert_eq!(source, replacement);
        let replacement = world.bind_entity(replacement).unwrap();
        assert_eq!(filter.matches(pack, &world, replacement, &played), Ok(true));
        played.object = other;
        played.kind = CompletedPlayKind::Token;
        assert_eq!(
            filter.matches(pack, &world, replacement, &played),
            Ok(false)
        );
        filter.minimum_paid.clear();
        filter.minimum_printed.clear();
        filter.ordinal = None;
        assert_eq!(filter.matches(pack, &world, replacement, &played), Ok(true));

        filter.origin_zone = Some(SymbolRef {
            index: 0,
            id: 8,
            name: "stored_origin",
        });
        filter.turn_player = Some(PlayTurnRelation::Other);
        filter.paid_components = vec![TextRef {
            index: 42,
            value: "entry_fee",
        }];
        let mut receipt = receipt.clone();
        receipt.stages[0].push(PaymentFact::Component {
            id: 42,
            receipt: PaymentReceipt::default(),
        });
        played.kind = CompletedPlayKind::Card {
            ordinal: NonZeroU16::new(2).unwrap(),
            payment: &receipt,
        };
        let placement = ReceiptPlacement {
            origin,
            turn_player: SeatId::new(1).unwrap(),
        };
        assert_eq!(
            filter.matches(pack, &world, replacement, &played),
            Ok(false)
        );
        assert_eq!(
            filter.matches_with_receipt(pack, &world, replacement, &played, placement),
            Ok(true)
        );
        for placement in [
            ReceiptPlacement {
                origin: away,
                ..placement
            },
            ReceiptPlacement {
                turn_player: actor,
                ..placement
            },
        ] {
            assert_eq!(
                filter.matches_with_receipt(pack, &world, replacement, &played, placement),
                Ok(false)
            );
        }
        filter.required_facts.push(SymbolRef {
            index: 0,
            id: 1,
            name: "earlier",
        });
        assert_eq!(
            filter.matches_with_receipt(pack, &world, replacement, &played, placement),
            Ok(false)
        );
        let facts = PlayFacts::default().with(1).unwrap();
        assert_eq!(
            filter.matches_with_facts(pack, &world, replacement, &played, Some(placement), facts),
            Ok(true)
        );
        filter.paid_components[0].index += 1;
        assert_eq!(
            filter.matches_with_facts(pack, &world, replacement, &played, Some(placement), facts),
            Ok(false)
        );
    }

    #[test]
    fn static_modifiers_check_active_source_and_use_each_candidate_in_conditions_and_amounts() {
        use crate::{eval::ExprHost, static_spec::read_static_spec, vm::VmModifier};
        use tcg_core::{EntityRef, ZoneId};

        struct LayerView<'a>(&'a WorldState);
        impl ExprHost for LayerView<'_> {
            fn entities(&self) -> Vec<EntityRef> {
                self.0
                    .entities()
                    .filter_map(|(id, _)| self.0.bind_entity(id))
                    .collect()
            }
            fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
                self.0.resolve_entity(entity)?;
                self.0.locate(entity.entity).map(|location| location.zone)
            }
            fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
                self.0.zone(zone).map(|zone| u32::from(zone.kind))
            }
            fn controller(&self, entity: EntityRef) -> Option<SeatId> {
                self.0.resolve_entity(entity).map(|state| state.controller)
            }
            fn derived_stat(&self, entity: EntityRef, _: u32) -> Option<i32> {
                self.0
                    .resolve_entity(entity)
                    .map(|state| i32::from(state.orientation))
            }
        }

        let mut fixture = Fixture::default();
        let zones = fixture.list(&[CellValue::Symbol(0)]);
        let any = fixture.node("any", &[]);
        let candidate = fixture.node("current_target", &[]);
        let amount = fixture.node(
            "derived_stat",
            &[("entity", candidate), ("stat", CellValue::Symbol(6))],
        );
        let limit = fixture.node("constant", &[("value", CellValue::Int(2))]);
        let greater = fixture.node("greater", &[]);
        let condition = fixture.node(
            "compare",
            &[("comparison", greater), ("left", amount), ("right", limit)],
        );
        let add = fixture.node("add", &[]);
        let stat = fixture.node(
            "stat",
            &[
                ("stat", CellValue::Symbol(6)),
                ("operation", add),
                ("amount", amount),
            ],
        );
        let modifiers = fixture.list(&[stat]);
        let root = fixture.node(
            "static_ability",
            &[
                ("id", CellValue::String(17)),
                ("active_zones", zones),
                ("filter", any),
                ("condition", condition),
                ("layer", CellValue::Symbol(5)),
                ("modifiers", modifiers),
            ],
        );
        let mut pack = fixture.pack(root);
        pack.strings
            .extend(["benefit", "layer", "adjustment", "stat", "charge"].map(str::to_owned));
        pack.schema.symbols.extend([
            SchemaSymbol {
                kind: 18,
                name: 19,
                id: 2,
                arg_kinds: vec![],
            },
            SchemaSymbol {
                kind: 20,
                name: 21,
                id: 3,
                arg_kinds: vec![],
            },
        ]);
        pack.bytecode.slots[1].kind = SlotKind::StaticAbility;
        pack.bytecode.slots[1].binding = Some(17);
        pack.cards[0].play_slot = None;
        let archive = archive(&pack);
        let pack = read_pack(&archive).unwrap().body;
        let spec = read_static_spec(pack, CardDefId(0), 1).unwrap();
        assert_eq!(spec.layer.name, "adjustment");
        let mut world = WorldState::new(2).unwrap();
        let home = world
            .add_zone(ZoneSpec {
                kind: 7,
                ..ZoneSpec::default()
            })
            .unwrap();
        let away = world.add_zone(ZoneSpec::default()).unwrap();
        let pieces = [0, 2, 3].map(|orientation| {
            let slot = world.members(home).unwrap().len() as u16;
            world
                .add_entity(
                    EntityState {
                        orientation,
                        ..EntityState::default()
                    },
                    Location { zone: home, slot },
                )
                .unwrap()
        });
        let [source, low, high] = pieces.map(|entity| world.bind_entity(entity).unwrap());
        assert!(
            spec.modifiers_for(&LayerView(&world), source, low)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            spec.modifiers_for(&LayerView(&world), source, high)
                .unwrap(),
            [VmModifier::AddStat { stat: 3, amount: 3 }]
        );
        world
            .move_entity(
                source.entity,
                Location {
                    zone: away,
                    slot: 0,
                },
                tcg_core::IncarnationChange::Preserve,
            )
            .unwrap();
        assert!(
            spec.modifiers_for(&LayerView(&world), source, high)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn concealed_spec_reads_a_flexible_fee_and_locks_the_exact_zone() {
        use CellValue::{Int, Null, Symbol, Unsigned};
        use tcg_core::concealed::Placement;

        let mut fixture = Fixture::default();
        let origins = fixture.list(&[Symbol(0)]);
        let resources = fixture.list(&[Symbol(2), Symbol(7)]);
        let amount = fixture.node("constant", &[("value", Int(1))]);
        let fee = fixture.node(
            "any_resource",
            &[
                ("payer", Null),
                ("resources", resources),
                ("amount", amount),
            ],
        );
        let cover_cost = fixture.cost("cover_cost", &[fee]);
        let cover_timing = fixture.node("named", &[("timing", Symbol(1))]);
        let reveal_timing = fixture.node("inherit", &[]);
        let free = fixture.node("free", &[]);
        let concealed = fixture.node(
            "concealed",
            &[
                ("origin_zones", origins),
                ("private_zone", Symbol(5)),
                ("locked_zone", Symbol(6)),
                ("cover_cost", cover_cost),
                ("cover_timing", cover_timing),
                ("reveal_timing", reveal_timing),
                ("reveal_base_cost", free),
                (
                    "target_scope",
                    Unsigned(u64::from(symbol_tag("locked_zone"))),
                ),
            ],
        );
        let empty = fixture.list(&[]);
        let root = fixture.node(
            "play_spec",
            &[
                ("default", Null),
                ("alt_routes", empty),
                ("additional_cost", Null),
                ("repeat_costs", empty),
                ("targets", empty),
                ("modes", Null),
                ("concealed", concealed),
            ],
        );
        let mut pack = fixture.pack(root);
        pack.strings
            .extend(["covered", "site", "credit"].map(str::to_owned));
        pack.schema.symbols.extend([
            SchemaSymbol {
                kind: 3,
                name: 17,
                id: 8,
                arg_kinds: vec![],
            },
            SchemaSymbol {
                kind: 3,
                name: 18,
                id: 9,
                arg_kinds: vec![],
            },
            SchemaSymbol {
                kind: 7,
                name: 19,
                id: 14,
                arg_kinds: vec![],
            },
        ]);
        let bytes = archive(&pack);
        let pack = read_pack(&bytes).unwrap().body;
        let spec = read_play_spec(pack, CardDefId(0)).unwrap().unwrap();
        let concealed = spec.concealed.as_ref().unwrap();
        assert!(matches!(concealed.reveal_base_cost, CostOverrideRef::Free));
        let [
            PaymentRef::AnyResource {
                payer: None,
                resources,
                ..
            },
        ] = concealed.cover_cost.stages[0].payments.as_slice()
        else {
            panic!("expected a flexible resource fee");
        };
        assert_eq!(
            resources
                .iter()
                .map(|resource| resource.id)
                .collect::<Vec<_>>(),
            [13, 14]
        );

        let mut world = WorldState::new(2).unwrap();
        let [private, locked, another] = [8, 9, 9].map(|kind| {
            world
                .add_zone(ZoneSpec {
                    kind,
                    ..ZoneSpec::default()
                })
                .unwrap()
        });
        let source = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: private,
                    slot: 0,
                },
            )
            .unwrap();
        let other = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: another,
                    slot: 0,
                },
            )
            .unwrap();
        let target = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: locked,
                    slot: 0,
                },
            )
            .unwrap();
        let record = ConcealedRecord {
            actor: SeatId::new(0).unwrap(),
            source: world.bind_entity(source).unwrap(),
            private_zone: private,
            placement: Placement {
                locked_zone: locked,
                turn: 1,
            },
        };
        let cover = concealed.cover_grant(&world, private, locked, 0).unwrap();
        assert_eq!(cover.origin_kinds, [7]);
        assert_eq!(
            cover.delivery,
            Delivery::Immediate {
                zone: Some(private)
            }
        );
        assert_eq!(cover.timing, 11);
        let reveal = concealed
            .reveal_grant(&world, &record, 12, Delivery::Queued { zone: locked })
            .unwrap();
        assert_eq!(reveal.origin_kinds, [8]);
        assert_eq!(reveal.timing, 12);
        assert!(concealed.allows_revealed_target(
            &world,
            &record,
            world.bind_entity(target).unwrap()
        ));
        assert!(!concealed.allows_revealed_target(
            &world,
            &record,
            world.bind_entity(other).unwrap()
        ));
    }

    #[test]
    fn rejects_unknown_fields_wrong_symbol_namespaces_and_foreign_slots() {
        let mut pack = fixture(false);
        let root = pack.bytecode.slots[1].root.unwrap() as usize + 1;
        let field = pack.expressions.nodes[root].fields.start as usize + 1;
        pack.expressions.operands[field].key = symbol_tag("unrecognized_field");
        let bytes = archive(&pack);
        assert!(matches!(
            read_play_spec(read_pack(&bytes).unwrap().body, CardDefId(0)),
            Err(PlaySpecError::UnknownField { .. })
        ));

        let mut pack = fixture(false);
        let origin = pack
            .expressions
            .operands
            .iter_mut()
            .find(|cell| cell.value == CellValue::Symbol(0))
            .unwrap();
        origin.value = CellValue::Symbol(1);
        let bytes = archive(&pack);
        assert!(matches!(
            read_play_spec(read_pack(&bytes).unwrap().body, CardDefId(0)),
            Err(PlaySpecError::InvalidField("zone"))
        ));

        let mut pack = fixture(false);
        pack.cards[0].play_slot = Some(0);
        let bytes = archive(&pack);
        assert!(matches!(
            read_play_spec(read_pack(&bytes).unwrap().body, CardDefId(0)),
            Err(PlaySpecError::InvalidSlot(0))
        ));
    }

    fn activation_fixture() -> GamePack {
        use CellValue::{Bool, Instruction, Null, String, Symbol, Unsigned};

        let mut fixture = Fixture::default();
        let zones = fixture.list(&[Symbol(0)]);
        let timing = fixture.node("named", &[("timing", Symbol(1))]);
        let source = fixture.node("self", &[]);
        let candidates = fixture.node("entity", &[("entity", source)]);
        let exhaust = fixture.node("exhaust", &[]);
        let count = fixture.list(&[Unsigned(1), Unsigned(1)]);
        let payment = fixture.node(
            "object",
            &[
                ("action", exhaust),
                ("candidates", candidates),
                ("count", count),
                ("bind", Null),
            ],
        );
        let cost = fixture.cost("cost", &[payment]);
        let any = fixture.node("any", &[]);
        let target = fixture.node(
            "targets",
            &[
                ("bind", String(11)),
                ("count", count),
                ("item_filter", any),
                ("group_constraint", Null),
            ],
        );
        let targets = fixture.list(&[target]);
        let condition = fixture.node("constant", &[("value", Bool(true))]);
        let reset = fixture.node("per_turn", &[]);
        let usage_limit = fixture.node("per_entity", &[("count", Unsigned(2)), ("reset", reset)]);
        let body = fixture.list(&[Instruction(0)]);
        let root = fixture.node(
            "activated",
            &[
                ("id", String(9)),
                ("active_zones", zones),
                ("timing", timing),
                ("cost", cost),
                ("targets", targets),
                ("condition", condition),
                ("usage_limit", usage_limit),
                ("body", body),
            ],
        );
        let mut pack = fixture.pack(root);
        pack.cards[0].play_slot = None;
        pack.bytecode.slots[1].kind = SlotKind::Effect;
        pack.bytecode.slots[1].binding = Some(9);
        pack
    }

    fn trigger_fixture(capture: Option<&str>) -> GamePack {
        use CellValue::{Bool, Instruction, Null, String, Symbol};

        let mut fixture = Fixture::default();
        let zones = fixture.list(&[Symbol(0)]);
        let event = fixture.node(
            "event",
            &[
                ("event", Symbol(3)),
                ("player", Null),
                ("subject", Null),
                ("from", Null),
                ("to", Null),
                ("condition", Null),
                ("require_last_timing", Bool(false)),
            ],
        );
        let mut fields = vec![
            ("id", String(9)),
            ("active_zones", zones),
            ("event", event),
            ("optional", Bool(false)),
            ("chooser", Null),
            ("targets", fixture.list(&[])),
            ("condition", Null),
            ("usage_limit", Null),
            ("body", fixture.list(&[Instruction(0)])),
        ];
        if capture.is_some() {
            fields.extend([("capture", String(17)), ("keyword", Symbol(5))]);
        }
        let root = fixture.node("triggered", &fields);
        let mut pack = fixture.pack(root);
        pack.cards[0].play_slot = None;
        let slot = &mut pack.bytecode.slots[1];
        slot.kind = SlotKind::Effect;
        slot.binding = Some(9);
        if let Some(capture) = capture {
            pack.strings
                .extend([capture.into(), "keyword".into(), "echo".into()]);
            pack.schema.symbols.push(SchemaSymbol {
                kind: 18,
                name: 19,
                id: 23,
                arg_kinds: Vec::new(),
            });
        }
        pack
    }

    #[test]
    fn archived_last_known_trigger_uses_original_incarnation_controller_and_independent_instances()
    {
        use tcg_core::{
            EntityId, EntityRef, EntityState, Incarnation, Location, SeatId, ZoneId,
            events::{Event, EventKind, IntentKind, LkiSnapshot, TimingFlag},
        };
        use trigger_spec::{TriggerCapture, TriggerSpecError, read_trigger_spec};

        let bytes = archive(&trigger_fixture(Some("source_last_known")));
        let pack = read_pack(&bytes).unwrap().body;
        let spec = read_trigger_spec(pack, CardDefId(0), 1).unwrap().unwrap();
        assert_eq!(spec.capture, TriggerCapture::SourceLastKnown);
        assert_eq!(spec.keyword.unwrap().name, "echo");
        assert_eq!(spec.event.event.name, "finish");
        assert_eq!(spec.body, [0]);
        let source = EntityRef {
            entity: EntityId(11),
            incarnation: Incarnation(8),
        };
        let snapshot = LkiSnapshot {
            entity: source,
            state: EntityState {
                incarnation: source.incarnation,
                owner: SeatId::new(0).unwrap(),
                controller: SeatId::new(1).unwrap(),
                ..EntityState::default()
            },
            location: Location {
                zone: ZoneId(5),
                slot: 0,
            },
            derived: None,
        };
        let zones = |zone| (zone == ZoneId(5)).then_some(7);
        let event = Event {
            kind: EventKind(17),
            intent_kind: IntentKind(3),
            actor: Some(SeatId::new(0).unwrap()),
            cause: None,
            audience: Default::default(),
            timing: TimingFlag::Last,
            payload: (),
            lki: vec![snapshot],
        };
        let capture = spec
            .capture_last_known(source, &event, zones, |keyword, lki| {
                assert_eq!(keyword.id, 23);
                assert_eq!(*lki, snapshot);
                1
            })
            .unwrap()
            .unwrap();
        let instances: Vec<_> = capture.instances().collect();
        assert_eq!(
            instances
                .iter()
                .map(|instance| instance.ordinal)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            instances
                .iter()
                .all(|instance| instance.origin.source == source
                    && instance.origin.actor == SeatId::new(1).unwrap()
                    && instance.body_slot == 1
                    && instance.total == 2)
        );

        let returned = EntityRef {
            incarnation: Incarnation(9),
            ..source
        };
        assert_eq!(
            spec.capture_last_known(returned, &event, zones, |_, _| panic!("object changed")),
            Ok(None)
        );
        assert_eq!(
            spec.capture_last_known(
                source,
                &event,
                |_| Some(33),
                |_, _| panic!("ineligible source zone")
            ),
            Ok(None)
        );
        assert_eq!(
            spec.capture_last_known(source, &event, zones, |_, _| u16::MAX),
            Err(TriggerSpecError::InstanceOverflow)
        );
        let duplicate = Event {
            lki: vec![snapshot, snapshot],
            ..event.clone()
        };
        assert_eq!(
            spec.capture_last_known(source, &duplicate, zones, |_, _| 0),
            Err(TriggerSpecError::InvalidSourceLki)
        );
        let replaced = Event {
            kind: EventKind(24),
            ..event
        };
        assert_eq!(
            spec.capture_last_known(source, &replaced, zones, |_, _| panic!("replacement event")),
            Ok(None)
        );
    }

    #[test]
    fn trigger_reader_defaults_old_archives_and_rejects_unknown_modes() {
        use trigger_spec::{TriggerCapture, TriggerSpecError, read_trigger_spec};

        let bytes = archive(&trigger_fixture(None));
        let pack = read_pack(&bytes).unwrap().body;
        let spec = read_trigger_spec(pack, CardDefId(0), 1).unwrap().unwrap();
        assert_eq!(spec.capture, TriggerCapture::Current);
        assert!(spec.keyword.is_none());
        let bytes = archive(&trigger_fixture(Some("invalid")));
        let pack = read_pack(&bytes).unwrap().body;
        assert!(matches!(
            read_trigger_spec(pack, CardDefId(0), 1),
            Err(TriggerSpecError::Declaration(PlaySpecError::InvalidField(
                "capture"
            )))
        ));
    }

    #[test]
    fn reads_activation_cost_targets_usage_and_local_body() {
        use activation_spec::read_activation_spec;
        use tcg_core::usage::{UsageLimit, UsageReset, UsageScope};

        let bytes = archive(&activation_fixture());
        let pack = read_pack(&bytes).unwrap().body;
        let activation = read_activation_spec(pack, CardDefId(0), 1)
            .unwrap()
            .unwrap();
        assert_eq!(activation.id.value, "mode");
        assert_eq!(activation.active_zones[0].id, 7);
        assert!(matches!(
            activation.timing,
            TimingRef::Named(SymbolRef { id: 11, .. })
        ));
        assert!(matches!(
            activation.cost.stages[0].payments[0],
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                count: [1, 1],
                ..
            }
        ));
        assert_eq!(activation.targets[0].bind.value, "target");
        assert_eq!(activation.condition.unwrap().kind, ExprKind::Boolean);
        assert_eq!(
            activation.usage_limit,
            Some(UsageLimit {
                scope: UsageScope::PerEntity,
                count: 2,
                reset: UsageReset::PerTurn,
            })
        );
        assert_eq!(activation.body, [0]);
        assert_eq!(activation.program().opcode(0), Ok(Opcode::Return));
    }

    #[test]
    fn activation_reader_rejects_foreign_slots_incorrect_bindings_and_bad_body_refs() {
        use crate::usage_spec::UsageSpecError;
        use activation_spec::{ActivationSpecError, read_activation_spec};

        let mut pack = activation_fixture();
        pack.bytecode.slots[1].binding = Some(11);
        let bytes = archive(&pack);
        let body = read_pack(&bytes).unwrap().body;
        assert!(matches!(
            read_activation_spec(body, CardDefId(0), 0),
            Err(ActivationSpecError::InvalidSlot(0))
        ));
        assert!(matches!(
            read_activation_spec(body, CardDefId(0), 1),
            Err(ActivationSpecError::Usage(UsageSpecError::InvalidField(
                "id"
            )))
        ));

        let mut pack = activation_fixture();
        pack.expressions
            .operands
            .iter_mut()
            .find(|cell| cell.value == CellValue::Instruction(0))
            .unwrap()
            .value = CellValue::Instruction(1);
        let bytes = archive(&pack);
        assert!(matches!(
            read_activation_spec(read_pack(&bytes).unwrap().body, CardDefId(0), 1),
            Err(ActivationSpecError::Declaration(PlaySpecError::Program(_)))
        ));
    }
}
