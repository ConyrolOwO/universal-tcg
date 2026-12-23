//! Typed execution of archived effect and subroutine bodies.

mod choice;
mod fields;
mod inspect_prefix;
mod reveal;
pub use reveal::RevealPrefix;
mod inspect_top;
mod intent;
mod snapshot;

use std::{collections::BTreeMap, fmt, num::NonZeroU16};

use tcg_core::{CardDefId, EntityRef, SeatId, ZoneId, derived::STAT_CAPACITY};
use tcg_pack::game_pack::{ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use crate::{
    ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, Opcode, ProgramError, RuleProgram,
    eval::{EvalContext, EvalError, ExprHost},
    play_spec::{
        declared_zone::{DeclaredZoneChoice, ZoneFirstChoice},
        read_play_spec,
    },
};

pub use choice::{Ballot, ChoiceAnswer, ChoiceKind, ChoiceRequest, SelectionVisibility};
use fields::{Fields, cell_node, integer, string_id, symbol_id, unsigned};
pub use inspect_prefix::{
    PrefixInspection, PrefixRemainder, PrefixResolution, PrefixSelection, PrintedCardFilter,
    PrintedStatBounds,
};
pub use inspect_top::{TopInspection, TopInspectionDecision};
pub(crate) use intent::orientation as decode_orientation;
pub use intent::{
    AttachmentEligibility, Audience, ControlPrice, DamageTarget, MoveReason, Orientation,
    Placement, VmDamageHit, VmIntent, VmKeywordGrant, VmModifier, VmMoveRoute, VmPlayModifier,
    VmTokenDestination,
};
pub use snapshot::VmSnapshotError;

pub type Bindings = BTreeMap<u32, VmValue>;
pub type TargetBindings = BTreeMap<u32, Vec<EntityRef>>;

/// Evaluate a two-instruction, non-interactive replacement against the
/// pre-commit view. The caller has already matched its subject and filter.
pub fn replacement_intent(
    rule: &crate::replacement_spec::ReplacementSpecRef<'_>,
    context: &EvalContext<'_, '_, impl ExprHost>,
) -> Result<VmIntent, VmError> {
    let [cancel, emit] = *rule.body.as_slice() else {
        return Err(VmError::Malformed("expected a single replacement intent"));
    };
    let program = rule.program();
    if program.opcode(cancel)? != Opcode::ReplaceOriginal
        || program.opcode(emit)? != Opcode::EmitIntent
    {
        return Err(VmError::Malformed("invalid replacement body"));
    }
    let fields = Fields::new(program, program.instruction_fields(emit)?);
    intent::IntentReader {
        pack: context.pack,
        program,
        slot: rule.slot_index,
        context,
    }
    .intent(fields.node_id("intent")?, rule.card)
}

pub(crate) fn evaluate_modifier(
    context: &EvalContext<'_, '_, impl ExprHost>,
    slot: u32,
    node: u32,
    candidate: EntityRef,
) -> Result<VmModifier, VmError> {
    intent::IntentReader {
        pack: context.pack,
        program: context.program,
        slot,
        context,
    }
    .modifier_at(node, Some(candidate))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VmValue {
    Int(i32),
    Bool(bool),
    Entity(EntityRef),
    EntitySet(Vec<EntityRef>),
    Player(SeatId),
    Zone(ZoneId),
    IntentOutcome(VmOutcome),
    Mode(u32),
    Allocation(Vec<(EntityRef, i32)>),
    ChainItem(u32),
}

impl VmValue {
    fn kind(&self) -> u32 {
        let name = match self {
            Self::Int(_) => "int",
            Self::Bool(_) => "bool",
            Self::Entity(_) => "entity",
            Self::EntitySet(_) => "entity_set",
            Self::Player(_) => "player",
            Self::Zone(_) => "zone",
            Self::IntentOutcome(_) => "intent_outcome",
            Self::Mode(_) => "mode",
            Self::Allocation(_) => "allocation",
            Self::ChainItem(_) => "chain_item",
        };
        symbol_tag(name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeStatus {
    Applied,
    Replaced,
    Fizzled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutcomeLki {
    pub owner: SeatId,
    pub controller: SeatId,
    pub zone: ZoneId,
    pub stats: [i32; STAT_CAPACITY],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmOutcome {
    pub status: OutcomeStatus,
    pub actual_count: i32,
    pub excess: i32,
    pub destination: Option<ZoneId>,
    pub lki: Option<OutcomeLki>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin {
    pub actor: SeatId,
    pub source: EntityRef,
    pub chain_item: Option<u32>,
}

impl Origin {
    #[inline]
    pub const fn to_event_cause(self) -> tcg_core::events::EventCause {
        tcg_core::events::EventCause {
            actor: self.actor,
            source: self.source,
            chain_item: self.chain_item,
        }
    }

    #[inline]
    pub const fn from_event_cause(cause: tcg_core::events::EventCause) -> Self {
        Self {
            actor: cause.actor,
            source: cause.source,
            chain_item: cause.chain_item,
        }
    }
}

impl From<Origin> for tcg_core::events::EventCause {
    #[inline]
    fn from(origin: Origin) -> Self {
        origin.to_event_cause()
    }
}

impl From<tcg_core::events::EventCause> for Origin {
    #[inline]
    fn from(cause: tcg_core::events::EventCause) -> Self {
        Self::from_event_cause(cause)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclarationRef {
    pub slot: u32,
    pub node: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duration {
    Static,
    UntilEndOfTurn,
    UntilEvent(DeclarationRef),
    OneShotImmediate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerDuration {
    NextOccurrence,
    UntilEndOfTurn,
    UntilEvent(DeclarationRef),
    NextOccurrences {
        remaining: NonZeroU16,
        expires: DeclarationRef,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerSchedule {
    Reflexive,
    ReflexiveAfterSourceExit {
        zone_kind: u32,
        optional: bool,
        optional_fee: Option<(u32, u32)>,
    },
    Delayed {
        event: DeclarationRef,
        duration: TriggerDuration,
    },
    DelayedWithSubject {
        event: DeclarationRef,
        duration: TriggerDuration,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TriggerRequest {
    pub origin: Origin,
    pub body_slot: u32,
    pub captures: Vec<VmValue>,
    pub schedule: TriggerSchedule,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfferPlayRequest {
    pub origin: Origin,
    pub player: SeatId,
    pub grant: DeclarationRef,
    pub optional: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeRequest {
    pub origin: Origin,
    pub player: SeatId,
    pub mode: u32,
    pub additional_cost: Option<DeclarationRef>,
    pub targets: Vec<DeclarationRef>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Immediate {
    Int(i64),
    Bool(bool),
    Text(u32),
    Card(u32),
    Zone(u32),
    Stat(u32),
    Trait(u32),
    Keyword(u32),
    Resource(u32),
    Event(u32),
}

/// A suspended host operation stores its schema-specific bytes in this fixed buffer.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResumePayload(pub [u8; 64]);

impl ResumePayload {
    pub fn from_prefix(bytes: &[u8]) -> Option<Self> {
        let mut payload = [0; 64];
        payload.get_mut(..bytes.len())?.copy_from_slice(bytes);
        Some(Self(payload))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostStep<T> {
    Complete(T),
    NeedChoice {
        request: ChoiceRequest,
        payload: ResumePayload,
    },
}

/// State-changing host methods take evaluated typed operations. The host
/// applies world rules and must leave its state unchanged on an error.
pub trait VmHost: ExprHost {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError>;

    fn replaces_revealed_prefixes(&self) -> bool {
        false
    }

    /// A replacement can change the prefix before or during a reveal. Only
    /// register-backed ordered prefixes carry a write-back destination.
    fn emit_prefix(
        &mut self,
        origin: Origin,
        intent: VmIntent,
        _prefix: RevealPrefix,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        self.emit(origin, intent)
    }

    /// Return a changed prefix only upon completion of the current operation.
    fn take_reveal_result(&mut self) -> Option<(u32, Vec<EntityRef>)> {
        None
    }

    fn resume_intent(
        &mut self,
        _origin: Origin,
        _payload: ResumePayload,
        _answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        Err(VmError::HostUnsupported(Opcode::EmitIntent))
    }

    fn replace_original(&mut self, _origin: Origin) -> Result<(), VmError> {
        Err(VmError::HostUnsupported(Opcode::ReplaceOriginal))
    }

    fn retarget(
        &mut self,
        _origin: Origin,
        _item: u32,
        _target_slot: u32,
        _replacement: &[EntityRef],
    ) -> Result<(), VmError> {
        Err(VmError::HostUnsupported(Opcode::RetargetChainItem))
    }

    fn register_trigger(&mut self, request: TriggerRequest) -> Result<(), VmError> {
        Err(VmError::HostUnsupported(match request.schedule {
            TriggerSchedule::Reflexive | TriggerSchedule::ReflexiveAfterSourceExit { .. } => {
                Opcode::EmitReflexiveTrigger
            }
            TriggerSchedule::Delayed { .. } | TriggerSchedule::DelayedWithSubject { .. } => {
                Opcode::RegisterDelayedTrigger
            }
        }))
    }

    fn offer_play(&mut self, _request: OfferPlayRequest) -> Result<HostStep<VmOutcome>, VmError> {
        Err(VmError::HostUnsupported(Opcode::OfferPlay))
    }

    /// Expose the current lexical scope while evaluating an inline play grant.
    /// A host can freeze the eligible candidates before yielding its ballot.
    fn offer_play_with_bindings(
        &mut self,
        request: OfferPlayRequest,
        _registers: &Bindings,
        _inputs: &Bindings,
        _targets: &TargetBindings,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        self.offer_play(request)
    }

    fn resume_play(
        &mut self,
        _request: OfferPlayRequest,
        _payload: ResumePayload,
        _answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>, VmError> {
        Err(VmError::HostUnsupported(Opcode::OfferPlay))
    }

    fn prepare_mode(
        &mut self,
        _request: &ModeRequest,
    ) -> Result<HostStep<TargetBindings>, VmError> {
        Err(VmError::HostUnsupported(Opcode::ChooseMode))
    }

    fn resume_mode(
        &mut self,
        _request: &ModeRequest,
        _payload: ResumePayload,
        _answer: &ChoiceAnswer,
    ) -> Result<HostStep<TargetBindings>, VmError> {
        Err(VmError::HostUnsupported(Opcode::ChooseMode))
    }

    fn start_dialect(
        &mut self,
        _origin: Origin,
        _op: u16,
        _arguments: &[Immediate],
    ) -> Result<HostStep<()>, VmError> {
        Err(VmError::HostUnsupported(Opcode::DialectOp))
    }

    fn resume_dialect(
        &mut self,
        _origin: Origin,
        _op: u16,
        _payload: ResumePayload,
        _answer: &ChoiceAnswer,
    ) -> Result<HostStep<()>, VmError> {
        Err(VmError::HostUnsupported(Opcode::DialectOp))
    }
}

#[derive(Debug)]
pub enum VmError {
    Program(ProgramError),
    Expression(EvalError),
    Malformed(&'static str),
    MissingField(&'static str),
    InvalidSlot(u32),
    UnknownSubroutine(u32),
    InvalidArguments(u32),
    InvalidReturn,
    MissingRegister(u32),
    WrongRegisterType(u32),
    HostUnsupported(Opcode),
    HostFailure(String),
    InvalidHostResponse(&'static str),
    ResolutionFaulted,
    NoPendingChoice,
    InvalidChoice,
    TicketExhausted,
    FrameLimit,
}

impl VmError {
    /// 宿主未实现方言算子时的标准错误构造。
    #[inline]
    pub const fn unsupported_dialect() -> Self {
        Self::HostUnsupported(Opcode::DialectOp)
    }

    /// 宿主未实现反身触发调度时的标准错误构造。
    #[inline]
    pub const fn unsupported_reflexive_trigger() -> Self {
        Self::HostUnsupported(Opcode::EmitReflexiveTrigger)
    }
}

impl From<ProgramError> for VmError {
    fn from(error: ProgramError) -> Self {
        Self::Program(error)
    }
}

impl From<EvalError> for VmError {
    fn from(error: EvalError) -> Self {
        Self::Expression(error)
    }
}

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Program(error) => error.fmt(f),
            Self::Expression(error) => error.fmt(f),
            Self::Malformed(detail) => write!(f, "invalid archived rule: {detail}"),
            Self::MissingField(field) => write!(f, "missing archived field {field}"),
            Self::InvalidSlot(slot) => {
                write!(f, "slot {slot} has no executable body for this card")
            }
            Self::UnknownSubroutine(name) => write!(f, "unresolved subroutine binding {name}"),
            Self::InvalidArguments(slot) => {
                write!(f, "arguments do not match subroutine slot {slot}")
            }
            Self::InvalidReturn => f.write_str("return does not match the active subroutine"),
            Self::MissingRegister(name) => write!(f, "unbound register or input {name}"),
            Self::WrongRegisterType(name) => write!(f, "register {name} would change type"),
            Self::HostUnsupported(op) => write!(f, "the host has no implementation for {op:?}"),
            Self::HostFailure(detail) => write!(f, "host operation failed: {detail}"),
            Self::InvalidHostResponse(detail) => write!(f, "invalid host response: {detail}"),
            Self::ResolutionFaulted => {
                f.write_str("resolution stopped after an invalid host response")
            }
            Self::NoPendingChoice => f.write_str("this resolution has no pending choice"),
            Self::InvalidChoice => f.write_str("the answer does not match the pending choice"),
            Self::TicketExhausted => f.write_str("choice ticket counter exhausted"),
            Self::FrameLimit => f.write_str("resolution frame capacity exceeded"),
        }
    }
}

impl std::error::Error for VmError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Progress {
    Running,
    NeedChoice(Ballot),
    Complete(Option<VmValue>),
}

#[derive(Clone, Default)]
struct Scope {
    registers: Bindings,
    targets: TargetBindings,
}

#[derive(Clone)]
struct Block<'p> {
    body: &'p [ArchivedOperandCell],
    pc: usize,
    scope: Scope,
    iteration: Option<Iteration>,
}

impl<'p> Block<'p> {
    fn new(body: &'p [ArchivedOperandCell], scope: Scope) -> Self {
        Self {
            body,
            pc: 0,
            scope,
            iteration: None,
        }
    }
}

#[derive(Clone)]
struct Iteration {
    remaining: std::vec::IntoIter<EntityRef>,
    bind: u32,
    baseline: Scope,
}

#[derive(Clone)]
struct Frame<'p> {
    slot: u32,
    program: RuleProgram<'p>,
    inputs: Bindings,
    blocks: Vec<Block<'p>>,
    subroutine: bool,
    return_kind: Option<u32>,
    return_bind: Option<u32>,
}

impl<'p> Frame<'p> {
    fn open_play_mode(
        pack: &'p ArchivedGamePack,
        slot: u32,
        matches_mode: impl Fn(u32, &'p [ArchivedOperandCell]) -> bool,
        targets: TargetBindings,
    ) -> Result<Self, VmError> {
        let program = RuleProgram::new(pack, slot)?;
        if !matches!(program.slot().kind, ArchivedSlotKind::Play)
            || !matches!(program.slot().status, ArchivedSlotStatus::Executable)
        {
            return Err(VmError::InvalidSlot(slot));
        }
        let root = program.root().ok_or(VmError::InvalidSlot(slot))?;
        let play = Fields::new(program, program.operands_in(&root.fields)?);
        let modes = Fields::node(program, play.node_id("modes")?)?;
        for option in modes.list("options")? {
            let mode = Fields::node(program, cell_node(&option.value)?)?;
            let body = mode.list("body")?;
            let id = string_id(pack, mode.string("id")?)?;
            if matches_mode(id, body) {
                return Ok(Self {
                    slot,
                    program,
                    inputs: Bindings::new(),
                    blocks: vec![Block::new(
                        body,
                        Scope {
                            targets,
                            ..Scope::default()
                        },
                    )],
                    subroutine: false,
                    return_kind: None,
                    return_bind: None,
                });
            }
        }
        Err(VmError::InvalidArguments(slot))
    }

    fn open(
        pack: &'p ArchivedGamePack,
        slot: u32,
        targets: TargetBindings,
        arguments: Vec<VmValue>,
        return_bind: Option<u32>,
    ) -> Result<Self, VmError> {
        let program = RuleProgram::new(pack, slot)?;
        let subroutine = match program.slot().kind {
            ArchivedSlotKind::Subroutine => true,
            ArchivedSlotKind::Effect | ArchivedSlotKind::Replacement => false,
            _ => return Err(VmError::InvalidSlot(slot)),
        };
        if !matches!(program.slot().status, ArchivedSlotStatus::Executable) {
            return Err(VmError::InvalidSlot(slot));
        }
        let root = program.root().ok_or(VmError::InvalidSlot(slot))?;
        let fields = Fields::new(program, program.operands_in(&root.fields)?);
        let (inputs, return_kind) = if subroutine {
            if !targets.is_empty() {
                return Err(VmError::InvalidArguments(slot));
            }
            let params = fields.list("parameters")?;
            if params.len() != arguments.len() {
                return Err(VmError::InvalidArguments(slot));
            }
            let mut inputs = Bindings::new();
            for (param, value) in params.iter().zip(arguments) {
                let fields = Fields::node(program, cell_node(&param.value)?)?;
                let name = string_id(pack, fields.string("name")?)?;
                if u64::from(value.kind()) != unsigned(fields.value("register_type")?)?
                    || inputs.insert(name, value).is_some()
                {
                    return Err(VmError::InvalidArguments(slot));
                }
            }
            let return_kind = fields
                .optional("return_type")
                .filter(|cell| !matches!(cell, ArchivedCellValue::Null))
                .map(|value| {
                    u32::try_from(unsigned(value)?)
                        .map_err(|_| VmError::Malformed("invalid register type tag"))
                })
                .transpose()?;
            if return_kind.is_none() && return_bind.is_some() {
                return Err(VmError::InvalidReturn);
            }
            (inputs, return_kind)
        } else {
            (trigger_inputs(pack, program, slot, arguments)?, None)
        };
        let initial = Block::new(
            fields.list("body")?,
            Scope {
                targets,
                ..Scope::default()
            },
        );
        Ok(Self {
            slot,
            program,
            inputs,
            blocks: vec![initial],
            subroutine,
            return_kind,
            return_bind,
        })
    }
}

#[derive(Clone)]
struct ModePlan<'p> {
    request: ModeRequest,
    body: &'p [ArchivedOperandCell],
    bind: Option<u32>,
    condition: Option<u32>,
}

#[derive(Clone)]
enum Resume<'p> {
    Intent {
        bind: Option<u32>,
        payload: ResumePayload,
    },
    Select {
        bind: u32,
        filter: u32,
        group: Option<u32>,
    },
    Allocation {
        bind: u32,
    },
    Mode {
        choices: Vec<ModePlan<'p>>,
    },
    HostMode {
        plan: ModePlan<'p>,
        payload: ResumePayload,
    },
    Play {
        request: OfferPlayRequest,
        bind: Option<u32>,
        payload: ResumePayload,
    },
    Dialect {
        op: u16,
        payload: ResumePayload,
    },
}

#[derive(Clone)]
struct Pending<'p> {
    ballot: Ballot,
    action: Resume<'p>,
}

enum Action<'p> {
    Bind(u32, VmValue),
    Emit {
        intent: VmIntent,
        bind: Option<u32>,
        prefix: Option<Box<RevealPrefix>>,
    },
    Replace,
    Block(&'p [ArchivedOperandCell]),
    Loop {
        body: &'p [ArchivedOperandCell],
        entities: Vec<EntityRef>,
        bind: u32,
    },
    Choice(ChoiceRequest, Resume<'p>),
    Call(Frame<'p>),
    Return(Option<VmValue>),
    Retarget {
        item: u32,
        target_slot: u32,
        replacement: Vec<EntityRef>,
    },
    Trigger(TriggerRequest),
    Play {
        request: OfferPlayRequest,
        bind: Option<u32>,
    },
    Dialect {
        op: u16,
        arguments: Vec<Immediate>,
    },
}

const FRAME_LIMIT: usize = 64;
const BLOCK_LIMIT: usize = 128;

/// A resumable resolution. A step consumes one instruction or returns a ballot.
#[derive(Clone)]
pub struct Vm<'p> {
    pack: &'p ArchivedGamePack,
    card: CardDefId,
    card_slots: std::ops::Range<u32>,
    origin: Origin,
    frames: Vec<Frame<'p>>,
    pending: Option<Pending<'p>>,
    result: Option<VmValue>,
    ticket: u64,
    faulted: bool,
}

impl<'p> Vm<'p> {
    pub fn new(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        slot: u32,
        origin: Origin,
        targets: TargetBindings,
        arguments: Vec<VmValue>,
    ) -> Result<Self, VmError> {
        let card_slots = entry_slots(pack, card, slot)?;
        let frame = Frame::open(pack, slot, targets, arguments, None)?;
        if has_any_declared_entry(
            pack,
            card,
            frame.program,
            &["declared_zone", "zone_first", "chain_target"],
        )? {
            return Err(VmError::InvalidArguments(slot));
        }
        Ok(Self::from_frame(pack, card, card_slots, origin, frame))
    }

    /// Bind an activated ability's mandatory object payment to the signed cost
    /// register. The receipt records original references, independent of targets.
    pub fn with_activation_payment(mut self, objects: Vec<EntityRef>) -> Result<Self, VmError> {
        let slot = self.current().0.slot;
        let spec = crate::activation_spec::read_activation_spec(self.pack, self.card, slot)
            .map_err(|_| VmError::InvalidArguments(slot))?
            .ok_or(VmError::InvalidArguments(slot))?;
        let mut bindings = spec
            .cost
            .stages
            .iter()
            .flat_map(|stage| &stage.payments)
            .filter_map(|payment| match payment {
                crate::play_spec::PaymentRef::Object {
                    count: [1, 1],
                    bind: Some(bind),
                    ..
                } => Some(bind.index),
                _ => None,
            });
        let name = bindings.next().ok_or(VmError::InvalidArguments(slot))?;
        if bindings.next().is_some() || objects.len() != 1 {
            return Err(VmError::InvalidArguments(slot));
        }
        self.store(Some(name), VmValue::EntitySet(objects));
        Ok(self)
    }

    /// Populate the register of a single declared object cost with its paid
    /// selection. These are payment facts, independent of target revalidation.
    pub fn new_with_object_payment(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        slot: u32,
        origin: Origin,
        targets: TargetBindings,
        objects: Vec<EntityRef>,
    ) -> Result<Self, VmError> {
        let mut vm = Self::new(pack, card, slot, origin, targets, Vec::new())?;
        let cost = declared_entry(pack, card, vm.current().0.program, "additional_cost")?
            .and_then(|play| play.additional_cost)
            .ok_or(VmError::InvalidArguments(slot))?;
        let [stage] = &cost.stages[..] else {
            return Err(VmError::InvalidArguments(slot));
        };
        let [
            crate::play_spec::PaymentRef::Object {
                count,
                bind: Some(bind),
                ..
            },
        ] = &stage.payments[..]
        else {
            return Err(VmError::InvalidArguments(slot));
        };
        if !(usize::from(count[0])..=usize::from(count[1])).contains(&objects.len()) {
            return Err(VmError::InvalidArguments(slot));
        }
        vm.store(Some(bind.index), VmValue::EntitySet(objects));
        Ok(vm)
    }

    /// Start with the physical location locked before the object declaration.
    pub fn new_with_preselected_zone(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        slot: u32,
        origin: Origin,
        targets: TargetBindings,
        choice: ZoneFirstChoice,
    ) -> Result<Self, VmError> {
        let card_slots = entry_slots(pack, card, slot)?;
        let mut frame = Frame::open(pack, slot, targets, Vec::new(), None)?;
        let declared = declared_entry(pack, card, frame.program, "zone_first")?
            .and_then(|play| play.zone_first)
            .ok_or(VmError::InvalidArguments(slot))?;
        if declared.play_slot != choice.play_slot || declared.bind.index != choice.bind {
            return Err(VmError::InvalidArguments(slot));
        }
        frame
            .inputs
            .insert(choice.bind, VmValue::Zone(choice.destination()));
        Ok(Self::from_frame(pack, card, card_slots, origin, frame))
    }

    /// Start the resolution with the accepted physical zone from declaration.
    /// The original target may already have been omitted by revalidation.
    pub fn new_with_declared_zone(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        slot: u32,
        origin: Origin,
        targets: TargetBindings,
        choice: DeclaredZoneChoice,
    ) -> Result<Self, VmError> {
        let card_slots = entry_slots(pack, card, slot)?;
        let mut frame = Frame::open(pack, slot, targets, Vec::new(), None)?;
        let declared = declared_entry(pack, card, frame.program, "declared_zone")?
            .and_then(|play| play.declared_zone)
            .ok_or(VmError::InvalidArguments(slot))?;
        if declared.play_slot != choice.play_slot
            || declared.bind.index != choice.bind
            || frame.blocks[0]
                .scope
                .targets
                .get(&declared.target.index)
                .is_some_and(|selected| {
                    !selected.is_empty() && selected.as_slice() != [choice.target]
                })
        {
            return Err(VmError::InvalidArguments(slot));
        }
        match (declared.following, choice.following) {
            (Some((role, bind)), Some((name, object, zone)))
                if bind.index == name
                    && frame.blocks[0]
                        .scope
                        .targets
                        .get(&role.index)
                        .is_none_or(|picked| {
                            picked.is_empty() || picked.as_slice() == [object]
                        }) =>
            {
                frame.inputs.insert(name, VmValue::Zone(zone));
            }
            (None, None) => {}
            _ => return Err(VmError::InvalidArguments(slot)),
        }
        frame
            .inputs
            .insert(choice.bind, VmValue::Zone(choice.destination));
        Ok(Self::from_frame(pack, card, card_slots, origin, frame))
    }

    /// Start with the locked chain target and the host's current finalized
    /// entries. Entity targets should already reflect ordinary revalidation.
    pub fn new_with_declared_chain(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        slot: u32,
        origin: Origin,
        targets: TargetBindings,
        chain: crate::play_spec::chain_target::ChainResolution<'_, impl ExprHost>,
    ) -> Result<Self, VmError> {
        let card_slots = entry_slots(pack, card, slot)?;
        let mut frame = Frame::open(pack, slot, targets, Vec::new(), None)?;
        let declared = declared_entry(pack, card, frame.program, "chain_target")?
            .and_then(|play| play.chain_target)
            .ok_or(VmError::InvalidArguments(slot))?;
        let scope = &frame.blocks[0].scope;
        let context = EvalContext {
            program: frame.program,
            pack,
            host: chain.host,
            registers: &scope.registers,
            inputs: &frame.inputs,
            targets: &scope.targets,
            actor: origin.actor,
            source: origin.source,
        };
        frame.inputs = declared
            .resolution_inputs(&context, origin, chain.choice, chain.items)?
            .ok_or(VmError::InvalidArguments(slot))?;
        Ok(Self::from_frame(pack, card, card_slots, origin, frame))
    }

    /// Start one already chosen mode of this play after revalidating its own
    /// target bindings. Run successive modes in the locked announcement order.
    pub fn new_play_mode(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        mode: u32,
        origin: Origin,
        targets: TargetBindings,
    ) -> Result<Self, VmError> {
        let slot = pack
            .cards
            .get(card.0 as usize)
            .and_then(|definition| definition.play_slot.as_ref())
            .map(|slot| slot.to_native())
            .ok_or(VmError::Malformed("card has no play definition"))?;
        let slots = entry_slots(pack, card, slot)?;
        let frame = Frame::open_play_mode(pack, slot, |id, _| id == mode, targets)?;
        Ok(Self::from_frame(pack, card, slots, origin, frame))
    }

    /// Combine the already rechecked targets of a mode with its own locked
    /// destination or chain item. An unselected mode contributes no inputs.
    pub fn new_declared_play_mode(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        mode: &crate::play_spec::PlayModeRef<'p>,
        origin: Origin,
        targets: TargetBindings,
        zone: Option<crate::play_spec::declared_zone::DeclaredZoneChoice>,
        chain: Option<crate::play_spec::chain_target::ChainResolution<'_, impl ExprHost>>,
    ) -> Result<Self, VmError> {
        let mut vm = Self::new_play_mode(pack, card, mode.id.index, origin, targets)?;
        let frame = &mut vm.frames[0];
        let scope = &frame.blocks[0].scope;
        match (&mode.declared_zone, zone, &mode.chain_target, chain) {
            (Some(declared), Some(choice), None, None)
                if choice.play_slot == frame.slot
                    && choice.bind == declared.bind.index
                    && scope
                        .targets
                        .get(&declared.target.index)
                        .is_some_and(|t| t.as_slice() == [choice.target]) =>
            {
                frame
                    .inputs
                    .insert(choice.bind, VmValue::Zone(choice.destination));
            }
            (None, None, Some(declared), Some(chain)) => {
                let context = EvalContext {
                    program: frame.program,
                    pack,
                    host: chain.host,
                    registers: &scope.registers,
                    inputs: &frame.inputs,
                    targets: &scope.targets,
                    actor: origin.actor,
                    source: origin.source,
                };
                frame.inputs = declared
                    .resolution_inputs(&context, origin, chain.choice, chain.items)?
                    .ok_or(VmError::InvalidArguments(frame.slot))?;
            }
            (None, None, None, None) => {}
            _ => return Err(VmError::InvalidArguments(frame.slot)),
        }
        Ok(vm)
    }

    fn from_frame(
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        card_slots: std::ops::Range<u32>,
        origin: Origin,
        frame: Frame<'p>,
    ) -> Self {
        Self {
            pack,
            card,
            card_slots,
            origin,
            frames: vec![frame],
            pending: None,
            result: None,
            ticket: 0,
            faulted: false,
        }
    }

    pub fn step(&mut self, host: &mut impl VmHost) -> Result<Progress, VmError> {
        self.ensure_active()?;
        if let Some(pending) = self.pending.as_ref() {
            return Ok(Progress::NeedChoice(pending.ballot.clone()));
        }
        self.finish_blocks()?;
        if self.frames.is_empty() {
            return Ok(Progress::Complete(self.result.clone()));
        }

        let (frame, block) = self.current();
        let instruction = match &block.body[block.pc].value {
            ArchivedCellValue::Instruction(index) => index.to_native(),
            _ => return Err(VmError::Malformed("body entry is not an instruction")),
        };
        let action = self.decode(host, frame, block, instruction)?;
        self.apply(host, action)?;
        Ok(self.progress())
    }

    /// Execute up to the requested number of steps, preserving explicit state.
    pub fn advance(&mut self, host: &mut impl VmHost, steps: usize) -> Result<Progress, VmError> {
        self.ensure_active()?;
        for _ in 0..steps {
            let progress = self.step(host)?;
            if progress != Progress::Running {
                return Ok(progress);
            }
        }
        Ok(self.progress())
    }

    /// Validate a submitted answer against the pending request without invoking the host.
    pub fn accepts_pending_choice(&self, player: SeatId, answer: &ChoiceAnswer) -> bool {
        self.ensure_active().is_ok()
            && self.pending.as_ref().is_some_and(|pending| {
                pending.ballot.request.player == player
                    && pending.ballot.request.kind.accepts(answer)
            })
    }

    pub fn resume(
        &mut self,
        host: &mut impl VmHost,
        ticket: u64,
        player: SeatId,
        answer: &ChoiceAnswer,
    ) -> Result<Progress, VmError> {
        self.ensure_active()?;
        let pending = self.pending.as_ref().ok_or(VmError::NoPendingChoice)?;
        if pending.ballot.ticket != ticket || !self.accepts_pending_choice(player, answer) {
            return Err(VmError::InvalidChoice);
        }
        let pending = self.pending.take().ok_or(VmError::NoPendingChoice)?;
        if let Err(error) = self.resume_action(host, &pending.action, answer) {
            if matches!(error, VmError::InvalidHostResponse(_)) {
                self.faulted = true;
            } else {
                self.pending = Some(pending);
            }
            return Err(error);
        }
        Ok(self.progress())
    }

    fn ensure_active(&self) -> Result<(), VmError> {
        if self.faulted {
            return Err(VmError::ResolutionFaulted);
        }
        Ok(())
    }

    fn progress(&self) -> Progress {
        if let Some(pending) = self.pending.as_ref() {
            Progress::NeedChoice(pending.ballot.clone())
        } else if self.frames.is_empty() {
            Progress::Complete(self.result.clone())
        } else {
            Progress::Running
        }
    }

    fn current(&self) -> (&Frame<'p>, &Block<'p>) {
        let frame = self.frames.last().expect("an active frame");
        (frame, frame.blocks.last().expect("an active block"))
    }

    fn block_mut(&mut self) -> &mut Block<'p> {
        self.frames
            .last_mut()
            .expect("an active frame")
            .blocks
            .last_mut()
            .expect("an active block")
    }

    fn advance_pc(&mut self) {
        self.block_mut().pc += 1;
    }

    fn successor_ticket(&self) -> Result<u64, VmError> {
        self.ticket.checked_add(1).ok_or(VmError::TicketExhausted)
    }

    fn issue(&mut self, ticket: u64, request: ChoiceRequest, action: Resume<'p>) {
        self.ticket = ticket;
        self.pending = Some(Pending {
            ballot: Ballot { ticket, request },
            action,
        });
    }

    fn finish_blocks(&mut self) -> Result<(), VmError> {
        while let Some(frame) = self.frames.last_mut() {
            if let Some(block) = frame.blocks.last_mut() {
                if block.pc < block.body.len() {
                    break;
                }
                if let Some(iteration) = &mut block.iteration
                    && let Some(entity) = iteration.remaining.next()
                {
                    block.scope = iteration.baseline.clone();
                    block
                        .scope
                        .registers
                        .insert(iteration.bind, VmValue::Entity(entity));
                    block.pc = 0;
                    continue;
                }
                frame.blocks.pop();
            } else {
                self.return_from_frame(None)?;
            }
        }
        Ok(())
    }

    fn return_from_frame(&mut self, value: Option<VmValue>) -> Result<(), VmError> {
        let frame = self.frames.last().expect("an active frame");
        if frame.return_kind != value.as_ref().map(VmValue::kind) {
            return Err(VmError::InvalidReturn);
        }
        let destination = frame.return_bind;
        self.frames.pop();
        if self.frames.is_empty() {
            self.result = value;
        } else if let (Some(bind), Some(value)) = (destination, value) {
            self.block_mut().scope.registers.insert(bind, value);
        }
        Ok(())
    }

    fn check_block_capacity(&self) -> Result<(), VmError> {
        if self.current().0.blocks.len() >= BLOCK_LIMIT {
            return Err(VmError::FrameLimit);
        }
        Ok(())
    }

    fn subroutine(
        &self,
        name: u32,
        arguments: Vec<VmValue>,
        bind: Option<u32>,
    ) -> Result<Frame<'p>, VmError> {
        let slot = self
            .card_slots
            .clone()
            .find(|index| {
                let definition = &self.pack.bytecode.slots[*index as usize];
                matches!(definition.kind, ArchivedSlotKind::Subroutine)
                    && definition
                        .binding
                        .as_ref()
                        .is_some_and(|id| id.to_native() == name)
            })
            .ok_or(VmError::UnknownSubroutine(name))?;
        Frame::open(self.pack, slot, TargetBindings::new(), arguments, bind)
    }

    fn context<'a, H: ExprHost>(
        &'a self,
        host: &'a H,
        frame: &'a Frame<'p>,
        block: &'a Block<'p>,
    ) -> EvalContext<'a, 'p, H> {
        EvalContext {
            program: frame.program,
            pack: self.pack,
            host,
            registers: &block.scope.registers,
            inputs: &frame.inputs,
            targets: &block.scope.targets,
            actor: self.origin.actor,
            source: self.origin.source,
        }
    }

    fn decode(
        &self,
        host: &impl VmHost,
        frame: &Frame<'p>,
        block: &Block<'p>,
        instruction: u32,
    ) -> Result<Action<'p>, VmError> {
        let program = frame.program;
        let opcode = program.opcode(instruction)?;
        let context = self.context(host, frame, block);
        let fields = Fields::new(program, program.instruction_fields(instruction)?);
        let declaration = |node| {
            program.node(node)?;
            Ok::<_, VmError>(DeclarationRef {
                slot: frame.slot,
                node,
            })
        };
        let bind = || {
            fields
                .optional_string("bind")?
                .map(|index| string_id(self.pack, index))
                .transpose()
        };
        let mandatory_bind = || string_id(self.pack, fields.string("bind")?);
        Ok(match opcode {
            Opcode::Bind => Action::Bind(
                mandatory_bind()?,
                operand(
                    &context,
                    program,
                    fields.node_id("value")?,
                    self.origin.chain_item,
                )?,
            ),
            Opcode::EmitIntent => {
                let node = fields.node_id("intent")?;
                let intent = intent::IntentReader {
                    pack: self.pack,
                    program,
                    slot: frame.slot,
                    context: &context,
                }
                .intent(node, self.card)?;
                let prefix = if host.replaces_revealed_prefixes()
                    && matches!(intent, VmIntent::Reveal { .. })
                {
                    reveal::prefix(&context, frame, node)?.map(Box::new)
                } else {
                    None
                };
                Action::Emit {
                    intent,
                    bind: bind()?,
                    prefix,
                }
            }
            Opcode::ReplaceOriginal => {
                if !matches!(program.slot().kind, ArchivedSlotKind::Replacement) {
                    return Err(VmError::Malformed("replace_original outside a replacement"));
                }
                Action::Replace
            }
            Opcode::SelectCards => {
                let (min, max) = choice_range(fields)?;
                let filter = fields.node_id("filter")?;
                let group = fields.optional_node("group_constraint")?;
                let player = context.player(fields.node_id("player")?)?;
                let candidates = context.matching_entities(filter)?;
                if candidates.len() < usize::from(min) {
                    // A replaced prefix may no longer contain any of the cards
                    // required for a subsequent selection.
                    if host.replaces_revealed_prefixes()
                        && candidates.is_empty()
                        && reveal::empty_prefix(&context, frame, filter)?
                    {
                        return Ok(Action::Bind(
                            mandatory_bind()?,
                            VmValue::EntitySet(Vec::new()),
                        ));
                    }
                    return Err(VmError::InvalidChoice);
                }
                let visibility = match unsigned(fields.value("visibility")?)? {
                    tag if tag == u64::from(symbol_tag("public")) => SelectionVisibility::Public,
                    tag if tag == u64::from(symbol_tag("private_search")) => {
                        SelectionVisibility::PrivateSearch
                    }
                    _ => return Err(VmError::Malformed("unknown selection visibility")),
                };
                let ordered = fields.optional("ordered").is_some() && fields.bool("ordered")?;
                let kind = if ordered {
                    ChoiceKind::Ordered {
                        candidates,
                        min,
                        max,
                        visibility,
                    }
                } else {
                    ChoiceKind::Entities {
                        candidates,
                        min,
                        max,
                        visibility,
                    }
                };
                Action::Choice(
                    ChoiceRequest { player, kind },
                    Resume::Select {
                        bind: mandatory_bind()?,
                        filter,
                        group,
                    },
                )
            }
            Opcode::ChooseMode => {
                let player = context.player(fields.node_id("player")?)?;
                let bind = bind()?;
                let mut choices = Vec::new();
                for field in fields.list("modes")? {
                    let mode = Fields::node(program, cell_node(&field.value)?)?;
                    let condition = mode.optional_node("condition")?;
                    if let Some(condition) = condition
                        && !context.bool(condition)?
                    {
                        continue;
                    }
                    let id = string_id(self.pack, mode.string("id")?)?;
                    if choices
                        .iter()
                        .any(|choice: &ModePlan| choice.request.mode == id)
                    {
                        return Err(VmError::Malformed("duplicate mode identifier"));
                    }
                    let targets = mode
                        .list("targets")?
                        .iter()
                        .map(|field| declaration(cell_node(&field.value)?))
                        .collect::<Result<Vec<_>, _>>()?;
                    for target in &targets {
                        let binding = Fields::node(program, target.node)?.string("bind")?;
                        if block.scope.targets.contains_key(&binding) {
                            return Err(VmError::Malformed("mode shadows a declared target"));
                        }
                    }
                    choices.push(ModePlan {
                        request: ModeRequest {
                            origin: self.origin,
                            player,
                            mode: id,
                            additional_cost: mode
                                .optional_node("additional_cost")?
                                .map(declaration)
                                .transpose()?,
                            targets,
                        },
                        body: mode.list("body")?,
                        bind,
                        condition,
                    });
                }
                if choices.is_empty() {
                    return Err(VmError::InvalidChoice);
                }
                let candidates = choices.iter().map(|choice| choice.request.mode).collect();
                Action::Choice(
                    ChoiceRequest {
                        player,
                        kind: ChoiceKind::Modes { candidates },
                    },
                    Resume::Mode { choices },
                )
            }
            Opcode::AllocateBudget => {
                let player = context.player(fields.node_id("player")?)?;
                let mut candidates = Vec::new();
                for candidate in context.set(fields.node_id("candidates")?)? {
                    if !candidates.contains(&candidate) {
                        candidates.push(candidate);
                    }
                }
                let budget = context.int(fields.node_id("budget")?)?;
                let limit = |key| -> Result<_, VmError> {
                    Ok(fields
                        .optional_node(key)?
                        .map(|node| context.int(node))
                        .transpose()?)
                };
                let min_each = limit("min_each")?.unwrap_or(0);
                let max_each = limit("max_each")?.unwrap_or(budget);
                if budget < 0 || min_each < 0 || max_each < min_each {
                    return Err(VmError::Malformed("invalid allocation bounds"));
                }
                let allow_unused = fields.bool("allow_unused")?;
                let count = candidates.len() as i64;
                if i64::from(min_each) * count > i64::from(budget)
                    || (!allow_unused && i64::from(max_each) * count < i64::from(budget))
                {
                    return Err(VmError::InvalidChoice);
                }
                Action::Choice(
                    ChoiceRequest {
                        player,
                        kind: ChoiceKind::Allocation {
                            candidates,
                            budget,
                            min_each,
                            max_each,
                            allow_unused,
                        },
                    },
                    Resume::Allocation {
                        bind: mandatory_bind()?,
                    },
                )
            }
            Opcode::OfferPlay => Action::Play {
                request: OfferPlayRequest {
                    origin: self.origin,
                    player: context.player(fields.node_id("player")?)?,
                    grant: declaration(fields.node_id("grant")?)?,
                    optional: fields.bool("optional")?,
                },
                bind: bind()?,
            },
            Opcode::Branch => {
                let condition = context.bool(fields.node_id("condition")?)?;
                Action::Block(fields.list(if condition { "then" } else { "else" })?)
            }
            Opcode::ForEach => Action::Loop {
                body: fields.list("body")?,
                entities: context.set(fields.node_id("entities")?)?,
                bind: mandatory_bind()?,
            },
            Opcode::RetargetChainItem => Action::Retarget {
                item: chain_item(
                    program,
                    context.registers,
                    context.inputs,
                    fields.node_id("item")?,
                    self.origin.chain_item,
                )?,
                target_slot: string_id(self.pack, fields.string("target_slot")?)?,
                replacement: context.set(fields.node_id("replacement")?)?,
            },
            Opcode::RegisterDelayedTrigger | Opcode::EmitReflexiveTrigger => {
                let name = string_id(self.pack, fields.string("body_ref")?)?;
                let captures = operands(
                    &context,
                    program,
                    fields.list("capture_regs")?,
                    self.origin.chain_item,
                )?;
                let capture_subject = opcode == Opcode::RegisterDelayedTrigger
                    && fields
                        .optional("capture_event_subject")
                        .map(|_| fields.bool("capture_event_subject"))
                        .transpose()?
                        .unwrap_or(false);
                let mut probe_args = captures.clone();
                if capture_subject {
                    // Check the final argument type before the matching event exists.
                    probe_args.push(VmValue::Entity(self.origin.source));
                }
                let body_slot = self.subroutine(name, probe_args, None)?.slot;
                let schedule = if opcode == Opcode::EmitReflexiveTrigger {
                    match fields.optional("after_source_exit") {
                        None | Some(ArchivedCellValue::Null) => TriggerSchedule::Reflexive,
                        Some(config) => {
                            if self.origin.chain_item.is_none() {
                                return Err(VmError::Malformed(
                                    "an exit-bound trigger requires a parent item",
                                ));
                            }
                            let config = Fields::node(program, cell_node(config)?)?;
                            let optional = config.bool("optional")?;
                            let optional_fee =
                                if let Some(index) = config.optional_node("optional_fee")? {
                                    let fee = Fields::node(program, index)?;
                                    let resource =
                                        symbol_id(self.pack, fee.value("resource")?, "resource")?;
                                    let amount = u32::try_from(integer(fee.value("amount")?)?)
                                        .map_err(|_| {
                                            VmError::Malformed("invalid reflexive resource amount")
                                        })?;
                                    if !optional || amount == 0 {
                                        return Err(VmError::Malformed(
                                            "invalid optional reflexive fee",
                                        ));
                                    }
                                    Some((resource, amount))
                                } else {
                                    None
                                };
                            TriggerSchedule::ReflexiveAfterSourceExit {
                                zone_kind: symbol_id(self.pack, config.value("zone")?, "zone")?,
                                optional,
                                optional_fee,
                            }
                        }
                    }
                } else {
                    let node = fields.node_id("duration")?;
                    let duration = match program.node(node)?.tag.to_native() {
                        tag if tag == symbol_tag("next_occurrence") => {
                            TriggerDuration::NextOccurrence
                        }
                        tag if tag == symbol_tag("until_end_of_turn") => {
                            TriggerDuration::UntilEndOfTurn
                        }
                        tag if tag == symbol_tag("until_event") => TriggerDuration::UntilEvent(
                            declaration(Fields::node(program, node)?.node_id("event")?)?,
                        ),
                        tag if tag == symbol_tag("next_occurrences") => {
                            let config = Fields::node(program, node)?;
                            let remaining = u16::try_from(unsigned(config.value("count")?)?)
                                .ok()
                                .and_then(NonZeroU16::new)
                                .ok_or(VmError::Malformed("invalid delayed occurrence count"))?;
                            TriggerDuration::NextOccurrences {
                                remaining,
                                expires: declaration(config.node_id("event")?)?,
                            }
                        }
                        _ => return Err(VmError::Malformed("unknown trigger duration")),
                    };
                    let event = declaration(fields.node_id("event")?)?;
                    if capture_subject {
                        TriggerSchedule::DelayedWithSubject { event, duration }
                    } else {
                        TriggerSchedule::Delayed { event, duration }
                    }
                };
                Action::Trigger(TriggerRequest {
                    origin: self.origin,
                    body_slot,
                    captures,
                    schedule,
                })
            }
            Opcode::CallSubroutine => {
                let name = string_id(self.pack, fields.string("name")?)?;
                let arguments = operands(
                    &context,
                    program,
                    fields.list("args")?,
                    self.origin.chain_item,
                )?;
                let frame = self.subroutine(name, arguments, bind()?)?;
                if self.frames.len() >= FRAME_LIMIT
                    || self.frames.iter().any(|caller| caller.slot == frame.slot)
                {
                    return Err(VmError::FrameLimit);
                }
                Action::Call(frame)
            }
            Opcode::Return => {
                if !frame.subroutine {
                    return Err(VmError::InvalidReturn);
                }
                Action::Return(
                    fields
                        .optional_node("value")?
                        .map(|node| operand(&context, program, node, self.origin.chain_item))
                        .transpose()?,
                )
            }
            Opcode::DialectOp => {
                let op = u16::try_from(unsigned(fields.value("op_id")?)?)
                    .map_err(|_| VmError::Malformed("invalid dialect operation ID"))?;
                let arguments = fields
                    .list("imm_args")?
                    .iter()
                    .map(|arg| immediate(self.pack, program, cell_node(&arg.value)?))
                    .collect::<Result<Vec<_>, _>>()?;
                validate_dialect_signature(self.pack, op, &arguments)?;
                Action::Dialect { op, arguments }
            }
        })
    }

    fn apply(&mut self, host: &mut impl VmHost, action: Action<'p>) -> Result<(), VmError> {
        match action {
            Action::Bind(name, value) => {
                self.ensure_bind(Some(name), value.kind())?;
                self.advance_pc();
                self.store(Some(name), value);
            }
            Action::Emit {
                intent,
                bind,
                prefix,
            } => {
                self.ensure_bind(bind, symbol_tag("intent_outcome"))?;
                let ticket = self.successor_ticket()?;
                let result = if let Some(prefix) = prefix {
                    host.emit_prefix(self.origin, intent, *prefix)?
                } else {
                    host.emit(self.origin, intent)?
                };
                self.advance_pc();
                self.finish_intent(host, ticket, bind, result);
            }
            Action::Replace => {
                host.replace_original(self.origin)?;
                self.advance_pc();
            }
            Action::Block(body) => {
                self.check_block_capacity()?;
                let scope = self.current().1.scope.clone();
                self.advance_pc();
                self.frames
                    .last_mut()
                    .unwrap()
                    .blocks
                    .push(Block::new(body, scope));
            }
            Action::Loop {
                body,
                entities,
                bind,
            } => {
                self.check_block_capacity()?;
                self.ensure_bind(Some(bind), symbol_tag("entity"))?;
                self.advance_pc();
                let mut remaining = entities.into_iter();
                if let Some(entity) = remaining.next() {
                    let baseline = self.current().1.scope.clone();
                    let mut block = Block::new(body, baseline.clone());
                    block.scope.registers.insert(bind, VmValue::Entity(entity));
                    block.iteration = Some(Iteration {
                        remaining,
                        bind,
                        baseline,
                    });
                    self.frames.last_mut().unwrap().blocks.push(block);
                }
            }
            Action::Choice(request, action) => {
                let ticket = self.successor_ticket()?;
                match &action {
                    Resume::Select { bind, .. } => {
                        self.ensure_bind(Some(*bind), symbol_tag("entity_set"))?
                    }
                    Resume::Allocation { bind } => {
                        self.ensure_bind(Some(*bind), symbol_tag("allocation"))?
                    }
                    Resume::Mode { choices } => {
                        self.ensure_bind(choices[0].bind, symbol_tag("mode"))?
                    }
                    _ => return Err(VmError::Malformed("unexpected start choice continuation")),
                }
                self.advance_pc();
                self.issue(ticket, request, action);
            }
            Action::Call(frame) => {
                if let Some(return_kind) = frame.return_kind {
                    self.ensure_bind(frame.return_bind, return_kind)?;
                }
                self.advance_pc();
                self.frames.push(frame);
            }
            Action::Return(value) => self.return_from_frame(value)?,
            Action::Retarget {
                item,
                target_slot,
                replacement,
            } => {
                host.retarget(self.origin, item, target_slot, &replacement)?;
                self.advance_pc();
            }
            Action::Trigger(request) => {
                host.register_trigger(request)?;
                self.advance_pc();
            }
            Action::Play { request, bind } => {
                self.ensure_bind(bind, symbol_tag("intent_outcome"))?;
                let ticket = self.successor_ticket()?;
                let (frame, block) = self.current();
                let outcome = host.offer_play_with_bindings(
                    request,
                    &block.scope.registers,
                    &frame.inputs,
                    &block.scope.targets,
                )?;
                self.advance_pc();
                self.finish_play(ticket, request, bind, outcome);
            }
            Action::Dialect { op, arguments } => {
                let ticket = self.successor_ticket()?;
                let progress = host.start_dialect(self.origin, op, &arguments)?;
                self.advance_pc();
                self.finish_dialect(ticket, op, progress);
            }
        }
        Ok(())
    }

    fn resume_action(
        &mut self,
        host: &mut impl VmHost,
        action: &Resume<'p>,
        answer: &ChoiceAnswer,
    ) -> Result<(), VmError> {
        match (action, answer) {
            (Resume::Intent { bind, payload }, _) => {
                let ticket = self.successor_ticket()?;
                let outcome = host.resume_intent(self.origin, *payload, answer)?;
                self.finish_intent(host, ticket, *bind, outcome);
            }
            (
                Resume::Select {
                    bind,
                    filter,
                    group,
                },
                ChoiceAnswer::Entities(items),
            ) => {
                let (frame, block) = self.current();
                let context = self.context(host, frame, block);
                for entity in items {
                    if !context.filter(*filter, *entity)? {
                        return Err(VmError::InvalidChoice);
                    }
                }
                if let Some(group) = group
                    && !context.group(*group, items)?
                {
                    return Err(VmError::InvalidChoice);
                }
                self.store(Some(*bind), VmValue::EntitySet(items.clone()));
            }
            (Resume::Allocation { bind }, ChoiceAnswer::Allocation(allocations)) => {
                if allocations.iter().any(|(entity, _)| !host.is_live(*entity)) {
                    return Err(VmError::InvalidChoice);
                }
                self.store(Some(*bind), VmValue::Allocation(allocations.clone()));
            }
            (Resume::Mode { choices }, ChoiceAnswer::Mode(id)) => {
                self.check_block_capacity()?;
                let plan = choices
                    .iter()
                    .find(|choice| choice.request.mode == *id)
                    .ok_or(VmError::InvalidChoice)?;
                let (frame, block) = self.current();
                if let Some(condition) = plan.condition
                    && !self.context(host, frame, block).bool(condition)?
                {
                    return Err(VmError::InvalidChoice);
                }
                if plan.request.additional_cost.is_none() && plan.request.targets.is_empty() {
                    self.complete_mode(plan, TargetBindings::new())?;
                } else {
                    let ticket = self.successor_ticket()?;
                    let outcome = host.prepare_mode(&plan.request)?;
                    self.finish_mode(ticket, plan, outcome)?;
                }
            }
            (Resume::HostMode { plan, payload }, _) => {
                self.check_block_capacity()?;
                let ticket = self.successor_ticket()?;
                let outcome = host.resume_mode(&plan.request, *payload, answer)?;
                self.finish_mode(ticket, plan, outcome)?;
            }
            (
                Resume::Play {
                    request,
                    bind,
                    payload,
                },
                _,
            ) => {
                let ticket = self.successor_ticket()?;
                let outcome = host.resume_play(*request, *payload, answer)?;
                self.finish_play(ticket, *request, *bind, outcome);
            }
            (Resume::Dialect { op, payload }, _) => {
                let ticket = self.successor_ticket()?;
                let outcome = host.resume_dialect(self.origin, *op, *payload, answer)?;
                self.finish_dialect(ticket, *op, outcome);
            }
            _ => return Err(VmError::InvalidChoice),
        }
        Ok(())
    }

    fn ensure_bind(&self, name: Option<u32>, kind: u32) -> Result<(), VmError> {
        if let Some(name) = name
            && let Some(prior) = self.current().1.scope.registers.get(&name)
            && prior.kind() != kind
        {
            return Err(VmError::WrongRegisterType(name));
        }
        Ok(())
    }

    fn store(&mut self, name: Option<u32>, value: VmValue) {
        if let Some(name) = name {
            self.block_mut().scope.registers.insert(name, value);
        }
    }

    fn complete_mode(
        &mut self,
        plan: &ModePlan<'p>,
        targets: TargetBindings,
    ) -> Result<(), VmError> {
        let (frame, block) = self.current();
        if plan.request.targets.len() != targets.len() {
            return Err(VmError::InvalidHostResponse(
                "mode host returned the wrong number of target bindings",
            ));
        }
        for target in &plan.request.targets {
            let binding = Fields::node(frame.program, target.node)?.string("bind")?;
            if !targets.contains_key(&binding) || block.scope.targets.contains_key(&binding) {
                return Err(VmError::InvalidHostResponse(
                    "mode host returned an invalid target binding",
                ));
            }
        }
        let mut scope = block.scope.clone();
        scope.targets.extend(targets);
        self.store(plan.bind, VmValue::Mode(plan.request.mode));
        self.frames
            .last_mut()
            .unwrap()
            .blocks
            .push(Block::new(plan.body, scope));
        Ok(())
    }

    fn finish_mode(
        &mut self,
        ticket: u64,
        plan: &ModePlan<'p>,
        outcome: HostStep<TargetBindings>,
    ) -> Result<(), VmError> {
        match outcome {
            HostStep::Complete(targets) => self.complete_mode(plan, targets)?,
            HostStep::NeedChoice { request, payload } => self.issue(
                ticket,
                request,
                Resume::HostMode {
                    plan: plan.clone(),
                    payload,
                },
            ),
        }
        Ok(())
    }

    fn finish_play(
        &mut self,
        ticket: u64,
        play: OfferPlayRequest,
        bind: Option<u32>,
        outcome: HostStep<VmOutcome>,
    ) {
        match outcome {
            HostStep::Complete(outcome) => self.store(bind, VmValue::IntentOutcome(outcome)),
            HostStep::NeedChoice { request, payload } => {
                self.issue(
                    ticket,
                    request,
                    Resume::Play {
                        request: play,
                        bind,
                        payload,
                    },
                );
            }
        }
    }

    fn finish_intent(
        &mut self,
        host: &mut impl VmHost,
        ticket: u64,
        bind: Option<u32>,
        outcome: HostStep<VmOutcome>,
    ) {
        match outcome {
            HostStep::Complete(outcome) => {
                if let Some((register, cards)) = host.take_reveal_result() {
                    // Branches hold lexical copies of the same binding. Reconcile
                    // each copy so that the enclosing continuation sees the result.
                    for block in &mut self.frames.last_mut().expect("active instruction").blocks {
                        if let Some(VmValue::EntitySet(members)) =
                            block.scope.registers.get_mut(&register)
                        {
                            members.clone_from(&cards);
                        }
                    }
                }
                self.store(bind, VmValue::IntentOutcome(outcome));
            }
            HostStep::NeedChoice { request, payload } => {
                self.issue(ticket, request, Resume::Intent { bind, payload });
            }
        }
    }

    fn finish_dialect(&mut self, ticket: u64, op: u16, outcome: HostStep<()>) {
        if let HostStep::NeedChoice { request, payload } = outcome {
            self.issue(ticket, request, Resume::Dialect { op, payload });
        }
    }
}

fn choice_range(fields: Fields<'_>) -> Result<(u16, u16), VmError> {
    let [min, max] = fields.list("count")? else {
        return Err(VmError::Malformed("choice count must contain two bounds"));
    };
    let min = u16::try_from(unsigned(&min.value)?)
        .map_err(|_| VmError::Malformed("invalid minimum choice count"))?;
    let max = u16::try_from(unsigned(&max.value)?)
        .map_err(|_| VmError::Malformed("invalid maximum choice count"))?;
    if min > max {
        return Err(VmError::Malformed("choice count bounds are reversed"));
    }
    Ok((min, max))
}

fn trigger_inputs(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    slot: u32,
    arguments: Vec<VmValue>,
) -> Result<Bindings, VmError> {
    use crate::trigger_spec::{read_player_target, read_trigger_zone_target};

    let mut inputs = Bindings::new();
    let mut arguments = arguments.into_iter();
    if let Some(capture) = trigger_capture_input(pack, program)? {
        match capture {
            TriggerInput::Zone(name) => {
                let Some(value @ VmValue::Zone(_)) = arguments.next() else {
                    return Err(VmError::InvalidArguments(slot));
                };
                inputs.insert(name, value);
            }
            TriggerInput::Entity(name) => {
                let Some(value @ VmValue::Entity(_)) = arguments.next() else {
                    return Err(VmError::InvalidArguments(slot));
                };
                inputs.insert(name, value);
            }
            TriggerInput::Amount(name) => {
                let Some(value @ VmValue::Int(_)) = arguments.next() else {
                    return Err(VmError::InvalidArguments(slot));
                };
                inputs.insert(name, value);
            }
            TriggerInput::Route(names) => {
                for name in names {
                    let Some(value @ VmValue::Zone(_)) = arguments.next() else {
                        return Err(VmError::InvalidArguments(slot));
                    };
                    inputs.insert(name, value);
                }
            }
            TriggerInput::DestinationSubject([subject, destination]) => {
                let (Some(entity @ VmValue::Entity(_)), Some(zone @ VmValue::Zone(_))) =
                    (arguments.next(), arguments.next())
                else {
                    return Err(VmError::InvalidArguments(slot));
                };
                inputs.insert(subject, entity);
                inputs.insert(destination, zone);
            }
        }
    }
    if let Some(selection) = read_trigger_zone_target(pack, program)
        .map_err(|_| VmError::Malformed("invalid trigger zone declaration"))?
    {
        let Some(value @ VmValue::Zone(_)) = arguments.next() else {
            return Err(VmError::InvalidArguments(slot));
        };
        if inputs.insert(selection.bind.index, value).is_some() {
            return Err(VmError::InvalidArguments(slot));
        }
    }
    if let Some(target) = read_player_target(pack, program)
        .map_err(|_| VmError::Malformed("invalid trigger player declaration"))?
    {
        let bind = target.bind();
        let Some(value @ VmValue::Player(_)) = arguments.next() else {
            return Err(VmError::InvalidArguments(slot));
        };
        if inputs.insert(bind.index, value).is_some() {
            return Err(VmError::InvalidArguments(slot));
        }
    }
    if arguments.next().is_some() {
        return Err(VmError::InvalidArguments(slot));
    }
    Ok(inputs)
}

#[derive(Clone, Copy)]
enum TriggerInput {
    Amount(u32),
    Zone(u32),
    Entity(u32),
    Route([u32; 2]),
    DestinationSubject([u32; 2]),
}

impl TriggerInput {
    fn names(self) -> impl Iterator<Item = u32> {
        match self {
            Self::Amount(name) | Self::Zone(name) | Self::Entity(name) => [Some(name), None],
            Self::Route([first, second]) | Self::DestinationSubject([first, second]) => {
                [Some(first), Some(second)]
            }
        }
        .into_iter()
        .flatten()
    }
}

fn trigger_capture_input(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
) -> Result<Option<TriggerInput>, VmError> {
    let Some(root) = program
        .root()
        .filter(|root| root.tag.to_native() == symbol_tag("triggered"))
    else {
        return Ok(None);
    };
    let fields = Fields::new(program, program.operands_in(&root.fields)?);
    let Some(name) = fields.optional_string("capture")? else {
        return Ok(None);
    };
    let name = string_id(pack, name)?;
    Ok(match pack.strings[name as usize].as_str() {
        "event_origin" | "event_destination" | "source_last_known_origin" => {
            Some(TriggerInput::Zone(name))
        }
        "event_subject" | "event_actor_subject" | "subject_as_source_with_donor" => {
            Some(TriggerInput::Entity(name))
        }
        "event_amount" => Some(TriggerInput::Amount(name)),
        "event_route" => Some(TriggerInput::Route(
            crate::trigger_spec::event_pair_bindings(pack, ["event_origin", "event_destination"])
                .ok_or(VmError::Malformed("missing event route binding"))?,
        )),
        "event_destination_subject" => Some(TriggerInput::DestinationSubject(
            crate::trigger_spec::event_pair_bindings(pack, ["event_subject", "event_destination"])
                .ok_or(VmError::Malformed(
                    "missing event subject and destination bindings",
                ))?,
        )),
        _ => None,
    })
}

fn has_any_declared_entry<'p>(
    pack: &'p ArchivedGamePack,
    card: CardDefId,
    program: RuleProgram<'p>,
    keys: &[&'static str],
) -> Result<bool, VmError> {
    if program
        .root()
        .is_none_or(|root| !crate::is_resolve_tag(root.tag.to_native()))
    {
        return Ok(false);
    }
    let Some(slot) = pack
        .cards
        .get(card.0 as usize)
        .and_then(|definition| definition.play_slot.as_ref())
        .map(|slot| slot.to_native())
    else {
        return Ok(false);
    };
    let play = RuleProgram::new(pack, slot)?;
    let Some(root) = play.root() else {
        return Ok(false);
    };
    let fields = Fields::new(play, play.operands_in(&root.fields)?);
    if !keys
        .iter()
        .any(|key| !matches!(fields.optional(key), None | Some(ArchivedCellValue::Null)))
    {
        return Ok(false);
    }
    Ok(read_play_spec(pack, card)
        .map_err(|_| VmError::Malformed("invalid play declaration for the resolution"))?
        .is_some())
}

fn declared_entry<'p>(
    pack: &'p ArchivedGamePack,
    card: CardDefId,
    program: RuleProgram<'p>,
    field: &'static str,
) -> Result<Option<crate::play_spec::PlaySpecRef<'p>>, VmError> {
    if program
        .root()
        .is_none_or(|root| !crate::is_resolve_tag(root.tag.to_native()))
    {
        return Ok(None);
    }
    let Some(slot) = pack
        .cards
        .get(card.0 as usize)
        .and_then(|definition| definition.play_slot.as_ref())
        .map(|slot| slot.to_native())
    else {
        return Ok(None);
    };
    let play = RuleProgram::new(pack, slot)?;
    let Some(root) = play.root() else {
        return Ok(None);
    };
    let fields = Fields::new(play, play.operands_in(&root.fields)?);
    if matches!(fields.optional(field), None | Some(ArchivedCellValue::Null)) {
        return Ok(None);
    }
    read_play_spec(pack, card)
        .map_err(|_| VmError::Malformed("invalid play declaration for the resolution"))
}

fn entry_slots(
    pack: &ArchivedGamePack,
    card: CardDefId,
    slot: u32,
) -> Result<std::ops::Range<u32>, VmError> {
    let definition = pack
        .cards
        .get(card.0 as usize)
        .ok_or(VmError::InvalidSlot(slot))?;
    let start = definition.slots.start.to_native();
    let end = start
        .checked_add(definition.slots.len.to_native())
        .filter(|end| *end as usize <= pack.bytecode.slots.len())
        .ok_or(VmError::InvalidSlot(slot))?;
    let slots = start..end;
    if !slots.contains(&slot) {
        return Err(VmError::InvalidSlot(slot));
    }
    Ok(slots)
}

fn read_binding(
    program: RuleProgram<'_>,
    registers: &Bindings,
    inputs: &Bindings,
    node: u32,
) -> Result<VmValue, VmError> {
    let fields = Fields::node(program, node)?;
    let name = fields.string("name")?;
    let pool = match program.node(node)?.tag.to_native() {
        tag if tag == symbol_tag("register") => registers,
        tag if tag == symbol_tag("input") => inputs,
        _ => return Err(VmError::Malformed("unknown binding reference")),
    };
    pool.get(&name)
        .cloned()
        .ok_or(VmError::MissingRegister(name))
}

fn chain_item(
    program: RuleProgram<'_>,
    registers: &Bindings,
    inputs: &Bindings,
    node: u32,
    current: Option<u32>,
) -> Result<u32, VmError> {
    if program.node(node)?.tag.to_native() == symbol_tag("current") {
        return current.ok_or(VmError::Malformed("there is no current chain item"));
    }
    match read_binding(program, registers, inputs, node)? {
        VmValue::ChainItem(item) => Ok(item),
        _ => Err(VmError::Malformed("expected a chain item register")),
    }
}

/// Evaluate a signed binding against a fresh world, e.g. when a replacement
/// leaves the object referenced by a follow-up grant in its original zone.
pub fn evaluate_binding(
    context: &EvalContext<'_, '_, impl ExprHost>,
    instruction: u32,
    current: Option<u32>,
) -> Result<(u32, VmValue), VmError> {
    let program = context.program;
    if program.opcode(instruction)? != Opcode::Bind {
        return Err(VmError::Malformed("expected a binding"));
    }
    let fields = Fields::new(program, program.instruction_fields(instruction)?);
    let name = string_id(context.pack, fields.string("bind")?)?;
    Ok((
        name,
        operand(context, program, fields.node_id("value")?, current)?,
    ))
}

fn operand(
    context: &EvalContext<'_, '_, impl ExprHost>,
    program: RuleProgram<'_>,
    node: u32,
    current: Option<u32>,
) -> Result<VmValue, VmError> {
    let fields = Fields::node(program, node)?;
    let value = fields.node_id("value")?;
    let kind = program.node(node)?.tag.to_native();
    Ok(match kind {
        t if t == symbol_tag("int") => VmValue::Int(context.int(value)?),
        t if t == symbol_tag("bool") => VmValue::Bool(context.bool(value)?),
        t if t == symbol_tag("entity") => VmValue::Entity(context.entity(value)?),
        t if t == symbol_tag("entity_set") => VmValue::EntitySet(context.set(value)?),
        t if t == symbol_tag("player") => VmValue::Player(context.player(value)?),
        t if t == symbol_tag("zone") => VmValue::Zone(context.zone(value)?),
        t if t == symbol_tag("chain_item") => VmValue::ChainItem(chain_item(
            program,
            context.registers,
            context.inputs,
            value,
            current,
        )?),
        t if t == symbol_tag("intent_outcome")
            || t == symbol_tag("mode")
            || t == symbol_tag("allocation") =>
        {
            let value = read_binding(program, context.registers, context.inputs, value)?;
            if value.kind() != t {
                return Err(VmError::Malformed("operand and register types differ"));
            }
            value
        }
        _ => return Err(VmError::Malformed("unknown typed operand")),
    })
}

fn operands(
    context: &EvalContext<'_, '_, impl ExprHost>,
    program: RuleProgram<'_>,
    items: &[ArchivedOperandCell],
    current: Option<u32>,
) -> Result<Vec<VmValue>, VmError> {
    items
        .iter()
        .map(|item| operand(context, program, cell_node(&item.value)?, current))
        .collect()
}

/// Recover the named lexical bindings in a delayed trigger's frozen captures.
/// A capture of an expression still supplies a body argument but does not
/// create a named binding for evaluating the event. Both the registration
/// event and its expiry can refer to the original captured registers or inputs.
pub fn delayed_event_bindings(
    pack: &ArchivedGamePack,
    event: DeclarationRef,
    captures: &[VmValue],
) -> Result<(Bindings, Bindings), VmError> {
    let mut registers = Bindings::new();
    let mut inputs = Bindings::new();
    if captures.is_empty() {
        return Ok((registers, inputs));
    }

    let program = RuleProgram::new(pack, event.slot)?;
    let mut registration = None;
    for index in 0..program.slot().instructions.len.to_native() {
        if program.opcode(index)? != Opcode::RegisterDelayedTrigger {
            continue;
        }
        let fields = Fields::new(program, program.instruction_fields(index)?);
        let expiry = Fields::node(program, fields.node_id("duration")?)?.optional_node("event")?;
        if fields.node_id("event")? != event.node && expiry != Some(event.node) {
            continue;
        }
        if registration.replace(fields).is_some() {
            return Err(VmError::Malformed(
                "delayed filter has multiple registrations",
            ));
        }
    }
    let Some(fields) = registration else {
        return Err(VmError::Malformed("missing delayed filter registration"));
    };
    let operands = fields.list("capture_regs")?;
    if operands.len() != captures.len() {
        return Err(VmError::Malformed("wrong number of delayed captures"));
    }
    for (operand, captured) in operands.iter().zip(captures) {
        let operand = Fields::node(program, cell_node(&operand.value)?)?;
        let value = operand.node_id("value")?;
        let bindings = match program.node(value)?.tag.to_native() {
            tag if tag == symbol_tag("register") => &mut registers,
            tag if tag == symbol_tag("input") => &mut inputs,
            _ => continue,
        };
        let name = string_id(pack, Fields::node(program, value)?.string("name")?)?;
        if let Some(prior) = bindings.insert(name, captured.clone())
            && prior != *captured
        {
            return Err(VmError::Malformed("delayed capture has conflicting values"));
        }
    }
    Ok((registers, inputs))
}

fn immediate(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    node: u32,
) -> Result<Immediate, VmError> {
    let fields = Fields::node(program, node)?;
    let symbol = |kind| symbol_id(pack, fields.value("id")?, kind);
    Ok(match program.node(node)?.tag.to_native() {
        t if t == symbol_tag("int") => Immediate::Int(integer(fields.value("value")?)?),
        t if t == symbol_tag("bool") => Immediate::Bool(fields.bool("value")?),
        t if t == symbol_tag("text") => Immediate::Text(string_id(pack, fields.string("value")?)?),
        t if t == symbol_tag("card") => Immediate::Card(symbol("card")?),
        t if t == symbol_tag("zone") => Immediate::Zone(symbol("zone")?),
        t if t == symbol_tag("stat") => Immediate::Stat(symbol("stat")?),
        t if t == symbol_tag("trait") => Immediate::Trait(symbol("trait")?),
        t if t == symbol_tag("keyword") => Immediate::Keyword(symbol("keyword")?),
        t if t == symbol_tag("resource") => Immediate::Resource(symbol("resource")?),
        t if t == symbol_tag("event") => Immediate::Event(symbol("event")?),
        _ => return Err(VmError::Malformed("unknown dialect argument type")),
    })
}

/// Decode an unconditional resolution composed of one native instruction.
/// Hosts may use this shape for a synchronous hook outside an effect stack.
pub fn single_dialect_invocation(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    operation: u16,
) -> Result<Option<Vec<Immediate>>, VmError> {
    let Some(root) = program
        .root()
        .filter(|root| root.tag.to_native() == symbol_tag("resolve"))
    else {
        return Ok(None);
    };
    let fields = Fields::new(program, program.operands_in(&root.fields)?);
    let [instruction] = fields.list("body")? else {
        return Ok(None);
    };
    let ArchivedCellValue::Instruction(index) = &instruction.value else {
        return Err(VmError::Malformed("body entry is not an instruction"));
    };
    let index = index.to_native();
    if program.opcode(index)? != Opcode::DialectOp {
        return Ok(None);
    }
    let invocation = Fields::new(program, program.instruction_fields(index)?);
    if unsigned(invocation.value("op_id")?)? != u64::from(operation) {
        return Ok(None);
    }
    if !fields.list("targets")?.is_empty()
        || fields.optional_node("condition")?.is_some()
        || fields.optional_node("usage_limit")?.is_some()
    {
        return Err(VmError::Malformed(
            "native hook must have an unconditional body",
        ));
    }
    let arguments = invocation
        .list("imm_args")?
        .iter()
        .map(|arg| immediate(pack, program, cell_node(&arg.value)?))
        .collect::<Result<Vec<_>, _>>()?;
    validate_dialect_signature(pack, operation, &arguments)?;
    Ok(Some(arguments))
}

fn validate_dialect_signature(
    pack: &ArchivedGamePack,
    op: u16,
    arguments: &[Immediate],
) -> Result<(), VmError> {
    use tcg_pack::game_pack::SchemaArgKind;

    let definition = pack
        .schema
        .symbols
        .iter()
        .rev()
        .find(|symbol| {
            symbol.id.to_native() == u32::from(op)
                && pack
                    .strings
                    .get(symbol.kind.to_native() as usize)
                    .is_some_and(|kind| kind.as_str() == "dialect_op")
        })
        .ok_or(VmError::Malformed("unknown dialect operation"))?;

    let arg_kind = |argument| match argument {
        Immediate::Int(_) => SchemaArgKind::Int,
        Immediate::Bool(_) => SchemaArgKind::Bool,
        Immediate::Text(_) => SchemaArgKind::Text,
        Immediate::Card(_) => SchemaArgKind::Card,
        Immediate::Zone(_) => SchemaArgKind::Zone,
        Immediate::Stat(_) => SchemaArgKind::Stat,
        Immediate::Trait(_) => SchemaArgKind::Trait,
        Immediate::Keyword(_) => SchemaArgKind::Keyword,
        Immediate::Resource(_) => SchemaArgKind::Resource,
        Immediate::Event(_) => SchemaArgKind::Event,
    };
    if !arguments
        .iter()
        .copied()
        .map(|argument| arg_kind(argument) as u8)
        .eq(definition.arg_kinds.iter().copied())
    {
        return Err(VmError::Malformed(
            "dialect arguments do not match the registered signature",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
