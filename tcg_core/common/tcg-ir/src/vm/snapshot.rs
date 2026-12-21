//! Fixed-endian snapshots of VM frames and their pending decisions.

use std::collections::{BTreeMap, BTreeSet};

use tcg_core::{ENTITY_CAPACITY, EntityId, Incarnation, ZONE_CAPACITY};
use tcg_pack::game_pack::PackView;

use super::*;

const MAGIC: &[u8; 8] = b"TCGVMS\0\0";
const VERSION: u16 = 1;

#[derive(Debug)]
pub enum VmSnapshotError {
    Truncated,
    Invalid(&'static str),
    UnsupportedVersion(u16),
    PackMismatch,
    Program(VmError),
}

impl fmt::Display for VmSnapshotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => formatter.write_str("truncated VM snapshot"),
            Self::Invalid(reason) => write!(formatter, "invalid VM snapshot: {reason}"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported VM snapshot version {version}")
            }
            Self::PackMismatch => {
                formatter.write_str("VM snapshot requires a different frozen pack")
            }
            Self::Program(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for VmSnapshotError {}

impl From<VmError> for VmSnapshotError {
    fn from(error: VmError) -> Self {
        Self::Program(error)
    }
}

impl From<ProgramError> for VmSnapshotError {
    fn from(error: ProgramError) -> Self {
        Self::Program(error.into())
    }
}

type Result<T> = std::result::Result<T, VmSnapshotError>;

impl<'p> Vm<'p> {
    /// Encode this resolution against the verified pack view it borrows.
    pub fn snapshot(&self, view: &PackView<'p>) -> Result<Vec<u8>> {
        if !std::ptr::eq(self.pack, view.body) {
            return Err(VmSnapshotError::PackMismatch);
        }

        let mut out = Writer(Vec::new());
        out.0.extend_from_slice(MAGIC);
        out.u16(VERSION);
        out.u16(view.header.format_version);
        out.u16(view.header.ir_abi_version);
        out.u16(view.header.dialect_abi_version);
        out.0.extend_from_slice(&view.header.content_sha256);
        out.u32(self.card.0);
        out.origin(self.origin);
        out.u64(self.ticket);
        out.bool(self.faulted);
        out.option(self.result.as_ref(), Writer::value)?;
        out.sequence(&self.frames, |out, frame| out.frame(self.pack, frame))?;
        out.option(self.pending.as_ref(), Writer::pending)?;
        Ok(out.0)
    }

    /// Restore a resolution without replaying its instructions or polling the host.
    pub fn restore(view: &PackView<'p>, bytes: &[u8]) -> Result<Self> {
        let mut input = Reader(bytes);
        if &input.take::<8>()? != MAGIC {
            return Err(invalid("unrecognized magic"));
        }
        let version = input.u16()?;
        if version != VERSION {
            return Err(VmSnapshotError::UnsupportedVersion(version));
        }
        let format = input.u16()?;
        let ir = input.u16()?;
        let dialect = input.u16()?;
        let digest = input.take::<32>()?;
        if format != view.header.format_version
            || ir != view.header.ir_abi_version
            || dialect != view.header.dialect_abi_version
            || digest != view.header.content_sha256
        {
            return Err(VmSnapshotError::PackMismatch);
        }

        let pack = view.body;
        let card = CardDefId(input.u32()?);
        let card_slots = card_slots(pack, card)?;
        let origin = input.origin()?;
        let ticket = input.u64()?;
        let faulted = input.bool()?;
        let result = input.option(|input| input.value(pack))?;
        let frames = input.sequence(13, FRAME_LIMIT, |input| {
            input.frame(pack, card, &card_slots, origin)
        })?;
        validate_frames(pack, &frames)?;
        if let Some(entry) = frames.first()
            && matches!(entry.program.slot().kind, ArchivedSlotKind::Play)
            && pack.cards[card.0 as usize]
                .play_slot
                .as_ref()
                .map(|slot| slot.to_native())
                != Some(entry.slot)
        {
            return Err(invalid(
                "mode frame does not use the card's linked play slot",
            ));
        }

        let pending = input.option(|input| {
            if faulted || ticket == 0 {
                return Err(invalid(
                    "pending ballot has an invalid ticket or fault status",
                ));
            }
            let frame = frames
                .last()
                .ok_or_else(|| invalid("pending ballot has no frame"))?;
            input.pending(pack, frame, origin, ticket)
        })?;
        if !input.0.is_empty() {
            return Err(invalid("trailing bytes"));
        }
        if result.is_some() && !frames.is_empty() {
            return Err(invalid(
                "a running frame cannot also have a completed result",
            ));
        }

        Ok(Self {
            pack,
            card,
            card_slots,
            origin,
            frames,
            pending,
            result,
            ticket,
            faulted,
        })
    }
}

fn invalid(reason: &'static str) -> VmSnapshotError {
    VmSnapshotError::Invalid(reason)
}

fn card_slots(pack: &ArchivedGamePack, card: CardDefId) -> Result<std::ops::Range<u32>> {
    let card = pack
        .cards
        .get(card.0 as usize)
        .ok_or_else(|| invalid("card ID outside the frozen pack"))?;
    let start = card.slots.start.to_native();
    let end = start
        .checked_add(card.slots.len.to_native())
        .filter(|end| *end as usize <= pack.bytecode.slots.len())
        .ok_or_else(|| invalid("card slot span outside the frozen pack"))?;
    if start == end {
        return Err(invalid("card has no slots"));
    }
    Ok(start..end)
}

fn local_cells<'p>(
    pack: &'p ArchivedGamePack,
    program: RuleProgram<'p>,
) -> Result<&'p [ArchivedOperandCell]> {
    let start = program.slot().operands.start.to_native() as usize;
    let len = program.slot().operands.len.to_native() as usize;
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid("operand span overflow"))?;
    pack.expressions
        .operands
        .as_slice()
        .get(start..end)
        .ok_or_else(|| invalid("operand span outside the frozen pack"))
}

fn body_span(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    body: &[ArchivedOperandCell],
) -> Result<(usize, usize)> {
    let cells = local_cells(pack, program)?;
    if body.len() <= cells.len() {
        for start in 0..=cells.len() - body.len() {
            let end = start + body.len();
            if std::ptr::eq(&cells[start..end], body) {
                return Ok((start, body.len()));
            }
        }
    }
    Err(invalid(
        "body does not borrow its slot's local operand pool",
    ))
}

fn previous<'p>(frame: &Frame<'p>, block: &Block<'p>) -> Result<(Opcode, Fields<'p>)> {
    let previous = block
        .pc
        .checked_sub(1)
        .and_then(|index| block.body.get(index))
        .ok_or_else(|| invalid("missing suspended instruction"))?;
    let ArchivedCellValue::Instruction(index) = &previous.value else {
        return Err(invalid("invalid suspended instruction"));
    };
    let program = frame.program;
    let index = index.to_native();
    Ok((
        program.opcode(index)?,
        Fields::new(program, program.instruction_fields(index)?),
    ))
}

fn validate_frames(pack: &ArchivedGamePack, frames: &[Frame<'_>]) -> Result<()> {
    let mut slots = BTreeSet::new();
    for (index, frame) in frames.iter().enumerate() {
        if !slots.insert(frame.slot) {
            return Err(invalid("recursive active frames"));
        }
        if index == 0 {
            if frame.return_bind.is_some() {
                return Err(invalid("entry frame has a caller binding"));
            }
        } else {
            let caller = &frames[index - 1];
            let (opcode, args) = previous(
                caller,
                caller
                    .blocks
                    .last()
                    .ok_or_else(|| invalid("missing caller block"))?,
            )?;
            let name = string_id(pack, args.string("name")?)?;
            if opcode != Opcode::CallSubroutine
                || !frame.subroutine
                || frame
                    .program
                    .slot()
                    .binding
                    .as_ref()
                    .map(|value| value.to_native())
                    != Some(name)
                || frame.return_bind != args.optional_string("bind")?
            {
                return Err(invalid("callee does not match the caller instruction"));
            }
        }
    }
    Ok(())
}

fn validate_child(frame: &Frame<'_>, parent: &Block<'_>, child: &Block<'_>) -> Result<()> {
    let (opcode, args) = previous(frame, parent)?;
    let same_body = |body| std::ptr::eq(child.body, body);
    let valid = match (opcode, &child.iteration) {
        (Opcode::Branch, None) => same_body(args.list("then")?) || same_body(args.list("else")?),
        (Opcode::ForEach, Some(loop_state)) => {
            same_body(args.list("body")?)
                && args.string("bind")? == loop_state.bind
                && loop_state.baseline.registers == parent.scope.registers
                && loop_state.baseline.targets == parent.scope.targets
                && matches!(
                    child.scope.registers.get(&loop_state.bind),
                    Some(VmValue::Entity(_))
                )
        }
        (Opcode::ChooseMode, None) => {
            let mut found = false;
            for mode in args.list("modes")? {
                let fields = Fields::node(frame.program, cell_node(&mode.value)?)?;
                if same_body(fields.list("body")?) {
                    found = true;
                    break;
                }
            }
            found
        }
        _ => false,
    };
    if !valid {
        return Err(invalid(
            "child block does not match the enclosing instruction",
        ));
    }
    Ok(())
}

struct Writer(Vec<u8>);
struct Reader<'a>(&'a [u8]);

macro_rules! integers {
    ($($method:ident: $type:ty),+ $(,)?) => {
        impl Writer {
            $(fn $method(&mut self, value: $type) {
                self.0.extend_from_slice(&value.to_le_bytes());
            })+
        }
        impl Reader<'_> {
            $(fn $method(&mut self) -> Result<$type> {
                Ok(<$type>::from_le_bytes(self.take()?))
            })+
        }
    };
}

integers!(u8: u8, u16: u16, u32: u32, u64: u64, i32: i32);

impl Writer {
    fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    fn length(&mut self, length: usize) -> Result<()> {
        self.u32(u32::try_from(length).map_err(|_| invalid("length exceeds snapshot format"))?);
        Ok(())
    }

    fn option<T>(
        &mut self,
        value: Option<T>,
        write: impl FnOnce(&mut Self, T) -> Result<()>,
    ) -> Result<()> {
        self.bool(value.is_some());
        if let Some(value) = value {
            write(self, value)?;
        }
        Ok(())
    }

    fn sequence<T>(
        &mut self,
        values: &[T],
        mut write: impl FnMut(&mut Self, &T) -> Result<()>,
    ) -> Result<()> {
        self.length(values.len())?;
        for value in values {
            write(self, value)?;
        }
        Ok(())
    }

    fn entity(&mut self, entity: EntityRef) {
        self.u16(entity.entity.0);
        self.u32(entity.incarnation.0);
    }

    fn entities(&mut self, entities: &[EntityRef]) -> Result<()> {
        self.sequence(entities, |out, entity| {
            out.entity(*entity);
            Ok(())
        })
    }

    fn seat(&mut self, seat: SeatId) {
        self.u8(seat.index());
    }

    fn origin(&mut self, origin: Origin) {
        self.seat(origin.actor);
        self.entity(origin.source);
        self.bool(origin.chain_item.is_some());
        if let Some(id) = origin.chain_item {
            self.u32(id);
        }
    }

    fn value(&mut self, value: &VmValue) -> Result<()> {
        match value {
            VmValue::Int(value) => {
                self.u8(0);
                self.i32(*value);
            }
            VmValue::Bool(value) => {
                self.u8(1);
                self.bool(*value);
            }
            VmValue::Entity(value) => {
                self.u8(2);
                self.entity(*value);
            }
            VmValue::EntitySet(values) => {
                self.u8(3);
                self.entities(values)?;
            }
            VmValue::Player(value) => {
                self.u8(4);
                self.seat(*value);
            }
            VmValue::Zone(value) => {
                self.u8(5);
                self.u8(value.0);
            }
            VmValue::IntentOutcome(value) => {
                self.u8(6);
                self.outcome(*value)?;
            }
            VmValue::Mode(value) => {
                self.u8(7);
                self.u32(*value);
            }
            VmValue::Allocation(values) => {
                self.u8(8);
                self.sequence(values, |out, (entity, count)| {
                    out.entity(*entity);
                    out.i32(*count);
                    Ok(())
                })?;
            }
            VmValue::ChainItem(value) => {
                self.u8(9);
                self.u32(*value);
            }
        }
        Ok(())
    }

    fn outcome(&mut self, value: VmOutcome) -> Result<()> {
        self.u8(match value.status {
            OutcomeStatus::Applied => 0,
            OutcomeStatus::Replaced => 1,
            OutcomeStatus::Fizzled => 2,
        });
        self.i32(value.actual_count);
        self.i32(value.excess);
        self.option(value.destination, |out, zone| {
            out.u8(zone.0);
            Ok(())
        })?;
        self.option(value.lki, |out, lki| {
            out.seat(lki.owner);
            out.seat(lki.controller);
            out.u8(lki.zone.0);
            for stat in lki.stats {
                out.i32(stat);
            }
            Ok(())
        })
    }

    fn bindings(&mut self, values: &Bindings) -> Result<()> {
        self.length(values.len())?;
        for (&name, value) in values {
            self.u32(name);
            self.value(value)?;
        }
        Ok(())
    }

    fn scope(&mut self, scope: &Scope) -> Result<()> {
        self.bindings(&scope.registers)?;
        self.length(scope.targets.len())?;
        for (&name, values) in &scope.targets {
            self.u32(name);
            self.entities(values)?;
        }
        Ok(())
    }

    fn frame(&mut self, pack: &ArchivedGamePack, frame: &Frame<'_>) -> Result<()> {
        self.u32(frame.slot);
        self.option(frame.return_bind, |out, bind| {
            out.u32(bind);
            Ok(())
        })?;
        self.bindings(&frame.inputs)?;
        self.sequence(&frame.blocks, |out, block| {
            let (start, len) = body_span(pack, frame.program, block.body)?;
            out.length(start)?;
            out.length(len)?;
            out.length(block.pc)?;
            out.scope(&block.scope)?;
            out.option(block.iteration.as_ref(), |out, iteration| {
                out.u32(iteration.bind);
                out.entities(iteration.remaining.as_slice())?;
                out.scope(&iteration.baseline)
            })
        })
    }
}

impl Writer {
    fn request(&mut self, request: &ChoiceRequest) -> Result<()> {
        self.seat(request.player);
        match &request.kind {
            ChoiceKind::Entity {
                candidates,
                visibility,
            } => {
                self.u8(4);
                self.entities(candidates)?;
                self.bool(*visibility == SelectionVisibility::PrivateSearch);
            }
            ChoiceKind::Entities {
                candidates,
                min,
                max,
                visibility,
            }
            | ChoiceKind::Ordered {
                candidates,
                min,
                max,
                visibility,
            } => {
                self.u8(if matches!(request.kind, ChoiceKind::Ordered { .. }) {
                    3
                } else {
                    0
                });
                self.entities(candidates)?;
                self.u16(*min);
                self.u16(*max);
                self.bool(*visibility == SelectionVisibility::PrivateSearch);
            }
            ChoiceKind::Modes { candidates } => {
                self.u8(1);
                self.sequence(candidates, |out, id| {
                    out.u32(*id);
                    Ok(())
                })?;
            }
            ChoiceKind::Allocation {
                candidates,
                budget,
                min_each,
                max_each,
                allow_unused,
            } => {
                self.u8(2);
                self.entities(candidates)?;
                self.i32(*budget);
                self.i32(*min_each);
                self.i32(*max_each);
                self.bool(*allow_unused);
            }
        }
        Ok(())
    }

    fn pending(&mut self, pending: &Pending<'_>) -> Result<()> {
        self.request(&pending.ballot.request)?;
        match &pending.action {
            Resume::Intent { payload, .. } => {
                self.u8(0);
                self.0.extend_from_slice(&payload.0);
            }
            Resume::Select { .. } => self.u8(1),
            Resume::Allocation { .. } => self.u8(2),
            Resume::Mode { choices } => {
                self.u8(3);
                self.sequence(choices, |out, plan| {
                    out.u32(plan.request.mode);
                    Ok(())
                })?;
            }
            Resume::HostMode { plan, payload } => {
                self.u8(4);
                self.u32(plan.request.mode);
                self.seat(plan.request.player);
                self.0.extend_from_slice(&payload.0);
            }
            Resume::Play {
                request, payload, ..
            } => {
                self.u8(5);
                self.seat(request.player);
                self.0.extend_from_slice(&payload.0);
            }
            Resume::Dialect { payload, .. } => {
                self.u8(6);
                self.0.extend_from_slice(&payload.0);
            }
        }
        Ok(())
    }
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (head, tail) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(VmSnapshotError::Truncated)?;
        self.0 = tail;
        Ok(*head)
    }

    fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid boolean")),
        }
    }

    fn count(&mut self, minimum_width: usize, maximum: usize) -> Result<usize> {
        let count = self.u32()? as usize;
        if count > maximum {
            return Err(invalid("sequence exceeds its capacity"));
        }
        if count > self.0.len() / minimum_width {
            return Err(VmSnapshotError::Truncated);
        }
        Ok(count)
    }

    fn option<T>(&mut self, read: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
        self.bool()?.then(|| read(self)).transpose()
    }

    fn sequence<T>(
        &mut self,
        minimum_width: usize,
        maximum: usize,
        mut read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let count = self.count(minimum_width, maximum)?;
        (0..count).map(|_| read(self)).collect()
    }

    fn entity(&mut self) -> Result<EntityRef> {
        let entity = self.u16()?;
        if usize::from(entity) >= ENTITY_CAPACITY {
            return Err(invalid("entity ID outside world capacity"));
        }
        Ok(EntityRef {
            entity: EntityId(entity),
            incarnation: Incarnation(self.u32()?),
        })
    }

    fn entities(&mut self) -> Result<Vec<EntityRef>> {
        self.sequence(6, ENTITY_CAPACITY, Self::entity)
    }

    fn seat(&mut self) -> Result<SeatId> {
        SeatId::new(self.u8()?).ok_or_else(|| invalid("seat ID outside world capacity"))
    }

    fn zone(&mut self) -> Result<ZoneId> {
        let zone = self.u8()?;
        if usize::from(zone) >= ZONE_CAPACITY {
            return Err(invalid("zone ID outside world capacity"));
        }
        Ok(ZoneId(zone))
    }

    fn origin(&mut self) -> Result<Origin> {
        Ok(Origin {
            actor: self.seat()?,
            source: self.entity()?,
            chain_item: self.option(Self::u32)?,
        })
    }

    fn value(&mut self, pack: &ArchivedGamePack) -> Result<VmValue> {
        Ok(match self.u8()? {
            0 => VmValue::Int(self.i32()?),
            1 => VmValue::Bool(self.bool()?),
            2 => VmValue::Entity(self.entity()?),
            3 => VmValue::EntitySet(self.entities()?),
            4 => VmValue::Player(self.seat()?),
            5 => VmValue::Zone(self.zone()?),
            6 => VmValue::IntentOutcome(self.outcome()?),
            7 => VmValue::Mode(string_id(pack, self.u32()?)?),
            8 => VmValue::Allocation(self.sequence(10, ENTITY_CAPACITY, |input| {
                Ok((input.entity()?, input.i32()?))
            })?),
            9 => VmValue::ChainItem(self.u32()?),
            _ => return Err(invalid("unknown register value type")),
        })
    }

    fn outcome(&mut self) -> Result<VmOutcome> {
        let status = match self.u8()? {
            0 => OutcomeStatus::Applied,
            1 => OutcomeStatus::Replaced,
            2 => OutcomeStatus::Fizzled,
            _ => return Err(invalid("unknown intent outcome status")),
        };
        Ok(VmOutcome {
            status,
            actual_count: self.i32()?,
            excess: self.i32()?,
            destination: self.option(Self::zone)?,
            lki: self.option(|input| {
                let owner = input.seat()?;
                let controller = input.seat()?;
                let zone = input.zone()?;
                let mut stats = [0; STAT_CAPACITY];
                for stat in &mut stats {
                    *stat = input.i32()?;
                }
                Ok(OutcomeLki {
                    owner,
                    controller,
                    zone,
                    stats,
                })
            })?,
        })
    }

    fn map<T>(
        &mut self,
        pack: &ArchivedGamePack,
        minimum_width: usize,
        mut read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<BTreeMap<u32, T>> {
        let count = self.count(minimum_width, pack.strings.len())?;
        let mut values = BTreeMap::new();
        let mut prior = None;
        for _ in 0..count {
            let name = string_id(pack, self.u32()?)?;
            if prior.is_some_and(|previous| previous >= name) {
                return Err(invalid("noncanonical or duplicate binding"));
            }
            prior = Some(name);
            values.insert(name, read(self)?);
        }
        Ok(values)
    }

    fn scope(&mut self, pack: &ArchivedGamePack) -> Result<Scope> {
        Ok(Scope {
            registers: self.map(pack, 5, |input| input.value(pack))?,
            targets: self.map(pack, 8, Self::entities)?,
        })
    }

    fn frame<'p>(
        &mut self,
        pack: &'p ArchivedGamePack,
        card: CardDefId,
        card_slots: &std::ops::Range<u32>,
        origin: Origin,
    ) -> Result<Frame<'p>> {
        let slot = self.u32()?;
        if !card_slots.contains(&slot) {
            return Err(invalid("frame slot is outside the card"));
        }
        let return_bind = self
            .option(Self::u32)?
            .map(|bind| string_id(pack, bind))
            .transpose()?;
        let inputs = self.map(pack, 5, |input| input.value(pack))?;
        let program = RuleProgram::new(pack, slot)?;
        let cells = local_cells(pack, program)?;
        let blocks = self.sequence(21, BLOCK_LIMIT, |input| input.block(pack, program, cells))?;
        let first = blocks
            .first()
            .ok_or_else(|| invalid("frame has no block"))?;
        if first.iteration.is_some() {
            return Err(invalid("root block carries iteration state"));
        }

        let targets = first.scope.targets.clone();
        let mut frame = if matches!(program.slot().kind, ArchivedSlotKind::Play) {
            if return_bind.is_some() {
                return Err(invalid("play mode frame has a caller binding"));
            }
            Frame::open_play_mode(
                pack,
                slot,
                |_, body| std::ptr::eq(body, first.body),
                targets,
            )?
        } else {
            let arguments = frame_arguments(pack, program, &inputs)?;
            Frame::open(pack, slot, targets, arguments, return_bind)?
        };
        if let Some(declared) = super::declared_entry(pack, card, program, "declared_zone")?
            .and_then(|play| play.declared_zone)
        {
            let Some(VmValue::Zone(zone)) = inputs.get(&declared.bind.index) else {
                return Err(invalid("frame is missing its declared zone"));
            };
            frame
                .inputs
                .insert(declared.bind.index, VmValue::Zone(*zone));
        }
        if let Some(declared) = super::declared_entry(pack, card, program, "zone_first")?
            .and_then(|play| play.zone_first)
        {
            let Some(VmValue::Zone(zone)) = inputs.get(&declared.bind.index) else {
                return Err(invalid("frame is missing its preselected zone"));
            };
            frame
                .inputs
                .insert(declared.bind.index, VmValue::Zone(*zone));
        }
        if let Some(declared) = super::declared_entry(pack, card, program, "chain_target")?
            .and_then(|play| play.chain_target)
        {
            let Some(VmValue::ChainItem(item)) = inputs.get(&declared.bind.index) else {
                return Err(invalid("frame is missing its declared chain target"));
            };
            if origin.chain_item.is_none_or(|resolving| *item >= resolving) {
                return Err(invalid(
                    "frame chain target does not precede its resolving item",
                ));
            }
            let Some(valid @ VmValue::Bool(_)) = inputs.get(&declared.valid.index) else {
                return Err(invalid("frame is missing its chain target status"));
            };
            frame
                .inputs
                .insert(declared.bind.index, VmValue::ChainItem(*item));
            frame.inputs.insert(declared.valid.index, valid.clone());
            if let Some(bind) = declared.controlled_by_actor {
                let Some(controller @ VmValue::Bool(_)) = inputs.get(&bind.index) else {
                    return Err(invalid(
                        "frame is missing its chain target control relation",
                    ));
                };
                frame.inputs.insert(bind.index, controller.clone());
            }
            if let Some(read) = declared.read_printed_stat {
                let Some(stat @ VmValue::Int(_)) = inputs.get(&read.bind.index) else {
                    return Err(invalid("frame is missing its chain target printed stat"));
                };
                frame.inputs.insert(read.bind.index, stat.clone());
            }
        }
        if frame.inputs != inputs || !std::ptr::eq(frame.blocks[0].body, first.body) {
            return Err(invalid("frame inputs or root body do not match the slot"));
        }
        for pair in blocks.windows(2) {
            validate_child(&frame, &pair[0], &pair[1])?;
        }
        frame.blocks = blocks;
        Ok(frame)
    }

    fn block<'p>(
        &mut self,
        pack: &ArchivedGamePack,
        program: RuleProgram<'p>,
        cells: &'p [ArchivedOperandCell],
    ) -> Result<Block<'p>> {
        let start = self.u32()? as usize;
        let len = self.u32()? as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| invalid("body operand span overflow"))?;
        let body = cells
            .get(start..end)
            .ok_or_else(|| invalid("body outside local operand pool"))?;
        let pc = self.u32()? as usize;
        if pc > body.len() {
            return Err(invalid("program counter outside the body"));
        }
        for instruction in body {
            let ArchivedCellValue::Instruction(index) = &instruction.value else {
                return Err(invalid("body contains a noninstruction operand"));
            };
            program.instruction(index.to_native())?;
        }

        let scope = self.scope(pack)?;
        let iteration = self.option(|input| {
            let bind = string_id(pack, input.u32()?)?;
            let remaining = input.entities()?.into_iter();
            let baseline = input.scope(pack)?;
            Ok(Iteration {
                remaining,
                bind,
                baseline,
            })
        })?;
        Ok(Block {
            body,
            pc,
            scope,
            iteration,
        })
    }

    fn request(&mut self) -> Result<ChoiceRequest> {
        let player = self.seat()?;
        let tag = self.u8()?;
        let kind = match tag {
            0 | 3 => {
                let candidates = self.entities()?;
                let min = self.u16()?;
                let max = self.u16()?;
                if min > max || usize::from(min) > candidates.len() || !unique(&candidates) {
                    return Err(invalid("invalid entity selection range or candidates"));
                }
                let visibility = if self.bool()? {
                    SelectionVisibility::PrivateSearch
                } else {
                    SelectionVisibility::Public
                };
                if tag == 0 {
                    ChoiceKind::Entities {
                        candidates,
                        min,
                        max,
                        visibility,
                    }
                } else {
                    ChoiceKind::Ordered {
                        candidates,
                        min,
                        max,
                        visibility,
                    }
                }
            }
            1 => {
                let candidates = self.sequence(4, usize::MAX, Self::u32)?;
                if candidates.is_empty() || !unique(&candidates) {
                    return Err(invalid("invalid mode selection candidates"));
                }
                ChoiceKind::Modes { candidates }
            }
            2 => {
                let candidates = self.entities()?;
                let budget = self.i32()?;
                let min_each = self.i32()?;
                let max_each = self.i32()?;
                let allow_unused = self.bool()?;
                let count = candidates.len() as i64;
                if !unique(&candidates)
                    || budget < 0
                    || min_each < 0
                    || max_each < min_each
                    || i64::from(min_each) * count > i64::from(budget)
                    || (!allow_unused && i64::from(max_each) * count < i64::from(budget))
                {
                    return Err(invalid("invalid allocation bounds or candidates"));
                }
                ChoiceKind::Allocation {
                    candidates,
                    budget,
                    min_each,
                    max_each,
                    allow_unused,
                }
            }
            4 => {
                let candidates = self.entities()?;
                if candidates.is_empty() || !unique(&candidates) {
                    return Err(invalid("invalid entity option candidates"));
                }
                let visibility = if self.bool()? {
                    SelectionVisibility::PrivateSearch
                } else {
                    SelectionVisibility::Public
                };
                ChoiceKind::Entity {
                    candidates,
                    visibility,
                }
            }
            _ => return Err(invalid("unknown ballot kind")),
        };
        Ok(ChoiceRequest { player, kind })
    }
}

fn frame_arguments(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    inputs: &Bindings,
) -> Result<Vec<VmValue>> {
    if !matches!(program.slot().kind, ArchivedSlotKind::Subroutine) {
        if let Some(capture) = super::trigger_capture_input(pack, program)? {
            return capture
                .names()
                .map(|name| {
                    inputs
                        .get(&name)
                        .cloned()
                        .ok_or_else(|| invalid("frame is missing its captured event input"))
                })
                .collect();
        }
        return Ok(Vec::new());
    }
    let root = program
        .root()
        .ok_or_else(|| invalid("subroutine has no root"))?;
    let declaration = Fields::new(program, program.operands_in(&root.fields)?);
    declaration
        .list("parameters")?
        .iter()
        .map(|param| {
            let fields = Fields::node(program, cell_node(&param.value)?)?;
            inputs
                .get(&fields.string("name")?)
                .cloned()
                .ok_or_else(|| invalid("subroutine input is missing"))
        })
        .collect()
}

fn unique<T: Ord>(values: &[T]) -> bool {
    values.iter().collect::<BTreeSet<_>>().len() == values.len()
}

impl Reader<'_> {
    fn pending<'p>(
        &mut self,
        pack: &'p ArchivedGamePack,
        frame: &Frame<'p>,
        origin: Origin,
        ticket: u64,
    ) -> Result<Pending<'p>> {
        let request = self.request()?;
        let block = frame
            .blocks
            .last()
            .ok_or_else(|| invalid("pending ballot has no block"))?;
        let (opcode, args) = previous(frame, block)?;
        let program = frame.program;
        let declaration = |index| -> Result<DeclarationRef> {
            program.node(index)?;
            Ok(DeclarationRef {
                slot: frame.slot,
                node: index,
            })
        };
        let binder = || -> Result<Option<u32>> {
            Ok(args
                .optional_string("bind")?
                .map(|index| string_id(pack, index))
                .transpose()?)
        };

        let action = match (self.u8()?, opcode) {
            (0, Opcode::EmitIntent) => Resume::Intent {
                bind: binder()?,
                payload: ResumePayload(self.take()?),
            },
            (1, Opcode::SelectCards) => {
                let (min, max, visibility, ordered) = match &request.kind {
                    ChoiceKind::Entities {
                        min,
                        max,
                        visibility,
                        ..
                    } => (*min, *max, *visibility, false),
                    ChoiceKind::Ordered {
                        min,
                        max,
                        visibility,
                        ..
                    } => (*min, *max, *visibility, true),
                    _ => {
                        return Err(invalid(
                            "entity selection is waiting on a different ballot kind",
                        ));
                    }
                };
                let expected = match unsigned(args.value("visibility")?)? {
                    tag if tag == u64::from(symbol_tag("public")) => SelectionVisibility::Public,
                    tag if tag == u64::from(symbol_tag("private_search")) => {
                        SelectionVisibility::PrivateSearch
                    }
                    _ => return Err(invalid("unrecognized selection visibility")),
                };
                let expected_order = args
                    .optional("ordered")
                    .map(|_| args.bool("ordered"))
                    .transpose()?
                    .unwrap_or(false);
                if choice_range(args)? != (min, max)
                    || visibility != expected
                    || ordered != expected_order
                {
                    return Err(invalid(
                        "entity ballot differs from the archived instruction",
                    ));
                }
                let filter = args.node_id("filter")?;
                program.node(filter)?;
                let group = args.optional_node("group_constraint")?;
                if let Some(group) = group {
                    program.node(group)?;
                }
                Resume::Select {
                    bind: string_id(pack, args.string("bind")?)?,
                    filter,
                    group,
                }
            }
            (2, Opcode::AllocateBudget) => {
                if !matches!(&request.kind, ChoiceKind::Allocation { allow_unused, .. }
                    if *allow_unused == args.bool("allow_unused")?)
                {
                    return Err(invalid(
                        "allocation ballot differs from the archived instruction",
                    ));
                }
                Resume::Allocation {
                    bind: string_id(pack, args.string("bind")?)?,
                }
            }
            (3, Opcode::ChooseMode) => {
                let ChoiceKind::Modes { candidates } = &request.kind else {
                    return Err(invalid(
                        "mode selection is waiting on a different ballot kind",
                    ));
                };
                let count = self.count(4, candidates.len())?;
                if count != candidates.len() {
                    return Err(invalid("saved modes differ from the ballot"));
                }
                let mut choices = Vec::with_capacity(count);
                let mut declarations = args.list("modes")?.iter();
                for &candidate in candidates {
                    if self.u32()? != candidate {
                        return Err(invalid("saved modes differ from the ballot"));
                    }
                    choices.push(restore_mode(
                        pack,
                        frame,
                        origin,
                        binder()?,
                        request.player,
                        candidate,
                        &mut declarations,
                    )?);
                }
                Resume::Mode { choices }
            }
            (4, Opcode::ChooseMode) => {
                let mode = self.u32()?;
                let player = self.seat()?;
                let plan = restore_mode(
                    pack,
                    frame,
                    origin,
                    binder()?,
                    player,
                    mode,
                    &mut args.list("modes")?.iter(),
                )?;
                if plan.request.additional_cost.is_none() && plan.request.targets.is_empty() {
                    return Err(invalid(
                        "mode with no cost or targets cannot be waiting on its host",
                    ));
                }
                Resume::HostMode {
                    plan,
                    payload: ResumePayload(self.take()?),
                }
            }
            (5, Opcode::OfferPlay) => Resume::Play {
                request: OfferPlayRequest {
                    origin,
                    player: self.seat()?,
                    grant: declaration(args.node_id("grant")?)?,
                    optional: args.bool("optional")?,
                },
                bind: binder()?,
                payload: ResumePayload(self.take()?),
            },
            (6, Opcode::DialectOp) => {
                let op = u16::try_from(unsigned(args.value("op_id")?)?)
                    .map_err(|_| invalid("unrecognized dialect operation ID"))?;
                let arguments = args
                    .list("imm_args")?
                    .iter()
                    .map(|value| immediate(pack, program, cell_node(&value.value)?))
                    .collect::<std::result::Result<Vec<_>, VmError>>()?;
                validate_dialect_signature(pack, op, &arguments)?;
                Resume::Dialect {
                    op,
                    payload: ResumePayload(self.take()?),
                }
            }
            _ => return Err(invalid("continuation does not match the suspended opcode")),
        };

        let expected_binding = match &action {
            Resume::Intent { bind, .. } | Resume::Play { bind, .. } => {
                bind.map(|id| (id, symbol_tag("intent_outcome")))
            }
            Resume::Select { bind, .. } => Some((*bind, symbol_tag("entity_set"))),
            Resume::Allocation { bind } => Some((*bind, symbol_tag("allocation"))),
            Resume::Mode { choices } => choices[0].bind.map(|id| (id, symbol_tag("mode"))),
            Resume::HostMode { plan, .. } => plan.bind.map(|id| (id, symbol_tag("mode"))),
            Resume::Dialect { .. } => None,
        };
        if let Some((binding, expected)) = expected_binding
            && block
                .scope
                .registers
                .get(&binding)
                .is_some_and(|value| value.kind() != expected)
        {
            return Err(invalid(
                "continuation binding conflicts with a register type",
            ));
        }
        Ok(Pending {
            ballot: Ballot { ticket, request },
            action,
        })
    }
}

fn restore_mode<'p>(
    pack: &'p ArchivedGamePack,
    frame: &Frame<'p>,
    origin: Origin,
    bind: Option<u32>,
    player: SeatId,
    id: u32,
    declarations: &mut std::slice::Iter<'p, ArchivedOperandCell>,
) -> Result<ModePlan<'p>> {
    let program = frame.program;
    string_id(pack, id)?;
    for declaration in declarations {
        let fields = Fields::node(program, cell_node(&declaration.value)?)?;
        if fields.string("id")? != id {
            continue;
        }
        let declaration = |node| -> Result<DeclarationRef> {
            program.node(node)?;
            Ok(DeclarationRef {
                slot: frame.slot,
                node,
            })
        };
        let targets = fields
            .list("targets")?
            .iter()
            .map(|field| declaration(cell_node(&field.value)?))
            .collect::<Result<Vec<_>>>()?;
        let condition = fields.optional_node("condition")?;
        if let Some(condition) = condition {
            program.node(condition)?;
        }
        return Ok(ModePlan {
            request: ModeRequest {
                origin,
                player,
                mode: id,
                targets,
                additional_cost: fields
                    .optional_node("additional_cost")?
                    .map(declaration)
                    .transpose()?,
            },
            body: fields.list("body")?,
            bind,
            condition,
        });
    }
    Err(invalid("mode is missing or out of declaration order"))
}

#[cfg(test)]
mod tests {
    use tcg_pack::game_pack::{
        CellValue, GamePack, PackBytes, PackIdentity, SchemaSymbol, SlotKind, encode_pack,
        read_pack,
    };

    use crate::vm::tests::{Body, packed};

    use super::*;

    const OP: u16 = 42;
    const STRINGS: &[&str] = &[
        "fixture",
        "dialect_op",
        "custom",
        "members",
        "current",
        "body",
        "object",
    ];

    fn dialect(body: &mut Body) -> CellValue {
        let arguments = body.list([]);
        body.instruction(
            Opcode::DialectOp,
            &[
                ("op_id", CellValue::Unsigned(u64::from(OP))),
                ("imm_args", arguments),
            ],
        )
    }

    fn symbols() -> Vec<SchemaSymbol> {
        vec![SchemaSymbol {
            kind: 1,
            name: 2,
            id: u32::from(OP),
            arg_kinds: Vec::new(),
        }]
    }

    fn subroutine(
        body: &mut Body,
        parameters: CellValue,
        return_type: CellValue,
        instructions: &[CellValue],
    ) -> u32 {
        let instructions = body.list(instructions.iter().copied());
        let CellValue::Node(root) = body.node(
            "subroutine",
            &[
                ("parameters", parameters),
                ("return_type", return_type),
                ("body", instructions),
            ],
        ) else {
            unreachable!()
        };
        root
    }

    fn single() -> PackBytes {
        let mut body = Body::default();
        let operation = dialect(&mut body);
        let number = body.constant(19);
        let value = body.node("int", &[("value", number)]);
        let end = body.instruction(Opcode::Return, &[("value", value)]);
        let params = body.list([]);
        let root = subroutine(
            &mut body,
            params,
            CellValue::Unsigned(u64::from(symbol_tag("int"))),
            &[operation, end],
        );
        packed(
            vec![(body, root, SlotKind::Subroutine, None)],
            STRINGS,
            symbols(),
        )
    }

    fn nested() -> PackBytes {
        let mut effect = Body::default();
        let items = effect.node("target", &[("bind", CellValue::String(3))]);
        let entity = effect.node("register", &[("name", CellValue::String(4))]);
        let argument = effect.node("entity", &[("value", entity)]);
        let args = effect.list([argument]);
        let call = effect.instruction(
            Opcode::CallSubroutine,
            &[
                ("name", CellValue::String(5)),
                ("args", args),
                ("bind", CellValue::Null),
            ],
        );
        let body = effect.list([call]);
        let each = effect.instruction(
            Opcode::ForEach,
            &[
                ("entities", items),
                ("bind", CellValue::String(4)),
                ("body", body),
            ],
        );
        let effect_root = effect.root([each]);

        let mut callee = Body::default();
        let operation = dialect(&mut callee);
        let parameter = callee.node(
            "parameters",
            &[
                ("name", CellValue::String(6)),
                (
                    "register_type",
                    CellValue::Unsigned(u64::from(symbol_tag("entity"))),
                ),
            ],
        );
        let params = callee.list([parameter]);
        let callee_root = subroutine(&mut callee, params, CellValue::Null, &[operation]);
        packed(
            vec![
                (effect, effect_root, SlotKind::Effect, None),
                (callee, callee_root, SlotKind::Subroutine, Some(5)),
            ],
            STRINGS,
            symbols(),
        )
    }

    #[derive(Clone, Default, PartialEq, Eq, Debug)]
    struct Host {
        starts: usize,
        resumes: usize,
    }

    impl ExprHost for Host {
        fn entities(&self) -> Vec<EntityRef> {
            vec![reference(1), reference(2)]
        }

        fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
            self.entities().contains(&entity).then_some(ZoneId(1))
        }
    }

    impl VmHost for Host {
        fn emit(
            &mut self,
            _origin: Origin,
            _intent: VmIntent,
        ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
            unreachable!("the fixture uses only a dialect operation and control flow");
        }

        fn start_dialect(
            &mut self,
            origin: Origin,
            op: u16,
            arguments: &[Immediate],
        ) -> std::result::Result<HostStep<()>, VmError> {
            assert_eq!(op, OP);
            assert!(arguments.is_empty());
            self.starts += 1;
            Ok(next(origin.actor, 1))
        }

        fn resume_dialect(
            &mut self,
            origin: Origin,
            op: u16,
            payload: ResumePayload,
            answer: &ChoiceAnswer,
        ) -> std::result::Result<HostStep<()>, VmError> {
            assert_eq!(op, OP);
            let stage = payload.0[0];
            assert_eq!(answer, &ChoiceAnswer::Mode(50 + u32::from(stage)));
            self.resumes += 1;
            Ok(if stage == 1 {
                next(origin.actor, 2)
            } else {
                HostStep::Complete(())
            })
        }
    }

    fn next(player: SeatId, stage: u8) -> HostStep<()> {
        HostStep::NeedChoice {
            request: ChoiceRequest {
                player,
                kind: ChoiceKind::Modes {
                    candidates: vec![50 + u32::from(stage)],
                },
            },
            payload: ResumePayload::from_prefix(&[stage]).unwrap(),
        }
    }

    fn reference(entity: u16) -> EntityRef {
        EntityRef {
            entity: EntityId(entity),
            incarnation: Incarnation(4),
        }
    }

    fn origin() -> Origin {
        Origin {
            actor: SeatId::default(),
            source: reference(1),
            chain_item: None,
        }
    }

    fn ballot(progress: Progress) -> Ballot {
        let Progress::NeedChoice(ballot) = progress else {
            panic!("expected a ballot, got {progress:?}")
        };
        ballot
    }

    #[test]
    fn multi_stage_restore_preserves_ballots_retry_and_terminal_value() {
        let source = single();
        let reopened = source.clone();
        let view = read_pack(&source).unwrap();
        let reopened = read_pack(&reopened).unwrap();
        let mut original = Vm::new(
            view.body,
            CardDefId(0),
            0,
            origin(),
            TargetBindings::new(),
            Vec::new(),
        )
        .unwrap();
        let mut original_host = Host::default();
        let first = ballot(original.advance(&mut original_host, 32).unwrap());
        let mut resumed_host = original_host.clone();
        let state = original.snapshot(&view).unwrap();
        assert!(matches!(
            original.snapshot(&reopened),
            Err(VmSnapshotError::PackMismatch)
        ));
        let mut resumed = Vm::restore(&reopened, &state).unwrap();
        assert_eq!(resumed.snapshot(&reopened).unwrap(), state);
        assert_eq!(
            ballot(resumed.advance(&mut resumed_host, 32).unwrap()),
            first
        );

        assert!(matches!(
            resumed.resume(
                &mut resumed_host,
                first.ticket,
                first.request.player,
                &ChoiceAnswer::Mode(52)
            ),
            Err(VmError::InvalidChoice)
        ));
        assert_eq!(resumed_host, original_host);
        assert_eq!(resumed.snapshot(&reopened).unwrap(), state);
        let second_expected = ballot(
            original
                .resume(
                    &mut original_host,
                    first.ticket,
                    first.request.player,
                    &ChoiceAnswer::Mode(51),
                )
                .unwrap(),
        );
        let second_actual = ballot(
            resumed
                .resume(
                    &mut resumed_host,
                    first.ticket,
                    first.request.player,
                    &ChoiceAnswer::Mode(51),
                )
                .unwrap(),
        );
        assert_eq!(second_expected, second_actual);
        let resumed_state = resumed.snapshot(&reopened).unwrap();
        assert_eq!(original.snapshot(&view).unwrap(), resumed_state);

        let mut resumed = Vm::restore(&view, &resumed_state).unwrap();
        original
            .resume(
                &mut original_host,
                second_expected.ticket,
                second_expected.request.player,
                &ChoiceAnswer::Mode(52),
            )
            .unwrap();
        resumed
            .resume(
                &mut resumed_host,
                second_actual.ticket,
                second_actual.request.player,
                &ChoiceAnswer::Mode(52),
            )
            .unwrap();
        let result = Progress::Complete(Some(VmValue::Int(19)));
        assert_eq!(original.advance(&mut original_host, 32).unwrap(), result);
        assert_eq!(resumed.advance(&mut resumed_host, 32).unwrap(), result);
        assert_eq!(resumed_host, original_host);
        assert_eq!((resumed_host.starts, resumed_host.resumes), (1, 2));
        let completed = resumed.snapshot(&view).unwrap();
        assert_eq!(
            Vm::restore(&view, &completed)
                .unwrap()
                .advance(&mut resumed_host, 0)
                .unwrap(),
            result
        );
    }

    #[test]
    fn restores_nonzero_subroutine_and_remaining_outer_loop() {
        let source = nested();
        let view = read_pack(&source).unwrap();
        let mut original = Vm::new(
            view.body,
            CardDefId(0),
            0,
            origin(),
            TargetBindings::from([(3, vec![reference(1), reference(2)])]),
            Vec::new(),
        )
        .unwrap();
        let mut host = Host::default();
        let first = ballot(original.advance(&mut host, 32).unwrap());
        assert_eq!(original.frames[0].blocks.len(), 2);
        assert_eq!(original.frames[1].slot, 1);
        let frame = original.snapshot(&view).unwrap();
        let mut restored = Vm::restore(&view, &frame).unwrap();
        assert_eq!(restored.snapshot(&view).unwrap(), frame);
        assert_eq!(
            restored.frames[1].inputs.get(&6),
            Some(&VmValue::Entity(reference(1)))
        );
        assert_eq!(
            restored.frames[0].blocks[1]
                .iteration
                .as_ref()
                .unwrap()
                .remaining
                .as_slice(),
            &[reference(2)]
        );

        let second = ballot(
            restored
                .resume(
                    &mut host,
                    first.ticket,
                    first.request.player,
                    &ChoiceAnswer::Mode(51),
                )
                .unwrap(),
        );
        restored
            .resume(
                &mut host,
                second.ticket,
                second.request.player,
                &ChoiceAnswer::Mode(52),
            )
            .unwrap();
        let third = ballot(restored.advance(&mut host, 32).unwrap());
        assert_eq!(
            restored.frames[1].inputs.get(&6),
            Some(&VmValue::Entity(reference(2)))
        );
        let fourth = ballot(
            restored
                .resume(
                    &mut host,
                    third.ticket,
                    third.request.player,
                    &ChoiceAnswer::Mode(51),
                )
                .unwrap(),
        );
        restored
            .resume(
                &mut host,
                fourth.ticket,
                fourth.request.player,
                &ChoiceAnswer::Mode(52),
            )
            .unwrap();
        assert_eq!(
            restored.advance(&mut host, 32).unwrap(),
            Progress::Complete(None)
        );
        assert_eq!((host.starts, host.resumes), (2, 4));
    }

    #[test]
    fn refuses_foreign_packs_bad_abis_truncation_and_bad_ranges() {
        let source = single();
        let view = read_pack(&source).unwrap();
        let mut vm = Vm::new(
            view.body,
            CardDefId(0),
            0,
            origin(),
            TargetBindings::new(),
            Vec::new(),
        )
        .unwrap();
        vm.advance(&mut Host::default(), 32).unwrap();
        let bytes = vm.snapshot(&view).unwrap();
        let foreign = encode_pack(
            &PackIdentity {
                game_id: "fixture".into(),
                snapshot_id: "other".into(),
                ir_abi_version: 1,
                dialect_abi_version: 1,
            },
            &GamePack::default(),
        )
        .unwrap();
        assert!(matches!(
            Vm::restore(&read_pack(&foreign).unwrap(), &bytes),
            Err(VmSnapshotError::PackMismatch)
        ));
        assert!(matches!(
            Vm::restore(&view, &bytes[..bytes.len() - 1]),
            Err(VmSnapshotError::Truncated)
        ));

        for offset in [10, 12, 14] {
            let mut wrong = bytes.clone();
            wrong[offset] ^= 1;
            assert!(matches!(
                Vm::restore(&view, &wrong),
                Err(VmSnapshotError::PackMismatch)
            ));
        }
        let mut reader = Reader(&bytes);
        reader.take::<48>().unwrap();
        reader.u32().unwrap();
        reader.origin().unwrap();
        reader.u64().unwrap();
        assert!(!reader.bool().unwrap());
        assert!(!reader.bool().unwrap());
        assert_eq!(reader.u32().unwrap(), 1);
        assert_eq!(reader.u32().unwrap(), 0);
        assert!(!reader.bool().unwrap());
        assert_eq!(reader.u32().unwrap(), 0);
        assert_eq!(reader.u32().unwrap(), 1);
        let mut bad_range = bytes.clone();
        let start = bytes.len() - reader.0.len();
        bad_range[start..start + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            Vm::restore(&view, &bad_range),
            Err(VmSnapshotError::Invalid(_))
        ));

        let mut bad_continuation = bytes.clone();
        let tag = bad_continuation.len() - 65;
        bad_continuation[tag] = 0;
        assert!(matches!(
            Vm::restore(&view, &bad_continuation),
            Err(VmSnapshotError::Invalid(_))
        ));
    }

    #[test]
    fn a_select_ballot_must_match_the_archived_ordering_flag() {
        for ordered in [false, true] {
            let mut body = Body::default();
            let actor = body.node("actor", &[]);
            let filter = body.node("any", &[]);
            let count = body.list([CellValue::Unsigned(1), CellValue::Unsigned(2)]);
            let mut fields = vec![
                ("player", actor),
                ("filter", filter),
                ("count", count),
                (
                    "visibility",
                    CellValue::Unsigned(u64::from(symbol_tag("public"))),
                ),
                ("bind", CellValue::String(3)),
            ];
            if ordered {
                fields.push(("ordered", CellValue::Bool(true)));
            }
            let select = body.instruction(Opcode::SelectCards, &fields);
            let root = body.root([select]);
            let pack_bytes = packed(
                vec![(body, root, SlotKind::Effect, None)],
                STRINGS,
                Vec::new(),
            );
            let view = read_pack(&pack_bytes).unwrap();
            let mut vm = Vm::new(
                view.body,
                CardDefId(0),
                0,
                origin(),
                TargetBindings::new(),
                Vec::new(),
            )
            .unwrap();
            let original = ballot(vm.advance(&mut Host::default(), 32).unwrap());
            assert_eq!(
                matches!(original.request.kind, ChoiceKind::Ordered { .. }),
                ordered
            );
            let bytes = vm.snapshot(&view).unwrap();
            let mut restored = Vm::restore(&view, &bytes).unwrap();
            assert_eq!(
                ballot(restored.advance(&mut Host::default(), 32).unwrap()),
                original
            );

            // The two entity ballot kinds share a layout. Their tag must
            // still agree with the declaration in the verified pack.
            let mut input = Reader(&bytes);
            input.take::<48>().unwrap();
            input.u32().unwrap();
            let origin = input.origin().unwrap();
            input.u64().unwrap();
            input.bool().unwrap();
            assert!(!input.bool().unwrap());
            input
                .sequence(13, FRAME_LIMIT, |input| {
                    input.frame(view.body, CardDefId(0), &(0..1), origin)
                })
                .unwrap();
            assert!(input.bool().unwrap());
            input.seat().unwrap();
            let tag = bytes.len() - input.0.len();
            let mut changed = bytes;
            changed[tag] = if ordered { 0 } else { 3 };
            assert!(matches!(
                Vm::restore(&view, &changed),
                Err(VmSnapshotError::Invalid(_))
            ));
        }
    }

    #[test]
    fn checkpoint_restores_world_resources_random_stream_and_vm_together() {
        use tcg_core::{
            EntityState, IncarnationChange, Location, SnapshotIdentity, WorldState, ZoneSpec,
            checkpoint::{CheckpointExtension, encode_checkpoint, restore_checkpoint},
            play::{ResourceId, ResourcePools},
            random::{RngSource, Xoshiro256PlusPlus},
        };

        struct JointHost {
            world: WorldState,
            resources: ResourcePools,
            rng: Xoshiro256PlusPlus,
        }

        impl ExprHost for JointHost {
            fn entities(&self) -> Vec<EntityRef> {
                self.world
                    .entities()
                    .map(|(id, state)| EntityRef {
                        entity: id,
                        incarnation: state.incarnation,
                    })
                    .collect()
            }

            fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
                self.world.resolve_entity(entity)?;
                self.world
                    .locate(entity.entity)
                    .map(|location| location.zone)
            }
        }

        impl VmHost for JointHost {
            fn emit(
                &mut self,
                _origin: Origin,
                _intent: VmIntent,
            ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
                unreachable!()
            }

            fn start_dialect(
                &mut self,
                origin: Origin,
                _op: u16,
                _arguments: &[Immediate],
            ) -> std::result::Result<HostStep<()>, VmError> {
                let amount = self.rng.next_u64().unwrap() as u32;
                self.resources
                    .set(origin.actor, ResourceId(0), amount)
                    .unwrap();
                Ok(HostStep::NeedChoice {
                    request: ChoiceRequest {
                        player: origin.actor,
                        kind: ChoiceKind::Ordered {
                            candidates: self.entities(),
                            min: 2,
                            max: 2,
                            visibility: SelectionVisibility::PrivateSearch,
                        },
                    },
                    payload: ResumePayload::from_prefix(&[1]).unwrap(),
                })
            }

            fn resume_dialect(
                &mut self,
                origin: Origin,
                _op: u16,
                payload: ResumePayload,
                answer: &ChoiceAnswer,
            ) -> std::result::Result<HostStep<()>, VmError> {
                match (payload.0[0], answer) {
                    (1, ChoiceAnswer::Entities(ordered)) => {
                        for (slot, entity) in ordered.iter().enumerate() {
                            self.world
                                .move_entity(
                                    entity.entity,
                                    Location {
                                        zone: ZoneId(1),
                                        slot: slot as u16,
                                    },
                                    IncarnationChange::Preserve,
                                )
                                .unwrap();
                        }
                        let candidate = self.rng.next_u64().unwrap() as u32;
                        let mut bytes = [0; 5];
                        bytes[0] = 2;
                        bytes[1..].copy_from_slice(&candidate.to_le_bytes());
                        Ok(HostStep::NeedChoice {
                            request: ChoiceRequest {
                                player: origin.actor,
                                kind: ChoiceKind::Modes {
                                    candidates: vec![candidate],
                                },
                            },
                            payload: ResumePayload::from_prefix(&bytes).unwrap(),
                        })
                    }
                    (2, ChoiceAnswer::Mode(candidate)) => {
                        assert_eq!(
                            *candidate,
                            u32::from_le_bytes(payload.0[1..5].try_into().unwrap())
                        );
                        self.world
                            .set_controller(origin.source.entity, SeatId::new(1).unwrap())
                            .unwrap();
                        let amount = self.rng.next_u64().unwrap() as u32;
                        self.resources
                            .set(origin.actor, ResourceId(0), amount)
                            .unwrap();
                        Ok(HostStep::Complete(()))
                    }
                    _ => Err(VmError::InvalidChoice),
                }
            }
        }

        let source = single();
        let view = read_pack(&source).unwrap();
        let identity = SnapshotIdentity {
            pack_sha256: view.header.content_sha256,
            ir_abi_version: view.header.ir_abi_version,
            dialect_abi_version: view.header.dialect_abi_version,
        };
        let mut world = WorldState::new(2).unwrap();
        let source_zone = world.add_zone(ZoneSpec::default()).unwrap();
        let destination = world.add_zone(ZoneSpec::default()).unwrap();
        let entities = [0, 1].map(|slot| {
            let id = world
                .add_entity(
                    EntityState::default(),
                    Location {
                        zone: source_zone,
                        slot,
                    },
                )
                .unwrap();
            world.bind_entity(id).unwrap()
        });
        let origin = Origin {
            actor: SeatId::default(),
            source: entities[0],
            chain_item: None,
        };
        let mut direct_host = JointHost {
            world,
            resources: ResourcePools::default(),
            rng: Xoshiro256PlusPlus::from_seed(61),
        };
        let mut direct_vm = Vm::new(
            view.body,
            CardDefId(0),
            0,
            origin,
            TargetBindings::new(),
            Vec::new(),
        )
        .unwrap();
        let first = ballot(direct_vm.advance(&mut direct_host, 32).unwrap());

        const VM_COMPONENT: u32 = 1;
        let vm_bytes = direct_vm.snapshot(&view).unwrap();
        let extensions = [CheckpointExtension {
            id: VM_COMPONENT,
            bytes: &vm_bytes,
        }];
        let checkpoint = encode_checkpoint(
            &direct_host.world,
            &direct_host.rng,
            &direct_host.resources,
            identity,
            &extensions,
        )
        .unwrap();
        let restored = restore_checkpoint(&checkpoint, identity).unwrap();
        let mut restored_vm =
            Vm::restore(&view, restored.extension(VM_COMPONENT).unwrap()).unwrap();
        let mut restored_host = JointHost {
            world: restored.world,
            resources: restored.resources,
            rng: restored.rng,
        };
        assert_eq!(
            ballot(restored_vm.advance(&mut restored_host, 32).unwrap()),
            first
        );
        assert_eq!(direct_host.resources, restored_host.resources);
        assert_eq!(direct_host.rng, restored_host.rng);

        let ordered = ChoiceAnswer::Entities(entities.into_iter().rev().collect());
        let direct = ballot(
            direct_vm
                .resume(
                    &mut direct_host,
                    first.ticket,
                    first.request.player,
                    &ordered,
                )
                .unwrap(),
        );
        let resumed = ballot(
            restored_vm
                .resume(
                    &mut restored_host,
                    first.ticket,
                    first.request.player,
                    &ordered,
                )
                .unwrap(),
        );
        assert_eq!(direct, resumed);
        assert_eq!(
            restored_host.world.members(destination).unwrap(),
            [entities[1].entity, entities[0].entity]
        );
        let ChoiceKind::Modes { candidates } = direct.request.kind else {
            panic!("expected random mode")
        };
        let answer = ChoiceAnswer::Mode(candidates[0]);
        direct_vm
            .resume(
                &mut direct_host,
                direct.ticket,
                direct.request.player,
                &answer,
            )
            .unwrap();
        restored_vm
            .resume(
                &mut restored_host,
                resumed.ticket,
                resumed.request.player,
                &answer,
            )
            .unwrap();
        assert_eq!(
            direct_vm.advance(&mut direct_host, 32).unwrap(),
            Progress::Complete(Some(VmValue::Int(19)))
        );
        assert_eq!(
            restored_vm.advance(&mut restored_host, 32).unwrap(),
            Progress::Complete(Some(VmValue::Int(19)))
        );
        assert_eq!(
            direct_host.world.snapshot(identity).unwrap(),
            restored_host.world.snapshot(identity).unwrap()
        );
        assert_eq!(direct_host.resources, restored_host.resources);
        for _ in 0..4 {
            assert_eq!(direct_host.rng.next_u64(), restored_host.rng.next_u64());
        }
    }
}
