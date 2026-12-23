//! Read-only access to the archived rule instructions for a single slot.

#![forbid(unsafe_code)]

pub mod card_payload;

pub mod eval;
pub mod play_spec;
pub mod schedule;
pub mod usage_spec;
pub mod vm;

use std::fmt;

pub use play_spec::{activation_spec, replacement_spec, static_spec, trigger_spec};
pub use tcg_pack::game_pack::{
    ArchivedCellValue, ArchivedExprNode, ArchivedGamePack, ArchivedInstructionWord,
    ArchivedOperandCell, ArchivedSlotDef, ArchivedSpan, Opcode,
};

pub fn is_resolve_tag(tag: u32) -> bool {
    use tcg_pack::game_pack::symbol_tag;
    tag == symbol_tag("resolve") || tag == symbol_tag("resolve_with_player_target")
}

/// Identifies the pool named in an invalid reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramPool {
    Slots,
    Instructions,
    Nodes,
    Operands,
}

/// Integrity errors for rule references inside a structurally valid archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramError {
    IndexOutOfBounds {
        pool: ProgramPool,
        index: u32,
        available: usize,
    },
    SpanOutOfBounds {
        pool: ProgramPool,
        start: u32,
        len: u32,
        available: usize,
    },
    UnknownOpcode {
        index: u32,
        opcode: u16,
    },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::IndexOutOfBounds {
                pool,
                index,
                available,
            } => {
                write!(
                    f,
                    "{pool:?} index {index} exceeds a pool of {available} entries"
                )
            }
            Self::SpanOutOfBounds {
                pool,
                start,
                len,
                available,
            } => write!(
                f,
                "{pool:?} span at {start} of length {len} exceeds a pool of {available} entries"
            ),
            Self::UnknownOpcode { index, opcode } => {
                write!(f, "unknown opcode {opcode} at local instruction {index}")
            }
        }
    }
}

impl std::error::Error for ProgramError {}

/// Zero-copy view of one rule slot in a validated game pack.
///
/// The slot index is global. The root, instruction and node references, and
/// operand spans within the slot all use local offsets.
#[derive(Clone, Copy)]
pub struct RuleProgram<'a> {
    slot: &'a ArchivedSlotDef,
    root: Option<&'a ArchivedExprNode>,
    instructions: &'a [ArchivedInstructionWord],
    nodes: &'a [ArchivedExprNode],
    operands: &'a [ArchivedOperandCell],
}

impl<'a> RuleProgram<'a> {
    /// Bounds-check the global slot spans and the optional local root.
    #[inline]
    pub fn new(pack: &'a ArchivedGamePack, slot_index: u32) -> Result<Self, ProgramError> {
        let slot = at(
            pack.bytecode.slots.as_slice(),
            slot_index,
            ProgramPool::Slots,
        )?;
        let instructions = in_span(
            pack.bytecode.instructions.as_slice(),
            &slot.instructions,
            ProgramPool::Instructions,
        )?;
        let nodes = in_span(
            pack.expressions.nodes.as_slice(),
            &slot.nodes,
            ProgramPool::Nodes,
        )?;
        let operands = in_span(
            pack.expressions.operands.as_slice(),
            &slot.operands,
            ProgramPool::Operands,
        )?;
        let root = slot
            .root
            .as_ref()
            .map(|index| at(nodes, index.to_native(), ProgramPool::Nodes))
            .transpose()?;
        Ok(Self {
            slot,
            root,
            instructions,
            nodes,
            operands,
        })
    }

    #[inline]
    pub fn slot(&self) -> &'a ArchivedSlotDef {
        self.slot
    }

    #[inline]
    pub fn root(&self) -> Option<&'a ArchivedExprNode> {
        self.root
    }

    #[inline]
    pub fn instruction(&self, index: u32) -> Result<&'a ArchivedInstructionWord, ProgramError> {
        at(self.instructions, index, ProgramPool::Instructions)
    }

    #[inline]
    pub fn node(&self, index: u32) -> Result<&'a ArchivedExprNode, ProgramError> {
        at(self.nodes, index, ProgramPool::Nodes)
    }

    #[inline]
    pub fn operand(&self, index: u32) -> Result<&'a ArchivedOperandCell, ProgramError> {
        at(self.operands, index, ProgramPool::Operands)
    }

    /// Resolve an instruction's field span relative to this slot's operand pool.
    #[inline]
    pub fn instruction_fields(
        &self,
        index: u32,
    ) -> Result<&'a [ArchivedOperandCell], ProgramError> {
        self.operands_in(&self.instruction(index)?.fields)
    }

    /// Resolve a node's field span relative to this slot's operand pool.
    #[inline]
    pub fn node_fields(&self, index: u32) -> Result<&'a [ArchivedOperandCell], ProgramError> {
        self.operands_in(&self.node(index)?.fields)
    }

    /// Resolve a field or list span relative to this slot's operand pool.
    #[inline]
    pub fn operands_in(
        &self,
        span: &ArchivedSpan,
    ) -> Result<&'a [ArchivedOperandCell], ProgramError> {
        in_span(self.operands, span, ProgramPool::Operands)
    }

    /// Read the typed opcode and return an error for an unrecognized number.
    #[inline]
    pub fn opcode(&self, index: u32) -> Result<Opcode, ProgramError> {
        let opcode = self.instruction(index)?.opcode.to_native();
        match opcode {
            1 => Ok(Opcode::Bind),
            2 => Ok(Opcode::EmitIntent),
            3 => Ok(Opcode::ReplaceOriginal),
            4 => Ok(Opcode::SelectCards),
            5 => Ok(Opcode::ChooseMode),
            6 => Ok(Opcode::AllocateBudget),
            7 => Ok(Opcode::OfferPlay),
            8 => Ok(Opcode::Branch),
            9 => Ok(Opcode::ForEach),
            10 => Ok(Opcode::RetargetChainItem),
            11 => Ok(Opcode::RegisterDelayedTrigger),
            12 => Ok(Opcode::EmitReflexiveTrigger),
            13 => Ok(Opcode::CallSubroutine),
            14 => Ok(Opcode::Return),
            15 => Ok(Opcode::DialectOp),
            _ => Err(ProgramError::UnknownOpcode { index, opcode }),
        }
    }

    /// 读取表达式节点标签哈希。
    #[inline]
    pub fn node_tag(&self, index: u32) -> Option<u32> {
        Some(self.node(index).ok()?.tag.to_native())
    }

    /// 检查当前槽位任意表达式节点是否使用指定标签。
    #[inline]
    pub fn has_node_tag(&self, tag: u32) -> bool {
        self.nodes.iter().any(|node| node.tag.to_native() == tag)
    }

    #[inline(always)]
    fn node_field_cell(&self, node: u32, key: &str) -> Option<&'a ArchivedCellValue> {
        let tag = tcg_pack::game_pack::symbol_tag(key);
        self.node_fields(node)
            .ok()?
            .iter()
            .find(|field| field.key.to_native() == tag)
            .map(|field| &field.value)
    }

    #[inline(always)]
    fn instruction_field_cell(&self, index: u32, key: &str) -> Option<&'a ArchivedCellValue> {
        let tag = tcg_pack::game_pack::symbol_tag(key);
        self.instruction_fields(index)
            .ok()?
            .iter()
            .find(|field| field.key.to_native() == tag)
            .map(|field| &field.value)
    }

    /// 读取节点字段中的子节点索引。
    #[inline]
    pub fn node_field_node(&self, node: u32, key: &str) -> Option<u32> {
        match self.node_field_cell(node, key)? {
            ArchivedCellValue::Node(index) => Some(index.to_native()),
            _ => None,
        }
    }

    /// 读取节点字段中的符号表索引。
    #[inline]
    pub fn node_field_symbol(&self, node: u32, key: &str) -> Option<u32> {
        match self.node_field_cell(node, key)? {
            ArchivedCellValue::Symbol(index) => Some(index.to_native()),
            _ => None,
        }
    }

    /// 读取节点字段中的列表子节点索引迭代器（零分配）。
    pub fn node_field_list_nodes(
        &self,
        node: u32,
        key: &str,
    ) -> Option<impl Iterator<Item = Option<u32>> + 'a> {
        let ArchivedCellValue::List(span) = self.node_field_cell(node, key)? else {
            return None;
        };
        let cells = self.operands_in(span).ok()?;
        Some(cells.iter().map(|cell| match &cell.value {
            ArchivedCellValue::Node(index) => Some(index.to_native()),
            _ => None,
        }))
    }

    /// 读取常量表达式节点（`constant`）的 `i32` 数值。
    pub fn expr_constant_i32(&self, expr: u32) -> Option<i32> {
        if self.node_tag(expr)? != tcg_pack::game_pack::symbol_tag("constant") {
            return None;
        }
        match self.node_field_cell(expr, "value")? {
            ArchivedCellValue::Int(value) => i32::try_from(value.to_native()).ok(),
            ArchivedCellValue::Unsigned(value) => i32::try_from(value.to_native()).ok(),
            _ => None,
        }
    }

    /// 判断过滤器节点是否显式限定为来源自身（`entity(self)` 或 `all([..., entity(self), ...])`）。
    pub fn is_self_filter(&self, filter: u32) -> Option<bool> {
        use tcg_pack::game_pack::symbol_tag;
        let is_entity_self = |node: u32| -> Option<bool> {
            if self.node_tag(node)? != symbol_tag("entity") {
                return Some(false);
            }
            let entity = self.node_field_node(node, "entity")?;
            Some(self.node_tag(entity)? == symbol_tag("self"))
        };
        let tag = self.node_tag(filter)?;
        if tag == symbol_tag("entity") {
            return is_entity_self(filter);
        }
        if tag != symbol_tag("all") {
            return Some(false);
        }
        let children = self.node_field_list_nodes(filter, "filters")?;
        let mut matched = false;
        for child in children {
            if let Some(node) = child
                && is_entity_self(node) == Some(true)
            {
                matched = true;
            }
        }
        Some(matched)
    }

    /// 若指令为 `EmitIntent`，返回其 `intent` 节点索引。
    #[inline]
    pub fn intent_node(&self, instruction: u32) -> Option<u32> {
        if self.opcode(instruction).ok()? != Opcode::EmitIntent {
            return None;
        }
        match self.instruction_field_cell(instruction, "intent")? {
            ArchivedCellValue::Node(index) => Some(index.to_native()),
            _ => None,
        }
    }

    /// 若指令为 `EmitIntent`，返回其 `intent` 节点标签哈希。
    #[inline]
    pub fn intent_tag(&self, instruction: u32) -> Option<u32> {
        self.node_tag(self.intent_node(instruction)?)
    }

    /// 判断指定指令是否发射指定标签的 `EmitIntent`。
    #[inline]
    pub fn emits_intent_tag(&self, instruction: u32, tag: &str) -> bool {
        self.intent_tag(instruction) == Some(tcg_pack::game_pack::symbol_tag(tag))
    }

    /// 判断指定指令是否为 `DialectOp`，并返回其操作号。
    #[inline]
    pub fn dialect_op_id(&self, instruction: u32) -> Option<u32> {
        if self.opcode(instruction).ok()? != Opcode::DialectOp {
            return None;
        }
        match self.instruction_field_cell(instruction, "op_id")? {
            ArchivedCellValue::Unsigned(id) => u32::try_from(id.to_native()).ok(),
            _ => None,
        }
    }

    /// 若指令列表仅包含单条 `DialectOp`，返回其操作号。
    #[inline]
    pub fn single_dialect_op(&self, body: &[u32]) -> Option<u32> {
        let [instruction] = *body else {
            return None;
        };
        self.dialect_op_id(instruction)
    }

    /// 判断槽位字节码中是否包含 `AllocateBudget` 指令。
    pub fn contains_allocate_budget(&self) -> bool {
        (0..self.instructions.len() as u32)
            .any(|index| self.opcode(index) == Ok(Opcode::AllocateBudget))
    }

    /// 判断槽位表达式池中是否存在指向指定计数器符号的 `counter` 节点。
    pub fn references_counter_symbol(&self, pack: &ArchivedGamePack, counter_id: u32) -> bool {
        let tag = tcg_pack::game_pack::symbol_tag("counter");
        (0..self.nodes.len() as u32).any(|index| {
            self.node_tag(index) == Some(tag)
                && self
                    .node_field_symbol(index, "counter")
                    .and_then(|sym| pack.schema.symbols.get(sym as usize))
                    .is_some_and(|entry| entry.id.to_native() == counter_id)
        })
    }

    /// 若槽位根节点 `body` 的首条指令为 `SelectCards`，返回其 `bind` 字符串索引。
    pub fn root_first_select_bind(&self) -> Option<u32> {
        use tcg_pack::game_pack::symbol_tag;
        let fields = self.operands_in(&self.root()?.fields).ok()?;
        let ArchivedCellValue::List(body) = &fields
            .iter()
            .find(|field| field.key.to_native() == symbol_tag("body"))?
            .value
        else {
            return None;
        };
        let ArchivedCellValue::Instruction(first) = &self.operands_in(body).ok()?.first()?.value
        else {
            return None;
        };
        let first = first.to_native();
        if self.opcode(first).ok()? != Opcode::SelectCards {
            return None;
        }
        match self.instruction_field_cell(first, "bind")? {
            ArchivedCellValue::String(bind) => Some(bind.to_native()),
            _ => None,
        }
    }

    /// 判断指令是否为向自身施加指定常量数量计数器的 `add_counters` 意图。
    pub fn emits_self_counter_constant(
        &self,
        pack: &ArchivedGamePack,
        instruction: u32,
        counter_name: &str,
        expected: i32,
    ) -> bool {
        use tcg_pack::game_pack::symbol_tag;
        let Some(intent) = self.intent_node(instruction) else {
            return false;
        };
        if self.node_tag(intent) != Some(symbol_tag("add_counters")) {
            return false;
        }
        let Some(targets) = self.node_field_node(intent, "targets") else {
            return false;
        };
        if self.node_tag(targets) != Some(symbol_tag("matching")) {
            return false;
        }
        let Some(filter) = self.node_field_node(targets, "filter") else {
            return false;
        };
        if self.is_self_filter(filter) != Some(true) {
            return false;
        }
        let Some(counter_sym) = self.node_field_symbol(intent, "counter") else {
            return false;
        };
        let Some(entry) = pack.schema.symbols.get(counter_sym as usize) else {
            return false;
        };
        let kind_ok = pack
            .strings
            .get(entry.kind.to_native() as usize)
            .is_some_and(|s| s.as_str() == "counter");
        let name_ok = pack
            .strings
            .get(entry.name.to_native() as usize)
            .is_some_and(|s| s.as_str() == counter_name);
        if !kind_ok || !name_ok {
            return false;
        }
        let Some(amount) = self.node_field_node(intent, "amount") else {
            return false;
        };
        self.expr_constant_i32(amount) == Some(expected)
    }

    /// 判断指令是否为销毁自身的 `destroy` 意图（支持 `entities([self])` 与 `matching(self)`）。
    pub fn emits_self_destroy(&self, instruction: u32) -> bool {
        use tcg_pack::game_pack::symbol_tag;
        let Some(intent) = self.intent_node(instruction) else {
            return false;
        };
        if self.node_tag(intent) != Some(symbol_tag("destroy")) {
            return false;
        }
        let Some(cards) = self.node_field_node(intent, "cards") else {
            return false;
        };
        let Some(tag) = self.node_tag(cards) else {
            return false;
        };
        if tag == symbol_tag("entities") {
            return self
                .node_field_list_nodes(cards, "entities")
                .is_some_and(|mut iter| {
                    matches!(iter.next(), Some(Some(first)) if self.node_tag(first) == Some(symbol_tag("self")))
                        && iter.next().is_none()
                });
        }
        if tag == symbol_tag("matching") {
            return self
                .node_field_node(cards, "filter")
                .and_then(|filter| self.is_self_filter(filter))
                == Some(true);
        }
        false
    }

    /// 判断指令列表是否以 `[Bind, EmitIntent(return_to_owner), OfferPlay]` 或 `[EmitIntent(return_to_owner)]` 形式返回对象。
    pub fn body_returns_to_owner(&self, body: &[u32]) -> bool {
        match *body {
            [single] => self.emits_intent_tag(single, "return_to_owner"),
            [bind, bounce, offer] => {
                self.opcode(bind) == Ok(Opcode::Bind)
                    && self.emits_intent_tag(bounce, "return_to_owner")
                    && self.opcode(offer) == Ok(Opcode::OfferPlay)
            }
            _ => false,
        }
    }

    /// 若指令为 `ForEach` / `Branch`，读取其子指令列表首条指令的 `EmitIntent` 标签。
    pub fn first_nested_intent_tag(&self, instruction: u32) -> Option<u32> {
        let key = match self.opcode(instruction).ok()? {
            Opcode::ForEach => "body",
            Opcode::Branch => "then",
            _ => return None,
        };
        let ArchivedCellValue::List(span) = self.instruction_field_cell(instruction, key)? else {
            return None;
        };
        let first = match &self.operands_in(span).ok()?.first()?.value {
            ArchivedCellValue::Instruction(i) => i.to_native(),
            _ => return None,
        };
        self.intent_tag(first)
    }

    /// 判断指令列表是否为全由 `add_resource` 意图构成的纯产费激活体。
    pub fn is_pure_add_resource_body(&self, body: &[u32]) -> bool {
        !body.is_empty()
            && body
                .iter()
                .all(|&instruction| self.emits_intent_tag(instruction, "add_resource"))
    }
}

#[inline]
fn at<T>(values: &[T], index: u32, pool: ProgramPool) -> Result<&T, ProgramError> {
    usize::try_from(index)
        .ok()
        .and_then(|index| values.get(index))
        .ok_or(ProgramError::IndexOutOfBounds {
            pool,
            index,
            available: values.len(),
        })
}

#[inline]
fn in_span<'a, T>(
    values: &'a [T],
    span: &ArchivedSpan,
    pool: ProgramPool,
) -> Result<&'a [T], ProgramError> {
    let start = span.start.to_native();
    let len = span.len.to_native();
    let selected = (|| {
        let end = usize::try_from(start.checked_add(len)?).ok()?;
        let start = usize::try_from(start).ok()?;
        values.get(start..end)
    })();
    selected.ok_or(ProgramError::SpanOutOfBounds {
        pool,
        start,
        len,
        available: values.len(),
    })
}

#[cfg(test)]
mod tests {
    use tcg_pack::game_pack::{
        BytecodePool, CellValue, ExprNode, ExprNodePool, GamePack, InstructionWord, OperandCell,
        PackBytes, PackIdentity, SlotDef, SlotKind, SlotStatus, Span, encode_pack, read_pack,
        symbol_tag,
    };

    use super::*;

    fn fixture() -> GamePack {
        let span = |start, len| Span { start, len };
        GamePack {
            strings: vec!["first".into(), "second".into()],
            bytecode: BytecodePool {
                slots: vec![
                    SlotDef {
                        name: 0,
                        kind: SlotKind::Effect,
                        binding: None,
                        status: SlotStatus::Executable,
                        root: Some(0),
                        instructions: span(0, 1),
                        nodes: span(0, 1),
                        operands: span(0, 1),
                    },
                    SlotDef {
                        name: 1,
                        kind: SlotKind::Effect,
                        binding: None,
                        status: SlotStatus::Executable,
                        root: Some(1),
                        instructions: span(1, 1),
                        nodes: span(1, 2),
                        operands: span(1, 4),
                    },
                ],
                instructions: vec![
                    InstructionWord {
                        opcode: Opcode::Bind as u16,
                        fields: span(0, 1),
                    },
                    InstructionWord {
                        opcode: Opcode::EmitIntent as u16,
                        fields: span(3, 1),
                    },
                ],
            },
            expressions: ExprNodePool {
                nodes: vec![
                    ExprNode {
                        tag: symbol_tag("first"),
                        fields: span(0, 1),
                    },
                    ExprNode {
                        tag: symbol_tag("child"),
                        fields: span(0, 1),
                    },
                    ExprNode {
                        tag: symbol_tag("second"),
                        fields: span(2, 1),
                    },
                ],
                operands: vec![
                    OperandCell {
                        key: 0,
                        value: CellValue::Int(-5),
                    },
                    OperandCell {
                        key: 0,
                        value: CellValue::Bool(false),
                    },
                    OperandCell {
                        key: 0,
                        value: CellValue::Instruction(0),
                    },
                    OperandCell {
                        key: symbol_tag("body"),
                        value: CellValue::List(span(1, 1)),
                    },
                    OperandCell {
                        key: symbol_tag("intent"),
                        value: CellValue::Node(0),
                    },
                ],
            },
            ..GamePack::default()
        }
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
    fn second_slot_resolves_all_references_with_its_own_base_offsets() {
        let bytes = archive(&fixture());
        let pack = read_pack(&bytes).unwrap().body;
        let first = RuleProgram::new(pack, 0).unwrap();
        let second = RuleProgram::new(pack, 1).unwrap();
        assert_eq!(first.opcode(0), Ok(Opcode::Bind));
        assert_eq!(second.slot().name.to_native(), 1);
        assert_eq!(second.root().unwrap().tag.to_native(), symbol_tag("second"));

        let ArchivedCellValue::List(list) = &second.node_fields(1).unwrap()[0].value else {
            panic!("the second declaration should contain its local instruction list");
        };
        let ArchivedCellValue::Instruction(instruction) =
            &second.operands_in(list).unwrap()[0].value
        else {
            panic!("the list should address a slot-local instruction");
        };
        let instruction = instruction.to_native();
        assert_eq!(second.opcode(instruction), Ok(Opcode::EmitIntent));

        let ArchivedCellValue::Node(node) =
            &second.instruction_fields(instruction).unwrap()[0].value
        else {
            panic!("the instruction should address its slot-local child");
        };
        assert_eq!(
            second.node(node.to_native()).unwrap().tag.to_native(),
            symbol_tag("child")
        );
        assert!(matches!(
            &second.operand(0).unwrap().value,
            ArchivedCellValue::Bool(false)
        ));
        assert!(matches!(
            first.instruction(1),
            Err(ProgramError::IndexOutOfBounds {
                pool: ProgramPool::Instructions,
                index: 1,
                available: 1
            })
        ));
    }

    #[test]
    fn construction_rejects_global_spans_and_a_local_root_outside_the_slot() {
        for pool in [
            ProgramPool::Instructions,
            ProgramPool::Nodes,
            ProgramPool::Operands,
        ] {
            let mut pack = fixture();
            let slot = &mut pack.bytecode.slots[1];
            let span = match pool {
                ProgramPool::Instructions => &mut slot.instructions,
                ProgramPool::Nodes => &mut slot.nodes,
                ProgramPool::Operands => &mut slot.operands,
                ProgramPool::Slots => unreachable!(),
            };
            *span = Span {
                start: u32::MAX,
                len: 2,
            };
            let bytes = archive(&pack);
            let view = read_pack(&bytes).unwrap();
            assert!(matches!(
                RuleProgram::new(view.body, 1),
                Err(ProgramError::SpanOutOfBounds { pool: actual, .. }) if actual == pool
            ));
        }

        let mut pack = fixture();
        pack.bytecode.slots[1].root = Some(2);
        let bytes = archive(&pack);
        let view = read_pack(&bytes).unwrap();
        assert!(matches!(
            RuleProgram::new(view.body, 1),
            Err(ProgramError::IndexOutOfBounds {
                pool: ProgramPool::Nodes,
                index: 2,
                available: 2
            })
        ));
        assert!(matches!(
            RuleProgram::new(view.body, 2),
            Err(ProgramError::IndexOutOfBounds {
                pool: ProgramPool::Slots,
                index: 2,
                available: 2
            })
        ));
    }

    #[test]
    fn accessing_malformed_local_references_and_unknown_opcodes_fails() {
        let mut pack = fixture();
        pack.bytecode.instructions[0].opcode = u16::MAX;
        pack.bytecode.instructions[0].fields = Span { start: 1, len: 1 };
        pack.expressions.nodes[0].fields = Span { start: 0, len: 2 };
        pack.expressions.operands[0].value = CellValue::List(Span { start: 1, len: 1 });
        let bytes = archive(&pack);
        let first = RuleProgram::new(read_pack(&bytes).unwrap().body, 0).unwrap();

        assert_eq!(
            first.opcode(0),
            Err(ProgramError::UnknownOpcode {
                index: 0,
                opcode: u16::MAX
            })
        );
        assert!(matches!(
            first.instruction_fields(0),
            Err(ProgramError::SpanOutOfBounds {
                pool: ProgramPool::Operands,
                start: 1,
                len: 1,
                available: 1
            })
        ));
        assert!(matches!(
            first.node_fields(0),
            Err(ProgramError::SpanOutOfBounds {
                pool: ProgramPool::Operands,
                start: 0,
                len: 2,
                available: 1
            })
        ));
        let ArchivedCellValue::List(list) = &first.operand(0).unwrap().value else {
            panic!("the fabricated operand should contain a list span");
        };
        assert!(matches!(
            first.operands_in(list),
            Err(ProgramError::SpanOutOfBounds {
                pool: ProgramPool::Operands,
                ..
            })
        ));
        assert!(matches!(
            first.operand(1),
            Err(ProgramError::IndexOutOfBounds {
                pool: ProgramPool::Operands,
                index: 1,
                available: 1
            })
        ));
    }
}
