//! Read-only access to the archived rule instructions for a single slot.

#![forbid(unsafe_code)]

mod card_payload;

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

    pub fn slot(&self) -> &'a ArchivedSlotDef {
        self.slot
    }

    pub fn root(&self) -> Option<&'a ArchivedExprNode> {
        self.root
    }

    pub fn instruction(&self, index: u32) -> Result<&'a ArchivedInstructionWord, ProgramError> {
        at(self.instructions, index, ProgramPool::Instructions)
    }

    pub fn node(&self, index: u32) -> Result<&'a ArchivedExprNode, ProgramError> {
        at(self.nodes, index, ProgramPool::Nodes)
    }

    pub fn operand(&self, index: u32) -> Result<&'a ArchivedOperandCell, ProgramError> {
        at(self.operands, index, ProgramPool::Operands)
    }

    /// Resolve an instruction's field span relative to this slot's operand pool.
    pub fn instruction_fields(
        &self,
        index: u32,
    ) -> Result<&'a [ArchivedOperandCell], ProgramError> {
        self.operands_in(&self.instruction(index)?.fields)
    }

    /// Resolve a node's field span relative to this slot's operand pool.
    pub fn node_fields(&self, index: u32) -> Result<&'a [ArchivedOperandCell], ProgramError> {
        self.operands_in(&self.node(index)?.fields)
    }

    /// Resolve a field or list span relative to this slot's operand pool.
    pub fn operands_in(
        &self,
        span: &ArchivedSpan,
    ) -> Result<&'a [ArchivedOperandCell], ProgramError> {
        in_span(self.operands, span, ProgramPool::Operands)
    }

    /// Read the typed opcode and return an error for an unrecognized number.
    pub fn opcode(&self, index: u32) -> Result<Opcode, ProgramError> {
        let opcode = self.instruction(index)?.opcode.to_native();
        OPCODES
            .iter()
            .copied()
            .find(|candidate| *candidate as u16 == opcode)
            .ok_or(ProgramError::UnknownOpcode { index, opcode })
    }
}

const OPCODES: &[Opcode] = &[
    Opcode::Bind,
    Opcode::EmitIntent,
    Opcode::ReplaceOriginal,
    Opcode::SelectCards,
    Opcode::ChooseMode,
    Opcode::AllocateBudget,
    Opcode::OfferPlay,
    Opcode::Branch,
    Opcode::ForEach,
    Opcode::RetargetChainItem,
    Opcode::RegisterDelayedTrigger,
    Opcode::EmitReflexiveTrigger,
    Opcode::CallSubroutine,
    Opcode::Return,
    Opcode::DialectOp,
];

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
