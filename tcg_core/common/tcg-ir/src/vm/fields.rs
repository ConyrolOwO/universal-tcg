use tcg_pack::game_pack::symbol_tag;

use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, RuleProgram};

use super::VmError;

#[derive(Clone, Copy)]
pub(super) struct Fields<'a> {
    pub program: RuleProgram<'a>,
    cells: &'a [ArchivedOperandCell],
}

impl<'a> Fields<'a> {
    #[inline(always)]
    pub fn new(program: RuleProgram<'a>, cells: &'a [ArchivedOperandCell]) -> Self {
        Self { program, cells }
    }

    #[inline(always)]
    pub fn node(program: RuleProgram<'a>, index: u32) -> Result<Self, VmError> {
        Ok(Self::new(program, program.node_fields(index)?))
    }

    #[inline(always)]
    pub fn optional(self, name: &'static str) -> Option<&'a ArchivedCellValue> {
        let key = symbol_tag(name);
        self.cells
            .iter()
            .find(|field| field.key.to_native() == key)
            .map(|field| &field.value)
    }

    #[inline(always)]
    pub fn value(self, name: &'static str) -> Result<&'a ArchivedCellValue, VmError> {
        self.optional(name).ok_or(VmError::MissingField(name))
    }

    #[inline(always)]
    pub fn node_id(self, name: &'static str) -> Result<u32, VmError> {
        cell_node(self.value(name)?)
    }

    #[inline(always)]
    pub fn optional_node(self, name: &'static str) -> Result<Option<u32>, VmError> {
        self.optional(name)
            .filter(|cell| !matches!(cell, ArchivedCellValue::Null))
            .map(cell_node)
            .transpose()
    }

    #[inline(always)]
    pub fn string(self, name: &'static str) -> Result<u32, VmError> {
        cell_id(self.value(name)?)
    }

    #[inline(always)]
    pub fn optional_string(self, name: &'static str) -> Result<Option<u32>, VmError> {
        self.optional(name)
            .filter(|cell| !matches!(cell, ArchivedCellValue::Null))
            .map(cell_id)
            .transpose()
    }

    #[inline(always)]
    pub fn bool(self, name: &'static str) -> Result<bool, VmError> {
        match self.value(name)? {
            ArchivedCellValue::Bool(value) => Ok(*value),
            _ => Err(VmError::Malformed("expected a boolean operand")),
        }
    }

    #[inline(always)]
    pub fn list(self, name: &'static str) -> Result<&'a [ArchivedOperandCell], VmError> {
        list(self.program, self.value(name)?)
    }
}

#[inline(always)]
pub(super) fn cell_node(cell: &ArchivedCellValue) -> Result<u32, VmError> {
    match cell {
        ArchivedCellValue::Node(index) => Ok(index.to_native()),
        _ => Err(VmError::Malformed("expected a node reference")),
    }
}

#[inline(always)]
pub(super) fn cell_id(cell: &ArchivedCellValue) -> Result<u32, VmError> {
    match cell {
        ArchivedCellValue::String(index) => Ok(index.to_native()),
        _ => Err(VmError::Malformed("expected an interned string index")),
    }
}

#[inline(always)]
pub(super) fn string_id(pack: &ArchivedGamePack, index: u32) -> Result<u32, VmError> {
    if pack.strings.get(index as usize).is_some() {
        Ok(index)
    } else {
        Err(VmError::Malformed("string index outside the pack"))
    }
}

#[inline(always)]
pub(super) fn unsigned(cell: &ArchivedCellValue) -> Result<u64, VmError> {
    match cell {
        ArchivedCellValue::Unsigned(value) => Ok(value.to_native()),
        _ => Err(VmError::Malformed("expected an unsigned integer")),
    }
}

#[inline(always)]
pub(super) fn integer(cell: &ArchivedCellValue) -> Result<i64, VmError> {
    match cell {
        ArchivedCellValue::Int(value) => Ok(value.to_native()),
        _ => Err(VmError::Malformed("expected a signed integer")),
    }
}

#[inline(always)]
pub(super) fn list<'a>(
    program: RuleProgram<'a>,
    cell: &ArchivedCellValue,
) -> Result<&'a [ArchivedOperandCell], VmError> {
    match cell {
        ArchivedCellValue::List(span) => Ok(program.operands_in(span)?),
        _ => Err(VmError::Malformed("expected an operand list")),
    }
}

#[inline(always)]
pub(super) fn symbol_id(
    pack: &ArchivedGamePack,
    cell: &ArchivedCellValue,
    kind: &'static str,
) -> Result<u32, VmError> {
    let ArchivedCellValue::Symbol(index) = cell else {
        return Err(VmError::Malformed("expected a dictionary symbol"));
    };
    pack.schema
        .symbols
        .get(index.to_native() as usize)
        .filter(|symbol| {
            pack.strings
                .get(symbol.kind.to_native() as usize)
                .is_some_and(|name| name.as_str() == kind)
        })
        .map(|symbol| symbol.id.to_native())
        .ok_or(VmError::Malformed(
            "symbol is absent from the expected namespace",
        ))
}
