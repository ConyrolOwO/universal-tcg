//! Checked per-effect usage limits in archived rule slots.

use std::fmt;

use tcg_core::usage::{UsageLimit, UsageReset, UsageScope};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus, symbol_tag};

use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell, ProgramError, RuleProgram};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UsageSpecError {
    Program(ProgramError),
    InvalidSlot(u32),
    InvalidTag { field: &'static str, tag: u32 },
    UnknownField { tag: u32, key: u32 },
    DuplicateField { tag: u32, key: u32 },
    MissingField(&'static str),
    InvalidField(&'static str),
}

impl From<ProgramError> for UsageSpecError {
    fn from(error: ProgramError) -> Self {
        Self::Program(error)
    }
}

impl fmt::Display for UsageSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Program(error) => error.fmt(f),
            Self::InvalidSlot(slot) => write!(f, "slot {slot} is not an executable effect"),
            Self::InvalidTag { field, tag } => write!(f, "unexpected node tag {tag:#x} in {field}"),
            Self::UnknownField { tag, key } => write!(f, "unknown field {key:#x} in node {tag:#x}"),
            Self::DuplicateField { tag, key } => {
                write!(f, "duplicate field {key:#x} in node {tag:#x}")
            }
            Self::MissingField(field) => write!(f, "missing archived effect field {field}"),
            Self::InvalidField(field) => write!(f, "invalid archived usage field {field}"),
        }
    }
}

impl std::error::Error for UsageSpecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Program(error) => Some(error),
            _ => None,
        }
    }
}

const RESOLVE: u32 = symbol_tag("resolve");
const TRIGGERED: u32 = symbol_tag("triggered");
const ACTIVATED: u32 = symbol_tag("activated");
const PER_INCARNATION: u32 = symbol_tag("per_incarnation");
const PER_INCARNATION_ON_CAPTURE: u32 = symbol_tag("per_incarnation_on_capture");
const PER_ENTITY: u32 = symbol_tag("per_entity");
const PER_ENTITY_ON_CAPTURE: u32 = symbol_tag("per_entity_on_capture");
const PER_CARD_DEF_PER_PLAYER: u32 = symbol_tag("per_card_def_per_player");
const PER_ENTITY_PER_PLAYER: u32 = symbol_tag("per_entity_per_player");
const PER_ENTITY_PER_PLAYER_ON_CAPTURE: u32 = symbol_tag("per_entity_per_player_on_capture");
const NEVER: u32 = symbol_tag("never");
const PER_TURN: u32 = symbol_tag("per_turn");
const PER_ROUND: u32 = symbol_tag("per_round");
const ON_EVENT: u32 = symbol_tag("on_event");
const EVENT: u32 = symbol_tag("event");

const EFFECT_FIELDS: &[&str] = &[
    "id",
    "active_zones",
    "targets",
    "condition",
    "usage_limit",
    "body",
];
const TRIGGERED_FIELDS: &[&str] = &["event", "optional", "chooser"];
const TRIGGERED_OPTIONAL_FIELDS: &[&str] = &[
    "capture",
    "keyword",
    "finalization_cost",
    "player_target",
    "zone_target",
];
const ACTIVATED_FIELDS: &[&str] = &["timing", "cost"];
const ACTIVATED_OPTIONAL_FIELDS: &[&str] = &["allow_consumed_source", "objects_before_targets"];
const EVENT_FIELDS: &[&str] = &[
    "event",
    "player",
    "subject",
    "from",
    "to",
    "condition",
    "require_last_timing",
];

/// An explicitly absent limit decodes to `None`. An event reset retains its
/// filter's slot-local node index for the caller's event matcher.
pub fn read_usage_limit(
    pack: &ArchivedGamePack,
    slot: u32,
) -> Result<Option<UsageLimit>, UsageSpecError> {
    Ok(read_usage_rule(pack, slot)?.map(|rule| rule.limit))
}

pub(crate) struct UsageRule {
    pub limit: UsageLimit,
    pub on_capture: bool,
}

pub(crate) fn read_usage_rule(
    pack: &ArchivedGamePack,
    slot: u32,
) -> Result<Option<UsageRule>, UsageSpecError> {
    let program = RuleProgram::new(pack, slot)?;
    let declaration = program.slot();
    if !matches!(declaration.kind, ArchivedSlotKind::Effect)
        || !matches!(declaration.status, ArchivedSlotStatus::Executable)
    {
        return Err(UsageSpecError::InvalidSlot(slot));
    }
    let root = program.root().ok_or(UsageSpecError::InvalidSlot(slot))?;
    let tag = root.tag.to_native();
    let (variant_fields, optional_fields): (&[&str], &[&str]) = match tag {
        RESOLVE => (&[], &[]),
        TRIGGERED => (TRIGGERED_FIELDS, TRIGGERED_OPTIONAL_FIELDS),
        ACTIVATED => (ACTIVATED_FIELDS, ACTIVATED_OPTIONAL_FIELDS),
        _ => {
            return Err(UsageSpecError::InvalidTag {
                field: "effect",
                tag,
            });
        }
    };
    let fields = program.operands_in(&root.fields)?;
    check_fields(tag, fields, EFFECT_FIELDS, variant_fields, optional_fields)?;
    let ArchivedCellValue::String(id) = field(fields, "id")? else {
        return Err(UsageSpecError::InvalidField("id"));
    };
    let id = id.to_native();
    if declaration
        .binding
        .as_ref()
        .map(|binding| binding.to_native())
        != Some(id)
        || !pack
            .strings
            .get(id as usize)
            .is_some_and(|name| !name.as_str().is_empty())
    {
        return Err(UsageSpecError::InvalidField("id"));
    }
    let limit = field(fields, "usage_limit")?;
    if matches!(limit, ArchivedCellValue::Null) {
        return Ok(None);
    }
    let index = node_index(limit, "usage_limit")?;
    let tag = program.node(index)?.tag.to_native();
    let scope = match tag {
        PER_INCARNATION => UsageScope::PerIncarnation,
        PER_INCARNATION_ON_CAPTURE if root.tag.to_native() == TRIGGERED => {
            UsageScope::PerIncarnation
        }
        PER_ENTITY => UsageScope::PerEntity,
        PER_ENTITY_ON_CAPTURE if root.tag.to_native() == TRIGGERED => UsageScope::PerEntity,
        PER_CARD_DEF_PER_PLAYER => UsageScope::PerCardDefPerPlayer,
        PER_ENTITY_PER_PLAYER => UsageScope::PerEntityPerPlayer,
        PER_ENTITY_PER_PLAYER_ON_CAPTURE if root.tag.to_native() == TRIGGERED => {
            UsageScope::PerEntityPerPlayer
        }
        _ => {
            return Err(UsageSpecError::InvalidTag {
                field: "usage_limit",
                tag,
            });
        }
    };
    let fields = program.node_fields(index)?;
    check_fields(tag, fields, &["count", "reset"], &[], &[])?;
    let ArchivedCellValue::Unsigned(count) = field(fields, "count")? else {
        return Err(UsageSpecError::InvalidField("count"));
    };
    let count = u16::try_from(count.to_native())
        .ok()
        .filter(|&value| value > 0)
        .ok_or(UsageSpecError::InvalidField("count"))?;
    let reset = read_reset(pack, program, field(fields, "reset")?)?;
    Ok(Some(UsageRule {
        limit: UsageLimit {
            scope,
            count,
            reset,
        },
        on_capture: matches!(
            tag,
            PER_INCARNATION_ON_CAPTURE | PER_ENTITY_ON_CAPTURE | PER_ENTITY_PER_PLAYER_ON_CAPTURE
        ),
    }))
}

fn read_reset(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    value: &ArchivedCellValue,
) -> Result<UsageReset, UsageSpecError> {
    let index = node_index(value, "reset")?;
    let tag = program.node(index)?.tag.to_native();
    let fields = program.node_fields(index)?;
    let reset = match tag {
        NEVER => UsageReset::Never,
        PER_TURN => UsageReset::PerTurn,
        PER_ROUND => UsageReset::PerRound,
        ON_EVENT => {
            check_fields(tag, fields, &["event"], &[], &[])?;
            let event = node_index(field(fields, "event")?, "event")?;
            check_event(pack, program, event)?;
            return Ok(UsageReset::OnEvent(event));
        }
        _ => {
            return Err(UsageSpecError::InvalidTag {
                field: "reset",
                tag,
            });
        }
    };
    check_fields(tag, fields, &[], &[], &[])?;
    Ok(reset)
}

fn check_event(
    pack: &ArchivedGamePack,
    program: RuleProgram<'_>,
    index: u32,
) -> Result<(), UsageSpecError> {
    let tag = program.node(index)?.tag.to_native();
    if tag != EVENT {
        return Err(UsageSpecError::InvalidTag {
            field: "event",
            tag,
        });
    }
    let fields = program.node_fields(index)?;
    check_fields(tag, fields, EVENT_FIELDS, &[], &["completed_play"])?;
    let ArchivedCellValue::Symbol(event) = field(fields, "event")? else {
        return Err(UsageSpecError::InvalidField("event"));
    };
    let symbol = pack
        .schema
        .symbols
        .get(event.to_native() as usize)
        .ok_or(UsageSpecError::InvalidField("event"))?;
    let valid_namespace = pack
        .strings
        .get(symbol.kind.to_native() as usize)
        .is_some_and(|kind| kind.as_str() == "event");
    let valid_name = pack
        .strings
        .get(symbol.name.to_native() as usize)
        .is_some_and(|name| !name.as_str().is_empty());
    if !valid_namespace || !valid_name {
        return Err(UsageSpecError::InvalidField("event"));
    }
    for name in ["player", "subject", "from", "to", "condition"] {
        let value = field(fields, name)?;
        if !matches!(value, ArchivedCellValue::Null) {
            program.node_fields(node_index(value, name)?)?;
        }
    }
    if let Ok(value) = field(fields, "completed_play")
        && !matches!(value, ArchivedCellValue::Null)
    {
        program.node_fields(node_index(value, "completed_play")?)?;
    }
    if !matches!(
        field(fields, "require_last_timing")?,
        ArchivedCellValue::Bool(_)
    ) {
        return Err(UsageSpecError::InvalidField("require_last_timing"));
    }
    Ok(())
}

fn node_index(value: &ArchivedCellValue, name: &'static str) -> Result<u32, UsageSpecError> {
    match value {
        ArchivedCellValue::Node(index) => Ok(index.to_native()),
        _ => Err(UsageSpecError::InvalidField(name)),
    }
}

fn field<'a>(
    cells: &'a [ArchivedOperandCell],
    name: &'static str,
) -> Result<&'a ArchivedCellValue, UsageSpecError> {
    let key = symbol_tag(name);
    cells
        .iter()
        .find(|cell| cell.key.to_native() == key)
        .map(|cell| &cell.value)
        .ok_or(UsageSpecError::MissingField(name))
}

fn check_fields(
    tag: u32,
    cells: &[ArchivedOperandCell],
    common: &[&'static str],
    variant: &[&'static str],
    optional: &[&'static str],
) -> Result<(), UsageSpecError> {
    for (index, cell) in cells.iter().enumerate() {
        let key = cell.key.to_native();
        if !common
            .iter()
            .chain(variant)
            .chain(optional)
            .any(|name| symbol_tag(name) == key)
        {
            return Err(UsageSpecError::UnknownField { tag, key });
        }
        if cells[..index]
            .iter()
            .any(|prior| prior.key.to_native() == key)
        {
            return Err(UsageSpecError::DuplicateField { tag, key });
        }
    }
    for &name in common.iter().chain(variant) {
        field(cells, name)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_pack::{
        BytecodePool, CellValue, ExprNode, ExprNodePool, GamePack, OperandCell, PackBytes,
        PackIdentity, PackSchemaDict, SchemaSymbol, SlotDef, SlotKind, SlotStatus, Span,
        encode_pack, read_pack,
    };

    fn append(pool: &mut ExprNodePool, tag: &str, fields: &[(&str, CellValue)]) -> CellValue {
        let index = pool.nodes.len() as u32 - 1;
        let start = pool.operands.len() as u32 - 1;
        pool.operands
            .extend(fields.iter().map(|&(name, value)| OperandCell {
                key: symbol_tag(name),
                value,
            }));
        pool.nodes.push(ExprNode {
            tag: symbol_tag(tag),
            fields: Span {
                start,
                len: fields.len() as u32,
            },
        });
        CellValue::Node(index)
    }

    fn fixture(effect: &str, usage: Option<(&str, u64, &str)>) -> GamePack {
        use CellValue::{Bool, List, Null, String, Symbol, Unsigned};

        let empty = Span::default();
        let mut pool = ExprNodePool {
            nodes: vec![ExprNode {
                tag: symbol_tag("unrelated"),
                fields: empty,
            }],
            operands: vec![OperandCell {
                key: 0,
                value: Null,
            }],
        };
        let condition = append(&mut pool, "constant", &[("value", Bool(true))]);
        let event = append(
            &mut pool,
            "event",
            &[
                ("event", Symbol(0)),
                ("player", Null),
                ("subject", Null),
                ("from", Null),
                ("to", Null),
                ("condition", condition),
                ("require_last_timing", Bool(true)),
            ],
        );
        let limit = usage.map_or(Null, |(scope, count, reset)| {
            let reset = if reset == "on_event" {
                append(&mut pool, reset, &[("event", event)])
            } else {
                append(&mut pool, reset, &[])
            };
            append(
                &mut pool,
                scope,
                &[("count", Unsigned(count)), ("reset", reset)],
            )
        });
        let mut fields = vec![
            ("id", String(1)),
            ("active_zones", List(empty)),
            ("targets", List(empty)),
            ("condition", Null),
            ("body", List(empty)),
        ];
        match effect {
            "triggered" => fields.extend([
                ("event", event),
                ("optional", Bool(false)),
                ("chooser", Null),
            ]),
            "activated" => fields.extend([
                ("timing", append(&mut pool, "inherit", &[])),
                (
                    "cost",
                    append(&mut pool, "cost", &[("stages", List(empty))]),
                ),
            ]),
            _ => {}
        }
        fields.push(("usage_limit", limit));
        let CellValue::Node(root) = append(&mut pool, effect, &fields) else {
            unreachable!()
        };
        let slot = SlotDef {
            name: 0,
            kind: SlotKind::Effect,
            binding: Some(1),
            status: SlotStatus::Executable,
            root: Some(root),
            instructions: empty,
            nodes: Span {
                start: 1,
                len: pool.nodes.len() as u32 - 1,
            },
            operands: Span {
                start: 1,
                len: pool.operands.len() as u32 - 1,
            },
        };
        GamePack {
            strings: ["effect:fixture", "fixture", "event", "finish"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            schema: PackSchemaDict {
                symbols: vec![SchemaSymbol {
                    kind: 2,
                    name: 3,
                    id: 42,
                    arg_kinds: Vec::new(),
                }],
            },
            bytecode: BytecodePool {
                slots: vec![
                    SlotDef {
                        name: 0,
                        kind: SlotKind::Base,
                        binding: None,
                        status: SlotStatus::BaseRules,
                        root: None,
                        instructions: empty,
                        nodes: empty,
                        operands: empty,
                    },
                    slot,
                ],
                instructions: Vec::new(),
            },
            expressions: pool,
            ..GamePack::default()
        }
    }

    fn encode(pack: &GamePack) -> PackBytes {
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
    fn decodes_every_effect_root_scope_and_reset() {
        for (effect, scope, reset, expected_scope, expected_reset) in [
            (
                "resolve",
                "per_incarnation",
                "never",
                UsageScope::PerIncarnation,
                UsageReset::Never,
            ),
            (
                "triggered",
                "per_entity",
                "per_turn",
                UsageScope::PerEntity,
                UsageReset::PerTurn,
            ),
            (
                "activated",
                "per_card_def_per_player",
                "per_round",
                UsageScope::PerCardDefPerPlayer,
                UsageReset::PerRound,
            ),
            (
                "triggered",
                "per_incarnation",
                "on_event",
                UsageScope::PerIncarnation,
                UsageReset::OnEvent(1),
            ),
        ] {
            let bytes = encode(&fixture(effect, Some((scope, 2, reset))));
            let pack = read_pack(&bytes).unwrap().body;
            let limit = read_usage_limit(pack, 1).unwrap().unwrap();
            assert_eq!(limit.count, 2);
            assert_eq!(limit.scope, expected_scope);
            assert_eq!(limit.reset, expected_reset);
            if let UsageReset::OnEvent(index) = limit.reset {
                let program = RuleProgram::new(pack, 1).unwrap();
                assert_eq!(program.node(index).unwrap().tag.to_native(), EVENT);
                assert!(
                    matches!(field(program.node_fields(index).unwrap(), "condition"), Ok(ArchivedCellValue::Node(reference)) if reference.to_native() == 0)
                );
            }
        }
    }

    #[test]
    fn distinguishes_null_from_missing_and_non_effect_slots() {
        for variant in ["resolve", "triggered", "activated"] {
            let bytes = encode(&fixture(variant, None));
            let pack = read_pack(&bytes).unwrap().body;
            assert!(read_usage_limit(pack, 1).unwrap().is_none());
            assert!(matches!(
                read_usage_limit(pack, 0),
                Err(UsageSpecError::InvalidSlot(0))
            ));
        }
        let mut fixture = fixture("resolve", None);
        let root = fixture.bytecode.slots[1].root.unwrap() as usize + 1;
        fixture.expressions.nodes[root].fields.len -= 1;
        let bytes = encode(&fixture);
        assert!(matches!(
            read_usage_limit(read_pack(&bytes).unwrap().body, 1),
            Err(UsageSpecError::MissingField("usage_limit"))
        ));
    }

    #[test]
    fn rejects_malformed_counts_reset_tags_and_reference_boundaries() {
        for count in [0, u64::from(u16::MAX) + 1] {
            let bytes = encode(&fixture("resolve", Some(("per_entity", count, "never"))));
            assert!(matches!(
                read_usage_limit(read_pack(&bytes).unwrap().body, 1),
                Err(UsageSpecError::InvalidField("count"))
            ));
        }
        let bytes = encode(&fixture("resolve", Some(("unrecognized", 1, "never"))));
        assert!(matches!(
            read_usage_limit(read_pack(&bytes).unwrap().body, 1),
            Err(UsageSpecError::InvalidTag {
                field: "usage_limit",
                ..
            })
        ));
        let bytes = encode(&fixture("resolve", Some(("per_entity", 1, "unrecognized"))));
        assert!(matches!(
            read_usage_limit(read_pack(&bytes).unwrap().body, 1),
            Err(UsageSpecError::InvalidTag { field: "reset", .. })
        ));

        let mut fixture = fixture("resolve", Some(("per_entity", 1, "on_event")));
        let reset = fixture
            .expressions
            .nodes
            .iter()
            .find(|node| node.tag == ON_EVENT)
            .unwrap();
        fixture.expressions.operands[reset.fields.start as usize + 1].value = CellValue::Node(999);
        let bytes = encode(&fixture);
        assert!(matches!(
            read_usage_limit(read_pack(&bytes).unwrap().body, 1),
            Err(UsageSpecError::Program(
                ProgramError::IndexOutOfBounds { .. }
            ))
        ));
    }
}
