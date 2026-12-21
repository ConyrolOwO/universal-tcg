//! 将快照生效玩法数据与验证后的规则源码编成冻结运行包。

mod lowering;
mod snapshot;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use rkyv::{rancor, util::AlignedVec};
use rusqlite::Connection;
use sha2::{Digest, Sha256};
use tcg_pack::game_pack::{
    BytecodePool, CellValue, ExprNode, ExprNodePool, GamePack, InstructionWord, OperandCell,
    PackIdentity, SlotDef, SlotKind, SlotStatus, Span, encode_pack,
};
use thiserror::Error;

use crate::{
    catalog::{CatalogError, open_catalog_read_only},
    ir::{
        CardBehaviorIR, parse_card_behavior,
        validation::{
            SchemaDict, ValidationError, parse_schema_dict, validate_card_with_dictionary,
            validate_schema_dict,
        },
    },
    pack_inputs::read_snapshot_inputs,
};

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Validation(#[from] ValidationError),
    #[error(transparent)]
    Pack(#[from] tcg_pack::game_pack::PackError),
}

pub struct CompiledPack {
    pub identity: PackIdentity,
    pub bytes: AlignedVec,
    pub sha256: String,
    pub schema_sha256: String,
    pub card_count: usize,
    pub slots: Vec<CompiledSlot>,
}

pub struct CompiledSlot {
    pub card_id: String,
    pub gameplay_sha256: String,
    pub name: String,
    pub status: SlotStatus,
    /// Canonical source fragment. JSON syntax is a subset of YAML.
    pub ast_json: String,
    pub bytecode: Vec<u8>,
}

/// Inspect the same declaration lowering used for archives without constructing
/// a full pack. Each value is the canonical source fragment for that slot.
pub(crate) struct SlotInspector<'a>(lowering::LoweringDictionary<'a>);

impl<'a> SlotInspector<'a> {
    pub(crate) fn new(dictionary: &'a SchemaDict) -> Result<Self, CompileError> {
        Ok(Self(lowering::LoweringDictionary::new(dictionary)?))
    }

    pub(crate) fn executable(
        &self,
        card: &CardBehaviorIR,
    ) -> Result<BTreeMap<String, String>, CompileError> {
        Ok(lowering::lower_card(&self.0, card)?
            .into_iter()
            .filter(|slot| slot.status == SlotStatus::Executable)
            .map(|slot| (slot.name, slot.ast_json))
            .collect())
    }
}

pub fn build_pack(
    catalog: &Path,
    snapshot_id: &str,
    dictionary: &Path,
    inputs: &[&Path],
) -> Result<CompiledPack, CompileError> {
    let db = open_catalog_read_only(catalog)?;
    compile_pack_files(&db, snapshot_id, dictionary, inputs)
}

pub(super) fn compile_pack_files(
    db: &Connection,
    snapshot_id: &str,
    dictionary: &Path,
    inputs: &[&Path],
) -> Result<CompiledPack, CompileError> {
    let dict = parse_schema_dict(&fs::read_to_string(dictionary)?)
        .map_err(|error| CompileError::Invalid(format!("{}: {error}", dictionary.display())))?;
    let sources = source_paths(inputs)?
        .into_iter()
        .map(|path| {
            let ir = parse_card_behavior(&fs::read_to_string(&path)?)
                .map_err(|error| CompileError::Invalid(format!("{}: {error}", path.display())))?;
            Ok(ir)
        })
        .collect::<Result<Vec<_>, CompileError>>()?;
    compile_pack(db, snapshot_id, dict, sources)
}

/// 按与打包相同的顺序收集、去重 YAML 源文件，跳过目录中的符号链接。
pub fn source_paths(inputs: &[&Path]) -> Result<BTreeSet<PathBuf>, CompileError> {
    let mut paths = BTreeSet::new();
    for input in inputs {
        collect_sources(input, &mut paths)?;
    }
    Ok(paths)
}

fn collect_sources(path: &Path, output: &mut BTreeSet<PathBuf>) -> Result<(), CompileError> {
    let meta = fs::symlink_metadata(path)?;
    if meta.is_dir() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() || (file_type.is_file() && is_yaml(&entry.path())) {
                collect_sources(&entry.path(), output)?;
            }
        }
    } else if meta.is_file() && is_yaml(path) {
        output.insert(fs::canonicalize(path)?);
    } else {
        return Err(CompileError::Invalid(format!(
            "expected a YAML source or directory: {}",
            path.display()
        )));
    }
    Ok(())
}

fn is_yaml(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("yaml" | "yml")
    )
}

/// 以快照卡序和输入声明顺序编译。未提供源码的卡保留明确的未实现槽位。
pub fn compile_pack(
    db: &Connection,
    snapshot_id: &str,
    mut dict: SchemaDict,
    sources: Vec<CardBehaviorIR>,
) -> Result<CompiledPack, CompileError> {
    let snapshot = read_snapshot_inputs(db, snapshot_id)?;
    if snapshot.game_id != dict.game_id {
        return Err(CompileError::Invalid(format!(
            "SchemaDict game {:?} does not match snapshot game {:?}",
            dict.game_id, snapshot.game_id
        )));
    }
    let cards: BTreeSet<_> = snapshot
        .cards
        .iter()
        .map(|card| card.card_id.clone())
        .collect();
    if let Some(unknown) = dict.cards.difference(&cards).next() {
        return Err(CompileError::Invalid(format!(
            "SchemaDict card {unknown:?} is absent from the selected snapshot"
        )));
    }
    dict.cards = cards;
    validate_schema_dict(&dict)?;
    let schema_digest = Sha256::digest(serde_json::to_vec(&dict)?);
    let mut sources_by_card = BTreeMap::new();
    for source in sources {
        validate_card_with_dictionary(&dict, &source)?;
        let card_id = source.card.clone();
        if sources_by_card.insert(card_id.clone(), source).is_some() {
            return Err(CompileError::Invalid(format!(
                "duplicate card source {card_id:?}"
            )));
        }
    }

    let identity = PackIdentity {
        game_id: snapshot.game_id.clone(),
        snapshot_id: snapshot.snapshot_id.clone(),
        ir_abi_version: dict.ir_abi_version,
        dialect_abi_version: dict.dialect_abi_version,
    };
    let mut strings = StringTable::default();
    let (schema, mut cards, legality) = snapshot::compile_snapshot(&snapshot, &dict, &mut strings)?;
    let lowering_dict = lowering::LoweringDictionary::new(&dict)?;
    let mut bytecode = BytecodePool::default();
    let mut expressions = ExprNodePool::default();
    let mut slots = Vec::new();
    for (index, card) in snapshot.cards.iter().enumerate() {
        let first = bytecode.slots.len();
        let lowered = match sources_by_card.get(&card.card_id) {
            Some(source) => lowering::lower_card(&lowering_dict, source)?,
            None => vec![lowering::LoweredSlot {
                name: "unimplemented".into(),
                status: SlotStatus::Unimplemented,
                root: None,
                instructions: Vec::new(),
                nodes: Vec::new(),
                operands: Vec::new(),
                strings: Vec::new(),
                ast_json: "{}".into(),
            }],
        };
        for slot in lowered {
            if slot.name == "play" {
                cards[index].play_slot = Some(self::index(bytecode.slots.len())?);
            }
            slots.push(merge_slot(
                slot,
                card,
                schema_digest.into(),
                &mut strings,
                &mut bytecode,
                &mut expressions,
            )?);
        }
        cards[index].slots = span(first, bytecode.slots.len() - first)?;
    }
    let card_count = cards.len();
    let bytes = encode_pack(
        &identity,
        &GamePack {
            schema,
            cards,
            legality,
            bytecode,
            expressions,
            strings: strings.values,
        },
    )?;
    Ok(CompiledPack {
        identity,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
        schema_sha256: format!("{schema_digest:x}"),
        bytes,
        card_count,
        slots,
    })
}

/// 槽在 SQLite 中独立寻址。其字符串和池偏移从该槽起算。
#[derive(rkyv::Archive, rkyv::Serialize)]
struct SlotProgram {
    /// Identifies the frozen dictionary used by Symbol operands and dialect opcodes.
    schema_sha256: [u8; 32],
    root: Option<u32>,
    instructions: Vec<InstructionWord>,
    nodes: Vec<ExprNode>,
    operands: Vec<OperandCell>,
    strings: Vec<String>,
}

fn merge_slot(
    slot: lowering::LoweredSlot,
    card: &crate::pack_inputs::PackCard,
    schema_sha256: [u8; 32],
    strings: &mut StringTable,
    bytecode: &mut BytecodePool,
    expressions: &mut ExprNodePool,
) -> Result<CompiledSlot, CompileError> {
    let (kind, binding) = slot_identity(&slot.name, strings)?;
    let mut program = SlotProgram {
        schema_sha256,
        root: slot.root,
        instructions: slot.instructions,
        nodes: slot.nodes,
        operands: slot.operands,
        strings: slot.strings,
    };
    let archived = rkyv::to_bytes::<rancor::Error>(&program)
        .map_err(|error| CompileError::Invalid(error.to_string()))?;
    let local = program
        .strings
        .iter()
        .map(|text| strings.intern(text))
        .collect::<Result<Vec<_>, _>>()?;
    for operand in &mut program.operands {
        if let CellValue::String(id) = &mut operand.value {
            *id = local[*id as usize];
        }
    }
    bytecode.slots.push(SlotDef {
        name: strings.intern(&slot.name)?,
        kind,
        binding,
        status: slot.status,
        root: program.root,
        instructions: span(bytecode.instructions.len(), program.instructions.len())?,
        nodes: span(expressions.nodes.len(), program.nodes.len())?,
        operands: span(expressions.operands.len(), program.operands.len())?,
    });
    bytecode.instructions.append(&mut program.instructions);
    expressions.nodes.append(&mut program.nodes);
    expressions.operands.append(&mut program.operands);
    Ok(CompiledSlot {
        card_id: card.card_id.clone(),
        gameplay_sha256: card.gameplay_sha256.clone(),
        name: slot.name,
        status: slot.status,
        ast_json: slot.ast_json,
        bytecode: archived.to_vec(),
    })
}

fn slot_identity(
    name: &str,
    strings: &mut StringTable,
) -> Result<(SlotKind, Option<u32>), CompileError> {
    let Some((prefix, binding)) = name.split_once(':') else {
        let kind = if name == "play" {
            SlotKind::Play
        } else {
            SlotKind::Base
        };
        return Ok((kind, None));
    };
    let kind = match prefix {
        "static" => SlotKind::StaticAbility,
        "replacement" => SlotKind::Replacement,
        "effect" => SlotKind::Effect,
        "subroutine" => SlotKind::Subroutine,
        _ => {
            return Err(CompileError::Invalid(format!(
                "unknown slot role {prefix:?}"
            )));
        }
    };
    Ok((kind, Some(strings.intern(binding)?)))
}

#[derive(Default)]
pub(super) struct StringTable {
    ids: HashMap<String, u32>,
    values: Vec<String>,
}

impl StringTable {
    fn intern(&mut self, text: &str) -> Result<u32, CompileError> {
        if let Some(id) = self.ids.get(text) {
            return Ok(*id);
        }
        let id = index(self.values.len())?;
        self.ids.insert(text.to_owned(), id);
        self.values.push(text.to_owned());
        Ok(id)
    }
}

fn index(value: usize) -> Result<u32, CompileError> {
    u32::try_from(value).map_err(|_| CompileError::Invalid("pack index exceeds u32".into()))
}

fn span(start: usize, len: usize) -> Result<Span, CompileError> {
    start
        .checked_add(len)
        .map(index)
        .transpose()?
        .ok_or_else(|| CompileError::Invalid("pack span length overflow".into()))?;
    Ok(Span {
        start: index(start)?,
        len: index(len)?,
    })
}

/// 发布独立只读包。已有等同产物可重用，异内容或非普通文件报错。
pub fn write_pack(path: &Path, bytes: &[u8]) -> Result<(), CompileError> {
    match fs::symlink_metadata(path) {
        Ok(_) => return check_existing(path, bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let directory = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let mut staged = tempfile::NamedTempFile::new_in(directory.unwrap_or_else(|| Path::new(".")))?;
    staged.write_all(bytes)?;
    staged.as_file().sync_all()?;
    match staged.persist_noclobber(path) {
        Ok(_) => Ok(()),
        Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
            check_existing(path, bytes)
        }
        Err(error) => Err(error.error.into()),
    }
}

fn check_existing(path: &Path, bytes: &[u8]) -> Result<(), CompileError> {
    if fs::symlink_metadata(path)?.is_file() && fs::read(path)? == bytes {
        return Ok(());
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, path.display().to_string()).into())
}
