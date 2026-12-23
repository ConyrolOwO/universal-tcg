//! 归档规则包的数据结构。所有跨表引用均使用紧凑整数。

mod container;

use rkyv::{Archive, Deserialize, Serialize};

pub use container::{
    PACK_ALIGNMENT, PACK_FORMAT_VERSION, PACK_HEADER_LEN, PackBytes, PackError, PackHeader,
    PackIdentity, PackView, encode_pack, read_header, read_pack, read_verified_pack,
};

/// 规范化字段名与表达式标签所用的 FNV-1a 指纹。
#[inline(always)]
pub const fn symbol_tag(name: &str) -> u32 {
    let mut tag = 0x811c_9dc5u32;
    let bytes = name.as_bytes();
    let mut position = 0;
    while position < bytes.len() {
        tag = (tag ^ bytes[position] as u32).wrapping_mul(0x0100_0193);
        position += 1;
    }
    tag
}

/// 同一连续表内的零基起点与元素数量。空跨度不引用表项。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct Span {
    pub start: u32,
    pub len: u32,
}

/// 规则包主体。bytecode 与 expressions 合为第五个逻辑分块。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Default, Eq, PartialEq)]
pub struct GamePack {
    pub schema: PackSchemaDict,
    pub cards: Vec<CardDef>,
    pub legality: FormatLegalityTable,
    pub bytecode: BytecodePool,
    pub expressions: ExprNodePool,
    pub strings: Vec<String>,
}

/// 模式字典。Symbol 操作数使用这个数组的下标。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Default, Eq, PartialEq)]
pub struct PackSchemaDict {
    pub symbols: Vec<SchemaSymbol>,
}

/// kind 与 name 是全局字符串下标，id 在 kind 对应的命名空间内有效。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct SchemaSymbol {
    pub kind: u32,
    pub name: u32,
    pub id: u32,
    pub arg_kinds: Vec<u8>,
}

/// 方言立即数签名中的稳定判别值。
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(u8)]
pub enum SchemaArgKind {
    Int = 1,
    Bool = 2,
    Text = 3,
    Card = 4,
    Zone = 5,
    Stat = 6,
    Trait = 7,
    Keyword = 8,
    Resource = 9,
    Event = 10,
}

/// 卡牌定义在 cards 数组中的位置就是 CardDefId。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct CardDef {
    pub card_id: u32,
    pub name: u32,
    /// 同名构筑组标识，使用快照所选玩法修订中的规范名称。
    pub name_key: u32,
    pub layout: u32,
    pub gameplay_sha256: [u8; 32],
    pub payload_schema: u32,
    pub payload_root: u32,
    pub payload: ExprNodePool,
    pub base_stats: Vec<BaseStat>,
    pub keyword_mask: Vec<u64>,
    pub card_type_mask: Vec<u64>,
    pub play_slot: Option<u32>,
    pub slots: Span,
}

/// stat_id 是属性命名空间的编号，与模式字典同一命名空间。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct BaseStat {
    pub stat_id: u32,
    pub value: BaseStatValue,
}

/// 动态属性以卡牌局部 payload 节点表达，浮点数保留 IEEE 754 位模式。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub enum BaseStatValue {
    Int(i64),
    Unsigned(u64),
    FloatBits(u64),
    Dynamic(u32),
}

/// 冻结的构筑规则与逐卡合法状态。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Default, Eq, PartialEq)]
pub struct FormatLegalityTable {
    pub region: Option<u32>,
    pub format: Option<u32>,
    pub event: Option<u32>,
    pub deck_sections: Vec<DeckSectionRule>,
    pub default_copy_limit: Option<u16>,
    pub constraints_root: Option<u32>,
    pub constraints: ExprNodePool,
    pub cards: Vec<CardLegality>,
}

/// 构筑分区的名称与张数范围，名称使用全局字符串下标。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct DeckSectionRule {
    pub name: u32,
    pub min: u16,
    pub max: Option<u16>,
}

/// cards 数组与 CardDefId 对齐。exception 指向对应卡牌的局部 payload 节点。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct CardLegality {
    pub status: LegalityStatus,
    pub copy_limit: Option<u16>,
    pub exception: Option<u32>,
}

#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub enum LegalityStatus {
    Legal,
    Limited1,
    Limited2,
    Banned,
    NotLegal,
    Unreleased,
    Unknown,
}

/// 指令与牌效槽位使用共享连续表。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Default, Eq, PartialEq)]
pub struct BytecodePool {
    pub instructions: Vec<InstructionWord>,
    pub slots: Vec<SlotDef>,
}

/// 卡牌 payload、构筑参数及全局表达式均可使用的节点与字段池。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Default, Eq, PartialEq)]
pub struct ExprNodePool {
    pub nodes: Vec<ExprNode>,
    pub operands: Vec<OperandCell>,
}

/// 表达式字段的连续范围位于对应表达式池的 operands 表。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub struct InstructionWord {
    pub opcode: u16,
    pub fields: Span,
}

/// IR 指令集的稳定操作码。
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(u16)]
pub enum Opcode {
    Bind = 1,
    EmitIntent = 2,
    ReplaceOriginal = 3,
    SelectCards = 4,
    ChooseMode = 5,
    AllocateBudget = 6,
    OfferPlay = 7,
    Branch = 8,
    ForEach = 9,
    RetargetChainItem = 10,
    RegisterDelayedTrigger = 11,
    EmitReflexiveTrigger = 12,
    CallSubroutine = 13,
    Return = 14,
    DialectOp = 15,
}

/// 节点标签由编译器映射到表达式种类或 PayloadTag。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub struct ExprNode {
    pub tag: u32,
    pub fields: Span,
}

/// 无 IR 判别号的通用结构和单值包装。
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(u32)]
pub enum PayloadTag {
    Object = 1,
    Value = 2,
}

/// 指令和表达式字段的 key 使用 symbol_tag，通用 payload 对象的 key 使用字符串表下标。
/// 列表元素和单值包装的 key 不参与解释。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub struct OperandCell {
    pub key: u32,
    pub value: CellValue,
}

/// 根据值的种类区分整数字面量、全局索引、局部索引与连续列表。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub enum CellValue {
    Null,
    Bool(bool),
    Int(i64),
    Unsigned(u64),
    FloatBits(u64),
    String(u32),
    Symbol(u32),
    Node(u32),
    Instruction(u32),
    List(Span),
}

/// 一个槽位在共享字节码和表达式池中的数据范围。
///
/// 以下三个跨度的起点是全局下标。槽内的 `root`、指令、节点、字段与列表
/// 用各自跨度的起点作为基址。`String` 和 `Symbol` 使用全局下标。
#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub struct SlotDef {
    pub name: u32,
    pub kind: SlotKind,
    /// ID of the declaration before the slot's namespace prefix was added.
    pub binding: Option<u32>,
    pub status: SlotStatus,
    pub root: Option<u32>,
    pub instructions: Span,
    pub nodes: Span,
    pub operands: Span,
}

#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub enum SlotKind {
    Base,
    Play,
    StaticAbility,
    Replacement,
    Effect,
    Subroutine,
}

#[derive(Archive, Serialize, Deserialize, Debug, Clone, Copy, Eq, PartialEq)]
pub enum SlotStatus {
    BaseRules,
    Executable,
    Unimplemented,
}
