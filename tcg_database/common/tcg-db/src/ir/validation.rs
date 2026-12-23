//! 静态检查语法有效的牌效源码与对应游戏的 SchemaDict。

mod declarations;
mod expressions;
mod instructions;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::{CardBehaviorIR, declarations::Subroutine, instructions::RegisterType};

/// 冻结包使用的游戏符号、基础属性来源与方言签名。
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaDict {
    pub game_id: String,
    pub ir_abi_version: u16,
    pub dialect_abi_version: u16,
    #[serde(default)]
    pub zones: BTreeSet<String>,
    #[serde(default)]
    pub keywords: BTreeSet<String>,
    #[serde(default)]
    pub traits: BTreeSet<String>,
    #[serde(default)]
    pub card_types: BTreeSet<String>,
    #[serde(default)]
    pub timings: BTreeSet<String>,
    #[serde(default)]
    pub events: BTreeSet<String>,
    #[serde(default)]
    pub resources: BTreeSet<String>,
    #[serde(default)]
    pub relations: BTreeSet<String>,
    #[serde(default)]
    pub counters: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub metrics: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub histories: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub play_facts: BTreeSet<String>,
    #[serde(default)]
    pub actions: BTreeSet<String>,
    #[serde(default)]
    pub intents: BTreeSet<String>,
    #[serde(default)]
    pub cards: BTreeSet<String>,
    #[serde(default)]
    pub stats: BTreeMap<String, StatDef>,
    #[serde(default)]
    pub layers: Vec<String>,
    #[serde(default)]
    pub dialect_ops: BTreeMap<String, DialectOpDefinition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack_projection: Option<PackProjection>,
}

/// 从玩法载荷与赛制记录显式选出运行包使用的资料。
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PackProjection {
    #[serde(default)]
    pub keyword_mask: Option<SymbolListProjection>,
    #[serde(default)]
    pub card_type_mask: Option<SymbolListProjection>,
    #[serde(default)]
    pub deck_sections: BTreeMap<String, DeckSectionProjection>,
    #[serde(default)]
    pub default_copy_limit: Option<u16>,
    #[serde(default)]
    pub default_copy_limit_pointer: Option<String>,
    /// 输出字段名到快照赛制记录中值的 JSON Pointer。
    #[serde(default)]
    pub format_constraints: BTreeMap<String, String>,
    /// 启用快照对应规则集声明的附加校验。
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub format_flags: BTreeSet<String>,
    #[serde(default)]
    pub card_exception_pointer: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SymbolListProjection {
    pub payload_pointer: String,
    /// The payload pointer selects a single string symbol instead of an array.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scalar: bool,
    /// 数组成员为对象时，使用此指针从每项读取字典名称。
    #[serde(default)]
    pub item_pointer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude: Option<SymbolExclusions>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum SymbolExclusions {
    One(SymbolExclusion),
    Many(Vec<SymbolExclusion>),
}

impl SymbolExclusions {
    fn rules(&self) -> &[SymbolExclusion] {
        match self {
            Self::One(rule) => std::slice::from_ref(rule),
            Self::Many(rules) => rules,
        }
    }
}

/// Names mentioned by a definition that are inapplicable to its source type.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SymbolExclusion {
    pub payload_pointer: String,
    pub equals: serde_json::Value,
    pub names: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub card_ids: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_matches: Option<ProjectionMatch>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionMatch {
    pub pointer: String,
    pub equals: serde_json::Value,
}

impl SymbolListProjection {
    pub(crate) fn excludes(
        &self,
        card_id: &str,
        payload: &serde_json::Value,
        item: &serde_json::Value,
        name: &str,
    ) -> bool {
        self.exclude.as_ref().is_some_and(|exclusions| {
            exclusions.rules().iter().any(|excluded| {
                excluded.names.contains(name)
                    && (excluded.card_ids.is_empty() || excluded.card_ids.contains(card_id))
                    && payload.pointer(&excluded.payload_pointer) == Some(&excluded.equals)
                    && excluded.item_matches.as_ref().is_none_or(|condition| {
                        item.pointer(&condition.pointer) == Some(&condition.equals)
                    })
            })
        })
    }
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeckSectionProjection {
    #[serde(default)]
    pub min: Option<u16>,
    #[serde(default)]
    pub max: Option<u16>,
    #[serde(default)]
    pub min_pointer: Option<String>,
    #[serde(default)]
    pub max_pointer: Option<String>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StatDef {
    /// 基础属性位于快照玩法修订的 JSON Pointer。
    #[serde(default)]
    pub payload_pointer: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DialectOpDefinition {
    pub id: u16,
    #[serde(default)]
    pub args: Vec<ImmediateKind>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImmediateKind {
    Int,
    Bool,
    Text,
    Card,
    Zone,
    Stat,
    Trait,
    Keyword,
    Resource,
    Event,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ValidationError(String);

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ValidationError {}

type Check<T = ()> = Result<T, ValidationError>;

fn invalid(message: impl Into<String>) -> ValidationError {
    ValidationError(message.into())
}

pub fn parse_schema_dict(yaml: &str) -> Result<SchemaDict, serde_saphyr::Error> {
    serde_saphyr::from_str(yaml)
}

/// 校验游戏字典自身的标识和编号。
pub fn validate_schema_dict(dict: &SchemaDict) -> Result<(), ValidationError> {
    require_name(&dict.game_id, "game_id")?;
    if dict.ir_abi_version == 0 || dict.dialect_abi_version == 0 {
        return Err(invalid("the IR and dialect ABI versions must be nonzero"));
    }
    if dict.play_facts.len() > u64::BITS as usize {
        return Err(invalid("too many play facts for the receipt bitset"));
    }
    for symbols in [
        &dict.zones,
        &dict.keywords,
        &dict.traits,
        &dict.card_types,
        &dict.timings,
        &dict.events,
        &dict.resources,
        &dict.relations,
        &dict.counters,
        &dict.metrics,
        &dict.histories,
        &dict.play_facts,
        &dict.actions,
        &dict.intents,
        &dict.cards,
    ] {
        for name in symbols {
            require_name(name, "SchemaDict symbol")?;
        }
    }
    let mut layers = BTreeSet::new();
    for layer in &dict.layers {
        require_name(layer, "layer")?;
        if !layers.insert(layer) {
            return Err(invalid(format!("duplicate layer {layer:?}")));
        }
    }
    for (stat, definition) in &dict.stats {
        require_name(stat, "stat")?;
        if let Some(pointer) = &definition.payload_pointer
            && (!pointer.starts_with('/')
                || pointer
                    .split('~')
                    .skip(1)
                    .any(|suffix| !suffix.starts_with(['0', '1'])))
        {
            return Err(invalid(format!(
                "invalid gameplay pointer for stat {stat:?}"
            )));
        }
    }
    let mut ids = BTreeMap::new();
    for (name, op) in &dict.dialect_ops {
        require_name(name, "DialectOp")?;
        if let Some(prior) = ids.insert(op.id, name) {
            return Err(invalid(format!(
                "DialectOp {name:?} and {prior:?} both use id {}",
                op.id
            )));
        }
    }
    if let Some(projection) = &dict.pack_projection {
        validate_pack_projection(projection, dict)?;
    }
    Ok(())
}

fn validate_pack_projection(projection: &PackProjection, dict: &SchemaDict) -> Check {
    for (mask, names) in [
        (projection.keyword_mask.as_ref(), &dict.keywords),
        (projection.card_type_mask.as_ref(), &dict.card_types),
    ] {
        let Some(mask) = mask else {
            continue;
        };
        require_projection_pointer(&mask.payload_pointer)?;
        if let Some(pointer) = &mask.item_pointer {
            if mask.scalar {
                return Err(invalid("a scalar mask cannot use an array item pointer"));
            }
            require_projection_pointer(pointer)?;
        }
        if let Some(exclusions) = &mask.exclude {
            for excluded in exclusions.rules() {
                require_projection_pointer(&excluded.payload_pointer)?;
                if excluded.names.is_empty() || !excluded.names.is_subset(names) {
                    return Err(invalid("mask exclusion must name known dictionary symbols"));
                }
                for card_id in &excluded.card_ids {
                    require_name(card_id, "mask exclusion card")?;
                }
                if let Some(condition) = &excluded.item_matches {
                    require_projection_pointer(&condition.pointer)?;
                }
            }
        }
    }
    for (name, section) in &projection.deck_sections {
        require_name(name, "deck section")?;
        if let (Some(min), Some(max)) = (section.min, section.max)
            && min > max
        {
            return Err(invalid(format!("invalid deck section limits for {name:?}")));
        }
        for pointer in [&section.min_pointer, &section.max_pointer]
            .into_iter()
            .flatten()
        {
            require_projection_pointer(pointer)?;
        }
    }
    for (name, pointer) in &projection.format_constraints {
        require_name(name, "format constraint")?;
        require_projection_pointer(pointer)?;
    }
    for name in &projection.format_flags {
        require_name(name, "format constraint flag")?;
        if projection.format_constraints.contains_key(name) {
            return Err(invalid(format!("duplicate format constraint {name:?}")));
        }
    }
    for pointer in [
        &projection.default_copy_limit_pointer,
        &projection.card_exception_pointer,
    ]
    .into_iter()
    .flatten()
    {
        require_projection_pointer(pointer)?;
    }
    if projection.default_copy_limit == Some(0) {
        return Err(invalid("default copy limit must be positive"));
    }
    Ok(())
}

fn require_projection_pointer(pointer: &str) -> Check {
    if !pointer.starts_with('/')
        || pointer
            .split('~')
            .skip(1)
            .any(|suffix| !suffix.starts_with(['0', '1']))
    {
        return Err(invalid(format!(
            "invalid pack projection pointer {pointer:?}"
        )));
    }
    Ok(())
}

/// 校验单张牌的声明、表达式、结算指令和子程序调用图。
pub fn validate_card_ir(dict: &SchemaDict, card: &CardBehaviorIR) -> Result<(), ValidationError> {
    validate_schema_dict(dict)?;
    validate_card_with_dictionary(dict, card)
}

pub(crate) fn validate_card_with_dictionary(dict: &SchemaDict, card: &CardBehaviorIR) -> Check {
    check_card(dict, card).map_err(|error| invalid(format!("card {:?}: {error}", card.card)))
}

fn check_card(dict: &SchemaDict, card: &CardBehaviorIR) -> Check {
    let mut ctx = Context {
        dict,
        subroutines: BTreeMap::new(),
        activated_effects: card
            .effects
            .iter()
            .filter_map(|effect| match effect {
                super::declarations::Effect::Activated { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect(),
        registered_replacements: card
            .replacements
            .iter()
            .filter(|rule| rule.requires_registration)
            .map(|rule| rule.id.as_str())
            .collect(),
    };
    ctx.require("card", &card.card)?;
    for subroutine in &card.subroutines {
        require_name(&subroutine.id, "subroutine")?;
        if ctx.subroutines.insert(&subroutine.id, subroutine).is_some() {
            return Err(invalid(format!("duplicate subroutine {:?}", subroutine.id)));
        }
    }
    declarations::check_card(&ctx, card)?;
    check_call_graph(&ctx)
}

fn check_call_graph(ctx: &Context<'_>) -> Check {
    let mut outgoing_counts = BTreeMap::new();
    let mut callers = BTreeMap::<_, Vec<_>>::new();
    let mut leaves = Vec::new();
    for (&name, subroutine) in &ctx.subroutines {
        let mut calls = BTreeSet::new();
        instructions::calls(&subroutine.body, &mut calls);
        outgoing_counts.insert(name, calls.len());
        if calls.is_empty() {
            leaves.push(name);
        }
        for callee in calls {
            if !ctx.subroutines.contains_key(callee.as_str()) {
                return Err(invalid(format!("undeclared subroutine {callee:?}")));
            }
            callers.entry(callee).or_default().push(name);
        }
    }
    while let Some(leaf) = leaves.pop() {
        outgoing_counts.remove(leaf);
        if let Some(dependents) = callers.get(leaf) {
            for dependent in dependents {
                let count = outgoing_counts
                    .get_mut(dependent)
                    .expect("a dependent still has an outgoing edge");
                *count -= 1;
                if *count == 0 {
                    leaves.push(dependent);
                }
            }
        }
    }
    if let Some((name, _)) = outgoing_counts.first_key_value() {
        return Err(invalid(format!(
            "cyclic subroutine calls reachable from {name:?}"
        )));
    }
    Ok(())
}

fn require_name(name: &str, kind: &str) -> Check {
    if name.is_empty() || name.trim() != name {
        return Err(invalid(format!("invalid {kind} name {name:?}")));
    }
    Ok(())
}

struct Context<'a> {
    pub dict: &'a SchemaDict,
    pub subroutines: BTreeMap<&'a str, &'a Subroutine>,
    pub activated_effects: BTreeSet<&'a str>,
    pub registered_replacements: BTreeSet<&'a str>,
}

impl Context<'_> {
    fn require(&self, kind: &str, id: &str) -> Check {
        let present = match kind {
            "zone" => self.dict.zones.contains(id),
            "keyword" => self.dict.keywords.contains(id),
            "trait" => self.dict.traits.contains(id),
            "card_type" => self.dict.card_types.contains(id),
            "timing" => self.dict.timings.contains(id),
            "event" => self.dict.events.contains(id),
            "resource" => self.dict.resources.contains(id),
            "relation" => self.dict.relations.contains(id),
            "counter" => self.dict.counters.contains(id),
            "metric" => self.dict.metrics.contains(id),
            "history" => self.dict.histories.contains(id),
            "play_fact" => self.dict.play_facts.contains(id),
            "action" => self.dict.actions.contains(id),
            "intent" => self.dict.intents.contains(id),
            "card" => self.dict.cards.contains(id),
            "stat" => self.dict.stats.contains_key(id),
            "layer" => self.dict.layers.iter().any(|layer| layer == id),
            "dialect_op" => self.dict.dialect_ops.contains_key(id),
            _ => return Err(invalid(format!("unknown SchemaDict namespace {kind:?}"))),
        };
        if !present {
            return Err(invalid(format!("unknown {kind} {id:?} in SchemaDict")));
        }
        Ok(())
    }
}

#[derive(Clone, Default)]
struct Scope {
    pub regs: BTreeMap<String, RegisterType>,
    pub inputs: BTreeMap<String, RegisterType>,
    pub targets: BTreeMap<String, [u16; 2]>,
    pub candidate: bool,
    pub replacement: bool,
    pub inside_subroutine: bool,
    pub return_type: Option<RegisterType>,
}

impl Scope {
    fn register(&self, name: &str, ty: RegisterType) -> Check {
        check_binding(&self.regs, "register", name, ty)
    }

    fn input(&self, name: &str, ty: RegisterType) -> Check {
        check_binding(&self.inputs, "input", name, ty)
    }

    fn target(&self, name: &str, singular: bool) -> Check {
        let [_, max] = self
            .targets
            .get(name)
            .ok_or_else(|| invalid(format!("undeclared target {name:?}")))?;
        if singular && *max > 1 {
            return Err(invalid(format!(
                "target {name:?} can contain multiple entities"
            )));
        }
        Ok(())
    }

    fn bind_register(&mut self, name: &str, ty: RegisterType) -> Check {
        require_name(name, "register")?;
        if self.regs.contains_key(name) {
            return self.register(name, ty);
        }
        self.regs.insert(name.into(), ty);
        Ok(())
    }

    fn bind_target(&mut self, name: &str, count: [u16; 2]) -> Check {
        require_name(name, "target")?;
        if count[0] > count[1] || count[1] == 0 {
            return Err(invalid(format!("invalid target count for {name:?}")));
        }
        if self.targets.insert(name.into(), count).is_some() {
            return Err(invalid(format!("duplicate target {name:?}")));
        }
        Ok(())
    }
}

fn check_binding(
    bindings: &BTreeMap<String, RegisterType>,
    kind: &str,
    name: &str,
    expected: RegisterType,
) -> Check {
    let actual = bindings
        .get(name)
        .ok_or_else(|| invalid(format!("undeclared {kind} {name:?}")))?;
    if *actual != expected {
        return Err(invalid(format!(
            "{kind} {name:?} has type {actual:?}, expected {expected:?}"
        )));
    }
    Ok(())
}
