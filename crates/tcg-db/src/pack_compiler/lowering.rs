//! Lower each source declaration into a self-contained pool of numeric records.

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use serde::Serialize;
use serde_json::{Map, Value};
use tcg_pack::game_pack::{
    CellValue, ExprNode, InstructionWord, Opcode, OperandCell, SchemaArgKind, SlotStatus, Span,
    symbol_tag,
};

use crate::ir::{
    CardBehaviorIR,
    declarations::Effect,
    validation::{DialectOpDefinition, ImmediateKind, SchemaDict, StatDef},
};

use super::CompileError;

pub(super) struct LoweredSlot {
    pub name: String,
    pub status: SlotStatus,
    pub root: Option<u32>,
    pub instructions: Vec<InstructionWord>,
    pub nodes: Vec<ExprNode>,
    pub operands: Vec<OperandCell>,
    pub strings: Vec<String>,
    pub ast_json: String,
}

pub(super) fn lower_card(
    dict: &LoweringDictionary<'_>,
    card: &CardBehaviorIR,
) -> Result<Vec<LoweredSlot>, CompileError> {
    let mut tags = BTreeMap::new();
    let mut slots = Vec::new();

    if let Some(play) = &card.play {
        slots.push(lower_slot(
            dict,
            &mut tags,
            "play".into(),
            "play_spec",
            play,
        )?);
    }
    for ability in &card.static_abilities {
        slots.push(lower_slot(
            dict,
            &mut tags,
            format!("static:{}", ability.id),
            "static_ability",
            ability,
        )?);
    }
    for replacement in &card.replacements {
        slots.push(lower_slot(
            dict,
            &mut tags,
            format!("replacement:{}", replacement.id),
            "replacement",
            replacement,
        )?);
    }
    for effect in &card.effects {
        let id = match effect {
            Effect::Resolve { id, .. }
            | Effect::ResolveWithPlayerTarget { id, .. }
            | Effect::Triggered { id, .. }
            | Effect::Activated { id, .. } => id,
        };
        slots.push(lower_slot(
            dict,
            &mut tags,
            format!("effect:{id}"),
            "effect",
            effect,
        )?);
    }
    for subroutine in &card.subroutines {
        slots.push(lower_slot(
            dict,
            &mut tags,
            format!("subroutine:{}", subroutine.id),
            "subroutine",
            subroutine,
        )?);
    }

    if slots.is_empty() {
        slots.push(LoweredSlot {
            name: "base".into(),
            status: SlotStatus::BaseRules,
            root: None,
            instructions: Vec::new(),
            nodes: Vec::new(),
            operands: Vec::new(),
            strings: Vec::new(),
            ast_json: "{}".into(),
        });
    }
    Ok(slots)
}

fn lower_slot(
    dict: &LoweringDictionary<'_>,
    tags: &mut BTreeMap<u32, String>,
    name: String,
    root_tag: &str,
    declaration: &impl Serialize,
) -> Result<LoweredSlot, CompileError> {
    let mut value = serde_json::to_value(declaration)?;
    let ast_json = serde_json::to_string(&value)?;
    fold_constants(&mut value);

    let mut builder = SlotBuilder {
        dict,
        tags,
        string_ids: BTreeMap::new(),
        slot: LoweredSlot {
            name,
            status: SlotStatus::Executable,
            root: None,
            instructions: Vec::new(),
            nodes: Vec::new(),
            operands: Vec::new(),
            strings: Vec::new(),
            ast_json,
        },
    };
    let CellValue::Node(root) = builder.value(&value, root_tag, None)? else {
        return Err(invalid("a slot declaration must have an expression root"));
    };
    builder.slot.root = Some(root);
    Ok(builder.slot)
}

struct SlotBuilder<'a, 'dict> {
    dict: &'a LoweringDictionary<'dict>,
    tags: &'a mut BTreeMap<u32, String>,
    string_ids: BTreeMap<String, u32>,
    slot: LoweredSlot,
}

impl SlotBuilder<'_, '_> {
    fn tag(&mut self, name: &str) -> Result<u32, CompileError> {
        let tag = symbol_tag(name);
        if tag == 0 {
            return Err(invalid(format!("reserved IR tag for {name:?}")));
        }
        match self.tags.entry(tag) {
            Entry::Vacant(entry) => {
                entry.insert(name.into());
            }
            Entry::Occupied(entry) if entry.get() != name => {
                return Err(invalid(format!(
                    "IR tag collision between {:?} and {name:?}",
                    entry.get()
                )));
            }
            Entry::Occupied(_) => {}
        }
        Ok(tag)
    }

    fn string(&mut self, name: &str) -> Result<CellValue, CompileError> {
        if let Some(&id) = self.string_ids.get(name) {
            return Ok(CellValue::String(id));
        }
        let id = index(self.slot.strings.len())?;
        let name = name.to_owned();
        self.string_ids.insert(name.clone(), id);
        self.slot.strings.push(name);
        Ok(CellValue::String(id))
    }

    fn add_fields(&mut self, fields: Vec<OperandCell>) -> Result<Span, CompileError> {
        let start = index(self.slot.operands.len())?;
        let len = index(fields.len())?;
        start
            .checked_add(len)
            .ok_or_else(|| invalid("slot operand pool exceeds u32"))?;
        self.slot.operands.extend(fields);
        Ok(Span { start, len })
    }

    fn value(
        &mut self,
        value: &Value,
        field: &str,
        variant: Option<&str>,
    ) -> Result<CellValue, CompileError> {
        Ok(match value {
            Value::Null => CellValue::Null,
            Value::Bool(value) => CellValue::Bool(*value),
            Value::Number(value) => {
                if matches!(
                    field,
                    "count"
                        | "max_repetitions"
                        | "extra_mode_selections"
                        | "extra_resolutions"
                        | "minimum"
                        | "maximum"
                        | "floor"
                        | "ordinal"
                ) {
                    CellValue::Unsigned(value.as_u64().ok_or_else(|| {
                        invalid(format!("expected an unsigned integer in {field}"))
                    })?)
                } else if let Some(value) = value.as_i64() {
                    CellValue::Int(value)
                } else if let Some(value) = value.as_u64() {
                    CellValue::Unsigned(value)
                } else {
                    return Err(invalid("floating-point numbers are absent from the IR ABI"));
                }
            }
            Value::String(value) => return self.text(field, variant, value),
            Value::Object(fields) => return self.object(field, fields),
            Value::Array(items) => {
                let mut cells = Vec::with_capacity(items.len());
                for item in items {
                    cells.push(OperandCell {
                        key: 0,
                        value: self.value(item, field, variant)?,
                    });
                }
                CellValue::List(self.add_fields(cells)?)
            }
        })
    }

    fn text(
        &mut self,
        field: &str,
        variant: Option<&str>,
        value: &str,
    ) -> Result<CellValue, CompileError> {
        if field == "op_id" {
            let definition = self
                .dict
                .source
                .dialect_ops
                .get(value)
                .ok_or_else(|| invalid(format!("unknown dialect op {value:?}")))?;
            return Ok(CellValue::Unsigned(u64::from(definition.id)));
        }
        if let Some(namespace) = symbol_namespace(field, variant) {
            return Ok(CellValue::Symbol(self.dict.symbol(namespace, value)?));
        }

        match field {
            "register_type" | "return_type" | "visibility" | "position" | "reason"
            | "orientation" | "entry_orientation" | "target_scope" | "kinds" => {
                Ok(CellValue::Unsigned(u64::from(self.tag(value)?)))
            }
            _ => self.string(value),
        }
    }

    fn object(
        &mut self,
        field: &str,
        object: &Map<String, Value>,
    ) -> Result<CellValue, CompileError> {
        // The pool keeps typed discriminants and field tags. Untagged structs
        // use their enclosing field or the stable declaration name at a root.
        let op = object.get("op").and_then(Value::as_str);
        let kind = object.get("kind").and_then(Value::as_str);
        let mut cells = Vec::with_capacity(object.len());
        for (key, value) in object {
            if (key == "op" && op.is_some()) || (key == "kind" && kind.is_some()) {
                continue;
            }
            cells.push(OperandCell {
                key: self.tag(key)?,
                value: self.value(value, key, kind)?,
            });
        }
        let fields = self.add_fields(cells)?;
        if let Some(op) = op {
            let id = index(self.slot.instructions.len())?;
            self.slot.instructions.push(InstructionWord {
                opcode: opcode(op)? as u16,
                fields,
            });
            return Ok(CellValue::Instruction(id));
        }
        let id = index(self.slot.nodes.len())?;
        let tag = self.tag(kind.unwrap_or(field))?;
        self.slot.nodes.push(ExprNode { tag, fields });
        Ok(CellValue::Node(id))
    }
}

fn opcode(op: &str) -> Result<Opcode, CompileError> {
    Ok(match op {
        "bind" => Opcode::Bind,
        "emit_intent" => Opcode::EmitIntent,
        "replace_original" => Opcode::ReplaceOriginal,
        "select_cards" => Opcode::SelectCards,
        "choose_mode" => Opcode::ChooseMode,
        "allocate_budget" => Opcode::AllocateBudget,
        "offer_play" => Opcode::OfferPlay,
        "branch" => Opcode::Branch,
        "for_each" => Opcode::ForEach,
        "retarget_chain_item" => Opcode::RetargetChainItem,
        "register_delayed_trigger" => Opcode::RegisterDelayedTrigger,
        "emit_reflexive_trigger" => Opcode::EmitReflexiveTrigger,
        "call_subroutine" => Opcode::CallSubroutine,
        "return" => Opcode::Return,
        "dialect_op" => Opcode::DialectOp,
        _ => return Err(invalid(format!("missing bytecode opcode for {op:?}"))),
    })
}

fn symbol_namespace(field: &str, variant: Option<&str>) -> Option<&'static str> {
    match field {
        "active_zones"
        | "origin_zones"
        | "public_zones"
        | "target_controller_zones"
        | "opponent_zone_kind"
        | "zone"
        | "zone_kind"
        | "private_zone"
        | "locked_zone"
        | "origin_zone"
        | "excluded_origin_zone"
        | "origin_kind"
        | "owner_zone" => Some("zone"),
        "stat" => Some("stat"),
        "left" | "right" if variant == Some("swap_stats") => Some("stat"),
        "trait_id" | "trait_name" => Some("trait"),
        "card_type" | "card_types" | "source_card_type" | "actor_object_type" => Some("card_type"),
        "token_card" => Some("card"),
        "card" if variant == Some("card_identity") => Some("card"),
        "keyword" => Some("keyword"),
        "timing" => Some("timing"),
        "event" => Some("event"),
        "resource" | "resources" => Some("resource"),
        "relation" => Some("relation"),
        "counter" => Some("counter"),
        "metric" => Some("metric"),
        "history" => Some("history"),
        "required_facts" => Some("play_fact"),
        "action" => Some("action"),
        "intent" => Some("intent"),
        "layer" => Some("layer"),
        "id" => match variant {
            Some("card") => Some("card"),
            Some("zone") => Some("zone"),
            Some("stat") => Some("stat"),
            Some("trait") => Some("trait"),
            Some("keyword") => Some("keyword"),
            Some("resource") => Some("resource"),
            Some("event") => Some("event"),
            _ => None,
        },
        _ => None,
    }
}

pub(super) struct DictionarySymbol<'a> {
    pub kind: &'static str,
    pub name: &'a str,
    pub id: u32,
    pub arg_kinds: Vec<u8>,
}

enum Names<'a> {
    Set(&'a BTreeSet<String>),
    Stat(&'a BTreeMap<String, StatDef>),
    Layer(&'a [String]),
    DialectOp(&'a BTreeMap<String, DialectOpDefinition>),
}

impl<'a> Names<'a> {
    fn iter(&self) -> Box<dyn Iterator<Item = &'a String> + 'a> {
        match self {
            Self::Set(values) => Box::new(values.iter()),
            Self::Stat(values) => Box::new(values.keys()),
            Self::Layer(values) => Box::new(values.iter()),
            Self::DialectOp(values) => Box::new(values.keys()),
        }
    }
}

fn symbol_groups(dict: &SchemaDict) -> [(&'static str, Names<'_>); 18] {
    [
        ("zone", Names::Set(&dict.zones)),
        ("stat", Names::Stat(&dict.stats)),
        ("keyword", Names::Set(&dict.keywords)),
        ("trait", Names::Set(&dict.traits)),
        ("card_type", Names::Set(&dict.card_types)),
        ("timing", Names::Set(&dict.timings)),
        ("event", Names::Set(&dict.events)),
        ("resource", Names::Set(&dict.resources)),
        ("relation", Names::Set(&dict.relations)),
        ("counter", Names::Set(&dict.counters)),
        ("metric", Names::Set(&dict.metrics)),
        ("history", Names::Set(&dict.histories)),
        ("play_fact", Names::Set(&dict.play_facts)),
        ("action", Names::Set(&dict.actions)),
        ("intent", Names::Set(&dict.intents)),
        ("card", Names::Set(&dict.cards)),
        ("layer", Names::Layer(&dict.layers)),
        ("dialect_op", Names::DialectOp(&dict.dialect_ops)),
    ]
}

pub(super) struct LoweringDictionary<'a> {
    source: &'a SchemaDict,
    symbols: BTreeMap<&'static str, BTreeMap<&'a str, u32>>,
}

impl<'a> LoweringDictionary<'a> {
    pub(super) fn new(source: &'a SchemaDict) -> Result<Self, CompileError> {
        let mut symbols = BTreeMap::<_, BTreeMap<_, _>>::new();
        for (position, symbol) in dictionary_symbols(source)?.into_iter().enumerate() {
            symbols
                .entry(symbol.kind)
                .or_default()
                .insert(symbol.name, index(position)?);
        }
        Ok(Self { source, symbols })
    }

    fn symbol(&self, namespace: &str, name: &str) -> Result<u32, CompileError> {
        self.symbols
            .get(namespace)
            .and_then(|group| group.get(name))
            .copied()
            .ok_or_else(|| invalid(format!("unknown compiler symbol {namespace}:{name}")))
    }
}

pub(super) fn dictionary_symbols(
    dict: &SchemaDict,
) -> Result<Vec<DictionarySymbol<'_>>, CompileError> {
    let mut symbols = Vec::new();
    for (kind, names) in symbol_groups(dict) {
        for (position, name) in names.iter().enumerate() {
            let (id, arg_kinds) = match &names {
                Names::DialectOp(ops) => {
                    let op = &ops[name];
                    (
                        u32::from(op.id),
                        op.args
                            .iter()
                            .map(|kind| immediate_kind(*kind) as u8)
                            .collect(),
                    )
                }
                _ => (index(position)?, Vec::new()),
            };
            symbols.push(DictionarySymbol {
                kind,
                name,
                id,
                arg_kinds,
            });
        }
    }
    index(symbols.len())?;
    Ok(symbols)
}

fn immediate_kind(kind: ImmediateKind) -> SchemaArgKind {
    match kind {
        ImmediateKind::Int => SchemaArgKind::Int,
        ImmediateKind::Bool => SchemaArgKind::Bool,
        ImmediateKind::Text => SchemaArgKind::Text,
        ImmediateKind::Card => SchemaArgKind::Card,
        ImmediateKind::Zone => SchemaArgKind::Zone,
        ImmediateKind::Stat => SchemaArgKind::Stat,
        ImmediateKind::Trait => SchemaArgKind::Trait,
        ImmediateKind::Keyword => SchemaArgKind::Keyword,
        ImmediateKind::Resource => SchemaArgKind::Resource,
        ImmediateKind::Event => SchemaArgKind::Event,
    }
}

fn fold_constants(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(fold_constants),
        Value::Object(object) => {
            object.values_mut().for_each(fold_constants);
            let kind = object.get("kind").and_then(Value::as_str);
            let folded = match kind {
                Some(kind @ ("add" | "subtract" | "multiply" | "min" | "max")) => {
                    fold_integer_pair(kind, object).map(Value::from)
                }
                Some("negate") => object
                    .get("value")
                    .and_then(integer_constant)
                    .and_then(i32::checked_neg)
                    .map(Value::from),
                Some("not") => object
                    .get("value")
                    .and_then(constant_value)
                    .and_then(Value::as_bool)
                    .map(|value| Value::Bool(!value)),
                _ => None,
            };
            if let Some(folded) = folded {
                object.clear();
                object.insert("kind".into(), Value::String("constant".into()));
                object.insert("value".into(), folded);
            }
        }
        _ => {}
    }
}

fn fold_integer_pair(kind: &str, fields: &Map<String, Value>) -> Option<i32> {
    let left = integer_constant(fields.get("left")?)?;
    let right = integer_constant(fields.get("right")?)?;
    match kind {
        "add" => left.checked_add(right),
        "subtract" => left.checked_sub(right),
        "multiply" => left.checked_mul(right),
        "min" => Some(left.min(right)),
        "max" => Some(left.max(right)),
        _ => None,
    }
}

fn constant_value(value: &Value) -> Option<&Value> {
    if value.get("kind")?.as_str()? == "constant" {
        value.get("value")
    } else {
        None
    }
}

fn integer_constant(value: &Value) -> Option<i32> {
    i32::try_from(constant_value(value)?.as_i64()?).ok()
}

fn index(value: usize) -> Result<u32, CompileError> {
    u32::try_from(value).map_err(|_| invalid("compiled pool exceeds u32"))
}

fn invalid(message: impl Into<String>) -> CompileError {
    CompileError::Invalid(message.into())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn declared_ir_fields_and_variants_have_distinct_tags() {
        fn collect_tags(value: &Value, tags: &mut BTreeSet<String>) {
            match value {
                Value::Array(items) => {
                    for item in items {
                        collect_tags(item, tags);
                    }
                }
                Value::Object(object) => {
                    if let Some(fields) = object.get("properties").and_then(Value::as_object) {
                        tags.extend(fields.keys().cloned());
                    }
                    if let Some(variant) = object.get("const").and_then(Value::as_str) {
                        tags.insert(variant.into());
                    }
                    if let Some(variants) = object.get("enum").and_then(Value::as_array) {
                        tags.extend(variants.iter().filter_map(Value::as_str).map(str::to_owned));
                    }
                    for child in object.values() {
                        collect_tags(child, tags);
                    }
                }
                _ => {}
            }
        }

        let mut names = BTreeSet::from([
            "play_spec".into(),
            "static_ability".into(),
            "replacement".into(),
            "effect".into(),
            "subroutine".into(),
        ]);
        let schema = serde_json::to_value(crate::ir::card_behavior_schema()).unwrap();
        collect_tags(&schema, &mut names);
        assert!(names.contains("current_target") && names.contains("require_last_timing"));

        let mut tags = BTreeMap::new();
        for name in names {
            let tag = symbol_tag(&name);
            assert_ne!(tag, 0, "reserved tag for {name}");
            if let Some(previous) = tags.insert(tag, name.clone()) {
                panic!("collision between {previous} and {name}");
            }
        }
    }

    #[test]
    fn folds_only_representable_arithmetic_and_keeps_canonical_source() {
        let effect = json!({
            "kind": "resolve", "id": "sample",
            "body": [{
                "op": "emit_intent",
                "intent": {
                    "kind": "gain_life", "player": {"kind": "actor"},
                    "amount": {
                        "kind": "add",
                        "left": {"kind": "constant", "value": 1},
                        "right": {"kind": "constant", "value": 2}
                    }
                }
            }]
        });
        let card: CardBehaviorIR = serde_json::from_value(json!({
            "card": "example", "effects": [effect]
        }))
        .unwrap();
        let dict = SchemaDict::default();
        let mut slots = lower_card(&LoweringDictionary::new(&dict).unwrap(), &card).unwrap();
        let slot = slots.pop().unwrap();
        assert_eq!(slot.name, "effect:sample");
        assert_eq!(slot.instructions[0].opcode, Opcode::EmitIntent as u16);
        assert!(!slot.nodes.iter().any(|node| node.tag == symbol_tag("add")));
        assert!(slot.operands.contains(&OperandCell {
            key: symbol_tag("value"),
            value: CellValue::Int(3),
        }));
        let source: Value = serde_json::from_str(&slot.ast_json).unwrap();
        assert_eq!(source["body"][0]["intent"]["amount"]["kind"], "add");

        let mut overflow = json!({
            "kind": "add",
            "left": {"kind": "constant", "value": i32::MAX},
            "right": {"kind": "constant", "value": 1}
        });
        let source = overflow.clone();
        fold_constants(&mut overflow);
        assert_eq!(overflow, source);
    }

    #[test]
    fn discount_floor_is_unsigned_and_player_metric_uses_its_own_symbol() {
        let dict = SchemaDict {
            resources: BTreeSet::from(["shared".into()]),
            metrics: BTreeSet::from(["shared".into()]),
            ..Default::default()
        };
        let card: CardBehaviorIR = serde_json::from_value(json!({
            "card": "example",
            "play": {"default": {"origin_zones": [], "cost_override": {"kind": "discount", "adjustments": [{
                "resource": "shared", "floor": 1,
                "amount": {"kind": "player_metric", "player": {"kind": "actor"}, "metric": "shared"}
            }]}}}
        }))
        .unwrap();
        let dictionary = LoweringDictionary::new(&dict).unwrap();
        let slot = lower_card(&dictionary, &card).unwrap().pop().unwrap();
        assert!(slot.operands.contains(&OperandCell {
            key: symbol_tag("floor"),
            value: CellValue::Unsigned(1),
        }));
        let metric = dictionary.symbol("metric", "shared").unwrap();
        let resource = dictionary.symbol("resource", "shared").unwrap();
        assert_ne!(metric, resource);
        assert!(slot.operands.contains(&OperandCell {
            key: symbol_tag("metric"),
            value: CellValue::Symbol(metric),
        }));
    }

    #[test]
    fn dictionary_references_use_correct_namespaces_and_fixed_dialect_ids() {
        let dict = SchemaDict {
            zones: BTreeSet::from(["shared".into()]),
            cards: BTreeSet::from(["first".into(), "shared".into()]),
            layers: vec!["z".into(), "a".into()],
            dialect_ops: BTreeMap::from([(
                "search".into(),
                DialectOpDefinition {
                    id: 42,
                    args: vec![ImmediateKind::Card, ImmediateKind::Zone],
                },
            )]),
            ..Default::default()
        };
        let symbols = dictionary_symbols(&dict).unwrap();
        let lowering = LoweringDictionary::new(&dict).unwrap();
        let (card_id, zone_id) = (
            lowering.symbol("card", "shared").unwrap(),
            lowering.symbol("zone", "shared").unwrap(),
        );
        assert_ne!(card_id, zone_id);
        assert_eq!(symbols[card_id as usize].id, 1);
        assert_eq!(symbols[zone_id as usize].id, 0);
        assert_eq!(
            symbols[lowering.symbol("layer", "a").unwrap() as usize].id,
            1,
        );
        let op = symbols.last().unwrap();
        assert_eq!(op.id, 42);
        assert_eq!(
            op.arg_kinds,
            [SchemaArgKind::Card as u8, SchemaArgKind::Zone as u8]
        );
    }
}
