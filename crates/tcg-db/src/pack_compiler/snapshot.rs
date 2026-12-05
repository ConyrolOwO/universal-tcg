//! 将有效玩法修订与已选赛制投影到运行包的数据表。

use std::collections::BTreeSet;

use serde_json::{Number, Value};
use tcg_pack::game_pack::{
    BaseStat, BaseStatValue, CardDef, CardLegality, CellValue, DeckSectionRule, ExprNode,
    ExprNodePool, FormatLegalityTable, LegalityStatus, OperandCell, PackSchemaDict, PayloadTag,
    SchemaSymbol, Span,
};

use super::{CompileError, StringTable, index, lowering::dictionary_symbols, span};
use crate::ir::validation::{PackProjection, SchemaDict, SymbolListProjection};
use crate::pack_inputs::{PackCard, SnapshotInputs};

pub(super) fn compile_snapshot(
    snapshot: &SnapshotInputs,
    dict: &SchemaDict,
    strings: &mut StringTable,
) -> Result<(PackSchemaDict, Vec<CardDef>, FormatLegalityTable), CompileError> {
    let symbols = dictionary_symbols(dict)?
        .into_iter()
        .map(|symbol| {
            Ok(SchemaSymbol {
                kind: strings.intern(symbol.kind)?,
                name: strings.intern(symbol.name)?,
                id: symbol.id,
                arg_kinds: symbol.arg_kinds,
            })
        })
        .collect::<Result<Vec<_>, CompileError>>()?;
    let defaults = PackProjection::default();
    let projection = dict.pack_projection.as_ref().unwrap_or(&defaults);
    let mut legality = compile_format(snapshot, projection, strings)?;
    let mut cards = Vec::with_capacity(snapshot.cards.len());
    legality.cards.reserve(snapshot.cards.len());
    for card in &snapshot.cards {
        let (definition, status) =
            compile_card(card, dict, projection, strings).map_err(|error| {
                CompileError::Invalid(format!("snapshot card {:?}: {error}", card.card_id))
            })?;
        cards.push(definition);
        legality.cards.push(status);
    }
    Ok((PackSchemaDict { symbols }, cards, legality))
}

fn compile_card(
    card: &PackCard,
    dict: &SchemaDict,
    projection: &PackProjection,
    strings: &mut StringTable,
) -> Result<(CardDef, CardLegality), CompileError> {
    let source: Value = serde_json::from_str(&card.gameplay_payload_json)?;
    if !source.is_object() {
        return Err(CompileError::Invalid(
            "gameplay payload is not an object".into(),
        ));
    }
    let mut payload = PayloadEncoder::new(strings);
    let payload_root = payload.encode_root(&source)?;
    let base_stats = compile_stats(dict, &source, payload_root, &mut payload)?;
    let keyword_mask = compile_mask(
        &card.card_id,
        &source,
        projection.keyword_mask.as_ref(),
        &dict.keywords,
    )?;
    let card_type_mask = compile_mask(
        &card.card_id,
        &source,
        projection.card_type_mask.as_ref(),
        &dict.card_types,
    )?;
    let exception = if let Some(pointer) = &projection.card_exception_pointer {
        match payload.find(payload_root, pointer) {
            Some(value) if value != CellValue::Null => Some(payload.wrap(value)?),
            _ => None,
        }
    } else {
        None
    };
    let card_id = payload.strings.intern(&card.card_id)?;
    let name = payload.strings.intern(&card.name)?;
    let name_key = payload.strings.intern(&card.name_key)?;
    let layout = payload.strings.intern(&card.layout)?;
    let payload_schema = payload.strings.intern(&card.gameplay_schema_ver)?;
    let definition = CardDef {
        card_id,
        name,
        name_key,
        layout,
        gameplay_sha256: sha256_bytes(&card.gameplay_sha256)?,
        payload_schema,
        payload_root,
        payload: payload.pool,
        base_stats,
        keyword_mask,
        card_type_mask,
        play_slot: None,
        slots: Span::default(),
    };
    let status = match card.legality_status.as_str() {
        "legal" => LegalityStatus::Legal,
        "limited_1" => LegalityStatus::Limited1,
        "limited_2" => LegalityStatus::Limited2,
        "banned" => LegalityStatus::Banned,
        "not_legal" => LegalityStatus::NotLegal,
        "unreleased" => LegalityStatus::Unreleased,
        "unknown" => LegalityStatus::Unknown,
        status => {
            return Err(CompileError::Invalid(format!(
                "unknown legality status {status:?}"
            )));
        }
    };
    Ok((
        definition,
        CardLegality {
            status,
            copy_limit: card.copy_limit,
            exception,
        },
    ))
}

fn compile_stats(
    dict: &SchemaDict,
    source: &Value,
    payload_root: u32,
    payload: &mut PayloadEncoder<'_>,
) -> Result<Vec<BaseStat>, CompileError> {
    let mut stats = Vec::new();
    for (stat_id, definition) in dict.stats.values().enumerate() {
        let Some(pointer) = definition.payload_pointer.as_deref() else {
            continue;
        };
        let Some(cell) = payload.find(payload_root, pointer) else {
            continue;
        };
        if cell == CellValue::Null {
            continue;
        }
        // Versioned gameplay schemas may wrap fixed numbers in a tagged representation.
        let numeric = source
            .pointer(pointer)
            .filter(|source| source.get("kind").and_then(Value::as_str) == Some("fixed"))
            .and_then(|source| source.get("value"))
            .and_then(Value::as_number)
            .map(number_cell)
            .transpose()?
            .unwrap_or(cell);
        let value = match numeric {
            CellValue::Int(value) => BaseStatValue::Int(value),
            CellValue::Unsigned(value) => BaseStatValue::Unsigned(value),
            CellValue::FloatBits(value) => BaseStatValue::FloatBits(value),
            _ => BaseStatValue::Dynamic(payload.wrap(cell)?),
        };
        stats.push(BaseStat {
            stat_id: index(stat_id)?,
            value,
        });
    }
    Ok(stats)
}

fn compile_mask(
    card_id: &str,
    source: &Value,
    projection: Option<&SymbolListProjection>,
    symbols: &BTreeSet<String>,
) -> Result<Vec<u64>, CompileError> {
    let Some(projection) = projection else {
        return Ok(Vec::new());
    };
    let mut mask = vec![0; symbols.len().div_ceil(64)];
    let Some(items) = source.pointer(&projection.payload_pointer) else {
        return Ok(mask);
    };
    if items.is_null() {
        return Ok(mask);
    }
    let items = if projection.scalar {
        std::slice::from_ref(items)
    } else {
        items.as_array().map(Vec::as_slice).ok_or_else(|| {
            CompileError::Invalid(format!(
                "mask pointer {:?} does not select an array",
                projection.payload_pointer
            ))
        })?
    };
    let mut selected = BTreeSet::new();
    for item in items {
        let name = match &projection.item_pointer {
            Some(pointer) => item.pointer(pointer).and_then(Value::as_str),
            None => item.as_str(),
        };
        let name = name.ok_or_else(|| {
            CompileError::Invalid(format!(
                "mask pointer {:?} does not select symbol names",
                projection.payload_pointer
            ))
        })?;
        if !symbols.contains(name) {
            return Err(CompileError::Invalid(format!(
                "unknown symbol {name:?} for mask pointer {:?}",
                projection.payload_pointer
            )));
        }
        if !projection.excludes(card_id, source, item, name) {
            selected.insert(name);
        }
    }
    for (index, name) in symbols.iter().enumerate() {
        if selected.contains(name.as_str()) {
            mask[index / 64] |= 1 << (index % 64);
        }
    }
    Ok(mask)
}

fn compile_format(
    snapshot: &SnapshotInputs,
    projection: &PackProjection,
    strings: &mut StringTable,
) -> Result<FormatLegalityTable, CompileError> {
    let source: Value = serde_json::from_str(&snapshot.format_selection_json)?;
    let mut table = FormatLegalityTable {
        region: intern_optional(strings, snapshot.region.as_deref())?,
        format: intern_optional(strings, snapshot.format_id.as_deref())?,
        event: intern_optional(strings, snapshot.event.as_deref())?,
        ..FormatLegalityTable::default()
    };
    for (name, section) in &projection.deck_sections {
        let min = projected_count(&source, section.min_pointer.as_deref(), section.min)?
            .unwrap_or_default();
        let max = projected_count(&source, section.max_pointer.as_deref(), section.max)?;
        if max.is_some_and(|max| min > max) {
            return Err(CompileError::Invalid(format!(
                "invalid projected deck section limits for {name:?}"
            )));
        }
        table.deck_sections.push(DeckSectionRule {
            name: strings.intern(name)?,
            min,
            max,
        });
    }
    table.default_copy_limit = projected_count(
        &source,
        projection.default_copy_limit_pointer.as_deref(),
        projection.default_copy_limit,
    )?;
    if table.default_copy_limit == Some(0) {
        return Err(CompileError::Invalid(
            "default copy limit must be positive".into(),
        ));
    }

    if !projection.format_constraints.is_empty() || !projection.format_flags.is_empty() {
        let mut fields = serde_json::Map::new();
        for (name, pointer) in &projection.format_constraints {
            let value = source.pointer(pointer).ok_or_else(|| {
                CompileError::Invalid(format!(
                    "missing required format constraint {name:?} at {pointer:?}"
                ))
            })?;
            fields.insert(name.clone(), value.clone());
        }
        for name in &projection.format_flags {
            fields.insert(name.clone(), Value::Bool(true));
        }
        let mut encoder = PayloadEncoder::new(strings);
        table.constraints_root = Some(encoder.encode_root(&Value::Object(fields))?);
        table.constraints = encoder.pool;
    }
    Ok(table)
}

fn projected_count(
    source: &Value,
    pointer: Option<&str>,
    fallback: Option<u16>,
) -> Result<Option<u16>, CompileError> {
    let Some(pointer) = pointer else {
        return Ok(fallback);
    };
    match source.pointer(pointer) {
        None if fallback.is_some() => Ok(fallback),
        Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|value| u16::try_from(value).ok())
            .map(Some)
            .ok_or_else(|| CompileError::Invalid(format!("format count {pointer:?} is not a u16"))),
        None => Err(CompileError::Invalid(format!(
            "missing format count {pointer:?}"
        ))),
    }
}

fn intern_optional(
    strings: &mut StringTable,
    text: Option<&str>,
) -> Result<Option<u32>, CompileError> {
    text.map(|text| strings.intern(text)).transpose()
}

fn sha256_bytes(digest: &str) -> Result<[u8; 32], CompileError> {
    let invalid = || CompileError::Invalid(format!("invalid gameplay SHA-256 {digest:?}"));
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return Err(invalid());
    }
    let mut result = [0; 32];
    for (index, value) in result.iter_mut().enumerate() {
        *value =
            u8::from_str_radix(&digest[index * 2..index * 2 + 2], 16).map_err(|_| invalid())?;
    }
    Ok(result)
}

/// Object field keys are global strings. Lists preserve the source order.
struct PayloadEncoder<'a> {
    strings: &'a mut StringTable,
    pool: ExprNodePool,
}

impl<'a> PayloadEncoder<'a> {
    fn new(strings: &'a mut StringTable) -> Self {
        Self {
            strings,
            pool: ExprNodePool::default(),
        }
    }

    fn encode_root(&mut self, source: &Value) -> Result<u32, CompileError> {
        let cell = self.encode_value(source)?;
        self.wrap(cell)
    }

    fn encode_value(&mut self, source: &Value) -> Result<CellValue, CompileError> {
        match source {
            Value::Null => Ok(CellValue::Null),
            Value::Bool(value) => Ok(CellValue::Bool(*value)),
            Value::Number(value) => number_cell(value),
            Value::String(value) => Ok(CellValue::String(self.strings.intern(value)?)),
            Value::Array(values) => {
                let items = values
                    .iter()
                    .map(|value| {
                        Ok(OperandCell {
                            key: 0,
                            value: self.encode_value(value)?,
                        })
                    })
                    .collect::<Result<Vec<_>, CompileError>>()?;
                Ok(CellValue::List(self.append_fields(items)?))
            }
            Value::Object(values) => {
                let mut entries: Vec<_> = values.iter().collect();
                entries.sort_unstable_by_key(|(key, _)| *key);
                let fields = entries
                    .into_iter()
                    .map(|(key, value)| {
                        Ok(OperandCell {
                            key: self.strings.intern(key)?,
                            value: self.encode_value(value)?,
                        })
                    })
                    .collect::<Result<Vec<_>, CompileError>>()?;
                Ok(CellValue::Node(
                    self.append_node(PayloadTag::Object, fields)?,
                ))
            }
        }
    }

    fn wrap(&mut self, value: CellValue) -> Result<u32, CompileError> {
        if let CellValue::Node(node) = value {
            return Ok(node);
        }
        self.append_node(PayloadTag::Value, vec![OperandCell { key: 0, value }])
    }

    fn append_node(
        &mut self,
        tag: PayloadTag,
        fields: Vec<OperandCell>,
    ) -> Result<u32, CompileError> {
        let node = index(self.pool.nodes.len())?;
        let fields = self.append_fields(fields)?;
        self.pool.nodes.push(ExprNode {
            tag: tag as u32,
            fields,
        });
        Ok(node)
    }

    fn append_fields(&mut self, fields: Vec<OperandCell>) -> Result<Span, CompileError> {
        let range = span(self.pool.operands.len(), fields.len())?;
        self.pool.operands.extend(fields);
        Ok(range)
    }

    fn fields(&self, span: Span) -> &[OperandCell] {
        let start = span.start as usize;
        &self.pool.operands[start..start + span.len as usize]
    }

    fn find(&self, root: u32, pointer: &str) -> Option<CellValue> {
        let mut cell = CellValue::Node(root);
        for token in pointer.strip_prefix('/')?.split('/') {
            let token = token.replace("~1", "/").replace("~0", "~");
            cell = match cell {
                CellValue::Node(node) => {
                    let node = self.pool.nodes.get(node as usize)?;
                    let key = *self.strings.ids.get(&token)?;
                    self.fields(node.fields)
                        .iter()
                        .find(|field| field.key == key)?
                        .value
                }
                CellValue::List(items) => {
                    let index = token.parse::<usize>().ok()?;
                    if (token.starts_with('0') && token != "0") || token.starts_with('+') {
                        return None;
                    }
                    self.fields(items).get(index)?.value
                }
                _ => return None,
            };
        }
        Some(cell)
    }
}

fn number_cell(value: &Number) -> Result<CellValue, CompileError> {
    if let Some(value) = value.as_i64() {
        Ok(CellValue::Int(value))
    } else if let Some(value) = value.as_u64() {
        Ok(CellValue::Unsigned(value))
    } else {
        value
            .as_f64()
            .filter(|value| value.is_finite())
            .map(|value| CellValue::FloatBits(value.to_bits()))
            .ok_or_else(|| CompileError::Invalid(format!("invalid payload number {value}")))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn mask_exclusions_match_both_source_context_and_symbol() {
        let keys = BTreeSet::from(["ability".into(), "timing".into()]);
        let projection = serde_json::from_value(json!({
            "payload_pointer":"/keywords", "item_pointer":"/name",
            "exclude":{"payload_pointer":"/class","equals":["one"],"names":["ability"]}
        }))
        .unwrap();
        let mut source = json!({"class":["one"],"keywords":[{"name":"ability"},{"name":"timing"}]});
        assert_eq!(
            compile_mask("fixture:piece", &source, Some(&projection), &keys).unwrap(),
            [2]
        );
        source["class"] = json!(["one", "other"]);
        assert_eq!(
            compile_mask("fixture:piece", &source, Some(&projection), &keys).unwrap(),
            [3]
        );
    }

    #[test]
    fn item_predicate_preserves_the_ability_when_its_source_slot_changes() {
        let keys = BTreeSet::from(["ability".into()]);
        let projection = serde_json::from_value(json!({
            "payload_pointer":"/keywords", "item_pointer":"/name",
            "exclude":[{"payload_pointer":"/class","equals":["piece"],"names":["ability"],
                "item_matches":{"pointer":"/source","equals":"grant"}}]
        }))
        .unwrap();
        let mut source =
            json!({"class":["piece"],"keywords":[{"name":"ability","source":"grant"}]});
        assert_eq!(
            compile_mask("fixture:piece", &source, Some(&projection), &keys).unwrap(),
            [0]
        );
        source["keywords"][0]["source"] = json!("printed");
        assert_eq!(
            compile_mask("fixture:piece", &source, Some(&projection), &keys).unwrap(),
            [1]
        );
    }

    #[test]
    fn a_scoped_mask_exclusion_preserves_the_same_symbol_on_other_cards() {
        let keys = BTreeSet::from(["ability".into()]);
        let projection = serde_json::from_value(json!({
            "payload_pointer":"/keywords", "item_pointer":"/name",
            "exclude":[{"card_ids":["fixture:reference"],"payload_pointer":"/class",
                "equals":["piece"],"names":["ability"],
                "item_matches":{"pointer":"/source","equals":"grant"}}]
        }))
        .unwrap();
        let source = json!({"class":["piece"],"keywords":[{"name":"ability","source":"grant"}]});
        assert_eq!(
            compile_mask("fixture:reference", &source, Some(&projection), &keys).unwrap(),
            [0]
        );
        assert_eq!(
            compile_mask("fixture:intrinsic", &source, Some(&projection), &keys).unwrap(),
            [1]
        );
    }
}
