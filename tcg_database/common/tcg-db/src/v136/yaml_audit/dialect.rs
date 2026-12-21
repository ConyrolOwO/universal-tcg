use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use serde::Deserialize;
use serde_json::Value;
use tcg_pack::game_pack::{SchemaArgKind, read_pack};

use super::{
    Declarations, MigrationError,
    editorial::{ReplayWitnesses, Witness, read_attested, verify_witness},
    invalid, sha256,
};
use crate::{
    ir::validation::{ImmediateKind, SchemaDict, SymbolExclusions, parse_schema_dict},
    pack_compiler::{CompileError, CompiledPack},
    v136::source::LegacyRelease,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CapabilityLedger {
    version: u32,
    source_release: String,
    snapshot: String,
    schema_sha256: String,
    native_tested_pack_sha256: String,
    #[serde(default)]
    historical_compatibility: Option<HistoricalCompatibility>,
    capabilities: Vec<Capability>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoricalCompatibility {
    previous_schema_sha256: String,
    #[serde(default)]
    added_traits: BTreeSet<String>,
    #[serde(default)]
    added_keywords: BTreeSet<String>,
    #[serde(default)]
    added_events: BTreeSet<String>,
    #[serde(default)]
    added_actions: BTreeSet<String>,
    #[serde(default)]
    added_metrics: BTreeSet<String>,
    #[serde(default)]
    added_play_facts: BTreeSet<String>,
    #[serde(default)]
    added_stats: BTreeSet<String>,
    #[serde(default)]
    added_counters: BTreeSet<String>,
    #[serde(default)]
    added_layers: BTreeSet<String>,
    #[serde(default)]
    added_keyword_exclusion_cards: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capability {
    name: String,
    id: u16,
    args: Vec<ImmediateKind>,
    native_binding: Witness,
    witnesses: ReplayWitnesses,
}

pub(super) struct DialectCoverage {
    pub(super) op_count: usize,
    pub(super) historical_schema_sha256: Option<String>,
    slots: BTreeMap<String, BTreeSet<String>>,
}

impl DialectCoverage {
    pub(super) fn reaches_operator(&self, card: &str, slot: &str) -> bool {
        self.slots
            .get(card)
            .is_some_and(|slots| slots.contains(slot))
    }
}

pub(super) fn audit(
    path: &Path,
    digest: &str,
    witness_root: &Path,
    dictionary: &Path,
    release: &LegacyRelease,
    pack: &CompiledPack,
    declarations: &Declarations<'_>,
) -> Result<DialectCoverage, MigrationError> {
    let bytes = read_attested(path, digest, "native capability ledger")?;
    let ledger: CapabilityLedger = serde_saphyr::from_str(
        std::str::from_utf8(&bytes)
            .map_err(|err| invalid(format!("native capability ledger must be UTF-8: {err}")))?,
    )?;
    if ledger.version != 1
        || ledger.source_release != release.release_id
        || ledger.snapshot != release.snapshot_id
        || ledger.schema_sha256 != pack.schema_sha256
        || ledger.native_tested_pack_sha256 != pack.sha256
    {
        return Err(invalid(
            "native capability ledger identity, schema, or tested pack differs",
        ));
    }
    let signatures = archive_signatures(pack)?;
    let root = fs::canonicalize(witness_root)?;
    let mut files = BTreeMap::new();
    let mut approved = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for cap in ledger.capabilities {
        let wanted = (
            u32::from(cap.id),
            cap.args.iter().copied().map(archive_kind).collect(),
        );
        if signatures.get(&cap.name) != Some(&wanted) {
            return Err(invalid(format!(
                "native capability {} ID or argument signature differs from the archive",
                cap.name
            )));
        }
        if !ids.insert(cap.id) || approved.insert(cap.name.clone(), cap.id).is_some() {
            return Err(invalid(format!(
                "duplicate native capability {} or ID {}",
                cap.name, cap.id
            )));
        }
        for witness in [
            &cap.native_binding,
            &cap.witnesses.legacy,
            &cap.witnesses.native,
        ] {
            verify_witness(&root, witness, &mut files)?;
        }
    }
    if approved.len() != signatures.len() {
        return Err(invalid(
            "compiled dialect registry contains an unattested native capability",
        ));
    }
    // Inherited generic/intrinsic proofs can cross only the audited additive signature change.
    let historical_schema_sha256 = ledger
        .historical_compatibility
        .map(|compatibility| {
            let dictionary = parse_schema_dict(&fs::read_to_string(dictionary)?)
                .map_err(|err| invalid(format!("cannot normalize historical dictionary: {err}")))?;
            historical_schema(dictionary, pack, compatibility)
        })
        .transpose()?;
    let (slots, op_count) = reachable_operators(declarations, &approved)?;
    Ok(DialectCoverage {
        op_count,
        historical_schema_sha256,
        slots,
    })
}

fn historical_schema(
    mut dictionary: SchemaDict,
    pack: &CompiledPack,
    compatibility: HistoricalCompatibility,
) -> Result<String, MigrationError> {
    dictionary.cards = pack.slots.iter().map(|slot| slot.card_id.clone()).collect();
    dictionary.dialect_ops.clear();
    remove_added_symbols(&mut dictionary.traits, compatibility.added_traits, "trait")?;
    remove_added_symbols(
        &mut dictionary.keywords,
        compatibility.added_keywords,
        "keyword",
    )?;
    remove_added_symbols(&mut dictionary.events, compatibility.added_events, "event")?;
    remove_added_symbols(
        &mut dictionary.actions,
        compatibility.added_actions,
        "action",
    )?;
    remove_added_symbols(
        &mut dictionary.metrics,
        compatibility.added_metrics,
        "metric",
    )?;
    remove_added_symbols(
        &mut dictionary.play_facts,
        compatibility.added_play_facts,
        "play fact",
    )?;
    for stat in compatibility.added_stats {
        if dictionary
            .stats
            .remove(&stat)
            .is_none_or(|entry| entry.payload_pointer.is_some())
        {
            return Err(invalid(format!(
                "attested runtime stat {stat:?} is absent or uses a payload projection"
            )));
        }
    }
    remove_added_symbols(
        &mut dictionary.counters,
        compatibility.added_counters,
        "counter",
    )?;
    let original_layers = dictionary.layers.len();
    dictionary
        .layers
        .retain(|layer| !compatibility.added_layers.contains(layer));
    if original_layers - dictionary.layers.len() != compatibility.added_layers.len() {
        return Err(invalid(
            "attested historical layer additions differ from the dictionary",
        ));
    }
    remove_added_keyword_exclusions(&mut dictionary, compatibility.added_keyword_exclusion_cards)?;
    let hash = sha256(&serde_json::to_vec(&dictionary)?);
    if hash != compatibility.previous_schema_sha256 {
        return Err(invalid(
            "native capability ledger does not explain the entire historical schema change",
        ));
    }
    Ok(hash)
}

fn remove_added_symbols(
    symbols: &mut BTreeSet<String>,
    additions: BTreeSet<String>,
    namespace: &str,
) -> Result<(), MigrationError> {
    for item in additions {
        if !symbols.remove(&item) {
            return Err(invalid(format!(
                "attested historical {namespace} addition is absent: {item}"
            )));
        }
    }
    Ok(())
}

fn remove_added_keyword_exclusions(
    dictionary: &mut SchemaDict,
    mut cards: BTreeSet<String>,
) -> Result<(), MigrationError> {
    if cards.is_empty() {
        return Ok(());
    }
    let Some(SymbolExclusions::Many(exclusions)) = dictionary
        .pack_projection
        .as_mut()
        .and_then(|projection| projection.keyword_mask.as_mut())
        .and_then(|keywords| keywords.exclude.as_mut())
    else {
        return Err(invalid("attested historical keyword exclusions are absent"));
    };
    exclusions.retain(|exclusion| {
        exclusion.card_ids.len() != 1
            || exclusion
                .card_ids
                .first()
                .is_none_or(|card| !cards.remove(card))
    });
    if !cards.is_empty() {
        return Err(invalid(format!(
            "attested historical keyword exclusions are absent for {cards:?}"
        )));
    }
    Ok(())
}

type Signature = (u32, Vec<u8>);

fn archive_signatures(pack: &CompiledPack) -> Result<BTreeMap<String, Signature>, MigrationError> {
    let view = read_pack(&pack.bytes).map_err(CompileError::from)?;
    let string = |index: u32| {
        view.body
            .strings
            .get(index as usize)
            .map(|value| value.as_str())
            .ok_or_else(|| invalid("compiled dialect signature references an invalid string"))
    };
    let mut signatures = BTreeMap::new();
    for symbol in view.body.schema.symbols.iter() {
        if string(symbol.kind.to_native())? == "dialect_op" {
            let name = string(symbol.name.to_native())?.to_owned();
            let signature = (symbol.id.to_native(), symbol.arg_kinds.as_slice().to_vec());
            if signatures.insert(name.clone(), signature).is_some() {
                return Err(invalid(format!(
                    "duplicate compiled dialect signature {name}"
                )));
            }
        }
    }
    Ok(signatures)
}

fn archive_kind(kind: ImmediateKind) -> u8 {
    (match kind {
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
    }) as u8
}

#[derive(Default)]
struct Calls {
    names: BTreeSet<String>,
    operators: BTreeSet<String>,
}

fn collect_calls(node: &Value, calls: &mut Calls) -> Result<(), MigrationError> {
    match node {
        Value::Object(fields) => {
            let named = |key: &str| {
                fields
                    .get(key)
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid(format!("compiled call lacks canonical field {key}")))
            };
            match fields.get("op").and_then(Value::as_str) {
                Some("call_subroutine") => {
                    calls.names.insert(format!("subroutine:{}", named("name")?));
                }
                Some("dialect_op") => {
                    calls.operators.insert(named("op_id")?.to_owned());
                }
                _ => {}
            }
            for field in fields.values() {
                collect_calls(field, calls)?;
            }
        }
        Value::Array(nodes) => {
            for node in nodes {
                collect_calls(node, calls)?;
            }
        }
        _ => {}
    }
    Ok(())
}

type ReachableSlots = BTreeMap<String, BTreeSet<String>>;

fn reachable_operators(
    declarations: &Declarations<'_>,
    approved: &BTreeMap<String, u16>,
) -> Result<(ReachableSlots, usize), MigrationError> {
    let mut cards: BTreeMap<&str, BTreeMap<&str, Calls>> = BTreeMap::new();
    let mut used = BTreeSet::new();
    for (&(card, name), compiled) in declarations {
        let mut calls = Calls::default();
        collect_calls(&serde_json::from_str(&compiled.ast_json)?, &mut calls)?;
        for op in &calls.operators {
            used.insert(*approved.get(op).ok_or_else(|| {
                invalid(format!("unattested dialect operator {op} in {card}/{name}"))
            })?);
        }
        cards.entry(card).or_default().insert(name, calls);
    }
    if used.len() > 40 {
        return Err(invalid(format!(
            "compiled archive uses {} distinct native dialect operators (maximum 40)",
            used.len()
        )));
    }
    let mut reachable: ReachableSlots = BTreeMap::new();
    for (card, parts) in cards {
        for &root in parts.keys() {
            if reaches_operator(card, root, &parts)? {
                reachable
                    .entry(card.into())
                    .or_default()
                    .insert(root.into());
            }
        }
    }
    Ok((reachable, used.len()))
}

fn reaches_operator(
    card: &str,
    root: &str,
    parts: &BTreeMap<&str, Calls>,
) -> Result<bool, MigrationError> {
    let mut pending = vec![root];
    let mut visited = BTreeSet::new();
    let mut found = false;
    while let Some(name) = pending.pop() {
        if visited.insert(name) {
            let calls = parts
                .get(name)
                .ok_or_else(|| invalid(format!("missing archived subroutine {card}/{name}")))?;
            found |= !calls.operators.is_empty();
            pending.extend(calls.names.iter().map(String::as_str));
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tcg_pack::game_pack::SlotStatus;

    use super::*;
    use crate::pack_compiler::CompiledSlot;

    fn declarations(slots: &[CompiledSlot]) -> Declarations<'_> {
        slots
            .iter()
            .map(|slot| ((slot.card_id.as_str(), slot.name.as_str()), slot))
            .collect()
    }

    fn slot(name: &str, ast: Value) -> CompiledSlot {
        CompiledSlot {
            card_id: "riftbound:sample".into(),
            gameplay_sha256: String::new(),
            name: name.into(),
            status: SlotStatus::Executable,
            ast_json: ast.to_string(),
            bytecode: Vec::new(),
        }
    }

    #[test]
    fn reachability_follows_nested_calls_without_counting_an_operator_twice() {
        let op = json!({"op":"dialect_op","op_id":"exchange"});
        let slots = [
            slot(
                "effect:spoofed_generic",
                json!({"body":[{"op":"branch","then":[{"op":"call_subroutine","name":"relay"}]}]}),
            ),
            slot(
                "subroutine:relay",
                json!({"body":[{"op":"call_subroutine","name":"real"}]}),
            ),
            slot("subroutine:real", json!({"body":[op, op]})),
            slot("effect:pure", json!({"body":[{"op":"noop"}]})),
        ];
        let (reachable, count) = reachable_operators(
            &declarations(&slots),
            &BTreeMap::from([("exchange".into(), 0)]),
        )
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(
            reachable["riftbound:sample"],
            BTreeSet::from([
                "effect:spoofed_generic".into(),
                "subroutine:real".into(),
                "subroutine:relay".into()
            ])
        );
    }

    #[test]
    fn fails_when_packaged_code_uses_more_than_forty_distinct_ids() {
        let operators: BTreeMap<_, _> = (0..=40).map(|id| (format!("op_{id}"), id)).collect();
        let body: Vec<_> = operators
            .keys()
            .map(|name| json!({"op":"dialect_op","op_id":name}))
            .collect();
        let slots = [slot("effect:too_many", json!({"body":body}))];
        let error = reachable_operators(&declarations(&slots), &operators).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("41 distinct native dialect operators (maximum 40)")
        );
    }
}
