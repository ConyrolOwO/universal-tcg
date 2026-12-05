use std::collections::HashMap;

use rusqlite::{Connection, Row, params};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{migration::LegacySources, payload::validate_payload};

use super::{
    SnapshotError,
    manifest::{Condition, Outcome, SnapshotSpec, Status},
};

pub(super) struct Assignment {
    pub card_id: String,
    pub gameplay_sha256: String,
    pub editorial_sha256: String,
    pub outcome: Outcome,
}

struct Card {
    key: i64,
    id: String,
    source_id: Option<String>,
    name: String,
    name_key: String,
    layout: String,
    language: Option<String>,
    rules: String,
    effect: String,
    schema: String,
    payload: String,
}

impl Card {
    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            key: row.get(0)?,
            id: row.get(1)?,
            source_id: row.get(2)?,
            name: row.get(3)?,
            name_key: row.get(4)?,
            layout: row.get(5)?,
            language: row.get(6)?,
            rules: row.get(7)?,
            effect: row.get(8)?,
            schema: row.get(9)?,
            payload: row.get(10)?,
        })
    }
}

pub(super) fn build_catalog_cards(
    db: &Connection,
    spec: &SnapshotSpec,
) -> Result<Vec<Assignment>, SnapshotError> {
    let mut source = LegacySources::new(db);
    let facts = CatalogFacts::load(db, spec)?;
    let mut rulings = card_rulings(db, spec)?;
    let mut input = db.prepare(
        "SELECT card_key,card_id,source_card_id,name,name_key,layout,rules_language,
                coalesce(base_rules_text,''),coalesce(base_effect_text,''),
                gameplay_schema_ver,gameplay_payload_json
         FROM cards WHERE game_id=?1 ORDER BY card_id COLLATE BINARY",
    )?;
    let mut insert_gameplay = db.prepare(
        "INSERT INTO card_gameplay_revisions (
            gameplay_sha256,card_id,name,name_key,layout,rules_language,rules_text,
            effect_text,gameplay_schema_ver,gameplay_payload_json,applied_errata_json
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,'[]')
         ON CONFLICT(gameplay_sha256,card_id) DO NOTHING",
    )?;
    let mut insert_editorial = db.prepare(
        "INSERT INTO card_editorial_revisions (
            editorial_sha256,card_id,rulings_json,pending_errata_json,effect_analysis_json,embedding_text
         ) VALUES (?1,?2,?3,'[]','{}',?4)
         ON CONFLICT(editorial_sha256,card_id) DO NOTHING",
    )?;
    let mut assignments = Vec::new();
    for card in input.query_map([&spec.game_id], Card::read)? {
        let card = card?;
        validate_payload(&spec.game_id, &card.schema, &card.payload)
            .map_err(|error| SnapshotError::Invalid(format!("{}: {error}", card.id)))?;
        let payload: Value = serde_json::from_str(&card.payload)?;
        let provider = facts.provider(&mut source, &card.id)?;
        let gameplay_sha256 = gameplay_hash(&card, &payload)?;
        let rulings = rulings.remove(&card.key).unwrap_or_default();
        let editorial_sha256 = editorial_hash(&rulings, &card.rules)?;
        let outcome = facts.evaluate(spec, &card, &payload, &provider, Outcome::UNKNOWN);

        insert_gameplay.execute(params![
            gameplay_sha256,
            card.id,
            card.name,
            card.name_key,
            card.layout,
            card.language,
            card.rules,
            card.effect,
            card.schema,
            card.payload,
        ])?;
        insert_editorial.execute(params![
            editorial_sha256,
            card.id,
            serde_json::to_string(&rulings)?,
            card.rules,
        ])?;
        assignments.push(Assignment {
            card_id: card.id,
            gameplay_sha256,
            editorial_sha256,
            outcome,
        });
    }
    Ok(assignments)
}

pub(super) fn update_legacy_cards(
    db: &Connection,
    spec: &SnapshotSpec,
    snapshot: &str,
) -> Result<Vec<Assignment>, SnapshotError> {
    let mut source = LegacySources::new(db);
    let facts = CatalogFacts::load(db, spec)?;
    let has_release: bool = db.query_row(
        "SELECT EXISTS (SELECT 1 FROM effect_releases WHERE snapshot_id=?1)",
        [snapshot],
        |row| row.get(0),
    )?;
    let mut input = db.prepare(
        "SELECT c.card_key,c.card_id,c.source_card_id,r.name,r.name_key,r.layout,r.rules_language,
                r.rules_text,r.effect_text,r.gameplay_schema_ver,r.gameplay_payload_json,
                sc.gameplay_sha256,sc.editorial_sha256,sc.legality_status,sc.copy_limit,
                sc.legacy_ban_status,sc.legacy_release_status
         FROM snapshot_cards sc JOIN cards c USING (card_id)
         JOIN card_gameplay_revisions r USING (gameplay_sha256,card_id)
         WHERE sc.snapshot_id=?1 ORDER BY c.card_id COLLATE BINARY",
    )?;
    let mut assignments = Vec::new();
    let mut rows = input.query([snapshot])?;
    while let Some(row) = rows.next()? {
        let card = Card::read(row)?;
        let status: String = row.get(13)?;
        let current = Outcome {
            status: match status.as_str() {
                "legal" => Status::Legal,
                "limited_1" => Status::Limited1,
                "limited_2" => Status::Limited2,
                "banned" => Status::Banned,
                "not_legal" => Status::NotLegal,
                "unreleased" => Status::Unreleased,
                "unknown" => Status::Unknown,
                invalid => return Err(SnapshotError::Invalid(format!("未知合法性 {invalid}"))),
            },
            copy_limit: row.get(14)?,
        };
        let legacy_ban: Option<String> = row.get(15)?;
        let legacy_release: Option<String> = row.get(16)?;
        let baseline = match (legacy_ban.as_deref(), legacy_release.as_deref()) {
            (Some("banned"), _) => Outcome {
                status: Status::Banned,
                copy_limit: Some(0),
            },
            (_, Some("numbered_set_upcoming")) => Outcome {
                status: Status::Unreleased,
                copy_limit: Some(0),
            },
            (Some("not_listed"), Some("numbered_set_released")) => Outcome {
                status: Status::Legal,
                copy_limit: None,
            },
            (None, None) => current,
            _ => Outcome::UNKNOWN,
        };
        let payload = serde_json::from_str(&card.payload)?;
        let provider = facts.provider(&mut source, &card.id)?;
        let outcome = facts.evaluate(spec, &card, &payload, &provider, baseline);
        if has_release && outcome != current {
            return Err(SnapshotError::Invalid(format!(
                "快照 {snapshot} 已有牌效发行，卡牌 {} 的构筑条件不能原地变更",
                card.id
            )));
        }
        assignments.push(Assignment {
            gameplay_sha256: row.get(11)?,
            editorial_sha256: row.get(12)?,
            outcome,
            card_id: card.id,
        });
    }
    drop(rows);

    let mut update = db.prepare(
        "UPDATE snapshot_cards SET legality_status=?3,copy_limit=?4 WHERE snapshot_id=?1 AND card_id=?2",
    )?;
    for row in &assignments {
        update.execute(params![
            snapshot,
            row.card_id,
            row.outcome.status.as_str(),
            row.outcome.copy_limit
        ])?;
    }
    Ok(assignments)
}

#[derive(Default)]
struct CatalogFacts {
    sets: HashMap<i64, Vec<String>>,
    traits: HashMap<i64, Vec<(String, String)>>,
    needs_provider: bool,
}

impl CatalogFacts {
    fn load(db: &Connection, spec: &SnapshotSpec) -> Result<Self, SnapshotError> {
        let mut result = Self::default();
        let conditions = || spec.rules.iter().flat_map(|rule| &rule.all);
        result.needs_provider = conditions().any(|c| matches!(c, Condition::Provider { .. }));
        if conditions().any(|c| matches!(c, Condition::Sets { .. })) {
            let mut query = db.prepare(
                "SELECT m.card_key,m.set_id FROM card_set_memberships m
                 JOIN cards c USING (card_key) WHERE c.game_id=?1",
            )?;
            for entry in query.query_map([&spec.game_id], |row| Ok((row.get(0)?, row.get(1)?)))? {
                let (key, set) = entry?;
                result.sets.entry(key).or_default().push(set);
            }
        }
        if conditions().any(|c| matches!(c, Condition::Trait { .. })) {
            let mut query = db.prepare(
                "SELECT t.card_key,t.kind,t.value FROM card_traits t
                 JOIN cards c USING (card_key) WHERE c.game_id=?1",
            )?;
            for entry in query.query_map([&spec.game_id], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })? {
                let (key, category, value) = entry?;
                result
                    .traits
                    .entry(key)
                    .or_default()
                    .push((category, value));
            }
        }
        Ok(result)
    }

    fn provider(
        &self,
        legacy: &mut LegacySources<'_>,
        card_id: &str,
    ) -> Result<Value, SnapshotError> {
        if self.needs_provider
            && let Some(source) = legacy.read(card_id)?
        {
            return Ok(serde_json::from_str(&source.extension_json)?);
        }
        Ok(Value::Null)
    }

    fn evaluate(
        &self,
        spec: &SnapshotSpec,
        card: &Card,
        payload: &Value,
        provider: &Value,
        mut outcome: Outcome,
    ) -> Outcome {
        for rule in &spec.rules {
            let matches = rule.all.iter().all(|condition| match condition {
                Condition::Current { status } => outcome.status == *status,
                Condition::Cards { ids } => ids.contains(&card.id),
                Condition::SourceCards { ids } => {
                    card.source_id.as_ref().is_some_and(|id| ids.contains(id))
                }
                Condition::Sets { ids } => self
                    .sets
                    .get(&card.key)
                    .is_some_and(|sets| sets.iter().any(|set| ids.contains(set))),
                Condition::Trait { category, values } => {
                    self.traits.get(&card.key).is_some_and(|traits| {
                        traits
                            .iter()
                            .any(|(kind, value)| kind == category && values.contains(value))
                    })
                }
                Condition::Provider { pointer, values } => provider
                    .pointer(pointer)
                    .is_some_and(|value| values.contains(value)),
                Condition::Payload { pointer, values } => payload
                    .pointer(pointer)
                    .is_some_and(|value| values.contains(value)),
            });
            if matches {
                outcome = rule.outcome;
            }
        }
        outcome
    }
}

#[derive(Serialize)]
struct Ruling {
    revision_sha256: String,
    summary: Option<String>,
}

fn card_rulings(
    db: &Connection,
    spec: &SnapshotSpec,
) -> Result<HashMap<i64, Vec<Ruling>>, SnapshotError> {
    let mut statement = db.prepare(
        "SELECT a.card_key,r.revision_sha256,r.summary
         FROM rule_entry_cards a JOIN rule_entries r USING (rule_revision_id)
         WHERE a.card_key IS NOT NULL AND r.game_id = ?1 AND r.entry_type = 'rulings'
           AND r.is_registry = 1 AND coalesce(r.published_on, '') <= ?2
           AND coalesce(r.effective_on,'') <= ?2
           AND (r.effective_through IS NULL OR r.effective_through >= ?2)
         ORDER BY a.card_key,r.rule_id,r.revision_sha256",
    )?;
    let mut result = HashMap::<i64, Vec<Ruling>>::new();
    for entry in statement.query_map(params![spec.game_id, spec.as_of], |row| {
        Ok((
            row.get(0)?,
            Ruling {
                revision_sha256: row.get(1)?,
                summary: row.get(2)?,
            },
        ))
    })? {
        let (key, ruling) = entry?;
        result.entry(key).or_default().push(ruling);
    }
    Ok(result)
}

fn gameplay_hash(card: &Card, payload: &Value) -> Result<String, serde_json::Error> {
    fingerprint(&(
        "tcg.gameplay.v2",
        &card.name,
        &card.name_key,
        &card.layout,
        &card.language,
        &card.rules,
        &card.effect,
        &card.schema,
        payload,
    ))
}

fn editorial_hash(rulings: &[Ruling], embedding_text: &str) -> Result<String, serde_json::Error> {
    fingerprint(&(
        "tcg.editorial.v2",
        rulings,
        Vec::<Value>::new(),
        Value::Object(Default::default()),
        embedding_text,
    ))
}

fn fingerprint(input: &impl Serialize) -> Result<String, serde_json::Error> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(input)?)))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn evidence_rules_resolve_copy_limits_without_defaulting_to_legal() {
        let spec: SnapshotSpec = serde_json::from_value(json!({
            "game_id": "example",
            "as_of": "2026-11-29",
            "region": "global",
            "format_id": "test",
            "selection": { "kind": "catalog" },
            "rules": [
                {
                    "evidence": "Publisher eligibility",
                    "all": [{ "kind": "provider", "pointer": "/details/eligible", "values": [true] }],
                    "outcome": { "status": "legal", "copy_limit": 4 }
                },
                {
                    "evidence": "Publisher restricted list",
                    "all": [
                        { "kind": "current", "status": "legal" },
                        { "kind": "cards", "ids": ["example:a"] }
                    ],
                    "outcome": { "status": "limited_1", "copy_limit": 1 }
                }
            ]
        }))
        .unwrap();
        let mut card = Card {
            key: 1,
            id: "example:a".into(),
            source_id: None,
            name: "A".into(),
            name_key: "a".into(),
            layout: "single".into(),
            language: None,
            rules: String::new(),
            effect: String::new(),
            schema: "example.card.v2".into(),
            payload: "{}".into(),
        };
        let facts = CatalogFacts::default();
        let eligible = json!({"details": {"eligible": true}});
        assert_eq!(
            facts.evaluate(&spec, &card, &Value::Null, &Value::Null, Outcome::UNKNOWN),
            Outcome::UNKNOWN
        );
        assert_eq!(
            facts.evaluate(&spec, &card, &Value::Null, &eligible, Outcome::UNKNOWN),
            Outcome {
                status: Status::Limited1,
                copy_limit: Some(1)
            }
        );
        card.id = "example:b".into();
        assert_eq!(
            facts.evaluate(&spec, &card, &Value::Null, &eligible, Outcome::UNKNOWN),
            Outcome {
                status: Status::Legal,
                copy_limit: Some(4)
            }
        );
    }
}
