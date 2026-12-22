//! 两份榜单使用同一批筛选后的局。构筑按初始物理副本统计，失败只看首个阻断点。
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use tcg_pack::{ArchivedGamePack, ArchivedLegalityStatus, ArchivedSlotStatus, CardDefId};

use crate::Assets;

fn slot_counts(pack: &ArchivedGamePack, def: CardDefId) -> Result<(usize, usize)> {
    let span = &pack.cards[def.0 as usize].slots;
    let count = span.len.to_native() as usize;
    if count == 0 {
        // 空跨度的起点不引用共享表。
        return Ok((0, 0));
    }
    let start = span.start.to_native() as usize;
    let slots = pack
        .bytecode
        .slots
        .get(start..)
        .and_then(|tail| tail.get(..count))
        .context("invalid card slot span")?;
    let missing = slots
        .iter()
        .filter(|s| matches!(s.status, ArchivedSlotStatus::Unimplemented))
        .count();
    Ok((count, missing))
}

pub fn card_slots(pack: &ArchivedGamePack, def: CardDefId) -> Value {
    let (count, missing) = slot_counts(pack, def).expect("slot spans checked by Diagnostics::new");
    json!({"count":count, "unimplemented":missing, "all_unimplemented":count > 0 && missing == count})
}

#[derive(Serialize)]
struct Presence {
    card_id: String,
    total_slot_count: usize,
    unimplemented_slot_count: usize,
    is_banned: bool,
    games_present: usize,
    copies_total: usize,
}

#[derive(Serialize, Default)]
struct Blocker {
    card_id: String,
    blocked_games: usize,
    played_blocked: usize,
    concession_blocked: usize,
    sample_series: String,
    sample_slot: String,
}

#[derive(Clone, Serialize, Eq, PartialEq, Ord, PartialOrd)]
struct BucketKey {
    status: String,
    command_type: Option<String>,
    window: Option<String>,
    schema: Option<String>,
    state_diff_fields: Vec<String>,
    subject_card_id: Option<String>,
}

#[derive(Default)]
struct Bucket {
    games: usize,
    samples: Vec<Value>,
}

impl Bucket {
    fn add(&mut self, entry: &Value) {
        let d = &entry["diagnostic"];
        self.games += 1;
        // 不复制原始意图、候选、实体字典或对局私有状态。保留定位首分歧所需的坐标。
        self.samples.push(json!({
            "series":entry["series"], "slot":entry["slot"], "outcome":entry["outcome"],
            "verified_steps":entry["verified_steps"], "reason":entry["reason"],
            "command_index":d["source_intent"]["source"]["command_index"],
            "turn":d["turn"], "actor":d["actor"], "phase":d["phase"],
            "window":d["window"], "legal_count":d["legal_count"],
        }));
        fn order(v: &Value) -> (u64, Option<&str>, Option<&str>) {
            (
                v["verified_steps"].as_u64().unwrap_or(u64::MAX),
                v["series"].as_str(),
                v["slot"].as_str(),
            )
        }
        self.samples
            .sort_unstable_by(|a, b| order(a).cmp(&order(b)));
        self.samples.truncate(5);
    }
}

#[derive(Default)]
pub struct Diagnostics {
    pack_sha256: String,
    pack_total_cards: usize,
    selected_games: usize,
    games_missing_deck: usize,
    games_with_unmapped: usize,
    mapped_copies: usize,
    failed_setup: usize,
    missing_subject_games: usize,
    partial_subject_games: usize,
    presence: BTreeMap<CardDefId, Presence>,
    blockers: BTreeMap<String, Blocker>,
    buckets: BTreeMap<BucketKey, Bucket>,
    external: BTreeMap<String, usize>,
    unresolved: BTreeMap<BucketKey, Bucket>,
    external_setup: usize,
}

impl Diagnostics {
    pub fn new(assets: &Assets) -> Result<Self> {
        let pack = assets.pack.body;
        ensure!(
            pack.cards.len() == pack.legality.cards.len(),
            "invalid legality row count"
        );
        let mut result = Self {
            pack_sha256: assets.sha.clone(),
            pack_total_cards: pack.cards.len(),
            ..Self::default()
        };
        for (i, row) in pack.legality.cards.iter().enumerate() {
            let def = CardDefId(i.try_into()?);
            let (count, missing) = slot_counts(pack, def)?;
            if missing > 0 {
                result.presence.insert(
                    def,
                    Presence {
                        card_id: assets.cards.slug(def).to_owned(),
                        total_slot_count: count,
                        unimplemented_slot_count: missing,
                        is_banned: matches!(row.status, ArchivedLegalityStatus::Banned),
                        games_present: 0,
                        copies_total: 0,
                    },
                );
            }
        }
        Ok(result)
    }

    /// 每个入选索引调用一次，含开局失败和经复验的断点续转局。
    pub fn observe(&mut self, entry: &Value, physical: &[CardDefId]) {
        self.selected_games += 1;
        self.games_missing_deck += usize::from(physical.is_empty());
        self.mapped_copies += physical.len();
        let mut seen = BTreeSet::new();
        for id in physical {
            if let Some(card) = self.presence.get_mut(id) {
                card.copies_total += 1;
                card.games_present += usize::from(seen.insert(*id));
            }
        }
        let status = entry["status"].as_str().unwrap_or_default();
        self.games_with_unmapped += usize::from(status == "failed_unmapped_card");
        self.failed_setup += usize::from(status == "failed_setup");
        let violation = entry["diagnostic"]["external_violation"].as_str();
        if status == "failed_setup" && violation == Some("RB-THEIRS-006") {
            self.external_setup += 1;
            *self.external.entry("RB-THEIRS-006".into()).or_default() += 1;
        }
        if !matches!(status, "failed_action_mismatch" | "failed_state_divergence") {
            return;
        }

        let d = &entry["diagnostic"];
        let subject = d["subject_card_id"].as_str();
        let slots = &d["card_slots"];
        if slots["all_unimplemented"] == true {
            let card_id = subject.expect("a slot diagnostic identifies its subject");
            let card = self
                .blockers
                .entry(card_id.into())
                .or_insert_with(|| Blocker {
                    card_id: card_id.into(),
                    sample_series: entry["series"].as_str().unwrap().into(),
                    sample_slot: entry["slot"].as_str().unwrap().into(),
                    ..Blocker::default()
                });
            card.blocked_games += 1;
            card.played_blocked += usize::from(entry["outcome"] == "played");
            card.concession_blocked += usize::from(entry["outcome"] == "concession");
            return;
        }

        self.missing_subject_games += usize::from(subject.is_none());
        self.partial_subject_games +=
            usize::from(slots["unimplemented"].as_u64().is_some_and(|n| n > 0));
        let mut fields = d["state_diff"]
            .as_object()
            .map(|diff| diff.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        fields.sort_unstable();
        // 同类窗口不按 SeatId 或 ChainId 拆桶。选票的上下界属于 schema，原样参与比较。
        let window = d["window"]
            .as_str()
            .map(|w| w.split('(').next().unwrap().to_owned());
        let key = BucketKey {
            status: status.into(),
            command_type: d["command_type"].as_str().map(str::to_owned),
            window,
            schema: d["schema"].as_str().map(str::to_owned),
            state_diff_fields: fields,
            subject_card_id: subject.map(str::to_owned),
        };
        if let Some(code) = violation {
            *self.external.entry(code.to_owned()).or_default() += 1;
        } else {
            self.unresolved.entry(key.clone()).or_default().add(entry);
        }
        self.buckets.entry(key).or_default().add(entry);
    }

    fn blocked_games(&self) -> usize {
        self.blockers.values().map(|b| b.blocked_games).sum()
    }

    pub fn unimplemented_cards(&self) -> Value {
        let all = self
            .presence
            .values()
            .filter(|p| p.total_slot_count == p.unimplemented_slot_count)
            .count();
        let mut presence: Vec<_> = self
            .presence
            .values()
            .filter(|p| p.games_present > 0)
            .collect();
        presence.sort_unstable_by_key(|p| {
            (
                Reverse(p.games_present),
                Reverse(p.copies_total),
                &p.card_id,
            )
        });
        let mut blockers: Vec<_> = self.blockers.values().collect();
        blockers.sort_by_key(|b| Reverse(b.blocked_games));
        json!({
            "schema_version":1, "pack_sha256":self.pack_sha256,
            "pack_total_cards":self.pack_total_cards,
            "pack_cards_with_unimplemented_slots":self.presence.len(),
            "pack_all_unimplemented_cards":all,
            "pack_partially_unimplemented_cards":self.presence.len() - all,
            "selected_games":self.selected_games, "games_missing_deck":self.games_missing_deck,
            "games_with_unmapped":self.games_with_unmapped, "mapped_copies":self.mapped_copies,
            "blocked_games":self.blocked_games(), "by_blocker_games":blockers,
            "by_deck_presence_all_games":presence,
        })
    }

    fn ranked(all: &BTreeMap<BucketKey, Bucket>) -> (usize, Vec<Value>) {
        let games: usize = all.values().map(|b| b.games).sum();
        let mut buckets: Vec<_> = all.iter().collect();
        // BTreeMap 的键序也是同频桶的稳定次序，先计算全部分母再截取前三十。
        buckets.sort_by_key(|(_, bucket)| Reverse(bucket.games));
        let top: Vec<_> = buckets
            .iter()
            .take(30)
            .map(|(key, bucket)| {
                let mut item = json!(key);
                item["games"] = json!(bucket.games);
                item["share"] = json!(bucket.games as f64 / games as f64);
                item["samples"] = json!(bucket.samples);
                item
            })
            .collect();
        (games, top)
    }

    pub fn divergence_summary(&self) -> Value {
        let (games, top) = Self::ranked(&self.buckets);
        let (remaining, unresolved) = Self::ranked(&self.unresolved);
        json!({
            "schema_version":1, "pack_sha256":self.pack_sha256, "selected_games":self.selected_games,
            "failed_setup":self.failed_setup, "excluded_all_unimplemented":self.blocked_games(),
            "divergence_games":games, "missing_subject_games":self.missing_subject_games,
            "partial_subject_games":self.partial_subject_games,
            "bucket_count":self.buckets.len(), "top_30":top,
            "known_external_violations":self.external,
            "known_external_setup_games":self.external_setup,
            "known_external_divergence_games":games-remaining,
            "remaining_divergence_games":remaining,
            "remaining_top_30":unresolved,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_pack::{
        CardDef, CardLegality, GamePack, LegalityStatus, PackIdentity, SlotDef, SlotKind,
        SlotStatus, Span, encode_pack, read_pack,
    };

    #[test]
    fn presence_counts_both_decks_once_per_game_including_setup_failures() -> Result<()> {
        let mut pack = GamePack::default();
        use SlotStatus::{Executable, Unimplemented};
        for (name, statuses) in [
            ("none", vec![]),
            ("ready", vec![Executable]),
            ("missing", vec![Unimplemented]),
            ("mixed", vec![Unimplemented, Executable]),
            ("absent", vec![Unimplemented]),
        ] {
            let id = pack.strings.len() as u32;
            pack.strings.push(name.into());
            pack.cards.push(CardDef {
                card_id: id,
                name: id,
                name_key: id,
                layout: 0,
                gameplay_sha256: [0; 32],
                payload_schema: 0,
                payload_root: 0,
                payload: Default::default(),
                base_stats: vec![],
                keyword_mask: vec![],
                card_type_mask: vec![],
                play_slot: None,
                slots: Span {
                    start: pack.bytecode.slots.len() as u32,
                    len: statuses.len() as u32,
                },
            });
            let banned = name == "mixed";
            pack.legality.cards.push(CardLegality {
                status: if banned {
                    LegalityStatus::Banned
                } else {
                    LegalityStatus::Legal
                },
                copy_limit: Some(if banned { 0 } else { 3 }),
                exception: None,
            });
            pack.bytecode
                .slots
                .extend(statuses.into_iter().map(|status| SlotDef {
                    name: id,
                    kind: SlotKind::Effect,
                    binding: None,
                    status,
                    root: None,
                    instructions: Span::default(),
                    nodes: Span::default(),
                    operands: Span::default(),
                }));
        }
        let bytes = encode_pack(
            &PackIdentity {
                game_id: "riftbound".into(),
                snapshot_id: "test".into(),
                ir_abi_version: 1,
                dialect_abi_version: 1,
            },
            &pack,
        )?;
        let pack = read_pack(&bytes)?;
        let assets = Assets {
            cards: crate::CardMap::new(pack.body, None)?,
            pack,
            sha: crate::archive::digest(&bytes),
        };
        let mut stats = Diagnostics::new(&assets)?;
        let slots = |id| card_slots(assets.pack.body, CardDefId(id));
        assert_eq!(slots(0)["all_unimplemented"], false);
        assert_eq!(slots(2)["all_unimplemented"], true);
        assert_eq!(slots(3)["all_unimplemented"], false);
        stats.observe(
            &json!({"status":"failed_setup"}),
            &[0, 1, 2, 2, 3].map(CardDefId),
        );
        stats.observe(&json!({"status":"skipped_resume"}), &[3, 3].map(CardDefId));
        stats.observe(&json!({"status":"failed_unmapped_card"}), &[]);
        let report = stats.unimplemented_cards();
        assert_eq!(report["pack_total_cards"], 5);
        assert_eq!(report["pack_all_unimplemented_cards"], 2);
        assert_eq!(report["pack_partially_unimplemented_cards"], 1);
        assert_eq!(report["games_missing_deck"], 1);
        assert_eq!(report["games_with_unmapped"], 1);
        assert_eq!(report["mapped_copies"], 7);
        assert_eq!(
            report["by_deck_presence_all_games"],
            json!([
                {"card_id":"mixed","total_slot_count":2,"unimplemented_slot_count":1,"games_present":2,"copies_total":3,"is_banned":true},
                {"card_id":"missing","total_slot_count":1,"unimplemented_slot_count":1,"games_present":1,"copies_total":2,"is_banned":false},
            ])
        );
        assert_eq!(stats.divergence_summary()["top_30"], json!([]));
        Ok(())
    }

    #[test]
    fn only_fully_missing_subjects_are_blockers_and_samples_are_shortest() {
        let mut stats = Diagnostics::default();
        let mut entry = json!({
            "series":"M1", "slot":"G1", "outcome":"played", "status":"failed_action_mismatch",
            "diagnostic":{
                "subject_card_id":"card", "command_type":"playCard", "schema":"Option",
                "card_slots":{"count":1,"unimplemented":1,"all_unimplemented":true},
                "state_diff":{"units":[], "hands":[]},
                "source_intent":{"source":{"command_index":7},"private":"must-not-copy"}
            }
        });
        stats.observe(&entry, &[]);
        entry["slot"] = json!("G2");
        entry["outcome"] = json!("concession");
        entry["status"] = json!("failed_state_divergence");
        stats.observe(&entry, &[]);
        assert_eq!(
            stats.unimplemented_cards()["by_blocker_games"],
            json!([{
                "card_id":"card", "blocked_games":2, "played_blocked":1, "concession_blocked":1,
                "sample_series":"M1", "sample_slot":"G1",
            }])
        );
        entry["diagnostic"]["card_slots"] =
            json!({"count":2,"unimplemented":1,"all_unimplemented":false});
        for (n, steps) in [21, 5, 9, 5, 8, 17, 3].into_iter().enumerate() {
            entry["series"] = json!(format!("M{}", n + 2));
            entry["verified_steps"] = json!(steps);
            entry["diagnostic"]["window"] = json!(format!("Main(SeatId({}))", n % 2));
            stats.observe(&entry, &[]);
        }
        entry["diagnostic"]["card_slots"] = Value::Null;
        entry["diagnostic"]["subject_card_id"] = Value::Null;
        entry["series"] = json!("M9");
        stats.observe(&entry, &[]);
        let summary = stats.divergence_summary();
        assert_eq!(summary["excluded_all_unimplemented"], 2);
        assert_eq!(summary["partial_subject_games"], 7);
        assert_eq!(summary["missing_subject_games"], 1);
        assert_eq!(summary["divergence_games"], 8);
        let top = &summary["top_30"][0];
        assert_eq!(top["games"], 7);
        assert_eq!(top["share"], 0.875);
        assert_eq!(top["window"], "Main");
        assert_eq!(top["state_diff_fields"], json!(["hands", "units"]));
        let samples = top["samples"].as_array().unwrap();
        assert_eq!(samples[0]["command_index"], 7);
        assert_eq!(
            samples
                .iter()
                .map(|s| s["series"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["M8", "M3", "M5", "M6", "M4"]
        );
        assert!(!summary.to_string().contains("must-not-copy"));
    }

    #[test]
    fn external_tags_preserve_failures_and_do_not_subtract_setup_or_missing_twice() {
        let mut stats = Diagnostics::default();
        for (status, code, missing) in [
            ("failed_setup", Some("RB-THEIRS-006"), false),
            ("failed_action_mismatch", Some("RB-THEIRS-002"), false),
            ("failed_action_mismatch", None, false),
            ("failed_state_divergence", Some("RB-THEIRS-002"), true),
            ("converted_played_exact", Some("RB-THEIRS-003"), false),
        ] {
            stats.observe(&json!({"status":status,"series":"m","slot":"g","diagnostic":{
                "subject_card_id":"x","external_violation":code,"card_slots":{"all_unimplemented":missing}}}),&[]);
        }
        let s = stats.divergence_summary();
        assert_eq!(
            s["known_external_violations"],
            json!({"RB-THEIRS-006":1,"RB-THEIRS-002":1})
        );
        assert_eq!(s["divergence_games"], 2);
        assert_eq!(s["failed_setup"], 1);
        assert_eq!(s["top_30"][0]["games"], 2);
        assert_eq!(s["remaining_top_30"][0]["games"], 1);
        assert_eq!(s["remaining_top_30"][0]["share"], 1.0);
        assert_eq!(s["known_external_divergence_games"], 1);
        assert_eq!(s["remaining_divergence_games"], 1);
    }

    #[test]
    fn top_thirty_shares_use_every_divergence() {
        let mut stats = Diagnostics::default();
        for n in 0..31 {
            stats.observe(
                &json!({
                    "status":"failed_action_mismatch",
                    "diagnostic":{"subject_card_id":format!("card-{n:02}")},
                }),
                &[],
            );
        }
        let summary = stats.divergence_summary();
        assert_eq!(summary["bucket_count"], 31);
        let top = summary["top_30"].as_array().unwrap();
        assert_eq!(top.len(), 30);
        assert_eq!(top[0]["share"], 1.0 / 31.0);
        assert_eq!(top[29]["subject_card_id"], "card-29");
    }
}
