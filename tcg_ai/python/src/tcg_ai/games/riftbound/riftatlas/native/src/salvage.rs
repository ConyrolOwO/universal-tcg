//! Export independently authenticated replay decisions, including safe rejoin segments.

use std::path::Path;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    driver::{self, AnchoredProof, DriverOptions, DriverReport, RecoverySite, RecoveryTrial},
    segment_export::SegmentExport,
};

pub(crate) fn run(args: &[String], cohort: &[&str]) -> Result<(), String> {
    let games = match args {
        [] => cohort.to_vec(),
        [flag, selected] if flag == "--games" => selected.split(',').map(str::trim).collect(),
        _ => return Err("usage: riftatlas-replay salvage [--games GAME,OTHER]".into()),
    };
    if games.is_empty()
        || games.iter().any(|game| !cohort.contains(game))
        || games
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != games.len()
    {
        return Err("segment export requires distinct Track A cohort IDs".into());
    }
    let root = crate::review_dir().join("segments");
    std::fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    let mut export = SegmentExport::new();
    let mut evidence = Vec::with_capacity(games.len());
    let options = DriverOptions::default();
    for (ordinal, game) in games.iter().enumerate() {
        let entry = collect_game(ordinal, game, &options, &mut export);
        let record = match entry {
            Ok(record) => record,
            Err(error) => return Err(format!("{game}: {error}")),
        };
        println!(
            "{}",
            json!({
                "game": game,
                "prefixDecisions": record["prefixDecisions"],
                "recovery": record["recovery"],
            })
        );
        evidence.push(record);
    }
    let exported = export.finish(&root)?;
    let package =
        std::fs::read(crate::pack_path()).map_err(|error| format!("read audit pack: {error}"))?;
    let manifest = json!({
        "schemaVersion": 1,
        "packSha256": format!("{:x}", Sha256::digest(&package)),
        "kernelBaseline": std::env::var("RIFTATLAS_KERNEL_REV").ok(),
        "games": evidence,
        "export": exported,
    });
    write_json(&root.join("manifest.json"), &manifest)?;
    println!(
        "{}",
        json!({"manifest": root.join("manifest.json"), "export": exported})
    );
    Ok(())
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let data = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
    crate::write_new(path, data).map_err(|error| format!("write {}: {error}", path.display()))
}

fn collect_game(
    ordinal: usize,
    game: &str,
    options: &DriverOptions,
    export: &mut SegmentExport,
) -> Result<Value, String> {
    let report = driver::run_game(game, options)?;
    let mut prefix_count = 0;
    for (proof, source) in labels(&report, report.first_main_raw) {
        export.add(ordinal, 0, proof, source)?;
        prefix_count += 1;
    }
    let recovery = report.recovery_site.as_ref().map_or_else(
        || Ok(json!({"status": "no_supported_rejoin"})),
        |site| recover(ordinal, game, options, site, export),
    )?;
    Ok(json!({
        "game": game,
        "firstMainRaw": report.first_main_raw,
        "prefixDecisions": prefix_count,
        "firstGapRaw": report.divergence.as_ref().and_then(|gap| gap.target_raw),
        "recovery": recovery,
    }))
}

fn labels(
    report: &DriverReport,
    earliest_raw: usize,
) -> impl Iterator<Item = (&AnchoredProof, usize)> {
    report.proofs.iter().filter_map(move |proof| {
        let source = proof.human_source_raw?;
        (proof.raw_from >= earliest_raw && proof.proof.is_some()).then_some((proof, source))
    })
}

fn recover(
    ordinal: usize,
    game: &str,
    options: &DriverOptions,
    site: &RecoverySite,
    export: &mut SegmentExport,
) -> Result<Value, String> {
    let mut branches = Vec::with_capacity(site.candidates.len());
    for &candidate in &site.candidates {
        let trial = RecoveryTrial {
            site: site.clone(),
            candidate,
        };
        match driver::run_branch(game, options, Some(&trial)) {
            Ok(branch) => branches.push(branch),
            Err(error) => {
                return Ok(json!({
                    "status": "trial_failed",
                    "gapRaw": site.gap_raw,
                    "branches": site.candidates.len(),
                    "error": error,
                }));
            }
        }
    }
    let common = branches.first().and_then(|branch| branch.rejoin.as_ref());
    let Some(common) = common.filter(|anchor| {
        branches
            .iter()
            .all(|branch| branch.rejoin.as_ref() == Some(anchor))
    }) else {
        return Ok(json!({
            "status": "no_common_anchor",
            "gapRaw": site.gap_raw,
            "windowEndRaw": site.window_end_raw,
            "branches": branches.len(),
            "anchors": branches.iter().map(|branch| branch.rejoin.as_ref().map(|anchor| anchor.raw)).collect::<Vec<_>>(),
        }));
    };

    let mut count = 0;
    for (first, source) in labels(&branches[0], common.raw) {
        if branches[1..].iter().all(|branch| {
            labels(branch, common.raw)
                .any(|(other, observed)| source == observed && same_label(first, other))
        }) {
            export.add(ordinal, 1, first, source)?;
            count += 1;
        }
    }
    Ok(json!({
        "status": "recovered",
        "gapRaw": site.gap_raw,
        "anchorRaw": common.raw,
        "anchorSha256": common.digest,
        "branches": branches.len(),
        "history": "unknown_before_anchor",
        "decisionCount": count,
        "nextGapRawByBranch": branches.iter().map(|branch| branch.divergence.as_ref().and_then(|gap| gap.target_raw)).collect::<Vec<_>>(),
    }))
}

fn same_label(first: &AnchoredProof, other: &AnchoredProof) -> bool {
    let Some(first_proof) = first.proof.as_ref() else {
        return false;
    };
    let Some(other_proof) = other.proof.as_ref() else {
        return false;
    };
    first.decision == other.decision
        && first.raw_from == other.raw_from
        && first.checkpoint_raw == other.checkpoint_raw
        && first_proof.ir_sha256 == other_proof.ir_sha256
        && first_proof.ir_viewer == other_proof.ir_viewer
        && first_proof.wire_path == other_proof.wire_path
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feat4_proof::DecisionProof;

    #[test]
    fn consensus_checks_observation_action_and_exact_state_window() {
        let proof = AnchoredProof {
            decision: 42,
            raw_from: 10,
            raw_target: 11,
            checkpoint_raw: Some(12),
            human_source_raw: Some(11),
            proof: Some(DecisionProof::default()),
            error: None,
        };
        assert!(same_label(&proof, &proof));
        let mut other = proof.clone();
        other.proof.as_mut().unwrap().ir_sha256 = "other".into();
        assert!(!same_label(&proof, &other));
        other = proof.clone();
        other.proof.as_mut().unwrap().wire_path = vec![[0; 4]];
        assert!(!same_label(&proof, &other));
        other = proof.clone();
        other.checkpoint_raw = Some(13);
        assert!(!same_label(&proof, &other));
    }
}
