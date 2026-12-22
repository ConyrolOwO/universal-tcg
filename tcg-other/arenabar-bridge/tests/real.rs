//! 真实归档仅在显式设置 ARENABAR_ARCHIVE_DIR 后读取。测试结果只写独占临时目录。

use std::{
    env, fs,
    path::Path,
    process::{self, Command},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Result, ensure};
use serde_json::Value;

fn run(args: &[&str], path: Option<&Path>) -> Result<Vec<u8>> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_arenabar-bridge"));
    command.args(args).env_remove("ARENABAR_OUT_DIR");
    if let Some(path) = path {
        command.arg(path);
    }
    if args[0] == "inspect" {
        // 二次重放必须能脱离原始归档和 UI 目录。
        command
            .env_remove("ARENABAR_ARCHIVE_DIR")
            .env_remove("ARENABAR_UI_CATALOG");
    }
    let output = command.output()?;
    ensure!(
        output.status.success(),
        "{} failed ({})",
        args[0],
        output.status
    );
    Ok(output.stdout)
}

fn check_conversion(root: &Path) -> Result<()> {
    run(
        &[
            "convert",
            "--limit",
            "4",
            "--export-snapshots",
            "--export-ui-replay",
            "--out-dir",
        ],
        Some(root),
    )?;
    let manifest: Value = serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
    ensure!(manifest.is_object(), "expected a manifest object");
    ensure!(manifest["allow_banned"] == false, "default policy changed");
    let cards: Value = serde_json::from_slice(&fs::read(root.join("unimplemented_cards.json"))?)?;
    ensure!(cards["selected_games"] == 4, "missing selected deck lists");
    let summary: Value = serde_json::from_slice(&fs::read(root.join("divergence_summary.json"))?)?;
    ensure!(summary["selected_games"] == 4, "missing diagnostics");
    let report = fs::read_to_string(root.join("report.jsonl"))?;
    ensure!(report.lines().count() == 4, "expected four report entries");
    for line in report.lines() {
        ensure!(
            serde_json::from_str::<Value>(line)?.is_object(),
            "invalid report row"
        );
    }
    // 可选点名本机已核验的正例。避免把特定归档的索引写死在测试里。
    if let Ok(series) = env::var("ARENABAR_SMOKE_SERIES")
        && !series.is_empty()
    {
        let output = root.join("positive");
        let flags = [
            "convert",
            "--series",
            &series,
            "--export-snapshots",
            "--export-ui-replay",
            "--out-dir",
        ];
        run(&flags, Some(&output))?;
        let verified: Value =
            serde_json::from_slice(&run(&["inspect"], Some(&output.join("games")))?)?;
        let snapshots: Value =
            serde_json::from_slice(&run(&["inspect"], Some(&output.join("snapshots")))?)?;
        ensure!(
            verified["passed"].as_u64().unwrap_or(0) > 0
                && snapshots["passed"].as_u64().unwrap_or(0) > 0,
            "missing successful replay or snapshot"
        );
        let mut retry = flags.to_vec();
        retry.insert(1, "--resume");
        let resumed: Value = serde_json::from_slice(&run(&retry, Some(&output))?)?;
        ensure!(
            resumed["counts"]["skipped_resume"] == verified["passed"],
            "resume count mismatch"
        );
    }
    let games = root.join("games");
    if games.is_dir() {
        for entry in fs::read_dir(games)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_string_lossy()
                .ends_with(".kernel_replay.json")
            {
                run(&["inspect"], Some(&entry.path()))?;
            }
        }
    }
    if let Ok(series) = env::var("ARENABAR_WAIVED_SERIES")
        && !series.is_empty()
    {
        check_waiver(&root.join("waived"), &series)?;
    }
    Ok(())
}

/// 由调用方提供一组在当前包下能成功重放的禁卡局。所有破坏性变体仅写入临时目录。
fn check_waiver(root: &Path, series: &str) -> Result<()> {
    let args = [
        "convert",
        "--series",
        series,
        "--allow-banned",
        "--export-snapshots",
        "--export-ui-replay",
        "--out-dir",
    ];
    let manifest: Value = serde_json::from_slice(&run(&args, Some(root))?)?;
    let source: Value = serde_json::from_slice(&fs::read(root.join("source.json"))?)?;
    ensure!(manifest["allow_banned"] == true && source["allow_banned"] == true);
    ensure!(manifest["with_banned_cards"] == source["with_banned_cards"]);
    let games = root.join("games");
    run(&["inspect"], Some(&games))?;
    run(&["inspect"], Some(&root.join("snapshots")))?;
    let mut waived = 0;
    for entry in fs::read_dir(games)? {
        let path = entry?.path();
        let game: Value = serde_json::from_slice(&fs::read(&path)?)?;
        let banned: Vec<String> = serde_json::from_value(game["banned_cards_present"].clone())?;
        ensure!(game["banlist_waived"] == !banned.is_empty());
        if banned.is_empty() {
            continue;
        }
        waived += 1;
        ensure!(banned.windows(2).all(|p| p[0] < p[1]));
        let key = format!("{}_{}", series, game["slot"].as_str().unwrap());
        let ui: Value = serde_json::from_slice(&fs::read(root.join(format!("ui/{key}.json")))?)?;
        ensure!(
            ui["ui_compatibility"]["importable"] == false
                && ui["ui_compatibility"]["reason"] == "banlist_waived"
                && ui["session"]["seed"].is_null()
        );
        run(&["inspect", "--step", "0"], Some(&path))?;
        let tampered = root.join("tampered.kernel_replay.json");
        let mut other_index = game.clone();
        other_index["verification"]["snapshot_index_sha256"] = Value::String("0".repeat(64));
        fs::write(&tampered, serde_json::to_vec(&other_index)?)?;
        ensure!(run(&["inspect"], Some(&tampered)).is_err());
        for (field, value) in [
            ("banlist_waived", Value::Bool(false)),
            ("banned_cards_present", Value::Array(vec![])),
        ] {
            let mut copy = game.clone();
            copy[field] = value;
            fs::write(&tampered, serde_json::to_vec(&copy)?)?;
            ensure!(run(&["inspect"], Some(&tampered)).is_err());
            ensure!(run(&["inspect", "--step", "0"], Some(&tampered)).is_err());
        }
    }
    ensure!(waived > 0 && manifest["with_banned_cards"] == waived);
    ensure!(
        run(
            &["convert", "--series", series, "--resume", "--out-dir"],
            Some(root)
        )
        .is_err()
    );
    let mut resume = args.to_vec();
    resume.insert(1, "--resume");
    let resumed: Value = serde_json::from_slice(&run(&resume, Some(root))?)?;
    ensure!(resumed["with_banned_cards"] == waived);
    ensure!(
        resumed["counts"]["skipped_resume"]
            == waived + manifest["standard_clean"].as_u64().unwrap()
    );
    Ok(())
}

#[test]
fn explicit_archive_smoke() -> Result<()> {
    if env::var_os("ARENABAR_ARCHIVE_DIR").is_none_or(|s| s.is_empty()) {
        eprintln!("skipped real archive smoke (ARENABAR_ARCHIVE_DIR unset)");
        return Ok(());
    }
    ensure!(
        env::var_os("ARENABAR_PACK").is_some(),
        "set ARENABAR_PACK for the real archive smoke"
    );
    let audit: Value = serde_json::from_slice(&run(&["audit-cards", "--limit", "4"], None)?)?;
    ensure!(audit["games"] == 4, "expected four audited games");

    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-smoke-{}-{nonce}", process::id()));
    // 排他创建。遇到重名直接返回，绝不接管或清理已有目录。
    fs::create_dir(&root)?;
    let result = check_conversion(&root);
    ensure!(
        root.canonicalize()? == root && root.parent() == Some(parent.as_path()),
        "temporary path changed"
    );
    fs::remove_dir_all(root)?;
    result
}
