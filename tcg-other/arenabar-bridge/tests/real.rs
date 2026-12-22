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
