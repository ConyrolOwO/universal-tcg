//! 真实归档仅在显式设置 ARENABAR_ARCHIVE_DIR 后读取。测试结果只写独占临时目录。

use std::{
    env, fs,
    path::Path,
    process::{self, Command},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Result, ensure};
use serde_json::Value;

#[path = "real/w3_cards.rs"]
mod w3_cards;
#[path = "real/w3_states.rs"]
mod w3_states;
#[path = "real/w3_triggers.rs"]
mod w3_triggers;
#[path = "real/wave3.rs"]
mod wave3;
#[path = "real/wave4.rs"]
mod wave4;
#[path = "real/wave5.rs"]
mod wave5;
#[path = "real/wave6.rs"]
mod wave6;

#[test]
fn wave_six_real_regressions() -> Result<()> {
    if env::var_os("ARENABAR_WAVE6").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-wave6-{}-{nonce}", process::id()));
    fs::create_dir(&root)?;
    let result = wave6::check(&root);
    ensure!(root.canonicalize()? == root && root.parent() == Some(parent.as_path()));
    fs::remove_dir_all(root)?;
    result
}

#[test]
fn wave_five_real_regressions() -> Result<()> {
    if env::var_os("ARENABAR_WAVE5").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-wave5-{}-{nonce}", process::id()));
    fs::create_dir(&root)?;
    let result = wave5::check(&root);
    ensure!(root.canonicalize()? == root && root.parent() == Some(parent.as_path()));
    fs::remove_dir_all(root)?;
    result
}

#[test]
fn wave_four_real_regressions() -> Result<()> {
    if env::var_os("ARENABAR_WAVE4").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-wave4-{}-{nonce}", process::id()));
    fs::create_dir(&root)?;
    let result = wave4::check(&root);
    ensure!(root.canonicalize()? == root && root.parent() == Some(parent.as_path()));
    fs::remove_dir_all(root)?;
    result
}

#[test]
fn wave_three_real_regressions() -> Result<()> {
    if env::var_os("ARENABAR_WAVE3").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-wave3-{}-{nonce}", process::id()));
    fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        for (name, check) in [
            ("cards", w3_cards::check as fn(&Path) -> Result<()>),
            ("states", w3_states::check),
            ("triggers", w3_triggers::check),
            ("payments", wave3::check),
        ] {
            let folder = root.join(name);
            fs::create_dir(&folder)?;
            check(&folder)?;
        }
        Ok(())
    })();
    ensure!(root.canonicalize()? == root && root.parent() == Some(parent.as_path()));
    fs::remove_dir_all(root)?;
    result
}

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

// 仅在明确配置 Wave 1 包及官方归档时启用。通过原命令与整局成功分开断言。
fn wave_case(root: &Path, series: &str) -> Result<Vec<Value>> {
    let out = root.join(series);
    run(
        &[
            "convert",
            "--series",
            series,
            "--allow-banned",
            "--export-snapshots",
            "--out-dir",
        ],
        Some(&out),
    )?;
    let records = fs::read_to_string(out.join("report.jsonl"))?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?;
    ensure!(
        records
            .first()
            .is_some_and(|x| x["series"] == series && x["slot"] == "G01"),
        "missing {series}"
    );
    Ok(records)
}

// CR 417.5。旧样本在原断言之前还有未记录随机结果的回收。
// 精确核对新的首个阻断，不允许把缺证记成外部违规或生成成功文件。
fn missing_order(root: &Path, series: &str, command: u64) -> Result<()> {
    let rows = wave_case(root, series)?;
    let row = &rows[0];
    ensure!(
        row["status"] == "failed_action_mismatch"
            && row["reason"] == "unproven simultaneous recycle order"
            && row["diagnostic"]["source_intent"]["end_index"] == command
            && row["diagnostic"]["source_intent"]["unproven_recycle"] == true
            && row["diagnostic"]["external_violation"].is_null()
            && !root
                .join(series)
                .join("games")
                .join(format!("{series}_G01.kernel_replay.json"))
                .exists(),
        "{series} expected missing order at {command}, got {} / {}",
        row["reason"],
        row["diagnostic"]["source_intent"]["end_index"]
    );
    Ok(())
}

fn archived_993(series: &str) -> Result<Option<Value>> {
    let Some(dir) = env::var_os("ARENABAR_ARCHIVED_993") else {
        return Ok(None);
    };
    let path = Path::new(&dir)
        .join("games")
        .join(format!("{series}_G01.kernel_replay.json"));
    let pack = env::var("ARENABAR_ARCHIVED_993_PACK").ok();
    let sha = env::var("ARENABAR_ARCHIVED_993_PACK_SHA256").ok();
    let verified: Value = match (pack.as_deref(), sha.as_deref()) {
        (Some(p), Some(h)) => serde_json::from_slice(&run(
            &["inspect", "--pack", p, "--pack-sha256", h],
            Some(&path),
        )?)?,
        _ => serde_json::from_slice(&run(&["inspect"], Some(&path))?)?,
    };
    let replay: Value = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        verified["step"].is_number()
            && verified["step"] == replay["verification"]["verified_steps"]
            && verified["checkpoint_sha256"].is_string()
            && verified["checkpoint_sha256"] == replay["verification"]["checkpoint_sha256"]
            && verified["scores"] == replay["verification"]["final_scores"]
            && replay["outcome"] == "concession"
    );
    ensure!(
        replay["verification"]["reached_terminal"] == true
            && replay["verification"]["source_score_matches"] == true
    );
    Ok(Some(replay))
}

fn check_wave(root: &Path) -> Result<()> {
    for (series, at) in [("M12700", 13), ("M02165", 13), ("M00183", 24)] {
        missing_order(root, series, at)?;
    }
    // RB-BRIDGE-001..018、RB-OURS-001..003。要求真的经过原命令，单纯多走几步不能通过。
    for (series, command) in [
        ("M00043", 10),
        ("M00054", 10),
        ("M00090", 10),
        ("M04677", 11),
        ("M05331", 13),
        ("M00907", 13),
        ("M09964", 19),
        ("M03840", 13),
        ("M00732", 20),
        ("M00598", 36),
        ("M02481", 18),
        ("M06792", 43),
        ("M08710", 49),
        ("M09735", 40),
        ("M02188", 39),
        ("M15562", 18),
        ("M05632", 10),
        ("M09053", 10),
        ("M06043", 17),
        ("M06003", 18),
        ("M00993", 101),
        ("M01026", 19),
        ("M00739", 19),
        ("M10471", 19),
        ("M01168", 14),
        ("M03588", 14),
        ("M06310", 20),
        ("M00023", 21),
        ("M00007", 46),
        ("M00057", 24),
        ("M00225", 31),
        ("M04148", 19),
        ("M00168", 19),
        ("M04830", 16),
        ("M05343", 16),
        ("M14641", 47),
    ] {
        let rows = wave_case(root, series)?;
        let r = &rows[0];
        let at = r["diagnostic"]["source_intent"]["end_index"].as_u64();
        ensure!(
            r["status"]
                .as_str()
                .is_some_and(|v| v.starts_with("converted_"))
                || at.is_some_and(|i| i > command),
            "{series} did not pass command {command}: {at:?}"
        );
        eprintln!("{series}/G01 passed command {command}");
    }
    for (series, status) in [
        ("M01073", "converted_played_exact"),
        ("M06558", "converted_conceded_exact"),
        ("M02904", "converted_conceded_exact"),
        ("M11893", "converted_conceded_exact"),
    ] {
        let rows = wave_case(root, series)?;
        ensure!(rows[0]["status"] == status, "{series} unexpected terminal");
        for child in ["games", "snapshots"] {
            let report: Value =
                serde_json::from_slice(&run(&["inspect"], Some(&root.join(series).join(child)))?)?;
            ensure!(
                report["passed"].as_u64().unwrap_or(0) > 0,
                "{series} missing {child}"
            );
        }
        eprintln!("{series}/G01 {status} verified");
    }
    // 拒付成链、提前锁定、迟选玩家、错误免除装配费、先付后问均不能以补选放行。
    for (series, cmd, reason) in [
        ("M02747", 13, "chooseTargets / TriggerTarget"),
        ("M10676", 13, "chooseTargets / TriggerTarget"),
        ("M00728", 17, "chooseTargets / TriggerObjectFee"),
        ("M00486", 13, "confirmPromptChoice / TriggerOpponent"),
        ("M01192", 13, "confirmPromptChoice / TriggerOpponent"),
        // 旧批次仍按原摘要 inspect。重新导入时，漏付、定案前响应与提前横置都要拒绝。
        ("M13860", 17, "unpaid equipment attachment"),
        ("M12553", 16, "unpaid equipment attachment"),
        ("M03330", 14, "unpaid equipment attachment"),
        ("M00757", 16, "unpaid equipment attachment"),
        ("M02111", 54, "tag selection after reaction"),
        ("M14062", 124, "confirmOptional / TriggerFee"),
        ("M10382", 18, "deflect paid before echo"),
        ("M01000", 21, "instructed play omitted banishment"),
        ("M11134", 19, "unproven simultaneous prediction order"),
    ] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["reason"] == reason
                && rows[0]["diagnostic"]["source_intent"]["end_index"] == cmd,
            "{series} changed rejection"
        );
        eprintln!("{series}/G01 rejected command {cmd}");
    }
    for (series, count) in [("M03052", 2), ("M11494", 1)] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows.iter()
                .take(count)
                .filter(|x| x["status"] == "failed_setup"
                    && x["reason"] == "illegal_deck"
                    && x["verified_steps"] == 0)
                .count()
                == count,
            "{series} illegal deck"
        );
        eprintln!("{series} {count} illegal deck(s) rejected");
    }
    Ok(())
}

#[test]
fn wave_one_real_regressions() -> Result<()> {
    if env::var_os("ARENABAR_WAVE1").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-wave1-{}-{nonce}", process::id()));
    fs::create_dir(&root)?;
    let result = check_wave(&root);
    ensure!(
        root.canonicalize()? == root && root.parent() == Some(parent.as_path()),
        "temporary path changed"
    );
    fs::remove_dir_all(root)?;
    result
}

#[path = "real/cards.rs"]
mod cards;
#[path = "real/states.rs"]
mod states;
#[path = "real/triggers.rs"]
mod triggers;

fn passed(root: &Path, series: &str, command: u64) -> Result<()> {
    let rows = wave_case(root, series)?;
    let row = &rows[0];
    let at = row["diagnostic"]["source_intent"]["end_index"].as_u64();
    ensure!(
        row["status"]
            .as_str()
            .is_some_and(|s| s.starts_with("converted_"))
            || at.is_some_and(|i| i > command),
        "{series} did not pass command {command}: {at:?}"
    );
    eprintln!("{series}/G01 passed command {command}");
    Ok(())
}

#[test]
fn wave_two_real_regressions() -> Result<()> {
    if env::var_os("ARENABAR_WAVE2").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let parent = env::temp_dir().canonicalize()?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root = parent.join(format!("arenabar-wave2-{}-{nonce}", process::id()));
    fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        for (name, check) in [
            ("cards", cards::check as fn(&Path) -> Result<()>),
            ("states", states::check),
            ("triggers", triggers::check),
            ("diagnostics", check_diagnostics),
        ] {
            let folder = root.join(name);
            fs::create_dir(&folder)?;
            check(&folder)?;
        }
        Ok(())
    })();
    ensure!(root.canonicalize()? == root && root.parent() == Some(parent.as_path()));
    fs::remove_dir_all(root)?;
    result
}

fn check_diagnostics(root: &Path) -> Result<()> {
    for (series, command) in [
        ("M00081", 22),
        ("M00007", 77),
        ("M12284", 12),
        ("M00721", 27),
        ("M00654", 15),
        ("M02944", 121),
        ("M13268", 62),
    ] {
        passed(root, series, command)?;
    }
    for (series, code, count) in [
        ("M07870", "RB-THEIRS-005", 1),
        ("M12553", "RB-THEIRS-004", 1),
        ("M02111", "RB-THEIRS-008", 1),
        ("M00533", "RB-THEIRS-009", 1),
        ("M01911", "RB-THEIRS-008", 1),
        ("M12115", "RB-THEIRS-009", 1),
        ("M00486", "RB-THEIRS-003", 1),
        ("M02884", "RB-THEIRS-002", 1),
        ("M02747", "RB-THEIRS-001", 1),
        ("M03052", "RB-THEIRS-006", 2),
        ("M11494", "RB-THEIRS-006", 1),
    ] {
        let rows = wave_case(root, series)?;
        let summary: Value = serde_json::from_slice(&fs::read(
            root.join(series).join("divergence_summary.json"),
        )?)?;
        ensure!(
            rows[0]["status"]
                .as_str()
                .is_some_and(|s| s.starts_with("failed_"))
                && rows[0]["diagnostic"]["external_violation"] == code
                && summary["known_external_violations"][code] == count,
            "{series} {code}"
        );
    }
    Ok(())
}
