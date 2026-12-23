use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    missing_order(root, "M00025", 14)?;
    missing_order(root, "M01190", 42)?;
    missing_order(root, "M06848", 41)?;
    for (series, command) in [
        ("M00348", 80),
        ("M00052", 66),
        ("M02890", 32),
        ("M04745", 161),
        ("M06779", 100),
        ("M00789", 16),
        ("M07743", 12),
        ("M01939", 24),
        ("M07917", 14),
        ("M01886", 72),
        ("M01853", 79),
        ("M01742", 68),
        ("M01396", 11),
        ("M00016", 39),
        ("M14607", 23),
        ("M12584", 16),
        ("M00181", 20),
        ("M10781", 29),
        ("M12157", 19),
        ("M01654", 10),
        ("M08471", 13),
        ("M13121", 14),
        ("M13253", 18),
        ("M14708", 20),
        ("M10049", 19),
        ("M06011", 48),
    ] {
        passed(root, series, command)?;
    }
    for (series, tag) in [
        ("M00338", "RB-THEIRS-021"),
        ("M04240", "RB-THEIRS-020"),
        ("M00156", "RB-THEIRS-020"),
        ("M05363", "RB-THEIRS-010"),
        ("M07114", "RB-THEIRS-012"),
    ] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["diagnostic"]["external_violation"] == tag
                && rows[0]["status"]
                    .as_str()
                    .is_some_and(|s| s.starts_with("failed_")),
            "{series} missing {tag}"
        );
    }
    let rows = wave_case(root, "M04130")?;
    ensure!(rows[0]["reason"] == "unproven simultaneous prediction order");
    for (series, exact) in [
        ("M10539", "converted_conceded_exact"),
        ("M01848", "converted_conceded_exact"),
    ] {
        let rows = wave_case(root, series)?;
        ensure!(rows[0]["status"] == exact, "{series} regression");
        let replay: Value = serde_json::from_slice(&fs::read(
            root.join(series)
                .join("games")
                .join(format!("{series}_G01.kernel_replay.json")),
        )?)?;
        let decisions = replay["decisions"].as_array().unwrap();
        if series == "M01848" {
            ensure!(decisions.iter().any(|d| d["command_index"] == 67
                && d["phase"] == "Effect"
                && d["action"] == serde_json::json!(["option", 1])));
        } else {
            let command = 31;
            ensure!(
                decisions
                    .iter()
                    .any(|d| d["command_index"] == command && d["phase"] == "TriggerOrder"),
                "{series} must keep the native order ballot"
            );
        }
    }
    Ok(())
}
