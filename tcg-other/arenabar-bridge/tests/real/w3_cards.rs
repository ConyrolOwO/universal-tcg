use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    for (series, command, taps) in [("M13260", 138, 3), ("M05232", 82, 4)] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["status"] == "converted_conceded_exact",
            "{series} regression"
        );
        let replay: Value = serde_json::from_slice(&fs::read(
            root.join(series)
                .join("games")
                .join(format!("{series}_G01.kernel_replay.json")),
        )?)?;
        let actions: Vec<_> = replay["decisions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["command_index"] == command)
            .collect();
        ensure!(
            actions.len() == taps + 1
                && actions
                    .iter()
                    .all(|d| d["window"].as_str().is_some_and(|w| w.starts_with("Main("))),
            "{series} must begin payment after clearing the pool"
        );
    }
    // 一次从待命区打出，一次从手牌打出。第二局同一命令还确认了其他触发。
    for (series, command) in [("M12853", 23), ("M08548", 105)] {
        let replay: Value = if series == "M08548" {
            missing_order(root, series, 64)?;
            let Some(old) = archived_993(series)? else {
                continue;
            };
            ensure!(old["concession"].is_object());
            old
        } else {
            let rows = wave_case(root, series)?;
            ensure!(
                rows[0]["status"] == "converted_conceded_exact",
                "{series} missing terminal"
            );
            serde_json::from_slice(&fs::read(
                root.join(series)
                    .join("games")
                    .join(format!("{series}_G01.kernel_replay.json")),
            )?)?
        };
        ensure!(replay["decisions"].as_array().unwrap().iter().any(|d| {
            d["command_index"] == command
                && d["action"][0] == "set"
                && d["action"][1]
                    .as_array()
                    .is_some_and(|v| v.len() == 2 && v[0] != v[1])
        }));
        ensure!(
            replay["verification"]["folded_commands"]
                .as_array()
                .unwrap()
                .iter()
                .any(|x| x["command_index"] == command + 1)
        );
    }
    for (series, command) in [
        ("M01511", 23),
        ("M14883", 91),
        ("M01798", 15),
        ("M11865", 69),
        ("M01361", 62),
        ("M13537", 64),
        ("M02467", 28),
    ] {
        passed(root, series, command)?;
    }
    for series in ["M00091", "M09805"] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["status"] == "failed_action_mismatch"
                && rows[0]["diagnostic"]["external_violation"] == "RB-THEIRS-017",
            "{series} self target"
        );
    }
    Ok(())
}
