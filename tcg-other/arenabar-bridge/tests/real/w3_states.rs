use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    let rows = wave_case(root, "M02800")?;
    ensure!(
        rows[0]["status"] == "converted_conceded_exact",
        "RB-OURS-014 return fee left a token in hand"
    );
    for (series, command) in [
        ("M01410", 28), // RB-OURS-013，贴附后跨战场移动。
        ("M00048", 94),
        ("M00223", 19), // RB-BRIDGE-050，回手的衍生物立即消失。
        ("M00039", 43),
        ("M00419", 37),
        ("M06324", 75), // 回应触发时打出单位，没有新开普通链。
    ] {
        passed(root, series, command)?;
    }
    for (series, command, code) in [
        ("M06721", 17, "RB-THEIRS-013"),
        ("M00191", 52, "RB-THEIRS-013"),
        ("M01510", 175, "RB-THEIRS-013"),
        ("M09322", 30, "RB-THEIRS-019"),
        ("M00154", 96, "RB-THEIRS-019"),
        ("M00314", 96, "RB-THEIRS-019"),
        ("M00035", 35, "RB-THEIRS-019"),
        ("M00255", 61, "RB-THEIRS-019"),
        ("M05115", 30, "RB-THEIRS-019"), // 交锋刚由战斗开启。
        ("M11153", 73, "RB-THEIRS-019"),
        ("M14778", 99, "RB-THEIRS-019"), // 装备触发链不再移交焦点。
        ("M05054", 117, "RB-THEIRS-019"),
        ("M09961", 106, "RB-THEIRS-019"),
    ] {
        let rows = wave_case(root, series)?;
        let row = &rows[0];
        ensure!(
            row["status"] == "failed_action_mismatch"
                && row["diagnostic"]["external_violation"] == code
                && row["diagnostic"]["source_intent"]["end_index"] == command,
            "unexpected {series} violation or boundary"
        );
    }
    for series in ["M02717", "M10961"] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["diagnostic"]["external_violation"].is_null(),
            "false positive at {series}"
        );
    }
    Ok(())
}
