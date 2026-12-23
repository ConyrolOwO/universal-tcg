use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    missing_order(root, "M00043", 50)?;
    for (series, command) in [
        ("M00714", 99),
        ("M09850", 23),
        ("M00407", 37),
        ("M00107", 45),
        ("M10362", 28),
        ("M00453", 53),
        ("M00036", 72),
        ("M01073", 83),
        ("M02022", 96),
    ] {
        passed(root, series, command)?;
    }
    for (series, command, code) in [
        ("M00452", 55, "RB-THEIRS-016"),
        ("M01461", 118, "RB-THEIRS-016"),
        ("M00520", 49, "RB-THEIRS-016"),
        ("M07852", 14, "RB-THEIRS-001"),
        ("M00596", 30, "RB-THEIRS-002"),
        ("M07741", 9, "RB-THEIRS-010"),
        ("M00078", 22, "RB-THEIRS-011"),
        ("M00318", 30, "RB-THEIRS-012"),
        ("M02681", 63, "RB-THEIRS-012"),
        ("M00301", 15, "RB-THEIRS-018"),
        ("M00002", 37, "RB-THEIRS-018"),
    ] {
        let rows = wave_case(root, series)?;
        let d = &rows[0]["diagnostic"];
        ensure!(
            rows[0]["status"] == "failed_action_mismatch"
                && d["source_intent"]["end_index"] == command
                && d["external_violation"] == code,
            "{series} expected {code} at {command}"
        );
    }
    let rows = wave_case(root, "M04775")?;
    ensure!(
        rows[0]["diagnostic"]["external_violation"].is_null(),
        "empty ready effect has no verified late choice"
    );
    Ok(())
}
