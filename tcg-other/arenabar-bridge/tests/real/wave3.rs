use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    for (series, command) in [
        ("M00050", 62),
        ("M02894", 34),
        ("M06127", 38),
        ("M04836", 8),
        ("M00104", 36),
        ("M02274", 20),
        ("M01358", 47),
        ("M05167", 61),
        ("M03280", 28),
        ("M01061", 80),
    ] {
        passed(root, series, command)?;
    }
    for (series, command, code) in [
        ("M00847", 19, "RB-THEIRS-005"),
        ("M02181", 18, "RB-THEIRS-005"),
        ("M02604", 12, "RB-THEIRS-007"),
        ("M07918", 41, "RB-THEIRS-014"),
        ("M00152", 73, "RB-THEIRS-015"),
        ("M12433", 44, "RB-THEIRS-016"),
    ] {
        let rows = wave_case(root, series)?;
        let diag = &rows[0]["diagnostic"];
        ensure!(
            diag["external_violation"] == code && diag["source_intent"]["end_index"] == command,
            "{series} invalid attribution"
        );
    }
    let rows = wave_case(root, "M06114")?;
    ensure!(
        rows[0]["reason"] == "unproven simultaneous prediction order"
            && rows[0]["diagnostic"]["source_intent"]["end_index"] == 23
    );
    Ok(())
}
