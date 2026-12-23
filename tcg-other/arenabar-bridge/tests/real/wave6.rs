use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    // RB-BRIDGE-073 strictness preserved: simultaneous recycle without physical bottom order
    missing_order(root, "M00985", 12)?;
    missing_order(root, "M00498", 14)?;

    // Wave 6 YAML fixes (RB-OURS-022..023), host fixes (RB-OURS-024..025), and universal bridge protocols
    for (series, command) in [
        ("M06117", 37),
        ("M01878", 97),
        ("M09741", 24),
        ("M05959", 23),
        ("M04228", 93),
        ("M03531", 12),
        ("M07145", 17),
        ("M00729", 23),
        ("M08949", 30),
        ("M09862", 20),
        ("M10754", 31),
        ("M05714", 33),
        ("M11617", 25),
        ("M01292", 14),
        ("M15008", 19),
        ("M06235", 20),
        ("M10335", 15),
        ("M11022", 26),
        ("M11406", 20),
        ("M04915", 22),
        ("M08172", 28),
    ] {
        passed(root, series, command)?;
    }

    // Strict external violations (generalized RB-THEIRS-004, RB-THEIRS-023..025)
    for (series, tag) in [
        ("M04673", "RB-THEIRS-004"),
        ("M00599", "RB-THEIRS-004"),
        ("M02046", "RB-THEIRS-023"),
        ("M00851", "RB-THEIRS-024"),
        ("M12563", "RB-THEIRS-025"),
    ] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["diagnostic"]["external_violation"] == tag
                && rows[0]["status"]
                    .as_str()
                    .is_some_and(|s| s.starts_with("failed_")),
            "{series} expected {tag}, got {:?} / {}",
            rows[0]["diagnostic"]["external_violation"],
            rows[0]["status"]
        );
        eprintln!("{series}/G01 tagged {tag}");
    }
    Ok(())
}
