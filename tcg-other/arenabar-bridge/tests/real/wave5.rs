use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    // RB-BRIDGE-073 strictness preserved + #7 cross-command 0-match recycle stop
    missing_order(root, "M00985", 12)?;
    missing_order(root, "M00498", 14)?;

    // Wave 5 host fixes (RB-OURS-019..021) & universal bridge protocols (RB-BRIDGE-076..081)
    for (series, command) in [
        ("M07962", 18),
        ("M00403", 21),
        ("M01549", 23),
        ("M09478", 21),
        ("M12981", 20),
        ("M15607", 16),
        ("M00344", 33),
        ("M00057", 40),
        ("M07520", 22),
        ("M12741", 24),
        ("M07129", 20),
        ("M15471", 24),
        ("M04985", 19),
    ] {
        passed(root, series, command)?;
    }

    // Exact full-game conversion check for Wave 5 activeAbility + confirmOptional
    let rows = wave_case(root, "M12150")?;
    ensure!(
        rows[0]["status"] == "converted_conceded_exact",
        "M12150 expected converted_conceded_exact, got {}",
        rows[0]["status"]
    );

    // Strict external violations (RB-THEIRS-022, BO3 RB-THEIRS-010, single-trigger RB-THEIRS-011)
    for (series, tag) in [
        ("M06391", "RB-THEIRS-022"),
        ("M03177", "RB-THEIRS-022"),
        ("M09479", "RB-THEIRS-022"),
        ("M05288", "RB-THEIRS-010"),
        ("M00011", "RB-THEIRS-011"),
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
    Ok(())
}
