use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    for (series, command) in [
        ("M00580", 11), // RB-OURS-006，法术打出不能要求战力。
        ("M00044", 29),
        ("M15539", 27), // RB-OURS-008，交锋中横置传奇并给友军 Tank。
        ("M03061", 15), // RB-OURS-011，多目标触发所选的法盾费用。
        ("M00006", 53), // RB-BRIDGE-027，亡语展示确认后征服。
        ("M07876", 17), // RB-BRIDGE-028，未抽取的展示副本回收。
        ("M02265", 85),
        ("M03578", 21), // RB-BRIDGE-029，预见后未抽取的牌留在顶端。
        ("M00255", 36),
        ("M00552", 31),
        ("M12011", 25), // RB-BRIDGE-030，零点分配。
        ("M00193", 44),
    ] {
        passed(root, series, command)?;
    }
    Ok(())
}
