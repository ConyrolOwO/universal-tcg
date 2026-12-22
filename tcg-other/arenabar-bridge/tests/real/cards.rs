use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    for (series, command) in [
        ("M04234", 21), // RB-BRIDGE-024，付款和宿主为同一单位
        ("M00038", 32), // RB-OURS-005，分别休眠和贴附
        ("M15305", 70), // 另给一帧选符文
        ("M00050", 51), // RB-BRIDGE-024，实付符能
        ("M00434", 16), // RB-BRIDGE-025，摧毁装备后另选伤害对象
        ("M00019", 25), // 战场单位支付费用
        ("M01069", 11), // RB-BRIDGE-026，连续支付
        ("M00489", 13), // 经两枚印记
        ("M13384", 12), // 带显式横置回执
        ("M10944", 13), // RB-OURS-007，英雄区部署并弃抽
    ] {
        passed(root, series, command)?;
    }
    // 952 张规则包实现了早先缺失的异能，必须先验证入链时的目标。
    if env::var_os("ARENABAR_WAVE3").is_some() {
        let rows = wave_case(root, "M00356")?;
        let d = &rows[0]["diagnostic"];
        ensure!(
            d["external_violation"] == "RB-THEIRS-018" && d["source_intent"]["end_index"] == 18
        );
    } else {
        passed(root, "M00356", 114)?;
    }
    Ok(())
}
