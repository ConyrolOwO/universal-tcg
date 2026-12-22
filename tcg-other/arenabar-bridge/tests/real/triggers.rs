use super::*;

pub(super) fn check(root: &Path) -> Result<()> {
    for (series, command) in [
        // 可选移动触发。涵盖普通定案、单独法盾帧与稍后才开链的场景。
        ("M11308", 19),
        ("M00200", 22),
        ("M03528", 21),
        // 同一来源双据守、不同死亡来源的上次已知信息、无目标入场。
        ("M00030", 112),
        ("M07471", 30),
        ("M03140", 35),
        ("M08591", 34),
        ("M02106", 14),
        ("M02779", 12),
        // 同批两种来源，其中锐雯有多档可用模式。两种声明次序都应能处理。
        ("M03392", 59),
        ("M04476", 83),
        // 清算人竞技场与两项狩猎先后定案。
        ("M06900", 39),
    ] {
        passed(root, series, command)?;
    }
    // 时点不符、同意后空目标、同一死亡事件的未区分重复来源均不可代选。
    for (series, command, reason) in [
        ("M12115", 26, "confirmOptional / TriggerTarget"),
        ("M00254", 65, "confirmOptional / TriggerFee"), // 早于后续的独立装备支付
        ("M00318", 30, "confirmOptional / TriggerTarget"),
        ("M02681", 63, "chooseTargets / TriggerTarget"),
        ("M07741", 9, "confirmOrder / TriggerOrder"),
        ("M00078", 22, "confirmOrder / TriggerOrder"),
        ("M10362", 28, "confirmOrder / TriggerOrder"),
        ("M00983", 69, "confirmPromptChoice / TokenProducer"),
        ("M02454", 81, "confirmPromptChoice / TokenProducer"),
    ] {
        let rows = wave_case(root, series)?;
        ensure!(
            rows[0]["status"] == "failed_action_mismatch"
                && rows[0]["reason"] == reason
                && rows[0]["diagnostic"]["source_intent"]["end_index"] == command,
            "{series} changed rejection"
        );
        eprintln!("{series}/G01 rejected command {command}");
    }
    Ok(())
}
