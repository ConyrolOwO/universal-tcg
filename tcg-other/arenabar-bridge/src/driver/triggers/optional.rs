//! 只把同一触发的“同意 + 非空选择”合成原生的目标票。CR 403.1–403.2。
use super::*;
use tcg_riftbound::triggers::target_ballot::TriggerTargetStage;

pub(in crate::driver) fn folded(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    cmd: &Intent,
    next: Option<&Intent>,
    r: &Value,
    t: &Value,
) -> bool {
    let Some(next) = next else {
        return false;
    };
    let [Some(target)] = next.targets.as_slice() else {
        return false;
    };
    if !matches!(offer.phase, SessionPhase::Priority(PriorityPrompt::TriggerTarget(p)) if p.stage == TriggerTargetStage::Target)
        || offer.schema != ChoiceSchema::Option
        || offer.kind(0x271).is_none()
        || !offer
            .options
            .iter()
            .any(|c| c.kind == 0x272 && c.subject == Some(*target))
        || cmd.kind() != "confirmOptional"
        || cmd.accepted != Some(true)
        || cmd.seat != offer.actor
        || next.seat != offer.actor
        || next.i() != cmd.i() + 1
        || next.kind() != "chooseTargets"
        || next.frame_card != cmd.card
    {
        return false;
    }
    let Some(actor) = SeatId::new(cmd.seat) else {
        return false;
    };
    let source = session
        .public_prompt_context(actor)
        .and_then(|ctx| ctx.source_handle)
        .and_then(|handle| session.duel().visible_choice_entity(actor, handle));
    let (Some(confirm), Some(pick)) = (Evidence::new(cmd, r, t), Evidence::new(next, r, t)) else {
        return false;
    };
    source.is_some_and(|e| Some(e.entity.0) == cmd.card) && corroborate(&confirm, &pick).is_some()
}

pub(super) fn optional_source(confirm: &Evidence<'_>, pick: &Evidence<'_>) -> Option<()> {
    let actor = confirm.command["issuedBy"].as_str()?;
    let payload = &confirm.command["payload"];
    let card = payload["cardInstanceId"].as_str()?;
    let id = payload["frameId"].as_str()?;
    let optional = &confirm
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == id)?["payload"]
        ["frame"];
    let accepted = confirm.event("optionalConfirmed")?;
    let frame = pick.target_frame()?;
    let resume = &frame["resume"];
    let ability = &resume["sourceAbilityRef"];
    (optional["kind"] == "prompt"
        && optional["promptKind"] == "optional"
        && optional["data"]["playerId"] == actor
        && optional["data"]["cardInstanceId"] == card
        && optional["data"]["abilityIndex"].is_u64()
        && optional["data"]["abilityIndex"] == ability["abilityIndex"]
        && payload["accepted"] == true
        && accepted["playerId"] == actor
        && accepted["cardInstanceId"] == card
        && accepted["accepted"] == true
        && confirm.event("pausedFramePopped")?["frameId"] == id
        && confirm.event("pausedFramePushed")?["frame"] == *frame
        && frame["purpose"] == "effect"
        && frame["operatingPlayerId"] == actor
        && resume["sourcePlayer"] == actor
        && resume["sourceCardId"] == card
        && ability["cardInstanceId"] == card
        && pick.command["payload"]["declined"].is_null())
    .then_some(())
}

fn corroborate(confirm: &Evidence<'_>, pick: &Evidence<'_>) -> Option<()> {
    optional_source(confirm, pick)?;
    let actor = confirm.command["issuedBy"].as_str()?;
    let card = confirm.command["payload"]["cardInstanceId"].as_str()?;
    let frame = &confirm.event("pausedFramePushed")?["frame"];
    let ability = &frame["resume"]["sourceAbilityRef"];
    let targets = &pick.command["payload"]["targetIds"];
    let [target] = targets.as_array()?.as_slice() else {
        return None;
    };
    // 源端已付费的情形不可用此路径提前扣除费用或倒置选目标的时点。
    (frame["maxSelections"] == 1
        && confirm.events.iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some(
                    "optionalConfirmed"
                        | "pausedFramePopped"
                        | "pausedFramePushed"
                        | "actionLoopObserved"
                        | "resolutionChainOpened"
                        | "resolutionItemAdded"
                )
            )
        }))
    .then_some(())?;
    if let Some(locked) = pick.event("resolutionItemConfirmed") {
        let effect = pick.event("effectResolved")?;
        let mut items = confirm.events.iter().chain(pick.events).filter(|e| {
            matches!(
                e["type"].as_str(),
                Some("resolutionChainOpened" | "resolutionItemAdded")
            )
        });
        let item = &items.next()?["payload"];
        (items.next().is_none()
            && item["itemKind"] == "skill"
            && item["sourcePlayer"] == actor
            && item["sourceAbilityRef"] == *ability
            && item["itemId"].is_string()
            && item["chainId"].is_string()
            && effect["sourceAbilityRef"] == *ability
            && [effect, locked].iter().all(|p| {
                p["targetIds"] == *targets
                    && p["chainId"] == item["chainId"]
                    && p["itemId"] == item["itemId"]
            }))
        .then_some(())
    } else {
        // 指定带法盾的对象后，必须紧接该对象的费用帧，付款仍由普通法盾分支逐笔核验。
        let shield = &pick.event("pausedFramePushed")?["frame"];
        (shield["kind"] == "targeting"
            && shield["purpose"] == "runeCost"
            && shield["pendingCommandType"] == "spellShield"
            && shield["operatingPlayerId"] == actor
            && shield["resume"]["sourceCardId"] == card
            && shield["pendingCommandPayload"]["shieldTargetId"] == *target
            && shield["pendingCommandPayload"]["priorTargetIds"] == *targets)
            .then_some(())
    }
}

// CR 403.2、404.1.b.1、405.1。不能把已发生的横置回填到选目标之后。
pub(super) fn paid_first(cmd: &Intent, r: &Value, t: &Value) -> Option<()> {
    let confirm = Evidence::new(cmd, r, t)?;
    let commands = t["commands"].as_array()?;
    let events = r["events"].as_array()?;
    let i = cmd.source.command_index + 1;
    let command = commands.get(i)?;
    let start = command["cursorBefore"].as_u64()? as usize;
    let end = commands.get(i + 1).map_or(Some(events.len()), |v| {
        v["cursorBefore"].as_u64().map(|n| n as usize)
    })?;
    let pick = Evidence {
        command,
        before: events.get(..start)?,
        events: events.get(start..end)?,
    };
    (cmd.kind() == "confirmOptional"
        && command["type"] == "chooseTargets"
        && cmd.source.source_event_seq_range[1] + 1 == start
        && confirm.command["commandId"].is_string()
        && command["commandId"].is_string()
        && confirm
            .events
            .iter()
            .all(|p| p["commandId"] == confirm.command["commandId"])
        && pick
            .events
            .iter()
            .all(|p| p["commandId"] == command["commandId"]))
    .then_some(())?;
    charged_before_pair(&confirm, &pick)
}

fn charged_before_pair(confirm: &Evidence<'_>, pick: &Evidence<'_>) -> Option<()> {
    optional_source(confirm, pick)?;
    let frame = &confirm.event("pausedFramePushed")?["frame"];
    let fee = confirm.event("cardTapped")?;
    // 同一个技能既可以开链，也可能追加到已有链。另一触发可在同一命令内随后定案。
    let mut items = confirm.events.iter().filter(|e| {
        matches!(
            e["type"].as_str(),
            Some("resolutionItemAdded" | "resolutionChainOpened")
        )
    });
    let item = &items.next()?["payload"];
    let mut matches = pick.events.iter().filter(|e| {
        e["type"] == "resolutionItemConfirmed"
            && e["payload"]["itemId"] == item["itemId"]
            && e["payload"]["chainId"] == item["chainId"]
    });
    let locked = &matches.next()?["payload"];
    let ids = &pick.command["payload"]["targetIds"];
    let [a, b] = ids.as_array()?.as_slice() else {
        return None;
    };
    let pos = |kind: &str| confirm.events.iter().position(|e| e["type"] == kind);
    (items.next().is_none()
        && matches.next().is_none()
        && a != b
        && frame["minSelections"] == 0
        && frame["maxSelections"] == 2
        && pos("optionalConfirmed")? < pos("cardTapped")?
        && pos("cardTapped")? < pos("pausedFramePushed")?
        && fee["playerId"] == confirm.command["issuedBy"]
        && fee["cardInstanceId"] == confirm.command["payload"]["cardInstanceId"]
        && item["itemKind"] == "skill"
        && item["sourcePlayer"] == fee["playerId"]
        && item["sourceAbilityRef"] == frame["resume"]["sourceAbilityRef"]
        && item["itemId"].is_string()
        && item["chainId"].is_string()
        && item["itemId"] == locked["itemId"]
        && item["chainId"] == locked["chainId"]
        && locked["targetIds"] == *ids)
        .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_requires_a_target_for_the_same_trigger_before_payment() {
        let confirm =
            json!({"issuedBy":"a","payload":{"frameId":"f","cardInstanceId":"c","accepted":true}});
        let before = [
            json!({"type":"pausedFramePushed","payload":{"frame":{"frameId":"f","kind":"prompt","promptKind":"optional","data":{"playerId":"a","cardInstanceId":"c","abilityIndex":0}}}}),
        ];
        let ability = json!({"cardInstanceId":"c","abilityIndex":0});
        let mut events = vec![
            json!({"type":"optionalConfirmed","payload":{"playerId":"a","cardInstanceId":"c","accepted":true}}),
            json!({"type":"pausedFramePopped","payload":{"frameId":"f"}}),
            json!({"type":"resolutionChainOpened","payload":{"sourcePlayer":"a","sourceAbilityRef":ability,"itemId":"i","chainId":"z","itemKind":"skill"}}),
            json!({"type":"pausedFramePushed","payload":{"frame":{"kind":"targeting","frameId":"t","operatingPlayerId":"a","purpose":"effect","maxSelections":1,"candidateSet":["u"],"resume":{"sourcePlayer":"a","sourceCardId":"c","sourceAbilityRef":ability}}}}),
        ];
        let pick = json!({"issuedBy":"a","payload":{"frameId":"t","targetIds":["u"]}});
        let mut chosen = [
            json!({"type":"targetsChosen","payload":{"frameId":"t","by":"a","targetIds":["u"]}}),
            json!({"type":"effectResolved","payload":{"sourceAbilityRef":ability,"itemId":"i","chainId":"z","targetIds":["u"]}}),
            json!({"type":"resolutionItemConfirmed","payload":{"itemId":"i","chainId":"z","targetIds":["u"]}}),
        ];
        let check = |events: &[Value], chosen: &[Value]| {
            corroborate(
                &Evidence {
                    command: &confirm,
                    before: &before,
                    events,
                },
                &Evidence {
                    command: &pick,
                    before: events,
                    events: chosen,
                },
            )
        };
        assert_eq!(check(&events, &chosen), Some(()));
        let mut early = events.clone();
        early[2]["type"] = json!("resolutionItemAdded");
        early[3]["payload"]["frame"]["minSelections"] = json!(0);
        early[3]["payload"]["frame"]["maxSelections"] = json!(2);
        early[3]["payload"]["frame"]["candidateSet"] = json!(["u", "v"]);
        early.insert(
            3,
            json!({"type":"cardTapped","payload":{"playerId":"a","cardInstanceId":"c"}}),
        );
        let mut pair = pick.clone();
        pair["payload"]["targetIds"] = json!(["u", "v"]);
        let mut both = chosen.clone();
        for event in &mut both {
            event["payload"]["targetIds"] = json!(["u", "v"]);
        }
        let diagnose = |events: &[Value]| {
            charged_before_pair(
                &Evidence {
                    command: &confirm,
                    before: &before,
                    events,
                },
                &Evidence {
                    command: &pair,
                    before: events,
                    events: &both,
                },
            )
        };
        assert_eq!(diagnose(&early), Some(()));
        early[2]["type"] = json!("resolutionChainOpened");
        assert_eq!(diagnose(&early), Some(()));
        early.swap(3, 4);
        assert_eq!(diagnose(&early), None);
        early.swap(3, 4);
        early[3]["payload"]["cardInstanceId"] = json!("other");
        assert_eq!(diagnose(&early), None);
        chosen[2]["payload"]["targetIds"] = json!([]);
        assert_eq!(check(&events, &chosen), None);
        chosen[2]["payload"]["targetIds"] = json!(["u"]);
        events.push(json!({"type":"cardTapped"}));
        assert_eq!(check(&events, &chosen), None);
        events.pop();
        events[0]["payload"]["cardInstanceId"] = json!("other");
        assert_eq!(check(&events, &chosen), None);
    }
}
