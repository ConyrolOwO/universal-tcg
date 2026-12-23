//! 单卡的跨命令费用与确认。外部响应后的补选只作诊断，不参与投票。
use super::*;
use prompts::Prompt;

fn only_event<'a>(span: &'a [Value], cmd: &Value, name: &str) -> Option<&'a Value> {
    let id = cmd["commandId"].as_str()?;
    let mut events = span
        .iter()
        .filter(|e| e["commandId"] == id && e["type"] == name);
    let event = events.next()?;
    events.next().is_none().then_some(&event["payload"])
}

// CR 355.1、359.2，条目 42172。先成链并让双方响应，才开宣告标签的提示。
pub(super) fn late_tag(c: &Intent, r: &Value, t: &Value) -> bool {
    late_tag_evidence(c, r, t).is_some()
}

fn late_tag_evidence(c: &Intent, r: &Value, t: &Value) -> Option<()> {
    let end = c.source.command_index;
    let cmds = t["commands"].as_array()?.get(end.checked_sub(3)?..=end)?;
    let [play, pass, reply, select] = cmds else {
        return None;
    };
    let events = r["events"].as_array()?;
    let prev = |a: &Value, b: &Value| {
        events.get(a["cursorBefore"].as_u64()? as usize..b["cursorBefore"].as_u64()? as usize)
    };
    let prompt = Prompt::read(c, r, t)?;
    let actor = select["issuedBy"].as_str()?;
    let p = &select["payload"];
    let card = p["cardInstanceId"].as_str()?;
    let name = p["tag"].as_str()?;
    let data = &prompt.frame["data"];
    let played = only_event(prev(play, pass)?, play, "cardPlayed")?;
    let entry = only_event(prev(play, pass)?, play, "reactionWindowEntryAdded")?;
    let window = entry["frameId"].as_str()?;
    let a = only_event(prev(pass, reply)?, pass, "reactionWindowFocusPassed")?;
    let b = only_event(prev(reply, select)?, reply, "reactionWindowFocusPassed")?;
    let resolving = only_event(prev(reply, select)?, reply, "resolutionItemResolving")?;
    let frame = &only_event(prev(reply, select)?, reply, "pausedFramePushed")?["frame"];
    let item = resolving["itemId"].as_str()?;
    let chain = resolving["chainId"].as_str()?;
    let answer = prompt.event("tagSelectConfirmed")?;
    let tag = prompt.event("tagGranted")?;
    let settled = prompt.event("resolutionItemSettled")?;
    (c.kind() == "confirmTagSelect"
        && select["type"] == c.kind()
        && play["type"] == "playCard"
        && play["issuedBy"] == actor
        && play["payload"]["cardInstanceId"] == card
        && played["cardInstanceId"] == card
        && played["playerId"] == actor
        && entry["sourceCardId"] == card
        && entry["sourcePlayer"] == actor
        && pass["type"] == "passReactionFocus"
        && reply["type"] == "passReactionFocus"
        && pass["issuedBy"].as_str()? != reply["issuedBy"].as_str()?
        && a["by"] == pass["issuedBy"]
        && a["frameId"] == window
        && a["passCount"] == 1
        && b["by"] == reply["issuedBy"]
        && b["frameId"] == window
        && b["passCount"] == 2
        && frame == prompt.frame
        && frame["promptKind"] == "tagSelect"
        && data["cardInstanceId"] == card
        && data["playerId"] == actor
        && data["availableTags"].as_array()?.contains(&p["tag"])
        && data["resume"]["resolutionScope"]["lifecycle"]["item"]["itemId"] == item
        && data["resume"]["chainId"] == chain
        && answer["cardInstanceId"] == card
        && answer["playerId"] == actor
        && answer["tag"] == name
        && answer["effectIndex"] == p["effectIndex"]
        && tag["tag"] == format!("__declared_tag:{name}")
        && tag["targetUnitId"] == card
        && tag["sourcePlayerId"] == actor
        && settled["sourceCardId"] == card
        && settled["chainId"] == chain
        && settled["itemId"] == item
        && settled["outcome"] == "resolved")
        .then_some(())
}

// 费用实物与原目标严格分开。先核对整组源事件，再把资源动作归到
// 同一宣告；后续原生票面仍须逐一命中当次实际支付的物理对象。
#[derive(Debug, PartialEq)]
enum Payment {
    Power,
    Rune(u16),
    Exhaust(u16),
    Destroy(u16),
}

fn selected_object<'a>(prompt: &Prompt<'a>, actor: &str, card: &str) -> Option<&'a str> {
    let p = &prompt.command["payload"];
    let [id] = p["targetIds"].as_array()?.as_slice() else {
        return None;
    };
    let f = prompt.frame;
    let a = prompt.event("targetsChosen")?;
    (prompt.command["type"] == "chooseTargets"
        && prompt.command["issuedBy"] == actor
        && f["kind"] == "targeting"
        && f["operatingPlayerId"] == actor
        && f["resume"]["sourceCardId"] == card
        && f["resume"]["sourcePlayer"] == actor
        && f["minSelections"] == 1
        && f["maxSelections"] == 1
        && f["candidateSet"].as_array()?.contains(id)
        && a["by"] == actor
        && a["frameId"] == p["frameId"]
        && a["targetIds"] == p["targetIds"])
        .then_some(id.as_str()?)
}

pub(super) fn object_receipt(
    step: &Intent,
    answer: &Prompt<'_>,
    actor: &str,
    card: &str,
    kind: &str,
) -> Option<u16> {
    let [Some(unit)] = step.targets[..] else {
        return None;
    };
    let selected = selected_object(answer, actor, card)?;
    let event = answer.event(kind)?;
    (event["cardInstanceId"] == selected
        && match kind {
            "cardTapped" => event["playerId"] == actor,
            "cardDestroyed" => event["controllerIdAtDestroy"] == actor,
            _ => false,
        })
    .then_some(unit)
}

// 部分源版本在确认项中顺序记录宿主和付款对象。CR 355.10.c
// 费用不增加技能目标。只在同链同项的实际贴附唯一命中宿主时接受这种写法。
fn paid_attachment(
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
    confirmed: &Value,
) -> Option<()> {
    let [host, payer] = confirmed["targetIds"].as_array()?.as_slice() else {
        return None;
    };
    let current = steps.get(pos)?;
    let command = &t["commands"][current.i()];
    // 付款引发的触发可先于装配结算。只复核先前已明确的宿主，不回填任何选择。
    let item = confirmed["itemId"].as_str()?;
    let chain = confirmed["chainId"].as_str()?;
    let events = r["events"]
        .as_array()?
        .get(steps.get(pos + 1)?.source.source_event_seq_range[1] + 1..)?;
    let mut events = events.iter().skip_while(|e| {
        e["type"] != "resolutionItemResolving"
            || e["payload"]["itemId"] != item
            || e["payload"]["chainId"] != chain
    });
    let id = events.next()?["commandId"].as_str()?;
    let event = |name: &str| {
        let mut matching = events
            .clone()
            .take_while(|e| e["commandId"] == id)
            .filter(|e| e["type"] == name);
        let p = &matching.next()?["payload"];
        matching.next().is_none().then_some(p)
    };
    let attached = event("equipmentAttached")?;
    let settled = event("resolutionItemSettled")?;
    let card = command["payload"]["cardInstanceId"].as_str()?;
    let actor = command["issuedBy"].as_str()?;
    (host != payer
        && *host == t["commands"][current.i() - 1]["payload"]["targetIds"][0]
        && *payer == t["commands"][current.i() + 1]["payload"]["targetIds"][0]
        && attached["equipmentCardId"] == card
        && attached["targetUnitId"] == *host
        && attached["playerId"] == actor
        && settled["itemId"] == confirmed["itemId"].as_str()?
        && settled["chainId"] == confirmed["chainId"]
        && settled["outcome"] == "resolved"
        && settled["sourceCardId"] == card
        && settled["sourcePlayer"] == actor)
        .then_some(())
}

fn confirmation<'a>(prompt: &Prompt<'a>, resume: &Value) -> Option<&'a Value> {
    let item = resume["resolutionScope"]["lifecycle"]["item"]["itemId"].as_str()?;
    let mut matching = prompt.span.iter().filter(|e| {
        e["commandId"] == prompt.command["commandId"]
            && e["type"] == "resolutionItemConfirmed"
            && e["payload"]["itemId"] == item
    });
    let answer = &matching.next()?["payload"];
    matching.next().is_none().then_some(answer)
}

fn one_power(cost: &Value) -> Option<()> {
    let mut amounts = cost["autoFlip"]
        .as_object()?
        .values()
        .chain(cost["flipToLock"].as_object()?.values());
    (amounts.next()? == 1 && amounts.next().is_none()).then_some(())
}

fn payment(steps: &[Intent], pos: usize, r: &Value, t: &Value) -> Option<Payment> {
    let c = steps.get(pos)?;
    let prev = steps.get(pos.checked_sub(1)?)?;
    if c.seat != prev.seat || c.i() != prev.i() + 1 || c.card.is_none() {
        return None;
    }
    let choice = Prompt::read(c, r, t)?;
    let p = &choice.command["payload"];
    let card = p["cardInstanceId"].as_str()?;
    let actor = choice.command["issuedBy"].as_str()?;
    let data = &choice.frame["data"];
    let resume = &data["resume"];
    let options = data["options"].as_array()?;
    let [start, end] = prev.source.source_event_seq_range;
    let before = r["events"].as_array()?.get(start..=end)?;
    let prior = &t["commands"][prev.i()];
    if !before.iter().any(|e| {
        e["type"] == "pausedFramePushed"
            && e["payload"]["frame"] == *choice.frame
            && e["commandId"] == prior["commandId"]
    }) || choice.frame["kind"] != "prompt"
        || data["playerId"] != actor
        || data["cardInstanceId"] != card
        || resume["sourcePlayer"] != actor
        || resume["sourceCardId"] != card
    {
        return None;
    }
    let follow = || {
        let step = steps.get(pos + 1)?;
        let target = Prompt::read(step, r, t)?;
        (step.i() == c.i() + 1
            && step.seat == c.seat
            && choice.event("pausedFramePushed")?["frame"] == *target.frame)
            .then_some((step, target))
    };
    match c.kind() {
        "confirmExtraCost"
            if prev.kind() == "playCard"
                && prev.card == c.card
                && c.accepted == Some(true)
                && choice.frame["promptKind"] == "extraCost"
                && data["prePayMode"] == true =>
        {
            let answer = choice.event("extraCostConfirmed")?;
            let key = "destroy_friendly_permanent";
            if p["acceptedKeys"] != json!([key])
                || !options
                    .iter()
                    .any(|o| o["key"] == key && o["canPay"] == true)
                || answer["cardInstanceId"] != card
                || answer["playerId"] != actor
                || answer["acceptedKeys"] != p["acceptedKeys"]
            {
                return None;
            }
            let (step, target) = follow()?;
            let unit = object_receipt(step, &target, actor, card, "cardDestroyed")?;
            let cost = target.event("costPaid")?;
            let played = target.event("cardPlayed")?;
            (cost["cardInstanceId"] == card
                && cost["playerId"] == actor
                && played["cardInstanceId"] == card
                && played["playerId"] == actor
                && played["paidExtraCosts"] == p["acceptedKeys"]
                && matches!(played["toZone"].as_str(), Some("unitArea" | "battlefield")))
            .then_some(Payment::Destroy(unit))
        }
        "confirmPromptChoice"
            if prev.kind() == "chooseTargets" && choice.frame["promptKind"] == "promptChoice" =>
        {
            let activation = steps.get(pos.checked_sub(2)?)?;
            let host = Prompt::read(prev, r, t)?;
            let chain = resume["chainId"].as_str()?;
            let answer = choice.event("promptChoiceConfirmed")?;
            let mode = p["selectedOptionId"].as_str()?;
            selected_object(&host, actor, card)?;
            if activation.kind() != "activateAbility"
                || activation.card != c.card
                || activation.seat != c.seat
                || activation.i() + 1 != prev.i()
                || host.frame["resume"]["chainId"] != chain
                || !options.iter().any(|o| o["id"] == mode)
                || answer["playerId"] != actor
                || answer["cardInstanceId"] != card
                || answer["effectIndex"] != p["effectIndex"]
                || answer["selectedOptionId"] != mode
            {
                return None;
            }
            let (payment, confirmed) = match mode {
                "power" if !choice.span.iter().any(|e| e["type"] == "costPaid") => {
                    let (step, target) = follow()?;
                    let [Some(id)] = step.targets[..] else {
                        return None;
                    };
                    let rune = selected_object(&target, actor, card)?;
                    let flip = target.event("runeFlipToggled")?;
                    let reclaimed = target.event("runeReclaimed")?;
                    let cost = target.event("costPaid")?;
                    one_power(cost)?;
                    if target.frame["purpose"] != "runeCost"
                        || target.frame["resume"]["chainId"] != chain
                        || flip["cardInstanceId"] != rune
                        || flip["playerId"] != actor
                        || flip["flipped"] != true
                        || reclaimed["playerId"] != actor
                        || reclaimed["cardInstanceIds"] != json!([rune])
                        || cost["cardInstanceId"] != card
                        || cost["playerId"] != actor
                        || cost["flipToLock"][flip["color"].as_str()?] != 1
                    {
                        return None;
                    }
                    (Payment::Rune(id), confirmation(&target, resume)?)
                }
                "power" => {
                    let cost = choice.event("costPaid")?;
                    one_power(cost)?;
                    if cost["cardInstanceId"] != card
                        || cost["playerId"] != actor
                        || c.tap != 0
                        || c.recycle.iter().chain(&c.gains).any(Option::is_none)
                        || c.recycle.len() + c.gains.len() > 1
                        || choice.span.iter().any(|e| {
                            e["type"] == "flippedRunesRecycled"
                                && (e["payload"]["playerId"] != actor
                                    || e["payload"]["recycledCardIds"] != cost["reclaimedRuneIds"])
                        })
                    {
                        return None;
                    }
                    (Payment::Power, confirmation(&choice, resume)?)
                }
                "dormant" => {
                    let (step, target) = follow()?;
                    if target.frame["resume"]["chainId"] != chain
                        || !step.recycle.is_empty()
                        || !step.gains.is_empty()
                        || step.tap != 0
                    {
                        return None;
                    }
                    let payer = object_receipt(step, &target, actor, card, "cardTapped")?;
                    (Payment::Exhaust(payer), confirmation(&target, resume)?)
                }
                _ => return None,
            };
            (confirmed["chainId"] == chain
                && (confirmed["targetIds"] == prior["payload"]["targetIds"]
                    || matches!(payment, Payment::Exhaust(_))
                        && paid_attachment(steps, pos, r, t, confirmed).is_some()))
            .then_some(payment)
        }
        _ => None,
    }
}

pub(super) fn bind_resources(
    s: &RiftboundSession<'_, TapeRng>,
    steps: &mut [Intent],
    r: &Value,
    t: &Value,
) {
    for i in 2..steps.len() {
        let c = &steps[i];
        let Some(card) = c.card else { continue };
        let (declaration, receipt) = match c.kind() {
            "confirmPromptChoice" if prompts::card_is(s, card, "riftbound:blade-of-the-exile") => {
                match payment(steps, i, r, t) {
                    Some(Payment::Power) => (i - 2, i),
                    Some(Payment::Rune(id)) => {
                        steps[i - 2].recycle.push(Some(id));
                        continue;
                    }
                    _ => continue,
                }
            }
            "confirmExtraCost"
                if prompts::card_is(s, card, "riftbound:shimmering-swimmer")
                    && matches!(payment(steps, i, r, t), Some(Payment::Destroy(_))) =>
            {
                (i - 1, i + 1)
            }
            _ => continue,
        };
        let (before, after) = steps.split_at_mut(receipt);
        let d = &mut before[declaration];
        if d.tap == 0 && d.recycle.is_empty() && d.gains.is_empty() {
            d.tap = after[0].tap;
            d.gains.clone_from(&after[0].gains);
            d.recycle.clone_from(&after[0].recycle);
        }
    }
}

pub(super) fn handles(s: &RiftboundSession<'_, TapeRng>, o: &Offer, c: &Intent) -> bool {
    let Some(card) = c.card else { return false };
    match (o.phase, c.kind()) {
        (SessionPhase::Priority(PriorityPrompt::EquipmentCost { .. }), "confirmPromptChoice") => {
            prompts::card_is(s, card, "riftbound:blade-of-the-exile")
        }
        (SessionPhase::Priority(PriorityPrompt::DeploymentObject { .. }), "confirmExtraCost") => {
            prompts::card_is(s, card, "riftbound:shimmering-swimmer")
        }
        _ => false,
    }
}

pub(super) fn choose(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> Option<(SessionInput, usize)> {
    let c = steps.get(pos)?;
    let card = c.card?;
    let actor = SeatId::new(o.actor)?;
    let ctx = s.public_prompt_context(actor)?;
    if c.seat != o.actor
        || o.schema != ChoiceSchema::Option
        || s.duel()
            .visible_choice_entity(actor, ctx.source_handle?)?
            .entity
            .0
            != card
    {
        return None;
    }
    let payment = payment(steps, pos, r, t)?;
    if matches!(
        payment,
        Payment::Power | Payment::Rune(_) | Payment::Exhaust(_)
    ) {
        if !prompts::card_is(s, card, "riftbound:blade-of-the-exile") {
            return None;
        }
        let [handle] = ctx.already_selected_handles[..] else {
            return None;
        };
        if steps[pos - 1].targets
            != [Some(
                s.duel().visible_choice_entity(actor, handle)?.entity.0,
            )]
        {
            return None;
        }
    }
    match payment {
        Payment::Power => Some((o.kind(0x2d0)?, 1)),
        Payment::Rune(_) => Some((o.kind(0x2d0)?, 2)),
        Payment::Exhaust(unit) => {
            Some((o.pick(|a| a.kind == 0x2d1 && a.subject == Some(unit))?, 2))
        }
        Payment::Destroy(unit) if prompts::card_is(s, card, "riftbound:shimmering-swimmer") => {
            Some((
                o.pick(|a| {
                    a.kind == tcg_riftbound::deployment::DEPLOYMENT_OBJECT_COST_ACTION
                        && a.subject == Some(unit)
                })?,
                2,
            ))
        }
        _ => None,
    }
}

// CR 164.2、166、167。印记付款先记回收，源端在同枚符文横置时才
// 实际移出。只有全部剩余就绪符文都被收费，才能唯一还原这次横置。
// 不跨过响应、抽牌、入池重置或由其他来源支付的动作。
fn seal_receipts(steps: &[Intent], r: &Value, t: &Value, ready: usize) -> Option<(usize, bool)> {
    use triggers::Evidence;
    let first = steps.first()?;
    let a = Evidence::new(first, r, t)?;
    let actor = a.command["issuedBy"].as_str()?;
    let receipt = a.event("costPaid")?;
    let [rune] = receipt["reclaimedRuneIds"].as_array()?.as_slice() else {
        return None;
    };
    let mut sigil = a.command["payload"]["cardInstanceId"].as_str()?;
    let tapped = a.event("runeTapToggled");
    if !rune.is_string()
        || !first.gains.is_empty()
        || first.recycle.len() != 1
        || first.tap != 0
        || receipt["playerId"] != actor
        || receipt["cardInstanceId"] != sigil
        || receipt["autoFlip"] != json!({"purple":1})
        || receipt["autoTap"] != 0
        || a.event("cardPlayed")?["cardInstanceId"] != sigil
        || a.event("cardPlayed")?["toZone"] != "equipmentArea"
    {
        return None;
    }
    let mut last = first;
    for (i, step) in steps.iter().enumerate() {
        if step.kind() != "playCard"
            || step.i() != first.i() + i
            || step.source.command_index != step.i()
            || step.seat != first.seat
        {
            return None;
        }
        let ev = Evidence::new(step, r, t)?;
        let id = ev.command["payload"]["cardInstanceId"].as_str()?;
        if ev.command["issuedBy"] != actor
            || ev
                .events
                .iter()
                .any(|e| e["commandId"] != ev.command["commandId"])
        {
            return None;
        }
        let pay = ev.event("costPaid")?;
        let played = ev.event("cardPlayed")?;
        if i != 0 {
            let gain = ev.event("energyGained")?;
            if pay["playerId"] != actor
                || pay["cardInstanceId"] != id
                || played["cardInstanceId"] != id
                || pay["autoGainCards"] != json!([sigil])
                || step.gains != [last.card]
                || !step.recycle.is_empty()
                || gain["playerId"] != actor
                || gain["generic"] != 0
                || gain["colored"] != json!({"purple":1})
                || pay["flipToLock"] != gain["colored"]
                || pay["autoFlip"] != json!({})
            {
                return None;
            }
            if step.tap != 0 {
                let (moved, prepaid) = if let Some(toggle) = tapped {
                    if toggle["playerId"] != actor
                        || toggle["tapped"] != true
                        || toggle["cardInstanceId"] != *rune
                        || toggle["genericDelta"] != 1
                        || pay["tapToLock"] != 1
                        || ev
                            .events
                            .iter()
                            .any(|e| e["type"] == "flippedRunesRecycled")
                    {
                        return None;
                    }
                    (a.event("flippedRunesRecycled")?, true)
                } else {
                    if pay["tapToLock"] != 0
                        || step.tap != ready
                        || a.events.iter().any(|e| e["type"] == "flippedRunesRecycled")
                    {
                        return None;
                    }
                    (ev.event("flippedRunesRecycled")?, false)
                };
                return (moved["playerId"] == actor
                    && moved["recycledCardIds"] == receipt["reclaimedRuneIds"]
                    && pay["autoTap"] == step.tap
                    && played["paidCost"]["energy"] == step.tap + usize::from(prepaid)
                    && played["toZone"] == "unitArea")
                    .then_some((i, prepaid));
            }
            if played["toZone"] != "equipmentArea"
                || pay["tapToLock"] != 0
                || ev.events.iter().any(|e| {
                    matches!(
                        e["type"].as_str(),
                        Some("runeTapToggled" | "flippedRunesRecycled")
                    )
                })
            {
                return None;
            }
        }
        if ev.events.iter().any(|e| {
            !matches!(
                e["type"].as_str(),
                Some(
                    "cardPlayDeclared"
                        | "costPaid"
                        | "cardPlayed"
                        | "actionLoopObserved"
                        | "energyGained"
                        | "flippedRunesRecycled"
                        | "runeTapToggled"
                )
            )
        }) {
            return None;
        }
        last = step;
        sigil = id;
    }
    None
}

pub(super) fn reserve(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    steps: &mut [Intent],
    r: &Value,
    t: &Value,
) {
    let Some(cmd) = steps.first() else { return };
    if !o.main
        || o.actor != cmd.seat
        || cmd.kind() != "playCard"
        || cmd.tap != 0
        || !matches!(&cmd.recycle[..],[Some(id)] if o.options.iter().any(|c|c.kind==0x100 && c.subject==Some(*id)))
        || !cmd
            .card
            .is_some_and(|id| prompts::card_is(s, id, "riftbound:seal-of-discord"))
    {
        return;
    }
    let ready = o.options.iter().filter(|c| c.kind == 0x100).count();
    if let Some((i, prepaid)) = seal_receipts(steps, r, t, ready)
        && steps[..i].iter().all(|step| {
            step.card
                .is_some_and(|id| prompts::card_is(s, id, "riftbound:seal-of-discord"))
        })
    {
        steps[0].tap = 1;
        if !prepaid {
            steps[i].tap -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intent(i: usize, name: &str, start: usize, end: usize) -> Intent {
        Intent {
            card: Some(3),
            end_index: i,
            source: Source {
                command_index: i,
                command_type: name.into(),
                source_event_seq_range: [start, end],
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn command(id: &str, kind: &str, payload: Value) -> Value {
        json!({"commandId":id,"issuedBy":"A","type":kind,"payload":payload})
    }

    fn event(id: &str, kind: &str, payload: Value) -> Value {
        json!({"commandId":id,"type":kind,"payload":payload})
    }

    fn target_frame(id: &str, frame: &str, unit: &str) -> Value {
        event(
            id,
            "pausedFramePushed",
            json!({"frame":{"frameId":frame,"kind":"targeting",
            "resume":{"sourcePlayer":"A","sourceCardId":"x","chainId":"k"},"operatingPlayerId":"A",
            "minSelections":1,"maxSelections":1,"candidateSet":[unit]}}),
        )
    }

    fn selection(frame: &str, unit: &str) -> Value {
        json!({"frameId":frame,"targetIds":[unit],"by":"A"})
    }

    #[test]
    fn rb_bridge_024_cost_and_host_must_match_separate_receipts() {
        let mut steps = [
            intent(0, "activateAbility", 0, 0),
            intent(1, "chooseTargets", 1, 2),
            intent(2, "confirmPromptChoice", 3, 4),
            intent(3, "chooseTargets", 5, 7),
        ];
        steps[1].targets = vec![Some(4)];
        steps[3].targets = vec![Some(8)];
        let t = json!({"commands":[
            command("a","activateAbility",json!({})),
            command("b","chooseTargets",selection("h","host")),
            command("c","confirmPromptChoice",json!({"frameId":"p","cardInstanceId":"x","effectIndex":1,"selectedOptionId":"dormant"})),
            command("d","chooseTargets",selection("f","payer"))
        ]});
        let mut r = json!({"events":[
            target_frame("a","h","host"),
            event("b","targetsChosen",selection("h","host")),
            event("b","pausedFramePushed",json!({"frame":{"frameId":"p","kind":"prompt","promptKind":"promptChoice","data":{"playerId":"A","cardInstanceId":"x","options":[{"id":"dormant"}],"resume":{"sourceCardId":"x","sourcePlayer":"A","chainId":"k","resolutionScope":{"lifecycle":{"item":{"itemId":"i"}}}}}}})),
            event("c","promptChoiceConfirmed",json!({"playerId":"A","cardInstanceId":"x","effectIndex":1,"selectedOptionId":"dormant"})),
            target_frame("c","f","payer"),
            event("d","targetsChosen",selection("f","payer")),
            event("d","cardTapped",json!({"playerId":"A","cardInstanceId":"payer"})),
            event("d","resolutionItemConfirmed",json!({"chainId":"k","itemId":"i","targetIds":["host"]}))
        ]});
        assert_eq!(payment(&steps, 2, &r, &t), Some(Payment::Exhaust(8)));
        r["events"][6]["payload"]["cardInstanceId"] = json!("host");
        assert_eq!(payment(&steps, 2, &r, &t), None);
        r["events"][6]["payload"]["cardInstanceId"] = json!("payer");
        r["events"][7]["payload"]["targetIds"] = json!(["payer"]);
        assert_eq!(payment(&steps, 2, &r, &t), None);
    }

    #[test]
    fn rb_bridge_024_power_requires_one_unit_and_exact_item_confirmation() {
        let mut cost = json!({"autoFlip":{"green":1},"flipToLock":{}});
        assert_eq!(one_power(&cost), Some(()));
        cost["flipToLock"] = json!({"purple":1});
        assert_eq!(one_power(&cost), None);
        let command = command("c", "confirmPromptChoice", json!({}));
        let span = [
            event("c", "resolutionItemConfirmed", json!({"itemId":"i"})),
            event("c", "resolutionItemConfirmed", json!({"itemId":"other"})),
        ];
        let prompt = Prompt {
            command: &command,
            frame: &Value::Null,
            span: &span,
        };
        let mut resume = json!({"resolutionScope":{"lifecycle":{"item":{"itemId":"i"}}}});
        assert_eq!(confirmation(&prompt, &resume), Some(&span[0]["payload"]));
        resume["resolutionScope"]["lifecycle"]["item"]["itemId"] = json!("missing");
        assert_eq!(confirmation(&prompt, &resume), None);
    }

    #[test]
    fn rb_bridge_025_requires_election_destruction_and_paid_deployment() {
        let mut steps = [
            intent(0, "playCard", 0, 0),
            intent(1, "confirmExtraCost", 1, 2),
            intent(2, "chooseTargets", 3, 6),
        ];
        steps[1].accepted = Some(true);
        steps[2].targets = vec![Some(9)];
        let key = "destroy_friendly_permanent";
        let t = json!({"commands":[
            command("a","playCard",json!({"cardInstanceId":"x"})),
            command("b","confirmExtraCost",json!({"frameId":"p","cardInstanceId":"x","acceptedKeys":[key]})),
            command("c","chooseTargets",selection("t","gear"))
        ]});
        let mut r = json!({"events":[
            event("a","pausedFramePushed",json!({"frame":{"frameId":"p","kind":"prompt","promptKind":"extraCost","data":{"playerId":"A","cardInstanceId":"x","options":[{"key":key,"canPay":true}],"prePayMode":true,"resume":{"sourceCardId":"x","sourcePlayer":"A"}}}})),
            event("b","extraCostConfirmed",json!({"playerId":"A","cardInstanceId":"x","acceptedKeys":[key]})),
            target_frame("b","t","gear"),
            event("c","targetsChosen",selection("t","gear")),
            event("c","costPaid",json!({"playerId":"A","cardInstanceId":"x"})),
            event("c","cardDestroyed",json!({"controllerIdAtDestroy":"A","cardInstanceId":"gear"})),
            event("c","cardPlayed",json!({"playerId":"A","cardInstanceId":"x","toZone":"unitArea","paidExtraCosts":[key]}))
        ]});
        assert_eq!(payment(&steps, 1, &r, &t), Some(Payment::Destroy(9)));
        r["events"][5]["payload"]["controllerIdAtDestroy"] = json!("B");
        assert_eq!(payment(&steps, 1, &r, &t), None);
        r["events"][5]["payload"]["controllerIdAtDestroy"] = json!("A");
        r["events"][6]["payload"]["paidExtraCosts"] = json!([]);
        assert_eq!(payment(&steps, 1, &r, &t), None);
    }

    #[test]
    fn rb_bridge_026_reserves_one_energy_only_for_an_identifiable_recycled_rune() {
        let mut steps = [intent(0, "playCard", 0, 1), intent(1, "playCard", 2, 5)];
        steps[0].recycle = vec![Some(7)];
        steps[1].card = Some(8);
        steps[1].gains = vec![Some(3)];
        steps[1].tap = 3;
        let t = json!({"commands":[command("a","playCard",json!({"cardInstanceId":"seal"})),command("b","playCard",json!({"cardInstanceId":"x"}))]});
        let mut r = json!({"events":[
            event("a","costPaid",json!({"playerId":"A","cardInstanceId":"seal","autoTap":0,"autoFlip":{"purple":1},"reclaimedRuneIds":["r"]})),
            event("a","cardPlayed",json!({"playerId":"A","cardInstanceId":"seal","toZone":"equipmentArea"})),
            event("b","energyGained",json!({"playerId":"A","generic":0,"colored":{"purple":1}})),
            event("b","costPaid",json!({"playerId":"A","cardInstanceId":"x","autoTap":3,"tapToLock":0,"autoGainCards":["seal"],"autoFlip":{},"flipToLock":{"purple":1}})),
            event("b","flippedRunesRecycled",json!({"playerId":"A","recycledCardIds":["r"]})),
            event("b","cardPlayed",json!({"playerId":"A","cardInstanceId":"x","paidCost":{"energy":3},"toZone":"unitArea"}))
        ]});
        assert_eq!(seal_receipts(&steps, &r, &t, 3), Some((1, false)));
        assert_eq!(seal_receipts(&steps, &r, &t, 4), None);
        r["events"][4]["payload"]["recycledCardIds"] = json!(["other"]);
        assert_eq!(seal_receipts(&steps, &r, &t, 3), None);
        r["events"][4]["payload"]["recycledCardIds"] = json!(["r"]);
        steps[1].seat = 1;
        assert_eq!(seal_receipts(&steps, &r, &t, 3), None);
    }

    #[test]
    fn rb_theirs_008_requires_both_passes_and_same_resolving_item() {
        let c = intent(3, "confirmTagSelect", 6, 8);
        let mut commands = [
            command("a", "playCard", json!({"cardInstanceId":"x"})),
            command("b", "passReactionFocus", json!({})),
            command("c", "passReactionFocus", json!({})),
            command(
                "d",
                "confirmTagSelect",
                json!({"cardInstanceId":"x","frameId":"p","tag":"Dragon","effectIndex":1}),
            ),
        ];
        for (cmd, i) in commands.iter_mut().zip([0, 2, 3, 6]) {
            cmd["cursorBefore"] = json!(i);
        }
        commands[2]["issuedBy"] = json!("B");
        let t = json!({"commands":commands});
        let mut r = json!({"events":[
            event("a","cardPlayed",json!({"playerId":"A","cardInstanceId":"x"})),
            event("a","reactionWindowEntryAdded",json!({"sourcePlayer":"A","sourceCardId":"x","frameId":"w"})),
            event("b","reactionWindowFocusPassed",json!({"frameId":"w","by":"A","passCount":1})),
            event("c","reactionWindowFocusPassed",json!({"frameId":"w","by":"B","passCount":2})),
            event("c","resolutionItemResolving",json!({"chainId":"k","itemId":"i"})),
            event("c","pausedFramePushed",json!({"frame":{"frameId":"p","promptKind":"tagSelect","data":{"cardInstanceId":"x","playerId":"A","availableTags":["Dragon"],"resume":{"chainId":"k","resolutionScope":{"lifecycle":{"item":{"itemId":"i"}}}}}}})),
            event("d","tagSelectConfirmed",json!({"playerId":"A","cardInstanceId":"x","tag":"Dragon","effectIndex":1})),
            event("d","tagGranted",json!({"sourcePlayerId":"A","targetUnitId":"x","tag":"__declared_tag:Dragon"})),
            event("d","resolutionItemSettled",json!({"sourceCardId":"x","chainId":"k","itemId":"i","outcome":"resolved"}))
        ]});
        assert!(late_tag(&c, &r, &t));
        r["events"][8]["payload"]["itemId"] = json!("different");
        assert!(!late_tag(&c, &r, &t));
        r["events"][8]["payload"]["itemId"] = json!("i");
        r["events"][3]["payload"]["by"] = json!("A");
        assert!(!late_tag(&c, &r, &t));
    }
}
