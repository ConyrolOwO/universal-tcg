//! 同一施法的多条选择，逐一核实目标、确认和支付。CR 355–357、809、820。
use super::triggers::Evidence;
use super::*;

fn declaration(steps: &[Intent], pos: usize) -> Option<(usize, &Intent)> {
    let x = steps.get(pos)?;
    let i = steps[..pos]
        .iter()
        .rposition(|p| p.kind() != "chooseTargets")?;
    let cast = &steps[i];
    (cast.kind() == "playCard"
        && cast.card.is_some()
        && x.frame_card == cast.card
        && steps[i + 1..=pos].iter().enumerate().all(|(offset, v)| {
            v.seat == cast.seat && v.frame_card == cast.card && v.i() == cast.i() + 1 + offset
        }))
    .then_some((i, cast))
}

// 同一条指令中也可能产生多个入链项，必须沿 chainId、itemId 回查来源。
fn confirmed_spell<'a>(ev: &'a Evidence<'_>, card: &str, actor: &str) -> Option<&'a Value> {
    let cmd = ev.command["commandId"].as_str()?;
    let played = ev.event("cardPlayed")?;
    let confirmed = ev.event("resolutionItemConfirmed")?;
    let chain = confirmed["chainId"].as_str()?;
    let item = confirmed["itemId"].as_str()?;
    let mut opening = ev.events.iter().filter(|e| {
        matches!(
            e["type"].as_str(),
            Some("resolutionChainOpened" | "resolutionItemAdded")
        ) && e["payload"]["chainId"] == chain
            && e["payload"]["itemId"] == item
    });
    let source = &opening.next()?["payload"];
    (opening.next().is_none()
        && ev.command["issuedBy"] == actor
        && ev.events.iter().all(|e| e["commandId"] == cmd)
        && played["playerId"] == actor
        && played["cardInstanceId"] == card
        && played["toZone"] == "resolveArea"
        && source["itemKind"] == "spell"
        && source["sourcePlayer"] == actor
        && source["sourceAbilityRef"]["cardInstanceId"] == card)
        .then_some(confirmed)
}

// 支付记录有两种。费用单直接列出回收的符文，或只在 runeReclaimed 中逐张列出。
pub(super) fn shield(steps: &[Intent], pos: usize, r: &Value, t: &Value) -> Option<()> {
    let c = steps.get(pos)?;
    if c.kind() != "chooseTargets" || c.frame_target.is_none() || c.targets.is_empty() {
        return None;
    }
    let (i, cast) = declaration(steps, pos)?;
    if matches!(pos - i, 2 | 4) && repeated_deflect(&steps[i..], r, t).is_some() {
        return Some(());
    }
    let ev = Evidence::new(c, r, t)?;
    let f = ev.target_frame()?;
    let pending = &f["pendingCommandPayload"];
    let target = pending["shieldTargetId"].as_str()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let ids = ev.command["payload"]["targetIds"].as_array()?;
    let card = f["resume"]["sourceCardId"].as_str()?;
    let original = Evidence::new(cast, r, t)?;
    if original.command["payload"]["cardInstanceId"] != card
        || original.command["issuedBy"] != actor
        || f["purpose"] != "runeCost"
        || f["pendingCommandType"] != "spellShield"
        || !ev.command["payload"]["declined"].is_null()
        || pending["shieldCost"].as_u64()? != ids.len() as u64
        || !pending["priorTargetIds"]
            .as_array()?
            .iter()
            .any(|id| id == target)
        || !steps[i + 1..pos]
            .iter()
            .any(|a| a.targets.contains(&c.frame_target))
        || !contains_payment(&cast.recycle, &c.targets)
    {
        return None;
    }
    let mut fee = 0;
    let mut recovered = 0;
    let mut base = 0;
    for step in steps.get(pos..)?.iter().take_while(|s| {
        s.seat == cast.seat
            && (s.kind() == "chooseTargets" && s.frame_card == cast.card
                || s.kind() == "confirmExtraCost" && s.card == cast.card)
    }) {
        let receipt = Evidence::new(step, r, t)?;
        for e in receipt.events {
            let p = &e["payload"];
            if e["commandId"] != receipt.command["commandId"] {
                return None;
            }
            match e["type"].as_str()? {
                "costPaid" if p["playerId"] == actor => {
                    if p["purpose"] == "spellShield" && p["cardInstanceId"] == target {
                        fee += 1;
                    }
                    if p["cardInstanceId"] == card {
                        base += 1;
                    }
                }
                "runeReclaimed"
                    if p["playerId"] == actor && p["cardInstanceIds"].as_array()? == ids =>
                {
                    recovered += 1
                }
                "cardPlayed" => {
                    return (fee == 1
                        && recovered == 1
                        && base > 0
                        && confirmed_spell(&receipt, card, actor)?["targetIds"]
                            .as_array()?
                            .iter()
                            .any(|id| id == target))
                    .then_some(());
                }
                _ => {}
            }
        }
    }
    None
}

// Charm's "base" means the selected enemy's base, not the caster's.
pub(super) fn enemy_base(
    s: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let c = steps.get(pos)?;
    if c.kind() != "chooseTargets"
        || !c.targets.is_empty()
        || offer.actor != c.seat
        || !matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::OrderedStrike { .. })
        )
    {
        return None;
    }
    let (i, cast) = declaration(steps, pos)?;
    if !prompts::card_is(s, cast.card?, "riftbound:charm")
        || !(pos == i + 2 || pos == i + 3 && steps[i + 2].frame_target.is_some())
    {
        return None;
    }
    let pick = &steps[i + 1];
    let [Some(id)] = pick.targets.as_slice() else {
        return None;
    };
    let ev = Evidence::new(c, r, t)?;
    let f = ev.target_frame()?;
    let card = f["resume"]["sourceCardId"].as_str()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let source = Evidence::new(cast, r, t)?;
    let target = Evidence::new(pick, r, t)?;
    if ev.command["payload"]["targetLocation"]["zone"] != "base"
        || f["purpose"] != "effect"
        || f["effectIndex"] != 1
        || f["resume"]["sourcePlayer"] != actor
        || source.command["payload"]["cardInstanceId"] != card
        || target.target_frame()?["resume"]["sourceCardId"] != card
        || confirmed_spell(&ev, card, actor)
            .or_else(|| w4_states::earlier_play(&source, &[&target, &ev]))?["targetIds"]
            != target.command["payload"]["targetIds"]
    {
        return None;
    }
    let d = s.duel();
    let controller = d.world().entity(tcg_core::EntityId(*id))?.controller;
    if controller.index() == offer.actor {
        return None;
    }
    let base = d
        .zones()
        .owned(controller, tcg_riftbound::setup::SeatZone::Base)?;
    offer.pick(|a| a.kind == 0x2b1 && a.subject == Some(*id) && a.aux == u16::from(base.0))
}

// CR 809.1.c. One charge per choice even when the confirmed item lists
// the same target only once. Both selections still go through OrderedStrike.
fn repeated_deflect(steps: &[Intent], r: &Value, t: &Value) -> Option<()> {
    let [cast, first, fee, second, another, ..] = steps else {
        return None;
    };
    let original = Evidence::new(cast, r, t)?;
    let actor = original.command["issuedBy"].as_str()?;
    let card = original.command["payload"]["cardInstanceId"].as_str()?;
    let [Some(unit)] = first.targets.as_slice() else {
        return None;
    };
    if second.targets != first.targets || fee.targets == another.targets {
        return None;
    }
    let mut payments = Vec::new();
    for (n, (pick, pay)) in [(first, fee), (second, another)].into_iter().enumerate() {
        if pick.i() != cast.i() + 2 * n + 1
            || pay.i() != pick.i() + 1
            || pay.frame_target != Some(*unit)
            || !contains_payment(&cast.recycle, &pay.targets)
            || pay.targets.len() != 1
        {
            return None;
        }
        let a = Evidence::new(pick, r, t)?;
        let b = Evidence::new(pay, r, t)?;
        let f = a.target_frame()?;
        let g = b.target_frame()?;
        let pending = &g["pendingCommandPayload"];
        let chosen = &a.command["payload"]["targetIds"];
        if f["purpose"] != "effect"
            || g["purpose"] != "runeCost"
            || g["pendingCommandType"] != "spellShield"
            || pending["shieldCost"] != 1
            || pending["priorTargetIds"] != *chosen
            || pending["shieldTargetId"] != chosen[0]
            || !b.command["payload"]["declined"].is_null()
            || b.event("effectResolved")?["targetIds"] != *chosen
            || [f, g].iter().any(|x| {
                x["resume"]["sourceCardId"] != card
                    || x["resume"]["sourcePlayer"] != actor
                    || x["effectIndex"] != n
            })
            || [a, b].iter().any(|x| {
                x.command["issuedBy"] != actor
                    || x.events
                        .iter()
                        .any(|e| e["commandId"] != x.command["commandId"])
            })
        {
            return None;
        }
        payments.push(&t["commands"][pay.i()]["payload"]["targetIds"]);
    }
    let receipt = Evidence::new(another, r, t)?;
    let chosen = &t["commands"][first.i()]["payload"]["targetIds"];
    if confirmed_spell(&receipt, card, actor)?["targetIds"] != *chosen {
        return None;
    }
    let (mut returned, mut paid, mut base, mut targeted) = (0, 0, 0, 0);
    for event in receipt.events {
        let p = &event["payload"];
        if p["playerId"] != actor {
            continue;
        }
        match event["type"].as_str()? {
            "runeReclaimed" if payments.contains(&&p["cardInstanceIds"]) => {
                if paid != returned || payments.get(paid)? != &&p["cardInstanceIds"] {
                    return None;
                }
                returned += 1;
            }
            "costPaid" if p["purpose"] == "spellShield" => {
                if returned != paid + 1 || p["cardInstanceId"] != chosen[0] {
                    return None;
                }
                paid += 1;
            }
            "costPaid" if p["cardInstanceId"] == card => base += 1,
            "enemyTargeted" => targeted += 1,
            _ => (),
        }
    }
    (base == 1 && paid == 2 && returned == 2 && targeted == 2).then_some(())
}

fn contains_payment(recycled: &[Option<u16>], selected: &[Option<u16>]) -> bool {
    !selected.is_empty()
        && selected
            .iter()
            .enumerate()
            .all(|(i, id)| id.is_some() && !selected[..i].contains(id))
        && recycled.windows(selected.len()).any(|v| v == selected)
}

// 提前读出本次额外费用的真实答复。源游标到达确认命令时才消费，保留其状态核对点。
pub(super) fn extra(
    o: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> Option<(SessionInput, usize)> {
    let (yes, no, echo) = match o.phase {
        SessionPhase::Priority(PriorityPrompt::SpellRepeat { .. }) => (0x221, 0x222, true),
        SessionPhase::Priority(PriorityPrompt::OptionalSpellCost { .. }) => (0x288, 0x289, false),
        _ => return None,
    };
    let (_, cast) = declaration(steps, pos)?;
    let n = steps[pos..]
        .iter()
        .position(|c| c.kind() != "chooseTargets")?
        + pos;
    let next = steps.get(n)?;
    if n == pos
        || next.kind() != "confirmExtraCost"
        || next.card != cast.card
        || next.seat != cast.seat
        || next.seat != o.actor
        || !steps[pos..n]
            .iter()
            .all(|v| v.frame_card == cast.card && v.seat == cast.seat)
    {
        return None;
    }
    let ev = Evidence::new(next, r, t)?;
    let source = ev.command["payload"]["cardInstanceId"].as_str()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let original = Evidence::new(cast, r, t)?;
    if original.command["payload"]["cardInstanceId"] != source
        || original.command["issuedBy"] != actor
    {
        return None;
    }
    // 已经实际支付而后才询问可选费用的链路不符合 CR 355.1.a、357.1。
    for child in &steps[pos..n] {
        let input = Evidence::new(child, r, t)?;
        let frame = input.target_frame()?;
        let cmd = input.command["commandId"].as_str()?;
        if frame["resume"]["sourceCardId"] != source
            || input.command["issuedBy"] != actor
            || input.events.iter().any(|e| {
                e["commandId"] != cmd
                    || matches!(
                        e["type"].as_str(),
                        Some(
                            "costPaid" | "cardPlayed" | "runeReclaimed" | "resolutionItemConfirmed"
                        )
                    )
            })
        {
            return None;
        }
    }
    let frame_id = ev.command["payload"]["frameId"].as_str()?;
    let last = Evidence::new(&steps[n - 1], r, t)?;
    let mut frames = last.events.iter().filter(|e| {
        e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == frame_id
    });
    let frame = &frames.next()?["payload"]["frame"];
    let data = &frame["data"];
    let [option] = data["options"].as_array()?.as_slice() else {
        return None;
    };
    if frames.next().is_some()
        || frame["kind"] != "prompt"
        || frame["promptKind"] != "extraCost"
        || data["playerId"] != actor
        || data["cardInstanceId"] != source
        || data["toZone"] != "resolveArea"
        || ev.event("pausedFramePopped")?["frameId"] != frame_id
    {
        return None;
    }
    let confirmed = confirmed_spell(&ev, source, actor)?;
    let key = option["key"].as_str()?;
    if echo {
        if option["type"] != "echo" || !matches!(key, "echo_0" | "echo_aura_0") {
            return None;
        }
    } else if option["type"] != "extra"
        || key != "energy_orange"
        || option["cost"]["returnEnergy"] != 1
        || option["cost"]["returnColor"] != "orange"
    {
        return None;
    }
    let keys = &ev.command["payload"]["acceptedKeys"];
    let accepted = next.accepted?;
    let answer = ev.event("extraCostConfirmed")?;
    let played = ev.event("cardPlayed")?;
    let choice = if accepted { yes } else { no };
    if keys.as_array()?.len() != usize::from(accepted)
        || (accepted && (keys[0] != key || option["canPay"] != true))
        || (if echo && accepted {
            confirmed["echoCount"] != 1
        } else {
            !confirmed["echoCount"].is_null()
        })
        || answer["acceptedKeys"] != *keys
        || played["paidExtraCosts"] != *keys
        || answer["playerId"] != actor
        || answer["cardInstanceId"] != source
        || o.options.iter().filter(|c| c.kind == choice).count() != 1
    {
        return None;
    }
    Some((o.kind(choice)?, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rb_bridge_019_extra_may_precede_selection_but_not_actual_payment() {
        let mut o = Offer {
            main: false,
            actor: 0,
            options: vec![Candidate {
                kind: 0x289,
                subject: None,
                target: None,
                aux: 0,
                flags: 0,
            }],
            schema: ChoiceSchema::Option,
            phase: SessionPhase::Priority(PriorityPrompt::OptionalSpellCost {
                request: 1.try_into().unwrap(),
                actor: SeatId::new(0).unwrap(),
            }),
        };
        let mut steps = vec![];
        for (i, (kind, range)) in [
            ("playCard", [0, 0]),
            ("chooseTargets", [1, 3]),
            ("confirmExtraCost", [4, 8]),
        ]
        .into_iter()
        .enumerate()
        {
            steps.push(Intent {
                source: Source {
                    command_index: i,
                    command_type: kind.into(),
                    source_event_seq_range: range,
                    ..Default::default()
                },
                end_index: i,
                card: (i != 1).then_some(5),
                frame_card: (i == 1).then_some(5),
                accepted: (i == 2).then_some(false),
                ..Default::default()
            });
        }
        let mut t = json!({"commands":[
            {"issuedBy":"A","payload":{"cardInstanceId":"x"}},
            {"commandId":"b","issuedBy":"A","payload":{"targetIds":["v"],"frameId":"f"}},
            {"commandId":"c","issuedBy":"A","payload":{"acceptedKeys":[],"cardInstanceId":"x","frameId":"g"}}
        ]});
        let mut r = json!({"events":[
            {"type":"pausedFramePushed","payload":{"frame":{"frameId":"f","kind":"targeting","candidateSet":["v"],"operatingPlayerId":"A","resume":{"sourceCardId":"x"}}}},
            {"commandId":"b","type":"targetsChosen","payload":{"frameId":"f","by":"A","targetIds":["v"]}},
            {"commandId":"b","type":"pausedFramePopped"},
            {"commandId":"b","type":"pausedFramePushed","payload":{"frame":{"frameId":"g","kind":"prompt","promptKind":"extraCost","data":{
                "playerId":"A","cardInstanceId":"x","toZone":"resolveArea",
                "options":[{"type":"extra","key":"energy_orange","canPay":true,"cost":{"returnEnergy":1,"returnColor":"orange"}}]
            }}}},
            {"commandId":"c","type":"extraCostConfirmed","payload":{"cardInstanceId":"x","playerId":"A","acceptedKeys":[]}},
            {"commandId":"c","type":"pausedFramePopped","payload":{"frameId":"g"}},
            {"commandId":"c","type":"cardPlayed","payload":{"cardInstanceId":"x","playerId":"A","toZone":"resolveArea","paidExtraCosts":[]}},
            {"commandId":"c","type":"resolutionChainOpened","payload":{"chainId":"z","itemId":"y","itemKind":"spell","sourcePlayer":"A","sourceAbilityRef":{"cardInstanceId":"x"}}},
            {"commandId":"c","type":"resolutionItemConfirmed","payload":{"chainId":"z","itemId":"y","targetIds":["v"]}}
        ]});
        assert_eq!(
            extra(&o, &steps, 1, &r, &t),
            Some((SessionInput::Option(0), 2))
        );
        for (i, key) in [
            (7, "sourcePlayer"),
            (8, "chainId"),
            (8, "itemId"),
            (5, "frameId"),
        ] {
            let mut other = r.clone();
            other["events"][i]["payload"][key] = json!("wrong");
            assert!(extra(&o, &steps, 1, &other, &t).is_none());
        }
        let mut other = r.clone();
        other["events"][7]["payload"]["sourceAbilityRef"]["cardInstanceId"] = json!("wrong");
        assert!(extra(&o, &steps, 1, &other, &t).is_none());
        o.options[0].kind = 0x288;
        steps[2].accepted = Some(true);
        for (key, valid) in [("echo_0", false), ("energy_orange", true)] {
            t["commands"][2]["payload"]["acceptedKeys"] = json!([key]);
            r["events"][4]["payload"]["acceptedKeys"] = json!([key]);
            r["events"][6]["payload"]["paidExtraCosts"] = json!([key]);
            assert_eq!(extra(&o, &steps, 1, &r, &t).is_some(), valid);
        }
        let mut other = r.clone();
        other["events"][3]["payload"]["frame"]["data"]["options"][0]["canPay"] = json!(false);
        assert!(extra(&o, &steps, 1, &other, &t).is_none());
        r["events"][2]["type"] = json!("costPaid");
        assert!(extra(&o, &steps, 1, &r, &t).is_none());
    }

    #[test]
    fn rb_bridge_005_shield_is_bound_to_actual_runes() {
        let payment = [Some(4), Some(9), Some(3)];
        assert!(contains_payment(&payment, &[Some(9), Some(3)]));
        for choice in [[Some(3), Some(9)], [Some(9), Some(9)], [None, Some(9)]] {
            assert!(!contains_payment(&payment, &choice));
        }
    }
}
