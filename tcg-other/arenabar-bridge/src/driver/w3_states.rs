//! 交锋焦点与触发定案的时序证据。
use super::*;

// CR 337.2、340.2.a、346.1、347.1.b。直接打出的单位、装备立即结算，交出焦点。随后
// 由触发开启的独立链不再交接。必须同时还原打出前和打出后的交锋焦点。
pub(super) fn retained_focus(c: &Intent, r: &Value, t: &Value) -> bool {
    if !matches!(
        c.kind(),
        "passSpellDuelFocus" | "playCard" | "playStandby" | "activateAbility"
    ) {
        return false;
    }
    let [first, last] = c.source.source_event_seq_range;
    let Some(events) = r["events"].as_array() else {
        return false;
    };
    let Some(commands) = t["commands"].as_array() else {
        return false;
    };
    let Some(prefix) = commands.get(..=c.source.command_index) else {
        return false;
    };
    events
        .get(first..=last)
        .is_some_and(|span| focus_proof(prefix, events, span).is_some())
}

fn one<'a>(events: &'a [Value], kind: &str) -> Option<&'a Value> {
    let mut selected = events.iter().filter(|e| e["type"] == kind);
    let event = selected.next()?;
    selected.next().is_none().then_some(event)
}

fn focus_proof(commands: &[Value], events: &[Value], span: &[Value]) -> Option<()> {
    let (current, prior) = commands.split_last()?;
    let actor = current["issuedBy"].as_str()?;
    if current["flowMode"] != "idle" {
        return None;
    }
    let declared = match current["type"].as_str()? {
        "passSpellDuelFocus" => one(span, "spellDuelFocusPassed")?,
        "playCard" | "playStandby" => {
            let event = one(span, "cardPlayDeclared")?;
            if event["payload"]["cardInstanceId"]
                != current["payload"]["cardInstanceId"].as_str()?
            {
                return None;
            }
            event
        }
        "activateAbility" => {
            let event = one(span, "abilityActivationDeclared")?;
            if event["payload"]["abilityRef"] != current["payload"]["abilityRef"]
                || !event["payload"]["abilityRef"]["cardInstanceId"].is_string()
                || one(span, "resolutionChainOpened")?["payload"]["origin"] != "normal"
            {
                return None;
            }
            event
        }
        _ => return None,
    };
    if declared["commandId"] != current["commandId"].as_str()? || declared["payload"]["by"] != actor
    {
        return None;
    }
    let at = prior.iter().rposition(|action| {
        !(matches!(
            action["type"].as_str(),
            Some("playCard" | "activateAbility")
        ) && action["flowMode"] == "resolving"
            || matches!(
                action["type"].as_str(),
                Some(
                    "chooseTargets"
                        | "confirmOptional"
                        | "passReactionFocus"
                        | "confirmOrder"
                        | "confirmPromptChoice"
                )
            ))
    })?;
    let play = &prior[at];
    if !matches!(play["type"].as_str(), Some("playCard" | "playStandby"))
        || play["issuedBy"] != actor
        || play["flowMode"] != "idle"
    {
        return None;
    }
    let card = play["payload"]["cardInstanceId"].as_str()?;
    let cursor = |cmd: &Value| usize::try_from(cmd["cursorBefore"].as_u64()?).ok();
    let previous = prior.get(at.checked_sub(1)?)?;
    let preceding = events.get(cursor(previous)?..cursor(play)?)?;
    let command = previous["commandId"].as_str()?;
    // CR 345、466.2.c.1.a。没有让过记录时，需证明这次交锋刚随战斗开启。
    let other;
    if preceding
        .iter()
        .any(|e| e["type"] == "spellDuelFocusPassed")
    {
        let sent = one(preceding, "spellDuelFocusPassed")?;
        let sent_by = &sent["payload"];
        other = sent_by["by"].as_str()?;
        if sent["commandId"] != command
            || sent_by["nextFocusHolder"] != actor
            || !matches!(sent_by["passCount"].as_u64(), Some(0 | 1))
        {
            return None;
        }
    } else {
        let opened = one(preceding, "combatInitiated")?;
        let phase = one(preceding, "combatPhaseAdvanced")?;
        other = opened["payload"]["defender"].as_str()?;
        if opened["commandId"] != command
            || phase["commandId"] != command
            || opened["payload"]["attacker"] != actor
            || phase["payload"]["from"] != "none"
            || phase["payload"]["to"] != "spellDuel"
            || preceding.iter().any(|e| e["type"] == "spellDuelInitiated")
        {
            return None;
        }
    }
    let batch = events.get(cursor(play)?..cursor(current)?)?;
    if other == actor
        || current["type"] == "passSpellDuelFocus"
            && (declared["payload"]["passCount"] != 1
                || declared["payload"]["nextFocusHolder"] != other)
    {
        return None;
    }
    let entered = one(
        events.get(cursor(play)?..cursor(commands.get(at + 1)?)?)?,
        "cardPlayed",
    )?;
    let unit = &entered["payload"];
    if entered["commandId"] != play["commandId"].as_str()?
        || unit["playerId"] != actor
        || unit["cardInstanceId"] != card
        || !matches!(
            (unit["cardSubType"].as_str()?, unit["toZone"].as_str()?),
            ("unit" | "hero_unit", "unitArea") | ("equipment", "equipmentArea")
        )
        || !matches!(
            unit["fromZone"].as_str(),
            Some("hand" | "standby" | "heroSlot")
        )
    {
        return None;
    }
    let mut active = None;
    let mut played = false;
    for (index, event) in batch.iter().enumerate() {
        let p = &event["payload"];
        let response = |kind: &str| {
            prior[at + 1..].iter().find(|a| {
                a["type"] == kind
                    && a["flowMode"] == "resolving"
                    && a["commandId"].is_string()
                    && a["commandId"] == event["commandId"]
            })
        };
        match event["type"].as_str()? {
            "cardPlayed" if !played => played = true,
            // CR 337.2、338.1.a.7。原触发链仍在进行，立即结算的回应不会另开普通链。
            "cardPlayed"
                if active.is_some()
                    && matches!(p["cardSubType"].as_str(), Some("unit" | "hero_unit")) =>
            {
                let action = response("playCard")?;
                if action["issuedBy"] != p["playerId"].as_str()?
                    || action["payload"]["cardInstanceId"] != p["cardInstanceId"].as_str()?
                    || p["toZone"] != "unitArea"
                {
                    return None;
                }
            }
            "abilityActivationDeclared" if active.is_some() => {
                let action = response("activateAbility")?;
                if action["issuedBy"] != p["by"].as_str()?
                    || !p["abilityRef"]["cardInstanceId"].is_string()
                    || action["payload"]["abilityRef"] != p["abilityRef"]
                {
                    return None;
                }
            }
            // CR 338.1.a.7、340.2.a。仅容许在独立触发链内追加的响应法术。
            "cardPlayed" => {
                let chain = active?;
                let entry = batch.get(index + 1)?;
                if p["cardSubType"] != "spell"
                    || entry["type"] != "resolutionItemAdded"
                    || entry["payload"]["chainId"] != chain
                    || entry["payload"]["itemKind"] != "spell"
                    || entry["payload"]["sourceAbilityRef"]["cardInstanceId"]
                        != p["cardInstanceId"].as_str()?
                {
                    return None;
                }
            }
            "resolutionChainOpened" if played && active.is_none() && p["origin"] == "trigger" => {
                active = Some(p["chainId"].as_str()?);
            }
            "resolutionChainClosed" if active == Some(p["chainId"].as_str()?) => active = None,
            "spellDuelFocusPassed"
            | "combatInitiated"
            | "spellDuelInitiated"
            | "combatSettled"
            | "spellDuelSettled"
            | "resolutionChainOpened"
            | "resolutionChainClosed"
            | "combatPhaseAdvanced"
            | "turnAdvanced"
            | "abilityActivationDeclared" => return None,
            _ => {}
        }
    }
    active.is_none().then_some(())
}

// CR 383.3.b、42113。核对结算前的实际支出及同一链项新开的反应窗。
pub(super) fn recycled_before_reaction(prompt: &prompts::Prompt<'_>) -> Option<()> {
    let command = prompt.command;
    let actor = command["issuedBy"].as_str()?;
    let source = command["payload"]["cardInstanceId"].as_str()?;
    let data = &prompt.frame["data"];
    let resume = &data["resume"];
    let item = &resume["resolutionScope"]["lifecycle"]["item"];
    let chosen = prompt.event("promptChoiceConfirmed")?;
    let fee = prompt.event("costPaid")?;
    let confirmed = prompt.event("resolutionItemConfirmed")?;
    let next = &prompt.event("pausedFramePushed")?["frame"];
    let paused = &next["pausedPipeline"];
    let at = |kind: &str| prompt.span.iter().position(|e| e["type"] == kind);
    let paid = at("costPaid")?;
    let announced = at("resolutionItemConfirmed")?;
    if prompt.frame["kind"] != "prompt"
        || prompt.frame["promptKind"] != "promptChoice"
        || prompt.frame["frameId"] != command["payload"]["frameId"].as_str()?
        || data["playerId"] != actor
        || data["cardInstanceId"] != source
        || resume["sourceCardId"] != source
        || resume["sourcePlayer"] != actor
        || command["payload"]["selectedOptionId"] != "draw"
        || chosen["selectedOptionId"] != "draw"
        || chosen["playerId"] != actor
        || chosen["cardInstanceId"] != source
        || fee["playerId"] != actor
        || fee["cardInstanceId"] != source
        || confirmed["chainId"] != item["chainId"].as_str()?
        || confirmed["itemId"] != item["itemId"].as_str()?
        || next["kind"] != "reactionWindow"
        || next["passCount"] != 0
        || paused["sourceCardId"] != source
        || paused["sourcePlayer"] != actor
        || paused["resolutionScope"]["lifecycle"]["item"] != *item
        || announced + 1 != at("pausedFramePushed")?
        || at("promptChoiceConfirmed")? >= paid
        || paid >= announced
        || prompt.span.iter().any(|e| {
            e["commandId"] != command["commandId"] || e["type"] == "resolutionItemResolving"
        })
    {
        return None;
    }
    if let Some([token]) = fee["autoGainCards"].as_array().map(Vec::as_slice) {
        let spent = prompt.event("cardDestroyed")?;
        let gain = prompt.event("energyGained")?;
        return (spent["controllerIdAtDestroy"] == actor
            && spent["isIndicator"] == true
            && spent["cardInstanceId"] == token.as_str()?
            && gain["playerId"] == actor
            && gain["colored"]["universal"] == 1
            && gain["generic"] == 0
            && fee["flipToLock"]["universal"] == 1
            && at("promptChoiceConfirmed")? < at("cardDestroyed")?
            && at("cardDestroyed")? < at("energyGained")?
            && at("energyGained")? < paid)
            .then_some(());
    }
    let [rune] = fee["reclaimedRuneIds"].as_array()?.as_slice() else {
        return None;
    };
    if let Some(index) = at("flippedRunesRecycled") {
        let receipt = prompt.event("flippedRunesRecycled")?;
        if !(paid < index
            && index < announced
            && receipt["playerId"] == actor
            && receipt["recycledCardIds"] == fee["reclaimedRuneIds"])
        {
            return None;
        }
    }
    (rune.is_string() && fee["autoFlip"]["purple"] == 1).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rb_theirs_019_requires_an_uninterrupted_unit_play_and_the_same_focus_holder() {
        let commands = json!([
            {"type":"passSpellDuelFocus","commandId":"p","cursorBefore":0,"issuedBy":"a"},
            {"type":"playStandby","commandId":"u","cursorBefore":1,"issuedBy":"b","flowMode":"idle","payload":{"cardInstanceId":"unit"}},
            {"type":"passSpellDuelFocus","commandId":"q","cursorBefore":4,"issuedBy":"b","flowMode":"idle"}
        ]);
        let events = json!([
            {"type":"spellDuelFocusPassed","commandId":"p","payload":{"by":"a","nextFocusHolder":"b","passCount":1}},
            {"type":"cardPlayed","commandId":"u","payload":{"cardInstanceId":"unit","cardSubType":"unit","fromZone":"standby","toZone":"unitArea","playerId":"b"}},
            {"type":"resolutionChainOpened","payload":{"chainId":"x","origin":"trigger"}},
            {"type":"resolutionChainClosed","payload":{"chainId":"x"}},
            {"type":"spellDuelFocusPassed","commandId":"q","payload":{"by":"b","nextFocusHolder":"a","passCount":1}}
        ]);
        let check = |e: &Value| {
            let v = e.as_array().unwrap();
            focus_proof(commands.as_array().unwrap(), v, &v[4..]).is_some()
        };
        assert!(check(&events));
        let mut response = commands.clone();
        response[1]["flowMode"] = json!("resolving");
        let v = events.as_array().unwrap();
        assert!(focus_proof(response.as_array().unwrap(), v, &v[4..]).is_none());
        for (index, key, wrong) in [
            (0, "by", json!("b")),
            (1, "cardInstanceId", json!("other")),
            (2, "origin", json!("normal")),
            (3, "chainId", json!("other")),
            (4, "by", json!("a")),
            (4, "passCount", json!(2)),
        ] {
            let mut changed = events.clone();
            changed[index]["payload"][key] = wrong;
            assert!(!check(&changed));
        }
    }

    #[test]
    fn rb_theirs_013_requires_spent_rune_before_the_reaction_for_that_item() {
        let command = json!({"commandId":"q","issuedBy":"a","payload":{"frameId":"m","cardInstanceId":"s","selectedOptionId":"draw"}});
        let resume = json!({"sourcePlayer":"a","sourceCardId":"s","resolutionScope":{"lifecycle":{"item":{"chainId":"c","itemId":"i"}}}});
        let frame = json!({"frameId":"m","kind":"prompt","promptKind":"promptChoice","data":{"playerId":"a","cardInstanceId":"s","resume":resume}});
        let events = json!([
            {"type":"promptChoiceConfirmed","commandId":"q","payload":{"playerId":"a","cardInstanceId":"s","selectedOptionId":"draw"}},
            {"type":"costPaid","commandId":"q","payload":{"playerId":"a","cardInstanceId":"s","reclaimedRuneIds":["r"],"autoFlip":{"purple":1}}},
            {"type":"flippedRunesRecycled","commandId":"q","payload":{"playerId":"a","recycledCardIds":["r"]}},
            {"type":"resolutionItemConfirmed","commandId":"q","payload":{"itemId":"i","chainId":"c"}},
            {"type":"pausedFramePushed","commandId":"q","payload":{"frame":{"kind":"reactionWindow","passCount":0,"pausedPipeline":resume}}}
        ]);
        let check = |e: &Value| {
            recycled_before_reaction(&prompts::Prompt {
                command: &command,
                frame: &frame,
                span: e.as_array().unwrap(),
            })
            .is_some()
        };
        assert!(check(&events));
        for (index, key, wrong) in [
            (1, "playerId", json!("b")),
            (1, "reclaimedRuneIds", json!([])),
            (2, "recycledCardIds", json!(["other"])),
            (3, "itemId", json!("other")),
        ] {
            let mut changed = events.clone();
            changed[index]["payload"][key] = wrong;
            assert!(!check(&changed));
        }
        let mut late = events.clone();
        late.as_array_mut().unwrap().swap(1, 4);
        assert!(!check(&late));
    }
}
