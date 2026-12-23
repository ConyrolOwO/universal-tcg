//! Bind the original cost and the later targeting step before rejecting a trace.
use super::triggers::Evidence;
use super::*;
use crate::CardMap;

fn linked<'a>(c: &Intent, r: &'a Value, t: &'a Value) -> Option<Evidence<'a>> {
    let ev = Evidence::new(c, r, t)?;
    let id = ev.command["commandId"].as_str()?;
    (ev.command["type"] == c.kind() && ev.events.iter().all(|e| e["commandId"] == id)).then_some(ev)
}

fn same(item: &Value, other: &Value) -> bool {
    item["itemId"].is_string()
        && item["chainId"].is_string()
        && item["itemId"] == other["itemId"]
        && item["chainId"] == other["chainId"]
}

pub(super) fn violation(
    cards: &CardMap,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<&'static str> {
    let c = steps.first()?;
    if c.kind() != "chooseTargets" || c.targets.is_empty() {
        return None;
    }
    let ev = linked(c, r, t)?;
    let frame = ev.target_frame()?;
    let u = &frame["resume"];
    let src = u["sourceCardId"].as_str()?;
    let actor = ev.command["issuedBy"].as_str()?;
    if u["sourcePlayer"] != actor || frame["purpose"] != "effect" {
        return None;
    }
    let slug = cards.slug(cards.resolve(&u["sourceCard"])?.0);
    let ids = ev.command["payload"]["targetIds"].as_array()?;
    if slug == "riftbound:void-burrower" {
        // CR 428.2 and erratum 192. Direct movement is already invalid before
        // the subsequent choice of destination or payment.
        let [target] = ids.as_slice() else {
            return None;
        };
        let added = ev.event("resolutionItemAdded")?;
        let moved = ev.event("cardMoved")?;
        let parent = &u["resolutionScope"]["lifecycle"]["item"];
        return (frame["displaySet"].as_array()?.contains(target)
            && moved["cardInstanceId"] == *target
            && moved["playerId"] == actor
            && moved["fromZone"] == "mainDeck"
            && moved["toZone"] == "resolveArea"
            && added["sourcePlayer"] == actor
            && added["itemKind"] == "card"
            && added["sourceAbilityRef"]["cardInstanceId"] == *target
            && added["parentItemId"].is_string()
            && added["parentItemId"] == parent["itemId"]
            && added["chainId"].is_string()
            && added["chainId"] == u["chainId"]
            && added["chainId"] == parent["chainId"])
            .then_some("RB-THEIRS-005");
    }
    if !matches!(slug, "riftbound:riven-deserter" | "riftbound:last-rites") {
        return None;
    }
    let pick = steps.get(1)?;
    if pick.i() != c.i() + 1 || pick.kind() != "chooseTargets" || pick.seat != c.seat {
        return None;
    }
    let target = linked(pick, r, t)?;
    let uf = &target.target_frame()?["resume"];
    if target.command["issuedBy"] != actor
        || uf["sourcePlayer"] != actor
        || uf["sourceCardId"] != src
        || uf["sourceAbilityRef"] != u["sourceAbilityRef"]
        || u["sourceAbilityRef"]["cardInstanceId"] != src
    {
        return None;
    }
    let chosen = target.command["payload"]["targetIds"].as_array()?;
    if chosen.len() != 1 {
        return None;
    }
    let key = if slug == "riftbound:riven-deserter" {
        let [unit] = ids.as_slice() else { return None };
        let tap = ev.event("cardTapped")?;
        if tap["cardInstanceId"] != *unit || tap["playerId"] != actor {
            return None;
        }
        &u["resolutionScope"]["lifecycle"]["item"]
    } else {
        let moved = ev.event("cardsReclaimed")?;
        let paid = moved["cardInstanceIds"].as_array()?;
        if ids.len() != 2
            || ids[0] == ids[1]
            || paid.len() != 2
            || !ids.iter().all(|id| paid.contains(id))
            || moved["playerId"] != actor
            || moved["fromZone"] != "graveyard"
        {
            return None;
        }
        let opened = target.event("resolutionChainOpened")?;
        if opened["sourcePlayer"] != actor || opened["sourceAbilityRef"]["cardInstanceId"] != src {
            return None;
        }
        opened
    };
    let mut confirms = target
        .events
        .iter()
        .filter(|e| e["type"] == "resolutionItemConfirmed" && same(key, &e["payload"]));
    let locked = &confirms.next()?["payload"];
    (confirms.next().is_none() && locked["targetIds"] == target.command["payload"]["targetIds"])
        .then_some(if slug == "riftbound:riven-deserter" {
            "RB-THEIRS-014"
        } else {
            "RB-THEIRS-015"
        })
}

// CR 355.1.a and 820. Only charge the original failure to Deflect if a
// physical rune left play, the fee was recorded and Echo was still unanswered.
pub(super) fn before_echo(steps: &[Intent], r: &Value, t: &Value) -> Option<()> {
    let [choice, fee, echo, ..] = steps else {
        return None;
    };
    if choice.kind() != "chooseTargets"
        || fee.kind() != "chooseTargets"
        || echo.kind() != "confirmExtraCost"
        || choice.i() + 1 != fee.i()
        || fee.i() + 1 != echo.i()
        || choice.seat != fee.seat
        || choice.seat != echo.seat
        || choice.frame_card.is_none()
        || choice.frame_card != fee.frame_card
        || choice.frame_card != echo.card
    {
        return None;
    }
    let a = linked(choice, r, t)?;
    let b = linked(fee, r, t)?;
    let d = linked(echo, r, t)?;
    let f = b.target_frame()?;
    let src = a.target_frame()?["resume"]["sourceCardId"].as_str()?;
    let actor = a.command["issuedBy"].as_str()?;
    let target = f["pendingCommandPayload"]["shieldTargetId"].as_str()?;
    let ids = b.command["payload"]["targetIds"].as_array()?;
    let paid = b
        .events
        .iter()
        .filter(|e| {
            e["type"] == "costPaid"
                && e["payload"]["purpose"] == "spellShield"
                && e["payload"]["playerId"] == actor
                && e["payload"]["cardInstanceId"] == target
        })
        .count();
    let returned = b.event("runeReclaimed")?;
    (paid == 1
        && !ids.is_empty()
        && f["pendingCommandType"] == "spellShield"
        && f["purpose"] == "runeCost"
        && f["resume"]["sourceCardId"] == src
        && b.command["issuedBy"] == actor
        && d.command["issuedBy"] == actor
        && a.command["payload"]["targetIds"]
            .as_array()?
            .contains(&f["pendingCommandPayload"]["shieldTargetId"])
        && returned["playerId"] == actor
        && returned["cardInstanceIds"] == b.command["payload"]["targetIds"]
        && d.command["payload"]["cardInstanceId"] == src
        && d.command["payload"]["acceptedKeys"].is_array()
        && b.events.iter().any(|e| {
            let prompt = &e["payload"]["frame"];
            e["type"] == "pausedFramePushed"
                && prompt["frameId"].is_string()
                && prompt["frameId"] == d.command["payload"]["frameId"]
                && prompt["kind"] == "prompt"
                && prompt["data"]["playerId"] == actor
                && prompt["data"]["cardInstanceId"] == src
                && prompt["data"]["options"]
                    .as_array()
                    .is_some_and(|opts| matches!(opts.as_slice(),[opt] if opt["type"]=="echo"))
        }))
    .then_some(())
}

// RB-BRIDGE-044. CR 357. The declaration does not contain the two runes.
// Require a complete, ordered payment receipt before binding either of them.
pub(super) fn butcher(
    s: &RiftboundSession<'_, TapeRng>,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<Vec<(u16, u16)>> {
    let [a, b, ..] = steps else { return None };
    if a.kind() != "activateAbility"
        || b.kind() != "chooseTargets"
        || !w4_states::same_activation(a.i(), b.i(), t)
        || a.card != b.frame_card
        || a.seat != b.seat
        || !prompts::card_is(s, a.card?, "riftbound:butcher-of-the-sands")
        || !a.recycle.is_empty()
        || a.tap != 0
        || !a.gains.is_empty()
    {
        return None;
    }
    let start = linked(a, r, t)?;
    let ev = linked(b, r, t)?;
    let frame = ev.target_frame()?;
    let actor = start.command["issuedBy"].as_str()?;
    let ability = &start.command["payload"]["abilityRef"];
    let src = ability["cardInstanceId"].as_str()?;
    let declare = start.event("abilityActivationDeclared")?;
    let item = ev.event("resolutionChainOpened")?;
    let gain = ev.event("energyGained")?;
    let paid = ev.event("costPaid")?;
    let tap = ev.event("cardTapped")?;
    let ids = ev.command["payload"]["targetIds"].as_array()?;
    if ev.command["issuedBy"] != actor
        || ids.len() != 2
        || ids[0] == ids[1]
        || b.targets.len() != 2
        || frame["purpose"] != "runeCost"
        || frame["pendingCommandType"] != "activateAbility"
        || frame["resume"]["sourceAbilityRef"] != *ability
        || frame["resume"]["sourcePlayer"] != actor
        || declare["by"] != actor
        || declare["abilityRef"] != *ability
        || start.event("pausedFramePushed")?["frame"] != *frame
        || ev.event("pausedFramePopped")?["frameId"] != frame["frameId"]
        || item["sourceAbilityRef"] != *ability
        || item["sourcePlayer"] != actor
        || item["itemKind"] != "skill"
        || !same(item, ev.event("resolutionItemConfirmed")?)
        || !same(item, ev.event("resolutionItemSettled")?)
        || paid["playerId"] != actor
        || paid["cardInstanceId"] != src
        || tap["playerId"] != actor
        || tap["cardInstanceId"] != src
        || gain["playerId"] != actor
        || gain["generic"] != 2
        || gain["restriction"]["subType"] != "unit"
        || gain["restriction"]["unitActiveAbility"] != true
    {
        return None;
    }
    let mut actions = Vec::new();
    let mut count = 0;
    let mut flipped = false;
    let mut tapped = false;
    for e in ev.events.iter().filter(|e| {
        matches!(
            e["type"].as_str(),
            Some("runeTapToggled" | "runeFlipToggled" | "runeReclaimed")
        )
    }) {
        let p = &e["payload"];
        let id = ids.get(count)?;
        let entity = b.targets[count]?;
        if p["playerId"] != actor {
            return None;
        }
        match e["type"].as_str()? {
            "runeTapToggled"
                if !tapped
                    && !flipped
                    && p["cardInstanceId"] == *id
                    && p["tapped"] == true
                    && p["genericDelta"] == 1 =>
            {
                actions.push((0x100, entity));
                tapped = true;
            }
            "runeFlipToggled"
                if !flipped
                    && p["cardInstanceId"] == *id
                    && p["flipped"] == true
                    && p["coloredDelta"] == 1 =>
            {
                flipped = true
            }
            "runeReclaimed"
                if flipped && p["cardInstanceIds"].as_array()?.as_slice() == [id.clone()] =>
            {
                actions.push((0x101, entity));
                count += 1;
                flipped = false;
                tapped = false;
            }
            _ => return None,
        }
    }
    (count == 2).then_some(actions)
}

// 42198. Match the same activated item and the originally selected unit.
pub(super) fn return_unit(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let (c, past) = steps.split_last()?;
    let source = c.card?;
    if c.kind() != "confirmPromptChoice"
        || c.seat != o.actor
        || o.options.len() != 2
        || !matches!(
            o.phase,
            SessionPhase::Priority(PriorityPrompt::TriggerZone(_))
        )
        || !prompts::card_is(s, source, "riftbound:bedeviling-stranger")
    {
        return None;
    }
    let candidate = o.options.iter().find(|a| a.kind == 0x276)?;
    let unit = candidate.subject?;
    let ev = linked(c, r, t)?;
    let prompt = prompts::Prompt::read(c, r, t)?;
    let actor = ev.command["issuedBy"].as_str()?;
    let src = ev.command["payload"]["cardInstanceId"].as_str()?;
    let data = &prompt.frame["data"];
    let u = &data["resume"];
    let key = &u["resolutionScope"]["lifecycle"]["item"];
    let answer = ev.event("promptChoiceConfirmed")?;
    let settled = ev.event("resolutionItemSettled")?;
    let confirmed = ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "resolutionItemConfirmed" && same(key, &e["payload"]))?;
    let target = past.iter().rev().find(|v| {
        v.kind() == "chooseTargets"
            && v.frame_card == Some(source)
            && v.targets == [Some(unit)]
            && v.seat == o.actor
    })?;
    let origin = linked(target, r, t)?;
    let resume = &origin.target_frame()?["resume"];
    let [raw] = origin.command["payload"]["targetIds"]
        .as_array()?
        .as_slice()
    else {
        return None;
    };
    let yes = c.accepted?;
    if data["choiceType"] != "yesNo"
        || data["playerId"] != actor
        || data["cardInstanceId"] != src
        || u["sourceCardId"] != src
        || u["sourcePlayer"] != actor
        || answer["cardInstanceId"] != src
        || answer["accepted"] != yes
        || answer["playerId"] != actor
        || !same(key, settled)
        || settled["sourceCardId"] != src
        || settled["outcome"] != "resolved"
        || settled["sourcePlayer"] != actor
        || !same(key, &resume["resolutionScope"]["lifecycle"]["item"])
        || !confirmed["payload"]["targetIds"].as_array()?.contains(raw)
    {
        return None;
    }
    if yes {
        let moved = ev.event("cardMoved")?;
        let effect = ev.event("effectResolved")?;
        if !same(key, effect)
            || effect["targetIds"] != origin.command["payload"]["targetIds"]
            || moved["cardInstanceId"] != *raw
            || moved["fromZone"] != "unitArea"
            || moved["toZone"] != "hand"
        {
            return None;
        }
    } else if ev
        .events
        .iter()
        .any(|e| matches!(e["type"].as_str(), Some("unitMoved" | "cardMoved")))
    {
        return None;
    }
    o.kind(if yes { 0x276 } else { 0x277 })
}
