//! CR 320、337.1–4、383.2.c.3。单次清理的同批死亡，所有待定项均应在响应前定案。
//! 源端先开放一项并结算、之后才宣告同一批的另一项，不能折成一次排序。
use super::*;

pub(in crate::driver) fn delayed(cards: &crate::CardMap, c: &Intent, r: &Value, t: &Value) -> bool {
    if c.kind() != "passReactionFocus" {
        return false;
    }
    Evidence::new(c, r, t)
        .and_then(|ev| check(cards, &ev))
        .is_some()
}

fn check(cards: &crate::CardMap, ev: &Evidence<'_>) -> Option<()> {
    let right = ev.event("resolutionItemAdded")?;
    if right["provenance"]["code"] != "self:onDeath" {
        return None;
    }
    let pass = ev.event("reactionWindowFocusPassed")?;
    let done = ev.event("resolutionItemSettled")?;
    let frame = pass["frameId"].as_str()?;
    let second = ev.command["issuedBy"].as_str()?;
    let at = ev
        .before
        .iter()
        .rposition(|e| e["type"] == "resolutionItemAdded")?;
    let left = &ev.before[at]["payload"];
    let actor = left["sourcePlayer"].as_str()?;
    let first = &ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "reactionWindowFocusPassed")?["payload"];
    if pass["by"] != second
        || pass["passCount"] != 2
        || first["by"] != actor
        || actor == second
        || first["frameId"] != frame
        || first["passCount"] != 1
        || first["nextFocusHolder"] != second
        || done["sourcePlayer"] != actor
        || done["sourceCardId"] != left["sourceAbilityRef"]["cardInstanceId"]
        || done["outcome"] != "resolved"
        || !same(done, left)
        || !same(ev.event("resolutionItemResolving")?, left)
        || ev
            .events
            .iter()
            .any(|e| e["commandId"] != ev.command["commandId"] || e["type"] == "cardDestroyed")
        || ev
            .events
            .iter()
            .position(|e| e["type"] == "resolutionItemSettled")?
            >= ev
                .events
                .iter()
                .position(|e| e["type"] == "resolutionItemAdded")?
    {
        return None;
    }
    let start = ev.before[..at]
        .iter()
        .rposition(|e| e["commandId"] != ev.before[at]["commandId"])
        .map_or(0, |n| n + 1);
    let deaths = &ev.before[start..at];
    let shared =
        left["sourceAbilityRef"]["cardInstanceId"] == right["sourceAbilityRef"]["cardInstanceId"];
    let a = child(&ev.before[at..], left, shared)?;
    let b = child(ev.events, right, false)?;
    if shared {
        delayed_gold(cards, deaths, ev, left, &a["pausedPipeline"])?;
    }
    (a["frameId"] == frame
        && b["frameId"].is_string()
        && b["frameId"] != frame
        && right["sourcePlayer"] == actor
        && left["chainId"].is_string()
        && left["chainId"] == right["chainId"]
        && left["itemId"] != right["itemId"]
        && left["parentItemId"].is_string()
        && left["parentItemId"] == right["parentItemId"]
        && !ev.before[start..]
            .iter()
            .any(|e| e["type"] == "triggerOrderingOpened")
        && !ev.before[at..].iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some("cardDestroyed" | "resolutionItemSettled" | "resolutionItemResolving")
            )
        })
        && same_batch(
            deaths,
            &a["pausedPipeline"]["triggerContext"],
            &b["pausedPipeline"]["triggerContext"],
            actor,
        )?)
    .then_some(())
}

fn same(a: &Value, b: &Value) -> bool {
    a["chainId"].is_string()
        && a["itemId"].is_string()
        && a["chainId"] == b["chainId"]
        && a["itemId"] == b["itemId"]
}

// 只认同席同一实物或相邻死亡的同一批次，不由卡名或同一命令推断同时死亡。
fn same_batch(span: &[Value], a: &Value, b: &Value, actor: &str) -> Option<bool> {
    let x = a["sourceCardId"].as_str()?;
    let y = b["sourceCardId"].as_str()?;
    let mut deaths = span
        .iter()
        .enumerate()
        .filter(|(_, e)| e["type"] == "cardDestroyed");
    let (i, d) = deaths.next()?;
    let dead = &d["payload"];
    let valid = |p: &Value| {
        p["isIndicator"] == false
            && p["controllerIdAtDestroy"] == actor
            && p["deathOccurrence"]["cardRef"]["cardInstanceId"] == p["cardInstanceId"]
            && p["deathOccurrence"]["batchId"].is_string()
    };
    if !valid(dead) {
        return None;
    }
    if x == y {
        return Some(
            a["matchedTriggerType"] == "trigger:onUnitDestroyed"
                && dead["cardInstanceId"] == x
                && deaths.next().is_none(),
        );
    }
    let (j, e) = deaths.next()?;
    let other = &e["payload"];
    Some(
        a["matchedTriggerType"] == "self:onDeath"
            && j == i + 1
            && deaths.next().is_none()
            && valid(other)
            && dead["deathOccurrence"]["batchId"] == other["deathOccurrence"]["batchId"]
            && ((dead["cardInstanceId"] == x && other["cardInstanceId"] == y)
                || (dead["cardInstanceId"] == y && other["cardInstanceId"] == x)),
    )
}

// CR 391.1–2。致命华彩在伤害前登记延迟技能。即使源端将技能记在死者名下，
// 也必须有同一张法术登记、同一目标死亡及法术操控者实际获得金币三项证据。
fn delayed_gold(
    cards: &crate::CardMap,
    span: &[Value],
    ev: &Evidence<'_>,
    left: &Value,
    pipeline: &Value,
) -> Option<()> {
    let target = pipeline["sourceCardId"].as_str()?;
    let mut it = span.iter();
    let reg = &it.find(|e| {
        e["type"] == "playerAuraRegistered"
            && e["payload"]["aura"]["targetCardIds"] == json!([target])
    })?["payload"];
    let actor = reg["playerId"].as_str()?;
    let aura = &reg["aura"];
    let [ab] = aura["abilities"].as_array()?.as_slice() else {
        return None;
    };
    let [effect] = ab["effects"].as_array()?.as_slice() else {
        return None;
    };
    let [_, spawn] = pipeline["effectsOverride"].as_array()?.as_slice() else {
        return None;
    };
    let parent = &it.find(|e| {
        e["type"] == "resolutionItemSettled" && e["payload"]["itemId"] == left["parentItemId"]
    })?["payload"];
    it.find(|e| e["type"] == "cardDestroyed" && e["payload"]["cardInstanceId"] == target)?;
    let gold = ev.event("indicatorSpawned")?;
    (actor != left["sourcePlayer"]
        && left["provenance"]["code"] == "trigger:onUnitDestroyed"
        && aura["auraType"] == "ability"
        && ab["trigger"] == "trigger:onUnitDestroyed"
        && ab["optional"] != true
        && effect["type"] == "spawnIndicator"
        && cards.slug(cards.resolve(&aura["effectOrigin"])?.0) == "riftbound:deadly-flourish"
        && spawn["type"] == "spawnIndicator"
        && spawn["__effectOrigin"] == effect["__effectOrigin"]
        && spawn["templateId"] == effect["templateId"]
        && spawn["templateId"] == gold["templateId"]
        && parent["sourcePlayer"] == actor
        && parent["sourceCardId"].is_string()
        && parent["sourceCardId"] == aura["sourceCardId"]
        && parent["chainId"] == left["chainId"]
        && parent["outcome"] == "resolved"
        && gold["ownerId"] == actor
        && gold["dormant"] == true
        && gold["toZone"] == "equipmentArea")
        .then_some(())
}

fn child<'a>(events: &'a [Value], item: &Value, granted: bool) -> Option<&'a Value> {
    let source = item["sourceAbilityRef"]["cardInstanceId"].as_str()?;
    let slot = item["sourceAbilityRef"]["abilityIndex"].as_u64()? as usize;
    let actor = item["sourcePlayer"].as_str()?;
    let code = item["provenance"]["code"].as_str()?;
    let mut it = events.iter();
    it.find(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"], item))?;
    let f = &it.find(|e| {
        e["type"] == "pausedFramePushed" && e["payload"]["frame"]["kind"] == "reactionWindow"
    })?["payload"]["frame"];
    let p = &f["pausedPipeline"];
    let ctx = &p["triggerContext"];
    let subject = ctx["sourceCardId"].as_str()?;
    if !granted {
        let ability = p["sourceCard"]["abilities"].get(slot)?;
        (ability["optional"] != true && ability["trigger"] == code).then_some(())?;
    } else if slot != p["sourceCard"]["abilities"].as_array()?.len() {
        return None;
    }
    (item["itemKind"] == "skill"
        && p["sourcePlayer"] == actor
        && p["sourceCardId"] == source
        && p["sourceCard"]["id"] == source
        && p["sourceAbilityRef"] == item["sourceAbilityRef"]
        && same(&p["resolutionScope"]["lifecycle"]["item"], item)
        && ctx["matchedTriggerType"] == code
        && ctx["subjectControllerId"] == actor
        && ctx["lastKnownCard"]["id"] == subject
        && (code != "self:onDeath" || subject == source)
        && item["provenance"]["refs"]
            .as_array()?
            .iter()
            .any(|v| v["role"] == "subject" && v["kind"] == "card" && v["id"] == subject))
    .then_some(f)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn different_or_later_deaths_cannot_be_classified_together() {
        let death = |id: &str, batch: &str| json!({"type":"cardDestroyed","payload":{"cardInstanceId":id,"controllerIdAtDestroy":"p","isIndicator":false,"deathOccurrence":{"batchId":batch,"cardRef":{"cardInstanceId":id}}}});
        let a = json!({"sourceCardId":"a","matchedTriggerType":"self:onDeath"});
        let b = json!({"sourceCardId":"b","matchedTriggerType":"self:onDeath"});
        let site = json!({"sourceCardId":"a","matchedTriggerType":"trigger:onUnitDestroyed"});
        let check = |events: &[Value]| same_batch(events, &a, &b, "p") == Some(true);
        assert!(check(&[death("a", "q"), death("b", "q")]));
        assert!(!check(&[death("a", "q"), death("b", "r")]));
        assert!(!check(&[
            death("a", "q"),
            json!({"type":"resolutionItemSettled"}),
            death("b", "q")
        ]));
        assert_eq!(same_batch(&[death("a", "q")], &site, &a, "p"), Some(true));
        assert_eq!(same_batch(&[death("a", "q")], &site, &a, "other"), None);
    }
}
