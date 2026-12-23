//! 只从当次宣告、同一提示和实际物理副本绑定费用与模式。
use super::*;
use prompts::{Prompt, card_is};
use tcg_riftbound::{deployment::DeploymentAcceleration, setup::SeatZone};
use triggers::Evidence;

type Game<'p> = RiftboundSession<'p, TapeRng>;

fn prompt_source<'a>(p: &'a Prompt<'_>, kind: &str) -> Option<(&'a str, &'a str)> {
    let cmd = p.command;
    let actor = cmd["issuedBy"].as_str()?;
    let source = cmd["payload"]["cardInstanceId"].as_str()?;
    let frame = p.frame;
    let data = &frame["data"];
    (frame["kind"] == "prompt"
        && frame["promptKind"] == kind
        && data["playerId"] == actor
        && data["cardInstanceId"] == source
        && frame["frameId"] == cmd["payload"]["frameId"]
        && p.span.iter().all(|x| x["commandId"] == cmd["commandId"])
        && p.span
            .iter()
            .filter(|x| {
                x["type"] == "pausedFramePopped" && x["payload"]["frameId"] == frame["frameId"]
            })
            .count()
            == 1)
        .then_some((actor, source))
}

// CR 355.3、403.2。打出与移动对应两组不同的模式槽，按触发来源和回执取票。
fn ball_slot(p: &Prompt<'_>) -> Option<u16> {
    let (actor, card) = prompt_source(p, "promptChoice")?;
    let payload = &p.command["payload"];
    let data = &p.frame["data"];
    let resume = &data["resume"];
    let item = &resume["resolutionScope"]["lifecycle"]["item"];
    let answer = p.event("promptChoiceConfirmed")?;
    let locked = p.event("resolutionItemConfirmed")?;
    let mode = payload["selectedOptionId"].as_str()?;
    let offset = match resume["triggerContext"]["matchedTriggerType"].as_str()? {
        "self:onEnterField" => 2,
        "self:onMove" => 4,
        _ => return None,
    };
    let slot = match mode {
        "draw" => offset,
        "damage" => offset + 1,
        _ => return None,
    };
    let reaction_recorded = if let Some(window) = p.event("reactionWindowEntryAdded") {
        window["sourceCardId"] == card
            && window["sourcePlayer"] == actor
            && window["resume"]["resolutionScope"]["lifecycle"]["item"] == *item
            && window["resume"]["pipelineContext"]["mode"]["extra"]["selectedOptionId"] == mode
            && p.span.windows(2).any(|w| {
                w[0]["type"] == "resolutionItemConfirmed"
                    && w[1]["type"] == "reactionWindowEntryAdded"
            })
    } else if let Some(pushed) = p.event("pausedFramePushed") {
        let frame = &pushed["frame"];
        let pipe = &frame["pausedPipeline"];
        frame["kind"] == "reactionWindow"
            && pipe["sourceCardId"] == card
            && pipe["sourcePlayer"] == actor
            && pipe["chainId"] == item["chainId"]
            && p.span.windows(2).any(|w| {
                w[0]["type"] == "resolutionItemConfirmed" && w[1]["type"] == "pausedFramePushed"
            })
    } else {
        false
    };
    let opts = data["options"].as_array()?;
    (data["choiceType"] == "options"
        && opts.len() == 2
        && ["draw", "damage"]
            .iter()
            .all(|v| opts.iter().any(|x| x["id"] == *v))
        && resume["sourcePlayer"] == actor
        && resume["sourceCardId"] == card
        && item["itemKind"] == "skill"
        && item["origin"] == "trigger"
        && answer["playerId"] == actor
        && answer["cardInstanceId"] == card
        && answer["effectIndex"] == 0
        && payload["effectIndex"] == 0
        && answer["selectedOptionId"] == mode
        && locked["chainId"] == item["chainId"].as_str()?
        && locked["itemId"] == item["itemId"].as_str()?
        && locked["targetIds"].as_array()?.is_empty()
        && reaction_recorded)
        .then_some(slot)
}

fn ball(s: &Game<'_>, o: &Offer, id: u16, p: &Prompt<'_>) -> Option<SessionInput> {
    let slot = ball_slot(p)?;
    let d = s.duel();
    let def = d.world().entity(tcg_core::EntityId(id))?.definition;
    let slots = &d.pack().cards[def.0 as usize].slots;
    let flag = u16::try_from(slots.start.to_native())
        .ok()?
        .checked_add(slot)?;
    if slots.len.to_native() != 5
        || o.options.len() != 2
        || !o
            .options
            .iter()
            .all(|v| v.kind == 0x341 && v.subject == Some(id) && v.aux == o.options[0].aux)
    {
        return None;
    }
    o.pick(|a| a.flags == flag)
}

// CR 383.3.b.1、403.4、405.2。确认后没有可支付的友方增益，源项从未定案。
fn monastery(s: &Game<'_>, prev: &Intent, c: &Intent, r: &Value, t: &Value) -> Option<()> {
    let p = Prompt::read(c, r, t)?;
    let (actor, source) = prompt_source(&p, "optional")?;
    let frame = p.frame;
    let parent = frame["parentFrameId"].as_str()?;
    let answer = p.event("optionalConfirmed")?;
    let child = p.event("triggerInterruptChildCompleted")?;
    let accepted = c.accepted?;
    let before = Evidence::new(prev, r, t)?;
    let conquered = before.event("battlefieldConquered")?;
    let field = conquered["battlefieldId"].as_str()?;
    let setup = &before
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?["payload"]["snapshot"];
    if prev.i() + 1 != c.i()
        || conquered["playerId"] != actor
        || !setup["battlefields"]
            .as_array()?
            .iter()
            .any(|a| a["id"] == field && a["card"]["id"] == source)
        || !before
            .events
            .iter()
            .any(|x| x["type"] == "pausedFramePushed" && x["payload"]["frame"] == *frame)
        || !before.events.iter().any(|x| {
            let f = &x["payload"]["frame"];
            x["type"] == "pausedFramePushed"
                && f["frameId"] == parent
                && f["triggerType"] == "trigger:onConquest"
                && f["operatingPlayer"] == actor
        })
        || frame["data"]["source"] != "abilityFlow"
        || answer["accepted"] != accepted
        || answer["playerId"] != actor
        || answer["cardInstanceId"] != source
        || child["childSourceCardId"] != source
        || child["frameId"] != parent
        || !p.span.iter().all(|x| {
            matches!(
                x["type"].as_str(),
                Some(
                    "optionalConfirmed"
                        | "pausedFramePopped"
                        | "triggerInterruptChildCompleted"
                        | "combatSettled"
                        | "spellDuelSettled"
                        | "actionLoopObserved"
                )
            ) || accepted
                && matches!(
                    x["type"].as_str(),
                    Some(
                        "resolutionChainOpened"
                            | "resolutionItemSettled"
                            | "resolutionChainClosed"
                            | "resolutionChainCompletionQueued"
                    )
                )
        })
    {
        return None;
    }
    if accepted {
        let opened = p.event("resolutionChainOpened")?;
        let settled = p.event("resolutionItemSettled")?;
        let id = opened["chainId"].as_str()?;
        if opened["provenance"]["code"] != "conquest"
            || opened["sourcePlayer"] != actor
            || opened["sourceAbilityRef"]["cardInstanceId"] != source
            || opened["origin"] != "trigger"
            || opened["itemKind"] != "skill"
            || settled["sourcePlayer"] != actor
            || settled["sourceCardId"] != source
            || settled["outcome"] != "fizzled"
            || settled["itemId"] != opened["itemId"].as_str()?
            || settled["chainId"] != id
            || p.event("resolutionChainClosed")?["chainId"] != id
        {
            return None;
        }
    }
    let d = s.duel();
    let location = d
        .battlefield_sources()
        .find(|f| Some(f.card.entity.0) == c.card)?
        .site;
    if !d
        .battlefield_control()
        .iter()
        .any(|a| a.site == location && a.controller == SeatId::new(c.seat))
    {
        return None;
    }
    let board = (0..d.world().seat_count())
        .filter_map(SeatId::new)
        .filter_map(|a| d.zones().owned(a, SeatZone::Base))
        .chain(d.zones().active_battlefields(d.world()));
    for zone in board {
        for &id in d.world().members(zone)? {
            let unit = d.world().bind_entity(id)?;
            if d.world().resolve_entity(unit)?.controller.index() == c.seat
                && d.is_unit(unit)
                && d.unit_buff(unit)? != 0
            {
                return None;
            }
        }
    }
    Some(())
}

pub(super) fn folded(
    s: &Game<'_>,
    o: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    o.main
        && c.kind() == "confirmOptional"
        && c.card
            .is_some_and(|id| card_is(s, id, "riftbound:monastery-of-hirana"))
        && monastery(s, prev, c, r, t).is_some()
}

// CR 355.10.c、383.3。付款时的死亡可能又触发一项技能。仅核实回执，触发仍由原生捕获。
fn empower_confirmed(choice: &Prompt<'_>, open: &Value) -> Option<()> {
    let chain = open["chainId"].as_str()?;
    let parent = open["itemId"].as_str()?;
    let command = choice.command["commandId"].as_str()?;
    let mut events = choice.span.iter().filter(|e| {
        matches!(
            e["type"].as_str(),
            Some("cardDestroyed" | "resolutionItemAdded" | "resolutionItemConfirmed")
        )
    });
    let mut next = |kind: &str| {
        let e = events.next()?;
        (e["type"] == kind && e["commandId"] == command).then_some(&e["payload"])
    };
    let confirmed = |p: &Value, item: &str| {
        (p["chainId"] == chain && p["itemId"] == item && p["targetIds"].as_array()?.is_empty())
            .then_some(())
    };
    let paid = next("cardDestroyed")?["cardInstanceId"].as_str()?;
    confirmed(next("resolutionItemConfirmed")?, parent)?;
    if choice.frame["resume"]["chainId"] != chain {
        return None;
    }
    if choice
        .span
        .iter()
        .any(|e| e["type"] == "resolutionItemAdded")
    {
        let child = next("resolutionItemAdded")?;
        let item = child["itemId"].as_str()?;
        let origin = &child["provenance"];
        let source = child["sourceAbilityRef"]["cardInstanceId"].as_str()?;
        let [subject, cause] = origin["refs"].as_array()?.as_slice() else {
            return None;
        };
        if child["chainId"] != chain
            || child["parentItemId"] != parent
            || child["itemKind"] != "skill"
            || item == parent
            || subject["role"] != "subject"
            || subject["kind"] != "card"
            || subject["id"] != paid
            || cause["role"] != "parent"
            || cause["kind"] != "resolutionItem"
            || cause["id"] != parent
            || !(origin["code"] == "trigger:onUnitDestroyed"
                || origin["code"] == "self:onDeath"
                    && source == paid
                    && child["sourcePlayer"] == open["sourcePlayer"])
        {
            return None;
        }
        confirmed(next("resolutionItemConfirmed")?, item)?;
    }
    events.next().is_none().then_some(())
}

// CR 827.1.b–c、355.10.c、357.2。源端把启动与确认拆开。费用另由下一条选牌投票提交。
fn empower(o: &Offer, steps: &[Intent], r: &Value, t: &Value) -> Option<SessionInput> {
    let [a, b, c, ..] = steps else {
        return None;
    };
    if a.seat != b.seat
        || a.seat != c.seat
        || a.i() + 1 != b.i()
        || b.i() + 1 != c.i()
        || a.card != b.card
        || a.card != c.frame_card
        || b.kind() != "confirmOptional"
        || b.accepted != Some(true)
        || c.kind() != "chooseTargets"
        || !matches!(c.targets.as_slice(), [Some(_)])
    {
        return None;
    }
    let declaration = Evidence::new(a, r, t)?;
    let p = Prompt::read(b, r, t)?;
    let (actor, source) = prompt_source(&p, "optional")?;
    let choice = Prompt::read(c, r, t)?;
    let paid = cards::object_receipt(c, &choice, actor, source, "cardDestroyed")?;
    let activation = declaration.event("abilityActivationDeclared")?;
    let answer = p.event("optionalConfirmed")?;
    let open = p.event("resolutionChainOpened")?;
    empower_confirmed(&choice, open)?;
    if declaration.command["issuedBy"] != actor
        || activation["by"] != actor
        || activation["abilityRef"] != declaration.command["payload"]["abilityRef"]
        || activation["abilityRef"]["cardInstanceId"] != source
        || activation["abilityRef"]["abilityIndex"] != 0
        || declaration.event("pausedFramePushed")?["frame"] != *p.frame
        || p.frame["data"]["source"] != "activeAbility"
        || answer["cardInstanceId"] != source
        || answer["playerId"] != actor
        || answer["accepted"] != true
        || p.event("pausedFramePushed")?["frame"] != *choice.frame
        || open["sourceAbilityRef"] != activation["abilityRef"]
        || open["sourcePlayer"] != actor
        || open["itemKind"] != "skill"
        || Some(paid) != c.targets[0]
        || ![declaration.events, p.span].iter().all(|span| {
            span.iter().all(|e| {
                !matches!(
                    e["type"].as_str(),
                    Some(
                        "resolutionItemConfirmed"
                            | "reactionWindowEntryAdded"
                            | "cardDestroyed"
                            | "costPaid"
                    )
                )
            })
        })
    {
        return None;
    }
    o.pick(|x| x.kind == 0x208 && x.subject == a.card)
}

// CR 356.1.a、356.2.b.1、357.1 和官方条目 41994。替代基础费用不走额外费用票。
fn play_receipts<'a>(
    a: &Intent,
    b: &Intent,
    key: &str,
    r: &'a Value,
    t: &'a Value,
) -> Option<Prompt<'a>> {
    if a.kind() != "playCard"
        || b.kind() != "confirmExtraCost"
        || a.i() + 1 != b.i()
        || a.seat != b.seat
        || a.card != b.card
        || b.accepted != Some(true)
        || a.tap != b.tap
        || a.gains != b.gains
        || a.recycle != b.recycle
        || a.haste
    {
        return None;
    }
    let declared = Evidence::new(a, r, t)?;
    let p = Prompt::read(b, r, t)?;
    let (actor, source) = prompt_source(&p, "extraCost")?;
    let declaration = declared.event("cardPlayDeclared")?;
    let data = &p.frame["data"];
    let answer = p.event("extraCostConfirmed")?;
    let paid = p.event("cardPlayed")?;
    let target = &declared.command["payload"]["targetLocation"];
    let [option] = data["options"].as_array()?.as_slice() else {
        return None;
    };
    let keys = &p.command["payload"]["acceptedKeys"];
    if declared.command["issuedBy"] != actor
        || declared.command["payload"]["cardInstanceId"] != source
        || declaration["by"] != actor
        || declaration["cardInstanceId"] != source
        || declared.event("pausedFramePushed")?["frame"] != *p.frame
        || data["targetLocation"] != *target
        || data["prePayMode"] != true
        || data["resume"]["sourceCardId"] != source
        || data["resume"]["sourcePlayer"] != actor
        || option["key"] != key
        || option["canPay"] != true
        || !matches!(keys.as_array()?.as_slice(),[k] if *k==key)
        || answer["acceptedKeys"] != *keys
        || answer["playerId"] != actor
        || answer["cardInstanceId"] != source
        || paid["paidExtraCosts"] != *keys
        || paid["playerId"] != actor
        || paid["cardInstanceId"] != source
        || paid["targetLocation"] != *target
        || !matches!(paid["fromZone"].as_str(), Some("heroSlot" | "hand"))
        || paid["fromZone"] != data["physicalFromZone"]
        || !matches!(paid["toZone"].as_str(), Some("unitArea" | "battlefield"))
        || !p
            .span
            .iter()
            .filter(|e| e["type"] == "costPaid")
            .all(|e| e["payload"]["playerId"] == actor && e["payload"]["cardInstanceId"] == source)
    {
        return None;
    }
    Some(p)
}

fn jhin(o: &Offer, a: &Intent, b: &Intent, r: &Value, t: &Value) -> Option<SessionInput> {
    let p = play_receipts(a, b, "energy_blue", r, t)?;
    let origin = &p.frame["data"]["options"][0]["cost"];
    let fee = p.event("costPaid")?;
    let price = &p.event("cardPlayed")?["paidCost"];
    if a.tap != 0
        || origin["returnEnergy"] != 1
        || origin["returnColor"] != "blue"
        || price["energy"] != 0
        || price["returnEnergy"] != 1
        || jhin_power(&p, fee, &a.recycle, &a.gains).is_none()
    {
        return None;
    }
    o.pick(|v| {
        v.kind == 0x200
            && v.flags == DeploymentAcceleration::Alternate as u16
            && v.subject == a.card
            && Some(v.aux) == a.dest
    })
}

fn jhin_power(
    p: &Prompt<'_>,
    fee: &Value,
    recycled: &[Option<u16>],
    gains: &[Option<u16>],
) -> Option<()> {
    let actor = p.command["issuedBy"].as_str()?;
    match (recycled, gains) {
        ([Some(_)], []) => {
            let actual = p.event("flippedRunesRecycled")?;
            let [rune] = fee["reclaimedRuneIds"].as_array()?.as_slice() else {
                return None;
            };
            (fee["autoFlip"]["blue"] == 1
                && fee["autoFlip"].as_object()?.len() == 1
                && fee["flipToLock"].as_object()?.is_empty()
                && actual["playerId"] == actor
                && matches!(actual["recycledCardIds"].as_array()?.as_slice(),[id] if id==rune))
            .then_some(())
        }
        ([], [Some(_)]) => {
            let [coin] = fee["autoGainCards"].as_array()?.as_slice() else {
                return None;
            };
            let spent = p.event("cardDestroyed")?;
            let gain = p.event("energyGained")?;
            let at = |name: &str| p.span.iter().position(|x| x["type"] == name);
            (fee["autoFlip"].as_object()?.is_empty()
                && fee["flipToLock"].as_object()?.len() == 1
                && fee["flipToLock"]["universal"] == 1
                && spent["isIndicator"] == true
                && spent["controllerIdAtDestroy"] == actor
                && spent["cardInstanceId"] == coin.as_str()?
                && gain["playerId"] == actor
                && gain["generic"] == 0
                && gain["colored"].as_object()?.len() == 1
                && gain["colored"]["universal"] == 1
                && at("cardDestroyed")? < at("energyGained")?
                && at("energyGained")? < at("costPaid")?)
            .then_some(())
        }
        _ => None,
    }
}

fn sea(o: &Offer, a: &Intent, b: &Intent, r: &Value, t: &Value) -> Option<SessionInput> {
    let p = play_receipts(a, b, "boon_payment", r, t)?;
    let price = &p.event("cardPlayed")?["paidCost"];
    let payments = p
        .span
        .iter()
        .filter(|x| x["type"] == "costPaid")
        .map(|x| x["payload"]["autoTap"].as_u64());
    if a.tap != 3
        || !a.recycle.is_empty()
        || !a.gains.is_empty()
        || p.frame["data"]["options"][0]["cost"]["energy"] != 1
        || price["energy"] != 3
        || price["returnEnergy"] != 0
        || !payments.eq([Some(1), Some(2)])
    {
        return None;
    }
    o.pick(|v| v.kind == 0x349 && v.subject == a.card)
}

// Origins 勘误 185、条目 42084。只接受唯一受影响的增益单位和原始替代提示。
fn boss_receipt(p: &Prompt<'_>, accept: bool) -> Option<()> {
    let (actor, card) = prompt_source(p, "promptChoice")?;
    let data = &p.frame["data"];
    let resume = &data["resume"];
    let ctx = resume["pipelineContext"].as_object()?;
    let mut groups = ctx
        .iter()
        .filter(|(key, _)| key.ends_with(":affectedBaseline"));
    let (_, group) = groups.next()?;
    let mut units = group["extra"]["affected"].as_array()?.iter().filter(|x| {
        x["controllerId"] == actor
            && x["zone"] == "battlefield"
            && x["grantTypes"]
                .as_array()
                .is_some_and(|v| v.iter().any(|k| k == "boon"))
    });
    let unit = units.next()?["objectId"].as_str()?;
    let answer = p.event("promptChoiceConfirmed")?;
    if groups.next().is_some()
        || units.next().is_some()
        || data["sourcePlayerId"] != actor
        || data["choiceType"] != "yesNo"
        || resume["pipelineType"] != "combatDestroy"
        || data["cost"]["returnEnergy"] != 1
        || answer["playerId"] != actor
        || answer["cardInstanceId"] != card
        || answer["accepted"] != accept
        || answer["effectIndex"] != 0
        || p.command["payload"]["accepted"] != accept
        || p.command["payload"]["effectIndex"] != 0
    {
        return None;
    }
    if !accept {
        return (p
            .span
            .iter()
            .filter(|e| {
                e["type"] == "cardDestroyed"
                    && e["payload"]["controllerIdAtDestroy"] == actor
                    && e["payload"]["cardInstanceId"] == unit
            })
            .count()
            == 1
            && !p.span.iter().any(|e| {
                matches!(
                    e["type"].as_str(),
                    Some(
                        "costPaid"
                            | "replacementUsageRecorded"
                            | "boonConsumed"
                            | "unitsRecalled"
                            | "flippedRunesRecycled"
                    )
                )
            }))
        .then_some(());
    }
    let fee = p.event("costPaid")?;
    let actual = p.event("flippedRunesRecycled")?;
    let consumed = p.event("boonConsumed")?;
    let recalled = p.event("unitsRecalled")?;
    let tapped = p.event("cardTapped")?;
    let replaced = p.event("replacementUsageRecorded")?;
    let operation = &replaced["operation"];
    let [one] = operation["affected"].as_array()?.as_slice() else {
        return None;
    };
    let [rune] = fee["reclaimedRuneIds"].as_array()?.as_slice() else {
        return None;
    };
    (fee["playerId"] == actor
        && fee["cardInstanceId"] == card
        && fee["autoTap"] == 0
        && fee["autoFlip"].as_object()?.len() == 1
        && fee["autoFlip"].as_object()?.values().next()? == 1
        && actual["playerId"] == actor
        && matches!(actual["recycledCardIds"].as_array()?.as_slice(),[id] if id==rune)
        && operation["type"] == "destroy"
        && operation["continuesOriginal"] == false
        && one["objectId"] == unit
        && one["controllerId"] == actor
        && consumed["targetOwnerId"] == actor
        && consumed["targetUnitId"] == unit
        && recalled["playerId"] == actor
        && recalled["recallState"] == "tapped"
        && matches!(recalled["cardInstanceIds"].as_array()?.as_slice(),[id] if *id==unit)
        && tapped["playerId"] == actor
        && tapped["cardInstanceId"] == card
        && p.span.iter().any(|x| {
            x["type"] == "damageCleared"
                && x["payload"]["cardInstanceId"] == unit
                && x["payload"]["reason"] == "recall"
        })
        && !p
            .span
            .iter()
            .any(|x| x["type"] == "cardDestroyed" && x["payload"]["cardInstanceId"] == unit))
    .then_some(())
}

fn boss(s: &Game<'_>, o: &Offer, c: &Intent, r: &Value, t: &Value) -> Option<SessionInput> {
    let accept = c.accepted?;
    let target = c.frame_target?;
    if !c.gains.is_empty() || c.tap != 0 {
        return None;
    }
    if accept {
        let [Some(rune)] = c.recycle.as_slice() else {
            return None;
        };
        let d = s.duel();
        let actor = SeatId::new(c.seat)?;
        if d.world().locate(tcg_core::EntityId(*rune))?.zone
            != d.zones().owned(actor, SeatZone::Runes)?
        {
            return None;
        }
    } else if !c.recycle.is_empty() {
        return None;
    }
    boss_receipt(&Prompt::read(c, r, t)?, accept)?;
    o.pick(|v| {
        v.kind == 0x34b
            && v.subject == c.card
            && v.target == Some(target)
            && v.aux == if accept { 4 } else { 5 }
    })
}

pub(super) fn replacement_paid(s: &Game<'_>, o: &Offer, c: &Intent, input: &SessionInput) -> bool {
    if !matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::CombatDeathReplacement { .. })
    ) {
        return true;
    }
    let SessionInput::Option(i) = input else {
        return true;
    };
    let a = &o.options[*i as usize];
    if a.kind != 0x34b || a.aux != 4 {
        return true;
    }
    let [Some(id)] = c.recycle.as_slice() else {
        return false;
    };
    let d = s.duel();
    SeatId::new(c.seat)
        .and_then(|actor| d.zones().owned(actor, SeatZone::RuneDeck))
        .and_then(|zone| d.world().members(zone))
        .and_then(|cards| cards.last())
        .is_some_and(|x| x.0 == *id)
}

// Some(None) 表示已识别这一类单卡，但现有证据无法选票，禁止退回通用布尔映射。
pub(super) fn choose(
    s: &Game<'_>,
    o: &Offer,
    cursor: &Cursor,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<Option<(SessionInput, usize)>> {
    let [prev, c, rest @ ..] = steps else {
        return None;
    };
    if o.actor != c.seat || o.schema != ChoiceSchema::Option {
        return None;
    }
    let id = c.card?;
    let choice = match (o.phase, c.kind()) {
        (SessionPhase::TriggerOrder, "confirmPromptChoice")
            if card_is(s, id, "riftbound:the-ball") =>
        {
            Prompt::read(c, r, t)
                .and_then(|p| ball(s, o, id, &p))
                .map(|x| (x, 1))
        }
        (
            SessionPhase::Priority(PriorityPrompt::CombatDeathReplacement { .. }),
            "confirmPromptChoice",
        ) if card_is(s, id, "riftbound:the-boss") => boss(s, o, c, r, t).map(|x| (x, 1)),
        (SessionPhase::Priority(PriorityPrompt::DeploymentPayment { .. }), "confirmExtraCost")
            if card_is(s, id, "riftbound:sea-monkey") =>
        {
            sea(o, prev, c, r, t).map(|x| (x, 1))
        }
        (_, "activateAbility") if o.main && card_is(s, id, "riftbound:escaped-grayback") => {
            empower(o, &steps[1..], r, t).map(|x| (x, 2))
        }
        (_, "playCard")
            if o.main
                && cursor.gained == c.gains.len()
                && cursor.tapped == c.tap
                && cursor.recycled == c.recycle.len()
                && card_is(s, id, "riftbound:jhin-meticulous-killer")
                && rest
                    .first()
                    .is_some_and(|b| b.kind() == "confirmExtraCost" && b.card == c.card) =>
        {
            jhin(o, c, &rest[0], r, t).map(|x| (x, 2))
        }
        _ => return None,
    };
    Some(choice)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(name: &str, payload: Value) -> Value {
        json!({"type":name,"commandId":"answer","payload":payload})
    }

    #[test]
    fn empower_distinguishes_the_paid_item_and_its_death_trigger() {
        let command = json!({"commandId":"answer"});
        let open = json!({"chainId":"chain","itemId":"parent","sourcePlayer":"a"});
        let frame = json!({"resume":{"chainId":"chain"}});
        let read = |span: &[Value]| {
            empower_confirmed(
                &Prompt {
                    command: &command,
                    frame: &frame,
                    span,
                },
                &open,
            )
        };
        let mut span = [
            event("cardDestroyed", json!({"cardInstanceId":"payer"})),
            event(
                "resolutionItemConfirmed",
                json!({"chainId":"chain","itemId":"parent","targetIds":[]}),
            ),
            event(
                "resolutionItemAdded",
                json!({
                    "chainId":"chain","itemId":"child","parentItemId":"parent","itemKind":"skill",
                    "sourcePlayer":"a","sourceAbilityRef":{"cardInstanceId":"payer"},
                    "provenance":{"code":"self:onDeath","refs":[
                        {"role":"subject","kind":"card","id":"payer"},
                        {"role":"parent","kind":"resolutionItem","id":"parent"}
                    ]}
                }),
            ),
            event(
                "resolutionItemConfirmed",
                json!({"chainId":"chain","itemId":"child","targetIds":[]}),
            ),
        ];
        assert_eq!(read(&span[..2]), Some(()));
        assert_eq!(read(&span), Some(()));
        assert_eq!(read(&span[..3]), None);
        span.swap(0, 1);
        assert_eq!(read(&span), None);
        span.swap(0, 1);
        span[2]["payload"]["sourceAbilityRef"]["cardInstanceId"] = json!("observer");
        assert_eq!(read(&span), None);
        span[2]["payload"]["provenance"]["code"] = json!("trigger:onUnitDestroyed");
        assert_eq!(read(&span), Some(()));
        for (i, key) in [(2, "parentItemId"), (1, "chainId"), (3, "itemId")] {
            let mut bad = span.clone();
            bad[i]["payload"][key] = json!("other");
            assert_eq!(read(&bad), None);
        }
        let mut duplicate = span.to_vec();
        duplicate.push(span[1].clone());
        assert_eq!(read(&duplicate), None);
        span[2]["payload"]["provenance"]["refs"][0]["id"] = json!("other");
        assert_eq!(read(&span), None);
    }

    #[test]
    fn ball_modes_bind_to_the_original_trigger_and_confirmed_item() {
        for (trigger, mode, expected) in [
            ("self:onEnterField", "draw", 2),
            ("self:onEnterField", "damage", 3),
            ("self:onMove", "draw", 4),
            ("self:onMove", "damage", 5),
        ] {
            let command = json!({"commandId":"answer","issuedBy":"a","payload":{"cardInstanceId":"gear","frameId":"f","effectIndex":0,"selectedOptionId":mode}});
            let item =
                json!({"itemKind":"skill","origin":"trigger","chainId":"chain","itemId":"item"});
            let frame = json!({"frameId":"f","kind":"prompt","promptKind":"promptChoice","data":{"playerId":"a","cardInstanceId":"gear","choiceType":"options","options":[{"id":"damage"},{"id":"draw"}],"resume":{"sourcePlayer":"a","sourceCardId":"gear","triggerContext":{"matchedTriggerType":trigger},"resolutionScope":{"lifecycle":{"item":item}}}}});
            let mut span = [
                event(
                    "promptChoiceConfirmed",
                    json!({"playerId":"a","cardInstanceId":"gear","effectIndex":0,"selectedOptionId":mode}),
                ),
                event("pausedFramePopped", json!({"frameId":"f"})),
                event(
                    "resolutionItemConfirmed",
                    json!({"chainId":"chain","itemId":"item","targetIds":[]}),
                ),
                event(
                    "reactionWindowEntryAdded",
                    json!({"sourcePlayer":"a","sourceCardId":"gear","resume":{"resolutionScope":{"lifecycle":{"item":item}},"pipelineContext":{"mode":{"extra":{"selectedOptionId":mode}}}}}),
                ),
            ];
            let read = |span: &[Value]| {
                ball_slot(&Prompt {
                    command: &command,
                    frame: &frame,
                    span,
                })
            };
            assert_eq!(read(&span), Some(expected));
            span[2]["payload"]["itemId"] = json!("another");
            assert_eq!(read(&span), None);
            span[2]["payload"]["itemId"] = json!("item");
            span[3]["payload"]["sourceCardId"] = json!("another");
            assert_eq!(read(&span), None);
        }
    }

    #[test]
    fn jhin_requires_exactly_one_real_mind_payment_or_the_spent_coin() {
        let command = json!({"commandId":"answer","issuedBy":"a"});
        let fee = json!({"autoFlip":{"blue":1},"flipToLock":{},"reclaimedRuneIds":["r"]});
        let mut span = [event(
            "flippedRunesRecycled",
            json!({"playerId":"a","recycledCardIds":["r"]}),
        )];
        let power = |span: &[Value], fee: &Value, runes: &[Option<u16>], gains: &[Option<u16>]| {
            jhin_power(
                &Prompt {
                    command: &command,
                    frame: &Value::Null,
                    span,
                },
                fee,
                runes,
                gains,
            )
        };
        assert_eq!(power(&span, &fee, &[Some(1)], &[]), Some(()));
        assert_eq!(power(&span, &fee, &[Some(1)], &[Some(2)]), None);
        span[0]["payload"]["recycledCardIds"][0] = json!("wrong");
        assert_eq!(power(&span, &fee, &[Some(1)], &[]), None);
        let fee = json!({"autoFlip":{},"flipToLock":{"universal":1},"autoGainCards":["coin"]});
        let mut span = [
            event(
                "cardDestroyed",
                json!({"isIndicator":true,"controllerIdAtDestroy":"a","cardInstanceId":"coin"}),
            ),
            event(
                "energyGained",
                json!({"playerId":"a","generic":0,"colored":{"universal":1}}),
            ),
            event("costPaid", fee.clone()),
        ];
        assert_eq!(power(&span, &fee, &[], &[Some(2)]), Some(()));
        span.swap(0, 1);
        assert_eq!(power(&span, &fee, &[], &[Some(2)]), None);
    }

    #[test]
    fn boss_decline_requires_the_affected_unit_to_die_and_no_fee() {
        let command = json!({"commandId":"answer","issuedBy":"a","payload":{"frameId":"f","cardInstanceId":"legend","accepted":false,"effectIndex":0}});
        let frame = json!({"frameId":"f","kind":"prompt","promptKind":"promptChoice","data":{"playerId":"a","sourcePlayerId":"a","cardInstanceId":"legend","choiceType":"yesNo","cost":{"returnEnergy":1},"resume":{"pipelineType":"combatDestroy","pipelineContext":{"test:affectedBaseline":{"extra":{"affected":[{"controllerId":"a","zone":"battlefield","grantTypes":["boon"],"objectId":"unit"}]}}}}}});
        let mut span = vec![
            event(
                "promptChoiceConfirmed",
                json!({"playerId":"a","cardInstanceId":"legend","accepted":false,"effectIndex":0}),
            ),
            event("pausedFramePopped", json!({"frameId":"f"})),
            event(
                "cardDestroyed",
                json!({"cardInstanceId":"unit","controllerIdAtDestroy":"a"}),
            ),
        ];
        let read = |span: &[Value]| {
            boss_receipt(
                &Prompt {
                    command: &command,
                    frame: &frame,
                    span,
                },
                false,
            )
        };
        assert_eq!(read(&span), Some(()));
        span.push(event("costPaid", json!({})));
        assert_eq!(read(&span), None);
        span.pop();
        span[2]["payload"]["cardInstanceId"] = json!("other");
        assert_eq!(read(&span), None);
    }
}
