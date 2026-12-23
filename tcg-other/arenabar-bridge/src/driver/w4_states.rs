//! 跨命令的宣告与回执。临时变量只保存原生实体与源命令位置。
use super::{triggers::Evidence, *};
use tcg_core::EntityId;
use tcg_riftbound::setup::SeatZone;

// 激活按钮可能在选符文时被再次点击。只有完全相同且零事件的重试才是空操作。
pub(super) fn same_activation(start: usize, end: usize, t: &Value) -> bool {
    let Some((a, rest)) = t["commands"]
        .as_array()
        .and_then(|v| v.get(start..=end))
        .and_then(<[_]>::split_first)
    else {
        return false;
    };
    let Some((pick, repeats)) = rest.split_last() else {
        return false;
    };
    a["payload"]["abilityRef"]["cardInstanceId"].is_string()
        && pick["cursorBefore"].is_u64()
        && repeats.iter().all(|cmd| {
            cmd["cursorBefore"] == pick["cursorBefore"]
                && cmd["type"] == "activateAbility"
                && cmd["flowMode"] == "targeting"
                && cmd["issuedBy"] == a["issuedBy"]
                && cmd["payload"] == a["payload"]
        })
}

fn linked(ev: &Evidence<'_>) -> bool {
    ev.command["commandId"].is_string()
        && ev
            .events
            .iter()
            .all(|e| e["commandId"] == ev.command["commandId"])
}
fn same(item: &Value, receipt: &Value) -> bool {
    item["chainId"].is_string()
        && item["itemId"].is_string()
        && receipt["chainId"] == item["chainId"]
        && receipt["itemId"] == item["itemId"]
}

// 老版在宣告时就记录打出和链编号，最后一次位移选择才定案。
// CR 355、434 和条目 42033。只允许紧邻且无其他行动、无响应、无二次收费的同项操作。
pub(super) fn earlier_play<'a>(
    start: &Evidence<'_>,
    choices: &[&'a Evidence<'_>],
) -> Option<&'a Value> {
    let actor = start.command["issuedBy"].as_str()?;
    let card = start.command["payload"]["cardInstanceId"].as_str()?;
    let played = start.event("cardPlayed")?;
    let item = start.event("resolutionChainOpened")?;
    let locked = choices.last()?.event("resolutionItemConfirmed")?;
    (linked(start)
        && start.command["type"] == "playCard"
        && played["cardInstanceId"] == card
        && played["playerId"] == actor
        && played["toZone"] == "resolveArea"
        && played["fromZone"] == "hand"
        && item["itemKind"] == "spell"
        && item["sourceAbilityRef"]["cardInstanceId"] == card
        && item["sourcePlayer"] == actor
        && same(item, locked)
        && !start.events.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some(
                    "resolutionItemConfirmed"
                        | "resolutionItemResolving"
                        | "reactionWindowFocusPassed"
                )
            )
        }))
    .then_some(())?;
    for (index, ev) in choices.iter().enumerate() {
        let f = ev.target_frame()?;
        let u = &f["resume"];
        let effect = ev.event("effectResolved")?;
        (linked(ev)
            && ev.command["issuedBy"] == actor
            && f["purpose"] == "effect"
            && f["effectIndex"] == index
            && u["sourceCardId"] == card
            && u["sourcePlayer"] == actor
            && same(item, &u["resolutionScope"]["lifecycle"]["item"])
            && same(item, effect)
            && effect["effectIndex"] == index
            && effect["sourceAbilityRef"]["cardInstanceId"] == card
            && effect["targetIds"] == ev.command["payload"]["targetIds"]
            && !ev.events.iter().any(|e| {
                matches!(
                    e["type"].as_str(),
                    Some(
                        "costPaid"
                            | "cardPlayed"
                            | "resolutionChainOpened"
                            | "resolutionItemAdded"
                            | "resolutionItemResolving"
                            | "reactionWindowFocusPassed"
                    )
                ) || e["type"] == "resolutionItemConfirmed" && index + 1 != choices.len()
            }))
        .then_some(())?;
    }
    Some(locked)
}

fn site(
    session: &RiftboundSession<'_, TapeRng>,
    step: &Intent,
    ev: &Evidence<'_>,
    target: u16,
) -> Option<u16> {
    if let Some(place) = step.target_zone {
        return (step.targets.len() == 1 && step.dest.is_none()).then_some(place);
    }
    let d = session.duel();
    let controller = d.world().entity(EntityId(target))?.controller;
    (step.targets.is_empty() && ev.command["payload"]["targetLocation"]["zone"] == "base")
        .then_some(u16::from(d.zones().owned(controller, SeatZone::Base)?.0))
}

// Void Assault 在源端交错声明人和目的地，原生先声明双方单位，再逐一投地点。
// 四次实际投票仍记录各自的源命令，不能把目的地当成第二名单位或替玩家选人。
pub(super) fn void_assault(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> Option<(SessionInput, usize, usize)> {
    if !matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::OrderedStrike { .. })
    ) || o.schema != ChoiceSchema::Option
    {
        return None;
    }
    let current = steps.get(pos)?;
    let card = current.frame_card?;
    if current.kind() != "chooseTargets"
        || o.actor != current.seat
        || !prompts::card_is(s, card, "riftbound:void-assault")
    {
        return None;
    }
    let offset =
        usize::try_from(Evidence::new(current, r, t)?.target_frame()?["effectIndex"].as_u64()?)
            .ok()?;
    if !matches!(offset, 1 | 3) {
        return None;
    }
    let start = pos.checked_sub(offset + 1)?;
    let [cast, a, b, c, d] = steps.get(start..start + 5)? else {
        return None;
    };
    if cast.kind() != "playCard" || cast.card != Some(card) || cast.seat != o.actor {
        return None;
    }
    let ([Some(first)], [Some(second)]) = (&a.targets[..], &c.targets[..]) else {
        return None;
    };
    let play = Evidence::new(cast, r, t)?;
    let mut chosen = vec![];
    let mut data = Vec::new();
    for (i, step) in [a, b, c, d].iter().enumerate() {
        if step.i() != cast.i() + i + 1
            || step.seat != o.actor
            || step.frame_card != Some(card)
            || step.kind() != "chooseTargets"
        {
            return None;
        }
        let e = Evidence::new(step, r, t)?;
        let ids = e.command["payload"]["targetIds"].as_array()?;
        let f = e.target_frame()?;
        let u = &f["resume"];
        let actor = play.command["issuedBy"].as_str()?;
        let source = play.command["payload"]["cardInstanceId"].as_str()?;
        let effect = e.event("effectResolved")?;
        if !linked(&e)
            || e.command["issuedBy"] != actor
            || f["purpose"] != "effect"
            || f["effectIndex"] != i
            || u["sourceCardId"] != source
            || u["sourcePlayer"] != actor
            || effect["sourceAbilityRef"]["cardInstanceId"] != source
            || effect["effectIndex"] != i
            || effect["targetIds"].as_array()? != ids
            || ids.len() > 1
            || i < 3
                && e.events.iter().any(|e| {
                    !matches!(
                        e["type"].as_str(),
                        Some(
                            "targetsChosen"
                                | "effectResolved"
                                | "pausedFramePushed"
                                | "enemyTargeted"
                                | "enemyTargetedBySpellOrUnitSkill"
                                | "enemyUnitTargeted"
                                | "actionLoopObserved"
                        )
                    )
                })
        {
            return None;
        }
        for id in ids {
            if !chosen.contains(id) {
                chosen.push(id.clone())
            }
        }
        data.push(e);
    }
    let [one, site_one, two, site_two] = data.as_slice() else {
        return None;
    };
    let locked = if play.events.iter().any(|e| e["type"] == "cardPlayed") {
        earlier_play(&play, &[one, site_one, two, site_two])?
    } else {
        let item = site_two.event("resolutionChainOpened")?;
        let confirmed = site_two.event("resolutionItemConfirmed")?;
        let source = play.command["payload"]["cardInstanceId"].as_str()?;
        let played = site_two.event("cardPlayed")?;
        (linked(&play)
            && same(item, confirmed)
            && item["sourceAbilityRef"]["cardInstanceId"] == source
            && item["itemKind"] == "spell"
            && item["sourcePlayer"] == play.command["issuedBy"]
            && played["cardInstanceId"] == source
            && played["playerId"] == item["sourcePlayer"]
            && played["toZone"] == "resolveArea")
            .then_some(confirmed)?
    };
    if locked["targetIds"].as_array()? != &chosen {
        return None;
    }
    let x = site(s, b, site_one, *first)?;
    let y = site(s, d, site_two, *second)?;
    if offset == 1 && o.kind(0x220).is_some() {
        return Some((
            o.pick(|v| v.kind == 0x220 && v.aux == 2 && v.subject == Some(*second))?,
            1,
            0,
        ));
    }
    let (target, dest, consume) = if offset == 1 {
        (*first, x, 2)
    } else {
        (*second, y, 1)
    };
    Some((
        o.pick(|v| v.kind == 0x2b1 && v.subject == Some(target) && v.aux == dest)?,
        0,
        consume,
    ))
}

// CR 355.1.a、356、357、809.1.c。只有同一施法的两个单位和一枚法盾符文。
// 引导式选择中先回答支出，真正的扣费可在第二名单位答完后才落到外部日志。
pub(super) struct ShieldCast {
    pub(super) cast: usize,
    pub(super) fee: usize,
    pub(super) swap: bool,
    units: [Option<u16>; 2],
    tap: Option<u16>,
    recycle: Vec<Option<u16>>,
    auto: usize,
}
impl ShieldCast {
    pub(super) fn cast(
        &self,
        offer: &Offer,
        cursor: &mut Cursor,
        steps: &[Intent],
        source: &mut Option<usize>,
    ) -> Option<SessionInput> {
        let cost = self.cast + if self.swap { 3 } else { 4 };
        if let Some(rune) = self.tap
            && cursor.rune_step == 0
        {
            *source = Some(cost);
            cursor.rune_step += 1;
            return offer.pick(|v| v.kind == 0x100 && v.subject == Some(rune));
        }
        if cursor.tapped < self.auto {
            cursor.tapped += 1;
            *source = Some(cost);
            return offer
                .pick(|v| v.kind == 0x100 && self.recycle.contains(&v.subject))
                .or_else(|| offer.kind(0x100));
        }
        if let Some(&Some(rune)) = self.recycle.get(cursor.recycled) {
            *source = Some(cost);
            cursor.recycled += 1;
            return offer.pick(|v| v.kind == 0x101 && v.subject == Some(rune));
        }
        let cast = &steps[self.cast];
        offer
            .pick(|v| v.kind == 0x206 && v.subject == cast.card)
            .inspect(|_| cursor.next())
    }

    pub(super) fn pair(
        &self,
        s: &RiftboundSession<'_, TapeRng>,
        o: &Offer,
        steps: &[Intent],
    ) -> Option<SessionInput> {
        let location = |id| s.duel().world().locate(EntityId(id)).map(|p| p.zone);
        let zone = location(self.units[0]?)?;
        if o.schema != (ChoiceSchema::Set { min: 2, max: 2 })
            || o.actor != steps[self.cast].seat
            || zone != location(self.units[1]?)?
            || !s.duel().zones().fields.contains(&zone)
        {
            return None;
        }
        o.targets(&self.units)
    }
}

pub(super) fn shield_casts(
    s: &RiftboundSession<'_, TapeRng>,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Vec<ShieldCast> {
    let mut out = Vec::new();
    for (i, cast) in steps.iter().enumerate() {
        if cast.kind() != "playCard" {
            continue;
        }
        let Some(id) = cast.card else { continue };
        let swap = prompts::card_is(s, id, "riftbound:switcheroo");
        if (swap || prompts::card_is(s, id, "riftbound:rampage"))
            && let Some(plan) = read_pair(&steps[i..], i, swap, r, t)
        {
            out.push(plan);
        }
    }
    out
}

fn read_pair(
    steps: &[Intent],
    start: usize,
    swap: bool,
    r: &Value,
    t: &Value,
) -> Option<ShieldCast> {
    let cast = steps.first()?;
    let declaration = Evidence::new(cast, r, t)?;
    let card = declaration.command["payload"]["cardInstanceId"].as_str()?;
    let actor = declaration.command["issuedBy"].as_str()?;
    let declared = declaration.event("cardPlayDeclared")?;
    if !linked(&declaration)
        || declared["by"] != actor
        || declared["cardInstanceId"] != card
        || !declaration.events.iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some("cardPlayDeclared" | "pausedFramePushed" | "actionLoopObserved")
            )
        })
    {
        return None;
    }
    let last = if swap { 3 } else { 4 };
    let final_step = steps.get(last)?;
    let receipt = Evidence::new(final_step, r, t)?;
    let played = receipt.event("cardPlayed")?;
    let item = receipt.event("resolutionChainOpened")?;
    let locked = receipt.event("resolutionItemConfirmed")?;
    if !same(item, locked)
        || item["sourceAbilityRef"]["cardInstanceId"] != card
        || item["itemKind"] != "spell"
        || item["sourcePlayer"] != actor
        || played["cardInstanceId"] != card
        || played["playerId"] != actor
        || played["fromZone"] != "hand"
        || played["toZone"] != "resolveArea"
        || !final_step.gains.is_empty()
    {
        return None;
    }
    let mut previous = declaration;
    let mut extra = false;
    if !swap {
        let option = steps.get(1)?;
        let answer = Evidence::new(option, r, t)?;
        let frame = &previous.event("pausedFramePushed")?["frame"];
        let choice = answer.event("extraCostConfirmed")?;
        let keys = &answer.command["payload"]["acceptedKeys"];
        if option.kind() != "confirmExtraCost"
            || option.i() != cast.i() + 1
            || option.card != cast.card
            || option.seat != cast.seat
            || !linked(&answer)
            || answer.command["issuedBy"] != actor
            || answer.command["payload"]["cardInstanceId"] != card
            || frame["promptKind"] != "extraCost"
            || frame["frameId"] != answer.command["payload"]["frameId"].as_str()?
            || frame["data"]["cardInstanceId"] != card
            || frame["data"]["playerId"] != actor
            || answer.event("pausedFramePopped")?["frameId"] != frame["frameId"]
            || choice["cardInstanceId"] != card
            || choice["playerId"] != actor
            || choice["acceptedKeys"] != *keys
            || played["paidExtraCosts"] != *keys
            || !answer.events.iter().all(|e| {
                matches!(
                    e["type"].as_str(),
                    Some(
                        "extraCostConfirmed"
                            | "pausedFramePopped"
                            | "pausedFramePushed"
                            | "actionLoopObserved"
                    )
                )
            })
        {
            return None;
        }
        extra = option.accepted?;
        if extra && *keys != json!(["energy_orange"]) || !extra && *keys != json!([]) {
            return None;
        }
        previous = answer;
    }
    let mut units = [None; 2];
    let mut chosen = Vec::new();
    let mut fee = None;
    for (ix, step) in steps.iter().enumerate().take(last + 1).skip(last - 2) {
        if step.kind() != "chooseTargets"
            || step.i() != cast.i() + ix
            || step.seat != cast.seat
            || step.frame_card != cast.card
        {
            return None;
        }
        let ev = Evidence::new(step, r, t)?;
        let f = ev.target_frame()?;
        let u = &f["resume"];
        let ids = &ev.command["payload"]["targetIds"];
        let [Some(id)] = step.targets[..] else {
            return None;
        };
        if !linked(&ev)
            || ev.command["issuedBy"] != actor
            || u["sourceCardId"] != card
            || u["sourcePlayer"] != actor
            || u["sourceAbilityRef"]["cardInstanceId"] != card
            || previous.event("pausedFramePushed")?["frame"] != *f
            || ids.as_array()?.len() != 1
            || ix != last
                && ev.events.iter().any(|e| {
                    !matches!(
                        e["type"].as_str(),
                        Some(
                            "targetsChosen"
                                | "effectResolved"
                                | "pausedFramePushed"
                                | "pausedFramePopped"
                                | "actionLoopObserved"
                        )
                    )
                })
        {
            return None;
        }
        if f["purpose"] == "effect" {
            let n = chosen.len();
            if n >= 2
                || f["effectIndex"] != n
                || f["minSelections"] != 1
                || f["maxSelections"] != 1
                || chosen.contains(&ids[0])
            {
                return None;
            }
            units[n] = Some(id);
            chosen.push(ids[0].clone());
            if !ev.events.iter().any(|e| {
                e["type"] == "pausedFramePushed" && e["payload"]["frame"]["purpose"] == "runeCost"
            }) {
                let done = ev.event("effectResolved")?;
                if done["sourceAbilityRef"]["cardInstanceId"] != card
                    || done["effectIndex"] != n
                    || done["targetIds"] != *ids
                {
                    return None;
                }
            }
        } else {
            let idx = chosen.len().checked_sub(1)?;
            let pending = &f["pendingCommandPayload"];
            let effect = ev.event("effectResolved")?;
            if fee.is_some()
                || f["purpose"] != "runeCost"
                || f["pendingCommandType"] != "spellShield"
                || !ev.command["payload"]["declined"].is_null()
                || pending["shieldCost"] != 1
                || pending["shieldTargetId"] != chosen[idx]
                || pending["priorTargetIds"] != json!([chosen[idx]])
                || step.frame_target != units[idx]
                || f["effectIndex"] != idx
                || effect["targetIds"] != pending["priorTargetIds"]
                || effect["effectIndex"] != idx
                || effect["sourceAbilityRef"]["cardInstanceId"] != card
                || ev.event("pausedFramePopped")?["frameId"] != f["frameId"]
            {
                return None;
            }
            fee = Some((ix, id, ids[0].clone(), chosen[idx].clone()));
        }
        previous = ev;
    }
    let (ix, rune, token, target) = fee?;
    if chosen.len() != 2 || locked["targetIds"].as_array()? != &chosen || !swap && ix != last {
        return None;
    }
    let tap = physical(&receipt, actor, &token, &target, card, extra)?;
    let mut recycle = final_step.recycle.clone();
    if recycle.iter().filter(|&&v| v == Some(rune)).count() != 1
        || recycle.iter().any(Option::is_none)
        || recycle
            .iter()
            .enumerate()
            .any(|(i, id)| recycle[..i].contains(id))
    {
        return None;
    }
    if !swap {
        recycle.sort_by_key(|v| *v != Some(rune));
    }
    Some(ShieldCast {
        cast: start,
        fee: start + ix,
        swap,
        units,
        tap: tap.then_some(rune),
        recycle,
        auto: final_step.tap,
    })
}

fn physical(
    ev: &Evidence<'_>,
    actor: &str,
    rune: &Value,
    target: &Value,
    card: &str,
    extra: bool,
) -> Option<bool> {
    let mut state = 0;
    let mut tap = false;
    let mut color = None;
    let mut base = 0;
    let mut other = Vec::new();
    for e in ev.events {
        let p = &e["payload"];
        let owner = p["playerId"] == actor;
        match e["type"].as_str()? {
            "runeTapToggled" => {
                (owner
                    && state == 0
                    && !tap
                    && p["cardInstanceId"] == *rune
                    && p["tapped"] == true
                    && p["genericDelta"] == 1)
                    .then_some(())?;
                tap = true;
            }
            "runeFlipToggled" => {
                (owner
                    && state == 0
                    && p["cardInstanceId"] == *rune
                    && p["flipped"] == true
                    && p["coloredDelta"] == 1)
                    .then_some(())?;
                color = Some(p["color"].as_str()?);
                state = 1;
            }
            "runeReclaimed" => {
                (owner && state == 1 && p["cardInstanceIds"] == json!([rune])).then_some(())?;
                state = 2;
            }
            "costPaid" if p["purpose"] == "spellShield" => {
                (owner
                    && state == 2
                    && p["cardInstanceId"] == *target
                    && p["flipToLock"][color?] == 1
                    && p["autoTap"] == 0
                    && p["reclaimedRuneIds"].is_null())
                .then_some(())?;
                state = 3;
            }
            "costPaid" => {
                (owner && state < 4 && p["cardInstanceId"] == card && p["purpose"].is_null())
                    .then_some(())?;
                if let Some(ids) = p["reclaimedRuneIds"].as_array() {
                    if ids.contains(rune) {
                        return None;
                    }
                    other.extend(ids.iter().cloned());
                }
                base += 1;
            }
            "cardPlayed" if state == 3 && base == 1 + usize::from(extra) => state = 4,
            "resolutionItemConfirmed" if state == 4 => state = 5,
            "cardPlayed" | "resolutionItemConfirmed" => return None,
            _ => {}
        }
    }
    if !other.is_empty() {
        let batch = ev.event("flippedRunesRecycled")?;
        if batch["playerId"] != actor || batch["recycledCardIds"].as_array()? != &other {
            return None;
        }
    }
    (state == 5).then_some(tap)
}

// CR 403.1–4。接受移动技能却跳过敌军选择，空目标项仍被定案并实际开放响应。
// 只有同一实物、技能、席位、链项和新窗口俱全才属于 RB-THEIRS-012。
pub(super) fn empty_move(
    s: &RiftboundSession<'_, TapeRng>,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    c.kind() == "confirmOptional"
        && c.accepted == Some(true)
        && c.card
            .is_some_and(|id| prompts::card_is(s, id, "riftbound:irresistible-faefolk"))
        && prompts::Prompt::read(c, r, t).is_some_and(|p| missing_enemy(&p).is_some())
}

fn missing_enemy(p: &prompts::Prompt<'_>) -> Option<()> {
    let cmd = p.command;
    let actor = cmd["issuedBy"].as_str()?;
    let card = cmd["payload"]["cardInstanceId"].as_str()?;
    let data = &p.frame["data"];
    let answer = p.event("optionalConfirmed")?;
    let item = p
        .event("resolutionItemAdded")
        .or_else(|| p.event("resolutionChainOpened"))?;
    let locked = p.event("resolutionItemConfirmed")?;
    let frame = &p.event("pausedFramePushed")?["frame"];
    let u = &frame["pausedPipeline"];
    (cmd["payload"]["accepted"] == true
        && p.frame["kind"] == "prompt"
        && p.frame["promptKind"] == "optional"
        && p.frame["frameId"] == cmd["payload"]["frameId"].as_str()?
        && p.event("pausedFramePopped")?["frameId"] == p.frame["frameId"]
        && data["cardInstanceId"] == card
        && data["playerId"] == actor
        && data["abilityIndex"].is_u64()
        && answer["accepted"] == true
        && answer["cardInstanceId"] == card
        && answer["playerId"] == actor
        && item["sourcePlayer"] == actor
        && item["itemKind"] == "skill"
        && item["sourceAbilityRef"]["cardInstanceId"] == card
        && item["sourceAbilityRef"]["abilityIndex"] == data["abilityIndex"]
        && same(item, locked)
        && locked["targetIds"].as_array()?.is_empty()
        && frame["kind"] == "reactionWindow"
        && frame["passCount"] == 0
        && u["sourcePlayer"] == actor
        && u["sourceCardId"] == card
        && same(item, &u["resolutionScope"]["lifecycle"]["item"])
        && p.span.iter().all(|e| {
            e["commandId"] == cmd["commandId"]
                && !matches!(
                    e["type"].as_str(),
                    Some("targetsChosen" | "resolutionItemSettled" | "resolutionItemResolving")
                )
        }))
    .then_some(())
}

// CR 425、417.5。防守战场只揭示一张，法术入手，其余回收。原生已自动处理。
// 另有同一反应帧的第三次让过时，仅核销无新行动、只闭合原链的确认。
pub(super) fn conservatory(
    s: &RiftboundSession<'_, TapeRng>,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<usize> {
    use tcg_riftbound::duel::InformationEvent;
    let [prev, c, rest @ ..] = steps else {
        return None;
    };
    let shown = prev.revealed?;
    if prev.kind() != "passReactionFocus"
        || c.kind() != "chooseTargets"
        || c.i() != prev.i() + 1
        || c.targets != [Some(shown)]
        || !matches!(
            s.duel().turn().priority().window(),
            Window::ShowdownFocus(_) | Window::SpellPriority(_)
        )
        || !prompts::card_is(s, c.frame_card?, "riftbound:ravenbloom-conservatory")
    {
        return None;
    }
    let ev = Evidence::new(c, r, t)?;
    let before = Evidence::new(prev, r, t)?;
    let f = ev.target_frame()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let u = &f["resume"];
    let source = u["sourceCardId"].as_str()?;
    let resolved = before.event("resolutionItemResolving")?;
    let end = ev.event("resolutionItemSettled")?;
    let reveal = before.event("cardsRevealed")?;
    let set = &reveal["cardInstanceIds"];
    let placed = ev.event("cardsReclaimed")?;
    if !linked(&before)
        || !linked(&ev)
        || f["purpose"] != "effect"
        || f["displayVisibility"] != "reveal"
        || f["minSelections"] != 1
        || f["maxSelections"] != 1
        || f["displaySet"] != *set
        || f["candidateSet"] != *set
        || u["sourcePlayer"] != actor
        || u["sourceCard"]["id"] != source
        || set.as_array()?.len() != 1
        || ev.command["payload"]["targetIds"] != *set
        || reveal["playerId"] != actor
        || ev.event("pausedFramePopped")?["frameId"] != f["frameId"]
        || !before
            .events
            .iter()
            .any(|e| e["type"] == "pausedFramePushed" && e["payload"]["frame"] == *f)
        || placed["cardInstanceIds"] != *set
        || placed["fromZone"] != "mainDeck"
        || placed["playerId"] != actor
        || !same(resolved, &u["resolutionScope"]["lifecycle"]["item"])
        || !same(resolved, end)
        || end["sourceCardId"] != source
        || end["sourcePlayer"] != actor
        || end["outcome"] != "resolved"
        || ev.events.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some("cardsDrawn" | "cardMoved" | "costPaid" | "cardPlayed" | "unitMoved")
            )
        })
    {
        return None;
    }
    let seat = SeatId::new(c.seat)?;
    let duel = s.duel();
    let bottom = duel
        .world()
        .members(duel.zones().owned(seat, SeatZone::Deck)?)?
        .last()?;
    let def = duel.world().entity(*bottom)?.definition;
    let view = s.observe(seat)?;
    if bottom.0 != shown
        || !matches!(view.information_events().last()?,InformationEvent::InspectedDeckCardRevealed{player,card,..} if *player==seat && *card==def)
    {
        return None;
    }
    let Some(next) = rest
        .first()
        .filter(|x| x.kind() == "passReactionFocus" && x.i() == c.i() + 1)
    else {
        return Some(1);
    };
    let last = Evidence::new(next, r, t)?;
    let prior = before.event("reactionWindowFocusPassed")?;
    let pass = last.event("reactionWindowFocusPassed")?;
    let frame = prior["frameId"].as_str()?;
    if linked(&last)
        && prior["passCount"] == 2
        && pass["passCount"] == 3
        && pass["by"] == last.command["issuedBy"]
        && pass["frameId"] == frame
        && before.event("lifoSuspended")?["frameId"] == frame
        && last.event("pausedFramePopped")?["frameId"] == frame
        && last.event("resolutionChainClosed")?["chainId"] == end["chainId"]
        && last.events.iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some(
                    "reactionWindowFocusPassed"
                        | "pausedFramePopped"
                        | "resolutionChainClosed"
                        | "actionLoopObserved"
                )
            )
        })
    {
        Some(2)
    } else {
        Some(1)
    }
}

// CR 467.2.c–d、41995。重新建立当前原生分配，只接受眼前这一票即可结束且
// 双方各有唯一实际伤害的情形，先逐席核实完整分配，再检查真实结算后的状态。
pub(super) fn two_sided(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    answer: &SessionInput,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<()> {
    use tcg_riftbound::combat::{
        AssignmentAnswer, AssignmentChoice, AssignmentRules, CombatProgress,
    };
    if prev.kind() != "passSpellDuelFocus"
        || c.kind() != "assignDamage"
        || prev.i() + 1 != c.i()
        || o.actor == c.seat
        || c.damage.len() != 1
        || c.damage != c.assigned[usize::from(c.seat)]
        || prev.assigned[usize::from(o.actor)].len() != 1
    {
        return None;
    }
    let mut native = s
        .duel()
        .prepare_combat_assignment(AssignmentRules::default())
        .ok()?;
    let CombatProgress::Awaiting(req) = native.advance().ok()? else {
        return None;
    };
    let AssignmentChoice::Allocate(options) = &req.choice else {
        return None;
    };
    let SessionInput::Option(index) = answer else {
        return None;
    };
    let hit = *options.get(usize::from(*index))?;
    let seat = req.seat;
    let id = req.id;
    let candidate = o.options.get(usize::from(*index))?;
    if seat.index() != o.actor
        || candidate.kind != 0x346
        || candidate.subject != Some(hit.target.entity.0)
        || u32::from(candidate.aux) != hit.amount
    {
        return None;
    }
    native
        .submit(seat, id, AssignmentAnswer::Allocate(hit))
        .ok()?;
    if !matches!(native.advance().ok()?, CombatProgress::Resolved(_)) {
        return None;
    }
    for (seat, step) in [(o.actor, prev), (c.seat, c)] {
        let [(Some(target), amount)] = step.assigned[usize::from(seat)][..] else {
            return None;
        };
        let sum = native
            .assignments()
            .iter()
            .filter(|a| a.seat.index() == seat)
            .try_fold(0u32, |n, a| {
                (a.allocation.target.entity.0 == target)
                    .then(|| n.checked_add(a.allocation.amount))
                    .flatten()
            })?;
        if amount == 0 || sum != u32::from(amount) {
            return None;
        }
    }
    damage_receipt(&Evidence::new(prev, r, t)?, &Evidence::new(c, r, t)?)
}

fn damage_receipt(a: &Evidence<'_>, b: &Evidence<'_>) -> Option<()> {
    let pass = a.event("spellDuelFocusPassed")?;
    let auto = a.event("damageAssigned")?;
    let picked = b.event("damageAssigned")?;
    let [command] = b.command["payload"]["assignments"].as_array()?.as_slice() else {
        return None;
    };
    let damage = b.events.iter().filter(|e| e["type"] == "unitDamaged");
    if !linked(a)
        || !linked(b)
        || pass["passCount"] != 2
        || pass["by"] != a.command["issuedBy"].as_str()?
        || pass["nextFocusHolder"] != b.command["issuedBy"].as_str()?
        || auto["by"] == picked["by"]
        || !matches!(
            (auto["role"].as_str()?, picked["role"].as_str()?),
            ("attacker", "defender") | ("defender", "attacker")
        )
        || picked["by"] != b.command["issuedBy"]
        || auto["by"] != a.command["issuedBy"]
        || a.event("combatPhaseAdvanced")?["to"] != "damageAssignment"
        || damage.clone().count() != 2
        || !b.events.iter().any(|e| {
            e["type"] == "combatPhaseAdvanced"
                && e["payload"]["from"] == "damageAssignment"
                && e["payload"]["to"] == "damageResolution"
        })
        || b.event("combatDamageDealt").is_none()
        || b.events.iter().any(|e| e["type"] == "costPaid")
    {
        return None;
    }
    for x in [auto, picked] {
        let [hit] = x["assignments"].as_array()?.as_slice() else {
            return None;
        };
        let target = hit["targetCardId"].as_str()?;
        let amount = hit["amount"].as_u64()?;
        if amount == 0
            || x["totalDamage"] != amount
            || damage
                .clone()
                .filter(|e| {
                    let payload = &e["payload"];
                    payload["sourcePlayerId"] == x["by"]
                        && payload["cardInstanceId"] == target
                        && payload["damage"] == amount
                })
                .count()
                != 1
        {
            return None;
        }
    }
    let manual = &picked["assignments"][0];
    (manual["targetCardId"] == command["targetCardId"] && manual["amount"] == command["amount"])
        .then_some(())
}
