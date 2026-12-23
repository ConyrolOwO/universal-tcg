//! 私有查看替代与结算中的选项。只读当前席投影及同一指令的原始回执。
//! 0x344 既有实体集合也有模式、金额，不能把候选序号直接解释为布尔值。
use super::{
    prompts::{Prompt, card_is},
    *,
};
use tcg_riftbound::{
    duel::{InstructedUnitStep, SELECT_INSTRUCTED_UNIT_DESTINATION},
    setup::SeatZone,
};

const VM: u16 = 0x344;
const NIGHT: &str = "riftbound:nocturne-horrifying";

fn item(resume: &Value) -> &Value {
    &resume["resolutionScope"]["lifecycle"]["item"]
}

fn same(a: &Value, b: &Value) -> bool {
    a["chainId"].is_string()
        && a["itemId"].is_string()
        && a["chainId"] == b["chainId"]
        && a["itemId"] == b["itemId"]
}

fn yes_no(p: &Prompt<'_>) -> Option<bool> {
    let player = p.command["issuedBy"].as_str()?;
    let input = &p.command["payload"];
    let card = input["cardInstanceId"].as_str()?;
    let accepted = input["accepted"].as_bool()?;
    let data = &p.frame["data"];
    let ack = p.event("promptChoiceConfirmed")?;
    (p.command["type"] == "confirmPromptChoice"
        && p.frame["kind"] == "prompt"
        && p.frame["promptKind"] == "promptChoice"
        && data["choiceType"] == "yesNo"
        && data["playerId"] == player
        && data["cardInstanceId"] == card
        && data["sourcePlayerId"].is_string()
        && data["sourcePlayerId"] == data["resume"]["sourcePlayer"]
        && input["frameId"] == p.frame["frameId"].as_str()?
        && p.event("pausedFramePopped")
            .is_none_or(|v| v["frameId"] == input["frameId"])
        && p.span.iter().any(|e| {
            e["type"] == "pausedFramePopped" && e["payload"]["frameId"] == input["frameId"]
        })
        && input["effectIndex"].is_u64()
        && input["effectIndex"] == data["resume"]["effectIndex"]
        && ack["playerId"] == player
        && ack["cardInstanceId"] == card
        && ack["effectIndex"] == input["effectIndex"]
        && ack["accepted"] == accepted
        && p.span
            .iter()
            .all(|e| e["commandId"] == p.command["commandId"]))
    .then_some(accepted)
}

fn selected(p: &Prompt<'_>, actor: &str, card: &str) -> Option<()> {
    let f = p.frame;
    let a = p.event("targetsChosen")?;
    (p.command["type"] == "chooseTargets"
        && p.command["issuedBy"] == actor
        && f["kind"] == "targeting"
        && f["operatingPlayerId"] == actor
        && f["resume"]["sourcePlayer"] == actor
        && f["resume"]["sourceCardId"] == card
        && a["frameId"] == f["frameId"].as_str()?
        && a["by"] == actor
        && a["targetIds"].is_array()
        && a["targetIds"] == p.command["payload"]["targetIds"]
        && p.span
            .iter()
            .all(|e| e["commandId"] == p.command["commandId"]))
    .then_some(())
}

fn power(c: &Intent, p: &Prompt<'_>, actor: &str, card: &str, inline: bool) -> Option<u16> {
    let cost = p.event("costPaid")?;
    if cost["playerId"] != actor
        || cost["cardInstanceId"] != card
        || cost["autoTap"] != 0
        || cost["tapToLock"] != 0
        || c.tap != 0
    {
        return None;
    }
    let auto = cost["autoFlip"].as_object()?;
    let manual = cost["flipToLock"].as_object()?;
    if let [Some(gear)] = c.gains[..] {
        let [gid] = cost["autoGainCards"].as_array()?.as_slice() else {
            return None;
        };
        let gained = p.event("energyGained")?;
        let colored = gained["colored"].as_object()?;
        return (c.recycle.is_empty()
            && gid.is_string()
            && p.command["issuedBy"] == actor
            && (inline
                || c.kind() != "confirmPromptChoice"
                || (yes_no(p)? && p.command["payload"]["cardInstanceId"] == card))
            && gained["playerId"] == actor
            && gained["generic"] == 0
            && colored.len() == 1
            && colored.values().next()? == 1
            && manual == colored
            && auto.is_empty()
            && !p.span.iter().any(|e| {
                matches!(
                    e["type"].as_str(),
                    Some("runeReclaimed" | "flippedRunesRecycled")
                )
            }))
        .then_some(gear);
    }
    if !c.gains.is_empty() {
        return None;
    }
    match c.kind() {
        "confirmPromptChoice" | "chooseTargets" if inline || c.kind() == "confirmPromptChoice" => {
            let [Some(rune)] = c.recycle[..] else {
                return None;
            };
            let [id] = cost["reclaimedRuneIds"].as_array()?.as_slice() else {
                return None;
            };
            let recycled = p.event("flippedRunesRecycled")?;
            let price = &p.frame["data"]["cost"];
            (p.command["issuedBy"] == actor
                && (inline
                    || (yes_no(p)?
                        && p.command["payload"]["cardInstanceId"] == card
                        && price["returnEnergy"] == 1
                        && price["returnColor"] == "universal"
                        && price["energy"].as_u64().unwrap_or(0) == 0))
                && id.is_string()
                && manual.is_empty()
                && auto.len() == 1
                && auto.values().next()? == 1
                && recycled["playerId"] == actor
                && recycled["recycledCardIds"] == cost["reclaimedRuneIds"]
                && !p.span.iter().any(|e| e["type"] == "runeReclaimed"))
            .then_some(rune)
        }
        "chooseTargets" => {
            selected(p, actor, card)?;
            let [Some(rune)] = c.targets[..] else {
                return None;
            };
            let [id] = p.command["payload"]["targetIds"].as_array()?.as_slice() else {
                return None;
            };
            let flip = p.event("runeFlipToggled")?;
            let returned = p.event("runeReclaimed")?;
            (p.frame["purpose"] == "runeCost"
                && p.frame["candidateSet"].as_array()?.contains(id)
                && p.frame["minSelections"] == 1
                && p.frame["maxSelections"] == 1
                && flip["playerId"] == actor
                && flip["cardInstanceId"] == *id
                && flip["flipped"] == true
                && flip["coloredDelta"] == 1
                && manual.len() == 1
                && manual.get(flip["color"].as_str()?)? == 1
                && auto.is_empty()
                && c.recycle.is_empty()
                && returned["playerId"] == actor
                && returned["cardInstanceIds"] == p.command["payload"]["targetIds"]
                && !p.span.iter().any(|e| e["type"] == "flippedRunesRecycled"))
            .then_some(rune)
        }
        _ => None,
    }
}

fn pays(
    s: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    choice: &SessionInput,
    rune: u16,
) -> Option<()> {
    let duel = s.duel();
    let zone = duel.zones().owned(q.actor, SeatZone::RuneDeck)?;
    let runes_zone = duel.zones().owned(q.actor, SeatZone::Runes)?;
    let before = duel.world().members(zone)?;
    let target_id = tcg_core::EntityId(rune);
    let target_zone = duel.world().locate(target_id)?.zone;
    let mut probe = s.clone();
    probe.submit(q.actor, q.request, choice).ok()?;
    let after = probe.duel().world().members(zone)?;
    if target_zone == runes_zone {
        (after.starts_with(before) && after.len() == before.len() + 1 && after.last()?.0 == rune)
            .then_some(())
    } else {
        let before_state = duel.world().entity(target_id)?;
        let after_state = probe.duel().world().entity(target_id)?;
        let on_board = duel.zones().owned(q.actor, SeatZone::Base) == Some(target_zone)
            || duel
                .zones()
                .active_battlefields(duel.world())
                .any(|z| z == target_zone);
        (on_board
            && before_state.controller == q.actor
            && before_state.orientation == tcg_riftbound::setup::READY
            && after_state.orientation == tcg_riftbound::turn::EXHAUSTED
            && after == before)
            .then_some(())
    }
}

fn banish(p: &Prompt<'_>) -> Option<SessionInput> {
    let yes = yes_no(p)?;
    let actor = p.command["issuedBy"].as_str()?;
    let card = p.command["payload"]["cardInstanceId"].as_str()?;
    let resume = &p.frame["data"]["resume"];
    if resume["sourcePlayer"] != actor
        || p.span
            .iter()
            .any(|e| matches!(e["type"].as_str(), Some("costPaid" | "cardPlayed")))
    {
        return None;
    }
    if !yes {
        return (!p
            .span
            .iter()
            .any(|e| e["type"] == "cardExiled" || e["type"] == "replacementUsageRecorded"))
        .then_some(SessionInput::Set(vec![]));
    }
    let exiled = p.event("cardExiled")?;
    let op = &p.event("replacementUsageRecorded")?["operation"];
    let [affected] = op["affected"].as_array()?.as_slice() else {
        return None;
    };
    let effect = p.event("effectResolved")?;
    let next = &p.event("pausedFramePushed")?["frame"];
    (op["type"] == "revealCards"
        && affected["kind"] == "card"
        && affected["objectId"] == card
        && affected["ownerId"] == actor
        && affected["controllerId"] == actor
        && exiled["ownerId"] == actor
        && exiled["cardInstanceId"] == card
        && exiled["fromZone"] == "mainDeck"
        && same(item(resume), effect)
        && effect["sourceAbilityRef"]["cardInstanceId"] == card
        && effect["targetIds"] == json!([card])
        && next["resume"]["sourceCardId"] == card
        && next["operatingPlayerId"] == actor
        && same(item(resume), item(&next["resume"])))
    .then_some(SessionInput::Set(vec![0]))
}

// CR 370.1.c.1。替代发生在原查看内，地点在此时声明，付款和子项定案却可能晚于原效果。
struct Play {
    inline: bool,
    confirm_index: Option<usize>,
    index: usize,
    card: u16,
    zone: u16,
    rune: u16,
}

fn play(steps: &[Intent], from: usize, r: &Value, t: &Value) -> Option<Play> {
    let prev = steps.get(from.checked_sub(1)?)?;
    let c = steps.get(from)?;
    let id = prev.card?;
    let [Some(target)] = c.targets[..] else {
        return None;
    };
    if prev.kind() != "confirmPromptChoice"
        || prev.accepted != Some(true)
        || c.seat != prev.seat
        || target != id
        || c.frame_card != Some(id)
        || c.i() != prev.i() + 1
    {
        return None;
    }
    let original = Prompt::read(prev, r, t)?;
    let actor = original.command["issuedBy"].as_str()?;
    let card = original.command["payload"]["cardInstanceId"].as_str()?;
    let p = Prompt::read(c, r, t)?;
    selected(&p, actor, card)?;
    let movement = p.event("cardMoved")?;
    let child = p.event("resolutionItemAdded")?;
    let parent = item(&p.frame["resume"]);
    if original.event("pausedFramePushed")?["frame"]["frameId"] != p.frame["frameId"]
        || p.frame["purpose"] != "effect"
        || p.frame["candidateSet"] != json!([card])
        || p.command["payload"]["targetIds"] != json!([card])
        || movement["cardInstanceId"] != card
        || movement["playerId"] != actor
        || movement["fromZone"] != "exile"
        || movement["toZone"] != "resolveArea"
        || child["itemKind"] != "card"
        || child["sourcePlayer"] != actor
        || child["pendingPlayedCard"]["sourceCardId"] != card
        || child["sourceAbilityRef"]["cardInstanceId"] != card
        || child["parentItemId"] != parent["itemId"].as_str()?
        || child["chainId"] != parent["chainId"].as_str()?
    {
        return None;
    }
    for (offset, fee) in steps.iter().enumerate().skip(from + 1) {
        if fee.seat != c.seat || !matches!(fee.kind(), "chooseTargets" | "confirmPromptChoice") {
            return None;
        }
        let payment = Prompt::read(fee, r, t)?;
        let resume = if fee.kind() == "chooseTargets" {
            &payment.frame["resume"]
        } else {
            &payment.frame["data"]["resume"]
        };
        // 旧归档可在父项最后的选择里直接激活、支付并定案子项。
        let inline = !same(child, item(resume));
        if inline
            && !(same(parent, item(resume))
                && payment
                    .span
                    .iter()
                    .any(|e| e["type"] == "cardPlayed" && e["payload"]["cardInstanceId"] == card)
                && payment
                    .span
                    .iter()
                    .any(|e| e["type"] == "resolutionItemActivated" && same(child, &e["payload"])))
        {
            continue;
        }
        let (confirm_index, bill_intent, bill_prompt) = if !inline
            && fee.kind() == "confirmPromptChoice"
            && fee.accepted == Some(true)
            && !payment.span.iter().any(|e| e["type"] == "cardPlayed")
        {
            yes_no(&payment)?.then_some(())?;
            let next_fee = steps.get(offset + 1)?;
            if next_fee.kind() != "chooseTargets"
                || next_fee.seat != c.seat
                || next_fee.source.command_index != fee.i() + 1
            {
                return None;
            }
            let next_payment = Prompt::read(next_fee, r, t)?;
            if payment.event("pausedFramePushed")?["frame"]["frameId"]
                != next_payment.frame["frameId"]
                || !same(child, item(&next_payment.frame["resume"]))
                || next_payment.frame["resume"]["sourceCardId"] != card
            {
                return None;
            }
            (Some(fee.source.command_index), next_fee, next_payment)
        } else {
            (None, fee, payment)
        };
        let played = bill_prompt.event("cardPlayed")?;
        let price = &played["paidCost"];
        if (!inline && resume["sourceCardId"] != card)
            || played["playerId"] != actor
            || played["cardOwnerId"] != actor
            || played["cardInstanceId"] != card
            || played["fromZone"] != "exile"
            || played["physicalFromZone"] != "resolveArea"
            || played["targetLocation"] != p.command["payload"]["targetLocation"]
            || price["energy"] != 0
            || price["returnEnergy"] != 1
            || price["total"] != 1
            || !bill_prompt.span.iter().any(|e| {
                e["type"] == "resolutionItemConfirmed"
                    && same(child, &e["payload"])
                    && e["payload"]["targetIds"] == json!([card])
            })
        {
            return None;
        }
        return Some(Play {
            inline,
            confirm_index,
            index: bill_intent.source.command_index,
            card: id,
            zone: c.dest?,
            rune: power(bill_intent, &bill_prompt, actor, card, inline)?,
        });
    }
    None
}

#[derive(Default)]
pub(super) struct Pending(std::collections::VecDeque<Play>);
impl Pending {
    pub(super) fn destination(
        &mut self,
        s: &RiftboundSession<'_, TapeRng>,
        q: SessionRequest,
        o: &Offer,
        from: usize,
    ) -> Option<SessionInput> {
        let play = self.0.front()?;
        if play.index != from
            || !matches!(
                q.phase,
                SessionPhase::Priority(PriorityPrompt::InstructedUnit {
                    step: InstructedUnitStep::Destination,
                    ..
                })
            )
        {
            return None;
        }
        let choice = o.pick(|a| {
            a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION
                && a.subject == Some(play.card)
                && a.aux == play.zone
                && a.target == Some(play.rune)
                && a.flags == 0
        })?;
        pays(s, q, &choice, play.rune)?;
        self.0.pop_front();
        Some(choice)
    }

    pub(super) fn complete(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn skip_confirm(&self, cmd: &Intent) -> bool {
        self.0
            .front()
            .is_some_and(|plan| plan.confirm_index == Some(cmd.source.command_index))
    }

    pub(super) fn due(&self, prev: &Intent, cmd: Option<&Intent>) -> Option<(usize, bool)> {
        let plan = self.0.front()?;
        let index = if plan.inline {
            prev.source.command_index
        } else {
            cmd?.source.command_index
        };
        (plan.index <= index).then_some((index, plan.inline))
    }

    pub(super) fn choose(
        &mut self,
        s: &RiftboundSession<'_, TapeRng>,
        q: SessionRequest,
        o: &Offer,
        steps: &[Intent],
        logs: (&Value, &Value),
    ) -> Option<SessionInput> {
        let (r, t) = logs;
        let [prev, c, ..] = steps else { return None };
        if o.actor != c.seat {
            return None;
        }
        if let [a] = o.options.as_slice()
            && a.kind == VM
            && a.flags == 1
            && a.subject == c.card
            && o.schema == (ChoiceSchema::Set { min: 0, max: 1 })
            && card_is(s, c.card?, NIGHT)
        {
            return banish(&Prompt::read(c, r, t)?);
        }
        if let [a] = o.options.as_slice()
            && a.kind == VM
            && a.flags == 2
            && a.subject == prev.card
            && o.schema == (ChoiceSchema::Set { min: 0, max: 1 })
            && card_is(s, prev.card?, NIGHT)
        {
            if c.targets.is_empty() && c.dest.is_none() {
                let original = Prompt::read(prev, r, t)?;
                let p = Prompt::read(c, r, t)?;
                let who = original.command["issuedBy"].as_str()?;
                let card = original.command["payload"]["cardInstanceId"].as_str()?;
                selected(&p, who, card)?;
                return (original.event("pausedFramePushed")?["frame"]["frameId"]
                    == p.frame["frameId"]
                    && p.frame["candidateSet"] == json!([card])
                    && p.frame["minSelections"] == 0
                    && p.frame["maxSelections"] == 1
                    && p.command["payload"]["targetIds"] == json!([])
                    && !p.span.iter().any(|e| {
                        matches!(
                            e["type"].as_str(),
                            Some("costPaid" | "cardPlayed" | "resolutionItemAdded" | "cardMoved")
                        )
                    }))
                .then_some(SessionInput::Set(vec![]));
            }
            let next = play(steps, 1, r, t)?;
            self.0.push_back(next);
            return Some(SessionInput::Set(vec![0]));
        }
        modes(s, q, o, prev, c, r, t)
    }
}

// 选项 ID 是当前规则包的字符串引用，跨包不能复用数值。
fn named(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    options: [&str; 2],
    first: bool,
) -> Option<SessionInput> {
    let index = |name: &str| {
        o.pick(|a| {
            s.duel()
                .pack()
                .strings
                .get(usize::from(a.aux))
                .is_some_and(|x| x.as_str() == name)
        })
    };
    let left = index(options[0])?;
    let right = index(options[1])?;
    Some(if first { left } else { right })
}

fn modes(
    s: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    o: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if o.schema != ChoiceSchema::Option
        || o.options.len() != 2
        || !o
            .options
            .iter()
            .all(|a| a.kind == VM && a.subject.is_none() && a.target.is_none() && a.flags == 0)
    {
        return None;
    }
    let context = s.public_prompt_context(q.actor)?;
    let id = s
        .duel()
        .visible_choice_entity(q.actor, context.source_handle?)?
        .entity
        .0;
    let p = Prompt::read(c, r, t)?;
    let actor = p.command["issuedBy"].as_str()?;
    if card_is(s, id, "riftbound:rebuttal")
        && c.kind() == "chooseTargets"
        && prev.card == Some(id)
        && prev.accepted == Some(true)
    {
        let earlier = Prompt::read(prev, r, t)?;
        let stolen = earlier.event("spellStolen")?;
        let spell = stolen["cardInstanceId"].as_str()?;
        let frame = &p.frame["resume"];
        let target = &frame["pipelineContext"]["counterTarget"];
        selected(&p, actor, spell)?;
        let effect = p.event("effectResolved")?;
        if prev.seat != c.seat
            || prev.i() + 1 != c.i()
            || stolen["toPlayerId"] != actor
            || target["extra"]["resolutionItemId"] != stolen["targetItemId"].as_str()?
            || target["targetIds"] != json!([spell])
            || effect["targetIds"] != p.command["payload"]["targetIds"]
            || !same(item(frame), effect)
            || !same(item(frame), item(&earlier.frame["data"]["resume"]))
            || !effect["sourceAbilityRef"]["abilityId"]
                .as_str()?
                .contains(":spellTargetRechoice:")
            || !o.options.iter().any(|a| a.aux == 0)
        {
            return None;
        }
        return o.pick(|a| a.aux == 1);
    }
    if c.card != Some(id) {
        return None;
    }
    let yes = yes_no(&p)?;
    let data = &p.frame["data"];
    let resume = &data["resume"];
    let card = data["cardInstanceId"].as_str()?;
    if resume["sourceCardId"] != card || !item(resume)["itemId"].is_string() {
        return None;
    }
    if card_is(s, id, "riftbound:rebuttal") {
        let target = &resume["pipelineContext"]["counterTarget"];
        let [spell] = target["targetIds"].as_array()?.as_slice() else {
            return None;
        };
        let lower = target["extra"]["resolutionItemId"].as_str()?;
        let effect = p.event("effectResolved")?;
        if resume["sourcePlayer"] != actor
            || !same(item(resume), effect)
            || effect["targetIds"] != target["targetIds"]
            || effect["sourceAbilityRef"]["cardInstanceId"] != card
            || target["success"] != true
            || target["extra"]["resolutionItemKind"] != "spell"
            || lower == item(resume)["itemId"]
            || !o.options.iter().all(|a| a.aux < 2)
        {
            return None;
        }
        let choice = o.pick(|a| a.aux == u16::from(yes))?;
        if yes {
            let steal = p.event("spellStolen")?;
            if steal["cardInstanceId"] != *spell
                || steal["stolenBy"] != card
                || steal["targetItemId"] != lower
                || steal["fromPlayerId"] != target["extra"]["resolutionSourcePlayer"]
                || steal["toPlayerId"] != actor
            {
                return None;
            }
            pays(s, q, &choice, power(c, &p, actor, card, false)?)?;
        } else {
            let counter = p.event("reactionWindowEntryCountered")?;
            if counter["targetCardId"] != *spell
                || counter["targetItemId"] != lower
                || counter["counteredBy"] != card
                || p.span
                    .iter()
                    .any(|e| matches!(e["type"].as_str(), Some("costPaid" | "spellStolen")))
                || !p.span.iter().any(|e| {
                    e["type"] == "resolutionItemSettled"
                        && e["payload"]["outcome"] == "countered"
                        && e["payload"]["chainId"] == effect["chainId"]
                        && e["payload"]["itemId"] == lower
                        && e["payload"]["sourceCardId"] == *spell
                })
            {
                return None;
            }
        }
        return Some(choice);
    }
    if p.span.iter().any(|e| e["type"] == "costPaid") {
        return None;
    }
    if card_is(s, id, "riftbound:card-sharp") {
        let own = resume["sourcePlayer"] == actor;
        if resume["effectIndex"] != if own { 1 } else { 2 } {
            return None;
        }
        let gold: Vec<_> = p
            .span
            .iter()
            .filter(|e| e["type"] == "indicatorSpawned")
            .map(|e| &e["payload"])
            .collect();
        if gold.len() != if yes { if own { 1 } else { 2 } } else { 0 }
            || gold.iter().any(|g| {
                g["templateId"] != "SFD·T03"
                    || g["dormant"] != true
                    || g["toZone"] != "equipmentArea"
            })
            || yes
                && (!gold.iter().any(|g| g["ownerId"] == actor)
                    || !gold.iter().any(|g| g["ownerId"] == resume["sourcePlayer"]))
        {
            return None;
        }
        if own {
            let follow = &p.event("pausedFramePushed")?["frame"]["data"];
            if follow["cardInstanceId"] != card
                || follow["playerId"] == actor
                || !same(item(resume), item(&follow["resume"]))
            {
                return None;
            }
        } else if !same(item(resume), p.event("resolutionItemSettled")?) {
            return None;
        }
        return named(s, o, ["play-gold", "decline"], yes);
    }
    if !p.span.iter().any(|e| {
        e["type"] == "effectResolved"
            && same(&e["payload"], item(resume))
            && e["payload"]["sourceAbilityRef"]["cardInstanceId"] == card
    }) {
        return None;
    }
    if card_is(s, id, "riftbound:shakedown") {
        if yes {
            let draw = p.event("cardsDrawn")?;
            if draw["playerId"] != resume["sourcePlayer"] || draw["count"] != 2 {
                return None;
            }
        } else {
            let hit = p.event("unitDamaged")?;
            if hit["sourcePlayerId"] != resume["sourcePlayer"]
                || hit["damage"] != 6
                || p.event("effectResolved")?["targetIds"] != json!([hit["cardInstanceId"]])
            {
                return None;
            }
        }
        return named(s, o, ["draw", "damage"], yes);
    }
    if resume["sourcePlayer"] != actor {
        return None;
    }
    if card_is(s, id, "riftbound:altar-of-memories") {
        let moved = p.event("cardsReclaimed")?;
        if moved["playerId"] != actor
            || moved["fromZone"] != "hand"
            || moved["position"] != if yes { 0 } else { -1 }
            || moved["cardInstanceIds"] != p.event("effectResolved")?["targetIds"]
            || prev.kind() != "chooseTargets"
            || prev.seat != c.seat
            || prev.frame_card != Some(id)
            || t["commands"][prev.i()]["payload"]["targetIds"] != moved["cardInstanceIds"]
        {
            return None;
        }
        return named(s, o, ["top", "bottom"], yes);
    }
    if card_is(s, id, "riftbound:qiyana-victorious") {
        let gain = p.event(if yes { "cardsDrawn" } else { "runesSummoned" })?;
        if gain["playerId"] != actor || gain["count"] != 1 || !yes && gain["dormant"] != true {
            return None;
        }
        return named(s, o, ["draw", "channel"], yes);
    }
    None
}

// 已由意图层折入部署的拒付不能占用下一条命令，尤其不能把 endTurn 当作拒付。
pub(super) fn declined(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    prev: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if prev.kind() != "playCard"
        || prev.seat != o.actor
        || prev.i() != prev.source.command_index + 1
        || !matches!(
            o.phase,
            SessionPhase::Priority(
                PriorityPrompt::DeploymentPayment { .. } | PriorityPrompt::DeploymentObject { .. }
            )
        )
    {
        return None;
    }
    let id = prev.card?;
    let actor = SeatId::new(o.actor)?;
    let source = s.public_prompt_context(actor)?.source_handle?;
    if s.duel().visible_choice_entity(actor, source)?.entity.0 != id {
        return None;
    }
    let play = &t["commands"][prev.source.command_index];
    let confirm = &t["commands"][prev.i()];
    let who = play["issuedBy"].as_str()?;
    let card = play["payload"]["cardInstanceId"].as_str()?;
    let frame = confirm["payload"]["frameId"].as_str()?;
    let [start, end] = prev.source.source_event_seq_range;
    let events = r["events"].as_array()?.get(start..=end)?;
    let key = confirm["commandId"].as_str()?;
    let get = |kind: &str| {
        let mut iter = events
            .iter()
            .filter(|v| v["type"] == kind && v["commandId"] == key);
        let e = iter.next()?;
        iter.next().is_none().then_some(&e["payload"])
    };
    let ack = get("extraCostConfirmed")?;
    let played = get("cardPlayed")?;
    let f = events.iter().find(|e| {
        e["type"] == "pausedFramePushed"
            && e["commandId"] == play["commandId"]
            && e["payload"]["frame"]["frameId"] == frame
    })?;
    let f = &f["payload"]["frame"];
    if f["promptKind"] != "extraCost"
        || f["data"]["playerId"] != who
        || f["data"]["cardInstanceId"] != card
        || f["data"]["options"].as_array()?.is_empty()
        || confirm["type"] != "confirmExtraCost"
        || confirm["issuedBy"] != who
        || confirm["payload"]["cardInstanceId"] != card
        || confirm["payload"]["acceptedKeys"] != json!([])
        || ack["acceptedKeys"] != json!([])
        || ack["playerId"] != who
        || ack["cardInstanceId"] != card
        || played["playerId"] != who
        || played["cardInstanceId"] != card
        || played["paidExtraCosts"] != json!([])
        || get("costPaid")?["cardInstanceId"] != card
        || get("costPaid")?["playerId"] != who
    {
        return None;
    }
    o.pick(|v| match v.kind {
        0x34a => v.subject == Some(id),
        0x238 => v.subject.is_none() && v.target.is_none(),
        _ => false,
    })
}

// CR 303.2.a、355.8、412.1。各自选择且分别负责击杀。只在实际两次击杀
// 都以反回合序发生时标记，不能仅凭弹窗顺序推断事件执行次序。
pub(super) fn reversed_kills(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<()> {
    let [first, second, ..] = steps else {
        return None;
    };
    if !matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::ControlledUnit { .. })
    ) || first.kind() != "chooseTargets"
        || second.kind() != "chooseTargets"
        || first.seat == o.actor
        || second.seat != o.actor
        || o.actor != s.duel().turn().active().index()
        || first.i() + 1 != second.i()
        || first.frame_card != second.frame_card
        || !card_is(s, first.frame_card?, "riftbound:safety-inspector")
    {
        return None;
    }
    let a = Prompt::read(first, r, t)?;
    let b = Prompt::read(second, r, t)?;
    if a.event("pausedFramePushed")?["frame"]["frameId"] != b.frame["frameId"]
        || a.span.iter().any(|e| e["type"] == "cardDestroyed")
        || !same(item(&a.frame["resume"]), item(&b.frame["resume"]))
        || !same(item(&a.frame["resume"]), b.event("resolutionItemSettled")?)
        || a.frame["resume"]["sourcePlayer"] != b.command["issuedBy"]
        || a.frame["resume"]["sourceCardId"] != b.frame["resume"]["sourceCardId"].as_str()?
        || !o
            .options
            .iter()
            .any(|x| x.subject.is_some() && second.targets.as_slice() == [x.subject])
    {
        return None;
    }
    let mut deaths = b.span.iter().filter(|e| e["type"] == "cardDestroyed");
    for p in [&a, &b] {
        let death = &deaths.next()?["payload"];
        let actor = p.command["issuedBy"].as_str()?;
        let [target] = p.command["payload"]["targetIds"].as_array()?.as_slice() else {
            return None;
        };
        let pick = p.event("targetsChosen")?;
        if p.frame["purpose"] != "effect"
            || p.frame["operatingPlayerId"] != actor
            || !p.frame["candidateSet"].as_array()?.contains(target)
            || p.frame["minSelections"] != 1
            || p.frame["maxSelections"] != 1
            || pick["by"] != actor
            || pick["frameId"] != p.frame["frameId"]
            || pick["targetIds"] != p.command["payload"]["targetIds"]
            || p.span
                .iter()
                .any(|e| e["commandId"] != p.command["commandId"])
            || death["controllerIdAtDestroy"] != actor
            || death["cardInstanceId"] != *target
        {
            return None;
        }
    }
    deaths.next().is_none().then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boolean_requires_one_matching_confirmation_and_the_original_frame() {
        let command = json!({"type":"confirmPromptChoice","issuedBy":"a","commandId":"c","payload":{"frameId":"f","cardInstanceId":"v","effectIndex":1,"accepted":false}});
        let mut frame = json!({"frameId":"f","kind":"prompt","promptKind":"promptChoice","data":{"cardInstanceId":"v","playerId":"a","sourcePlayerId":"b","choiceType":"yesNo","resume":{"sourcePlayer":"b","effectIndex":1}}});
        let mut span = vec![
            json!({"type":"promptChoiceConfirmed","commandId":"c","payload":{"cardInstanceId":"v","playerId":"a","effectIndex":1,"accepted":false}}),
            json!({"type":"pausedFramePopped","commandId":"c","payload":{"frameId":"f"}}),
        ];
        let read = |frame: &Value, span: &[Value]| {
            yes_no(&Prompt {
                command: &command,
                frame,
                span,
            })
        };
        assert_eq!(read(&frame, &span), Some(false));
        frame["data"]["cardInstanceId"] = json!("other");
        assert_eq!(read(&frame, &span), None);
        frame["data"]["cardInstanceId"] = json!("v");
        span[0]["payload"]["accepted"] = json!(true);
        assert_eq!(read(&frame, &span), None);
        span[0]["payload"]["accepted"] = json!(false);
        span.push(span[0].clone());
        assert_eq!(read(&frame, &span), None);
    }

    #[test]
    fn an_auto_flip_needs_the_same_paid_and_recycled_instance() {
        let mut c = Intent {
            recycle: vec![Some(37)],
            ..Default::default()
        };
        c.source.command_type = "chooseTargets".into();
        let command = json!({"commandId":"c","issuedBy":"a"});
        let mut span = [
            json!({"type":"costPaid","commandId":"c","payload":{"cardInstanceId":"unit","playerId":"a","autoTap":0,"tapToLock":0,"autoFlip":{"blue":1},"flipToLock":{},"reclaimedRuneIds":["r"]}}),
            json!({"type":"flippedRunesRecycled","commandId":"c","payload":{"playerId":"a","recycledCardIds":["r"]}}),
        ];
        let read = |span: &[Value]| {
            power(
                &c,
                &Prompt {
                    command: &command,
                    frame: &Value::Null,
                    span,
                },
                "a",
                "unit",
                true,
            )
        };
        assert_eq!(read(&span), Some(37));
        span[1]["payload"]["recycledCardIds"] = json!(["s"]);
        assert_eq!(read(&span), None);
        span[1]["payload"]["recycledCardIds"] = json!(["r"]);
        span[0]["payload"]["autoFlip"]["blue"] = json!(2);
        assert_eq!(read(&span), None);
        assert_eq!(read(&span[..1]), None);
    }

    #[test]
    fn linked_payments_cannot_skip_a_pending_child() {
        let mut pending = Pending::default();
        pending.0.push_back(Play {
            confirm_index: None,
            index: 8,
            card: 1,
            rune: 2,
            zone: 3,
            inline: false,
        });
        let prev = Intent::default();
        let mut cmd = Intent::default();
        cmd.source.command_index = 7;
        assert_eq!(pending.due(&prev, Some(&cmd)), None);
        cmd.source.command_index = 8;
        assert_eq!(pending.due(&prev, Some(&cmd)), Some((8, false)));
        cmd.source.command_index = 9;
        assert_eq!(pending.due(&prev, Some(&cmd)), Some((9, false)));
        assert!(!pending.complete());
    }
}
