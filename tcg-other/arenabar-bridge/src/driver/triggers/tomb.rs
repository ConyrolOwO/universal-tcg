//! CR 383.3.d、403.1–4，条目 42144。没有合法英雄的圣化之墓在定案时自然移除。
//! 只折叠排序歧义，不代表玩家同意或拒绝。另一项仍按原命令作答。
use super::*;
use crate::CardMap;

pub(in crate::driver) fn unavailable(
    session: &RiftboundSession<'_, TapeRng>,
    cards: &CardMap,
    q: SessionRequest,
    offer: &Offer,
    cmd: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let pass_companion = cmd.pass() && offer.options.len() == 2;
    let source = if pass_companion {
        offer.options.iter().find_map(|x| {
            let id = x.subject?;
            (!prompts::card_is(session, id, "riftbound:hallowed-tomb")).then_some(id)
        })?
    } else {
        match cmd.kind() {
            "chooseTargets" => cmd.frame_card?,
            "confirmOptional" => cmd.card?,
            "confirmOrder" if matches!(cmd.order.as_slice(),[Some(a),Some(b)] if a==b) => {
                cmd.order[0]?
            }
            _ => return None,
        }
    };
    let ordered = cmd.kind() == "confirmOrder";
    let a = offer.options.iter().find(|x| x.subject != Some(source))?;
    let extra = a.subject?;
    if offer.schema != ChoiceSchema::Option
        || offer.options.len() != 2 + usize::from(ordered)
        || offer
            .options
            .iter()
            .any(|x| x.kind != 0x341 || x.flags == 0)
        || offer
            .options
            .iter()
            .filter(|x| x.subject != Some(source))
            .count()
            != 1
        || !offer
            .options
            .iter()
            .any(|x| x.subject == Some(source) && (pass_companion || x.flags == a.flags))
        || (!pass_companion && cmd.seat != offer.actor)
        || !prompts::card_is(session, extra, "riftbound:hallowed-tomb")
    {
        return None;
    }
    let duel = session.duel();
    let site = duel
        .zones()
        .fields
        .iter()
        .position(|z| u16::from(z.0) + 1 == a.flags)?;
    let fields = duel.world().members(duel.zones().battlefield_cards)?;
    if fields.get(site)?.0 != extra
        || !duel.turn().priority().chain().is_empty()
        || duel.pending_triggers().len() != offer.options.len()
    {
        return None;
    }
    let actor = r["initialSnapshot"]["playerOrder"]
        .get(offer.actor as usize)?
        .as_str()?;
    let ev = Evidence::new(cmd, r, t)?;
    let setup = &ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?["payload"]["snapshot"];
    let owner = r["initialSnapshot"]["playerOrder"].get(site)?.as_str()?;
    let field = &setup["players"][owner]["activeBattlefield"];
    let location = setup["battlefields"]
        .as_array()?
        .iter()
        .find(|v| v["card"]["id"] == field["id"])?["id"]
        .as_str()?;
    let hero = cards.resolve(&setup["players"][actor]["heroSlot"])?.0;
    // 英雄区不为空本身不足以跳过选择，必须核对废牌堆所有同名副本。
    let trash = duel.zones().owned(q.actor, SeatZone::Trash)?;
    if duel.world().members(trash)?.iter().any(|&id| {
        duel.world()
            .entity(id)
            .is_none_or(|st| st.definition == hero)
    }) {
        return None;
    }
    let choice = offer.pick(|c| c.subject == Some(extra))?;
    let mut probe = session.clone();
    probe.submit(q.actor, q.request, &choice).ok()?;
    let SessionProgress::Choice(next) = probe.advance().ok()? else {
        return None;
    };
    if ordered {
        // 两处据守各产生一项同源技能。移除不可定案项后，原排序命令必须
        // 完整对应剩余投票。此处不消费命令，下一轮仍由 Order 按实际顺序提交。
        ev.confirmed_order(2)?;
        if next.actor != q.actor || !matches!(next.phase, SessionPhase::TriggerOrder) {
            return None;
        }
        placement::holds(&probe, &Offer::new(&probe, next).ok()?, &ev, source, r)?;
        return Some(choice);
    }
    if pass_companion {
        let begin = ev
            .before
            .iter()
            .rposition(|e| e["type"] == "startPhaseBegin")?;
        let phase = &ev.before[begin..];
        let mut opens = phase.iter().filter(|e| {
            matches!(
                e["type"].as_str(),
                Some("resolutionChainOpened" | "resolutionItemAdded")
            )
        });
        let open = &opens.next()?["payload"];
        if opens.next().is_some()
            || phase[0]["payload"]["playerId"] != actor
            || phase.iter().any(|e| {
                matches!(
                    e["type"].as_str(),
                    Some("triggerOrderingOpened" | "startPhaseEnd")
                )
            })
            || !phase.iter().any(|e| {
                e["type"] == "scoreGranted"
                    && e["payload"]["playerId"] == actor
                    && e["payload"]["reason"] == "holdout"
                    && e["payload"]["battlefieldId"] == location
            })
            || open["itemKind"] != "skill"
            || open["sourcePlayer"] != actor
            || !phase.iter().any(|e| {
                e["type"] == "resolutionItemConfirmed"
                    && e["payload"]["chainId"] == open["chainId"]
                    && e["payload"]["itemId"] == open["itemId"]
            })
        {
            return None;
        }
        let after = probe.duel();
        return matches!(
            (after.pending_triggers(), after.turn().priority().chain()),
            ([], [item])
                if matches!(
                    &item.payload,
                    tcg_riftbound::duel::Item::Trigger { prepared, .. }
                        if prepared.capture.donor.entity.0 == source
                            && prepared.capture.chooser == q.actor
                )
        )
        .then_some(choice);
    }
    let frame = prompts::Prompt::read(cmd, r, t)?.frame;
    let raw = match cmd.kind() {
        "chooseTargets" => {
            ev.target_frame()?;
            (frame["resume"]["sourcePlayer"] == actor && frame["purpose"] == "effect")
                .then_some(())?;
            frame["resume"]["sourceCardId"].as_str()?
        }
        "confirmOptional" => {
            let receipt = ev.event("optionalConfirmed")?;
            let id = ev.command["payload"]["cardInstanceId"].as_str()?;
            (frame["promptKind"] == "optional"
                && frame["data"]["playerId"] == actor
                && frame["data"]["cardInstanceId"] == id
                && receipt["playerId"] == actor
                && receipt["cardInstanceId"] == id
                && receipt["accepted"] == cmd.accepted?)
                .then_some(())?;
            id
        }
        _ => return None,
    };
    let begin = ev
        .before
        .iter()
        .rposition(|e| e["type"] == "startPhaseBegin")?;
    let phase = &ev.before[begin..];
    let interrupt = &phase.iter().find(|e| {
        e["type"] == "pausedFramePushed"
            && e["payload"]["frame"]["frameId"] == frame["parentFrameId"]
    })?["payload"]["frame"];
    if ev.command["issuedBy"] != actor
        || interrupt["kind"] != "triggerInterrupt"
        || interrupt["operatingPlayer"] != actor
        || phase[0]["payload"]["playerId"] != actor
        || phase.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some("triggerOrderingOpened" | "startPhaseEnd")
            )
        })
        || !phase.iter().any(|e| {
            e["type"] == "scoreGranted"
                && e["payload"]["playerId"] == actor
                && e["payload"]["reason"] == "holdout"
                && e["payload"]["battlefieldId"] == location
        })
    {
        return None;
    }
    let items=interrupt["pausedParent"]["pipelineContext"]["__cursor:slot:startTurnHoldoutTriggers"]["extra"]["triggers"].as_array()?;
    only_hold(items, raw, actor, location)?;
    // 两条合法后继：伴随项正等待定案，或无需选择已独立进入响应窗口。
    let after = probe.duel();
    let alone = match (after.pending_triggers(), after.turn().priority().chain()) {
        ([cap], []) => {
            cap.chooser == q.actor
                && cap.donor.entity.0 == source
                && next.actor == q.actor
                && matches!(
                    next.phase,
                    SessionPhase::Priority(
                        PriorityPrompt::TriggerObjectFee { .. } | PriorityPrompt::TriggerFee { .. }
                    )
                )
        }
        ([], [item]) => {
            matches!(&item.payload,tcg_riftbound::duel::Item::Trigger{prepared,..} if prepared.capture.donor.entity.0==source && prepared.capture.chooser==q.actor)
        }
        _ => false,
    };
    alone.then_some(choice)
}

fn only_hold(items: &[Value], source: &str, actor: &str, location: &str) -> Option<()> {
    let [item] = items else { return None };
    let ctx = &item["triggerContext"];
    (item["sourceCardId"] == source
        && item["ownerId"] == actor
        && item["battlefieldId"] == location
        && ctx["matchedTriggerType"] == "self:onGarrison"
        && ctx["scoreReason"] == "holdout"
        && ctx["scoringPlayerId"] == actor
        && ctx["battlefieldId"] == location)
        .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_hold_must_bind_the_actual_scoring_field_and_chooser() {
        let item = json!({"sourceCardId":"x","ownerId":"a","battlefieldId":"s","triggerContext":{"matchedTriggerType":"self:onGarrison","scoreReason":"holdout","scoringPlayerId":"a","battlefieldId":"s"}});
        let one = std::slice::from_ref(&item);
        assert_eq!(only_hold(one, "x", "a", "s"), Some(()));
        assert_eq!(only_hold(one, "x", "a", "z"), None);
        assert_eq!(only_hold(one, "x", "b", "s"), None);
        assert_eq!(only_hold(one, "y", "a", "s"), None);
        assert_eq!(only_hold(&[item.clone(), item], "x", "a", "s"), None);
    }
}
