//! 同批触发的身份补充。目标和费用仍须在实际投票时逐项确认。
use super::*;

fn opening<'a>(evidence: &Evidence<'a>) -> Option<&'a [Value]> {
    evidence
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "triggerOrderingOpened")?["payload"]["triggers"]
        .as_array()
        .map(Vec::as_slice)
}

// CR 383.2.c.3。只接纳已由双方上次已知信息证实的自身死亡触发。
// 复原后的实体仅用于匹配排序，不改变原始候选、可见性或回放摘要。
pub(super) fn departed(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    evidence: &Evidence<'_>,
) -> Option<Offer> {
    let actor = evidence.command["issuedBy"].as_str()?;
    if !opening(evidence)?.iter().all(|t| self_death(t, actor)) {
        return None;
    }
    let duel = session.duel();
    let mut indices = duel.trigger_placement_options();
    let options = offer
        .options
        .iter()
        .map(|o| {
            let capture = duel.pending_triggers().get(indices.next()?)?;
            let known = capture.last_known.as_ref()?;
            let donor = capture.donor.entity.0;
            (capture.chooser.index() == offer.actor
                && known.entity == capture.donor
                && known.card_definition() == capture.donor_definition
                && o.subject.is_none_or(|x| x == donor)
                && o.aux == capture.event.0)
                .then_some(Candidate {
                    subject: Some(donor),
                    ..*o
                })
        })
        .collect::<Option<_>>()?;
    indices
        .next()
        .is_none()
        .then_some(Offer { options, ..*offer })
}

// CR 383.2.c.3、383.3.d。原生额外亡语只允许序号不同；两份源触发还必须
// 同一实体、同一技能、同一死亡上下文，且各有独立的反应窗口登记。
pub(super) fn repeated(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    ev: &Evidence<'_>,
    source: u16,
) -> Option<SessionInput> {
    let group = opening(ev)?;
    let [x, y] = group else { return None };
    let actor = ev.command["issuedBy"].as_str()?;
    let d = session.duel();
    let mut indices = d.trigger_placement_options();
    let a = d.pending_triggers().get(indices.next()?)?;
    let b = d.pending_triggers().get(indices.next()?)?;
    if indices.next().is_some()
        || offer.options.len() != 2
        || a.chooser.index() != offer.actor
        || b.chooser != a.chooser
        || a.donor != b.donor
        || a.donor.entity.0 != source
        || x["sourceCardId"] != y["sourceCardId"]
        || x["triggerContext"] != y["triggerContext"]
        || x["ownerId"] != actor
        || y["ownerId"] != actor
        || a.event != b.event
        || !offer
            .options
            .iter()
            .all(|o| o.kind == 0x341 && o.aux == a.event.0)
    {
        return None;
    }
    if self_death(x, actor) && self_death(y, actor) {
        let mut normalized = b.clone();
        normalized.ordinal = a.ordinal;
        if *a != normalized
            || a.total != 2
            || a.optional
            || a.payment_required
            || a.last_known.as_ref()?.entity != a.donor
        {
            return None;
        }
        let ordinal = duplicate_ordinal(ev, group)?;
        return [a, b]
            .iter()
            .position(|o| o.ordinal == ordinal)
            .map(|n| SessionInput::Option(n as u16));
    }
    // 同一阿克尚的武器大师为可选，本体借装备为已支付额外费用后必选。
    if !prompts::card_is(session, source, "riftbound:akshan-mischievous")
        || a.slot == b.slot
        || a.optional == b.optional
        || x["triggerContext"]["matchedTriggerType"] != "self:onEnterField"
        || x["triggerContext"]["lastKnownCard"]["id"] != x["sourceCardId"]
    {
        return None;
    }
    let id = ev.command["payload"]["orderedIds"].as_array()?.last()?;
    let want = first_skill_optional(group, id)?;
    Some(SessionInput::Option(u16::from(a.optional != want)))
}

fn first_skill_optional(group: &[Value], id: &Value) -> Option<bool> {
    let [x, y] = group else { return None };
    let last = group.iter().find(|o| o["id"] == *id)?;
    let card = &x["triggerContext"]["lastKnownCard"];
    let optional = |t: &Value| -> Option<bool> {
        let ab = card["abilities"].get(t["abilityIndex"].as_u64()? as usize)?;
        if ab["keywordType"] == "forged" && ab["isKeyword"] == true && ab["optional"] == true {
            return Some(true);
        }
        (!ab["requiredExtraCost"].is_null() && ab["optional"] != true).then_some(false)
    };
    let want = optional(last)?;
    (optional(x)? != optional(y)?).then_some(want)
}

fn duplicate_ordinal(ev: &Evidence<'_>, group: &[Value]) -> Option<u16> {
    let [x, y] = group else { return None };
    let ids = ev.command["payload"]["orderedIds"].as_array()?;
    let mut entries = ev
        .events
        .iter()
        .filter(|e| e["type"] == "reactionWindowEntryAdded");
    if x["abilityIndex"] != y["abilityIndex"] || !x["abilityIndex"].is_u64() || ids.len() != 2 {
        return None;
    }
    for id in ids.iter().rev() {
        let p = &entries.next()?["payload"];
        if p["orderingItemId"] != *id
            || p["sourceCardId"] != x["sourceCardId"]
            || p["sourcePlayer"] != ev.command["issuedBy"]
            || p["abilityIndex"] != x["abilityIndex"]
        {
            return None;
        }
    }
    if entries.next().is_some() {
        return None;
    }
    group
        .iter()
        .position(|q| q["id"] == ids[1])
        .map(|i| i as u16 + 1)
}

fn self_death(trigger: &Value, actor: &str) -> bool {
    let source = &trigger["sourceCardId"];
    let context = &trigger["triggerContext"];
    source.is_string()
        && trigger["ownerId"] == actor
        && context["matchedTriggerType"] == "self:onDeath"
        && context["sourceCardId"] == *source
        && context["lastKnownCard"]["id"] == *source
        && context["lastKnownCardOwnerId"] == actor
}

// 两个战场同时据守，单个技能分别触发一次，须按实体与战场联合匹配。
pub(super) fn holds(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    evidence: &Evidence<'_>,
    source: u16,
    r: &Value,
) -> Option<SessionInput> {
    let actor = evidence.command["issuedBy"].as_str()?;
    let setup = &evidence
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?["payload"]["snapshot"];
    let players = r["initialSnapshot"]["playerOrder"].as_array()?;
    let flags = session
        .duel()
        .zones()
        .fields
        .map(|site| u16::from(site.0) + 1);
    let [left, right] = evidence.command["payload"]["orderedIds"]
        .as_array()?
        .as_slice()
    else {
        return None;
    };
    let ordered = opening(evidence)?;
    let flag = |id: &Value| {
        let item = ordered.iter().find(|t| t["id"] == *id)?;
        let ctx = &item["triggerContext"];
        let site = ctx["battlefieldId"].as_str()?;
        (ctx["matchedTriggerType"] == "self:onGarrison"
            && ctx["scoringPlayerId"] == actor
            && ctx["scoreReason"] == "holdout"
            && item["ownerId"] == actor
            && item["battlefieldId"] == site
            && item["sourceCardId"] == ordered[0]["sourceCardId"]
            && item["abilityIndex"].is_u64()
            && item["abilityIndex"] == ordered[0]["abilityIndex"]
            && evidence
                .before
                .iter()
                .rev()
                .take_while(|e| e["type"] != "startPhaseBegin")
                .any(|e| {
                    e["type"] == "scoreGranted"
                        && e["payload"]["reason"] == "holdout"
                        && e["payload"]["battlefieldId"] == site
                        && e["payload"]["playerId"] == actor
                }))
        .then_some(())?;
        let field = setup["battlefields"]
            .as_array()?
            .iter()
            .find(|f| f["id"] == site)?;
        let key = field["card"]["id"].as_str()?;
        let index = players.iter().position(|p| {
            p.as_str()
                .is_some_and(|p| setup["players"][p]["activeBattlefield"]["id"] == key)
        })?;
        flags.get(index).copied()
    };
    pick_hold(offer, source, [flag(left)?, flag(right)?])
}

fn pick_hold(offer: &Offer, source: u16, [first, last]: [u16; 2]) -> Option<SessionInput> {
    let [a, b] = offer.options.as_slice() else {
        return None;
    };
    if first == last
        || a.aux != b.aux
        || a.flags == b.flags
        || offer.schema != ChoiceSchema::Option
        || !offer.options.iter().all(|o| {
            o.kind == 0x341 && o.subject == Some(source) && [first, last].contains(&o.flags)
        })
    {
        return None;
    }
    offer.pick(|o| o.flags == last)
}

// CR 403.4。源只有一个已确认的单位目标，原生多出的可选入场触发必须确实
// 无合法目标且由会话自行移除。若仍可选取或需要拒绝，一律不能推定其排序。
pub(in crate::driver) fn unavailable(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    prev: &Intent,
    cmd: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let extra = prev.card?;
    let source = cmd.frame_card?;
    let [Some(target)] = cmd.targets.as_slice() else {
        return None;
    };
    let duel = session.duel();
    let base = duel.zones().owned(q.actor, SeatZone::Base)?;
    let id = tcg_core::EntityId(extra);
    let pack = duel.pack();
    let card = &pack.cards[duel.world().entity(id)?.definition.0 as usize];
    if prev.kind() != "playCard"
        || prev.i() + 1 != cmd.i()
        || prev.seat != offer.actor
        || cmd.seat != offer.actor
        || duel.world().locate(id)?.zone != base
        || pack.strings[card.card_id.to_native() as usize].as_str() != "riftbound:grim-apothecary"
    {
        return None;
    }
    let choice = unavailable_order(offer, extra, source)?;
    let evidence = Evidence::new(cmd, r, t)?;
    let frame = evidence.target_frame()?;
    let locked = evidence.event("resolutionItemConfirmed")?;
    let effect = evidence.event("effectResolved")?;
    let ids = &evidence.command["payload"]["targetIds"];
    (frame["purpose"] == "effect"
        && frame["minSelections"] == 1
        && frame["maxSelections"] == 1
        && frame["resume"]["sourceCardId"].is_string()
        && frame["resume"]["sourceCardId"] == effect["sourceAbilityRef"]["cardInstanceId"]
        && effect["targetIds"] == *ids
        && locked["targetIds"] == *ids
        && locked["itemId"].is_string()
        && locked["itemId"] == effect["itemId"]
        && locked["chainId"].is_string()
        && locked["chainId"] == effect["chainId"])
        .then_some(())?;
    let mut probe = session.clone();
    probe.submit(q.actor, q.request, &choice).ok()?;
    let SessionProgress::Choice(next) = probe.advance().ok()? else {
        return None;
    };
    let trigger = probe.public_prompt_context(next.actor)?;
    let offer = Offer::new(&probe, next).ok()?;
    (next.actor == q.actor
        && trigger.is_trigger_choice
        && probe.duel().pending_triggers().len() == 1
        && probe
            .duel()
            .visible_choice_entity(q.actor, trigger.source_handle?)?
            .entity
            .0
            == source
        && offer
            .options
            .iter()
            .any(|c| c.kind == 0x272 && c.subject == Some(*target)))
    .then_some(choice)
}

fn unavailable_order(offer: &Offer, extra: u16, source: u16) -> Option<SessionInput> {
    (offer.schema == ChoiceSchema::Option
        && offer.options.len() == 2
        && extra != source
        && offer
            .options
            .iter()
            .any(|c| c.kind == 0x341 && c.subject == Some(source)))
    .then_some(())?;
    offer.pick(|c| c.kind == 0x341 && c.subject == Some(extra))
}

// 锐雯的若干模式占同一入链次序，不能把可用模式数当作来源数。
// 仅在两个独立来源、首个提示精确对应待入链项时处理。
pub(in crate::driver) fn modal(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    cmd: &Intent,
    next: &Intent,
    r: &Value,
    t: &Value,
) -> Option<(SessionInput, bool)> {
    let [Some(last), Some(first)] = cmd.order.as_slice() else {
        return None;
    };
    if cmd.kind() != "confirmOrder"
        || cmd.seat != offer.actor
        || next.seat != offer.actor
        || next.kind() != "confirmPromptChoice"
        || next.card != Some(*first)
        || next.i() != cmd.i() + 1
    {
        return None;
    }
    let evidence = Evidence::new(cmd, r, t)?;
    evidence.confirmed_order(2)?;
    let prompt = prompts::Prompt::read(next, r, t)?;
    if evidence.event("pausedFramePushed")?["frame"] != *prompt.frame {
        return None;
    }
    let modal = modal_source(offer, *first, *last)?;
    if !prompts::card_is(session, modal, "riftbound:riven-broken-blade") {
        return None;
    }
    if modal == *first {
        Some((prompts::choose(session, offer, next, r, t)?, true))
    } else {
        Some((offer.pick(|c| c.subject == Some(*first))?, false))
    }
}

fn modal_source(offer: &Offer, first: u16, last: u16) -> Option<u16> {
    if first == last || offer.schema != ChoiceSchema::Option || offer.options.len() < 3 {
        return None;
    }
    let mut modal = None;
    let mut single = None;
    for (i, c) in offer.options.iter().enumerate() {
        let id = c.subject?;
        if c.kind != 0x341 || (id != first && id != last) || c.aux != offer.options[0].aux {
            return None;
        }
        if c.flags == 0 {
            if single.replace(id).is_some() {
                return None;
            }
        } else if modal.replace(id).is_some_and(|prev| prev != id)
            || offer.options[..i].iter().any(|p| p.flags == c.flags)
        {
            return None;
        }
    }
    (single? != modal?).then_some(modal?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rb_bridge_046_same_ability_uses_reverse_entry_ordinal() {
        let cmd = json!({"issuedBy":"p","payload":{"orderedIds":["b","a"]}});
        let group = [
            json!({"id":"a","abilityIndex":1,"sourceCardId":"s"}),
            json!({"id":"b","abilityIndex":1,"sourceCardId":"s"}),
        ];
        let mut entries=["a","b"].map(|name|json!({"type":"reactionWindowEntryAdded","payload":{"sourcePlayer":"p","sourceCardId":"s","abilityIndex":1,"orderingItemId":name}}));
        let ordinal = |events: &[Value]| {
            duplicate_ordinal(
                &Evidence {
                    command: &cmd,
                    before: &[],
                    events,
                },
                &group,
            )
        };
        assert_eq!(ordinal(&entries), Some(1));
        assert_eq!(ordinal(&entries[..1]), None);
        entries.swap(0, 1);
        assert_eq!(ordinal(&entries), None);
    }

    #[test]
    fn rb_bridge_047_same_unit_requires_two_distinct_skill_roles() {
        let mut group = [
            json!({"id":"x","abilityIndex":0,"triggerContext":{"lastKnownCard":{"abilities":[{"requiredExtraCost":"cost"},{"keywordType":"forged","isKeyword":true,"optional":true}]}}}),
            json!({"id":"y","abilityIndex":1}),
        ];
        assert_eq!(first_skill_optional(&group, &json!("x")), Some(false));
        assert_eq!(first_skill_optional(&group, &json!("y")), Some(true));
        group[1]["abilityIndex"] = json!(0);
        assert_eq!(first_skill_optional(&group, &json!("y")), None);
    }

    #[test]
    fn modal_order_requires_one_distinct_companion_and_unique_slots() {
        let mut offer = Offer {
            actor: 0,
            phase: SessionPhase::TriggerOrder,
            schema: ChoiceSchema::Option,
            main: false,
            options: [(9, 4), (9, 6), (5, 0)]
                .map(|(id, flags)| Candidate {
                    kind: 0x341,
                    flags,
                    aux: 44,
                    subject: Some(id),
                    target: None,
                })
                .into(),
        };
        assert_eq!(modal_source(&offer, 5, 9), Some(9));
        assert_eq!(modal_source(&offer, 9, 5), Some(9));
        assert_eq!(modal_source(&offer, 4, 9), None);
        offer.options[1].flags = 4;
        assert_eq!(modal_source(&offer, 5, 9), None);
    }

    #[test]
    fn implicit_removal_requires_two_exact_distinct_sources() {
        let offer = Offer {
            actor: 0,
            phase: SessionPhase::TriggerOrder,
            schema: ChoiceSchema::Option,
            main: false,
            options: [9, 4]
                .map(|id| Candidate {
                    kind: 0x341,
                    flags: 0,
                    aux: 0,
                    subject: Some(id),
                    target: None,
                })
                .into(),
        };
        assert_eq!(
            unavailable_order(&offer, 4, 9),
            Some(SessionInput::Option(1))
        );
        assert_eq!(unavailable_order(&offer, 4, 4), None);
        assert_eq!(unavailable_order(&offer, 4, 3), None);
    }

    #[test]
    fn death_order_requires_the_same_departed_card_and_owner() {
        let mut t = json!({"ownerId":"a","sourceCardId":"x","triggerContext":{"matchedTriggerType":"self:onDeath","sourceCardId":"x","lastKnownCard":{"id":"x"},"lastKnownCardOwnerId":"a"}});
        assert!(self_death(&t, "a"));
        assert!(!self_death(&t, "b"));
        t["triggerContext"]["lastKnownCard"]["id"] = json!("y");
        assert!(!self_death(&t, "a"));
    }

    #[test]
    fn repeat_hold_requires_distinct_matching_sites_and_uses_reverse_order() {
        let mut offer = Offer {
            actor: 0,
            phase: SessionPhase::TriggerOrder,
            schema: ChoiceSchema::Option,
            main: false,
            options: [9, 4]
                .map(|flags| Candidate {
                    kind: 0x341,
                    flags,
                    aux: 4,
                    subject: Some(3),
                    target: None,
                })
                .into(),
        };
        assert_eq!(pick_hold(&offer, 3, [9, 4]), Some(SessionInput::Option(1)));
        assert_eq!(pick_hold(&offer, 3, [4, 9]), Some(SessionInput::Option(0)));
        assert_eq!(pick_hold(&offer, 3, [4, 4]), None);
        assert_eq!(pick_hold(&offer, 3, [4, 8]), None);
        offer.options[1].subject = Some(1);
        assert_eq!(pick_hold(&offer, 3, [4, 9]), None);
    }
}
