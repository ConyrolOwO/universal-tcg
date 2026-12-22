//! 仅为来源回执能确定的主行动费用和双目标选择调整命令边界。
use super::{triggers::Evidence, *};
use tcg_riftbound::turn::TurnPhase;

pub(super) fn choose(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    steps: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<(SessionInput, usize)> {
    let [prev, c, ..] = steps else { return None };
    if c.kind() == "activateAbility"
        && c.tap != 0
        && c.seat == offer.actor
        && session.duel().turn().active().index() == c.seat
        && matches!(
            session.duel().turn().phase(),
            TurnPhase::Beginning | TurnPhase::Channel | TurnPhase::Draw | TurnPhase::AfterDraw
        )
        && matches!(
            session.duel().turn().priority().window(),
            Window::SpellPriority(_)
        )
        && matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        )
        && prev.kind() == "passReactionFocus"
        && prev.i() + 1 == c.source.command_index
        && after_reset(&Evidence::new(prev, r, t)?, &Evidence::new(c, r, t)?, c.tap).is_some()
    {
        // CR 167。在行动阶段开始前只补完上一链的让过。此处不动费用游标。
        return Some((offer.kind(0x204)?, 0));
    }
    let next = steps.get(2)?;
    if c.seat != offer.actor
        || c.seat != next.seat
        || c.i() + 1 != next.source.command_index
        || next.kind() != "chooseTargets"
    {
        return None;
    }
    if c.kind() == "activateAbility"
        && offer.main
        && next.frame_card == c.card
        && c.card
            .is_some_and(|id| prompts::card_is(session, id, "riftbound:voidreaver"))
    {
        let d = session.duel();
        let def = d.world().entity(tcg_core::EntityId(c.card?))?.definition;
        let card = &d.pack().cards[def.0 as usize];
        let slot = experience_slot(&Evidence::new(c, r, t)?, &Evidence::new(next, r, t)?)?;
        let aux = u16::try_from(card.slots.start.to_native())
            .ok()?
            .checked_add(slot)?;
        return Some((
            offer.pick(|o| o.kind == 0x208 && o.subject == c.card && o.aux == aux)?,
            1,
        ));
    }
    if c.kind() == "chooseTargets"
        && matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
        )
        && matches!(offer.schema, ChoiceSchema::Set { min: 2, max: 2 })
        && prev.seat == c.seat
        && prev.i() + 1 == c.source.command_index
        && matches!(prev.kind(), "playStandby" | "playCard")
        && c.frame_card == prev.card
        && next.frame_card == prev.card
        && prev
            .card
            .is_some_and(|id| prompts::card_is(session, id, "riftbound:switcheroo"))
    {
        let ([Some(a)], [Some(b)]) = (c.targets.as_slice(), next.targets.as_slice()) else {
            return None;
        };
        let location = |id: u16| {
            session
                .duel()
                .world()
                .locate(tcg_core::EntityId(id))
                .map(|p| p.zone)
        };
        if a == b
            || location(*a)? != location(*b)?
            || !session.duel().zones().fields.contains(&location(*a)?)
        {
            return None;
        }
        let previous = &t["commands"][prev.source.command_index];
        pair_receipt(
            previous,
            &Evidence::new(c, r, t)?,
            &Evidence::new(next, r, t)?,
        )?;
        return Some((offer.targets(&[Some(*a), Some(*b)])?, 2));
    }
    None
}

fn after_reset(prev: &Evidence<'_>, pay: &Evidence<'_>, taps: usize) -> Option<()> {
    let actor = pay.command["issuedBy"].as_str()?;
    let ability = &pay.command["payload"]["abilityRef"];
    let source = ability["cardInstanceId"].as_str()?;
    let declared = pay.event("abilityActivationDeclared")?;
    let fee = pay.event("costPaid")?;
    let at = |kind: &str| {
        prev.events
            .iter()
            .position(|x| x["type"] == kind && x["payload"]["playerId"] == actor)
    };
    let end = at("startPhaseEnd")?;
    let reset = at("runePoolReset")?;
    (end < at("runesSummoned")?
        && at("runesSummoned")? < at("cardsDrawn")?
        && at("cardsDrawn")? < reset
        && prev.events[reset..].iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some("runePoolReset" | "actionLoopObserved")
            )
        })
        && prev.event("reactionWindowFocusPassed")?["passCount"] == 2
        && declared["by"] == actor
        && declared["abilityRef"] == *ability
        && fee["playerId"] == actor
        && fee["cardInstanceId"] == source
        && fee["autoTap"].as_u64()? as usize == taps
        && [prev, pay].iter().all(|v| {
            v.events
                .iter()
                .all(|e| e["commandId"] == v.command["commandId"])
        }))
    .then_some(())
}

// Origins 勘误 189 只允许另一个地点。仅标注实物与唯一目标完全相同的强证据。
pub(super) fn self_swap(
    session: &RiftboundSession<'_, TapeRng>,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    c.kind() == "confirmOptional"
        && c.accepted == Some(true)
        && c.card
            .is_some_and(|id| prompts::card_is(session, id, "riftbound:tideturner"))
        && prompts::Prompt::read(c, r, t).is_some_and(|p| same_unit(&p).is_some())
}

fn same_unit(prompt: &prompts::Prompt<'_>) -> Option<()> {
    let command = prompt.command;
    let actor = command["issuedBy"].as_str()?;
    let source = command["payload"]["cardInstanceId"].as_str()?;
    let frame = prompt.frame;
    let data = &frame["data"];
    let ok = prompt.event("optionalConfirmed")?;
    let opened = prompt.event("resolutionChainOpened")?;
    let effect = prompt.event("effectResolved")?;
    let lock = prompt.event("resolutionItemConfirmed")?;
    let window = prompt.event("reactionWindowEntryAdded")?;
    (frame["kind"] == "prompt"
        && frame["promptKind"] == "optional"
        && data["cardInstanceId"] == source
        && data["playerId"] == actor
        && command["payload"]["accepted"] == true
        && ok["cardInstanceId"] == source
        && ok["playerId"] == actor
        && ok["accepted"] == true
        && opened["itemKind"] == "skill"
        && opened["sourcePlayer"] == actor
        && opened["sourceAbilityRef"]["cardInstanceId"] == source
        && opened["sourceAbilityRef"]["abilityIndex"] == data["abilityIndex"]
        && opened["chainId"].is_string()
        && opened["itemId"].is_string()
        && [effect, lock]
            .iter()
            .all(|p| p["chainId"] == opened["chainId"] && p["itemId"] == opened["itemId"])
        && lock["targetIds"] == json!([source])
        && window["sourceCardId"] == source
        && window["sourcePlayer"] == actor
        && window["targetIds"] == lock["targetIds"]
        && !prompt.span.iter().any(|e| {
            matches!(e["type"].as_str(), Some("cardMoved" | "unitMoved"))
                || e["commandId"] != command["commandId"]
        }))
    .then_some(())
}

fn only_command(ev: &Evidence<'_>) -> bool {
    ev.command["commandId"].is_string()
        && ev
            .events
            .iter()
            .all(|e| e["commandId"] == ev.command["commandId"])
}

fn matches_item(item: &Value, receipt: &Value) -> bool {
    item["chainId"].is_string()
        && item["itemId"].is_string()
        && receipt["chainId"] == item["chainId"]
        && receipt["itemId"] == item["itemId"]
}

// 两个技能都选一个单位。以同一实物和实际经验支出绑定技能槽，不依赖候选排列。
fn experience_slot(activation: &Evidence<'_>, pick: &Evidence<'_>) -> Option<u16> {
    let actor = activation.command["issuedBy"].as_str()?;
    let ability = &activation.command["payload"]["abilityRef"];
    let card = ability["cardInstanceId"].as_str()?;
    let index = ability["abilityIndex"].as_u64()?;
    let declared = activation.event("abilityActivationDeclared")?;
    let frame = pick.target_frame()?;
    let fee = pick.event("experienceSpent")?;
    let tap = pick.event("cardTapped")?;
    let item = pick.event("resolutionChainOpened")?;
    let lock = pick.event("resolutionItemConfirmed")?;
    let ids = &pick.command["payload"]["targetIds"];
    (matches!(index, 1 | 2)
        && only_command(activation)
        && only_command(pick)
        && activation.events.iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some("abilityActivationDeclared" | "pausedFramePushed" | "actionLoopObserved")
            )
        })
        && declared["abilityRef"] == *ability
        && declared["by"] == actor
        && activation.event("pausedFramePushed")?["frame"] == *frame
        && frame["purpose"] == "effect"
        && frame["resume"]["sourceAbilityRef"] == *ability
        && frame["minSelections"] == 1
        && frame["maxSelections"] == 1
        && pick.command["issuedBy"] == actor
        && ids.as_array()?.len() == 1
        && fee["playerId"] == actor
        && fee["sourceCardId"] == card
        && fee["amount"] == index
        && tap["playerId"] == actor
        && tap["cardInstanceId"] == card
        && item["itemKind"] == "skill"
        && item["sourcePlayer"] == actor
        && item["sourceAbilityRef"] == *ability
        && matches_item(item, lock)
        && lock["targetIds"] == *ids)
        .then_some(index as u16)
}

// 条目 42170。同一战场两单位是无序集合。第一次选定没有独立的费用或响应。
fn pair_receipt(play: &Value, first: &Evidence<'_>, second: &Evidence<'_>) -> Option<()> {
    let actor = play["issuedBy"].as_str()?;
    let card = play["payload"]["cardInstanceId"].as_str()?;
    let a = first.target_frame()?;
    let b = second.target_frame()?;
    let source = &a["resume"]["sourceAbilityRef"];
    let mut targets = Vec::new();
    for (index, ev, f) in [(0, first, a), (1, second, b)] {
        let u = &f["resume"];
        let ids = &ev.command["payload"]["targetIds"];
        let [id] = ids.as_array()?.as_slice() else {
            return None;
        };
        let effect = ev.event("effectResolved")?;
        (only_command(ev)
            && ev.command["issuedBy"] == actor
            && f["purpose"] == "effect"
            && f["minSelections"] == 1
            && f["maxSelections"] == 1
            && f["effectIndex"] == index
            && u["effectIndex"] == index
            && u["sourcePlayer"] == actor
            && u["sourceCardId"] == card
            && u["sourceAbilityRef"] == *source
            && source["cardInstanceId"] == card
            && effect["sourceAbilityRef"] == *source
            && effect["targetIds"] == *ids
            && effect["effectIndex"] == index
            && !targets.contains(id))
        .then_some(())?;
        targets.push(id.clone());
    }
    if first.event("pausedFramePushed")?["frame"] != *b
        || !first.events.iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some(
                    "targetsChosen" | "effectResolved" | "pausedFramePushed" | "actionLoopObserved"
                )
            )
        })
    {
        return None;
    }
    let original = &a["resume"]["resolutionScope"]["lifecycle"]["item"];
    let item = if original["itemId"].is_string() {
        let next = &b["resume"]["resolutionScope"]["lifecycle"]["item"];
        (matches_item(original, next)
            && matches_item(original, first.event("effectResolved")?)
            && matches_item(original, second.event("effectResolved")?))
        .then_some(original)?
    } else {
        let played = second.event("cardPlayed")?;
        let item = second.event("resolutionChainOpened")?;
        (played["cardInstanceId"] == card
            && played["playerId"] == actor
            && item["sourceAbilityRef"]["cardInstanceId"] == card
            && item["sourcePlayer"] == actor)
            .then_some(item)?
    };
    let mut receipts = second
        .events
        .iter()
        .filter(|e| e["type"] == "resolutionItemConfirmed" && matches_item(item, &e["payload"]));
    (receipts.next()?["payload"]["targetIds"].as_array()? == &targets && receipts.next().is_none())
        .then_some(())
}

// 点否后，同一条外部命令会接着确认对手的独立触发。仅合并答复，仍由双方让过。
pub(super) fn declined_before_vex(
    session: &RiftboundSession<'_, TapeRng>,
    cards: &crate::CardMap,
    offer: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if c.kind() != "confirmOptional"
        || c.accepted != Some(false)
        || prev.kind() != "playCard"
        || prev.card != c.card
        || prev.seat != c.seat
        || prev.i() + 1 != c.source.command_index
        || !matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        )
        || !matches!(
            session.duel().turn().priority().window(),
            Window::SpellPriority(_)
        )
        || !c
            .card
            .is_some_and(|id| prompts::card_is(session, id, "riftbound:tideturner"))
    {
        return false;
    }
    let [item] = session.duel().turn().priority().chain() else {
        return false;
    };
    let tcg_riftbound::duel::Item::Trigger { prepared, declared } = &item.payload else {
        return false;
    };
    let Some(prompt) = prompts::Prompt::read(c, r, t) else {
        return false;
    };
    let Some(observer) = opposing_trigger(&prompt) else {
        return false;
    };
    item.controller.index() != c.seat
        && declared.is_empty()
        && !prepared.capture.optional
        && cards.resolve(observer).is_some_and(|(id, _)| {
            id == prepared.capture.donor_definition && cards.slug(id) == "riftbound:vex-apathetic"
        })
}

fn opposing_trigger<'a>(p: &prompts::Prompt<'a>) -> Option<&'a Value> {
    let actor = p.command["issuedBy"].as_str()?;
    let source = p.command["payload"]["cardInstanceId"].as_str()?;
    let data = &p.frame["data"];
    let answer = p.event("optionalConfirmed")?;
    let open = p.event("resolutionChainOpened")?;
    let locked = p.event("resolutionItemConfirmed")?;
    let entry = p.event("reactionWindowEntryAdded")?;
    let observer = open["sourceAbilityRef"]["cardInstanceId"].as_str()?;
    let u = &entry["resume"];
    let context = &u["triggerContext"];
    let other = open["sourcePlayer"].as_str()?;
    (actor != other
        && source != observer
        && p.frame["promptKind"] == "optional"
        && p.command["payload"]["accepted"] == false
        && data["playerId"] == actor
        && data["cardInstanceId"] == source
        && answer["playerId"] == actor
        && answer["cardInstanceId"] == source
        && answer["accepted"] == false
        && open["itemKind"] == "skill"
        && matches_item(open, locked)
        && locked["targetIds"].as_array()?.is_empty()
        && entry["sourcePlayer"] == other
        && entry["sourceCardId"] == observer
        && entry["targetIds"] == locked["targetIds"]
        && u["sourcePlayer"] == other
        && u["sourceCard"]["id"] == observer
        && u["sourceCardId"] == observer
        && context["sourceCardId"] == source
        && context["lastKnownCard"]["id"] == source
        && context["subjectControllerId"] == actor
        && p.span.iter().all(|e| {
            e["commandId"] == p.command["commandId"]
                && matches!(
                    e["type"].as_str(),
                    Some(
                        "optionalConfirmed"
                            | "pausedFramePopped"
                            | "triggerInterruptChildCompleted"
                            | "resolutionChainOpened"
                            | "resolutionItemConfirmed"
                            | "reactionWindowEntryAdded"
                            | "triggerOrderingReactionWindowReleased"
                            | "actionLoopObserved"
                    )
                )
        }))
    .then_some(&u["sourceCard"])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(id: &str, kind: &str, payload: Value) -> Value {
        json!({"commandId":id,"type":kind,"payload":payload})
    }
    fn push(id: &str, frame: &Value) -> Value {
        event(id, "pausedFramePushed", json!({"frame":frame}))
    }
    fn frame(id: &str, i: usize) -> Value {
        json!({
            "frameId":id,"kind":"targeting","operatingPlayerId":"a","purpose":"effect",
            "effectIndex":i,"minSelections":1,"maxSelections":1,"candidateSet":["x","y"],
            "resume":{"sourcePlayer":"a","sourceCardId":"spell","sourceAbilityRef":{"cardInstanceId":"spell","abilityIndex":1},"effectIndex":i,
                "resolutionScope":{"lifecycle":{"item":{"itemId":"item","chainId":"chain"}}}}
        })
    }
    fn command(id: &str, target: &str) -> Value {
        json!({"commandId":id,"issuedBy":"a","payload":{"frameId":id,"targetIds":[target]}})
    }
    fn answer(id: &str, target: &str) -> Value {
        event(
            id,
            "targetsChosen",
            json!({"frameId":id,"targetIds":[target],"by":"a"}),
        )
    }
    fn resolved(id: &str, target: &str, i: usize) -> Value {
        event(
            id,
            "effectResolved",
            json!({"itemId":"item","chainId":"chain","sourceAbilityRef":{"cardInstanceId":"spell","abilityIndex":1},"effectIndex":i,"targetIds":[target]}),
        )
    }

    #[test]
    fn rb_bridge_040_activation_taps_belong_after_the_active_players_pool_reset() {
        let prev = json!({"commandId":"p"});
        let pay = json!({"commandId":"t","issuedBy":"a","payload":{"abilityRef":{"cardInstanceId":"legend"}}});
        let mut before = [
            event("p", "reactionWindowFocusPassed", json!({"passCount":2})),
            event("p", "startPhaseEnd", json!({"playerId":"a"})),
            event("p", "runesSummoned", json!({"playerId":"a"})),
            event("p", "cardsDrawn", json!({"playerId":"a"})),
            event("p", "runePoolReset", json!({"playerId":"a"})),
        ];
        let paid = [
            event(
                "t",
                "abilityActivationDeclared",
                json!({"by":"a","abilityRef":pay["payload"]["abilityRef"]}),
            ),
            event(
                "t",
                "costPaid",
                json!({"cardInstanceId":"legend","playerId":"a","autoTap":4}),
            ),
        ];
        let ok = |events: &[Value], taps| {
            after_reset(
                &Evidence {
                    before: &[],
                    command: &prev,
                    events,
                },
                &Evidence {
                    before: events,
                    command: &pay,
                    events: &paid,
                },
                taps,
            )
            .is_some()
        };
        assert!(ok(&before, 4));
        assert!(!ok(&before, 3));
        before.swap(3, 4);
        assert!(!ok(&before, 4));
        before.swap(3, 4);
        before[4]["payload"]["playerId"] = json!("b");
        assert!(!ok(&before, 4));
    }

    #[test]
    fn rb_bridge_041_two_target_frames_require_a_single_locked_spell() {
        let cast = json!({"issuedBy":"a","payload":{"cardInstanceId":"spell"}});
        let command_a = command("first", "x");
        let command_b = command("second", "y");
        let prior = [push("p", &frame("first", 0))];
        let mut a = vec![
            answer("first", "x"),
            resolved("first", "x", 0),
            push("first", &frame("second", 1)),
        ];
        let mut b = [
            answer("second", "y"),
            resolved("second", "y", 1),
            event(
                "second",
                "resolutionItemConfirmed",
                json!({"chainId":"chain","itemId":"item","targetIds":["x","y"]}),
            ),
        ];
        let valid = |first: &[Value], second: &[Value]| {
            pair_receipt(
                &cast,
                &Evidence {
                    before: &prior,
                    command: &command_a,
                    events: first,
                },
                &Evidence {
                    before: first,
                    command: &command_b,
                    events: second,
                },
            )
            .is_some()
        };
        assert!(valid(&a, &b));
        b[2]["payload"]["itemId"] = json!("other");
        assert!(!valid(&a, &b));
        b[2]["payload"]["itemId"] = json!("item");
        b[2]["payload"]["targetIds"] = json!(["x", "x"]);
        assert!(!valid(&a, &b));
        b[2]["payload"]["targetIds"] = json!(["x", "y"]);
        a.push(event("first", "costPaid", json!({})));
        assert!(!valid(&a, &b));
    }

    #[test]
    fn rb_bridge_042_legend_slot_binds_fee_exhaust_and_single_target() {
        let ability = json!({"cardInstanceId":"spell","abilityIndex":1});
        let start = json!({"commandId":"p","issuedBy":"a","payload":{"abilityRef":ability}});
        let target = command("target", "x");
        let p = [
            event(
                "p",
                "abilityActivationDeclared",
                json!({"by":"a","abilityRef":ability}),
            ),
            push("p", &frame("target", 0)),
        ];
        let mut spend = [
            answer("target", "x"),
            event(
                "target",
                "experienceSpent",
                json!({"playerId":"a","sourceCardId":"spell","amount":1}),
            ),
            event(
                "target",
                "cardTapped",
                json!({"playerId":"a","cardInstanceId":"spell"}),
            ),
            event(
                "target",
                "resolutionChainOpened",
                json!({"itemKind":"skill","sourcePlayer":"a","sourceAbilityRef":ability,"chainId":"chain","itemId":"item"}),
            ),
            event(
                "target",
                "resolutionItemConfirmed",
                json!({"chainId":"chain","itemId":"item","targetIds":["x"]}),
            ),
        ];
        let slot = |events: &[Value]| {
            experience_slot(
                &Evidence {
                    before: &[],
                    command: &start,
                    events: &p,
                },
                &Evidence {
                    before: &p,
                    command: &target,
                    events,
                },
            )
        };
        assert_eq!(slot(&spend), Some(1));
        spend[1]["payload"]["amount"] = json!(2);
        assert_eq!(slot(&spend), None);
        spend[1]["payload"]["amount"] = json!(1);
        spend[2]["payload"]["cardInstanceId"] = json!("unit");
        assert_eq!(slot(&spend), None);
    }

    #[test]
    fn rb_theirs_017_identical_unit_and_confirmation_are_both_required() {
        let cmd = json!({"issuedBy":"a","commandId":"c","payload":{"cardInstanceId":"self","accepted":true}});
        let f = json!({"kind":"prompt","promptKind":"optional","data":{"playerId":"a","cardInstanceId":"self","abilityIndex":0}});
        let mut events = [
            event(
                "c",
                "optionalConfirmed",
                json!({"cardInstanceId":"self","accepted":true,"playerId":"a"}),
            ),
            event(
                "c",
                "resolutionChainOpened",
                json!({"sourcePlayer":"a","itemKind":"skill","sourceAbilityRef":{"cardInstanceId":"self","abilityIndex":0},"chainId":"chain","itemId":"item"}),
            ),
            event(
                "c",
                "effectResolved",
                json!({"chainId":"chain","itemId":"item"}),
            ),
            event(
                "c",
                "resolutionItemConfirmed",
                json!({"chainId":"chain","itemId":"item","targetIds":["self"]}),
            ),
            event(
                "c",
                "reactionWindowEntryAdded",
                json!({"sourcePlayer":"a","sourceCardId":"self","targetIds":["self"]}),
            ),
        ];
        let hit = |span: &[Value]| {
            same_unit(&prompts::Prompt {
                command: &cmd,
                frame: &f,
                span,
            })
            .is_some()
        };
        assert!(hit(&events));
        events[3]["payload"]["targetIds"] = json!(["other"]);
        assert!(!hit(&events));
        events[3]["payload"]["targetIds"] = json!(["self"]);
        events[0]["payload"]["accepted"] = json!(false);
        assert!(!hit(&events));
    }

    #[test]
    fn rb_bridge_043_requires_a_decline_then_an_opposing_trigger_on_that_unit() {
        let cmd = json!({"issuedBy":"a","commandId":"c","payload":{"cardInstanceId":"self","accepted":false}});
        let f = json!({"promptKind":"optional","data":{"playerId":"a","cardInstanceId":"self"}});
        let mut events = [
            event(
                "c",
                "optionalConfirmed",
                json!({"cardInstanceId":"self","accepted":false,"playerId":"a"}),
            ),
            event(
                "c",
                "resolutionChainOpened",
                json!({"sourcePlayer":"b","itemKind":"skill","sourceAbilityRef":{"cardInstanceId":"observer"},"chainId":"chain","itemId":"item"}),
            ),
            event(
                "c",
                "resolutionItemConfirmed",
                json!({"chainId":"chain","itemId":"item","targetIds":[]}),
            ),
            event(
                "c",
                "reactionWindowEntryAdded",
                json!({"sourcePlayer":"b","sourceCardId":"observer","targetIds":[],"resume":{
                    "sourcePlayer":"b","sourceCardId":"observer","sourceCard":{"id":"observer"},
                    "triggerContext":{"sourceCardId":"self","lastKnownCard":{"id":"self"},"subjectControllerId":"a"}
                }}),
            ),
        ];
        let ok = |span: &[Value]| {
            opposing_trigger(&prompts::Prompt {
                command: &cmd,
                frame: &f,
                span,
            })
            .is_some()
        };
        assert!(ok(&events));
        events[3]["payload"]["resume"]["triggerContext"]["sourceCardId"] = json!("other");
        assert!(!ok(&events));
        events[3]["payload"]["resume"]["triggerContext"]["sourceCardId"] = json!("self");
        events[1]["payload"]["sourcePlayer"] = json!("a");
        assert!(!ok(&events));
    }
}
