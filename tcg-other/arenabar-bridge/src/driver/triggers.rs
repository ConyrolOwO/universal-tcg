//! ArenaBar 给出结算顺序。原生会话按入链顺序逐个定案（CR 337.1.b、340.1、383.3.d）。
use super::*;
use tcg_riftbound::setup::SeatZone;

pub(super) mod deaths;
pub(super) mod dragon;
pub(super) mod optional;
pub(super) mod pair;
pub(super) mod placement;
pub(super) mod tomb;
pub(super) mod violations;

pub(super) fn early_cost(c: &Intent, r: &Value, t: &Value) -> bool {
    optional::paid_first(c, r, t).is_some()
}

// CR 383.3.b、条目 42113。仅定案模式，不得在开放反应前支付模式内的摸牌费用。
pub(super) fn early_draw_cost(c: &Intent, r: &Value, t: &Value) -> bool {
    c.kind() == "confirmPromptChoice"
        && c.token_choice == Some(false)
        && prompts::Prompt::read(c, r, t).is_some_and(|p| {
            draw_receipt(&p).is_some() || w3_states::recycled_before_reaction(&p).is_some()
        })
}

fn draw_receipt(prompt: &prompts::Prompt<'_>) -> Option<()> {
    let actor = prompt.command["issuedBy"].as_str()?;
    let payload = &prompt.command["payload"];
    let source = payload["cardInstanceId"].as_str()?;
    let data = &prompt.frame["data"];
    let item = &data["resume"]["resolutionScope"]["lifecycle"]["item"];
    let confirmed = prompt.event("promptChoiceConfirmed")?;
    let spent = prompt.event("cardDestroyed")?;
    let gain = prompt.event("energyGained")?;
    let cost = prompt.event("costPaid")?;
    let [payment] = cost["autoGainCards"].as_array()?.as_slice() else {
        return None;
    };
    let index = |kind: &str| prompt.span.iter().position(|z| z["type"] == kind);
    (prompt.frame["kind"] == "prompt"
        && prompt.frame["promptKind"] == "promptChoice"
        && data["playerId"] == actor
        && data["cardInstanceId"] == source
        && data["resume"]["sourceCardId"] == source
        && item["itemId"].is_string()
        && item["chainId"].is_string()
        && payload["selectedOptionId"] == "draw"
        && confirmed["selectedOptionId"] == "draw"
        && confirmed["playerId"] == actor
        && confirmed["cardInstanceId"] == source
        && spent["controllerIdAtDestroy"] == actor
        && spent["isIndicator"] == true
        && payment.is_string()
        && spent["cardInstanceId"] == *payment
        && gain["playerId"] == actor
        && gain["colored"]["universal"] == 1
        && gain["generic"] == 0
        && cost["playerId"] == actor
        && cost["cardInstanceId"] == source
        && index("promptChoiceConfirmed")? < index("cardDestroyed")?
        && index("cardDestroyed")? < index("energyGained")?
        && index("energyGained")? < index("costPaid")?
        && !prompt.span.iter().any(|e| {
            e["type"] == "resolutionItemResolving" || e["commandId"] != prompt.command["commandId"]
        })
        && prompt
            .span
            .windows(2)
            .skip(index("costPaid")? + 1)
            .any(|pair| {
                let a = &pair[0]["payload"];
                let b = &pair[1]["payload"];
                pair[0]["type"] == "resolutionItemConfirmed"
                    && pair[1]["type"] == "reactionWindowEntryAdded"
                    && a["chainId"] == item["chainId"]
                    && a["itemId"] == item["itemId"]
                    && b["sourcePlayer"] == actor
                    && b["sourceCardId"] == source
            }))
    .then_some(())
}

pub(super) struct Evidence<'a> {
    pub(super) command: &'a Value,
    pub(super) before: &'a [Value],
    pub(super) events: &'a [Value],
}

impl<'a> Evidence<'a> {
    pub(super) fn new(cmd: &Intent, r: &'a Value, t: &'a Value) -> Option<Self> {
        let [start, end] = cmd.source.source_event_seq_range;
        let events = r["events"].as_array()?;
        Some(Self {
            command: t["commands"].get(cmd.source.command_index)?,
            before: events.get(..start)?,
            events: events.get(start..=end)?,
        })
    }

    pub(super) fn event(&self, kind: &str) -> Option<&Value> {
        let mut matches = self.events.iter().filter(|e| e["type"] == kind);
        let payload = &matches.next()?["payload"];
        matches.next().is_none().then_some(payload)
    }

    fn confirmed_order(&self, len: usize) -> Option<()> {
        let ids = &self.command["payload"]["orderedIds"];
        let actor = self.command["issuedBy"].as_str()?;
        let opened = &self
            .before
            .iter()
            .rev()
            .find(|e| e["type"] == "triggerOrderingOpened")?["payload"];
        let offered = opened["triggers"].as_array()?;
        let confirmed = self.event("triggerOrderingConfirmed")?;
        let order = ids.as_array()?;
        // 战斗宣告和普通反应窗口使用不同凭据。前者直接列出待宣告的入链序列。
        if let Some(committed) = self.event("triggerOrderingReactionOrderCommitted") {
            (committed["orderedItemIds"] == *ids).then_some(())?;
        } else {
            let pending = self.event("combatDeclarationStarted")?["pending"].as_array()?;
            (pending.len() == len
                && pending.iter().zip(order.iter().rev()).all(|(item, id)| {
                    item["entryId"] == *id
                        && item["sourcePlayer"] == actor
                        && offered.iter().any(|trigger| {
                            trigger["id"] == *id
                                && trigger["sourceCardId"] == item["sourceCardId"]
                                && trigger["abilityIndex"] == item["abilityIndex"]
                        })
                }))
            .then_some(())?;
        }
        (order.len() == len
            && offered.len() == len
            && opened["playerId"] == actor
            && confirmed["playerId"] == actor
            && confirmed["orderedTriggerIds"] == *ids
            && order.iter().enumerate().all(|(i, id)| {
                id.is_string()
                    && !order[..i].contains(id)
                    && offered
                        .iter()
                        .any(|item| item["id"] == *id && item["sourceCardId"].is_string())
            }))
        .then_some(())
    }

    pub(super) fn target_frame(&self) -> Option<&Value> {
        let id = self.command["payload"]["frameId"].as_str()?;
        let actor = self.command["issuedBy"].as_str()?;
        let frame =
            &self.before.iter().rev().find(|e| {
                e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == id
            })?["payload"]["frame"];
        let chosen = self.event("targetsChosen")?;
        let ids = self.command["payload"]["targetIds"].as_array()?;
        let candidates = frame["candidateSet"].as_array()?;
        (frame["kind"] == "targeting"
            && frame["operatingPlayerId"] == actor
            && chosen["by"] == actor
            && chosen["frameId"] == id
            && chosen["targetIds"].as_array()? == ids
            && ids
                .iter()
                .all(|id| id.is_string() && candidates.contains(id)))
        .then_some(frame)
    }

    fn paid(&self, frame: &Value, amount: u16) -> Option<u16> {
        let pending = &frame["pendingCommandPayload"];
        let target = pending["shieldTargetId"].as_str()?;
        let ids = self.command["payload"]["targetIds"].as_array()?;
        let paid = self.event("costPaid")?;
        let actor = &self.command["issuedBy"];
        // 拒付后即使外部仍然创建反应窗口，也不能伪造已支付（CR 405.2）。
        (frame["purpose"] == "runeCost"
            && frame["pendingCommandType"] == "spellShield"
            && self.command["payload"]["declined"].is_null()
            && pending["shieldCost"] == amount
            && matches!(amount, 1 | 2)
            && pending["priorTargetIds"]
                .as_array()?
                .iter()
                .any(|v| v == target)
            && paid["playerId"] == *actor
            && paid["purpose"] == "spellShield"
            && paid["cardInstanceId"] == target)
            .then_some(())?;
        let mut reclaimed = Vec::new();
        let mut flipped = Vec::new();
        let mut taps = 0u16;
        for event in self.events {
            let payload = &event["payload"];
            match event["type"].as_str()? {
                "runeTapToggled" => {
                    let i = flipped.len();
                    (payload["playerId"] == *actor
                        && payload["tapped"] == true
                        && payload["genericDelta"] == 1
                        && ids.get(i)? == &payload["cardInstanceId"]
                        && i < 2
                        && taps & (1 << i) == 0)
                        .then_some(())?;
                    taps |= 1 << i;
                }
                "runeFlipToggled" => {
                    (payload["playerId"] == *actor
                        && payload["flipped"] == true
                        && payload["coloredDelta"] == 1)
                        .then_some(())?;
                    flipped.push(&payload["cardInstanceId"]);
                }
                "runeReclaimed" => {
                    (payload["playerId"] == *actor).then_some(())?;
                    reclaimed.extend(payload["cardInstanceIds"].as_array()?.iter());
                }
                _ => {}
            }
        }
        (reclaimed.into_iter().eq(ids.iter()) && flipped.into_iter().eq(ids.iter()))
            .then_some(())?;
        if ids.is_empty() {
            let [source] = paid["autoGainCards"].as_array()?.as_slice() else {
                return None;
            };
            let gained = self.event("energyGained")?;
            (amount == 1
                && pending["poolCanCover"] == true
                && gained["playerId"] == *actor
                && gained["generic"] == 0)
                .then_some(())?;
            if let Some(used) = self.event("cardDestroyed") {
                (used["controllerIdAtDestroy"] == *actor
                    && used["cardInstanceId"] == *source
                    && gained["colored"]["universal"] == 1)
                    .then_some(())?;
            } else {
                let colored = gained["colored"].as_object()?;
                let locked = paid["flipToLock"].as_object()?;
                let (domain, val) = colored.iter().next()?;
                (!self.events.iter().any(|e| e["type"] == "cardDestroyed")
                    && colored.len() == 1
                    && *val == 1
                    && locked.len() == 1
                    && locked.get(domain).is_some_and(|n| *n == 1))
                .then_some(())?;
            }
        } else {
            (ids.len() == usize::from(amount)
                && paid["autoGainCards"].is_null()
                && !self.events.iter().any(|e| e["type"] == "energyGained"))
            .then_some(())?;
        }
        Some(taps)
    }
}

#[derive(Default)]
pub(super) struct Order {
    remaining: Vec<u16>,
    source: usize,
}

impl Order {
    pub(super) fn pending(&self) -> bool {
        !self.remaining.is_empty()
    }

    pub(super) fn choose(
        &mut self,
        session: &RiftboundSession<'_, TapeRng>,
        cards: &crate::CardMap,
        offer: &Offer,
        cursor: &mut Cursor,
        steps: &[Intent],
        (r, t): (&Value, &Value),
    ) -> Option<(SessionInput, usize)> {
        // 只在首次排序时消费源命令。两个原生排序投票之间可以有确认、选目标及付费。
        let first = !self.pending();
        let source = if first { cursor.pos } else { self.source };
        let cmd = steps.get(source)?;
        if cmd.kind() != "confirmOrder" || cmd.seat != offer.actor {
            return None;
        }
        let evidence = Evidence::new(cmd, r, t)?;
        if first {
            evidence.confirmed_order(cmd.order.len())?;
            self.remaining = cmd.order.iter().copied().collect::<Option<_>>()?;
            self.source = source;
        }
        let choice = if first
            && let [a, b] = self.remaining.as_slice()
            && a == b
            && let Some(choice) = placement::repeated(session, offer, &evidence, *a)
        {
            self.remaining.clear();
            choice
        } else if first
            && let Some(distinct) =
                w6_states::aura_granted_trigger_order(session, cards, offer, cmd, &evidence)
        {
            self.remaining = distinct;
            self.next(offer)?
        } else if offer.options.iter().any(|c| c.subject.is_none()) {
            self.next(&placement::departed(session, offer, &evidence)?)?
        } else if let [a, b] = self.remaining.as_slice()
            && first
            && a == b
        {
            let choice = placement::holds(session, offer, &evidence, *a, r)?;
            self.remaining.clear();
            choice
        } else {
            self.next(offer)?
        };
        if first {
            cursor.next();
        }
        Some((choice, source))
    }

    fn next(&mut self, offer: &Offer) -> Option<SessionInput> {
        // 同一来源有多个能力时实体号不足以区分。禁止拿第一个候选充当精确命中。
        if self.remaining.len() < 2
            || self.remaining.len() != offer.options.len()
            || offer.schema != ChoiceSchema::Option
            || !self.remaining.iter().enumerate().all(|(i, id)| {
                !self.remaining[..i].contains(id)
                    && offer
                        .options
                        .iter()
                        .any(|c| c.kind == 0x341 && c.subject == Some(*id))
            })
        {
            return None;
        }
        let id = self.remaining.pop()?;
        if self.remaining.len() == 1 {
            self.remaining.clear(); // 唯一剩余项由原生会话定案。
        }
        offer.pick(|c| c.subject == Some(id))
    }
}

pub(super) fn handles(offer: &Offer, cmd: &Intent) -> bool {
    cmd.kind() == "chooseTargets"
        && matches!(
            offer.phase,
            SessionPhase::Priority(
                PriorityPrompt::TriggerTarget(_) | PriorityPrompt::TriggerZone(_)
            )
        )
        && (offer.kind(0x278).is_some() && offer.kind(0x279).is_some()
            || offer.kind(0x270).is_some() && offer.kind(0x271).is_some())
}

pub(super) fn choose(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    cmd: &Intent,
    cursor: &mut Cursor,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let evidence = Evidence::new(cmd, r, t)?;
    let frame = evidence.target_frame()?;
    let context = session.public_prompt_context(q.actor)?;
    let resolve = |handle| {
        session
            .duel()
            .visible_choice_entity(q.actor, handle)
            .map(|v| v.entity.0)
    };
    if offer.actor != cmd.seat {
        return None;
    }
    let source = cmd.frame_card?;
    if let Some(handle) = context.source_handle {
        (resolve(handle)? == source).then_some(())?;
    } else {
        // 已离场的公开衍生物没有当前句柄。仅接受唯一待定项中保留的同一实体。
        let duel = session.duel();
        let mut eligible = duel.trigger_placement_options();
        let capture = duel.pending_triggers().get(eligible.next()?)?;
        (eligible.next().is_none()
            && capture.chooser == q.actor
            && capture.donor.entity.0 == source
            && capture.donor_definition == context.source_card_def?
            && capture
                .last_known
                .as_ref()
                .is_some_and(|known| known.entity == capture.donor))
        .then_some(())?;
    }
    if let Some(accept) = offer.kind(0x270) {
        // CR 403.1、403.2。显式选择了对象，先答应可选能力，再由同一条命令选实体。
        let [Some(target)] = cmd.targets.as_slice() else {
            return None;
        };
        if frame["purpose"] != "effect" || !evidence.command["payload"]["declined"].is_null() {
            return None;
        }
        let mut probe = session.clone();
        probe.submit(q.actor, q.request, &accept).ok()?;
        let SessionProgress::Choice(next) = probe.advance().ok()? else {
            return None;
        };
        let ballot = Offer::new(&probe, next).ok()?;
        return (next.actor == q.actor
            && ballot
                .options
                .iter()
                .any(|c| c.kind == 0x272 && c.subject == Some(*target)))
        .then_some(accept);
    }
    let target = cmd.frame_target?;
    if !context
        .already_selected_handles
        .into_iter()
        .filter_map(resolve)
        .any(|id| id == target)
    {
        return None;
    }
    let amount = session
        .observe(q.actor)?
        .candidates()?
        .iter()
        .find(|c| c.kind == 0x278)?
        .cost_ref;
    let taps = evidence.paid(frame, amount)?;
    let pay = match (cmd.targets.as_slice(), cmd.gains.as_slice()) {
        ([], [Some(card)]) => offer.pick(|c| c.kind == 0x2d9 && c.subject == Some(*card)),
        ([Some(first)], []) => offer.pick(|c| {
            c.kind == 0x2d8 && c.flags == taps && c.subject == Some(*first) && c.target.is_none()
        }),
        ([Some(first), Some(second)], []) => offer.pick(|c| {
            c.kind == 0x2d8
                && c.flags == taps
                && c.subject == Some(*first)
                && c.target == Some(*second)
        }),
        _ => None,
    }?;
    // 正式提交前核对实际回收序列，不能用另一枚同色符文代付。
    let deck = session.duel().zones().owned(q.actor, SeatZone::RuneDeck)?;
    let before = session.duel().world().members(deck)?;
    let mut probe = session.clone();
    probe.submit(q.actor, q.request, &pay).ok()?;
    let after = probe.duel().world().members(deck)?;
    if !after.starts_with(before)
        || !after[before.len()..]
            .iter()
            .map(|id| Some(id.0))
            .eq(cmd.targets.iter().copied())
    {
        return None;
    }
    cursor.next();
    Some(pay)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draw_branch_requires_an_actual_early_payment_for_the_announced_item() {
        let command = json!({"commandId":"q","issuedBy":"p","payload":{"cardInstanceId":"a","selectedOptionId":"draw"}});
        let frame = json!({"kind":"prompt","promptKind":"promptChoice","data":{"playerId":"p","cardInstanceId":"a","resume":{"sourceCardId":"a","resolutionScope":{"lifecycle":{"item":{"itemId":"i","chainId":"c"}}}}}});
        let mut span = [
            json!({"commandId":"q","type":"promptChoiceConfirmed","payload":{"selectedOptionId":"draw","cardInstanceId":"a","playerId":"p"}}),
            json!({"commandId":"q","type":"cardDestroyed","payload":{"controllerIdAtDestroy":"p","cardInstanceId":"g","isIndicator":true}}),
            json!({"commandId":"q","type":"energyGained","payload":{"playerId":"p","colored":{"universal":1},"generic":0}}),
            json!({"commandId":"q","type":"costPaid","payload":{"playerId":"p","cardInstanceId":"a","autoGainCards":["g"]}}),
            json!({"commandId":"q","type":"resolutionItemConfirmed","payload":{"itemId":"i","chainId":"c"}}),
            json!({"commandId":"q","type":"reactionWindowEntryAdded","payload":{"sourcePlayer":"p","sourceCardId":"a"}}),
        ];
        let check = |span: &[Value]| {
            draw_receipt(&prompts::Prompt {
                command: &command,
                frame: &frame,
                span,
            })
        };
        assert_eq!(check(&span), Some(()));
        span.swap(3, 5);
        assert_eq!(check(&span), None);
        span.swap(3, 5);
        span[3]["payload"]["autoGainCards"] = json!(["other"]);
        assert_eq!(check(&span), None);
    }

    fn order_offer(subjects: &[u16]) -> Offer {
        Offer {
            actor: 0,
            phase: SessionPhase::TriggerOrder,
            schema: ChoiceSchema::Option,
            main: false,
            options: subjects
                .iter()
                .map(|&subject| Candidate {
                    kind: 0x341,
                    subject: Some(subject),
                    target: None,
                    aux: 0,
                    flags: 0,
                })
                .collect(),
        }
    }

    #[test]
    fn resolution_order_survives_interleaved_finalization() {
        let mut order = Order {
            remaining: vec![2, 0, 4],
            source: 12,
        };
        assert_eq!(
            order.next(&order_offer(&[0, 4, 2])),
            Some(SessionInput::Option(1))
        );
        assert!(order.pending());
        assert_eq!(order.next(&order_offer(&[0, 7])), None);
        assert_eq!(
            order.next(&order_offer(&[2, 0])),
            Some(SessionInput::Option(1))
        );
        assert!(!order.pending());
        order.remaining = vec![2, 2];
        assert_eq!(order.next(&order_offer(&[2, 2])), None);
    }

    #[test]
    fn trigger_order_requires_a_full_permutation_for_the_right_actor() {
        let command = json!({"issuedBy":"actor","payload":{"orderedIds":["x","y"]}});
        let before = [json!({"type":"triggerOrderingOpened","payload":{
            "playerId":"actor", "triggers":[{"id":"y","sourceCardId":"a"},{"id":"x","sourceCardId":"b"}]
        }})];
        let confirmed = json!({"type":"triggerOrderingConfirmed","payload":{
            "playerId":"actor","orderedTriggerIds":["x","y"]
        }});
        let mut events = [
            confirmed,
            json!({"type":"triggerOrderingReactionOrderCommitted",
            "payload":{"orderedItemIds":["x","y"]}}),
        ];
        let check = |events: &[Value]| {
            Evidence {
                command: &command,
                before: &before,
                events,
            }
            .confirmed_order(2)
        };
        assert_eq!(check(&events), Some(()));
        events[1]["payload"]["orderedItemIds"] = json!(["y", "x"]);
        assert_eq!(check(&events), None);
        events[1] = json!({"type":"combatDeclarationStarted","payload":{"pending":[
            {"entryId":"y","sourcePlayer":"actor","sourceCardId":"a"},
            {"entryId":"x","sourcePlayer":"actor","sourceCardId":"b"}
        ]}});
        assert_eq!(check(&events), Some(()));
        events[0]["payload"]["playerId"] = json!("opponent");
        assert_eq!(check(&events), None);
    }

    #[test]
    fn chosen_trigger_target_must_belong_to_the_confirmed_frame() {
        let command = json!({"issuedBy":"actor","payload":{"frameId":"f","targetIds":["x"]}});
        let before = [json!({"type":"pausedFramePushed","payload":{"frame":{
            "kind":"targeting","frameId":"f","operatingPlayerId":"actor","candidateSet":["x","y"]
        }}})];
        let mut events = [
            json!({"type":"targetsChosen","payload":{"frameId":"f","by":"actor","targetIds":["x"]}}),
        ];
        let valid = |events: &[Value]| {
            Evidence {
                command: &command,
                before: &before,
                events,
            }
            .target_frame()
            .is_some()
        };
        assert!(valid(&events));
        events[0]["payload"]["targetIds"] = json!(["y"]);
        assert!(!valid(&events));
        events[0]["payload"]["targetIds"] = json!(["x"]);
        events[0]["payload"]["frameId"] = json!("stale");
        assert!(!valid(&events));
    }

    #[test]
    fn deflect_requires_payment_for_the_exact_target_and_rune() {
        let command = json!({"issuedBy":"actor","payload":{"targetIds":["r"]}});
        let frame = json!({"purpose":"runeCost","pendingCommandType":"spellShield",
            "pendingCommandPayload":{"shieldTargetId":"t","priorTargetIds":["t"],"shieldCost":1}});
        let mut events = [
            json!({"type":"runeFlipToggled","payload":{"playerId":"actor","cardInstanceId":"r","flipped":true,"coloredDelta":1}}),
            json!({"type":"runeReclaimed","payload":{"playerId":"actor","cardInstanceIds":["r"]}}),
            json!({"type":"costPaid","payload":{"playerId":"actor","purpose":"spellShield","cardInstanceId":"t"}}),
        ];
        let check = |command: &Value, events: &[Value], amount| {
            Evidence {
                command,
                before: &[],
                events,
            }
            .paid(&frame, amount)
        };
        assert_eq!(check(&command, &events, 1), Some(0));
        assert_eq!(check(&command, &events, 2), None);
        let decline = json!({"issuedBy":"actor","payload":{"declined":true,"targetIds":[]}});
        assert_eq!(
            check(&decline, &[json!({"type":"resolutionItemConfirmed"})], 1),
            None
        );
        events[2]["payload"]["cardInstanceId"] = json!("other");
        assert_eq!(check(&command, &events, 1), None);
        events[2]["payload"]["cardInstanceId"] = json!("t");
        events[2]["payload"]["autoGainCards"] = json!(["resource"]);
        assert_eq!(check(&command, &events, 1), None);
        events[2]["payload"]["autoGainCards"] = Value::Null;
        let mut tapped = events.to_vec();
        tapped.push(json!({"type":"runeTapToggled"}));
        assert_eq!(check(&command, &tapped, 1), None);
        events[1]["payload"]["cardInstanceIds"] = json!(["other"]);
        assert_eq!(check(&command, &events, 1), None);
    }
}
