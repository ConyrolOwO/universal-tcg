//! 同一源提示可对应尚待提交的投票，也可能只是原生已完成步骤的回执。
//! 原始身份只在绑定当前帧时使用。导出仍只保留命令摘要和原生选择。
use super::*;
use tcg_riftbound::{
    duel::{InstructedUnitStep, Item, SELECT_INSTRUCTED_UNIT},
    setup::SeatZone,
};

const ORDER_TRIGGER: u16 = 0x341;
const DECLINE_INSTRUCTED_UNIT: u16 = 0x2b2;

pub(super) struct Prompt<'a> {
    pub(super) command: &'a Value,
    pub(super) frame: &'a Value,
    pub(super) span: &'a [Value],
}

impl<'a> Prompt<'a> {
    pub(super) fn read(c: &Intent, r: &'a Value, t: &'a Value) -> Option<Self> {
        let command = &t["commands"][c.source.command_index];
        let frame_id = command["payload"]["frameId"].as_str()?;
        let [first, last] = c.source.source_event_seq_range;
        let events = r["events"].as_array()?;
        let frame = events.get(..first)?.iter().rev().find(|e| {
            e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == frame_id
        })?;
        Some(Self {
            command,
            frame: &frame["payload"]["frame"],
            span: events.get(first..=last)?,
        })
    }

    pub(super) fn event(&self, kind: &str) -> Option<&'a Value> {
        let mut matching = self
            .span
            .iter()
            .filter(|e| e["type"] == kind && e["commandId"] == self.command["commandId"]);
        let event = matching.next()?;
        matching.next().is_none().then_some(&event["payload"])
    }

    // CR 355.3 与 Radiance FAQ。模式在定案时选择，不能用是否已有增益推断模式。
    fn riven_flag(&self) -> Option<u16> {
        let player = self.command["issuedBy"].as_str()?;
        let p = &self.command["payload"];
        let card = p["cardInstanceId"].as_str()?;
        let mode = p["selectedOptionId"].as_str()?;
        let flag = match mode {
            "boon" => 1,
            "stun" => 2,
            "active" => 3,
            _ => return None,
        };
        let data = &self.frame["data"];
        let answer = self.event("promptChoiceConfirmed")?;
        let receipt = if let Some(tag) = self.event("tagGranted") {
            tag["targetUnitId"] == card
                && tag["sourcePlayerId"] == player
                && tag["tag"] == format!("_rivenMode:{mode}")
        } else {
            // 眩晕还有独立的目标投票。此时只提交模式，不消费下一条选目标命令。
            let target = &self.event("pausedFramePushed")?["frame"];
            let item = data["resume"]["resolutionScope"]["lifecycle"]["item"]["itemId"].as_str()?;
            mode == "stun"
                && target["kind"] == "targeting"
                && target["operatingPlayerId"] == player
                && target["resume"]["sourceCardId"] == card
                && target["resume"]["resolutionScope"]["lifecycle"]["item"]["itemId"] == item
                && target["minSelections"] == 1
                && target["maxSelections"] == 1
        };
        (self.frame["kind"] == "prompt"
            && self.frame["promptKind"] == "promptChoice"
            && data["playerId"] == player
            && data["cardInstanceId"] == card
            && data["options"].as_array()?.iter().any(|o| o["id"] == mode)
            && answer["cardInstanceId"] == card
            && answer["playerId"] == player
            && answer["effectIndex"] == p["effectIndex"]
            && answer["selectedOptionId"] == mode
            && receipt)
            .then_some(flag)
    }

    fn empty_reveal(&self) -> Option<(&[Value], &str)> {
        let who = self.command["issuedBy"].as_str()?;
        let answer = self.event("targetsChosen")?;
        let f = self.frame;
        let item = &f["resume"]["resolutionScope"]["lifecycle"]["item"];
        let display = f["displaySet"].as_array()?.as_slice();
        let item_id = item["itemId"].as_str()?;
        (f["kind"] == "targeting"
            && f["operatingPlayerId"] == who
            && f["resume"]["sourcePlayer"] == who
            && f["displayVisibility"] == "reveal"
            && f["minSelections"] == 0
            && self.command["payload"]["targetIds"].as_array()?.is_empty()
            && answer["targetIds"].as_array()?.is_empty()
            && answer["frameId"] == f["frameId"]
            && answer["by"] == who
            && !self.span.iter().any(|e| {
                matches!(
                    e["type"].as_str(),
                    Some("costPaid" | "cardMoved" | "cardPlayed")
                )
            }))
        .then_some((display, item_id))
    }

    fn declined(&self) -> Option<()> {
        let (display, item) = self.empty_reveal()?;
        let [a, b] = display else { return None };
        let who = &self.command["issuedBy"];
        let returned = self.event("cardsReclaimed")?;
        let ids = returned["cardInstanceIds"].as_array()?;
        let settled = self.event("resolutionItemSettled")?;
        (self.frame["maxSelections"] == 1
            && a.is_string()
            && b.is_string()
            && a != b
            && returned["playerId"] == *who
            && returned["fromZone"] == "mainDeck"
            && returned["position"] == -1
            && ids.len() == 2
            && ids.contains(a)
            && ids.contains(b)
            && settled["itemId"] == item
            && settled["sourceCardId"] == self.frame["resume"]["sourceCardId"]
            && settled["sourcePlayer"] == *who
            && settled["outcome"] == "resolved")
            .then_some(())
    }

    // 一张牌的公开展示没有可选项。只有立即获得能量并重新打开同一
    // 结算项的两张牌选择时才能折回。真正的选择仍由下一条命令完成。
    fn immediate_reveal(&self, next: &Value) -> Option<usize> {
        let (display, item) = self.empty_reveal()?;
        let [one] = display else { return None };
        let who = &self.command["issuedBy"];
        let gain = self.event("energyGained")?;
        let follow = &self.event("pausedFramePushed")?["frame"];
        let both = follow["displaySet"].as_array()?;
        let index = both.iter().position(|v| v == one)?;
        (self.frame["maxSelections"] == 0
            && self.frame["candidateSet"].as_array()?.is_empty()
            && gain["playerId"] == *who
            && gain["generic"] == 2
            && gain["colored"].as_object()?.is_empty()
            && follow["kind"] == "targeting"
            && follow["displayVisibility"] == "reveal"
            && follow["minSelections"] == 0
            && follow["maxSelections"] == 1
            && follow["operatingPlayerId"] == *who
            && follow["resume"]["sourceCardId"] == self.frame["resume"]["sourceCardId"]
            && follow["resume"]["resolutionScope"]["lifecycle"]["item"]["itemId"] == item
            && both.len() == 2
            && both[0] != both[1]
            && next["type"] == "chooseTargets"
            && next["issuedBy"] == *who
            && next["payload"]["frameId"] == follow["frameId"])
            .then_some(index)
    }
}

pub(super) fn card_is(s: &RiftboundSession<'_, TapeRng>, id: u16, slug: &str) -> bool {
    let duel = s.duel();
    let pack = duel.pack();
    duel.world()
        .entity(tcg_core::EntityId(id))
        .is_some_and(|entity| {
            let card = &pack.cards[entity.definition.0 as usize];
            pack.strings[card.card_id.to_native() as usize].as_str() == slug
        })
}

fn riven_mode(
    s: &RiftboundSession<'_, TapeRng>,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<(u16, u16)> {
    let card = c.card?;
    if c.kind() != "confirmPromptChoice" || !card_is(s, card, "riftbound:riven-broken-blade") {
        return None;
    }
    let mode = Prompt::read(c, r, t)?.riven_flag()?;
    let def = s
        .duel()
        .world()
        .entity(tcg_core::EntityId(card))?
        .definition;
    let slots = &s.duel().pack().cards[def.0 as usize].slots;
    if slots.len.to_native() != 3 {
        return None;
    }
    // trigger_action.flags 是全包槽号加一，不能把显示顺序当作投票下标。
    let start = u16::try_from(slots.start.to_native()).ok()?;
    Some((card, start.checked_add(mode)?))
}

fn instructed<'a>(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    c: &Intent,
    r: &'a Value,
    t: &'a Value,
) -> Option<(Prompt<'a>, [u16; 2])> {
    if c.kind() != "chooseTargets"
        || o.actor != c.seat
        || !c.targets.is_empty()
        || c.dest.is_some()
        || c.tap != 0
        || !c.recycle.is_empty()
        || !matches!(
            o.phase,
            SessionPhase::Priority(PriorityPrompt::InstructedUnit {
                step: InstructedUnitStep::Card,
                ..
            })
        )
    {
        return None;
    }
    let prompt = Prompt::read(c, r, t)?;
    let duel = s.duel();
    let actor = SeatId::new(c.seat)?;
    let ctx = s.public_prompt_context(actor)?;
    let source = duel.visible_choice_entity(actor, ctx.source_handle?)?;
    let setup = r["events"]
        .as_array()?
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?;
    let player = &setup["payload"]["snapshot"]["players"][prompt.command["issuedBy"].as_str()?];
    let legend = player["legendCard"]["id"].as_str()?;
    if prompt.frame["resume"]["sourceCardId"] != legend
        || !card_is(s, source.entity.0, "riftbound:void-burrower")
        || duel
            .world()
            .members(duel.zones().owned(actor, SeatZone::Legend)?)?
            != [source.entity]
    {
        return None;
    }
    let deck = duel
        .world()
        .members(duel.zones().owned(actor, SeatZone::Deck)?)?;
    let top = [deck.first()?.0, deck.get(1)?.0];
    o.options
        .iter()
        .all(|a| {
            (a.kind == SELECT_INSTRUCTED_UNIT && a.subject.is_some_and(|id| top.contains(&id)))
                || a.kind == DECLINE_INSTRUCTED_UNIT
        })
        .then_some((prompt, top))
}

pub(super) fn folded(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    ) && matches!(
        s.duel().turn().priority().window(),
        Window::SpellPriority(_)
    ) && let Some((id, flag)) = riven_mode(s, c, r, t)
        && let Some(item) = s.duel().turn().priority().chain().last()
        && let Item::Trigger { prepared, .. } = &item.payload
    {
        return item.controller.index() == c.seat
            && prepared.capture.donor.entity.0 == id
            && prepared.capture.slot + 1 == u32::from(flag);
    }
    if let Some(display) = &c.reveal
        && let Some((prompt, top)) = instructed(s, o, c, r, t)
        && *display == top
        && let Some(i) = prompt.immediate_reveal(&t["commands"][c.i() + 1])
    {
        return card_is(s, top[i], "riftbound:undertitan");
    }
    false
}

pub(super) fn choose(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if o.actor != c.seat || o.schema != ChoiceSchema::Option {
        return None;
    }
    if o.phase == SessionPhase::TriggerOrder {
        let (card, flag) = riven_mode(s, c, r, t)?;
        return o.pick(|a| a.kind == ORDER_TRIGGER && a.subject == Some(card) && a.flags == flag);
    }
    if c.reclaimed.len() == 2 {
        let (prompt, top) = instructed(s, o, c, r, t)?;
        prompt.declined()?;
        if top.iter().all(|id| c.reclaimed.contains(id)) {
            return o.kind(DECLINE_INSTRUCTED_UNIT);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rb_bridge_009_riven_binds_mode_and_source_not_ballot_position() {
        for (mode, flag) in [("boon", 1), ("stun", 2), ("active", 3)] {
            let command = json!({"issuedBy":"a","commandId":"c","payload":{
                "cardInstanceId":"unit","selectedOptionId":mode,"effectIndex":0
            }});
            let frame = json!({"kind":"prompt","promptKind":"promptChoice","data":{
                "playerId":"a","cardInstanceId":"unit","options":[{"id":mode}]
            }});
            let mut span = [
                json!({"commandId":"c","type":"promptChoiceConfirmed","payload":{
                    "playerId":"a","cardInstanceId":"unit","selectedOptionId":mode,"effectIndex":0
                }}),
                json!({"commandId":"c","type":"tagGranted","payload":{
                    "targetUnitId":"unit","sourcePlayerId":"a","tag":format!("_rivenMode:{mode}")
                }}),
            ];
            let read = |span: &[Value]| {
                Prompt {
                    command: &command,
                    frame: &frame,
                    span,
                }
                .riven_flag()
            };
            assert_eq!(read(&span), Some(flag));
            span[1]["payload"]["targetUnitId"] = json!("other");
            assert_eq!(read(&span), None);
            span[1]["payload"]["targetUnitId"] = json!("unit");
            span[0]["payload"]["selectedOptionId"] = json!("invalid");
            assert_eq!(read(&span), None);
        }
    }

    fn reveal_frame(display: &[&str], max: u8) -> Value {
        json!({"frameId":"f","kind":"targeting","operatingPlayerId":"a",
            "displayVisibility":"reveal","minSelections":0,"maxSelections":max,
            "displaySet":display,"candidateSet":[],"resume":{"sourcePlayer":"a",
                "sourceCardId":"legend","resolutionScope":{"lifecycle":{"item":{"itemId":"item"}}}}})
    }

    fn empty_answer() -> (Value, Value) {
        (
            json!({"commandId":"c","issuedBy":"a","payload":{"frameId":"f","targetIds":[]}}),
            json!({"commandId":"c","type":"targetsChosen","payload":{"frameId":"f","targetIds":[],"by":"a"}}),
        )
    }

    #[test]
    fn rb_bridge_010_decline_requires_same_item_and_exact_recycle_set() {
        let (command, answer) = empty_answer();
        let frame = reveal_frame(&["x", "y"], 1);
        let mut span = [
            answer,
            json!({"commandId":"c","type":"cardsReclaimed","payload":{
                "playerId":"a","cardInstanceIds":["y","x"],"fromZone":"mainDeck","position":-1
            }}),
            json!({"commandId":"c","type":"resolutionItemSettled","payload":{
                "sourcePlayer":"a","sourceCardId":"legend","itemId":"item","outcome":"resolved"
            }}),
        ];
        let read = |span: &[Value]| {
            Prompt {
                command: &command,
                frame: &frame,
                span,
            }
            .declined()
        };
        assert_eq!(read(&span), Some(()));
        span[1]["payload"]["cardInstanceIds"] = json!(["x", "x"]);
        assert_eq!(read(&span), None);
        span[1]["payload"]["cardInstanceIds"] = json!(["x", "y"]);
        span[2]["payload"]["itemId"] = json!("unrelated");
        assert_eq!(read(&span), None);
    }

    #[test]
    fn rb_bridge_011_immediate_reveal_must_reopen_the_same_choice() {
        let (command, answer) = empty_answer();
        let frame = reveal_frame(&["x"], 0);
        let mut next_frame = reveal_frame(&["y", "x"], 1);
        next_frame["frameId"] = json!("next");
        let mut next = json!({"type":"chooseTargets","issuedBy":"a","payload":{"frameId":"next"}});
        let span = [
            answer,
            json!({"commandId":"c","type":"energyGained","payload":{"generic":2,"colored":{},"playerId":"a"}}),
            json!({"commandId":"c","type":"pausedFramePushed","payload":{"frame":next_frame}}),
        ];
        let prompt = Prompt {
            command: &command,
            frame: &frame,
            span: &span,
        };
        assert_eq!(prompt.immediate_reveal(&next), Some(1));
        next["payload"]["frameId"] = json!("wrong");
        assert_eq!(prompt.immediate_reveal(&next), None);
    }
}
