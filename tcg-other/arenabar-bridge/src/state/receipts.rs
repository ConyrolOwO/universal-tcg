//! 对齐原子结算与逐次确认。只消化有完整事件凭据的确认，不消化后续优先权。
use serde_json::Value;
use tcg_core::{EntityId, SeatId, random::RngSource};
use tcg_riftbound::{duel::RiftboundSession, setup::SeatZone};

use super::{Frame, Place, State, Unit};
use crate::intent::Intent;

struct Record<'a> {
    command: &'a Value,
    events: &'a [Value],
    frame: &'a Frame,
}

fn single<'a>(events: &'a [Value], kind: &str) -> Option<&'a Value> {
    let mut iter = events.iter().filter(|e| e["type"] == kind);
    let event = iter.next()?;
    iter.next().is_none().then_some(&event["payload"])
}

impl<'a> Record<'a> {
    fn event(&self, kind: &str) -> Option<&'a Value> {
        single(self.events, kind)
    }

    fn settled(&self, effect: &Value) -> bool {
        // 同一条链还可能带有其他独立触发，必须按结算项关联。
        self.events
            .iter()
            .filter(|e| {
                let p = &e["payload"];
                e["type"] == "resolutionItemSettled"
                    && p["chainId"] == effect["chainId"]
                    && p["itemId"] == effect["itemId"]
                    && p["sourceCardId"] == effect["sourceAbilityRef"]["cardInstanceId"]
                    && p["sourcePlayer"] == self.command["issuedBy"]
            })
            .count()
            == 1
    }

    /// 要求上一条命令产生的提示、当前命令、选择回执和关闭事件指向同一帧。
    fn prompt(&self, previous: &Self) -> Option<&'a Value> {
        let payload = &self.command["payload"];
        let actor = self.command["issuedBy"].as_str()?;
        let id = payload["frameId"].as_str()?;
        let pushed = &previous.event("pausedFramePushed")?["frame"];
        let chosen = self.event("targetsChosen")?;
        (self.command["type"] == "chooseTargets"
            && pushed["kind"] == "targeting"
            && pushed["frameId"] == id
            && pushed["operatingPlayerId"] == actor
            && chosen["frameId"] == id
            && chosen["by"] == actor
            && chosen["targetIds"].is_array()
            && chosen["targetIds"] == payload["targetIds"]
            && self
                .events
                .iter()
                .any(|e| e["type"] == "pausedFramePopped" && e["payload"]["frameId"] == id))
        .then_some(pushed)
    }

    /// CR 185.2.a、355.2。两次独立落位，共用同一效果及结算项。
    fn base_token(
        &self,
        previous: &Self,
        seat: u8,
        ordinal: u64,
    ) -> Option<(&'a Value, &'a str, Unit)> {
        let prompt = self.prompt(previous)?;
        let actor = &self.command["issuedBy"];
        let spawn = self.event("indicatorSpawned")?;
        let effect = self.event("effectResolved")?;
        let source = prompt["resume"]["sourceCardId"].as_str()?;
        if prompt["purpose"] != "placement"
            || prompt["placementSequence"]["current"] != ordinal
            || prompt["placementSequence"]["total"] != 2
            || prompt["placementTemplateId"].as_str()? != spawn["templateId"]
            || prompt["minSelections"] != 0
            || prompt["maxSelections"] != 0
            || !self.command["payload"]["targetIds"].as_array()?.is_empty()
            || self.command["payload"]["targetLocation"]["zone"] != "base"
            || spawn["ownerId"] != *actor
            || spawn["toZone"] != "unitArea"
            || effect["sourceAbilityRef"]["cardInstanceId"] != source
            || effect["chainId"] != prompt["resume"]["chainId"].as_str()?
            || !effect["itemId"].is_string()
            || self.events.iter().any(|e| e["type"] == "costPaid")
        {
            return None;
        }
        let unit = added_unit(previous.frame, self.frame, seat, false)?;
        (unit.place == Place::Base(seat)).then_some((
            effect,
            spawn["cardInstanceId"].as_str()?,
            unit,
        ))
    }

    /// 验证实际揭示的单张副本。只有无选择的确认或唯一强制选项可以自动对齐。
    fn reveal(&self, previous: &Self) -> Option<&'a Value> {
        let prompt = self.prompt(previous)?;
        let actor = &self.command["issuedBy"];
        let reveal = previous.event("cardsRevealed")?;
        let shown = &reveal["cardInstanceIds"];
        let targets = &self.command["payload"]["targetIds"];
        if previous.command["issuedBy"] != *actor
            || reveal["playerId"] != *actor
            || prompt["purpose"] != "effect"
            || prompt["displayVisibility"] != "reveal"
            || prompt["displaySet"] != *shown
            || shown.as_array()?.len() != 1
            || !shown[0].is_string()
            || !self.command["payload"]["targetLocation"].is_null()
            || prompt["minSelections"] != prompt["maxSelections"]
        {
            return None;
        }
        match prompt["minSelections"].as_u64()? {
            0 if targets.as_array()?.is_empty() => Some(prompt),
            1 if targets == shown && prompt["candidateSet"] == *shown => Some(prompt),
            _ => None,
        }
    }

    /// CR 425.1.a.2、437.1。揭示本身不移动牌，下一条命令才把相同副本移入手牌。
    fn drew_revealed(&self, prompt: &Value, previous: &Self, seat: u8) -> Option<()> {
        let actor = &self.command["issuedBy"];
        let shown = &prompt["displaySet"];
        let finished = self.event("resolutionItemSettled")?;
        if finished["sourceCardId"] != prompt["resume"]["sourceCardId"].as_str()?
            || finished["chainId"] != prompt["resume"]["chainId"].as_str()?
            || finished["sourcePlayer"] != *actor
            || self.events.iter().any(|e| e["type"] == "costPaid")
        {
            return None;
        }
        let transfer = match (self.event("cardsDrawn"), self.event("cardMoved")) {
            (Some(draw), None) => draw["playerId"] == *actor && draw["cardInstanceIds"] == *shown,
            (None, Some(moved)) => {
                moved["playerId"] == *actor
                    && moved["cardInstanceId"] == shown[0]
                    && moved["fromZone"] == "mainDeck"
                    && moved["toZone"] == "hand"
            }
            _ => false,
        };
        let mut expected = previous.frame.clone();
        expected.hands[seat as usize] += 1;
        (transfer && expected == *self.frame).then_some(())
    }

    /// CR 832.1.c.2。亮出对象已在上一条选择完毕，亮出的牌仍在手中。
    fn played_after_showing(
        &self,
        prompt: &Value,
        previous: &Self,
        play: &Self,
        seat: u8,
    ) -> Option<Unit> {
        let actor = &self.command["issuedBy"];
        let source = play.command["payload"]["cardInstanceId"].as_str()?;
        let paid = self.event("costPaid")?;
        let played = self.event("cardPlayed")?;
        if play.command["type"] != "playCard"
            || play.command["issuedBy"] != *actor
            || prompt["resume"]["sourceCardId"] != source
            || prompt["maxSelections"] != 0
            || previous.command["payload"]["targetIds"] != prompt["displaySet"]
            || paid["cardInstanceId"] != source
            || paid["playerId"] != *actor
            || played["playerId"] != *actor
            || played["cardInstanceId"] != source
            || played["fromZone"] != "hand"
            || !matches!(played["toZone"].as_str(), Some("unitArea" | "battlefield"))
            || played["targetLocation"] != play.command["payload"]["targetLocation"]
        {
            return None;
        }
        added_unit(previous.frame, self.frame, seat, true)
    }
}

/// 使用与完整帧相同的单位多重集，逐次证明只有指定席位的一次入场。
fn added_unit(before: &Frame, after: &Frame, seat: u8, from_hand: bool) -> Option<Unit> {
    if after.units.len() != before.units.len() + 1 {
        return None;
    }
    let mut expected = before.clone();
    if from_hand {
        let count = &mut expected.hands[seat as usize];
        *count = count.checked_sub(1)?;
    }
    let index = before
        .units
        .iter()
        .zip(&after.units)
        .position(|(a, b)| a != b)
        .unwrap_or(before.units.len());
    let unit = after.units[index];
    expected.units.insert(index, unit);
    (unit.controller == seat && expected == *after).then_some(unit)
}

impl State {
    pub(crate) fn receipts<R: RngSource + Clone>(
        &self,
        replay: &Value,
        summary: &Value,
        steps: &[Intent],
        pos: usize,
        session: &RiftboundSession<'_, R>,
    ) -> Option<usize> {
        let current = steps.get(pos)?;
        if current.kind() != "chooseTargets" {
            return None;
        }
        let record = |idx: usize| {
            let step = steps.get(idx)?;
            let point = self.0.get(step.i())?;
            let command = summary["commands"].get(step.i())?;
            let id = command["commandId"].as_str()?;
            let [first, last] = step.source.source_event_seq_range;
            let events = replay["events"].as_array()?.get(first..=last)?;
            (point.error.is_none()
                && step.source.command_index == step.i()
                && events.iter().all(|e| e["commandId"] == id))
            .then_some(Record {
                command,
                events,
                frame: &point.frame,
            })
        };
        let prev = steps.get(pos.checked_sub(1)?)?;
        let before = record(pos - 1)?;
        let ack = record(pos)?;
        let seat = current.seat;
        if current.i() != prev.i() + 1 {
            return None;
        }
        if prev.kind() == "passReactionFocus" && current.base_spawn {
            let next = steps.get(pos + 1)?;
            if !next.base_spawn || next.i() != current.i() + 1 || next.seat != seat {
                return None;
            }
            let second = record(pos + 1)?;
            let (first_effect, a, unit) = ack.base_token(&before, seat, 1)?;
            let (second_effect, b, other) = second.base_token(&ack, seat, 2)?;
            return (first_effect == second_effect
                && second.settled(first_effect)
                && a != b
                && unit == other
                && self.diff(next.i(), session).is_none())
            .then_some(2);
        }
        if prev.kind() != "chooseTargets"
            || prev.seat != seat
            || current.dest.is_some()
            || !current.recycle.is_empty()
            || !current.gains.is_empty()
        {
            return None;
        }
        let shown = prev.revealed?;
        let prompt = ack.reveal(&before)?;
        let duel = session.duel();
        let world = duel.world();
        let hand = duel.zones().owned(SeatId::new(seat)?, SeatZone::Hand)?;
        if world.locate(EntityId(shown))?.zone != hand || self.diff(current.i(), session).is_some()
        {
            return None;
        }
        if ack.drew_revealed(prompt, &before, seat).is_some() {
            return Some(1);
        }
        let play = steps.get(pos.checked_sub(2)?)?;
        if play.i() + 1 != prev.i() || prev.targets != [Some(shown)] {
            return None;
        }
        let unit = ack.played_after_showing(prompt, &before, &record(pos - 2)?, seat)?;
        let card = EntityId(play.card?);
        let state = world.entity(card)?;
        let destination = world.locate(card)?.zone;
        (state.definition.0 == unit.definition
            && state.controller.index() == seat
            && play.dest == Some(u16::from(destination.0)))
        .then_some(1)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn rb_bridge_012_requires_each_increment_and_its_own_settlement() {
        let unit = Unit {
            place: Place::Base(0),
            controller: 0,
            definition: 7,
        };
        let mut middle = Frame::default();
        middle.units.push(unit);
        let mut end = middle.clone();
        end.units.push(unit);
        assert_eq!(added_unit(&middle, &end, 0, false), Some(unit));
        assert!(added_unit(&Frame::default(), &end, 0, false).is_none());
        end.scores[1] += 1;
        assert!(added_unit(&middle, &end, 0, false).is_none());
        let command = json!({"issuedBy":"a"});
        let events = json!([
            {"type":"resolutionItemSettled","payload":{"chainId":"c","itemId":"x","sourceCardId":"s","sourcePlayer":"a"}},
            {"type":"resolutionItemSettled","payload":{"chainId":"c","itemId":"y","sourceCardId":"t","sourcePlayer":"a"}}
        ]);
        let receipt = Record {
            command: &command,
            events: events.as_array().unwrap(),
            frame: &end,
        };
        let mut effect =
            json!({"chainId":"c","itemId":"x","sourceAbilityRef":{"cardInstanceId":"s"}});
        assert!(receipt.settled(&effect));
        effect["itemId"] = json!("y");
        assert!(!receipt.settled(&effect));
    }

    #[test]
    fn rb_bridge_013_reveal_only_accepts_the_displayed_copy_and_exact_draw_delta() {
        let source = json!({"issuedBy":"a"});
        let command =
            json!({"issuedBy":"a","type":"chooseTargets","payload":{"frameId":"f","targetIds":[]}});
        let prior = json!([
            {"type":"cardsRevealed","payload":{"playerId":"a","cardInstanceIds":["one"]}},
            {"type":"pausedFramePushed","payload":{"frame":{
                "frameId":"f","kind":"targeting","purpose":"effect","operatingPlayerId":"a",
                "displayVisibility":"reveal","displaySet":["one"],"minSelections":0,"maxSelections":0,
                "resume":{"sourceCardId":"source","chainId":"chain"}
            }}}
        ]);
        let events = json!([
            {"type":"targetsChosen","payload":{"frameId":"f","by":"a","targetIds":[]}},
            {"type":"pausedFramePopped","payload":{"frameId":"f"}},
            {"type":"cardsDrawn","payload":{"playerId":"a","cardInstanceIds":["one"]}},
            {"type":"resolutionItemSettled","payload":{"sourcePlayer":"a","sourceCardId":"source","chainId":"chain"}}
        ]);
        let before = Frame::default();
        let after = Frame {
            hands: [1, 0],
            ..Frame::default()
        };
        let prev = Record {
            command: &source,
            events: prior.as_array().unwrap(),
            frame: &before,
        };
        let valid = |events: &Value, frame: &Frame| {
            let ack = Record {
                command: &command,
                events: events.as_array().unwrap(),
                frame,
            };
            ack.reveal(&prev)
                .and_then(|prompt| ack.drew_revealed(prompt, &prev, 0))
                .is_some()
        };
        assert!(valid(&events, &after));
        let mut changed = events.clone();
        changed[2]["payload"]["cardInstanceIds"][0] = json!("another");
        assert!(!valid(&changed, &after));
        changed = events.clone();
        changed[0]["payload"]["frameId"] = json!("unrelated");
        assert!(!valid(&changed, &after));
        assert!(!valid(
            &events,
            &Frame {
                scores: [1, 0],
                ..after
            }
        ));
    }

    #[test]
    fn rb_bridge_014_showing_a_card_does_not_play_that_card() {
        let play = json!({"issuedBy":"a","type":"playCard","payload":{"cardInstanceId":"unit","targetLocation":{"zone":"base"}}});
        let choice = json!({"issuedBy":"a","payload":{"targetIds":["shown"]}});
        let ack = json!({"issuedBy":"a"});
        let events = json!([
            {"type":"costPaid","payload":{"playerId":"a","cardInstanceId":"unit"}},
            {"type":"cardPlayed","payload":{"playerId":"a","cardInstanceId":"unit","fromZone":"hand","toZone":"unitArea","targetLocation":{"zone":"base"}}}
        ]);
        let mut prompt =
            json!({"displaySet":["shown"],"resume":{"sourceCardId":"unit"},"maxSelections":0});
        let before = Frame {
            hands: [2, 0],
            ..Frame::default()
        };
        let after = Frame {
            hands: [1, 0],
            units: vec![Unit {
                controller: 0,
                definition: 8,
                place: Place::Base(0),
            }],
            ..Frame::default()
        };
        let opening = Record {
            command: &play,
            events: &[],
            frame: &before,
        };
        let prev = Record {
            command: &choice,
            events: &[],
            frame: &before,
        };
        let receipt = Record {
            command: &ack,
            events: events.as_array().unwrap(),
            frame: &after,
        };
        assert!(
            receipt
                .played_after_showing(&prompt, &prev, &opening, 0)
                .is_some()
        );
        prompt["displaySet"] = json!(["unit"]);
        assert!(
            receipt
                .played_after_showing(&prompt, &prev, &opening, 0)
                .is_none()
        );
    }
}
