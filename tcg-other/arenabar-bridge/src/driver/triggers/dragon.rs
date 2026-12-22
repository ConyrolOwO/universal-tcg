//! CR 403.2。远古巨龙在同一次定案中为各位置分别指明单位。
//! 按原生位置票逐一提交，并将每个输入关联回选中该实体的源命令。
use super::*;

#[derive(Default)]
pub(in crate::driver) struct Plan {
    left: Vec<(usize, u16)>,
    end: usize,
}

impl Plan {
    pub(in crate::driver) fn handles(
        &self,
        session: &RiftboundSession<'_, TapeRng>,
        o: &Offer,
        c: Option<&Intent>,
    ) -> bool {
        if !self.left.is_empty() {
            return true;
        }
        let Some(c) = c else { return false };
        let [Some(id)] = c.targets.as_slice() else {
            return false;
        };
        if c.kind() != "chooseTargets"
            || c.seat != o.actor
            || !matches!(
                o.phase,
                SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
            )
            || o.kind(0x271).is_none()
            || o.options.iter().any(|a| a.subject == Some(*id))
        {
            return false;
        }
        let Some(source) = c.frame_card else {
            return false;
        };
        let Some(actor) = SeatId::new(o.actor) else {
            return false;
        };
        prompts::card_is(session, source, "riftbound:elder-dragon")
            && session
                .public_prompt_context(actor)
                .and_then(|ctx| ctx.source_handle)
                .and_then(|h| session.duel().visible_choice_entity(actor, h))
                .is_some_and(|e| e.entity.0 == source)
    }

    pub(in crate::driver) fn choose(
        &mut self,
        o: &Offer,
        steps: &[Intent],
        cursor: &mut Cursor,
        r: &Value,
        t: &Value,
    ) -> Option<(SessionInput, usize)> {
        if self.left.is_empty() {
            self.left = declarations(steps, cursor.pos, r, t)?;
            self.end = cursor.pos + self.left.len();
        }
        let (input, i) = select(o, &self.left)?;
        let (index, _) = self.left.remove(i);
        if self.left.is_empty() {
            while cursor.pos < self.end {
                cursor.next()
            }
        }
        Some((input, index))
    }
}

fn select(o: &Offer, remaining: &[(usize, u16)]) -> Option<(SessionInput, usize)> {
    if !matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
    ) || o.schema != ChoiceSchema::Option
    {
        return None;
    }
    let zone = o.options.first()?.aux;
    if !o
        .options
        .iter()
        .all(|a| a.aux == zone && matches!(a.kind, 0x271 | 0x272))
    {
        return None;
    }
    let mut found = remaining.iter().enumerate().filter_map(|(i, (_, id))| {
        o.pick(|c| c.kind == 0x272 && c.subject == Some(*id))
            .map(|input| (input, i))
    });
    let answer = found.next()?;
    found.next().is_none().then_some(answer)
}

fn declarations(steps: &[Intent], start: usize, r: &Value, t: &Value) -> Option<Vec<(usize, u16)>> {
    let first = steps.get(start)?;
    let initial = Evidence::new(first, r, t)?;
    let frame = initial.target_frame()?;
    let resume = &frame["resume"];
    let ability = &resume["sourceAbilityRef"];
    let item = &resume["resolutionScope"]["lifecycle"]["item"];
    let actor = initial.command["issuedBy"].as_str()?;
    let source = resume["sourceCardId"].as_str()?;
    let mut selected = Vec::new();
    let mut ordered = Vec::new();
    for (offset, c) in steps[start..].iter().take(3).enumerate() {
        let [Some(id)] = c.targets.as_slice() else {
            return None;
        };
        let ev = Evidence::new(c, r, t)?;
        let f = ev.target_frame()?;
        let u = &f["resume"];
        let effect = ev.event("effectResolved")?;
        let ids = ev.command["payload"]["targetIds"].as_array()?;
        let [target] = ids.as_slice() else {
            return None;
        };
        let same = |v: &Value| v["chainId"] == item["chainId"] && v["itemId"] == item["itemId"];
        (c.kind() == "chooseTargets"
            && c.i() == first.i() + offset
            && c.seat == first.seat
            && c.frame_card == first.frame_card
            && ev.command["issuedBy"] == actor
            && ev.command["payload"]["declined"].is_null()
            && f["purpose"] == "effect"
            && f["minSelections"] == 0
            && f["maxSelections"] == 1
            && f["effectIndex"] == offset
            && u["sourcePlayer"] == actor
            && u["sourceCardId"] == source
            && u["sourceAbilityRef"] == *ability
            && ability["cardInstanceId"] == source
            && item["chainId"].is_string()
            && item["itemId"].is_string()
            && same(&u["resolutionScope"]["lifecycle"]["item"])
            && same(effect)
            && effect["sourceAbilityRef"] == *ability
            && effect["effectIndex"] == offset
            && effect["targetIds"].as_array()? == ids
            && !selected.contains(target)
            && ev.events.iter().all(|e| {
                e["commandId"] == ev.command["commandId"]
                    && !matches!(
                        e["type"].as_str(),
                        Some("costPaid" | "resolutionItemResolving" | "resolutionItemSettled")
                    )
            }))
        .then_some(())?;
        selected.push(target.clone());
        ordered.push((start + offset, *id));
        let mut locks = ev
            .events
            .iter()
            .filter(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"]));
        if let Some(lock) = locks.next() {
            return (offset > 0
                && locks.next().is_none()
                && lock["payload"]["targetIds"].as_array()? == &selected)
                .then_some(ordered);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_riftbound::{duel::TriggerTargetPrompt, triggers::target_ballot::TriggerTargetStage};
    #[test]
    fn rb_bridge_048_requires_one_selected_unit_at_this_location() {
        let offer = Offer {
            phase: SessionPhase::Priority(PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
                request: std::num::NonZeroU32::new(1).unwrap(),
                actor: SeatId::new(0).unwrap(),
                stage: TriggerTargetStage::Target,
            })),
            actor: 0,
            schema: ChoiceSchema::Option,
            main: false,
            options: [2, 5]
                .map(|id| Candidate {
                    kind: 0x272,
                    subject: Some(id),
                    aux: 2,
                    target: None,
                    flags: 0,
                })
                .into_iter()
                .collect(),
        };
        assert!(matches!(
            select(&offer, &[(1, 1), (2, 2)]),
            Some((SessionInput::Option(0), 1))
        ));
        assert!(select(&offer, &[(1, 1)]).is_none());
        assert!(select(&offer, &[(1, 2), (2, 5)]).is_none());
    }
}
