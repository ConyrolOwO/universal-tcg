//! CR 355.8、403.4.b 和 42198。手牌来源允许选其他战场，伏牌只允许刚进入的战场。
use super::{triggers::Evidence, *};
use tcg_riftbound::duel::ZoneTriggerStep;

fn verified(
    s: &RiftboundSession<'_, TapeRng>,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
    locked_only: bool,
) -> Option<u16> {
    let id = c.frame_card?;
    let zone = c.target_zone?;
    if c.kind() != "chooseTargets"
        || c.i() <= prev.i()
        || !prompts::card_is(s, id, "riftbound:bedeviling-stranger")
    {
        return None;
    }
    let ev = Evidence::new(c, r, t)?;
    let actor = ev.command["issuedBy"].as_str()?;
    let f = ev.target_frame()?;
    let u = &f["resume"];
    let source = u["sourceCardId"].as_str()?;
    let origin = u["triggerContext"]["fromZone"].as_str()?;
    if !matches!(origin, "hand" | "standby") || locked_only && origin != "standby" {
        return None;
    }
    let first = ev
        .before
        .iter()
        .rposition(|e| e["type"] == "cardPlayed" && e["payload"]["cardInstanceId"] == source)?;
    let prior = &ev.before[first..];
    let played = &prior[0]["payload"];
    let item = &u["resolutionScope"]["lifecycle"]["item"];
    let effect = ev.event("effectResolved")?;
    let end = ev.event("resolutionItemSettled")?;
    let ids = &ev.command["payload"]["targetIds"];
    let same = |p: &Value| p["chainId"] == item["chainId"] && p["itemId"] == item["itemId"];
    (u["sourceAbilityRef"]["cardInstanceId"] == source
        && f["selectedIds"].as_array()?.is_empty()
        && played["playerId"] == actor
        && played["cardInstanceId"] == source
        && played["fromZone"] == origin
        && u["triggerContext"]["sourceCardId"] == source
        && u["sourcePlayer"] == actor
        && f["purpose"] == "effect"
        && f["effectIndex"] == 0
        && ids.as_array()?.len() == 1
        && f["minSelections"] == 1
        && f["maxSelections"] == 1
        && item["chainId"].is_string()
        && item["itemId"].is_string()
        && same(effect)
        && same(end)
        && end["sourceCardId"] == source
        && end["sourcePlayer"] == actor
        && end["outcome"] == "fizzled"
        && effect["sourceAbilityRef"] == u["sourceAbilityRef"]
        && effect["targetIds"] == *ids
        && prior
            .iter()
            .any(|e| e["type"] == "pausedFramePushed" && e["payload"]["frame"] == *f)
        && prior.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some("resolutionChainOpened" | "resolutionItemAdded")
            ) && same(&e["payload"])
                && e["payload"]["sourceAbilityRef"] == u["sourceAbilityRef"]
                && e["payload"]["sourcePlayer"] == actor
        })
        && !prior.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some("resolutionItemConfirmed" | "resolutionItemResolving")
            ) && same(&e["payload"])
        })
        && ev.events.iter().all(|e| {
            e["commandId"] == ev.command["commandId"]
                && matches!(
                    e["type"].as_str(),
                    Some(
                        "targetsChosen"
                            | "effectResolved"
                            | "resolutionItemSettled"
                            | "triggerInterruptChildCompleted"
                            | "pausedFramePopped"
                            | "triggerOrderingReactionWindowReleased"
                            | "resolutionChainClosed"
                            | "actionLoopObserved"
                    )
                )
        }))
    .then_some(())?;
    if origin == "standby" {
        let field = played["targetLocation"]["battlefieldId"].as_str()?;
        let loc = s.duel().world().locate(tcg_core::EntityId(id))?;
        (u["triggerContext"]["entryBattlefieldId"] == field
            && played["fromBattlefieldId"] == field
            && u["pipelineContext"]["__standbyBattlefieldId"]["targetIds"]
                .as_array()?
                .as_slice()
                == [field]
            && f["candidateSet"] == *ids
            && u16::from(loc.zone.0) == zone)
            .then_some(())?;
    } else if f["candidateSet"].as_array()?.len() != 2 {
        return None;
    }
    Some(zone)
}

pub(super) fn illegal(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if o.actor != c.seat
        || !matches!(o.phase,SessionPhase::Priority(PriorityPrompt::TriggerZone(p)) if p.step==ZoneTriggerStep::Field)
    {
        return false;
    }
    if verified(s, prev, c, r, t, false).is_none() {
        return false;
    };
    let Some(actor) = SeatId::new(o.actor) else {
        return false;
    };
    let visible = s
        .public_prompt_context(actor)
        .and_then(|p| p.source_handle)
        .and_then(|h| s.duel().visible_choice_entity(actor, h));
    visible.is_some_and(|x| Some(x.entity.0) == c.frame_card)
        && !o.options.is_empty()
        && o.options.iter().all(|x| x.kind == 0x274)
        && s.duel()
            .zones()
            .active_battlefields(s.duel().world())
            .count()
            == 2
}

pub(super) fn settled(
    s: &RiftboundSession<'_, TapeRng>,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    let Some(zone) = verified(s, prev, c, r, t, true) else {
        return false;
    };
    let duel = s.duel();
    let world = duel.world();
    duel.zones().active_battlefields(world).any(|z| {
        u16::from(z.0) == zone
            && world.members(z).is_some_and(|ids| {
                empty_locked(ids.iter().map(|&entity| {
                    let x = world.entity(entity)?;
                    Some((
                        x.controller.index() == c.seat,
                        duel.is_unit(tcg_core::EntityRef {
                            entity,
                            incarnation: x.incarnation,
                        }),
                    ))
                }))
            })
    })
}

fn empty_locked(mut units: impl Iterator<Item = Option<(bool, bool)>>) -> bool {
    units.all(|x| matches!(x, Some((true, _)) | Some((false, false))))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rb_bridge_052_locked_field_must_be_free_of_enemy_units() {
        assert!(empty_locked(
            [Some((true, true)), Some((false, false))].into_iter()
        ));
        assert!(!empty_locked(
            [Some((true, true)), Some((false, true))].into_iter()
        ));
        assert!(!empty_locked([None].into_iter()));
    }
}
