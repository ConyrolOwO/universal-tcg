//! 用已关联的源命令与事件区分选择、费用和无效果回执。
use super::triggers::Evidence;
use super::*;
use tcg_riftbound::duel::{SKIP_SHOW_OFF, ShowOffStep};

fn effect<'a>(prev: &Intent, c: &Intent, r: &'a Value, t: &'a Value) -> Option<Evidence<'a>> {
    if c.kind() != "chooseTargets"
        || prev.i() + 1 != c.source.command_index
        || prev.seat != c.seat
        || prev.card.is_none()
        || c.frame_card != prev.card
    {
        return None;
    }
    let ev = Evidence::new(c, r, t)?;
    let f = ev.target_frame()?;
    let parent = Evidence::new(prev, r, t)?;
    let p = &parent.command["payload"];
    let source = p["cardInstanceId"]
        .as_str()
        .or_else(|| p["abilityRef"]["cardInstanceId"].as_str())?;
    (f["purpose"] == "effect"
        && f["resume"]["sourceCardId"] == source
        && f["resume"]["sourcePlayer"] == ev.command["issuedBy"]
        && parent.events.iter().any(|e| {
            e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == f["frameId"]
        })
        && ev
            .events
            .iter()
            .all(|e| e["commandId"] == ev.command["commandId"]))
    .then_some(ev)
}

// RB-BRIDGE-001，CR 403.4。未定案、从未开启响应且没有任何合法敌方单位。
fn fizzle(open: &Value, ev: &Evidence<'_>) -> Option<()> {
    let f = ev.target_frame()?;
    let chain = f["resume"]["chainId"].as_str()?;
    let card = f["resume"]["sourceCardId"].as_str()?;
    let effect = ev.event("effectResolved")?;
    let end = ev.event("resolutionItemSettled")?;
    let actor = ev.command["issuedBy"].as_str()?;
    (open["sourceAbilityRef"]["cardInstanceId"] == card
        && open["sourcePlayer"] == actor
        && open["itemKind"] == "skill"
        && open["itemId"].is_string()
        && effect["sourceAbilityRef"]["cardInstanceId"] == card
        && effect["targetIds"] == ev.command["payload"]["targetIds"]
        && end["outcome"] == "fizzled"
        && end["sourceCardId"] == card
        && end["sourcePlayer"] == actor
        && [open, effect, end]
            .iter()
            .all(|p| p["chainId"] == chain && p["itemId"] == open["itemId"])
        && ev.event("resolutionChainClosed")?["chainId"] == chain
        && ev.events.iter().all(|e| {
            matches!(
                e["type"].as_str(),
                Some(
                    "targetsChosen"
                        | "effectResolved"
                        | "resolutionItemSettled"
                        | "triggerInterruptChildCompleted"
                        | "triggerOrderingReactionWindowReleased"
                        | "pausedFramePopped"
                        | "resolutionChainClosed"
                        | "actionLoopObserved"
                )
            )
        }))
    .then_some(())
}

// CR 403.4 与条目 42198。敌方部署的装备不满足单位目标，除非它确实获得了单位类型。
fn lacks_enemy<I: Iterator<Item = Option<(bool, bool)>>>(mut members: I) -> bool {
    members.all(|pair| matches!(pair, Some((true, _)) | Some((false, false))))
}

pub(super) fn settled(
    s: &RiftboundSession<'_, TapeRng>,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if !matches!(prev.kind(), "playCard" | "playStandby")
        || c.target_zone.is_none()
        || c.targets.len() != 1
    {
        return false;
    }
    let Some(ev) = effect(prev, c, r, t) else {
        return false;
    };
    let Some(parent) = Evidence::new(prev, r, t) else {
        return false;
    };
    let Some(open) = parent.event("resolutionChainOpened") else {
        return false;
    };
    let duel = s.duel();
    let Some(st) = duel.world().entity(tcg_core::EntityId(prev.card.unwrap())) else {
        return false;
    };
    let pack = duel.pack();
    pack.strings[pack.cards[st.definition.0 as usize].card_id.to_native() as usize].as_str()
        == "riftbound:bedeviling-stranger"
        && st.controller.index() == c.seat
        && duel.zones().active_battlefields(duel.world()).all(|z| {
            duel.world().members(z).is_some_and(|ids| {
                lacks_enemy(ids.iter().map(|&entity| {
                    let x = duel.world().entity(entity)?;
                    Some((
                        x.controller == st.controller,
                        duel.is_unit(tcg_core::EntityRef {
                            entity,
                            incarnation: x.incarnation,
                        }),
                    ))
                }))
            })
        })
        && !parent.events.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some(
                    "resolutionItemConfirmed"
                        | "resolutionItemResolving"
                        | "reactionWindowEntryAdded"
                )
            ) && e["payload"]["chainId"] == open["chainId"]
        })
        && fizzle(open, &ev).is_some()
}

// RB-BRIDGE-002，CR 832.1.c.2。必须是同卡主动拒绝展示，禁止替玩家猜测。
pub(super) fn show_off(
    o: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if !matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::ShowOff {
            step: ShowOffStep::Donor,
            ..
        })
    ) || prev.kind() != "playCard"
        || o.actor != c.seat
        || !c.targets.is_empty()
    {
        return None;
    }
    let ev = effect(prev, c, r, t)?;
    let card = ev.target_frame()?["resume"]["sourceCardId"].as_str()?;
    if !["cardPlayed", "costPaid"].iter().all(|k| {
        ev.event(k)
            .is_some_and(|p| p["cardInstanceId"] == card && p["playerId"] == ev.command["issuedBy"])
    }) || ev.events.iter().any(|e| e["type"] == "cardsRevealed")
    {
        return None;
    }
    o.kind(SKIP_SHOW_OFF)
}

// RB-BRIDGE-004。一次原生加费投票已携带放逐对象，不能按传奇源取第一项。
pub(super) fn banish(
    o: &Offer,
    c: &Intent,
    next: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let [Some(id)] = next.targets[..] else {
        return None;
    };
    let ev = effect(c, next, r, t)?;
    let victim = ev.event("cardExiled")?;
    let gain = ev.event("energyGained")?;
    let end = ev.event("resolutionItemSettled")?;
    let resume = &ev.target_frame()?["resume"];
    if victim["fromZone"] != "graveyard"
        || victim["cardInstanceId"] != ev.command["payload"]["targetIds"][0]
        || victim["ownerId"] != ev.command["issuedBy"]
        || gain["playerId"] != ev.command["issuedBy"]
        || gain["colored"]["universal"] != 1
        || end["outcome"] != "resolved"
        || end["sourceCardId"] != resume["sourceCardId"]
        || end["chainId"] != resume["chainId"]
    {
        return None;
    }
    o.pick(|p| p.kind == 0x260 && p.subject == c.card && p.target == Some(id))
}

// RB-OURS-002 的三个启动槽分别是赋能、竖置一件、竖置两件。按包内偏移绑定。
pub(super) fn activation(
    s: &RiftboundSession<'_, TapeRng>,
    c: &Intent,
    next: Option<&Intent>,
) -> Option<u16> {
    if c.kind() != "activateAbility" {
        return None;
    }
    let d = s.duel();
    let def = d.world().entity(tcg_core::EntityId(c.card?))?.definition;
    let card = &d.pack().cards[def.0 as usize];
    // 两笔经验费用的同源传奇须已由 w3_cards 绑定技能和实付，不能回退到首个槽。
    if d.pack().strings[card.card_id.to_native() as usize].as_str() == "riftbound:voidreaver" {
        return Some(u16::MAX);
    }
    if d.pack().strings[card.card_id.to_native() as usize].as_str()
        != "riftbound:defender-of-tomorrow"
    {
        return None;
    }
    let offset = next
        .filter(|x| x.kind() == "chooseTargets" && x.seat == c.seat && x.frame_card == c.card)
        .map_or(0, |x| x.targets.len());
    if card.slots.len.to_native() != 3 || offset > 2 {
        return Some(u16::MAX);
    }
    u16::try_from(card.slots.start.to_native())
        .ok()?
        .checked_add(offset as u16)
}

// CR 355.10.g。“你的传奇”不作目标。仅有一位时核实其实体、就绪与完整结算。
pub(super) fn legend(
    s: &RiftboundSession<'_, TapeRng>,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if !prev.pass() || c.kind() != "chooseTargets" || c.i() != prev.i() + 1 {
        return false;
    }
    let [Some(id)] = c.targets[..] else {
        return false;
    };
    let d = s.duel();
    let world = d.world();
    let actor = SeatId::new(c.seat).unwrap();
    let Some(zone) = d
        .zones()
        .owned(actor, tcg_riftbound::setup::SeatZone::Legend)
    else {
        return false;
    };
    let Some(source) = c
        .frame_card
        .and_then(|v| world.entity(tcg_core::EntityId(v)))
    else {
        return false;
    };
    let Some(ev) = Evidence::new(c, r, t) else {
        return false;
    };
    let card = &d.pack().cards[source.definition.0 as usize];
    let target = tcg_core::EntityId(id);
    d.pack().strings[card.card_id.to_native() as usize].as_str() == "riftbound:hall-of-legends"
        && world.members(zone) == Some(&[target][..])
        && world
            .entity(target)
            .is_some_and(|v| v.controller == actor && v.orientation == tcg_riftbound::setup::READY)
        && legend_receipt(&ev).is_some()
}
fn legend_receipt(ev: &Evidence<'_>) -> Option<()> {
    let f = ev.target_frame()?;
    let source = f["resume"]["sourceCardId"].as_str()?;
    let choice = &ev.command["payload"]["targetIds"];
    let effect = ev.event("effectResolved")?;
    let end = ev.event("resolutionItemSettled")?;
    let actor = &ev.command["issuedBy"];
    (f["purpose"] == "effect"
        && f["minSelections"] == 1
        && f["maxSelections"] == 1
        && f["candidateSet"] == *choice
        && f["resume"]["sourcePlayer"] == *actor
        && end["sourcePlayer"] == *actor
        && end["sourceCardId"] == source
        && end["outcome"] == "resolved"
        && end["itemId"] == effect["itemId"].as_str()?
        && end["chainId"] == f["resume"]["chainId"].as_str()?
        && effect["chainId"] == end["chainId"]
        && (effect["targetIds"] == *choice
            || (effect["targetIds"].as_array()?.is_empty()
                && ev.events.iter().all(|e| e["type"] != "cardUntapped")
                && ev
                    .before
                    .iter()
                    .rev()
                    .find(|e| {
                        let p = &e["payload"];
                        p["playerId"] == *actor
                            && (e["type"] == "cardsUntapped"
                                || (matches!(
                                    e["type"].as_str(),
                                    Some("cardTapped" | "cardUntapped")
                                ) && p["cardInstanceId"] == choice[0]))
                    })
                    .is_some_and(|e| e["type"] != "cardTapped")))
        && effect["sourceAbilityRef"]["cardInstanceId"] == source
        && ev.events.iter().all(|e| {
            e["commandId"] == ev.command["commandId"]
                && match e["type"].as_str() {
                    Some("cardUntapped") => {
                        e["payload"]["cardInstanceId"] == choice[0]
                            && e["payload"]["playerId"] == *actor
                    }
                    Some(
                        "targetsChosen"
                        | "effectResolved"
                        | "resolutionItemSettled"
                        | "pausedFramePopped"
                        | "resolutionChainCompletionQueued"
                        | "resolutionChainClosed"
                        | "spellDuelSettled"
                        | "actionLoopObserved",
                    ) => true,
                    _ => false,
                }
        }))
    .then_some(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rb_bridge_031_enemy_gear_is_not_a_unit_but_unknown_and_enemy_units_block_folding() {
        assert!(lacks_enemy(
            [Some((false, false)), Some((true, true))].into_iter()
        ));
        assert!(!lacks_enemy([Some((false, true))].into_iter()));
        assert!(!lacks_enemy([None].into_iter()));
    }

    fn ballot(kind: u16) -> Offer {
        Offer {
            actor: 0,
            main: true,
            phase: SessionPhase::Priority(PriorityPrompt::Choice {
                request: 1.try_into().unwrap(),
                actor: SeatId::new(0).unwrap(),
            }),
            schema: ChoiceSchema::Option,
            options: [0, 1]
                .map(|aux| Candidate {
                    kind,
                    subject: Some(3),
                    target: Some(7 + aux),
                    aux,
                    flags: 0,
                })
                .into(),
        }
    }

    fn scenario(ids: &[&str], end: usize) -> (Intent, Intent, Value, Value) {
        let prev = Intent {
            card: Some(3),
            source: Source {
                command_type: "playCard".into(),
                ..Default::default()
            },
            ..Default::default()
        };
        let c = Intent {
            frame_card: Some(3),
            end_index: 1,
            source: Source {
                command_index: 1,
                source_event_seq_range: [1, end],
                command_type: "chooseTargets".into(),
                ..Default::default()
            },
            ..Default::default()
        };
        let t = json!({"commands":[{"issuedBy":"A","payload":{"cardInstanceId":"source"}},{"issuedBy":"A","commandId":"c","payload":{"targetIds":ids,"frameId":"f"}}]});
        let r = json!({"events":[{"type":"pausedFramePushed","payload":{"frame":{"kind":"targeting","frameId":"f","purpose":"effect","candidateSet":["v"],"operatingPlayerId":"A","resume":{"sourcePlayer":"A","chainId":"k","sourceCardId":"source"}}}},
        {"commandId":"c","type":"targetsChosen","payload":{"frameId":"f","by":"A","targetIds":ids}}]});
        (prev, c, r, t)
    }

    #[test]
    fn rb_bridge_020_legend_requires_a_single_resolution_choice() {
        let (_, c, mut r, t) = scenario(&["v"], 3);
        let f = &mut r["events"][0]["payload"]["frame"];
        f["minSelections"] = json!(1);
        f["maxSelections"] = json!(1);
        r["events"].as_array_mut().unwrap().extend([
            json!({"type":"effectResolved","commandId":"c","payload":{"itemId":"i","chainId":"k","targetIds":["v"],"sourceAbilityRef":{"cardInstanceId":"source"}}}),
            json!({"type":"resolutionItemSettled","commandId":"c","payload":{"itemId":"i","chainId":"k","outcome":"resolved","sourcePlayer":"A","sourceCardId":"source"}})
        ]);
        assert!(legend_receipt(&Evidence::new(&c, &r, &t).unwrap()).is_some());
        r["events"][0]["payload"]["frame"]["candidateSet"] = json!(["v", "other"]);
        assert!(legend_receipt(&Evidence::new(&c, &r, &t).unwrap()).is_none());
    }

    #[test]
    fn rb_bridge_001_unconfirmed_fizzle_cannot_hide_a_resolution() {
        let (_, c, mut r, t) = scenario(&["v"], 4);
        let open = json!({"itemId":"i","chainId":"k","sourcePlayer":"A","sourceAbilityRef":{"cardInstanceId":"source"},"itemKind":"skill"});
        let events = r["events"].as_array_mut().unwrap();
        events.push(json!({"type":"effectResolved","payload":{"itemId":"i","chainId":"k","targetIds":["v"],"sourceAbilityRef":{"cardInstanceId":"source"}}}));
        events.push(json!({"type":"resolutionItemSettled","payload":{"itemId":"i","chainId":"k","sourceCardId":"source","sourcePlayer":"A","outcome":"fizzled"}}));
        events.push(json!({"type":"resolutionChainClosed","payload":{"chainId":"k"}}));
        let check = |r: &Value| fizzle(&open, &Evidence::new(&c, r, &t).unwrap()).is_some();
        assert!(check(&r));
        r["events"][3]["payload"]["outcome"] = json!("resolved");
        assert!(!check(&r));
        r["events"][3]["payload"]["outcome"] = json!("fizzled");
        r["events"][2]["payload"]["itemId"] = json!("other");
        assert!(!check(&r));
    }

    #[test]
    fn rb_bridge_002_declining_show_off_needs_the_played_copy() {
        let (prev, c, mut r, t) = scenario(&[], 3);
        for kind in ["cardPlayed", "costPaid"] {
            r["events"].as_array_mut().unwrap().push(json!({"type":kind,"commandId":"c","payload":{"cardInstanceId":"source","playerId":"A"}}));
        }
        let mut o = ballot(SKIP_SHOW_OFF);
        o.options.truncate(1);
        assert!(show_off(&o, &prev, &c, &r, &t).is_none());
        o.phase = SessionPhase::Priority(PriorityPrompt::ShowOff {
            request: 1.try_into().unwrap(),
            actor: SeatId::new(0).unwrap(),
            step: ShowOffStep::Donor,
        });
        assert_eq!(
            show_off(&o, &prev, &c, &r, &t),
            Some(SessionInput::Option(0))
        );
        r["events"][2]["payload"]["cardInstanceId"] = json!("other");
        assert!(show_off(&o, &prev, &c, &r, &t).is_none());
    }

    #[test]
    fn rb_bridge_004_banish_binds_exact_victim() {
        let (mut prev, mut c, mut r, t) = scenario(&["v"], 4);
        prev.source.command_type = "activateAbility".into();
        c.targets = vec![Some(8)];
        r["events"].as_array_mut().unwrap().extend([
            json!({"type":"cardExiled","commandId":"c","payload":{"fromZone":"graveyard","ownerId":"A","cardInstanceId":"v"}}),
            json!({"type":"energyGained","commandId":"c","payload":{"playerId":"A","colored":{"universal":1}}}),
            json!({"type":"resolutionItemSettled","commandId":"c","payload":{"chainId":"k","sourceCardId":"source","outcome":"resolved"}})
        ]);
        let o = ballot(0x260);
        assert_eq!(banish(&o, &prev, &c, &r, &t), Some(SessionInput::Option(1)));
        r["events"][2]["payload"]["cardInstanceId"] = json!("other");
        assert!(banish(&o, &prev, &c, &r, &t).is_none());
    }

    #[test]
    fn rb_bridge_008_and_017_same_source_different_destination_or_slot() {
        let (mut card, _, _, _) = scenario(&[], 1);
        card.dest = Some(1);
        let choose = |kind, cmd: &Intent, slot| Cursor::default().choose(&ballot(kind), cmd, slot);
        assert_eq!(choose(0x201, &card, None), Some(SessionInput::Option(1)));
        card.source.command_type = "activateAbility".into();
        assert_eq!(choose(0x208, &card, Some(1)), Some(SessionInput::Option(1)));
        assert!(choose(0x208, &card, Some(2)).is_none());
    }

    #[test]
    fn rb_bridge_015_move_requires_the_bound_token_even_if_forced() {
        let (_, mut c, _, _) = scenario(&["v"], 1);
        c.source.command_type = "moveUnit".into();
        c.targets = vec![Some(u16::MAX)];
        let mut o = ballot(0);
        o.options.truncate(1);
        o.options[0].target = None;
        o.phase = SessionPhase::Move;
        o.schema = ChoiceSchema::Set { min: 1, max: 1 };
        let mut cursor = Cursor {
            route: true,
            ..Default::default()
        };
        assert!(cursor.choose(&o, &c, None).is_none());
        c.targets = vec![Some(3)];
        assert_eq!(
            cursor.choose(&o, &c, None),
            Some(SessionInput::Set(vec![0]))
        );
    }
}
