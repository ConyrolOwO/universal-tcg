//! 物理副本在完成调度时绑定到内核实体。跨边界只传匿名的命令指纹和序号。
use crate::{archive::digest, kernel_setup::TapeRng};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use tcg_core::{EntityId, SeatId};
use tcg_riftbound::{duel::RiftboundSession, setup::SeatZone};
pub(crate) mod prediction;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[cfg_attr(test, derive(Default))]
pub struct Source {
    pub source_command_id: String,
    pub source_event_seq_range: [usize; 2],
    pub command_type: String,
    pub command_index: usize,
}
#[derive(Clone, Debug, Serialize)]
#[cfg_attr(test, derive(Default))]
pub struct Intent {
    #[serde(skip)]
    pub prediction: Option<prediction::Prediction>,
    pub source: Source,
    pub seat: u8,
    pub end_index: usize,
    pub card: Option<u16>,
    pub dest: Option<u16>,
    pub targets: Vec<Option<u16>>,
    pub tap: usize,
    pub recycle: Vec<Option<u16>>,
    pub accepted: Option<bool>,
    pub haste: bool,
    pub hide_for_energy: bool,
    pub token_choice: Option<bool>,
    pub gains: Vec<Option<u16>>,
    pub assigned: [Vec<(Option<u16>, u16)>; 2],
    pub reclaimed: Vec<u16>,
    /// 同时回收仅有成员，没有独立牌库顺序凭证。不得按成员次序造随机磁带。
    pub unproven_recycle: bool,
    pub target_zone: Option<u16>,
    pub flow_cast: bool,
    pub base_spawn: bool,
    pub declined_no_effect: bool,
    pub inspection: Option<Vec<u16>>,
    pub continuation: Option<Source>,
    pub damage: Vec<(Option<u16>, u16)>,
    pub order: Vec<Option<u16>>,
    #[serde(skip)]
    pub revealed: Option<u16>,
    #[serde(skip)]
    pub frame_card: Option<u16>,
    #[serde(skip)]
    pub frame_target: Option<u16>,
    #[serde(skip)]
    pub reveal: Option<Vec<u16>>,
}
impl Intent {
    pub fn kind(&self) -> &str {
        &self.source.command_type
    }
    pub fn pass(&self) -> bool {
        matches!(self.kind(), "passReactionFocus" | "passSpellDuelFocus")
    }
    pub fn i(&self) -> usize {
        self.end_index
    }
    pub fn source_ordered_ids<'a>(&self, summary: &'a Value) -> Option<&'a Vec<Value>> {
        summary["commands"].get(self.source.command_index)?["payload"]["orderedIds"].as_array()
    }
}
pub struct Trace {
    pub steps: Vec<Intent>,
    pub spawned: Vec<(usize, u16, u8, u32)>,
    pub winner: u8,
    pub scores: [u32; 2],
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}
pub fn fold(
    r: &Value,
    t: &Value,
    session: &RiftboundSession<'_, TapeRng>,
    cards: &crate::card_map::CardMap,
) -> Result<Trace> {
    let players = list(&r["initialSnapshot"]["playerOrder"]);
    ensure!(players.len() == 2, "invalid player count");
    let seat = |v: &Value| {
        players
            .iter()
            .position(|p| p == v)
            .map(|x| x as u8)
            .context("unknown seat")
    };
    let events = list(&r["events"]);
    let commands = list(&t["commands"]);
    let setup = &events
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")
        .context("missing final setup")?["payload"]["snapshot"];
    let zones = session.duel().zones();
    let world = session.duel().world();
    let mut entities = HashMap::<&str, EntityId>::new();
    let mut fields = HashMap::new();
    let mut field_cards = HashMap::new();
    let mut bases = [0; 2];
    for (s, p) in players.iter().enumerate() {
        let actor = SeatId::new(s as u8).unwrap();
        let player = &setup["players"][p.as_str().context("invalid seat")?];
        bases[s] = u16::from(zones.owned(actor, SeatZone::Base).unwrap().0);
        for (key, role) in [
            ("hand", SeatZone::Hand),
            ("mainDeck", SeatZone::Deck),
            ("runeDeck", SeatZone::RuneDeck),
            ("legendCard", SeatZone::Legend),
            ("heroSlot", SeatZone::Champion),
        ] {
            let cards = if player[key].is_array() {
                list(&player[key])
            } else {
                std::slice::from_ref(&player[key])
            };
            let members = world
                .members(zones.owned(actor, role).unwrap())
                .context("missing kernel zone")?;
            for (card, entity) in cards.iter().zip(members) {
                entities.insert(card["id"].as_str().context("missing instance")?, *entity);
            }
        }
        let field = list(&setup["battlefields"])
            .iter()
            .find(|f| f["card"]["id"] == player["activeBattlefield"]["id"])
            .context("battlefield instance")?;
        field_cards.insert(
            field["card"]["id"].as_str().context("field id")?,
            u16::from(zones.fields[s].0),
        );
        fields.insert(
            field["id"].as_str().context("battlefield key")?,
            u16::from(zones.fields[s].0),
        );
        if let Some(card) = world
            .members(zones.battlefield_cards)
            .and_then(|m| m.get(s))
        {
            entities.insert(field["card"]["id"].as_str().context("field card")?, *card);
        }
    }
    // 为新衍生物分配本局内部符号，等内核实际生成后才绑定实体。
    let mut spawned = vec![];
    for event in events.iter().filter(|e| e["type"] == "indicatorSpawned") {
        let p = &event["payload"];
        if let Some((def, _)) = cards.resolve(p) {
            let symbol = u16::MAX - u16::try_from(spawned.len())?;
            let id = p["cardInstanceId"].as_str().context("indicator id")?;
            if !entities.contains_key(id) {
                entities.insert(id, EntityId(symbol));
                spawned.push((
                    event["sequence"].as_u64().unwrap() as usize,
                    symbol,
                    seat(&p["ownerId"])?,
                    def.0,
                ));
            }
        }
    }
    let entity = |v: &Value| entities.get(v.as_str()?).map(|id| id.0);
    let m = &t["meta"];
    let winner = seat(&m["winner"])?;
    let mut scores = [0; 2];
    for (i, p) in players.iter().enumerate() {
        scores[i] = m["score"][p.as_str().unwrap()]
            .as_u64()
            .context("missing final score")?
            .try_into()?;
    }
    let mut steps: Vec<Intent> = vec![];
    for (idx, c) in commands.iter().enumerate() {
        let kind = c["type"].as_str().context("missing command type")?;
        if matches!(
            kind,
            "rollPreGameDice"
                | "chooseFirstPlayer"
                | "confirmOpponentBattlefield"
                | "submitSideboard"
        ) {
            continue;
        }
        ensure!(
            matches!(
                kind,
                "submitMulligan"
                    | "playCard"
                    | "moveUnit"
                    | "activateAbility"
                    | "chooseTargets"
                    | "confirmOptional"
                    | "confirmPromptChoice"
                    | "confirmOrder"
                    | "confirmExtraCost"
                    | "assignDamage"
                    | "placeStandby"
                    | "playStandby"
                    | "tapRune"
                    | "consumeRune"
                    | "passReactionFocus"
                    | "passSpellDuelFocus"
                    | "endTurn"
                    | "concede"
                    | "confirmTagSelect"
                    | "confirmActionLoop"
                    | "confirmSpellTemplateSelect"
                    | "cancelTargeting"
            ),
            "unsupported command type"
        );
        let start = c["cursorBefore"].as_u64().context("missing cursor")? as usize;
        let end = commands
            .get(idx + 1)
            .and_then(|n| n["cursorBefore"].as_u64())
            .map_or(events.len(), |n| n as usize);
        let span = events.get(start..end).context("bad event interval")?;
        if span.is_empty() {
            continue;
        }
        let id = c["commandId"].as_str().context("no command id")?;
        let mut related = span.iter().filter(|x| x["commandId"] == id);
        let first = related.next().context("unlinked command")?;
        let last = related.next_back().unwrap_or(first);
        let who = seat(&c["issuedBy"])?;
        let p = &c["payload"];
        let card =
            entity(&p["cardInstanceId"]).or_else(|| entity(&p["abilityRef"]["cardInstanceId"]));
        let field = [
            &p["targetBattlefieldId"],
            &p["battlefieldId"],
            &p["targetLocation"]["battlefieldId"],
        ]
        .into_iter()
        .find_map(Value::as_str);
        let dest = if let Some(id) = field {
            fields
                .get(id)
                .copied()
                .or_else(|| id.starts_with("bf_indicator_").then_some(u16::MAX))
        } else if kind == "moveUnit" || p["targetLocation"]["zone"] == "base" {
            Some(bases[who as usize])
        } else {
            None
        };
        let mut targets: Vec<_> = list(
            &p[if kind == "moveUnit" {
                "cardInstanceIds"
            } else {
                "targetIds"
            }],
        )
        .iter()
        .map(entity)
        .collect();
        let target_zone = p["targetIds"][0]
            .as_str()
            .and_then(|id| field_cards.get(id).copied());
        let mut tap = 0;
        let mut recycle = vec![];
        let mut gains = vec![];
        let mut assigned = [vec![], vec![]];
        for e in span {
            let data = &e["payload"];
            if e["type"] == "damageAssigned" {
                let actor = seat(&data["by"])? as usize;
                for a in list(&data["assignments"]) {
                    assigned[actor].push((
                        entity(&a["targetCardId"]),
                        u16::try_from(a["amount"].as_u64().context("invalid damage count")?)?,
                    ));
                }
            }
        }
        // 一条命令中各批回收独立。单步只能容纳一批，多批保留第一批成员并拒绝。
        let mut reclaimed = vec![];
        let mut unproven_recycle = false;
        if let Some(batch) = span.iter().find(|e| {
            e["type"] == "cardsReclaimed"
                && e["payload"]["fromZone"] == "mainDeck"
                && list(&e["payload"]["cardInstanceIds"]).len() > 1
        }) {
            reclaimed = list(&batch["payload"]["cardInstanceIds"])
                .iter()
                .map(entity)
                .collect::<Option<Vec<_>>>()
                .context("unbound reclaimed instance")?;
            if !p["orderedRemainingIds"].is_array() {
                if let Some(order) = prediction::batch_order(c, span, &events[end..], |card| {
                    cards
                        .resolve(card)
                        .is_some_and(|(id, _)| cards.slug(id) == "riftbound:dazzling-aurora")
                }) {
                    reclaimed = order.into_iter().map(|pos| reclaimed[pos]).collect();
                } else {
                    unproven_recycle = true;
                }
            }
        }
        for e in span
            .iter()
            .filter(|e| e["type"] == "costPaid" && e["payload"]["playerId"] == c["issuedBy"])
        {
            let cost = &e["payload"];
            tap += cost["autoTap"].as_u64().unwrap_or_default() as usize;
            gains.extend(list(&cost["autoGainCards"]).iter().map(entity));
            recycle.extend(list(&cost["reclaimedRuneIds"]).iter().map(entity));
        }
        // An optional extra cost can settle both the reserved Deflect rune
        // and the printed cost in the same confirmation (e.g. Rampage).
        if matches!(kind, "chooseTargets" | "confirmExtraCost")
            && span.iter().any(|e| {
                e["type"] == "costPaid"
                    && e["payload"]["purpose"] == "spellShield"
                    && e["payload"]["playerId"] == c["issuedBy"]
            })
        {
            for e in span.iter().filter(|e| {
                e["type"] == "runeReclaimed" && e["payload"]["playerId"] == c["issuedBy"]
            }) {
                for id in list(&e["payload"]["cardInstanceIds"]).iter().map(entity) {
                    if !recycle.contains(&id) {
                        recycle.push(id);
                    }
                }
            }
        }
        let accepted = p["accepted"]
            .as_bool()
            .or_else(|| p["acceptedKeys"].as_array().map(|a| !a.is_empty()));
        let damage = list(&p["assignments"])
            .iter()
            .map(|a| {
                (
                    entity(&a["targetCardId"]),
                    a["amount"].as_u64().unwrap_or(0) as u16,
                )
            })
            .collect();
        let trigger_order =
            kind == "confirmOrder" && span.iter().any(|e| e["type"] == "triggerOrderingConfirmed");
        let ordering = trigger_order
            .then(|| {
                events[..start]
                    .iter()
                    .rev()
                    .find(|e| e["type"] == "triggerOrderingOpened")
            })
            .flatten();
        let order = list(&p["orderedIds"])
            .iter()
            .map(|id| {
                if trigger_order {
                    let trigger = list(&ordering?["payload"]["triggers"])
                        .iter()
                        .find(|v| v["id"] == *id)?;
                    return entity(trigger_source(trigger, &events[..start])?);
                }
                let id = id.as_str()?;
                if id.contains(":combat-destroy:")
                    && let Some(tail) = id.rsplit(':').next()
                    && let Some(found) = entities.get(tail)
                {
                    return Some(found.0);
                }
                entities
                    .iter()
                    .filter(|(k, _)| id.starts_with(**k))
                    .max_by_key(|(k, _)| k.len())
                    .map(|(_, v)| v.0)
            })
            .collect();
        if kind == "concede" {
            ensure!(
                idx + 1 == commands.len()
                    && winner != who
                    && span.iter().any(|e| e["type"] == "gameConceded"
                        && e["payload"]["playerId"] == c["issuedBy"]),
                "invalid concession"
            );
        }
        let source = Source {
            source_command_id: digest(id.as_bytes()),
            command_index: idx,
            command_type: kind.to_string(),
            source_event_seq_range: [
                first["sequence"].as_u64().unwrap() as usize,
                last["sequence"].as_u64().unwrap() as usize,
            ],
        };
        // 源端把部署时的加速与确认不付额外费用拆到下一条命令。
        // 只有同一张牌、同一席位且已经发出 cardPlayed 才能折回部署。
        let haste = list(&p["acceptedKeys"]).iter().any(|k| k == "haste");
        if kind == "confirmExtraCost"
            && reclaimed.is_empty()
            && (accepted == Some(false) || haste && list(&p["acceptedKeys"]).len() == 1)
            && span.iter().any(|e| {
                e["type"] == "cardPlayed"
                    && e["payload"]["cardInstanceId"] == p["cardInstanceId"]
                    && matches!(
                        e["payload"]["toZone"].as_str(),
                        Some("unitArea" | "battlefield")
                    )
            })
        {
            if let Some(prev) = steps.last_mut()
                && prev.kind() == "playCard"
                && prev.card.is_some()
                && prev.card == card
                && prev.seat == who
            {
                prev.haste = haste;
                prev.gains.extend(gains);
                prev.tap += tap;
                prev.recycle.extend(recycle);
                prev.source.source_event_seq_range[1] = source.source_event_seq_range[1];
                prev.end_index = idx;
                continue;
            }
            if let [.., play, choose] = steps.as_mut_slice()
                && play.kind() == "playCard"
                && choose.kind() == "chooseTargets"
                && play.card.is_some()
                && play.card == card
                && choose.frame_card == card
                && play.seat == who
                && choose.seat == who
                && play.i() + 1 == choose.source.command_index
                && choose.i() + 1 == idx
                && !events
                    .get(
                        play.source.source_event_seq_range[0]
                            ..=choose.source.source_event_seq_range[1],
                    )
                    .is_some_and(|prior| {
                        prior.iter().any(|e| {
                            e["type"] == "cardPlayed"
                                && e["payload"]["cardInstanceId"] == p["cardInstanceId"]
                        })
                    })
            {
                play.haste = haste;
                play.gains.extend(gains);
                play.tap += tap;
                play.recycle.extend(recycle);
                choose.source.source_event_seq_range[1] = source.source_event_seq_range[1];
                choose.end_index = idx;
                continue;
            }
        }
        // Universal placeStandby multi-command folding (RB-BRIDGE-076):
        // 1) placeStandby + confirmPromptChoice(accepted=true) -> HideForEnergy (flags=1);
        // 2) placeStandby + confirmPromptChoice(accepted=false) -> keep open for chooseTargets(runeCost);
        // 3) placeStandby + chooseTargets(purpose="runeCost") -> Hide (flags=0) with verified rune payment.
        if kind == "confirmPromptChoice"
            && reclaimed.is_empty()
            && let Some(prev) = steps.last_mut()
            && prev.kind() == "placeStandby"
            && prev.seat == who
            && prev.i() + 1 == idx
            && prev.card.is_some()
            && prev.card == card
            && prev.dest.is_some()
            && let Some(prior) = events
                .get(prev.source.source_event_seq_range[0]..=prev.source.source_event_seq_range[1])
            && prior.iter().any(|e| {
                e["type"] == "pausedFramePushed"
                    && e["payload"]["frame"]["frameId"] == p["frameId"]
                    && e["payload"]["frame"]["kind"] == "prompt"
                    && e["payload"]["frame"]["promptKind"] == "promptChoice"
            })
            && span.iter().any(|e| {
                e["type"] == "promptChoiceConfirmed"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && e["payload"]["cardInstanceId"] == p["cardInstanceId"]
                    && e["payload"]["accepted"].as_bool() == accepted
            })
        {
            if accepted == Some(true)
                && span.iter().any(|e| {
                    e["type"] == "costPaid"
                        && e["payload"]["playerId"] == c["issuedBy"]
                        && e["payload"]["cardInstanceId"] == p["cardInstanceId"]
                })
                && span.iter().any(|e| {
                    e["type"] == "standbyPlaced"
                        && e["payload"]["playerId"] == c["issuedBy"]
                        && e["payload"]["cardInstanceId"] == p["cardInstanceId"]
                        && e["payload"]["battlefieldId"]
                            .as_str()
                            .and_then(|bf| fields.get(bf).copied())
                            == prev.dest
                })
            {
                prev.hide_for_energy = true;
                prev.tap += tap;
                prev.recycle.extend(recycle);
                prev.gains.extend(gains);
                prev.source.source_event_seq_range[1] = source.source_event_seq_range[1];
                prev.end_index = idx;
                continue;
            }
            if accepted == Some(false)
                && tap == 0
                && recycle.is_empty()
                && gains.is_empty()
                && !span
                    .iter()
                    .any(|e| matches!(e["type"].as_str(), Some("costPaid" | "standbyPlaced")))
                && span.iter().any(|e| {
                    e["type"] == "pausedFramePushed"
                        && e["payload"]["frame"]["kind"] == "targeting"
                        && e["payload"]["frame"]["purpose"] == "runeCost"
                })
            {
                prev.source.source_event_seq_range[1] = source.source_event_seq_range[1];
                prev.end_index = idx;
                continue;
            }
        }
        if kind == "chooseTargets"
            && reclaimed.is_empty()
            && p["frameId"].is_string()
            && let [Some(rune)] = targets[..]
            && let Some(prev) = steps.last_mut()
            && prev.kind() == "placeStandby"
            && prev.seat == who
            && prev.i() + 1 == idx
            && prev.card.is_some()
            && prev.dest.is_some()
            && let Some(prior) = events
                .get(prev.source.source_event_seq_range[0]..=prev.source.source_event_seq_range[1])
            && prior.iter().any(|e| {
                e["type"] == "standbyPlacementDeclared"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && entity(&e["payload"]["cardInstanceId"]) == prev.card
            })
            && prior.iter().any(|e| {
                e["type"] == "pausedFramePushed"
                    && e["payload"]["frame"]["frameId"] == p["frameId"]
                    && e["payload"]["frame"]["kind"] == "targeting"
                    && e["payload"]["frame"]["purpose"] == "runeCost"
            })
            && span.iter().any(|e| {
                e["type"] == "targetsChosen"
                    && e["payload"]["frameId"] == p["frameId"]
                    && e["payload"]["by"] == c["issuedBy"]
                    && e["payload"]["targetIds"] == p["targetIds"]
            })
            && span.iter().any(|e| {
                e["type"] == "runeFlipToggled"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && e["payload"]["flipped"] == true
                    && e["payload"]["coloredDelta"] == 1
                    && entity(&e["payload"]["cardInstanceId"]) == Some(rune)
            })
            && span.iter().any(|e| {
                e["type"] == "runeReclaimed"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && e["payload"]["cardInstanceIds"] == p["targetIds"]
            })
            && span.iter().any(|e| {
                e["type"] == "costPaid"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && entity(&e["payload"]["cardInstanceId"]) == prev.card
            })
            && span.iter().any(|e| {
                e["type"] == "standbyPlaced"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && entity(&e["payload"]["cardInstanceId"]) == prev.card
                    && e["payload"]["battlefieldId"]
                        .as_str()
                        .and_then(|bf| fields.get(bf).copied())
                        == prev.dest
            })
        {
            let tapped_here = span
                .iter()
                .filter(|e| {
                    e["type"] == "runeTapToggled"
                        && e["payload"]["playerId"] == c["issuedBy"]
                        && e["payload"]["tapped"] == true
                        && e["payload"]["genericDelta"] == 1
                        && entity(&e["payload"]["cardInstanceId"]) == Some(rune)
                })
                .count();
            prev.hide_for_energy = false;
            prev.tap += tap + tapped_here;
            if !prev.recycle.contains(&Some(rune)) {
                prev.recycle.push(Some(rune));
            }
            prev.gains.extend(gains);
            prev.source.source_event_seq_range[1] = source.source_event_seq_range[1];
            prev.end_index = idx;
            continue;
        }
        if kind == "chooseTargets"
            && reclaimed.is_empty()
            && p["frameId"].is_string()
            && (1..=3).contains(&targets.len())
            && targets.iter().all(Option::is_some)
            && let Some(prev) = steps.last_mut()
            && prev.kind() == "playCard"
            && prev.seat == who
            && prev.i() + 1 == idx
            && prev.card.is_some()
            && let Some(prior) = events
                .get(prev.source.source_event_seq_range[0]..=prev.source.source_event_seq_range[1])
            && !prior.iter().any(|e| e["type"] == "cardPlayed")
            && prior.iter().any(|e| {
                e["type"] == "cardPlayDeclared"
                    && e["payload"]["by"] == c["issuedBy"]
                    && entity(&e["payload"]["cardInstanceId"]) == prev.card
            })
            && prior.iter().any(|e| {
                e["type"] == "pausedFramePushed"
                    && e["payload"]["frame"]["frameId"] == p["frameId"]
                    && e["payload"]["frame"]["kind"] == "targeting"
                    && e["payload"]["frame"]["purpose"] == "runeCost"
            })
            && span.iter().any(|e| {
                e["type"] == "targetsChosen"
                    && e["payload"]["frameId"] == p["frameId"]
                    && e["payload"]["by"] == c["issuedBy"]
                    && e["payload"]["targetIds"] == p["targetIds"]
            })
            && targets.iter().flatten().all(|&rune| {
                span.iter().any(|e| {
                    e["type"] == "runeFlipToggled"
                        && e["payload"]["playerId"] == c["issuedBy"]
                        && e["payload"]["flipped"] == true
                        && e["payload"]["coloredDelta"] == 1
                        && entity(&e["payload"]["cardInstanceId"]) == Some(rune)
                })
            })
            && span.iter().any(|e| {
                e["type"] == "runeReclaimed"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && e["payload"]["cardInstanceIds"] == p["targetIds"]
            })
            && ((span.iter().any(|e| {
                e["type"] == "costPaid"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && entity(&e["payload"]["cardInstanceId"]) == prev.card
            }) && span.iter().any(|e| {
                e["type"] == "cardPlayed"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && entity(&e["payload"]["cardInstanceId"]) == prev.card
            })) || (!span
                .iter()
                .any(|e| matches!(e["type"].as_str(), Some("costPaid" | "cardPlayed")))
                && span.iter().any(|e| {
                    e["type"] == "pausedFramePushed"
                        && entity(&e["payload"]["frame"]["resume"]["sourceCardId"]) == prev.card
                })))
        {
            let tapped_here = span
                .iter()
                .filter(|e| {
                    e["type"] == "runeTapToggled"
                        && e["payload"]["playerId"] == c["issuedBy"]
                        && e["payload"]["tapped"] == true
                        && e["payload"]["genericDelta"] == 1
                        && targets.contains(&entity(&e["payload"]["cardInstanceId"]))
                })
                .count();
            prev.tap += tap + tapped_here;
            for &rune in &targets {
                if !prev.recycle.contains(&rune) {
                    prev.recycle.push(rune);
                }
            }
            prev.gains.extend(gains);
            prev.source.source_event_seq_range[1] = source.source_event_seq_range[1];
            prev.end_index = idx;
            continue;
        }
        let token_choice = match p["selectedOptionId"].as_str() {
            Some("coin") => Some(true),
            Some("draw") => Some(false),
            _ => None,
        };
        let flow_cast = kind == "activateAbility"
            && card.is_some()
            && span.iter().any(|e| {
                let d = &e["payload"];
                e["type"] == "cardPlayed"
                    && entity(&d["cardInstanceId"]) == card
                    && d["fromZone"] == "graveyard"
                    && d["toZone"] == "resolveArea"
            });
        let base_spawn = kind == "chooseTargets"
            && p["targetLocation"]["zone"] == "base"
            && p["targetIds"].as_array().is_some_and(Vec::is_empty)
            && span.iter().any(|e| {
                e["type"] == "targetsChosen"
                    && e["payload"]["frameId"] == p["frameId"]
                    && e["payload"]["by"] == c["issuedBy"]
            })
            && span.iter().any(|e| {
                e["type"] == "indicatorSpawned"
                    && e["payload"]["ownerId"] == c["issuedBy"]
                    && e["payload"]["toZone"] == "unitArea"
            })
            && !span.iter().any(|e| e["type"] == "costPaid");
        let declined_no_effect = kind == "confirmOptional"
            && accepted == Some(false)
            && card.is_some()
            && span.iter().any(|e| {
                e["type"] == "optionalConfirmed"
                    && e["payload"]["accepted"] == false
                    && e["payload"]["cardInstanceId"] == p["cardInstanceId"]
                    && e["payload"]["playerId"] == c["issuedBy"]
            })
            && span.iter().all(|e| {
                matches!(
                    e["type"].as_str(),
                    Some(
                        "optionalConfirmed"
                            | "pausedFramePopped"
                            | "triggerInterruptChildCompleted"
                            | "triggerOrderingReactionWindowReleased"
                            | "actionLoopObserved"
                            | "deferredAbilitiesCleared"
                            | "spellDuelSettled"
                            | "battlefieldControlReleased"
                            | "resolutionChainClosed"
                            | "spellDuelFocusPassed"
                            | "combatInitiated"
                            | "combatPhaseAdvanced"
                            | "spellDuelInitiated"
                            | "spellDuelPhaseAdvanced"
                            | "battlefieldContestPending"
                            | "battlefieldContestCleared"
                            | "cleanupOccurrencesConsumed"
                            | "lifoSuspended"
                    )
                )
            });
        // 检视时先选定并揭示副本，再由子窗口无选择地入手及回收其余牌。
        // 必须通过两层 frameId 关联，保留第二条命令凭据和原检视前缀。
        if kind == "chooseTargets"
            && targets.is_empty()
            && dest.is_none()
            && reclaimed.len() > 1
            && !p["orderedRemainingIds"].is_array()
            && p["frameId"].is_string()
            && !span.iter().any(|e| e["type"] == "costPaid")
            && let Some(prev) = steps.last_mut()
            && prev.kind() == "chooseTargets"
            && prev.seat == who
            && prev.i() + 1 == idx
            && prev.reclaimed.is_empty()
            && let [Some(selected)] = prev.targets[..]
            && let Some(prior) = events
                .get(prev.source.source_event_seq_range[0]..=prev.source.source_event_seq_range[1])
            && prior.iter().any(|e| {
                e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == p["frameId"]
            })
            && prior.iter().any(|e| {
                e["type"] == "cardsRevealed"
                    && e["payload"]["playerId"] == c["issuedBy"]
                    && list(&e["payload"]["cardInstanceIds"]).len() == 1
                    && entity(&e["payload"]["cardInstanceIds"][0]) == Some(selected)
            })
            && span
                .iter()
                .find(|e| e["type"] == "cardsDrawn")
                .is_some_and(|e| {
                    e["payload"]["playerId"] == c["issuedBy"]
                        && list(&e["payload"]["cardInstanceIds"]).len() == 1
                        && entity(&e["payload"]["cardInstanceIds"][0]) == Some(selected)
                })
            && let Some(frame) = events[..prev.source.source_event_seq_range[0]]
                .iter()
                .rev()
                .find(|e| {
                    e["type"] == "pausedFramePushed"
                        && e["payload"]["frame"]["frameId"]
                            == commands[idx - 1]["payload"]["frameId"]
                })
            && let Some(prefix) = list(&frame["payload"]["frame"]["displaySet"])
                .iter()
                .map(entity)
                .collect::<Option<Vec<_>>>()
            && prefix.len() == reclaimed.len() + 1
            && prefix.contains(&selected)
        {
            prev.inspection = Some(prefix);
            prev.reclaimed = reclaimed;
            prev.unproven_recycle |= unproven_recycle;
            prev.end_index = idx;
            prev.continuation = Some(source);
            continue;
        }
        let mut reveals = span
            .iter()
            .filter(|e| e["type"] == "cardsRevealed" && e["commandId"] == id);
        let revealed = reveals
            .next()
            .and_then(|e| match list(&e["payload"]["cardInstanceIds"]) {
                [one] if reveals.next().is_none() => entity(one),
                _ => None,
            });
        // frameId 只在源记录内关联，不能把界面对象当作本局物理实体。
        let frame = if kind == "chooseTargets" && p["frameId"].is_string() {
            events[..start]
                .iter()
                .rev()
                .find(|e| {
                    e["type"] == "pausedFramePushed"
                        && e["payload"]["frame"]["frameId"] == p["frameId"]
                })
                .map(|e| &e["payload"]["frame"])
        } else {
            None
        };
        // CR 426.3。界面选择的是链项，原生候选投影为该项的实体。
        if let [None] = targets[..]
            && let Some(f) = frame
        {
            targets[0] = chain_target(c, f, &events[..start], span).and_then(entity);
        }
        let prediction = if p["orderedRemainingIds"].is_array() {
            frame.and_then(|f| prediction::read(c, f, span, &events[end..], cards, entity))
        } else {
            None
        };
        if let Some(pred) = &prediction
            && pred.recycled.len() > 1
        {
            reclaimed = pred.bottom.clone().unwrap_or_default();
        } else if p["orderedRemainingIds"].is_array() && !reclaimed.is_empty() {
            // 预见缺少完整帧时也不能退回普通回收列表。
            unproven_recycle = true;
        }
        steps.push(Intent {
            prediction,
            reveal: (matches!(kind, "chooseTargets" | "passReactionFocus") && targets.is_empty())
                .then(|| {
                    span.iter()
                        .filter(|e| {
                            e["type"] == "pausedFramePushed"
                                && e["payload"]["frame"]["displayVisibility"] == "reveal"
                        })
                        .find_map(|e| {
                            e["payload"]["frame"]["displaySet"]
                                .as_array()?
                                .iter()
                                .map(entity)
                                .collect::<Option<Vec<_>>>()
                        })
                })
                .flatten(),
            revealed,
            frame_card: frame.and_then(|f| entity(&f["resume"]["sourceCardId"])),
            frame_target: frame
                .and_then(|f| entity(&f["pendingCommandPayload"]["shieldTargetId"]))
                .or_else(|| {
                    // Abrupt death replacement answers have no targetIds. Bind only
                    // the single unit on the actual buff-spend or death receipt.
                    if kind != "confirmPromptChoice" {
                        return None;
                    }
                    let mut affected = span.iter().filter_map(|e| {
                        let data = &e["payload"];
                        match (accepted, e["type"].as_str()?) {
                            (Some(true), "boonConsumed")
                                if data["targetOwnerId"] == c["issuedBy"] =>
                            {
                                Some(&data["targetUnitId"])
                            }
                            (Some(false), "cardDestroyed")
                                if data["controllerIdAtDestroy"] == c["issuedBy"] =>
                            {
                                Some(&data["cardInstanceId"])
                            }
                            _ => None,
                        }
                    });
                    let one = affected.next()?;
                    affected.next().is_none().then(|| entity(one))?
                }),
            base_spawn,
            declined_no_effect,
            flow_cast,
            inspection: None,
            continuation: None,
            end_index: idx,
            source,
            token_choice,
            seat: who,
            card,
            dest,
            targets,
            tap,
            recycle,
            accepted,
            damage,
            order,
            haste: false,
            hide_for_energy: false,
            gains,
            assigned,
            reclaimed,
            unproven_recycle,
            target_zone,
        });
    }
    ensure!(
        events
            .iter()
            .any(|e| e["type"] == "gameWon" && e["payload"]["playerId"] == m["winner"]),
        "missing winner evidence"
    );
    ensure!(
        steps.len() >= 2
            && steps[..2].iter().all(|x| x.kind() == "submitMulligan")
            && steps[0].seat != steps[1].seat,
        "missing paired mulligans"
    );
    // 若先宣告后选目标，支付凭据来自后续同一张牌的 costPaid。
    for idx in 2..steps.len() {
        let (prefix, right) = steps.split_at_mut(idx);
        let current = &right[0];
        if (!matches!(current.kind(), "chooseTargets" | "confirmExtraCost")
            && !(current.kind() == "confirmOptional" && current.accepted == Some(true)))
            || (current.tap == 0 && current.recycle.is_empty() && current.gains.is_empty())
        {
            continue;
        }
        if let Some(prev) = prefix
            .iter_mut()
            .rev()
            .take_while(|x| x.seat == current.seat)
            .find(|x| x.kind() != "chooseTargets")
            && (matches!(prev.kind(), "playCard" | "activateAbility")
                && (current.kind() != "confirmOptional"
                    || prev.kind() == "activateAbility"
                        && prev.i() + 1 == current.source.command_index
                        && prev.card == current.card))
            && prev.card.is_some()
            && events[current.source.source_event_seq_range[0]
                ..=current.source.source_event_seq_range[1]]
                .iter()
                .any(|e| {
                    e["type"] == "costPaid" && entity(&e["payload"]["cardInstanceId"]) == prev.card
                })
        {
            if prev.kind() == "activateAbility"
                && events[current.source.source_event_seq_range[0]
                    ..=current.source.source_event_seq_range[1]]
                    .iter()
                    .any(|e| {
                        let d = &e["payload"];
                        e["type"] == "cardPlayed"
                            && entity(&d["cardInstanceId"]) == prev.card
                            && d["fromZone"] == "graveyard"
                            && d["toZone"] == "resolveArea"
                    })
            {
                prev.flow_cast = true;
            }
            prev.tap += current.tap;
            prev.recycle.extend(&current.recycle);
            prev.gains.extend(&current.gains);
        }
    }
    Ok(Trace {
        steps,
        spawned,
        winner,
        scores,
    })
}

fn chain_target<'a>(
    c: &Value,
    frame: &Value,
    before: &'a [Value],
    span: &[Value],
) -> Option<&'a Value> {
    let p = &c["payload"];
    let item = p["targetIds"][0].as_str()?;
    let chain = frame["resume"]["chainId"].as_str()?;
    let card = frame["resume"]["sourceCardId"].as_str()?;
    let opening = before
        .iter()
        .rposition(|e| e["type"] == "resolutionChainOpened" && e["payload"]["chainId"] == chain)?;
    // CR 426.3。反制可以选中后加入的项。只在本链内定位尚未结算且已确认的唯一法术。
    let active = &before[opening..];
    let mut matches = active.iter().enumerate().filter(|(_, e)| {
        matches!(
            e["type"].as_str(),
            Some("resolutionChainOpened" | "resolutionItemAdded")
        ) && e["payload"]["chainId"] == chain
            && e["payload"]["itemId"] == item
    });
    let (at, event) = matches.next()?;
    let open = &event["payload"];
    let spell = &open["sourceAbilityRef"]["cardInstanceId"];
    if matches.next().is_some()
        || open["itemKind"] != "spell"
        || spell == card
        || !spell.is_string()
        || list(&p["targetIds"]).len() != 1
        || !list(&frame["candidateSet"]).contains(&p["targetIds"][0])
        || frame["operatingPlayerId"] != c["issuedBy"]
        || active.iter().any(|e| {
            let d = &e["payload"];
            (e["type"] == "resolutionChainClosed" && d["chainId"] == chain)
                || (matches!(
                    e["type"].as_str(),
                    Some("resolutionItemSettled" | "resolutionItemResolving")
                ) && d["itemId"] == item
                    && (d["chainId"].is_null() || d["chainId"] == chain))
        })
        || !active[at + 1..].iter().any(|e| {
            e["type"] == "resolutionItemConfirmed"
                && e["payload"]["itemId"] == item
                && e["payload"]["chainId"] == chain
        })
        || !span.iter().any(|e| {
            e["type"] == "targetsChosen"
                && e["commandId"] == c["commandId"]
                && e["payload"]["frameId"] == p["frameId"]
                && e["payload"]["by"] == c["issuedBy"]
                && e["payload"]["targetIds"] == p["targetIds"]
        })
    {
        return None;
    }
    span.iter()
        .any(|e| {
            let d = &e["payload"];
            e["type"] == "effectResolved"
                && e["commandId"] == c["commandId"]
                && d["chainId"] == chain
                && d["sourceAbilityRef"]["cardInstanceId"] == card
                && matches!(list(&d["targetIds"]),[v] if v==spell)
        })
        .then_some(spell)
}

// 有些授予的能力在外部按宿主登记，原生按提供能力的装备登记。
// 仅在物理宿主、能力序号、授予来源与最近贴附记录完全一致时转换。
fn trigger_source<'a>(trigger: &'a Value, before: &[Value]) -> Option<&'a Value> {
    let host = &trigger["sourceCardId"];
    let card = &trigger["triggerContext"]["lastKnownCard"];
    let index = trigger["abilityIndex"].as_u64()? as usize;
    let ability = &card["abilities"][index];
    if ability["sourceType"] != "equipment" {
        return Some(host);
    }
    let donor = &ability["sourceCardId"];
    let last = before.iter().rev().find(|e| {
        matches!(
            e["type"].as_str(),
            Some("equipmentAttached" | "equipmentDetached")
        ) && e["payload"]["equipmentCardId"] == *donor
    })?;
    (card["id"] == *host
        && host.is_string()
        && donor.is_string()
        && last["type"] == "equipmentAttached"
        && last["payload"]["targetUnitId"] == *host
        && last["payload"]["playerId"] == trigger["ownerId"])
        .then_some(donor)
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rb_bridge_022_counter_of_added_spell_requires_a_unique_live_item() {
        let c = json!({"commandId":"cmd","issuedBy":"a","payload":{"frameId":"f","targetIds":["second"]}});
        let frame = json!({"candidateSet":["first","second"],"operatingPlayerId":"a","resume":{"chainId":"k","sourceCardId":"counter"}});
        let before = vec![
            json!({"type":"resolutionChainOpened","payload":{"chainId":"k","itemKind":"spell","itemId":"first","sourceAbilityRef":{"cardInstanceId":"other"}}}),
            json!({"type":"resolutionItemAdded","payload":{"chainId":"k","itemKind":"spell","itemId":"second","sourceAbilityRef":{"cardInstanceId":"spell"}}}),
            json!({"type":"resolutionItemConfirmed","payload":{"chainId":"k","itemId":"second"}}),
        ];
        let span = [
            json!({"type":"targetsChosen","commandId":"cmd","payload":{"frameId":"f","by":"a","targetIds":["second"]}}),
            json!({"type":"effectResolved","commandId":"cmd","payload":{"chainId":"k","sourceAbilityRef":{"cardInstanceId":"counter"},"targetIds":["spell"]}}),
        ];
        assert_eq!(
            chain_target(&c, &frame, &before, &span),
            Some(&json!("spell"))
        );
        for kind in [
            "resolutionItemAdded",
            "resolutionItemResolving",
            "resolutionItemSettled",
            "resolutionChainClosed",
        ] {
            let mut bad = before.clone();
            bad.push(json!({"type":kind,"payload":{"chainId":"k","itemId":"second"}}));
            assert!(chain_target(&c, &frame, &bad, &span).is_none());
        }
        for (i, key, value) in [
            (1, "chainId", "other"),
            (2, "itemId", "first"),
            (1, "itemKind", "skill"),
        ] {
            let mut bad = before.clone();
            bad[i]["payload"][key] = json!(value);
            assert!(chain_target(&c, &frame, &bad, &span).is_none());
        }
    }

    #[test]
    fn rb_bridge_007_granted_trigger_uses_the_attached_source() {
        let trigger = json!({"abilityIndex":0,"ownerId":"A","sourceCardId":"unit","triggerContext":{"lastKnownCard":{"id":"unit","abilities":[{"sourceType":"equipment","sourceCardId":"gear"}]}}});
        let before = [
            json!({"type":"equipmentAttached","payload":{"playerId":"A","equipmentCardId":"gear","targetUnitId":"unit"}}),
            json!({"type":"equipmentDetached","payload":{"equipmentCardId":"gear"}}),
        ];
        assert_eq!(trigger_source(&trigger, &before[..1]), Some(&json!("gear")));
        assert!(trigger_source(&trigger, &before).is_none());
    }

    #[test]
    fn rb_bridge_003_counter_requires_confirmed_item_and_same_spell() {
        let c = json!({"commandId":"c","issuedBy":"a","payload":{"frameId":"f","targetIds":["i"]}});
        let frame = json!({"candidateSet":["i"],"operatingPlayerId":"a","resume":{"chainId":"k","sourceCardId":"counter"}});
        let mut before = vec![
            json!({"type":"resolutionChainOpened","payload":{"chainId":"k","itemKind":"spell","itemId":"i","sourceAbilityRef":{"cardInstanceId":"spell"}}}),
            json!({"type":"resolutionItemConfirmed","payload":{"chainId":"k","itemId":"i"}}),
        ];
        let span = [
            json!({"type":"targetsChosen","commandId":"c","payload":{"frameId":"f","by":"a","targetIds":["i"]}}),
            json!({"type":"effectResolved","commandId":"c","payload":{"chainId":"k","sourceAbilityRef":{"cardInstanceId":"counter"},"targetIds":["spell"]}}),
        ];
        assert_eq!(
            chain_target(&c, &frame, &before, &span),
            Some(&json!("spell"))
        );
        assert!(chain_target(&c, &frame, &before[..1], &span).is_none());
        before.push(json!({"type":"resolutionItemSettled","payload":{"itemId":"i"}}));
        assert!(chain_target(&c, &frame, &before, &span).is_none());
    }
}
