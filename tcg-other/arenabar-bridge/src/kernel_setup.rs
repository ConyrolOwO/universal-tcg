//! 开局只由来源牌序和物理副本关系决定。玩家和副本标识均不进入 Plan。

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tcg_core::{
    SeatId,
    deck_validator::LegalityPolicy,
    random::{RngError, RngSource},
};
use tcg_pack::{DeckEntry, DeckMeta, DeckSpec, PackView};
use tcg_riftbound::{
    duel::{
        Duel, RiftboundSession,
        checkpoint::{CheckpointRandom, MatchOrigin},
    },
    setup::{Opening, OpeningProgress, PreparedOpening, SeatZone},
};

use crate::card_map::CardMap;

pub const MULLIGAN_ID: u32 = 1;
const HAND: usize = 4;
const MAIN: usize = 39;
const RUNES: usize = 12;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plan {
    /// 席位固定为 initialSnapshot.playerOrder，后续快照会按先手重新排列。
    pub first: u8,
    pub fields: [String; 2],
    pub mulligans: [Vec<usize>; 2],
    /// 开局之后有来源证据的回收排序磁带。旧版无此字段，按空磁带处理。
    #[serde(default)]
    pub recycle_words: Vec<u64>,
    seats: [Seat; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Seat {
    legend: String,
    chosen_champion: String,
    extra_legends: Vec<String>,
    battlefields: Vec<String>,
    /// 堆顶在前，前四张是首次发牌，随后是调度补牌。
    main: Vec<String>,
    runes: Vec<String>,
    sideboard: Vec<String>,
    /// 内核按选票顺序回收后以一次抛币决定是否倒置。
    reverse_pair: bool,
}

#[derive(Clone, Debug)]
pub struct TapeRng {
    words: Arc<[u64]>,
    cursor: usize,
}

impl TapeRng {
    pub fn remaining(&self) -> usize {
        self.words.len() - self.cursor
    }
}

impl RngSource for TapeRng {
    fn next_u64(&mut self) -> Result<u64, RngError> {
        let word = *self.words.get(self.cursor).ok_or(RngError::TapeExhausted {
            cursor: self.cursor,
        })?;
        self.cursor += 1;
        Ok(word)
    }
}

fn array(value: &Value) -> Result<&[Value]> {
    Ok(value.as_array().context("missing setup array")?)
}

fn id(card: &Value) -> Result<&str> {
    card["id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .context("missing card instance")
}

fn ids(cards: &[Value]) -> Result<Vec<&str>> {
    cards.iter().map(id).collect()
}

fn strings(values: &Value) -> Result<Vec<&str>> {
    array(values)?
        .iter()
        .map(|v| v.as_str().context("invalid card reference"))
        .collect()
}

fn same_members(mut left: Vec<&str>, mut right: Vec<&str>) -> bool {
    left.sort_unstable();
    right.sort_unstable();
    left == right && left.windows(2).all(|w| w[0] != w[1])
}

// 某些版本提交时将清单排序，事件则记录重新洗牌后的次序。换备按区域核对三份
// 物理副本集合，禁止重复或跨区替换。实际发牌顺序仍由调度前的快照给出。
fn section_matches(mut dealt: Vec<&str>, submitted: &Value, resolved: &Value) -> Result<bool> {
    let mut submitted = strings(submitted)?;
    let mut resolved = strings(resolved)?;
    dealt.sort_unstable();
    submitted.sort_unstable();
    resolved.sort_unstable();
    Ok(dealt == resolved && submitted == resolved && dealt.windows(2).all(|w| w[0] != w[1]))
}

fn main_and_sideboard(player: &Value) -> Result<Vec<&str>> {
    let mut result = Vec::with_capacity(MAIN + 11);
    for key in ["mainDeck", "sideboard", "hand"] {
        for card in array(&player[key])? {
            result.push(id(card)?);
        }
    }
    result.push(id(&player["heroSlot"])?);
    result.sort_unstable();
    Ok(result)
}

struct Setup<'a> {
    initial: &'a Value,
    dealt: &'a Value,
    final_state: &'a Value,
    commands: &'a [Value],
    events: &'a [Value],
}

impl<'a> Setup<'a> {
    fn new(replay: &'a Value, summary: &'a Value) -> Result<Self> {
        let events = array(&replay["events"])?;
        let events = &events[..events
            .iter()
            .position(|v| v["type"] == "turnAdvanced")
            .unwrap_or(events.len())];
        let mut snapshots = events
            .iter()
            .rev()
            .filter(|v| v["type"] == "setupSnapshotApplied")
            .map(|v| &v["payload"]["snapshot"]);
        let final_state = snapshots.next().context("no setup snapshot")?;
        let dealt = snapshots
            .next()
            .context("incomplete setup before mulligan")?;
        Ok(Self {
            initial: &replay["initialSnapshot"],
            dealt,
            final_state,
            commands: array(&summary["commands"])?,
            events,
        })
    }

    // 以命令和结果做双向核对。BO3 首局可以没有换备，第三局战场也可能已锁定。
    fn pair(
        &self,
        action: &str,
        event: &str,
        player: &str,
        by: &str,
    ) -> Result<Option<(&Value, &Value)>> {
        let any = by.is_empty();
        let matches = |row: &&Value| any || row["payload"][by] == player;
        let mut inputs = self
            .commands
            .iter()
            .filter(|v| v["type"] == action)
            .filter(matches);
        let mut results = self
            .events
            .iter()
            .filter(|v| v["type"] == event)
            .filter(matches);
        match (inputs.next(), results.next()) {
            (None, None) => Ok(None),
            (Some(c), Some(e)) => {
                let issuer = if by == "forPlayerId" {
                    "choosingPlayerId"
                } else {
                    "playerId"
                };
                ensure!(results.next().is_none(), "duplicate {event}");
                ensure!(
                    c["commandId"].is_string()
                        && c["commandId"] == e["commandId"]
                        && c["issuedBy"].is_string()
                        && c["issuedBy"] == c["payload"][issuer],
                    "unlinked {action}"
                );
                // 已接受命令之后的网络重发只有在发起者、内容一致且无任何事件时才能折叠。
                for retry in inputs {
                    ensure!(
                        retry["commandId"].is_string()
                            && retry["issuedBy"] == c["issuedBy"]
                            && retry["payload"] == c["payload"]
                            && !self
                                .events
                                .iter()
                                .any(|v| v["commandId"] == retry["commandId"]),
                        "conflicting {action}"
                    );
                }
                Ok(Some((&c["payload"], &e["payload"])))
            }
            _ => bail!("missing {action} or {event}"),
        }
    }

    fn first(&self, players: &[Value]) -> Result<u8> {
        let first = &self.final_state["currentTurn"];
        let seat = players
            .iter()
            .position(|p| p == first)
            .context("invalid first player")?;
        let (command, event) = self
            .pair("chooseFirstPlayer", "firstPlayerChosen", "", "")?
            .context("missing first player choice")?;
        let chooser = &command["playerId"];
        let choice = &command["choice"];
        ensure!(
            event["winnerId"] == *chooser
                && choice == &event["choice"]
                && ((choice == "first" && chooser == first)
                    || (choice == "second" && chooser == &players[1 - seat]))
                && first == &event["firstPlayerId"]
                && first == &self.dealt["currentTurn"]
                && first == &self.final_state["playerOrder"][0],
            "first player mismatch"
        );
        Ok(seat as u8)
    }

    fn seat(&self, player: &str, cards: &CardMap) -> Result<(Seat, String, Vec<usize>)> {
        let original = &self.initial["players"][player];
        let before = &self.dealt["players"][player];
        let after = &self.final_state["players"][player];
        let snapshot = |p: &Value| p["id"] == player;
        ensure!(
            [original, before, after].into_iter().all(snapshot),
            "missing player in setup snapshot"
        );
        let hand = ids(array(&before["hand"])?)?;
        let deck = ids(array(&before["mainDeck"])?)?;
        ensure!(hand.len() == HAND, "incomplete initial deal");
        ensure!(deck.len() + HAND == MAIN, "nonstandard main deck size");
        let mut physical = hand.clone();
        physical.extend(&deck);
        let side = ids(array(&before["sideboard"])?)?;
        let champion = id(&before["heroSlot"])?;
        let full = main_and_sideboard(original)?;
        ensure!(
            full.windows(2).all(|p| p[0] != p[1])
                && full == main_and_sideboard(before)?
                && full == main_and_sideboard(after)?,
            "physical cards changed during setup"
        );
        ensure!(
            id(&after["heroSlot"])? == champion && ids(array(&after["sideboard"])?)? == side,
            "mulligan changed champion or sideboard"
        );
        if let Some((input, result)) =
            self.pair("submitSideboard", "sideboardResolved", player, "playerId")?
        {
            ensure!(
                input["heroSlotCardInstanceId"] == result["finalHeroSlotCardId"]
                    && result["finalHeroSlotCardId"] == champion
                    && section_matches(
                        physical,
                        &input["mainDeckCardInstanceIds"],
                        &result["finalMainDeckCardIds"],
                    )?
                    && section_matches(
                        side,
                        &input["sideboardCardInstanceIds"],
                        &result["finalSideboardCardIds"],
                    )?,
                "sideboard command mismatch"
            );
        } else {
            ensure!(
                id(&original["heroSlot"])? == champion
                    && same_members(physical, ids(array(&original["mainDeck"])?)?),
                "unrecorded sideboard change"
            );
        }

        let active = id(&after["activeBattlefield"])?;
        ensure!(
            id(&before["activeBattlefield"])? == active
                && ids(array(&original["battlefieldCards"])?)?.contains(&active),
            "selected battlefield mismatch"
        );
        if let Some((input, result)) = self.pair(
            "confirmOpponentBattlefield",
            "opponentBattlefieldConfirmed",
            player,
            "forPlayerId",
        )? {
            // BO1 通常由对手确认，BO3 也使用同名命令但由本人从剩余候选中选择。
            ensure!(
                result["pickedCardId"] == active
                    && result["choosingPlayerId"] == input["choosingPlayerId"]
                    && array(&self.initial["playerOrder"])?.contains(&input["choosingPlayerId"])
                    && strings(&result["candidateIds"])?.contains(&active)
                    && (input["cardId"].is_null() || input["cardId"] == active),
                "battlefield command mismatch"
            );
        }

        let (input, result) = self
            .pair("submitMulligan", "mulliganResolved", player, "playerId")?
            .context("missing mulligan")?;
        let swapped = strings(&result["swappedCardIds"])?;
        ensure!(
            same_members(swapped.clone(), strings(&input["cardInstanceIds"])?),
            "mulligan command mismatch"
        );
        let (selected, reverse_pair) = mulligan(
            &hand,
            &deck,
            &swapped,
            &strings(&result["drawnCardIds"])?,
            &ids(array(&after["hand"])?)?,
            &ids(array(&after["mainDeck"])?)?,
        )?;

        // 必须使用注册时的副本解析卡面，换备后简化快照可能已剥离异画元数据。
        let mut registered = std::collections::HashMap::new();
        for key in [
            "mainDeck",
            "sideboard",
            "runeDeck",
            "battlefieldCards",
            "secondaryLegendCards",
            "hand",
        ] {
            for card in array(&original[key])? {
                ensure!(
                    registered.insert(id(card)?, card).is_none(),
                    "duplicate physical card"
                );
            }
        }
        for key in ["legendCard", "heroSlot"] {
            let card = &original[key];
            ensure!(
                registered.insert(id(card)?, card).is_none(),
                "duplicate physical card"
            );
        }
        for state in [before, after] {
            ensure!(
                id(&state["legendCard"])? == id(&original["legendCard"])?,
                "legend changed"
            );
            for key in ["runeDeck", "battlefieldCards", "secondaryLegendCards"] {
                ensure!(
                    ids(array(&state[key])?)? == ids(array(&original[key])?)?,
                    "unexpected {key} change"
                );
            }
        }
        for key in [
            "mainDeck",
            "hand",
            "runeDeck",
            "battlefieldCards",
            "secondaryLegendCards",
            "sideboard",
            "heroSlot",
            "legendCard",
        ] {
            let values = if let Some(values) = after[key].as_array() {
                values.as_slice()
            } else {
                std::slice::from_ref(&after[key])
            };
            for card in values {
                let source = registered
                    .get(id(card)?)
                    .context("unregistered card in final setup")?;
                ensure!(
                    source["templateId"] == card["templateId"] && source["color"] == card["color"],
                    "card face changed after mulligan"
                );
            }
        }
        let slug = |card: &Value| -> Result<String> {
            let source = registered.get(id(card)?).context("unknown physical card")?;
            ensure!(
                source["templateId"] == card["templateId"],
                "card face changed"
            );
            let (def, _) = cards.resolve(source).context("unmapped_card in opening")?;
            Ok(cards.slug(def).to_owned())
        };
        let collect = |key: &str| {
            array(&before[key])?
                .iter()
                .map(slug)
                .collect::<Result<Vec<_>>>()
        };
        let mut main = collect("hand")?;
        main.extend(collect("mainDeck")?);
        let seat = Seat {
            legend: slug(&before["legendCard"])?,
            chosen_champion: slug(&before["heroSlot"])?,
            extra_legends: collect("secondaryLegendCards")?,
            battlefields: collect("battlefieldCards")?,
            main,
            runes: collect("runeDeck")?,
            sideboard: collect("sideboard")?,
            reverse_pair,
        };
        Ok((seat, slug(&after["activeBattlefield"])?, selected))
    }
}

fn mulligan(
    hand: &[&str],
    deck: &[&str],
    swapped: &[&str],
    drawn: &[&str],
    after_hand: &[&str],
    after_deck: &[&str],
) -> Result<(Vec<usize>, bool)> {
    let count = swapped.len();
    ensure!(
        count <= 2 && deck.get(..count) == Some(drawn),
        "mulligan draw mismatch"
    );
    let mut selected = Vec::new();
    let mut kept = Vec::new();
    for (index, card) in hand.iter().enumerate() {
        if swapped.contains(card) {
            selected.push(index);
        } else {
            kept.push(*card);
        }
    }
    kept.extend_from_slice(drawn);
    ensure!(
        selected.len() == count && kept == after_hand,
        "mulligan hand mismatch"
    );
    let tail = after_deck
        .strip_prefix(&deck[count..])
        .context("mulligan deck drift")?;
    let mut recycled: Vec<_> = selected.iter().map(|&i| hand[i]).collect();
    let reverse_pair = count == 2 && tail != recycled;
    if reverse_pair {
        recycled.reverse();
    }
    ensure!(tail == recycled, "mulligan recycle mismatch");
    Ok((selected, reverse_pair))
}

pub fn extract(replay: &Value, summary: &Value, cards: &CardMap) -> Result<Plan> {
    let setup = Setup::new(replay, summary)?;
    let players = array(&setup.initial["playerOrder"])?;
    ensure!(
        players.len() == 2 && players[0] != players[1],
        "invalid seat order"
    );
    let first = setup.first(players)?;
    let get = |seat: usize| setup.seat(players[seat].as_str().context("invalid player")?, cards);
    let (a, fa, ma) = get(0)?;
    let (b, fb, mb) = get(1)?;
    Ok(Plan {
        first,
        fields: [fa, fb],
        mulligans: [ma, mb],
        recycle_words: Vec::new(),
        seats: [a, b],
    })
}

impl Seat {
    fn deck(&self, index: usize) -> DeckSpec {
        let mut sections = std::collections::BTreeMap::new();
        for (section, values) in [
            ("legend", std::slice::from_ref(&self.legend)),
            (
                "chosen_champion",
                std::slice::from_ref(&self.chosen_champion),
            ),
            ("battlefields", self.battlefields.as_slice()),
            ("main", self.main.as_slice()),
            ("runes", self.runes.as_slice()),
            ("sideboard", self.sideboard.as_slice()),
            ("extra_legends", self.extra_legends.as_slice()),
        ] {
            if !values.is_empty() {
                sections.insert(
                    section.into(),
                    values
                        .iter()
                        .map(|id| DeckEntry {
                            card_id: id.clone(),
                            count: 1,
                            preferred_printing_id: None,
                        })
                        .collect(),
                );
            }
        }
        DeckSpec {
            game_id: "riftbound".into(),
            name: format!("seat_{index}"),
            target_format: Some("standard".into()),
            sections,
            metadata: DeckMeta {
                origin_kind: "arenabar".into(),
                ..Default::default()
            },
        }
    }

    /// 导出聚合副本数后的标准 BO1 构筑（用于自博弈卡组池，按卡号排序并去重备牌噪音）。
    fn canonical_deck(&self) -> DeckSpec {
        let mut sections = std::collections::BTreeMap::new();
        for (section, values) in [
            ("legend", std::slice::from_ref(&self.legend)),
            (
                "chosen_champion",
                std::slice::from_ref(&self.chosen_champion),
            ),
            ("battlefields", self.battlefields.as_slice()),
            ("main", self.main.as_slice()),
            ("runes", self.runes.as_slice()),
            ("extra_legends", self.extra_legends.as_slice()),
        ] {
            if !values.is_empty() {
                let mut counts = std::collections::BTreeMap::<&str, u8>::new();
                for id in values {
                    *counts.entry(id.as_str()).or_default() += 1;
                }
                sections.insert(
                    section.into(),
                    counts
                        .into_iter()
                        .map(|(card_id, count)| DeckEntry {
                            card_id: card_id.to_owned(),
                            count,
                            preferred_printing_id: None,
                        })
                        .collect(),
                );
            }
        }
        DeckSpec {
            game_id: "riftbound".into(),
            name: format!("arenabar:{}", self.legend),
            target_format: Some("standard".into()),
            sections,
            metadata: DeckMeta {
                origin_kind: "arenabar".into(),
                ..Default::default()
            },
        }
    }
}

impl Plan {
    /// 返回双席去重规范化后的 BO1 构筑清单。
    pub fn canonical_decks(&self) -> [DeckSpec; 2] {
        [
            self.seats[0].canonical_deck(),
            self.seats[1].canonical_deck(),
        ]
    }

    pub fn origin(&self) -> Result<MatchOrigin> {
        let first = usize::from(self.first);
        ensure!(first < 2, "invalid first seat");
        // 物理牌堆按顶到底输入。Fisher-Yates 每次都选自身，不改变任何副本的位置。
        let mut words = vec![u64::MAX; 2 * ((MAIN - 1) + (RUNES - 1))];
        for (i, seat) in self.seats.iter().enumerate() {
            ensure!(
                seat.main.len() == MAIN
                    && seat.runes.len() == RUNES
                    && seat.battlefields.len() == 3
                    && seat.sideboard.len() <= 10
                    && seat.extra_legends.len() <= 3,
                "invalid deck section size"
            );
            let field = seat
                .battlefields
                .iter()
                .position(|x| x == &self.fields[i])
                .context("unavailable battlefield")?;
            // 取每个等宽区间的中点，避开 uniform_below 的拒采区。
            words.push([u64::MAX / 6, u64::MAX / 2, u64::MAX / 6 * 5][field]);
        }
        let mut mulligans = [vec![], vec![]];
        for (slot, i) in [first, 1 - first].into_iter().enumerate() {
            let selected = &self.mulligans[i];
            ensure!(
                selected.len() <= 2
                    && selected.iter().all(|&p| p < HAND)
                    && selected.windows(2).all(|w| w[0] < w[1]),
                "invalid mulligan positions"
            );
            if selected.len() == 2 {
                words.push(if self.seats[i].reverse_pair {
                    u64::MAX
                } else {
                    0
                });
            } else {
                ensure!(!self.seats[i].reverse_pair, "unexpected pair flip");
            }
            mulligans[slot] = selected.iter().map(|&pos| pos as u16).collect();
        }
        words.extend_from_slice(&self.recycle_words);
        Ok(MatchOrigin {
            first: SeatId::new(self.first),
            decks: [self.seats[0].deck(0), self.seats[1].deck(1)],
            random: CheckpointRandom::Scripted(words),
            mulligans,
        })
    }

    fn check(
        &self,
        pack: &PackView<'_>,
        opening: &Opening<TapeRng>,
        completed: usize,
    ) -> Result<()> {
        let world = opening.world();
        let slug = |def: tcg_pack::CardDefId| {
            let card = &pack.body.cards[def.0 as usize];
            pack.body.strings[card.card_id.to_native() as usize].as_str()
        };
        ensure!(
            opening.first().index() == self.first,
            "kernel first seat mismatch"
        );
        for (index, seat) in self.seats.iter().enumerate() {
            let actor = SeatId::new(index as u8).context("invalid seat")?;
            let check_zone = |role, expected: &[String]| -> Result<()> {
                let zone = opening
                    .zones()
                    .owned(actor, role)
                    .context("no opening zone")?;
                let members = world.members(zone).context("no opening members")?;
                ensure!(
                    members.len() == expected.len()
                        && members.iter().zip(expected).all(|(&entity, id)| {
                            world.entity(entity).is_some_and(|state| {
                                state.owner == actor && slug(state.definition) == id
                            })
                        }),
                    "seat_{index} kernel {role:?} mismatch"
                );
                Ok(())
            };
            ensure!(
                slug(opening.battlefields()[index].definition) == self.fields[index],
                "kernel battlefield mismatch"
            );
            check_zone(SeatZone::Legend, std::slice::from_ref(&seat.legend))?;
            check_zone(
                SeatZone::Champion,
                std::slice::from_ref(&seat.chosen_champion),
            )?;
            check_zone(SeatZone::RuneDeck, &seat.runes)?;
            let (hand, deck) = seat.main.split_at(HAND);
            let turn = usize::from(index != usize::from(self.first));
            if turn < completed {
                let selected = &self.mulligans[index];
                let mut hand = hand.to_vec();
                let mut bottom = Vec::new();
                for &position in selected.iter().rev() {
                    bottom.push(hand.remove(position));
                }
                if !seat.reverse_pair {
                    bottom.reverse();
                }
                let (replacement, rest) = deck.split_at(selected.len());
                hand.extend_from_slice(replacement);
                let mut pile = rest.to_vec();
                pile.extend(bottom);
                check_zone(SeatZone::Hand, &hand)?;
                check_zone(SeatZone::Deck, &pile)?;
            } else {
                check_zone(SeatZone::Hand, hand)?;
                check_zone(SeatZone::Deck, deck)?;
            }
        }
        Ok(())
    }
}

/// 返回恰好完成 step 次调度的内核，0 为首次发牌后，2 为双方调度完成。
pub fn opening_at(
    pack: &PackView<'_>,
    plan: &Plan,
    step: usize,
    policy: LegalityPolicy,
) -> Result<Opening<TapeRng>> {
    ensure!(step <= 2, "opening step must be 0, 1 or 2");
    let origin = plan.origin()?;
    let CheckpointRandom::Scripted(words) = origin.random else {
        bail!("missing opening tape");
    };
    let prepared = PreparedOpening::new_with_policy(pack, origin.decks.each_ref(), policy)?;
    let mut opening = prepared.start(
        origin.first,
        TapeRng {
            words: words.into(),
            cursor: 0,
        },
    )?;
    plan.check(pack, &opening, 0)?;
    for (i, indices) in origin.mulligans.iter().take(step).enumerate() {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            bail!("missing mulligan ballot");
        };
        ensure!(
            request_id == MULLIGAN_ID && actor.index() == (plan.first ^ i as u8),
            "unexpected mulligan request"
        );
        let candidates = opening
            .observe(actor)
            .and_then(|o| o.candidates())
            .context("missing mulligan candidates")?;
        ensure!(candidates.len() == HAND, "invalid mulligan ballot");
        let handles = indices
            .iter()
            .map(|&pos| {
                candidates[usize::from(pos)]
                    .subject
                    .context("missing mulligan handle")
            })
            .collect::<Result<Vec<_>>>()?;
        opening.submit_mulligan(actor, request_id, &handles)?;
        plan.check(pack, &opening, i + 1)?;
    }
    Ok(opening)
}

/// 与原生 checkpoint 的 MatchOrigin::start 采用同一条 Beginning 交接路径。
pub fn start<'p>(
    pack: &PackView<'p>,
    plan: &Plan,
    policy: LegalityPolicy,
) -> Result<RiftboundSession<'p, TapeRng>> {
    let entry = opening_at(pack, plan, 2, policy)?
        .into_beginning()
        .context("missing beginning after mulligans")?;
    ensure!(
        entry.rng.remaining() == plan.recycle_words.len(),
        "opening tape consumption mismatch"
    );
    let duel = Duel::from_opening(pack, entry).map_err(anyhow::Error::from_boxed)?;
    let mut session = RiftboundSession::new(duel);
    session.enable_explicit_deflect()?;
    Ok(session)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::random::{shuffle, uniform_below};

    #[test]
    fn sideboarding_allows_reordering_but_preserves_each_copy_per_section() {
        use serde_json::json;
        let submitted = json!(["a1", "a2", "b"]);
        let resolved = json!(["b", "a1", "a2"]);
        let dealt = vec!["a2", "b", "a1"];
        assert!(section_matches(dealt.clone(), &submitted, &resolved).unwrap());
        let other_copy = json!(["a1", "a3", "b"]);
        assert!(!section_matches(dealt.clone(), &other_copy, &resolved).unwrap());
        assert!(!section_matches(dealt, &submitted, &other_copy).unwrap());
        let duplicate = json!(["a1", "a1"]);
        assert!(!section_matches(vec!["a1", "a1"], &duplicate, &duplicate).unwrap());
        assert!(section_matches(vec![], &json!([]), &json!([])).unwrap());
    }

    #[test]
    fn first_is_stable_under_reordering_and_identical_retries() {
        use serde_json::json;
        let players = [json!("a"), json!("b")];
        let state = json!({"currentTurn":"b","playerOrder":["b","a"]});
        let mut commands = [
            json!({"type":"chooseFirstPlayer","commandId":"c1","issuedBy":"a","payload":{"playerId":"a","choice":"second"}}),
            json!({"type":"chooseFirstPlayer","commandId":"c2","issuedBy":"a","payload":{"playerId":"a","choice":"second"}}),
        ];
        let event = json!({"type":"firstPlayerChosen","commandId":"c1","payload":{"winnerId":"a","firstPlayerId":"b","choice":"second"}});
        let check = |commands: &[Value], events: &[Value]| {
            Setup {
                initial: &Value::Null,
                dealt: &state,
                final_state: &state,
                commands,
                events,
            }
            .first(&players)
        };
        let events = std::slice::from_ref(&event);
        assert_eq!(check(&commands, events).unwrap(), 1);
        assert!(check(&commands, &[event.clone(), event.clone()]).is_err());
        assert!(
            check(
                &commands,
                &[event.clone(), json!({"type":"other","commandId":"c2"})]
            )
            .is_err()
        );
        commands[1]["payload"]["choice"] = json!("first");
        assert!(check(&commands, events).is_err());
        commands[1]["payload"]["choice"] = json!("second");
        commands[1]["issuedBy"] = json!("b");
        assert!(check(&commands, events).is_err());
    }

    #[test]
    fn tracks_swapped_copies_and_bottom_order() {
        let hand = ["a1", "b", "a2", "c"];
        let deck = ["u", "v", "w"];
        let after = ["b", "c", "u", "v"];
        let valid = mulligan(
            &hand,
            &deck,
            &["a2", "a1"],
            &["u", "v"],
            &after,
            &["w", "a2", "a1"],
        );
        assert_eq!(valid.unwrap(), (vec![0, 2], true));
        assert!(
            mulligan(
                &hand,
                &deck,
                &["a2", "a1"],
                &["u", "v"],
                &after,
                &["w", "a2", "a2"]
            )
            .is_err()
        );
        assert!(
            mulligan(
                &hand,
                &deck,
                &["a2", "a1"],
                &["v", "u"],
                &after,
                &["w", "a2", "a1"]
            )
            .is_err()
        );
    }

    fn fixture() -> Plan {
        let seat = Seat {
            legend: "l".into(),
            chosen_champion: "c".into(),
            extra_legends: vec![],
            battlefields: vec!["a".into(), "b".into(), "c".into()],
            main: vec!["u".into(); MAIN],
            runes: vec!["r".into(); RUNES],
            sideboard: vec![],
            reverse_pair: false,
        };
        Plan {
            first: 1,
            fields: ["c".into(), "a".into()],
            mulligans: [vec![0, 1], vec![1, 2]],
            recycle_words: Vec::new(),
            seats: [
                seat.clone(),
                Seat {
                    reverse_pair: true,
                    ..seat
                },
            ],
        }
    }

    #[test]
    fn tape_respects_field_and_actor_order_then_exhausts() {
        let mut plan = fixture();
        for (index, name) in ["a", "b", "c"].into_iter().enumerate() {
            plan.fields[1] = name.to_owned();
            let origin = plan.origin().unwrap();
            assert_eq!(origin.mulligans, [vec![1, 2], vec![0, 1]]);
            let CheckpointRandom::Scripted(words) = origin.random else {
                unreachable!()
            };
            let mut rng = TapeRng {
                words: words.into(),
                cursor: 0,
            };
            for count in [MAIN, RUNES, MAIN, RUNES] {
                let mut pile: Vec<_> = (0..count).collect();
                shuffle(&mut pile, &mut rng).unwrap();
                assert!(pile.is_sorted());
            }
            assert_eq!(uniform_below(&mut rng, 3), Ok(2));
            assert_eq!(uniform_below(&mut rng, 3), Ok(index as u64));
            assert_eq!(uniform_below(&mut rng, 2), Ok(1));
            assert_eq!(uniform_below(&mut rng, 2), Ok(0));
            assert!(matches!(
                rng.next_u64(),
                Err(RngError::TapeExhausted { .. })
            ));
        }
    }

    #[test]
    fn appends_recycle_evidence_after_opening_and_defaults_to_empty() {
        let mut legacy = serde_json::to_value(fixture()).unwrap();
        legacy.as_object_mut().unwrap().remove("recycle_words");
        let mut plan: Plan = serde_json::from_value(legacy).unwrap();
        assert!(plan.recycle_words.is_empty());
        let CheckpointRandom::Scripted(prefix) = plan.origin().unwrap().random else {
            unreachable!()
        };
        plan.recycle_words = vec![1, u64::MAX];
        let json = serde_json::to_vec(&plan).unwrap();
        let decoded: Plan = serde_json::from_slice(&json).unwrap();
        let CheckpointRandom::Scripted(words) = decoded.origin().unwrap().random else {
            unreachable!()
        };
        assert!(words.starts_with(&prefix));
        let mut rng = TapeRng {
            words: words.into(),
            cursor: prefix.len(),
        };
        assert_eq!(rng.remaining(), 2);
        assert_eq!(rng.next_u64(), Ok(1));
        assert_eq!(rng.remaining(), 1);
        assert_eq!(rng.next_u64(), Ok(u64::MAX));
        assert_eq!(rng.remaining(), 0);
    }

    #[test]
    fn rejects_out_of_bounds_replay_before_indexing() {
        let mut plan = fixture();
        plan.first = 2;
        assert!(plan.origin().is_err());
        plan.first = 1;
        plan.mulligans[1] = vec![0, HAND];
        assert!(plan.origin().is_err());
        plan.mulligans[1] = vec![0, 0];
        assert!(plan.origin().is_err());
        plan.mulligans[1] = vec![0, 2];
        plan.seats[0].main.clear();
        assert!(plan.origin().is_err());
    }
}
