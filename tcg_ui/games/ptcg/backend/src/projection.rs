//! Serialize only seat-visible data. Never serialize the authoritative world.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tcg_core::{
    CardDefId, SeatId,
    choice::ChoiceSchema,
    observation::{CandidateAction, ObservationView, OpaqueHandle},
};
use tcg_ptcg::{
    DuelAction, DuelObservation, DuelProgress, DuelWindow, ReproductionPool, SetupChoiceKind,
    SetupObservation, SetupProgress, ZoneKind,
};

use crate::{events, game::Decks};

#[derive(Deserialize, Serialize)]
pub struct Card {
    pub id: String,
    pub key: String,
    pub name: String,
    kind: String,
    #[serde(default)]
    element: String,
    #[serde(default)]
    hp: u16,
    #[serde(default)]
    damage: u16,
    #[serde(default)]
    retreat: u16,
    #[serde(default)]
    energy: Vec<String>,
    #[serde(default)]
    stage: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    attacks: Vec<Attack>,
    #[serde(default)]
    weakness: String,
    #[serde(default)]
    resistance: String,
    #[serde(default)]
    ability: String,
    #[serde(default)]
    ace: bool,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    mark: String,
    #[serde(default)]
    subtype: String,
    #[serde(default)]
    pub prints: Vec<String>,
}

#[derive(Deserialize, Serialize)]
struct Attack {
    name: String,
    cost: Vec<String>,
    damage: String,
    #[serde(default)]
    text: String,
}

#[derive(Deserialize, Serialize)]
pub struct PendingCard {
    key: String,
    name: String,
    reason: String,
    prints: Vec<String>,
}

#[derive(Deserialize)]
pub struct Catalog {
    sha256: String,
    pub cards: Vec<Card>,
    #[serde(default)]
    pub pending: Vec<PendingCard>,
    pub decks: Decks,
    #[serde(skip)]
    indices: BTreeMap<CardDefId, usize>,
}

impl Catalog {
    pub fn load(bytes: &[u8], pack: &[u8], pool: &ReproductionPool<'_>) -> Result<Self, String> {
        let mut data: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if data.sha256 != format!("{:x}", Sha256::digest(pack)) {
            return Err("卡牌资料与规则包摘要不匹配，请重新生成".into());
        }
        for (index, card) in data.cards.iter().enumerate() {
            let id = pool
                .definition(&card.key)
                .ok_or_else(|| format!("卡池未收录 {}", card.key))?;
            if data.indices.insert(id, index).is_some() {
                return Err(format!("卡号重复 {}", card.key));
            }
        }
        if data.cards.len() != pool.definitions().count() {
            return Err("卡池和规则包数量不一致，请重新生成".into());
        }
        if data
            .pending
            .iter()
            .any(|c| pool.definition(&c.key).is_some())
        {
            return Err("待实现卡表中有已可使用的卡号".into());
        }
        Ok(data)
    }

    fn get(&self, id: CardDefId) -> &Card {
        &self.cards[self.indices[&id]]
    }

    pub fn name(&self, id: CardDefId) -> &str {
        &self.get(id).name
    }

    pub fn is_tool(&self, id: CardDefId) -> bool {
        self.get(id).subtype == "tool"
    }
}

struct Table<'a> {
    source: &'a Catalog,
    board: ObservationView<'a>,
    cards: BTreeMap<OpaqueHandle, Value>,
    trainer_labels: Vec<String>,
    shown_prizes: Vec<(SeatId, u16, CardDefId)>,
}

impl<'a> Table<'a> {
    fn new(source: &'a Catalog, board: ObservationView<'a>) -> Self {
        let cards = board
            .cards
            .iter()
            .map(|card| {
                let mut data = json!(source.get(card.definition));
                data["id"] = json!(card.handle.to_string());
                (card.handle, data)
            })
            .collect();
        Self {
            source,
            board,
            cards,
            trainer_labels: Vec::new(),
            shown_prizes: Vec::new(),
        }
    }

    fn enrich(&mut self, view: &DuelObservation<'_, '_>) {
        self.trainer_labels.clone_from(&view.trainer_labels);
        self.shown_prizes.clone_from(&view.shown_prizes);
        for stats in &view.field_stats {
            let tool = stats.tool.map(|id| self.cards[&id].clone());
            let tools = stats
                .tool
                .into_iter()
                .chain(stats.extra_tools.iter().copied().flatten())
                .map(|id| self.cards[&id].clone())
                .collect::<Vec<_>>();
            let host = self.cards.get_mut(&stats.host).unwrap();
            host["hp"] = json!(stats.max_hp);
            if host["subtype"] == "item" {
                host["kind"] = json!("pokemon");
                host["stage"] = json!("基础");
                host["element"] = json!("无");
                host["cannotRetreat"] = json!(true);
            }
            host["retreat"] = json!(stats.retreat);
            host["tool"] = json!(tool);
            host["tools"] = json!(tools);
        }
        for (handle, damage) in &view.damage {
            self.cards.get_mut(handle).unwrap()["damage"] = json!(damage);
        }
        for (handle, status) in &view.status {
            self.cards.get_mut(handle).unwrap()["status"] = json!(status);
        }
        for (energy, target) in &view.attached_energy {
            let element = if self.cards[energy]["subtype"] == "special_energy" {
                self.cards[energy]["name"].clone()
            } else {
                self.cards[energy]["element"].clone()
            };
            self.cards.get_mut(target).unwrap()["energy"]
                .as_array_mut()
                .unwrap()
                .push(element);
        }
        for (top, chain) in &view.evolution_stacks {
            let names: Vec<_> = chain
                .iter()
                .map(|id| self.cards[id]["name"].clone())
                .collect();
            self.cards.get_mut(top).unwrap()["under"] = json!(names);
        }
    }

    fn player(&self, seat: SeatId) -> Value {
        let zone = |kind: ZoneKind| {
            self.board
                .zones
                .iter()
                .find(|z| z.owner == Some(seat) && z.kind == kind as u8)
                .expect("PTCG initializes all zones per seat")
        };
        let visible = |kind| {
            self.board
                .cards_in(zone(kind).zone)
                .unwrap()
                .iter()
                .map(|card| &self.cards[&card.handle])
                .collect::<Vec<_>>()
        };
        json!({
            "hand": if seat == self.board.viewer { visible(ZoneKind::Hand) } else { vec![] },
            "handCount": zone(ZoneKind::Hand).total,
            "active": visible(ZoneKind::Active).first(),
            "stadium": visible(ZoneKind::Stadium).first(),
            "activeCount": zone(ZoneKind::Active).total,
            "bench": visible(ZoneKind::Bench),
            "benchCount": zone(ZoneKind::Bench).total,
            "deck": zone(ZoneKind::Deck).total,
            "discard": visible(ZoneKind::Discard),
            "prizes": zone(ZoneKind::Prize).total,
            "shownPrizes": self.shown_prizes.iter()
                .filter(|(owner, _, _)| *owner == seat)
                .map(|&(_, pos, id)| (pos, self.source.name(id)))
                .collect::<BTreeMap<_,_>>(),
            "attached": false, "retreated": false, "supported": false,
        })
    }

    fn describe(&self, handle: Option<OpaqueHandle>) -> String {
        let Some(handle) = handle else {
            return String::new();
        };
        let mut name = self.cards[&handle]["name"].as_str().unwrap().to_owned();
        for zone in self.board.zones {
            if zone.kind == ZoneKind::Bench as u8 {
                let cards = self.board.cards_in(zone.zone).unwrap();
                if let Some(i) = cards.iter().position(|c| c.handle == handle) {
                    name.push_str(&format!("（备战 {}）", i + 1));
                }
            }
        }
        name
    }

    fn option(
        &self,
        index: usize,
        action: &CandidateAction,
        setup: Option<SetupChoiceKind>,
    ) -> Result<Value, String> {
        let subject = self.describe(action.subject);
        let target = self.describe(action.target);
        let aux = action.aux;
        let mut data = json!({
            "index": index, "aux": aux, "subject": action.subject.map(|h| h.to_string()),
            "target": action.target.map(|h| h.to_string()),
        });
        let (kind, label) = if let Some(k) = setup {
            use SetupChoiceKind::*;
            let label = match k {
                FirstPlayer if aux == u16::from(self.board.viewer.index()) => "我要先攻".into(),
                FirstPlayer => "我要后攻".into(),
                Active => format!("派出 {subject}"),
                Bench | BonusBench => format!("{subject} 加入备战区"),
                MulliganBonus => format!("额外抽 {aux} 张"),
                KeepOpeningItem if aux == 1 => "使用卡比兽娃娃开局".into(),
                KeepOpeningItem => "展示手牌并重新抽取".into(),
            };
            (format!("{k:?}"), label)
        } else {
            use DuelAction::*;
            let k = [
                Bench,
                Attach,
                PlayItem,
                Retreat,
                Attack,
                EndTurn,
                PayRetreatEnergy,
                TakePrize,
                Promote,
                PayItem,
                SearchPokemon,
                Evolve,
                AttackChoice,
                Ability,
                Equip,
                PlayStadium,
                UseStadium,
                DiscardFossil,
                TrainerAnswer,
            ]
            .into_iter()
            .find(|&k| k as u16 == action.kind)
            .ok_or("未识别的对局选项")?;
            let label = match k {
                Bench => format!("{subject} 加入备战区"),
                Attach => format!("{subject} → {target}"),
                Equip => format!("道具 · {subject} → {target}"),
                PlayStadium => format!("竞技场 · {subject}"),
                UseStadium => format!("发动竞技场 · {subject}"),
                DiscardFossil if action.target.is_some() => {
                    format!("弃掉 {subject}，换上 {target}")
                }
                DiscardFossil if aux == 1 => format!("弃掉 {subject}（场上无宝可梦，判负）"),
                DiscardFossil => format!("弃掉 {subject}"),
                TrainerAnswer => self
                    .trainer_labels
                    .get(index)
                    .ok_or("未识别的训练家选项")?
                    .clone(),
                PlayItem => {
                    let subtype = action
                        .subject
                        .and_then(|h| self.cards[&h]["subtype"].as_str());
                    match subtype {
                        Some("supporter") => format!("支援者 · {subject}"),
                        Some("item") => format!("物品 · {subject}"),
                        _ => format!("使用 {subject}"),
                    }
                }
                Retreat => format!("撤退 · 换上 {target}"),
                Attack if aux >= u16::MAX - 3 => {
                    let tool = action
                        .subject
                        .and_then(|h| {
                            self.cards[&h]["tools"][usize::from(u16::MAX - aux)]["name"].as_str()
                        })
                        .ok_or("没有招式学习器")?;
                    format!("招式 · {tool}")
                }
                Attack => {
                    let observed = self
                        .board
                        .cards
                        .iter()
                        .find(|card| Some(card.handle) == action.subject)
                        .ok_or("没有攻击者")?;
                    let attack = self
                        .source
                        .get(observed.definition)
                        .attacks
                        .get(usize::from(aux))
                        .ok_or("缺少招式资料")?;
                    format!("招式 · {} {}", attack.name, attack.damage)
                }
                EndTurn => "结束回合".into(),
                PayRetreatEnergy | PayItem => format!("弃掉 {subject}"),
                TakePrize => match self
                    .shown_prizes
                    .iter()
                    .find(|&&(owner, pos, _)| owner == self.board.viewer && pos == aux)
                {
                    Some(&(_, _, id)) => {
                        format!("领取第 {} 张奖赏卡 · {}", aux + 1, self.source.name(id))
                    }
                    None => format!("领取第 {} 张奖赏卡", aux + 1),
                },
                Promote => format!("换上 {subject}"),
                AttackChoice if action.subject.is_none() && aux & 0x8000 != 0 => match aux & 0x7fff
                {
                    1 => "中毒",
                    2 => "灼伤",
                    3 => "混乱",
                    4 => "睡眠",
                    5 => "麻痹",
                    6 => "牌库",
                    7 => "弃牌区",
                    8 => "使用幸运奖励",
                    _ => "选择效果",
                }
                .to_owned(),
                AttackChoice if (5000..=5255).contains(&aux) => {
                    let card = action
                        .subject
                        .and_then(|h| self.cards.get(&h))
                        .ok_or("没有可选招式")?;
                    let name = card["attacks"][usize::from(aux - 5000)]["name"]
                        .as_str()
                        .ok_or("没有招式名称")?;
                    format!("{subject} · {name}")
                }
                AttackChoice if (5300..5309).contains(&aux) => format!(
                    "改为{}弱点",
                    ["斗", "雷", "超", "草", "火", "水", "恶", "钢", "龙"][usize::from(aux - 5300)]
                ),
                AttackChoice if (5400..5405).contains(&aux) => format!(
                    "使对手{}",
                    ["中毒", "灼伤", "睡眠", "麻痹", "混乱"][usize::from(aux - 5400)]
                ),
                AttackChoice if (5500..5502).contains(&aux) => {
                    if aux == 5500 {
                        "禁止物品".into()
                    } else {
                        "禁止支援者".into()
                    }
                }
                AttackChoice if (5600..5606).contains(&aux) => {
                    format!("选择第 {} 张奖赏卡", aux - 5599)
                }
                AttackChoice if aux == 5700 => "不使用".into(),
                AttackChoice if (6000..8000).contains(&aux) => {
                    format!("{} 个伤害指示物", aux - 6000)
                }
                AttackChoice if action.subject.is_none() => {
                    format!("随机排列后弃掉对手第 {aux} 张手牌")
                }
                AttackChoice if aux == u16::MAX => format!("缩减备战区 · 弃掉 {subject}"),
                SearchPokemon | AttackChoice => {
                    if let Some(handle) = action.subject {
                        data["card"] = self.cards[&handle].clone();
                    }
                    if k == AttackChoice {
                        format!("选择目标 · {subject}")
                    } else {
                        format!("选择 {subject}")
                    }
                }
                Evolve => format!("{target} 进化为 {subject}"),
                Ability => {
                    let ability = action
                        .subject
                        .and_then(|h| self.cards[&h]["ability"].as_str())
                        .unwrap_or_default();
                    let mut text = format!("{subject} · 特性 {ability}");
                    if action.target != action.subject {
                        text.push_str(&format!(" → {target}"));
                    }
                    text
                }
            };
            (format!("{k:?}"), label)
        };
        data["kind"] = json!(kind);
        data["label"] = json!(label);
        Ok(data)
    }

    fn state(
        &self,
        revision: u64,
        turn: u16,
        active: SeatId,
        setup: Option<SetupChoiceKind>,
        phase: &str,
        logs: Vec<String>,
    ) -> Result<Value, String> {
        let (min, max) = match self.board.choice_schema {
            Some(ChoiceSchema::Option) => (1, 1),
            Some(ChoiceSchema::Set { min, max }) => (min, max),
            None => (0, 0),
            _ => return Err("未知的选择类型".into()),
        };
        let options = self
            .board
            .candidates
            .unwrap_or_default()
            .iter()
            .enumerate()
            .map(|(i, a)| self.option(i, a, setup))
            .collect::<Result<Vec<_>, _>>()?;
        let mut players = [0, 1].map(|i| self.player(SeatId::new(i).unwrap()));
        if self.board.choice_schema.is_none() {
            for player in &mut players {
                player["hand"] = json!([]);
            }
        }
        Ok(json!({
            "revision": revision, "seat": self.board.viewer.index(), "turn": turn, "activePlayer":active.index(),
            "phase":phase, "players":players, "options":options, "min": min, "max":max, "logs":logs,
            "selection":matches!(self.board.choice_schema,Some(ChoiceSchema::Set {..})),
            "format":"简中标准 · 同机双人"
        }))
    }
}

pub fn opening(
    catalog: &Catalog,
    view: SetupObservation<'_>,
    progress: SetupProgress,
    revision: u64,
) -> Result<Value, String> {
    use SetupChoiceKind::*;
    let setup = view.choice.map(|c| c.kind);
    let phase = match setup {
        Some(FirstPlayer) => "选择先后攻",
        Some(Active) => "选择战斗宝可梦",
        Some(Bench | BonusBench) => "选择备战宝可梦",
        Some(MulliganBonus) => "选择额外抽卡数",
        Some(KeepOpeningItem) => "仅有卡比兽娃娃可登场，是否保留手牌？",
        None => "对局结束",
    };
    let logs = view
        .events
        .iter()
        .filter_map(|e| events::opening(catalog, e))
        .collect();
    let mut state = Table::new(catalog, view.board).state(
        revision,
        view.turn,
        view.first_player.unwrap_or(view.board.viewer),
        setup,
        phase,
        logs,
    )?;
    if let SetupProgress::DeckOut { winner } = progress {
        state["winner"] = json!(winner.index());
        state["reason"] = json!("对方牌库已空");
    }
    Ok(state)
}

pub fn playing(
    catalog: &Catalog,
    view: DuelObservation<'_, '_>,
    progress: DuelProgress,
    revision: u64,
) -> Result<Value, String> {
    use DuelWindow::*;
    let phase = match view.choice.map(|c| c.window) {
        Some(Main) => "主要阶段",
        Some(RetreatCost) => "支付撤退费用",
        Some(Prizes) => "选择奖赏卡",
        Some(Promote) => "选择新战斗宝可梦",
        Some(ItemCost) => "支付使用费用",
        Some(ItemSearch) => "选择卡牌",
        Some(AttackChoice) => "选择效果目标",
        None => "对局结束",
    };
    let logs = view
        .events
        .iter()
        .filter_map(|e| events::playing(catalog, e))
        .collect();
    let mut table = Table::new(catalog, view.board);
    table.enrich(&view);
    let mut state = table.state(revision, view.turn, view.active_player, None, phase, logs)?;
    for (seat, limit) in view.bench_limits.into_iter().enumerate() {
        state["players"][seat]["benchLimit"] = json!(limit);
    }
    let active = &mut state["players"][usize::from(view.active_player.index())];
    active["attached"] = json!(view.attached);
    active["retreated"] = json!(view.retreated);
    active["supported"] = json!(view.supported);
    match progress {
        DuelProgress::Finished(result) => {
            state["winner"] = json!(result.winner.index());
            state["reason"] = json!(events::reason(result.reason));
        }
        DuelProgress::TiebreakRequired => {
            state["reason"] = json!("双方同时满足胜利条件，需要加赛。")
        }
        _ => {}
    }
    Ok(state)
}
