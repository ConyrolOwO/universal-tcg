//! 按原始命令游标折叠事件。只把可比较的数值与卡包定义号带出原始局面。
use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use tcg_core::{EntityRef, SeatId, random::RngSource};
use tcg_riftbound::{duel::RiftboundSession, setup::SeatZone};

use crate::{card_map::CardMap, kernel_setup::Plan};

mod receipts;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Place {
    Base(u8),
    Field(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Unit {
    place: Place,
    controller: u8,
    definition: u32,
}

#[derive(Clone, Default, PartialEq, Eq)]
struct Frame {
    turn: u32,
    active: u8,
    scores: [u32; 2],
    hands: [usize; 2],
    units: Vec<Unit>,
}

impl Frame {
    fn kernel<R: RngSource + Clone>(session: &RiftboundSession<'_, R>) -> Self {
        let duel = session.duel();
        let world = duel.world();
        let zones = duel.zones();
        let turn = duel.turn();
        let mut frame = Frame {
            turn: turn.turn(),
            active: turn.active().index(),
            ..Self::default()
        };
        let mut collect = |zone, place| {
            for &entity in world.members(zone).unwrap_or_default() {
                let state = world.entity(entity).expect("live zone member");
                if duel.is_unit(EntityRef {
                    entity,
                    incarnation: state.incarnation,
                }) {
                    frame.units.push(Unit {
                        place,
                        controller: state.controller.index(),
                        definition: state.definition.0,
                    });
                }
            }
        };
        for i in 0..2 {
            let seat = SeatId::new(i as u8).unwrap();
            frame.scores[i] = turn.scores().points(seat).unwrap();
            let hand = zones.owned(seat, SeatZone::Hand).unwrap();
            frame.hands[i] = world.members(hand).unwrap().len();
            collect(
                zones.owned(seat, SeatZone::Base).unwrap(),
                Place::Base(seat.index()),
            );
        }
        for (i, field) in zones.active_battlefields(world).enumerate() {
            collect(field, Place::Field(i as u8));
        }
        frame.units.sort_unstable();
        frame
    }

    fn compare(&self, kernel: &Self) -> Option<Value> {
        let mut differences = serde_json::Map::new();
        macro_rules! check {
            ($name:ident) => {
                if self.$name != kernel.$name {
                    differences.insert(
                        stringify!($name).to_owned(),
                        json!({"source":self.$name, "kernel":kernel.$name}),
                    );
                }
            };
        }
        check!(turn);
        check!(active);
        check!(scores);
        check!(hands);
        check!(units);
        (!differences.is_empty()).then_some(Value::Object(differences))
    }
}

/// 源回放从调度后的 startPhase 起维护物理实例。相同定义的多份单位必须独立计数。
struct Board<'a> {
    players: [&'a str; 2],
    fields: HashMap<&'a str, u8>,
    definitions: HashMap<&'a str, u32>,
    tokens: HashSet<&'a str>,
    hands: [HashSet<&'a str>; 2],
    units: HashMap<&'a str, Unit>,
    // 装备获得单位类型时，沿用原来的控制者与位置。
    gear: HashMap<&'a str, (u8, Place)>,
    scores: [u32; 2],
    active: u8,
    turn: u32,
    round: u64,
    starting: bool,
}

fn string<'a>(object: &'a Value, key: &'static str) -> Result<&'a str> {
    object[key].as_str().context(key)
}

impl<'a> Board<'a> {
    fn new(replay: &'a Value, snapshot: &'a Value, cards: &CardMap, plan: &Plan) -> Result<Self> {
        // startPhase.playerOrder 已按先手重排，统一以文件初始顺序作为席位坐标系。
        let order = &replay["initialSnapshot"]["playerOrder"];
        let players = [
            order[0].as_str().context("seat 0")?,
            order[1].as_str().context("seat 1")?,
        ];
        let mut board = Self {
            players,
            fields: HashMap::new(),
            definitions: HashMap::new(),
            tokens: HashSet::new(),
            hands: Default::default(),
            units: HashMap::new(),
            gear: HashMap::new(),
            scores: [0; 2],
            active: plan.first,
            turn: 0,
            round: 0,
            starting: true,
        };
        for (i, id) in players.iter().enumerate() {
            let seat = &snapshot["players"][*id];
            let field = &seat["activeBattlefield"];
            let (definition, _) = cards.resolve(field).context("active battlefield mapping")?;
            ensure!(
                cards.slug(definition) == plan.fields[i],
                "active battlefield mismatch"
            );
            let live = snapshot["battlefields"]
                .as_array()
                .context("battlefields")?
                .iter()
                .find(|f| f["card"]["id"] == field["id"])
                .context("unlinked battlefield")?;
            ensure!(
                board.fields.insert(string(live, "id")?, i as u8).is_none(),
                "duplicate battlefield"
            );
            for pile in ["hand", "mainDeck", "sideboard", "heroSlot"] {
                let value = &seat[pile];
                let entries = value
                    .as_array()
                    .map_or(std::slice::from_ref(value), Vec::as_slice);
                for card in entries.iter().filter(|c| !c.is_null()) {
                    let instance = string(card, "id")?;
                    let (definition, _) =
                        cards.resolve(card).context("unmapped opening instance")?;
                    board.definitions.insert(instance, definition.0);
                    if pile == "hand" {
                        board.hands[i].insert(instance);
                    }
                }
            }
        }
        Ok(board)
    }

    fn seat(&self, value: &Value) -> Result<u8> {
        self.players
            .iter()
            .position(|p| value == *p)
            .map(|i| i as u8)
            .context("unknown seat")
    }

    fn place(&self, target: &Value, seat: u8) -> Result<Place> {
        if target["zone"] == "battlefield" || target["toZone"] == "battlefield" {
            let id = string(target, "battlefieldId")?;
            let site = self
                .fields
                .get(id)
                .copied()
                .or_else(|| {
                    self.fields.iter().find_map(|(instance, &index)| {
                        (index == 2 && id.starts_with("bf_indicator_") && id.ends_with(instance))
                            .then_some(index)
                    })
                })
                .context("unknown battlefield")?;
            return Ok(Place::Field(site));
        }
        ensure!(
            target["zone"] == "base"
                || target["zone"] == "unitArea"
                || target["toZone"] == "unitArea",
            "unit destination"
        );
        Ok(Place::Base(seat))
    }

    fn remove(&mut self, id: &str) {
        self.hands[0].remove(id);
        self.hands[1].remove(id);
        self.units.remove(id);
        self.gear.remove(id);
    }

    fn put(&mut self, id: &'a str, seat: u8, place: Place) -> Result<()> {
        // 移动不会改变映像已经复制的牌面；真正离场后才恢复物理定义。
        let definition = self
            .units
            .get(id)
            .map(|unit| unit.definition)
            .or_else(|| self.definitions.get(id).copied())
            .context("unknown unit instance")?;
        if let Some(current) = self.gear.get_mut(id) {
            *current = (seat, place);
        }
        self.units.insert(
            id,
            Unit {
                place,
                controller: seat,
                definition,
            },
        );
        Ok(())
    }

    fn snapshot(&self) -> Frame {
        let mut units: Vec<_> = self.units.values().copied().collect();
        units.sort_unstable();
        Frame {
            turn: self.turn,
            active: self.active,
            scores: self.scores,
            hands: self.hands.each_ref().map(HashSet::len),
            units,
        }
    }

    /// 返回该事件是否引入需要核验的状态边界。记录中的实例号只用于局内关联。
    fn apply(
        &mut self,
        event: &'a Value,
        resolve_indicator: impl FnOnce(&Value) -> Option<(u32, bool)>,
    ) -> Result<bool> {
        let kind = string(event, "type")?;
        let p = &event["payload"];
        let instance = || string(p, "cardInstanceId");
        match kind {
            "turnStatsReset" => {
                self.starting = true;
                return Ok(false);
            }
            "turnAdvanced" => {
                // 同一回合常有一次 endTurn 事件和一次系统事件。源 turnNumber 以轮为单位，
                // 内核 turn 按实际开始回合数计，额外回合也只会产生一次回合边界。
                let active = self.seat(&p["currentTurn"])?;
                let round = p["turnNumber"].as_u64().context("round")?;
                if self.starting {
                    ensure!(
                        (self.turn == 0 && round == 1 && self.active == active)
                            || (self.turn > 0 && (self.round..=self.round + 1).contains(&round)),
                        "round transition"
                    );
                    self.turn += 1;
                    self.active = active;
                    self.round = round;
                    self.starting = false;
                } else {
                    ensure!(
                        self.active == active && self.round == round,
                        "conflicting turn events"
                    );
                }
            }
            "scoreGranted" => {
                let seat = self.seat(&p["playerId"])? as usize;
                let points = u32::try_from(p["points"].as_u64().context("score amount")?)?;
                self.scores[seat] = self.scores[seat]
                    .checked_add(points)
                    .context("score overflow")?;
            }
            "cardsDrawn" | "cardsDiscarded" | "cardsReclaimed" | "unitsRecalled" => {
                let seat = self.seat(&p["playerId"])?;
                let ids = p["cardInstanceIds"].as_array().context("card instances")?;
                for value in ids {
                    let id = value.as_str().context("card instance")?;
                    if kind == "cardsDrawn" {
                        ensure!(!self.tokens.contains(id), "cannot draw a departed token");
                    }
                    if kind != "unitsRecalled" {
                        self.remove(id);
                    }
                    match kind {
                        "cardsDrawn" => {
                            self.hands[seat as usize].insert(id);
                        }
                        "unitsRecalled" => self.put(id, seat, Place::Base(seat))?,
                        _ => {}
                    }
                }
            }
            "cardPlayed" | "cardMoved" | "cardUnexiled" => {
                let id = instance()?;
                let token = self.tokens.contains(id);
                ensure!(
                    !(token && p["fromZone"] == "hand"),
                    "token cannot leave hand"
                );
                // CR 186.1。回手移动发生，衍生物到达手牌后立即消失。
                // 必须是已登记、仍在场的同一实物，普通卡仍按持有者增加手牌。
                if token && p["toZone"] == "hand" {
                    ensure!(
                        kind == "cardMoved"
                            && (self.units.contains_key(id) || self.gear.contains_key(id)),
                        "unlocated token returned to hand"
                    );
                }
                self.remove(id);
                match p["toZone"].as_str() {
                    Some("equipmentArea") => {
                        let seat = self.seat(p.get("playerId").unwrap_or(&p["ownerId"]))?;
                        let place = match p.get("targetLocation") {
                            Some(target) => self.place(target, seat)?,
                            None => Place::Base(seat),
                        };
                        self.gear.insert(id, (seat, place));
                    }
                    Some("unitArea" | "battlefield") => {
                        let seat = self.seat(p.get("playerId").unwrap_or(&p["ownerId"]))?;
                        let target = p.get("targetLocation").unwrap_or(p);
                        self.put(id, seat, self.place(target, seat)?)?;
                    }
                    Some("hand") => {
                        let seat = self.seat(
                            p.get("toPlayerId")
                                .or(p.get("playerId"))
                                .unwrap_or(&p["ownerId"]),
                        )?;
                        if !token {
                            self.hands[seat as usize].insert(id);
                        }
                    }
                    _ => {}
                }
            }
            "indicatorSpawned" => {
                let id = instance()?;
                let (definition, is_field) = resolve_indicator(p).context("unmapped indicator")?;
                if is_field {
                    // 第三处战场的实例编号由源内核组合生成，留到首次引用时按后缀关联。
                    self.fields.insert(id, 2);
                } else {
                    ensure!(
                        self.definitions.insert(id, definition).is_none(),
                        "duplicate indicator instance"
                    );
                    self.tokens.insert(id);
                    let seat = self.seat(&p["ownerId"])?;
                    if p["toZone"] == "equipmentArea" {
                        let place = match p.get("battlefieldId") {
                            Some(field) => Place::Field(
                                *self
                                    .fields
                                    .get(field.as_str().context("indicator site")?)
                                    .context("unknown indicator site")?,
                            ),
                            None => Place::Base(seat),
                        };
                        self.gear.insert(id, (seat, place));
                    } else {
                        self.put(id, seat, self.place(p, seat)?)?;
                    }
                }
            }
            "cardCopyProfileApplied" => {
                // 以结算事件为准。源实体也可能是已经复制过的映像。
                let source = string(p, "sourceCardId")?;
                let target = string(p, "targetCardId")?;
                let definition = self
                    .units
                    .get(source)
                    .context("unknown copy source")?
                    .definition;
                self.units
                    .get_mut(target)
                    .context("unknown copy recipient")?
                    .definition = definition;
            }
            "characteristicsChanged" if p["grant"]["scope"] == "animatedEquipment" => {
                let id = string(p, "targetCardId")?;
                let &(seat, place) = self.gear.get(id).context("unlocated animated equipment")?;
                self.put(id, seat, place)?;
            }
            "characteristicsRemoved" if p["scope"] == "animatedEquipment" => {
                self.units.remove(string(p, "targetCardId")?);
            }
            "unitMoved" => {
                let id = instance()?;
                let seat = self.seat(&p["playerId"])?;
                self.put(id, seat, self.place(&p["to"], seat)?)?;
            }
            "standbyPlaced" | "cardDestroyed" | "cardExiled" => self.remove(instance()?),
            "gameConceded" | "gameWon" | "resolutionItemSettled" | "combatSettled" => {}
            _ => return Ok(false),
        }
        Ok(true)
    }
}

struct Point {
    frame: Frame,
    sync: bool,
    error: Option<String>,
}

pub struct State(Vec<Point>);

impl State {
    pub fn new(replay: &Value, summary: &Value, cards: &CardMap, plan: &Plan) -> Result<Self> {
        let events = replay["events"].as_array().context("events")?;
        let commands = summary["commands"].as_array().context("commands")?;
        let start = events
            .iter()
            .position(|event| {
                event["type"] == "setupSnapshotApplied" && event["payload"]["step"] == "startPhase"
            })
            .context("missing startPhase snapshot")?;
        let mut board = Board::new(replay, &events[start]["payload"]["snapshot"], cards, plan)?;
        let mut points = Vec::with_capacity(commands.len());
        let mut error = None;
        let mut cursor = 0;
        for i in 0..commands.len() {
            let end = match commands.get(i + 1) {
                Some(next) => {
                    usize::try_from(next["cursorBefore"].as_u64().context("command cursor")?)?
                }
                None => events.len(),
            };
            ensure!(cursor <= end && end <= events.len(), "invalid event range");
            let mut sync = false;
            for event in events.get(cursor.max(start + 1)..end).unwrap_or_default() {
                if error.is_none() {
                    match board.apply(event, |p| {
                        let (definition, _) = cards.resolve(p)?;
                        Some((
                            definition.0,
                            cards.slug(definition) == "riftbound:baron-pit",
                        ))
                    }) {
                        Ok(boundary) => sync |= boundary,
                        Err(reason) => error = Some(reason.to_string()),
                    }
                }
            }
            cursor = end;
            points.push(Point {
                frame: board.snapshot(),
                sync: sync || error.is_some(),
                error: error.clone(),
            });
        }
        Ok(Self(points))
    }

    pub fn sync(&self, command_index: usize) -> bool {
        self.0.get(command_index).is_none_or(|point| point.sync)
    }

    pub fn unchanged(&self, first: usize, last: usize) -> bool {
        self.0.get(first..=last).is_some_and(|frames| {
            frames.first().is_some_and(|start| {
                frames
                    .iter()
                    .all(|p| p.error.is_none() && p.frame == start.frame)
            })
        })
    }

    pub fn diff<R: RngSource + Clone>(
        &self,
        command_index: usize,
        session: &RiftboundSession<'_, R>,
    ) -> Option<Value> {
        let Some(point) = self.0.get(command_index) else {
            return Some(json!({"source_error":"command index out of range"}));
        };
        if let Some(reason) = &point.error {
            return Some(json!({"source_error":reason}));
        }
        point.frame.compare(&Frame::kernel(session))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_events_do_not_double_count_turns_or_hand_transfers() {
        let events = json!([
            {"type":"turnAdvanced","payload":{"currentTurn":"b","turnNumber":1}},
            {"type":"cardsDrawn","payload":{"playerId":"b","cardInstanceIds":["copy-a","copy-b"]}},
            {"type":"cardMoved","payload":{"playerId":"b","cardInstanceId":"copy-a","toZone":"resolveArea"}},
            {"type":"cardPlayed","payload":{"playerId":"b","cardInstanceId":"copy-a","toZone":"unitArea"}},
            {"type":"unitMoved","payload":{"playerId":"b","cardInstanceId":"copy-a","to":{"zone":"battlefield","battlefieldId":"site"}}},
            {"type":"turnStatsReset","payload":{}},
            {"type":"turnAdvanced","payload":{"currentTurn":"a","turnNumber":1}},
            {"type":"turnAdvanced","payload":{"currentTurn":"a","turnNumber":1}},
            {"type":"indicatorSpawned","payload":{"ownerId":"b","cardInstanceId":"token","toZone":"unitArea"}},
            {"type":"scoreGranted","payload":{"playerId":"b","points":1}},
        ]);
        let mut board = Board {
            players: ["a", "b"],
            fields: HashMap::from([("site", 0)]),
            definitions: HashMap::from([("copy-a", 1), ("copy-b", 1)]),
            tokens: HashSet::new(),
            hands: Default::default(),
            units: HashMap::new(),
            gear: HashMap::new(),
            scores: [0; 2],
            active: 1,
            turn: 0,
            round: 0,
            starting: true,
        };
        for event in events.as_array().unwrap() {
            board.apply(event, |_| Some((2, false))).unwrap();
        }
        let frame = board.snapshot();
        assert_eq!(frame.turn, 2);
        assert_eq!(frame.active, 0);
        assert_eq!(frame.scores, [0, 1]);
        assert_eq!(frame.hands, [0, 1]);
        assert_eq!(
            frame.units,
            [
                Unit {
                    controller: 1,
                    place: Place::Base(1),
                    definition: 2
                },
                Unit {
                    controller: 1,
                    place: Place::Field(0),
                    definition: 1
                },
            ]
        );
    }

    #[test]
    fn copies_use_current_profile_through_movement_and_recall() {
        let events = json!([
            {"type":"cardPlayed","payload":{"playerId":"a","cardInstanceId":"donor","toZone":"unitArea"}},
            {"type":"indicatorSpawned","payload":{"ownerId":"a","cardInstanceId":"copy","toZone":"unitArea"}},
            {"type":"cardCopyProfileApplied","payload":{"targetCardId":"copy","sourceCardId":"donor"}},
            {"type":"unitMoved","payload":{"playerId":"a","cardInstanceId":"copy","to":{"zone":"battlefield","battlefieldId":"site"}}},
            {"type":"cardDestroyed","payload":{"cardInstanceId":"donor"}},
            {"type":"unitsRecalled","payload":{"playerId":"a","cardInstanceIds":["copy"]}},
            {"type":"indicatorSpawned","payload":{"ownerId":"b","cardInstanceId":"second","toZone":"unitArea"}},
            {"type":"cardCopyProfileApplied","payload":{"targetCardId":"second","sourceCardId":"copy"}},
        ]);
        let mut board = Board {
            players: ["a", "b"],
            fields: HashMap::from([("site", 0)]),
            definitions: HashMap::from([("donor", 42)]),
            tokens: HashSet::new(),
            hands: Default::default(),
            units: HashMap::new(),
            gear: HashMap::new(),
            scores: [0; 2],
            active: 0,
            turn: 1,
            round: 1,
            starting: false,
        };
        for event in events.as_array().unwrap() {
            board.apply(event, |_| Some((2, false))).unwrap();
        }
        assert_eq!(board.units["copy"].definition, 42);
        assert_eq!(board.units["second"].definition, 42);
        assert_eq!(board.units["second"].controller, 1);
        assert_eq!(board.definitions["copy"], 2);
    }

    #[test]
    fn rb_bridge_050_returning_a_spawned_token_does_not_create_a_hand_card() {
        let mut board = Board {
            players: ["a", "b"],
            fields: HashMap::new(),
            definitions: HashMap::from([("real", 18)]),
            tokens: HashSet::new(),
            hands: Default::default(),
            units: HashMap::new(),
            gear: HashMap::new(),
            scores: [0; 2],
            active: 0,
            turn: 1,
            round: 1,
            starting: false,
        };
        let events = json!([
            {"type":"indicatorSpawned","payload":{"ownerId":"b","cardInstanceId":"copy","toZone":"unitArea"}},
            {"type":"cardPlayed","payload":{"playerId":"b","cardInstanceId":"real","toZone":"unitArea"}},
            {"type":"cardMoved","payload":{"playerId":"b","cardInstanceId":"copy","fromZone":"unitArea","toZone":"hand"}},
            {"type":"cardMoved","payload":{"playerId":"b","cardInstanceId":"real","fromZone":"unitArea","toZone":"hand"}},
            {"type":"cardPlayed","payload":{"playerId":"b","cardInstanceId":"copy","fromZone":"hand","toZone":"unitArea"}}
        ]);
        for event in &events.as_array().unwrap()[..4] {
            board.apply(event, |_| Some((18, false))).unwrap();
        }
        assert_eq!(board.hands[1], HashSet::from(["real"]));
        assert!(board.units.is_empty());
        assert!(board.apply(&events[4], |_| None).is_err());
        assert!(board.apply(&events[2], |_| None).is_err());
    }

    #[test]
    fn duplicate_units_are_a_multiset() {
        let unit = Unit {
            place: Place::Field(1),
            controller: 0,
            definition: 42,
        };
        let source = Frame {
            units: vec![unit, unit],
            ..Frame::default()
        };
        let mut kernel = Frame {
            units: vec![unit],
            ..Frame::default()
        };
        assert!(source.compare(&kernel).unwrap().get("units").is_some());
        kernel.units.push(unit);
        assert!(source.compare(&kernel).is_none());
        kernel.units[0].controller = 1;
        assert!(source.compare(&kernel).is_some());
    }

    #[test]
    fn diagnostics_include_only_differing_coordinates() {
        let source = Frame {
            turn: 3,
            active: 1,
            scores: [2, 1],
            hands: [4, 2],
            ..Frame::default()
        };
        let kernel = Frame {
            turn: 3,
            active: 0,
            scores: [2, 1],
            hands: [4, 3],
            ..Frame::default()
        };
        assert_eq!(
            source.compare(&kernel),
            Some(json!({
                "active":{"source":1,"kernel":0},
                "hands":{"source":[4,2],"kernel":[4,3]}
            }))
        );
    }
}
