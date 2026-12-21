//! One local, serialized match. Bind browser indices to the current seat's live ballot.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::Value;
use tcg_core::{CardDefId, SeatId, choice::ChoiceSchema, random::Xoshiro256PlusPlus};
use tcg_pack::PackView;
use tcg_ptcg::{
    Duel, DuelAnswer, DuelProgress, RandomSource, ReproductionPool, Setup, SetupAnswer,
    SetupChoiceKind, SetupProgress,
};

use crate::projection::{self, Catalog};

pub type Decks = [Vec<String>; 2];
type Rng = RandomSource<Xoshiro256PlusPlus>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Start {
    seed: Option<u64>,
    decks: Option<Decks>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub revision: u64,
    pub indices: Vec<u16>,
}

enum Game<'a> {
    Opening(Box<Setup<'a, Rng>>),
    Playing(Box<Duel<'a, Rng>>),
}

struct Initial {
    seed: u64,
    decks: [Vec<CardDefId>; 2],
}

pub struct App<'a> {
    view: &'a PackView<'a>,
    pool: ReproductionPool<'a>,
    pub catalog: Catalog,
    pub revision: u64,
    pub accepted: std::collections::HashSet<String>,
    // Submitting a move can consume the setup when it becomes a live duel.
    game: Option<Game<'a>>,
    initial: Initial,
    history: Vec<Vec<u16>>,
    pub state: Value,
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn validated(schema: ChoiceSchema, count: usize, indices: &[u16]) -> Result<(), String> {
    let allowed: Vec<u16> = (0..count as u16).collect();
    if schema.accepts_selection(&allowed, indices) {
        Ok(())
    } else {
        Err("请选择数量正确且不重复的有效选项".into())
    }
}

impl<'a> App<'a> {
    pub fn new(
        view: &'a PackView<'a>,
        pool: ReproductionPool<'a>,
        catalog: Catalog,
    ) -> Result<Self, String> {
        let mut app = Self {
            view,
            pool,
            catalog,
            revision: timestamp(),
            accepted: Default::default(),
            game: None,
            initial: Initial {
                seed: 0,
                decks: Default::default(),
            },
            history: Vec::new(),
            state: Value::Null,
        };
        app.start(Start {
            seed: None,
            decks: None,
        })?;
        Ok(app)
    }

    pub fn start(&mut self, start: Start) -> Result<(), String> {
        let resolve = |keys: &[String]| -> Result<Vec<CardDefId>, String> {
            if keys.len() != 60 {
                return Err("每副卡组需要恰好 60 张卡".into());
            }
            keys.iter()
                .map(|key| {
                    self.pool
                        .definition(key)
                        .ok_or_else(|| format!("不可用的卡牌 {key}"))
                })
                .collect()
        };
        let decks = start.decks.as_ref().unwrap_or(&self.catalog.decks);
        let initial = Initial {
            seed: match start.seed {
                Some(seed) => seed,
                None => getrandom::u64().map_err(|_| "无法获取随机种子")?,
            },
            decks: [resolve(&decks[0])?, resolve(&decks[1])?],
        };
        let game = self.opening(&initial)?;
        let (game, state) = self.advance(game, self.revision + 1)?;
        self.game = Some(game);
        self.state = state;
        self.revision += 1;
        self.initial = initial;
        self.history.clear();
        Ok(())
    }

    fn opening(&self, initial: &Initial) -> Result<Game<'a>, String> {
        let random = RandomSource(Xoshiro256PlusPlus::from_seed(initial.seed));
        let decks = [&initial.decks[0][..], &initial.decks[1][..]];
        Setup::new(self.pool.clone(), decks, None, random)
            .map(|setup| Game::Opening(Box::new(setup)))
            .map_err(|e| format!("卡组校验失败，请检查基础宝可梦及同名卡数量。{e}"))
    }

    pub fn answer(&mut self, answer: Answer) -> Result<(), String> {
        if answer.revision != self.revision {
            return Err("该操作已失效，请同步对局".into());
        }
        let game = self.game.as_mut().ok_or("请重新开局")?;
        // submit is transactional inside the kernel, including the random source.
        game.submit(&answer.indices)?;
        let moved = self.game.take().unwrap();
        let result = self.advance(moved, self.revision + 1);
        match result {
            Ok((game, state)) => {
                self.history.push(answer.indices);
                self.game = Some(game);
                self.state = state;
                self.revision += 1;
                Ok(())
            }
            Err(error) => {
                // A later continuation failed after submit. Restore just the accepted prefix.
                let (mut restored, _) =
                    self.advance(self.opening(&self.initial)?, self.revision)?;
                for indices in &self.history {
                    restored.submit(indices)?;
                    (restored, _) = self.advance(restored, self.revision)?;
                }
                self.game = Some(restored);
                Err(error)
            }
        }
    }

    fn advance(&self, mut game: Game<'a>, revision: u64) -> Result<(Game<'a>, Value), String> {
        if let Game::Opening(mut setup) = game {
            let progress = setup.advance().map_err(|e| e.to_string())?;
            match progress {
                SetupProgress::FirstMain { .. } => {
                    let duel = Duel::from_first_main(
                        setup.into_first_main().ok_or("开局尚未完成")?,
                        self.view,
                    )
                    .map_err(|e| e.to_string())?;
                    game = Game::Playing(Box::new(duel));
                }
                SetupProgress::AwaitingChoice { seat, .. }
                | SetupProgress::DeckOut { winner: seat } => {
                    let view = setup.observe(seat).map_err(|e| e.to_string())?;
                    let state = projection::opening(&self.catalog, view, progress, revision)?;
                    return Ok((Game::Opening(setup), state));
                }
            }
        }
        let Game::Playing(duel) = &mut game else {
            unreachable!()
        };
        let progress = duel.advance().map_err(|e| e.to_string())?;
        let seat = match progress {
            DuelProgress::AwaitingChoice { seat, .. } => seat,
            DuelProgress::Finished(result) => result.winner,
            DuelProgress::TiebreakRequired => SeatId::new(0).unwrap(),
        };
        let view = duel.observe(seat).map_err(|e| e.to_string())?;
        let state = projection::playing(&self.catalog, view, progress, revision)?;
        Ok((game, state))
    }
}

impl Game<'_> {
    fn submit(&mut self, indices: &[u16]) -> Result<(), String> {
        let finished = "对局已经结束";
        match self {
            Game::Opening(setup) => {
                let SetupProgress::AwaitingChoice { seat, id, kind } =
                    setup.advance().map_err(|e| e.to_string())?
                else {
                    return Err(finished.into());
                };
                let choice = setup
                    .observe(seat)
                    .map_err(|e| e.to_string())?
                    .choice
                    .ok_or("没有开局选项")?;
                validated(choice.schema, choice.options.len(), indices)?;
                let option = |index: u16| choice.options[usize::from(index)];
                let handle = |index| option(index).subject.ok_or("缺少卡牌句柄");
                let answer = match kind {
                    SetupChoiceKind::FirstPlayer => SetupAnswer::FirstPlayer(
                        SeatId::new(option(indices[0]).aux as u8).ok_or("无效席位")?,
                    ),
                    SetupChoiceKind::Active => SetupAnswer::Active(handle(indices[0])?),
                    SetupChoiceKind::KeepOpeningItem => {
                        SetupAnswer::KeepOpeningItem(option(indices[0]).aux == 1)
                    }
                    SetupChoiceKind::Bench | SetupChoiceKind::BonusBench => SetupAnswer::Bench(
                        indices
                            .iter()
                            .copied()
                            .map(handle)
                            .collect::<Result<_, _>>()?,
                    ),
                    SetupChoiceKind::MulliganBonus => {
                        SetupAnswer::MulliganBonus(option(indices[0]).aux)
                    }
                };
                setup.submit(seat, id, answer).map_err(|e| e.to_string())
            }
            Game::Playing(duel) => {
                let DuelProgress::AwaitingChoice { seat, id, .. } =
                    duel.advance().map_err(|e| e.to_string())?
                else {
                    return Err(finished.into());
                };
                let choice = duel
                    .observe(seat)
                    .map_err(|e| e.to_string())?
                    .choice
                    .ok_or("没有对局选项")?;
                validated(choice.schema, choice.options.len(), indices)?;
                let answer = match choice.schema {
                    ChoiceSchema::Option => DuelAnswer::Option(indices[0]),
                    ChoiceSchema::Set { .. } => DuelAnswer::Set(indices.to_vec()),
                    _ => return Err("暂不支持此种选择".into()),
                };
                duel.submit(seat, id, answer).map_err(|e| e.to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires TCG_DATA_DIR with a PTCG CN release"]
    fn standard_match_projection() {
        let assets = crate::assets::Assets::load().unwrap();
        let view = tcg_pack::read_pack(&assets.pack).unwrap();
        let pool = ReproductionPool::standard(&view).unwrap();
        let catalog = Catalog::load(&assets.ui, &assets.pack, &pool).unwrap();
        assets.release.verify_cards(&catalog).unwrap();
        let mut app = App::new(&view, pool, catalog).unwrap();
        let initial_revision = app.revision;
        assert!(
            app.start(Start {
                seed: None,
                decks: Some([vec![], vec![]])
            })
            .is_err()
        );
        assert!(
            app.answer(Answer {
                revision: initial_revision,
                indices: vec![0, 0]
            })
            .is_err()
        );
        assert_eq!(app.revision, initial_revision);
        for seed in [2402, 7, 42, 839, 20261221] {
            app.start(Start {
                seed: Some(seed),
                decks: None,
            })
            .unwrap();
            play_match(&mut app, initial_revision, seed);
        }
    }

    fn play_match(app: &mut App<'_>, initial_revision: u64, seed: u64) {
        let mut attacked = false;
        for _ in 0..500 {
            let state = &app.state;
            let actor = state["seat"].as_u64().unwrap() as usize;
            assert_eq!(
                state["players"][1 - actor]["hand"]
                    .as_array()
                    .unwrap()
                    .len(),
                0
            );
            let options = state["options"].as_array().unwrap();
            if state["reason"].is_string() {
                assert!(attacked && options.is_empty());
                return;
            }
            let max = state["max"].as_u64().unwrap() as usize;
            let priority = ["Bench", "Attach", "Evolve", "Attack", "EndTurn"];
            let mut ranked: Vec<_> = (0..options.len()).collect();
            ranked.sort_by_key(|&i| {
                priority
                    .iter()
                    .position(|&kind| options[i]["kind"] == kind)
                    .unwrap_or(priority.len())
            });
            let indices: Vec<_> = ranked.into_iter().take(max).map(|i| i as u16).collect();
            attacked |= indices
                .iter()
                .any(|&i| options[usize::from(i)]["kind"] == "Attack");
            app.answer(Answer {
                revision: app.revision,
                indices,
            })
            .unwrap();
            assert!(
                app.answer(Answer {
                    revision: initial_revision,
                    indices: vec![0]
                })
                .is_err()
            );
        }
        panic!("match did not finish for seed {seed}");
    }

    #[test]
    fn answers_obey_selection_schema() {
        let schema = ChoiceSchema::Set { min: 0, max: 2 };
        assert!(validated(schema, 3, &[]).is_ok());
        assert!(validated(schema, 3, &[2, 0]).is_ok());
        assert!(validated(schema, 3, &[1, 1]).is_err());
        assert!(validated(schema, 3, &[3]).is_err());
        assert!(validated(ChoiceSchema::Option, 3, &[]).is_err());
    }
}
