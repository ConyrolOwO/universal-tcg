//! 将外部意图绑定到当前可见投票。所有状态变化都经过原生 session。
use crate::{
    Assets,
    archive::{Row, digest},
    intent::{self, Intent, Source},
    kernel_setup::{self, Plan, TapeRng},
    state::State,
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tcg_core::{SeatId, choice::ChoiceSchema, deck_validator::LegalityPolicy, random::RngSource};
use tcg_riftbound::duel::{
    PriorityPrompt, RiftboundSession, SessionInput, SessionPhase, SessionProgress, SessionRequest,
    checkpoint,
};
use tcg_riftbound::priority::Window;

mod aurora;
mod cards;
mod effect_choices;
mod payments;
mod prompts;
mod receipts;
mod reveal;
mod singles;
mod stranger;
mod triggers;
mod violations;
mod w3_cards;
mod w3_states;
mod w4_cards;
mod w4_states;
mod w5_states;
mod w6_states;
mod wave3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Decision {
    pub step: usize,
    pub seat: u8,
    pub turn: u32,
    pub phase: String,
    pub window: String,
    pub request_id: u32,
    pub action: Value,
    pub legal_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_action: Option<BridgeAction>,
    #[serde(flatten)]
    pub source: Source,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BridgeAction {
    DeclineAfterGameWon {
        game_won_sequence: usize,
        victory_target: u32,
    },
}
#[derive(Serialize, Deserialize)]
pub struct Replay {
    pub schema_version: u32,
    pub source: String,
    pub series: String,
    pub slot: String,
    pub source_replay_sha256: String,
    pub source_summary_sha256: String,
    pub pack_sha256: String,
    pub format: String,
    pub match_format: String,
    pub outcome: String,
    pub winner_seat: u8,
    pub desensitized: bool,
    pub banlist_waived: bool,
    pub banned_cards_present: Vec<String>,
    pub opening: Plan,
    pub decisions: Vec<Decision>,
    pub terminal_reason: String,
    pub concession: Option<Concession>,
    pub verification: Verification,
}
impl Replay {
    /// 旧版没有豁免入口。只有 v1 允许缺省这两个字段，且一律按 Standard 复验。
    pub fn read(bytes: &[u8]) -> Result<Self> {
        match serde_json::from_slice(bytes) {
            Ok(game) => Ok(game),
            Err(error) => {
                let mut old: Value = serde_json::from_slice(bytes)?;
                if old["schema_version"] != 1
                    || old.get("banlist_waived").is_some()
                    || old.get("banned_cards_present").is_some()
                {
                    return Err(error.into());
                }
                old["banlist_waived"] = json!(false);
                old["banned_cards_present"] = json!([]);
                Ok(serde_json::from_value(old)?)
            }
        }
    }

    pub fn terminal_declines(&self) -> Vec<usize> {
        self.decisions
            .iter()
            .filter(|d| d.bridge_action.is_some())
            .map(|d| d.step)
            .collect()
    }
}
#[derive(Serialize, Deserialize)]
pub struct Concession {
    pub seat: u8,
    #[serde(flatten)]
    pub command: Source,
}
#[derive(Serialize, Deserialize)]
pub struct Verification {
    pub verified_steps: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub folded_commands: Vec<Source>,
    #[serde(default)]
    pub bridge_terminal_decline_steps: Vec<usize>,
    pub checkpoints: usize,
    pub reached_terminal: bool,
    pub source_score_matches: bool,
    pub final_scores: [u32; 2],
    pub source_scores: [u32; 2],
    pub checkpoint_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_index_sha256: Option<String>,
}
pub struct Frame {
    pub step: usize,
    pub turn: u32,
    pub seat: u8,
    pub bytes: Vec<u8>,
}
pub fn snapshot_entry(key: &str, step: usize, turn: u32, seat: u8, sha: &str) -> Value {
    json!({"file":format!("{key}_{step}.rbck"), "step":step, "turn":turn, "seat":seat,"sha256":sha})
}
#[derive(Default)]
pub struct Diagnostic {
    pub status: &'static str,
    pub reason: String,
    pub detail: Value,
    pub verified: usize,
    pub capture_prefix: bool,
    pub capture_decks: bool,
    pub prefix_replay: Option<Replay>,
    pub opening_decks: Option<[tcg_pack::DeckSpec; 2]>,
}
#[derive(Serialize, Debug)]
struct Candidate {
    kind: u16,
    subject: Option<u16>,
    target: Option<u16>,
    aux: u16,
    flags: u16,
}
struct Offer {
    actor: u8,
    phase: SessionPhase,
    schema: ChoiceSchema,
    options: Vec<Candidate>,
    main: bool,
}
impl Offer {
    fn new<R: RngSource + Clone>(s: &RiftboundSession<'_, R>, q: SessionRequest) -> Result<Self> {
        let view = s.observe(q.actor).context("missing observation")?;
        let resolve = |h| {
            s.duel()
                .visible_choice_entity(q.actor, h)
                .map(|r| r.entity.0)
        };
        let options = view
            .candidates()
            .context("missing ballot")?
            .iter()
            .map(|c| Candidate {
                kind: c.kind,
                subject: c.subject.and_then(resolve),
                target: c.target.and_then(resolve),
                aux: c.aux,
                flags: c.flags,
            })
            .collect();
        Ok(Self {
            actor: q.actor.index(),
            phase: q.phase,
            schema: view.choice_schema().unwrap_or(ChoiceSchema::Option),
            options,
            main: matches!(s.duel().turn().priority().window(), Window::Main(_))
                && matches!(
                    q.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ),
        })
    }
    fn pick(&self, pred: impl Fn(&Candidate) -> bool) -> Option<SessionInput> {
        let i = self.options.iter().position(pred)? as u16;
        Some(match self.schema {
            ChoiceSchema::Option => SessionInput::Option(i),
            _ => SessionInput::Set(vec![i]),
        })
    }
    fn kind(&self, k: u16) -> Option<SessionInput> {
        self.pick(|c| c.kind == k)
    }
    fn decline_optional(&self) -> Option<SessionInput> {
        use tcg_riftbound::triggers::target_ballot::{TriggerActionKind, TriggerTargetStage};
        let (yes, no) = match self.phase {
            SessionPhase::TriggerOptional => (0x342, 0x343),
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(p))
                if p.stage == TriggerTargetStage::Optional =>
            {
                (
                    TriggerActionKind::Accept as u16,
                    TriggerActionKind::Decline as u16,
                )
            }
            _ => return None,
        };
        if self.schema != ChoiceSchema::Option || self.options.len() != 2 {
            return None;
        }
        self.kind(yes)?;
        self.kind(no)
    }
    fn forced(&self) -> Option<SessionInput> {
        match (self.schema, self.options.len()) {
            (ChoiceSchema::Option, 1)
                if !matches!(self.options[0].kind, 0x101 | 0x2d0 | 0x2d8 | 0x27c) =>
            {
                Some(SessionInput::Option(0))
            }
            (ChoiceSchema::Set { min, max }, n) if min == max && n == min as usize => {
                Some(SessionInput::Set((0..min).collect()))
            }
            (ChoiceSchema::Set { min: 0, .. } | ChoiceSchema::Ordered { min: 0, .. }, 0) => {
                Some(SessionInput::Set(vec![]))
            }
            _ => None,
        }
    }
    fn targets(&self, ids: &[Option<u16>]) -> Option<SessionInput> {
        let mut indices = Vec::new();
        for &id in ids {
            let id = id?;
            let n = self
                .options
                .iter()
                .enumerate()
                .find(|(i, c)| {
                    !indices.contains(&(*i as u16))
                        && (c.subject == Some(id) || c.target == Some(id))
                })?
                .0;
            indices.push(n as u16);
        }
        match self.schema {
            ChoiceSchema::Option if indices.len() == 1 => Some(SessionInput::Option(indices[0])),
            ChoiceSchema::Set { .. } => {
                indices.sort_unstable();
                Some(SessionInput::Set(indices))
            }
            ChoiceSchema::Ordered { .. } => Some(SessionInput::Set(indices)),
            _ => None,
        }
    }
}
fn action(input: &SessionInput, schema: ChoiceSchema) -> Value {
    match input {
        SessionInput::Option(n) => json!(["option", n]),
        SessionInput::Amount(n) => json!(["amount", n]),
        SessionInput::Set(v) => json!([
            if matches!(schema, ChoiceSchema::Ordered { .. }) {
                "ordered"
            } else {
                "set"
            },
            v
        ]),
        SessionInput::Vm(_) => unreachable!(),
    }
}
pub(crate) fn decode(a: &Value) -> Result<SessionInput> {
    Ok(match a[0].as_str() {
        Some("option") => SessionInput::Option(serde_json::from_value(a[1].clone())?),
        Some("amount") => SessionInput::Amount(serde_json::from_value(a[1].clone())?),
        Some("set" | "ordered") => SessionInput::Set(serde_json::from_value(a[1].clone())?),
        _ => bail!("invalid action"),
    })
}
fn opening_decision(step: usize, plan: &Plan, source: &Source) -> Decision {
    let seat = plan.first ^ (step - 1) as u8;
    Decision {
        step,
        seat,
        turn: 0,
        phase: "Opening".into(),
        window: "Mulligan".into(),
        request_id: kernel_setup::MULLIGAN_ID,
        action: json!(["set", plan.mulligans[seat as usize]]),
        legal_count: 4,
        source: source.clone(),
        bridge_action: None,
    }
}
fn decision<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    step: usize,
    q: SessionRequest,
    offer: &Offer,
    input: &SessionInput,
    source: &Source,
) -> Decision {
    let turn = session.duel().turn();
    Decision {
        step,
        seat: q.actor.index(),
        turn: turn.turn(),
        phase: format!("{:?}", q.phase),
        window: format!("{:?}", turn.priority().window()),
        request_id: q.request.get(),
        action: action(input, offer.schema),
        legal_count: offer.options.len(),
        source: source.clone(),
        bridge_action: None,
    }
}
fn scores<R: RngSource + Clone>(s: &RiftboundSession<'_, R>) -> [u32; 2] {
    [0, 1].map(|i| {
        s.duel()
            .turn()
            .scores()
            .points(SeatId::new(i).unwrap())
            .unwrap()
    })
}
fn winning_target<R: RngSource + Clone>(
    s: &RiftboundSession<'_, R>,
    expected: [u32; 2],
    winner: u8,
) -> Option<u32> {
    let board = s.duel().turn().scores();
    let target = std::num::NonZeroU32::new(board.victory_target())?;
    (scores(s) == expected && board.winner(target)?.index() == winner).then_some(target.get())
}
fn advance<R: RngSource + Clone>(s: &mut RiftboundSession<'_, R>) -> Result<SessionProgress> {
    s.advance()
        .map_err(|e| anyhow::anyhow!("kernel advance: {e}"))
}
fn terminal(progress: SessionProgress, concession: Option<&Concession>, winner: u8) -> Result<()> {
    match (progress, concession) {
        (SessionProgress::Finished { winner: w }, None) if w.index() == winner => Ok(()),
        (SessionProgress::Choice(_), Some(c))
            if c.command.command_type == "concede" && c.seat < 2 && c.seat ^ 1 == winner =>
        {
            Ok(())
        }
        _ => bail!("terminal reason or winner mismatch"),
    }
}
/// 第二条独立路径。只依赖文件内的开局和编号动作，不访问归档或中文目录。
pub fn verify(
    pack: &tcg_pack::PackView<'_>,
    sha: &str,
    replay: &Replay,
    stop: Option<usize>,
) -> Result<Value> {
    verify_projection(pack, sha, replay, stop, Projection::Explicit)
}

use checkpoint::ReplayProjection as Projection;

/// 旧包只能用旧原生投票从头重建，不能改写历史选项数、选择或快照摘要。
pub fn inspect_replay(
    pack: &tcg_pack::PackView<'_>,
    sha: &str,
    replay: &Replay,
    stop: Option<usize>,
) -> Result<(Value, Projection)> {
    verify(pack, sha, replay, stop)
        .map(|v| (v, Projection::Explicit))
        .or_else(|err| {
            verify_projection(pack, sha, replay, stop, Projection::Default)
                .map(|v| (v, Projection::Default))
                .or_else(|_| {
                    verify_projection(pack, sha, replay, stop, Projection::Legacy)
                        .map(|v| (v, Projection::Legacy))
                })
                .or_else(|_| {
                    verify_projection(pack, sha, replay, stop, Projection::PriorScoring)
                        .map(|v| (v, Projection::PriorScoring))
                })
                .or_else(|_| {
                    verify_projection(pack, sha, replay, stop, Projection::PriorMerge)
                        .map(|v| (v, Projection::PriorMerge))
                })
                .or_else(|_| {
                    verify_projection(pack, sha, replay, stop, Projection::PriorWaveFour)
                        .map(|v| (v, Projection::PriorWaveFour))
                })
                .or_else(|_| {
                    verify_projection(pack, sha, replay, stop, Projection::PriorWaveFive)
                        .map(|v| (v, Projection::PriorWaveFive))
                })
                .or_else(|_| {
                    verify_projection(pack, sha, replay, stop, Projection::PriorWaveSix)
                        .map(|v| (v, Projection::PriorWaveSix))
                })
                .map_err(|_| err)
        })
}

fn verify_projection(
    pack: &tcg_pack::PackView<'_>,
    sha: &str,
    replay: &Replay,
    stop: Option<usize>,
    projection: Projection,
) -> Result<Value> {
    let v = &replay.verification;
    let count = replay.decisions.len();
    let goal = stop.unwrap_or(count);
    ensure!(
        replay.pack_sha256 == sha
            && matches!(replay.schema_version, 1 | 2)
            && replay.source == "arenabar"
            && replay.desensitized
            && replay.format == "classic"
            && replay.winner_seat < 2
            && count >= 2
            && goal <= count,
        "incompatible replay or step"
    );
    ensure!(
        v.verified_steps == count
            && replay.terminal_declines() == v.bridge_terminal_decline_steps
            && v.reached_terminal
            && v.source_score_matches
            && v.checkpoints > 0
            && v.final_scores == v.source_scores
            && replay.outcome == replay.terminal_reason
            && replay.outcome
                == if replay.concession.is_some() {
                    "concession"
                } else {
                    "played"
                },
        "invalid verification summary"
    );
    let origin = replay.opening.origin()?;
    let banned = origin.banned_cards(pack);
    ensure!(
        replay.banned_cards_present == banned,
        "banned_cards_present mismatch"
    );
    let policy = if replay.banlist_waived {
        ensure!(
            replay.schema_version == 2 && !banned.is_empty(),
            "invalid banlist_waived"
        );
        LegalityPolicy::AllowBanned
    } else {
        LegalityPolicy::Standard
    };
    if goal < 2 {
        let opening = kernel_setup::opening_at(pack, &replay.opening, goal, policy)?;
        if goal == 1 {
            let d = &replay.decisions[0];
            ensure!(
                opening_decision(1, &replay.opening, &d.source) == *d,
                "mulligan mismatch"
            );
        }
        return Ok(
            json!({"step":goal,"turn":0,"next":format!("{:?}",opening.advance()),"first":replay.opening.first,"fields":replay.opening.fields}),
        );
    }
    let mut s = projection.start(&origin, pack, policy)?;
    let mut journal = vec![];
    // 用本局的独立提交流重建索引，以免其他局的合法快照和伪造的索引一起通过。
    let check_index = goal == count && v.snapshot_index_sha256.is_some();
    let key = format!("{}_{}", replay.series, replay.slot);
    let mut snapshots = vec![];
    let mut progress = advance(&mut s)?;
    for (i, d) in replay.decisions.iter().take(goal).enumerate() {
        if i < 2 {
            ensure!(
                d.source.command_type == "submitMulligan"
                    && opening_decision(i + 1, &replay.opening, &d.source) == *d,
                "mulligan mismatch"
            );
            continue;
        }
        let SessionProgress::Choice(q) = progress else {
            bail!("decision after terminal")
        };
        let offer = Offer::new(&s, q)?;
        let turn = s.duel().turn().turn();
        if check_index && offer.main && snapshots.last().is_none_or(|f: &Value| f["turn"] != turn) {
            let bytes = checkpoint::save_with_policy(pack, &s, &origin, &journal, policy)?;
            snapshots.push(snapshot_entry(
                &key,
                i,
                turn,
                q.actor.index(),
                &digest(&bytes),
            ));
        }
        let input = decode(&d.action)?;
        let mut actual = decision(&s, i + 1, q, &offer, &input, &d.source);
        if let Some(BridgeAction::DeclineAfterGameWon {
            game_won_sequence,
            victory_target,
        }) = d.bridge_action
        {
            let [start, end] = d.source.source_event_seq_range;
            ensure!(
                replay.outcome == "played"
                    && (start..=end).contains(&game_won_sequence)
                    && winning_target(&s, v.source_scores, replay.winner_seat)
                        == Some(victory_target)
                    && offer.decline_optional().as_ref() == Some(&input)
                    && replay.decisions[i..]
                        .iter()
                        .all(|later| later.source == d.source),
                "invalid post-win optional decline at step {}",
                i + 1
            );
            actual.bridge_action = d.bridge_action.clone();
        }
        ensure!(actual == *d, "decision mismatch at step {}", i + 1);
        checkpoint::submit_journaled(&mut s, q, &input, &mut journal)?;
        progress = advance(&mut s)?;
    }
    let proof = digest(&checkpoint::save_with_policy(
        pack, &s, &origin, &journal, policy,
    )?);
    if goal == count {
        terminal(progress, replay.concession.as_ref(), replay.winner_seat)?;
        ensure!(
            v.final_scores == scores(&s) && proof == v.checkpoint_sha256,
            "score or native checkpoint mismatch"
        );
        if let Some(expected) = &v.snapshot_index_sha256 {
            let turn = s.duel().turn();
            snapshots.push(snapshot_entry(
                &key,
                count,
                turn.turn(),
                turn.active().index(),
                &proof,
            ));
            ensure!(
                digest(&serde_json::to_vec(&snapshots)?) == *expected,
                "snapshot index differs from replay prefix"
            );
        }
    }
    Ok(
        json!({"step":goal,"turn":s.duel().turn().turn(),"scores":scores(&s),"winner":(goal==count).then_some(replay.winner_seat),"checkpoint_sha256":proof}),
    )
}

/// 同一外部命令可以先后触发多个原生请求。只有匹配完该命令才移动游标。
#[derive(Default)]
struct Cursor {
    prediction_stage: usize,
    rune_step: usize,
    pos: usize,
    gained: usize,
    tapped: usize,
    recycled: usize,
    route: bool,
    pending_gains: Vec<u16>,
    pending_seat: u8,
}
impl Cursor {
    fn predict(&mut self, offer: &Offer, c: &Intent) -> Option<SessionInput> {
        let p = c.prediction.as_ref()?;
        let first = self.prediction_stage == 0;
        let (kind, expected) = if first {
            (0x28c, p.prefix.clone())
        } else {
            (
                0x28d,
                p.prefix
                    .iter()
                    .copied()
                    .filter(|id| p.kept[self.prediction_stage - 1..].contains(id))
                    .collect(),
            )
        };
        if offer.options.len() != expected.len()
            || !offer
                .options
                .iter()
                .zip(expected)
                .all(|(opt, id)| opt.kind == kind && opt.subject == Some(id))
        {
            return None;
        }
        let input = if first {
            offer.targets(&c.targets)?
        } else {
            offer.targets(&[Some(*p.kept.get(self.prediction_stage - 1)?)])?
        };
        self.prediction_stage += 1;
        if self.prediction_stage >= p.kept.len() {
            self.next();
        }
        Some(input)
    }

    fn next(&mut self) {
        *self = Self {
            pos: self.pos + 1,
            ..Self::default()
        }
    }
    fn next_with_gains(&mut self, cmd: &Intent) {
        let pending_gains = cmd
            .gains
            .get(self.gained..)
            .unwrap_or_default()
            .iter()
            .flatten()
            .copied()
            .collect();
        *self = Self {
            pos: self.pos + 1,
            pending_gains,
            pending_seat: cmd.seat,
            ..Self::default()
        };
    }
    fn choose(
        &mut self,
        offer: &Offer,
        cmd: &Intent,
        activation: Option<u16>,
    ) -> Option<SessionInput> {
        let kind = cmd.kind();
        let actor = offer.actor == cmd.seat;
        if matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) {
            if actor
                && matches!(
                    kind,
                    "playCard" | "placeStandby" | "activateAbility" | "playStandby"
                )
            {
                if let Some(&Some(id)) = cmd.gains.get(self.gained)
                    && let Some(choice) = offer
                        .pick(|c| matches!(c.kind, 0x260 | 0x208 | 0x267) && c.subject == Some(id))
                {
                    self.gained += 1;
                    return Some(choice);
                }
                if self.tapped < cmd.tap {
                    let choice = offer
                        .pick(|c| c.kind == 0x100 && cmd.recycle.contains(&c.subject))
                        .or_else(|| offer.kind(0x100))?;
                    self.tapped += 1;
                    return Some(choice);
                }
                if let Some(&rune) = cmd.recycle.get(self.recycled) {
                    let choice =
                        offer.pick(|c| c.kind == 0x101 && rune.is_some() && c.subject == rune)?;
                    self.recycled += 1;
                    return Some(choice);
                }
            }
            let selected = actor
                .then(|| {
                    offer.pick(|c| {
                        let same = cmd.card.is_some() && cmd.card == c.subject;
                        let dest = cmd.dest.is_none_or(|d| d == c.aux);
                        match kind {
                            "playCard" | "playStandby" => {
                                same && match c.kind {
                                    0x200 => {
                                        dest && (c.flags & 1 != 0) == cmd.haste
                                            && (c.flags & 2 != 0) == (kind == "playStandby")
                                    }
                                    0x201 => dest,
                                    0x206 => true,
                                    _ => false,
                                }
                            }
                            "placeStandby" => {
                                same && c.kind == 0x207
                                    && cmd.dest == Some(c.aux)
                                    && (c.flags == 1) == cmd.hide_for_energy
                            }
                            "activateAbility" if cmd.flow_cast => {
                                same && c.kind == 0x206
                                    && c.flags & tcg_riftbound::ballots::SPELL_FLOW != 0
                            }
                            "activateAbility" => {
                                same && matches!(c.kind, 0x208 | 0x260 | 0x267)
                                    && activation
                                        .is_none_or(|slot| c.kind == 0x208 && c.aux == slot)
                            }
                            "tapRune" => same && c.kind == 0x100,
                            "consumeRune" => same && c.kind == 0x101,
                            "moveUnit" => c.kind == 0x202 && cmd.dest == Some(c.aux),
                            "endTurn" => c.kind == 0x203,
                            _ => cmd.pass() && c.kind == 0x204,
                        }
                    })
                })
                .flatten();
            if selected.is_some() {
                if kind == "moveUnit" {
                    self.route = true
                } else {
                    self.next_with_gains(cmd)
                }
                return selected;
            }
            // 仅关闭源端折叠掉的优先权窗口。主行动永不自动结束。
            return (!offer.main).then(|| offer.kind(0x204)).flatten();
        }
        if !self.pending_gains.is_empty() {
            if offer.actor == self.pending_seat
                && offer
                    .options
                    .iter()
                    .any(|c| matches!(c.kind, 0x223 | 0x261 | 0x260))
                && let Some(&id) = self.pending_gains.first()
                && let Some(choice) =
                    offer.pick(|c| matches!(c.kind, 0x260 | 0x208 | 0x267) && c.subject == Some(id))
            {
                self.pending_gains.remove(0);
                return Some(choice);
            }
            if !offer
                .options
                .iter()
                .any(|c| matches!(c.kind, 0x223 | 0x261))
            {
                self.pending_gains.clear();
            }
        }
        if let Some(choice) = offer.kind(0x223).or_else(|| offer.kind(0x261)) {
            return Some(choice);
        }
        if actor {
            let picked = match (offer.phase, kind) {
                (SessionPhase::Move, "moveUnit") if self.route => {
                    Some(offer.targets(&cmd.targets)?)
                }
                (_, "chooseTargets") if offer.kind(0x240).is_some() => match &cmd.targets[..] {
                    [] => offer.kind(0x240),
                    [Some(id)] => offer.pick(|c| c.kind == 0x241 && c.subject == Some(*id)),
                    _ => None,
                },
                (_, "chooseTargets")
                    if cmd.dest.or(cmd.target_zone).is_some()
                        && offer
                            .options
                            .iter()
                            .any(|c| matches!(c.kind, 0x105 | 0x2b1 | 0x274)) =>
                {
                    offer.pick(|c| Some(c.aux) == cmd.dest.or(cmd.target_zone))
                }
                (_, "chooseTargets") => offer.targets(&cmd.targets),
                (SessionPhase::Priority(PriorityPrompt::SpellBuff { .. }), "confirmExtraCost")
                    if cmd.accepted == Some(false) =>
                {
                    offer.targets(&[])
                }
                (_, "confirmPromptChoice") if cmd.token_choice.is_some() => {
                    offer.kind(if cmd.token_choice? { 0x2a0 } else { 0x2a1 })
                }
                (_, "confirmOptional" | "confirmPromptChoice" | "confirmExtraCost") => {
                    let yes = cmd.accepted?;
                    offer.pick(|c| {
                        if yes {
                            matches!(
                                c.kind,
                                0x342 | 0x349 | 0x280 | 0x270 | 0x288 | 0x221 | 0x2c1 | 0x22e
                            )
                        } else {
                            matches!(
                                c.kind,
                                0x343 | 0x34a | 0x281 | 0x271 | 0x289 | 0x222 | 0x2c2 | 0x22f
                            )
                        }
                    })
                }
                _ => None,
            };
            if picked.is_some() {
                self.next_with_gains(cmd);
                return picked;
            }
        }
        offer.forced()
    }
}

/// ArenaBar 一次给出总分配。内核先分配致死伤害，再选择溢出目标与数量。
#[derive(Default)]
struct Damage {
    source: Option<(usize, u8)>,
    left: Vec<(u16, u16)>,
}
impl Damage {
    fn done(&self) -> bool {
        self.left.iter().all(|(_, n)| *n == 0)
    }
    fn choose(&mut self, o: &Offer, cmd: &Intent) -> Option<SessionInput> {
        let key = Some((cmd.i(), o.actor));
        if self.source != key {
            self.source = key;
            let assigned = &cmd.assigned[o.actor as usize];
            if assigned.is_empty() {
                return None;
            }
            if cmd.kind() == "assignDamage" && &cmd.damage != assigned {
                return None;
            }
            self.left = assigned
                .iter()
                .map(|&(id, n)| Some((id?, n)))
                .collect::<Option<_>>()?;
        }
        for (id, n) in &mut self.left {
            if *n == 0 {
                continue;
            }
            for (index, c) in o
                .options
                .iter()
                .enumerate()
                .filter(|(_, c)| c.subject == Some(*id))
            {
                match c.kind {
                    0x346 if c.aux <= *n => *n -= c.aux,
                    0x347 => {}
                    0x348 if c.aux == *n => *n = 0,
                    _ => continue,
                }
                return Some(SessionInput::Option(index as u16));
            }
        }
        None
    }
}
fn evidence(
    session: &RiftboundSession<'_, TapeRng>,
    offer: Option<&Offer>,
    cmd: &Intent,
    diff: Option<Value>,
) -> Value {
    let slug = |id: u16| -> Option<&str> {
        let duel = session.duel();
        let def = duel.world().entity(tcg_core::EntityId(id))?.definition;
        let pack = duel.pack();
        Some(pack.strings[pack.cards[def.0 as usize].card_id.to_native() as usize].as_str())
    };
    let entities: std::collections::BTreeMap<_, _> = offer
        .into_iter()
        .flat_map(|o| o.options.iter().take(48))
        .flat_map(|c| [c.subject, c.target])
        .chain([cmd.card])
        .chain(cmd.targets.iter().copied())
        .flatten()
        .filter_map(|id| slug(id).map(|name| (id, name)))
        .collect();
    let card_slots = cmd.card.and_then(|id| {
        let duel = session.duel();
        let def = duel.world().entity(tcg_core::EntityId(id))?.definition;
        Some(crate::diagnostics::card_slots(duel.pack(), def))
    });
    json!({"subject_card_id":cmd.card.and_then(slug),"card_slots":card_slots,"card_ids":entities,"turn":session.duel().turn().turn(),"phase":offer.map(|o|format!("{:?}",o.phase)),
        "window":format!("{:?}",session.duel().turn().priority().window()),
        "actor":offer.map(|o|o.actor),"source_intent":cmd,"command_type":cmd.kind(),"command_id":cmd.source.source_command_id,
        "state_diff":diff,"legal_count":offer.map(|o|o.options.len()),"candidates":offer.map(|o|&o.options[..o.options.len().min(48)]),
        "schema":offer.map(|o|format!("{:?}",o.schema))})
}
pub fn run(
    assets: &Assets,
    row: &Row,
    r: &Value,
    t: &Value,
    snapshots: bool,
    allow_banned: bool,
    diag: &mut Diagnostic,
) -> Result<(Replay, Vec<Frame>)> {
    diag.status = "failed_setup";
    let mut plan = kernel_setup::extract(r, t, &assets.cards)?;
    let pack = &assets.pack;
    let banned = plan.origin()?.banned_cards(pack);
    // 批次允许豁免时，无禁卡局仍走 Standard，沿用 v1 原生快照。
    let banlist_waived = allow_banned && !banned.is_empty();
    let policy = if banlist_waived {
        LegalityPolicy::AllowBanned
    } else {
        LegalityPolicy::Standard
    };
    let mut session = match kernel_setup::start(pack, &plan, policy) {
        Ok(s) => s,
        Err(e) => {
            if let Some(tcg_riftbound::setup::OpeningError::IllegalDeck { seat, violations }) =
                e.downcast_ref()
            {
                diag.reason = if banned.is_empty() || banlist_waived {
                    "illegal_deck"
                } else {
                    "banned_card"
                }
                .into();
                diag.detail = json!({"banned":banned});
                // 诊断副本去掉备牌后必须能通过同一构筑策略。绝不以该副本开局。
                if diag.reason == "illegal_deck"
                    && !violations.is_empty()
                    && violations.iter().all(|v| matches!(v,
                        tcg_core::deck_validator::DeckViolation::ConstraintViolation{code,..} if code == "domains"))
                    && let Ok(origin) = plan.origin()
                    && let Some(mut deck) = origin.decks.get(seat.index() as usize).cloned()
                    && deck.sections.remove("sideboard").is_some_and(|v| !v.is_empty())
                    && tcg_riftbound::deck::validate_constructed_with_policy(pack, &deck, policy).is_ok()
                    && r["events"].as_array().is_some_and(|events| events.iter().any(|e| e["type"] == "turnAdvanced"))
                {
                    diag.detail["external_violation"] = json!("RB-THEIRS-006");
                }
            }
            return Err(e);
        }
    };
    if diag.capture_decks {
        diag.opening_decks = Some(plan.canonical_decks());
    }
    let mut trace = intent::fold(r, t, &session, &assets.cards)?;
    let physical = session
        .duel()
        .world()
        .entities()
        .map(|(id, _)| id.0)
        .collect::<std::collections::HashSet<_>>();
    let mut bound = std::collections::HashSet::new();
    let mut spawns = trace.spawned;
    let steps = &mut trace.steps;
    cards::bind_resources(&session, steps, r, t);
    let protected = w4_states::shield_casts(&session, steps, r, t);
    // 仅为有完整副本序列的多牌回收追加磁带。消费时再次核对实际牌库尾部。
    let missing_order = steps
        .iter()
        .position(|c| c.unproven_recycle)
        .unwrap_or(steps.len());
    for (i, step) in steps[..missing_order]
        .iter()
        .enumerate()
        .filter(|(_, c)| c.reclaimed.len() > 1)
    {
        let base = if let Some(prediction) = &step.prediction {
            prediction.recycled.clone()
        } else if let Some(prefix) = &step.inspection {
            prefix
                .iter()
                .copied()
                .filter(|&id| Some(id) != step.targets[0])
                .collect()
        } else {
            if i > 0
                && let Some(prefix) = aurora::prefix(&session, &steps[i - 1], step, r, t)
            {
                plan.recycle_words
                    .extend(shuffle_words(prefix.to_vec(), &step.reclaimed)?);
                continue;
            }
            let mut base = step.reclaimed.clone();
            base.sort_unstable();
            base
        };
        plan.recycle_words
            .extend(shuffle_words(base, &step.reclaimed)?);
    }
    if !plan.recycle_words.is_empty() {
        session = kernel_setup::start(pack, &plan, policy)?;
    }
    let state = State::new(r, t, &assets.cards, &plan)?;
    let origin = plan.origin()?;
    let mut journal = vec![];
    let mut decisions = vec![];
    for (i, seat) in [plan.first, 1 - plan.first].into_iter().enumerate() {
        let cmd = steps[..2].iter().find(|c| c.seat == seat).unwrap();
        decisions.push(opening_decision(i + 1, &plan, &cmd.source));
    }
    let mut last_synced = decisions.len();
    let mut frames = vec![];
    let mut cursor = Cursor {
        pos: 2,
        ..Cursor::default()
    };
    let mut checked = 0;
    let mut checks = 0;
    let mut folded_commands = vec![];
    let mut progress = advance(&mut session)?;
    let mut concession = None;
    let mut combat = Damage::default();
    let mut assigned_ack = None;
    let mut order = triggers::Order::default();
    let mut dragon = triggers::dragon::Plan::default();
    let mut inspection = effect_choices::Pending::default();
    let mut aurora_at = None;
    let mut extra_cost = None;
    let trace_winner = trace.winner;
    let trace_scores = trace.scores;
    let loop_result: Result<()> = (|| {
    loop {
        diag.verified = decisions.len();
        diag.status = "failed_action_mismatch";
        let q = match progress {
            SessionProgress::Choice(q) => Some(q),
            _ => None,
        };
        let offer = q.map(|q| Offer::new(&session, q)).transpose()?;
        ensure!(
            !order.pending()
                || session.duel().turn().priority().window() == Window::PlacingTriggers,
            "incomplete trigger order"
        );
        let main = offer.as_ref().is_some_and(|o| o.main);
        let before = steps
            .get(cursor.pos)
            .map_or(usize::MAX, |c| c.source.source_event_seq_range[0]);
        spawns.retain(|&(seq, symbol, owner, def)| {
            if seq >= before {
                return true;
            }
            let Some((entity, entity_state)) =
                session.duel().world().entities().find(|(id, state)| {
                    state.owner.index() == owner
                        && state.definition.0 == def
                        && !physical.contains(&id.0)
                        && !bound.contains(&(id.0, state.incarnation.0))
                })
            else {
                return true;
            };
            bound.insert((entity.0, entity_state.incarnation.0));
            for step in &mut steps[cursor.pos..] {
                for value in step
                    .targets
                    .iter_mut()
                    .chain(&mut step.gains)
                    .chain(&mut step.order)
                    .chain(std::iter::once(&mut step.card))
                    .chain([
                        &mut step.frame_card,
                        &mut step.frame_target,
                        &mut step.revealed,
                    ])
                    .chain(step.damage.iter_mut().map(|(c, _)| c))
                    .chain(step.assigned.iter_mut().flatten().map(|(c, _)| c))
                {
                    if *value == Some(symbol) {
                        *value = Some(entity.0)
                    }
                }
            }
            false
        });
        if let Some(step) = steps.get_mut(cursor.pos)
            && step.dest == Some(u16::MAX)
        {
            step.dest = session
                .duel()
                .zones()
                .additional_battlefield(session.duel().world())
                .map(|z| u16::from(z.0));
        }
        if let Some(o) = &offer {
            cards::reserve(&session, o, &mut steps[cursor.pos..], r, t);
        }
        let prev = &steps[cursor.pos - 1];
        let cmd = steps.get(cursor.pos);
        let diff = state.diff(prev.i(), &session);
        if diff.is_none() {
            last_synced = decisions.len();
        }
        if let Some(c) = cmd {
            let code = if triggers::deaths::delayed(&assets.cards, c, r, t) {
                Some("RB-THEIRS-020")
            } else if offer.as_ref().is_some_and(|o| {
                effect_choices::reversed_kills(&session, o, &steps[cursor.pos..], r, t).is_some()
            }) {
                Some("RB-THEIRS-021")
            } else if let (Some(req), Some(o)) = (q, offer.as_ref())
                && w5_states::ready_conquer_omitted(&session, req, o, c, r, t)
            {
                Some("RB-THEIRS-022")
            } else if let (Some(req), Some(o)) = (q, offer.as_ref())
                && w6_states::green_father_brush_omitted(&session, req, o, c, r, t)
            {
                Some("RB-THEIRS-025")
            } else if w4_states::empty_move(&session, c, r, t) {
                Some("RB-THEIRS-012")
            } else if w3_states::retained_focus(c, r, t) {
                Some("RB-THEIRS-019")
            } else if w3_cards::self_swap(&session, c, r, t) {
                Some("RB-THEIRS-017")
            } else if wave3::before_echo(&steps[cursor.pos..], r, t).is_some() {
                Some("RB-THEIRS-007")
            } else {
                wave3::violation(&assets.cards, &steps[cursor.pos..], r, t)
            };
            if let Some(code) = code {
                diag.detail = evidence(&session, offer.as_ref(), c, diff);
                diag.detail["external_violation"] = json!(code);
                diag.reason = match code {
                    "RB-THEIRS-005" => "instructed play omitted banishment",
                    "RB-THEIRS-007" => "deflect paid before echo",
                    "RB-THEIRS-012" => "move accepted without enemy target",
                    "RB-THEIRS-017" => "invalid self swap",
                    "RB-THEIRS-019" => "unit or gear play retained showdown focus",
                    "RB-THEIRS-020" => "death trigger delayed until sibling settled",
                    "RB-THEIRS-021" => "non-turn player killed first",
                    "RB-THEIRS-022" => "ready conquer trigger omitted",
                    "RB-THEIRS-025" => "green-father brush trigger omitted",
                    _ => "paid before selecting ability target",
                }
                .into();
                bail!("unsupported source timing");
            }
        }
        // CR 417.5。回收成员列表并不证明洗入后的实物次序。提前截断随机磁带，
        // 绝不让缺证批次消费后面一次独立回收的随机数。也检查被折叠的指令。
        if cursor.pos >= missing_order
            && let Some(c) = steps.get(missing_order)
        {
            diag.detail = evidence(&session, offer.as_ref(), c, diff);
            diag.reason = "unproven simultaneous recycle order".into();
            bail!("no independent physical bottom order");
        }
        // 计分、单位数一致也可能掩盖未付的贴附或定案前已经发生的反应。
        if prev.pass() {
            let past = &steps[..cursor.pos];
            let violation = if violations::unpaid_attachment(&session, past, r, t).is_some() {
                Some(("RB-THEIRS-004", "unpaid equipment attachment"))
            } else if cmd.is_some_and(|c| c.kind() == "concede")
                && offer
                    .as_ref()
                    .is_some_and(|o| matches!(o.phase, SessionPhase::Effect))
                && violations::tag_pending_at_concession(&session, past, r, t).is_some()
            {
                Some(("RB-THEIRS-008", "tag selection after reaction"))
            } else {
                None
            };
            if let Some((code, reason)) = violation {
                diag.detail = evidence(&session, offer.as_ref(), prev, diff);
                diag.detail["external_violation"] = json!(code);
                diag.reason = reason.into();
                bail!("invalid source resolution");
            }
        }
        if assigned_ack == Some(cursor.pos) {
            let step = cmd.context("missing damage receipt")?;
            ensure!(
                state.diff(step.i(), &session).is_none(),
                "combat settlement diverged"
            );
            folded_commands.push(step.source.clone());
            assigned_ack = None;
            cursor.next();
            continue;
        }
        if extra_cost == Some(cursor.pos) {
            extra_cost = None;
            cursor.next();
            continue;
        }
        if cursor.pos != checked && diff.is_none() {
            if state.sync(prev.i()) {
                checks += 1;
            }
            checked = cursor.pos;
        }
        if protected
            .iter()
            .any(|plan| plan.fee == cursor.pos && !plan.swap)
            || payments::shield(steps, cursor.pos, r, t).is_some()
        {
            folded_commands.push(steps[cursor.pos].source.clone());
            cursor.next();
            continue;
        }
        if (diff.is_some()
            || prev.revealed.is_some()
            || cmd.is_some_and(|c| c.kind() == "assignDamage"))
            && let Some(n) = state.receipts(r, t, steps, cursor.pos, &session)
        {
            for step in &steps[cursor.pos..cursor.pos + n] {
                folded_commands.push(step.source.clone());
                cursor.next();
            }
            continue;
        }
        if let Some(c) = cmd
            && inspection.skip_confirm(c)
        {
            folded_commands.push(c.source.clone());
            cursor.next();
            continue;
        }
        if let Some(c) = cmd
            && diff.is_none()
            && w5_states::add_trigger_order(&session, q, offer.as_ref(), steps, cursor.pos, r, t)
        {
            folded_commands.push(c.source.clone());
            cursor.next();
            continue;
        }
        if let Some(c) = cmd
            && diff.is_none()
            && w6_states::zero_damage_assigned(q, c, r, t)
            && state.diff(c.i(), &session).is_none()
        {
            folded_commands.push(c.source.clone());
            cursor.next();
            continue;
        }
        // 仅折叠源端有明确拒绝凭据的无效果子窗口，或已经在内核基地落地的衍生物。
        if let Some(c) = cmd
            && ((c.declined_no_effect
                && diff.is_none()
                && offer.as_ref().is_some_and(|o| {
                    (o.main && o.actor == c.seat)
                        || (!o.main
                            && matches!(
                                o.phase,
                                SessionPhase::Priority(PriorityPrompt::Choice { .. })
                            ))
                }))
                || (main
                    && c.base_spawn
                    && prev.pass()
                    && diff
                        .as_ref()
                        .and_then(Value::as_object)
                        .is_some_and(|d| d.len() == 1 && d.contains_key("units"))))
            && state.diff(c.i(), &session).is_none()
        {
            folded_commands.push(c.source.clone());
            cursor.next();
            continue;
        }
        // 部分检视动作将选中的卡面揭示和收入手牌分成两个命令。
        if main
            && prev.kind() == "chooseTargets"
            && !prev.reclaimed.is_empty()
            && prev.targets.len() == 1
            && let Some(c) = cmd
            && c.kind() == "chooseTargets"
            && c.targets.is_empty()
            && prev.seat == c.seat
            && c.dest.is_none()
            && c.tap == 0
            && c.recycle.is_empty()
            && state.diff(c.i(), &session).is_none()
            && let Some(id) = prev.targets[0]
            && session
                .duel()
                .world()
                .locate(tcg_core::EntityId(id))
                .is_some_and(|loc| {
                    Some(loc.zone)
                        == session.duel().zones().owned(
                            SeatId::new(c.seat).unwrap(),
                            tcg_riftbound::setup::SeatZone::Hand,
                        )
                })
        {
            cursor.next();
            continue;
        }
        // 反应窗可能只在源端存在。整段均为让过时，比较关闭后的状态。
        if (main || q.is_none()) && cmd.is_some_and(Intent::pass) {
            let n = steps[cursor.pos..].iter().take_while(|c| c.pass()).count();
            if let Some(end) = (cursor.pos..cursor.pos + n)
                .rev()
                .find(|&k| state.diff(steps[k].i(), &session).is_none())
            {
                cursor.pos = end;
                cursor.next();
                continue;
            }
        }
        if let (Some(o), Some(c)) = (offer.as_ref(), cmd) {
            if stranger::illegal(&session, o, prev, c, r, t) {
                diag.detail = evidence(&session, Some(o), c, diff);
                diag.detail["external_violation"] = json!("RB-THEIRS-016");
                diag.reason = "target omitted despite legal enemy".into();
                bail!("illegal battlefield choice");
            }
            if let Some(n) = w4_states::conservatory(&session, &steps[cursor.pos - 1..], r, t)
                && state
                    .diff(steps[cursor.pos + n - 1].i(), &session)
                    .is_none()
            {
                folded_commands.extend(
                    steps[cursor.pos..cursor.pos + n]
                        .iter()
                        .map(|step| step.source.clone()),
                );
                for _ in 0..n {
                    cursor.next();
                }
                continue;
            }
            if (singles::folded(&session, o, prev, c, r, t)
                || ((o.main
                    || matches!(
                        session.duel().turn().priority().window(),
                        Window::ShowdownFocus(_) | Window::SpellPriority(_)
                    ))
                    && matches!(
                        o.phase,
                        SessionPhase::Priority(PriorityPrompt::Choice { .. })
                    )
                    && reveal::empty_choice(&session, prev, c, r, t).is_some()))
                && diff
                    .as_ref()
                    .is_none_or(|d| singles::conquest(prev, c, r, t, d))
                && state.diff(c.i(), &session).is_none()
            {
                folded_commands.push(c.source.clone());
                cursor.next();
                continue;
            }
            if diff.is_none()
                && let Some(next) = steps.get(cursor.pos + 1)
                && (w5_states::active_ability_cancelled(o, c, next, r, t)
                    || w5_states::cancelled_standby(o, c, next, r, t))
                && state.diff(next.i(), &session).is_none()
            {
                folded_commands.push(c.source.clone());
                folded_commands.push(next.source.clone());
                cursor.next();
                cursor.next();
                continue;
            }
            if w5_states::show_off_spell_reveal(o, steps, cursor.pos, r, t) {
                folded_commands.push(c.source.clone());
                cursor.next();
                continue;
            }
            if diff.is_none()
                && (triggers::optional::folded(&session, o, c, steps.get(cursor.pos + 1), r, t)
                    || prompts::folded(&session, o, c, r, t)
                    || w3_cards::declined_before_vex(&session, &assets.cards, o, prev, c, r, t)
                    || w4_cards::folded(&session, o, prev, c, r, t)
                    || w5_states::active_ability_confirmed(&session, o, prev, c, r, t)
                    || main && reveal::empty_choice(&session, prev, c, r, t).is_some()
                    || main && receipts::legend(&session, prev, c, r, t)
                    || main && stranger::settled(&session, prev, c, r, t)
                    || main && receipts::settled(&session, prev, c, r, t))
                && state.diff(c.i(), &session).is_none()
            {
                folded_commands.push(c.source.clone());
                cursor.next();
                continue;
            }
            if c.kind() == "confirmOptional"
                && c.accepted == Some(true)
                && c.seat == o.actor
                && matches!(
                    o.phase,
                    SessionPhase::Priority(PriorityPrompt::TriggerObjectFee { .. })
                )
                && steps
                    .get(cursor.pos + 1)
                    .is_some_and(|n| n.kind() == "chooseTargets" && n.seat == c.seat)
            {
                cursor.next();
                continue;
            }
            if c.kind() == "confirmOrder"
                && matches!(
                    o.phase,
                    SessionPhase::Priority(PriorityPrompt::ShownPrediction { .. })
                )
                && c.order.len() >= 2
                && steps
                    .get(cursor.pos + 1)
                    .is_some_and(|n| n.kind() == "chooseTargets" && n.seat == o.actor)
                && o.actor == c.seat
                && diff.is_none()
                && state.diff(c.i(), &session).is_none()
                && let Some(def) = session
                    .public_prompt_context(q.unwrap().actor)
                    .and_then(|ctx| ctx.source_card_def)
                && c.order.iter().flatten().any(|&id| {
                    session
                        .duel()
                        .world()
                        .entity(tcg_core::EntityId(id))
                        .is_some_and(|x| x.definition == def)
                })
            {
                cursor.next();
                continue;
            }
        }
        if (main || q.is_none()) && diff.is_some() {
            diag.status = "failed_state_divergence";
            let keys = diff
                .as_ref()
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect::<Vec<_>>().join("+"))
                .unwrap_or_default();
            diag.reason = format!("{}: {keys}", prev.kind());
            diag.detail = evidence(&session, offer.as_ref(), prev, diff);
            bail!("state diverged")
        }
        if let Some(c) = cmd
            && c.kind() == "concede"
            && diff.is_none()
            && state.diff(c.i(), &session).is_none()
        {
            concession = Some(Concession {
                seat: c.seat,
                command: c.source.clone(),
            });
            checks += 1;
            break;
        }
        if cmd.is_none() && q.is_none() {
            break;
        }
        if let Some(c) = cmd
            && c.pass()
            && (main || q.is_none() || offer.as_ref().is_some_and(|o| o.kind(0x204).is_none()))
            && offer
                .as_ref()
                .is_none_or(|o| !o.options.iter().any(|x| matches!(x.kind, 0x223 | 0x261)))
            && state.diff(c.i(), &session).is_none()
        {
            cursor.next();
            continue;
        }
        let (Some(q), Some(offer)) = (q, offer.as_ref()) else {
            diag.detail = evidence(&session, None, cmd.unwrap_or(prev), diff);
            bail!("kernel terminal before commands")
        };
        if snapshots
            && main
            && frames
                .last()
                .is_none_or(|f: &Frame| f.turn != session.duel().turn().turn())
        {
            frames.push(Frame {
                step: decisions.len(),
                turn: session.duel().turn().turn(),
                seat: q.actor.index(),
                bytes: checkpoint::save_with_policy(pack, &session, &origin, &journal, policy)?,
            });
        }
        ensure!(decisions.len() < 4096, "decision limit");
        let from = cursor.pos;
        // 不需要面板输入的战斗仍有逐目标的 damageAssigned 事件。
        let auto_combat = matches!(q.phase, SessionPhase::Combat)
            && cmd.is_none_or(|c| c.kind() != "assignDamage" || c.seat != offer.actor);
        // ArenaBar 已结束而内核仍等待触发答复。不得补选费用、目标或其他效果。
        let [event_start, event_end] = prev.source.source_event_seq_range;
        let decline = if cmd.is_none()
            && row.outcome == "played"
            && diff.is_none()
            && let Some(victory_target) = winning_target(&session, trace.scores, trace.winner)
            && let Some(choice) = offer.decline_optional()
            && let Some(game_won_sequence) = (event_start..=event_end).find(|&k| {
                let event = &r["events"][k];
                event["type"] == "gameWon"
                    && event["payload"]["playerId"] == t["meta"]["winner"]
                    && event["commandId"] == t["commands"][prev.source.command_index]["commandId"]
            }) {
            Some((
                choice,
                BridgeAction::DeclineAfterGameWon {
                    game_won_sequence,
                    victory_target,
                },
            ))
        } else {
            None
        };
        let mut order_source = None;
        let placing_aurora = aurora_at == Some(from);
        let input = if placing_aurora {
            aurora::destination(offer, &steps[from]).inspect(|_| cursor.next())
        } else if let Some((choice, _)) = &decline {
            Some(choice.clone())
        } else if let Some((index, inline)) = inspection.due(prev, cmd) {
            inspection
                .destination(&session, q, offer, index)
                .inspect(|_| {
                    if inline {
                        order_source = Some(from - 1)
                    } else {
                        cursor.next()
                    }
                })
        } else if let Some(choice) = effect_choices::declined(&session, offer, prev, r, t) {
            order_source = Some(from - 1);
            Some(choice)
        } else if matches!(q.phase, SessionPhase::Effect)
            && let Some(c) = cmd
            && (c.kind() == "confirmPromptChoice"
                || session
                    .observe(q.actor)
                    .and_then(|v| v.inspection_choice())
                    .is_some_and(|k| {
                        matches!(
                            k,
                            tcg_riftbound::duel::InspectionChoice::Banish
                                | tcg_riftbound::duel::InspectionChoice::Play
                        )
                    })
                || prev.kind() == "confirmPromptChoice"
                    && prev.accepted == Some(true)
                    && prev
                        .card
                        .is_some_and(|id| prompts::card_is(&session, id, "riftbound:rebuttal"))
                    && c.kind() == "chooseTargets"
                    && offer.schema == ChoiceSchema::Option
                    && offer
                        .options
                        .iter()
                        .all(|a| a.subject.is_none() && a.aux <= 1))
        {
            inspection
                .choose(&session, q, offer, &steps[from - 1..], (r, t))
                .inspect(|_| {
                    if c.kind() != "chooseTargets"
                        || prev.card.is_some_and(|id| {
                            prompts::card_is(&session, id, "riftbound:nocturne-horrifying")
                        })
                    {
                        cursor.next()
                    }
                })
        } else if matches!(q.phase, SessionPhase::Combat) {
            let c = if auto_combat {
                if prev.assigned[offer.actor as usize].is_empty()
                    && prev.kind() == "assignDamage"
                    && prev.seat != offer.actor
                    && cursor.pos >= 2
                    && !steps[cursor.pos - 2].assigned[offer.actor as usize].is_empty()
                {
                    order_source = Some(cursor.pos - 2);
                    &steps[cursor.pos - 2]
                } else {
                    prev
                }
            } else {
                cmd.unwrap()
            };
            let result = combat.choose(offer, c);
            if auto_combat
                && let (Some(answer), Some(next)) = (&result, cmd)
                && w4_states::two_sided(&session, offer, answer, prev, next, r, t).is_some()
            {
                assigned_ack = Some(cursor.pos);
            }
            if !auto_combat && result.is_some() && combat.done() {
                cursor.next()
            }
            result
        } else if matches!(
            q.phase,
            SessionPhase::Priority(PriorityPrompt::ShownPrediction { .. })
        ) && let Some(c) = cmd
            && c.kind() == "chooseTargets"
            && c.seat == offer.actor
            && (c.prediction.is_some()
                || t["commands"][c.source.command_index]["payload"]["orderedRemainingIds"]
                    .is_array())
        {
            if c.prediction.as_ref().is_some_and(|p| p.bottom.is_none()) {
                diag.detail = evidence(&session, Some(offer), c, diff);
                diag.reason = "unproven simultaneous prediction order".into();
                bail!("no independent physical bottom order");
            }
            cursor.predict(offer, c)
        } else if let Some(plan) = protected.iter().find(|plan| {
            plan.cast == from
                && offer.actor == steps[from].seat
                && matches!(
                    offer.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                )
        }) {
            plan.cast(offer, &mut cursor, steps, &mut order_source)
        } else if let Some(plan) = protected.iter().find(|plan| {
            plan.swap
                && plan.cast + 1 == from
                && matches!(
                    offer.phase,
                    SessionPhase::Priority(PriorityPrompt::SpellTarget { .. })
                )
        }) {
            plan.pair(&session, offer, steps).inspect(|_| {
                folded_commands.extend(
                    steps[from + 1..=from + 2]
                        .iter()
                        .map(|step| step.source.clone()),
                );
                for _ in 0..3 {
                    cursor.next();
                }
            })
        } else if let Some((choice, consumed)) =
            w6_states::spell_modal(&session, q, offer, steps, from, r, t)
        {
            if consumed == 2 {
                folded_commands.push(steps[from + 1].source.clone());
                cursor.next();
            }
            cursor.next();
            Some(choice)
        } else if let Some(c) = cmd
            && let Some(choice) = w6_states::combat_death_order(offer, c, r, t)
        {
            cursor.next();
            Some(choice)
        } else if let Some(choice) = w6_states::optional_zone_move(&session, offer, prev, cmd, r, t)
        {
            order_source = Some(from - 1);
            Some(choice)
        } else if let Some(choice) =
            w6_states::zero_target_optional_trigger(&session, q, offer, cmd)
        {
            order_source = Some(from - 1);
            Some(choice)
        } else if let Some((choice, offset, consumed)) =
            w4_states::void_assault(&session, offer, steps, from, r, t)
        {
            order_source = Some(from + offset);
            for _ in 0..consumed {
                cursor.next();
            }
            Some(choice)
        } else if let Some(choice) = payments::enemy_base(&session, offer, steps, from, r, t) {
            cursor.next();
            Some(choice)
        } else if offer.main
            && cmd.is_some_and(|c| c.seat == offer.actor)
            && let Some(actions) = wave3::butcher(&session, &steps[from..], r, t)
        {
            if let Some(&(kind, id)) = actions.get(cursor.rune_step) {
                order_source = Some(from + 1);
                cursor.rune_step += 1;
                offer.pick(|a| a.kind == kind && a.subject == Some(id))
            } else {
                let activation = offer.pick(|a| {
                    a.kind == 0x260 && a.subject == steps[from].card && a.target.is_none()
                });
                if activation.is_some() {
                    folded_commands.push(steps[from + 1].source.clone());
                    cursor.next();
                    cursor.next();
                }
                activation
            }
        } else if !order.pending()
            && let Some(mapped) =
                w4_cards::choose(&session, offer, &cursor, &steps[from - 1..], r, t)
        {
            mapped.map(|(choice, n)| {
                if n == 2 {
                    folded_commands.push(steps[from + 1].source.clone());
                    cursor.next();
                }
                cursor.next();
                choice
            })
        } else if let Some((choice, n)) =
            w3_cards::choose(&session, offer, &steps[from - 1..], r, t)
        {
            if n == 0 {
                order_source = Some(from - 1);
            } else {
                if n == 2 {
                    folded_commands.push(steps[from + 1].source.clone());
                    cursor.next();
                }
                cursor.next();
            }
            Some(choice)
        } else if extra_cost.is_none()
            && let Some((choice, i)) = payments::extra(offer, steps, cursor.pos, r, t)
            && state.unchanged(prev.i(), steps[i - 1].i())
        {
            extra_cost = Some(i);
            order_source = Some(i);
            Some(choice)
        } else if let Some(c) = cmd
            && c.kind() == "activateAbility"
            && c.seat == offer.actor
            && c.card.is_some()
            && offer
                .options
                .iter()
                .any(|p| p.kind == 0x260 && p.subject == c.card && p.target.is_some())
            && let Some(next) = steps.get(cursor.pos + 1)
            && next.kind() == "chooseTargets"
        {
            receipts::banish(offer, c, next, r, t).inspect(|_| {
                folded_commands.push(next.source.clone());
                cursor.next();
                cursor.next();
            })
        } else if let Some(c) = cmd
            && cards::handles(&session, offer, c)
        {
            cards::choose(&session, offer, steps, from, r, t).map(|(choice, n)| {
                cursor.next();
                if n == 2 {
                    folded_commands.push(steps[from + 1].source.clone());
                    cursor.next();
                }
                choice
            })
        } else if let Some(c) = cmd
            && let Some(choice) = receipts::show_off(offer, prev, c, r, t)
        {
            cursor.next();
            Some(choice)
        } else if cmd.is_some()
            && let Some(choice) = wave3::return_unit(&session, offer, &steps[..=from], r, t)
        {
            cursor.next();
            Some(choice)
        } else if let Some(c) = cmd
            && let Some(choice) = prompts::choose(&session, offer, c, r, t)
        {
            cursor.next();
            Some(choice)
        } else if let Some(c) = cmd
            && c.seat == offer.actor
            && let Some(id) = c.card
            && match q.phase {
                SessionPhase::Priority(PriorityPrompt::TokenProducer { paying: false, .. }) => {
                    prompts::card_is(&session, id, "riftbound:reckless-innovator")
                        && triggers::early_draw_cost(c, r, t)
                }
                SessionPhase::Priority(PriorityPrompt::TriggerFee { .. }) => {
                    c.kind() == "confirmOptional"
                        && prompts::card_is(&session, id, "riftbound:curator-of-the-sands")
                        && triggers::early_cost(c, r, t)
                }
                _ => false,
            }
            && session
                .public_prompt_context(q.actor)
                .and_then(|ctx| ctx.source_handle)
                .and_then(|h| session.duel().visible_choice_entity(q.actor, h))
                .is_some_and(|entity| entity.entity.0 == id)
        {
            None
        } else if let Some(c) = cmd
            && violations::deferred_equipment_recycle(&assets.cards, offer, c, r, t)
        {
            None
        } else if matches!(q.phase, SessionPhase::TriggerOrder)
            && !order.pending()
            && diff.is_none()
            && let Some(c) = cmd
            && let Some(choice) =
                triggers::tomb::unavailable(&session, &assets.cards, q, offer, c, r, t)
        {
            Some(choice)
        } else if matches!(q.phase, SessionPhase::TriggerOrder)
            && !order.pending()
            && let (Some(c), Some(next)) = (cmd, steps.get(from + 1))
            && let Some((choice, combined)) =
                triggers::placement::modal(&session, offer, c, next, r, t)
        {
            cursor.next();
            if combined {
                folded_commands.push(c.source.clone());
                order_source = Some(cursor.pos);
                cursor.next();
            }
            Some(choice)
        } else if matches!(q.phase, SessionPhase::TriggerOrder)
            && !order.pending()
            && diff.is_none()
            && let Some(c) = cmd
            && c.kind() == "chooseTargets"
        {
            triggers::placement::unavailable(&session, q, offer, prev, c, r, t)
        } else if matches!(q.phase, SessionPhase::TriggerOrder)
            && let Some((choice, i)) =
                order.choose(&session, &assets.cards, offer, &mut cursor, steps, (r, t))
        {
            order_source = Some(i);
            Some(choice)
        } else if matches!(q.phase, SessionPhase::TriggerOrder)
            && !order.pending()
            && diff.is_none()
            && cmd.is_some()
            && let Some((choice, src_idx)) = w6_states::implicit_chain_trigger_order(
                &session,
                &assets.cards,
                offer,
                steps,
                from,
                (r, t),
            )
        {
            order_source = Some(src_idx);
            Some(choice)
        } else if dragon.handles(&session, offer, steps.get(from)) {
            dragon
                .choose(offer, steps, &mut cursor, r, t)
                .map(|(choice, i)| {
                    order_source = Some(i);
                    choice
                })
        } else if let Some(choice) = triggers::pair::payment(&session, q, offer, steps, from, r, t)
        {
            folded_commands.push(steps[from + 1].source.clone());
            cursor.next();
            cursor.next();
            Some(choice)
        } else if let Some(c) = cmd
            && let Some(choice) = w5_states::empower_cost(&session, q, offer, prev, c, r, t)
        {
            cursor.next();
            Some(choice)
        } else if let Some(c) = cmd
            && triggers::handles(offer, c)
        {
            triggers::choose(&session, q, offer, c, &mut cursor, r, t)
        } else {
            match cmd {
                Some(c) => cursor.choose(
                    offer,
                    c,
                    receipts::activation(&session, c, steps.get(from + 1)).or_else(|| {
                        w5_states::activation_slot(&session, q, offer, c, steps.get(from + 1), r, t)
                    }),
                ),
                None if !main => offer.kind(0x204).or_else(|| offer.forced()),
                _ => None,
            }
        };
        let Some(input) = input else {
            let c = if auto_combat {
                prev
            } else {
                cmd.unwrap_or(prev)
            };
            diag.detail = evidence(&session, Some(offer), c, diff);
            if let Some(code) = violations::classify(
                &assets.cards,
                &diag.detail,
                offer,
                c,
                steps.get(from + 1),
                r,
                t,
            ) {
                diag.detail["external_violation"] = json!(code);
            }
            diag.reason = if cmd.is_none() {
                format!("pending_at_terminal / {}", phase_name(q.phase))
            } else if auto_combat {
                "damageAssigned / Combat".into()
            } else {
                format!("{} / {}", c.kind(), phase_name(q.phase))
            };
            bail!("no evidenced action")
        };
        let source = if let Some(i) = order_source {
            &steps[i]
        } else if auto_combat
            || cursor.pos == from
                && !main
                && matches!(input,SessionInput::Option(n) if matches!(offer.options[n as usize].kind,0x204|0x223|0x261|0x260))
        {
            prev
        } else {
            cmd.unwrap_or(prev)
        };
        let mut d = decision(
            &session,
            decisions.len() + 1,
            q,
            offer,
            &input,
            &source.source,
        );
        d.bridge_action = decline.map(|(_, mark)| mark);
        if cursor.pos != from
            && let Some(prefix) = &source.inspection
        {
            let deck = session
                .duel()
                .zones()
                .owned(q.actor, tcg_riftbound::setup::SeatZone::Deck)
                .unwrap();
            if !session.duel().world().members(deck).is_some_and(|pile| {
                pile.iter()
                    .take(prefix.len())
                    .map(|id| id.0)
                    .eq(prefix.iter().copied())
            }) {
                diag.detail = evidence(&session, Some(offer), source, diff);
                bail!("inspection prefix mismatch");
            }
            folded_commands.push(
                source
                    .continuation
                    .clone()
                    .context("missing inspection continuation")?,
            );
        }
        let aurora = source.pass()
            && cursor.pos != from
            && steps.get(cursor.pos).is_some_and(|c| {
                aurora::prefix(&session, source, c, r, t).is_some()
                    && aurora::top(&session, source, c)
            });
        if aurora && steps[cursor.pos].unproven_recycle {
            diag.detail = evidence(&session, Some(offer), &steps[cursor.pos], diff);
            diag.reason = "unproven simultaneous recycle order".into();
            bail!("no independent physical bottom order");
        }
        let words_before = session.duel().rng().remaining();
        if let Err(e) = checkpoint::submit_journaled(&mut session, q, &input, &mut journal) {
            diag.detail = evidence(&session, Some(offer), source, diff);
            diag.reason = format!("rejected {} / {}", source.kind(), phase_name(q.phase));
            return Err(e.into());
        }
        progress = match advance(&mut session) {
            Ok(p) => p,
            Err(err) => {
                if cursor.pos == missing_order
                    && let Some(c) = steps.get(missing_order)
                    && c.unproven_recycle
                    && format!("{err:#}").contains("scripted random tape exhausted")
                {
                    diag.detail = evidence(&session, Some(offer), c, None);
                    diag.reason = "unproven simultaneous recycle order".into();
                    bail!("no independent physical bottom order");
                }
                diag.detail = evidence(&session, Some(offer), source, None);
                return Err(err);
            }
        };
        // Combat records the answer first, then commits the replacements on advance.
        if !w4_cards::replacement_paid(&session, offer, source, &input) {
            diag.detail = evidence(&session, Some(offer), source, diff);
            diag.reason = "death replacement payment mismatch".into();
            bail!("death replacement receipt differs")
        }
        decisions.push(d);
        let used = words_before - session.duel().rng().remaining();
        // 无合法检视目标时，内核在最后一次让过时直接回收整批。
        let automatic_recycle = used > 0
            && source.pass()
            && source.reclaimed.is_empty()
            && steps.get(cursor.pos).is_some_and(|c| {
                c.kind() == "chooseTargets"
                    && c.targets.is_empty()
                    && c.reclaimed.len() == used + 1
                    && state.diff(c.i(), &session).is_none()
            });
        if placing_aurora {
            if used != 0
                || !aurora::arrived(&session, source)
                || state.diff(source.i(), &session).is_some()
            {
                diag.detail = evidence(
                    &session,
                    Some(offer),
                    source,
                    state.diff(source.i(), &session),
                );
                diag.reason = "instructed reveal play mismatch".into();
                bail!("instructed reveal play mismatch");
            }
            aurora_at = None;
        }
        let source = if aurora {
            aurora_at = Some(cursor.pos);
            &steps[cursor.pos]
        } else if automatic_recycle {
            let at = cursor.pos;
            cursor.next();
            &steps[at]
        } else {
            source
        };
        if aurora
            || used != 0
            || source.reclaimed.len() > 1 && cursor.pos != from && !auto_combat && !placing_aurora
        {
            diag.status = "failed_state_divergence";
            let duel = session.duel();
            let zone = duel
                .zones()
                .owned(
                    SeatId::new(source.seat).unwrap(),
                    tcg_riftbound::setup::SeatZone::Deck,
                )
                .unwrap();
            let pile = duel.world().members(zone).context("missing deck")?;
            if source.inspection.is_some() {
                let hand = duel
                    .zones()
                    .owned(q.actor, tcg_riftbound::setup::SeatZone::Hand)
                    .unwrap();
                if !duel
                    .world()
                    .members(hand)
                    .is_some_and(|cards| cards.iter().any(|id| Some(id.0) == source.targets[0]))
                {
                    diag.detail = evidence(&session, Some(offer), source, None);
                    bail!("inspection draw mismatch");
                }
            }
            let n = source.reclaimed.len();
            if n != used + 1
                || pile.len() < n
                || !pile[pile.len() - n..]
                    .iter()
                    .map(|id| id.0)
                    .eq(source.reclaimed.iter().copied())
            {
                diag.detail = evidence(&session, Some(offer), source, None);
                bail!("recycle order or tape consumption mismatch");
            }
        }
    }
    diag.status = "failed_state_divergence";
    diag.detail = evidence(&session, None, steps.last().unwrap(), None);
    ensure!(
        (row.outcome == "concession") == concession.is_some(),
        "outcome mismatch"
    );
    terminal(progress, concession.as_ref(), trace_winner)?;
    ensure!(scores(&session) == trace_scores, "score mismatch");
    ensure!(inspection.complete(), "unsettled inspection play");
    ensure!(aurora_at.is_none(), "unresolved revealed unit");
    ensure!(session.duel().rng().remaining() == 0, "unused recycle tape");
    Ok(())
    })();
    if let Err(err) = loop_result {
        if diag.capture_prefix {
            decisions.truncate(last_synced);
            if decisions.len() >= 2 {
                let verification = Verification {
                    verified_steps: decisions.len(),
                    bridge_terminal_decline_steps: decisions
                        .iter()
                        .filter(|d| d.bridge_action.is_some())
                        .map(|d| d.step)
                        .collect(),
                    folded_commands,
                    checkpoints: checks,
                    reached_terminal: false,
                    source_score_matches: false,
                    final_scores: [0, 0],
                    source_scores: trace_scores,
                    checkpoint_sha256: String::new(),
                    snapshot_index_sha256: None,
                };
                diag.prefix_replay = Some(Replay {
                    schema_version: 2,
                    source: "arenabar".into(),
                    series: row.series.clone(),
                    slot: row.slot.clone(),
                    source_replay_sha256: row.replay_sha256.clone(),
                    source_summary_sha256: row.summary_sha256.clone(),
                    pack_sha256: assets.sha.clone(),
                    format: "classic".into(),
                    match_format: row.format.clone(),
                    outcome: row.outcome.clone(),
                    winner_seat: trace_winner,
                    desensitized: true,
                    banlist_waived,
                    banned_cards_present: banned,
                    opening: plan,
                    decisions,
                    terminal_reason: "prefix_truncated".into(),
                    concession: None,
                    verification,
                });
            }
        }
        return Err(err);
    }
    let final_bytes = checkpoint::save_with_policy(pack, &session, &origin, &journal, policy)?;
    let verification = Verification {
        verified_steps: decisions.len(),
        bridge_terminal_decline_steps: decisions
            .iter()
            .filter(|d| d.bridge_action.is_some())
            .map(|d| d.step)
            .collect(),
        folded_commands,
        checkpoints: checks,
        reached_terminal: true,
        source_score_matches: true,
        final_scores: scores(&session),
        source_scores: trace_scores,
        checkpoint_sha256: digest(&final_bytes),
        snapshot_index_sha256: None,
    };
    if snapshots && frames.last().is_none_or(|f| f.step != decisions.len()) {
        frames.push(Frame {
            step: decisions.len(),
            turn: session.duel().turn().turn(),
            seat: session.duel().turn().active().index(),
            bytes: final_bytes,
        });
    }
    Ok((
        Replay {
            schema_version: 2,
            source: "arenabar".into(),
            series: row.series.clone(),
            slot: row.slot.clone(),
            source_replay_sha256: row.replay_sha256.clone(),
            source_summary_sha256: row.summary_sha256.clone(),
            pack_sha256: assets.sha.clone(),
            format: "classic".into(),
            match_format: row.format.clone(),
            outcome: row.outcome.clone(),
            winner_seat: trace_winner,
            desensitized: true,
            banlist_waived,
            banned_cards_present: banned,
            opening: plan,
            decisions,
            terminal_reason: row.outcome.clone(),
            concession,
            verification,
        },
        frames,
    ))
}
fn shuffle_words(mut before: Vec<u16>, after: &[u16]) -> Result<Vec<u64>> {
    ensure!(
        after.len() == before.len() && after.len() <= 64,
        "invalid deck recycle length"
    );
    let mut tape = Vec::new();
    for last in (1..before.len()).rev() {
        let pos = before[..=last]
            .iter()
            .position(|&id| id == after[last])
            .context("recycle membership")?;
        before.swap(pos, last);
        let midpoint = (((2 * pos + 1) as u128) << 63) / (last + 1) as u128;
        tape.push(midpoint as u64);
    }
    ensure!(before == after, "recycle membership");
    Ok(tape)
}
fn phase_name(phase: SessionPhase) -> String {
    format!("{phase:?}")
        .trim_start_matches("Priority(")
        .split([' ', ')', '('])
        .next()
        .unwrap()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::random::{ScriptedRng, shuffle};

    #[test]
    fn recycled_instances_are_ordered_not_just_counted() {
        let original = vec![4, 5, 6, 7];
        for desired in [[4, 7, 6, 5], [7, 5, 4, 6], [4, 5, 6, 7]] {
            let tape = shuffle_words(original.clone(), &desired).unwrap();
            let mut actual = original.clone();
            shuffle(&mut actual, &mut ScriptedRng::new(&tape)).unwrap();
            assert_eq!(actual, desired);
        }
        assert!(shuffle_words(original, &[4, 5, 6, 6]).is_err());
    }

    #[test]
    fn workbench_actions_roundtrip() {
        for (value, schema) in [
            (json!(["option", 1]), ChoiceSchema::Option),
            (json!(["set", [0, 2]]), ChoiceSchema::Set { min: 0, max: 2 }),
            (
                json!(["ordered", [2, 0]]),
                ChoiceSchema::Ordered { min: 2, max: 2 },
            ),
            (json!(["amount", 12]), ChoiceSchema::Option),
        ] {
            assert_eq!(action(&decode(&value).unwrap(), schema), value);
        }
        assert!(decode(&json!(["option", -1])).is_err());
    }

    #[test]
    fn terminal_decline_requires_the_optional_trigger_pair() {
        let mut offer = Offer {
            actor: 0,
            phase: SessionPhase::TriggerOptional,
            main: false,
            schema: ChoiceSchema::Option,
            options: [0x343, 0x342]
                .map(|kind| Candidate {
                    kind,
                    subject: None,
                    target: None,
                    aux: 0,
                    flags: 0,
                })
                .into(),
        };
        assert_eq!(offer.decline_optional(), Some(SessionInput::Option(0)));
        offer.phase = SessionPhase::TriggerOrder;
        assert!(offer.decline_optional().is_none());
        offer.phase = SessionPhase::TriggerOptional;
        offer.options[1].kind = 0x349;
        assert!(offer.decline_optional().is_none());
        offer.options.pop();
        assert!(offer.decline_optional().is_none());
    }

    #[test]
    fn target_selection_requires_exact_copies() {
        let offer = Offer {
            actor: 1,
            phase: SessionPhase::Move,
            main: false,
            schema: ChoiceSchema::Set { min: 1, max: 2 },
            options: [4, 9]
                .map(|id| Candidate {
                    kind: 0x340,
                    subject: Some(id),
                    target: None,
                    aux: 0,
                    flags: 0,
                })
                .into(),
        };
        assert_eq!(
            offer.targets(&[Some(9), Some(4)]),
            Some(SessionInput::Set(vec![0, 1]))
        );
        assert!(offer.targets(&[Some(4), Some(4)]).is_none());
        assert!(offer.targets(&[None]).is_none());
        assert!(offer.forced().is_none());
    }
}
