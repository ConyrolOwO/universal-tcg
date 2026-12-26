/**
 * 服务端视图模型与请求体类型定义。
 *
 * 字段名、可空性与数组元素形状一律以真实后端 `riftbound_workbench` 为准：
 *  - 视图模型：`projection.build_view` / `projection.card_view` / `projection.ref_view`
 *  - 命令与回执：`service.MatchService`、`runtime.jobs.Job.to_json`
 *  - 路由与状态码：`http/server.py`
 *
 * 改动前请先用真实接口核对返回值，不要靠文档臆测。
 */

/** 混入 string 的联合类型：保留字面量自动补全，同时不锁死后端取值。 */
type Loose = string & {};

/** 对局模式（后端 `service.MODES`）。 */
export type MatchMode = 'pve' | 'ai_vs_ai' | 'hotseat' | 'replay' | Loose;

/** 观看模式。 */
export type ViewMode = 'seat';

/** 选票种类（后端 `choice_schema.kind`）。 */
export type BallotKind = 'Option' | 'Set' | 'Ordered' | 'Allocate' | 'Amount' | Loose;

/** 规范动作种类（后端线动作 `(kind, payload)` 的 kind）。 */
export type ActionKind = 'amount' | 'option' | 'set' | 'ordered' | 'allocate';

/** 引擎候选动作名（PlayUnit / ExhaustRune / EndTurn …）。 */
export type CandidateKind = string;

/* ---------- 卡牌 ---------- */

/**
 * 卡牌。
 *
 * 后端 `projection.card_view` 有两个分支：
 *  - 牌面分支：带 card_id / name / 能量战力等完整字段；
 *  - 牌背分支（盖伏 / 未知牌 / 无 card_id 的卡）：只有 `handle` 与 `back: true`，
 *    其余字段运行时缺失，前端先用 `back` 分支判断再读字段。
 *
 * `handle` / `card_id` / `name` 在这里保持非空：牌背分支由 `back` 标志区分，
 * UI 侧统一用 `handle ?? 兜底值` 的方式防御。
 */
export interface Card {
  handle: number;
  card_id: string;
  name: string;
  en_name?: string;
  controller: number | null;
  owner?: number | null;
  zone?: string | null;
  zone_id?: number | null;
  exhausted?: boolean;
  ready?: boolean;
  damage?: number;
  might?: number;
  base_might?: number;
  /** 实时战力（战力 − 伤害），含装备与增益。 */
  combat_might?: number;
  energy?: number;
  power?: number;
  power_domains?: number;
  card_types?: string[];
  keywords?: string[];
  attached_to?: number[];
  /** true 表示只有牌背（盖伏 / 未知牌）。 */
  back?: boolean;
  /** 仍为盖伏待命牌，即使本席有权查看牌面。 */
  facedown?: boolean;
  revealed_to_viewer?: boolean;
  /** 运行时状态（从公开观测张量解码）。 */
  statuses?: UnitStatuses;
}

/** 场上单位的运行时状态。 */
export interface UnitStatuses {
  /** 增益计数。 */
  buff: number;
  empowered: boolean;
  stunned: boolean;
  in_combat: boolean;
  attacking: boolean;
}

/** 牌背卡：后端只给 `handle` 与 `back: true`。 */
export interface CardBack {
  handle: number;
  back: true;
}

/** 卡牌视图：牌面或牌背。 */
export type CardLike = Card | CardBack;

/** 卡牌轻量引用（后端 `ref_view`：候选 / 连锁里的卡牌引用）。 */
export interface CardRef {
  card_id: string | null;
  handle: number;
  name: string;
  zone: string | null;
  zone_id: number | null;
}

/** 引擎原始引用：字段可能缺失（例如只知道 handle）。 */
export interface PartialCardRef {
  card_id?: string | null;
  handle?: number | null;
  name?: string | null;
  zone?: string | null;
  zone_id?: number | null;
}

/** 席位上的 AI 绑定。 */
export interface AgentRef {
  id: string;
  name: string;
  family: string;
  capabilities: string[];
  budget: string;
}

/** 卡组引用。 */
export interface DeckRef {
  id: string;
  name: string;
}

/** 符文区：符文卡 + 能量 + 力量分布 + 就绪计数。 */
export interface RuneZone {
  cards: Card[];
  energy: number;
  energy_showdown: number;
  power: Record<string, number>;
  wild: number;
  rune_deck_count: number;
  ready: number;
  total: number;
}

/** 席位视图。允许展示的手牌与历史快照单独下发。 */
export interface SeatView {
  seat: number;
  name: string;
  agent: AgentRef;
  deck: DeckRef;
  legend: Card[];
  champion: Card[];
  runes: RuneZone;
  base: Card[];
  /** 基地区域编号（后端从场上单位 / 候选落点推断）。 */
  base_zone_id: number;
  hand: {
    count: number;
    cards?: Card[];
    revealed_cards?: Card[];
  };
  deck_count: number;
  discard: Card[];
  banish: Card[];
}

/** 展示时刻的牌面多重集，不携带可用于选牌的手牌槽位。 */
export interface HandSnapshot {
  seq: number;
  turn: number | null;
  step: number | null;
  player: number;
  cards: Card[];
}

export interface DisclosureEvent extends HandSnapshot {
  kind: 'hand_revealed' | 'hand_reveal_ended' | 'facedown_viewing_granted'
    | 'deck_top_revealed' | 'inspected_deck_card_revealed';
  summary_zh: string;
  item_id?: number;
  viewer?: number;
}

export interface Disclosures {
  /** 教练分析对应的授权席位。 */
  viewer_seat: number;
  events: DisclosureEvent[];
  active_facedown_view: boolean;
  latest_opp_hand_reveal: HandSnapshot | null;
  known_deck_positions: (Card & { seat: number; slot: number })[];
}

export interface BattlefieldView {
  zone_id: number;
  handle: number | null;
  card: Card;
  controller: number | null;
  scored: boolean[];
  units: Card[];
  hidden: Card[];
}

/** 连锁栈条目（链底 → 链顶）。 */
export interface ChainItem {
  id: number | null;
  kind: string;
  controller: number | null;
  card: Card;
  source: CardRef | null;
  targets: CardRef[];
  target_chain_ids: number[];
  target_player: number | null;
  target_zone: number | string | null;
  is_reflexive: boolean;
  is_scoring_trigger: boolean;
}

/** 交锋状态（引擎原样透传）。 */
export interface ShowdownView {
  zone_id: number;
  zone: string | null;
  attacker: number;
  focus: number | null;
}

/** 选票提示上下文。 */
export interface BallotPrompt {
  source: PartialCardRef | null;
  source_chain_id: number | null;
  name: string | null;
  card_id: string | null;
  target_zone: number | null;
  target_zone_name: string | null;
  already_selected_targets: PartialCardRef[];
  is_trigger_choice: boolean;
  is_effect_resolution: boolean;
}

/** 选票结构（后端 `choice_schema` 原样下发）。 */
export interface BallotSchema {
  kind: BallotKind;
  candidate_count: number;
  min?: number;
  max?: number;
  budget?: number;
  min_each?: number;
  max_each?: number;
  allow_unused?: boolean;
  allowed_amounts?: number[];
  model_encoding?: string;
  deflect_cap?: number | null;
  max_total_stat?: number | null;
}

export interface BallotDestination {
  zone: string;
  zone_id: number | null;
  zone_zh: string;
}

export interface BallotCost {
  energy: number;
  power: number;
}

export interface BallotCandidate {
  idx: number;
  kind: CandidateKind;
  kind_zh: string;
  label_zh: string;
  subject: CardRef | null;
  target: CardRef | null;
  destination: BallotDestination | null;
  cost: BallotCost | null;
  mode: string | null;
  amount: number | null;
  /** 按「能量 + 就绪符文」估算是否付得起。 */
  affordable: boolean;
}

/** 多选 / 排序选票的前缀掩码。mask 长度等于候选数。 */
export interface SetMeta {
  mask: boolean[];
  can_stop: boolean;
}

/** 分配选票的预算元数据。 */
export interface AllocMeta {
  budget: number;
  min_each: number;
  max_each: number;
  allow_unused: boolean;
}

/** 数量选票的取值范围。 */
export interface AmountMeta {
  min: number | null;
  max: number | null;
  allowed: number[];
}

/** 选票指引：标题、来源卡与已选目标。 */
export interface BallotGuidance {
  title: string;
  source_card_id: string | null;
  selected: string[];
}

/** 当前待答选票（选票存在时 request_id 一定是数字）。 */
export interface BallotView {
  request_id: number;
  kind: BallotKind;
  schema: BallotSchema;
  window: string;
  window_zh: string;
  prompt: BallotPrompt | null;
  /** 「现在要做什么」的指引。 */
  guidance: BallotGuidance;
  candidates: BallotCandidate[];
  set_meta: SetMeta | null;
  alloc_meta: AllocMeta | null;
  amount_meta: AmountMeta | null;
}

export interface LogEntry {
  step: number;
  turn: number;
  phase: string;
  seat: number;
  actor: string;
  text: string;
  winrate_actor: number | null;
  elapsed_ms: number | null;
}

export interface WinratePoint {
  step: number;
  turn: number;
  seat: number;
  model_id: string;
  budget_id: string;
  action_text: string;
  winrate_seat0: number;
  public_winrate_actor: number | null;
  search_winrate_actor: number | null;
}

export interface XrayAction {
  kind: ActionKind;
  payload: ActionPayload;
}

/** 每项都只描述根动作的汇总证据，前推成功不代表对手一定让过。 */
export interface XrayEvidence {
  followup_worlds: number;
  conditional_passes: number;
  verified_kept: number;
  verified_broken: number;
  response_kept: number;
  response_broken: number;
  response_pending: number;
}

export interface XrayCandidate {
  candidate_index: number;
  label_zh: string;
  prior: number;
  visit_share: number;
  q_mean: number | null;
  q_std: number | null;
  risk: number | null;
  action?: XrayAction;
  is_best?: boolean;
  is_original?: boolean;
  is_resource?: boolean;
  visits?: number;
  probe_visits?: number;
  review_visits?: number;
  improved_policy?: number | null;
  worlds_visited?: number;
  review_q?: number | null;
  review_world_q?: (number | null)[];
  evidence?: XrayEvidence;
}

/** 各档位按能力返回统计。纯网、唯一动作和旧模型没有完整的搜索字段。 */
export interface XraySearch {
  plan_reason?: string;
  quick_label?: string;
  prior_scope?: 'beam' | 'all' | 'admitted';
  beam_width?: number;
  candidate_count?: number;
  resource_count?: number;
  resource_prior?: number;
  resource_visit_share?: number;
  target_sims?: number;
  completed_sims?: number;
  worlds?: number;
  target_worlds?: number;
  guard_ms?: number;
  guarded?: boolean;
  timed_out?: boolean;
  over_budget?: boolean;
  deadline_ms?: number;
  reviewed?: boolean;
  changed?: boolean;
  fast_pass_steps?: number;
  review_sims?: number;
  review_pairs?: number;
  visits?: number;
  probe_visits?: number;
  review_visits?: number;
  l1?: boolean;
  l1_hits?: number;
  l1_bypass?: number;
  l1_rows?: number;
  l1_key_ms?: number;
  graph_hits?: number;
  graph_warmup_ms?: number;
  setup_ms?: number;
  writeback_ms?: number;
  root_ms?: number;
  vote_ms?: number;
  search_ms?: number;
  stable_beam?: boolean;
  native_legal_action_count?: number;
  native_count_exact?: boolean;
  fallback_reason?: string;
  diagnostics?: boolean;
}

export interface XrayBelief {
  card_id: string;
  name: string;
  prob: number;
  hypergeom: number | null;
  remaining: number;
  affordable: boolean | null;
  response: boolean;
  cost: string;
  source: 'baseline' | 'model';
  history?: number[];
}

export interface XrayBeliefMeta {
  state: 'pending' | 'ready' | 'baseline' | 'unavailable' | 'empty';
  reason: string;
  draws: number;
  hand_size: number;
  total_hand_size?: number;
  concealed?: number;
  inventory_size?: number;
}

export interface CoTThreatAlert {
  name?: string;
  label_zh: string;
  prob: number;
  pct: number;
  severity?: 'high' | 'medium' | 'low' | string;
}

export interface CoTBranchesView {
  root_zh: string;
  if_opp_pass_zh: string;
  if_opp_disrupts_zh: string;
  summary_zh?: string;
  branch_divergence?: number;
  divergence_level?: 'high' | 'medium' | 'low' | string;
}

/** 对齐后端 `cot_coach.py` 的 `riftbound.cot_coach_card.v1` 中文战术解说载荷。 */
export interface CoTCoachCardView {
  schema_version?: string;
  verdict: 'high_alert_branch' | 'tactical_plan' | 'uncertain_abstain' | string;
  uncertainty_abstained: boolean;
  abstention_reasons?: string[];
  uncertainty_note_zh?: string | null;
  headline_zh: string;
  gate_active?: boolean;
  gate_mode?: string;
  gate_mode_zh?: string;
  gate_reasons?: string[];
  gate_reasons_zh?: string[];
  read_entropy?: number;
  public_risk_score?: number;
  max_threat_prob?: number;
  opp_read_alerts_zh?: string[];
  opp_read_alerts?: CoTThreatAlert[];
  stance?: string;
  stance_zh?: string;
  reserve_bucket?: string;
  stance_and_reserve_zh?: string;
  conditional_branches_zh?: CoTBranchesView;
  value_summary_zh?: string | null;
  v_pub_base_prob?: number | null;
  v_pub_cot_prob?: number | null;
  full_commentary_zh?: string;
  adapter_id?: string;
  adapter_name?: string;
}

/** 教练分析载荷（实时对战 / 观战 / 复盘抽屉）。 */
export interface XrayView {
  available: boolean;
  match_id: string;
  revision: number;
  request_id: number | null;
  step: number;
  analysis_id: string;
  effective_budget: string;
  best_action: XrayAction | null;
  search?: XraySearch | null;
  belief_meta: XrayBeliefMeta;
  model_id: string;
  model_name: string;
  viewer_seat: number;
  budget_id: string;
  public_winrate: number | null;
  search_winrate: number | null;
  winrate_std: number | null;
  top_candidates: XrayCandidate[];
  belief: XrayBelief[];
  principal_variation: string[];
  sims: number;
  worlds: number;
  elapsed_ms: number;
  cot_coach_card?: CoTCoachCardView | null;
  cot_coach_notice_zh?: string | null;
}

/** 当前对局允许的操作。 */
export interface Capabilities {
  undo: boolean;
  ai_step: boolean;
  takeover: boolean;
  fork: boolean;
}

/** 当前正在思考的席位。 */
export interface ThinkingView {
  kind?: 'ai' | 'analyze';
  seat: number;
  agent_id: string;
  agent_name: string;
  elapsed_ms: number;
}

/** 一局的完整视图模型（开局 / 动作 / 悔棋 / 分叉 / 载入复盘都直接返回它）。 */
export interface MatchView {
  handoff_seat?: number | null;
  match_id: string;
  revision: number;
  xray_enabled: boolean;
  coach_agent: string;
  mode: MatchMode;
  step: number;
  turn: number;
  phase: string | null;
  phase_zh: string;
  window: string;
  window_zh: string;
  active_seat: number;
  priority_seat: number | null;
  viewer_seat: number;
  view_mode: ViewMode;
  /** 时点模式：auto = 仅响应可用时点，full = 全时点。 */
  priority_mode: 'auto' | 'full' | Loose;
  scores: number[];
  goal: number;
  done: boolean;
  winner_seat: number | null;
  seats: SeatView[];
  battlefields: BattlefieldView[];
  chain: ChainItem[];
  showdown: ShowdownView | null;
  ballot: BallotView | null;
  disclosures?: Disclosures;
  log: LogEntry[];
  winrate: WinratePoint[];
  xray: XrayView | null;
  can: Capabilities;
  thinking: ThinkingView | null;
}

/* ---------- 配置与目录 ---------- */

export interface ConfigBudget {
  id: string;
  name: string;
  capabilities: string[];
  approx_ms: number | null;
}

export interface ConfigAgent {
  id: string;
  name: string;
  family: string;
  capabilities: string[];
  budgets: ConfigBudget[];
  ready: boolean;
  unavailable_reason: string;
  note: string;
}

export interface ConfigDeck {
  id: string;
  name: string;
  recommended_budget?: string;
  legend_id: string;
  champion_id: string;
  source: string;
}

/** 统一内核自述信息（后端 `bridge.kernel_info`）。 */
export interface EngineInfo {
  bridge_git_sha: string;
  ai_enabled: boolean;
  viewer_public_projection: true;
  feat4_abi_version: string;
  has_v4_engine: boolean;
  has_v4_mcts: boolean;
  has_v4_belief: boolean;
}

/** 引擎折叠开关默认值。 */
export interface FoldDefaults {
  fold_forced_single: boolean;
  fold_equivalent_runes: boolean;
}

/** 历史复盘条目。 */
export interface ReplaySummary {
  id: string;
  series: string;
  game: string;
  deck0: string;
  deck1: string;
  total_steps: number;
}

/** 视频导出能力说明。 */
export interface VideoExportPreset {
  id: 'smart' | 'full' | 'fast' | Loose;
  name: string;
  description: string;
}

export interface VideoExportResolution {
  id: '1080p' | '720p' | Loose;
  width: number;
  height: number;
}

export interface VideoExportCapability {
  ready: boolean;
  reason: string;
  presets: VideoExportPreset[];
  resolutions: VideoExportResolution[];
}

/** 单个可用 V8.5 思维链中文教练旁路权重描述。 */
export interface CotAdapterInfo {
  id: string;
  name: string;
  size_mb: number;
  base_hint: string;
}

/** GET /api/v1/config 中的 V8.5 思维链教练配置段。 */
export interface CotCoachConfig {
  default_enabled: boolean;
  default_adapter_id: string | null;
  adapters: CotAdapterInfo[];
}

/** GET /api/v1/config */
export interface Config {
  engine: EngineInfo;
  agents: ConfigAgent[];
  default_model: string;
  decks: ConfigDeck[];
  replays: ReplaySummary[];
  modes: string[];
  domains: string[];
  score_goal: number;
  fold_defaults: {
    v3_only: FoldDefaults;
    cross_engine: FoldDefaults;
  };
  video_export?: VideoExportCapability;
  cot_coach?: CotCoachConfig;
}

/** GET /api/v1/catalog —— card_id → 卡面信息。 */
export interface CatalogEntry {
  card_id: string;
  zh_name: string;
  en_name: string;
  zh_text: string;
  en_text: string;
  image_url: string;
  fallback_image_url: string;
  set_code: string;
  printing_code: string;
}

export type CardCatalog = Record<string, CatalogEntry>;

/* ---------- 牌组 ---------- */

export interface DeckSummary {
  id: string;
  name: string;
  legend_id: string;
  champion_id: string;
  source: string;
}

/** 分区既可以是卡牌 ID 列表，也可以是 `{卡牌ID: 张数}` 映射。 */
export type DeckSection = string[] | Record<string, number>;

/** 组牌器形状的卡组（POST /api/v1/decks 的请求体）。 */
export interface DeckDefinition {
  name: string;
  legend: string;
  champion: string;
  main: DeckSection;
  runes: DeckSection;
  battlefields: DeckSection;
  extra_legends?: string[];
}

/** DELETE /api/v1/decks/{id} */
export interface DeleteDeckResult {
  deleted: boolean;
}

/* ---------- 请求体 ---------- */

/** 引擎构造开关（开局 / 分叉时的 `engine` 字段）。 */
export interface EngineOptionsPayload {
  fold_forced_single?: boolean;
  fold_equivalent_runes?: boolean;
  expose_mulligan?: boolean;
  record_trace?: boolean;
}

/** 席位上的人类 / AI 配置。 */
export interface SeatAgentPayload {
  human_seat?: number;
  opponent?: string;
  search_budget?: string;
  seat0_agent?: string;
  seat0_search?: string;
  seat1_agent?: string;
  seat1_search?: string;
}

/** POST /api/v1/matches —— 后端只接受扁平字段。 */
export interface CreateMatchPayload extends SeatAgentPayload {
  mode?: MatchMode;
  deck0?: string;
  deck1?: string;
  first_seat?: number | 'random';
  xray?: boolean;
  auto?: boolean;
  auto_ai?: boolean;
  auto_interval_ms?: number;
  engine?: EngineOptionsPayload;
}

/** POST /api/v1/matches/{id}/fork —— 与开局同构的扁平字段。 */
export interface ForkPayload extends SeatAgentPayload {
  revision?: number;
  auto_pass?: boolean;
  exact?: boolean;
  from_step?: number;
  mode?: MatchMode;
  xray?: boolean;
  auto?: boolean;
  auto_ai?: boolean;
  auto_interval_ms?: number;
  engine?: EngineOptionsPayload;
}

/**
 * 规范动作载荷。后端线动作是 `(kind, payload)`：
 *   option → number；set / ordered → number[]；allocate → [idx, amount][]。
 */
export type ActionPayload =
  | number
  | number[]
  | Array<[number, number]>;

export interface SubmitActionBody {
  seat: number;
  revision: number;
  analysis_id?: string;
  request_id: number;
  kind: ActionKind;
  payload: ActionPayload;
}

export interface PrefixLegalityBody {
  revision: number;
  seat: number;
  request_id: number;
  prefix: number[];
}

/** POST /api/v1/matches/{id}/ballot/prefix */
export interface PrefixLegalityResponse {
  request_id: number | null;
  prefix: number[];
  mask: boolean[];
  can_stop: boolean;
}

/** POST /api/v1/matches/{id}/ai/step */
export interface AiStepBody {
  steps?: number;
}

/** POST /api/v1/matches/{id}/ai/auto */
export interface AiAutoBody {
  enabled: boolean;
  interval_ms?: number;
}

/** POST /api/v1/matches/{id}/ai/auto 的返回。 */
export interface AiAutoResult {
  enabled: boolean;
  interval_ms: number;
}

/** POST /api/v1/matches/{id}/ai/cancel 的返回。 */
export interface CancelAiResult {
  cancelled: boolean;
  job_id: string | null;
}

export interface AnalyzeBody {
  revision?: number;
  request_id?: number;
  step?: number;
  agent_id: string;
  budget: string;
  top_k: number;
  cot_enabled?: boolean;
  cot_adapter_id?: string;
}

export interface UndoBody {
  revision?: number;
  to_step?: number;
}

/** POST /api/v1/matches/{id}/takeover —— agent 缺省表示交回人类。 */
export interface TakeoverBody {
  seat: number;
  agent?: string;
  budget?: string;
}

/** POST /api/v1/matches/{id}/xray 与 /view 的请求体。 */
export interface ToggleBody {
  agent_id?: string;
  enabled: boolean;
}

/** POST /api/v1/matches/{id}/xray 与 /view 的返回。 */
export interface ToggleResult {
  enabled: boolean;
}

/** POST /api/v1/replays/load */
export interface LoadReplayBody {
  replay_id: string;
  step?: number;
  takeover_mode?: 'hotseat' | 'human_vs_ai' | string;
  opponent?: string;
  search_budget?: string;
}

/* ---------- 作业 ---------- */

/** 作业状态（后端 `runtime.jobs`）。 */
export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled' | Loose;

/** 作业类型。 */
export type JobKind = 'ai' | 'analyze' | 'video' | Loose;

/** 后台长作业进度（例如视频导出）。 */
export interface JobProgress {
  stage: string;
  current: number;
  total: number;
  percent: number;
  message: string;
}

/** POST /api/v1/matches/{id}/video 请求参数。 */
export interface VideoExportBody {
  preset?: 'smart' | 'full' | 'fast';
  perspective?: 'seat';
  revision: number;
  viewer_seat?: number;
  resolution?: '1080p' | '720p';
  speed?: number;
  fps?: number;
  show_sidebar?: boolean;
  include_intro?: boolean;
  include_outro?: boolean;
}

/** 视频导出作业完成结果。 */
export interface VideoExportResult {
  video_id: string;
  filename: string;
  download_url: string;
  size_bytes: number;
  duration_sec: number;
  frame_count: number;
  width: number;
  height: number;
  fps: number;
  elapsed_ms: number;
  preset: string;
  perspective: string;
}

/** 异步作业的受理回执（提交时与 GET /api/v1/jobs/{id} 结构一致）。 */
export interface JobReceipt {
  id: string;
  kind: JobKind;
  match_id: string | null;
  status: JobStatus;
  error: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  progress?: JobProgress;
  result?: VideoExportResult;
}

/* ---------- 导出 ---------- */

/** 线动作的 JSON 形态：`[kind, payload]`。 */
export type ActionJson =
  | ['option', number]
  | ['set', number[]]
  | ['ordered', number[]]
  | ['allocate', Array<[number, number]>];

export interface ExportSeat {
  agent: string;
  budget: string;
}

export interface ExportDecision {
  step: number;
  seat: number;
  turn: number;
  phase: string;
  window: string;
  request_id: number | null;
  action: ActionJson;
  total_decisions: number;
}

export interface ExportSession {
  seed: string;
  first_seat: number;
  deck_indices: number[];
  engine_options: EngineOptionsPayload;
  history: ActionJson[];
  decisions: ExportDecision[];
}

/** POST /api/v1/matches/{id}/export —— 仅终局明确授权后返回。 */
export interface ExportResult {
  scope: 'full_replay';
  game_id: 'riftbound';
  pack_sha256: string;
  bridge_git_sha: string;
  revision: number;
  deck_file_sha256: string[];
  match_id: string;
  mode: MatchMode;
  created_at: number;
  decks: string[];
  seats: ExportSeat[];
  session: ExportSession;
}

/* ---------- SSE ---------- */

export interface EventHandlers {
  open?: () => void;
  state?: (view: MatchView) => void;
  thinking?: (thinking: ThinkingView | null) => void;
  analysis?: (analysis: XrayView | null) => void;
  error?: (message: string, payload?: unknown) => void;
}
