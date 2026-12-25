import { createTransport } from '../../../../../common/contracts/session';
/**
 * /api/v1 客户端：REST 命令 + SSE 状态订阅。
 *
 * 约定：
 *  - 基础路径 /api/v1；dev server 已把 /api 代理到后端。
 *  - 所有失败统一抛 ApiError，携带服务端返回的 error 字段。
 *  - 开局 / 动作 / 悔棋 / 分叉 / 载入复盘都直接返回完整视图模型（MatchView）。
 */

import type {
  AiAutoBody,
  AiAutoResult,
  AiStepBody,
  AnalyzeBody,
  CancelAiResult,
  CardCatalog,
  Config,
  CreateMatchPayload,
  DeckDefinition,
  DeckSummary,
  DeleteDeckResult,
  EventHandlers,
  ExportResult,
  ForkPayload,
  JobReceipt,
  LoadReplayBody,
  MatchView,
  PrefixLegalityBody,
  PrefixLegalityResponse,
  SubmitActionBody,
  TakeoverBody,
  ThinkingView,
  ToggleBody,
  ToggleResult,
  UndoBody,
  VideoExportBody,
  ViewMode,
  XrayView,
} from './types';

const DEFAULT_API_BASE = '/api/v1';

let apiBase = DEFAULT_API_BASE;
export const transport = createTransport();

/** 覆盖 API 基础路径（例如部署到子路径时）。 */
export function setApiBase(base: string): void {
  apiBase = base.replace(/\/+$/, '');
}

export function getApiBase(): string {
  return apiBase;
}

/** 服务端返回的失败。serverError 即响应体里的 error 字段。 */
export class ApiError extends Error {
  readonly status: number;
  readonly serverError: string | null;
  readonly body: unknown;

  constructor(status: number, serverError: string | null, body: unknown) {
    super(serverError ?? 'HTTP ' + status);
    this.name = 'ApiError';
    this.status = status;
    this.serverError = serverError;
    this.body = body;
  }
}

function extractError(body: unknown): string | null {
  if (typeof body === 'string') {
    const trimmed = body.trim();
    return trimmed.length > 0 ? trimmed : null;
  }
  if (body !== null && typeof body === 'object') {
    const record = body as Record<string, unknown>;
    for (const key of ['error', 'message', 'detail']) {
      const value = record[key];
      if (typeof value === 'string' && value.trim().length > 0) {
        return value.trim();
      }
    }
  }
  return null;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' };
  if (init.body !== undefined) {
    headers['Content-Type'] = 'application/json';
  }
  const extra = init.headers as Record<string, string> | undefined;
  if (extra) {
    Object.assign(headers, extra);
  }

  const response = await transport.request(apiBase + path, { ...init, headers });

  const text = await response.text();
  let body: unknown;
  if (text.length > 0) {
    try {
      body = JSON.parse(text);
    } catch {
      body = text;
    }
  }

  if (!response.ok) {
    throw new ApiError(response.status, extractError(body), body);
  }
  return body as T;
}

function json(value: unknown): string {
  return JSON.stringify(value);
}

function matchPath(id: string, suffix = ''): string {
  return '/matches/' + encodeURIComponent(id) + suffix;
}

/** 查询串构造：只拼非空项。 */
function query(params: Record<string, string | number | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) {
      search.set(key, String(value));
    }
  }
  const text = search.toString();
  return text.length > 0 ? '?' + text : '';
}

/* ---------- 配置与目录 ---------- */

export function getConfig(): Promise<Config> {
  return request<Config>('/config');
}

export function getCatalog(): Promise<CardCatalog> {
  return request<CardCatalog>('/catalog');
}

/** GET /api/v1/decks —— 后端返回 `{decks: [...]}`，这里拆出数组。 */
export async function listDecks(): Promise<DeckSummary[]> {
  const body = await request<unknown>('/decks');
  if (Array.isArray(body)) {
    return body as DeckSummary[];
  }
  if (body !== null && typeof body === 'object') {
    const decks = (body as { decks?: unknown }).decks;
    if (Array.isArray(decks)) {
      return decks as DeckSummary[];
    }
  }
  return [];
}

/** 按标识读取组牌工坊中的完整构筑。 */
export function getDeck(id: string): Promise<DeckDefinition> {
  return request<DeckDefinition>('/decks/' + encodeURIComponent(id));
}

export function saveDeck(deck: DeckDefinition): Promise<DeckSummary> {
  return request<DeckSummary>('/decks', { method: 'POST', body: json(deck) });
}

/** DELETE /api/v1/decks/{id} */
export function deleteDeck(id: string): Promise<DeleteDeckResult> {
  return request<DeleteDeckResult>('/decks/' + encodeURIComponent(id), { method: 'DELETE' });
}

/* ---------- 对局 ---------- */

/** POST /api/v1/matches —— 直接返回完整视图模型。 */
export function createMatch(payload: CreateMatchPayload): Promise<MatchView> {
  return request<MatchView>('/matches', { method: 'POST', body: json(payload) });
}

/** GET /api/v1/matches/{id}?view=…&seat=… */
export function getMatch(id: string, options?: { view?: ViewMode; seat?: number }): Promise<MatchView> {
  return request<MatchView>(
    matchPath(id) + query({ view: options?.view, seat: options?.seat })
  );
}

/** 历史局面只读重放，沿用当前观察权限。 */
export function previewMatch(view: MatchView, step: number): Promise<MatchView> {
  return request<MatchView>(matchPath(view.match_id, '/preview') + query({
    step, revision: view.revision, view: view.view_mode, seat: view.viewer_seat,
  }));
}

/** POST /api/v1/matches/{id}/actions */
export function submitAction(id: string, body: SubmitActionBody): Promise<MatchView> {
  return request<MatchView>(matchPath(id, '/actions'), { method: 'POST', body: json(body) });
}

/** POST /api/v1/matches/{id}/ballot/prefix */
export function prefixLegality(id: string, body: PrefixLegalityBody): Promise<PrefixLegalityResponse> {
  return request<PrefixLegalityResponse>(matchPath(id, '/ballot/prefix'), {
    method: 'POST',
    body: json(body),
  });
}

/** POST /api/v1/matches/{id}/ai/step —— 返回作业回执。 */
export function aiStep(id: string, revision: number, body: AiStepBody = {}): Promise<JobReceipt> {
  return request<JobReceipt>(matchPath(id, '/ai/step'), { method: 'POST', body: json({ ...body, revision }) });
}

/** POST /api/v1/matches/{id}/ai/auto */
export function setAiAuto(id: string, revision: number, body: AiAutoBody): Promise<AiAutoResult> {
  return request<AiAutoResult>(matchPath(id, '/ai/auto'), { method: 'POST', body: json({ ...body, revision }) });
}

/** POST /api/v1/matches/{id}/ai/cancel */
export function cancelAi(id: string, revision: number, coachOnly = false): Promise<CancelAiResult> {
  return request<CancelAiResult>(matchPath(id, '/ai/cancel'), { method: 'POST', body: json({ revision, ...(coachOnly ? { kind: 'analyze' } : {}) }) });
}

/** POST /api/v1/matches/{id}/analyze —— 返回作业回执。 */
export function analyze(id: string, body: AnalyzeBody): Promise<JobReceipt> {
  return request<JobReceipt>(matchPath(id, '/analyze'), { method: 'POST', body: json(body) });
}

/** POST /api/v1/matches/{id}/undo */
export function undo(id: string, revision: number, body: UndoBody = {}): Promise<MatchView> {
  return request<MatchView>(matchPath(id, '/undo'), { method: 'POST', body: json({ ...body, revision }) });
}

/** POST /api/v1/matches/{id}/fork —— 返回新对局的视图模型。 */
export function fork(id: string, revision: number, payload: ForkPayload = {}): Promise<MatchView> {
  return request<MatchView>(matchPath(id, '/fork'), { method: 'POST', body: json({ ...payload, revision }) });
}

/** POST /api/v1/matches/{id}/takeover */
export function takeover(id: string, revision: number, body: TakeoverBody): Promise<MatchView> {
  return request<MatchView>(matchPath(id, '/takeover'), { method: 'POST', body: json({ ...body, revision }) });
}

/** POST /api/v1/matches/{id}/xray —— 开关教练面板。 */
export function setXray(id: string, revision: number, body: ToggleBody): Promise<ToggleResult> {
  return request<ToggleResult>(matchPath(id, '/xray'), {
    method: 'POST',
    body: json({ ...body, revision }),
  });
}

/** POST /api/v1/matches/{id}/priority —— 切换时点模式（仅响应可用时点 / 全时点）。 */
export function setPriority(id: string, revision: number, body: { auto_pass: boolean }): Promise<{ auto_pass: boolean }> {
  return request<{ auto_pass: boolean }>(matchPath(id, '/priority'), {
    method: 'POST',
    body: json({ ...body, revision }),
  });
}

export function handoff(view: MatchView, seat: number): Promise<MatchView> {
  return request<MatchView>(matchPath(view.match_id, '/handoff'), {
    method: 'POST', body: json({ seat, revision: view.revision }),
  });
}

export type CalibrationTier = 'casual' | 'skilled' | 'competitive';

export interface CalibrationMetaParams {
  playerTier?: CalibrationTier | '';
  pairId?: string;
}

export function exportAuthorized(view: MatchView, calibration?: CalibrationMetaParams): Promise<ExportResult> {
  if (!view.done) throw new Error('完整复盘仅限已结束的对局');
  const body: Record<string, unknown> = { revision: view.revision, authorize_full_replay: true };
  if (calibration?.playerTier) body.player_tier = calibration.playerTier;
  if (calibration?.pairId?.trim()) body.pair_id = calibration.pairId.trim();
  return request<ExportResult>(matchPath(view.match_id, '/export'), {
    method: 'POST', body: json(body),
  });
}

/** GET /api/v1/matches/{id}/export —— 支持可选真人标定元数据透传。 */
export function exportMatch(id: string, calibration?: CalibrationMetaParams): Promise<Record<string, unknown>> {
  return request<Record<string, unknown>>(
    matchPath(id, '/export') + query({
      player_tier: calibration?.playerTier || undefined,
      pair_id: calibration?.pairId?.trim() || undefined,
    }),
  );
}

/** GET /api/v1/matches/{id}/mistakes?format=jsonl —— 导出当前授权席位的整局合规错题 JSONL。 */
export async function exportMistakesJsonl(
  id: string,
  options?: { includeAbstained?: boolean; seriesId?: string },
): Promise<{ text: string; filename: string }> {
  const path = matchPath(id, '/mistakes') + query({
    format: 'jsonl',
    include_abstained: options?.includeAbstained ? '1' : undefined,
    series_id: options?.seriesId?.trim() || undefined,
  });
  const response = await transport.request(apiBase + path, {
    headers: { Accept: 'application/x-ndjson, application/json' },
  });
  const text = await response.text();
  if (!response.ok) {
    let parsed: unknown = text;
    try {
      parsed = text ? JSON.parse(text) : text;
    } catch {
      parsed = text;
    }
    throw new ApiError(response.status, extractError(parsed), parsed);
  }
  const disp = response.headers.get('Content-Disposition') ?? '';
  const matched = /filename="([^"]+)"/.exec(disp);
  return {
    text,
    filename: matched?.[1] ?? `riftbound-mistakes-${id}.jsonl`,
  };
}

/** POST /api/v1/matches/{id}/video —— 提交异步 MP4 视频导出作业。 */
export function exportVideo(id: string, body: VideoExportBody): Promise<JobReceipt> {
  return request<JobReceipt>(matchPath(id, '/video'), { method: 'POST', body: json(body) });
}

/** POST /api/v1/replays/load —— 返回载入后的视图模型。 */
export function loadReplay(body: LoadReplayBody): Promise<MatchView> {
  return request<MatchView>('/replays/load', { method: 'POST', body: json(body) });
}

/** POST /api/v1/replays/import —— 导入工作台导出的对局 JSON。 */
export function importReplay(replay: string): Promise<MatchView> {
  return request<MatchView>('/replays/import', { method: 'POST', body: replay });
}

/* ---------- 作业 ---------- */

/** GET /api/v1/jobs/{id} */
export function getJob(id: string): Promise<JobReceipt> {
  return request<JobReceipt>('/jobs/' + encodeURIComponent(id));
}

/** POST /api/v1/jobs/{id}/cancel */
export function cancelJob(id: string): Promise<CancelAiResult> {
  return request<CancelAiResult>('/jobs/' + encodeURIComponent(id) + '/cancel', { method: 'POST', body: '{}' });
}

/* ---------- SSE ---------- */

function parseData<T>(raw: unknown): T | undefined {
  if (typeof raw !== 'string' || raw.length === 0) {
    return undefined;
  }
  try {
    return JSON.parse(raw) as T;
  } catch {
    return undefined;
  }
}

/**
 * 订阅对局事件流：state / thinking / analysis / error。
 * 返回取消订阅函数；断线后按指数退避自动重连。
 */
export function subscribeEvents(id: string, handlers: EventHandlers, seat?: number): () => void {
  let source: EventSource | null = null;
  let closed = false;
  let retryTimer: number | null = null;
  let retryDelay = 1500;

  const scheduleReconnect = (): void => {
    if (closed || retryTimer !== null) {
      return;
    }
    retryTimer = window.setTimeout(() => {
      retryTimer = null;
      open();
    }, retryDelay);
    retryDelay = Math.min(retryDelay * 2, 10000);
  };

  const open = (): void => {
    if (closed) {
      return;
    }
    source = transport.events(apiBase + matchPath(id, '/events') + query({ seat }));

    source.addEventListener('state', (event: Event) => {
      const view = parseData<MatchView>((event as MessageEvent).data);
      if (view) {
        handlers.state?.(view);
      }
    });

    source.addEventListener('thinking', (event: Event) => {
      handlers.thinking?.(parseData<ThinkingView>((event as MessageEvent).data) ?? null);
    });

    source.addEventListener('analysis', (event: Event) => {
      handlers.analysis?.(parseData<XrayView>((event as MessageEvent).data) ?? null);
    });

    source.addEventListener('error', (event: Event) => {
      const raw = (event as MessageEvent).data;
      // 服务端主动下发的 error 事件带 data；传输层断开没有 data，交给 onerror 处理。
      if (typeof raw !== 'string' || raw.length === 0) {
        return;
      }
      const payload = parseData<{ error?: string }>(raw);
      handlers.error?.(payload?.error ?? raw, payload);
    });

    source.onopen = () => {
      retryDelay = 1500;
      handlers.open?.();
    };

    source.onerror = () => {
      if (closed) {
        return;
      }
      // 流未断（服务端 error 事件也会触发 onerror）→ 不重连。
      if (source !== null && source.readyState === EventSource.OPEN) {
        return;
      }
      source?.close();
      source = null;
      scheduleReconnect();
    };
  };

  open();

  return () => {
    closed = true;
    if (retryTimer !== null) {
      window.clearTimeout(retryTimer);
      retryTimer = null;
    }
    source?.close();
    source = null;
  };
}
