import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react';

import * as api from '../api/client';
import type {
  BallotCandidate,
  Card,
  CardCatalog,
  Config,
  CreateMatchPayload,
  MatchView,
  ActionKind,
  XrayCandidate,
} from '../api/types';
import {
  allocateValid,
  amountCandidate,
  candidateRefs,
  candidatesForHandle,
  candidatesForZone,
  legalTargets,
  playableHandles,
  quickCandidates,
  setCandidateIndex,
} from '../lib/ballot';
import { quickBudget } from '../lib/searchBudget';

/** 拖拽中的来源实体与指针位置。 */
export interface DragState {
  handle: number;
  x: number;
  y: number;
}

export interface MatchState {
  config: Config | null;
  catalog: CardCatalog;
  view: MatchView | null;
  status: 'idle' | 'loading' | 'ready' | 'error';
  error: string;
  toast: string;
  busy: boolean;
  ballotKey: string;
  selectedHandle: number | null;
  setPrefix: number[];
  setMask: boolean[];
  setCanStop: boolean;
  alloc: Record<number, number>;
  amount: number | null;
  chooser: BallotCandidate[] | null;
  hoverChainId: number | null;
  hoverCandidate: BallotCandidate | null;
  pinned: BallotCandidate | null;
  historyView: MatchView | null;
  preview: { card: Card; x: number; y: number } | null;
  zoneModal: { title: string; cards: Card[] } | null;
  drag: DragState | null;
  motion: 'on' | 'off';
  drawerOpen: boolean;
  analysisAgent: string;
  analysisBudget: string;
  cotEnabled: boolean;
  cotAdapterId: string;
  autoPlay: boolean;
  autoInterval: number;
  videoDialogOpen: boolean;
}

export interface MatchStore extends MatchState {
  quick: BallotCandidate[];
  playableHandles: ReadonlySet<number>;
  targetHandles: ReadonlySet<number>;
  targetZoneIds: ReadonlySet<number>;
  pickedOrder: ReadonlyMap<number, number>;
  allocByHandle: ReadonlyMap<number, { idx: number; amount: number }>;
  boot: () => Promise<void>;
  newMatch: (payload: Record<string, unknown>) => Promise<void>;
  loadReplay: (replayId: string, step?: number) => Promise<void>;
  importReplayFile: (file: File) => Promise<void>;
  openVideoDialog: () => void;
  closeVideoDialog: () => void;
  clickHandle: (handle: number) => void;
  clickZone: (zoneId: number) => void;
  choose: (idx: number) => void;
  closeChooser: () => void;
  clearSelection: () => void;
  submitOption: (idx: number) => void;
  submitSet: () => void;
  clearSet: () => void;
  adjustAlloc: (idx: number, delta: number) => void;
  submitAlloc: () => void;
  setAmount: (value: number) => void;
  submitAmount: () => void;
  undo: () => Promise<void>;
  aiStep: () => Promise<void>;
  setAuto: (enabled: boolean, intervalMs?: number) => Promise<void>;
  cancelAi: () => Promise<void>;
  analyze: (
    budgetId?: string,
    overrides?: { cotEnabled?: boolean; cotAdapterId?: string },
  ) => Promise<void>;
  isPreview: boolean;
  liveDone: boolean;
  previewStep: (step: number) => Promise<void>;
  returnLive: () => void;
  previewAction: (item: XrayCandidate) => void;
  executeAction: (item: XrayCandidate) => Promise<void>;
  switchSeat: () => Promise<void>;
  undoTo: (step: number) => Promise<void>;
  takeover: (seat: number) => Promise<void>;
  fork: (step?: number) => Promise<void>;
  exportLog: (calibration?: api.CalibrationMetaParams) => Promise<void>;
  exportMistakes: (options?: {
    includeAbstained?: boolean;
    fallbackJsonl?: string;
    fallbackFilename?: string;
  }) => Promise<void>;
  toggleDrawer: () => Promise<void>;
  closeDrawer: () => void;
  setAnalysisAgent: (agentId: string) => void;
  setAnalysisBudget: (budgetId: string) => void;
  setCotEnabled: (enabled: boolean) => void;
  setCotAdapterId: (adapterId: string) => void;
  togglePriority: () => Promise<void>;
  toggleMotion: () => void;
  hoverChain: (id: number | null) => void;
  setHoverCandidate: (candidate: BallotCandidate | null) => void;
  showPreview: (card: Card, x: number, y: number) => void;
  hidePreview: () => void;
  openZone: (title: string, cards: Card[]) => void;
  closeZone: () => void;
  startDrag: (handle: number, event: ReactPointerEvent) => void;
  say: (message: string) => void;
}

const EMPTY_CATALOG: CardCatalog = {};

const INITIAL: MatchState = {
  config: null,
  catalog: EMPTY_CATALOG,
  view: null,
  status: 'idle',
  error: '',
  toast: '',
  busy: false,
  ballotKey: '',
  selectedHandle: null,
  setPrefix: [],
  setMask: [],
  setCanStop: false,
  alloc: {},
  amount: null,
  chooser: null,
  hoverChainId: null,
  hoverCandidate: null,
  pinned: null,
  historyView: null,
  preview: null,
  zoneModal: null,
  drag: null,
  motion: 'on',
  drawerOpen: false,
  analysisAgent: '',
  analysisBudget: '',
  cotEnabled: false,
  cotAdapterId: '',
  autoPlay: false,
  autoInterval: 600,
  videoDialogOpen: false,
};

function message(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isView(result: unknown): boolean {
  if (!result || typeof result !== 'object') {
    return false;
  }
  const raw = result as Record<string, unknown>;
  return Array.isArray(raw.seats) && 'viewer_seat' in raw && 'scores' in raw;
}

function asView(result: unknown): MatchView {
  const raw = result as { view?: MatchView } & Partial<MatchView>;
  return (raw.view ?? raw) as MatchView;
}

/** 新选票到来时重置本地交互状态；同一张选票内保持不变。 */
function ballotLocal(view: MatchView, prev: MatchState): Partial<MatchState> {
  const ballot = view.ballot;
  const key = ballot ? `${view.match_id}:${view.revision}:${ballot.request_id}:${ballot.kind}` : '';
  if (key === prev.ballotKey) {
    return { ballotKey: key };
  }
  const base: Partial<MatchState> = {
    ballotKey: key,
    selectedHandle: null,
    setPrefix: [],
    setMask: [],
    setCanStop: false,
    alloc: {},
    amount: null,
    chooser: null,
    hoverCandidate: null,
    pinned: null,
  };
  if (!ballot) {
    return base;
  }
  if (ballot.kind === 'Set' || ballot.kind === 'Ordered') {
    return {
      ...base,
      setMask: (ballot.set_meta?.mask ?? []).map(Boolean),
      setCanStop: Boolean(ballot.set_meta?.can_stop),
    };
  }
  if (ballot.kind === 'Allocate') {
    const min = ballot.alloc_meta?.min_each ?? 0;
    const alloc: Record<number, number> = {};
    for (const candidate of ballot.candidates) {
      alloc[candidate.idx] = min;
    }
    return { ...base, alloc };
  }
  if (ballot.kind === 'Amount') {
    return { ...base, amount: ballot.amount_meta?.min ?? null };
  }
  return base;
}

const MatchContext = createContext<MatchStore | null>(null);

/** 对局状态仓库：视图、SSE 连接、四类选票的本地交互状态。 */
export function MatchProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<MatchState>(INITIAL);
  const stateRef = useRef(state);
  stateRef.current = state;
  const unsubRef = useRef<(() => void) | null>(null);
  const prefixSeq = useRef(0);
  const historySeq = useRef(0);
  const prefillKey = useRef('');
  const activeId = useRef('');
  const watchedSeat = useRef<number | undefined>(undefined);
  const toastTimer = useRef<number | null>(null);
  const dragRef = useRef<{ handle: number; startX: number; startY: number; active: boolean } | null>(null);

  const patch = useCallback((next: Partial<MatchState>) => {
    setState((prev) => ({ ...prev, ...next }));
  }, []);

  const applyView = useCallback((view: MatchView) => {
    if (activeId.current !== view.match_id || watchedSeat.current !== view.viewer_seat) return;
    if (view.handoff_seat != null) {
      unsubRef.current?.();
      unsubRef.current = null;
      ++historySeq.current;
      ++prefixSeq.current;
      dragRef.current = null;
    }
    setState((prev) => {
      const old = prev.view;
      if (old?.match_id === view.match_id && old.revision > view.revision) return prev;
      if (view.handoff_seat != null) {
        return { ...INITIAL, config: prev.config, catalog: prev.catalog, motion: prev.motion,
          analysisAgent: prev.analysisAgent, analysisBudget: prev.analysisBudget,
          cotEnabled: prev.cotEnabled, cotAdapterId: prev.cotAdapterId, view, status: 'ready' };
      }
      let next = view;
      if (old?.match_id === view.match_id && old.revision === view.revision && old.step === view.step) {
        const freshXray =
          old.xray && old.xray.revision === view.revision && old.xray.step === view.step && view.xray_enabled !== false
            ? (view.xray ?? old.xray)
            : view.xray;
        const freshThinking =
          old.thinking === null && view.thinking?.kind === 'analyze' && freshXray?.revision === view.revision
            ? null
            : view.thinking;
        if (freshXray !== view.xray || freshThinking !== view.thinking) {
          next = { ...view, xray: freshXray, thinking: freshThinking };
        }
      }
      const changed = old?.xray?.analysis_id !== next.xray?.analysis_id;
      return { ...prev, view: next, status: 'ready', error: '', ...ballotLocal(next, prev),
        ...(changed && next.xray?.analysis_id && next.xray.model_id === prev.analysisAgent
          ? { analysisBudget: next.xray.budget_id } : {}),
        ...(changed ? { pinned: null, hoverCandidate: null } : {}) };
    });
  }, []);

  const say = useCallback(
    (text: string) => {
      patch({ toast: text });
      if (toastTimer.current != null) {
        window.clearTimeout(toastTimer.current);
      }
      toastTimer.current = window.setTimeout(() => patch({ toast: '' }), 2600);
    },
    [patch],
  );

  /** 接管一局：订阅事件流并渲染首帧。 */
  const adopt = useCallback(
    (view: MatchView) => {
      ++historySeq.current;
      ++prefixSeq.current;
      activeId.current = view.match_id;
      watchedSeat.current = view.viewer_seat;
      sessionStorage.setItem('tcg.active-match', view.match_id);
      unsubRef.current?.();
      unsubRef.current = view.handoff_seat != null ? null : api.subscribeEvents(view.match_id, {
        state: (next: MatchView) => applyView(next),
        thinking: (thinking: MatchView['thinking']) =>
          setState((prev) => {
            if (prev.view?.match_id !== view.match_id) return prev;
            const nextHistory = prev.historyView && prev.historyView.match_id === view.match_id
              ? { ...prev.historyView, thinking }
              : prev.historyView;
            return { ...prev, view: { ...prev.view, thinking }, historyView: nextHistory };
          }),
        analysis: (xray: MatchView['xray']) =>
          setState((prev) => {
            const live = prev.view;
            if (!live || !xray || live.match_id !== xray.match_id || live.revision !== xray.revision
              || prev.analysisAgent !== xray.model_id || !prev.drawerOpen) return prev;
            const hist = prev.historyView;
            if (hist && hist.match_id === xray.match_id && hist.step === xray.step
              && xray.viewer_seat === hist.viewer_seat) {
              return { ...prev, historyView: { ...hist, xray }, analysisBudget: xray.budget_id };
            }
            if (live.step !== xray.step || xray.viewer_seat !== live.active_seat
              || (live.ballot && live.ballot.request_id !== xray.request_id)) return prev;
            return { ...prev, view: { ...live, xray }, analysisBudget: xray.budget_id };
          }),
        error: (event: { error?: string } | string) =>
          say(typeof event === 'string' ? event : (event?.error ?? '未知错误')),
      }, watchedSeat.current);
      const sameMatch = view.match_id === stateRef.current.view?.match_id;
      const analysisAgent = view.coach_agent || stateRef.current.analysisAgent;
      const coach = stateRef.current.config?.agents.find((agent) => agent.id === analysisAgent);
      patch({ drawerOpen: view.xray_enabled ?? false, autoPlay: sameMatch && stateRef.current.autoPlay,
        analysisBudget: view.xray?.budget_id ?? quickBudget(coach)?.id ?? '',
        historyView: null, chooser: null, pinned: null, preview: null, zoneModal: null,
        analysisAgent });
      applyView(view);
    },
    [applyView, patch, say],
  );

  const boot = useCallback(async () => {
    patch({ status: 'loading', error: '' });
    try {
      const [config, catalog] = await Promise.all([api.getConfig(), api.getCatalog()]);
      const agent =
        config.agents.find((item) => item.id === config.default_model) ??
        config.agents.find((item) => item.family !== 'human');
      const cotCfg = config.cot_coach;
      patch({
        config,
        catalog,
        status: 'ready',
        analysisAgent: agent?.id ?? '',
        analysisBudget: quickBudget(agent)?.id ?? '',
        cotEnabled: Boolean(cotCfg?.default_enabled),
        cotAdapterId: cotCfg?.default_adapter_id ?? cotCfg?.adapters?.[0]?.id ?? '',
      });
      const last = sessionStorage.getItem('tcg.active-match');
      if (last && !activeId.current && !new URLSearchParams(location.search).has('replay')) {
        try {
          const restored = await api.getMatch(last);
          if (!activeId.current) adopt(restored);
        } catch (e) {
          if (e instanceof api.ApiError && [403,404,410].includes(e.status)) {
            sessionStorage.removeItem('tcg.active-match');
            say('之前的会话已失效，可新开对局或导入复盘');
          } else throw e;
        }
      }
    } catch (error) {
      patch({ status: 'error', error: message(error) });
    }
  }, [adopt, patch, say]);

  const newMatch = useCallback(
    async (payload: Record<string, unknown>) => {
      patch({ status: 'loading', error: '', busy: true });
      try {
        adopt(asView(await api.createMatch({ ...payload, coach_agent: stateRef.current.analysisAgent } as unknown as CreateMatchPayload)));
      } catch (error) {
        // 开局参数错误等不应把整页打成「后端未就绪」
        say(message(error));
        patch({ status: 'ready', error: '' });
      } finally {
        patch({ busy: false });
      }
    },
    [adopt, patch],
  );

  const loadReplay = useCallback(
    async (replayId: string, step?: number) => {
      patch({ status: 'loading', error: '', busy: true });
      try {
        adopt(asView(await api.loadReplay({ replay_id: replayId, step, takeover_mode: 'hotseat' })));
      } catch (error) {
        say(message(error));
        patch({ status: 'ready', error: '' });
      } finally {
        patch({ busy: false });
      }
    },
    [adopt, patch],
  );

  const importReplayFile = useCallback(
    async (file: File) => {
      patch({ status: 'loading', error: '', busy: true });
      try {
        const text = await file.text();
        // 原文交给服务端解析，避免旧文件中的 64 位整数经过 JS Number 舍入。
        adopt(asView(await api.importReplay(text)));
        say(`已导入对局：${file.name}`);
      } catch (error) {
        say(message(error));
        patch({ status: 'ready', error: '' });
      } finally {
        patch({ busy: false });
      }
    },
    [adopt, patch, say],
  );

  useEffect(() => () => unsubRef.current?.(), []);

  // 鼠标点过按钮后让出焦点，否则空格 / 回车会被按钮吞掉
  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      if (event.detail === 0) {
        return; // 键盘触发的点击保留焦点
      }
      const active = document.activeElement;
      if (active instanceof HTMLButtonElement) {
        active.blur();
      }
    };
    window.addEventListener('click', onClick);
    return () => window.removeEventListener('click', onClick);
  }, []);

  const submit = useCallback(
    async (kind: ActionKind, payload: unknown, analysisId?: string) => {
      const current = stateRef.current;
      const view = current.view;
      const ballot = view?.ballot;
      if (!view || !ballot || current.busy || current.historyView) {
        return;
      }
      patch({ busy: true, chooser: null });
      try {
        const body = {
          request_id: ballot.request_id,
          revision: view.revision,
          seat: view.viewer_seat,
          analysis_id: analysisId,
          kind,
          payload,
        } as unknown as Parameters<typeof api.submitAction>[1];
        const next = await api.submitAction(view.match_id, body);
        const result = asView(next);
        applyView(watchedSeat.current == null || result.viewer_seat === watchedSeat.current
          ? result : await api.getMatch(view.match_id, { seat: watchedSeat.current }));
      } catch (error) {
        if (error instanceof api.ApiError && error.status === 409) {
          try { applyView(await api.getMatch(view.match_id)); } catch { /* 保持拒绝，不重发原动作 */ }
        }
        say(message(error));
      } finally {
        patch({ busy: false });
      }
    },
    [applyView, patch, say],
  );

  const submitOption = useCallback((idx: number) => void submit('option', idx), [submit]);

  const clickHandle = useCallback(
    (handle: number) => {
      const current = stateRef.current;
      const ballot = current.view?.ballot;
      if (!ballot || current.busy || current.historyView) {
        return;
      }
      if (ballot.kind === 'Option') {
        const selected = current.selectedHandle;
        if (selected != null && selected !== handle) {
          const combos = ballot.candidates.filter((candidate) => {
            const refs = candidateRefs(candidate);
            return refs.subjectHandle === selected && refs.targetHandle === handle;
          });
          if (combos.length === 1) {
            submitOption(combos[0].idx);
            return;
          }
          if (combos.length > 1) {
            patch({ chooser: combos });
            return;
          }
        }
        const matches = candidatesForHandle(ballot, handle);
        if (matches.length === 1) {
          submitOption(matches[0].idx);
        } else if (matches.length > 1) {
          const hasSecondStep = matches.some((candidate) => {
            const refs = candidateRefs(candidate);
            return (refs.targetHandle != null && refs.targetHandle !== handle) || refs.destinationZoneId != null;
          });
          if (!hasSecondStep) {
            patch({ chooser: matches });
          } else {
            patch({ selectedHandle: selected === handle ? null : handle });
          }
        }
        return;
      }
      if (ballot.kind === 'Set' || ballot.kind === 'Ordered') {
        const idx = setCandidateIndex(ballot, handle);
        if (idx == null) {
          return;
        }
        const pos = current.setPrefix.indexOf(idx);
        const next =
          pos >= 0 ? current.setPrefix.slice(0, pos) : current.setMask[idx] ? [...current.setPrefix, idx] : null;
        if (next == null) {
          say('该选择当前不能加入');
          return;
        }
        const seq = ++prefixSeq.current;
        void (async () => {
          try {
            const result = (await api.prefixLegality(current.view!.match_id, {
              revision: current.view!.revision, seat: current.view!.viewer_seat,
              request_id: ballot.request_id,
              prefix: next,
            })) as { prefix?: number[]; mask?: Array<boolean | number>; can_stop?: boolean };
            if (seq !== prefixSeq.current || current.ballotKey !== stateRef.current.ballotKey) {
              return;
            }
            patch({
              setPrefix: result.prefix ?? next,
              setMask: (result.mask ?? []).map(Boolean),
              setCanStop: Boolean(result.can_stop),
            });
          } catch (error) {
            say(message(error));
          }
        })();
        return;
      }
      // Allocate / Amount：数量控件直接长在卡面上或行动条里
    },
    [patch, say, submitOption],
  );

  const clickZone = useCallback(
    (zoneId: number) => {
      const current = stateRef.current;
      const ballot = current.view?.ballot;
      if (!ballot || current.busy || ballot.kind !== 'Option') {
        return;
      }
      const matches = candidatesForZone(ballot, zoneId, current.selectedHandle);
      if (matches.length === 1) {
        submitOption(matches[0].idx);
      } else if (matches.length > 1) {
        patch({ chooser: matches });
      }
    },
    [patch, submitOption],
  );

  const submitSet = useCallback(() => {
    const current = stateRef.current;
    const kind = current.view?.ballot?.kind;
    if (!kind || !current.setCanStop) {
      return;
    }
    void submit(kind === 'Ordered' ? 'ordered' : 'set', current.setPrefix);
  }, [submit]);

  const clearSet = useCallback(() => {
    const current = stateRef.current;
    const ballot = current.view?.ballot;
    if (!ballot) {
      return;
    }
    prefixSeq.current += 1;
    patch({ setPrefix: [], setMask: (ballot.set_meta?.mask ?? []).map(Boolean), setCanStop: Boolean(ballot.set_meta?.can_stop) });
  }, [patch]);

  const adjustAlloc = useCallback(
    (idx: number, delta: number) => {
      const current = stateRef.current;
      const meta = current.view?.ballot?.alloc_meta;
      if (!meta) {
        return;
      }
      const now = current.alloc[idx] ?? meta.min_each;
      let next = Math.min(meta.max_each, Math.max(meta.min_each, now + delta));
      if (delta > 0) {
        const used = Object.entries(current.alloc).reduce(
          (sum, [key, value]) => sum + (Number(key) === idx ? 0 : value),
          0,
        );
        next = Math.min(next, meta.budget - used);
      }
      patch({ alloc: { ...current.alloc, [idx]: next } });
    },
    [patch],
  );

  const submitAlloc = useCallback(() => {
    const current = stateRef.current;
    if (!allocateValid(current.view?.ballot?.alloc_meta ?? null, current.alloc)) {
      return;
    }
    const pairs = Object.entries(current.alloc)
      .filter(([, value]) => value > 0)
      .map(([key, value]) => [Number(key), value]);
    void submit('allocate', pairs);
  }, [submit]);

  const setAmount = useCallback((value: number) => patch({ amount: value }), [patch]);

  const submitAmount = useCallback(() => {
    const current = stateRef.current;
    const ballot = current.view?.ballot;
    if (!ballot || current.amount == null) {
      return;
    }
    const candidate = amountCandidate(ballot, current.amount);
    if (candidate) {
      submitOption(candidate.idx);
    }
  }, [submitOption]);

  const withMatch = useCallback(
    async (run: (matchId: string) => Promise<unknown>) => {
      const matchId = stateRef.current.view?.match_id;
      if (!matchId) {
        return;
      }
      try {
        const result = await run(matchId);
        // 只有完整视图才套用；作业回执里也有 match_id，不能当成视图
        if (isView(result)) {
          applyView(watchedSeat.current == null ? asView(result) : await api.getMatch(matchId, { seat: watchedSeat.current }));
        }
      } catch (error) {
        say(message(error));
      }
    },
    [applyView, say],
  );

  const aiStep = useCallback(
    () => withMatch((id) => api.aiStep(id, stateRef.current.view!.revision, stateRef.current.view?.mode === 'pve' ? { steps: 64 } : {})),
    [withMatch],
  );
  const cancelAi = useCallback(() => withMatch((id) => api.cancelAi(id, stateRef.current.view!.revision, stateRef.current.view?.thinking?.kind === 'analyze')), [withMatch]);
  const setAuto = useCallback(
    async (enabled: boolean, intervalMs?: number) => {
      const view = stateRef.current.view;
      if (!view) {
        return;
      }
      const interval = intervalMs ?? stateRef.current.autoInterval;
      try {
        const result = await api.setAiAuto(view.match_id, view.revision, { enabled, interval_ms: interval });
        patch({ autoPlay: Boolean(result.enabled), autoInterval: result.interval_ms ?? interval });
      } catch (error) {
        say(message(error));
      }
    },
    [patch, say],
  );

  const analyze = useCallback(async (
    budgetId?: string,
    overrides?: { cotEnabled?: boolean; cotAdapterId?: string },
  ) => {
    const { view, analysisAgent, analysisBudget, historyView, cotEnabled, cotAdapterId } = stateRef.current;
    if (!view || !analysisAgent) return;
    const isHistorical = Boolean(historyView);
    if (isHistorical && view.mode !== 'replay' && !view.done) return;
    const budget = budgetId || analysisBudget;
    const nextCotEnabled = overrides?.cotEnabled ?? cotEnabled;
    const nextCotAdapterId = overrides?.cotAdapterId ?? cotAdapterId;
    patch({
      analysisBudget: budget,
      ...(overrides?.cotEnabled !== undefined ? { cotEnabled: overrides.cotEnabled } : {}),
      ...(overrides?.cotAdapterId !== undefined ? { cotAdapterId: overrides.cotAdapterId } : {}),
    });
    try {
      await api.analyze(view.match_id, {
        agent_id: analysisAgent,
        budget,
        top_k: 64,
        revision: view.revision,
        ...(isHistorical && historyView
          ? { step: historyView.step }
          : { request_id: view.ballot?.request_id }),
        cot_enabled: nextCotEnabled,
        ...(nextCotEnabled && nextCotAdapterId ? { cot_adapter_id: nextCotAdapterId } : {}),
      });
    } catch (error) {
      say(message(error));
    }
  }, [patch, say]);

  const returnLive = useCallback(() => {
    ++historySeq.current;
    patch({ historyView: null, preview: null, zoneModal: null });
  }, [patch]);

  const undo = useCallback(async () => {
    const current = stateRef.current;
    const view = current.view;
    if (!view || current.busy) return;
    patch({ busy: true });
    try {
      const result = await api.undo(view.match_id, view.revision, {});
      returnLive();
      applyView(watchedSeat.current == null ? result : await api.getMatch(view.match_id, { seat: watchedSeat.current }));
    } catch (error) {
      say(message(error));
    } finally {
      patch({ busy: false });
    }
  }, [applyView, patch, returnLive, say]);

  const previewStep = useCallback(async (step: number) => {
    const { view } = stateRef.current;
    if (!view) return;
    if (step === view.step) {
      returnLive();
      return;
    }
    const seq = ++historySeq.current;
    try {
      let historyView: MatchView;
      try {
        historyView = await api.previewMatch(view, step);
      } catch (err) {
        if (err instanceof api.ApiError && err.status === 409 && activeId.current === view.match_id) {
          const fresh = await api.getMatch(
            view.match_id,
            watchedSeat.current == null ? undefined : { seat: watchedSeat.current },
          );
          applyView(fresh);
          if (step === fresh.step) {
            returnLive();
            return;
          }
          historyView = await api.previewMatch(fresh, step);
        } else {
          throw err;
        }
      }
      if (seq !== historySeq.current || activeId.current !== view.match_id) return;
      dragRef.current = null;
      patch({ historyView, chooser: null, selectedHandle: null, hoverCandidate: null, pinned: null,
        preview: null, zoneModal: null, drag: null });
    } catch (error) {
      if (seq === historySeq.current) say(message(error));
    }
  }, [applyView, patch, returnLive, say]);

  const validChoice = (item: XrayCandidate) => {
    const { view, historyView, analysisAgent, busy } = stateRef.current;
    const x = view?.xray;
    if (!view?.ballot || historyView || busy || !x?.analysis_id || !item.action
      || !x.top_candidates.includes(item) || x.model_id !== analysisAgent
      || x.match_id !== view.match_id || x.revision !== view.revision
      || x.step !== view.step || x.request_id !== view.ballot.request_id
      || x.viewer_seat !== view.active_seat || view.seats[view.active_seat].agent.family !== 'human') {
      say('推荐已失效，请重新分析当前局面');
      return null;
    }
    return { view, ballot: view.ballot, x, action: item.action };
  };

  const previewAction = async (item: XrayCandidate) => {
    const choice = validChoice(item);
    if (!choice) return;
    const { action, view, ballot } = choice;
    const seq = ++prefixSeq.current;
    const key = stateRef.current.ballotKey;
    prefillKey.current = key;
    const idx = action.kind === 'option' ? Number(action.payload) : item.candidate_index;
    const pinned = ballot.candidates.find((c) => c.idx === idx) ?? null;
    patch({ pinned, chooser: null, selectedHandle: null });
    if (action.kind === 'set' || action.kind === 'ordered') {
      try {
        const result = await api.prefixLegality(view.match_id, {
          revision: view.revision, seat: view.viewer_seat,
          request_id: ballot.request_id, prefix: action.payload as number[],
        });
        if (seq === prefixSeq.current && stateRef.current.ballotKey === key) {
          patch({ setPrefix: result.prefix, setMask: result.mask, setCanStop: result.can_stop });
        }
      } catch (error) { say(message(error)); }
    } else if (action.kind === 'allocate') {
      patch({ alloc: Object.fromEntries(action.payload as [number, number][]) });
    } else if (action.kind === 'amount') {
      patch({ amount: Number(action.payload) });
    }
  };

  const clearSelection = useCallback(() => {
    ++prefixSeq.current;
    const current = stateRef.current;
    if (current.view && current.ballotKey && prefillKey.current === current.ballotKey) {
      prefillKey.current = '';
      patch(ballotLocal(current.view, { ...current, ballotKey: '' }));
    } else {
      patch({ selectedHandle: null, chooser: null, pinned: null, hoverCandidate: null });
    }
  }, [patch]);

  const executeAction = async (item: XrayCandidate) => {
    const choice = validChoice(item);
    if (choice) await submit(choice.action.kind, choice.action.payload, choice.x.analysis_id);
  };

  const undoTo = useCallback(async (step: number) => {
    const current = stateRef.current;
    const { view } = current;
    if (!view || current.busy) return;
    patch({ busy: true });
    try {
      const result = await api.undo(view.match_id, view.revision, { to_step: step });
      returnLive();
      applyView(watchedSeat.current == null ? result : await api.getMatch(view.match_id, { seat: watchedSeat.current }));
    } catch (error) {
      say(message(error));
    } finally {
      patch({ busy: false });
    }
  }, [applyView, patch, returnLive, say]);
  const takeover = useCallback((seat: number) => withMatch((id) => api.takeover(id, stateRef.current.view!.revision, { seat })), [withMatch]);

  const fork = useCallback(async (step?: number) => {
    const current = stateRef.current;
    const { view } = current;
    if (!view || current.busy) return;
    patch({ busy: true });
    try {
      const forked = await api.fork(view.match_id, view.revision, {
        from_step: step ?? view.step,
        exact: true,
        mode: view.mode === 'pve' ? undefined : 'hotseat',
        auto_pass: view.priority_mode === 'auto',
      });
      adopt(forked);
      say('已分叉为新对局，原对局保留');
    } catch (error) {
      say(message(error));
    } finally {
      patch({ busy: false });
    }
  }, [adopt, patch, say]);

  const switchSeat = useCallback(async () => {
    const { view, historyView } = stateRef.current;
    if (!view || view.handoff_seat == null || historyView) return;
    try {
      const next = await api.handoff(view, view.handoff_seat);
      if (activeId.current === next.match_id) adopt(next);
    } catch (error) { say(message(error)); }
  }, [adopt, say]);

  const exportLog = useCallback(async (calibration?: api.CalibrationMetaParams) => {
    const view = stateRef.current.view;
    if (!view) {
      return;
    }
    try {
      const full = view.done && window.confirm('导出完整复盘？文件包含双方卡组、种子与全部动作。取消则仅保存当前席位摘要。');
      const data = full
        ? await api.exportAuthorized(view, calibration)
        : await api.exportMatch(view.match_id, calibration);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `riftbound-${view.match_id}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      const tag = calibration?.playerTier ? `（已标注分段 ${calibration.playerTier}）` : '';
      say((full ? '已保存完整复盘' : '已保存席位摘要，摘要不含重放所需的私有信息') + tag);
    } catch (error) {
      say(message(error));
    }
  }, [say]);

  const exportMistakes = useCallback(async (options?: {
    includeAbstained?: boolean;
    fallbackJsonl?: string;
    fallbackFilename?: string;
  }) => {
    const view = stateRef.current.view;
    if (!view) {
      return;
    }
    const triggerDownload = (text: string, filename: string) => {
      const blob = new Blob([text], { type: 'application/x-ndjson;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    };
    try {
      const { text, filename } = await api.exportMistakesJsonl(view.match_id, {
        includeAbstained: options?.includeAbstained,
      });
      if (text.trim().length > 0) {
        triggerDownload(text, filename);
        const count = text.trim().split('\n').length;
        say(`已导出整局错题库 JSONL（共 ${count} 条非弃权错题）`);
        return;
      }
      if (options?.fallbackJsonl) {
        triggerDownload(
          options.fallbackJsonl,
          options.fallbackFilename ?? `riftbound-mistake-${view.match_id}-step${view.step}.jsonl`,
        );
        say('整局尚无复盘错题记录，已导出当前帧错题 JSONL');
        return;
      }
      say('当前对局暂无满足 >=8 pp 且非弃权条件的已分析错题');
    } catch (error) {
      if (options?.fallbackJsonl) {
        triggerDownload(
          options.fallbackJsonl,
          options.fallbackFilename ?? `riftbound-mistake-${view.match_id}-step${view.step}.jsonl`,
        );
        say('后端错题接口暂不可用，已导出当前帧离线错题 JSONL');
        return;
      }
      say(message(error));
    }
  }, [say]);

  const toggleDrawer = useCallback(async () => {
    const current = stateRef.current;
    const view = current.view;
    if (!view) {
      return;
    }
    const open = !current.drawerOpen;
    if (!open) clearSelection();
    patch({ drawerOpen: open });
    try {
      await api.setXray(view.match_id, view.revision, { enabled: open, agent_id: current.analysisAgent });
    } catch (error) {
      patch({ drawerOpen: !open });
      say(message(error));
    }
  }, [clearSelection, patch, say]);

  const togglePriority = useCallback(async () => {
    if (stateRef.current.historyView) return;
    const view = stateRef.current.view;
    if (!view) {
      return;
    }
    const auto = view.priority_mode !== 'auto';
    try {
      await api.setPriority(view.match_id, view.revision, { auto_pass: auto });
      setState((prev) =>
        prev.view ? { ...prev, view: { ...prev.view, priority_mode: auto ? 'auto' : 'full' } } : prev,
      );
    } catch (error) {
      say(message(error));
    }
  }, [say]);

  const toggleMotion = useCallback(() => {
    setState((prev) => {
      const motion = prev.motion === 'on' ? 'off' : 'on';
      document.documentElement.dataset.motion = motion;
      return { ...prev, motion };
    });
  }, []);

  // 拖拽：按下记录来源，移动超过阈值进入拖拽，松手时解析落点
  const resolveDrop = useCallback(
    (handle: number, targetHandle: number | null, targetZoneId: number | null) => {
      const ballot = stateRef.current.view?.ballot;
      if (!ballot || ballot.kind !== 'Option') {
        return;
      }
      const byHandle = ballot.candidates.filter((candidate) => {
        const refs = candidateRefs(candidate);
        return refs.subjectHandle === handle && targetHandle != null && refs.targetHandle === targetHandle;
      });
      // 落在单位上但没有以它为目标的候选时，退回按所在区域解析
      const combos = byHandle.length
        ? byHandle
        : ballot.candidates.filter((candidate) => {
            const refs = candidateRefs(candidate);
            return refs.subjectHandle === handle && targetZoneId != null && refs.destinationZoneId === targetZoneId;
          });
      if (combos.length === 1) {
        submitOption(combos[0].idx);
      } else if (combos.length > 1) {
        patch({ chooser: combos });
      }
    },
    [patch, submitOption],
  );

  useEffect(() => {
    const onMove = (event: PointerEvent) => {
      const drag = dragRef.current;
      if (!drag) {
        return;
      }
      if (!drag.active && Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) > 6) {
        drag.active = true;
      }
      if (drag.active) {
        patch({ drag: { handle: drag.handle, x: event.clientX, y: event.clientY } });
      }
    };
    const onUp = (event: PointerEvent) => {
      const drag = dragRef.current;
      dragRef.current = null;
      if (!drag) {
        return;
      }
      if (drag.active) {
        patch({ drag: null });
        const element = document.elementFromPoint(event.clientX, event.clientY);
        const target = element?.closest?.('[data-handle],[data-zone-id]') as HTMLElement | null;
        if (!target || Number(target.dataset.handle) === drag.handle) {
          return;
        }
        const handleAttr = target.dataset.handle;
        const zoneAttr = target.dataset.zoneId;
        resolveDrop(drag.handle, handleAttr != null ? Number(handleAttr) : null, zoneAttr != null ? Number(zoneAttr) : null);
      }
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [patch, resolveDrop]);

  const startDrag = useCallback((handle: number, event: ReactPointerEvent) => {
    const ballot = stateRef.current.view?.ballot;
    if (!ballot || ballot.kind !== 'Option' || event.button !== 0) {
      return;
    }
    dragRef.current = { handle, startX: event.clientX, startY: event.clientY, active: false };
  }, []);

  // 快捷键：空格 = 唯一的让过 / 结束回合，回车 = 确认，Esc = 取消选择
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.matches?.('input,select,textarea,button')) {
        return;
      }
      const current = stateRef.current;
      if (event.code === 'Escape' && current.historyView) {
        event.preventDefault();
        returnLive();
        return;
      }
      const ballot = current.view?.ballot;
      if (!ballot || current.busy || current.historyView) {
        return;
      }
      if (event.code === 'Space' && ballot.kind === 'Option') {
        const quick = quickCandidates(ballot).filter((c) => c.kind === 'Pass' || c.kind === 'EndTurn');
        if (quick.length === 1) {
          event.preventDefault();
          submitOption(quick[0].idx);
        }
      } else if (event.code === 'Enter') {
        if ((ballot.kind === 'Set' || ballot.kind === 'Ordered') && current.setCanStop) {
          event.preventDefault();
          submitSet();
        } else if (ballot.kind === 'Allocate' && allocateValid(ballot.alloc_meta, current.alloc)) {
          event.preventDefault();
          submitAlloc();
        } else if (ballot.kind === 'Amount') {
          event.preventDefault();
          submitAmount();
        }
      } else if (event.code === 'Escape') {
        clearSelection();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [clearSelection, returnLive, submitAlloc, submitAmount, submitOption, submitSet]);

  const ballot = state.historyView ? null : state.view?.ballot ?? null;
  const derived = useMemo(() => {
    const handles = ballot ? playableHandles(ballot) : new Set<number>();
    const targets = ballot ? legalTargets(ballot, state.selectedHandle) : { handles: new Set<number>(), zones: new Set<number>() };
    const pickedOrder = new Map<number, number>();
    if (ballot) {
      state.setPrefix.forEach((idx, position) => {
        const candidate = ballot.candidates.find((item) => item.idx === idx);
        const handle = candidate ? (candidateRefs(candidate).subjectHandle ?? candidateRefs(candidate).targetHandle) : null;
        if (handle != null) {
          pickedOrder.set(handle, position + 1);
        }
      });
    }
    const allocByHandle = new Map<number, { idx: number; amount: number }>();
    if (ballot && ballot.kind === 'Allocate') {
      for (const candidate of ballot.candidates) {
        const handle = candidateRefs(candidate).subjectHandle ?? candidateRefs(candidate).targetHandle;
        if (handle != null) {
          allocByHandle.set(handle, { idx: candidate.idx, amount: state.alloc[candidate.idx] ?? 0 });
        }
      }
    }
    return {
      playableHandles: handles,
      targetHandles: targets.handles,
      targetZoneIds: targets.zones,
      pickedOrder,
      allocByHandle,
      quick: ballot ? quickCandidates(ballot) : [],
    };
  }, [ballot, state.selectedHandle, state.setPrefix, state.alloc]);

  const value: MatchStore = {
    ...state,
    ...derived,
    view: state.historyView ?? state.view,
    isPreview: Boolean(state.historyView),
    liveDone: Boolean(state.view?.done),
    hoverCandidate: state.hoverCandidate ?? state.pinned,
    previewStep, returnLive, previewAction, executeAction, switchSeat,
    boot,
    newMatch,
    loadReplay,
    importReplayFile,
    openVideoDialog: () => patch({ videoDialogOpen: true }),
    closeVideoDialog: () => patch({ videoDialogOpen: false }),
    clickHandle,
    clickZone,
    choose: submitOption,
    closeChooser: () => patch({ chooser: null }),
    clearSelection,
    submitOption,
    submitSet,
    clearSet,
    adjustAlloc,
    submitAlloc,
    setAmount,
    submitAmount,
    undo,
    aiStep,
    setAuto,
    cancelAi,
    analyze,
    undoTo,
    takeover,
    fork,
    exportLog,
    exportMistakes,
    toggleDrawer,
    closeDrawer: () => void toggleDrawer(),
    setAnalysisAgent: (agentId) => {
      const agent = stateRef.current.config?.agents.find((item) => item.id === agentId);
      const { view, drawerOpen } = stateRef.current;
      patch({ analysisAgent: agentId, analysisBudget: quickBudget(agent)?.id ?? '', pinned: null });
      if (view) void api.setXray(view.match_id, view.revision, { enabled: drawerOpen, agent_id: agentId })
        .catch((error) => say(message(error)));
    },
    setAnalysisBudget: (budgetId) => patch({ analysisBudget: budgetId }),
    setCotEnabled: (enabled) => patch({ cotEnabled: enabled }),
    setCotAdapterId: (adapterId) => patch({ cotAdapterId: adapterId }),
    togglePriority,
    toggleMotion,
    hoverChain: (id) => patch({ hoverChainId: id }),
    setHoverCandidate: (candidate) => patch({ hoverCandidate: candidate }),
    showPreview: (card, x, y) => patch({ preview: { card, x, y } }),
    hidePreview: () => patch({ preview: null }),
    openZone: (title, cards) => patch({ zoneModal: { title, cards } }),
    closeZone: () => patch({ zoneModal: null }),
    startDrag,
    say,
  };

  return <MatchContext.Provider value={value}>{children}</MatchContext.Provider>;
}

/** 读取对局状态仓库。 */
export function useMatch(): MatchStore {
  const store = useContext(MatchContext);
  if (!store) {
    throw new Error('useMatch 必须在 MatchProvider 内使用');
  }
  return store;
}
