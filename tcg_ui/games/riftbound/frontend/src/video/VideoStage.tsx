import { useEffect, useMemo, useRef, useState } from 'react';
import { flushSync } from 'react-dom';

import * as api from '../api/client';
import type { CardCatalog, MatchView, SeatView, WinratePoint } from '../api/types';
import { ArrowLayer, type Arrow } from '../components/ArrowLayer';
import { BaseZone } from '../components/BaseZone';
import { Battlefield } from '../components/Battlefield';
import { ChainStack } from '../components/ChainStack';
import { HandFan } from '../components/HandFan';
import { RuneRow } from '../components/RuneRow';
import { SeatStrip } from '../components/SeatStrip';
import type { TableCommonProps } from '../components/props';
import { pct, pp, timeline, turningPoint } from '../components/xrayMetrics';
import { cardInfo } from '../lib/catalog';
import { budgetName } from '../lib/searchBudget';
import '../styles/video.css';

interface FeedItem {
  step: number;
  turn: number;
  seat: number;
  actor: string;
  text: string;
  score_changed?: boolean;
}

interface StoryboardMeta {
  match_id: string;
  mode: string;
  first_seat: number;
  deck_names: string[];
  seat_names: string[];
  total_steps: number;
  total_turns: number;
  final_scores: number[];
  winner_seat: number | null;
  viewer_seat: number;
  perspective: 'seat';
  preset: string;
  width: number;
  height: number;
  fps: number;
  speed: number;
}

interface VideoFrame {
  index: number;
  total_frames: number;
  kind: 'intro' | 'step' | 'outro';
  duration_ms: number;
  step: number;
  total_steps: number;
  turn: number;
  turn_banner: string;
  score_delta: [number, number];
  actor_seat: number | null;
  actor_name: string;
  action_kind: string;
  action_text: string;
  elapsed_ms: number | null;
  spotlight_card_id: string | null;
  highlight_handles: number[];
  target_handles: number[];
  target_zone_ids: number[];
  arrows: Arrow[];
  view: MatchView;
  feed: FeedItem[];
  winrate: WinratePoint[];
  show_sidebar: boolean;
  perspective: 'seat';
  meta?: StoryboardMeta;
}

interface VideoStageBridge {
  ready: boolean;
  preloadImages: (urls: string[]) => Promise<number>;
  setFrame: (frame: VideoFrame) => Promise<void>;
}

declare global {
  interface Window {
    __VIDEO_STAGE__?: VideoStageBridge;
    __VIDEO_IMG_CACHE__?: HTMLImageElement[];
  }
}

const NOOP = () => {};

function waitFrames(count = 2): Promise<void> {
  return new Promise((resolve) => {
    const tick = (left: number) => {
      if (left <= 0) {
        resolve();
      } else {
        requestAnimationFrame(() => tick(left - 1));
      }
    };
    tick(count);
  });
}

function waitImages(timeoutMs = 2500): Promise<void> {
  const imgs = Array.from(document.querySelectorAll('img'));
  if (!imgs.length) {
    return Promise.resolve();
  }
  return Promise.all(
    imgs.map(
      (img) =>
        new Promise<void>((resolve) => {
          let settled = false;
          const finish = () => {
            if (settled) return;
            settled = true;
            resolve();
          };
          const timer = window.setTimeout(finish, timeoutMs);
          const done = () => {
            window.clearTimeout(timer);
            finish();
          };
          if (img.complete) {
            if (typeof img.decode === 'function') {
              img.decode().then(done, done);
            } else {
              done();
            }
            return;
          }
          img.addEventListener('load', () => {
            if (typeof img.decode === 'function') {
              img.decode().then(done, done);
            } else {
              done();
            }
          }, { once: true });
          img.addEventListener('error', done, { once: true });
        }),
    ),
  ).then(() => undefined);
}

function preloadUrls(urls: string[], concurrency = 8): Promise<number> {
  const cache: HTMLImageElement[] = [];
  window.__VIDEO_IMG_CACHE__ = cache;
  let loaded = 0;
  let cursor = 0;

  const loadOne = (url: string): Promise<void> =>
    new Promise((resolve) => {
      const img = new Image();
      let done = false;
      const finish = (ok: boolean) => {
        if (done) return;
        done = true;
        if (ok) loaded += 1;
        resolve();
      };
      const timer = window.setTimeout(() => finish(false), 4500);
      img.onload = () => {
        window.clearTimeout(timer);
        if (typeof img.decode === 'function') {
          img.decode().then(() => finish(true), () => finish(true));
        } else {
          finish(true);
        }
      };
      img.onerror = () => {
        window.clearTimeout(timer);
        finish(false);
      };
      img.src = url;
      cache.push(img);
    });

  const worker = async () => {
    while (cursor < urls.length) {
      const idx = cursor++;
      await loadOne(urls[idx]);
    }
  };
  const workers = Array.from({ length: Math.min(concurrency, Math.max(1, urls.length)) }, () => worker());
  return Promise.all(workers).then(() => loaded);
}

/** 右侧广播胜率走势：横轴固定为全对局步数，曲线随进度逐步展开。 */
function BroadcastWinrate({
  points,
  viewerSeat,
  step,
  totalSteps,
}: {
  points: WinratePoint[];
  viewerSeat: number;
  step: number;
  totalSteps: number;
}) {
  const rows = useMemo(() => timeline(points, viewerSeat), [points, viewerSeat]);
  const latest = rows.at(-1);
  const W = 330;
  const TOP = 8;
  const H = 92;
  const PAD = 6;
  const span = Math.max(1, totalSteps);
  const x = (s: number) => PAD + (Math.min(span, Math.max(0, s)) / span) * (W - 2 * PAD);
  const y = (v: number) => TOP + (1 - Math.min(1, Math.max(0, v))) * H;

  const buildPath = (metric: 'pub' | 'q') =>
    rows
      .map((row, idx) => {
        const val = row[metric];
        if (val == null) return '';
        const prev = rows[idx - 1];
        const join =
          prev != null &&
          prev[metric] != null &&
          prev.model_id === row.model_id &&
          (metric !== 'q' || prev.budget_id === row.budget_id);
        return `${join ? 'L' : 'M'}${x(row.step).toFixed(1)},${y(val).toFixed(1)}`;
      })
      .filter(Boolean)
      .join(' ');

  const pubPath = buildPath('pub');
  const qPath = buildPath('q');
  const pubRows = rows.filter((r) => r.pub != null);
  const areaPath =
    pubRows.length >= 2
      ? `${pubPath} L${x(pubRows[pubRows.length - 1].step).toFixed(1)},${y(0).toFixed(1)} L${x(pubRows[0].step).toFixed(1)},${y(0).toFixed(1)} Z`
      : '';

  const turns = rows.filter((row, idx) => row.turn !== rows[idx - 1]?.turn && row.turn > 0);
  let lastLabelX = -Infinity;
  const turnLabels = turns.filter((row) => {
    const px = x(row.step);
    if (px < lastLabelX || px > W - 20) return false;
    lastLabelX = px + 34;
    return true;
  });

  const deltaTone =
    latest?.delta == null || Math.abs(latest.delta) < 0.0005
      ? ''
      : latest.delta > 0
        ? ' vs-winrate__stat--up'
        : ' vs-winrate__stat--down';

  return (
    <section className="vs-card">
      <div className="vs-card__head">
        <h3>AI 胜率走势</h3>
        <span className="vs-card__sub">席 {viewerSeat} 视角 · {rows.length} 评估点</span>
      </div>
      <div className="vs-winrate__nums">
        <div className="vs-winrate__stat vs-winrate__stat--pub">
          <span>纯网 V_pub</span>
          <strong>{pct(latest?.pub)}</strong>
        </div>
        <div className="vs-winrate__stat vs-winrate__stat--q">
          <span>搜索 Q</span>
          <strong>{pct(latest?.q)}</strong>
        </div>
        <div className={`vs-winrate__stat${deltaTone}`}>
          <span>较上点 Δ</span>
          <strong>{pp(latest?.delta)}</strong>
        </div>
      </div>
      {rows.length > 0 ? (
        <>
          <div className="vs-winrate__chart">
            <div className="vs-winrate__axis" aria-hidden="true">
              <span>100</span>
              <span>50%</span>
              <span>0</span>
            </div>
            <svg className="vs-winrate__svg" viewBox={`0 0 ${W} 118`} preserveAspectRatio="none">
              <defs>
                <linearGradient id="vs-pub-fill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#4c8dff" stopOpacity="0.28" />
                  <stop offset="100%" stopColor="#4c8dff" stopOpacity="0.02" />
                </linearGradient>
              </defs>
              {[0, 0.5, 1].map((p) => (
                <line
                  key={p}
                  x1={0}
                  x2={W}
                  y1={y(p)}
                  y2={y(p)}
                  stroke={p === 0.5 ? '#44536d' : '#212a39'}
                  strokeDasharray={p === 0.5 ? '4 3' : undefined}
                />
              ))}
              {turns.map((row) => (
                <line
                  key={row.step}
                  x1={x(row.step)}
                  x2={x(row.step)}
                  y1={TOP}
                  y2={y(0)}
                  stroke="#263144"
                  strokeDasharray="2 3"
                />
              ))}
              {turnLabels.map((row) => (
                <text key={row.step} x={x(row.step)} y={114} fill="#8b97ad" fontSize="10">
                  T{row.turn}
                </text>
              ))}
              {areaPath ? <path d={areaPath} fill="url(#vs-pub-fill)" /> : null}
              <line x1={x(step)} x2={x(step)} y1={2} y2={y(0) + 2} stroke="#d7e4f8" strokeWidth="1.2" opacity="0.65" />
              {pubPath ? (
                <path d={pubPath} fill="none" stroke="#81b0ff" strokeWidth="2.1" strokeLinejoin="round" />
              ) : null}
              {qPath ? (
                <path d={qPath} fill="none" stroke="#f7c459" strokeWidth="2.1" strokeLinejoin="round" />
              ) : null}
              {rows.map((row) => {
                if (row.pub == null || !turningPoint(row.delta)) return null;
                return (
                  <path
                    key={`tp-${row.step}`}
                    transform={`translate(${x(row.step)},${y(row.pub)})`}
                    d="M0 -4.5 L4.5 0 L0 4.5 L-4.5 0 Z"
                    fill="#090c12"
                    stroke={row.delta! > 0 ? '#3ecf8e' : '#ff5c6c'}
                    strokeWidth="1.5"
                  />
                );
              })}
              {latest && latest.pub != null ? (
                <circle
                  cx={x(latest.step)}
                  cy={y(latest.pub)}
                  r="4"
                  fill="#81b0ff"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                />
              ) : null}
              {latest && latest.q != null ? (
                <circle
                  cx={x(latest.step)}
                  cy={y(latest.q)}
                  r="4"
                  fill="#f7c459"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                />
              ) : null}
            </svg>
          </div>
          <div className="vs-winrate__legend">
            <span><i style={{ background: '#81b0ff' }} />纯网 V_pub</span>
            <span><i style={{ background: '#f7c459' }} />搜索 Q</span>
            <span>◇ &gt;10pp 转折</span>
          </div>
        </>
      ) : (
        <div className="vs-winrate__empty">本对局未记录胜率评估点</div>
      )}
    </section>
  );
}

/** 焦点卡牌预览卡片。 */
function SpotlightCard({ cardId, catalog }: { cardId: string | null; catalog: CardCatalog }) {
  if (!cardId) return null;
  const info = cardInfo(catalog, cardId);
  const src = info.imageUrl || info.fallbackUrl;
  return (
    <section className="vs-card vs-spotlight">
      <div className="vs-card__head">
        <h3>焦点卡牌</h3>
        <span className="vs-card__sub">{cardId}</span>
      </div>
      <div className="vs-spotlight__body">
        {src ? (
          <img className="vs-spotlight__art" src={src} alt={info.name} />
        ) : (
          <div className="vs-spotlight__art card__fallback">{info.name}</div>
        )}
        <div className="vs-spotlight__info">
          <div className="vs-spotlight__name">{info.name}</div>
          {info.enName ? <div className="vs-spotlight__en">{info.enName}</div> : null}
          <div className="vs-spotlight__text">{info.text}</div>
        </div>
      </div>
    </section>
  );
}

/** 片头 / 片尾广播信息卡片。 */
function BroadcastSlate({
  frame,
  catalog,
}: {
  frame: VideoFrame;
  catalog: CardCatalog;
}) {
  const view = frame.view;
  const viewer = view.viewer_seat;
  const self = view.seats[viewer];
  const opp = view.seats[1 - viewer];
  const meta = frame.meta;
  const selfArt = cardInfo(catalog, self.legend?.[0]?.card_id ?? self.champion?.[0]?.card_id).imageUrl;
  const oppArt = cardInfo(catalog, opp.legend?.[0]?.card_id ?? opp.champion?.[0]?.card_id).imageUrl;
  const sameDeck = self.deck?.id && self.deck.id === opp.deck?.id;
  const shortDeck = (name?: string) => (name || '').split('·').at(-1)?.trim() || name || '';
  const matchTitle = sameDeck
    ? `${shortDeck(self.deck?.name)} 镜像战`
    : `${shortDeck(self.deck?.name)} vs ${shortDeck(opp.deck?.name)}`;

  if (frame.kind === 'intro') {
    return (
      <div className="vstage__slate">
        <div className="vs-slate-card">
          <span className="vs-slate__eyebrow">符文战场 · 对局回放</span>
          <h1 className="vs-slate__title">{matchTitle}</h1>
          <div className="vs-slate__versus">
            <div className="vs-slate__player vs-slate__player--self">
              {selfArt ? <img className="vs-slate__art" src={selfArt} alt={self.name} /> : null}
              <div>
                <div className="vs-slate__pname">{self.name}</div>
                <div className="vs-slate__pdeck">{self.deck?.name}</div>
                <div className="vs-slate__pmeta">
                  <span className="chip">席 {self.seat}</span>
                  {meta?.first_seat === self.seat ? <span className="chip chip--energy">先手</span> : null}
                  {self.agent?.budget ? (
                    <span className="chip chip--power">{budgetName(self.agent.budget, self.agent.id)}</span>
                  ) : null}
                </div>
              </div>
            </div>
            <div className="vs-slate__vs">VS</div>
            <div className="vs-slate__player vs-slate__player--opp">
              {oppArt ? <img className="vs-slate__art" src={oppArt} alt={opp.name} /> : null}
              <div>
                <div className="vs-slate__pname">{opp.name}</div>
                <div className="vs-slate__pdeck">{opp.deck?.name}</div>
                <div className="vs-slate__pmeta">
                  <span className="chip">席 {opp.seat}</span>
                  {meta?.first_seat === opp.seat ? <span className="chip chip--energy">先手</span> : null}
                  {opp.agent?.budget ? (
                    <span className="chip chip--power">{budgetName(opp.agent.budget, opp.agent.id)}</span>
                  ) : null}
                </div>
              </div>
            </div>
          </div>
          <div className="vs-slate__meta">
            <span>共 {meta?.total_turns ?? view.turn} 回合</span>
            <span>·</span>
            <span>{frame.total_steps} 决策步</span>
            <span>·</span>
            <span>·</span>
            <span>{`席 ${viewer} 玩家视角`}</span>
          </div>
        </div>
      </div>
    );
  }

  const winner = view.winner_seat;
  const winnerLabel =
    winner == null
      ? '对局回放结束'
      : winner === viewer
        ? `${self.name} 获胜`
        : `${opp.name} 获胜`;

  const outRows = timeline(frame.winrate, viewer);
  const outW = 500;
  const outH = 74;
  const outSpan = Math.max(1, frame.total_steps);
  const ox = (s: number) => 6 + (Math.min(outSpan, Math.max(0, s)) / outSpan) * (outW - 12);
  const oy = (v: number) => 6 + (1 - Math.min(1, Math.max(0, v))) * (outH - 12);
  const outLine = (metric: 'pub' | 'q') =>
    outRows
      .map((row, idx) => {
        const val = row[metric];
        if (val == null) return '';
        const prev = outRows[idx - 1];
        const join =
          prev != null &&
          prev[metric] != null &&
          prev.model_id === row.model_id &&
          (metric !== 'q' || prev.budget_id === row.budget_id);
        return `${join ? 'L' : 'M'}${ox(row.step).toFixed(1)},${oy(val).toFixed(1)}`;
      })
      .filter(Boolean)
      .join(' ');
  const outPub = outLine('pub');
  const outQ = outLine('q');

  return (
    <div className="vstage__slate">
      <div className="vs-slate-card">
        <span className="vs-slate__eyebrow">对局结算 · MATCH RESULT</span>
        <h1 className="vs-slate__title">{winnerLabel}</h1>
        <div className="vs-slate__final-score">
          <span className="vs-slate__final-self">{view.scores[viewer] ?? 0}</span>
          <span className="vs-slate__final-sep">:</span>
          <span className="vs-slate__final-opp">{view.scores[1 - viewer] ?? 0}</span>
        </div>
        {outRows.length > 0 ? (
          <div className="vs-slate__chart">
            <div className="vs-slate__chart-label">
              <span>全对局胜率走势（{self.name}视角）</span>
              <span>{outRows.length} 个评估点 · 蓝线纯网 / 金线搜索</span>
            </div>
            <svg viewBox={`0 0 ${outW} ${outH}`} style={{ width: '100%', height: 74, display: 'block' }}>
              <line x1={0} x2={outW} y1={oy(0.5)} y2={oy(0.5)} stroke="#44536d" strokeDasharray="4 3" />
              {outPub ? <path d={outPub} fill="none" stroke="#81b0ff" strokeWidth="2.2" strokeLinejoin="round" /> : null}
              {outQ ? <path d={outQ} fill="none" stroke="#f7c459" strokeWidth="2.2" strokeLinejoin="round" /> : null}
            </svg>
          </div>
        ) : null}
        <div className="vs-slate__meta">
          <span>{self.name} ({shortDeck(self.deck?.name)})</span>
          <span>VS</span>
          <span>{opp.name} ({shortDeck(opp.deck?.name)})</span>
          <span>·</span>
          <span>共 {view.turn} 回合 / {frame.total_steps} 步</span>
        </div>
      </div>
    </div>
  );
}

/** 专供无头浏览器导出视频的广播舞台组件（挂载在 `?video_stage=1`）。 */
export function VideoStage() {
  const [catalog, setCatalog] = useState<CardCatalog | null>(null);
  const [frame, setFrame] = useState<VideoFrame | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.dataset.motion = 'off';
    let cancelled = false;
    void api.getCatalog().then((cat) => {
      if (cancelled) return;
      setCatalog(cat);
      window.__VIDEO_STAGE__ = {
        ready: true,
        preloadImages: (urls: string[]) => preloadUrls(urls),
        setFrame: async (next: VideoFrame) => {
          flushSync(() => setFrame(next));
          await waitFrames(2);
          await waitImages(2500);
          await waitFrames(1);
        },
      };
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const common = useMemo<TableCommonProps>(() => {
    const emptyMap = new Map<number, number>();
    const emptyAlloc = new Map<number, { idx: number; amount: number }>();
    return {
      catalog: catalog ?? {},
      viewerSeat: frame?.view.viewer_seat ?? 0,
      playableHandles: new Set<number>(frame?.highlight_handles ?? []),
      selectedHandle: null,
      targetHandles: new Set<number>(frame?.target_handles ?? []),
      targetZoneIds: new Set<number>(frame?.target_zone_ids ?? []),
      pickedOrder: emptyMap,
      allocByHandle: emptyAlloc,
      dimOthers: false,
      onEntityClick: NOOP,
      onEntityPointerDown: NOOP,
      onZoneClick: NOOP,
      onAllocDelta: NOOP,
      onPreview: NOOP,
      onPreviewEnd: NOOP,
      onOpenZone: NOOP,
    };
  }, [catalog, frame]);

  if (!catalog || !frame) {
    return <div className="vstage vstage--loading">正在准备回放舞台…</div>;
  }

  const view = frame.view;
  const viewer = view.viewer_seat;
  const self = view.seats[viewer] as SeatView & { base_zone_id?: number };
  const opp = view.seats[1 - viewer] as SeatView & { base_zone_id?: number };
  const topScore = Math.max(...view.scores, 0);
  const selfDelta = frame.score_delta[viewer] ?? 0;
  const oppDelta = frame.score_delta[1 - viewer] ?? 0;
  const progressPct = frame.total_steps > 0 ? Math.min(100, (frame.step / frame.total_steps) * 100) : 0;

  const sameDeck = self.deck?.id && self.deck.id === opp.deck?.id;
  const shortDeck = (name?: string) => (name || '').split('·').at(-1)?.trim() || name || '';
  const matchTitle = sameDeck
    ? `${shortDeck(self.deck?.name)} 镜像战`
    : `${shortDeck(self.deck?.name)} vs ${shortDeck(opp.deck?.name)}`;

  const showdownZoneZh = view.showdown
    ? view.battlefields.find((bf) => bf.zone_id === view.showdown?.zone_id)?.card.name || view.showdown.zone || ''
    : '';
  const banner = view.done
    ? {
        cls: 'ended',
        text: `对局结束 · ${
          view.winner_seat == null ? '和局' : view.winner_seat === viewer ? `${self.name}获胜` : `${opp.name}获胜`
        }（${view.scores[viewer]} : ${view.scores[1 - viewer]}）`,
      }
    : view.chain.length
      ? { cls: 'chain', text: `连锁响应 · ${view.chain.length} 项，链顶先结算` }
      : view.showdown
        ? { cls: 'showdown', text: `交锋中 · ${showdownZoneZh}` }
        : topScore >= view.goal - 1
          ? { cls: 'matchpoint', text: `赛点警告 · ${topScore} / ${view.goal}` }
          : null;

  const actorTone =
    frame.actor_seat == null ? 'neutral' : frame.actor_seat === viewer ? 'self' : 'opp';

  const chainCommon: TableCommonProps = {
    ...common,
    playableHandles: new Set<number>(),
    targetHandles: new Set<number>(),
  };

  const stripProps = {
    common,
    disclosures: undefined,
    onDeck: NOOP,
    onSnapshot: NOOP,
  };

  return (
    <div className={`vstage vstage--${frame.perspective}`}>
      <header className="vstage__topbar">
        <div className="vstage__brand">
          <strong>符文战场</strong>
          <span className={`vstage__tag ${''}`}>
            {`席 ${viewer} 视角`}
          </span>
          <span className="vstage__match-title">{matchTitle}</span>
        </div>

        <div className={`vstage__scoreboard ${topScore >= view.goal - 1 ? 'vstage__scoreboard--matchpoint' : ''}`}>
          <span className="vstage__side vstage__side--self">
            <i className="vstage__dot vstage__dot--self" />
            {self.name}
          </span>
          <span className={`vstage__score-num ${selfDelta > 0 ? 'vstage__score-num--pulse' : ''}`}>
            {view.scores[viewer] ?? 0}
          </span>
          {selfDelta > 0 ? <span className="vstage__delta">+{selfDelta}</span> : null}
          <span className="vstage__score-sep">:</span>
          {oppDelta > 0 ? <span className="vstage__delta">+{oppDelta}</span> : null}
          <span className={`vstage__score-num ${oppDelta > 0 ? 'vstage__score-num--pulse' : ''}`}>
            {view.scores[1 - viewer] ?? 0}
          </span>
          <span className="vstage__side vstage__side--opp">
            {opp.name}
            <i className="vstage__dot vstage__dot--opp" />
          </span>
          <span className="vstage__score-goal">/ {view.goal}</span>
        </div>

        <div className="vstage__hud-right">
          <span className="hud-pill">T{view.turn} · {view.phase_zh}</span>
          <span className={`hud-pill ${!view.done && view.active_seat === viewer ? 'hud-pill--active' : ''}`}>
            {view.done ? '已结束' : view.active_seat === viewer ? `${self.name}行动` : `${opp.name}行动`}
          </span>
          <span className="hud-pill">第 {frame.step} / {frame.total_steps} 步</span>
        </div>

        <div className="vstage__progress">
          <div className="vstage__progress-fill" style={{ width: `${progressPct}%` }} />
        </div>
      </header>

      <div className={`vstage__body ${frame.show_sidebar ? '' : 'vstage__body--full'}`}>
        <main className="vstage__main">
          <div className="table" ref={rootRef}>
            <div className="table__area table__area--opp-strip">
              <SeatStrip seat={opp} side="opp" {...stripProps} />
            </div>
            <div className="table__area table__area--opp-runes">
              <RuneRow runes={opp.runes} label="对手符文" common={common} />
            </div>
            <div className="table__area table__area--opp-base">
              <BaseZone zoneId={opp.base_zone_id ?? 19} label="对手基地" cards={opp.base} common={common} />
              {banner ? <div className={`table__banner table__banner--${banner.cls}`}>{banner.text}</div> : null}
            </div>
            <div className="table__battlefields">
              {view.battlefields.map((bf) => (
                <Battlefield
                  key={bf.zone_id}
                  bf={bf}
                  showdownZoneId={view.showdown?.zone_id ?? null}
                  common={common}
                />
              ))}
            </div>
            <div className="table__area table__area--my-base">
              <BaseZone zoneId={self.base_zone_id ?? 7} label="我方基地" cards={self.base} common={common} />
            </div>
            <div className="table__area table__area--my-runes">
              <RuneRow runes={self.runes} label="我方符文" common={common} />
            </div>
            <div className="table__area table__area--my-strip">
              <SeatStrip seat={self} side="self" {...stripProps} />
            </div>
            <div className="table__area table__area--hand">
              <HandFan cards={self.hand.cards ?? self.hand.revealed_cards ?? []} common={common} hint="手牌为空" />
            </div>

            <div className="vstage__ticker">
              <span className={`vstage__actor-badge vstage__actor-badge--${actorTone}`}>
                {frame.actor_seat != null ? `席 ${frame.actor_seat} · ${frame.actor_name}` : '对局回放'}
              </span>
              <span className="vstage__ticker-text">{frame.action_text}</span>
              <div className="vstage__ticker-meta">
                {selfDelta > 0 || oppDelta > 0 ? (
                  <span className="vstage__delta">得分！</span>
                ) : null}
                {frame.elapsed_ms != null && frame.elapsed_ms > 0 ? (
                  <span className="chip chip--muted">
                    AI 思考 {(frame.elapsed_ms / 1000).toFixed(1)}s
                  </span>
                ) : null}
                {opp.agent?.budget && frame.actor_seat === opp.seat ? (
                  <span className="chip chip--power">{budgetName(opp.agent.budget, opp.agent.id)}</span>
                ) : null}
              </div>
            </div>

            <ChainStack items={view.chain} common={chainCommon} hoverId={null} onHover={NOOP} />
            <ArrowLayer rootRef={rootRef} arrows={frame.arrows} />
            {frame.turn_banner ? <div className="vstage__turn-banner">{frame.turn_banner}</div> : null}
          </div>
        </main>

        {frame.show_sidebar ? (
          <aside className="vstage__sidebar">
            <BroadcastWinrate
              points={frame.winrate}
              viewerSeat={viewer}
              step={frame.step}
              totalSteps={frame.total_steps}
            />
            <SpotlightCard cardId={frame.spotlight_card_id} catalog={catalog} />
            <section className="vs-card vs-feed">
              <div className="vs-card__head">
                <h3>实时战报</h3>
                <span className="vs-card__sub">最近 {frame.feed.length} 步</span>
              </div>
              <div className="vs-feed__list">
                {[...frame.feed].reverse().map((item, idx) => (
                  <div
                    key={`${item.step}-${idx}`}
                    className={
                      'vs-feed__item ' +
                      (item.seat === viewer ? 'vs-feed__item--self' : 'vs-feed__item--opp') +
                      (idx === 0 ? ' vs-feed__item--latest' : '') +
                      (item.score_changed ? ' vs-feed__item--score' : '')
                    }
                  >
                    <span className="vs-feed__turn">T{item.turn}</span>
                    <span className="vs-feed__text">{item.text}</span>
                  </div>
                ))}
              </div>
            </section>
          </aside>
        ) : null}
      </div>

      {frame.kind === 'intro' || frame.kind === 'outro' ? (
        <BroadcastSlate frame={frame} catalog={catalog} />
      ) : null}
    </div>
  );
}
