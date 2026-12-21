import type { MatchView } from '../api/types';
import { budgetName } from '../lib/searchBudget';

export interface TopBarProps {
  view: MatchView | null;
  motion: 'on' | 'off';
  canStart: boolean;
  drawerOpen: boolean;
  onNewMatch: () => void;
  onImportReplay: () => void;
  onExportVideo: () => void;
  onToggleDrawer: () => void;
  onTogglePriority: () => void;
  preview: boolean;
  onWorkshop: () => void;
  onToggleMotion: () => void;
}

/** 顶栏：比分、回合与行动方、对手 AI、常用开关。 */
export function TopBar({
  view,
  motion,
  canStart,
  drawerOpen,
  onNewMatch,
  onImportReplay,
  onExportVideo,
  onToggleDrawer,
  onTogglePriority, preview, onWorkshop,
  onToggleMotion,
}: TopBarProps) {
  const viewer = view?.viewer_seat ?? 0;
  const top = view ? Math.max(...view.scores) : 0;
  const oppSeat = view?.seats[1 - viewer];
  return (
    <header className="topbar">
      <div className="topbar__brand">
        <strong>符文战场</strong>
        <small>对战工作台</small>
      </div>
      {view ? (
        <div className="topbar__hud">
          <span className={`score ${top >= view.goal - 1 ? 'score--matchpoint' : ''}`}>
            <span className="score__self">我方 {view.scores[viewer]}</span>
            <span>:</span>
            <span className="score__opp">
              {view.scores[1 - viewer]} 对手
            </span>
            <small>/ {view.goal}</small>
          </span>
          <span className="hud-pill">
            T{view.turn} · {view.phase_zh}
          </span>
          <span className={`hud-pill ${view.active_seat === viewer && !view.done ? 'hud-pill--active' : ''}`}>
            {view.done ? '已结束' : view.active_seat === viewer ? '我方行动' : '对手行动'}
          </span>
          {oppSeat ? (
            <span className="hud-pill">
              {oppSeat.name}
              {oppSeat.agent?.budget ? ` · ${budgetName(oppSeat.agent.budget, oppSeat.agent.id)}` : ''}
            </span>
          ) : null}
        </div>
      ) : null}
      <div className="topbar__spacer" />
      <div className="topbar__actions">
        <button className="btn btn--sm" onClick={onWorkshop} disabled={!canStart}>组牌工坊</button>
        {view && !preview ? (
          <button
            type="button"
            className="btn btn--sm"
            onClick={onTogglePriority}
            title="仅响应可用时点：没有付得起的牌或异能时自动让过"
          >
            {view.priority_mode === 'auto' ? '时点：仅响应可用' : '时点：全时点'}
          </button>
        ) : null}
        {view ? (
          <button type="button" className="btn btn--sm" onClick={onToggleDrawer}>
            {drawerOpen ? '教练面板：开' : '教练面板：关'}
          </button>
        ) : null}
        <button type="button" className="btn btn--sm" onClick={onToggleMotion}>
          {motion === 'on' ? '动效：开' : '动效：关'}
        </button>
        {view ? (
          <button
            type="button"
            className="btn btn--sm"
            onClick={onExportVideo}
            disabled={view.step === 0}
            title="将当前对局渲染导出为 MP4 回放视频"
          >
            导出视频
          </button>
        ) : null}
        <button type="button" className="btn btn--sm" onClick={onImportReplay} disabled={!canStart} title="导入工作台导出的对局 JSON">
          导入对局
        </button>
        <button type="button" className="btn btn--primary btn--sm" onClick={onNewMatch} disabled={!canStart}>
          新开对局
        </button>
      </div>
    </header>
  );
}
