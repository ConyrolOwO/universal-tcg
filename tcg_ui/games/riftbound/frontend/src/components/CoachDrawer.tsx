import { useEffect, useState } from 'react';
import type { ThinkingView, XrayView } from '../api/types';
import { budgetName, M1_MODEL_ID, M1_SEARCH_HINT, quickBudget } from '../lib/searchBudget';
import { useMatch } from '../state/match';
import { CoachCandidates } from './CoachCandidates';
import { HandForecast } from './HandForecast';
import { WinrateChart } from './WinrateChart';
import '../styles/xray.css';

function Thinking({ task, cancel }: { task: ThinkingView; cancel: () => void }) {
  const [ms, setMs] = useState(task.elapsed_ms);
  useEffect(() => {
    const start = performance.now() - task.elapsed_ms;
    const timer = window.setInterval(() => setMs(performance.now() - start), 100);
    return () => window.clearInterval(timer);
  }, [task.elapsed_ms, task.agent_id]);
  return (
    <div className="xr-progress">
      <i className="thinking__dot" />
      <span>{task.kind === 'ai' ? '对局 AI 思考中' : '教练分析中'} · {task.agent_name}</span>
      <b>{(ms / 1000).toFixed(1)} s</b>
      <button type="button" className="btn btn--sm" onClick={cancel}>取消</button>
    </div>
  );
}

function SearchSummary({ xray }: { xray: XrayView }) {
  const s = xray.search;
  const budget = xray.effective_budget || xray.budget_id;
  const completed = s?.completed_sims ?? xray.sims;
  const outcome = s?.over_budget ? '超出预算' : s?.timed_out ? '内部截止' : s?.guarded ? '提前收口' : '';
  return (
    <div className="xr-result">
      <div className="xr-line">
        <span className="xr-result-name" title={xray.model_name}>{xray.model_name}</span>
        <strong>{budgetName(budget, xray.model_id)}</strong>
        <span>{xray.elapsed_ms} ms</span>
      </div>
      {s?.plan_reason && <div className="xr-muted">{s.plan_reason}</div>}
      {s?.fallback_reason && s.fallback_reason !== s.plan_reason && <p className="xr-warning">{s.fallback_reason}</p>}
      {s?.target_sims || completed > 0 ? (
        <details className="xr-info">
          <summary>
            <span>{xray.worlds}{s?.target_worlds && s.target_worlds !== xray.worlds ? ` / ${s.target_worlds}` : ''} 世界 · {completed}{s?.target_sims ? ` / ${s.target_sims}` : ''} 次模拟</span>
            {outcome && <span className="xr-warning">{outcome}</span>}
            <span className="xr-info-toggle">详情</span>
          </summary>
          {s && (
            <div className="xr-stats">
              {s.deadline_ms != null && <span>预算 <b>{s.deadline_ms} ms</b></span>}
              {s.visits != null && <span>普通访问 <b>{s.visits}</b></span>}
              {s.probe_visits != null && <span>探路 <b>{s.probe_visits}</b></span>}
              {s.review_visits != null && <span>配对复核 <b>{s.review_visits}</b></span>}
              {s.fast_pass_steps != null && <span>条件让过 <b>{s.fast_pass_steps}</b></span>}
              {s.review_sims != null && <span>阶段复核 <b>{s.review_sims}</b></span>}
              {s.l1 != null && <span>L1 命中 <b>{s.l1 ? `${s.l1_hits ?? 0} / ${s.l1_rows ?? 0}` : '未启用'}</b></span>}
              {s.graph_hits != null && <span>图回放 <b>{s.graph_hits}</b></span>}
              {s.setup_ms != null && <span>准备与排队 <b>{s.setup_ms.toFixed(1)} ms</b></span>}
              {s.writeback_ms != null && <span>结果回写 <b>{s.writeback_ms.toFixed(1)} ms</b></span>}
              {s.root_ms != null && <span>根推理 <b>{s.root_ms.toFixed(1)} ms</b></span>}
              {s.search_ms != null && <span>搜索 <b>{s.search_ms.toFixed(1)} ms</b></span>}
              {s.vote_ms != null && <span>投票 <b>{s.vote_ms.toFixed(1)} ms</b></span>}
            </div>
          )}
          <div className="xr-muted">
            {s?.target_sims ? '模拟数为所有世界合计，提前收口会保留已完成结果。' : '模拟数为所有世界合计。'}
            {s?.setup_ms != null && '准备与排队另计。'}
          </div>
        </details>
      ) : null}
    </div>
  );
}

/** 教练抽屉独立于对手档位，分析和历史预览都不会自动替玩家行动。 */
export function CoachDrawer() {
  const m = useMatch();
  const view = m.view;
  const [wide, setWide] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  if (!view) return null;
  const agents = (m.config?.agents ?? []).filter((agent) => agent.capabilities.includes('winrate'));
  const selected = agents.find((agent) => agent.id === m.analysisAgent);
  const budgets = selected?.budgets ?? [];
  const presets = selected?.id === M1_MODEL_ID
    ? budgets.map((mode) => ({ title: budgetName(mode.id, selected.id), mode }))
    : [
        { title: '自动快评', mode: quickBudget(selected) },
        { title: '竞技深搜', mode: budgets.find((b) => ['mcts_tournament', 'neural-v3-tournament'].includes(b.id)) },
        { title: '组合技深搜', mode: budgets.find((b) => b.id === 'mcts_g0_full') },
      ];
  const more = budgets.filter((b) => !presets.some(({ mode }) => b.id === mode?.id));
  const waiting = view.mode === 'pve' && view.active_seat !== view.viewer_seat;
  const blocked = m.busy || !!view.thinking || m.isPreview || view.done || waiting;
  const xray = view.xray;
  const last = xray != null && xray.step !== view.step;
  const byOther = xray != null && xray.viewer_seat !== view.viewer_seat;
  const key = `${view.match_id}:${view.revision}:${xray?.analysis_id}`;
  return (
    <aside className={`drawer xr${wide ? ' xr-wide' : ''}`} aria-label="AI 教练 X-Ray">
      <header className="xr-head">
        <div className="xr-line">
          <h2>AI 教练 <span>· X-Ray</span></h2>
          {m.isPreview && <b className="xr-visit">历史回看</b>}
          <div className="xr-tools">
            <button type="button" className="btn btn--sm xr-expand" aria-pressed={wide}
              title={wide ? '恢复 400 像素宽度' : '展开到 560 像素'} onClick={() => setWide(!wide)}>
              {wide ? '紧凑' : '展开'}
            </button>
            <button type="button" className="btn btn--sm" onClick={m.closeDrawer}>收起</button>
          </div>
        </div>
        <div className="xr-line">
          <select aria-label="教练模型" value={m.analysisAgent} disabled={m.isPreview}
            onChange={(event) => m.setAnalysisAgent(event.target.value)}>
            {agents.map((agent) => (
              <option key={agent.id} value={agent.id} disabled={!agent.ready}>
                {agent.name}{agent.ready ? '' : '（未就绪）'}
              </option>
            ))}
          </select>
          {more.length > 0 && (
            <button type="button" className="btn btn--sm" aria-expanded={advanced}
              onClick={() => setAdvanced(!advanced)}>高级 {advanced ? '⌃' : '⌄'}</button>
          )}
        </div>
        <div className="xr-modes">
          {presets.map(({ mode, title }) => mode && (
            <button type="button" key={mode.id} aria-pressed={m.analysisBudget === mode.id}
              title={selected?.id === M1_MODEL_ID ? (mode.id === 'step_greedy' ? '自动快评' : M1_SEARCH_HINT) : mode.name}
              disabled={blocked || !selected?.ready} onClick={() => void m.analyze(mode.id)}>
              {title}
            </button>
          ))}
        </div>
        {advanced && more.length > 0 && (
          <div className="xr-advanced">
            {more.map((mode) => (
              <button type="button" key={mode.id} disabled={blocked || !selected?.ready}
                aria-pressed={m.analysisBudget === mode.id} onClick={() => void m.analyze(mode.id)}>
                {mode.name}
              </button>
            ))}
          </div>
        )}
        {view.thinking && !m.isPreview && <Thinking task={view.thinking} cancel={() => void m.cancelAi()} />}
      </header>
      <WinrateChart points={view.winrate} viewerSeat={view.viewer_seat} step={view.step}
        xray={last ? null : xray} onJump={(step) => void m.previewStep(step)} />
      {xray ? (
        <>
          <SearchSummary xray={xray} />
          {(last || byOther) && (
            <div className="xr-note">下方为第 {xray.step} 步、席 {xray.viewer_seat} 的行动与读牌视角</div>
          )}
          <CoachCandidates key={key} xray={xray} />
          <HandForecast key={`${view.match_id}:${xray.viewer_seat}`} xray={xray} catalog={m.catalog} />
        </>
      ) : (
        <div className="xr-panel xr-empty" role="status">
          {m.isPreview ? '此步没有保存候选和手牌估计。' : view.done ? '对局已结束，可点击曲线回看。'
            : waiting ? '轮到你行动时更新本席的行动建议与手牌预测。'
            : view.thinking ? '正在评估当前局面…' : '可点击上方档位分析当前局面。'}
        </div>
      )}
    </aside>
  );
}
