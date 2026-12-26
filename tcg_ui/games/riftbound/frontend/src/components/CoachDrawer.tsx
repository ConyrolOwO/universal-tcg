import { useEffect, useState } from 'react';
import type { CalibrationTier } from '../api/client';
import type { CoTCoachCardView, ThinkingView, XrayView } from '../api/types';
import { budgetName, isM1Agent, M1_SEARCH_HINT, quickBudget } from '../lib/searchBudget';
import { useMatch } from '../state/match';
import { CoachCandidates } from './CoachCandidates';
import { HandForecast } from './HandForecast';
import { WinrateChart } from './WinrateChart';
import '../styles/xray.css';

interface CoachCandidateComparison {
  candidate_index: number;
  label_zh: string;
  is_best: boolean;
  is_played: boolean;
  winrate: number | null;
  q_std: number | null;
  prior: number;
  visit_share: number;
  delta_vs_best_pp: number | null;
}

interface CoachAdvisorView {
  verdict: 'clear_best' | 'slight_edge' | 'uncertain_abstain' | string;
  verdict_zh: string;
  abstained: boolean;
  abstain_reasons: string[];
  uncertainty_note_zh: string;
  summary_zh: string;
  candidates: CoachCandidateComparison[];
  wp_gap_pp: number | null;
  prior_gap_pp: number | null;
  played_delta_wp_pp: number | null;
  mistake_eligible: boolean;
  mistake_category: string | null;
  mistake_category_zh: string;
  severity: string;
}

type XrayWithAdvisor = XrayView & {
  coach_advisor?: CoachAdvisorView | null;
};

function buildSingleFrameMistakeJsonl(xray: XrayWithAdvisor, advisor: CoachAdvisorView): string {
  const best = advisor.candidates.find((row) => row.is_best) ?? advisor.candidates[0];
  const played = advisor.candidates.find((row) => row.is_played);
  const deltaPp = advisor.played_delta_wp_pp ?? 0;
  const record = {
    schema: 'riftbound.mistake_bank.v1',
    game_id: xray.match_id,
    series_id: xray.match_id,
    step: xray.step,
    actor: xray.viewer_seat,
    mistake_category: advisor.mistake_category,
    mistake_category_zh: advisor.mistake_category_zh,
    severity: advisor.severity,
    abstained: advisor.abstained,
    eligible_for_blunder_bank: advisor.mistake_eligible,
    verdict: advisor.verdict,
    abstain_reasons: advisor.abstain_reasons,
    wp_gap: Number((deltaPp / 100).toFixed(6)),
    wp_gap_pp: deltaPp,
    best_winrate: best?.winrate ?? null,
    played_winrate: played?.winrate ?? null,
    public_winrate: xray.public_winrate,
    worlds: xray.worlds,
    sims: xray.sims,
    model_id: xray.model_id,
    effective_budget: xray.effective_budget || xray.budget_id,
    best_action: xray.best_action,
    best_label_zh: best?.label_zh ?? '',
    played_label_zh: played?.label_zh ?? '',
    candidate_comparisons: advisor.candidates,
    summary_zh: advisor.summary_zh,
  };
  return `${JSON.stringify(record)}\n`;
}

function formatCotCopyText(card: CoTCoachCardView): string {
  if (card.full_commentary_zh && card.full_commentary_zh.trim()) {
    return card.full_commentary_zh.trim();
  }
  const parts: string[] = [`【${card.headline_zh}】`];
  if (card.uncertainty_note_zh) parts.push(card.uncertainty_note_zh);
  if (card.opp_read_alerts_zh?.length) parts.push(`对手威胁：${card.opp_read_alerts_zh.join('；')}`);
  if (card.stance_and_reserve_zh) parts.push(card.stance_and_reserve_zh);
  const b = card.conditional_branches_zh;
  if (b) {
    parts.push(`${b.root_zh}；${b.if_opp_pass_zh}；${b.if_opp_disrupts_zh}`);
  }
  if (card.value_summary_zh) parts.push(card.value_summary_zh);
  return parts.join('\n');
}

function divergenceMeta(level?: string, value?: number): { label: string; style: Record<string, string> } {
  const pctText = typeof value === 'number' && Number.isFinite(value) ? ` ${Math.round(value * 100)}%` : '';
  if (level === 'high' || (typeof value === 'number' && value >= 0.45)) {
    return {
      label: `高分叉${pctText}`,
      style: { background: 'rgba(255, 133, 142, 0.16)', color: '#ff858e', border: '1px solid rgba(255, 133, 142, 0.45)' },
    };
  }
  if (level === 'medium' || (typeof value === 'number' && value >= 0.18)) {
    return {
      label: `中分叉${pctText}`,
      style: { background: 'rgba(247, 196, 89, 0.16)', color: '#f7c459', border: '1px solid rgba(247, 196, 89, 0.45)' },
    };
  }
  return {
    label: `低分叉${pctText}`,
    style: { background: 'rgba(148, 163, 184, 0.14)', color: 'var(--text-muted)', border: '1px solid var(--stroke-default)' },
  };
}

function CoTCoachCardPanel({
  card,
  noticeZh,
  onCopied,
}: {
  card: CoTCoachCardView | null | undefined;
  noticeZh?: string | null;
  onCopied?: (msg: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  if (!card || !card.headline_zh) {
    if (!noticeZh) return null;
    return (
      <section className="xr-panel" aria-label="V8.5 思维链教练提示">
        <div className="xr-warning" role="status" style={{ fontSize: '12px' }}>
          {noticeZh}
        </div>
      </section>
    );
  }
  const abstained = Boolean(card.uncertainty_abstained || card.verdict === 'uncertain_abstain');
  const highAlert = !abstained && card.verdict === 'high_alert_branch';
  const badgeStyle = abstained
    ? { background: 'rgba(247, 196, 89, 0.16)', color: '#f7c459', border: '1px solid rgba(247, 196, 89, 0.55)' }
    : highAlert
      ? { background: 'rgba(255, 133, 142, 0.16)', color: '#ff858e', border: '1px solid rgba(255, 133, 142, 0.5)' }
      : { background: 'rgba(129, 176, 255, 0.14)', color: '#81b0ff', border: '1px solid rgba(129, 176, 255, 0.45)' };
  const alerts = card.opp_read_alerts ?? [];
  const branches = card.conditional_branches_zh;
  const reasons = card.gate_reasons_zh ?? [];
  const divInfo = branches ? divergenceMeta(branches.divergence_level, branches.branch_divergence) : null;

  const handleCopy = async () => {
    const text = formatCotCopyText(card);
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      onCopied?.('已复制 V8.5 中文战术解说');
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      onCopied?.('浏览器未授权剪贴板写入');
    }
  };

  return (
    <section
      className="xr-panel"
      aria-label="V8.5 思维链中文战术解说"
      style={highAlert ? { borderColor: 'rgba(255, 133, 142, 0.45)' } : abstained ? { borderColor: 'rgba(247, 196, 89, 0.45)' } : undefined}
    >
      <div className="xr-line" style={{ gap: '6px', flexWrap: 'wrap' }}>
        <strong style={{ fontSize: '12px', color: 'var(--text-primary)' }}>{card.headline_zh}</strong>
        <span
          style={{
            ...badgeStyle,
            borderRadius: '999px',
            padding: '1px 7px',
            fontSize: '11px',
            fontWeight: 600,
          }}
        >
          {abstained ? '主动弃权读牌' : highAlert ? '高危对手威胁' : 'V8.5 条件规划'}
        </span>
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px', fontSize: '11px' }}>
        {card.gate_mode_zh && (
          <span
            style={{
              background: 'rgba(129, 176, 255, 0.12)',
              color: '#81b0ff',
              border: '1px solid rgba(129, 176, 255, 0.35)',
              borderRadius: '999px',
              padding: '1px 7px',
            }}
          >
            窗口 · {card.gate_mode_zh}
          </span>
        )}
        {card.stance_zh && (
          <span
            style={{
              background: 'rgba(74, 222, 128, 0.12)',
              color: '#6ee7b7',
              border: '1px solid rgba(74, 222, 128, 0.35)',
              borderRadius: '999px',
              padding: '1px 7px',
            }}
          >
            姿态 · {card.stance_zh}
          </span>
        )}
        {card.reserve_bucket != null && (
          <span
            style={{
              background: 'rgba(247, 196, 89, 0.14)',
              color: '#f7c459',
              border: '1px solid rgba(247, 196, 89, 0.35)',
              borderRadius: '999px',
              padding: '1px 7px',
            }}
          >
            建议留 {card.reserve_bucket} 费
          </span>
        )}
        {card.adapter_name && (
          <span className="xr-muted" style={{ padding: '1px 4px' }}>
            {card.adapter_name}
          </span>
        )}
      </div>
      {reasons.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px', alignItems: 'center' }}>
          <span className="xr-muted" style={{ fontSize: '11px' }}>深想触发：</span>
          {reasons.map((reason, idx) => (
            <span
              key={`${reason}:${idx}`}
              style={{
                background: 'rgba(148, 163, 184, 0.12)',
                color: 'var(--text-secondary, var(--text-primary))',
                border: '1px solid var(--stroke-default)',
                borderRadius: '4px',
                padding: '1px 6px',
                fontSize: '11px',
              }}
            >
              {reason}
            </span>
          ))}
        </div>
      )}
      {abstained && (
        <div
          className="xr-warning"
          role="status"
          style={{
            background: 'rgba(247, 196, 89, 0.12)',
            border: '1px solid rgba(247, 196, 89, 0.45)',
            borderRadius: '6px',
            padding: '6px 8px',
            fontSize: '12px',
            color: '#f7c459',
          }}
        >
          <strong>主动弃权读牌，不强行编造手牌：</strong>
          {card.uncertainty_note_zh || '暗区信息不足，建议按公开盘面稳健应对。'}
        </div>
      )}
      {!abstained && alerts.length > 0 && (
        <div style={{ display: 'grid', gap: '4px' }}>
          <div className="xr-muted" style={{ fontWeight: 600 }}>对手威胁预警</div>
          {alerts.map((alert, idx) => {
            const pct = Number.isFinite(alert.pct) ? alert.pct : Math.round(alert.prob * 100);
            const barColor = alert.severity === 'high' || pct >= 65 ? '#ff858e' : '#f7c459';
            return (
              <div key={`${alert.name ?? alert.label_zh}:${idx}`} style={{ display: 'grid', gap: '2px' }}>
                <div className="xr-line" style={{ fontSize: '12px' }}>
                  <span>{alert.label_zh}</span>
                  <strong style={{ color: barColor }}>{pct}%</strong>
                </div>
                <div
                  style={{
                    height: '4px',
                    borderRadius: '999px',
                    background: 'rgba(148, 163, 184, 0.18)',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, Math.max(4, pct))}%`,
                      height: '100%',
                      borderRadius: '999px',
                      background: barColor,
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
      {branches && (
        <div style={{ display: 'grid', gap: '4px', fontSize: '12px' }}>
          <div className="xr-line" style={{ gap: '6px' }}>
            <span style={{ color: 'var(--text-primary)', fontWeight: 500 }}>{branches.root_zh}</span>
            {divInfo && (
              <span
                style={{
                  ...divInfo.style,
                  borderRadius: '999px',
                  padding: '0 6px',
                  fontSize: '11px',
                  whiteSpace: 'nowrap',
                }}
              >
                {divInfo.label}
              </span>
            )}
          </div>
          <div
            style={{
              background: 'rgba(74, 222, 128, 0.08)',
              borderLeft: '2px solid #6ee7b7',
              padding: '4px 7px',
              borderRadius: '4px',
            }}
          >
            {branches.if_opp_pass_zh}
          </div>
          <div
            style={{
              background: 'rgba(255, 133, 142, 0.08)',
              borderLeft: '2px solid #ff858e',
              padding: '4px 7px',
              borderRadius: '4px',
            }}
          >
            {branches.if_opp_disrupts_zh}
          </div>
        </div>
      )}
      {card.stance_and_reserve_zh && <div className="xr-muted">{card.stance_and_reserve_zh}</div>}
      <div className="xr-line" style={{ gap: '6px', paddingTop: '2px' }}>
        <span className="xr-muted" style={{ flex: 1 }}>
          {card.value_summary_zh || ''}
        </span>
        <button
          type="button"
          className="btn btn--sm"
          onClick={() => void handleCopy()}
          title="复制本帧 V8.5 中文战术解说到剪贴板"
        >
          {copied ? '已复制 ✓' : '复制中文解说'}
        </button>
      </div>
    </section>
  );
}

function CoachAdvisorPanel({
  xray,
  onExportMistakes,
}: {
  xray: XrayWithAdvisor;
  onExportMistakes: (fallbackJsonl: string, fallbackFilename: string) => void;
}) {
  const advisor = xray.coach_advisor;
  if (!advisor || !advisor.candidates.length) return null;
  const isAbstain = advisor.abstained || advisor.verdict === 'uncertain_abstain';
  const isClear = advisor.verdict === 'clear_best';
  const badgeStyle = isAbstain
    ? { background: 'rgba(247, 196, 89, 0.16)', color: '#f7c459', border: '1px solid rgba(247, 196, 89, 0.55)' }
    : isClear
      ? { background: 'rgba(74, 222, 128, 0.14)', color: '#6ee7b7', border: '1px solid rgba(74, 222, 128, 0.4)' }
      : { background: 'rgba(129, 176, 255, 0.14)', color: '#81b0ff', border: '1px solid rgba(129, 176, 255, 0.4)' };
  return (
    <section
      className="xr-panel"
      aria-label="AI 教练多候选对照与可信度评估"
      style={isAbstain ? { borderColor: 'rgba(247, 196, 89, 0.5)' } : undefined}
    >
      <div className="xr-line">
        <span
          style={{
            ...badgeStyle,
            borderRadius: '999px',
            padding: '2px 8px',
            fontSize: '11px',
            fontWeight: 600,
          }}
        >
          {advisor.verdict_zh}
        </span>
        {advisor.wp_gap_pp != null && (
          <span className="xr-muted">
            前两选胜率差 <strong>{advisor.wp_gap_pp.toFixed(1)} pp</strong>
          </span>
        )}
      </div>
      {isAbstain && (
        <div
          className="xr-warning"
          role="status"
          style={{
            background: 'rgba(247, 196, 89, 0.08)',
            borderRadius: '6px',
            padding: '6px 8px',
            fontSize: '12px',
          }}
        >
          <strong>AI 不强行下结论：</strong>
          {advisor.uncertainty_note_zh || '候选胜率处于误差范围内，无法断言哪一步更优。'}
        </div>
      )}
      <div className="xr-muted" style={{ color: 'var(--text-primary)' }}>
        {advisor.summary_zh}
      </div>
      <div style={{ display: 'grid', gap: '5px' }}>
        {advisor.candidates.map((item) => {
          const score = item.winrate ?? item.prior;
          const isWinrate = item.winrate != null;
          const pctText = isWinrate ? `${(score * 100).toFixed(1)}%` : `先验 ${(score * 100).toFixed(0)}%`;
          return (
            <div key={`${item.candidate_index}:${item.label_zh}`} style={{ display: 'grid', gap: '2px' }}>
              <div className="xr-line" style={{ fontSize: '12px' }}>
                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
                  {item.is_best && <b className="xr-star">★ </b>}
                  {item.label_zh}
                  {item.is_played && (
                    <small style={{ marginLeft: '6px', color: '#ff858e' }}>[实走]</small>
                  )}
                </span>
                <strong style={{ color: isWinrate ? 'var(--xr-gold)' : 'var(--xr-blue)' }}>{pctText}</strong>
                {item.delta_vs_best_pp != null && !item.is_best && (
                  <span className="xr-down" style={{ fontSize: '11px' }}>
                    {item.delta_vs_best_pp > 0 ? `+${item.delta_vs_best_pp.toFixed(1)}` : item.delta_vs_best_pp.toFixed(1)} pp
                  </span>
                )}
              </div>
              <div
                style={{
                  height: '5px',
                  borderRadius: '999px',
                  background: 'rgba(148, 163, 184, 0.18)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    width: `${Math.min(100, Math.max(2, score * 100))}%`,
                    height: '100%',
                    borderRadius: '999px',
                    background: item.is_best
                      ? (isAbstain ? '#f7c459' : '#6ee7b7')
                      : (item.is_played ? '#ff858e' : '#81b0ff'),
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
      {advisor.mistake_eligible && (
        <div className="xr-line" style={{ paddingTop: '4px', borderTop: '1px solid var(--stroke-default)' }}>
          <span className="xr-down" style={{ fontSize: '11px' }}>
            错题命中：{advisor.mistake_category_zh || advisor.mistake_category}
            {advisor.played_delta_wp_pp != null ? `（-${advisor.played_delta_wp_pp.toFixed(1)} pp）` : ''}
          </span>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => onExportMistakes(
              buildSingleFrameMistakeJsonl(xray, advisor),
              `riftbound-mistake-${xray.match_id}-step${xray.step}.jsonl`,
            )}
          >
            导出整局错题 JSONL
          </button>
        </div>
      )}
    </section>
  );
}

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

function SearchSummary({ xray, defaultModel }: { xray: XrayView; defaultModel?: string }) {
  const s = xray.search;
  const budget = xray.effective_budget || xray.budget_id;
  const completed = s?.completed_sims ?? xray.sims;
  const outcome = s?.over_budget ? '超出预算' : s?.timed_out ? '内部截止' : s?.guarded ? '提前收口' : '';
  return (
    <div className="xr-result">
      <div className="xr-line">
        <span className="xr-result-name" title={xray.model_name}>{xray.model_name}</span>
        <strong>{budgetName(budget, xray.model_id, defaultModel)}</strong>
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
  const [playerTier, setPlayerTier] = useState<CalibrationTier | ''>('');
  const [pairId, setPairId] = useState('');
  if (!view) return null;
  const agents = (m.config?.agents ?? []).filter((agent) => agent.capabilities.includes('winrate'));
  const selected = agents.find((agent) => agent.id === m.analysisAgent);
  const budgets = selected?.budgets ?? [];
  const defaultModel = m.config?.default_model;
  const isPrimary = isM1Agent(selected, defaultModel);
  const presets = selected && isPrimary
    ? budgets.map((mode) => ({ title: budgetName(mode.id, selected.id, defaultModel), mode }))
    : [
        { title: '自动快评', mode: quickBudget(selected) },
        { title: '竞技深搜', mode: budgets.find((b) => ['mcts_tournament', 'neural-v3-tournament'].includes(b.id)) },
        { title: '组合技深搜', mode: budgets.find((b) => b.id === 'mcts_g0_full') },
      ];
  const more = budgets.filter((b) => !presets.some(({ mode }) => b.id === mode?.id));
  const waiting = view.mode === 'pve' && !m.isPreview && view.active_seat !== view.viewer_seat;
  const canAnalyzePreview = m.isPreview && (view.mode === 'replay' || m.liveDone) && !view.done && view.active_seat === view.viewer_seat;
  const canAnalyzeReplay = view.mode === 'replay' && !view.done && view.active_seat === view.viewer_seat;
  const blocked = m.busy || !!view.thinking || view.done || waiting
    || (m.isPreview && !canAnalyzePreview)
    || (view.mode === 'replay' && !canAnalyzeReplay);
  const cotAdapters = m.config?.cot_coach?.adapters ?? [];
  const activeCotAdapter = cotAdapters.find((item) => item.id === m.cotAdapterId) ?? cotAdapters[0];
  const cotStatusText = cotAdapters.length === 0
    ? '未检测到旁路权重'
    : m.cotEnabled
      ? `已启用 · ${activeCotAdapter?.name ?? m.cotAdapterId}`
      : '已关闭';
  const cotStatusStyle = cotAdapters.length === 0
    ? { background: 'rgba(148, 163, 184, 0.12)', color: 'var(--text-muted)', border: '1px solid var(--stroke-default)' }
    : m.cotEnabled
      ? { background: 'rgba(74, 222, 128, 0.14)', color: '#6ee7b7', border: '1px solid rgba(74, 222, 128, 0.4)' }
      : { background: 'rgba(247, 196, 89, 0.12)', color: '#f7c459', border: '1px solid rgba(247, 196, 89, 0.35)' };
  const xray = view.xray;
  const last = xray != null && xray.step !== view.step;
  const byOther = xray != null && xray.viewer_seat !== view.viewer_seat;
  const key = `${view.match_id}:${view.revision}:${xray?.analysis_id}`;
  return (
    <aside className={`drawer xr${wide ? ' xr-wide' : ''}`} aria-label="AI 中文教练">
      <header className="xr-head">
        <div className="xr-line">
          <h2>AI 中文教练</h2>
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
          <select aria-label="教练模型" value={m.analysisAgent} disabled={m.isPreview && !canAnalyzePreview}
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
        <div
          style={{
            display: 'grid',
            gap: '5px',
            padding: '6px 8px',
            borderRadius: '6px',
            background: 'rgba(148, 163, 184, 0.08)',
            border: '1px solid var(--stroke-default)',
          }}
        >
          <div className="xr-line" style={{ gap: '6px' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '5px', fontSize: '12px', cursor: cotAdapters.length ? 'pointer' : 'not-allowed' }}>
              <input
                type="checkbox"
                aria-label="启用 V8.5 思维链教练"
                checked={m.cotEnabled && cotAdapters.length > 0}
                disabled={cotAdapters.length === 0}
                onChange={(event) => {
                  const nextEnabled = event.target.checked;
                  const nextId = m.cotAdapterId || cotAdapters[0]?.id || '';
                  m.setCotEnabled(nextEnabled);
                  if (nextId && nextId !== m.cotAdapterId) m.setCotAdapterId(nextId);
                  if (!blocked && selected?.ready) {
                    void m.analyze(undefined, { cotEnabled: nextEnabled, cotAdapterId: nextId });
                  }
                }}
              />
              <span>V8.5 思维链教练</span>
            </label>
            <span
              style={{
                ...cotStatusStyle,
                borderRadius: '999px',
                padding: '1px 7px',
                fontSize: '11px',
                fontWeight: 500,
                maxWidth: '58%',
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
              title={cotStatusText}
            >
              {cotStatusText}
            </span>
          </div>
          {cotAdapters.length > 0 && (
            <select
              aria-label="思维链旁路权重"
              value={m.cotAdapterId || cotAdapters[0].id}
              disabled={!m.cotEnabled}
              onChange={(event) => {
                const nextId = event.target.value;
                m.setCotAdapterId(nextId);
                if (!blocked && selected?.ready && m.cotEnabled) {
                  void m.analyze(undefined, { cotEnabled: true, cotAdapterId: nextId });
                }
              }}
              style={{
                height: '26px',
                fontSize: '12px',
                border: '1px solid var(--stroke-default)',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-inset)',
                color: 'var(--text-primary)',
                padding: '0 6px',
              }}
            >
              {cotAdapters.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}（{item.size_mb.toFixed(1)} MB{item.base_hint ? ` · ${item.base_hint}` : ''}）
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="xr-modes">
          {presets.map(({ mode, title }) => mode && (
            <button type="button" key={mode.id} aria-pressed={m.analysisBudget === mode.id}
              title={isPrimary ? (mode.id === 'step_greedy' ? '自动快评' : M1_SEARCH_HINT) : mode.name}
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
        {view.thinking && <Thinking task={view.thinking} cancel={() => void m.cancelAi()} />}
      </header>
      <WinrateChart points={view.winrate} viewerSeat={view.viewer_seat} step={view.step}
        xray={last ? null : xray} onJump={(step) => void m.previewStep(step)} />
      {xray ? (
        <>
          <SearchSummary xray={xray} defaultModel={defaultModel} />
          <CoachAdvisorPanel
            xray={xray as XrayWithAdvisor}
            onExportMistakes={(fallbackJsonl, fallbackFilename) => void m.exportMistakes({
              fallbackJsonl,
              fallbackFilename,
            })}
          />
          <CoTCoachCardPanel
            card={(xray as XrayWithAdvisor).cot_coach_card}
            noticeZh={(xray as XrayWithAdvisor).cot_coach_notice_zh}
            onCopied={m.say}
          />
          {(last || byOther) && (
            <div className="xr-note">下方为第 {xray.step} 步、席 {xray.viewer_seat} 的行动与读牌视角</div>
          )}
          <CoachCandidates key={key} xray={xray} />
          <HandForecast key={`${view.match_id}:${xray.viewer_seat}`} xray={xray} catalog={m.catalog} />
        </>
      ) : (
        <div className="xr-panel xr-empty" role="status">
          {m.isPreview
            ? (canAnalyzePreview
                ? '此历史步尚无分析记录，可点击上方档位发起只读中文教练复盘。'
                : '此步不是我方决策窗口或尚无已保存的候选估计。')
            : view.done ? '对局已结束，可点击上方胜率曲线任意历史步进行只读复盘分析。'
            : waiting ? '轮到你行动时更新本席的行动建议与手牌预测。'
            : view.thinking ? '正在评估当前局面…' : '可点击上方档位分析当前局面。'}
        </div>
      )}
      <details className="xr-panel xr-info">
        <summary>
          <span>标定导出与整局错题库</span>
          <span className="xr-info-toggle">展开</span>
        </summary>
        <div style={{ display: 'grid', gap: '6px', paddingTop: '4px' }}>
          <div className="xr-line" style={{ gap: '6px' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '4px', flex: 1 }}>
              <span className="xr-muted">玩家分段</span>
              <select
                aria-label="玩家分段"
                value={playerTier}
                onChange={(event) => setPlayerTier(event.target.value as CalibrationTier | '')}
                style={{
                  flex: 1,
                  height: '26px',
                  border: '1px solid var(--stroke-default)',
                  borderRadius: 'var(--radius-sm)',
                  background: 'var(--bg-inset)',
                  color: 'var(--text-primary)',
                  padding: '0 6px',
                }}
              >
                <option value="">不标注</option>
                <option value="casual">休闲玩家</option>
                <option value="skilled">进阶玩家</option>
                <option value="competitive">竞技选手</option>
              </select>
            </label>
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <span className="xr-muted">配对编号</span>
            <input
              type="text"
              aria-label="先/后手配对编号"
              placeholder="可选，如 对局01"
              maxLength={64}
              value={pairId}
              onChange={(event) => setPairId(event.target.value)}
              style={{
                flex: 1,
                height: '26px',
                border: '1px solid var(--stroke-default)',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-inset)',
                color: 'var(--text-primary)',
                padding: '0 6px',
                fontSize: '12px',
              }}
            />
          </label>
          <div className="xr-line">
            <button
              type="button"
              className="btn btn--sm"
              disabled={view.step === 0 || m.busy}
              onClick={() => void m.exportLog({ playerTier, pairId })}
              title="附带真人标定分段元数据导出对局记录"
            >
              导出标定记录
            </button>
            <button
              type="button"
              className="btn btn--sm"
              disabled={view.step === 0 || m.busy}
              onClick={() => void m.exportMistakes()}
              title="从后端拉取本局全部 >=8 pp 且非弃权错题库"
            >
              导出整局错题库
            </button>
          </div>
        </div>
      </details>
    </aside>
  );
}
