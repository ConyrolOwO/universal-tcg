import { useState } from 'react';
import type { MouseEvent } from 'react';
import type { WinratePoint, XrayView } from '../api/types';
import { pct, pp, timeline, tone, toViewer, turningPoint } from './xrayMetrics';

const W = 336;
const TOP = 7;
const H = 81;
const PAD = 6;
const y = (value: number) => TOP + (1 - value) * H;

interface ChartProps {
  points: WinratePoint[];
  viewerSeat: number;
  step: number;
  xray: XrayView | null;
  onJump: (step: number) => void;
}

/** 固定观察席位。点击或按回车仅发起局面回看，不提交悔棋。 */
export function WinrateChart({ points, viewerSeat, step, xray, onJump }: ChartProps) {
  const [hoverStep, setHoverStep] = useState<number | null>(null);
  const rows = timeline(points, viewerSeat);
  const first = Math.min(step, rows[0]?.step ?? step);
  const last = Math.max(step, rows.at(-1)?.step ?? step);
  const x = (s: number) => first === last
    ? W / 2 : PAD + (s - first) / (last - first) * (W - 2 * PAD);
  const current = rows.find((row) => row.step === step);
  const hovered = rows.find((row) => row.step === hoverStep);
  const marker = hovered ?? current;
  const v = xray ? toViewer(xray.public_winrate, xray.viewer_seat, viewerSeat) : current?.pub;
  const retained = xray && current?.model_id === xray.model_id && current.q != null && xray.search_winrate == null;
  const q = xray && !retained ? toViewer(xray.search_winrate, xray.viewer_seat, viewerSeat) : current?.q;
  const delta = !xray || current?.model_id === xray.model_id ? current?.delta : null;
  const gap = q != null && v != null ? q - v : null;
  const turns = rows.filter((row, index) => row.turn !== rows[index - 1]?.turn);
  let labelEnd = -Infinity;
  const labels = turns.filter((row) => {
    if (x(row.step) < labelEnd || x(row.step) > W - 18) return false;
    labelEnd = x(row.step) + 32;
    return true;
  });
  const nearest = (event: MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const mouse = (event.clientX - rect.left) / rect.width * W;
    return rows.reduce((a, b) => Math.abs(mouse - x(a.step)) <= Math.abs(mouse - x(b.step)) ? a : b);
  };
  const line = (metric: 'pub' | 'q') => rows.map((row, i) => {
    const old = rows[i - 1];
    const value = row[metric];
    if (value == null) return '';
    const join = old && old[metric] != null && old.model_id === row.model_id
      && (metric !== 'q' || old.budget_id === row.budget_id);
    return `${join ? 'L' : 'M'}${x(row.step)},${y(value)}`;
  }).join(' ');
  const jump = (s: number) => {
    setHoverStep(null);
    onJump(s);
  };
  return (
    <section className="xr-panel xr-trend" aria-label="胜率走势">
      <div className="xr-line">
        <h3>胜率走势</h3>
        <span className="xr-muted">席 {viewerSeat} 视角 · 第 {step} 步</span>
      </div>
      <div className="xr-estimates">
        <div>
          <span className="xr-net">纯网 V_pub</span>
          <strong>{pct(v)}</strong>
        </div>
        <div title="同模型相邻记录的纯网估值变化，pp 表示百分点">
          <span>较上个评估点</span>
          <strong className={tone(delta)}>{pp(delta)}</strong>
        </div>
        <div>
          <span className="xr-visit" title={retained ? '本步同模型上次搜索的结果' : undefined}>
            {retained ? '上次搜索 Q' : '搜索 Q'}
          </span>
          <strong>{pct(q)}</strong>
        </div>
        <div title="在同一局面，搜索推荐的 Q 与纯网估值之差">
          <span>搜索 − 纯网</span>
          <strong className={tone(gap)}>{pp(gap)}</strong>
        </div>
      </div>
      {rows.length > 0 ? (
        <>
          <div className="xr-plot">
            <div aria-hidden="true"><span>100</span><span>50%</span><span>0</span></div>
            <svg
              viewBox={`0 0 ${W} 106`}
              preserveAspectRatio="none"
              role="slider"
              aria-label="按方向键选评估点，回车预览"
              tabIndex={0}
              aria-valuemin={0}
              aria-valuemax={rows.length - 1}
              aria-valuenow={rows.indexOf(marker ?? rows[rows.length - 1])}
              aria-valuetext={`第 ${marker?.step ?? rows.at(-1)?.step} 步`}
              onPointerMove={(event) => setHoverStep(nearest(event).step)}
              onPointerLeave={() => setHoverStep(null)}
              onClick={(event) => jump(nearest(event).step)}
              onBlur={() => setHoverStep(null)}
              onKeyDown={(event) => {
                const i = rows.indexOf(marker ?? rows[rows.length - 1]);
                switch (event.key) {
                  case 'ArrowLeft': setHoverStep(rows[Math.max(0, i - 1)].step); break;
                  case 'ArrowRight': setHoverStep(rows[Math.min(i + 1, rows.length - 1)].step); break;
                  case 'Home': setHoverStep(rows[0].step); break;
                  case 'End': setHoverStep(rows[rows.length - 1].step); break;
                  case 'Enter':
                  case ' ': jump(rows[i].step); break;
                  default: return;
                }
                event.preventDefault();
                event.stopPropagation();
              }}
            >
              {[0, 0.5, 1].map((p) => (
                <line key={p} x1={0} x2={W} y1={y(p)} y2={y(p)}
                  stroke={p === 0.5 ? 'var(--stroke-strong)' : 'var(--stroke-subtle)'}
                  strokeDasharray={p === 0.5 ? '4 3' : undefined} />
              ))}
              {turns.map((row) => (
                <line key={row.step} x1={x(row.step)} x2={x(row.step)} y1={TOP} y2={y(0)}
                  stroke="var(--stroke-default)" strokeDasharray="2 3" />
              ))}
              {labels.map((row) => (
                <text key={row.step} x={x(row.step)} y={102}>T{row.turn}</text>
              ))}
              <line x1={x(step)} x2={x(step)} y1={0} y2={y(0) + 3} stroke="#d2deef" opacity=".68" />
              {hovered && <line x1={x(hovered.step)} x2={x(hovered.step)} y1={0} y2={y(0) + 3}
                stroke="white" strokeDasharray="3 2" />}
              {(['pub', 'q'] as const).map((k) => (
                <g key={k} className={k === 'pub' ? 'xr-net' : 'xr-visit'}>
                  <path d={line(k)} stroke="currentColor" fill="none" strokeWidth="1.8" strokeLinejoin="round" />
                  {rows.map((row) => {
                    const value = row[k];
                    if (value == null) return null;
                    const change = k === 'q' ? row.qDelta : row.delta;
                    return (
                      <g key={row.step} transform={`translate(${x(row.step)},${y(value)})`}>
                        {change != null && turningPoint(change) && <path d="M0 -5 L5 0 L0 5 L-5 0 Z" fill="var(--bg-inset)"
                          stroke={change > 0 ? 'var(--accent-success)' : 'var(--accent-danger)'} strokeWidth="1.5" />}
                        <circle r={marker === row ? 3.5 : rows.length < 65 || k === 'q' ? 2.1 : 1.1}
                          fill="currentColor" stroke={marker === row ? '#fff' : 'none'} />
                      </g>
                    );
                  })}
                </g>
              ))}
            </svg>
          </div>
          <div className="xr-readout">
            {hovered ? (
              <>
                <span>T{hovered.turn} · 第 {hovered.step} 步 · 席 {hovered.seat} 行动</span>
                <span>{hovered.action_text || '尚未行动'}</span>
                <span className="xr-net">纯网 {pct(hovered.pub)}（{pp(hovered.delta)}）</span>
                {hovered.q != null && <span className="xr-visit">搜索 {pct(hovered.q)}（{pp(hovered.qDelta)}）</span>}
              </>
            ) : (
              <span>◇ 同口径变化超过 10 个百分点　·　点击节点回看</span>
            )}
          </div>
        </>
      ) : <p className="xr-empty">首个评估点将在分析完成后显示</p>}
    </section>
  );
}
