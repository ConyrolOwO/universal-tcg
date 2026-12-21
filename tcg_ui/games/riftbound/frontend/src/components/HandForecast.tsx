import { useState } from 'react';
import type { CardCatalog, XrayBelief, XrayView } from '../api/types';
import { cardInfo } from '../lib/catalog';
import { pct, pp, tone } from './xrayMetrics';

type Filter = '全部' | '响应' | '费够';
const FILTERS: Filter[] = ['全部', '响应', '费够'];
const COST_HINT = '按公开资源与牌面费用估算，未计动态折扣、替代费用、目标和响应时机，不保证当前可出。';

function ProbabilityHistory({ values }: { values: number[] }) {
  if (values.length < 2) return <span className="xr-muted">暂无连续概率记录</span>;
  const delta = values[values.length - 1] - values[0];
  const x = (i: number) => 3 + i * 150 / (values.length - 1);
  const y = (v: number) => 33 - v * 30;
  const summary = values.map(pct).join(' → ');
  return (
    <div className="xr-history" title={summary}>
      <div className="xr-line">
        <span>最近 {values.length} 个评估点</span>
        <span className={tone(delta)}>{pp(delta)}</span>
      </div>
      <svg viewBox="0 0 156 36" preserveAspectRatio="none" aria-label={summary} role="img">
        <line x1="0" x2="156" y1="18" y2="18" stroke="var(--stroke-strong)" strokeDasharray="3 3" />
        <polyline points={values.map((v, i) => `${x(i)},${y(v)}`).join(' ')}
          fill="none" stroke="currentColor" strokeWidth="1.6" />
        {values.map((v, i) => (
          <circle key={i} cx={x(i)} cy={y(v)} r="2" fill="currentColor">
            <title>{pct(v)}</title>
          </circle>
        ))}
      </svg>
    </div>
  );
}

function ForecastRow({ item, catalog, expanded, onToggle }: {
  item: XrayBelief;
  catalog: CardCatalog;
  expanded: boolean;
  onToggle: () => void;
}) {
  const [broken, setBroken] = useState(0);
  const info = cardInfo(catalog, item.card_id, item.name);
  const image = [info.imageUrl, info.fallbackUrl].filter(Boolean)[broken];
  const model = item.source !== 'baseline';
  const diff = model && item.hypergeom != null ? item.prob - item.hypergeom : null;
  const art = image
    ? <img loading="lazy" src={image} alt="" onError={() => setBroken(broken + 1)} />
    : <span className="xr-muted">{info.name.slice(0, 1)}</span>;
  return (
    <div className={`xr-card${expanded ? ' is-picked' : ''}`}>
      <button className="xr-card-line" type="button" onClick={onToggle} aria-expanded={expanded}>
        <span className="xr-thumb">{art}</span>
        <span className="xr-card-body">
          <span className="xr-line">
            <strong>{info.name}</strong>
            {item.response && <small className="xr-response" title="牌面含反应时机，包括反应能力">响应</small>}
            {item.affordable && <small className="xr-afford" title={COST_HINT}>费够</small>}
          </span>
          <span className="xr-prob" title={item.hypergeom == null ? undefined : `超几何基线 ${pct(item.hypergeom)}`}>
            <i style={{ width: `${100 * item.prob}%` }} />
            {item.hypergeom != null && model && <b style={{ left: `${100 * item.hypergeom}%` }} />}
          </span>
          <span className="xr-muted">
            {[item.cost, item.remaining == null ? '' : `池中余 ${item.remaining}`,
              diff == null ? '' : `基线 ${pct(item.hypergeom)}`].filter(Boolean).join(' · ')}
          </span>
        </span>
        <span className="xr-prob-num">
          <strong>{pct(item.prob)}</strong>
          {diff != null && <span className={tone(diff)}>{pp(diff)}</span>}
        </span>
      </button>
      {expanded && (
        <div className="xr-card-detail">
          {image && <div>{art}</div>}
          <div>
            <strong>{info.name}</strong>
            <p>{info.text}</p>
            <p className="xr-muted">{item.affordable == null ? '费用暂不可估' :
              item.affordable ? '基础费用预计足够' : '基础费用预计不足'}，实际出牌还需满足时机与目标。</p>
            <ProbabilityHistory values={item.history ?? []} />
          </div>
        </div>
      )}
    </div>
  );
}

/** 只使用估计器给出的公开牌池及目录卡面，不访问对手实体或暗手索引。 */
export function HandForecast({ xray, catalog }: { xray: XrayView; catalog: CardCatalog }) {
  const [filter, setFilter] = useState<Filter>('全部');
  const [descending, setDescending] = useState(true);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const meta = xray.belief_meta;
  const rows = xray.belief.filter((row) =>
    filter === '全部' || (filter === '费够' ? row.affordable : row.response)
  ).sort((a, b) => descending ? b.prob - a.prob : a.prob - b.prob);
  const state = meta?.state ?? (rows.length ? 'ready' : 'unavailable');
  const origin = {
    pending: '模型计算中 · 先看基线',
    baseline: '超几何基线',
    ready: meta?.draws ? `模型估计 · ${meta.draws} 次采样` : '模型估计',
    empty: '无暗手',
    unavailable: '暂不可用',
  }[state];
  return (
    <section className="xr-panel xr-forecast">
      <div className="xr-line">
        <h3>对手手牌估计</h3>
        <span className="xr-muted">{origin}</span>
      </div>
      {meta?.reason && <p className="xr-empty">{meta.reason}</p>}
      {xray.belief.length ? (
        <>
          <div className="xr-note" title="每种牌单独估计至少持有一张的概率，各项之和不要求为 100%。">
            {meta?.hand_size != null && <span>暗手 {meta.hand_size} 张 · </span>}
            至少持有 1 张的概率
            {state === 'ready' && xray.belief.some((row) => row.hypergeom != null) && ' · 白线为基线'}
          </div>
          <div className="xr-filters" role="group" aria-label="手牌筛选">
            {FILTERS.map((name) => (
              <button type="button" key={name} aria-pressed={filter === name}
                title={name === '费够' ? COST_HINT : name === '响应' ? '牌面含反应时机' : undefined}
                onClick={() => { setFilter(name); setAll(false); setExpanded(null); }}>
                {name}
              </button>
            ))}
            <button type="button" className="xr-sort" aria-label={descending ? '概率降序，点击改为升序' : '概率升序，点击改为降序'}
              onClick={() => { setDescending(!descending); setExpanded(null); }}>
              概率 {descending ? '↓' : '↑'}
            </button>
          </div>
          {(all ? rows : rows.slice(0, 3)).map((item) => (
            <ForecastRow key={item.card_id} item={item} catalog={catalog} expanded={expanded === item.card_id}
              onToggle={() => setExpanded(expanded === item.card_id ? null : item.card_id)} />
          ))}
          {rows.length === 0 && <p className="xr-empty">当前筛选下没有候选牌</p>}
          {rows.length > 3 && (
            <button type="button" className="xr-more" aria-expanded={all} onClick={() => setAll(!all)}>
              {all ? '收起牌表' : `查看全部 ${rows.length} 种牌　⌄`}
            </button>
          )}
        </>
      ) : !meta?.reason && <p className="xr-empty">当前没有可用的公开牌池估计</p>}
    </section>
  );
}
