import { useState } from 'react';
import type { BallotCandidate, XrayCandidate, XrayView } from '../api/types';
import { cardInfo } from '../lib/catalog';
import { useMatch } from '../state/match';
import { pct, pp, tone } from './xrayMetrics';

function Heatmap({ winner, other }: { winner: XrayCandidate; other: XrayCandidate }) {
  const cells = (winner.review_world_q ?? []).map((first, i) => {
    const second = other.review_world_q?.[i];
    return first == null || second == null ? null : first - second;
  });
  const paired = cells.filter((v): v is number => v != null);
  const pairedMean = paired.length ? paired.reduce((a, b) => a + b, 0) / paired.length : null;
  const ahead = paired.filter((v) => v > 0).length;
  const tied = paired.filter((v) => v === 0).length;
  const [hover, setHover] = useState<number | null>(null);
  if (!cells.length) return null;
  return (
    <div className="xr-pairs">
      <div className="xr-line">
        <strong>同世界复核 · {paired.length}/{cells.length}</strong>
        <span>推荐占优 {ahead}　相同 {tied}　落后 {paired.length - ahead - tied}</span>
      </div>
      <div className="xr-muted">配对平均差 <strong className={tone(pairedMean)}>{pp(pairedMean)}</strong> · 推荐 − {other.label_zh}</div>
      <div className="xr-heat" style={{ gridTemplateColumns: `repeat(${Math.min(16, cells.length)}, 1fr)` }}
        onPointerLeave={() => setHover(null)}>
        {cells.map((delta, i) => {
          const label = `世界 ${i + 1} · ${delta == null ? '未同时复核' : pp(delta)}`;
          return (
            <span key={i} role="img" title={label} aria-label={label} onPointerEnter={() => setHover(i)}
              className={delta == null ? 'is-missing' : delta > 0 ? 'is-ahead' : delta < 0 ? 'is-behind' : 'is-tie'}>
              {delta == null ? '·' : delta > 0 ? '+' : delta < 0 ? '−' : '='}
            </span>
          );
        })}
      </div>
      <div className="xr-muted">
        {hover == null ? '每格一个世界，＋推荐占优，− 落后，＝同分，· 未同时复核' : (
          <>世界 {hover + 1}　推荐 {pct(winner.review_world_q?.[hover])}　对照 {pct(other.review_world_q?.[hover])}　差 {pp(cells[hover])}</>
        )}
      </div>
    </div>
  );
}

function SearchEvidence({ item, best, xray }: {
  item: XrayCandidate;
  best: XrayCandidate | undefined;
  xray: XrayView;
}) {
  const search = xray.search;
  const e = search?.diagnostics ? item.evidence : undefined;
  const original = xray.top_candidates.find((row) => row.is_original);
  const rivals = xray.top_candidates.filter((row) => row !== best);
  const other = item !== best ? item : rivals.find((row) => row.is_original)
    ?? rivals.find((row) => row.review_q != null) ?? rivals[0];
  const delta = best?.q_mean != null && other?.q_mean != null ? best.q_mean - other.q_mean : null;
  return (
    <>
      {best && (
        <dl className="xr-path" aria-label="行动推荐变化">
          <dt className="xr-net">纯网快评</dt>
          <dd>{search?.quick_label || '本步未快评'}</dd>
          {search?.reviewed && (
            <>
              <dt>复核前投票</dt>
              <dd>{original?.label_zh || '未记录'}</dd>
            </>
          )}
          <dt className="xr-visit">最终推荐</dt>
          <dd>{best.label_zh}</dd>
        </dl>
      )}
      <div className="xr-stats">
        {item.visits != null && <span>普通访问 <b>{item.visits}</b></span>}
        {item.worlds_visited != null && <span>世界覆盖 <b>{item.worlds_visited}/{xray.worlds}</b></span>}
        <span title="候选 Q 在不同世界间的标准差，不是胜率置信区间">Q 标准差 <b>{pct(item.q_std)}</b></span>
        {item.probe_visits != null && <span>探路 <b>{item.probe_visits}</b></span>}
        {item.review_visits != null && <span>复核 <b>{item.review_visits}</b></span>}
        {item.review_q != null && <span>复核 Q <b>{pct(item.review_q)}</b></span>}
        {item.improved_policy != null && <span>改进策略 <b>{pct(item.improved_policy)}</b></span>}
      </div>
      {best && other && (
        <div className="xr-compare">
          {delta == null ? <span>普通搜索尚无双方都访问过的 Q 可比较</span> : (
            <><span>推荐相对「{other.label_zh}」的普通 Q 差</span> <strong className={tone(delta)}>{pp(delta)}</strong></>
          )}
          {(item.review_visits ?? 0) > 0 && <Heatmap winner={best} other={other} />}
          {search?.reviewed && <div className="xr-muted">复核按同一批世界的平均收益差投票，并扣除分歧和采样误差。普通访问率不参与复核排名。</div>}
          {!search?.reviewed && !!item.review_visits && <div className="xr-muted">配对未完成，本次采用普通投票。</div>}
        </div>
      )}
      {e && (
        <div className="xr-evidence">
          <div>发现后续主动招 <b>{e.followup_worlds}/{xray.worlds}</b> 世界　条件让过 <b>{e.conditional_passes}</b> 次</div>
          <div>结算验证　{e.verified_kept + e.verified_broken === 0 ? '尚未复核' :
            `保持 ${e.verified_kept} · 偏离 ${e.verified_broken}`}</div>
          <div>响应复核　{e.response_kept + e.response_broken + e.response_pending === 0 ? '尚未复核' :
            `保持 ${e.response_kept} · 打断 ${e.response_broken} · 未确认 ${e.response_pending}`}</div>
          <div className="xr-muted">条件让过是搜索假设，不保证组合技成立。</div>
        </div>
      )}
    </>
  );
}

function actionRef(item: XrayCandidate, candidates: Map<number, BallotCandidate>) {
  return item.candidate_index >= 0 ? candidates.get(item.candidate_index) : undefined;
}

function Bar({ value, name, visit = false }: { value: number; name: string; visit?: boolean }) {
  return (
    <span className={`xr-share ${visit ? 'xr-visit' : 'xr-net'}`}>
      <span>{name}</span>
      <i><i style={{ width: `${Math.min(100, Math.max(0, value * 100))}%` }} /></i>
      <b>{pct(value)}</b>
    </span>
  );
}

/** 推荐行与普通访问排序分离。点行预览动作，只有单独的执行按钮可以提交。 */
export function CoachCandidates({ xray }: { xray: XrayView }) {
  const m = useMatch();
  const view = m.view!;
  const [picked, setPicked] = useState<number | null>(null);
  const [more, setMore] = useState(false);
  const rows = xray.top_candidates;
  const search = xray.search;
  const best = rows.find((row) => row.is_best);
  const current = xray.match_id === view.match_id && xray.revision === view.revision
    && xray.step === view.step && xray.request_id === view.ballot?.request_id && xray.viewer_seat === view.active_seat;
  const byIdx = new Map((current ? view.ballot?.candidates ?? [] : []).map((candidate) => [candidate.idx, candidate]));
  const resource = (row: XrayCandidate) => row.is_resource ??
    ['ExhaustRune', 'TapRune', 'RecycleRune'].includes(actionRef(row, byIdx)?.kind ?? '');
  const [openResources, setOpenResources] = useState(() => best != null && resource(best));
  const resources = rows.filter(resource);
  const resourceCount = search?.resource_count ?? resources.length;
  const resourcePrior = search?.resource_prior ?? resources.reduce((sum, row) => sum + row.prior, 0);
  const resourceShare = search?.resource_visit_share ?? resources.reduce((sum, row) => sum + row.visit_share, 0);
  const primary = rows.filter((row) => !resource(row) && row !== best);
  if (best) primary.unshift(best);
  const visible = more ? primary : primary.slice(0, 2);
  const mcts = xray.sims > 0;
  const beam = search?.prior_scope === 'beam';
  const scope = beam ? '束内概率' : search?.prior_scope === 'admitted' ? '根候选先验' : '纯网偏好';
  const canAct = current && xray.model_id === m.analysisAgent && !!xray.analysis_id
    && !m.isPreview && !view.done && !m.busy && !view.thinking
    && view.seats[view.active_seat]?.agent.family === 'human';
  const clear = () => {
    if (picked != null) m.clearSelection();
    setPicked(null);
  };
  const render = (item: XrayCandidate) => {
    const candidate = actionRef(item, byIdx);
    const cardId = candidate?.subject?.card_id ?? candidate?.target?.card_id;
    const info = cardId && cardInfo(m.catalog, cardId);
    const selected = picked === item.candidate_index;
    const isBest = item === best;
    const actionable = canAct && !!item.action;
    return (
      <div key={item.candidate_index} className={`xr-choice${isBest ? ' is-best' : ''}${selected ? ' is-picked' : ''}`}>
        <button type="button" className="xr-choice-line" aria-expanded={selected}
          onPointerEnter={() => m.setHoverCandidate(candidate ?? null)}
          onPointerLeave={() => m.setHoverCandidate(null)}
          onFocus={() => m.setHoverCandidate(candidate ?? null)}
          onBlur={() => m.setHoverCandidate(null)}
          onClick={() => {
            if (selected) {
              clear();
            } else {
              setPicked(item.candidate_index);
              if (actionable) m.previewAction(item);
            }
          }}
        >
          {info && (info.imageUrl || info.fallbackUrl) && (
            <img className="xr-action-art" src={info.imageUrl || info.fallbackUrl} alt="" loading="lazy"
              onError={(event) => {
                const img = event.currentTarget;
                if (info.fallbackUrl && img.getAttribute('src') !== info.fallbackUrl) img.src = info.fallbackUrl;
                else img.hidden = true;
              }} />
          )}
          <span className="xr-choice-title">
            {isBest && <b className="xr-star" aria-label="最终推荐">★</b>}
            {item.is_original && !isBest && <small>复核前</small>}
            <span>{item.label_zh}</span>
            {mcts && <b>Q {pct(item.q_mean)}</b>}
            <span className="xr-caret" aria-hidden="true">{selected ? '⌃' : '⌄'}</span>
          </span>
          {!['legal_fallback', 'forced'].includes(xray.effective_budget) && <span className="xr-shares">
            <Bar value={item.prior} name={beam ? '束内' : '先验'} />
            {mcts && <Bar value={item.visit_share} name="访问" visit />}
          </span>}
        </button>
        {selected && (
          <div className="xr-choice-detail">
            {mcts && <SearchEvidence item={item} best={best} xray={xray} />}
            <div className="xr-line">
              <span className="xr-muted">
                {actionable ? '已预览，尚未提交' : m.isPreview ? '历史局面 · 只读' : '仅供参考'}
              </span>
              {actionable && (
                <button className="btn btn--primary" type="button" onClick={() => void m.executeAction(item)}>
                  执行此操作
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    );
  };
  return (
    <section className="xr-panel">
      <div className="xr-line">
        <h3>行动推荐</h3>
        <span className="xr-muted">
          {scope}{mcts ? ' · 普通访问' : ''} · {rows.length}{search?.candidate_count != null ? ` / ${search.candidate_count}` : ''} 项
        </span>
      </div>
      {search?.reviewed && (
        <div className="xr-revised">{search.changed ? '配对复核后改选' : '配对复核后维持推荐'} · {search.review_pairs} 次复核</div>
      )}
      {!rows.length && <p className="xr-empty">此局面没有候选动作</p>}
      {visible.map(render)}
      {primary.length > 2 && (
        <button type="button" className="xr-more" aria-expanded={more}
          onClick={() => {
            if (more && primary.slice(2).some((item) => item.candidate_index === picked)) clear();
            setMore(!more);
          }}>
          {more ? '收起候选' : `另有 ${primary.length - 2} 项行动　⌄`}
        </button>
      )}
      {resourceCount > 0 && (
        <>
          <button type="button" className="xr-resource" aria-expanded={openResources}
            onClick={() => {
              if (openResources && resources.some((item) => item !== best && item.candidate_index === picked)) clear();
              setOpenResources(!openResources);
            }}>
            <span>符文操作 · {resourceCount} 项</span>
            <span>{beam ? '束内' : '先验'} {pct(resourcePrior)}{mcts && `　访问 ${pct(resourceShare)}`}　{openResources ? '⌃' : '⌄'}</span>
          </button>
          {openResources && (
            <>
              {resources.filter((item) => item !== best).map(render)}
              {best && resource(best) && <span className="xr-muted">推荐的符文操作已置顶</span>}
              {resources.length < resourceCount && <span className="xr-muted">仅展开前 {rows.length} 项中的符文操作</span>}
            </>
          )}
        </>
      )}
      {xray.principal_variation.length > 1 && (
        <details className="xr-info">
          <summary>搜索主变例</summary>
          <ol>{xray.principal_variation.map((text, i) => <li key={i}>{text}</li>)}</ol>
        </details>
      )}
    </section>
  );
}
