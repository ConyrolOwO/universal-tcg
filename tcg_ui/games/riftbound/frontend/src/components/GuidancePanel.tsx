import { useState } from 'react';

import type { CardCatalog, MatchView } from '../api/types';
import { cardInfo } from '../lib/catalog';

/** 「现在要做什么」提示：标题 + 来源卡与规则文本 + 已选目标。 */
export function GuidancePanel({ view, catalog }: { view: MatchView; catalog: CardCatalog }) {
  const [broken, setBroken] = useState(false);
  if (view.done) {
    return null;
  }
  const ballot = view.ballot;
  const guidance = ballot?.guidance;
  const sourceId = guidance?.source_card_id ?? null;
  const info = sourceId ? cardInfo(catalog, sourceId) : null;
  const src = info ? (broken ? info.fallbackUrl : info.imageUrl) : '';
  const title = guidance?.title
    ?? (view.thinking
      ? `${view.thinking.agent_name} 思考中…`
      : view.active_seat === view.viewer_seat
        ? '等待结算'
        : '对手行动中');
  const selected = guidance?.selected ?? [];
  return (
    <div className="guidance" role="status">
      <div className="guidance__title">{title}</div>
      {info ? (
        <div className="guidance__source">
          {src ? (
            <img className="guidance__art" src={src} alt={info.name} onError={() => setBroken(true)} />
          ) : null}
          <div className="guidance__body">
            <div className="guidance__name">{info.name}</div>
            <div className="guidance__text">{info.text}</div>
          </div>
        </div>
      ) : null}
      {selected.length ? (
        <div className="guidance__selected">
          已选：{selected.map((name, index) => `${index + 1}. ${name}`).join('　')}
        </div>
      ) : null}
    </div>
  );
}
