import { useState } from 'react';

import type { Card, CardCatalog } from '../api/types';
import { cardInfo } from '../lib/catalog';

export interface CardPreviewProps {
  card: Card;
  catalog: CardCatalog;
  x: number;
  y: number;
}

const WIDTH = 280;
const HEIGHT = 480;

/** 跟随鼠标的完整中文卡图、实时战力拆解与规则文本。 */
export function CardPreview({ card, catalog, x, y }: CardPreviewProps) {
  const [broken, setBroken] = useState(false);
  if (card.back) {
    return null;
  }
  const info = cardInfo(catalog, card.card_id, card.name);
  const src = broken ? info.fallbackUrl : info.imageUrl;
  const left = Math.max(8, Math.min(x + 28, window.innerWidth - WIDTH - 8));
  const top = Math.max(8, Math.min(y - 120, window.innerHeight - HEIGHT - 8));
  const baseMight = card.base_might ?? 0;
  // 手牌和待命英雄的投影只含印刷战力，不显示虚假的减益。
  const printed = card.zone == null && !card.might;
  const might = printed ? baseMight : card.might ?? 0;
  const damage = card.damage ?? 0;
  const combat = printed ? baseMight : card.combat_might ?? might - damage;
  const isUnit = (card.card_types ?? []).includes('unit') || might > 0 || baseMight > 0;
  const bonus = might - baseMight;
  const statuses = card.statuses;
  return (
    <div className="preview" style={{ left, top, width: WIDTH }}>
      {src ? (
        <img className="preview__art" src={src} alt={info.name} onError={() => setBroken(true)} />
      ) : (
        <div className="preview__fallback">{info.name}</div>
      )}
      <div className="preview__body">
        <div className="preview__name">{info.name}</div>
        {info.enName ? <div className="preview__en">{info.enName}</div> : null}
        <div className="preview__chips">
          {card.energy ? <span className="chip chip--energy">费用 {card.energy}</span> : null}
          {card.power ? <span className="chip chip--power">力量 {card.power}</span> : null}
          {isUnit ? (
            <span className={`chip ${bonus > 0 ? 'chip--buff' : bonus < 0 ? 'chip--debuff' : ''}`}>
              战力 {combat}
              {bonus ? `（基础 ${baseMight} ${bonus > 0 ? '+' : ''}${bonus}）` : ''}
              {damage ? ` − 伤害 ${damage}` : ''}
            </span>
          ) : null}
          {card.exhausted ? <span className="chip chip--muted">已横置</span> : null}
          {statuses?.stunned ? <span className="chip chip--stun">眩晕</span> : null}
          {statuses && statuses.buff > 0 ? <span className="chip chip--buff">增益 {statuses.buff}</span> : null}
          {statuses?.empowered ? <span className="chip chip--emp">强化</span> : null}
          {statuses?.attacking ? <span className="chip chip--attack">进攻中</span> : null}
          {card.keywords?.map((kw) => (
            <span className="chip chip--kw" key={kw}>
              {kw}
            </span>
          ))}
        </div>
        <div className="preview__text">{info.text}</div>
      </div>
    </div>
  );
}
