import { useState, type PointerEvent } from 'react';

import type { Card, CardCatalog } from '../api/types';
import { cardInfo } from '../lib/catalog';
import { isDimmed, type TableCommonProps } from './props';

export type CardSize = 'xs' | 'sm' | 'md' | 'lg';

export interface CardViewProps {
  card: Card;
  catalog: CardCatalog;
  size?: CardSize;
  /** 当前选票里可操作（呼吸高亮）。 */
  playable?: boolean;
  /** 已选中的主体。 */
  selected?: boolean;
  /** 选中主体后的合法目标。 */
  target?: boolean;
  /** 多选 / 排序里已选。 */
  picked?: boolean;
  /** 多选 / 排序里的序号。 */
  order?: number;
  /** 与本次选择无关，压暗。 */
  dim?: boolean;
  /** 分配选票里的当前数量；给定时显示 +/-。 */
  alloc?: number;
  allocMin?: number;
  allocMax?: number;
  onAlloc?: (delta: number) => void;
  /** 显示费用角标（手牌）。 */
  showCost?: boolean;
  onClick?: () => void;
  onPointerDown?: (event: PointerEvent) => void;
  onPreview?: (card: Card, x: number, y: number) => void;
  onPreviewEnd?: () => void;
  className?: string;
}

/** 将实时牌面与选票绑定。历史快照与未知牌背不使用这些交互。 */
export function cardBindings(common: TableCommonProps, card: Card): Omit<Partial<CardViewProps>, 'card' | 'catalog'> {
  const handle = card.handle ?? -1;
  const entry = common.allocByHandle.get(handle);
  return {
    playable: common.playableHandles.has(handle),
    selected: common.selectedHandle === handle,
    dim: isDimmed(common, handle),
    target: common.targetHandles.has(handle),
    picked: common.pickedOrder.has(handle),
    order: common.pickedOrder.get(handle),
    alloc: entry?.amount,
    onAlloc: entry ? (delta) => common.onAllocDelta(entry.idx, delta) : undefined,
    onClick: () => common.onEntityClick(handle),
    onPointerDown: (event) => common.onEntityPointerDown(handle, event),
    onPreview: common.onPreview,
    onPreviewEnd: common.onPreviewEnd,
  };
}

function statusTags(card: Card): Array<{ key: string; label: string; tone: string }> {
  const statuses = card.statuses;
  const tags: Array<{ key: string; label: string; tone: string }> = [];
  const bonus = (card.zone == null && !card.might) ? 0 : (card.might ?? 0) - (card.base_might ?? 0);
  if (bonus > 0) {
    tags.push({ key: 'bonus', label: `战力+${bonus}`, tone: 'buff' });
  } else if (bonus < 0) {
    tags.push({ key: 'bonus', label: `战力${bonus}`, tone: 'debuff' });
  }
  if (!statuses) {
    return tags;
  }
  if (statuses.stunned) {
    tags.push({ key: 'stun', label: '眩晕', tone: 'stun' });
  }
  if (statuses.buff > 0) {
    tags.push({ key: 'buff', label: `增益${statuses.buff}`, tone: 'buff' });
  }
  if (statuses.empowered) {
    tags.push({ key: 'emp', label: '强化', tone: 'emp' });
  }
  if (statuses.attacking) {
    tags.push({ key: 'atk', label: '进攻', tone: 'attack' });
  } else if (statuses.in_combat) {
    tags.push({ key: 'combat', label: '交锋', tone: 'combat' });
  }
  return tags;
}

/** 一张牌：卡图 + 实时战力 / 伤害 / 状态 + 交互热区。 */
export function CardView({
  card,
  catalog,
  size = 'md',
  playable = false,
  selected = false,
  target = false,
  picked = false,
  order,
  dim = false,
  alloc,
  allocMin = 0,
  allocMax = 99,
  onAlloc,
  showCost = false,
  onClick,
  onPointerDown,
  onPreview,
  onPreviewEnd,
  className,
}: CardViewProps) {
  const [broken, setBroken] = useState(false);
  const info = card.back ? null : cardInfo(catalog, card.card_id, card.name);
  const src = broken ? info?.fallbackUrl : info?.imageUrl;
  const baseMight = card.base_might ?? 0;
  // 手牌和待命英雄的投影只含印刷战力，不显示虚假的减益。
  const printed = card.zone == null && !card.might;
  const might = printed ? baseMight : card.might ?? 0;
  const damage = card.damage ?? 0;
  const combat = printed ? baseMight : card.combat_might ?? might - damage;
  const isUnit = (card.card_types ?? []).includes('unit') || might > 0 || baseMight > 0;
  const mightTone = combat > baseMight ? ' card__badge--buffed' : combat < baseMight ? ' card__badge--hurt' : '';
  const mightTitle = `战力 ${might}（基础 ${baseMight}）${damage ? ` − 伤害 ${damage}` : ''} = ${combat}`;
  const tags = statusTags(card);
  const cls = [
    'card',
    `card--${size}`,
    card.exhausted ? 'card--exhausted' : '',
    card.back ? 'card--back' : '',
    card.facedown && !card.back ? 'card--facedown' : '',
    playable ? 'card--playable' : '',
    selected ? 'card--selected' : '',
    target ? 'card--target' : '',
    picked ? 'card--picked' : '',
    dim ? 'card--dim' : '',
    className ?? '',
  ]
    .filter(Boolean)
    .join(' ');
  return (
    <div
      className={cls}
      data-handle={card.handle}
      data-zone-id={card.zone_id ?? undefined}
      onClick={(event) => {
        if (card.facedown && (playable || target || picked)) event.stopPropagation();
        onClick?.();
      }}
      onPointerDown={onPointerDown}
      onPointerEnter={(event) => onPreview?.(card, event.clientX, event.clientY)}
      onPointerMove={(event) => onPreview?.(card, event.clientX, event.clientY)}
      onPointerLeave={onPreviewEnd}
    >
      {card.back ? (
        <div className="card__back" />
      ) : src ? (
        <img
          className="card__art"
          src={src}
          alt={info?.name ?? card.name}
          draggable={false}
          loading="lazy"
          onError={() => setBroken(true)}
        />
      ) : (
        <div className="card__fallback">{info?.name}</div>
      )}
      {!card.back ? (
        <>
          {card.facedown ? <span className="card__facedown">盖伏</span> : null}
          {showCost ? <span className="card__badge card__badge--cost">{card.energy ?? 0}</span> : null}
          {isUnit ? (
            <span className={`card__badge card__badge--might${mightTone}`} title={mightTitle}>
              {combat}
            </span>
          ) : null}
          {damage > 0 ? <span className="card__badge card__badge--damage">-{damage}</span> : null}
          {tags.length ? (
            <span className="card__status">
              {tags.map((tag) => (
                <span className={`card__tag card__tag--${tag.tone}`} key={tag.key}>
                  {tag.label}
                </span>
              ))}
            </span>
          ) : null}
        </>
      ) : null}
      {order != null ? <span className="card__order">{order}</span> : null}
      {alloc != null ? (
        <div className="card__alloc" onClick={(event) => event.stopPropagation()}>
          <button type="button" onClick={() => onAlloc?.(-1)} disabled={alloc <= allocMin}>
            −
          </button>
          <span>{alloc}</span>
          <button type="button" onClick={() => onAlloc?.(1)} disabled={alloc >= allocMax}>
            +
          </button>
        </div>
      ) : null}
    </div>
  );
}
