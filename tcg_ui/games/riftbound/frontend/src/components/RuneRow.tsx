import { CardView, type CardViewProps } from './CardView';
import type { Card, RuneZone } from '../api/types';
import { ZoneTitle, isDimmed, type TableCommonProps } from './props';

type CardInteractions = Omit<Partial<CardViewProps>, 'card' | 'catalog'>;

const NO_HANDLE = -1;

function handleOf(card: Card): number {
  return card.handle ?? NO_HANDLE;
}

/** 把牌桌公共状态映射成 CardView 的交互属性。 */
function cardBindings(common: TableCommonProps, card: Card): CardInteractions {
  const handle = handleOf(card);
  const entry = common.allocByHandle.get(handle);
  return {
    playable: common.playableHandles.has(handle),
    selected: common.selectedHandle === handle,
    dim: isDimmed(common, handle),
    target: common.targetHandles.has(handle),
    picked: common.pickedOrder.has(handle),
    order: common.pickedOrder.get(handle),
    alloc: entry?.amount,
    allocMin: 0,
    allocMax: 99,
    onAlloc: entry ? (delta: number) => common.onAllocDelta(entry.idx, delta) : undefined,
    onClick: () => common.onEntityClick(handle),
    onPointerDown: (event) => common.onEntityPointerDown(handle, event),
    onPreview: common.onPreview,
    onPreviewEnd: common.onPreviewEnd,
  };
}

/** 符文区：符文卡 + 就绪计数。 */
export function RuneRow({
  runes,
  label,
  common,
}: {
  runes: RuneZone;
  label: string;
  common: TableCommonProps;
}) {
  const cards = runes?.cards ?? [];
  return (
    <div className="zone rune">
      <ZoneTitle extra={'就绪 ' + (runes?.ready ?? 0) + ' / ' + (runes?.total ?? 0)}>{label}</ZoneTitle>
      {cards.length > 0 ? (
        <div className="rune__cards">
          {cards.map((card, index) => (
            <CardView
              key={card.handle ?? 'rune-' + index}
              card={card}
              catalog={common.catalog}
              size="xs"
              {...cardBindings(common, card)}
            />
          ))}
        </div>
      ) : (
        <div className="rune__empty">尚无符文</div>
      )}
    </div>
  );
}
