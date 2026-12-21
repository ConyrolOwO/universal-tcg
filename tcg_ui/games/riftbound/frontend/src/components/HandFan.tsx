import type { Card } from '../api/types';
import { CardView } from './CardView';
import { isDimmed, type TableCommonProps } from './props';

export interface HandFanProps {
  cards: Card[];
  common: TableCommonProps;
  hint: string;
}

/** 己方扇形手牌：悬停抬起放大，可点可拖。 */
export function HandFan({ cards, common, hint }: HandFanProps) {
  if (!cards.length) {
    return (
      <div className="hand">
        <span className="hand__empty">{hint}</span>
      </div>
    );
  }
  const mid = (cards.length - 1) / 2;
  return (
    <div className="hand">
      {cards.map((card, index) => {
        const offset = index - mid;
        const style = {
          transform: `rotate(${(offset * 3.2).toFixed(1)}deg) translateY(${(Math.abs(offset) * 5).toFixed(0)}px)`,
        };
        const alloc = common.allocByHandle.get(card.handle);
        return (
          <div className="hand__card" key={card.handle} style={style}>
            <CardView
              card={card}
              catalog={common.catalog}
              size="lg"
              showCost
              playable={common.playableHandles.has(card.handle)}
              selected={common.selectedHandle === card.handle}
              target={common.targetHandles.has(card.handle)}
              picked={common.pickedOrder.has(card.handle)}
              order={common.pickedOrder.get(card.handle)}
              dim={isDimmed(common, card.handle)}
              alloc={alloc?.amount}
              onAlloc={alloc ? (delta) => common.onAllocDelta(alloc.idx, delta) : undefined}
              onClick={() => common.onEntityClick(card.handle)}
              onPointerDown={(event) => common.onEntityPointerDown(card.handle, event)}
              onPreview={common.onPreview}
              onPreviewEnd={common.onPreviewEnd}
            />
          </div>
        );
      })}
    </div>
  );
}
