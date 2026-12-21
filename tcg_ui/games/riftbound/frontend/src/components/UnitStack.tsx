import type { CSSProperties } from 'react';

import type { Card } from '../api/types';
import { CardView, type CardViewProps } from './CardView';
import { isDimmed, type TableCommonProps } from './props';

type CardInteractions = Omit<Partial<CardViewProps>, 'card' | 'catalog'>;

const NO_HANDLE = -1;

function cardBindings(common: TableCommonProps, card: Card): CardInteractions {
  const handle = card.handle ?? NO_HANDLE;
  const entry = common.allocByHandle.get(handle);
  return {
    playable: common.playableHandles.has(handle),
    selected: common.selectedHandle === handle,
    target: common.targetHandles.has(handle),
    picked: common.pickedOrder.has(handle),
    order: common.pickedOrder.get(handle),
    dim: isDimmed(common, handle),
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

/** 单位在上、装备压在下面只露出一条边。 */
export function UnitStack({
  unit,
  gears,
  common,
}: {
  unit: Card;
  gears: Card[];
  common: TableCommonProps;
}) {
  const style = { '--gear-count': gears.length } as CSSProperties;
  return (
    <div className="unit-stack" style={style}>
      {gears.map((gear, index) => (
        <div
          className="unit-stack__gear"
          key={gear.handle ?? `gear-${index}`}
          style={{ '--gear-index': index } as CSSProperties}
        >
          <CardView card={gear} catalog={common.catalog} size="md" {...cardBindings(common, gear)} />
        </div>
      ))}
      <CardView
        card={unit}
        catalog={common.catalog}
        size="md"
        className="unit-stack__body"
        {...cardBindings(common, unit)}
      />
    </div>
  );
}

/** 未佩戴的装备：独立显示在所属席位那一行。 */
export function LooseGear({ gear, common }: { gear: Card; common: TableCommonProps }) {
  return (
    <div className="loose-gear" title="未佩戴的装备">
      <CardView card={gear} catalog={common.catalog} size="sm" {...cardBindings(common, gear)} />
      <span className="loose-gear__tag">装备</span>
    </div>
  );
}

/** 把一组卡牌拆成「单位 + 各自佩戴的装备」与「未佩戴的装备」。引擎里挂载关系记在装备上：装备的 attached_to 指向宿主单位。 */
export function splitUnitsAndGear(cards: Card[]): { units: Card[]; gears: Card[]; attached: Map<number, Card[]> } {
  const gears = cards.filter((card) => (card.card_types ?? []).includes('gear'));
  const units = cards.filter((card) => !(card.card_types ?? []).includes('gear'));
  const attached = new Map<number, Card[]>();
  for (const unit of units) {
    attached.set(unit.handle ?? NO_HANDLE, []);
  }
  for (const gear of gears) {
    const host = (gear.attached_to ?? []).find((handle) => attached.has(handle));
    if (host != null) {
      attached.get(host)?.push(gear);
    }
  }
  return { units, gears, attached };
}
