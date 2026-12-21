import { createElement, type ReactNode } from 'react';

import type { Card, CardCatalog } from '../api/types';

/** 牌桌各区域组件共享的属性。 */
export interface TableCommonProps {
  catalog: CardCatalog;
  /** 观看席位（决定上下方与「我方 / 对手」文案）。 */
  viewerSeat: number;
  /** 当前选票里可操作且付得起的实体。 */
  playableHandles: ReadonlySet<number>;
  /** 已选中的主体。 */
  selectedHandle: number | null;
  /** 选中主体后的合法目标实体。 */
  targetHandles: ReadonlySet<number>;
  /** 选中主体后的合法落点区域。 */
  targetZoneIds: ReadonlySet<number>;
  /** 多选 / 排序选票里已选实体 → 序号（从 1 开始）。 */
  pickedOrder: ReadonlyMap<number, number>;
  /** 分配选票里已分配实体 → {候选下标, 数量}。 */
  allocByHandle: ReadonlyMap<number, { idx: number; amount: number }>;
  /** 正在等待选择时，把无关实体压暗。 */
  dimOthers: boolean;
  onEntityClick: (handle: number) => void;
  onEntityPointerDown: (handle: number, event: React.PointerEvent) => void;
  onZoneClick: (zoneId: number) => void;
  onAllocDelta: (candidateIdx: number, delta: number) => void;
  onPreview: (card: Card, x: number, y: number) => void;
  onPreviewEnd: () => void;
  onOpenZone: (title: string, cards: Card[]) => void;
}

/** 等待选择时，与本次选择无关的实体是否压暗。 */
export function isDimmed(common: TableCommonProps, handle: number): boolean {
  if (!common.dimOthers) {
    return false;
  }
  return (
    !common.playableHandles.has(handle) &&
    !common.targetHandles.has(handle) &&
    common.selectedHandle !== handle &&
    !common.pickedOrder.has(handle) &&
    !common.allocByHandle.has(handle)
  );
}

/** 区域标题条。 */
export function ZoneTitle({ children, extra }: { children: ReactNode; extra?: ReactNode }) {
  // 本文件是 .ts（不含 JSX），用 createElement 保持与 props 类型同文件
  return createElement(
    'div',
    { className: 'zone__title' },
    createElement('span', null, children),
    extra ? createElement('span', { className: 'zone__title-extra' }, extra) : null,
  );
}
