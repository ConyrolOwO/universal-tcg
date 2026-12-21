import { useEffect, useLayoutEffect, useState, type RefObject } from 'react';

export interface ArrowAnchor {
  handle?: number;
  zoneId?: number;
  /** 连锁栈条目（来源卡已不在牌桌上时，从连锁项出发）。 */
  chainId?: number;
  point?: { x: number; y: number };
}

export interface Arrow {
  from: ArrowAnchor;
  to: ArrowAnchor;
  tone: 'spell' | 'attack' | 'drag';
  order?: number;
}

interface Segment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  tone: Arrow['tone'];
  order?: number;
}

const TONES: Array<Arrow['tone']> = ['spell', 'attack', 'drag'];

function resolve(root: HTMLElement | null, anchor: ArrowAnchor): { x: number; y: number } | null {
  if (anchor.point) {
    return anchor.point;
  }
  if (!root) {
    return null;
  }
  const selector =
    anchor.handle != null
      ? `[data-handle="${anchor.handle}"]`
      : anchor.chainId != null
        ? `[data-chain-id="${anchor.chainId}"]`
        : anchor.zoneId != null
          ? `[data-zone-id="${anchor.zoneId}"]`
          : null;
  if (!selector) {
    return null;
  }
  const element = root.querySelector(selector);
  if (!element) {
    return null;
  }
  const rect = element.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
}

/** 覆盖整个视口的 SVG 指向层：按实体 / 区域 / 指针位置画箭头。 */
export function ArrowLayer({ rootRef, arrows }: { rootRef: RefObject<HTMLElement | null>; arrows: Arrow[] }) {
  const [segments, setSegments] = useState<Segment[]>([]);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const bump = () => setTick((value) => value + 1);
    window.addEventListener('resize', bump);
    window.addEventListener('scroll', bump, true);
    return () => {
      window.removeEventListener('resize', bump);
      window.removeEventListener('scroll', bump, true);
    };
  }, []);

  useLayoutEffect(() => {
    const root = rootRef.current;
    const next: Segment[] = [];
    for (const arrow of arrows) {
      const from = resolve(root, arrow.from);
      const to = resolve(root, arrow.to);
      if (from && to) {
        next.push({ x1: from.x, y1: from.y, x2: to.x, y2: to.y, tone: arrow.tone, order: arrow.order });
      }
    }
    setSegments(next);
  }, [arrows, rootRef, tick]);

  if (!segments.length) {
    return null;
  }
  return (
    <svg className="arrow-layer" aria-hidden="true">
      <defs>
        {TONES.map((tone) => (
          <marker
            key={tone}
            id={`arrow-head-${tone}`}
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="7"
            markerHeight="7"
            orient="auto-start-reverse"
          >
            <path className={`arrow__head--${tone}`} d="M 0 0 L 10 5 L 0 10 z" />
          </marker>
        ))}
      </defs>
      {segments.map((segment, index) => {
        const dx = segment.x2 - segment.x1;
        const dy = segment.y2 - segment.y1;
        const length = Math.hypot(dx, dy) || 1;
        const bend = Math.min(90, length * 0.18);
        const cx = (segment.x1 + segment.x2) / 2 - (dy / length) * bend;
        const cy = (segment.y1 + segment.y2) / 2 + (dx / length) * bend;
        const shrink = Math.min(30, length * 0.3);
        const ex = segment.x2 - (dx / length) * shrink;
        const ey = segment.y2 - (dy / length) * shrink;
        return (
          <g key={index}>
            <path
              className={`arrow arrow--${segment.tone}`}
              d={`M ${segment.x1} ${segment.y1} Q ${cx} ${cy} ${ex} ${ey}`}
              markerEnd={`url(#arrow-head-${segment.tone})`}
            />
            {segment.order != null ? (
              <>
                <circle className="arrow__order" cx={segment.x2} cy={segment.y2} r={10} />
                <text className="arrow__order-text" x={segment.x2} y={segment.y2}>
                  {segment.order}
                </text>
              </>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
}
