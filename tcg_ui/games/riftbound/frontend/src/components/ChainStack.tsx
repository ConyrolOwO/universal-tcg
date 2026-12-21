import { CardView } from './CardView';
import type { ChainItem } from '../api/types';
import type { TableCommonProps } from './props';

/** 连锁类型 → 中文标签。 */
function kindLabel(kind: string): string {
  if (kind === 'spell') return '法术';
  if (kind === 'trigger') return '触发';
  if (kind === 'activation') return '异能';
  return kind;
}

/** 连锁栈浮层：链顶在最上面。 */
export function ChainStack({
  items,
  common,
  hoverId,
  onHover,
}: {
  items: ChainItem[];
  common: TableCommonProps;
  hoverId: number | null;
  onHover: (id: number | null) => void;
}) {
  if (!items || items.length === 0) {
    return null;
  }
  // 数组末项是链顶，倒序渲染让链顶浮在最上面。
  const ordered = [...items].reverse();
  return (
    <div className="chain">
      {ordered.map((item, index) => {
        const isTop = index === 0;
        const hovered = hoverId != null && item.id != null && hoverId === item.id;
        const caster =
          item.controller == null
            ? '中立'
            : item.controller === common.viewerSeat
              ? '我方'
              : '对手';
        const handle = item.source?.handle ?? item.card.handle ?? null;
        const isTarget = handle != null && common.targetHandles.has(handle);
        const isPlayable = handle != null && common.playableHandles.has(handle);
        const clickable = isTarget || isPlayable;
        const cardWithHandle = handle != null && item.card.handle == null ? { ...item.card, handle } : item.card;
        return (
          <div
            key={item.id ?? 'chain-' + index}
            className={
              'chain__item' +
              (hovered ? ' chain__item--hover' : '') +
              (isTarget ? ' chain__item--target' : '') +
              (clickable ? ' chain__item--clickable' : '')
            }
            data-chain-id={item.id}
            role={clickable ? 'button' : undefined}
            tabIndex={clickable ? 0 : undefined}
            onPointerEnter={() => onHover(item.id)}
            onPointerLeave={() => onHover(null)}
            onClick={clickable && handle != null ? () => common.onEntityClick(handle) : undefined}
            onKeyDown={
              clickable && handle != null
                ? (event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      common.onEntityClick(handle);
                    }
                  }
                : undefined
            }
          >
            <CardView
              card={cardWithHandle}
              catalog={common.catalog}
              size="sm"
              className="chain__art"
              target={isTarget}
              playable={isPlayable}
              onPreview={common.onPreview}
              onPreviewEnd={common.onPreviewEnd}
            />
            <div className="chain__body">
              <div className="chain__row">
                {isTarget ? <span className="chain__badge chain__badge--target">点击选为目标</span> : null}
                {!isTarget && isTop ? <span className="chain__badge">链顶 · 待结算</span> : null}
                <span className="chain__name">{item.card.name}</span>
                <span className={'chain__kind chain__kind--' + item.kind}>{kindLabel(item.kind)}</span>
              </div>
              <div className="chain__caster">施放方 {caster}</div>
              {item.targets && item.targets.length > 0 ? (
                <ol className="chain__targets">
                  {item.targets.map((target, targetIndex) => (
                    <li className="chain__target" key={'target-' + targetIndex}>
                      <span className="chain__num">{targetIndex + 1}</span>
                      <span className="chain__target-name">{target.name}</span>
                    </li>
                  ))}
                </ol>
              ) : null}
            </div>
          </div>
        );
      })}
    </div>
  );
}
