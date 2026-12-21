import { useEffect } from 'react';

import { CardView } from './CardView';
import type { Card, CardCatalog } from '../api/types';

/** 公开区域查看弹窗（弃牌堆 / 放逐堆 / 符库等）。 */
export function ZoneModal({
  title,
  cards,
  catalog,
  note,
  captions,
  onClose,
  onPreview,
  onPreviewEnd,
}: {
  title: string;
  cards: Card[];
  catalog: CardCatalog;
  note?: string;
  captions?: string[];
  onClose: () => void;
  onPreview: (card: Card, x: number, y: number) => void;
  onPreviewEnd: () => void;
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
      // 查看牌面期间不触发牌桌的让过、确认和取消快捷键。
      if (['Escape', 'Enter', ' '].includes(event.key)) event.stopPropagation();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [onClose]);

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
      <div className="modal__scrim" onClick={onClose} />
      <div className="modal__panel">
        <div className="modal__head">
          <span className="modal__title">{title}</span>
          <button type="button" className="btn btn--sm" onClick={onClose} autoFocus>
            关闭
          </button>
        </div>
        {note && <div className="modal__note">{note}</div>}
        {cards.length > 0 ? (
          <div className="modal__grid">
            {cards.map((card, index) => (
              <div key={card.handle ?? 'modal-' + index} className={captions ? 'modal__face' : undefined}>
                <CardView
                  card={card}
                  catalog={catalog}
                  size={captions ? 'lg' : 'md'}
                  onPreview={onPreview}
                  onPreviewEnd={onPreviewEnd}
                />
                {captions && <span>{captions[index]}</span>}
              </div>
            ))}
          </div>
        ) : (
          <div className="modal__empty">当前为空</div>
        )}
      </div>
    </div>
  );
}
