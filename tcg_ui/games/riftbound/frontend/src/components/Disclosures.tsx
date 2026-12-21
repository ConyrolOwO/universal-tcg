import { useEffect, useLayoutEffect, useRef, useState } from 'react';

import type { Card, DisclosureEvent, MatchView } from '../api/types';
import { CardView, cardBindings } from './CardView';
import type { TableCommonProps } from './props';

/** 只记序号，弹窗内容始终从当前席位的视图读取，回退后同序号可以再次触发。 */
export function useDisclosures(view: MatchView | null, preview: boolean) {
  const cursor = useRef<{ match: string; observer: number; step: number; seq: number } | null>(null);
  const [hands, setHands] = useState<number[]>([]);
  const [notices, setNotices] = useState<number[]>([]);
  const [deckSeat, setDeckSeat] = useState<number | null>(null);
  const info = view?.disclosures;
  const observer = info?.viewer_seat ?? view?.viewer_seat;

  useLayoutEffect(() => {
    if (!view || observer == null) return;
    if (preview) {
      setHands([]);
      setNotices([]);
      setDeckSeat(null);
      return;
    }
    const events = info?.events ?? [];
    const seq = events.at(-1)?.seq ?? -1;
    const prev = cursor.current;
    const same = prev?.match === view.match_id;
    const switched = same && prev.observer !== observer;
    const rewind = same && (view.step < prev.step || (!switched && seq < prev.seq));
    cursor.current = { match: view.match_id, observer, step: view.step, seq };
    if (!same || switched || rewind) {
      setHands([]);
      setNotices([]);
      setDeckSeat(null);
    }
    if (rewind) return;
    // 切换观察者时序号不可比较，只接收自上一步以来的事件。
    const fresh = events.filter((event) => {
      if (!same) return view.mode !== 'replay' || event.step === view.step;
      if (switched) return (event.step ?? view.step) > prev.step;
      return event.seq > prev.seq;
    });
    const reveals = fresh.filter((e) => e.kind === 'hand_revealed' && e.player !== observer);
    const deck = fresh.filter((e) => e.kind === 'deck_top_revealed' || e.kind === 'inspected_deck_card_revealed');
    if (reveals.length) {
      setDeckSeat(null);
      setHands((queue) => [...queue, ...reveals.map((e) => e.seq)]);
    }
    if (deck.length) setNotices((queue) => [...queue, ...deck.map((e) => e.seq)]);
  }, [view, preview, observer, info]);

  useEffect(() => {
    if (!notices.length || hands.length || deckSeat != null) return;
    const timeout = window.setTimeout(() => setNotices([]), 6500);
    return () => window.clearTimeout(timeout);
  }, [notices, hands, deckSeat]);

  const snapshot = info?.events.find((e) => e.kind === 'hand_revealed' && e.seq === hands[0]);
  const known = info?.known_deck_positions.filter((card) => card.seat === deckSeat) ?? [];
  useLayoutEffect(() => {
    if (!known.length && deckSeat != null) setDeckSeat(null);
  }, [known.length, deckSeat]);
  const deck = deckSeat != null ? view?.seats[deckSeat] : undefined;
  const modal = snapshot ? {
    title: `${snapshot.player === view?.viewer_seat ? '我方' : '对手'}展示手牌（共 ${snapshot.cards.length} 张）`,
    note: [
      snapshot.turn != null && `第 ${snapshot.turn} 回合`,
      snapshot.step != null && `第 ${snapshot.step} 步`,
      '展示时刻快照，后续抽牌或打牌可能改变手牌。',
    ].filter(Boolean).join(' · '),
    cards: snapshot.cards,
    captions: snapshot.cards.map((card) => card.name),
    onClose: () => setHands((queue) => queue.slice(1)),
  } : deck && known.length ? {
    title: `${deck.seat === view?.viewer_seat ? '我方' : '对手'}牌库 · 已知 ${known.length} 张`,
    cards: known,
    captions: known.map(({ slot, name }) => {
      const fromBottom = deck.deck_count - slot;
      const position = slot + 1 <= fromBottom ? `顶部第 ${slot + 1} 张` : `底部第 ${fromBottom} 张`;
      return `${position} · ${name}`;
    }),
    onClose: () => setDeckSeat(null),
  } : null;
  return {
    modal,
    notices: info?.events.filter((e) => notices.includes(e.seq)) ?? [],
    onDeck: setDeckSeat,
    onSnapshot: (seq: number) => setHands([seq]),
  };
}

/** 展开时直接显示服务端已经按本席裁剪过的日志。 */
export function DisclosureTools({ view, notices }: { view: MatchView; notices: DisclosureEvent[] }) {
  const info = view.disclosures;
  return (
    <div className="disclosure-tools">
      {info?.active_facedown_view && (
        <span className="chip chip--energy">
          {info.viewer_seat === view.viewer_seat ? '本回合可查看对手盖伏牌' : '对手本回合可查看我方盖伏牌'}
        </span>
      )}
      <details className="disclosure-log" onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false;
      }}>
        <summary className="btn btn--sm">对局日志</summary>
        <ol tabIndex={0} aria-label="最近对局日志">
          {!view.log.length && <li>暂无记录</li>}
          {[...view.log].reverse().map((row, index) => (
            <li key={index}>
              <small>第 {row.turn} 回合 · 第 {row.step} 步 · {row.actor}</small>
              {row.text}
            </li>
          ))}
        </ol>
      </details>
      {notices.length > 0 && (
        <div className="disclosure-toast" role="status">
          {notices.map((e) => <div key={e.seq}>{e.summary_zh}</div>)}
        </div>
      )}
    </div>
  );
}

/** 检视和洞察的候选有实体引用，原有快捷按钮不会显示。只绑定本次选票给出的牌。 */
export function DeckChoices({ view, common }: { view: MatchView; common: TableCommonProps }) {
  const cards = new Map<number, Card>();
  for (const candidate of view.ballot?.candidates ?? []) {
    for (const ref of [candidate.subject, candidate.target]) {
      if (ref?.card_id && ref.handle != null && ref.zone?.endsWith(' deck')) {
        cards.set(ref.handle, { ...ref, card_id: ref.card_id, controller: null });
      }
    }
  }
  if (!cards.size) return null;
  return (
    <div className="deck-choices">
      <span>检视牌库</span>
      {[...cards.values()].map((card) => (
        <CardView key={card.handle} card={card} catalog={common.catalog} size="md" {...cardBindings(common, card)} />
      ))}
    </div>
  );
}
