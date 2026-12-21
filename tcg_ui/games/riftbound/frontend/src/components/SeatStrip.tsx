import { CardView, cardBindings } from './CardView';
import type { Card, Disclosures, SeatView } from '../api/types';
import { budgetName } from '../lib/searchBudget';
import type { TableCommonProps } from './props';

/** 空白牌背。 */
function backCard(): Card {
  return { handle: -1, back: true, name: '', card_id: '', controller: null };
}

/** 席位信息条。可交互手牌只取当前视图，快照只提供回看入口。 */
export function SeatStrip({
  seat,
  side,
  common,
  disclosures,
  onDeck,
  onSnapshot,
}: {
  seat: SeatView;
  side: 'self' | 'opp';
  common: TableCommonProps;
  disclosures?: Disclosures;
  onDeck: (seat: number) => void;
  onSnapshot: (seq: number) => void;
}) {
  const runes = seat.runes;
  const legend = seat.legend ?? [];
  const champion = seat.champion ?? [];
  const discard = seat.discard ?? [];
  const banish = seat.banish ?? [];
  const handCount = seat.hand?.count ?? 0;
  const visible = seat.hand.revealed_cards ?? [];
  const snapshot = disclosures?.latest_opp_hand_reveal;
  const known = disclosures?.known_deck_positions.filter((card) => card.seat === seat.seat) ?? [];
  const agentName = seat.agent?.name ?? seat.agent?.id ?? '';
  const budget = seat.agent?.budget ?? '';
  const power = Object.entries(runes?.power ?? {});
  const discardTitle = side === 'self' ? '我方弃牌堆' : '对手弃牌堆';
  const banishTitle = side === 'self' ? '我方放逐堆' : '对手放逐堆';

  return (
    <div className={'strip strip--' + side}>
      <div className="strip__id">
        <span className="strip__name" title={seat.name}>{seat.name}</span>
        {agentName && agentName !== seat.name ? <span className="strip__agent">{agentName}</span> : null}
        {budget ? <span className="chip chip--muted">档位 {budgetName(budget, seat.agent.id)}</span> : null}
        <span className="strip__deck" title={seat.deck?.name}>{seat.deck?.name}</span>
      </div>

      <div className="strip__cards">
        {legend.map((card, index) => (
          <CardView
            key={card.handle ?? 'legend-' + index}
            card={card}
            catalog={common.catalog}
            size="sm"
            {...cardBindings(common, card)}
          />
        ))}
        {champion.map((card, index) => (
          <CardView
            key={card.handle ?? 'champion-' + index}
            card={card}
            catalog={common.catalog}
            size="sm"
            {...cardBindings(common, card)}
          />
        ))}
      </div>

      <div className="strip__runes">
        <span className="chip chip--energy">能量 {runes?.energy ?? 0}</span>
        <span className="chip">
          符文 {runes?.ready ?? 0} / {runes?.total ?? 0}
        </span>
        {power.map(([domain, count]) => (
          <span className="chip chip--power" key={domain}>
            {domain} {count}
          </span>
        ))}
        {(runes?.wild ?? 0) > 0 ? <span className="chip chip--power">任意 {runes?.wild}</span> : null}
      </div>

      <div className="strip__piles">
        {known.length ? (
          <button
            type="button"
            className="strip__pile strip__pile--link strip__pile--known"
            title={`查看牌库中已知的 ${known.length} 张牌及位置`}
            onClick={() => onDeck(seat.seat)}
          >
            牌库 {seat.deck_count} · 已知 {known.length}
          </button>
        ) : <span className="strip__pile">牌库 {seat.deck_count ?? 0}</span>}
        <span className="strip__pile">符库 {runes?.rune_deck_count ?? 0}</span>
        {side === 'opp' && visible.length > 0 && (
          <span className="strip__tally" title={`手牌共 ${handCount} 张，当前可见 ${visible.length} 张`}>
            可见 {visible.length}/{handCount}
          </span>
        )}
        <button
          type="button"
          className="strip__pile strip__pile--link"
          title={discardTitle}
          onClick={() => common.onOpenZone(discardTitle, discard)}
        >
          弃牌 {discard.length}
        </button>
        {banish.length > 0 ? (
          <button
            type="button"
            className="strip__pile strip__pile--link"
            title={banishTitle}
            onClick={() => common.onOpenZone(banishTitle, banish)}
          >
            放逐 {banish.length}
          </button>
        ) : null}
      </div>

      {snapshot?.player === seat.seat ? (
        <button
          type="button"
          className="btn btn--sm strip__snapshot"
          title="展示时刻的快照，后续抽牌或打牌可能改变手牌"
          onClick={() => onSnapshot(snapshot.seq)}
        >
          查看上次展示
          <span>{snapshot.cards.length} 张快照</span>
        </button>
      ) : null}
      {side === 'opp' && handCount > 0 ? (
        <div
          className={'strip__hand' + (visible.length ? ' strip__hand--visible' : '')}
          title={`对手手牌 ${handCount} 张 · 可见 ${visible.length} 张`}
        >
          {visible.map((card) => (
            <CardView
              key={card.handle}
              card={card}
              catalog={common.catalog}
              size="xs"
              {...cardBindings(common, card)}
            />
          ))}
          {Array.from({ length: Math.max(0, handCount - visible.length) }, (_, index) => (
            <CardView key={'hand-' + index} card={backCard()} catalog={common.catalog} size="sm" />
          ))}
        </div>
      ) : null}
    </div>
  );
}
