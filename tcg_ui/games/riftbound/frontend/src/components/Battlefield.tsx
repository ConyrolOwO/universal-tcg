import { CardView, cardBindings } from './CardView';
import type { BattlefieldView, Card } from '../api/types';
import type { TableCommonProps } from './props';
import { LooseGear, UnitStack, splitUnitsAndGear } from './UnitStack';

const NO_HANDLE = -1;

/** 战场：战场牌 + 占领归属 + 上下两行单位（装备压在单位下面）。 */
export function Battlefield({
  bf,
  showdownZoneId,
  common,
}: {
  bf: BattlefieldView;
  showdownZoneId: number | null;
  common: TableCommonProps;
}) {
  const ownerKind =
    bf.controller == null ? 'neutral' : bf.controller === common.viewerSeat ? 'self' : 'opp';
  const ownerLabel = ownerKind === 'self' ? '我方占领' : ownerKind === 'opp' ? '对手占领' : '中立';
  const battlefieldCard = bf.card;
  const { units: bodies, gears, attached } = splitUnitsAndGear(bf.units ?? []);
  const selfUnits = bodies.filter((card) => card.controller === common.viewerSeat);
  const oppUnits = bodies.filter((card) => card.controller !== common.viewerSeat);
  const owned = new Set<number>();
  for (const list of attached.values()) {
    for (const gear of list) {
      if (gear.handle != null) {
        owned.add(gear.handle);
      }
    }
  }
  const loose = gears.filter((gear) => gear.handle == null || !owned.has(gear.handle));
  const looseSelf = loose.filter((gear) => gear.controller === common.viewerSeat);
  const looseOpp = loose.filter((gear) => gear.controller !== common.viewerSeat);
  const hidden = bf.hidden ?? [];
  const hiddenSelf = hidden.filter((card) => card.controller === common.viewerSeat);
  const hiddenOpp = hidden.filter((card) => card.controller !== common.viewerSeat);
  const targeted = common.targetZoneIds.has(bf.zone_id);
  const showdown = showdownZoneId === bf.zone_id;

  const renderUnit = (card: Card) => (
    <div className="bf__unit" key={card.handle ?? card.card_id}>
      <UnitStack unit={card} gears={attached.get(card.handle ?? NO_HANDLE) ?? []} common={common} />
    </div>
  );

  const renderHidden = (cards: Card[]) => cards.length > 0 && (
    <div className="bf__hidden">
      {cards.map((card, index) => (
        <CardView
          key={card.handle ?? 'hidden-' + index}
          card={card}
          catalog={common.catalog}
          size="sm"
          {...(card.back ? {} : cardBindings(common, card))}
        />
      ))}
    </div>
  );

  return (
    <div
      className={
        'bf bf--' + ownerKind + (targeted ? ' zone--target' : '') + (showdown ? ' bf--showdown' : '')
      }
      data-zone-id={bf.zone_id}
      onClick={() => common.onZoneClick(bf.zone_id)}
    >
      <div className="bf__head">
        <span
          className="bf__name"
          onPointerEnter={(event) => common.onPreview(battlefieldCard, event.clientX, event.clientY)}
          onPointerMove={(event) => common.onPreview(battlefieldCard, event.clientX, event.clientY)}
          onPointerLeave={common.onPreviewEnd}
        >
          {battlefieldCard.name}
        </span>
        <span className={'bf__owner bf__owner--' + ownerKind}>{ownerLabel}</span>
        <span className="bf__score">
          <span
            className={(bf.scored?.[0] ?? false) ? 'bf__mark bf__mark--on' : 'bf__mark'}
            title="席 0 得分"
          />
          <span
            className={(bf.scored?.[1] ?? false) ? 'bf__mark bf__mark--on' : 'bf__mark'}
            title="席 1 得分"
          />
        </span>
      </div>

      <div className="bf__body">
        <div className="bf__row bf__row--opp">
          {oppUnits.length > 0 || looseOpp.length > 0 ? (
            <>
              {oppUnits.map((card) => renderUnit(card))}
              {looseOpp.map((gear) => (
                <LooseGear key={gear.handle ?? gear.card_id} gear={gear} common={common} />
              ))}
            </>
          ) : !hiddenOpp.length && (
            <span className="bf__empty">无</span>
          )}
          {renderHidden(hiddenOpp)}
        </div>
        <div className="bf__divider" />
        <div className="bf__row bf__row--self">
          {selfUnits.length > 0 || looseSelf.length > 0 ? (
            <>
              {selfUnits.map((card) => renderUnit(card))}
              {looseSelf.map((gear) => (
                <LooseGear key={gear.handle ?? gear.card_id} gear={gear} common={common} />
              ))}
            </>
          ) : !hiddenSelf.length && (
            <span className="bf__empty">无</span>
          )}
          {renderHidden(hiddenSelf)}
        </div>
      </div>
    </div>
  );
}
