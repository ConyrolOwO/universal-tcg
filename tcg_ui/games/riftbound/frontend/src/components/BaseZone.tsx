import type { Card } from '../api/types';
import { ZoneTitle, type TableCommonProps } from './props';
import { LooseGear, UnitStack, splitUnitsAndGear } from './UnitStack';

/** 基地区：席位自己的基地单位（装备压在单位下面）。 */
export function BaseZone({
  zoneId,
  label,
  cards,
  common,
}: {
  zoneId: number;
  label: string;
  cards: Card[];
  common: TableCommonProps;
}) {
  const targeted = common.targetZoneIds.has(zoneId);
  const { units, gears, attached } = splitUnitsAndGear(cards);
  const owned = new Set<number>();
  for (const list of attached.values()) {
    for (const gear of list) {
      if (gear.handle != null) {
        owned.add(gear.handle);
      }
    }
  }
  const loose = gears.filter((gear) => gear.handle == null || !owned.has(gear.handle));
  return (
    <div
      className={'zone base' + (targeted ? ' zone--target' : '')}
      data-zone-id={zoneId}
      onClick={() => common.onZoneClick(zoneId)}
    >
      <ZoneTitle>{label}</ZoneTitle>
      {cards.length > 0 ? (
        <div className="base__cards">
          {units.map((unit, index) => (
            <UnitStack
              key={unit.handle ?? `base-${index}`}
              unit={unit}
              gears={attached.get(unit.handle ?? -1) ?? []}
              common={common}
            />
          ))}
          {loose.map((gear, index) => (
            <LooseGear key={gear.handle ?? `loose-${index}`} gear={gear} common={common} />
          ))}
        </div>
      ) : (
        <div className="base__empty">空</div>
      )}
    </div>
  );
}
