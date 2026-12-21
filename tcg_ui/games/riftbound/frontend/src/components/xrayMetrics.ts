import type { WinratePoint } from '../api/types';

export function pct(value: number | null | undefined): string {
  return value == null ? '—' : `${(value * 100).toFixed(1)}%`;
}

export function pp(value: number | null | undefined): string {
  if (value == null) return '—';
  const rounded = Math.round(value * 1000) / 10;
  return `${rounded > 0 ? '+' : ''}${rounded.toFixed(1)} pp`;
}

export function tone(value: number | null | undefined): string {
  if (value == null || Math.abs(value) < 0.0005) return '';
  return value > 0 ? 'xr-up' : 'xr-down';
}

export function turningPoint(delta: number | null): boolean {
  return delta != null && Math.abs(delta) > 0.1 + Number.EPSILON;
}

export function toViewer(value: number | null, seat: number, viewer: number): number | null {
  return value == null ? null : seat === viewer ? value : 1 - value;
}

/** 曲线始终从同一席位读取。纯网的连续变化与同一步的搜索修正分开计算。 */
export function timeline(points: WinratePoint[], viewer: number) {
  const ordered = [...new Map(points.map((point) => [point.step, point])).values()]
    .sort((a, b) => a.step - b.step);
  return ordered.map((point, i) => {
    const pub = toViewer(point.public_winrate_actor, point.seat, viewer);
    const q = toViewer(point.search_winrate_actor, point.seat, viewer);
    const previous = ordered[i - 1];
    const comparable = previous && point.model_id && previous.model_id === point.model_id;
    const lastPub = comparable ? toViewer(previous.public_winrate_actor, previous.seat, viewer) : null;
    const lastQ = comparable && point.budget_id === previous.budget_id
      ? toViewer(previous.search_winrate_actor, previous.seat, viewer) : null;
    const delta = pub != null && lastPub != null ? pub - lastPub : null;
    const qDelta = q != null && lastQ != null ? q - lastQ : null;
    return { ...point, pub, q, delta, qDelta };
  });
}
