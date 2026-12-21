// node --experimental-strip-types --test scripts/test-xray.ts
import assert from 'node:assert/strict';
import test from 'node:test';
import type { WinratePoint } from '../src/api/types.ts';
import { pct, pp, timeline, turningPoint } from '../src/components/xrayMetrics.ts';
import { budgetName, deckBudget, M1_MODEL_ID, quickBudget } from '../src/lib/searchBudget.ts';

const m1 = {
  id: M1_MODEL_ID,
  budgets: ['step_greedy', 'm1_standard', 'm1_deep'].map((id) => ({
    id, name: id, capabilities: id === 'step_greedy' ? [] : ['mcts'], approx_ms: null,
  })),
};

test('M1 教练只用直选快评，标准与深度搜索手动触发', () => {
  assert.equal(quickBudget({ budgets: [...m1.budgets].reverse() })?.id, 'step_greedy');
  assert.deepEqual(m1.budgets.map(({ id }) => budgetName(id, m1.id)), ['直选', '标准搜索', '深度搜索']);
  assert.equal(budgetName('step_greedy', 'v4_other'), '逐步贪心');
  assert.equal(quickBudget({ budgets: m1.budgets.slice(1) }), undefined);
});

test('各席按所持卡组推荐，手选档在切换卡组后保留', () => {
  const a = { recommended_budget: 'm1_standard' };
  const b = { recommended_budget: 'm1_deep' };
  assert.equal(deckBudget(m1, a).id, 'm1_standard');
  assert.equal(deckBudget(m1, a).manual, undefined);
  assert.equal(deckBudget(m1, a, 'removed').manual, undefined);
  assert.equal(deckBudget(m1, a, 'step_greedy').manual, 'step_greedy');
  assert.equal(deckBudget(m1, b, 'm1_deep').manual, 'm1_deep');
  assert.equal(deckBudget(m1, b).id, 'm1_deep');
  assert.equal(deckBudget(m1, a, 'step_greedy').id, 'step_greedy');
  assert.equal(deckBudget(m1, b, 'step_greedy').id, 'step_greedy');
});

test('M1 无推荐或推荐已下架时使用标准搜索，其他模型保留自身默认档', () => {
  const deck = { recommended_budget: 'm1_deep' };
  assert.equal(deckBudget(m1, undefined).id, 'm1_standard');
  assert.equal(deckBudget(m1, { recommended_budget: 'removed' }).id, 'm1_standard');
  assert.equal(deckBudget(m1, { recommended_budget: 'step_greedy' }).id, 'step_greedy');
  assert.equal(deckBudget(m1, undefined, 'step_greedy').id, 'step_greedy');
  assert.equal(deckBudget({ ...m1, budgets: m1.budgets.slice(0, 1) }, undefined).id, 'step_greedy');
  assert.equal(deckBudget(m1, deck, 'removed').id, 'm1_deep');
  assert.equal(deckBudget({ ...m1, id: 'other' }, deck).id, 'step_greedy');
});

function point(step: number, changes: Partial<WinratePoint> = {}): WinratePoint {
  return {
    step, turn: 1, seat: 0, model_id: 'v4.5', budget_id: 'search',
    action_text: '', winrate_seat0: 0.5, public_winrate_actor: 0.5,
    search_winrate_actor: 0.625, ...changes,
  };
}

test('同一步使用最近一次评估，按步号排序且不修改原始数据', () => {
  const points = [point(2, { search_winrate_actor: null }), point(1), point(2)];
  const rows = timeline(points, 0);
  assert.deepEqual(rows.map(row => row.step), [1, 2]);
  assert.equal(rows[1].q, 0.625);
  assert.deepEqual(points.map(row => row.step), [2, 1, 2]);
});

test('切换行动方时，纯网和搜索都固定在观察席位，差值各自独立', () => {
  const points = [point(1), point(2, { seat: 1, public_winrate_actor: 0.25, search_winrate_actor: 0.5 })];
  const a = timeline(points, 0)[1];
  const b = timeline(points, 1)[1];
  assert.deepEqual([a.pub, a.q, a.delta, a.qDelta], [0.75, 0.5, 0.25, -0.125]);
  assert.deepEqual([b.pub, b.q, b.delta, b.qDelta], [0.25, 0.5, -0.25, 0.125]);
});

test('切换模型时不计算转折，切换搜索预算时只有纯网可比', () => {
  const rows = timeline([
    point(1),
    point(2, { budget_id: 'combo', public_winrate_actor: 0.75 }),
    point(3, { budget_id: 'combo', model_id: 'v3' }),
  ], 0);
  assert.equal(rows[0].delta, null);
  assert.equal(rows[1].delta, 0.25);
  assert.equal(rows[1].qDelta, null);
  assert.equal(rows[2].delta, null);
  assert.equal(rows[2].qDelta, null);
});

test('缺测不插值，真实的 0% 胜率仍可比较', () => {
  const rows = timeline([
    point(1), point(2, { public_winrate_actor: 0, search_winrate_actor: null }),
    point(3, { public_winrate_actor: null, search_winrate_actor: 0 }),
  ], 0);
  assert.equal(rows[1].delta, -0.5);
  assert.equal(rows[1].qDelta, null);
  assert.equal(rows[2].delta, null);
  assert.equal(rows[2].qDelta, null);
  assert.equal(pct(rows[2].pub), '—');
  assert.equal(pct(rows[2].q), '0.0%');
  assert.equal(pp(rows[1].delta), '-50.0 pp');
});

test('仅超过 10 个百分点时标转折，边界不受浮点减法影响', () => {
  assert.equal(turningPoint(null), false);
  assert.equal(turningPoint(0.8 - 0.7), false);
  assert.equal(turningPoint(0.7 - 0.8), false);
  assert.equal(turningPoint(0.10001), true);
  assert.equal(turningPoint(-0.101), true);
});
