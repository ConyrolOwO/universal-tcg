import type { ConfigAgent, ConfigDeck } from '../api/types';

export const M1_MODEL_ID = 'v4_M1_star_pureB';
export const M1_SEARCH_HINT = '主行动可结束回合且有出牌、移动等选择时才搜索。标准搜索在 2 个世界各模拟 8 次，深度搜索在 4 个世界各模拟 16 次。其余步骤直选。自定义牌组不公开牌表，仅支持直选。';

/** 手动指定优先，只对 M1 应用当前 AI 所持卡组的推荐档位。 */
export function deckBudget(
  agent: Pick<ConfigAgent, 'id' | 'budgets'> | undefined,
  deck: Pick<ConfigDeck, 'recommended_budget'> | undefined,
  chosen = '',
) {
  const budgets = agent?.budgets ?? [];
  const recommended = agent?.id === M1_MODEL_ID
    ? (budgets.find((budget) => budget.id === deck?.recommended_budget)
      ?? budgets.find((budget) => budget.id === 'm1_standard'))?.id
    : undefined;
  const manual = budgets.find((budget) => budget.id === chosen);
  const selected = manual
    ?? budgets.find((budget) => budget.id === recommended)
    ?? budgets[0];
  return { id: selected?.id ?? '', recommended, manual: manual?.id };
}

/** 教练自动快评独立使用直选。 */
export function quickBudget(agent?: Pick<ConfigAgent, 'budgets'>) {
  const budgets = agent?.budgets ?? [];
  return budgets.find((budget) => budget.id === 'step_greedy')
    ?? budgets.find((budget) => !budget.capabilities.includes('mcts'));
}

const MODE_NAMES: Record<string, string> = {
  m1_standard: '标准搜索',
  m1_deep: '深度搜索',
  none: '纯网快评',
  'pure-net': '纯网快评',
  step_greedy: '逐步贪心',
  forced: '唯一动作',
  legal_fallback: '仅合法动作',
};

export function budgetName(id: string, modelId: string): string {
  if (id === 'step_greedy' && modelId === M1_MODEL_ID) return '直选';
  return MODE_NAMES[id] ?? id;
}
