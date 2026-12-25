import type { ConfigAgent, ConfigDeck } from '../api/types';

export const M1_MODEL_ID = 'v4_M1_star_pureB';
export const M1_SEARCH_HINT = '在主行动、交锋/连锁响应、赛点或高危局面动态启用多世界搜索；标准搜索 2 世界各 8 次，深度搜索 4 世界各 16 次，闭表对局按公开信息后验采样多世界。其余低风险步骤直选。';

const KNOWN_PRIMARY_IDS = new Set([M1_MODEL_ID, 'v4_nemesis_v2_u13723']);

/** 判断是否为工作台主推推理模型（兼容动态 `config.default_model` 与保留的历史基线）。 */
export function isM1Agent(
  agent: Pick<ConfigAgent, 'id' | 'budgets'> | string | undefined,
  defaultModel?: string,
): boolean {
  const id = typeof agent === 'string' ? agent : agent?.id;
  if (!id) return false;
  if (KNOWN_PRIMARY_IDS.has(id)) return true;
  return Boolean(defaultModel && id === defaultModel);
}

/** 手动指定优先，只对当前主推理模型应用所持卡组的推荐档位。 */
export function deckBudget(
  agent: Pick<ConfigAgent, 'id' | 'budgets'> | undefined,
  deck: Pick<ConfigDeck, 'recommended_budget'> | undefined,
  chosen = '',
  defaultModel?: string,
) {
  const budgets = agent?.budgets ?? [];
  const recommended = isM1Agent(agent, defaultModel)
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

export function budgetName(id: string, modelId: string, defaultModel?: string): string {
  if (id === 'step_greedy' && isM1Agent(modelId, defaultModel)) return '直选';
  return MODE_NAMES[id] ?? id;
}
