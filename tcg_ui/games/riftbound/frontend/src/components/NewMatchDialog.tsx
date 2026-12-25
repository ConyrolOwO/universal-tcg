import { useState } from 'react';

import type { Config, ConfigAgent } from '../api/types';
import { deckBudget, isM1Agent, M1_SEARCH_HINT } from '../lib/searchBudget';

type Mode = 'pve' | 'ai_vs_ai' | 'hotseat';
type FirstSeat = 'random' | '0' | '1';

const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: 'pve', label: '人机实战', hint: '你执一侧，AI 自动应手' },
  { id: 'ai_vs_ai', label: 'AI 观战', hint: '两侧都由 AI 决策' },
  { id: 'hotseat', label: '热座双人', hint: '同机轮流操作两侧' },
];

/** 可供选择的 AI（排除人类占位）。 */
function aiAgents(config: Config): ConfigAgent[] {
  return (config.agents ?? []).filter((agent) => agent.family !== 'human');
}

/** 默认对手：config.default_model 优先，其次第一个就绪的 AI。 */
function defaultAgentId(config: Config, agents: ConfigAgent[]): string {
  const wanted = config.default_model;
  if (wanted && agents.some((agent) => agent.id === wanted && agent.ready)) {
    return wanted;
  }
  const ready = agents.find((agent) => agent.ready);
  return ready?.id ?? agents[0]?.id ?? '';
}

/** 新开对局弹窗：模式、卡组、AI、档位、先手、教练面板。 */
export function NewMatchDialog({
  open,
  config,
  onClose,
  onStart,
}: {
  open: boolean;
  config: Config;
  onClose: () => void;
  onStart: (payload: Record<string, unknown>) => void;
}) {
  const [mode, setMode] = useState<Mode>(() => aiAgents(config).some(a => a.ready) ? 'pve' : 'hotseat');
  const [deck0, setDeck0] = useState('');
  const [deck1, setDeck1] = useState('');
  const [opponent, setOpponent] = useState('');
  const [budget, setBudget] = useState('');
  const [seat0Agent, setSeat0Agent] = useState('');
  const [seat0Search, setSeat0Search] = useState('');
  const [seat1Agent, setSeat1Agent] = useState('');
  const [seat1Search, setSeat1Search] = useState('');
  const [firstSeat, setFirstSeat] = useState<FirstSeat>('random');
  const [xray, setXray] = useState(false);

  if (!open) {
    return null;
  }

  const agents = aiAgents(config);
  const fallbackAgent = defaultAgentId(config, agents);
  const decks = config.decks ?? [];
  const deck0Id = deck0 || decks[0]?.id || '';
  const deck1Id = deck1 || decks[1]?.id || decks[0]?.id || '';
  const opponentId = opponent || fallbackAgent;
  const seat0Id = seat0Agent || fallbackAgent;
  const seat1Id = seat1Agent || fallbackAgent;
  const opponentAgent = agents.find((agent) => agent.id === opponentId);
  const seat0 = agents.find((agent) => agent.id === seat0Id);
  const seat1 = agents.find((agent) => agent.id === seat1Id);
  const deckForSeat0 = decks.find((deck) => deck.id === deck0Id);
  const deckForSeat1 = decks.find((deck) => deck.id === deck1Id);
  const opponentBudget = deckBudget(opponentAgent, deckForSeat1, budget, config.default_model);
  const seat0Budget = deckBudget(seat0, deckForSeat0, seat0Search, config.default_model);
  const seat1Budget = deckBudget(seat1, deckForSeat1, seat1Search, config.default_model);
  const ready = mode === 'hotseat' || (mode === 'pve' ? opponentAgent?.ready : seat0?.ready && seat1?.ready);
  const usesM1 = mode === 'pve' ? isM1Agent(opponentAgent, config.default_model)
    : mode === 'ai_vs_ai' && [seat0, seat1].some((agent) => isM1Agent(agent, config.default_model));

  const firstSeatValue = firstSeat === 'random' ? 'random' : Number(firstSeat);

  const start = (): void => {
    const payload: Record<string, unknown> = {
      mode,
      deck0: deck0Id,
      deck1: deck1Id,
      first_seat: firstSeatValue,
    };
    if (mode === 'pve') {
      payload.opponent = opponentId;
      // 未手选时由服务端按开局时的牌表版本取默认值。
      if (opponentBudget.manual) payload.search_budget = opponentBudget.manual;
      payload.human_seat = 0;
      payload.xray = xray;
      payload.auto_ai = true;
    } else if (mode === 'ai_vs_ai') {
      payload.seat0_agent = seat0Id;
      if (seat0Budget.manual) payload.seat0_search = seat0Budget.manual;
      payload.seat1_agent = seat1Id;
      if (seat1Budget.manual) payload.seat1_search = seat1Budget.manual;
      payload.auto = false;
    }
    onStart(payload);
  };

  const renderAgentSelect = (
    value: string,
    onChange: (value: string) => void,
    label: string,
  ) => (
    <label className="dialog__field">
      <span>{label}</span>
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {agents.map((agent) => (
          <option key={agent.id} value={agent.id} disabled={!agent.ready}>
            {agent.name}
            {agent.ready ? '' : '（未就绪）'}
          </option>
        ))}
      </select>
    </label>
  );

  const renderBudgetSelect = (
    value: ReturnType<typeof deckBudget>,
    onChange: (value: string) => void,
    agent: ConfigAgent | undefined,
    label: string,
  ) => (
    <label className="dialog__field">
      <span>{label}</span>
      <select
        value={value.id}
        onChange={(event) => onChange(event.target.value)}
        disabled={!agent || (agent.budgets ?? []).length === 0}
      >
        {(agent?.budgets ?? []).map((item) => (
          <option key={item.id} value={item.id}>
            {item.name}{item.id === value.recommended ? '（卡组默认）' : ''}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <div className="dialog" role="dialog" aria-modal="true" aria-label="新开对局">
      <div className="dialog__scrim" onClick={onClose} />
      <div className="dialog__panel">
        <div className="dialog__head">
          <span className="dialog__title">新开对局</span>
          <button type="button" className="btn btn--sm" onClick={onClose}>
            关闭
          </button>
        </div>

        <div className="dialog__modes">
          {MODES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={'dialog__mode' + (mode === item.id ? ' dialog__mode--on' : '')}
              onClick={() => setMode(item.id)}
            >
              <span className="dialog__mode-label">{item.label}</span>
              <span className="dialog__mode-hint">{item.hint}</span>
            </button>
          ))}
        </div>

        <div className="dialog__body">
          <div className="dialog__row">
            <label className="dialog__field">
              <span>席 0 卡组</span>
              <select value={deck0Id} onChange={(event) => setDeck0(event.target.value)}>
                {decks.map((deck) => (
                  <option key={deck.id} value={deck.id}>
                    {deck.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="dialog__field">
              <span>席 1 卡组</span>
              <select value={deck1Id} onChange={(event) => setDeck1(event.target.value)}>
                {decks.map((deck) => (
                  <option key={deck.id} value={deck.id}>
                    {deck.name}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {mode === 'pve' ? (
            <>
              <div className="dialog__row">
                {renderAgentSelect(opponentId, setOpponent, '对手 AI')}
                {renderBudgetSelect(opponentBudget, setBudget, opponentAgent, '搜索档位')}
              </div>
              <div className="dialog__row">
                <label className="dialog__field">
                  <span>先手</span>
                  <select
                    value={firstSeat}
                    onChange={(event) => setFirstSeat(event.target.value as FirstSeat)}
                  >
                    <option value="random">随机</option>
                    <option value="0">席 0</option>
                    <option value="1">席 1</option>
                  </select>
                </label>
                <label className="dialog__check">
                  <input
                    type="checkbox"
                    checked={xray}
                    onChange={(event) => setXray(event.target.checked)}
                  />
                  <span>打开教练面板（X-Ray）</span>
                </label>
              </div>
            </>
          ) : null}

          {mode === 'ai_vs_ai' ? (
            <>
              <div className="dialog__row">
                {renderAgentSelect(seat0Id, setSeat0Agent, '席 0 AI')}
                {renderBudgetSelect(seat0Budget, setSeat0Search, seat0, '席 0 档位')}
              </div>
              <div className="dialog__row">
                {renderAgentSelect(seat1Id, setSeat1Agent, '席 1 AI')}
                {renderBudgetSelect(seat1Budget, setSeat1Search, seat1, '席 1 档位')}
              </div>
            </>
          ) : null}
          {usesM1 && (
            <div className="dialog__mode-hint">
              {M1_SEARCH_HINT} <a href="./m1-search.html" target="_blank" rel="noopener noreferrer">分卡组实测 ↗</a>
            </div>
          )}
        </div>

        <div className="dialog__foot">
          <button type="button" className="btn" onClick={onClose}>
            取消
          </button>
          <button
            type="button"
            className="btn btn--primary"
            onClick={start}
            disabled={!ready || deck0Id === '' || deck1Id === ''}
          >
            开始
          </button>
        </div>
      </div>
    </div>
  );
}
