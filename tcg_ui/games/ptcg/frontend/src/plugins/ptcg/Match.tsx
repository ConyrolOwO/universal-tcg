import { choiceHint } from "../../../../../../common/contracts/session";
import { choiceSchema } from "../../plugin";
import { useState } from "react";
import { ArrowRight, BookOpenText, Check, ChevronRight, CircleDot, Flame, GitPullRequestArrow, History, PanelRightClose, PanelRightOpen, Trophy, UserRound, X, Zap } from "lucide-react";
import { Dialog } from "../../core/Dialog";
import { seatName, type Seat, type State, type Card, type Choice } from "../../core/session";
import { Detail, Mark } from "./Cards";
import { Table } from "./Table";

function Log({ lines }: { lines: string[] }) {
  return <ol className="log">
    {lines.slice().reverse().map((entry, i) => <li key={lines.length - i}>{entry}</li>)}
    {!lines.length && <li>等待对战开始</li>}
  </ol>;
}

function Discard({ cards }: { cards: Card[] }) {
  const [selected, setSelected] = useState(cards[cards.length - 1]);
  return <>
    <Detail card={selected}/>
    <div className="discard-list">
      {cards.slice().reverse().map((card) => <button key={card.id} onClick={() => setSelected(card)}
        aria-pressed={selected.id === card.id}>{card.name}</button>)}
    </div>
  </>;
}

function Phase({ state }: { state: State }) {
  const current = state.players[state.seat];
  return <div className="phase">
    <header>
      <span className="round">{String(state.turn).padStart(2, "0")}</span>
      <div><small>{state.turn ? seatName(state.activePlayer) + " 的回合" : "开局准备"}</small>
        <h2>{state.phase}</h2></div>
    </header>
    {state.turn > 0 && state.seat === state.activePlayer && <div className="allowances">
      <span className={current.attached ? "used" : ""}><Zap/>{current.attached ? "已附能" : "附能"}</span>
      <span className={current.retreated ? "used" : ""}><GitPullRequestArrow/>{current.retreated ? "已撤退" : "撤退"}</span>
      <span className={current.supported ? "used" : ""}><UserRound/>{current.supported ? "已用支援" : "支援者"}</span>
    </div>}
  </div>;
}

type Props = {
  state: State;
  answer: (indices: number[]) => void;
  newMatch: () => void;
};

export function Match({ state, answer, newMatch }: Props) {
  const [focus, setFocus] = useState<Card>();
  const [selection, setSelection] = useState<Set<number>>(new Set());
  const [log, setLog] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [discard, setDiscard] = useState<Seat>();
  const { options } = state;
  const schema = choiceSchema(state);
  const { min, max } = schema;
  const multiple = schema.kind === "Set";
  const valid = min <= selection.size && selection.size <= max;
  const end = options.find(o => o.kind === "EndTurn");
  const choices = options.filter(o => o !== end && (!focus || multiple || o.subject === focus.id));
  const deciding = state.winner == null && !state.reason;

  function select(choice: Choice) {
    if (!multiple) return answer([choice.index]);
    const next = new Set(selection);
    if (!next.delete(choice.index)) {
      if (max === 1) next.clear();
      if (next.size < max) next.add(choice.index);
    }
    setSelection(next);
    setFocus(next.has(choice.index) ? choice.card : undefined);
  }

  function inspect(card: Card) {
    setCollapsed(false);
    const candidates = options.filter(o => o.subject === card.id);
    if (multiple && candidates.length === 1) return select(candidates[0]);
    setFocus(focus?.id === card.id ? undefined : card);
  }

  function control(choice: Choice) {
    const chosen = selection.has(choice.index);
    const Icon = chosen ? Check : choice.kind === "Attack" ? Flame : ChevronRight;
    return <button key={choice.index} className={"choice " + (chosen ? "selected" : "")}
      disabled={!chosen && multiple && max > 1 && selection.size >= max}
      onClick={() => select(choice)}>
      {choice.card && <Mark value={choice.card.element}/>}
      <span>{schema.options[choice.index]}</span>
      <Icon/>
    </button>;
  }

  return <main className={"match" + (collapsed ? " collapsed" : "")}>
    <Table {...{ state, focus, selection, select, inspect }} onDiscard={setDiscard}/>
    <aside className="console">
      <button className="toggle icon" aria-label={collapsed ? "展开侧栏" : "收起侧栏"} onClick={() => setCollapsed(!collapsed)}>
        {collapsed ? <PanelRightOpen/> : <PanelRightClose/>}
      </button>
      <Phase state={state}/>
      {options[0]?.kind === "FirstPlayer" ? <section className="guide">
        <header><CircleDot/><h3>对战准备</h3>
          <button className="icon mobile" aria-label="查看记录" onClick={() => setLog(true)}><History/></button>
        </header>
        <ol className="log">
          <li>{seatName(state.seat)}选择先后攻</li>
          <li>双方各抽 7 张起始手牌</li>
          <li>派出战斗宝可梦并布置备战区</li>
          <li>各放置 6 张奖赏卡</li>
        </ol>
      </section> : deciding ? <section className="actions" aria-label={choiceHint(schema)}>
        <header>
          <CircleDot/><h3>{multiple ? `已选 ${selection.size} / ${min === max ? max : min + "–" + max}` : "可用操作"}</h3>
          {focus && <button aria-label="取消查看" className="icon" onClick={() => setFocus(undefined)}><X/></button>}
          <button className="icon mobile" aria-label="查看记录" onClick={() => setLog(true)}><History/></button>
        </header>
        <div className="scroll" key={focus?.id}>
          {focus && <Detail card={focus}/>}
          {focus && !choices.length && <small>这张卡当前没有可用操作</small>}
          {choices.map(control)}
        </div>
        {multiple && <button className="primary" disabled={!valid} onClick={() => answer(Array.from(selection))}>
          {selection.size === 0 && min === 0 ? "跳过选择" : "确认选择"}<Check/>
        </button>}
        {end && <button className="primary" onClick={() => select(end)}>{end.label}<ArrowRight/></button>}
      </section> : <section className="result">
        <Trophy/><h2>{state.winner != null ? seatName(state.winner) + " 获胜" : "需要加赛"}</h2><p>{state.reason}</p>
        <button className="primary" onClick={newMatch}>再来一局</button>
        <button className="mobile" onClick={() => setLog(true)}>查看记录</button>
      </section>}
      <section className="records">
        <header><BookOpenText/><h3>对战记录</h3><button className="link" onClick={() => setLog(true)}>展开</button></header>
        <Log lines={state.logs}/>
      </section>
    </aside>
    {log && <Dialog title="对战记录" close={() => setLog(false)}><Log lines={state.logs}/></Dialog>}
    {discard != null && <Dialog title={seatName(discard) + " · 弃牌区"} close={() => setDiscard(undefined)}>
      <Discard cards={state.players[discard].discard}/>
    </Dialog>}
  </main>;
}
