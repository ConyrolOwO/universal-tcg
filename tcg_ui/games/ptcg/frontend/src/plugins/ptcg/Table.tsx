import type { ReactNode } from "react";
import { Archive, Landmark, Layers3, Trophy } from "lucide-react";
import { seatName, type Card, type Choice, type Seat, type State } from "../../core/session";
import { CardBack, CardFace, Mark } from "./Cards";

type TableProps = {
  state: State;
  focus?: Card;
  selection: Set<number>;
  select: (choice: Choice) => void;
  inspect: (card: Card) => void;
  onDiscard: (seat: Seat) => void;
};

function Tracks() {
  return <svg className="tracks" viewBox="0 0 1000 650" preserveAspectRatio="none" fill="none" aria-hidden="true">
    <defs>
      <g id="rail" stroke="currentColor">
        <path strokeWidth="3" d="M-20 88H125l75 75v55l72 72h115l35 35h156l35-35h115l72-72v-55l75-75h143"/>
        <path strokeWidth="2" d="M-20 101H121l66 66v55l81 81h115l35 35h164l35-35h115l81-81v-55l66-66h139"/>
        {[125,875].map((x) => <circle key={x} cx={x} cy="88" r="7" fill="#0d1b33" strokeWidth="3"/>)}
        {[272,728].map((x) => <circle key={x} cx={x} cy="294" r="7" fill="#0d1b33" strokeWidth="3"/>)}
        <path strokeWidth="2" d="M-20 40H145l90 90h119l105 105h82l105-105h119l90-90h165" strokeDasharray="4 6"/>
      </g>
    </defs>
    <use href="#rail"/><use href="#rail" transform="rotate(180 500 325)" />
  </svg>;
}

function Slot({ children, index }: { children?: ReactNode; index?: number }) {
  return <div className={"slot" + (children ? " filled" : "")}>
    {children || (index == null ? "战斗场" : String(index + 1).padStart(2, "0"))}
  </div>;
}

export function Table({ state, focus, selection, select, inspect, onDiscard }: TableProps) {
  const local = state.seat;
  const remote = (1 - local) as Seat;
  const { options } = state;
  const choosingFirst = options[0]?.kind === "FirstPlayer";
  const venue = state.players[local].stadium || state.players[remote].stadium;
  const usable = options.some(o => o.kind === "UseStadium" && o.subject === venue?.id);

  function renderCard(card: Card) {
    const sources = options.filter(o => o.subject === card.id);
    const targets = focus && focus.id !== card.id ? options.filter(o => o.subject === focus.id && o.target === card.id) : [];
    const selected = sources.some(o => selection.has(o.index));
    const chosen = selected || focus?.id === card.id;
    const intent = targets.length ? " target" : sources.length ? " playable" : "";
    const click = () => targets.length === 1 ? select(targets[0]) : inspect(card);
    return <button type="button" key={card.id} onClick={click} aria-pressed={chosen}
      title={targets[0]?.label || card.name} aria-label={card.name}
      className={"table-card" + intent + (chosen ? " chosen" : "")}>
      <CardFace card={card}/>
      {card.tool && <span className="tool-badge" title={card.tools?.map(t => t.name).join(" · ") || card.tool.name}>{(card.tools?.length || 1) > 1 ? card.tools?.length : "具"}</span>}
      {card.damage > 0 && <span className="damage">{card.damage}</span>}
      {card.energy.length > 0 && <span className="attached">
        {card.energy.slice(0, 4).map((element, i) => <Mark key={i} value={element}/>)}
        {card.energy.length > 4 && <b>+{card.energy.length - 4}</b>}
      </span>}
      {!!card.status?.length && <span className="status">{card.status.join(" · ")}</span>}
      {selected && <span className="checked">✓</span>}
    </button>;
  }

  function side(seat: Seat) {
    const { bench, active, deck, discard, prizes, handCount, activeCount, benchCount } = state.players[seat];
    const mine = seat === local;
    return <section aria-label={seatName(seat)} className={mine ? "side home" : "side away"}>
      <div className="identity">
        <strong className="avatar">{seat ? "B" : "A"}</strong>
        <span><strong>{seatName(seat)}</strong><small>{mine ? "我方" : "对手"} · 手牌 {handCount}</small></span>
      </div>
      {!mine && <div className="hidden-hand">
        {Array.from({ length: Math.min(9, handCount) }, (_, i) => <CardBack key={i}/>)}
      </div>}
      <div className="prizes">
        <span className="zone-label"><Trophy/>奖赏 <b>{prizes}</b></span>
        <div className="prize-grid">
          {Array.from({ length: 6 }, (_, i) => {
            const option = mine && options.find(o => o.kind === "TakePrize" && o.aux === i);
            const name = state.players[seat].shownPrizes?.[i];
            const face = name ? <span className="shown-prize" title={name}>{name}</span> : <CardBack/>;
            return option ? <button key={i} aria-label={option.label}
              className={selection.has(option.index) ? "chosen" : "playable"} onClick={() => select(option)}>
              {face}
            </button> : <div key={i}>{i < prizes && face}</div>;
          })}
        </div>
      </div>
      <div className="piles">
        <div><div className="pile">{deck > 0 && <CardBack/>}</div>
          <span className="zone-label"><Layers3/>牌库 <b>{deck}</b></span>
        </div>
        <button disabled={discard.length === 0} onClick={() => onDiscard(seat)}>
          <div className="pile">{discard.length > 0 ? <CardFace card={discard[discard.length - 1]}/> : <Archive/>}</div>
          <span className="zone-label">弃牌 <b>{discard.length}</b></span>
        </button>
      </div>
      <div className={"bench" + (Math.max(state.players[seat].benchLimit ?? 5, bench.length) > 5 ? " expanded" : "")} aria-label="备战区">
        {Array.from({ length: Math.max(state.players[seat].benchLimit ?? 5, bench.length) }, (_, i) =>
          <Slot key={i} index={i}>{bench[i] ? renderCard(bench[i]) : i < (benchCount ?? 0) && <CardBack/>}</Slot>)}
      </div>
      <div className="active">
        <Slot>{active ? renderCard(active) : !!activeCount && <CardBack/>}</Slot>
        {active && <div className="hp">
          <span>{active.name}</span>
          <b>{Math.max(0, active.hp - active.damage)}<small> / {active.hp} HP</small></b>
          <meter value={Math.max(0, active.hp - active.damage)} max={active.hp}
            low={active.hp * .25} high={active.hp * .55} optimum={active.hp} aria-label="剩余 HP"/>
        </div>}
      </div>
    </section>;
  }

  return <div className="table">
    <div className="field">
      <Tracks/>
      {side(remote)}
      <div className="axis"><b>{state.reason ? "已结束" : !state.turn ? "开局准备" :
        state.activePlayer === local ? "你的回合" : "对方回合"}</b></div>
      {side(local)}
      {venue && <button type="button" className={"stadium" + (usable ? " playable" : "")} aria-label={"查看竞技场 " + venue.name}
        aria-pressed={focus?.id === venue.id} onClick={() => inspect(venue)}>
        <Landmark/><span>{venue.name}</span>
      </button>}
      {choosingFirst && <section className="opening">
        <svg viewBox="0 0 420 230" className="platform" preserveAspectRatio="none" aria-hidden="true" fill="none">
          <defs>
            <g id="platform-rail">
              <path d="M-10 18H67L151 102H194M-10 133H32L79 86H116" stroke="#73afff" strokeWidth="3"/>
              <path d="M-10 26H64L148 110H194M-10 141H35L82 94H122" stroke="#477ac1" strokeWidth="2"/>
              <path d="M-10 78H47L61 64" stroke="#488ce8" strokeDasharray="3 3" strokeWidth="2"/>
              <circle cx="67" cy="18" r="5" fill="#2356a0" stroke="#c5e9ff" strokeWidth="2"/>
              <circle cx="32" cy="133" r="5" fill="#2356a0" stroke="#c5e9ff" strokeWidth="2"/>
            </g>
          </defs>
          <use href="#platform-rail"/><use href="#platform-rail" transform="translate(420 0) scale(-1 1)"/>
        </svg>
        <div className="token">{local ? "B" : "A"}</div>
        <h2>{seatName(local)}赢得掷币</h2>
        <p>本局由你选择先攻或后攻</p>
        <div className="start-actions">{options.map(o => <button className={o.aux === local ? "primary" : "choice"}
          key={o.index} onClick={() => select(o)}>{o.label}</button>)}</div>
      </section>}
    </div>
    <div className="tray">
      <div role="status">{seatName(local)} · {state.phase}
        {focus && !state.reason && "  /  " + focus.name}
        {focus && options.some(o => o.subject === focus.id && o.target && o.target !== focus.id) && "  /  点选目标"}
      </div>
      <div className="hand" aria-label="我的手牌">{state.players[local].hand.map(renderCard)}
        {choosingFirst ? <div className="deal" aria-label="起始手牌 7 张">
          {Array.from({ length: 7 }, (_, i) => <CardBack key={i}/>)}
        </div> : !state.players[local].hand.length && <span className="empty">{state.reason || "暂无手牌"}</span>}
      </div>
    </div>
  </div>;
}
