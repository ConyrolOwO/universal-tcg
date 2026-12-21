import type { CSSProperties } from "react";
import { Anvil, Bolt, Diamond, Droplet, Eye, Flame, Leaf, Moon, Package, Sparkle, Tornado, Zap } from "lucide-react";
import type { Card } from "../../core/session";

const palette = {
  草: ["#9deb6d", "#136b41", Leaf],
  水: ["#71ddff", "#1553b6", Droplet],
  火: ["#ff9361", "#b32439", Flame],
  雷: ["#ffe169", "#c77310", Zap],
  超: ["#e6a3ff", "#783cb2", Eye],
  斗: ["#ffad72", "#9d422e", Anvil],
  恶: ["#85e0d7", "#194150", Moon],
  钢: ["#d3e1ed", "#445879", Bolt],
  龙: ["#e1ef67", "#807531", Tornado],
  无: ["#efeafa", "#646e8c", Sparkle],
  训练家: ["#a6bfff", "#393f9a", Package],
  特殊: ["#b1f3ff", "#186b89", Diamond],
} as const;

const styleFor = (element: string) => palette[element as keyof typeof palette] || palette["特殊"];
const tint = (element: string) => {
  const [light, dark] = styleFor(element);
  return { "--light": light, "--dark": dark } as CSSProperties;
};

export function Mark({ value }: { value: string }) {
  const Glyph = styleFor(value)[2];
  return <i title={value} className="mark" style={tint(value)}><Glyph aria-label={value} /></i>;
}

export function Emblem() {
  return <svg className="emblem" viewBox="0 0 48 48" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="4">
    <path d="M6 36 21 6h12L18 36zM43 12 28 42H16l15-30z" strokeLinejoin="round"/>
    <path d="M4 24h40" strokeWidth="3"/>
    <circle cx="24" cy="24" r="5" fill="currentColor"/>
  </svg>;
}

export function CardBack() {
  return <span className="back" aria-hidden="true"><Emblem /></span>;
}

function category(card: Card) {
  if (card.subtype === "special_energy") return card.ace ? "ACE SPEC" : "特殊能量";
  if (card.subtype === "stadium") return "竞技场";
  if (card.subtype === "basic_energy") return "基本能量";
  return card.stage || (card.subtype === "supporter" ? "支援者" : card.subtype === "item" ? "物品" : card.subtype === "tool" ? "宝可梦道具" :
    ({ trainer: "训练家", pokemon: "宝可梦", energy: "能量" })[card.kind]);
}

export function CardFace({ card }: { card: Card }) {
  const element = card.kind === "trainer" ? "训练家" : card.element;
  const Glyph = styleFor(element)[2];
  return <span className={"face " + card.kind} style={tint(element)}>
    <span className="top-edge"><span>{category(card)}</span>
      {card.hp > 0 && <b>HP {Math.max(0, card.hp - card.damage)}</b>}
    </span>
    <span className="art" aria-hidden="true">
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="scene">
        <circle cx="50" cy="49" r="39" stroke="currentColor" fill="none" strokeDasharray="1 2"/>
        <path d="M0 37 33 4M0 45 41 4M68 95l32-32M76 95l24-24" stroke="currentColor" strokeWidth="2" />
        <path d="M0 91 35 56 49 70 66 53 100 87v15H0Z" fill="var(--dark)" fillOpacity=".4"/>
        <path d="M0 78 19 60 46 87 53 81 63 91 86 68 100 82v20H0Z" fill="var(--dark)" fillOpacity=".9"/>
      </svg>
      <Glyph strokeWidth={2.4} className="glyph"/>
    </span>
    <span className="face-name">{card.name}</span>
    <span className="card-footer">
      {card.kind === "pokemon" ? <>{card.attacks[0]?.name}<b>{card.attacks[0]?.damage}</b>
      </> : <>{card.kind === "energy" ? "ENERGY" : "TRAINER"}</>}
    </span>
    {!!card.under?.length && <span className="evolution">+{card.under.length}</span>}
  </span>;
}

export function Detail({ card, prints = false }: { card: Card; prints?: boolean }) {
  return <div className="detail">
    <header><Mark value={card.kind === "trainer" ? "训练家" : card.element}/><strong>{card.name}</strong>
      {card.hp > 0 && <b>HP {Math.max(0, card.hp - card.damage)} / {card.hp}</b>}
    </header>
    <small>{[card.mark, card.key, category(card), ...(card.tags || []).filter(t => t !== category(card)), card.weakness && "弱点 " + card.weakness,
      card.resistance && "抵抗 " + card.resistance, card.hp > 0 && (card.cannotRetreat ? "无法撤退" : "撤退 " + card.retreat)].filter(Boolean).join(" · ")}</small>
    {!!card.under?.length && <p>进化自 {card.under.join(" → ")}</p>}
    {card.ability && <p>特性 · {card.ability}</p>}
    {(card.tools || (card.tool ? [card.tool] : [])).map(t => <details key={t.id}><summary>道具 · {t.name}</summary><p>{t.text}</p></details>)}
    {!!card.status?.length && <p>状态 {card.status.join(" · ")}</p>}
    {!!card.energy.length && <div className="energy-row">附能 {card.energy.map((value, i) =>
      value.length > 1 ? <span key={i}>{value}</span> : <Mark value={value} key={i}/>)}</div>}
    {card.attacks.map(({ name, cost, damage }, i) => <div key={i} className="attack">
      {cost.map((value, j) => <Mark value={value} key={j}/>)}
      <span>{name}</span><b>{damage}</b>
    </div>)}
    {card.text && <p>{card.text}</p>}
    {prints && !!card.prints?.length && <details>
      <summary>印刷编号 · {card.prints.length}</summary>
      <small>{card.prints.join(" · ")}</small>
    </details>}
  </div>;
}
