import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Minus, Plus, Search } from "lucide-react";
import { Dialog } from "../core/Dialog";
import { seatName, session, type Card, type Decks, type PendingCard, type Seat } from "../core/session";
import { CardFace, Detail } from "../plugins/ptcg/Cards";

const kinds = { pokemon: "宝可梦", trainer: "训练家", item: "物品", supporter: "支援者", tool: "宝可梦道具", stadium: "竞技场", energy: "能量", basic_energy: "基本能量", special_energy: "特殊能量" };
const pageSize = 60;
const draftKey = "tcg-workbench.ptcg.decks.v1";

function readDraft(defaults: Decks, available: Set<string>): Decks {
  try {
    const draft = JSON.parse(localStorage.getItem(draftKey) || "null");
    if (Array.isArray(draft) && draft.length === 2 && draft.every(d =>
      Array.isArray(d) && d.length <= 60 && d.every(k => available.has(k))
    )) return [draft[0], draft[1]];
  } catch { /* A corrupt or unavailable local draft should never prevent play. */ }
  return defaults;
}

export function Workshop({ start }: { start: (decks: Decks) => void }) {
  const [catalog, setCatalog] = useState<Card[]>([]);
  const [pending, setPending] = useState<PendingCard[]>([]);
  const [showPending, setShowPending] = useState(false);
  const [defaults, setDefaults] = useState<Decks>();
  const [decks, setDecks] = useState<Decks>([[], []]);
  const [seat, setSeat] = useState<Seat>(0);
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("");
  const [page, setPage] = useState(0);
  const [focus, setFocus] = useState<Card>();
  const [error, setError] = useState("");
  const [copies, setCopies] = useState<Decks[]>();
  const [saving, setSaving] = useState(true);

  useEffect(() => {
    Promise.all([session.cards(), session.defaults(), session.pending()]).then(([cards, existing, waiting]) => {
      setCatalog(cards);
      setPending(waiting);
      setFocus(cards[0]);
      setDefaults(existing);
      setDecks(readDraft(existing, new Set(cards.map(c => c.key))));
    }).catch(e => setError(e.message));
  }, []);

  const cards = useMemo(() => new Map(catalog.map(c => [c.key, c])), [catalog]);
  const results = useMemo(() => catalog.filter(c => (!kind || c.kind === kind || c.subtype === kind) &&
    [c.name, c.key, c.element, c.text, c.ability, ...(c.tags || []), ...(c.prints || []), ...c.attacks.map(a => a.name)].join(" ").toLowerCase()
      .includes(query.trim().toLowerCase())), [catalog, query, kind]);
  const pendingResults = useMemo(() => pending.filter(card =>
    [card.name, card.key, card.reason, ...card.prints].join(" ").toLowerCase().includes(query.trim().toLowerCase())
  ), [pending, query]);
  const count = showPending ? pendingResults.length : results.length;
  const pages = Math.max(Math.ceil(count / pageSize), 1);
  const showing = results.slice(page * pageSize, (page + 1) * pageSize);
  const preview = focus || showing[0];
  const list = decks[seat];
  const aceCount = list.filter(key => cards.get(key)?.ace).length;
  const counts = new Map<string, number>();
  for (const key of list) counts.set(key, (counts.get(key) || 0) + 1);

  function update(list: string[]) {
    const next: Decks = [...decks];
    next[seat] = list;
    save(next);
  }

  function save(next: Decks) {
    setDecks(next);
    try {
      localStorage.setItem(draftKey, JSON.stringify(next));
      setSaving(true);
    } catch { setSaving(false); }
  }

  async function imports() {
    setError("");
    try { setCopies(await session.drafts()); }
    catch (e) { setError(e instanceof Error ? e.message : "无法读取导入副本"); }
  }

  function change(key: string, add: boolean) {
    if (add && aceCount && cards.get(key)?.ace) return;
    if (add && list.length < 60) update([...list, key]);
    else if (!add) update(list.filter((_, i) => i !== list.indexOf(key)));
  }

  if (!defaults) return <main className="center">{error || "正在载入可用卡牌…"}</main>;
  return <main className="workshop">
    <section className="catalog">
      <div className="pool-switch">
        <button aria-pressed={!showPending} onClick={() => { setShowPending(false); setPage(0); setFocus(undefined); }}>
          可组牌 · {catalog.length}
        </button>
        {pending.length > 0 && <button aria-pressed={showPending} onClick={() => { setShowPending(true); setPage(0); }}>
          待实现 · {pending.length}
        </button>}
        <small>{pending.length ? `共 ${catalog.length + pending.length} 条卡牌定义` : "简中标准 · G / H / I / J"}</small>
      </div>
      <div className="filters">
        <label><Search/><input type="search" aria-label="搜索卡池" placeholder={showPending ? "搜索卡名、卡号或待补机制" : "搜索卡名、卡号或招式"} value={query}
          onChange={e => { setQuery(e.target.value); setPage(0); setFocus(undefined); }}/></label>
        {!showPending && <select aria-label="卡牌类型" value={kind} onChange={e => { setKind(e.target.value); setPage(0); setFocus(undefined); }}>
          <option value="">全部类型</option>
          {Object.entries(kinds).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>}
        <div className="pager">
          <small>匹配 {count} 条</small>
          <button aria-label="上一页" className="icon" disabled={!page} onClick={() => { setPage(page - 1); setFocus(undefined); }}><ChevronLeft/></button>
          <span>{page + 1}/{pages}</span>
          <button aria-label="下一页" className="icon" disabled={page + 1 >= pages} onClick={() => { setPage(page + 1); setFocus(undefined); }}><ChevronRight/></button>
        </div>
      </div>
      {showPending ? <>
        <p className="read-only">以下卡牌仍有待补机制，仅供查阅，暂时无法加入卡组。</p>
        <div className="pending scroll" key={query + page}>
          {pendingResults.slice(page * pageSize, (page + 1) * pageSize).map(card =>
            <details key={card.key}>
              <summary><b>{card.name}</b> <small>{card.key}</small><span>{card.reason}</span></summary>
              <p>印刷编号 · {card.prints.join(" · ")}</p>
            </details>
          )}
          {!count && <p>没有匹配的卡牌</p>}
        </div>
      </> : <>
      <div className="catalog-grid" key={kind + query + page}>
        {showing.map(card => <button type="button" key={card.key} onClick={() => setFocus(card)}
          aria-pressed={preview?.key === card.key} aria-label={card.name}>
          <CardFace card={card}/><small>{card.key}</small>
        </button>)}
        {!results.length && <p>没有匹配的卡牌</p>}
      </div>
      {preview && <div className="preview"><Detail key={preview.key} card={preview} prints/>
        <button className="primary" disabled={list.length >= 60 || !!(preview.ace && aceCount)} onClick={() => change(preview.key, true)}>
          <Plus/>加入{seatName(seat)}
        </button>
      </div>}</>}
    </section>
    <aside className="deck-editor">
      <div className="tabs">
        {([0, 1] as const).map(p => <button key={p} aria-pressed={p === seat} onClick={() => setSeat(p)}>
          {seatName(p)} · {decks[p].length}/60
        </button>)}
      </div>
      <header>
        <small>{saving ? "本机草稿 · ACE " + aceCount + "/1" : "浏览器阻止了保存"}</small>
        <button className="link" onClick={imports}>导入副本</button>
        <button className="link" onClick={() => update(defaults[seat])}>载入示例</button>
        <button className="link" onClick={() => update([])}>清空</button>
      </header>
      {copies && <Dialog title="载入导入副本" close={() => setCopies(undefined)}>
        <p>来源为本机数据根下的已迁移副本。载入会替换当前浏览器中的两副草稿，原始副本保持不变。</p>
        {!copies.length && <p>暂无导入副本</p>}
        {copies.map((draft, index) => <button className="primary" key={index} onClick={() => {
          save(draft);
          setCopies(undefined);
        }}>载入副本 {index + 1} · A {draft[0].length} 张 · B {draft[1].length} 张</button>)}
      </Dialog>}
      {error && <p role="alert">{error}</p>}
      <div className="scroll">
        {Array.from(counts).map(([key, count]) => {
          const card = cards.get(key);
          const name = card?.name || key;
          return <div className="deck-row" key={key}>
            <button className="card-title" title={key} onClick={() => { setShowPending(false); setFocus(card); }}>{name}</button>
            <button className="icon" aria-label={"移除" + name} onClick={() => change(key, false)}><Minus/></button>
            <b>{count}</b>
            <button className="icon" disabled={list.length >= 60 || !!(card?.ace && aceCount)} aria-label={"增加" + name} onClick={() => change(key, true)}><Plus/></button>
          </div>;
        })}
        {!list.length && <p>从卡池中选卡加入卡组</p>}
      </div>
      <button className="primary" disabled={decks.some(d => d.length !== 60)} onClick={() => start(decks)}>使用这两副卡组开局</button>
    </aside>
  </main>;
}
