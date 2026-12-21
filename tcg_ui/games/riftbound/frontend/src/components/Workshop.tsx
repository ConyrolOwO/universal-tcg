import { useEffect, useMemo, useState } from 'react';
import { getDeck, saveDeck } from '../api/client';
import type { CardCatalog, ConfigDeck, DeckDefinition, DeckSection } from '../api/types';
import './workshop.css';

const zones = { main: '主牌', runes: '符文', battlefields: '战场' };
type Zone = keyof typeof zones;
type Edit = Omit<DeckDefinition, Zone> & Record<Zone, string[]>;
const expand = (cards: DeckSection) => Array.isArray(cards) ? cards :
  Object.entries(cards).flatMap(([id, n]) => Array<string>(n).fill(id));

export function Workshop({ decks, catalog, close, saved }: {
  decks: ConfigDeck[];
  catalog: CardCatalog;
  close: () => void;
  saved: (deck: ConfigDeck) => void;
}) {
  const [source, setSource] = useState(decks[0]?.id ?? '');
  const [draft, setDraft] = useState<Edit>();
  const [query, setQuery] = useState('');
  const [zone, setZone] = useState<Zone>('main');
  const [page, setPage] = useState(0);
  const [notice, setNotice] = useState('');
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const cards = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return Object.entries(catalog).filter(([id,c]) =>
      [id,c.zh_name,c.en_name,c.zh_text,c.printing_code].some(v => v?.toLowerCase().includes(needle)));
  }, [catalog, query]);
  const label = (id: string) => catalog[id]?.zh_name || catalog[id]?.en_name || id;
  const canLeave = () => !busy && (!dirty || window.confirm('放弃未保存的修改？'));
  useEffect(() => {
    if (!source) return;
    let active = true;
    setDraft(undefined);
    setNotice('');
    void getDeck(source).then(d => {
      if (!active) return;
      setDraft({ ...d, name: d.name + ' · 副本', main: expand(d.main), runes: expand(d.runes),
        battlefields: expand(d.battlefields) });
      setDirty(false);
    }).catch(e => { if (active) setNotice(String(e)); });
    return () => { active = false; };
  }, [source]);
  const edit = (fields: Partial<Edit>) => {
    if (!draft || busy) return;
    setDraft({...draft, ...fields});
    setDirty(true);
    setNotice('');
  };
  const save = async () => {
    if (!draft || busy) return;
    if (decks.some(d => d.source === 'custom' && d.name === draft.name.trim())
        && !window.confirm('同名自定义牌组已存在，覆盖该副本？')) return;
    setBusy(true);
    try {
      saved(await saveDeck(draft));
      setDirty(false);
      setNotice('保存成功，可在自定义对局中选择这副牌。');
    } catch (e) {
      setNotice(e instanceof Error ? e.message : '校验失败，请检查构筑');
    } finally { setBusy(false); }
  };
  const counts = new Map<string, number>();
  for (const id of draft?.[zone] ?? []) counts.set(id, (counts.get(id) || 0) + 1);
  return <div className="forge-shade">
    <section className="forge" role="dialog" aria-modal="true" aria-label="组牌工坊">
      <header><h2>组牌工坊</h2><span>标准构筑 · 选择一副牌作为起点</span>
        <button className="btn" disabled={busy} onClick={() => canLeave() && close()}>返回牌桌</button>
      </header>
      <div className="forge-grid">
        <section>
          <div className="forge-line">
            <input autoFocus aria-label="检索卡牌" placeholder="检索名称、卡号或牌效" value={query}
              onChange={e => { setQuery(e.target.value); setPage(0); }} />
            <span>{cards.length} 张</span>
            <button className="btn" disabled={!page} onClick={() => setPage(page-1)}>上一页</button>
            <button className="btn" disabled={(page+1)*24 >= cards.length} onClick={() => setPage(page+1)}>下一页</button>
          </div>
          <div className="forge-cards">
            {cards.slice(page*24, page*24+24).map(([id,c]) => <article key={id}>
              <small>{c.printing_code || c.set_code}　{c.en_name}</small>
              <strong>{label(id)}</strong><p>{c.zh_text || c.en_text}</p>
              <div className="forge-line">
                <button disabled={!draft} className="btn btn--sm" onClick={() => draft && edit({[zone]: [...draft[zone],id]})}>＋ {zones[zone]}</button>
                <button className="btn btn--sm" onClick={() => edit({legend:id})}>设为传奇</button>
                <button className="btn btn--sm" onClick={() => edit({champion:id})}>设为英雄</button>
              </div>
            </article>)}
          </div>
        </section>
        <section>
          <select aria-label="基础牌组" value={source} onChange={e => canLeave() && setSource(e.target.value)}>
            {decks.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          {draft && <>
            <div className="forge-line">
              <input aria-label="自定义牌组名称" value={draft.name} onChange={e => edit({name:e.target.value})}/>
              <button disabled={busy} className="btn btn--primary" onClick={() => void save()}>校验并保存</button>
            </div>
            <span>传奇 · {label(draft.legend)}　英雄 · {label(draft.champion)}</span>
            <div className="forge-line">{(Object.keys(zones) as Zone[]).map(z =>
              <button className={'btn'+(z === zone ? ' btn--gold' : '')} key={z} onClick={() => setZone(z)}>
                {zones[z]} {draft[z].length}
              </button>)}</div>
          </>}
          {notice && <p role="status">{notice}</p>}
          {draft && <div className="forge-list">{Array.from(counts).map(([id,n]) =>
            <div className="forge-line" key={id}>
              <span>{label(id)}</span>
              <button className="btn btn--sm" aria-label={'移除 '+label(id)}
                onClick={() => edit({ [zone]: draft[zone].filter((_,i) => i !== draft[zone].indexOf(id)) })}>−</button>
              <b>{n}</b>
              <button className="btn btn--sm" aria-label={'增加 '+label(id)}
                onClick={() => edit({ [zone]: [...draft[zone],id] })}>＋</button>
            </div>)}</div>}
        </section>
      </div>
    </section>
  </div>;
}
