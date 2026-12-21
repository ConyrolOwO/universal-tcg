const byId = (id) => document.getElementById(id);
const names = { step_greedy: '直选', m1_standard: '标准', m1_deep: '深度' };
const levels = Object.keys(names);
const normalize = (value) => value.normalize('NFKC').replace(/\s+/g, '').toLowerCase();
const signed = (n) => (n > 0 ? '+' : '') + n;
const fmt = (n) => n.toLocaleString('zh-CN');
const pct = (n, total) => (100 * n / total).toFixed(1) + '%';

function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function rankOf(name) {
  if (name.endsWith('冠军')) return 1;
  if (name.endsWith('亚军')) return 2;
  if (name.endsWith('季军')) return 3;
  return Number(name.match(/第\s*(\d+)\s*名$/)?.[1]) || null;
}

function delta(n) {
  return el('span', n > 0 ? 'up' : n < 0 ? 'down' : 'even', n ? signed(n) : '持平');
}

function scores(deck) {
  const group = el('div', 'scores');
  group.append(el('span', 'mobile', '同开局胜局 / 总组数'));
  for (const id of levels) {
    const { wins } = deck.levels[id];
    const cell = el('div', 'cell');
    const label = el('span', 'label', names[id]);
    const meter = el('span', 'meter');
    const diff = wins - deck.levels.m1_standard.wins;
    const fill = el('i', diff > 0 ? 'up' : diff < 0 ? 'down' : '');
    fill.style.width = pct(wins, deck.groups);
    meter.append(fill);
    const value = el('span', 'score', wins);
    value.append(el('small', '', '/' + deck.groups));
    value.title = pct(wins, deck.groups);
    cell.append(label, value, meter);
    group.append(cell);
  }
  return group;
}

function comparisons(deck) {
  const group = el('div', 'reviews');
  group.append(el('span', 'mobile', '相对标准的净胜局'));
  for (const level of ['step_greedy', 'm1_deep']) {
    const stats = deck.levels[level];
    const line = el('div', 'review');
    line.append(el('span', '', names[level]), delta(stats.gains - stats.losses));
    group.append(line);
  }
  return group;
}

function breakdown(deck) {
  const box = el('div', 'breakdown');
  box.append(el('p', '', '默认' + names[deck.default_budget] + ' · ' + deck.reason));
  const table = el('table');
  const head = table.createTHead().insertRow();
  for (const text of ['档位', '先手胜', '后手胜', '翻胜 / 翻负', '校正 q', '改招 / 搜索步']) {
    head.append(el('th', '', text));
  }
  const body = table.createTBody();
  for (const level of levels) {
    const stats = deck.levels[level];
    const row = body.insertRow();
    row.append(el('th', '', names[level]));
    const flips = level === 'm1_standard' ? '基线' : stats.gains + ' / ' + stats.losses;
    const change = stats.searches ? stats.changes + ' / ' + fmt(stats.searches) : '—';
    const q = stats.q === null ? '—' : stats.q < 0.001 ? '<0.001' : stats.q.toFixed(3);
    for (const text of [stats.first_wins, stats.second_wins, flips, q, change]) row.insertCell().textContent = text;
    if (stats.q !== null) row.cells[4].title = 'p = ' + stats.p.toPrecision(5) + '，q = ' + stats.q.toPrecision(5);
  }
  const scroll = el('div', 'table-scroll');
  scroll.append(table);
  box.append(scroll, el('p', 'note', '先后手各 105 组。翻胜和翻负以标准为基线。仅当未舍入的 q ≤ 0.05 时才改档。'));
  return box;
}

function deckRow(deck) {
  const details = el('details', 'deck');
  const summary = el('summary', 'grid');
  const [hero, event] = deck.name.split(' · ');
  const title = el('div', 'title');
  title.title = deck.id;
  title.append(el('strong', '', hero), el('span', '', event || deck.id));
  const choice = el('span', 'choice');
  choice.append(el('span', 'mobile', '默认 '), el('b', deck.default_budget === 'm1_standard' ? '' : 'selected',
    names[deck.default_budget]));
  summary.append(title, scores(deck), comparisons(deck), choice);
  details.append(summary, breakdown(deck));
  return details;
}

function render(data, timing) {
  byId('count').textContent = data.decks.length;
  byId('groups').textContent = fmt(data.groups / data.decks.length);
  byId('games').textContent = fmt(data.games);
  if (data.pending) {
    byId('total-label').textContent = '计划对局';
    byId('verdict').textContent = '三档同开局评测进行中 · 当前全部默认标准搜索';
    byId('status').textContent = '全部对局完成并校验后，将在这里发布逐卡组结果。';
    return;
  }
  const rows = data.decks.map((deck) => ({
    deck, rank: rankOf(deck.name), key: normalize(deck.name + ' ' + deck.id),
    better: deck.levels.m1_standard.wins > deck.levels.step_greedy.wins,
    directBetter: deck.levels.step_greedy.wins > deck.levels.m1_standard.wins,
    deeper: deck.levels.m1_deep.wins > deck.levels.m1_standard.wins,
    switched: deck.default_budget !== 'm1_standard',
    range: Math.max(...levels.map((id) => Math.abs(deck.levels[id].wins - deck.levels.m1_standard.wins))),
  }));
  rows.sort((a, b) => b.switched - a.switched || b.range - a.range
    || (a.rank ?? Infinity) - (b.rank ?? Infinity) || a.deck.name.localeCompare(b.deck.name, 'zh-CN'));
  byId('verdict').textContent = '默认档位　' + ['m1_standard', 'step_greedy', 'm1_deep']
    .map((id) => names[id] + ' ' + rows.filter((r) => r.deck.default_budget === id).length + ' 套').join(' · ');
  const total = data.totals.levels;
  const diff = (a, b) => signed((100 * (a.wins - b.wins) / data.groups).toFixed(2));
  byId('outcome').textContent = '标准比直选 ' + diff(total.m1_standard, total.step_greedy)
    + ' 个百分点，深度比标准 ' + diff(total.m1_deep, total.m1_standard)
    + ' 个百分点。每套牌单独检验后决定默认档。';
  for (const id of levels) {
    const group = el('div', 'total');
    const stats = data.totals.levels[id];
    group.append(el('strong', '', names[id]), el('span', 'score', (100 * stats.wins / data.groups).toFixed(2) + '%'));
    group.append(el('span', 'label', fmt(stats.wins) + ' / ' + fmt(data.groups)));
    if (timing?.[id]) {
      const detail = el('span', 'latency', timing[id].median_ms + ' ms');
      detail.title = '上轮首个可搜索主行动用时中位数，P95 为 ' + timing[id].p95_ms + ' ms';
      group.append(detail);
    }
    byId('summary').append(group);
  }
  byId('overview').hidden = false;
  byId('timing').hidden = !timing;
  const rank = byId('rank');
  const ranks = [...new Set(rows.map((row) => row.rank).filter(Boolean))].sort((a, b) => a - b);
  for (const n of ranks) rank.add(new Option(['冠军', '亚军', '季军'][n - 1] || '第 ' + n + ' 名', n));
  const form = byId('filters');
  form.hidden = false;
  for (const row of rows) {
    row.element = deckRow(row.deck);
    byId('decks').append(row.element);
  }
  function filterRows() {
    const tokens = byId('query').value.trim().split(/\s+/).map(normalize);
    const kind = byId('filter').value;
    let count = 0;
    for (const row of rows) {
      const matches = tokens.every((token) => /^\d+$/.test(token)
        ? row.rank === Number(token) : row.key.includes(token));
      const matchKind = !kind || (levels.includes(kind) ? row.deck.default_budget === kind : row[kind]);
      row.element.hidden = !matches || (rank.value && row.rank !== Number(rank.value)) || !matchKind;
      if (!row.element.hidden) count++;
    }
    byId('status').textContent = count ? '显示 ' + count + ' / ' + rows.length + ' 套卡组' : '无匹配卡组，请调整筛选条件。';
    byId('results').hidden = byId('hint').hidden = !count;
  }
  form.addEventListener('input', filterRows);
  form.addEventListener('submit', (event) => event.preventDefault());
  form.addEventListener('reset', () => requestAnimationFrame(filterRows));
  filterRows();
}

async function load() {
  try {
    const response = await fetch('./m1-search.json', { cache: 'no-cache' });
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();
    const timing = await fetch('./m1-search-timing.json').then((r) => r.json()).catch(() => null);
    render(data, timing);
  } catch (error) {
    byId('status').textContent = '未能读取实测记录。请确认工作台包含 m1-search.json 后刷新页面。';
    console.error(error);
  }
}

load();
