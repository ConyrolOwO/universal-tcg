import { after, before, test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "vite";
import { chromium } from "playwright-core";

let browser, server;
before(async () => {
  server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  browser = await chromium.launch({
    channel: process.env.CHROME_PATH ? undefined : "chrome", executablePath: process.env.CHROME_PATH,
  });
});
after(async () => {
  await browser?.close();
  await server?.close();
});

const card = (id, name, element, extras = {}) => ({
  id, name, element, key: "test-" + id, stage: "基础", kind: "pokemon",
  attacks: [{ name: "测试招式", damage: "30", cost: [element, "无"] }],
  hp: 100, damage: 0, retreat: 1, energy: [], text: "", ...extras,
});
const energy = card("e1", "基本水能量", "水", { hp: 0, stage: "", kind: "energy", attacks: [] });
const item = card("i1", "测试物品", "", { hp: 0, stage: "", subtype: "item", kind: "trainer", attacks: [] });
const supporter = { ...item, id: "u", key: "test-u", name: "测试支援", subtype: "supporter", prints: ["ZZ1-056", "ZZ3-022"] };
const player = {
  hand: [energy, card("f", "火之测试", "火"), item, card("d", "测试基础卡", "恶"),
    card("g", "草之测试", "草"), card("p", "测试一阶卡", "超", { stage: "1阶" }),
    { ...energy, id: "e2", element: "雷", name: "基本雷能量" }],
  handCount: 7, deck: 43, prizes: 5, discard: [{ ...item, id: "discard" }],
  active: card("a", "测试战斗卡", "水", { damage: 30, energy: ["水", "水", "雷"] }),
  bench: [card("b", "测试备战卡", "草", { energy: ["草"] }), card("c", "测试备战卡二", "雷")],
  attached: false, retreated: false, supported: false,
};
const opponent = {
  ...player, hand: [], handCount: 5, deck: 41, prizes: 6, discard: [],
  active: card("q", "对方测试战斗卡", "火", { energy: ["火", "火"], damage: 60 }),
  bench: [card("z", "对方测试备战卡", "斗")],
};
const state = {
  revision: 4, seat: 0, turn: 5, activePlayer: 0, phase: "主要阶段", players: [player, opponent],
  options: [
    { index: 0, kind: "Attach", subject: "e1", target: "a", label: "为测试战斗卡附加水能量" },
    { index: 1, kind: "Attach", subject: "e1", target: "b", label: "为测试备战卡附加水能量" },
    { index: 2, kind: "Bench", subject: "f", label: "将火之测试放入备战区" },
    { index: 3, kind: "Attack", subject: "a", label: "使用测试招式 · 30" },
    { index: 4, kind: "EndTurn", label: "结束回合" },
  ],
  min: 1, max: 1, logs: ["玩家 B 抽了 1 张卡", "玩家 B 结束回合", "轮到玩家 A 操作", "玩家 A 抽了 1 张卡"],
  format: "本地测试赛制",
};

async function open(t, initial = state) {
  const page = await browser.newPage();
  const problems = [], answers = [], starts = [];
  let current = initial;
  page.on("pageerror", e => problems.push(e.message));
  t.after(async () => { await page.close(); assert.deepEqual(problems, []); });
  page.setDefaultTimeout(5000);
  await page.route("**/api/**", async route => {
    const request = route.request();
    switch (new URL(request.url()).pathname) {
      case "/api/state": return route.fulfill({ json: { revision: current.revision, seat: current.seat } });
      case "/api/reveal":
        assert.deepEqual(request.postDataJSON(), { revision: current.revision, seat: current.seat });
        return route.fulfill({ json: current });
      case "/api/drafts": return route.fulfill({ json: [[[energy.key], []]] });
      case "/api/cards": return route.fulfill({ json: [...player.hand.slice(0, 6), supporter] });
      case "/api/pending": return route.fulfill({ json: [{ key: "test-w", name: "待补卡牌", reason: "特性", prints: ["ZZ8-001"] }] });
      case "/api/default-decks": return route.fulfill({ json: [Array(60).fill(energy.key), Array(60).fill(energy.key)] });
      case "/api/new":
        starts.push(request.postDataJSON());
        current = { ...state, revision: 5 };
        return route.fulfill({ json: { revision: 5, seat: 0 } });
      case "/api/answer":
        const { request_id, seat, ...selection } = request.postDataJSON();
        assert.ok(request_id);
        assert.equal(seat, current.seat);
        answers.push(selection);
        current = { ...state, revision: 5, seat: 1, players: [opponent, player] };
        return route.fulfill({ json: { revision: 5, seat: 1 } });
      default: return route.abort();
    }
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page.getByRole("button", { name: "查看手牌" }).click();
  await page.waitForSelector(".table");
  return { page, answers, starts };
}

test("牌桌直点附能，换人时卸载上一席位的手牌", async t => {
  const { page, answers } = await open(t);
  for (const [width, height] of [[1440, 900], [1024, 680], [390, 844], [320, 660]]) {
    await page.setViewportSize({ width, height });
    const size = await page.evaluate(() => ({
      width: document.documentElement.scrollWidth,
      height: document.documentElement.scrollHeight,
    }));
    assert.deepEqual(size, { width, height });
    if (process.env.UI_SNAPSHOTS) await page.screenshot({ path: "dist/test-" + width + ".png" });
  }
  await page.getByRole("button", { name: "基本水能量", exact: true }).click();
  await page.getByRole("button", { name: "测试备战卡", exact: true }).click();
  await page.getByText("请交给玩家 B").waitFor();
  assert.equal(await page.locator(".hand").count(), 0);
  assert.deepEqual(answers, [{ revision: 4, indices: [1] }]);
  await page.getByRole("button", { name: "查看手牌" }).click();
  await page.waitForSelector(".home .identity");
});

test("掷币获胜席位可以选择后攻", async t => {
  const opening = { ...player, deck: 60, discard: [], handCount: 0, hand: [], active: null, prizes: 0, bench: [] };
  const { page, answers } = await open(t, { ...state, phase: "选择先后攻", turn: 0, players: [opening, opening],
    logs: ["玩家 A 掷硬币获胜"],
    options: [0, 1].map(i => ({ index: i, aux: i, label: i === 0 ? "我要先攻" : "我要后攻", kind: "FirstPlayer" })),
  });
  if (process.env.UI_SNAPSHOTS) {
    await page.screenshot({ path: "dist/opening.png" });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: "dist/opening-mobile.png" });
  }
  await page.getByText("我要后攻").click();
  await page.getByText("请交给玩家 B").waitFor();
  assert.deepEqual(answers, [{ revision: 4, indices: [1] }]);
});

test("奖赏选择可切换，数量满足要求后才能提交", async t => {
  const { page, answers } = await open(t, { ...state, min: 2, max: 2,
    options: [0, 1, 2, 3, 4].map(i => ({ index: i, aux: i, label: "奖赏" + i, kind: "TakePrize" })),
  });
  const confirm = page.getByText("确认选择");
  assert.equal(await confirm.isEnabled(), false);
  const prizes = page.locator(".home .prize-grid button");
  await prizes.nth(1).click();
  await prizes.nth(2).click();
  assert.equal(await confirm.isEnabled(), true);
  await prizes.nth(1).click();
  assert.equal(await confirm.isEnabled(), false);
  await prizes.nth(3).click();
  await confirm.click();
  await page.getByText("请交给玩家 B").waitFor();
  assert.deepEqual(answers, [{ revision: 4, indices: [2, 3] }]);
});

test("工坊只向内核传入完整两副牌的 key", async t => {
  const { page, starts } = await open(t);
  await page.getByText("组牌工坊").click();
  await page.getByLabel("移除基本水能量").click();
  const start = page.getByText("使用这两副卡组开局");
  assert.equal(await start.isEnabled(), false);
  await page.getByLabel("搜索卡池").fill("火之测试");
  await page.getByRole("button", { name: "火之测试" }).click();
  await page.getByText("加入玩家 A").click();
  await start.click();
  await page.getByText("确认开局").click();
  await page.getByRole("button", { name: "查看手牌" }).click();
  await page.waitForSelector(".table");
  assert.equal(starts[0].decks[0].length, 60);
  assert.equal(starts[0].decks[0][59], "test-f");
  assert.deepEqual(starts[0].decks[1], Array(60).fill(energy.key));
});

test("支援者可按旧印刷编号查找，物品筛选排除支援者", async t => {
  const { page } = await open(t);
  await page.getByText("组牌工坊").click();
  await page.getByLabel("卡牌类型").selectOption("supporter");
  await page.getByLabel("搜索卡池").fill("zz3-022");
  await page.getByRole("button", { name: "测试支援" }).click();
  assert.equal(await page.locator(".catalog-grid .top-edge").innerText(), "支援者");
  await page.getByText("印刷编号 · 2").click();
  await page.getByText("ZZ1-056 · ZZ3-022").waitFor();
  await page.getByLabel("卡牌类型").selectOption("item");
  await page.getByText("没有匹配的卡牌").waitFor();
});

test("招式目标展示卡名并绑定原有索引，确认前不提交", async t => {
  const target = opponent.bench[0];
  const { page, answers } = await open(t, { ...state, phase: "选择招式目标", selection: true,
    options: [{ index: 0, kind: "AttackChoice", subject: target.id, card: target, label: "招式目标 · " + target.name }],
  });
  await page.getByText("招式目标 · 对方测试备战卡").click();
  assert.deepEqual(answers, []);
  await page.getByText("确认选择").click();
  await page.getByText("请交给玩家 B").waitFor();
  assert.deepEqual(answers, [{ revision: 4, indices: [0] }]);
});

test("点选特性源和目标后直接提交", async t => {
  const { page, answers } = await open(t, { ...state,
    options: [{ index: 0, kind: "Ability", subject: "a", target: "b", label: "治疗备战目标" }],
  });
  await page.getByRole("button", { name: "测试战斗卡", exact: true }).click();
  await page.getByRole("button", { name: "测试备战卡", exact: true }).click();
  await page.getByText("请交给玩家 B").waitFor();
  assert.deepEqual(answers, [{ revision: 4, indices: [0] }]);
});

test("待实现卡可检索和展开，仅已支持卡提供加入按钮", async t => {
  const { page } = await open(t);
  await page.getByText("组牌工坊").click();
  await page.getByText("待实现 · 1").click();
  await page.getByLabel("搜索卡池").fill("ZZ8-001");
  await page.getByText("待补卡牌").click();
  await page.getByText("印刷编号 · ZZ8-001").waitFor();
  assert.equal(await page.getByText("加入玩家 A").count(), 0);
  await page.getByText("可组牌 · 7").click();
  await page.getByText("没有匹配的卡牌").waitFor();
});

test("竞技场和道具可查看，特殊能量显示名称，手牌道具可以直接指定目标", async t => {
  const stadium = { ...item, id: "s", name: "测试竞技场", subtype: "stadium", text: "双方可用的测试场地" };
  const tool = { ...item, id: "t", name: "测试道具", subtype: "tool" };
  const mine = { ...player, hand: [tool] };
  const other = { ...opponent, stadium, active: { ...opponent.active, energy: ["测试特殊能量"], tool: { ...tool, id: "t2" } } };
  const { page, answers } = await open(t, { ...state, players: [mine, other],
    options: [{ index: 0, kind: "Equip", subject: "t", target: "a", label: "道具 · 测试道具 → 测试战斗卡" }],
  });
  await page.getByLabel("查看竞技场 测试竞技场").click();
  await page.getByText("双方可用的测试场地").waitFor();
  await page.getByRole("button", { name: "对方测试战斗卡" }).click();
  await page.getByText("测试特殊能量").waitFor();
  await page.getByText("道具 · 测试道具", { exact: true }).waitFor();
  await page.getByRole("button", { name: "测试道具", exact: true }).click();
  await page.getByRole("button", { name: "测试战斗卡", exact: true }).click();
  await page.getByText("请交给玩家 B").waitFor();
  assert.deepEqual(answers, [{ revision: 4, indices: [0] }]);
});

test("导入副本仅在确认后替换当前源草稿", async t => {
  const { page } = await open(t);
  await page.getByText("组牌工坊").click();
  await page.getByRole("button", { name: "导入副本" }).click();
  await page.getByText("玩家 A · 60/60").waitFor();
  await page.getByRole("button", { name: /载入副本 1/ }).click();
  await page.getByText("玩家 A · 1/60").waitFor();
  await page.getByText("玩家 B · 0/60").waitFor();
});
