// Real loopback server and a fresh Chromium context, never an existing table or user profile.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

let server, base, scratch, target, draftPath, draftBytes;
before(async () => {
  target = realpathSync(process.env.CARGO_TARGET_DIR ?? fileURLToPath(new URL("../../../../../target/", import.meta.url)));
  const binary = join(target, "debug", process.platform === "win32" ? "tcg-ui.exe" : "tcg-ui");
  assert.ok(existsSync(binary), "请先在仓库根执行 cargo build --locked -p tcg-ui");
  assert.ok(process.env.TCG_DATA_DIR, "请设置 TCG_DATA_DIR");
  assert.ok(existsSync("dist/index.html"), "请先运行 npm run build");
  // Test the read-only migration path with a synthetic unfinished pair. Do not copy personal data.
  scratch = mkdtempSync(join(target, "ptcg-fixture-"));
  for (const file of ["manifests/ptcg/current.json", "packs/ptcg/ptcg-cn.tcgpak", "packs/ptcg/ptcg-cn-ui.json"]) {
    mkdirSync(dirname(join(scratch, file)), { recursive: true });
    copyFileSync(join(process.env.TCG_DATA_DIR, file), join(scratch, file));
  }
  const { decks } = JSON.parse(readFileSync(join(scratch, "packs/ptcg/ptcg-cn-ui.json"), "utf8"));
  draftPath = join(scratch, "userdata/default/ptcg/drafts/copy.json");
  draftBytes = JSON.stringify([decks[0].slice(0, 4), []]);
  mkdirSync(dirname(draftPath), { recursive: true });
  writeFileSync(draftPath, draftBytes, { flag: "wx" });
  server = spawn(binary, ["--port", "0"], {
    windowsHide: true, stdio: ["ignore", "pipe", "inherit"], env: { ...process.env, TCG_DATA_DIR: scratch },
  });
  const lines = createInterface({ input: server.stdout });
  const { value } = await lines[Symbol.asyncIterator]().next();
  lines.close();
  base = value?.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  assert.ok(base, "本机临时测试服务启动失败");
});
after(async () => {
  if (server?.exitCode === null && !server.killed) {
    const stopped = once(server, "exit");
    server.kill();
    await stopped;
  }
  if (scratch && dirname(realpathSync(scratch)) === target && basename(scratch).startsWith("ptcg-fixture-")) {
    rmSync(scratch, { recursive: true });
  }
});

async function api(path, body, status = 200, origin = base) {
  const res = await fetch(base + "/api/" + path, {
    method: body === undefined ? "GET" : "POST",
    redirect: "error",
    headers: { Origin: origin, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  assert.equal(res.status, status, path);
  assert.equal(res.headers.get("cache-control"), "no-store");
  const result = await res.json();
  if (res.ok && ["state", "new", "answer"].includes(path)) {
    assert.deepEqual(Object.keys(result).sort(), ["revision", "seat"]);
  }
  if (!res.ok) assert.deepEqual(Object.keys(result), ["error"]);
  return result;
}

function checkView(state, ticket) {
  const { seat, revision } = ticket;
  assert.equal(state.seat, seat);
  assert.equal(state.revision, revision);
  assert.deepEqual(state.players[1 - seat].hand, []);
  for (const player of state.players) {
    assert.ok(Number.isInteger(player.deck));
    assert.ok(Number.isInteger(player.prizes));
  }
  const hidden = /^(seed|rng|random|deckTop|deckOrder|deckIds|decks|history|privileged|privilegedState|trueState|world|snapshot|training|oracle|opponentHand)$/i;
  function inspect(value) {
    if (!value || typeof value !== "object") return;
    for (const [key, child] of Object.entries(value)) {
      assert.ok(!hidden.test(key.replaceAll("_", "")), key);
      inspect(child);
    }
  }
  inspect(state);
}

test("同机双人服务拒绝越席、过期、重放和错误构筑，逐步核对私有牌面直到终局", async () => {
  const decks = await api("default-decks");
  assert.equal(decks[0].length, 60);
  assert.equal((await api("cards")).length, 2475);
  const ticket = await api("state");
  await api("state", undefined, 403, "http://wrong.invalid");
  await api("answer", { indices: [0] }, 400);
  await api("new", { seat: ticket.seat, request_id: "missing-revision" }, 400);
  await api("new", { ...ticket, decks: [[], []], request_id: "invalid" }, 422);
  await api("answer", { ...ticket, seat: 1 - ticket.seat, request_id: "wrong", indices: [0] }, 403);
  assert.deepEqual(await api("state"), ticket);
  let current = await api("new", { ...ticket, request_id: "start", seed: 2026, decks });
  await api("new", { ...current, request_id: "start" }, 409);
  await api("reveal", ticket, 409);
  let switches = 0, attacks = 0;
  const priority = ["Bench", "Attach", "Evolve", "Attack", "EndTurn"];
  for (let step = 0; step < 500; ++step) {
    await api("reveal", { ...current, seat: 1 - current.seat }, 403);
    const state = await api("reveal", current);
    checkView(state, current);
    if (state.reason) {
      assert.ok(switches > 1 && attacks > 0);
      assert.equal(state.options.length, 0);
      assert.ok([0, 1].includes(state.winner));
      console.log({ step, switches, attacks, winner: state.winner, reason: state.reason, turn: state.turn });
      return;
    }
    const rank = ({ kind }) => priority.includes(kind) ? priority.indexOf(kind) : priority.length;
    const chosen = state.options.toSorted((a, b) => rank(a) - rank(b)).slice(0, state.max);
    if (chosen.some(v => v.kind === "Attack")) attacks++;
    const command = { ...current, request_id: "answer-" + step, indices: chosen.map(o => o.index) };
    const next = await api("answer", command);
    assert.equal(next.revision, current.revision + 1);
    if (next.seat !== current.seat) switches++;
    await api("answer", command, 409);
    assert.deepEqual(await api("state"), next);
    current = next;
  }
  assert.fail("未完成真实对局");
});

test("同源静态站刷新恢复，交接确认之前不下载席位手牌", async t => {
  const browser = await chromium.launch({
    channel: process.env.CHROME_PATH ? undefined : "chrome",
    executablePath: process.env.CHROME_PATH,
  });
  t.after(() => browser.close());
  const page = await browser.newPage();
  page.setDefaultTimeout(8000);
  const errors = [], requests = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", req => requests.push(req.url().slice(base.length)));
  const ticket = await api("state");
  const first = await api("new", { ...ticket, request_id: "browser", seed: 2026 });
  await page.goto(base + "/");
  const confirm = page.getByRole("button", { name: "查看手牌" });
  await confirm.waitFor();
  assert.ok(!requests.includes("/api/reveal"));
  assert.equal(await page.locator(".hand").count(), 0);
  await confirm.click();
  await Promise.all([
    page.waitForResponse(res => res.url() === base + "/api/answer" && res.ok()),
    page.getByText("我要后攻").click(),
  ]);
  const next = await api("state");
  assert.equal(next.revision, first.revision + 1);
  assert.notEqual(next.seat, first.seat);
  await confirm.waitFor();
  assert.equal(requests.filter(url => url === "/api/reveal").length, 1);
  await page.reload();
  await confirm.waitFor();
  assert.equal(await page.locator(".hand").count(), 0);
  await confirm.click();
  await page.waitForSelector(".table");
  assert.deepEqual(await api("state"), next);
  await page.getByText("组牌工坊").click();
  await page.getByLabel("搜索卡池").fill("基本火能量");
  await page.getByText("玩家 A · 60/60").waitFor();
  await page.getByText("使用这两副卡组开局").click();
  await page.getByText("确认开局").click();
  await confirm.waitFor();
  assert.equal((await api("state")).revision, next.revision + 1);
  assert.ok(!requests.includes("/api/drafts"));
  await confirm.click();
  await page.getByText("组牌工坊").click();
  await page.getByRole("button", { name: "导入副本" }).click();
  await page.getByRole("button", { name: /载入副本 1/ }).click();
  await page.getByText("玩家 A · 4/60").waitFor();
  assert.equal(readFileSync(draftPath, "utf8"), draftBytes);
  assert.deepEqual(errors, []);
});
