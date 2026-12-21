import { mountWorkbench } from "../../../../common/frontend/workbench";
import { plugin } from "./plugin";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { ArrowRight, BookOpen, Eye, EyeOff, Layers, Plus, Swords, X } from "lucide-react";
import { Dialog } from "./core/Dialog";
import { seatName, session, StaleSeat, type Handoff, type Decks, type State } from "./core/session";
import { Emblem } from "./plugins/ptcg/Cards";
import { Match } from "./plugins/ptcg/Match";
import { Workshop } from "./workspaces/Workshop";
import "./shell.css";
import "./plugins/ptcg/table.css";

function App() {
  const [state, setState] = useState<State>();
  const [error, setError] = useState("");
  const lock = useRef(false);
  const [privacy, setPrivacy] = useState(true);
  const [shield, setShield] = useState<Handoff>();
  const [workshop, setWorkshop] = useState(false);
  const [setup, setSetup] = useState<{ decks?: Decks }>();
  const [help, setHelp] = useState(false);

  async function update(action: () => Promise<Handoff>, mode: "sync" | "answer" | "new" | "reveal" = "sync") {
    if (lock.current) return;
    lock.current = true;
    setError("");
    try {
      const next = await action();
      if (mode === "new") setWorkshop(false);
      const switched = mode !== "answer" || state?.seat !== next.seat;
      if (mode !== "reveal" && switched && privacy) {
        setState(undefined);
        setShield(next);
      } else {
        const view = await session.reveal(next);
        setState(view);
        setShield(undefined);
      }
    } catch (e) {
      if (e instanceof StaleSeat) {
        setState(undefined);
        setShield(undefined);
        setWorkshop(false);
      }
      setError(e instanceof Error ? e.message : "操作失败，请重新同步对局。");
    } finally {
      lock.current = false;
    }
  }

  useEffect(() => { void update(session.observe); }, []);

  const retry = () => void update(session.observe);
  if (shield) return <main className="center shield">
    <EyeOff/><h1>请交给{seatName(shield.seat)}</h1>
    <p>确认对方已移开视线后再查看手牌</p>
    {error && <p role="alert">{error}</p>}
    <button className="primary" onClick={() => void update(async () => shield, "reveal")}>查看手牌 <ArrowRight/></button>
  </main>;
  if (!state) return <main className="center">
    <Emblem/><h2>{error || "正在连接本地对战服务…"}</h2>
    {error && <button className="primary" onClick={retry}>同步对局</button>}
  </main>;

  return <>
    <header className="bar">
      <div className="brand"><Emblem/><strong>PTCG</strong></div>
      <nav>
        <button aria-pressed={!workshop} onClick={() => setWorkshop(false)}><Swords/>对战桌</button>
        <button aria-pressed={workshop} onClick={() => setWorkshop(true)}><Layers/>组牌工坊</button>
      </nav>
      <small className="format">{state.format}</small>
      <button className="icon" title="操作说明" aria-label="操作说明" onClick={() => setHelp(true)}><BookOpen/></button>
      <button className="privacy" aria-label="换手遮挡" aria-pressed={privacy} title="换人操作时遮挡手牌" onClick={() => setPrivacy(!privacy)}>
        {privacy ? <EyeOff/> : <Eye/>}<span>{privacy ? "换手遮挡" : "不遮挡"}</span>
      </button>
      <button className="primary" onClick={() => setSetup({})} aria-label="新对局"><Plus/><span>新对局</span></button>
    </header>
    {workshop ? <Workshop start={decks => setSetup({ decks })}/> :
      <Match key={state.revision} state={state} answer={indices => void update(() => session.answer(state, indices), "answer")}
        newMatch={() => setSetup({})}/>}
    {error && <div role="alert">
      <span>{error}</span><button className="link" onClick={retry}>同步对局</button>
      <button className="icon" aria-label="关闭提示" onClick={() => setError("")}><X/></button>
    </div>}
    {setup && <Dialog title="开始新对局" close={() => setSetup(undefined)}>
      <form onSubmit={event => {
        event.preventDefault();
        const seed = new FormData(event.currentTarget).get("seed");
        setSetup(undefined);
        void update(() => session.start(state, seed ? Number(seed) : undefined, setup.decks), "new");
      }}>
        <p>使用{setup.decks ? "工坊中的两副卡组" : "示例卡组"}进行同机双人对战。开局后会替换当前对局。</p>
        <label>随机种子（可选）<input name="seed" type="number" min="0" step="1" max="4294967295" placeholder="留空由本机随机生成"/></label>
        <button className="primary">确认开局<ArrowRight/></button>
      </form>
    </Dialog>}
    {help && <Dialog title="对战桌操作说明" close={() => setHelp(false)}>
      <p>{state.format} · 同机双人</p>
      <p>点击手牌或场上的卡查看详情。亮框标出可操作的卡，选中后可点击亮起的目标，或从操作列表直接执行。</p>
      <p>多选时点选卡牌或列表选项，再点一次取消。选好后确认提交。点击弃牌区可查看已弃卡牌。</p>
      <p>默认换人操作时遮挡手牌，单人演练可关闭。遮挡仅适用于同屏交接。组牌工坊列出内核可执行的卡牌。</p>
    </Dialog>}
  </>;
}

mountWorkbench(plugin, () => createRoot(document.getElementById("root")!).render(<App/>));
