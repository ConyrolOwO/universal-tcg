import { useEffect, useRef, useState } from 'react';

import { useMatch } from '../state/match';
import { CoachDrawer } from './CoachDrawer';
import { ExportVideoDialog } from './ExportVideoDialog';
import { NewMatchDialog } from './NewMatchDialog';
import { SpectateBar } from './SpectateBar';
import { Workshop } from './Workshop';
import type { ConfigDeck } from '../api/types';
import { Table } from './Table';
import { TopBar } from './TopBar';

/** 应用外壳：顶栏 + 观战条 + 牌桌 / 欢迎页 + 教练抽屉 + 新开对局 / 导出视频弹窗。 */
export function Shell() {
  const m = useMatch();
  const [workshop, setWorkshop] = useState(false);
  const [edits, setEdits] = useState<ConfigDeck[]>([]);
  const [dialogOpen, setDialogOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const pickReplayFile = () => {
    fileInputRef.current?.click();
  };

  useEffect(() => {
    void (async () => {
      await m.boot();
      // 深链：?replay=<复盘 id>&step=<步数> 直接载入指定局面
      const params = new URLSearchParams(window.location.search);
      const replayId = params.get('replay');
      if (replayId) {
        const step = Number(params.get('step') || 0);
        await m.loadReplay(replayId, Number.isFinite(step) && step > 0 ? step : undefined);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const config = m.config && { ...m.config, decks: [
    ...edits, ...m.config.decks.filter(deck => !edits.some(d => d.id === deck.id)),
  ] };
  if (m.view?.handoff_seat != null) {
    const seat = m.view.handoff_seat;
    return <div className="handoff" role="dialog" aria-modal="true" aria-label="同机换手">
      <section><p>符文战场 · 第 {m.view.turn} 回合</p>
        <h1>请交给玩家 {seat + 1}</h1>
        <p>牌桌已遮挡。确认接手后才能查看手牌。</p>
        <button type="button" className="btn btn--lg btn--primary" onClick={() => void m.switchSeat()}>我是玩家 {seat + 1}，查看手牌</button>
        {m.toast && <p role="alert">{m.toast}</p>}
      </section>
    </div>;
  }
  const opponent = config?.agents.find((agent) => agent.id === config.default_model && agent.family !== 'human');
  const quickStart = () => {
    if (!opponent?.ready) {
      return;
    }
    void m.newMatch({
      mode: 'pve',
      human_seat: 0,
      opponent: opponent.id,
      deck0: 'random',
      deck1: 'random',
      auto_ai: true,
      xray: false,
    });
  };

  return (
    <div className={m.view ? "app" : "app app--lobby"}>
      <TopBar
        view={m.view}
        motion={m.motion}
        canStart={Boolean(config)}
        drawerOpen={m.drawerOpen}
        onNewMatch={() => setDialogOpen(true)}
        onImportReplay={pickReplayFile}
        onExportVideo={m.openVideoDialog}
        onToggleDrawer={() => void m.toggleDrawer()}
        preview={m.isPreview}
        onWorkshop={() => setWorkshop(true)}
        onTogglePriority={() => void m.togglePriority()}
        onToggleMotion={m.toggleMotion}
      />
      {workshop && config && <Workshop decks={config.decks} catalog={m.catalog}
        close={() => setWorkshop(false)}
        saved={deck => setEdits(prev => [deck,...prev.filter(d => d.id !== deck.id)])} />}
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        style={{ display: 'none' }}
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (file) {
            void m.importReplayFile(file);
          }
        }}
      />
      <div className="app__body">
        <main className="app__main">
          {m.status === 'error' ? (
            <div className="welcome">
              <h1>后端未就绪</h1>
              <p>{m.error}</p>
              <div className="welcome__actions">
                <button type="button" className="btn btn--lg" onClick={() => void m.boot()}>
                  重试
                </button>
              </div>
            </div>
          ) : m.view ? (
            <>
              {!m.isPreview && <SpectateBar />}
              <Table />
            </>
          ) : (
            <section className="lobby">
              <div className="lobby__intro">
                <div className="lobby__eyebrow">RIFTBOUND <span/> 标准构筑</div>
                <h1>符文战场</h1>
                <p>{m.status === 'loading' ? '正在连接本机工作台…'
                  : opponent?.ready ? <>与 <b>{opponent.name}</b> 随机选牌对弈，<br/>或自选牌组、同机双人、观战 AI 对局。</>
                  : '本机双人模式已就绪。自选牌组，轮流接手。'}</p>
                <div className="lobby__actions">
                  {opponent?.ready && <button className="lobby__start" onClick={quickStart} disabled={m.busy}>
                    快速开一局 <span aria-hidden>→</span>
                  </button>}
                  <button className={opponent?.ready ? '' : 'lobby__start'} onClick={() => setDialogOpen(true)} disabled={!config}>
                    自定义对局
                  </button>
                </div>
                <div className="lobby__tools">
                  <button onClick={() => setWorkshop(true)} disabled={!config}>组牌工坊</button>
                  <span/>
                  <button onClick={pickReplayFile} disabled={!config || m.busy}>导入对局 JSON</button>
                </div>
              </div>
            </section>
          )}
        </main>
        {m.view && m.drawerOpen ? <CoachDrawer /> : null}
      </div>
      {m.toast ? <div className="toast">{m.toast}</div> : null}
      {config ? (
        <NewMatchDialog
          open={dialogOpen}
          config={config}
          onClose={() => setDialogOpen(false)}
          onStart={(payload) => {
            setDialogOpen(false);
            void m.newMatch(payload);
          }}
        />
      ) : null}
      {m.view ? (
        <ExportVideoDialog
          open={m.videoDialogOpen}
          view={m.view}
          config={config}
          onClose={m.closeVideoDialog}
        />
      ) : null}
    </div>
  );
}
