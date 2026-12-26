import { useEffect, useState } from 'react';

import type { CalibrationTier } from '../api/client';
import { useMatch } from '../state/match';

/** 观战 / 复盘控制条：单步、自动播放、调速、时间轴预览、接管、分叉、导出与标定标注。 */
export function SpectateBar() {
  const m = useMatch();
  const view = m.view;
  const [scrub, setScrub] = useState(0);
  const [playerTier, setPlayerTier] = useState<CalibrationTier | ''>('');
  const [pairId, setPairId] = useState('');
  useEffect(() => {
    setScrub(view?.step ?? 0);
  }, [view?.step, view?.match_id]);
  if (!view) {
    return null;
  }
  const spectate = view.mode === 'ai_vs_ai' || view.mode === 'replay' || view.can.takeover;
  if (!spectate) {
    return null;
  }
  const thinking = view.thinking != null;
  return (
    <div className="spectate">
      <span className="spectate__label">{view.mode === 'replay' ? '复盘' : '观战'}</span>
      <button
        type="button"
        className="btn btn--sm"
        onClick={() => void m.aiStep()}
        disabled={!view.can.ai_step || thinking || m.busy}
      >
        单步
      </button>
      <button
        type="button"
        className={`btn btn--sm ${m.autoPlay ? 'btn--gold' : ''}`}
        onClick={() => void m.setAuto(!m.autoPlay)}
        disabled={view.done || (!view.can.ai_step && !m.autoPlay)}
      >
        {m.autoPlay ? '暂停' : '自动播放'}
      </button>
      <label className="spectate__speed">
        速度
        <select
          value={m.autoInterval}
          onChange={(event) => void m.setAuto(m.autoPlay, Number(event.target.value))}
        >
          <option value={1500}>慢</option>
          <option value={600}>中</option>
          <option value={200}>快</option>
        </select>
      </label>
      <span className="spectate__sep" />
      <span className="spectate__step">第 {view.step} 步</span>
      <input
        className="spectate__scrub"
        type="range"
        min={0}
        max={Math.max(view.step, 1)}
        value={scrub}
        onChange={(event) => setScrub(Number(event.target.value))}
        onPointerUp={() => scrub !== view.step && void m.previewStep(scrub)}
        onKeyUp={() => scrub !== view.step && void m.previewStep(scrub)}
        disabled={thinking || view.step === 0}
        title="拖动后松手预览该步，确认后才回退"
      />
      <span className="spectate__sep" />
      {view.can.takeover ? (
        <>
          <button type="button" className="btn btn--sm" onClick={() => void m.takeover(0)} disabled={thinking}>
            接管席 0
          </button>
          <button type="button" className="btn btn--sm" onClick={() => void m.takeover(1)} disabled={thinking}>
            接管席 1
          </button>
        </>
      ) : null}
      <button type="button" className="btn btn--sm" onClick={() => void m.fork()} disabled={view.mode !== 'replay' || thinking}>
        从此处分叉
      </button>
      <select
        aria-label="复盘导出玩家分段"
        value={playerTier}
        onChange={(event) => setPlayerTier(event.target.value as CalibrationTier | '')}
        title="可选：导出对局记录时附加真人标定分段"
        style={{ height: '26px', fontSize: '12px' }}
      >
        <option value="">分段：不标</option>
        <option value="casual">休闲玩家</option>
        <option value="skilled">进阶玩家</option>
        <option value="competitive">竞技选手</option>
      </select>
      <input
        type="text"
        aria-label="复盘导出配对编号"
        placeholder="配对编号"
        maxLength={64}
        value={pairId}
        onChange={(event) => setPairId(event.target.value)}
        title="可选：先/后手配对编号"
        style={{ width: '78px', height: '26px', fontSize: '12px', padding: '0 6px' }}
      />
      <button type="button" className="btn btn--sm" onClick={() => void m.exportLog({ playerTier, pairId })}>
        导出记录
      </button>
      <button
        type="button"
        className="btn btn--sm"
        onClick={() => void m.exportMistakes()}
        disabled={view.step === 0 || thinking}
        title="导出整局 >=8 pp 非弃权错题库"
      >
        导出错题库
      </button>
      <button type="button" className="btn btn--sm btn--primary" onClick={m.openVideoDialog} disabled={view.mode !== 'replay' || thinking}>
        导出视频
      </button>
    </div>
  );
}
