import { choiceHint } from '../../../../../common/contracts/session';
import { projectChoice } from '../lib/choice';
import type { ReactNode } from 'react';

import { allocateUsed, allocateValid } from '../lib/ballot';
import { useMatch } from '../state/match';

const PASS_KINDS = new Set(['Pass', 'EndTurn']);

/** 底部行动条：当前窗口说明 + 选票形态对应的快捷操作 + 思考态。 */
export function ActionBar() {
  const m = useMatch();
  const view = m.view;
  if (!view) {
    return null;
  }
  if (m.isPreview) {
    const isAiTurn = view.mode === 'pve' && view.active_seat !== view.viewer_seat;
    return (
      <div className="actionbar history-controls" aria-label="历史预览">
        <strong>
          只读预览 · T{view.turn} · 第 {view.step} 步{isAiTurn ? '（对手行动点）' : ''}
        </strong>
        <button type="button" className="btn btn--primary" onClick={m.returnLive}>
          返回当前
        </button>
        {view.mode === 'replay' && (
          <button type="button" className="btn" onClick={() => void m.fork(view.step)} disabled={m.busy}>从这里分叉</button>
        )}
      </div>
    );
  }
  const ballot = view.ballot;
  const allocMeta = ballot?.alloc_meta ?? null;
  const used = allocateUsed(m.alloc);
  const amountMeta = ballot?.amount_meta ?? null;
  const allowed = amountMeta?.allowed ?? [];
  const amountIndex = m.amount == null ? -1 : allowed.indexOf(m.amount);

  let hint = '';
  let main: ReactNode = null;
  if (view.done) {
    hint = '本局已结束，可授权导出完整复盘';
  } else if (!ballot) {
    hint = view.active_seat === view.viewer_seat ? '等待结算' : '对手行动中';
    if (view.can.ai_step) {
      main = (
        <button type="button" className="btn" onClick={() => void m.aiStep()} disabled={m.busy}>
          让 AI 走一步
        </button>
      );
    }
  } else if (ballot.kind === 'Option') {
    hint =
      m.selectedHandle != null
        ? '选择发光的目标或落点 · Esc 取消'
        : '点击发光卡牌直接出牌，或拖到目标 / 落点';
    main = (
      <>
        {m.quick.map((candidate) => (
          <button
            type="button"
            key={candidate.idx}
            className={`btn ${PASS_KINDS.has(candidate.kind) ? 'btn--gold' : ''}`}
            onClick={() => m.submitOption(candidate.idx)}
            disabled={m.busy}
            onPointerEnter={() => m.setHoverCandidate(candidate)}
            onPointerLeave={() => m.setHoverCandidate(null)}
          >
            {candidate.label_zh}
          </button>
        ))}
      </>
    );
  } else if (ballot.kind === 'Set' || ballot.kind === 'Ordered') {
    hint = ballot.kind === 'Ordered' ? '按顺序点选，序号即结算顺序；再点一次可撤销' : '在牌桌上点选；再点一次可撤销';
    main = (
      <>
        <span className="chip">已选 {m.setPrefix.length} 项</span>
        <button type="button" className="btn btn--primary" onClick={m.submitSet} disabled={!m.setCanStop || m.busy}>
          确认提交
        </button>
        <button type="button" className="btn" onClick={m.clearSet} disabled={!m.setPrefix.length || m.busy}>
          清空
        </button>
      </>
    );
  } else if (ballot.kind === 'Allocate') {
    hint = '在目标卡面上用 + / − 分配';
    main = (
      <>
        <div className="budget" aria-label="分配进度">
          <div
            className="budget__fill"
            style={{ width: `${allocMeta ? Math.min(100, (used / Math.max(1, allocMeta.budget)) * 100) : 0}%` }}
          />
        </div>
        <span className="chip chip--energy">
          剩余 {allocMeta ? allocMeta.budget - used : 0} / {allocMeta?.budget ?? 0}
        </span>
        <button
          type="button"
          className="btn btn--primary"
          onClick={m.submitAlloc}
          disabled={!allocateValid(allocMeta, m.alloc) || m.busy}
        >
          确认分配
        </button>
      </>
    );
  } else if (ballot.kind === 'Amount') {
    hint = ballot.prompt?.name ? `为「${ballot.prompt.name}」选择数值` : '选择数值';
    main = (
      <>
        <div className="stepper">
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => amountIndex > 0 && m.setAmount(allowed[amountIndex - 1])}
            disabled={amountIndex <= 0 || m.busy}
          >
            −
          </button>
          <span className="stepper__value">{m.amount ?? '–'}</span>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => amountIndex >= 0 && amountIndex < allowed.length - 1 && m.setAmount(allowed[amountIndex + 1])}
            disabled={amountIndex < 0 || amountIndex >= allowed.length - 1 || m.busy}
          >
            +
          </button>
        </div>
        <button type="button" className="btn btn--primary" onClick={m.submitAmount} disabled={m.amount == null || m.busy}>
          确认
        </button>
      </>
    );
  }

  return (
    <div className="actionbar">
      <div className="actionbar__info">
        <span className="actionbar__window">{view.done ? '对局结束' : view.window_zh || view.window}</span>
        <span className="actionbar__hint">{hint}</span>
      </div>
      {ballot ? (
        <span className="actionbar__kind">
          {ballot.kind} · {ballot.candidates.length}
        </span>
      ) : null}
      <div className="actionbar__main" aria-label={ballot ? choiceHint(projectChoice(ballot)) : '对局操作'}>{main}</div>
      <div className="actionbar__right">
        {view.thinking && view.thinking.kind !== 'analyze' ? (
          <span className="thinking">
            <i className="thinking__dot" />
            {view.thinking.agent_name} 思考中
            <button type="button" className="btn btn--sm" onClick={() => void m.cancelAi()}>
              取消
            </button>
          </span>
        ) : null}
        {view.mode === 'pve' || view.mode === 'hotseat' ? (
          <>
            <button
              type="button"
              className="btn btn--sm"
              onClick={() => void m.exportLog()}
              disabled={view.step === 0 || m.busy}
              title="局中仅导出当前席位摘要"
            >
              导出 JSON
            </button>
            <button
              type="button"
              className="btn btn--sm"
              onClick={m.openVideoDialog}
              disabled={view.step === 0 || m.busy}
              title="将当前对局渲染导出为 MP4 回放视频"
            >
              导出视频
            </button>
          </>
        ) : null}
        <button type="button" className="btn btn--sm" onClick={() => void m.undo()} disabled={!view.can.undo || m.busy}>
          悔棋
        </button>
      </div>
    </div>
  );
}
