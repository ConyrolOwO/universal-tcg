import { useLayoutEffect, useMemo, useRef } from 'react';

import type { BallotCandidate, SeatView } from '../api/types';
import { useMatch } from '../state/match';
import { ActionBar } from './ActionBar';
import { ArrowLayer, type Arrow } from './ArrowLayer';
import { BaseZone } from './BaseZone';
import { Battlefield } from './Battlefield';
import { CardPreview } from './CardPreview';
import { ChainStack } from './ChainStack';
import { DeckChoices, DisclosureTools, useDisclosures } from './Disclosures';
import { GuidancePanel } from './GuidancePanel';
import { HandFan } from './HandFan';
import { RuneRow } from './RuneRow';
import { SeatStrip } from './SeatStrip';
import { ZoneModal } from './ZoneModal';
import type { TableCommonProps } from './props';

type SeatWithBase = SeatView & { base_zone_id?: number };

function Chooser({
  candidates,
  onPick,
  onClose,
  onHover,
}: {
  candidates: BallotCandidate[];
  onPick: (idx: number) => void;
  onClose: () => void;
  onHover: (candidate: BallotCandidate | null) => void;
}) {
  return (
    <div className="chooser" role="dialog" aria-label="选择动作">
      <div className="chooser__title">
        {candidates.length > 1 &&
        candidates.every((item) => item.subject?.handle === candidates[0].subject?.handle)
          ? `「${candidates[0].subject?.name ?? '这张牌'}」有多种打法，选一个`
          : '这一步有多个候选，选一个'}
      </div>
      {candidates.map((candidate) => (
        <button
          type="button"
          className="chooser__item"
          key={candidate.idx}
          onClick={() => onPick(candidate.idx)}
          onPointerEnter={() => onHover(candidate)}
          onPointerLeave={() => onHover(null)}
        >
          <span>{candidate.label_zh}</span>
          {candidate.cost ? (
            <span className="chip chip--energy">
              {candidate.cost.energy} 费{candidate.cost.power ? ` · ${candidate.cost.power} 力` : ''}
            </span>
          ) : null}
        </button>
      ))}
      <button type="button" className="btn btn--sm" onClick={onClose}>
        取消
      </button>
    </div>
  );
}

/** 牌桌：双方信息条、符文区、基地、战场、手牌、行动条、连锁栈与指向层。 */
export function Table() {
  const m = useMatch();
  const rootRef = useRef<HTMLDivElement>(null);
  const view = m.view;
  const disclosure = useDisclosures(view, m.isPreview);

  // 同一 DOM 节点可能在换席、失去查看权限后直接变成牌背，不会触发 pointerleave。
  useLayoutEffect(() => {
    if (m.preview) m.hidePreview();
  }, [view?.match_id, view?.viewer_seat, view?.disclosures?.viewer_seat, view?.revision, view?.step, m.isPreview]);

  const arrows = useMemo<Arrow[]>(() => {
    const out: Arrow[] = [];
    if (!view) {
      return out;
    }
    if (m.drag) {
      out.push({ from: { handle: m.drag.handle }, to: { point: { x: m.drag.x, y: m.drag.y } }, tone: 'drag' });
    }
    const item = m.hoverChainId != null ? view.chain.find((entry) => entry.id === m.hoverChainId) : undefined;
    const source = item?.source;
    if (source) {
      item.targets.forEach((target, index) => {
        out.push({
          // 来源卡可能已不在牌桌上（例如从手牌打出的法术），优先从连锁项出发
          from: item.id != null ? { chainId: item.id } : { handle: source.handle },
          to: { handle: target.handle },
          tone: item.kind === 'spell' ? 'spell' : 'attack',
          order: index + 1,
        });
      });
    }
    const candidate = m.hoverCandidate;
    if (candidate?.subject) {
      if (candidate.target) {
        out.push({ from: { handle: candidate.subject.handle }, to: { handle: candidate.target.handle }, tone: 'spell' });
      } else if (candidate.destination) {
        out.push({
          from: { handle: candidate.subject.handle },
          to: { zoneId: candidate.destination.zone_id ?? undefined },
          tone: 'spell',
        });
      }
    }
    return out;
  }, [view, m.drag, m.hoverChainId, m.hoverCandidate]);

  if (!view) {
    return null;
  }
  const viewer = view.viewer_seat;
  const self = view.seats[viewer] as SeatWithBase;
  const opp = view.seats[1 - viewer] as SeatWithBase;
  const ballot = view.ballot;
  const targetKinds = ['SelectSpellTarget', 'SelectTarget', 'Target', 'SelectChainSpell', 'PickRevealedHand', 'RevealedHand'];
  const isTargetBallot = ballot?.candidates.some((candidate) => targetKinds.includes(candidate.kind)) ?? false;
  const isResponseWindow = ballot?.candidates.some((candidate) => candidate.kind === 'Pass') ?? false;
  const directTargets = new Set<number>();
  for (const candidate of ballot?.candidates ?? []) {
    if (targetKinds.includes(candidate.kind) && candidate.affordable !== false) {
      if (candidate.subject) {
        directTargets.add(candidate.subject.handle);
      }
      if (candidate.target) {
        directTargets.add(candidate.target.handle);
      }
    }
  }
  const targetHandles = new Set<number>([...m.targetHandles, ...directTargets]);
  const focus = m.hoverCandidate;
  if (focus?.target) targetHandles.add(focus.target.handle);
  const targets = new Set(m.targetZoneIds);
  if (focus?.destination?.zone_id != null) targets.add(focus.destination.zone_id);
  const playableHandles = new Set<number>([...m.playableHandles].filter((handle) => !targetHandles.has(handle)));
  const dimOthers =
    ballot != null && (m.selectedHandle != null || isTargetBallot || isResponseWindow || ballot.kind !== 'Option');
  const common: TableCommonProps = {
    catalog: m.catalog,
    viewerSeat: viewer,
    playableHandles,
    selectedHandle: focus?.subject?.handle ?? m.selectedHandle,
    targetHandles,
    targetZoneIds: targets,
    pickedOrder: m.pickedOrder,
    allocByHandle: m.allocByHandle,
    dimOthers,
    onEntityClick: m.isPreview ? () => {} : m.clickHandle,
    onEntityPointerDown: m.isPreview ? () => {} : m.startDrag,
    onZoneClick: m.isPreview ? () => {} : m.clickZone,
    onAllocDelta: m.adjustAlloc,
    onPreview: m.showPreview,
    onPreviewEnd: m.hidePreview,
    onOpenZone: m.openZone,
  };

  const top = Math.max(...view.scores);
  const banner = view.done
    ? { cls: 'ended', text: `对局结束 · ${view.winner_seat == null ? '和局' : view.winner_seat === viewer ? '我方获胜' : '对手获胜'}（${view.scores[viewer]} : ${view.scores[1 - viewer]}）` }
    : view.chain.length
      ? { cls: 'chain', text: `连锁响应窗口 · ${view.chain.length} 项，链顶先结算` }
      : view.showdown
        ? { cls: 'showdown', text: `交锋中 · ${view.showdown.zone}` }
        : top >= view.goal - 1
          ? { cls: 'matchpoint', text: `赛点警告 · ${top} / ${view.goal}` }
          : null;

  const handHint = view.done
    ? ''
    : self.hand.count === 0
      ? '手牌为空'
      : `${opp.name} 行动中`;
  const strip = {
    common,
    disclosures: view.disclosures,
    onDeck: disclosure.onDeck,
    onSnapshot: disclosure.onSnapshot,
  };
  const modal = disclosure.modal ?? (m.zoneModal && { ...m.zoneModal, onClose: m.closeZone });

  return (
    <div className="table" ref={rootRef}>
      <div className="table__area table__area--opp-strip">
        <SeatStrip seat={opp} side="opp" {...strip} />
      </div>
      <div className="table__area table__area--opp-runes">
        <RuneRow runes={opp.runes} label="对手符文" common={common} />
        <DisclosureTools view={view} notices={disclosure.notices} />
      </div>
      <div className="table__area table__area--opp-base">
        <BaseZone zoneId={opp.base_zone_id ?? 19} label="对手基地" cards={opp.base} common={common} />
        {banner ? <div className={`table__banner table__banner--${banner.cls}`}>{banner.text}</div> : null}
      </div>
      <div className="table__battlefields">
        {view.battlefields.map((bf) => (
          <Battlefield
            key={bf.zone_id}
            bf={bf}
            showdownZoneId={view.showdown?.zone_id ?? null}
            common={common}
          />
        ))}
      </div>
      <div className="table__area table__area--my-base">
        <BaseZone zoneId={self.base_zone_id ?? 7} label="我方基地" cards={self.base} common={common} />
      </div>
      <div className="table__area table__area--my-runes">
        <RuneRow runes={self.runes} label="我方符文" common={common} />
      </div>
      <div className="table__area table__area--my-strip">
        <SeatStrip seat={self} side="self" {...strip} />
      </div>
      <div className="table__area table__area--hand">
        <HandFan cards={self.hand.cards ?? self.hand.revealed_cards ?? []} common={common} hint={handHint} />
        <GuidancePanel view={view} catalog={m.catalog} />
        {!m.isPreview && <DeckChoices view={view} common={common} />}
      </div>
      <ActionBar />
      <ChainStack items={view.chain} common={common} hoverId={m.hoverChainId} onHover={m.hoverChain} />
      <ArrowLayer rootRef={rootRef} arrows={arrows} />
      {m.drag ? <div className="drag-ghost" style={{ left: m.drag.x, top: m.drag.y }} /> : null}
      {m.chooser ? (
        <Chooser
          candidates={m.chooser}
          onPick={m.choose}
          onClose={m.closeChooser}
          onHover={m.setHoverCandidate}
        />
      ) : null}
      {m.preview ? (
        <CardPreview card={m.preview.card} catalog={m.catalog} x={m.preview.x} y={m.preview.y} />
      ) : null}
      {modal ? (
        <ZoneModal
          {...modal}
          catalog={m.catalog}
          onClose={() => { m.hidePreview(); modal.onClose(); }}
          onPreview={m.showPreview}
          onPreviewEnd={m.hidePreview}
        />
      ) : null}
    </div>
  );
}
