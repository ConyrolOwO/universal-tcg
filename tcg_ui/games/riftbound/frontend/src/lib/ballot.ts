import type { AllocMeta, BallotCandidate, BallotView } from '../api/types';

/** 一个候选涉及的实体引用。 */
export interface CandidateRefs {
  subjectHandle: number | null;
  targetHandle: number | null;
  destinationZoneId: number | null;
}

/** 取出候选的主体 / 目标 / 落点引用（后端可能给 null）。 */
export function candidateRefs(candidate: BallotCandidate): CandidateRefs {
  return {
    subjectHandle: candidate.subject?.handle ?? null,
    targetHandle: candidate.target?.handle ?? null,
    destinationZoneId: candidate.destination?.zone_id ?? null,
  };
}

/** 不涉及牌桌实体的候选，或连锁目标选票（作为行动条直达按钮兜底）。 */
export function isQuickCandidate(candidate: BallotCandidate): boolean {
  if (candidate.kind === 'SelectChainSpell') {
    return true;
  }
  const refs = candidateRefs(candidate);
  return refs.subjectHandle == null && refs.targetHandle == null && refs.destinationZoneId == null;
}

/** 候选是否付得起（后端没给字段时按付得起处理）。 */
export function isAffordable(candidate: BallotCandidate): boolean {
  return candidate.affordable !== false;
}

/** 行动条上的快捷候选（只列付得起的）。 */
export function quickCandidates(ballot: BallotView): BallotCandidate[] {
  return ballot.candidates.filter((candidate) => isAffordable(candidate) && isQuickCandidate(candidate));
}

/** 当前选票里可操作的实体（用于呼吸高亮）。 */
export function playableHandles(ballot: BallotView): Set<number> {
  const out = new Set<number>();
  for (const candidate of ballot.candidates) {
    if (!isAffordable(candidate)) {
      continue;
    }
    const refs = candidateRefs(candidate);
    if (refs.subjectHandle != null) {
      out.add(refs.subjectHandle);
    }
    if (refs.targetHandle != null) {
      out.add(refs.targetHandle);
    }
  }
  return out;
}

/** 选中某个主体后，合法目标实体与落点区域（纯选区 / 单主体多落点选票也会直接高亮）。 */
export function legalTargets(
  ballot: BallotView,
  selectedHandle: number | null,
): { handles: Set<number>; zones: Set<number> } {
  const handles = new Set<number>();
  const zones = new Set<number>();
  const affordable = ballot.candidates.filter(isAffordable);
  for (const candidate of affordable) {
    const refs = candidateRefs(candidate);
    if (refs.subjectHandle == null && refs.targetHandle == null && refs.destinationZoneId != null) {
      zones.add(refs.destinationZoneId);
    }
  }
  const destOnly =
    affordable.length > 0 &&
    affordable.every((candidate) => {
      const refs = candidateRefs(candidate);
      return refs.subjectHandle != null && refs.targetHandle == null && refs.destinationZoneId != null;
    });
  const uniqueSubjects = new Set(
    affordable
      .map((candidate) => candidateRefs(candidate).subjectHandle)
      .filter((handle): handle is number => handle != null),
  );
  const activeSubject = selectedHandle ?? (destOnly && uniqueSubjects.size === 1 ? [...uniqueSubjects][0] : null);
  if (activeSubject == null) {
    return { handles, zones };
  }
  for (const candidate of affordable) {
    const refs = candidateRefs(candidate);
    if (refs.subjectHandle !== activeSubject) {
      continue;
    }
    if (refs.targetHandle != null) {
      handles.add(refs.targetHandle);
    }
    if (refs.destinationZoneId != null) {
      zones.add(refs.destinationZoneId);
    }
  }
  return { handles, zones };
}

/** 主体或目标是某实体的候选。 */
export function candidatesForHandle(ballot: BallotView, handle: number): BallotCandidate[] {
  return ballot.candidates.filter((candidate) => {
    if (!isAffordable(candidate)) {
      return false;
    }
    const refs = candidateRefs(candidate);
    return refs.subjectHandle === handle || refs.targetHandle === handle;
  });
}

/** 落点是某区域（且主体匹配已选实体）的候选。 */
export function candidatesForZone(
  ballot: BallotView,
  zoneId: number,
  selectedHandle: number | null,
): BallotCandidate[] {
  return ballot.candidates.filter((candidate) => {
    if (!isAffordable(candidate)) {
      return false;
    }
    const refs = candidateRefs(candidate);
    if (refs.destinationZoneId !== zoneId) {
      return false;
    }
    return selectedHandle == null || refs.subjectHandle === selectedHandle;
  });
}

/** 多选 / 排序 / 分配选票里，某实体对应的候选下标。 */
export function setCandidateIndex(ballot: BallotView, handle: number): number | null {
  for (const candidate of ballot.candidates) {
    const refs = candidateRefs(candidate);
    if (refs.subjectHandle === handle || refs.targetHandle === handle) {
      return candidate.idx;
    }
  }
  return null;
}

/** 已分配总量。 */
export function allocateUsed(alloc: Readonly<Record<number, number>>): number {
  let used = 0;
  for (const value of Object.values(alloc)) {
    used += value;
  }
  return used;
}

/** 分配是否可提交。 */
export function allocateValid(meta: AllocMeta | null, alloc: Readonly<Record<number, number>>): boolean {
  if (!meta) {
    return false;
  }
  const remaining = meta.budget - allocateUsed(alloc);
  return meta.allow_unused ? remaining >= 0 : remaining === 0;
}

/** 数值选票里取某个数值的候选。 */
export function amountCandidate(ballot: BallotView, value: number): BallotCandidate | null {
  return ballot.candidates.find((candidate) => candidate.amount === value) ?? null;
}
