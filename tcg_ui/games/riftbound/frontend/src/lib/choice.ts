import type { ChoiceSchema } from '../../../../../common/contracts/session';
import type { BallotView } from '../api/types';

export function projectChoice(ballot: BallotView): ChoiceSchema {
  const schema = ballot.schema;
  const kind = ballot.kind;
  return {
    kind: kind === 'Set' ? 'Set' : kind === 'Ordered' ? 'Ordered' : kind === 'Allocate' ? 'Allocate' : 'Option',
    min: schema.min ?? 1, max: schema.max ?? 1, total: schema.budget,
    options: kind === 'Amount' ? (ballot.amount_meta?.allowed ?? []).map(String)
      : ballot.candidates.map(c => c.label_zh),
  };
}
