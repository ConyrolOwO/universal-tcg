import { plugin } from "../plugin";

export type Seat = 0 | 1;
export type Decks = [string[], string[]];
export type PendingCard = { key: string; name: string; reason: string; prints: string[] };
export type Attack = { name: string; cost: string[]; damage: string };

export interface Card {
  tags?: string[];
  id: string;
  key: string;
  name: string;
  kind: "pokemon" | "energy" | "trainer";
  element: string;
  hp: number;
  damage: number;
  retreat: number;
  cannotRetreat?: boolean;
  energy: string[];
  stage: string;
  attacks: Attack[];
  text: string;
  status?: string[];
  weakness?: string;
  resistance?: string;
  under?: string[];
  ability?: string;
  tool?: Card | null;
  tools?: Card[];
  mark?: string;
  prints?: string[];
  subtype?: string;
  ace?: boolean;
}

export interface Player {
  hand: Card[];
  handCount: number;
  active: Card | null;
  stadium?: Card | null;
  activeCount?: number;
  bench: Card[];
  benchCount?: number;
  benchLimit?: number;
  deck: number;
  prizes: number;
  shownPrizes?: Record<number, string>;
  discard: Card[];
  attached: boolean;
  retreated: boolean;
  supported: boolean;
}

export interface Choice {
  index: number;
  label: string;
  kind: string;
  subject?: string;
  target?: string;
  aux: number;
  card?: Card;
}

export interface State {
  revision: number;
  seat: Seat;
  turn: number;
  activePlayer: Seat;
  phase: string;
  players: [Player, Player];
  options: Choice[];
  min: number;
  max: number;
  selection?: boolean;
  logs: string[];
  winner?: Seat;
  reason?: string;
  format: string;
}

export const seatName = (seat: Seat) => seat === 0 ? "玩家 A" : "玩家 B";

export type Handoff = Pick<State, "revision" | "seat">;
export class StaleSeat extends Error {}

async function request<T>(path: string, body?: object): Promise<T> {
  const response = await plugin.transport.request(path, body ? {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  } : undefined);
  const data = await response.json().catch(() => null);
  if (response.status === 403 || response.status === 409) throw new StaleSeat(data?.error || "请同步对局");
  if (!response.ok || !data) throw new Error(data?.error || "无法连接本地对战服务，请检查服务并重试。");
  return data;
}

function command({ revision, seat }: Handoff) {
  return { revision, seat, request_id: crypto.randomUUID() };
}

export const session = {
  observe: () => request<Handoff>("state"),
  reveal: ({ revision, seat }: Handoff) => request<State>("reveal", { revision, seat }),
  answer: (view: Handoff, indices: number[]) => request<Handoff>("answer", { ...command(view), indices }),
  start: (view: Handoff, seed?: number, decks?: Decks) => request<Handoff>("new", { ...command(view), seed, decks }),
  drafts: () => request<Decks[]>("drafts"),
  cards: () => request<Card[]>("cards"),
  pending: () => request<PendingCard[]>("pending"),
  defaults: () => request<Decks>("default-decks"),
};
