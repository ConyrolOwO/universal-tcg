import { createTransport, type ChoiceSchema, type GameUiPlugin } from "../../../../common/contracts/session";
import type { State } from "./core/session";

export const plugin: GameUiPlugin = {
  id: "ptcg",
  title: "宝可梦",
  format: "简中标准 · 双人 · AI 未启用",
  zones: ["战斗场", "备战区", "手牌", "奖赏卡", "牌库", "弃牌区"],
  transport: createTransport("/api/"),
  peer: { title: "符文战场", url: "http://127.0.0.1:8782" },
};

export function choiceSchema({ min, max, options, selection }: State): ChoiceSchema {
  const multiple = selection ?? (min !== 1 || max !== 1 || [
    "PayItem", "TakePrize", "PayRetreatEnergy", "SearchPokemon", "AttackChoice",
  ].includes(options[0]?.kind));
  return { kind: multiple ? "Set" : "Option", min, max, options: options.map(o => o.label) };
}
