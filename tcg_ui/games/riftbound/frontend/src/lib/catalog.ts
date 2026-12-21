import type { CardCatalog } from '../api/types';

/** 卡面信息（统一从卡表取，字段缺失时回退）。 */
export interface CardInfo {
  name: string;
  enName: string;
  text: string;
  imageUrl: string;
  fallbackUrl: string;
}

function pick(raw: Record<string, unknown> | undefined, ...keys: string[]): string {
  if (!raw) {
    return '';
  }
  for (const key of keys) {
    const value = raw[key];
    if (typeof value === 'string' && value) {
      return value;
    }
  }
  return '';
}

/** 按卡牌 ID 取卡面信息；卡表缺记录时用兜底名。 */
export function cardInfo(catalog: CardCatalog, cardId: string | null | undefined, fallbackName = ''): CardInfo {
  const raw = (cardId ? catalog[cardId] : undefined) as Record<string, unknown> | undefined;
  return {
    name: pick(raw, 'zh_name', 'name_zh', 'name') || fallbackName || cardId || '未知卡牌',
    enName: pick(raw, 'en_name', 'name_en'),
    text: pick(raw, 'zh_text', 'text_zh', 'text', 'en_text', 'text_en') || '（暂无规则文本）',
    imageUrl: pick(raw, 'image_url', 'image'),
    fallbackUrl: pick(raw, 'fallback_image_url', 'image_alt'),
  };
}
