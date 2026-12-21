use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 跨模块共享的声明式卡组。
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeckSpec {
    pub game_id: String,
    pub name: String,
    pub target_format: Option<String>,
    pub sections: BTreeMap<String, Vec<DeckEntry>>,
    pub metadata: DeckMeta,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeckEntry {
    pub card_id: String,
    pub count: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_printing_id: Option<String>,
}

/// 卡组来源、赛事和血统信息。
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DeckMeta {
    pub origin_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_ref: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_deck_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeckError {
    EmptyGame,
    EmptySection,
    EmptyCard { section: String },
    EmptyCount { section: String, card_id: String },
}

impl fmt::Display for DeckError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGame => write!(output, "卡组缺少游戏标识"),
            Self::EmptySection => write!(output, "卡组存在空分区名"),
            Self::EmptyCard { section } => write!(output, "卡组分区 {section} 存在空卡牌标识"),
            Self::EmptyCount { section, card_id } => {
                write!(output, "卡组分区 {section} 的 {card_id} 张数为零")
            }
        }
    }
}

impl std::error::Error for DeckError {}

impl DeckSpec {
    /// 对游戏与各分区的规范化玩法身份和张数组合计算 SHA-256。
    pub fn deck_sha256(&self) -> Result<String, DeckError> {
        if self.game_id.is_empty() {
            return Err(DeckError::EmptyGame);
        }
        let mut digest = Sha256::new();
        digest.update(b"tcg.deck.v1\0");
        hash_text(&mut digest, &self.game_id);
        let active_sections = self
            .sections
            .values()
            .filter(|entries| !entries.is_empty())
            .count();
        digest.update((active_sections as u64).to_le_bytes());
        for (section, entries) in &self.sections {
            if section.is_empty() {
                return Err(DeckError::EmptySection);
            }
            if entries.is_empty() {
                continue;
            }
            let mut counts = BTreeMap::<&str, u64>::new();
            for entry in entries {
                if entry.card_id.is_empty() {
                    return Err(DeckError::EmptyCard {
                        section: section.clone(),
                    });
                }
                if entry.count == 0 {
                    return Err(DeckError::EmptyCount {
                        section: section.clone(),
                        card_id: entry.card_id.clone(),
                    });
                }
                *counts.entry(&entry.card_id).or_default() += u64::from(entry.count);
            }
            hash_text(&mut digest, section);
            digest.update((counts.len() as u64).to_le_bytes());
            for (card_id, count) in counts {
                hash_text(&mut digest, card_id);
                digest.update(count.to_le_bytes());
            }
        }
        Ok(format!("{:x}", digest.finalize()))
    }
}

fn hash_text(digest: &mut Sha256, value: &str) {
    digest.update((value.len() as u64).to_le_bytes());
    digest.update(value.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(card_id: &str, count: u8) -> DeckEntry {
        DeckEntry {
            card_id: card_id.into(),
            count,
            preferred_printing_id: None,
        }
    }

    #[test]
    fn presentation_and_order_leave_the_fingerprint_unchanged() {
        let mut deck = DeckSpec {
            game_id: "example".into(),
            name: "Reference".into(),
            target_format: Some("first".into()),
            sections: BTreeMap::from([("main".into(), vec![entry("b", 1), entry("a", 3)])]),
            metadata: DeckMeta::default(),
        };
        let original = deck.deck_sha256().unwrap();
        let cards = deck.sections.get_mut("main").unwrap();
        cards[0].preferred_printing_id = Some("artwork:alternate".into());
        assert_eq!(original, deck.deck_sha256().unwrap());

        deck.name = "Display name".into();
        deck.target_format = Some("second".into());
        deck.metadata.tags.push("featured".into());
        deck.sections.insert(
            "main".into(),
            vec![entry("a", 1), entry("a", 2), entry("b", 1)],
        );
        deck.sections.insert("side".into(), vec![]);
        assert_eq!(original, deck.deck_sha256().unwrap());

        deck.sections.get_mut("main").unwrap()[0].count = 2;
        assert_ne!(original, deck.deck_sha256().unwrap());
    }
}
