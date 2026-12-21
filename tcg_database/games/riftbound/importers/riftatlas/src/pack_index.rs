//! Map RiftAtlas display names / card codes to frozen-pack `CardDefId`s.
//!
//! RiftAtlas publishes display names that are *usually* identical to the pack
//! card name, but its starter-set Legends are titled `<Champion>, <Title>` while
//! the frozen pack names them `<Title>, Starter`. That alias family is resolved
//! structurally instead of with a hand-written table.

use std::collections::HashMap;

use tcg_pack::{ArchivedGamePack, CardDefId};

use crate::model::Card;

pub struct CardIndex<'a> {
    pack: &'a ArchivedGamePack,
    legend_bit: Option<u32>,
    by_name: HashMap<String, CardDefId>,
    pub unmatched: std::cell::RefCell<Vec<String>>,
}

impl<'a> CardIndex<'a> {
    pub fn new(pack: &'a ArchivedGamePack) -> Self {
        let body = pack;
        let mut by_name: HashMap<String, CardDefId> = HashMap::new();
        for (index, card) in body.cards.iter().enumerate() {
            let name = body
                .strings
                .get(card.name.to_native() as usize)
                .map(|text| text.as_str())
                .unwrap_or_default();
            let key = normalize_name(name);
            if key.is_empty() {
                continue;
            }
            let definition = CardDefId(u32::try_from(index).expect("pack card count fits u32"));
            by_name.insert(key, definition);
        }
        Self {
            pack,
            legend_bit: pack.schema.symbols.iter().find_map(|symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
                let name = pack.strings.get(symbol.name.to_native() as usize)?;
                (kind.as_str() == "card_type" && name.as_str().eq_ignore_ascii_case("legend"))
                    .then(|| symbol.id.to_native())
            }),
            by_name,
            unmatched: std::cell::RefCell::new(Vec::new()),
        }
    }

    pub fn card_name(&self, definition: CardDefId) -> &str {
        self.pack
            .cards
            .get(definition.0 as usize)
            .and_then(|card| self.pack.strings.get(card.name.to_native() as usize))
            .map(|text| text.as_str())
            .unwrap_or("<missing>")
    }

    pub fn card_slug(&self, definition: CardDefId) -> &str {
        self.pack
            .cards
            .get(definition.0 as usize)
            .and_then(|card| self.pack.strings.get(card.card_id.to_native() as usize))
            .map(|text| text.as_str())
            .unwrap_or("<missing>")
    }

    /// Resolve a replay card (display name, card code) to a pack definition.
    pub fn resolve(&self, card: &Card) -> Result<CardDefId, String> {
        let key = normalize_name(&card.name);
        if let Some(&definition) = self.by_name.get(&key) {
            return Ok(definition);
        }
        // Starter Legend family: replay "Master Yi, Wuju Bladesman" is pack
        // "Wuju Bladesman, Starter"; replay "Lux, Lady of Luminosity" is pack
        // "Lady of Luminosity, Starter".
        if let Some((_champion, title)) = split_title(&card.name) {
            let starter = normalize_name(&format!("{title}, Starter"));
            if let Some(&definition) = self.by_name.get(&starter) {
                return Ok(definition);
            }
            // RiftAtlas titles a Legend as `<Champion>, <Legend title>` while the
            // pack stores the bare `<Legend title>`; accept that for Legends and
            // starter-printings only, so ordinary cards cannot collide.
            let bare = normalize_name(title);
            if let Some(&definition) = self.by_name.get(&bare)
                && (self.is_starter_like(definition) || self.is_legend(definition))
            {
                return Ok(definition);
            }
        }
        self.unmatched
            .borrow_mut()
            .push(format!("{} ({:?})", card.name, card.card_code));
        Err(format!(
            "card {:?} (code {:?}) has no pack definition",
            card.name, card.card_code
        ))
    }

    fn is_legend(&self, definition: CardDefId) -> bool {
        self.legend_bit.is_some_and(|bit| {
            self.pack.cards[definition.0 as usize]
                .card_type_mask
                .get((bit / 64) as usize)
                .is_some_and(|word| word.to_native() & (1_u64 << (bit % 64)) != 0)
        })
    }

    fn is_starter_like(&self, definition: CardDefId) -> bool {
        self.card_slug(definition).ends_with("-starter")
    }

    pub fn resolve_named(&self, name: &str, card_code: Option<&str>) -> Result<CardDefId, String> {
        let synthetic = Card {
            id: String::new(),
            card_code: card_code.map(str::to_owned),
            name: name.to_owned(),
            card_type: None,
            owner_player_id: None,
            source: None,
            exhausted: false,
            hidden: false,
            red_counter: 0,
            white_counter: 0,
            effective_might: None,
            attached_to_card_id: None,
            keywords: Vec::new(),
            accelerate_available: false,
            is_placeholder: false,
            has_when_you_play_me: false,
        };
        self.resolve(&synthetic)
    }
}

/// Lower-case, unify apostrophes / dashes and collapse whitespace.
pub fn normalize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut previous_space = true;
    for character in name.chars() {
        let mapped = match character {
            '\u{2019}' | '\u{2018}' | '`' | '\u{00b4}' => '\'',
            '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
            _ => character,
        };
        if mapped.is_whitespace() {
            if !previous_space {
                out.push(' ');
            }
            previous_space = true;
            continue;
        }
        previous_space = false;
        for lower in mapped.to_lowercase() {
            out.push(lower);
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn split_title(name: &str) -> Option<(&str, &str)> {
    let (champion, title) = name.split_once(", ")?;
    let champion = champion.trim();
    let title = title.trim();
    if champion.is_empty() || title.is_empty() {
        return None;
    }
    Some((champion, title))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_unifies_typography() {
        assert_eq!(normalize_name("Ornn\u{2019}s Forge"), "ornn's forge");
        assert_eq!(
            normalize_name("  Kai \u{2019}Sa,  Rebel "),
            "kai 'sa, rebel"
        );
        assert_eq!(normalize_name("A\u{2014}B"), "a-b");
    }

    #[test]
    fn starter_legend_alias_is_structural() {
        let (champion, title) = split_title("Master Yi, Wuju Bladesman").unwrap();
        assert_eq!(champion, "Master Yi");
        assert_eq!(
            normalize_name(&format!("{title}, Starter")),
            "wuju bladesman, starter"
        );
        assert_eq!(
            split_title("Lux, Lady of Luminosity").map(|(_, title)| title),
            Some("Lady of Luminosity")
        );
    }
}
