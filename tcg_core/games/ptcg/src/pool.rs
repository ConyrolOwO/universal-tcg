use std::{collections::BTreeMap, fmt, sync::Arc};

use tcg_core::deck_validator::{
    ArchivedConstraint, ConstraintDecision, DeckValidator, DeckViolation,
};
use tcg_pack::{
    CardDefId, DeckEntry, DeckSpec,
    game_pack::{
        ArchivedCardDef, ArchivedCellValue, ArchivedGamePack, ArchivedLegalityStatus, PackView,
    },
};

const DECK_SIZE: usize = 60;
const COPY_LIMIT: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Pokemon,
    Evolution,
    Supporter,
    Tool,
    Stadium,
    BasicEnergy,
    Special,
    Item,
    OpeningItem,
}

impl Kind {
    const fn symbol(self) -> &'static str {
        match self {
            Self::Pokemon | Self::Evolution => "pokemon",
            Self::BasicEnergy | Self::Special => "energy",
            Self::OpeningItem | Self::Item | Self::Supporter | Self::Tool | Self::Stadium => {
                "trainer"
            }
        }
    }

    const fn subtype(self) -> &'static str {
        match self {
            Self::Pokemon | Self::BasicEnergy => "Basic",
            Self::OpeningItem | Self::Item => "Item",
            Self::Supporter => "Supporter",
            Self::Tool => "Tool",
            Self::Stadium => "Stadium",
            Self::Special => "Special",
            Self::Evolution => "Evolution",
        }
    }
}

struct Pin {
    key: &'static str,
    kind: Kind,
    gameplay_sha256: &'static str,
}

// Fixed printings from ptcg-reproduction-v1, resolved against the Expanded archive.
const PINS: [Pin; 9] = [
    Pin {
        key: "ptcg:swsh9-80",
        kind: Kind::Pokemon,
        gameplay_sha256: "390eae94b449954b1070505e56ec01e4edb0b5e4f74436701ee2086976a823ae",
    },
    Pin {
        key: "ptcg:svp-106",
        kind: Kind::Pokemon,
        gameplay_sha256: "57a59b5725f72cc081a47169c429128b5279b2896c80328f56a52bdc77d328ed",
    },
    Pin {
        key: "ptcg:me2pt5-276",
        kind: Kind::Pokemon,
        gameplay_sha256: "fb88cd227b2c8993aa57c990b93a8ac8a0e91450761d1abf13101355bd221038",
    },
    Pin {
        key: "ptcg:sv1-146",
        kind: Kind::Pokemon,
        gameplay_sha256: "57d42493bac4c5becdbe1e00b33b2a24a7c52a65c753ce1aac4c5586e7c633eb",
    },
    Pin {
        key: "ptcg:sv7-59",
        kind: Kind::Pokemon,
        gameplay_sha256: "2259d56b08119797fe23600d9b44c4299083b78552dbe647977b2c9639312450",
    },
    Pin {
        key: "ptcg:sve-6",
        kind: Kind::BasicEnergy,
        gameplay_sha256: "be42ba0d2da2804dbbca14b39d5a8b0bf993558b94afc847f9d6339b727c0191",
    },
    Pin {
        key: "ptcg:sve-4",
        kind: Kind::BasicEnergy,
        gameplay_sha256: "911e04b3a154b982820d2fe3123164eb98e8e442a90c612c07f28194a4c0aacd",
    },
    Pin {
        key: "ptcg:sve-5",
        kind: Kind::BasicEnergy,
        gameplay_sha256: "bcbe851f2bf3c18f8935a5cba1424c4b07f9ae361f03231557df89904af0f6d7",
    },
    Pin {
        key: "ptcg:sv1-196",
        kind: Kind::Item,
        gameplay_sha256: "5874ec67fefb74d7b158170d7f48dac3394fb134c4933a5bdb7a9ae312241bf4",
    },
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PoolCard<'a> {
    key: &'a str,
    name: &'a str,
    definition: CardDefId,
    kind: Kind,
}

#[derive(Clone)]
pub struct ReproductionPool<'a> {
    cards: Arc<[PoolCard<'a>]>,
    format: &'static str,
    content_sha256: [u8; 32],
    validator: Arc<DeckValidator<'a>>,
}

impl fmt::Debug for ReproductionPool<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReproductionPool")
            .field("content_sha256", &self.content_sha256)
            .field("cards", &self.cards)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PoolError {
    InvalidFormat,
    MissingCard(&'static str),
    InvalidCard(&'static str),
    DeckRules(DeckViolation),
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat => f.write_str("incompatible Pokémon ruleset or format"),
            Self::MissingCard(card) => write!(f, "missing archived reproduction card {card}"),
            Self::InvalidCard(card) => write!(
                f,
                "archived reproduction card {card} differs from its pinned definition"
            ),
            Self::DeckRules(error) => write!(f, "invalid archived deck rules: {error:?}"),
        }
    }
}

impl std::error::Error for PoolError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeckError {
    Size(usize),
    OutsidePool(CardDefId),
    Rules(Vec<DeckViolation>),
}

impl fmt::Display for DeckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Size(count) => write!(f, "deck contains {count} cards, expected {DECK_SIZE}"),
            Self::OutsidePool(card) => {
                write!(f, "definition {} is outside the playable pool", card.0)
            }
            Self::Rules(violations) => {
                write!(f, "deck violates the selected rules: {violations:?}")
            }
        }
    }
}

impl std::error::Error for DeckError {}

impl<'a> ReproductionPool<'a> {
    pub fn from_pack(view: &PackView<'a>) -> Result<Self, PoolError> {
        let pack = view.body;
        if view.header.game_id != "ptcg"
            || view.header.dialect_abi_version != 1
            || view.header.ir_abi_version != 1
            || view
                .body
                .legality
                .format
                .as_ref()
                .and_then(|id| string(pack, id.to_native()))
                != Some("expanded")
        {
            return Err(PoolError::InvalidFormat);
        }
        let cards = PINS
            .iter()
            .map(|pin| load_card(pack, pin))
            .collect::<Result<Vec<_>, _>>()?;
        let validator = Arc::new(DeckValidator::new(view).map_err(PoolError::DeckRules)?);
        Ok(Self {
            cards: cards.into(),
            format: "expanded",
            content_sha256: view.header.content_sha256,
            validator,
        })
    }

    /// Load a Simplified Chinese Standard snapshot. Cards without compiled
    /// rules stay in the archive for auditing and never enter legal decks.
    pub fn standard(view: &PackView<'a>) -> Result<Self, PoolError> {
        use tcg_pack::ArchivedSlotStatus;
        let pack = view.body;
        let label = |id: u32| string(pack, id);
        if view.header.game_id != "ptcg"
            || view.header.ir_abi_version != 1
            || view.header.dialect_abi_version != 1
            || pack
                .legality
                .format
                .as_ref()
                .and_then(|id| label(id.to_native()))
                != Some("standard")
            || pack
                .legality
                .region
                .as_ref()
                .and_then(|id| label(id.to_native()))
                != Some("cn")
            || pack.legality.cards.len() != pack.cards.len()
        {
            return Err(PoolError::InvalidFormat);
        }
        let mut cards = Vec::new();
        for (i, card) in pack.cards.iter().enumerate() {
            let legality = &pack.legality.cards[i];
            if !matches!(legality.status, ArchivedLegalityStatus::Legal) {
                continue;
            }
            let start = card.slots.start.to_native() as usize;
            let count = card.slots.len.to_native() as usize;
            let slots = pack
                .bytecode
                .slots
                .get(start..start + count)
                .ok_or(PoolError::InvalidFormat)?;
            if slots.is_empty()
                || slots
                    .iter()
                    .any(|s| matches!(s.status, ArchivedSlotStatus::Unimplemented))
            {
                continue;
            }
            let key = label(card.card_id.to_native()).ok_or(PoolError::InvalidFormat)?;
            let name = label(card.name.to_native()).ok_or(PoolError::InvalidFormat)?;
            let bad = || PoolError::InvalidCard("standard-cn");
            if label(card.payload_schema.to_native()) != Some("ptcg.card.v2")
                || !key.starts_with("ptcg:cn-")
            {
                return Err(bad());
            }
            let kind =
                match crate::printed::CardRules::from_archive(pack, card, name).ok_or_else(bad)? {
                    crate::printed::CardRules::Pokemon(p) if p.evolves_from.is_some() => {
                        Kind::Evolution
                    }
                    crate::printed::CardRules::Pokemon(_) => Kind::Pokemon,
                    crate::printed::CardRules::Energy(_) => Kind::BasicEnergy,
                    crate::printed::CardRules::Special(_) => Kind::Special,
                    crate::printed::CardRules::Stadium(_) => Kind::Stadium,
                    crate::printed::CardRules::Tool(_) => Kind::Tool,
                    k @ (crate::printed::CardRules::Item
                    | crate::printed::CardRules::Fossil(_)
                    | crate::printed::CardRules::Supporter) => {
                        if card.play_slot.is_none() {
                            return Err(bad());
                        }
                        if matches!(&k, crate::printed::CardRules::Fossil(p) if p.prizes == 0) {
                            Kind::OpeningItem
                        } else if matches!(
                            k,
                            crate::printed::CardRules::Item | crate::printed::CardRules::Fossil(_)
                        ) {
                            Kind::Item
                        } else {
                            Kind::Supporter
                        }
                    }
                };
            if legality.copy_limit.as_ref().map(|v| v.to_native())
                != (kind != Kind::BasicEnergy).then_some(4)
                || !has_subtype(pack, card, kind.subtype())
            {
                return Err(bad());
            }
            cards.push(PoolCard {
                key,
                name,
                definition: CardDefId(i as u32),
                kind,
            });
        }
        if cards.is_empty() {
            return Err(PoolError::InvalidFormat);
        }
        Ok(Self {
            cards: cards.into(),
            format: "standard",
            content_sha256: view.header.content_sha256,
            validator: Arc::new(DeckValidator::new(view).map_err(PoolError::DeckRules)?),
        })
    }

    pub fn definitions(&self) -> impl Iterator<Item = CardDefId> + '_ {
        self.cards.iter().map(|card| card.definition)
    }

    pub const fn content_sha256(&self) -> [u8; 32] {
        self.content_sha256
    }

    pub fn definition(&self, key: &str) -> Option<CardDefId> {
        self.cards
            .iter()
            .find(|card| card.key == key)
            .map(|card| card.definition)
    }

    pub fn key(&self, definition: CardDefId) -> Option<&'a str> {
        self.card(definition).map(|card| card.key)
    }

    pub fn name(&self, definition: CardDefId) -> Option<&'a str> {
        self.card(definition).map(|card| card.name)
    }

    pub fn is_basic_pokemon(&self, definition: CardDefId) -> bool {
        self.card(definition)
            .is_some_and(|card| card.kind == Kind::Pokemon)
    }

    pub(crate) fn can_start(&self, definition: CardDefId) -> bool {
        self.card(definition)
            .is_some_and(|card| matches!(card.kind, Kind::Pokemon | Kind::OpeningItem))
    }

    pub fn validate_deck(&self, deck: &[CardDefId]) -> Result<(), DeckError> {
        if deck.len() != DECK_SIZE {
            return Err(DeckError::Size(deck.len()));
        }
        let mut counts = BTreeMap::<&str, u8>::new();
        for &definition in deck {
            let key = self
                .key(definition)
                .ok_or(DeckError::OutsidePool(definition))?;
            *counts.entry(key).or_default() += 1;
        }
        let entries = counts
            .into_iter()
            .map(|(card_id, count)| DeckEntry {
                card_id: card_id.into(),
                count,
                preferred_printing_id: None,
            })
            .collect();
        let deck = DeckSpec {
            game_id: "ptcg".into(),
            name: String::new(),
            target_format: Some(self.format.into()),
            sections: BTreeMap::from([("main".into(), entries)]),
            metadata: Default::default(),
        };
        self.validator.validate_with(&deck, |context| {
            let ArchivedConstraint::Format { name, value } = context.constraint else {
                return ConstraintDecision::Unsupported;
            };
            match name {
                "main_deck_minimum_basic_pokemon" => {
                    let minimum = match value {
                        ArchivedCellValue::Unsigned(amount) => u16::try_from(amount.to_native()),
                        ArchivedCellValue::Int(amount) => u16::try_from(amount.to_native()),
                        _ => return ConstraintDecision::Unsupported,
                    };
                    let Ok(minimum) = minimum else { return ConstraintDecision::Unsupported; };
                    let basic_count: u16 = context.deck.sections["main"].iter()
                        .filter(|entry| self.is_basic_pokemon(entry.card))
                        .map(|entry| entry.count)
                        .sum();
                    if basic_count >= minimum {
                        ConstraintDecision::Satisfied
                    } else {
                        ConstraintDecision::Violation {
                            code: name.into(),
                            detail: format!("expected at least {minimum} Basic Pokémon, got {basic_count}"),
                        }
                    }
                }
                "copy_scope" if matches!(value, ArchivedCellValue::String(key)
                    if string(context.pack, key.to_native()) == Some(if self.format == "standard" {"zh_cn_printed_card_name"} else {"english_printed_card_name"})) =>
                    ConstraintDecision::Satisfied,
                "group_copy_limits" => {
                    let count:u16=context.deck.sections["main"].iter().filter(|entry|{
                        let card=&context.pack.cards[entry.card.0 as usize];
                        has_subtype(context.pack,card,"ace_spec") || has_subtype(context.pack,card,"ACE SPEC")
                    }).map(|entry|entry.count).sum();
                    if count<=1 { ConstraintDecision::Satisfied } else {
                        ConstraintDecision::Violation {code:name.into(),detail:"at most one ACE SPEC per deck".into()}
                    }
                }
                "copy_exceptions" | "v_union" => ConstraintDecision::Satisfied,
                _ => ConstraintDecision::Unsupported,
            }
        }).map_err(DeckError::Rules)?;
        Ok(())
    }

    fn card(&self, definition: CardDefId) -> Option<PoolCard<'a>> {
        self.cards
            .iter()
            .find(|card| card.definition == definition)
            .copied()
    }
}

fn load_card<'a>(pack: &'a ArchivedGamePack, pin: &Pin) -> Result<PoolCard<'a>, PoolError> {
    let mut matching = pack
        .cards
        .iter()
        .enumerate()
        .filter(|(_, card)| string(pack, card.card_id.to_native()) == Some(pin.key));
    let (index, card) = matching.next().ok_or(PoolError::MissingCard(pin.key))?;
    let role = pack.schema.symbols.iter().find_map(|symbol| {
        (string(pack, symbol.kind.to_native()) == Some("card_type")
            && string(pack, symbol.name.to_native()) == Some(pin.kind.symbol()))
        .then(|| symbol.id.to_native() as usize)
    });
    let valid_type = role.is_some_and(|role| {
        card.card_type_mask
            .get(role / 64)
            .is_some_and(|word| word.to_native() & (1 << (role % 64)) != 0)
    });
    let valid_legality = pack.legality.cards.get(index).is_some_and(|legality| {
        matches!(legality.status, ArchivedLegalityStatus::Legal)
            && legality.copy_limit.as_ref().map(|limit| limit.to_native())
                == (pin.kind != Kind::BasicEnergy).then_some(COPY_LIMIT as u16)
    });
    let (digest, remainder) = pin.gameplay_sha256.as_bytes().as_chunks::<2>();
    let valid_digest = remainder.is_empty()
        && digest.len() == card.gameplay_sha256.len()
        && card
            .gameplay_sha256
            .iter()
            .zip(digest)
            .all(|(&byte, &hex)| {
                hex == [
                    b"0123456789abcdef"[usize::from(byte >> 4)],
                    b"0123456789abcdef"[usize::from(byte & 15)],
                ]
            });
    if matching.next().is_some()
        || !valid_type
        || !valid_legality
        || !has_subtype(pack, card, pin.kind.subtype())
        || !valid_digest
    {
        return Err(PoolError::InvalidCard(pin.key));
    }
    let name = string(pack, card.name.to_native()).ok_or(PoolError::InvalidCard(pin.key))?;
    Ok(PoolCard {
        key: pin.key,
        name,
        definition: CardDefId(index as u32),
        kind: pin.kind,
    })
}

pub(crate) fn has_subtype(pack: &ArchivedGamePack, card: &ArchivedCardDef, subtype: &str) -> bool {
    let payload = &card.payload;
    let fields = (|| {
        let root = payload.nodes.get(card.payload_root.to_native() as usize)?;
        let start = root.fields.start.to_native() as usize;
        let end = start.checked_add(root.fields.len.to_native() as usize)?;
        let field = payload
            .operands
            .get(start..end)?
            .iter()
            .find(|field| string(pack, field.key.to_native()) == Some("subtypes"))?;
        let ArchivedCellValue::List(values) = &field.value else {
            return None;
        };
        let start = values.start.to_native() as usize;
        let end = start.checked_add(values.len.to_native() as usize)?;
        payload.operands.get(start..end)
    })();
    fields.is_some_and(|items| items.iter().any(|item| {
        matches!(&item.value, ArchivedCellValue::String(id) if string(pack, id.to_native()) == Some(subtype))
    }))
}

fn string(pack: &ArchivedGamePack, id: u32) -> Option<&str> {
    pack.strings.get(id as usize).map(|text| text.as_str())
}
