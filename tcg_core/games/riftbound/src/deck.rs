//! Native constructed restrictions on top of the shared archived deck validator.

use std::collections::BTreeSet;

use tcg_core::{
    CardDefId,
    deck_validator::{
        ArchivedConstraint, ConstraintContext, ConstraintDecision, DeckValidator, DeckViolation,
        LegalityPolicy, ResolvedDeck, ResolvedDeckEntry,
    },
};
use tcg_ir::card_payload::{CardPayload, PayloadValue};
use tcg_pack::{ArchivedCardDef, ArchivedExprNode, ArchivedGamePack, DeckSpec, PackView};

const CONSTRUCTED: &str = "constructed_duel_identity";
const LEGEND: &str = "legend";
const CHAMPION: &str = "chosen_champion";
const MAIN: &str = "main";
const SIDE: &str = "sideboard";
const RUNE: &str = "runes";
const BATTLEFIELD: &str = "battlefields";
const EXTRA_LEGEND: &str = "extra_legends";

/// Validate a constructed list against its archived Standard format.
/// The chosen champion occupies the separate one-card section. The shared
/// copy-limit check still counts it together with the other main and side cards.
pub fn validate_constructed(
    pack: &PackView<'_>,
    deck: &DeckSpec,
) -> Result<ResolvedDeck, Vec<DeckViolation>> {
    validate_constructed_with_policy(pack, deck, LegalityPolicy::Standard)
}

/// For offline replays, waive only the banlist and enforce every other constructed rule.
pub fn validate_constructed_with_policy(
    pack: &PackView<'_>,
    deck: &DeckSpec,
    policy: LegalityPolicy,
) -> Result<ResolvedDeck, Vec<DeckViolation>> {
    let validator = constructed_validator_with_policy(pack, policy).map_err(|error| vec![error])?;
    validate_constructed_with(&validator, deck)
}

pub(crate) fn constructed_validator_with_policy<'a>(
    pack: &PackView<'a>,
    policy: LegalityPolicy,
) -> Result<DeckValidator<'a>, DeckViolation> {
    // V136 stores per-card limits but no format-wide default. The same name
    // can occupy at most three slots across main, chosen champion and sideboard.
    Ok(constructed_validator(pack)?.with_policy(policy, 3))
}

pub(crate) fn constructed_validator<'a>(
    pack: &PackView<'a>,
) -> Result<DeckValidator<'a>, DeckViolation> {
    if pack.header.game_id != "riftbound" {
        return Err(DeckViolation::GameMismatch {
            deck: "riftbound".into(),
            pack: pack.header.game_id.into(),
        });
    }
    DeckValidator::new(pack)
}

pub(crate) fn validate_constructed_with(
    validator: &DeckValidator<'_>,
    deck: &DeckSpec,
) -> Result<ResolvedDeck, Vec<DeckViolation>> {
    let mut identity_checked = false;
    let result = validator.validate_with(deck, |context| {
        if context.constraint.is_enabled_format(CONSTRUCTED) {
            identity_checked = true;
            decision(check_identity(&context))
        } else if let ArchivedConstraint::Card { card, root } = context.constraint {
            decision(check_extra_permission(&context, card, root))
        } else {
            ConstraintDecision::Unsupported
        }
    })?;
    if !identity_checked {
        return Err(vec![DeckViolation::InvalidPackData {
            field: CONSTRUCTED,
            index: None,
        }]);
    }
    Ok(result)
}

#[derive(Debug)]
struct Violation {
    code: &'static str,
    detail: String,
}

fn violation(code: &'static str, detail: impl Into<String>) -> Violation {
    Violation {
        code,
        detail: detail.into(),
    }
}

fn invalid_payload() -> Violation {
    violation("payload", "invalid archived constructed-deck data")
}

fn decision(check: Result<(), Violation>) -> ConstraintDecision {
    match check {
        Ok(()) => ConstraintDecision::Satisfied,
        Err(error) => ConstraintDecision::Violation {
            code: error.code.into(),
            detail: error.detail,
        },
    }
}

fn entries<'a>(deck: &'a ResolvedDeck, section: &str) -> &'a [ResolvedDeckEntry] {
    deck.sections.get(section).map_or(&[], Vec::as_slice)
}

fn card(pack: &ArchivedGamePack, id: CardDefId) -> Result<&ArchivedCardDef, Violation> {
    pack.cards.get(id.0 as usize).ok_or_else(invalid_payload)
}

fn pick(deck: &ResolvedDeck, section: &str) -> Result<CardDefId, Violation> {
    match entries(deck, section) {
        [entry] if entry.count == 1 => Ok(entry.card),
        _ => Err(violation(
            "section",
            format!("expected one card in {section}"),
        )),
    }
}

fn card_name<'a>(pack: &'a ArchivedGamePack, card: &ArchivedCardDef) -> Result<&'a str, Violation> {
    text(pack, card.name.to_native())
}

fn text(pack: &ArchivedGamePack, id: u32) -> Result<&str, Violation> {
    pack.strings
        .get(id as usize)
        .map(|value| value.as_str())
        .ok_or_else(invalid_payload)
}

struct CardTypeIds {
    legend: Option<u32>,
    unit: Option<u32>,
    gear: Option<u32>,
    spell: Option<u32>,
    rune: Option<u32>,
    battlefield: Option<u32>,
}

impl CardTypeIds {
    fn from_pack(pack: &ArchivedGamePack) -> Self {
        let mut ids = Self {
            legend: None,
            unit: None,
            gear: None,
            spell: None,
            rune: None,
            battlefield: None,
        };
        for symbol in pack.schema.symbols.iter() {
            let Some(kind) = pack.strings.get(symbol.kind.to_native() as usize) else {
                continue;
            };
            if kind.as_str() != "card_type" {
                continue;
            }
            let Some(name) = pack.strings.get(symbol.name.to_native() as usize) else {
                continue;
            };
            let id = symbol.id.to_native();
            match name.as_str() {
                "legend" => {
                    ids.legend.get_or_insert(id);
                }
                "unit" => {
                    ids.unit.get_or_insert(id);
                }
                "gear" => {
                    ids.gear.get_or_insert(id);
                }
                "spell" => {
                    ids.spell.get_or_insert(id);
                }
                "rune" => {
                    ids.rune.get_or_insert(id);
                }
                "battlefield" => {
                    ids.battlefield.get_or_insert(id);
                }
                _ => {}
            }
        }
        ids
    }
}

fn has_any_type(card: &ArchivedCardDef, ids: &[Option<u32>]) -> bool {
    ids.iter()
        .flatten()
        .any(|&id| super::has_type(card, id))
}

#[derive(Clone, Copy)]
struct Payload<'a> {
    inner: CardPayload<'a>,
}

impl<'a> Payload<'a> {
    fn new(pack: &'a ArchivedGamePack, card: &'a ArchivedCardDef) -> Self {
        Self {
            inner: CardPayload::new(pack, card),
        }
    }

    fn field(self, node: u32, name: &str) -> Result<Option<PayloadValue<'a>>, Violation> {
        self.inner.field(node, name).map_err(|_| invalid_payload())
    }

    fn object_field(
        self,
        root: &'a ArchivedExprNode,
        name: &str,
    ) -> Result<Option<PayloadValue<'a>>, Violation> {
        self.inner
            .node_field(root, name)
            .map_err(|_| invalid_payload())
    }

    fn string(self, value: PayloadValue<'a>) -> Result<&'a str, Violation> {
        value.as_str().ok_or_else(invalid_payload)
    }

    fn list(self, value: Option<PayloadValue<'a>>) -> Result<Vec<PayloadValue<'a>>, Violation> {
        match value {
            None => Ok(Vec::new()),
            Some(value) if value.is_null() => Ok(Vec::new()),
            Some(value) => value
                .list_items()
                .map(Iterator::collect)
                .map_err(|_| invalid_payload()),
        }
    }

    fn strings(self, node: u32, name: &str) -> Result<Vec<&'a str>, Violation> {
        self.list(self.field(node, name)?)?
            .into_iter()
            .map(|value| self.string(value))
            .collect()
    }

    fn tags(self, node: u32) -> Result<Vec<(&'a str, Option<&'a str>)>, Violation> {
        let mut tags = Vec::new();
        for item in self.list(self.field(node, "tags")?)? {
            let node = item.as_object().ok_or_else(invalid_payload)?;
            let name = self.field(node, "name")?.ok_or_else(invalid_payload)?;
            let category = match self.field(node, "category")? {
                None => None,
                Some(value) if value.is_null() => None,
                Some(value) => Some(self.string(value)?),
            };
            tags.push((self.string(name)?, category));
        }
        Ok(tags)
    }

    fn extra_legend_policy(self, root: u32) -> Result<Option<u32>, Violation> {
        let Some(deckbuilding) = self
            .field(root, "deckbuilding")?
            .and_then(PayloadValue::as_object)
        else {
            return Ok(None);
        };
        match self.field(deckbuilding, "extra_legends")? {
            None => Ok(None),
            Some(value) if value.is_null() => Ok(None),
            Some(value) => Ok(Some(value.as_object().ok_or_else(invalid_payload)?)),
        }
    }
}

fn identity<'a>(
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
    is_champion: bool,
) -> Result<&'a str, Violation> {
    let tags = Payload::new(pack, card).tags(card.payload_root.to_native())?;
    let mut names: Vec<_> = tags
        .iter()
        .filter_map(|(tag, class)| (*class == Some(LEGEND)).then_some(*tag))
        .collect();
    if names.is_empty() {
        names.extend(
            tags.iter()
                .filter_map(|(tag, class)| class.is_none().then_some(*tag)),
        );
        if is_champion && names.len() > 1 {
            let prefix = card_name(pack, card)?
                .split(',')
                .next()
                .ok_or_else(invalid_payload)?
                .trim();
            if names.contains(&prefix) {
                names.retain(|&tag| tag == prefix);
            }
        }
    }
    match names.as_slice() {
        [tag] => Ok(*tag),
        _ => Err(violation(
            "identity",
            "the card has no unambiguous Legend identity",
        )),
    }
}

fn allowed_section(
    pack: &ArchivedGamePack,
    card: &ArchivedCardDef,
    section: &str,
    kinds: &[Option<u32>],
) -> Result<(), Violation> {
    if has_any_type(card, kinds) {
        Ok(())
    } else {
        Err(violation(
            "section_type",
            format!("{} is not allowed in {section}", card_name(pack, card)?),
        ))
    }
}

fn check_identity(context: &ConstraintContext<'_>) -> Result<(), Violation> {
    let pack = context.pack;
    let deck = context.deck;
    let types = CardTypeIds::from_pack(pack);
    let legend = card(pack, pick(deck, LEGEND)?)?;
    let champion = card(pack, pick(deck, CHAMPION)?)?;
    allowed_section(pack, legend, LEGEND, &[types.legend])?;
    allowed_section(pack, champion, CHAMPION, &[types.unit])?;

    let legend_tag = identity(pack, legend, false)?;
    let legend_domains =
        Payload::new(pack, legend).strings(legend.payload_root.to_native(), "domains")?;
    let champion_types =
        Payload::new(pack, champion).strings(champion.payload_root.to_native(), "super_types")?;
    if !champion_types.contains(&"champion") || identity(pack, champion, true)? != legend_tag {
        return Err(violation(
            "champion",
            "the chosen champion must match the starting Legend",
        ));
    }

    let mut signature_total = 0;
    let mut has_extra_permission = false;
    let mut battlefield_names = BTreeSet::new();
    for section in [CHAMPION, MAIN, SIDE, RUNE, BATTLEFIELD, EXTRA_LEGEND] {
        let main_kinds = [types.unit, types.gear, types.spell];
        let rune_kinds = [types.rune];
        let bf_kinds = [types.battlefield];
        let legend_kinds = [types.legend];
        let kinds: &[Option<u32>] = match section {
            CHAMPION | MAIN | SIDE => &main_kinds,
            RUNE => &rune_kinds,
            BATTLEFIELD => &bf_kinds,
            EXTRA_LEGEND => &legend_kinds,
            _ => unreachable!("the constructed sections are fixed"),
        };
        for entry in entries(deck, section) {
            let definition = card(pack, entry.card)?;
            allowed_section(pack, definition, section, kinds)?;
            if section == BATTLEFIELD
                && (entry.count != 1 || !battlefield_names.insert(definition.name_key.to_native()))
            {
                return Err(violation(
                    "battlefield_names",
                    "the three battlefields must be distinct",
                ));
            }
            let payload = Payload::new(pack, definition);
            let root = definition.payload_root.to_native();
            if matches!(section, MAIN | SIDE | CHAMPION | RUNE)
                && payload.strings(root, "domains")?.iter().any(|domain| {
                    !matches!(*domain, "neutral" | "colorless") && !legend_domains.contains(domain)
                })
            {
                return Err(violation(
                    "domains",
                    format!(
                        "{} is outside the starting Legend's domains",
                        card_name(pack, definition)?
                    ),
                ));
            }
            if matches!(section, MAIN | SIDE | CHAMPION) {
                if payload.strings(root, "super_types")?.contains(&"signature") {
                    signature_total += entry.count;
                    if !payload
                        .tags(root)?
                        .iter()
                        .any(|(tag, _)| *tag == legend_tag)
                    {
                        return Err(violation(
                            "signature_identity",
                            format!(
                                "{} must match the starting Legend",
                                card_name(pack, definition)?
                            ),
                        ));
                    }
                }
                has_extra_permission |= payload.extra_legend_policy(root)?.is_some();
            }
        }
    }
    if signature_total > 3 {
        return Err(violation(
            "signature_count",
            "at most three signature cards across the main deck and sideboard are allowed",
        ));
    }
    if !has_extra_permission && !entries(deck, EXTRA_LEGEND).is_empty() {
        return Err(violation(
            "extra_legend",
            "extra Legends require a matching allowance in the deck",
        ));
    }
    Ok(())
}

fn check_extra_permission(
    context: &ConstraintContext<'_>,
    id: CardDefId,
    allowance: &ArchivedExprNode,
) -> Result<(), Violation> {
    let definition = card(context.pack, id)?;
    let payload = Payload::new(context.pack, definition);
    let mut source_selected = false;
    for section in payload.list(payload.object_field(allowance, "enabled_if_card_in")?)? {
        let sections = match payload.string(section)? {
            "main_deck" => &([CHAMPION, MAIN])[..],
            "sideboard" => &([SIDE])[..],
            _ => return Err(invalid_payload()),
        };
        source_selected |= sections.iter().any(|section| {
            entries(context.deck, section)
                .iter()
                .any(|entry| entry.card == id)
        });
    }
    if !source_selected {
        return Err(violation(
            "extra_legend",
            "the extra Legend allowance must come from a main or side card",
        ));
    }
    let count = |name| {
        payload
            .object_field(allowance, name)?
            .and_then(PayloadValue::as_u16)
            .ok_or_else(invalid_payload)
    };
    let (minimum, maximum) = (count("min_count")?, count("max_count")?);
    let selected = entries(context.deck, EXTRA_LEGEND);
    let actual: u16 = selected.iter().map(|entry| entry.count).sum();
    if !(minimum..=maximum).contains(&actual) {
        return Err(violation(
            "extra_legend_count",
            format!("choose between {minimum} and {maximum} extra Legends"),
        ));
    }
    let enabled = |name| {
        Ok(payload
            .object_field(allowance, name)?
            .and_then(PayloadValue::as_bool)
            == Some(true))
    };
    let unique_by_name = enabled("unique_by_name")?;
    let mut names = BTreeSet::new();
    if enabled("exclude_starting_legend")? {
        let starting = card(context.pack, pick(context.deck, LEGEND)?)?;
        names.insert(starting.name_key.to_native());
    }
    for entry in selected {
        let key = card(context.pack, entry.card)?.name_key.to_native();
        if names.contains(&key) || (unique_by_name && entry.count != 1) {
            return Err(violation(
                "extra_legend_names",
                "extra Legends must differ from each other and the starting Legend",
            ));
        }
        if unique_by_name {
            names.insert(key);
        }
    }
    Ok(())
}
