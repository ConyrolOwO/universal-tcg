//! SHA-256 deduplicated safe `'static` pack registry and reference deck loader.

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use rayon::prelude::*;
use serde::Deserialize;
#[cfg(test)]
use serde_json::Value;
use sha2::{Digest, Sha256};
use tcg_core::{CardDefId, deck_validator::LegalityPolicy, random::Xoshiro256PlusPlus};
use tcg_ir::{
    RuleProgram,
    activation_spec::read_activation_spec,
    play_spec::{TimingRef, read_play_spec},
};
use tcg_pack::{
    ArchivedGamePack, ArchivedSlotKind, ArchivedSlotStatus, DeckSpec,
    game_pack::{
        ArchivedBaseStatValue, ArchivedCardDef, ArchivedCellValue, ArchivedOperandCell,
        ArchivedSpan, PackBytes, PackView, PayloadTag, read_pack,
    },
    symbol_tag,
};
use tcg_riftbound::{
    duel::DuelRules,
    resources::{PowerRequirement, RuneDomain, RuneRules, printed_box},
    setup::PreparedOpening,
};

use crate::common::schema::{CARD_ID_OFFSET, CARD_STRUCT_DIM};

/// Compact O(1) read-only card metadata extracted once when a `.tcgpak` is loaded.
#[derive(Clone, Copy, Debug, Default)]
pub struct CardQuickMeta {
    pub has_printed_cost: bool,
    pub energy: u8,
    pub power: u8,
    /// Valid printed Power domains, in the bit order of Riftbound's `RuneDomain`.
    pub power_domains: u8,
    /// The single printed domain of a rune, in the same bit order.
    pub rune_domain_mask: u8,
    pub might: u8,
    pub is_unit: bool,
    pub is_spell: bool,
    pub is_gear: bool,
    pub is_rune: bool,
    pub is_legend: bool,
    pub is_battlefield: bool,
    pub is_reaction: bool,
    pub is_hidden: bool,
}

impl CardQuickMeta {
    pub(crate) fn type_category(self) -> usize {
        // A dual printing occupies the first matching slot in the frozen type
        // order. Complete type flags remain available for gameplay features.
        [
            self.is_unit,
            self.is_spell,
            self.is_gear,
            self.is_rune,
            self.is_legend,
            self.is_battlefield,
        ]
        .into_iter()
        .position(|present| present)
        .unwrap_or(6)
    }
}

/// One loaded tournament or reference deck along with its resolved card multiset.
#[derive(Clone, Debug)]
pub struct LoadedDeck {
    pub deck_id: String,
    pub spec: DeckSpec,
    /// Original physical copies from the main deck and chosen champion.
    pub main_counts: BTreeMap<CardDefId, u16>,
    pub rune_counts: BTreeMap<CardDefId, u16>,
    pub battlefield_counts: BTreeMap<CardDefId, u16>,
}

/// Immutable, process-deduplicated holder for a verified `.tcgpak` archive.
pub struct LoadedPack {
    pub sha256: [u8; 32],
    pub view: PackView<'static>,
    pub card_ids: Vec<String>,
    pub card_meta: Vec<CardQuickMeta>,
    /// Row-major `[card_ids.len() + CARD_ID_OFFSET, CARD_STRUCT_DIM]` static features.
    pub card_struct_features: Vec<f32>,
    pub id_to_def: HashMap<String, CardDefId>,
    pub default_rules: Arc<DuelRules<'static>>,
    pub might_stat: Option<u32>,
    pub damage_counter: Option<u32>,
    pub(crate) buff_counter: Option<u32>,
    pub(crate) empowered_counter: Option<u32>,
    pub(crate) stunned_counter: Option<u32>,
    pub(crate) in_combat_counter: Option<u32>,
    pub(crate) attacking_counter: Option<u32>,
    pub attached_relation: Option<u32>,
    pub(crate) energy_resource: u32,
    pub(crate) power_resources: [u32; 6],
    pub(crate) wild_resource: u32,
    pub(crate) power_spell_resource: Option<u32>,
    pub(crate) power_gear_resource: Option<u32>,
    pub(crate) energy_showdown_resource: Option<u32>,
}

impl LoadedPack {
    pub fn quick_meta(&self, def: CardDefId) -> CardQuickMeta {
        self.card_meta
            .get(def.0 as usize)
            .copied()
            .unwrap_or_default()
    }
}

// `PackView<'static>` borrows immutable leaked aligned bytes (`ArchivedGamePack`),
// which is safe to share across Rayon threads.
unsafe impl Sync for LoadedPack {}
unsafe impl Send for LoadedPack {}

static PACK_REGISTRY: OnceLock<Mutex<HashMap<[u8; 32], &'static LoadedPack>>> = OnceLock::new();

/// Load a `.tcgpak` plus all JSON tournament decks in `decks_dir`.
pub fn load_pack_and_decks(
    pack_path: &Path,
    decks_dir: &Path,
) -> Result<(&'static LoadedPack, Vec<LoadedDeck>), String> {
    let raw = fs::read(pack_path)
        .map_err(|e| format!("failed to read pack {}: {e}", pack_path.display()))?;
    let digest: [u8; 32] = Sha256::digest(&raw).into();

    let registry = PACK_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = registry
        .lock()
        .map_err(|_| "pack registry mutex poisoned".to_owned())?;

    if let Some(&existing) = guard.get(&digest) {
        let decks = load_decks_from_dir(decks_dir, &existing.id_to_def)?;
        return Ok((existing, decks));
    }

    let mut aligned = PackBytes::with_capacity(raw.len());
    aligned.extend_from_slice(&raw);
    let leaked_bytes: &'static PackBytes = Box::leak(Box::new(aligned));
    let view = read_pack(leaked_bytes).map_err(|e| format!("invalid .tcgpak archive: {e}"))?;

    let sym = |ns: &str, name: &str| pack_symbol(view.body, ns, name);
    let stat_energy = sym("stat", "energy");
    let stat_power = sym("stat", "power");
    let stat_might = sym("stat", "might");
    let damage_counter = sym("counter", "damage");
    let attached_relation = sym("relation", "attached");
    let type_unit = sym("card_type", "unit");
    let type_spell = sym("card_type", "spell");
    let type_gear = sym("card_type", "gear");
    let type_rune = sym("card_type", "rune");
    let type_legend = sym("card_type", "legend");
    let type_battlefield = sym("card_type", "battlefield");
    let kw_reaction = sym("keyword", "Reaction");
    let kw_hidden = sym("keyword", "Hidden");

    let mut card_ids = Vec::with_capacity(view.body.cards.len());
    let mut card_meta = Vec::with_capacity(view.body.cards.len());
    let mut id_to_def = HashMap::with_capacity(view.body.cards.len());
    for (idx, card) in view.body.cards.iter().enumerate() {
        let str_idx = card.card_id.to_native() as usize;
        let slug = view
            .body
            .strings
            .get(str_idx)
            .map(|s| s.as_str().to_owned())
            .unwrap_or_else(|| format!("unknown:{idx}"));
        let def = CardDefId(u32::try_from(idx).unwrap_or(0));
        id_to_def.insert(slug.clone(), def);
        card_ids.push(slug);
        let printed = printed_box(view.body, def).ok();
        let has_printed_cost = printed.is_some()
            && [stat_energy, stat_power]
                .into_iter()
                .flatten()
                .any(|stat| read_base_u8(card, stat).is_some());
        let energy = printed
            .as_ref()
            .map(|cost| u8::try_from(cost.energy).unwrap_or(u8::MAX))
            .or_else(|| stat_energy.and_then(|stat| read_base_u8(card, stat)))
            .unwrap_or(0);
        let (power, power_domains) = match printed.map(|cost| cost.power) {
            Some(PowerRequirement::OneOf { amount, domains }) => (
                u8::try_from(amount).unwrap_or(u8::MAX),
                domains
                    .into_iter()
                    .fold(0, |mask, domain| mask | (1 << domain as usize)),
            ),
            _ => (0, 0),
        };
        card_meta.push(CardQuickMeta {
            has_printed_cost,
            energy,
            power,
            power_domains,
            rune_domain_mask: 0,
            might: stat_might.and_then(|s| read_base_u8(card, s)).unwrap_or(0),
            is_unit: type_unit.is_some_and(|t| has_card_type(card, t)),
            is_spell: type_spell.is_some_and(|t| has_card_type(card, t)),
            is_gear: type_gear.is_some_and(|t| has_card_type(card, t)),
            is_rune: type_rune.is_some_and(|t| has_card_type(card, t)),
            is_legend: type_legend.is_some_and(|t| has_card_type(card, t)),
            is_battlefield: type_battlefield.is_some_and(|t| has_card_type(card, t)),
            is_reaction: kw_reaction.is_some_and(|k| has_card_keyword(card, k)),
            is_hidden: kw_hidden.is_some_and(|k| has_card_keyword(card, k)),
        });
    }

    let decks = load_decks_from_dir(decks_dir, &id_to_def)?;
    if decks.is_empty() {
        return Err(format!(
            "no deck JSON files found in {}",
            decks_dir.display()
        ));
    }
    let first = &decks[0].spec;
    let second = &decks[decks.len().min(2) - 1].spec;
    let prepared = PreparedOpening::new_with_policy(
        &view,
        [first, second],
        LegalityPolicy::AllowBanned,
    )
    .map_err(|e| format!("failed to prepare reference opening: {e}"))?;
    let zones = prepared
        .start(None, Xoshiro256PlusPlus::from_seed(0))
        .map_err(|e| format!("failed to start reference opening: {e}"))?
        .zones();
    let default_rules = DuelRules::prepare(&view, zones)
        .map_err(|e| format!("failed to prepare DuelRules: {e}"))?;
    let rune_rules =
        RuneRules::read(&view, zones).map_err(|e| format!("failed to read rune metadata: {e}"))?;
    let kw_action = sym("keyword", "Action");
    let mut card_struct_features =
        vec![0.0; (card_ids.len() + usize::from(CARD_ID_OFFSET)) * CARD_STRUCT_DIM];
    for (index, metadata) in card_meta.iter_mut().enumerate() {
        let definition = CardDefId(u32::try_from(index).map_err(|e| e.to_string())?);
        if metadata.is_rune {
            metadata.rune_domain_mask = rune_rules
                .domain(definition)
                .map_or(0, |domain| 1 << domain as usize);
        }
        let row = index + usize::from(CARD_ID_OFFSET);
        let card = &view.body.cards[index];
        let features =
            &mut card_struct_features[row * CARD_STRUCT_DIM..(row + 1) * CARD_STRUCT_DIM];
        write_struct_features(features, view.body, definition, card, *metadata, kw_action)?;
    }

    let holder: &'static LoadedPack = Box::leak(Box::new(LoadedPack {
        sha256: digest,
        view,
        card_ids,
        card_meta,
        card_struct_features,
        id_to_def,
        default_rules,
        might_stat: stat_might,
        damage_counter,
        buff_counter: sym("counter", "buff"),
        empowered_counter: sym("counter", "empowered"),
        stunned_counter: sym("counter", "stunned"),
        in_combat_counter: sym("counter", "in_combat"),
        attacking_counter: sym("counter", "attacking"),
        attached_relation,
        energy_resource: u32::from(rune_rules.energy().0),
        power_resources: RuneDomain::ALL.map(|domain| u32::from(rune_rules.power(domain).0)),
        wild_resource: u32::from(rune_rules.wild().0),
        power_spell_resource: sym("resource", "power_spell"),
        power_gear_resource: sym("resource", "power_gear"),
        energy_showdown_resource: sym("resource", "energy_showdown"),
    }));
    guard.insert(digest, holder);
    Ok((holder, decks))
}

fn write_struct_features(
    row: &mut [f32],
    pack: &ArchivedGamePack,
    definition: CardDefId,
    card: &ArchivedCardDef,
    meta: CardQuickMeta,
    action_keyword: Option<u32>,
) -> Result<(), String> {
    row[0] = f32::from(meta.has_printed_cost);
    row[1] = f32::from(meta.energy.min(12)) / 12.0;
    row[2] = f32::from(meta.power.min(6)) / 6.0;
    row[3] = f32::from(meta.might.min(24)) / 12.0;
    for domain in RuneDomain::ALL {
        let bit = domain as usize;
        row[4 + bit] = f32::from(meta.power_domains & (1 << bit) != 0);
        row[10 + bit] = f32::from(meta.rune_domain_mask & (1 << bit) != 0);
    }

    row[16 + meta.type_category()] = 1.0;
    for (id, slot) in (0..35).zip(&mut row[23..58]) {
        *slot = f32::from(has_card_keyword(card, id));
    }

    let mut action = action_keyword.is_some_and(|id| has_card_keyword(card, id));
    let mut reaction = meta.is_reaction;
    let mut timing = |timing| {
        if let TimingRef::Named(symbol) | TimingRef::ImmediateNamed(symbol) = timing {
            action |= symbol.name == "action";
            reaction |= symbol.name == "reaction";
        }
    };
    if let Some(play) = read_play_spec(pack, definition).map_err(|e| e.to_string())? {
        for route in play.default.iter().chain(&play.alt_routes) {
            timing(route.timing);
        }
    }
    let start = card.slots.start.to_native();
    let end = start
        .checked_add(card.slots.len.to_native())
        .ok_or_else(|| format!("invalid slot span for {definition:?}"))?;
    let mut triggered = false;
    let mut activated = false;
    for slot in start..end {
        let program = RuleProgram::new(pack, slot).map_err(|e| e.to_string())?;
        if !matches!(program.slot().kind, ArchivedSlotKind::Effect)
            || !matches!(program.slot().status, ArchivedSlotStatus::Executable)
        {
            continue;
        }
        if let Some(root) = program.root() {
            let tag = root.tag.to_native();
            triggered |= tag == symbol_tag("triggered");
            if tag == symbol_tag("activated") {
                activated = true;
                if let Some(spec) =
                    read_activation_spec(pack, definition, slot).map_err(|e| e.to_string())?
                {
                    timing(spec.timing);
                }
            }
        }
    }
    for (slot, present) in row[58..64].iter_mut().zip([
        reaction,
        action,
        meta.is_hidden,
        triggered,
        activated,
        is_champion_or_token(pack, card),
    ]) {
        *slot = f32::from(present);
    }
    Ok(())
}

fn is_champion_or_token(pack: &ArchivedGamePack, card: &ArchivedCardDef) -> bool {
    let cells = |span: &ArchivedSpan| -> Option<&[ArchivedOperandCell]> {
        let start = span.start.to_native();
        let end = start.checked_add(span.len.to_native())?;
        card.payload.operands.get(start as usize..end as usize)
    };
    let Some(root) = card
        .payload
        .nodes
        .get(card.payload_root.to_native() as usize)
        .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
    else {
        return false;
    };
    let list = cells(&root.fields).into_iter().flatten().find_map(|cell| {
        let name = pack.strings.get(cell.key.to_native() as usize)?;
        match &cell.value {
            ArchivedCellValue::List(span) if name.as_str() == "super_types" => cells(span),
            _ => None,
        }
    });
    list.into_iter().flatten().any(|cell| {
        let ArchivedCellValue::String(text) = &cell.value else {
            return false;
        };
        pack.strings
            .get(text.to_native() as usize)
            .is_some_and(|text| matches!(text.as_str(), "champion" | "token"))
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum DeckFixture {
    Wrapped {
        deck_id: Option<String>,
        deck: DeckSpec,
    },
    Plain(DeckSpec),
}

fn load_decks_from_dir(
    decks_dir: &Path,
    id_to_def: &HashMap<String, CardDefId>,
) -> Result<Vec<LoadedDeck>, String> {
    let mut paths: Vec<_> = fs::read_dir(decks_dir)
        .map_err(|e| format!("failed to read decks dir {}: {e}", decks_dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    paths.sort_unstable();

    let parse_one = |path: &Path| -> Result<LoadedDeck, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read deck {}: {e}", path.display()))?;
        let (raw_id, spec) = match serde_json::from_slice::<DeckFixture>(&bytes) {
            Ok(DeckFixture::Wrapped { deck_id, deck }) => (deck_id, deck),
            Ok(DeckFixture::Plain(deck)) => (None, deck),
            Err(e) => return Err(format!("invalid deck JSON {}: {e}", path.display())),
        };
        let deck_id = raw_id
            .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned))
            .ok_or_else(|| format!("deck missing deck_id: {}", path.display()))?;

        // Include the chosen champion as one physical copy. The tracker
        // deducts it while visible and counts it again in a hidden hand or deck.
        let count_sections = |sections: &[&str]| -> Result<_, String> {
            let mut counts = BTreeMap::new();
            for &section in sections {
                for entry in spec.sections.get(section).into_iter().flatten() {
                    let &def = id_to_def.get(&entry.card_id).ok_or_else(|| {
                        format!(
                            "unknown card {} in section {section} of deck {deck_id} ({})",
                            entry.card_id,
                            path.display()
                        )
                    })?;
                    *counts.entry(def).or_insert(0) += u16::from(entry.count);
                }
            }
            Ok(counts)
        };
        Ok(LoadedDeck {
            main_counts: count_sections(&["main", "chosen_champion"])?,
            rune_counts: count_sections(&["runes"])?,
            battlefield_counts: count_sections(&["battlefields"])?,
            deck_id,
            spec,
        })
    };

    if paths.len() >= 16 {
        paths.par_iter().map(|p| parse_one(p)).collect()
    } else {
        paths.iter().map(|p| parse_one(p)).collect()
    }
}

/// Return the canonical string slug for a `CardDefId` in `pack`.
pub fn card_slug(pack: &ArchivedGamePack, def: CardDefId) -> &str {
    pack.cards
        .get(def.0 as usize)
        .and_then(|card| pack.strings.get(card.card_id.to_native() as usize))
        .map(|s| s.as_str())
        .unwrap_or("unknown")
}

fn pack_symbol(pack: &ArchivedGamePack, namespace: &str, name: &str) -> Option<u32> {
    pack.schema.symbols.iter().find_map(|symbol| {
        let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
        let text = pack.strings.get(symbol.name.to_native() as usize)?;
        (kind.as_str() == namespace && text.as_str().eq_ignore_ascii_case(name))
            .then(|| symbol.id.to_native())
    })
}

fn has_card_type(card: &ArchivedCardDef, bit: u32) -> bool {
    card.card_type_mask
        .get((bit / 64) as usize)
        .is_some_and(|w| (w.to_native() & (1_u64 << (bit % 64))) != 0)
}

fn has_card_keyword(card: &ArchivedCardDef, bit: u32) -> bool {
    card.keyword_mask
        .get((bit / 64) as usize)
        .is_some_and(|w| (w.to_native() & (1_u64 << (bit % 64))) != 0)
}

fn read_base_u8(card: &ArchivedCardDef, stat_id: u32) -> Option<u8> {
    card.base_stats
        .iter()
        .find(|s| s.stat_id.to_native() == stat_id)
        .and_then(|s| match &s.value {
            ArchivedBaseStatValue::Unsigned(v) => Some(v.to_native().min(u64::from(u8::MAX)) as u8),
            ArchivedBaseStatValue::Int(v) => Some(v.to_native().clamp(0, i64::from(u8::MAX)) as u8),
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use tcg_riftbound::board_view::BoardModel;

    use super::*;
    use crate::riftbound::tests::real_pack_and_decks;

    #[test]
    fn unresolved_main_card_fails_deck_loading() {
        let decks = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tcg_database/games/riftbound/decks/tournament");
        let error = load_decks_from_dir(&decks, &HashMap::new()).unwrap_err();
        assert!(error.contains("unknown card riftbound:"));
        // Parallel loading can report any of the invalid tournament decks first.
        let (_, detail) = error.split_once(" in section main of deck ").unwrap();
        let (deck_id, _) = detail.split_once(" (").unwrap();
        let file = decks.join(format!("{deck_id}.json"));
        assert!(file.is_file() && error.ends_with(&format!("({})", file.display())));
    }

    #[test]
    fn v136_card_struct_features_match_every_frozen_column() {
        let Some((path, decks)) = real_pack_and_decks() else {
            return;
        };
        let (pack, _) = load_pack_and_decks(&path, &decks).unwrap();
        let archive = pack.view.body;
        let board = BoardModel::from_archive(archive).unwrap();
        let (cards, remainder) = pack.card_struct_features.as_chunks::<CARD_STRUCT_DIM>();
        assert_eq!(
            cards.len(),
            pack.card_ids.len() + usize::from(CARD_ID_OFFSET)
        );
        assert!(remainder.is_empty());
        assert!(cards[..2].iter().flatten().all(|&value| value == 0.0));
        assert!(
            cards[2..]
                .iter()
                .all(|row| row[16..23].iter().sum::<f32>() == 1.0)
        );
        let dual = pack.id_to_def["riftbound:patched-porobot"];
        let dual_row = (dual.0 as usize + usize::from(CARD_ID_OFFSET)) * CARD_STRUCT_DIM;
        assert!(pack.quick_meta(dual).is_unit && pack.quick_meta(dual).is_gear);
        assert_eq!(
            &pack.card_struct_features[dual_row + 16..dual_row + 23],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );

        #[derive(Clone, Copy)]
        struct Printing {
            slug: &'static str,
            costs_and_might: [f32; 4],
            power: Option<RuneDomain>,
            rune: Option<RuneDomain>,
            category: usize,
            flags: [bool; 6],
        }
        use RuneDomain::{Body, Calm, Fury, Mind, Order};
        let samples = [
            Printing {
                slug: "qiyana-victorious",
                costs_and_might: [1.0, 4.0 / 12.0, 1.0 / 6.0, 4.0 / 12.0],
                power: Some(Body),
                rune: None,
                category: 0,
                flags: [false, false, false, true, false, true],
            },
            Printing {
                slug: "falling-star",
                costs_and_might: [1.0, 2.0 / 12.0, 2.0 / 6.0, 0.0],
                power: Some(Fury),
                rune: None,
                category: 1,
                flags: [false; 6],
            },
            Printing {
                slug: "poro-snax",
                costs_and_might: [1.0, 1.0 / 12.0, 1.0 / 6.0, 0.0],
                power: Some(Calm),
                rune: None,
                category: 2,
                flags: [false, false, false, true, true, false],
            },
            Printing {
                slug: "mind-rune",
                costs_and_might: [0.0; 4],
                power: None,
                rune: Some(Mind),
                category: 3,
                flags: [false; 6],
            },
            Printing {
                slug: "bashful-bloom",
                costs_and_might: [0.0; 4],
                power: None,
                rune: None,
                category: 4,
                flags: [false, false, false, false, true, false],
            },
            Printing {
                slug: "abandoned-hall",
                costs_and_might: [0.0; 4],
                power: None,
                rune: None,
                category: 5,
                flags: [false, false, false, true, false, false],
            },
            Printing {
                slug: "bird",
                costs_and_might: [0.0, 0.0, 0.0, 1.0 / 12.0],
                power: None,
                rune: None,
                category: 0,
                flags: [false, false, false, false, false, true],
            },
            Printing {
                slug: "hidden-blade",
                costs_and_might: [1.0, 2.0 / 12.0, 1.0 / 6.0, 0.0],
                power: Some(Order),
                rune: None,
                category: 1,
                flags: [false, true, true, false, false, false],
            },
            Printing {
                slug: "retreat",
                costs_and_might: [1.0, 1.0 / 12.0, 0.0, 0.0],
                power: None,
                rune: None,
                category: 1,
                flags: [true, false, false, false, false, false],
            },
        ];
        for sample in samples {
            let definition = pack.id_to_def[&format!("riftbound:{}", sample.slug)];
            let index = definition.0 as usize + usize::from(CARD_ID_OFFSET);
            let row =
                &pack.card_struct_features[index * CARD_STRUCT_DIM..(index + 1) * CARD_STRUCT_DIM];
            let mut expected = [0.0; CARD_STRUCT_DIM];
            expected[..4].copy_from_slice(&sample.costs_and_might);
            if let Some(domain) = sample.power {
                expected[4 + domain as usize] = 1.0;
            }
            if let Some(domain) = sample.rune {
                expected[10 + domain as usize] = 1.0;
            }
            expected[16 + sample.category] = 1.0;
            let keywords = board.printed_keywords(definition).unwrap();
            for (id, slot) in (0..35).zip(&mut expected[23..58]) {
                *slot = f32::from(keywords.contains(id));
            }
            expected[58..].copy_from_slice(&sample.flags.map(f32::from));
            assert_eq!(row, expected, "{}", sample.slug);
        }
    }

    #[test]
    fn v136_archive_symbols_cover_the_frozen_keyword_and_resource_vocabulary() {
        let Some((path, decks)) = real_pack_and_decks() else {
            return;
        };
        let (pack, _) = load_pack_and_decks(&path, &decks).unwrap();
        let archive = pack.view.body;
        let dictionary: Value = serde_saphyr::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tcg_database/games/riftbound/rulesets/schema-dict.yaml"
        )))
        .unwrap();
        let keyword_ids = dictionary["keywords"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| pack_symbol(archive, "keyword", name.as_str().unwrap()).unwrap())
            .collect::<BTreeSet<_>>();
        assert_eq!(keyword_ids, (0..35).collect());

        // New releases append resources after the frozen V136 vocabulary.
        const V136_RESOURCES: [&str; 12] = [
            "energy",
            "experience",
            "power_body",
            "power_calm",
            "power_chaos",
            "power_fury",
            "power_mind",
            "power_order",
            "power_wild",
            "power_spell",
            "power_gear",
            "energy_showdown",
        ];
        let resources = dictionary["resources"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| name.as_str().unwrap())
            .collect::<Vec<_>>();
        assert!(resources.starts_with(&V136_RESOURCES));
        let resource_ids = V136_RESOURCES
            .map(|name| pack_symbol(archive, "resource", name).unwrap())
            .into_iter()
            .collect::<BTreeSet<_>>();
        assert_eq!(resource_ids.len(), V136_RESOURCES.len());
        for (namespace, name, actual) in [
            ("resource", "power_spell", pack.power_spell_resource),
            ("resource", "power_gear", pack.power_gear_resource),
            ("resource", "energy_showdown", pack.energy_showdown_resource),
            ("counter", "buff", pack.buff_counter),
            ("counter", "empowered", pack.empowered_counter),
            ("counter", "stunned", pack.stunned_counter),
            ("counter", "in_combat", pack.in_combat_counter),
            ("counter", "attacking", pack.attacking_counter),
        ] {
            let expected = pack_symbol(archive, namespace, name).unwrap();
            assert_eq!(actual, Some(expected), "{namespace}:{name}");
        }
    }
}
